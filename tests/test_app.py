"""The application shell: GUI as the default command, runtime paths, live updates over WebSocket."""
import json
import sys
from pathlib import Path

import pytest

from hexzero import cli, runtime


def test_no_command_opens_the_gui():
    assert cli.normalize_argv([]) == ["gui"]
    assert cli.normalize_argv(["--port", "9000"]) == ["gui", "--port", "9000"]
    assert cli.normalize_argv(["-psn_0_12345"]) == ["gui"]  # what macOS may pass to an app bundle
    assert cli.normalize_argv(["--version"]) == ["--version"]
    assert cli.normalize_argv(["train", "--template", "smoke"])[0] == "train"
    args = cli.build_parser().parse_args(cli.normalize_argv(["--browser"]))
    assert args.func is cli._cmd_gui and args.browser and args.root is None


def test_version_flag(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--version"])
    assert "HexAlphaZero" in capsys.readouterr().out


def test_runtime_paths(tmp_path, monkeypatch):
    monkeypatch.setenv(runtime.HOME_ENV, str(tmp_path / "home"))
    assert runtime.default_root() == (tmp_path / "home").resolve()
    monkeypatch.delenv(runtime.HOME_ENV)
    monkeypatch.chdir(tmp_path)
    assert runtime.default_root() == (Path.home() / runtime.APP_NAME).resolve()  # empty folder: not a project
    (tmp_path / "runs").mkdir()
    assert runtime.default_root() == tmp_path.resolve()
    root = runtime.prepare_root(tmp_path / "new")
    assert (root / "pretrained" / "hex7_iter25.pt").is_file()
    assert runtime.cli_command() == [sys.executable, "-m", "hexzero"]
    assert {p.stem for p in runtime.BASE_TEMPLATES_DIR.glob("*.toml")} >= {"smoke", "hex7", "hex9", "hex11"}


def test_websocket_announces_changes(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx2")
    from fastapi.testclient import TestClient

    from hexzero.gui import live
    from hexzero.gui.server import create_app

    monkeypatch.setattr(live, "INTERVAL", 0.05)
    app = create_app(tmp_path)
    with TestClient(app) as c:
        with pytest.raises(Exception):  # a page from another origin may not listen in
            with c.websocket_connect("/ws", headers={"origin": "http://evil.example"}) as ws:
                ws.receive_text()
        with c.websocket_connect("/ws") as ws:
            assert json.loads(ws.receive_text())["type"] == "hello"
            ws.send_text("ping")
            assert json.loads(ws.receive_text())["type"] == "pong"
            run = tmp_path / "runs" / "r1"
            run.mkdir(parents=True)
            (run / "status.json").write_text("{}")
            topics = set()
            while "runs" not in topics:
                msg = json.loads(ws.receive_text())
                if msg["type"] == "changed":
                    topics |= set(msg["topics"])
            (tmp_path / "templates").mkdir()
            (tmp_path / "templates" / "x.toml").write_text('run_name = "x"\n')
            while "templates" not in topics:
                msg = json.loads(ws.receive_text())
                if msg["type"] == "changed":
                    topics |= set(msg["topics"])
