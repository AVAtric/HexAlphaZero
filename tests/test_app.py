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


def test_window_falls_back_to_an_installed_chromium_browser(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from hexzero.gui import app

    monkeypatch.setattr(app.shutil, "which", lambda name: None)
    monkeypatch.setattr(app, "CHROMIUM_PATHS", {})
    assert app.find_chromium() is None and app.open_app_mode("http://x/", tmp_path) is False
    monkeypatch.setattr(app.shutil, "which", lambda name: "/usr/bin/chromium" if name == "chromium" else None)
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        clock[0] += 10  # the window stayed open for a while

    clock = [0.0]
    monkeypatch.setattr(app.subprocess, "run", fake_run)
    monkeypatch.setattr(app.time, "monotonic", lambda: clock[0])
    assert app.open_app_mode("http://localhost:1/", tmp_path) is True
    assert calls[0][0] == "/usr/bin/chromium" and "--app=http://localhost:1/" in calls[0]
    assert f"--user-data-dir={app.cache_dir() / 'window-profile'}" in calls[0]
    assert tmp_path not in (app.cache_dir() / "window-profile").parents  # never inside the project


def test_license_policy():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packaging"))
    import licenses

    for refused in ("LGPL-3.0-only", "GPL-2.0-or-later", "GNU General Public License v3 (GPLv3)", "AGPL-3.0",
                    "PolyForm-Noncommercial-1.0.0", "CC-BY-NC-4.0", "AGPL-3.0-only"):
        assert licenses.REFUSED.search(refused), refused
    for allowed in ("MIT", "BSD-3-Clause", "Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSL-1.0 AND Zlib",
                    "PSF-2.0", "ISC", "Apache Software License; MIT License"):
        assert not licenses.REFUSED.search(allowed), allowed
    for path in ("x/Frameworks/libreadline.8.dylib", "x/lib-dynload/readline.cpython-313-darwin.so",
                 "x/PySide6/Qt6WebEngineCore.dll", "x/libgtk-3.so.0"):
        assert licenses.REFUSED_NATIVE.search(path), path
    for path in ("x/libtorch_cpu.dylib", "x/_quartz.cpython-313-darwin.so", "x/libomp.dylib", "x/libgomp.so.1"):
        assert not licenses.REFUSED_NATIVE.search(path), path
    assert all(not licenses.REFUSED.search(licenses.license_of(d)) for d in licenses.bundled())
