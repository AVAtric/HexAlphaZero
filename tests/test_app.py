"""The application shell: GUI as the default command, runtime paths, the desktop window."""
import os
import sys
from pathlib import Path

import pytest

from hexzero import cli, runtime


def test_no_command_opens_the_gui():
    assert cli.normalize_argv([]) == ["gui"]
    assert cli.normalize_argv(["--root", "x"]) == ["gui", "--root", "x"]
    assert cli.normalize_argv(["-psn_0_12345"]) == ["gui"]  # what macOS may pass to an app bundle
    assert cli.normalize_argv(["--version"]) == ["--version"]
    assert cli.normalize_argv(["train", "--template", "smoke"])[0] == "train"
    args = cli.build_parser().parse_args(cli.normalize_argv([]))
    assert args.func is cli._cmd_gui and args.root is None and not args.smoke_test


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


def test_desktop_helpers():
    from hexzero.desktop import widgets

    assert widgets.move_name(0, 7) == "A1" and widgets.move_name(48, 7) == "G7"
    # X connects left-right along the first row; O top-bottom down the first column
    board = [0] * 9
    for i in (0, 1, 2):
        board[i] = 1
    assert widgets.winner_of(board, 3) == 1 and widgets.winning_chain(board, 3, 1) == {0, 1, 2}
    assert widgets.winner_of(widgets.board_from_moves([0, 1, 3], 3), 3) == 0
    assert widgets.duration(90) == "2 min" and widgets.duration(None) == "-"
    assert widgets.heat_colour(0) == "#262c3b" and widgets.diverging_colour(1) == "#3dd68c"


def test_piece_pictures():
    """Every picture a game names is shipped, decodes, has transparent corners and scales without
    fringes; the stones are round."""
    import numpy as np
    from hexzero.desktop import pieces
    from hexzero.games import GAMES

    names = {name for g in GAMES.values() for name in g.look.pieces.values()}
    assert names <= set(pieces.PieceImages().names())
    for name in names:
        img = pieces.png_decode((pieces.PIECE_DIR / f"{name}.png").read_bytes())
        assert img.shape == (256, 256, 4) and img[0, 0, 3] == 0
        small = pieces.resample(img, 37)
        assert small.shape == (37, 37, 4) and small[0, 0, 3] == 0
        if name.startswith("stone-"):
            assert img[128, 128, 3] == 255 and small[18, 18, 3] == 255
    # scaling works on premultiplied alpha: a white disc keeps white edges (no dark halo)
    yy, xx = np.mgrid[:256, :256]
    disc = np.zeros((256, 256, 4), np.uint8)
    disc[(yy - 127.5) ** 2 + (xx - 127.5) ** 2 < 120 ** 2] = 255
    edge = pieces.resample(disc, 37)
    assert edge[edge[..., 3] > 0][..., :3].min() == 255
    sample = np.random.default_rng(0).integers(0, 256, (5, 7, 4), dtype=np.uint8)
    assert (pieces.png_decode(pieces.png_encode(sample)) == sample).all()


def _display_available() -> bool:
    return sys.platform in ("win32", "darwin") or bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


@pytest.mark.skipif(not _display_available(), reason="needs a display")
def test_window_opens_every_page(tmp_path, monkeypatch):
    pytest.importorskip("tkinter")
    monkeypatch.setenv(runtime.CONFIG_ENV, str(tmp_path / "cfg"))  # keep the user's settings untouched
    from hexzero.desktop import app

    assert app.run_gui(tmp_path / "project", smoke_test=True) == 0
    assert (tmp_path / "project" / "pretrained").is_dir() and (tmp_path / "cfg" / "logs").is_dir()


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


def test_project_commands_share_the_project_folder(tmp_path, monkeypatch, capsys):
    """runs / clean / delete / stop work on the folder the window uses (here: --root)."""
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "proj"
    cli.main(["runs", "--root", str(root)])
    assert "No training runs yet" in capsys.readouterr().out and (root / "pretrained").is_dir()
    run = root / "runs" / "r"
    (run / "games").mkdir(parents=True)
    (run / "config.json").write_text('{"game": {"board_size": 5}, "train": {"iterations": 3}}')
    (run / "status.json").write_text('{"state": "finished"}')
    (run / "replay_buffer.npz").write_bytes(b"x" * 5000)
    cli.main(["runs", "--root", str(root)])
    assert "finished" in capsys.readouterr().out
    cli.main(["clean", "r", "--root", str(root)])
    assert "freed 5 KB" in capsys.readouterr().out and not (run / "replay_buffer.npz").exists()
    with pytest.raises(SystemExit):  # stopping a run that is not running is an error
        cli.main(["stop", "r", "--root", str(root)])
    with pytest.raises(SystemExit):  # deleting needs --yes
        cli.main(["delete", "r", "--root", str(root)])
    cli.main(["delete", "r", "--yes", "--root", str(root)])
    assert not run.exists()
