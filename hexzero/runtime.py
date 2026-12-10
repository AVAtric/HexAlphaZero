"""Where HexAlphaZero runs: source checkout, installed package or frozen executable.

* :func:`default_root` picks the project folder (runs, templates, learning data).
* :func:`cli_command` is how the GUI starts the command line (training runs are separate processes).
* :func:`prepare_root` seeds a new project folder with the bundled pretrained network.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
BASE_TEMPLATES_DIR = PACKAGE_DIR / "base_templates"
BUNDLED_PRETRAINED_DIR = PACKAGE_DIR / "pretrained"
HOME_ENV = "HEXALPHAZERO_HOME"
CONFIG_ENV = "HEXALPHAZERO_CONFIG"
APP_NAME = "HexAlphaZero"
PROJECT_MARKERS = ("runs", "templates", "configs", "pretrained", "learning")


def is_frozen() -> bool:
    """True inside an executable built with PyInstaller."""
    return bool(getattr(sys, "frozen", False))


def looks_like_project(folder: Path) -> bool:
    return any((folder / name).is_dir() for name in PROJECT_MARKERS) or (folder / "hexzero").is_dir()


def default_root() -> Path:
    """The project folder: $HEXALPHAZERO_HOME, else the current folder if it already is a project
    (e.g. a source checkout), else ``~/HexAlphaZero`` (an installed app started from the desktop
    has no meaningful current folder)."""
    env = os.environ.get(HOME_ENV)
    if env:
        return Path(env).expanduser().resolve()
    cwd = Path.cwd()
    if not is_frozen() and looks_like_project(cwd):
        return cwd.resolve()
    if is_frozen() and cwd not in (Path(cwd.anchor), Path.home()) and looks_like_project(cwd):
        return cwd.resolve()  # an executable started inside a project folder from a terminal
    return (Path.home() / APP_NAME).resolve()


def prepare_root(root: Path) -> Path:
    """Create the project folder and copy the bundled pretrained network into it (once)."""
    root.mkdir(parents=True, exist_ok=True)
    target = root / "pretrained"
    for src in BUNDLED_PRETRAINED_DIR.glob("*.pt"):
        dst = target / src.name
        if not dst.exists():
            target.mkdir(exist_ok=True)
            shutil.copyfile(src, dst)
    return root


def cli_command() -> list[str]:
    """Command prefix that runs the HexAlphaZero command line in a new process."""
    if not is_frozen():
        return [sys.executable, "-m", "hexzero"]
    exe = Path(sys.executable)
    if sys.platform == "win32":  # the windowed GUI exe has no console streams: use the console one
        console = exe.with_name("hexalphazero-cli.exe")
        if console.exists():
            return [str(console)]
    return [str(exe)]


def ensure_streams() -> None:
    """Windowed executables have no stdout/stderr; give them a sink so print() and logging work."""
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))


def config_dir() -> Path:
    """Per-user folder for settings and logs of the desktop application (never inside a project);
    $HEXALPHAZERO_CONFIG overrides it."""
    if os.environ.get(CONFIG_ENV):
        return Path(os.environ[CONFIG_ENV]).expanduser()
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    elif sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / APP_NAME
