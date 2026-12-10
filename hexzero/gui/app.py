"""Start the GUI: as a desktop application window (default), in the web browser, or as a bare server.

The interface itself is a local web application (FastAPI + WebSocket, see :mod:`hexzero.gui.server`)
so that the same code serves the desktop window, a browser and a remote machine. For the window,
HexAlphaZero only uses web engines that are part of the system or already installed, never one it
ships itself (which keeps the application free of copyleft components):

1. pywebview with the system engine: WebKit on macOS, Microsoft Edge WebView2 on Windows
   (and WebKitGTK on Linux when the system's PyGObject is available, i.e. in source installs);
2. an installed Chromium-based browser (Chrome, Chromium, Edge, Brave) in its "app" mode: a window
   without tabs or address bar, with its own profile, that ends the GUI when it is closed;
3. the default web browser.

Nothing is sent over the network: the server only listens on this computer unless ``--host`` says so.
"""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

from .. import __version__
from ..runtime import APP_NAME, PACKAGE_DIR, prepare_root

WINDOW_SIZE = (1440, 920)
MIN_SIZE = (980, 640)
ICON = PACKAGE_DIR / "gui" / "static" / "img" / "fav512.png"
CHROMIUM_NAMES = ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "microsoft-edge",
                  "microsoft-edge-stable", "brave-browser", "brave")
CHROMIUM_PATHS = {
    "darwin": ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
               "/Applications/Chromium.app/Contents/MacOS/Chromium",
               "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
               "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser"),
    "win32": tuple(str(Path(base) / rel) for base in (os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"),
                                                     os.environ.get("PROGRAMFILES", r"C:\Program Files"),
                                                     os.environ.get("LOCALAPPDATA", ""))
                   if base for rel in (r"Microsoft\Edge\Application\msedge.exe",
                                       r"Google\Chrome\Application\chrome.exe")),
}


def free_port(host: str, preferred: int) -> int:
    """``preferred`` if it can be bound, else any free port (a second window must not fail)."""
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
                return s.getsockname()[1]
            except OSError:
                continue
    raise OSError("no free port")


class Server:
    """uvicorn in a background thread, so the main thread can run the window's event loop."""

    def __init__(self, root: Path, host: str, port: int):
        import uvicorn

        from .server import create_app

        self.app = create_app(root)
        config = uvicorn.Config(self.app, host=host, port=port, log_level="warning", ws="auto")
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, name="gui-server", daemon=True)
        shown = "localhost" if host in ("127.0.0.1", "0.0.0.0", "::") else host
        self.url = f"http://{shown}:{port}/"

    def start(self, timeout: float = 30.0) -> None:
        self.thread.start()
        deadline = time.monotonic() + timeout
        while not self.server.started:
            if not self.thread.is_alive() or time.monotonic() > deadline:
                raise RuntimeError("the GUI server did not start")
            time.sleep(0.05)

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=5)


def open_system_webview(url: str) -> None:
    """A window with the system's web engine (blocks until it is closed)."""
    try:
        import webview
    except ImportError as exc:
        raise RuntimeError("pywebview is not installed; for the application window run: "
                           "python -m pip install -r requirements.txt") from exc

    webview.create_window(f"{APP_NAME} {__version__}", url, width=WINDOW_SIZE[0], height=WINDOW_SIZE[1],
                          min_size=MIN_SIZE, background_color="#0f1115", text_select=True)
    webview.start(private_mode=False, icon=str(ICON) if ICON.exists() else None)


def cache_dir() -> Path:
    """Per-user cache folder (never inside a project, which may be a git checkout)."""
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    elif sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / APP_NAME


def find_chromium() -> str | None:
    for name in CHROMIUM_NAMES:
        found = shutil.which(name)
        if found:
            return found
    for path in CHROMIUM_PATHS.get(sys.platform, ()):
        if Path(path).is_file():
            return path
    return None


def open_app_mode(url: str, root: Path) -> bool:
    """A Chromium-based browser in app mode. Returns False if there is none; blocks until it is closed."""
    browser = find_chromium()
    if browser is None:
        return False
    profile = cache_dir() / "window-profile"  # own profile: own process, which ends when the window closes
    cmd = [browser, f"--app={url}", f"--user-data-dir={profile}", "--no-first-run",
           "--no-default-browser-check", f"--window-size={WINDOW_SIZE[0]},{WINDOW_SIZE[1]}"]
    started = time.monotonic()
    subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if time.monotonic() - started < 3:  # handed over to an already open window of that profile
        raise RuntimeError("the window was handed to a running browser process")
    return True


def run_gui(root: Path, host: str = "127.0.0.1", port: int = 8765, mode: str = "window") -> None:
    """Serve the GUI for the project in ``root``.

    ``mode`` is ``window`` (own application window, see the module documentation for the order in
    which engines are tried), ``browser`` (default web browser) or ``server`` (no window at all)."""
    root = prepare_root(Path(root).expanduser().resolve())
    server = Server(root, host, free_port(host, port))
    server.start()
    print(f"{APP_NAME} {__version__}: project folder {root}", flush=True)
    print(f"GUI at {server.url}  (Ctrl+C to quit)", flush=True)
    try:
        if mode == "window":
            for opener in (open_system_webview, lambda u: open_app_mode(u, root)):
                try:
                    if opener(server.url) is not False:
                        return  # the window was closed: quit (training runs keep running on their own)
                except Exception as exc:  # this engine is not available here: try the next one
                    print(f"note: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            print("note: no application window available; opening the web browser instead", file=sys.stderr)
            mode = "browser"
        if mode == "browser":
            webbrowser.open(server.url)
        server.thread.join()  # until Ctrl+C
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
