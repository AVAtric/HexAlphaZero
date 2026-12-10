"""Start the GUI: as a desktop application window (default), in the web browser, or as a bare server.

The interface itself is a local web application (FastAPI + WebSocket, see :mod:`hexzero.gui.server`)
so that the same code serves the desktop window, a browser and a remote machine. The desktop
window uses the operating system's own web engine through pywebview: WebKit on macOS, Edge WebView2
on Windows, Qt WebEngine or WebKitGTK on Linux. Nothing is sent over the network: the server only
listens on this computer unless ``--host`` says otherwise.
"""
from __future__ import annotations

import logging
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

from .. import __version__
from ..runtime import APP_NAME, PACKAGE_DIR, prepare_root

log = logging.getLogger(__name__)
WINDOW_SIZE = (1440, 920)
MIN_SIZE = (980, 640)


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


def _open_window(url: str) -> None:
    import webview

    webview.create_window(f"{APP_NAME} {__version__}", url, width=WINDOW_SIZE[0], height=WINDOW_SIZE[1],
                          min_size=MIN_SIZE, background_color="#0f1115", text_select=True)
    icon = PACKAGE_DIR / "gui" / "static" / "img" / "fav512.png"
    webview.start(private_mode=False, icon=str(icon) if icon.exists() else None)  # returns when closed


def run_gui(root: Path, host: str = "127.0.0.1", port: int = 8765, mode: str = "window") -> None:
    """Serve the GUI for the project in ``root``.

    ``mode`` is ``window`` (own application window; falls back to the browser when this system has
    no usable web engine), ``browser`` (default web browser) or ``server`` (no window at all)."""
    root = prepare_root(Path(root).expanduser().resolve())
    server = Server(root, host, free_port(host, port))
    server.start()
    print(f"{APP_NAME} {__version__}: project folder {root}", flush=True)
    print(f"GUI at {server.url}  (Ctrl+C to quit)", flush=True)
    try:
        if mode == "window":
            try:
                _open_window(server.url)
                return  # the window was closed: quit (training runs keep running on their own)
            except Exception as exc:  # no web engine (e.g. a minimal Linux): use the browser instead
                print(f"note: cannot open an application window ({type(exc).__name__}: {exc}); "
                      f"opening the web browser instead", file=sys.stderr)
                mode = "browser"
        if mode == "browser":
            webbrowser.open(server.url)
        server.thread.join()  # until Ctrl+C
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
