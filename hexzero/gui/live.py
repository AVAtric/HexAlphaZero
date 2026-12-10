"""Live updates over a WebSocket: the server watches the project and tells the pages what changed.

The pages subscribe to topics and reload the matching REST resource when a topic fires, instead of
polling every few seconds:

* ``runs``        a run started, stopped, finished or wrote a new iteration
* ``log:<run>``   the console log of a run grew
* ``jobs``        a match or tournament job made progress
* ``templates``   a template or the learning data changed (also through another window or the CLI)

Watching is cheap (a few ``stat`` calls per second) and only happens while a page is connected.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Callable

from fastapi import WebSocket, WebSocketDisconnect

from ..pipeline import STATUS_FILE

INTERVAL = 1.0  # seconds between checks


def _stat(path: Path) -> tuple[float, int] | None:
    try:
        st = path.stat()
        return st.st_mtime_ns, st.st_size
    except OSError:
        return None


def _folder(path: Path, pattern: str = "*") -> tuple:
    if not path.is_dir():
        return ()
    return tuple(sorted((p.name, _stat(p)) for p in path.glob(pattern)))


class LiveHub:
    """Fingerprints watched resources and broadcasts the topics whose fingerprint changed."""

    def __init__(self, root: Path, runs_dir: Path, templates_dir: Path, learning_dir: Path,
                 jobs_key: Callable[[], object]):
        self.root, self.runs_dir = root, runs_dir
        self.templates_dir, self.learning_dir = templates_dir, learning_dir
        self.jobs_key = jobs_key
        self.clients: set[WebSocket] = set()
        self._last: dict[str, object] = {}
        self._task: asyncio.Task | None = None

    # ------------------------------------------------------------------ fingerprints
    def fingerprints(self) -> dict[str, object]:
        out: dict[str, object] = {}
        runs = []
        if self.runs_dir.is_dir():
            for run in sorted(p for p in self.runs_dir.iterdir() if p.is_dir()):
                runs.append((run.name, _stat(run / STATUS_FILE), _stat(run / "metrics.jsonl")))
                out[f"log:{run.name}"] = _stat(run / "console.log")
        out["runs"] = tuple(runs)
        out["jobs"] = self.jobs_key()
        out["templates"] = (_folder(self.templates_dir, "*.toml"), _folder(self.root / "configs", "*.toml"),
                            _folder(self.learning_dir))
        return out

    def changed(self) -> list[str]:
        now = self.fingerprints()
        topics = [k for k, v in now.items() if self._last.get(k) != v]
        first = not self._last
        self._last = now
        return [] if first else topics

    # ------------------------------------------------------------------ connections
    async def handle(self, ws: WebSocket) -> None:
        await ws.accept()
        self.clients.add(ws)
        if self._task is None or self._task.done():
            self._last = {}
            self._task = asyncio.create_task(self._watch())
        try:
            await ws.send_text(json.dumps({"type": "hello"}))
            while True:  # the client only sends keep-alive pings
                if await ws.receive_text() == "ping":
                    await ws.send_text(json.dumps({"type": "pong"}))
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            self.clients.discard(ws)

    async def broadcast(self, topics: list[str]) -> None:
        if not topics:
            return
        msg = json.dumps({"type": "changed", "topics": topics})
        for ws in list(self.clients):
            try:
                await ws.send_text(msg)
            except Exception:  # a closed connection: forget it
                self.clients.discard(ws)

    async def _watch(self) -> None:
        while self.clients:
            try:
                await self.broadcast(await asyncio.to_thread(self.changed))
            except Exception:  # never let one failed check end the live updates
                pass
            await asyncio.sleep(INTERVAL)
