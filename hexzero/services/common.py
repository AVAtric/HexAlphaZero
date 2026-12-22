"""Helpers shared by the GUI services: errors, JSON files, devices and process checks."""
from __future__ import annotations

import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Any

import torch

try:
    import psutil
except ImportError:  # psutil is optional: only needed to force-stop a training run
    psutil = None

RANDOM = "random"
ROLLOUT = "rollout"


DEVICES = ("auto", "cpu", "mps", "cuda")


def available_devices() -> list[str]:
    """Compute devices usable on this machine (besides "auto")."""
    out = ["cpu"]
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        out.append("mps")
    if torch.cuda.is_available():
        out.append("cuda")
    return out


def check_device(name: str, allow_auto: bool = True) -> str:
    if name not in DEVICES or (name == "auto" and not allow_auto):
        raise ServiceError(f"unknown device {name!r}")
    if name != "auto" and name not in available_devices():
        raise ServiceError(f"device {name!r} is not available on this machine "
                           f"(available: {', '.join(available_devices())})")
    return name


class ServiceError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def read_json(path: Path, default: Any = None, attempts: int = 20, wait: float = 0.01) -> Any:
    """The JSON content of ``path``, or ``default`` if it is missing or invalid.

    On Windows, opening a file at the moment another process replaces it (``replace_file``) fails with
    a PermissionError for a few milliseconds; that is retried, so a status file being rewritten is not
    mistaken for a missing one."""
    for attempt in range(attempts):
        try:
            with open(path, encoding="utf-8") as fh:
                return json.load(fh)
        except PermissionError:
            if attempt == attempts - 1:
                return default
            time.sleep(wait)
        except (OSError, ValueError):
            return default
    return default


_JSONL_CACHE: dict[str, tuple[int, int, list[dict]]] = {}  # path -> (inode, bytes parsed, rows)
_JSONL_LOCK = threading.Lock()


def read_jsonl(path: Path) -> list[dict]:
    """Rows of a JSON-lines file (``metrics.jsonl``). The pages poll these files every few seconds
    while a run appends one line per iteration: only the new complete lines are parsed. The returned
    list is a copy, the row dicts are shared and must not be modified."""
    key = str(path)
    try:
        st = os.stat(path)
    except OSError:
        with _JSONL_LOCK:
            _JSONL_CACHE.pop(key, None)
        return []
    with _JSONL_LOCK:
        inode, done, rows = _JSONL_CACHE.get(key, (st.st_ino, 0, []))
        if inode != st.st_ino or st.st_size < done:  # replaced or truncated: start again
            done, rows = 0, []
        if st.st_size > done:
            try:
                with open(path, "rb") as fh:
                    fh.seek(done)
                    data = fh.read()
            except OSError:
                return list(rows)
            end = data.rfind(b"\n") + 1  # a partially written last line is read next time
            rows = list(rows)
            for line in data[:end].splitlines():
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        pass
            done += end
            _JSONL_CACHE[key] = (st.st_ino, done, rows)
        return list(rows)


def tail_lines(path: Path, lines: int) -> list[str]:
    try:
        with open(path, "rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(0, size - 200 * lines))
            data = fh.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    return data.splitlines()[-lines:]


def training_process(status: dict):
    """The live process recorded in a run's status file, or None if it no longer exists.

    Guards against PID reuse (e.g. after a reboot): the process must have been created
    before the run wrote its start time."""
    pid = status.get("pid")
    if not pid or psutil is None:
        return None
    try:
        proc = psutil.Process(int(pid))
        if proc.status() == psutil.STATUS_ZOMBIE:
            return None
        started = status.get("started")
        if started is not None and proc.create_time() > float(started) + 2.0:
            return None
        return proc
    except (psutil.Error, ValueError, TypeError):
        return None


def pid_alive(status: dict) -> bool:
    if not status.get("pid"):
        return False
    if psutil is None:
        return True  # unknown without psutil: trust status.json
    return training_process(status) is not None


def console_errors(path: Path) -> list[str]:
    """The traceback (if any) printed to console.log by the most recent launch."""
    lines = tail_lines(path, 400)
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].startswith("=== "):  # header written at every launch
            lines = lines[i + 1:]
            break
    for i, ln in enumerate(lines):
        if ln.startswith("Traceback") or ln.startswith("error:"):
            return lines[i:]
    return []


def jsonable(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value
