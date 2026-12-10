"""Atomic file replacement that also works on Windows."""
from __future__ import annotations

import time
from pathlib import Path


def replace_file(tmp: Path, path: Path, attempts: int = 40, wait: float = 0.025) -> None:
    """Move ``tmp`` over ``path`` atomically.

    Windows refuses the replacement (PermissionError) while another process has ``path`` open, e.g.
    the window reading status.json at that moment; such conflicts last milliseconds, so retry for
    about a second before giving up. Other systems succeed on the first attempt.
    """
    for attempt in range(attempts):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == attempts - 1:
                tmp.unlink(missing_ok=True)
                raise
            time.sleep(wait)
