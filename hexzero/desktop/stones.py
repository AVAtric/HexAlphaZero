"""Stone pictures of the board.

``stones/red.png`` and ``stones/blue.png`` (256 x 256, transparent outside the stone) are cut from the
photos in ``img/`` by ``packaging/make_stones.py``. The board needs a stone of the cell size, which
changes with the window, so the picture is scaled here with NumPy (area averaging on premultiplied
alpha) and handed to Tk as a PNG. Only the standard library and NumPy are used: no Pillow.
"""
from __future__ import annotations

import base64
import struct
import tkinter as tk
import zlib
from collections import OrderedDict
from pathlib import Path

import numpy as np

STONE_DIR = Path(__file__).resolve().parent / "stones"
FILES = {1: "red.png", -1: "blue.png"}
_SIGNATURE = b"\x89PNG\r\n\x1a\n"


# ---------------------------------------------------------------- PNG (8-bit RGBA, unfiltered)
def png_encode(rgba: np.ndarray) -> bytes:
    """PNG bytes of an (h, w, 4) uint8 image (every row unfiltered: small images, fast enough)."""
    h, w, _ = rgba.shape
    raw = np.concatenate([np.zeros((h, 1), np.uint8), rgba.reshape(h, w * 4)], axis=1).tobytes()

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    return _SIGNATURE + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")


def png_decode(data: bytes) -> np.ndarray:
    """The image of a PNG written by :func:`png_encode` (8-bit RGBA, unfiltered rows)."""
    if not data.startswith(_SIGNATURE):
        raise ValueError("not a PNG file")
    pos, idat, size = len(_SIGNATURE), b"", None
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        kind, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + length]
        if kind == b"IHDR":
            w, h, depth, colour, _, _, interlace = struct.unpack(">IIBBBBB", body)
            if (depth, colour, interlace) != (8, 6, 0):
                raise ValueError("only 8-bit RGBA PNG files without interlacing are supported")
            size = (h, w)
        elif kind == b"IDAT":
            idat += body
        pos += 12 + length
    if size is None:
        raise ValueError("PNG file without header")
    h, w = size
    rows = np.frombuffer(zlib.decompress(idat), np.uint8).reshape(h, 1 + 4 * w)
    if rows[:, 0].any():
        raise ValueError("filtered PNG rows are not supported: write the file with png_encode")
    return rows[:, 1:].reshape(h, w, 4).copy()


# ---------------------------------------------------------------- scaling
def _weights(src: int, dst: int) -> np.ndarray:
    """(dst, src) matrix: each target pixel averages the source pixels it covers (area resampling)."""
    edges = np.linspace(0, src, dst + 1)
    m = np.zeros((dst, src))
    for i in range(dst):
        lo, hi = edges[i], edges[i + 1]
        for j in range(int(lo), min(src, int(np.ceil(hi)))):
            m[i, j] = min(hi, j + 1) - max(lo, j)
    return m / m.sum(axis=1, keepdims=True)


def resample(rgba: np.ndarray, size: int) -> np.ndarray:
    """Scale a square RGBA image down to ``size`` x ``size`` without fringes at transparent edges."""
    img = rgba.astype(np.float64) / 255.0
    alpha = img[..., 3:4]
    pre = np.concatenate([img[..., :3] * alpha, alpha], axis=2)  # premultiplied
    wy, wx = _weights(rgba.shape[0], size), _weights(rgba.shape[1], size)
    out = np.einsum("ij,jkc->ikc", wy, pre)
    out = np.einsum("lk,ikc->ilc", wx, out)
    a = out[..., 3:4]
    rgb = np.where(a > 1e-6, out[..., :3] / np.maximum(a, 1e-6), 0.0)
    return (np.clip(np.concatenate([rgb, a], axis=2), 0, 1) * 255 + 0.5).astype(np.uint8)


# ---------------------------------------------------------------- Tk images
class StoneImages:
    """Tk images of the stones by player and diameter, cached (the board redraws often)."""

    LIMIT = 24  # resizing the window creates new sizes: keep the most recent ones

    def __init__(self) -> None:
        self._source: dict[int, np.ndarray] = {}
        self._cache: OrderedDict[tuple[int, int], tk.PhotoImage] = OrderedDict()
        self.available = True
        try:
            for player, name in FILES.items():
                self._source[player] = png_decode((STONE_DIR / name).read_bytes())
        except (OSError, ValueError):
            self.available = False  # the board falls back to flat stones

    def get(self, master: tk.Misc, player: int, diameter: int) -> tk.PhotoImage | None:
        if not self.available or diameter < 4:
            return None
        key = (player, diameter)
        image = self._cache.get(key)
        if image is None:
            try:
                data = base64.b64encode(png_encode(resample(self._source[player], diameter))).decode("ascii")
                image = tk.PhotoImage(master=master, data=data, format="png")
            except tk.TclError:
                self.available = False
                return None
            self._cache[key] = image
            while len(self._cache) > self.LIMIT:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(key)
        return image


_STONES: StoneImages | None = None


def stones() -> StoneImages:
    global _STONES
    if _STONES is None:
        _STONES = StoneImages()
    return _STONES
