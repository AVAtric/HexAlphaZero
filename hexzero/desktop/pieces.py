"""Pictures of the stones and pieces on the boards.

``pieces/<name>.png`` (256 x 256, transparent around the piece) are made from the pictures in ``img/``
by ``packaging/make_pieces.py``: ``stone-red``, ``stone-blue``, ``stone-white``, ``stone-black`` and the
chess figures ``white-king`` ... ``black-pawn``. A board needs a picture of the square size, which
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

PIECE_DIR = Path(__file__).resolve().parent / "pieces"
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
class PieceImages:
    """Tk images of the pieces by name and diameter, cached (the boards redraw often). A picture that
    is missing or cannot be read gives ``None``: the board then draws a flat piece."""

    LIMIT = 160  # resizing the window creates new sizes: keep the most recent ones (12 chess pieces x 3 boards)

    def __init__(self, folder: Path = PIECE_DIR) -> None:
        self.folder = folder
        self._source: dict[str, np.ndarray | None] = {}
        self._cache: OrderedDict[tuple[str, int], tk.PhotoImage] = OrderedDict()
        self.available = True

    def names(self) -> list[str]:
        return sorted(p.stem for p in self.folder.glob("*.png"))

    def source(self, name: str) -> np.ndarray | None:
        if name not in self._source:
            try:
                self._source[name] = png_decode((self.folder / f"{name}.png").read_bytes())
            except (OSError, ValueError):
                self._source[name] = None
        return self._source[name]

    def extent(self, name: str) -> float:
        """Share of the picture's width or height the piece itself covers (its shadow and margin left
        out): boards size the pieces by what is seen, not by the picture. 1.0 if it cannot be read."""
        src = self.source(name)
        if src is None:
            return 1.0
        ys, xs = np.nonzero(src[..., 3] > 127)
        if not len(xs):
            return 1.0
        return max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1) / max(src.shape[:2])

    def set_extent(self, names) -> float:
        """The largest extent of a set of pieces: one scale for a whole set keeps a pawn smaller than
        its king."""
        return max((self.extent(n) for n in names), default=1.0)

    def get(self, master: tk.Misc, name: str, diameter: int) -> tk.PhotoImage | None:
        if not self.available or diameter < 4:
            return None
        key = (name, diameter)
        image = self._cache.get(key)
        if image is None:
            src = self.source(name)
            if src is None:
                return None
            try:
                data = base64.b64encode(png_encode(resample(src, diameter))).decode("ascii")
                image = tk.PhotoImage(master=master, data=data, format="png")
            except tk.TclError:
                self.available = False  # a Tk without PNG support
                return None
            self._cache[key] = image
            while len(self._cache) > self.LIMIT:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(key)
        return image


_PIECES: PieceImages | None = None


def pieces() -> PieceImages:
    global _PIECES
    if _PIECES is None:
        _PIECES = PieceImages()
    return _PIECES
