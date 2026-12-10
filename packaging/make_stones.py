"""Cut the board stones out of the photos img/red.png and img/blue.png.

    python packaging/make_stones.py

Finds the coloured stone in each photo, crops it to a square, makes everything outside the stone
transparent (background and drop shadow) and writes hexzero/desktop/stones/{red,blue}.png at 256 x 256.
Run it again after replacing a photo. Needs a Tk with PNG support (Tk 8.6 or newer) and NumPy.
"""
from __future__ import annotations

import sys
import tkinter as tk
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from hexzero.desktop.stones import FILES, STONE_DIR, png_encode, resample  # noqa: E402

SIZE = 256
SUPERSAMPLE = 4  # the stone is cut at 4x the target size, then averaged down: smooth edge
INSET = 0.985    # the outermost rim of the photo blends into the background: cut just inside it


def load(root: tk.Tk, path: Path) -> np.ndarray:
    """RGB pixels of a photo, read through Tk (no Pillow needed)."""
    image = tk.PhotoImage(master=root, file=str(path))
    rows = root.tk.splitlist(root.tk.call(image, "data"))
    pixels = [[int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16)]
              for row in rows for c in root.tk.splitlist(row)]
    return np.array(pixels, np.uint8).reshape(image.height(), image.width(), 3)


def cut(rgb: np.ndarray, player: int) -> np.ndarray:
    img = rgb.astype(np.int32)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    mask = (r - np.maximum(g, b) > 40) if player == 1 else (b - r > 40)  # the grey background has r = g = b
    ys, xs = np.nonzero(mask)
    if len(xs) < 1000:
        raise SystemExit("no stone found in the photo")
    x0, x1 = np.percentile(xs, [0.1, 99.9])
    y0, y1 = np.percentile(ys, [0.1, 99.9])
    cx, cy, radius = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0 + y1 - y0) / 4 * INSET
    n = SIZE * SUPERSAMPLE
    # sample the photo on an n x n grid over the stone (bilinear)
    grid = (np.arange(n) + 0.5) / n * 2 - 1
    gx, gy = np.meshgrid(cx + grid * radius, cy + grid * radius)
    x = np.clip(gx, 0, rgb.shape[1] - 1.001)
    y = np.clip(gy, 0, rgb.shape[0] - 1.001)
    xi, yi = x.astype(int), y.astype(int)
    fx, fy = (x - xi)[..., None], (y - yi)[..., None]
    colour = (img[yi, xi] * (1 - fx) * (1 - fy) + img[yi, xi + 1] * fx * (1 - fy)
              + img[yi + 1, xi] * (1 - fx) * fy + img[yi + 1, xi + 1] * fx * fy)
    inside = (np.hypot(*np.meshgrid(grid, grid)) <= 1.0)[..., None]
    rgba = np.concatenate([colour, inside * 255.0], axis=2)
    return resample(np.clip(rgba + 0.5, 0, 255).astype(np.uint8), SIZE)


def main() -> None:
    root = tk.Tk()
    root.withdraw()
    STONE_DIR.mkdir(exist_ok=True)
    for player, name in FILES.items():
        out = cut(load(root, ROOT / "img" / name), player)
        (STONE_DIR / name).write_bytes(png_encode(out))
        print(f"wrote {STONE_DIR / name} ({(STONE_DIR / name).stat().st_size // 1024} KB)")
    root.destroy()


if __name__ == "__main__":
    main()
