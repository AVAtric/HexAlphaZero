"""Make the board pictures of the window from the pictures in ``img/``.

    python packaging/make_pieces.py          # needs Pillow (pip install pillow); the window does not

``img/stones/<colour>.png`` (round stones) and ``img/figures/<white|black>/<piece>.png`` (chess figures)
are transparent 1024 x 1024 pictures. Each is scaled to 256 x 256 and written as
``hexzero/desktop/pieces/stone-<colour>.png`` and ``.../<white|black>-<piece>.png`` in the simple PNG
form the window reads without Pillow. Run it again after replacing a picture; the window picks the
pictures by these names (see ``Look.pieces`` of each game in ``hexzero/games``).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from hexzero.desktop.pieces import PIECE_DIR, png_encode, resample  # noqa: E402

SIZE = 256
HAZE = 16


def sources() -> dict[str, Path]:
    out = {f"stone-{p.stem}": p for p in sorted((ROOT / "img" / "stones").glob("*.png"))}
    for colour in ("white", "black"):
        out.update({f"{colour}-{p.stem}": p for p in sorted((ROOT / "img" / "figures" / colour).glob("*.png"))})
    return out


def convert(path: Path) -> np.ndarray:
    image = Image.open(path).convert("RGBA")
    side = max(image.size)
    square = Image.new("RGBA", (side, side), (0, 0, 0, 0))  # keep the framing of the picture
    square.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
    rgba = np.array(square, dtype=np.uint8)
    rgba[rgba[..., 3] < HAZE, 3] = 0  # faint haze around the pictures (alpha < 16) would tint the board
    return resample(rgba, SIZE)


def main() -> None:
    PIECE_DIR.mkdir(exist_ok=True)
    for name, path in sources().items():
        target = PIECE_DIR / f"{name}.png"
        target.write_bytes(png_encode(convert(path)))
        print(f"wrote {target.relative_to(ROOT)} ({target.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
