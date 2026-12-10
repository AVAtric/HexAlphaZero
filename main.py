"""Entry point kept for convenience (e.g. PyCharm run configurations).

    python main.py train --template hex7
    python main.py play runs/hex7/checkpoints/best.pt

Equivalent to ``python -m hexzero ...``.
"""
import sys

from hexzero.cli import main

if __name__ == "__main__":
    main(sys.argv[1:] or ["train", "--template", "hex7"])
