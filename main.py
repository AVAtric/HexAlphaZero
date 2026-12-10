"""Start HexAlphaZero from a source checkout (e.g. a PyCharm run configuration).

    python main.py                       # opens the GUI
    python main.py train --template hex7 # any command of the command line

Equivalent to ``python -m hexzero ...`` and to the ``hexalphazero`` executable.
"""
from hexzero.cli import main

if __name__ == "__main__":
    main()
