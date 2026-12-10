"""``python -m hexzero``: the command line; without a command the GUI opens."""
from hexzero.cli import main

if __name__ == "__main__":  # the guard matters: spawned worker processes import this module
    main()
