[Documentation](README.md) - [Main README](../README.md)

# Command line

Everything the window does is also available on the command line. From a source installation run
`python -m hexzero <command>` (or `hexalphazero <command>` after `pip install -e .`); with the downloaded
application use the program itself:

```bash
./HexAlphaZero/HexAlphaZero <command>                        # Linux
hexalphazero-cli.exe <command>                               # Windows (next to HexAlphaZero.exe)
HexAlphaZero.app/Contents/MacOS/HexAlphaZero <command>       # macOS
```

Without a command the window opens. `<command> --help` lists all options of a command.

## The project folder

Runs, templates and saved games live in a project folder. Every command uses the same folder as the
window: `--root <folder>` if given, else the environment variable `HEXALPHAZERO_HOME`, else the current
folder if it is a project folder, else `HexAlphaZero` in your home folder.

## Commands

| Command | What it does |
|---|---|
| `gui [--root FOLDER]` | Opens the window (the default). |
| `train --template NAME` | Trains with a base or own template (`templates` lists them). |
| `train --config FILE.toml` | Trains with any TOML file. |
| `train --set run_name=hex7 --resume` | Continues a stopped run with its stored settings. |
| `runs` | Lists the training runs: state, iterations, board size, size on disk and how much can be freed. |
| `stop RUN [--now]` | Stops a run after its current iteration, or at once with `--now` (resume continues from the last checkpoint). |
| `clean RUN... \| --all` | Frees disk space of runs that are not training; keeps `best.pt`, `latest.pt` and the metrics (see [Disk space](gui.md#disk-space)). |
| `delete RUN... --yes` | Deletes runs with all their files (refused while a run trains). |
| `templates` | Lists the templates with the estimated training time on this computer. |
| `insights` | Shows what the software has learned from past runs. |
| `play CHECKPOINT [--human first\|second\|none] [--sims N]` | Plays in the terminal. |
| `arena A B [--games N] [--sims N] [--sims-b N]` | Matches two players: checkpoint paths, `rollout` or `random`. |
| `plot RUN_FOLDER` | Draws the metrics of a run into `metrics.png` (needs matplotlib). |
| `--version` | Prints the version. |

Examples:

```bash
python -m hexzero templates                                  # templates with time estimates
python -m hexzero train --template smoke                     # 1-minute pipeline check
python -m hexzero train --template hex7                      # real run (7x7)
python -m hexzero train --set run_name=hex7 --resume         # continue after a stop
python -m hexzero runs                                       # what is there and how large
python -m hexzero clean --all                                # free disk space
python -m hexzero play runs/hex7/checkpoints/best.pt --human first
python -m hexzero arena runs/hex7/checkpoints/best.pt rollout --games 40 --sims 200
python -m hexzero plot runs/hex7                             # -> runs/hex7/metrics.png
```

## Changing settings

Any setting of a template can be overridden with `--set section.key=value`, for example
`--set mcts.num_simulations=400 --set run_name=exp2`. The most used keys are listed in
[Templates and learning](templates-and-learning.md); every key is explained in the template editor of
the window.

To stop a run cleanly without HexAlphaZero, create an empty file named `STOP` in its run folder: it
stops after the current iteration.

## Training on a server

On a computer without a desktop, train on the command line (for example inside `tmux`) and copy the
run folder to your own computer to look at it in the window, or use `ssh -X` to show the window
remotely.
