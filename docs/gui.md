[Documentation](README.md) - [Main README](../README.md)

# The GUI

```bash
python main.py                              # the application window (also: python -m hexzero, or the app)
python -m hexzero gui --root ~/hex-project  # the window for another project folder
```

The interface is a native desktop window built with Tkinter, part of Python (Tcl/Tk under a BSD-style
license): no web server, no browser, no web engine and nothing that needs the internet. It looks the
same on Windows, macOS and Linux and adapts to high-resolution screens. Searches, file scans and
matches run on background threads, so the window stays responsive; the visible page refreshes itself
every one or two seconds (runs, logs, jobs).

Closing the window ends the program completely. Training runs are separate processes: if one is
running, HexAlphaZero asks whether it should **keep training** in the background (open HexAlphaZero
again to watch or stop it), **stop after this iteration**, or **stop now**. Running matches and
tournaments end with the window. Unexpected errors are shown in a dialog and written to the log file
(**File > Show log files**; `~/Library/Application Support/HexAlphaZero/logs` on macOS,
`%APPDATA%\HexAlphaZero\logs` on Windows, `~/.config/HexAlphaZero/logs` on Linux); the window keeps
working. Ctrl+1 to Ctrl+7 switch pages, Ctrl+Q quits.

| Page | What you can do |
|---|---|
| **Overview** | A getting-started guide (plan your agent, train it, play against it) that shows the next step, all training runs with live status and progress, background jobs, and every network (checkpoint) in the project. |
| **Templates** | All training templates with the estimated training time on this computer, checks with one-click fixes, and their settings. Create templates with the **wizard** or **from scratch**, copy, edit (form with an explanation for every value, or the TOML file) and delete them. Base templates are read-only; a template used by a running run cannot be deleted. The panel "What the software has learned" lists the findings from past runs with their evidence, the switch for automatic adaptation and the change history with **Revert**. See [Templates](templates-and-learning.md). |
| **Training** | Start a run from a template: in simple mode set only the number of iterations and the device, in expert mode also board size, network size, simulations, games per iteration, workers and free `section.key=value` overrides. Resume a run with more iterations (it continues with its own stored settings; the form fields override them); monitor it live: phase and how long it has been running, ETA, losses, evaluation scores, game length, first-player win rate, speed, learning rate, and the log (including the error of a failed launch). **Stop after iteration** finishes the current iteration and saves; **Stop now** ends the process and all its self-play workers at once (resume continues from the last checkpoint). **Switch device** moves a running run to another device (for example from the Apple GPU `mps` to `cpu`): it finishes the current iteration and resumes on the new device (keep the GUI open until then). A run whose process disappeared (crash, `kill -9`, reboot) is shown as **interrupted**. A summary in plain words says how strong the agent is so far, and **Play against it** opens the game against its best network. **Free space** removes what a finished or stopped run no longer needs, **Delete** removes the run (both ask first). |
| **Play** | Play X or O against any network, the rollout MCTS or a random player, on any board size from 3x3 to 19x19 (a network plays the size it was trained on; for other sizes the GUI picks a fitting network or the rollout MCTS); human vs human with engine support; or watch two agents play each other. Mode, agents and simulations can be changed in the middle of a game, e.g. to let two agents finish a game you started. Optional analysis overlay: search heatmap, the expected continuation as numbered ghost stones, win-probability bar and graph, top moves with visits, prior and value. Undo, hint and save. In expert mode the **control room** shows how the AI decides (see below). |
| **Arena** | Simulate matches between any two players (with separate simulation budgets), or a round-robin tournament with Bradley-Terry/Elo ratings. Every opening is played with both colours. |
| **Game review** | Replay any stored game (your games, matches, tournaments, and the self-play and evaluation games that training stores each iteration) with keyboard control. A network can analyse each position, or the whole game to draw the win-probability graph and list the biggest mistakes. |
| **Analysis** | Opening statistics from self-play (first-move frequency and win rate per cell), game-length trend, the network's opening policy across checkpoints (how its preferences evolved), and a position explorer: set up any position and see policy, search visits and move values. |

**Expert mode** (switch at the bottom of the sidebar) shows the advanced training settings and the
control room on the Play page. Without it the pages show only what is needed to create, train and play
an agent. The control room, inspired by the screens of a match-room for a Go-playing AI, shows for every
position the AI searches:

- its *intuition*, the move probabilities of the network alone, next to the moves the *search* settled on;
- the win chance after the search and from the network alone, the search speed and the size and depth of the search tree;
- how its opinion (win chance and best move) developed while it searched, including when it changed its mind;
- the lines it considered: the most searched candidate moves with the continuation it expects after each.

The **Play / analysis device** selector at the bottom of the sidebar chooses where Play, Game review,
Analysis and Arena run their networks: `cpu` (default, lowest latency for small networks), `mps` or `cuda`.
Only the devices this machine has are offered.

Runs started from the command line appear in the GUI as well, and can be stopped from it.

## Settings

**File > Settings...** (Ctrl+, ; also the **Settings** button at the bottom of the sidebar) keeps
your choices for every project:

| Setting | What it does |
|---|---|
| Text size | Small, normal, large or larger text in the whole window (applies after a restart). |
| Expert mode | Every training setting and the control room. |
| Device, simulations, analysis | Where Play, Game review, Analysis and Arena run their networks, how long the agent thinks per move in Play, and whether Play shows what the agent thinks. |
| When I close the window | Ask, keep training in the background, stop after the current iteration, or stop at once. |
| Learning | Whether the software may improve your adaptive templates automatically (see [Templates and learning](templates-and-learning.md)). |
| Disk space | Shows how much the training runs of this project use and frees space of all runs that are not training. |

The settings are stored in `settings.json` of the configuration folder (the folder above the `logs`
folder named above).

## Disk space

Training stores a lot: a checkpoint per iteration, the replay buffer (often the largest file) and the
self-play and evaluation games of every iteration. **Free space** (Training page, or for all runs in the
Settings) removes, for runs that are not training:

- the replay buffer (a resumed run fills it again with new games);
- old checkpoints `iter_XXXX.pt`, except the milestones (every 10th iteration by default);
- stored games except those of the last 10 iterations.

`best.pt`, `latest.pt`, the metrics, the log and the settings are always kept, so the run can still be
played against, analysed and resumed. **Delete** removes a run completely. The same is available on the
[command line](command-line.md) (`runs`, `clean`, `delete`).

