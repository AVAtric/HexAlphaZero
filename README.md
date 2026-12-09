<p align="center">
  <img src="img/banner.jpeg" alt="HexAlphaZero: AlphaZero reinforcement learning for Hex" width="100%">
</p>

# HexAlphaZero

**AlphaZero reinforcement learning for the board game [Hex](https://en.wikipedia.org/wiki/Hex_(board_game)).**
The agent learns Hex purely from self-play: no human games, no hand-crafted rewards. A neural
network guides a Monte-Carlo tree search, the search produces better moves than the network
alone, and the network is trained to predict those moves and the game results. A web GUI lets you
train, watch, play against and analyse the agent.

[![Python 3.11-3.14](https://img.shields.io/badge/python-3.11--3.14-blue)](#installation)
[![License: PolyForm Noncommercial](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-orange)](LICENSE.md)
[![Platforms](https://img.shields.io/badge/platform-macOS%20%7C%20Linux%20%7C%20Windows-lightgrey)](#installation)

- **Contents**: [Features](#features) - [Installation](#installation) - [Quick start](#quick-start) -
  [GUI](#the-gui) - [Command line](#command-line) - [Configuration](#configuration) -
  [How it works](#how-it-works) - [Troubleshooting](#troubleshooting) - [License](#license)

## Features

- Complete AlphaZero loop: self-play, replay buffer, training, evaluation against the previous best
  network and a fixed MCTS baseline (Elo).
- Residual network with squeeze-excitation that works on any board size; batched PUCT search with
  virtual loss, tree reuse and playout-cap randomisation; parallel self-play worker processes.
- Web GUI: start/stop/resume training and switch it between devices, play against the agent,
  arena matches and tournaments, game replay with mistake detection, opening statistics and a
  position explorer.
- Runs on macOS (Apple Silicon, GPU via `mps`), Linux and Windows (NVIDIA GPU via `cuda`, or CPU).
- A pretrained 7x7 network to play with right away.

## Installation

### Requirements

| | |
|---|---|
| Python | **3.13 recommended** (3.11 to 3.14 work). The commands below pin 3.13 on purpose: a bare `python3 -m venv` uses whatever version happens to be installed. To use another supported version, replace `3.13` in the commands. |
| OS | macOS 14 (Sonoma) or newer on Apple Silicon, Linux (x86-64 or ARM64), Windows 10/11 (x86-64). Current PyTorch has no builds for Intel Macs, older macOS versions or Windows on ARM. |
| Hardware | Any modern CPU is enough for the 5x5 and 7x7 configs. An Apple Silicon or NVIDIA GPU speeds up training of larger networks (9x9, 11x11). |
| Disk | About 2 GB for PyTorch and the other packages |
| Tools | [git](https://git-scm.com/downloads) (or download the ZIP from GitHub) |

### 1. Get the code

```bash
git clone https://github.com/AVAtric/HexAlphaZero.git
cd HexAlphaZero
```

All further commands are run from this folder.

### 2. Create an environment with Python 3.13

Pick **one** of the options. Conda (Miniforge) is the easiest way to get an exact Python version on
every operating system.

<details open>
<summary><b>Option A: conda / Miniforge (macOS, Linux, Windows)</b></summary>

Install [Miniforge](https://github.com/conda-forge/miniforge) (or use an existing Anaconda/Miniconda), then:

```bash
conda create -n hexalphazero python=3.13 -y
conda activate hexalphazero
```

On Windows run this in the "Miniforge Prompt". Install the packages with `pip` (next step), not
`conda install`: the versions in `requirements.txt` are the official PyPI builds.
</details>

<details>
<summary><b>Option B: venv on macOS</b></summary>

Install Python 3.13 from [python.org](https://www.python.org/downloads/macos/) or with Homebrew
(`brew install python@3.13`), then:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
```
</details>

<details>
<summary><b>Option B: venv on Linux</b></summary>

Install Python 3.13 and its `venv` module with your package manager, for example:

```bash
sudo dnf install python3.13                   # Fedora
sudo apt install python3.13 python3.13-venv   # Debian/Ubuntu releases that ship 3.13
```

Ubuntu 24.04 ships Python 3.12, which also works: install `python3.12-venv` and use `python3.12`
below, or use option A or C to get 3.13. Then:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
```
</details>

<details>
<summary><b>Option B: venv on Windows (PowerShell)</b></summary>

Install Python 3.13 from [python.org](https://www.python.org/downloads/windows/) (it includes the
`py` launcher), then:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell refuses to run the activation script, allow it once for your user:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
</details>

<details>
<summary><b>Option C: uv (macOS, Linux, Windows)</b></summary>

[uv](https://docs.astral.sh/uv/) downloads the requested Python version by itself:

```bash
uv venv --python 3.13 .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

In step 3 use `uv pip install -r requirements.txt` instead of `python -m pip install ...`.
</details>

Check that the environment is active and uses the right version:

```bash
python --version                 # Python 3.13.x
```

### 3. Install the packages

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

This installs current versions of PyTorch, NumPy, FastAPI, uvicorn, psutil, matplotlib, pytest
and httpx2 (see [`requirements.txt`](requirements.txt)).

**GPU support**

- **Apple Silicon (M1 and newer):** nothing to do; PyTorch uses the GPU through `mps`.
- **NVIDIA on Linux:** the default PyTorch wheels from PyPI include CUDA support; you only need a
  recent NVIDIA driver.
- **NVIDIA on Windows:** the default PyTorch wheel is CPU-only. Install the CUDA build with the command
  from the [PyTorch "Get Started" page](https://pytorch.org/get-started/locally/) (select pip,
  Windows, CUDA), then run `python -m pip install -r requirements.txt` again.

Optional: `python -m pip install -e .` additionally installs a `hexzero` command
(`hexzero gui` instead of `python -m hexzero gui`). `python -m pip install tensorboard` enables
TensorBoard logs of the training metrics.

### 4. Verify the installation

```bash
python -c "import torch; print(torch.__version__, 'cuda:', torch.cuda.is_available(), 'mps:', torch.backends.mps.is_available())"
python -m pytest                 # about 20 s; all tests should pass
```

## Quick start

1. **Open the GUI** and play against the pretrained network:

   ```bash
   python -m hexzero gui
   ```

   Your browser opens `http://localhost:8765`. Go to **Play**, choose `pretrained/hex7_iter25` as the
   agent and click the board. `pretrained/hex7_iter25.pt` is a 7x7 network after 25 iterations (~22 min
   on an 8-core CPU). It beats an MCTS with 400 random-rollout simulations 40-0 while using only 100
   simulations itself, but it is still weak by human standards.

2. **Check the training pipeline** (about one minute): on the **Training** page pick the template
   `smoke` and press **Start training**, or on the command line:

   ```bash
   python -m hexzero train --config configs/smoke.toml
   ```

3. **Train a real 7x7 agent** (template `hex7`, 150 iterations, roughly 2 to 3 hours on an 8-core CPU):

   ```bash
   python -m hexzero train --config configs/hex7.toml
   ```

   Stop it at any time (GUI: **Stop after iteration**, terminal: Ctrl+C) and continue later with
   **Resume** in the GUI or `python -m hexzero train --set run_name=hex7 --resume`.

On a Mac, `device = "auto"` trains on the Apple GPU (`mps`) while self-play runs on CPU worker
processes (for small networks this is much faster than self-play on `mps`). To run everything on the
CPU instead, add `--set device=cpu` or choose `cpu` in the GUI.

## The GUI

```bash
python -m hexzero gui
```

This starts a local web server and opens `http://localhost:8765` in the browser. It works
the same on Windows, macOS and Linux and needs no internet connection. Stop it with Ctrl+C;
training runs started from the GUI keep running in their own process.

| Page | What you can do |
|---|---|
| **Overview** | All training runs with live status and progress, background jobs, and every network (checkpoint) in the project. |
| **Training** | Start a run from a config template (board size, network size, simulations, games per iteration, workers, device, free `section.key=value` overrides); resume a run with more iterations (it continues with its own stored settings; the form fields override them); monitor it live: phase and how long it has been running, ETA, losses, evaluation scores, game length, first-player win rate, speed, learning rate, and the log (including the error of a failed launch). **Stop after iteration** finishes the current iteration and saves; **Kill** ends the process and all its self-play workers at once (resume continues from the last checkpoint). **Switch device** moves a running run to another device (for example from the Apple GPU `mps` to `cpu`): it finishes the current iteration and resumes on the new device (keep the GUI open until then). A run whose process disappeared (crash, `kill -9`, reboot) is shown as **interrupted**. |
| **Play** | Play X or O against any network, the rollout MCTS or a random player, on any board size from 3x3 to 19x19 (a network plays the size it was trained on; for other sizes the GUI picks a fitting network or the rollout MCTS); human vs human with engine support; or watch two agents play each other. Mode, agents and simulations can be changed in the middle of a game, e.g. to let two agents finish a game you started. Optional analysis overlay: search heatmap, the expected continuation as numbered ghost stones, win-probability bar and graph, top moves with visits, prior and value. Undo, hint and save. |
| **Arena** | Simulate matches between any two players (with separate simulation budgets), or a round-robin tournament with Bradley-Terry/Elo ratings. Every opening is played with both colours. |
| **Game review** | Replay any stored game (your games, matches, tournaments, and the self-play and evaluation games that training stores each iteration) with keyboard control. A network can analyse each position, or the whole game to draw the win-probability graph and list the biggest mistakes. |
| **Analysis** | Opening statistics from self-play (first-move frequency and win rate per cell), game-length trend, the network's opening policy across checkpoints (how its preferences evolved), and a position explorer: set up any position and see policy, search visits and move values. |

The **Play / analysis device** selector at the bottom of the sidebar chooses where Play, Game review,
Analysis and Arena run their networks: `cpu` (default, lowest latency for small networks), `mps` or `cuda`.
Devices this machine does not have are disabled. The GUI works in Chrome, Safari and Firefox.

`--host 0.0.0.0` makes the GUI reachable from other machines (for example to watch a run on
another computer). Anyone who can reach the port can then start and stop training, so only do
this on a trusted network. Other options: `--port`, `--no-browser`, `--root <project dir>`.

Runs started from the command line appear in the GUI as well, and can be stopped from it.
Runs started with a HexAlphaZero version older than the GUI are shown as "active" and can only
be monitored; stop them in their terminal and resume them to get full control.

## Command line

Run these inside the activated environment, from the project folder. `python -m hexzero <command> --help`
lists all options of a command.

```bash
python -m hexzero train --config configs/smoke.toml          # 1-minute pipeline check
python -m hexzero train --config configs/hex7.toml           # real run (7x7)
python -m hexzero train --set run_name=hex7 --resume        # continue after a stop (stored settings)
python -m hexzero play runs/hex7/checkpoints/best.pt --human first
python -m hexzero arena runs/hex7/checkpoints/best.pt rollout --games 40 --sims 200
python -m hexzero arena runs/hex7/checkpoints/best.pt random --games 40   # sanity check
python -m hexzero plot runs/hex7                             # -> runs/hex7/metrics.png
python -m hexzero gui                                        # graphical interface
python -m pytest
```

Any config value can be overridden from the command line with
`--set section.key=value`, for example `--set mcts.num_simulations=400 --set run_name=exp2`.

## Configuration

A run is described by a TOML file in [`configs/`](configs) plus optional overrides:

| Config | Board | Network | Meant for |
|---|---|---|---|
| `smoke.toml` | 5x5 | 2 blocks x 16 channels | one-minute check that everything works |
| `hex7.toml` | 7x7 | 5 x 48 | a real run on a multi-core CPU (about one minute per iteration on 8 cores) |
| `hex9.toml` | 9x9 | 8 x 64 | a GPU |
| `hex11.toml` | 11x11 | 10 x 96 | a GPU and many hours |

Any value can be overridden with `--set section.key=value` (or the "Extra overrides" field in the GUI).
Frequently used keys:

| Key | Meaning |
|---|---|
| `run_name`, `runs_dir` | where the run is stored (`runs/<run_name>/`) |
| `device` | `auto`, `cpu`, `mps` or `cuda` (training; self-play uses CPU workers unless on CUDA) |
| `train.iterations` | number of self-play/training iterations |
| `mcts.num_simulations` | search budget per move in self-play |
| `selfplay.games_per_iteration` | self-play games per iteration |
| `selfplay.num_workers` | self-play processes (`-1` = automatic, `0` = in-process) |
| `eval.every` | evaluate every N iterations (`0` disables) |

All keys with their defaults are in [`hexzero/config.py`](hexzero/config.py).

## How it works

```
 ┌─────────────┐  samples   ┌───────────────┐  batches  ┌──────────┐
 │  self-play  │──────────▶│ replay buffer │──────────▶│ trainer  │
 │ (MCTS + net)│            └───────────────┘           └────┬─────┘
 └──────▲──────┘                                             │ new weights
        │            ┌──────────────────────────┐            │
        └────────────│ arena: vs best, vs MCTS  │◀───────────┘
                     │ rollout baseline (Elo)   │
                     └──────────────────────────┘
```

| Module | Purpose |
|---|---|
| `hexzero/game.py` | Fast engine: flat board, flood-fill win check from the last stone, canonical (player-to-move) encoding via transpose + colour swap, 180° augmentation. Cross-checked against `hex_engine.py` in the tests. |
| `hexzero/network.py` | Fully convolutional residual network with squeeze-excitation (global pooling). The policy head gives one logit per cell and the value head uses mean+max pooling → tanh. It works for any board size. |
| `hexzero/mcts.py` | PUCT with the AlphaZero `c_puct(N)` schedule, FPU reduction, root Dirichlet noise, virtual loss, tree reuse, and `batched_search`, which serves leaves of many trees with one network call. |
| `hexzero/evaluator.py` | Batched NN evaluator with an LRU transposition cache; uniform and random-rollout evaluators (baseline). |
| `hexzero/selfplay.py` | Lock-step self-play of many games, playout-cap randomisation (KataGo), optional pool of worker processes. |
| `hexzero/replay_buffer.py` | Ring buffer (int8 planes) with augmentation and on-disk persistence. |
| `hexzero/trainer.py` | Soft-target policy cross-entropy (illegal moves masked) + value MSE; AdamW/SGD, warm-up + cosine LR, gradient clipping, bf16 autocast on CUDA. |
| `hexzero/arena.py` | Batched matches; each random opening is played with both colours; Elo with 95 % CI. |
| `hexzero/pipeline.py` | Training loop, checkpoints (`latest`, `best`, rolling `iter_*` plus milestones every 10 iterations), resume, graceful stop, live `status.json`, stored self-play/evaluation games, optional AlphaGo-Zero gating, JSONL/TensorBoard metrics. |
| `hexzero/agent.py` | Playing agent with analysis (win probability, top moves, PV), plus an adapter for `HexPosition.human_vs_machine`. |
| `hexzero/gui/` | FastAPI backend (`server.py` routes, `services.py`: run discovery, training processes, analysis, match/tournament jobs) and a dependency-free frontend in `static/` (SVG hex board, SVG charts). |

### Conventions

Player `+1` (X, "white") moves first and connects left–right. Player `-1` (O, "black")
connects top–bottom. This matches `hex_engine.py`. Moves are written as column letter +
row number (`C4`).

### Using a trained agent with the original engine

```python
from hex_engine import HexPosition
from hexzero.agent import AlphaZeroAgent

agent = AlphaZeroAgent.from_checkpoint("runs/hex7/checkpoints/best.pt", simulations=400)
HexPosition(7).human_vs_machine(human_player=1, machine=agent.as_engine_machine())
```

## Performance notes

* On CPU, small networks are latency-bound. `selfplay.num_workers = -1` (default) runs
  several single-threaded self-play processes, which was about 4× faster than one
  multi-threaded process on an 8-core machine. On a CUDA GPU it batches in-process
  instead. On Apple Silicon (MPS) self-play also uses CPU workers; training uses MPS.
* `configs/hex7.toml` gives roughly one iteration per minute on an 8-core CPU.
  `hex9`/`hex11` are meant for a GPU.

## Outputs of a run (`runs/<run_name>/`)

`config.json`, `train.log`, `metrics.jsonl`, `status.json` (live state), `tensorboard/` (if
installed), `replay_buffer.npz`, `checkpoints/{latest,best,iter_XXXX}.pt`,
`games/{selfplay,eval}_iter_XXXX.json` (stored games for review).

To stop a run cleanly from anywhere, create an empty file named `STOP` in its run directory:
it stops after the current iteration. Games saved from the GUI go to `saved_games/`.

## Troubleshooting

| Problem | Solution |
|---|---|
| `python` is an old version or packages are missing | The environment is not active: run `conda activate hexalphazero` or `source .venv/bin/activate` (Windows: `.venv\Scripts\Activate.ps1`) and check `python --version`. |
| `error: ... already contains a run` | The run name exists. Resume it (`--resume`) or choose another `run_name`. |
| The GUI does not start: "address already in use" | Another program (or a second GUI) uses port 8765: `python -m hexzero gui --port 8766`. |
| Training is slow or unstable on `mps` | Choose `cpu` in the GUI (**Switch device** for a running run) or add `--set device=cpu`. |
| Using a Linux server without a desktop | Start the GUI with `python -m hexzero gui --no-browser` and forward the port: `ssh -L 8765:localhost:8765 user@server`, then open `http://localhost:8765` locally. |
| The GUI shows an old version after an update | Reload the page without the cache (Ctrl+Shift+R, on macOS Cmd+Shift+R). |

## Updating

```bash
git pull
python -m pip install --upgrade -r requirements.txt
```

Restart the GUI afterwards. Training runs and checkpoints are kept.

## License

HexAlphaZero is licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE.md).
You may use, study, modify and share it for any **noncommercial** purpose: personal use,
research, education, hobby projects, and use by charities, schools, universities and public
institutions. **Commercial use, including selling the software or a product built on it, is not
permitted.** For commercial licensing, contact the copyright holder.

A noncommercial license is "source available" rather than "open source" in the OSI sense,
since open-source licenses must also allow commercial use.
