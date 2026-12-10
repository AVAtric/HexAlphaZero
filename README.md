<p align="center">
  <img src="img/banner.jpeg" alt="HexAlphaZero: AlphaZero reinforcement learning for Hex" width="100%">
</p>

# HexAlphaZero

**AlphaZero reinforcement learning for the board game [Hex](https://en.wikipedia.org/wiki/Hex_(board_game)).**
The agent learns Hex purely from self-play: no human games, no hand-crafted rewards. A neural
network guides a Monte-Carlo tree search, the search produces better moves than the network
alone, and the network is trained to predict those moves and the game results. A desktop application lets
you train, watch, play against and analyse the agent; every feature is also available on the command line.

[![Python 3.14](https://img.shields.io/badge/python-3.14-blue)](#installation-from-source)
[![License: AGPL-3.0 or commercial](https://img.shields.io/badge/license-AGPL--3.0%20%7C%20commercial-blue)](LICENSING.md)
[![Platforms](https://img.shields.io/badge/platform-macOS%20%7C%20Linux%20%7C%20Windows-lightgrey)](#download)
[![tests](https://github.com/AVAtric/HexAlphaZero/actions/workflows/tests.yml/badge.svg)](https://github.com/AVAtric/HexAlphaZero/actions/workflows/tests.yml)
[![Download 1.0.0](https://img.shields.io/badge/download-1.0.0-brightgreen)](https://github.com/AVAtric/HexAlphaZero/releases/latest)

- **Contents**: [Features](#features) - [Download](#download) - [Your first agent](#your-first-agent) -
  [Installation from source](#installation-from-source) - [Quick start](#quick-start) - [GUI](#the-gui) -
  [Command line](#command-line) - [Templates](#templates) - [How the software learns](#how-the-software-learns) -
  [How it works](#how-it-works) - [Troubleshooting](#troubleshooting) - [Updating](#updating) -
  [Contributing and support](#contributing-and-support) - [License](#license)

<p align="center">
  <img src="img/play.gif" alt="Games against the pretrained 7x7 network in the Play page of HexAlphaZero" width="640">
  <br><em>Playing against the pretrained 7x7 network.</em>
</p>

## Features

- Complete AlphaZero loop: self-play, replay buffer, training, evaluation against the previous best
  network and a fixed MCTS baseline (Elo).
- Residual network with squeeze-excitation that works on any board size; batched PUCT search with
  virtual loss, tree reuse and playout-cap randomisation; parallel self-play worker processes.
- **Made for beginners, deep for experts**: a getting-started guide leads from the first template to
  the first game against your own agent, the training monitor explains progress in plain words, and
  **Expert mode** adds every setting and a **control room** that shows how the AI decides: its
  intuition next to the result of its search, how its opinion developed and the lines it considered.
- **Templates with a wizard**: answer four questions (goal, board size, time budget, device) and get a complete,
  explained training setup, fitted to the speed of your computer. Or create, copy and edit templates in
  a form with an explanation for every value.
- **Learns from its own use**: every run teaches the software how fast this computer is, which learning
  rates diverge, which device trains faster and, from controlled runs, which hyperparameter values learn
  faster. Findings come with their evidence; only statistically certain ones change templates
  automatically, every change is logged and can be reverted. A diverging run heals itself.
- **Desktop application** for macOS, Windows and Linux (no Python needed) with its own window and
  live updates over a WebSocket; the same interface also runs in a browser or on a remote machine.
- GUI: start/stop/resume training and switch it between devices, play against the agent,
  arena matches and tournaments, game replay with mistake detection, opening statistics and a
  position explorer.
- Runs on macOS (Apple Silicon, GPU via `mps`), Linux and Windows (NVIDIA GPU via `cuda`, or CPU).
- A pretrained 7x7 network to play with right away.

## Download

The current version is **1.0.0**. Download the file for your system from the **[latest release](https://github.com/AVAtric/HexAlphaZero/releases/latest)**
(on the repository page also under **Releases** on the right).
The applications need no Python installation; the pretrained 7x7 network and the base templates are included.

| System | File | Start |
|---|---|---|
| Windows 10/11, x64 | `HexAlphaZero-<version>-win64.zip` | Unzip, open the folder `HexAlphaZero`, double-click `HexAlphaZero.exe`. In the SmartScreen dialog choose **More info**, **Run anyway**. |
| macOS 14 or newer, Apple Silicon (M1 and newer) | `HexAlphaZero-<version>-OSXarm64.zip` | Unzip, move `HexAlphaZero.app` to Applications. The first time: right-click it, **Open**, then **Open** again (the app is not signed with a paid Apple certificate). Or: `xattr -dr com.apple.quarantine HexAlphaZero.app`. |
| Linux x64 (Ubuntu 22.04 or newer and similar) | `HexAlphaZero-<version>-linux64.zip` | `unzip HexAlphaZero-*-linux64.zip`, then `./HexAlphaZero/HexAlphaZero`. The window uses an installed Chrome, Chromium, Edge or Brave; without one the GUI opens in the default browser. |
| Source code | `HexAlphaZero-<version>-src.zip` | The repository at this version, for the [installation from source](#installation-from-source). |

Linux or Windows on ARM64 and NVIDIA GPUs (CUDA) use the [installation from source](#installation-from-source).
Intel Macs are not supported (PyTorch no longer publishes builds for them). Problems and ideas are welcome as
[GitHub issues](https://github.com/AVAtric/HexAlphaZero/issues). 

Started without arguments the application opens its window. Your runs, templates and saved games are
kept in the folder `HexAlphaZero` in your home folder (choose another with `--root <folder>` or the
environment variable `HEXALPHAZERO_HOME`). The same program is the command line:

```bash
HexAlphaZero train --template hex7          # Linux: ./HexAlphaZero/HexAlphaZero ...
hexalphazero-cli.exe train --template hex7  # Windows: the console version next to HexAlphaZero.exe
HexAlphaZero.app/Contents/MacOS/HexAlphaZero train --template hex7   # macOS
```

The applications train on the CPU, and on a Mac also on the Apple GPU. For an NVIDIA GPU (CUDA),
install from source as described below. The applications are built and tested for every release by
[GitHub Actions](.github/workflows/release.yml) from this repository.

## Your first agent

No programming or machine-learning knowledge is needed. Start HexAlphaZero; the **Overview** page shows
a guide with three steps and marks the next one:

1. **Plan your agent.** **Open the wizard** and answer four questions: what you want (a quick test, a
   good agent, or as strong as possible), the board size (7x7 is a good start), how long the computer
   may train, and on which device. The wizard chooses all settings, explains them and estimates the
   training time on your computer.
2. **Train it.** Press **Start training**. The training runs in the background, also when HexAlphaZero
   is closed, and can be stopped and resumed at any time. The **Training** page shows the progress and
   says in plain words how strong the agent is so far.
3. **Play against it.** After the first iteration, **Play against it** opens a game against the best
   network of your run. **Hint** suggests a move, **Show AI analysis** colours the board by what the AI
   considers. In the **Arena** your agents play each other and get Elo ratings.

Curious how the AI decides? Switch on **Expert mode** at the bottom of the sidebar: the Play page then
shows the [control room](#the-gui), and the Training page every setting.

## Installation from source

### Requirements

| | |
|---|---|
| Python | **3.14** (older versions are not supported). The commands below pin 3.14 on purpose: a bare `python3 -m venv` uses whatever version happens to be installed. |
| OS | macOS 14 (Sonoma) or newer on Apple Silicon, Linux (x86-64 or ARM64), Windows 10/11 (x86-64, or ARM64 with the CPU build of PyTorch). The ready-made applications cover macOS on Apple Silicon, Windows x64 and Linux x64; ARM64 Linux and Windows use the source installation. Current PyTorch has no builds for Intel Macs or older macOS versions. |
| Hardware | Any modern CPU is enough for the 5x5 and 7x7 templates. An Apple Silicon or NVIDIA GPU speeds up training of larger networks (9x9, 11x11). |
| Disk | About 2 GB for PyTorch and the other packages |
| Tools | [git](https://git-scm.com/downloads) (or download the ZIP from GitHub) |

### 1. Get the code

```bash
git clone https://github.com/AVAtric/HexAlphaZero.git
cd HexAlphaZero
```

Or download `HexAlphaZero-<version>-src.zip` from the [latest release](https://github.com/AVAtric/HexAlphaZero/releases/latest),
unzip it and open a terminal in the unzipped folder.

All further commands are run from this folder.

### 2. Create an environment with Python 3.14

Pick **one** of the options. Conda (Miniforge) is the easiest way to get an exact Python version on
every operating system.

<details open>
<summary><b>Option A: conda / Miniforge (macOS, Linux, Windows)</b></summary>

Install [Miniforge](https://github.com/conda-forge/miniforge) (or use an existing Anaconda/Miniconda), then:

```bash
conda create -n hexalphazero python=3.14 -y
conda activate hexalphazero
```

On Windows run this in the "Miniforge Prompt". Install the packages with `pip` (next step), not
`conda install`: the versions in `requirements.txt` are the official PyPI builds.
</details>

<details>
<summary><b>Option B: venv on macOS</b></summary>

Install Python 3.14 from [python.org](https://www.python.org/downloads/macos/) or with Homebrew
(`brew install python@3.14`), then:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
```
</details>

<details>
<summary><b>Option B: venv on Linux</b></summary>

Install Python 3.14 and its `venv` module with your package manager, for example:

```bash
sudo dnf install python3.14                   # Fedora
sudo apt install python3.14 python3.14-venv   # Debian/Ubuntu releases that ship 3.14
```

If your distribution does not ship Python 3.14 yet (Ubuntu 24.04 ships 3.12), use option A or C,
which install 3.14 for this project only. Then:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
```
</details>

<details>
<summary><b>Option B: venv on Windows (PowerShell)</b></summary>

Install Python 3.14 from [python.org](https://www.python.org/downloads/windows/) (it includes the
`py` launcher), then:

```powershell
py -3.14 -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell refuses to run the activation script, allow it once for your user:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
</details>

<details>
<summary><b>Option C: uv (macOS, Linux, Windows)</b></summary>

[uv](https://docs.astral.sh/uv/) downloads the requested Python version by itself:

```bash
uv venv --python 3.14 .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

In step 3 use `uv pip install -r requirements.txt` instead of `python -m pip install ...`.
</details>

Check that the environment is active and uses the right version:

```bash
python --version                 # Python 3.14.x
```

### 3. Install the packages

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

This installs current versions of PyTorch, NumPy, FastAPI, uvicorn, psutil, pywebview (the application
window with the system's web engine), matplotlib, pytest and httpx2 (see
[`requirements.txt`](requirements.txt)).

**GPU support**

- **Apple Silicon (M1 and newer):** nothing to do; PyTorch uses the GPU through `mps`.
- **NVIDIA on Linux:** the default PyTorch wheels from PyPI include CUDA support; you only need a
  recent NVIDIA driver.
- **NVIDIA on Windows:** the default PyTorch wheel is CPU-only. Install the CUDA build with the command
  from the [PyTorch "Get Started" page](https://pytorch.org/get-started/locally/) (select pip,
  Windows, CUDA), then run `python -m pip install -r requirements.txt` again.

Optional: `python -m pip install -e .` additionally installs a `hexalphazero` command
(`hexalphazero train ...` instead of `python -m hexzero train ...`). `python -m pip install tensorboard` enables
TensorBoard logs of the training metrics.

### 4. Verify the installation

```bash
python -c "import torch; print(torch.__version__, 'cuda:', torch.cuda.is_available(), 'mps:', torch.backends.mps.is_available())"
python -m pytest                 # about 20 s; all tests should pass
```

## Quick start

1. **Open the GUI** and play against the pretrained network: start the [application](#download), or from
   source:

   ```bash
   python main.py            # or: python -m hexzero
   ```

   The HexAlphaZero window opens. Go to **Play**, choose `pretrained/hex7_iter25` as the
   agent and click the board. `pretrained/hex7_iter25.pt` is a 7x7 network after 25 iterations (~22 min
   on an 8-core CPU). It beats an MCTS with 400 random-rollout simulations 40-0 while using only 100
   simulations itself, but it is still weak by human standards.

2. **Check the training pipeline** (about one minute): on the **Training** page pick the template
   `smoke` and press **Start training**, or on the command line:

   ```bash
   python -m hexzero train --template smoke
   ```

3. **Create your own agent with the wizard**: on the **Templates** page click **New with wizard** and
   choose a goal, the board size, how much time the computer may train and the device. The wizard
   explains every setting, estimates the time on your computer and can start the training directly
   (see also [Your first agent](#your-first-agent)).

   Or train the proven 7x7 template (150 iterations, roughly 1 to 3 hours on an 8-core CPU or Mac):

   ```bash
   python -m hexzero train --template hex7
   ```

   Stop it at any time (GUI: **Stop after iteration**, terminal: Ctrl+C) and continue later with
   **Resume** in the GUI or `python -m hexzero train --set run_name=hex7 --resume`.

On a Mac, `device = "auto"` trains on the Apple GPU (`mps`) while self-play runs on CPU worker
processes (for small networks this is much faster than self-play on `mps`). To run everything on the
CPU instead, add `--set device=cpu` or choose `cpu` in the GUI.

## The GUI

```bash
python main.py                    # the application window (also: python -m hexzero, or the app)
python -m hexzero gui --browser   # the same interface in the web browser
python -m hexzero gui --no-browser --host 0.0.0.0   # only the server, e.g. on a remote machine
```

The interface is a local web application: a small server on this computer (FastAPI) and pages that it
shows in the application's own window, which uses the system's web engine (WebKit on macOS, Edge
WebView2 on Windows; on Linux an installed Chrome, Chromium, Edge or Brave in app mode, a window without
tabs and address bar). The same pages can therefore also run in any browser, on
this or another computer. The server pushes changes over a WebSocket (runs, logs, jobs, templates), so
the pages update as soon as something happens without polling; the dot at the bottom of the sidebar
shows the connection. Nothing needs the internet. Closing the window ends the GUI; training runs
started from it keep running in their own process and appear again when the GUI is reopened.

| Page | What you can do |
|---|---|
| **Overview** | A getting-started guide (plan your agent, train it, play against it) that shows the next step, all training runs with live status and progress, background jobs, and every network (checkpoint) in the project. |
| **Templates** | All training templates with the estimated training time on this computer, checks with one-click fixes, and their settings. Create templates with the **wizard** or **from scratch**, copy, edit (form with an explanation for every value, or the TOML file) and delete them. Base templates are read-only; a template used by a running run cannot be deleted. The panel "What the software has learned" lists the findings from past runs with their evidence, the switch for automatic adaptation and the change history with **Revert**. See [Templates](#templates). |
| **Training** | Start a run from a template: in simple mode set only the number of iterations and the device, in expert mode also board size, network size, simulations, games per iteration, workers and free `section.key=value` overrides. Resume a run with more iterations (it continues with its own stored settings; the form fields override them); monitor it live: phase and how long it has been running, ETA, losses, evaluation scores, game length, first-player win rate, speed, learning rate, and the log (including the error of a failed launch). **Stop after iteration** finishes the current iteration and saves; **Kill** ends the process and all its self-play workers at once (resume continues from the last checkpoint). **Switch device** moves a running run to another device (for example from the Apple GPU `mps` to `cpu`): it finishes the current iteration and resumes on the new device (keep the GUI open until then). A run whose process disappeared (crash, `kill -9`, reboot) is shown as **interrupted**. A summary in plain words says how strong the agent is so far, and **Play against it** opens the game against its best network. |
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
Devices this machine does not have are disabled. The GUI works in Chrome, Safari and Firefox.

`--host 0.0.0.0` makes the GUI reachable from other machines (for example to watch a run on
another computer). Anyone who can reach the port can then start and stop training, so only do
this on a trusted network. Other options: `--port` (another free port is used when it is taken), `--browser`, `--no-browser`,
`--root <project dir>`.

Runs started from the command line appear in the GUI as well, and can be stopped from it.

## Command line

Run these inside the activated environment, from the project folder; with the downloaded application,
replace `python -m hexzero` by the application (see [Download](#download)). Without a command the GUI
opens. `python -m hexzero <command> --help` lists all options of a command.

```bash
python -m hexzero templates                                  # list templates with time estimates
python -m hexzero insights                                   # what the software learned from past runs
python -m hexzero train --template smoke                     # 1-minute pipeline check
python -m hexzero train --template hex7                      # real run (7x7)
python -m hexzero train --config my_settings.toml            # any TOML file
python -m hexzero train --set run_name=hex7 --resume        # continue after a stop (stored settings)
python -m hexzero play runs/hex7/checkpoints/best.pt --human first
python -m hexzero arena runs/hex7/checkpoints/best.pt rollout --games 40 --sims 200
python -m hexzero arena runs/hex7/checkpoints/best.pt random --games 40   # sanity check
python -m hexzero plot runs/hex7                             # -> runs/hex7/metrics.png
python -m hexzero                                            # graphical interface (same as: gui)
python -m hexzero --version
python -m pytest
```

Any config value can be overridden from the command line with
`--set section.key=value`, for example `--set mcts.num_simulations=400 --set run_name=exp2`.

## Templates

A template is a TOML file that describes a training run. The base templates ship with the program
([`hexzero/base_templates/`](hexzero/base_templates)); your own templates are kept in `templates/` of the
project folder. Templates are managed on the **Templates** page of the GUI:

- **Base templates** ship with HexAlphaZero and are read-only, so they stay a reliable reference. Copy
  one to change it.

  | Template | Board | Network | Meant for |
  |---|---|---|---|
  | `smoke` | 5x5 | 2 blocks x 16 channels | one-minute check that everything works |
  | `hex7` | 7x7 | 5 x 48 | a real run on a multi-core CPU or Mac (about 10 to 30 s per iteration) |
  | `hex9` | 9x9 | 8 x 64 | a GPU |
  | `hex11` | 11x11 | 10 x 96 | a GPU and many hours |

- **Your templates** can be edited and deleted, except while a running run uses them. They are
  "adaptive" by default: the software may apply findings it is certain about (see below). Untick
  "Adaptive" in the editor to keep a template exactly as written.
- **The wizard** asks for the goal (quick test, good agent with moderate effort, as strong as possible),
  the board size, the time budget and the device. It chooses the network size, search budget, games,
  replay buffer, learning-rate schedule and evaluation interval, fits the number of iterations to the
  time budget using the speed measured on this computer, explains every choice, applies what the
  software has learned, and shows what earlier runs on this board size achieved.
- **The editor** shows the ten most important values with explanations; "Show all settings" reveals
  the other fifty. Estimate and checks update while you type, and every check comes with a suggested
  fix. The "TOML file" tab edits the file directly (it is validated before saving; comments are kept).

Each template shows the **estimated time** per iteration and in total (split into self-play, training,
evaluation and overhead, with a likely range and whether it is based on measurements from this
computer) and **checks** such as "training only starts after 3 iterations", "evaluation takes 47 % of
the time" or "an odd number of evaluation games".

On the command line, `--template NAME` trains with the base or own template of that name, `--config PATH` with any TOML
file, and `--set section.key=value` overrides single values, for example
`--set mcts.num_simulations=400 --set run_name=exp2`. Frequently used keys:

| Key | Meaning |
|---|---|
| `run_name`, `runs_dir` | where the run is stored (`runs/<run_name>/`) |
| `device` | `auto`, `cpu`, `mps` or `cuda` (training; self-play uses CPU workers unless on CUDA) |
| `train.iterations` | number of self-play/training iterations |
| `train.lr` | peak learning rate (cosine decay to `train.min_lr`) |
| `mcts.num_simulations` | search budget per move in self-play |
| `selfplay.games_per_iteration` | self-play games per iteration |
| `selfplay.num_workers` | self-play processes (`-1` = automatic, `0` = in-process) |
| `eval.every` | evaluate every N iterations (`0` disables) |

Every key is documented in the GUI editor and in [`hexzero/templates.py`](hexzero/templates.py)
(`SCHEMA`); the defaults are in [`hexzero/config.py`](hexzero/config.py). Settings that can never work,
such as a replay buffer smaller than the size at which training starts, are rejected with a clear message.

## How the software learns

HexAlphaZero improves with use. The learning engine
([`hexzero/learning.py`](hexzero/learning.py)) reads what every run recorded (`config.json`,
`metrics.jsonl`, `status.json`, `template.json`) and derives:

| What | Used for |
|---|---|
| **Speed model of this computer**: network evaluations per second and self-play worker, training-step time per device, evaluation cost, game length per board size. Times are modelled as a fixed part plus a part proportional to the network cost, and measurements are only used near the size they were taken at. | Time estimates in the template list, editor and wizard; the wizard fits the iterations to your time budget. |
| **Divergence**: a learning rate at which the loss became invalid. | Certain: templates for the same board and a similar network start at half of it. |
| **Training device**: CPU vs Apple GPU step times for the same network sizes (permutation test, p <= 0.01, at least 25 % faster). | Certain: templates are switched to the faster device. |
| **Controlled comparisons**: runs that differ in exactly one hyperparameter (learning rate, simulations, games per iteration, batch size, sample reuse, c_puct, Dirichlet alpha, ...) are compared by the training time until they win 90 % against the MCTS baseline. | Certain only with at least 3 runs per value, an exact Mann-Whitney rank test p <= 0.05 and at least 25 % difference. With less evidence the finding is shown as "likely" or as an observation that says how many more runs are needed. |
| **Run observations**: still improving when it ended, waited long before training, evaluation took too much time. | Hints in the panel and template checks. |

Only **certain** findings change templates automatically, and only templates marked "adaptive" that no
running run uses; each finding is applied once, logged in `learning/changes.jsonl` and can be reverted in
the GUI (a reverted change is not applied again). Automatic adaptation can be switched off on the
Templates page. "Likely" findings appear as suggestions with an **Apply** button. Runs from another
computer are not mixed into the speed measurements.

Running runs are never changed, with one exception that protects them: if the loss becomes invalid
(NaN), the pipeline restores the last good checkpoint, halves the learning rate, stores the new rate in
the run's `config.json` and continues. After three such recoveries it stops with a clear error.

To give the software evidence for a hyperparameter, copy a template, change only that value, and train
both versions (ideally three runs each) on the same computer.

## How it works

<p align="center">
  <img src="img/system.jpeg" alt="The AlphaZero loop: self-play with MCTS and the network fills a replay buffer, the trainer updates the network, the arena evaluates it against the best network and an MCTS baseline" width="100%">
</p>

Self-play games, guided by the search and the current network, fill a replay buffer. The trainer
updates the network from batches of these positions. The arena plays the new network against the
best one so far and against a fixed MCTS baseline (Elo), and the best network continues the self-play.

| Module | Purpose |
|---|---|
| `hexzero/game.py` | Fast engine: flat board, flood-fill win check from the last stone, canonical (player-to-move) encoding via transpose + colour swap, 180° augmentation. Cross-checked against an independent breadth-first search in the tests. |
| `hexzero/network.py` | Fully convolutional residual network with squeeze-excitation (global pooling). The policy head gives one logit per cell and the value head uses mean+max pooling → tanh. It works for any board size. |
| `hexzero/mcts.py` | PUCT with the AlphaZero `c_puct(N)` schedule, FPU reduction, root Dirichlet noise, virtual loss, tree reuse, and `batched_search`, which serves leaves of many trees with one network call. |
| `hexzero/evaluator.py` | Batched NN evaluator with an LRU transposition cache; uniform and random-rollout evaluators (baseline). |
| `hexzero/selfplay.py` | Lock-step self-play of many games, playout-cap randomisation (KataGo), optional pool of worker processes. |
| `hexzero/replay_buffer.py` | Ring buffer (int8 planes) with augmentation and on-disk persistence. |
| `hexzero/trainer.py` | Soft-target policy cross-entropy (illegal moves masked) + value MSE; AdamW/SGD, warm-up + cosine LR, gradient clipping, bf16 autocast on CUDA. |
| `hexzero/arena.py` | Batched matches; each random opening is played with both colours; Elo with 95 % CI. |
| `hexzero/pipeline.py` | Training loop with automatic recovery from a diverged loss, checkpoints (`latest`, `best`, rolling `iter_*` plus milestones every 10 iterations), resume, graceful stop, live `status.json`, stored self-play/evaluation games, optional AlphaGo-Zero gating, JSONL/TensorBoard metrics. |
| `hexzero/templates.py` | Template files: schema with an explanation for every value, TOML writer, create/copy/edit/delete with protection of base templates. |
| `hexzero/learning.py` | Learning engine: run summaries, speed model of the computer, insights with statistical tests (exact Mann-Whitney, permutation test), template changes they recommend. |
| `hexzero/advisor.py` | Time estimates, template checks with fixes, and the template wizard. |
| `hexzero/agent.py` | Playing agent with analysis (win probability, top moves, PV), plus an adapter for `HexPosition.human_vs_machine`. |
| `hexzero/cli.py`, `hexzero/runtime.py` | Command line (the GUI is the default command); where the program runs (source, package or executable), the project folder and how to start training processes. |
| `hexzero/gui/` | `app.py` opens the window, browser or server; `server.py` has the REST routes and the `/ws` WebSocket; `live.py` watches the project and announces changes; `workspace.py` (runs, checkpoints, games), `training.py` (training processes), `analysis.py` (positions, MCTS), `jobs.py` (matches, tournaments, Elo), `template_service.py` (templates and learning). The frontend in `static/` is dependency-free: ES modules in `js/` (`core.js`, one module per page in `views/`), an SVG hex board and SVG charts. |
| `packaging/` | PyInstaller spec, launcher and icons of the desktop application; [`release.yml`](.github/workflows/release.yml) builds it for every system. |

### Conventions

Player `+1` (X, "white") moves first and connects left–right. Player `-1` (O, "black")
connects top–bottom. Cell `(row, col)` has the index `row * size + col`. Moves are written as
column letter + row number (`C4`).

### Using a trained agent from your own code

```python
from hexzero.agent import AlphaZeroAgent
from hexzero.game import HexState

agent = AlphaZeroAgent.from_checkpoint("runs/hex7/checkpoints/best.pt", simulations=400)
state = HexState(7)
info = agent.analyse(state)          # best move, expected result (-1..1), top moves, principal variation
state.play(info.action)

# for engines that pass a 2-D board (rows of 1 / -1 / 0) and the legal (row, col) moves:
move_function = agent.as_engine_machine()
```

## Performance notes

* On CPU, small networks are latency-bound. `selfplay.num_workers = -1` (default) runs
  several single-threaded self-play processes, which was about 4× faster than one
  multi-threaded process on an 8-core machine. On a CUDA GPU it batches in-process
  instead. On Apple Silicon (MPS) self-play also uses CPU workers; training uses MPS.
* The `hex7` template needs about 10 to 30 s per iteration on an 8-core CPU or Apple Silicon Mac
  (the Templates page shows the estimate for your computer). `hex9`/`hex11` are meant for a GPU.

## Outputs of a run (`runs/<run_name>/`)

`config.json` (the settings, including a learning rate lowered by an automatic recovery), `template.json`
(the template it was started from), `train.log`, `metrics.jsonl` (one line per iteration, including the
device and computer it ran on), `status.json` (live state), `tensorboard/` (if installed),
`replay_buffer.npz`, `checkpoints/{latest,best,iter_XXXX}.pt`, `games/{selfplay,eval}_iter_XXXX.json`
(stored games for review). What the software learned is kept in `learning/` (`knowledge.json`,
`changes.jsonl`, `settings.json`).

To stop a run cleanly from anywhere, create an empty file named `STOP` in its run directory:
it stops after the current iteration. Games saved from the GUI go to `saved_games/`.

## Troubleshooting

| Problem | Solution |
|---|---|
| `error: HexAlphaZero needs Python 3.14 or newer` | The environment uses an older Python. Create a new one with Python 3.14 ([step 2](#2-create-an-environment-with-python-314)) and install the packages again; in PyCharm select its interpreter. |
| `python` is an old version or packages are missing | The environment is not active: run `conda activate hexalphazero` or `source .venv/bin/activate` (Windows: `.venv\Scripts\Activate.ps1`) and check `python --version`. |
| The time estimate is marked "rough" | No run of a similar size has been trained on this computer yet. After the first iterations of a run the estimates are based on measurements. |
| `error: ... already contains a run` | The run name exists. Resume it (`--resume`) or choose another `run_name`. |
| The window does not open, the browser opens instead | The message in the terminal names the reason. On Linux the window needs an installed Chrome, Chromium, Edge or Brave (in a source install also WebKitGTK through the system's PyGObject); on Windows the Edge WebView2 runtime (preinstalled on current Windows 10 and 11), otherwise Edge in app mode is used. The GUI works the same in the browser. |
| macOS says the app "cannot be opened" or "is damaged" | It is not signed with a paid certificate: right-click, **Open**, **Open**; or `xattr -dr com.apple.quarantine HexAlphaZero.app`. |
| The sidebar shows "Reconnecting..." | The GUI server was stopped or restarted. The page reconnects on its own and polls meanwhile. |
| Training is slow or unstable on `mps` | Choose `cpu` in the GUI (**Switch device** for a running run) or add `--set device=cpu`. |
| Using a Linux server without a desktop | Start the GUI with `python -m hexzero gui --no-browser` and forward the port: `ssh -L 8765:localhost:8765 user@server`, then open `http://localhost:8765` locally. |
| The GUI shows an old version after an update (browser) | Reload the page without the cache (Ctrl+Shift+R, on macOS Cmd+Shift+R). |

## Updating

The application: download the new release and replace the old one; your project folder is kept.
From source:

```bash
git pull
python -m pip install --upgrade -r requirements.txt
```

Restart the GUI afterwards. Training runs and checkpoints are kept.

## Contributing and support

- **Questions, problems, ideas:** open a [GitHub issue](https://github.com/AVAtric/HexAlphaZero/issues).
  For a problem, include your system, the HexAlphaZero version (`--version`, or at the bottom of the
  sidebar) and the end of the run's `console.log` or the terminal output.
- **Code contributions** are welcome as pull requests; please read [CONTRIBUTING.md](CONTRIBUTING.md)
  first (contributions must allow the dual licensing, and the tests must pass).

## License

HexAlphaZero is dual-licensed (details in [LICENSING.md](LICENSING.md)):

- **[GNU AGPL-3.0](LICENSE), free:** everyone may use, study and modify it. Whoever distributes it or a
  modified version, or lets others use a modified version over a network, must publish the complete
  source code under the AGPL-3.0 as well.
- **Commercial license, paid:** to sell, distribute or host HexAlphaZero or a product built on it
  without publishing the source code under the AGPL-3.0, buy a commercial license from the copyright
  holder (contact through [github.com/AVAtric](https://github.com/AVAtric)).

This applies to HexAlphaZero 1.0.0 and every later version. Older development snapshots in the git
history are covered in [LICENSING.md](LICENSING.md#development-history).

### Third-party components

HexAlphaZero only depends on, and the applications only contain, components under permissive
licenses (MIT, BSD, Apache 2.0, PSF, ISC, Zlib), so they do not restrict how HexAlphaZero itself is
licensed, including commercially. The main ones are PyTorch (BSD-3-Clause), NumPy (BSD-3-Clause),
FastAPI and Starlette (MIT, BSD-3-Clause), uvicorn and websockets (BSD-3-Clause), pydantic (MIT),
psutil (BSD-3-Clause), pywebview (BSD-3-Clause) and Python (PSF). The application window uses the
web engine of the operating system (WebKit on macOS, Microsoft Edge WebView2 on Windows) or an
installed Chromium-based browser; no web engine is shipped. PyInstaller, which builds the
executables, is GPL-2.0 with an exception that explicitly allows any license for the programs it
builds.

Every application contains `THIRD-PARTY-NOTICES.txt` with the license texts of all bundled
components (on Windows including Microsoft's WebView2 SDK files, BSD-style license). The release build refuses copyleft (GPL, LGPL, AGPL) and noncommercial licenses, and
native libraries such as GNU readline or Qt: see [`packaging/licenses.py`](packaging/licenses.py).
Optional tools that are not part of the applications (matplotlib, pytest, httpx2, tensorboard) are
also permissively licensed.

Contributions are accepted under the terms in [CONTRIBUTING.md](CONTRIBUTING.md), which keep commercial
licensing possible.
