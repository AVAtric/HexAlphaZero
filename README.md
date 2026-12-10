<p align="center">
  <img src="img/banner.jpeg" alt="HexAlphaZero: AlphaZero reinforcement learning for Hex" width="100%">
</p>

# HexAlphaZero

**AlphaZero reinforcement learning for the board game [Hex](https://en.wikipedia.org/wiki/Hex_(board_game)).**
The agent learns Hex purely from self-play: no human games, no hand-crafted rewards. A neural
network guides a Monte-Carlo tree search, the search produces better moves than the network
alone, and the network is trained to predict those moves and the game results. A desktop application lets
you train, watch, play against and analyse the agent; every feature is also available on the command line.

[![Python 3.14](https://img.shields.io/badge/python-3.14-blue)](https://github.com/AVAtric/HexAlphaZero/wiki/Installation-from-Source)
[![License: AGPL-3.0 or commercial](https://img.shields.io/badge/license-AGPL--3.0%20%7C%20commercial-blue)](LICENSING.md)
[![Platforms](https://img.shields.io/badge/platform-macOS%20%7C%20Linux%20%7C%20Windows-lightgrey)](#download)
[![tests](https://github.com/AVAtric/HexAlphaZero/actions/workflows/tests.yml/badge.svg)](https://github.com/AVAtric/HexAlphaZero/actions/workflows/tests.yml)
[![Download 1.2.1](https://img.shields.io/badge/download-1.2.1-brightgreen)](https://github.com/AVAtric/HexAlphaZero/releases/latest)

- **Contents**: [Features](#features) - [Download](#download) - [Your first agent](#your-first-agent) -
  [Quick start](#quick-start) - [Documentation](#documentation) - [Troubleshooting](#troubleshooting) -
  [Updating](#updating) - [Contributing and support](#contributing-and-support) - [License](#license)

<p align="center">
  <img src="img/play.jpeg" alt="The Play page of HexAlphaZero: a game against the pretrained 7x7 network with the analysis of the agent" width="820">
  <br><em>Playing against the pretrained 7x7 network, with what the agent thinks.</em>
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
- **Native desktop application** for macOS, Windows and Linux (no Python needed): one window built with
  Tkinter, no web browser or web engine involved, pages that update themselves while training runs.
- GUI: start/stop/resume training and switch it between devices, play against the agent,
  arena matches and tournaments, game replay with mistake detection, opening statistics and a
  position explorer; settings for text size, devices and closing behaviour; one-click disk clean-up.
- Runs on macOS (Apple Silicon, GPU via `mps`), Linux and Windows (NVIDIA GPU via `cuda`, or CPU).
- A pretrained 7x7 network to play with right away.

## Download

The current version is **1.2.1**. Download the file for your system from the **[latest release](https://github.com/AVAtric/HexAlphaZero/releases/latest)**
(on the repository page also under **Releases** on the right).
The applications need no Python installation; the pretrained 7x7 network and the base templates are included.

| System | File | Start |
|---|---|---|
| Windows 10/11, x64 | `HexAlphaZero-<version>-win64.zip` | Unzip, open the folder `HexAlphaZero`, double-click `HexAlphaZero.exe`. In the SmartScreen dialog choose **More info**, **Run anyway**. |
| macOS 14 or newer, Apple Silicon (M1 and newer) | `HexAlphaZero-<version>-OSXarm64.zip` | Unzip, move `HexAlphaZero.app` to Applications. The first time: right-click it, **Open**, then **Open** again (the app is not signed with a paid Apple certificate). Or: `xattr -dr com.apple.quarantine HexAlphaZero.app`. |
| Linux x64 (Ubuntu 22.04 or newer and similar) | `HexAlphaZero-<version>-linux64.zip` | `unzip HexAlphaZero-*-linux64.zip`, then `./HexAlphaZero/HexAlphaZero`. |

The source code of every release is attached by GitHub as **Source code (zip)** and **(tar.gz)**.

Linux or Windows on ARM64 and NVIDIA GPUs (CUDA) use the [installation from source](https://github.com/AVAtric/HexAlphaZero/wiki/Installation-from-Source).
Intel Macs are not supported (PyTorch no longer publishes builds for them). Problems and ideas are welcome as
[GitHub issues](https://github.com/AVAtric/HexAlphaZero/issues). 

Started without arguments the application opens its window. Your runs, templates and saved games are
kept in the folder `HexAlphaZero` in your home folder (choose another with **File > Open project
folder...**, `--root <folder>` or the environment variable `HEXALPHAZERO_HOME`; the window remembers the
folder opened last). The same program is the command line:

```bash
HexAlphaZero train --template hex7          # Linux: ./HexAlphaZero/HexAlphaZero ...
hexalphazero-cli.exe train --template hex7  # Windows: the console version next to HexAlphaZero.exe
HexAlphaZero.app/Contents/MacOS/HexAlphaZero train --template hex7   # macOS
```

The applications train on the CPU, and on a Mac also on the Apple GPU. For an NVIDIA GPU (CUDA),
[install from source](https://github.com/AVAtric/HexAlphaZero/wiki/Installation-from-Source). The applications are built and tested for every release by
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
   network of your run. **Hint** suggests a move, **Show what the agent thinks** colours the board by
   what the AI considers. In the **Arena** your agents play each other and get Elo ratings.

Training needs disk space: a finished run can be shrunk with **Free space** on the Training page
(the networks are kept), and **File > Settings...** frees space of all runs at once.

Curious how the AI decides? Switch on **Expert mode** at the bottom of the sidebar: the Play page then
shows the [control room](https://github.com/AVAtric/HexAlphaZero/wiki/The-Window), and the Training page every setting.

## Quick start

1. **Open the GUI** and play against the pretrained network: start the [application](#download), or from
   [source](https://github.com/AVAtric/HexAlphaZero/wiki/Installation-from-Source):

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

3. **Create your own agent with the wizard**: on the **Templates** page click **Wizard** and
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

## Documentation

The [wiki](https://github.com/AVAtric/HexAlphaZero/wiki/Home) explains everything in detail:

| Page | Contents |
|---|---|
| [The window (GUI)](https://github.com/AVAtric/HexAlphaZero/wiki/The-Window) | Every page, expert mode and the control room, Settings, disk space, log files. |
| [Command line](https://github.com/AVAtric/HexAlphaZero/wiki/Command-Line) | All commands (`train`, `runs`, `stop`, `clean`, `delete`, `templates`, `insights`, `play`, `arena`, `plot`) and the project folder. |
| [Templates and learning](https://github.com/AVAtric/HexAlphaZero/wiki/Templates-and-Learning) | Templates, the wizard, time estimates, the most important settings, and how the software learns from its own runs. |
| [Installation from source](https://github.com/AVAtric/HexAlphaZero/wiki/Installation-from-Source) | Python 3.14 environments, GPU support (CUDA), verifying the installation. |
| [How it works](https://github.com/AVAtric/HexAlphaZero/wiki/How-It-Works) | The AlphaZero loop, every module, using an agent from your own code, performance, the files of a run. |


## Troubleshooting

| Problem | Solution |
|---|---|
| `error: HexAlphaZero needs Python 3.14 or newer` | The environment uses an older Python. Create a new one with Python 3.14 ([installation](https://github.com/AVAtric/HexAlphaZero/wiki/Installation-from-Source#2-create-an-environment-with-python-314)) and install the packages again; in PyCharm select its interpreter. |
| `python` is an old version or packages are missing | The environment is not active: run `conda activate hexalphazero` or `source .venv/bin/activate` (Windows: `.venv\Scripts\Activate.ps1`) and check `python --version`. |
| The time estimate is marked "rough" | No run of a similar size has been trained on this computer yet. After the first iterations of a run the estimates are based on measurements. |
| `error: ... already contains a run` | The run name exists. Resume it (`--resume`) or choose another `run_name`. |
| `the window needs Tkinter` (source install on Linux) | Install the Tk package of your distribution, e.g. `sudo apt install python3-tk`, or use a conda or uv environment. |
| The window does not open, or something fails | The error is shown in a dialog and written to the log folder (**File > Show log files**, paths in [the GUI documentation](https://github.com/AVAtric/HexAlphaZero/wiki/The-Window)); please attach the log to a [GitHub issue](https://github.com/AVAtric/HexAlphaZero/issues). |
| macOS says the app "cannot be opened" or "is damaged" | It is not signed with a paid certificate: right-click, **Open**, **Open**; or `xattr -dr com.apple.quarantine HexAlphaZero.app`. |
| Training is slow or unstable on `mps` | Choose `cpu` in the GUI (**Switch device** for a running run) or add `--set device=cpu`. |
| The disk is filling up | **Free space** on the Training page, **File > Settings... > Disk space**, or `clean --all` on the [command line](https://github.com/AVAtric/HexAlphaZero/wiki/Command-Line). |
| Using a Linux server without a desktop | Train on the command line there (`python -m hexzero train ...`, e.g. inside `tmux`); copy the run folder to your own computer to look at it in the window, or use `ssh -X` to show the window remotely. |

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
psutil (BSD-3-Clause), Python (PSF) and Tcl/Tk, the toolkit of the window through Python's tkinter
(BSD-style Tcl/Tk license). PyInstaller, which builds the
executables, is GPL-2.0 with an exception that explicitly allows any license for the programs it
builds.

Every application contains `THIRD-PARTY-NOTICES.txt` with the license texts of all bundled
components, including Python and Tcl/Tk. The release build refuses copyleft (GPL, LGPL, AGPL) and noncommercial licenses, and
native libraries such as GNU readline or Qt: see [`packaging/licenses.py`](packaging/licenses.py).
Optional tools that are not part of the applications (matplotlib, pytest, tensorboard) are
also permissively licensed.

Contributions are accepted under the terms in [CONTRIBUTING.md](CONTRIBUTING.md), which keep commercial
licensing possible.
