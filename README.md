<p align="center">
  <img src="img/banner.jpeg" alt="HexAlphaZero: AlphaZero reinforcement learning for Hex" width="100%">
</p>

<h1 align="center">HexAlphaZero</h1>

<p align="center">
  <b>Build your own AI for the board games <a href="https://en.wikipedia.org/wiki/Hex_(board_game)">Hex</a>, <a href="https://en.wikipedia.org/wiki/English_draughts">Checkers</a>, <a href="https://en.wikipedia.org/wiki/Chess">Chess</a>, <a href="https://en.wikipedia.org/wiki/Reversi">Reversi</a> and <a href="https://en.wikipedia.org/wiki/Gomoku">Gomoku</a>, the way AlphaZero learned Go and chess.</b><br>
  It learns only by playing against itself: no human games, no hand-written strategy.
</p>

<p align="center">
  <a href="https://github.com/AVAtric/HexAlphaZero/releases/latest"><img src="https://img.shields.io/badge/download-1.7.0-brightgreen" alt="Download 1.7.0"></a>
  <a href="#download"><img src="https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey" alt="Windows, macOS, Linux"></a>
  <a href="https://github.com/AVAtric/HexAlphaZero/actions/workflows/tests.yml"><img src="https://github.com/AVAtric/HexAlphaZero/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <a href="https://github.com/AVAtric/HexAlphaZero/wiki/Installation-from-Source"><img src="https://img.shields.io/badge/python-3.14-blue" alt="Python 3.14"></a>
  <a href="LICENSING.md"><img src="https://img.shields.io/badge/license-AGPL--3.0%20%7C%20commercial-blue" alt="License: AGPL-3.0 or commercial"></a>
</p>

<p align="center">
  <a href="#download">Download</a> &middot;
  <a href="#your-first-agent-in-three-steps">First agent</a> &middot;
  <a href="https://github.com/AVAtric/HexAlphaZero/wiki">Documentation</a> &middot;
  <a href="#troubleshooting">Troubleshooting</a> &middot;
  <a href="https://github.com/AVAtric/HexAlphaZero/issues">Questions and problems</a>
</p>

<p align="center">
  <img src="img/play.jpeg" alt="The Play page: a game against the pretrained 7x7 network, with the moves the agent considers and its expected continuation" width="860">
</p>

## What it does

| Play | Train | Understand |
|---|---|---|
| Play against the included 7x7 network right after the download, or let two agents play each other. **Hint** suggests a move, and **Show what the agent thinks** colours the board by what the AI is considering. | A wizard asks four questions (goal, board size, time, device), chooses every setting and estimates the training time on your computer. Training runs in the background and can be stopped and resumed at any time. | The Training page explains progress in plain words. **Expert mode** adds a control room that shows how the AI decides: its first intuition, what its search found and the lines it expects. |

<p align="center">
  <img src="img/games.jpeg" alt="The four games in the window, each with the analysis of the search: Hex 7x7, Checkers, Chess and Reversi" width="860">
</p>

- **Five games**: Hex on any board from 3x3 to 19x19, Checkers (English draughts) on 6x6, 8x8 and
  10x10, Chess with the full rules on 8x8 or as Los Alamos chess on 6x6, Reversi (Othello) on 6x6,
  8x8 and 10x10, and Gomoku (five in a row) on boards from 7x7 to 19x19. The game is chosen at the top left of the window; every page then shows the runs,
  networks, templates and games of that game. A new game is one module in `hexzero/games/`: the
  engine, the window and the wizard need no change, and a common test suite checks every game.
- **Made for experiments**: every rule engine is checked against published move counts (perft for
  Chess and Reversi), every run stores its full configuration, seed and the software versions, device
  and source commit it ran with (`environment.json`), and its metrics as JSON lines for your own
  analysis.
- **No programming or AI knowledge needed**: a guide on the Overview page leads from the first template to the first game against your own agent.
- **Learns from its own use**: every run teaches the software how fast your computer is and which settings learn faster. Only statistically certain findings change templates, and every change can be reverted.
- **Everything included**: native desktop app for Windows, macOS and Linux (no Python, no browser), Arena matches and tournaments with Elo ratings, game review with mistake detection, opening statistics, and a complete command line.
- **A real AlphaZero**: self-play with a batched Monte-Carlo tree search (PUCT), a residual network for any board size, evaluation against the previous best network and a fixed search engine. Multi-jumps of Checkers, castling, en passant and promotions of Chess, passes of Reversi, and draws are handled by the same search; training data is augmented by the symmetries of the board where the rules have them (Hex: 180-degree rotation; Reversi: all eight).

## Download

<table>
  <tr>
    <th>Windows 10/11 (x64)</th>
    <th>macOS 14+ (Apple Silicon)</th>
    <th>Linux x64 (Ubuntu 22.04+)</th>
  </tr>
  <tr>
    <td align="center"><a href="https://github.com/AVAtric/HexAlphaZero/releases/latest/download/HexAlphaZero-1.7.0-win64.zip"><b>HexAlphaZero-1.7.0-win64.zip</b></a></td>
    <td align="center"><a href="https://github.com/AVAtric/HexAlphaZero/releases/latest/download/HexAlphaZero-1.7.0-OSXarm64.zip"><b>HexAlphaZero-1.7.0-OSXarm64.zip</b></a></td>
    <td align="center"><a href="https://github.com/AVAtric/HexAlphaZero/releases/latest/download/HexAlphaZero-1.7.0-linux64.zip"><b>HexAlphaZero-1.7.0-linux64.zip</b></a></td>
  </tr>
  <tr>
    <td>Unzip, open the folder <code>HexAlphaZero</code> and double-click <code>HexAlphaZero.exe</code>. In the SmartScreen dialog choose <b>More info</b>, <b>Run anyway</b>.</td>
    <td>Unzip and move <code>HexAlphaZero.app</code> to Applications. The first time: right-click it, <b>Open</b>, then <b>Open</b> again (the app is not signed with a paid Apple certificate).</td>
    <td>Unzip, then start <code>./HexAlphaZero/HexAlphaZero</code>.</td>
  </tr>
</table>

The current version is **1.7.0**; all versions and their changes are on the [releases page](https://github.com/AVAtric/HexAlphaZero/releases).
No Python is needed: the pretrained network and the templates are included. Your runs, templates and
saved games are kept in the folder `HexAlphaZero` in your home folder (**File > Open project folder...**
chooses another one).

<details>
<summary><b>Other systems, NVIDIA GPUs and the command line</b></summary>

- **NVIDIA GPU (CUDA), ARM64 Linux or Windows**: [install from source](https://github.com/AVAtric/HexAlphaZero/wiki/Installation-from-Source)
  with Python 3.14. The downloads train on the CPU, and on a Mac also on the Apple GPU.
- **Intel Macs** are not supported: PyTorch no longer publishes builds for them.
- **Command line**: the downloaded program is also the command line, for example
  `HexAlphaZero train --template hex7` (Windows: `hexalphazero-cli.exe`, macOS:
  `HexAlphaZero.app/Contents/MacOS/HexAlphaZero`). See [Command line](https://github.com/AVAtric/HexAlphaZero/wiki/Command-Line).
- **Updating**: download the new version and replace the old one; your project folder is kept.

</details>

## Your first agent in three steps

Start HexAlphaZero and choose the game at the top left (Hex, Checkers, Chess, Reversi or Gomoku). The **Overview** page shows
these three steps and marks the next one.

1. **Plan your agent.** Click **Open the wizard** and answer four questions: what you want (a quick
   test, a good agent, or as strong as possible), the board size (Hex 7x7, Checkers 6x6, Los Alamos chess 6x6, Reversi 6x6 or Gomoku 9x9 are good starts), how long the
   computer may train, and on which device. The wizard chooses and explains all settings and estimates
   the training time.
2. **Train it.** Press **Start training**. The **Training** page shows the progress and says in plain
   words how strong the agent is so far. Training keeps running when the window is closed (you are asked).
3. **Play against it.** After the first iteration, **Play against it** opens a game against the best
   network of your run. In the **Arena** your agents play each other and get Elo ratings.

**File > Settings...** holds everything else: text size, Expert mode, the device for playing and
analysing, what happens to training when you close the window, and disk space (finished runs can be
shrunk without losing their networks).

## Documentation

The [wiki](https://github.com/AVAtric/HexAlphaZero/wiki) explains every part in detail:

| Page | Contents |
|---|---|
| [The window](https://github.com/AVAtric/HexAlphaZero/wiki/The-Window) | Every page, the game switch, Expert mode and the control room, Settings, disk space, log files. |
| [Checkers](https://github.com/AVAtric/HexAlphaZero/wiki/Checkers) | The rules as played here, the notation, how moves are entered, and how the network sees the board. |
| [Chess](https://github.com/AVAtric/HexAlphaZero/wiki/Chess) | The rules of both board sizes, draws, notation, promotions, and how the network sees the board and encodes moves. |
| [Reversi](https://github.com/AVAtric/HexAlphaZero/wiki/Reversi) | The rules (Othello start, passes, scoring), the notation, what is known about the solved boards, and how the network sees the board. |
| [Gomoku](https://github.com/AVAtric/HexAlphaZero/wiki/Gomoku) | Freestyle rules, notation, board sizes, the winning line, and how the network sees the board. |
| [Command line](https://github.com/AVAtric/HexAlphaZero/wiki/Command-Line) | `train`, `runs`, `stop`, `clean`, `delete`, `templates`, `insights`, `play`, `arena`, `plot`, and the project folder. |
| [Templates and learning](https://github.com/AVAtric/HexAlphaZero/wiki/Templates-and-Learning) | Templates, the wizard, time estimates, the most important settings, and how the software learns from its runs. |
| [Installation from source](https://github.com/AVAtric/HexAlphaZero/wiki/Installation-from-Source) | Python 3.14 with conda, venv or uv; NVIDIA GPUs; running the tests. |
| [How it works](https://github.com/AVAtric/HexAlphaZero/wiki/How-It-Works) | The AlphaZero loop, every module, using an agent from your own code, the files of a run. |

From a source checkout the same program starts with `python main.py` (window) or
`python -m hexzero <command>`.

## Troubleshooting

| Problem | Solution |
|---|---|
| macOS says the app "cannot be opened" or "is damaged" | Right-click the app, **Open**, **Open**; or run `xattr -dr com.apple.quarantine HexAlphaZero.app`. |
| Windows SmartScreen blocks the start | **More info**, **Run anyway** (the program is not signed with a paid certificate). |
| The time estimate says "rough" | Nothing of that size has been trained on this computer yet; after the first iterations the estimate is measured. |
| Training is slow or unstable on `mps` | Choose `cpu`: **Switch device** for a running run, or the Device field when starting one. |
| The disk is filling up | **Free space** on the Training page, or **File > Settings... > Disk space**. |
| Something fails or the window does not open | The error is written to the log (**File > Show log files**). Please attach it to a [GitHub issue](https://github.com/AVAtric/HexAlphaZero/issues) with your system and the version (**Help > About**). |

More, for installations from source: [Installation from source](https://github.com/AVAtric/HexAlphaZero/wiki/Installation-from-Source#troubleshooting).

## Contributing

Questions, problems and ideas are welcome as [GitHub issues](https://github.com/AVAtric/HexAlphaZero/issues),
code as pull requests: please read [CONTRIBUTING.md](CONTRIBUTING.md) first. Changes are listed in
[CHANGELOG.md](CHANGELOG.md).

## License

HexAlphaZero is dual-licensed ([LICENSING.md](LICENSING.md)):

- **[GNU AGPL-3.0](LICENSE), free**: everyone may use, study and modify it. Whoever distributes it or a
  modified version, or lets others use a modified version over a network, must publish the complete
  source code under the AGPL-3.0 as well.
- **Commercial license, paid**: to sell, distribute or host HexAlphaZero or a product built on it
  without publishing the source code, buy a commercial license from the copyright holder (contact
  through [github.com/AVAtric](https://github.com/AVAtric)).

All bundled components (PyTorch, NumPy, psutil, Python, Tcl/Tk) use permissive licenses; every download
contains their license texts in `THIRD-PARTY-NOTICES.txt`. Details: [LICENSING.md](LICENSING.md).
