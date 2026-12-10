# Changelog

The release workflow publishes the section of a version as its GitHub release notes.

## 1.0.0

The first release of HexAlphaZero. Download the application for your system (no Python needed), or
the source code to install it yourself. The README explains everything from the first start to the
command line.

| File | For |
|---|---|
| `HexAlphaZero-1.0.0-win64.zip` | Windows 10/11, x64 |
| `HexAlphaZero-1.0.0-OSXarm64.zip` | macOS 14 or newer, Apple Silicon |
| `HexAlphaZero-1.0.0-linux64.zip` | Linux x64 |
| `HexAlphaZero-1.0.0-src.zip` | Source code (Python 3.14) |

### For everyone

- **Desktop application** for Windows, macOS and Linux with its own window (the system's web engine; on Linux an installed Chrome, Chromium, Edge or Brave). Started without arguments it opens the GUI; every feature is also available on the command line.
- **Getting-started guide.** The Overview page leads through the three steps to an own agent: plan it with the wizard, train it, play against it. It shows which step is next and links each one.
- **Wizard.** Four questions (goal, board size, time budget, device) give a complete, explained training setup with a time estimate for this computer.
- **Progress in plain words.** The training monitor says how strong the agent is compared to a fixed test opponent and how this changed; **Play against it** starts a game against the run's best network.
- **Play, Arena, Game review and Analysis pages**, a pretrained 7x7 network to play with right away, and live updates of all pages over a WebSocket.

### For experts

- **Expert mode** (switch in the sidebar) shows every training setting.
- **Control room** on the Play page: for every position the AI searches, its intuition (the network alone) next to the result of the search, how its win estimate and its choice developed during the search, when it changed its mind, the size and depth of the search tree and the lines it considered with the continuation it expects. The analysis API returns this with `"detail": true`.
- **Templates and a learning engine** that learns from every run (speed of this computer, diverging learning rates, the faster device, controlled comparisons of hyperparameters) and adapts templates only when it is statistically certain; every change is logged and can be reverted.
- **Self-healing training**: a run whose loss becomes invalid restores its last good checkpoint, halves the learning rate and continues. Runs can be stopped, resumed and moved to another device while they run.

### Requirements and notes

- Source installations need Python 3.14. Started with an older Python, HexAlphaZero says which version it needs.
- The applications train on the CPU, on macOS also on the Apple GPU. NVIDIA GPUs (CUDA) and ARM64 Linux or Windows use the source installation. Intel Macs are not supported (no current PyTorch builds).
- The applications are not signed with a paid certificate. macOS: right-click HexAlphaZero.app, choose Open, then Open again. Windows: in the SmartScreen dialog choose "More info", then "Run anyway".
- License: AGPL-3.0 or a commercial license (see `LICENSING.md`). Every application contains `THIRD-PARTY-NOTICES.txt`; all bundled components are under permissive licenses.
