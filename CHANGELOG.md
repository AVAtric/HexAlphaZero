# Changelog

The release workflow publishes the section of a version as its GitHub release notes.

## Unreleased

HexAlphaZero now has a native desktop window. No web browser, web engine or local web server is
involved any more, on any system.

### For everyone

- **Native window on Windows, macOS and Linux**, built with Tkinter (part of Python; Tcl/Tk under a
  BSD-style license, free for commercial use). The browser that opened on some Windows and Linux
  computers, and the background server that kept running after the browser was closed, are gone.
- **Closing the window ends the program.** If a training run is active, HexAlphaZero asks whether to
  keep training in the background, stop after the current iteration, or stop now.
- **Error-proof**: unexpected errors are shown in a dialog and written to a log file (**File > Show log
  files**); the window keeps working. Searches and file scans run in the background so the window
  never freezes. The window remembers its size, the last page and the project folder.
- **File > Open project folder...** switches between project folders; Ctrl+1 to Ctrl+7 switch pages.
- Clearer pages: a dark theme with high-DPI support, coloured board edges, a win-probability bar and
  chart, a whole-game analysis in Game review with click-to-jump, and a player list for tournaments.
- Releases contain three files (Windows, macOS, Linux); GitHub attaches the source code itself.

### For developers

- `hexzero/gui/` (FastAPI server, WebSocket, JavaScript frontend, pywebview) was replaced by
  `hexzero/services/` (UI-independent, tested without a display) and `hexzero/desktop/` (the window).
  FastAPI, uvicorn, websockets, pywebview and httpx2 are no longer dependencies.
- `hexalphazero gui` has only `--root`; `--browser`, `--no-browser`, `--host` and `--port` were removed.
- Releases start from a commit message: `#id1.1.3` sets the version, tags, builds and publishes
  (see CONTRIBUTING.md). `packaging/release.py` replaces `packaging/version_tag.py`.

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
