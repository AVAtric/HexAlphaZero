# Changelog

The release workflow publishes the section of a version as its GitHub release notes.

## Unreleased
- **Gomoku**: HexAlphaZero now also learns freestyle Gomoku (five or more in a row win, a full board is
  a draw) on boards from 7x7 to 19x19 (9x9, 11x11, 13x13 and 15x15 in the window). Templates `gomoku9`
  and `gomoku15`; the wizard, time estimates and the learning engine know the new game. Training data
  is augmented by all eight symmetries of the square, and the rollout baseline plays most of its
  random moves next to existing stones.
- The board marks the line that won a game (Gomoku), in play, review and the explorer.
- **Hex stones** are larger: like the stones of Checkers, Reversi and Gomoku they now cover the same
  share of their cell (measured on the visible stone, between two opposite sides of the hexagon).
- Windows: a run's status read while the training process rewrote it could briefly show the run as
  started by an old version; the read is now retried.

## 1.6.0
- **Reversi**: HexAlphaZero now also learns Reversi (Othello rules and start position) on 6x6, 8x8
  and 10x10 boards. A player without a move passes; the game ends when neither can move and the
  player with more stones wins (draws count). Templates `reversi6` and `reversi8`; the wizard, time
  estimates and the learning engine know the new game. The move generator matches the published
  perft counts of 8x8 Othello. Training data is augmented by all eight symmetries of the square.
  In the window the legal moves are marked, passes appear in the move list, and the explorer and game
  review work as for the other games.
- **Stone size**: pieces are sized by the visible part of their picture, so Checkers and Reversi
  stones fill their squares as Hex stones fill their cells; chess pieces are sized as one set.
- **Release builds**: the macOS build and test jobs use the `macos-26` runner image. The
  `macos-15` arm64 machines were often not available ("The job was not acquired by Runner of type
  hosted"), which stopped the 1.4.0 and 1.5.0 releases. Both were tagged but never published; their
  changes are part of this release.
- **Reproducibility**: every training session (start or resume) records the HexAlphaZero version,
  source commit, Python, PyTorch and NumPy versions, device and machine in `environment.json` of the
  run.
- **Time estimates**: the in-process self-play speed is measured instead of assumed (it was up to ten
  times too slow for large boards), estimates far outside the measured network sizes are extrapolated
  from the nearest measurement, and very short test runs no longer distort the learned game length
  and worker speed.
- **Notation**: moves can be entered as players write them (`Nf3`, `O-O`, `c3xa1`) on the command
  line; the command line prints moves, the expected line and board names in the notation of the game.
- Charts with whole-number axes (moves, iterations) no longer show fractional ticks.
- The control room no longer calls the value of one random playout "Network alone" when the rollout
  engine analyses.
- Template descriptions and the wizard state only measured results; a common test suite checks every
  game against the same contract (state, notation, set-up positions, templates, symmetries).

## 1.5.0
- **Chess**: HexAlphaZero now also learns Chess: the full rules on 8x8 (castling, en passant,
  promotion to any piece, checkmate and stalemate; draws by the fifty-move rule, threefold repetition
  and insufficient material) and Los Alamos chess on 6x6 (no bishops, no castling, no double pawn
  step), which trains in hours instead of weeks. Templates `chess6` and `chess8`; the wizard, time
  estimates and the learning engine know the new game. The move generator is checked against the
  standard perft counts. The network sees the board from the side to move (20 input planes) and
  chooses among 73 move types per square, as AlphaZero did.
- Play: click a piece and then its target square; a promotion asks for the piece. The king in check is
  marked, moves are written in standard notation (`Nf3`, `exd5`, `O-O`, `e8=Q+`) and numbered by round
  (`1.e4 e5 2.Nf3`), and a finished game names its reason (checkmate, stalemate, repetition, ...).
  Game review and the position explorer (all twelve pieces) work for Chess as well.
- **Checkers** is played with black and white stones; Black moves first, from the bottom.
- **Pieces and stones** are drawn from pictures (`hexzero/desktop/pieces/`, made from `img/` by
  `packaging/make_pieces.py`); the evaluation bar and charts use the colours of the game.
- **Ready for more games**: every game is one module in `hexzero/games/` that describes its rules, its
  look in the window (board style, pieces, colours, editor palette) and its planning (wizard, time
  estimates, sizes). No page, the wizard and the trainer contain any game-specific code any more.
- Closing the window twice no longer raises an error.
- 1.4.0 was tagged but its release was not published (the macOS build machines were not available);
  its changes are part of this release.

## 1.4.0
- **Checkers**: HexAlphaZero now also learns Checkers (English draughts) on 6x6, 8x8 and 10x10 boards:
  compulsory captures, multi-jumps (each jump is one move of the same player), kings, and draws after
  40 moves each without a capture or a man move. Templates `checkers6` and `checkers8`, the wizard,
  time estimates and the learning engine know the new game; the learning of one game never changes
  the templates of the other.
- **Game switch**: the game is chosen at the top left of the window (also **View > Game**). Every page
  then shows the runs, networks, templates, matches and saved games of that game; training runs of
  the other game keep running.
- Play: click a piece and then its target square; the pieces that may move and their targets are
  marked, and a piece that has to capture again stays selected. Game review, the Analysis page and the
  position explorer (men and kings of both sides) work for Checkers as well.
- Arena and tournaments count a draw as half a point and show the draws.
- Engine: the network, search, training, replay buffer, self-play and evaluation work with any game
  through one interface (`hexzero/games/`). Old configurations, checkpoints and saved games are Hex.
- The smoke test of the packaged application opens every page in both games.

## 1.3.2
- A run that was stopped, or moved to another device, before its first iteration finished can be
  resumed again: it starts anew with its own settings instead of reporting "no checkpoint to resume
  from" (a device switch right after the start left the run stopped).

## 1.3.1
- **Faster page switching**: every page is prepared in the background shortly after the start, so the
  first visit no longer waits for it to be built. Network searches run in their own lane and can no
  longer hold up the lists and charts of the page you switch to; results reach the window faster.
- **A responsive window while a training runs**: the training process runs at a lower priority than
  the window (the training itself is not slower when the computer is otherwise idle), the analysis
  uses at most half of the processor cores, and loading a network for a quick look no longer pushes
  the others out of memory. The longest pauses of the window dropped from about 0.4 s to below 0.1 s.
- The Analysis page remembers network answers it already computed, so moving through a game and back
  is instant.
- Training runs read their metrics incrementally: pages that show runs no longer re-read the whole
  history of every run every few seconds, and the learning engine only re-reads runs that changed.
- Training: positions that occur several times in one batch are evaluated once; the replay buffer is
  saved in the background (about a second less per iteration); evaluation matches reuse network
  answers; one synchronisation with the GPU per training step instead of several.

## 1.3.0
- **Stone pictures**: the red and blue stones on every board are cut from photos (`img/red.png`,
  `img/blue.png`; `packaging/make_stones.py` makes the board versions), with a light ring on the last move.
- **Show what the agent thinks is off by default.** Without it the Play page shows only the win
  probability: no heatmap, top moves, expected line or move tips that would give moves away.
- **Expert mode and the play / analysis device moved to File > Settings...** (Expert mode is also in the
  View menu); the sidebar is calmer. Changes to simulations and analysis in the Settings apply to an
  open game at once.
- The numbers of the expected continuation are readable on every heatmap colour.
- Free space for all runs no longer fails when a run starts training meanwhile.
- A new README with direct download links for every system, and a clearer wiki (a guide on the home
  page, one section per page, settings, troubleshooting for source installations).
- Windows: training no longer stops when the window reads the run's status at the very moment the
  training writes it ("Access is denied"); file updates wait briefly for the reader instead.
- The detailed documentation moved from the README to the [wiki](https://github.com/AVAtric/HexAlphaZero/wiki/Home).

## 1.2.1
### For everyone

- **No more blinking**: the Overview page and the tables no longer rebuild themselves every second
  while a training run is active; rows are updated in place and texts only re-wrap when the width
  really changes.
- **Flat stones**: the red and blue stones have no light reflection and white dot any more; the last
  move is marked with a thin ring.
- **Settings** (**File > Settings...**, Ctrl+, or the button at the bottom of the sidebar): text size,
  expert mode, the device, simulations and analysis of the Play page, what happens to running training
  when the window is closed, automatic template improvement, and the disk space of the project.
- **Disk space**: the Training page shows how much a run uses on disk. **Free space** removes what a
  finished or stopped run no longer needs (replay buffer, old checkpoints except milestones, games
  older than the last 10 iterations) and keeps the networks, metrics and settings, so the run can still
  be played against and resumed. **Delete** removes a run. Both ask first and refuse while the run trains.
- Game review: analysing a whole game no longer stalls when the current position is analysed at the
  same time; keyboard control keeps working after switching project folders.
- A finished training run can be deleted on Windows right away (its log file was kept open).
- Switching the project folder ends the matches of the old project; closing the window always asks when
  a device switch is still pending.
- The README is shorter and aimed at getting started; the details moved to the [wiki](https://github.com/AVAtric/HexAlphaZero/wiki/Home)
  (window, command line, templates and learning, installation from source, architecture).

### Command line

- New commands `runs` (state and size on disk), `stop RUN [--now]`, `clean RUN... | --all` and
  `delete RUN... --yes`.
- All project commands, `train` included, now use the same project folder as the window (`--root`,
  `HEXALPHAZERO_HOME`, the current folder if it is a project, else `~/HexAlphaZero`).

### For developers

- Releases start from commit-message markers: `#r1.2.0` releases, `#b1.2.0` publishes the beta
  `1.2.0-beta.<n>` as the pre-release "HexAlphaZero beta1.2.0", `#v1.2.0` only sets the version. `#id`
  is no longer recognised. See CONTRIBUTING.md.
- Unused functions were removed (`reward_for`, `from_canonical_action`, `clear_cache`, `reset_stats`,
  `raw_policy_move`, `defaults_flat`, `board_size_of`, `TrainingManager.processes`) and unused styles.
- New tests for disk clean-up, deleting runs, resuming after a clean-up, the new CLI commands and the
  release markers.

## 1.1.0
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
