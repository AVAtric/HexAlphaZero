# Changelog

The release workflow publishes the section of a version as its GitHub release notes.

## 1.0.0

The first production release. Download the application for your system below (no Python needed), or
the source code to install it yourself. The README explains everything from the first start to the
command line.

| File | For |
|---|---|
| `HexAlphaZero-1.0.0-win64.zip` | Windows 10/11, x64 |
| `HexAlphaZero-1.0.0-OSXarm64.zip` | macOS 14 or newer, Apple Silicon |
| `HexAlphaZero-1.0.0-linux64.zip` | Linux x64 |
| `HexAlphaZero-1.0.0-src.zip` | Source code (Python 3.14) |

### Highlights

- **Getting-started guide.** The Overview page leads through the three steps to an own agent (plan it with the wizard, train it, play against it), shows which step is next and links each one.
- **Simple and expert mode.** By default the Training page asks only for a template, a run name, the number of iterations and the device; the switch **Expert mode** in the sidebar shows every setting. The choice is remembered.
- **Control room (expert mode).** The Play page shows, for every position the AI searches, its intuition (the network alone) next to the result of the search, how its win estimate and its choice developed during the search, when it changed its mind, the size and depth of the search tree and the lines it considered with the continuation it expects. The analysis API returns this with `"detail": true`.
- **Progress in plain words.** The training monitor says how strong the agent is compared to the fixed test opponent and how this changed since the first test; **Play against it** starts a game against the run's best network.

### Changed

- Python 3.14 is required. The applications are built with Python 3.14, and the tests run on Python 3.14 on Linux, Windows and macOS. Started with an older Python, HexAlphaZero says which version it needs instead of failing later. Source installations need a new environment (see the README, Installation).
- Ready-made applications for Windows x64, macOS (Apple Silicon) and Linux x64, each as one zip file, plus the source code as a zip file. ARM64 Linux and Windows run from source.
- Releases are marked as the latest release, so they appear on the repository page; tags with a suffix (`v1.1.0-beta.1`) are published as pre-releases. The version is defined once in `hexzero/__init__.py` (PEP 440, `packaging/version_tag.py` derives the tag).
- The macOS application declares macOS 14 as minimum (as required by PyTorch).
- README: a "Your first agent" section for beginners, the new download files, corrected details.
- The earlier releases (0.1.0 to 0.4.0 and the 1.0.0 betas) were removed; this release replaces them.

## 0.4.0

HexAlphaZero is now a desktop application: download it for your system, start it, and its window opens.

### Highlights

- **Desktop application for every system.** Executables for macOS (Apple Silicon), Windows (x64 and ARM64) and Linux (x64 and ARM64) are built and tested automatically by GitHub Actions for every release. No Python installation is needed. The pretrained 7x7 network and the base templates are included.
- **Own application window.** The GUI opens in a native window that uses the system's own web engine (WebKit on macOS, Edge WebView2 on Windows; on Linux an installed Chrome, Chromium, Edge or Brave in app mode). `gui --browser` opens it in the web browser instead, `gui --no-browser` only starts the server, for example on a remote machine. Without a usable web engine the browser opens automatically.
- **The GUI is the default.** Starting the application without arguments, `python main.py` or `python -m hexzero` opens the GUI. Every command line command works as before: `hexalphazero train --template hex7`, `hexalphazero play ...` and so on.
- **Live updates over a WebSocket.** The pages no longer poll the server every few seconds: the server watches runs, logs, jobs and templates and tells the open pages what changed, so training progress, logs and match results appear as they happen. If the connection drops, the pages fall back to polling and reconnect on their own. A foreign web page cannot connect to it.

- **New license: AGPL-3.0 or commercial (dual licensing).** Everyone may use and modify HexAlphaZero for free; whoever distributes it or a modified version, or offers a modified version over a network, must publish the complete source under the AGPL-3.0. Selling or distributing it without publishing the source requires a commercial license from the copyright holder. See `LICENSING.md`. Versions up to 0.3.0 stay under the PolyForm Noncommercial License 1.0.0. The GUI links to its source code, as the AGPL requires for network use.
- **Components safe for commercial licensing.** Every dependency and every component in the executables is under a permissive license (MIT, BSD, Apache 2.0, PSF). No web engine is shipped; GNU readline (GPL) and Qt (LGPL) are excluded, and the release build fails if a copyleft or noncommercial component gets in (`packaging/licenses.py`). Each application contains `THIRD-PARTY-NOTICES.txt`. Contributions are accepted under terms that keep commercial licensing possible (`CONTRIBUTING.md`).

### Changed

- Project folder: the current folder when it already is a project (as in a source checkout), else `~/HexAlphaZero`; `--root` or the environment variable `HEXALPHAZERO_HOME` choose another one. The pretrained network is copied into `pretrained/` of a new project folder.
- The base templates now ship inside the package (`hexzero/base_templates/`) and are read-only; your own templates stay in `templates/` of the project. Old paths such as `--config templates/hex7.toml` or `configs/hex7.toml` keep working.
- New command name `hexalphazero` (the old `hexzero` still works) and `--version`.
- The training API takes a template name (`"template": "hex7"`) instead of a file path, and rejects unknown fields.
- Python 3.12 or newer is required (NumPy 2.5 no longer supports 3.11).
- `hex_engine.py` (the course reference engine, whose copyright is not ours) was removed; the tests check the game engine against an independent search instead, and `AlphaZeroAgent.as_engine_machine()` still serves engines with the same interface.
- Unused images removed; the README shows the training loop as a diagram and a recording of games against the agent.
- The window profile of the Chromium app mode is kept in the user cache folder, not in the project; a missing pywebview is reported with the command that installs it.
- The macOS builds use the `macos-15` runner label (jobs with `macos-latest` waited for a runner indefinitely).

### Internal

- The GUI backend is split into focused modules (`workspace`, `training`, `analysis`, `jobs`, `template_service`, `live`, `app`) and the frontend into ES modules (`static/js/core.js`, one module per page).
- `hexzero/runtime.py` knows whether HexAlphaZero runs from source, as an installed package or as an executable, and how to start training processes in each case.
- Tests run on Linux, Windows and macOS for every push.

### Upgrading from 0.3.0

From source: `git pull`, then `python -m pip install --upgrade -r requirements.txt` (adds pywebview). Templates you created stay in `templates/`. If a copy of a base template (`smoke`, `hex7`, `hex9`, `hex11`) is still in your `templates/` folder, the built-in one is used; copy it under a new name if you changed it.

### Notes on the executables

- PyTorch in the executables runs on the CPU, and on macOS also on the Apple GPU (MPS). For an NVIDIA GPU (CUDA), install from source with the CUDA build of PyTorch.
- macOS on Intel is not available: PyTorch no longer publishes builds for it. Use an Apple Silicon Mac or install from source.
- The executables are not signed with a paid certificate. macOS: right-click HexAlphaZero.app, choose Open, then Open again (or run `xattr -dr com.apple.quarantine HexAlphaZero.app`). Windows: in the SmartScreen dialog choose "More info", then "Run anyway".
- On Linux the window uses an installed Chrome, Chromium, Edge or Brave; without one the GUI opens in the default browser.

## 0.3.0

- Templates page with a wizard, an editor for every setting with live time estimates and checks, copy and delete.
- A learning engine that learns from every run (speed model, diverging learning rates, faster device, controlled comparisons) and adapts adaptive templates only when it is certain; every change is logged and revertible.
- Self-healing training: a run whose loss becomes invalid restores its last good checkpoint, halves the learning rate and continues.
- `configs/` renamed to `templates/`; commands `templates` and `insights`; stricter validation.

## 0.2.0

- HexAlphaZero branding, README rewrite, safe checkpoint loading, current dependencies.

## 0.1.0

- First release: PolyForm Noncommercial license, command line and packaging polish.
