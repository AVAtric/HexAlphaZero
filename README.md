# HexZero: AlphaZero for Hex

A self-contained AlphaZero implementation that learns the board game
[Hex](https://en.wikipedia.org/wiki/Hex_(board_game)) purely from self-play. It uses
no human games and no hand-crafted rewards.

## Setup

Python 3.11 or newer is required.

**Windows (conda):**

```powershell
conda activate hexalphazero
pip install -r requirements.txt
```

**macOS (Apple Silicon or Intel):**

```bash
git clone https://github.com/AVAtric/HexAlphaZero.git && cd HexAlphaZero
python3 -m venv .venv && source .venv/bin/activate      # or: conda create -n hexalphazero python=3.12
pip install -r requirements.txt
python -m pytest                                        # ~20 s, checks the installation
python -m hexzero gui                                   # opens the GUI in your browser
```

On a Mac, `device = "auto"` trains on the Apple GPU (`mps`) while self-play runs on CPU
worker processes (for small networks this is much faster than self-play on `mps`). To
run everything on the CPU instead, add `--set device=cpu`.

`pretrained/hex7_iter25.pt` is a 7x7 network after 25 iterations (~22 min on an 8-core
CPU). It beats an MCTS with 400 random-rollout simulations 40-0 while using only 100
simulations itself, but it is still weak by human standards. Train further for a stronger agent.

## The GUI

```powershell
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
Runs started with a HexZero version older than the GUI are shown as "active" and can only
be monitored; stop them in their terminal and resume them to get full control.

## Command line

```powershell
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

## License

HexZero is licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE.md).
You may use, study, modify and share it for any **noncommercial** purpose: personal use,
research, education, hobby projects, and use by charities, schools, universities and public
institutions. **Commercial use, including selling the software or a product built on it, is not
permitted.** For commercial licensing, contact the copyright holder.

Note that a noncommercial license is "source available" rather than "open source" in the
OSI sense, since open-source licenses must also allow commercial use.
