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
python -m pytest                                        # ~15 s, checks the installation
python -m hexzero play pretrained/hex7_iter25.pt         # play the included network right away
```

On a Mac, `device = "auto"` trains on the Apple GPU (`mps`) while self-play runs on CPU
worker processes (for small networks this is much faster than self-play on `mps`). To
run everything on the CPU instead, add `--set device=cpu`.

`pretrained/hex7_iter25.pt` is a 7x7 network after 25 iterations (~22 min on an 8-core
CPU). It beats an MCTS with 400 random-rollout simulations 40-0 while using only 100
simulations itself, but it is still weak by human standards. Train further for a stronger agent.

## Quick start

```powershell

python -m hexzero train --config configs/smoke.toml          # 1-minute pipeline check
python -m hexzero train --config configs/hex7.toml           # real run (7x7)
python -m hexzero train --config configs/hex7.toml --resume  # continue after a stop
python -m hexzero play runs/hex7/checkpoints/best.pt --human first
python -m hexzero arena runs/hex7/checkpoints/best.pt rollout --games 40 --sims 200
python -m hexzero arena runs/hex7/checkpoints/best.pt random --games 40   # sanity check
python -m hexzero plot runs/hex7                             # -> runs/hex7/metrics.png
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
| `hexzero/pipeline.py` | Training loop, checkpoints (`latest`, `best`, rolling `iter_*`), resume, optional AlphaGo-Zero gating, JSONL/TensorBoard metrics. |
| `hexzero/agent.py` | Playing agent with analysis (win probability, top moves, PV), plus an adapter for `HexPosition.human_vs_machine`. |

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

`config.json`, `train.log`, `metrics.jsonl`, `tensorboard/` (if installed),
`replay_buffer.npz`, `checkpoints/{latest,best,iter_XXXX}.pt`.
