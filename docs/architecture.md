[Documentation](README.md) - [Main README](../README.md)

# How it works (architecture)

<p align="center">
  <img src="../img/system.jpeg" alt="The AlphaZero loop: self-play with MCTS and the network fills a replay buffer, the trainer updates the network, the arena evaluates it against the best network and an MCTS baseline" width="100%">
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
| `hexzero/services/` | Everything the interface does, independent of it: `workspace.py` (runs, checkpoints, games, disk usage and clean-up), `training.py` (training processes: start, stop, kill, switch device), `analysis.py` (positions, MCTS, control-room data), `jobs.py` (matches, tournaments, Elo), `template_service.py` (templates and learning); `Services` bundles them for one project folder. |
| `hexzero/desktop/` | The native window (Tkinter): `app.py` (window, navigation, menu, closing, error handling and logging), `theme.py` (dark theme, high-DPI scaling, text size), `preferences.py` (the Settings dialog), `widgets.py` (background tasks, hex board and charts drawn on canvases), one module per page in `pages/`. |
| `packaging/` | PyInstaller spec, launcher and icons of the desktop application, the license check, and `release.py` (versions and the `#r` / `#b` / `#v` commit markers); [`release.yml`](../.github/workflows/release.yml) builds the application for every system. |

## Conventions

Player `+1` (X, "white") moves first and connects left–right. Player `-1` (O, "black")
connects top–bottom. Cell `(row, col)` has the index `row * size + col`. Moves are written as
column letter + row number (`C4`).

## Using a trained agent from your own code

```python
from hexzero.agent import AlphaZeroAgent
from hexzero.game import HexState

agent = AlphaZeroAgent.from_checkpoint("runs/hex7/checkpoints/best.pt", simulations=400)
state = HexState(7)
info = agent.analyse(state)          # best move, expected result (-1..1), top moves, principal variation
state.play(info.action)

 for engines that pass a 2-D board (rows of 1 / -1 / 0) and the legal (row, col) moves:
move_function = agent.as_engine_machine()
```

# Performance notes

* On CPU, small networks are latency-bound. `selfplay.num_workers = -1` (default) runs
  several single-threaded self-play processes, which was about 4× faster than one
  multi-threaded process on an 8-core machine. On a CUDA GPU it batches in-process
  instead. On Apple Silicon (MPS) self-play also uses CPU workers; training uses MPS.
* The `hex7` template needs about 10 to 30 s per iteration on an 8-core CPU or Apple Silicon Mac
  (the Templates page shows the estimate for your computer). `hex9`/`hex11` are meant for a GPU.

# Outputs of a run (`runs/<run_name>/`)

`config.json` (the settings, including a learning rate lowered by an automatic recovery), `template.json`
(the template it was started from), `train.log`, `metrics.jsonl` (one line per iteration, including the
device and computer it ran on), `status.json` (live state), `tensorboard/` (if installed),
`replay_buffer.npz`, `checkpoints/{latest,best,iter_XXXX}.pt`, `games/{selfplay,eval}_iter_XXXX.json`
(stored games for review). What the software learned is kept in `learning/` (`knowledge.json`,
`changes.jsonl`, `settings.json`).

To stop a run cleanly from anywhere, create an empty file named `STOP` in its run directory:
it stops after the current iteration. Games saved from the GUI go to `saved_games/`.

The [Disk space](gui.md#disk-space) section of the GUI page says which of these files can be removed.
