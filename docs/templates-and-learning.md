[Documentation](README.md) - [Main README](../README.md)

# Templates and learning

A template is a TOML file that describes a training run. The base templates ship with the program
([`hexzero/base_templates/`](../hexzero/base_templates)); your own templates are kept in `templates/` of the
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

Every key is documented in the GUI editor and in [`hexzero/templates.py`](../hexzero/templates.py)
(`SCHEMA`); the defaults are in [`hexzero/config.py`](../hexzero/config.py). Settings that can never work,
such as a replay buffer smaller than the size at which training starts, are rejected with a clear message.

# How the software learns

HexAlphaZero improves with use. The learning engine
([`hexzero/learning.py`](../hexzero/learning.py)) reads what every run recorded (`config.json`,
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
Templates page or in **File > Settings...**. "Likely" findings appear as suggestions with an **Apply** button. Runs from another
computer are not mixed into the speed measurements.

Running runs are never changed, with one exception that protects them: if the loss becomes invalid
(NaN), the pipeline restores the last good checkpoint, halves the learning rate, stores the new rate in
the run's `config.json` and continues. After three such recoveries it stops with a clear error.

To give the software evidence for a hyperparameter, copy a template, change only that value, and train
both versions (ideally three runs each) on the same computer.
