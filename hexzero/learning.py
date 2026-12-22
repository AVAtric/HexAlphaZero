"""The learning engine: the software learns from every training run in the project.

It reads what runs recorded (``config.json``, ``metrics.jsonl``, ``status.json``, ``template.json``)
and derives

* a **speed model** of this computer (self-play throughput, training step time per device,
  evaluation cost, game length), used for the time estimates in the template editor and wizard;
* **insights** with a confidence level and the evidence behind them, for example that a learning
  rate made a network diverge, that the Apple GPU trains this network size faster than the CPU, or
  that one value of a hyperparameter reached competence faster than another in controlled runs.

Confidence levels:

``certain``     the evidence passes a strict test (e.g. an exact rank test with p <= 0.05 and an
                effect of at least 25 %, or a measured divergence). Only these are applied
                automatically, and only to templates that allow it ("adaptive"); every change is
                logged and can be reverted.
``likely``      suggestive evidence; shown with an "Apply" button, never applied automatically.
``observation`` information about a run or a hint how to collect evidence.

Nothing here changes a running run; the only in-run adaptation (lowering the learning rate after a
diverged loss) lives in the pipeline.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import statistics
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from .games import game_of, get_game
from .pipeline import STATUS_FILE, TEMPLATE_FILE, machine_id, write_json_atomic
from .templates import flatten
from .fileio import replace_file

LEARNING_DIR = "learning"
REF_COST = 715_008.0                 # net_cost() of the reference 7x7 template (5 blocks x 48 channels)
COMPETENCE = 0.9                     # "competent": scores >= 90 % against the rollout-MCTS baseline

# Defaults measured on the reference machine (Apple Silicon, 10 cores, 7x7 / 5x48), used until this
# computer has produced its own measurements.
PRIOR = {
    # Times follow  t(x) = a + b * x  with x = cost / REF_COST: a fixed part (Python, search, kernel
    # launches) plus a part proportional to the network cost. The prior splits t(1) by "fixed".
    "selfplay_rate_per_worker": 2100.0,   # network evaluations per second and self-play worker at REF_COST
    "selfplay_fixed": 0.35,
    # Self-play in the training process, all games batched (selfplay.num_workers = 0). Measured on an
    # Apple M-series Mac (hex7 and hex11 templates): 188 / 1404 us per evaluation on the CPU, 108 / 211 us
    # on MPS, i.e. the search in Python dominates on a GPU. CUDA is assumed to behave like MPS.
    "inprocess_rate": {"cpu": 5300.0, "mps": 9300.0, "cuda": 12000.0},
    "inprocess_fixed": {"cpu": 0.6, "mps": 0.94, "cuda": 0.9},
    "train_step": {"cpu": 0.32, "mps": 0.047, "cuda": 0.02},  # seconds per step, batch 256 at REF_COST
    "train_fixed": 0.3,
    "eval_exponent": 0.6,                 # evaluation work grows sub-linearly with the network cost
    "positions_per_sim": 0.62,            # network evaluations per simulation (cache and tree reuse save some)
    "length_ratio": 0.45,                 # average self-play game length / board cells
    "eval_cost": 2.2e-4,                  # seconds per evaluation unit (see advisor.eval_units)
    "overhead": 0.6,                      # seconds per iteration for checkpoints and bookkeeping
}

# Hyperparameters the engine compares between runs. Runs must agree on all others to be compared.
AB_PARAMS = ["train.lr", "mcts.num_simulations", "selfplay.games_per_iteration", "train.sample_reuse",
             "train.batch_size", "mcts.c_puct_init", "mcts.dirichlet_alpha", "mcts.full_search_prob",
             "train.replay_capacity", "mcts.fast_simulations"]
AB_FIXED = ["game.name", "game.board_size", "model.blocks", "model.channels", "eval.baseline", "eval.baseline_simulations",
            "eval.simulations", "eval.games"]


def size_key(values: dict) -> str:
    """Key of a game and board size in the knowledge (Hex keeps the plain size of older versions)."""
    return get_game(game_of(values)).size_key(values["game"]["board_size"])


MIN_LENGTH_ITERATIONS = 3   # runs shorter than this say nothing about the game length of trained play


def prior_length_ratio(game: str) -> float:
    """Average self-play game length / squares before any run measured it."""
    return get_game(game).planning.length_ratio


def board_text(game: str, n: int) -> str:
    return get_game(game).board_text(n)


def dirichlet_alpha(game: str, n: int) -> float:
    """About 10 / legal moves (see ``Planning.branching`` of each game)."""
    return get_game(game).dirichlet_alpha(n)


def net_cost(values: dict) -> float:
    """Relative cost of one network evaluation (convolutions dominate: blocks x channels^2 x cells)."""
    m, n = values["model"], values["game"]["board_size"]
    return float(max(1, m["blocks"]) * m["channels"] ** 2 * n * n
                 + (m.get("policy_channels", 32) + m.get("value_channels", 32)) * m["channels"] * n * n)


def avg_sims(values: dict) -> float:
    mc = values["mcts"]
    return mc["full_search_prob"] * mc["num_simulations"] + (1 - mc["full_search_prob"]) * mc["fast_simulations"]


def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _median(xs: list[float]) -> float:
    return float(statistics.median(xs))


# ----------------------------------------------------------------------------- statistics
def mann_whitney_p(fast: list[float], slow: list[float]) -> float:
    """Exact one-sided p-value that ``fast`` tends to be smaller than ``slow`` (Mann-Whitney U,
    enumerating all group assignments; infinite values are allowed and rank last)."""
    data = [(v, 0) for v in fast] + [(v, 1) for v in slow]
    order = sorted(range(len(data)), key=lambda i: data[i][0])
    ranks = [0.0] * len(data)
    i = 0
    while i < len(order):  # average ranks for ties
        j = i
        while j + 1 < len(order) and data[order[j + 1]][0] == data[order[i]][0]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    observed = sum(ranks[: len(fast)])
    if len(data) > 20:  # normal approximation for larger samples
        n1, n2 = len(fast), len(slow)
        mean, sd = n1 * (n1 + n2 + 1) / 2, math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)
        return 0.5 * (1 + math.erf((observed - mean + 0.5) / (sd * math.sqrt(2))))
    combos = list(itertools.combinations(ranks, len(fast)))
    return sum(1 for c in combos if sum(c) <= observed + 1e-9) / len(combos)


def permutation_p(a: np.ndarray, b: np.ndarray, rounds: int = 4000, seed: int = 0) -> float:
    """One-sided p-value that mean(a) < mean(b) by chance (random relabelling)."""
    rng = np.random.default_rng(seed)
    pooled = np.concatenate([a, b])
    observed = a.mean() - b.mean()
    hits = 0
    for _ in range(rounds):
        rng.shuffle(pooled)
        if pooled[: len(a)].mean() - pooled[len(a):].mean() <= observed:
            hits += 1
    return (hits + 1) / (rounds + 1)


def fit_linear(points: list[tuple[float, float]], prior_fixed: float) -> tuple[float, float]:
    """Fit ``t = a + b * x`` (x = cost relative to REF_COST, t = seconds) with a, b >= 0.

    With measurements at clearly different costs both parts are fitted; otherwise the prior split
    between fixed and cost-proportional time is kept and only the overall speed is fitted (a computer
    that is twice as fast is twice as fast at every size)."""
    xs = np.array([p[0] for p in points], dtype=float)
    ts = np.array([p[1] for p in points], dtype=float)
    if len(points) >= 2 and xs.max() / xs.min() > 1.5:
        b, a = np.polyfit(xs, ts, 1)
        if a > 0 and b > 0:
            return float(a), float(b)
    scale = float(np.median(ts / (prior_fixed + (1 - prior_fixed) * xs)))
    return prior_fixed * scale, (1 - prior_fixed) * scale


EXTRAPOLATE = 3.0   # a fitted speed model is trusted within this factor of its measured costs


def linear_time(model: dict, x: float) -> float:
    """Seconds at relative cost ``x`` from a model ``t = a + b x``. Far outside the measured costs
    the fitted slope is not reliable: the time is then anchored at the nearest measured cost and
    extrapolated with the prior's split between fixed and cost-proportional time (``model["fixed"]``)."""
    xs = [c / REF_COST for c in model.get("costs") or ()]
    fixed = model.get("fixed")
    if not xs or fixed is None or min(xs) / EXTRAPOLATE <= x <= max(xs) * EXTRAPOLATE:
        return model["a"] + model["b"] * x
    x0 = min(max(x, min(xs)), max(xs))
    shape = lambda v: fixed + (1 - fixed) * v  # noqa: E731
    return (model["a"] + model["b"] * x0) * shape(x) / shape(x0)


def near_value(component: dict, x: float, factor: float = 3.0) -> tuple[float, bool]:
    """Median of the measurements taken within ``factor`` of ``x`` (else the prior), and whether it
    is measured."""
    vals = [v for px, v in component["points"] if px / factor <= x <= px * factor]
    return (_median(vals), True) if vals else (component["prior"], False)


# ----------------------------------------------------------------------------- run summaries
def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _read_metrics(path: Path) -> list[dict]:
    rows = []
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue  # a line that is being written
    except OSError:
        pass
    return rows


def summarize_run(run: Path) -> dict | None:
    cfg = _read_json(run / "config.json")
    rows = _read_metrics(run / "metrics.jsonl")
    if not isinstance(cfg, dict) or not rows:
        return None
    status = _read_json(run / STATUS_FILE) or {}
    origin = _read_json(run / TEMPLATE_FILE) or {}
    n = cfg["game"]["board_size"]
    cost = net_cost(cfg)
    sims = avg_sims(cfg)
    flat = flatten(cfg)
    legacy_workers = status.get("selfplay_workers")
    out: dict[str, Any] = {
        "name": run.name, "template": origin.get("template"), "game": game_of(cfg), "size_key": size_key(cfg),
        "board_size": n, "cost": cost, "sims": sims,
        "values": {**{k: flat.get(k) for k in AB_PARAMS + AB_FIXED}, "game.name": game_of(cfg)},
        "config_lr": cfg["train"]["lr"], "iterations": len(rows), "planned": cfg["train"]["iterations"],
        "machine": rows[-1].get("machine") or status.get("machine"), "selfplay": [], "train": [],
        "length_ratio": [], "positions_per_sim": [], "eval": [], "overhead": [], "divergences": [],
        "state": status.get("state"),
    }
    elapsed = 0.0
    curve = []
    first_train = None
    for r in rows:
        secs = r.get("selfplay/seconds")
        workers = r.get("selfplay/workers", legacy_workers)
        if workers:  # older runs recorded idle workers too (more workers than games)
            workers = min(int(workers), cfg["selfplay"]["games_per_iteration"])
        machine = r.get("machine")
        if _finite(secs) and secs > 0 and _finite(r.get("selfplay/nn_positions_per_sec")) and workers is not None:
            out["selfplay"].append({"rate": r["selfplay/nn_positions_per_sec"], "workers": int(workers),
                                    "device": r.get("device"), "machine": machine})
            moves = r.get("selfplay/moves_per_sec", 0) * secs
            if moves > 0 and sims > 0:
                out["positions_per_sim"].append(r["selfplay/nn_positions_per_sec"] * secs / moves / sims)
        if _finite(r.get("selfplay/avg_game_length")):
            out["length_ratio"].append(r["selfplay/avg_game_length"] / (n * n))
        steps = r.get("train/steps")
        if _finite(steps) and steps > 0 and _finite(r.get("train/seconds")):
            first_train = r["iteration"] if first_train is None else first_train
            if r.get("device"):  # older runs did not record the device of each iteration
                out["train"].append({"sec_per_step": r["train/seconds"] / steps, "device": r["device"],
                                     "batch": cfg["train"]["batch_size"], "machine": machine})
        loss = r.get("train/loss")
        if r.get("train/diverged") or (loss is not None and not _finite(loss)):
            out["divergences"].append({"iteration": r["iteration"],
                                       "lr": (r.get("train/lr_after_recovery") or 0) * 2 or r.get("train/lr")})
        it_s = r.get("iteration_seconds")
        if _finite(it_s) and _finite(secs):
            rest = it_s - secs - (r.get("train/seconds") or 0.0)
            (out["eval"] if "eval/vs_best_score" in r else out["overhead"]).append(max(0.0, rest))
            elapsed += it_s
        if _finite(r.get("eval/vs_rollout_score")):
            curve.append((elapsed, r["iteration"], r["eval/vs_rollout_score"]))
    out["first_train_iteration"] = first_train
    out["elapsed"] = elapsed
    out["curve"] = curve
    reached = next((c for c in curve if c[2] >= COMPETENCE), None)
    out["time_to_competence"] = reached[0] if reached else None
    out["iterations_to_competence"] = reached[1] + 1 if reached else None
    evals = [r for r in rows if "eval/accepted" in r]
    out["late_acceptance"] = (sum(r["eval/accepted"] for r in evals[-5:]) / len(evals[-5:])) if len(evals) >= 3 else None
    late = [r["selfplay/first_player_winrate"] for r in rows[-20:] if _finite(r.get("selfplay/first_player_winrate"))]
    out["first_player_winrate"] = _median(late) if late else None
    eval_secs = out["eval"]
    total_eval = sum(eval_secs)
    out["eval_share"] = total_eval / elapsed if elapsed > 0 and len(eval_secs) >= 3 else None
    ev = cfg["eval"]
    length = (_median(out["length_ratio"]) if out["length_ratio"] else prior_length_ratio(out["game"])) * n * n
    units = eval_units(ev["games"], length, ev["simulations"], ev["baseline_simulations"] if ev["baseline"] == "rollout" else 0,
                       n, cost)
    out["eval_cost"] = [s / units for s in eval_secs if s > 0] if units > 0 else []
    return out


def eval_units(games: int, length: float, sims: int, baseline_sims: int, n: int, cost: float,
               exponent: float = PRIOR["eval_exponent"]) -> float:
    """Work of one evaluation: a match against the previous best network (both sides search with the
    network) plus a match against the rollout MCTS (half of the moves search with random rollouts)."""
    nn = games * length * sims * (cost / REF_COST) ** exponent
    rollout = games * length / 2 * baseline_sims * (n * n / 49) * 0.25
    return 1.5 * nn + rollout


# ----------------------------------------------------------------------------- engine
class LearningEngine:
    """Builds (and caches) the knowledge of a project and keeps the log of template adaptations."""

    def __init__(self, root: Path | str):
        self.root = Path(root).resolve()
        self.runs_dir = self.root / "runs"
        self.dir = self.root / LEARNING_DIR
        self._cache: tuple[Any, dict] | None = None
        self._run_cache: dict[str, tuple[tuple, dict | None]] = {}  # run -> (file signature, summary)
        self._lock = threading.Lock()

    # ------------------------------------------------------------- settings / change log
    def settings(self) -> dict:
        data = _read_json(self.dir / "settings.json")
        return {"auto_adapt": True, **(data if isinstance(data, dict) else {})}

    def set_settings(self, **changes) -> dict:
        data = {**self.settings(), **changes}
        self.dir.mkdir(parents=True, exist_ok=True)
        write_json_atomic(self.dir / "settings.json", data)
        return data

    def changes(self) -> list[dict]:
        return _read_metrics(self.dir / "changes.jsonl")

    def _rewrite_changes(self, items: list[dict]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.dir / f"changes.jsonl.{os.getpid()}.tmp"
        tmp.write_text("".join(json.dumps(c) + "\n" for c in items), encoding="utf-8")
        replace_file(tmp, self.dir / "changes.jsonl")

    def log_change(self, entry: dict) -> dict:
        entry = {"id": f"c{int(time.time() * 1000):x}{len(self.changes()):03d}", "time": time.time(),
                 "reverted": False, **entry}
        self._rewrite_changes([*self.changes(), entry])
        return entry

    def mark_reverted(self, change_id: str) -> dict:
        items = self.changes()
        for c in items:
            if c["id"] == change_id:
                c["reverted"] = True
                c["reverted_time"] = time.time()
                self._rewrite_changes(items)
                return c
        raise KeyError(change_id)

    # ------------------------------------------------------------- knowledge
    def _signature(self) -> tuple:
        sig = []
        if self.runs_dir.is_dir():
            for run in sorted(self.runs_dir.iterdir()):
                for name in ("metrics.jsonl", "config.json", STATUS_FILE):
                    p = run / name
                    try:
                        st = p.stat()
                        sig.append((run.name, name, st.st_mtime_ns, st.st_size))
                    except OSError:
                        pass
        return tuple(sig)

    def knowledge(self) -> dict:
        with self._lock:
            sig = self._signature()
            if self._cache is not None and self._cache[0] == sig:
                return self._cache[1]
            per_run: dict[str, list] = {}
            for name, *stat in sig:
                per_run.setdefault(name, []).append(tuple(stat))
            runs, cache = [], {}
            if self.runs_dir.is_dir():
                for run in sorted(self.runs_dir.iterdir()):
                    if run.is_dir():
                        run_sig = tuple(per_run.get(run.name, ()))
                        cached = self._run_cache.get(run.name)
                        if cached is not None and cached[0] == run_sig:
                            s = cached[1]  # unchanged since the last build: only a running run is re-read
                        else:
                            try:
                                s = summarize_run(run)
                            except Exception:  # a damaged run must not stop the learning from the others
                                s = None
                        cache[run.name] = (run_sig, s)
                        if s:
                            runs.append(s)
            self._run_cache = cache
            k = build_knowledge(runs, machine_id())
            self._cache = (sig, k)
            try:
                self.dir.mkdir(parents=True, exist_ok=True)
                write_json_atomic(self.dir / "knowledge.json", k)
            except OSError:
                pass
            return k


def _same_machine(item_machine: str | None, here: str) -> bool:
    return item_machine is None or item_machine == here  # runs from older versions: assume this computer


def build_knowledge(runs: list[dict], here: str) -> dict:
    speed = _speed_model(runs, here)
    insights = []
    insights += _divergence_insights(runs)
    insights += _device_insights(runs, here)
    insights += _ab_insights(runs, here)
    insights += _run_observations(runs)
    order = {"certain": 0, "likely": 1, "observation": 2}
    insights.sort(key=lambda i: order[i["confidence"]])
    competence: dict[str, list] = {}
    for r in runs:
        if r["time_to_competence"] is not None and _same_machine(r["machine"], here):
            competence.setdefault(r["size_key"], []).append(
                {"run": r["name"], "seconds": r["time_to_competence"], "iterations": r["iterations_to_competence"]})
    return {
        "machine": here, "updated": time.time(), "runs_analysed": len(runs),
        "iterations_analysed": sum(r["iterations"] for r in runs),
        "speed": speed, "insights": insights, "competence": competence,
        "runs": [{k: r[k] for k in ("name", "template", "game", "board_size", "iterations", "time_to_competence",
                                    "iterations_to_competence", "eval_share", "first_train_iteration")}
                 for r in runs],
    }


def _component(value: float, samples: int, note: str) -> dict:
    return {"value": value, "source": "measured" if samples else "default", "samples": samples, "note": note}


def _speed_model(runs: list[dict], here: str) -> dict:
    # self-play throughput per worker process (CPU workers), one point per run (median of its iterations)
    pts, inproc = [], {}
    for r in runs:
        rows = [s for s in r["selfplay"] if _same_machine(s["machine"], here)]
        workers = [s for s in rows if s["workers"] > 0]
        if len(workers) >= 2:
            pts.append((r["cost"], _median([s["rate"] / s["workers"] for s in workers[1:] or workers])))
        for s in rows:
            if s["workers"] == 0 and s["device"]:
                inproc.setdefault(s["device"].split(":")[0], []).append((r["cost"], s["rate"]))
    # time per evaluation and worker: t(x) = a + b x
    ref_t = 1.0 / PRIOR["selfplay_rate_per_worker"]
    if pts:
        a, b = fit_linear([(c / REF_COST, 1.0 / rate) for c, rate in pts], PRIOR["selfplay_fixed"])
        selfplay = {"a": a, "b": b, "source": "measured", "samples": len(pts), "costs": [p[0] for p in pts],
                    "fixed": PRIOR["selfplay_fixed"],
                    "note": f"measured in {len(pts)} run(s): {1 / (a + b):,.0f} evaluations/s per worker "
                            "for the 7x7 reference network"}
    else:
        selfplay = {"a": PRIOR["selfplay_fixed"] * ref_t, "b": (1 - PRIOR["selfplay_fixed"]) * ref_t,
                    "source": "default", "samples": 0, "costs": [],
                    "note": "default from the reference machine (no runs measured on this computer yet)"}
    inprocess = {}
    for dev, p in inproc.items():
        fixed = PRIOR["inprocess_fixed"].get(dev, 0.9)
        a, b = fit_linear([(c / REF_COST, 1.0 / rate) for c, rate in p], fixed)
        inprocess[dev] = {"a": a, "b": b, "samples": len(p), "costs": [c for c, _ in p], "fixed": fixed}
    # training step time per device
    train = {}
    for dev in ("cpu", "mps", "cuda"):
        p = [(r["cost"] * t["batch"] / 256 / REF_COST, t["sec_per_step"]) for r in runs for t in r["train"]
             if t["device"].split(":")[0] == dev and _same_machine(t["machine"], here) and t["sec_per_step"] > 0]
        if p:
            a, b = fit_linear(p, PRIOR["train_fixed"])
            train[dev] = {"a": a, "b": b, "source": "measured", "samples": len(p),
                          "costs": sorted({round(x[0] * REF_COST) for x in p}), "fixed": PRIOR["train_fixed"]}
        else:
            s = PRIOR["train_step"][dev]
            train[dev] = {"a": PRIOR["train_fixed"] * s, "b": (1 - PRIOR["train_fixed"]) * s,
                          "source": "default", "samples": 0, "costs": []}
    # Game length changes as the network learns: games of an untrained network are far longer. A run
    # counts from its third iteration on, and its first quarter (the untrained start) is left out.
    lengths: dict[str, list[float]] = {}
    for r in runs:
        lr = r["length_ratio"]
        if len(lr) >= MIN_LENGTH_ITERATIONS:
            lengths.setdefault(r["size_key"], []).append(_median(lr[len(lr) // 4:]))
    all_len = [x for v in lengths.values() for x in v]
    pps = [(r["sims"], _median(r["positions_per_sim"])) for r in runs if r["positions_per_sim"]]
    ev = [(r["cost"], _median(r["eval_cost"])) for r in runs if _same_machine(r["machine"], here) and r["eval_cost"]]
    ov = [x for r in runs if _same_machine(r["machine"], here) for x in r["overhead"]]
    return {
        "selfplay": selfplay, "inprocess": inprocess, "train": train,
        "length_ratio": {"value": _median(all_len) if all_len else PRIOR["length_ratio"],  # Hex: the default
                         "by_size": {k: _median(v) for k, v in lengths.items()}, "samples": len(all_len),
                         "source": "measured" if all_len else "default",
                         "note": "average game length / cells" + (f" from {len(all_len)} run(s)" if all_len else " (default)")},
        # these depend on the size of the search / network: estimates only use points close to the target
        "positions_per_sim": {"points": pps, "prior": PRIOR["positions_per_sim"], "samples": len(pps)},
        "eval_cost": {"points": ev, "prior": PRIOR["eval_cost"], "samples": len(ev)},
        "overhead": _component(_median(ov) if ov else PRIOR["overhead"], len(ov), "seconds per iteration"),
    }


# ----------------------------------------------------------------------------- insight rules
def _insight(id: str, kind: str, confidence: str, title: str, detail: str, scope: dict | None = None,
             params: dict | None = None) -> dict:
    return {"id": id, "kind": kind, "confidence": confidence, "title": title, "detail": detail,
            "scope": scope or {}, "params": params or {}}


def _divergence_insights(runs: list[dict]) -> list[dict]:
    out = []
    worst: dict[tuple, tuple[float, str]] = {}
    for r in runs:
        for d in r["divergences"]:
            lr = d.get("lr") or r["config_lr"]
            key = (r["game"], r["board_size"], round(r["cost"]))
            if key not in worst or lr < worst[key][0]:
                worst[key] = (lr, f"{r['name']} (iteration {d['iteration']})")
    for (game, n, cost), (lr, where) in worst.items():
        board = board_text(game, n)
        out.append(_insight(
            f"divergence:{get_game(game).size_key(n)}:{cost}:{lr:.3g}", "divergence", "certain",
            f"Learning rate {lr:.2g} is too high for {board} with this network size",
            f"The loss became invalid in run {where}; the run recovered by halving the learning rate. "
            f"Templates for {board} with a similar network should start at {lr / 2:.2g} or lower.",
            {"game": game, "board_size": n, "cost": [cost / 2, cost * 2]}, {"max_lr": lr / 2}))
    return out


def _device_insights(runs: list[dict], here: str) -> list[dict]:
    """Compare training step times of cpu and mps (cuda changes self-play too, so it is not compared)."""
    by_dev: dict[str, list[tuple[float, float]]] = {}
    for r in runs:
        for t in r["train"]:
            if _same_machine(t["machine"], here) and t["sec_per_step"] > 0:
                x = r["cost"] * t["batch"] / 256 / REF_COST
                norm = PRIOR["train_fixed"] + (1 - PRIOR["train_fixed"]) * x
                by_dev.setdefault(t["device"].split(":")[0], []).append((r["cost"], t["sec_per_step"] / norm))
    if "cpu" not in by_dev or "mps" not in by_dev or min(len(by_dev["cpu"]), len(by_dev["mps"])) < 8:
        return []
    cpu = np.log([x[1] for x in by_dev["cpu"]])
    mps = np.log([x[1] for x in by_dev["mps"]])
    fast, slow, fast_name, slow_name = (mps, cpu, "mps", "cpu") if mps.mean() < cpu.mean() else (cpu, mps, "cpu", "mps")
    ratio = float(math.exp(np.median(slow) - np.median(fast)))
    p = permutation_p(fast, slow)
    costs = [x[0] for d in by_dev.values() for x in d]
    lo, hi = min(costs) / 2, max(costs) * 2
    names = {"mps": "the Apple GPU (mps)", "cpu": "the CPU"}
    if ratio >= 1.25 and p <= 0.01:
        return [_insight(
            f"train-device:{fast_name}", "train-device", "certain",
            f"Training is {ratio:.1f}x faster on {names[fast_name]} than on {names[slow_name]}",
            f"Measured over {len(fast)} + {len(slow)} training phases on this computer (p = {p:.3f}). "
            f"Self-play runs on CPU workers either way, so this only changes the training phase. "
            f"Applies to networks of similar size.",
            {"cost": [lo, hi]}, {"device": fast_name, "slow": slow_name})]
    return [_insight("train-device-similar", "train-device", "observation",
                     "CPU and Apple GPU train at a similar speed for these network sizes",
                     f"Measured ratio {ratio:.2f} (p = {p:.2f}); no change recommended.", {"cost": [lo, hi]})]


def _ab_insights(runs: list[dict], here: str) -> list[dict]:
    """Controlled comparisons: runs that differ in exactly one hyperparameter."""
    out = []
    pool = [r for r in runs if _same_machine(r["machine"], here) and r["curve"]
            and r["values"].get("eval.baseline") == "rollout"]
    for param in AB_PARAMS:
        others = [k for k in AB_PARAMS + AB_FIXED if k != param]
        groups: dict[tuple, dict[Any, list[dict]]] = {}
        for r in pool:
            key = tuple(r["values"].get(k) for k in others)
            groups.setdefault(key, {}).setdefault(r["values"].get(param), []).append(r)
        for key, by_value in groups.items():
            if len(by_value) < 2:
                continue
            # the two values with the most runs
            (va, ra), (vb, rb) = sorted(by_value.items(), key=lambda kv: -len(kv[1]))[:2]
            ta, tb = _censored_times(ra, rb), _censored_times(rb, ra)
            if not ta or not tb:
                continue
            ma, mb = _median(ta), _median(tb)
            if ma == mb:
                continue
            (best, worse, tbest, tworse) = (va, vb, ta, tb) if ma < mb else (vb, va, tb, ta)
            ratio = (_median(tworse) / _median(tbest)) if math.isfinite(_median(tworse)) else math.inf
            p = mann_whitney_p(tbest, tworse)
            fixed = dict(zip(others, key))
            n, game = fixed["game.board_size"], fixed["game.name"]
            board = board_text(game, n)
            nb, nw = len(tbest), len(tworse)
            label = param.split(".")[-1]
            fmt_t = lambda xs: ", ".join("never" if not math.isfinite(x) else f"{x / 60:.0f} min" for x in sorted(xs))
            detail = (f"On {board} (network {fixed['model.blocks']}x{fixed['model.channels']}), runs with "
                      f"{label} = {best} reached {COMPETENCE:.0%} against the MCTS baseline after {fmt_t(tbest)}; "
                      f"with {label} = {worse} after {fmt_t(tworse)} (training time; exact rank test p = {p:.2f}).")
            if nb >= 3 and nw >= 3 and p <= 0.05 and ratio >= 1.25:
                conf = "certain"
            elif nb >= 2 and nw >= 2 and p <= 0.2 and ratio >= 1.25:
                conf = "likely"
                detail += " More runs are needed before the software changes templates automatically."
            else:
                conf = "observation"
                need = max(0, 3 - nb) + max(0, 3 - nw)
                detail += (f" Not enough evidence yet: {need} more run(s) that differ only in this value "
                           "(copy the template, change just this value, train both) let the software decide.")
            out.append(_insight(f"ab:{param}:{best}>{worse}:{get_game(game).size_key(n)}", "ab", conf,
                                f"{label} = {best} learned faster than {label} = {worse} on {board}", detail,
                                {"game": game, "board_size": n, "fixed": {k: fixed[k] for k in ("model.blocks", "model.channels")}},
                                {"param": param, "better": best, "worse": worse}))
    return out


def _censored_times(group: list[dict], other: list[dict]) -> list[float]:
    """Time to competence; runs that never got there count as 'never' (infinite) if they trained at
    least as long as the slowest successful run of the other group, otherwise they are inconclusive."""
    limit = max((r["time_to_competence"] for r in other if r["time_to_competence"] is not None), default=None)
    out = []
    for r in group:
        if r["time_to_competence"] is not None:
            out.append(r["time_to_competence"])
        elif limit is not None and r["elapsed"] >= limit:
            out.append(math.inf)
    return out


def _run_observations(runs: list[dict]) -> list[dict]:
    out = []
    for r in runs:
        if (r["state"] in ("finished", "stopped") and r["late_acceptance"] is not None
                and r["late_acceptance"] >= 0.6 and r["iterations"] >= 10):
            out.append(_insight(f"keep-training:{r['name']}", "keep-training", "observation",
                                f"Run {r['name']} was still improving when it ended",
                                f"The new network beat the previous best in {r['late_acceptance']:.0%} of the last "
                                f"evaluations. Resume it with more iterations to get a stronger agent."))
        if r["first_train_iteration"] is not None and r["first_train_iteration"] >= 2:
            out.append(_insight(f"slow-start:{r['name']}", "slow-start", "observation",
                                f"Run {r['name']} waited {r['first_train_iteration']} iterations before training",
                                "train.min_replay_size was larger than the samples of one iteration. The template "
                                "check suggests a value that starts training after the first iteration.",
                                {"game": r["game"], "board_size": r["board_size"]}))
        if r["eval_share"] is not None and r["eval_share"] > 0.35:
            out.append(_insight(f"eval-share:{r['name']}", "eval-share", "observation",
                                f"Evaluation took {r['eval_share']:.0%} of the time of run {r['name']}",
                                "Evaluating less often (a larger eval.every) or with fewer games / baseline "
                                "simulations leaves more time for learning.", {"game": r["game"], "board_size": r["board_size"]}))
    return out


# ----------------------------------------------------------------------------- applying insights
def changes_for(insight: dict, values: dict) -> dict[str, Any]:
    """The template changes an insight recommends for a template (empty if it does not apply)."""
    flat = flatten(values)
    scope, params = insight.get("scope", {}), insight.get("params", {})
    n, cost = values["game"]["board_size"], net_cost(values)
    if scope.get("game", "hex") != game_of(values):  # insights of older versions are all about Hex
        return {}
    if "board_size" in scope and scope["board_size"] != n:
        return {}
    if "cost" in scope and not scope["cost"][0] <= cost <= scope["cost"][1]:
        return {}
    for k, v in scope.get("fixed", {}).items():
        if flat.get(k) != v:
            return {}
    kind = insight["kind"]
    if kind == "divergence" and flat["train.lr"] > params["max_lr"]:
        lr = float(f"{params['max_lr']:.3g}")
        return {"train.lr": lr, "train.min_lr": min(flat["train.min_lr"], lr)}
    if kind == "train-device" and "device" in params:
        if _resolved(flat["device"]) == params["slow"]:
            return {"device": params["device"]}
    if kind == "ab" and flat.get(params["param"]) == params["worse"]:
        return {params["param"]: params["better"]}
    return {}


def _resolved(device: str) -> str:
    if device != "auto":
        return device.split(":")[0]
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"
