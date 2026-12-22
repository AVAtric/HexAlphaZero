"""Advice for templates: time estimates, checks with suggested fixes, and the template wizard.

Everything here uses the knowledge of :mod:`hexzero.learning`, so estimates and suggestions get
more accurate with every run trained on this computer.
"""
from __future__ import annotations

import math
import os

from .config import Config, config_from_dict, validate
from .games import game_of, get_game
from .learning import (COMPETENCE, PRIOR, REF_COST, _resolved, avg_sims, board_text, changes_for, dirichlet_alpha,
                       eval_units, linear_time, near_value, net_cost, prior_length_ratio, size_key)
from .templates import flatten, unflatten


def hardware() -> dict:
    import torch
    cpus = os.cpu_count() or 1
    return {"cpus": cpus, "cuda": torch.cuda.is_available(),
            "cuda_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "mps": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
            "auto_workers": max(1, (cpus * 3) // 4)}


def _workers(values: dict, device: str) -> int:
    w = values["selfplay"]["num_workers"]
    if w < 0:
        return 0 if device == "cuda" else max(1, ((os.cpu_count() or 1) * 3) // 4)
    return w


# ----------------------------------------------------------------------------- estimate
def estimate(values: dict, knowledge: dict) -> dict:
    """Seconds per iteration (self-play, training, amortised evaluation, overhead) and total time."""
    speed = knowledge["speed"]
    n = values["game"]["board_size"]
    cost = net_cost(values)
    device = _resolved(values.get("device", "auto"))
    workers = _workers(values, device)
    # game length depends on the game and the size
    ratio = speed["length_ratio"]["by_size"].get(size_key(values), prior_length_ratio(game_of(values)))
    length = max(1.0, ratio * n * n)
    sp, t, ev = values["selfplay"], values["train"], values["eval"]
    pps, _ = near_value(speed["positions_per_sim"], avg_sims(values), 2.0)
    positions = sp["games_per_iteration"] * length * avg_sims(values) * pps
    measured, notes = [], []
    if workers > 0:
        model = speed["selfplay"]
        rate = workers / linear_time(model, cost / REF_COST)
        near = any(c / 3 <= cost <= c * 3 for c in model.get("costs", []))
        measured.append(model["source"] == "measured" and near)
    else:
        model = speed["inprocess"].get(device)
        if model:
            rate = 1.0 / linear_time(model, cost / REF_COST)
        else:
            t_ref = 1.0 / PRIOR["inprocess_rate"].get(device, 3000.0)
            rate = 1.0 / (t_ref * (PRIOR["inprocess_fixed"] + (1 - PRIOR["inprocess_fixed"]) * cost / REF_COST))
        measured.append(bool(model) and any(c / 3 <= cost <= c * 3 for c in model.get("costs", [])))
    selfplay_s = positions / max(rate, 1e-9)
    samples = sp["games_per_iteration"] * length * values["mcts"]["full_search_prob"]
    steps = t["steps_per_iteration"] or math.ceil(samples * t["sample_reuse"] / t["batch_size"])
    tm = speed["train"].get(device) or speed["train"]["cpu"]
    x_train = cost * t["batch_size"] / 256 / REF_COST
    step_s = linear_time(tm, x_train)
    measured.append(tm["source"] == "measured" and any(c / 3 <= x_train * REF_COST <= c * 3 for c in tm["costs"]))
    train_s = steps * step_s
    eval_s = 0.0
    if ev["every"] > 0:
        units = eval_units(ev["games"], length, ev["simulations"],
                           ev["baseline_simulations"] if ev["baseline"] == "rollout" else 0, n, cost)
        per_unit, ok = near_value(speed["eval_cost"], cost)
        eval_s = units * per_unit
        measured.append(ok)
    overhead = speed["overhead"]["value"]
    per_iter = selfplay_s + train_s + (eval_s / ev["every"] if ev["every"] > 0 else 0.0) + overhead
    total = per_iter * t["iterations"]
    share = sum(measured) / len(measured)
    confidence = "measured" if share == 1 else ("partly measured" if share > 0 else "rough")
    spread = {"measured": 1.3, "partly measured": 1.6, "rough": 2.5}[confidence]
    if confidence == "rough":
        notes.append("No runs of a similar size were measured on this computer yet: the estimate uses "
                     "defaults from a reference machine and can be off by a factor of 2 or more.")
    return {
        "selfplay_s": selfplay_s, "train_s": train_s, "eval_s": eval_s, "eval_amortised_s":
        eval_s / ev["every"] if ev["every"] > 0 else 0.0, "overhead_s": overhead, "iteration_s": per_iter,
        "total_s": total, "total_hours": total / 3600, "range_hours": [total / spread / 3600, total * spread / 3600],
        "confidence": confidence, "samples_per_iteration": samples, "steps_per_iteration": steps,
        "game_length": length, "workers": workers, "device": device, "notes": notes,
        "eval_share": (eval_s / ev["every"]) / per_iter if ev["every"] > 0 and per_iter > 0 else 0.0,
    }


# ----------------------------------------------------------------------------- checks
def check(values: dict, knowledge: dict, est: dict | None = None) -> list[dict]:
    """Problems and improvements for a template, each with an optional fix (``{"key": value}``)."""
    est = est or estimate(values, knowledge)
    flat = flatten(values)
    out: list[dict] = []
    n = flat["game.board_size"]
    game = flat.get("game.name") or "hex"
    samples = est["samples_per_iteration"]

    def add(severity: str, message: str, fix: dict | None = None, source: str = "check", id: str = ""):
        out.append({"severity": severity, "message": message, "fix": fix or None, "source": source,
                    "id": id or message[:40]})

    if flat["train.min_replay_size"] > 2.5 * samples:
        iters = math.ceil(flat["train.min_replay_size"] / max(samples, 1))
        add("warning" if iters > max(3, 0.05 * flat["train.iterations"]) else "tip", f"Training only starts after about {iters} iterations: one iteration produces about "
                       f"{samples:,.0f} samples, the minimum buffer is {flat['train.min_replay_size']:,}.",
            {"train.min_replay_size": int(max(flat["train.batch_size"], round(samples, -1)))}, id="min-replay")
    if flat["train.replay_capacity"] < 3 * samples:
        add("warning", f"The replay buffer holds less than 3 iterations of samples (~{samples:,.0f} per "
                       "iteration): samples are overwritten before they are used much.",
            {"train.replay_capacity": int(max(flat["train.min_replay_size"], round(samples * 20, -3)))},
            id="replay-small")
    if flat["selfplay.concurrent_games"] > flat["selfplay.games_per_iteration"]:
        add("tip", "More concurrent games than games per iteration has no effect.",
            {"selfplay.concurrent_games": flat["selfplay.games_per_iteration"]}, id="concurrent")
    if flat["eval.every"] > 0 and flat["eval.games"] % 2:
        add("tip", "An odd number of evaluation games gives one colour an extra game.",
            {"eval.games": flat["eval.games"] + 1}, id="eval-odd")
    if flat["mcts.fast_simulations"] > flat["mcts.num_simulations"]:
        add("warning", "Fast searches use more simulations than full searches.",
            {"mcts.fast_simulations": max(1, flat["mcts.num_simulations"] // 5)}, id="fast-sims")
    if est["eval_share"] > 0.35 and flat["eval.every"] > 0:
        every = math.ceil(flat["eval.every"] * est["eval_share"] / 0.15)
        add("tip", f"Evaluation takes about {est['eval_share']:.0%} of the training time. Evaluating every "
                   f"{every} iterations keeps it near 15 %.", {"eval.every": every}, id="eval-share")
    if flat["eval.every"] > 0 and flat["train.iterations"] // flat["eval.every"] < 3:
        every = max(1, flat["train.iterations"] // 5)
        add("tip", f"Only {flat['train.iterations'] // flat['eval.every']} evaluation(s) in {flat['train.iterations']} "
                   "iterations: the progress charts will have few points.", {"eval.every": every}, id="eval-rare")
    alpha = dirichlet_alpha(game, n)
    if not alpha / 3 <= flat["mcts.dirichlet_alpha"] <= alpha * 3:
        add("tip", f"Dirichlet alpha {flat['mcts.dirichlet_alpha']} is far from the usual ~10 / legal moves "
                   f"(~{alpha:.2f} for {board_text(game, n)}).", {"mcts.dirichlet_alpha": round(alpha, 2)}, id="alpha")
    total_steps = est["steps_per_iteration"] * flat["train.iterations"]
    if flat["train.warmup_steps"] > total_steps / 2:
        add("tip", "The learning-rate warm-up is longer than half of all training steps.",
            {"train.warmup_steps": max(1, total_steps // 20)}, id="warmup")
    hw = knowledge.get("hardware") or {}
    if n >= (9 if game == "hex" else 10) and not (hw.get("cuda") or hw.get("mps")):
        better = "7x7" if game == "hex" else "6x6 or 8x8"
        add("warning", f"{n}x{n} without a GPU will train very slowly; {better} is a better start on a CPU.", id="gpu")
    if est["total_hours"] > 48:
        add("tip", f"About {est['total_hours'] / 24:.1f} days of training. Runs can be stopped and resumed "
                   "at any time.", id="long")
    for ins in knowledge.get("insights", []):
        if ins["confidence"] in ("certain", "likely"):
            fix = changes_for(ins, values)
            if fix:
                add("learned", f"{ins['title']}. {ins['detail']}", fix, source=ins["confidence"], id=ins["id"])
    return out


# ----------------------------------------------------------------------------- wizard
# Board-size profiles: (blocks, channels, sims, fast sims, games, concurrent, batch, eval sims, baseline sims)
PROFILES = [
    (5, (3, 32, 64, 16, 96, 16, 128, 50, 200)),
    (7, (5, 48, 160, 32, 128, 16, 256, 100, 400)),
    (9, (8, 64, 300, 64, 256, 32, 512, 200, 800)),
    (11, (10, 96, 400, 80, 256, 32, 512, 300, 1200)),
    (13, (12, 128, 500, 100, 384, 48, 1024, 400, 1600)),
    (99, (15, 160, 600, 120, 512, 64, 1024, 400, 2000)),
]
GOALS = {
    "test": "Quick test: check that everything works (minutes, weak agent)",
    "casual": "Good agent with moderate effort (smaller network, fits a shorter time budget)",
    "strong": "As strong as possible (full network, uses the whole time budget)",
}


def wizard(answers: dict, knowledge: dict) -> dict:
    """Turn a few plain questions into a complete, checked template with explanations."""
    goal = answers.get("goal", "casual")
    if goal not in GOALS:
        raise ValueError(f"goal must be one of {', '.join(GOALS)}")
    spec = get_game(answers.get("game"))
    n = int(answers.get("board_size", spec.default_size))
    spec.check_size(n)
    hours = float(answers.get("hours", 2.0))
    if not 0.02 <= hours <= 24 * 60:
        raise ValueError("time budget must be between 1 minute and 60 days")
    device = answers.get("device", "auto") or "auto"
    hw = knowledge.get("hardware") or hardware()
    why: dict[str, str] = {}

    # Checkers: the squares a piece can use are half the board, and the branching is small: the
    # Hex profile of a board with about as many cells as dark squares fits
    profile_size = n if spec.name == "hex" else {6: 5, 8: 7, 10: 9}[n]
    blocks, ch, sims, fast, games, conc, batch, ev_sims, base_sims = next(p for size, p in PROFILES if profile_size <= size)
    if goal == "test":
        blocks, ch, sims, fast, games, conc, batch, ev_sims, base_sims = 2, 16, 32, 8, 24, 12, 64, 16, 32
        why["model.blocks"] = "A tiny network: the goal is to check the pipeline, not to play well."
    elif goal == "casual":
        blocks, ch = max(2, round(blocks * 0.6)), max(16, int(ch * 0.75) // 8 * 8)
        sims, fast, games = max(32, int(sims * 0.6)), max(8, int(fast * 0.6)), max(32, int(games * 0.75))
        why["model.blocks"] = (f"A medium network ({blocks} blocks x {ch} channels) learns quickly and is "
                               f"strong enough to beat casual players on {n}x{n}.")
    else:
        why["model.blocks"] = (f"The full network for {n}x{n} ({blocks} blocks x {ch} channels): more capacity "
                               "for strong play, at a higher cost per move.")
    v = Config().to_dict()
    name = answers.get("name") or f"{spec.name}{n}-{goal}"
    v["run_name"] = name
    v["device"] = device
    v["tensorboard"] = False
    v["game"]["name"] = spec.name
    v["game"]["board_size"] = n
    v["model"].update(blocks=blocks, channels=ch)
    v["mcts"].update(num_simulations=sims, fast_simulations=fast, dirichlet_alpha=round(dirichlet_alpha(spec.name, n), 2),
                     leaf_batch_size=8 if profile_size <= 7 else 16)
    v["selfplay"].update(games_per_iteration=games, concurrent_games=min(conc, games), num_workers=-1,
                         temperature_moves=max(2, n + 1) if spec.name == "hex" else 2 * n)
    v["train"].update(batch_size=batch, iterations=1)
    v["eval"].update(games=10 if goal == "test" else 40, simulations=ev_sims, baseline_simulations=base_sims)
    why["mcts.num_simulations"] = (f"{sims} simulations per full search: enough for good training targets on "
                                   f"{n}x{n} without making self-play too slow. A quarter of the moves use the "
                                   f"full search and become training data, the others a fast {fast}-simulation search.")
    why["mcts.dirichlet_alpha"] = "Exploration noise scaled to the number of legal moves (about 10 / moves)."
    why["selfplay.games_per_iteration"] = f"{games} self-play games per iteration give a stable training signal."
    why["selfplay.num_workers"] = (f"Automatic: {hw.get('auto_workers', '?')} CPU worker processes on this "
                                   f"{hw.get('cpus', '?')}-core computer" + (", or batched on the NVIDIA GPU." if hw.get("cuda") else "."))

    learned = []
    for ins in knowledge.get("insights", []):  # certain findings are always applied in the wizard
        if ins["confidence"] == "certain":
            fix = changes_for(ins, v)
            if fix:
                flat = flatten(v)
                flat.update(fix)
                v = unflatten(flat)
                learned.append({"title": ins["title"], "detail": ins["detail"], "changes": fix})
    if device == "auto" and not any("device" in item["changes"] for item in learned):
        why["device"] = ("Automatic: " + ("the NVIDIA GPU" if hw.get("cuda") else "the Apple GPU (mps) for training, "
                         "CPU workers for self-play" if hw.get("mps") else "the CPU") + ".")
    elif device != "auto":
        why["device"] = f"Trains on {device}, as chosen."

    # sizes that depend on the samples per iteration and on the measured speed
    est1 = estimate(v, knowledge)
    samples = est1["samples_per_iteration"]
    v["train"]["min_replay_size"] = int(max(batch, round(samples, -1)))
    v["train"]["replay_capacity"] = int(min(1_000_000, max(20_000, round(samples * 25, -3))))
    v["train"]["warmup_steps"] = 10 if goal == "test" else 50
    why["train.min_replay_size"] = (f"About one iteration of samples (~{samples:,.0f}): training starts right "
                                    "after the first iteration.")
    why["train.replay_capacity"] = "About 25 iterations of samples: old games are forgotten as the network improves."
    base_iter = est1["selfplay_s"] + est1["train_s"] + est1["overhead_s"]
    ev_s = est1["eval_s"]
    budget = hours * 3600
    lo = {"test": 2, "casual": 10, "strong": 20}[goal]
    # choose eval.every so that evaluation costs ~15 % of the time, then fit the iterations into the budget
    every = max(1, math.ceil(ev_s / (0.15 * max(base_iter, 1e-6)))) if ev_s > 0 else 5
    iters = max(lo, int(budget / (base_iter + ev_s / every)))
    every = max(1, min(every, max(1, iters // 3)))
    if goal == "test":
        iters, every = min(iters, 4), 2
    v["train"]["iterations"] = iters
    v["eval"]["every"] = every
    why["train.iterations"] = (f"{iters} iterations fit the time budget of {hours:g} h at the estimated speed. "
                               "The learning rate decays over exactly these iterations.")
    why["eval.every"] = (f"Strength is measured every {every} iterations, which keeps evaluation at roughly 15 % "
                         "of the training time.")
    if goal == "test":
        v["eval"]["baseline_simulations"] = 32
    cfg = config_from_dict(v)
    validate(cfg)
    values = cfg.to_dict()
    est = estimate(values, knowledge)
    notes = []
    if est["total_s"] > budget * 1.25 and goal != "test":
        notes.append(f"Even the minimum of {lo} iterations needs about {est['total_hours']:.1f} h, more than the "
                     f"budget of {hours:g} h. Choose a smaller board or allow more time.")
    comp = knowledge.get("competence", {}).get(size_key(values))
    if comp:
        best = min(comp, key=lambda c: c["seconds"])
        notes.append(f"Learned from your runs: on {board_text(spec.name, n)} run '{best['run']}' beat the MCTS baseline in "
                     f"{COMPETENCE:.0%} of the games after {best['iterations']} iterations "
                     f"({best['seconds'] / 60:.0f} min of training).")
    else:
        notes.append(_expectation(n) if spec.name == "hex" else _checkers_expectation(n))
    return {"values": values, "why": why, "estimate": est, "checks": check(values, knowledge, est),
            "learned": learned, "notes": notes, "name": name,
            "description": answers.get("description") or f"{GOALS[goal].split(':')[0]} on {board_text(spec.name, n)}, "
                                                          f"about {hours:g} h (created with the wizard)."}


def _expectation(n: int) -> str:
    if n <= 5:
        return "5x5 and smaller are learned almost perfectly within minutes."
    if n <= 7:
        return ("On 7x7 the reference run beat a 400-simulation MCTS in 90 % of the games after about 10 "
                "iterations and became clearly stronger than casual human players within 1 to 2 hours.")
    if n <= 9:
        return "9x9 needs many hours; expect steady progress, measured by the evaluation chart."
    return "Boards of 11x11 and larger need a GPU and days of training to play well."


def _checkers_expectation(n: int) -> str:
    if n <= 6:
        return ("6x6 checkers is small: the agent learns sound play within an hour on a CPU and the games "
                "are often drawn between strong players.")
    if n <= 8:
        return ("8x8 checkers (the standard board) learns steadily for many hours; the first sensible "
                "play (taking free pieces, crowning) appears within the first hour.")
    return "10x10 needs a GPU and days of training to play well."
