"""Background match and tournament jobs with progress, and Bradley-Terry Elo fitting."""
from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..arena import MatchResult, play_match
from ..config import MCTSConfig
from ..games import get_game
from .analysis import Analyzer
from .common import RANDOM, ROLLOUT, ServiceError, jsonable
from .workspace import Workspace


def fit_elo(names: list[str], results: dict[tuple[int, int], tuple[float, float]], iters: int = 500) -> list[float]:
    """Bradley-Terry ratings (Elo scale, mean 0) via the MM algorithm (Hunter 2004).

    ``results[(i, j)] = (points of i, points of j)``; a draw gives each side half a point. Every
    pairing gets half a virtual win and loss, which keeps 100 % scores finite.
    """
    k = len(names)
    wins = np.zeros((k, k))
    for (i, j), (w, l) in results.items():
        if w + l > 0:
            wins[i, j] += w + 0.5
            wins[j, i] += l + 0.5
    games = wins + wins.T
    if games.sum() == 0:
        return [0.0] * k
    gamma = np.ones(k)
    total_wins = wins.sum(axis=1)
    for _ in range(iters):
        denom = (games / (gamma[:, None] + gamma[None, :])).sum(axis=1)
        new = np.where(denom > 0, total_wins / np.maximum(denom, 1e-12), gamma)
        new /= np.exp(np.mean(np.log(np.maximum(new, 1e-12))))
        if np.max(np.abs(new - gamma)) < 1e-10:
            gamma = new
            break
        gamma = new
    elo = 400.0 * np.log10(np.maximum(gamma, 1e-12))
    return [float(x) for x in elo - elo.mean()]


def check_size(game: str, size: int) -> None:
    try:
        get_game(game).check_size(size)
    except ValueError as exc:
        raise ServiceError(str(exc)) from exc


@dataclass
class Job:
    id: str
    kind: str
    params: dict
    state: str = "running"   # running | finished | stopped | error
    progress: float = 0.0
    message: str = ""
    result: dict = field(default_factory=dict)
    started: float = field(default_factory=time.time)
    finished: float | None = None
    stop_event: threading.Event = field(default_factory=threading.Event)

    def public(self) -> dict:
        return jsonable({"id": self.id, "kind": self.kind, "params": self.params, "state": self.state,
                          "progress": self.progress, "message": self.message, "result": self.result,
                          "started": self.started, "finished": self.finished})


class JobManager:
    """Background matches and tournaments (one thread per job)."""

    def __init__(self, ws: Workspace, analyzer: Analyzer):
        self.ws = ws
        self.analyzer = analyzer
        self.jobs: OrderedDict[str, Job] = OrderedDict()

    def list(self) -> list[dict]:
        return [j.public() for j in reversed(self.jobs.values())]

    def get(self, job_id: str) -> dict:
        if job_id not in self.jobs:
            raise ServiceError("job not found", 404)
        return self.jobs[job_id].public()

    def stop(self, job_id: str) -> dict:
        if job_id not in self.jobs:
            raise ServiceError("job not found", 404)
        self.jobs[job_id].stop_event.set()
        return self.jobs[job_id].public()

    def _launch(self, kind: str, params: dict, target) -> dict:
        job = Job(uuid.uuid4().hex[:8], kind, params)
        self.jobs[job.id] = job
        while len(self.jobs) > 50:
            self.jobs.popitem(last=False)

        def runner():
            try:
                target(job)
                job.state = "stopped" if job.stop_event.is_set() else "finished"
            except Exception as exc:
                job.state = "error"
                job.message = f"{type(exc).__name__}: {exc}"
            job.finished = time.time()
            job.progress = 1.0 if job.state == "finished" else job.progress

        threading.Thread(target=runner, daemon=True, name=f"job-{job.id}").start()
        return job.public()

    @staticmethod
    def _label(spec: str) -> str:
        if spec in (RANDOM, ROLLOUT):
            return spec
        p = Path(spec)
        return f"{p.parent.parent.name}/{p.stem}" if p.parent.name == "checkpoints" else p.stem

    def start_match(self, a: str, b: str, games: int, sims_a: int, sims_b: int, size: int,
                    opening_moves: int, seed: int, game: str = "hex") -> dict:
        check_size(game, size)
        pa, cfg_a = self.analyzer.player(a, sims_a, size, game)
        pb, cfg_b = self.analyzer.player(b, sims_b, size, game)
        mcts_cfg = cfg_a or cfg_b or MCTSConfig()
        la, lb = self._label(a), self._label(b)
        params = {"a": a, "b": b, "label_a": la, "label_b": lb, "games": games, "sims_a": sims_a,
                  "sims_b": sims_b, "size": size, "opening_moves": opening_moves, "game": game}

        def target(job: Job):
            total = 2 * ((games + 1) // 2)

            def on_progress(res: MatchResult, _total: int):
                job.progress = res.games / total
                job.result = self._match_summary(res)

            res = play_match(pa, pb, mcts_cfg, size, games, opening_moves, seed=seed,
                             max_concurrent=16, progress=on_progress, should_stop=job.stop_event.is_set,
                             game=game)
            job.result = self._match_summary(res)
            records = [{"moves": r["moves"], "winner": r["winner"], "opening": r["opening"],
                        "players": [la, lb] if r["a_colour"] == 1 else [lb, la]} for r in res.records]
            if records:
                job.result["file"] = self.ws.save_games("match", f"{la} vs {lb}", size, records,
                                                        {"summary": job.result}, game=game)

        return self._launch("match", params, target)

    @staticmethod
    def _match_summary(res: MatchResult) -> dict:
        lo, hi = res.elo_ci95()
        return {"wins": res.wins, "losses": res.losses, "draws": res.draws, "games": res.games, "score": res.score,
                "elo": res.elo, "elo_low": lo, "elo_high": hi, "wins_as_first": res.wins_as_first,
                "games_as_first": res.games_as_first}

    def start_tournament(self, players: list[str], games_per_pair: int, sims: int, size: int,
                         opening_moves: int, seed: int, game: str = "hex") -> dict:
        if len(players) < 2:
            raise ServiceError("a tournament needs at least two players")
        check_size(game, size)
        built = [self.analyzer.player(p, sims, size, game) for p in players]
        labels = [self._label(p) for p in players]
        mcts_cfg = next((c for _, c in built if c is not None), MCTSConfig())
        params = {"players": players, "labels": labels, "games_per_pair": games_per_pair, "sims": sims,
                  "size": size, "opening_moves": opening_moves, "game": game}

        def target(job: Job):
            pairs = [(i, j) for i in range(len(players)) for j in range(i + 1, len(players))]
            results: dict[tuple[int, int], tuple[int, int]] = {}
            records = []
            for n, (i, j) in enumerate(pairs):
                if job.stop_event.is_set():
                    break
                job.message = f"{labels[i]} vs {labels[j]}"
                res = play_match(built[i][0], built[j][0], mcts_cfg, size, games_per_pair, opening_moves,
                                 seed=seed + n, max_concurrent=16, should_stop=job.stop_event.is_set,
                                 game=game)
                results[(i, j)] = (res.wins + 0.5 * res.draws, res.losses + 0.5 * res.draws)
                for r in res.records:
                    records.append({"moves": r["moves"], "winner": r["winner"], "opening": r["opening"],
                                    "players": [labels[i], labels[j]] if r["a_colour"] == 1
                                    else [labels[j], labels[i]]})
                elo = fit_elo(labels, results)
                job.progress = (n + 1) / len(pairs)
                job.result = {
                    "ratings": sorted(({"player": labels[k], "elo": elo[k]} for k in range(len(labels))),
                                      key=lambda x: -x["elo"]),
                    "pairs": [{"a": labels[a], "b": labels[b], "wins": w, "losses": l}  # draws as halves
                              for (a, b), (w, l) in results.items()],
                }
            job.message = ""
            if records:
                job.result["file"] = self.ws.save_games("tournament", "Tournament: " + ", ".join(labels), size,
                                                        records, {"summary": job.result}, game=game)

        return self._launch("tournament", params, target)
