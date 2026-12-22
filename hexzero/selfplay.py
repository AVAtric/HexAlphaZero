"""Self-play data generation.

Many games are advanced in lock-step so that the MCTS leaves of all of them are
evaluated in a single batched network call. Optionally, several worker processes
each run such a batch of games (useful on multi-core CPUs).

Playout cap randomisation (KataGo): each move is searched either with the full
budget (Dirichlet noise on, position recorded as training data) or with a small
budget (no noise, not recorded). This yields many more games, and therefore
value targets, per unit of compute.
"""
from __future__ import annotations

import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import torch

from .config import Config, ModelConfig
from .evaluator import Evaluator, NeuralEvaluator
from .games import get_game
from .mcts import MCTS, batched_search
from .network import HexNet


@dataclass
class SelfPlayResult:
    planes: np.ndarray
    policy: np.ndarray
    value: np.ndarray
    games: int = 0
    moves: int = 0
    first_player_wins: int = 0
    nn_positions: int = 0
    elapsed: float = 0.0
    game_lengths: list[int] = field(default_factory=list)
    game_records: list[dict] = field(default_factory=list)  # {"moves": [...], "winner": +-1 or 0}
    draws: int = 0

    @staticmethod
    def empty(cfg: Config) -> "SelfPlayResult":
        spec, n = get_game(cfg.game.name), cfg.game.board_size
        return SelfPlayResult(np.zeros((0, spec.planes, n, n), np.int8),
                              np.zeros((0, spec.num_actions(n)), np.float32), np.zeros(0, np.float32))

    @staticmethod
    def merge(results: list["SelfPlayResult"], cfg: Config) -> "SelfPlayResult":
        non_empty = [r for r in results if len(r.value)]
        merged = SelfPlayResult.empty(cfg)
        if non_empty:
            merged.planes = np.concatenate([r.planes for r in non_empty])
            merged.policy = np.concatenate([r.policy for r in non_empty])
            merged.value = np.concatenate([r.value for r in non_empty])
        for r in results:
            merged.games += r.games
            merged.draws += r.draws
            merged.moves += r.moves
            merged.first_player_wins += r.first_player_wins
            merged.nn_positions += r.nn_positions
            merged.elapsed = max(merged.elapsed, r.elapsed)
            merged.game_lengths.extend(r.game_lengths)
            merged.game_records.extend(r.game_records)
        return merged


class _Game:
    __slots__ = ("state", "tree", "records", "moves")

    def __init__(self, cfg: Config, rng: np.random.Generator):
        self.state = get_game(cfg.game.name).new(cfg.game.board_size)
        self.tree = MCTS(cfg.mcts, rng)
        self.tree.set_root(self.state)
        # (planes, canonical policy, to_play, root q)
        self.records: list[tuple[np.ndarray, np.ndarray, int, float]] = []
        self.moves: list[int] = []


def play_games(cfg: Config, evaluator: Evaluator, num_games: int, rng: np.random.Generator) -> SelfPlayResult:
    """Play ``num_games`` self-play games and return the recorded training samples."""
    sp, mc = cfg.selfplay, cfg.mcts
    start = time.perf_counter()
    started = 0
    games: list[_Game] = []
    planes_out, policy_out, value_out = [], [], []
    result = SelfPlayResult(np.empty(0), np.empty(0), np.empty(0))
    nn_positions = 0

    while started < num_games or games:
        while started < num_games and len(games) < sp.concurrent_games:
            games.append(_Game(cfg, rng))
            started += 1

        full = rng.random(len(games)) < mc.full_search_prob
        sims = [mc.num_simulations if f else mc.fast_simulations for f in full]
        nn_positions += batched_search([g.tree for g in games], evaluator, sims, list(full))

        finished: list[_Game] = []
        for g, is_full in zip(games, full):
            state = g.state
            if is_full:
                pi = g.tree.visit_policy()
                g.records.append((state.encode(), state.policy_to_canonical(pi).copy(), state.to_play,
                                  g.tree.root_value()))
            temperature = sp.temperature if state.num_moves < sp.temperature_moves else 0.0
            action = g.tree.select_action(temperature)
            state.play(action)
            g.moves.append(action)
            g.tree.advance(action)
            if state.is_terminal():
                finished.append(g)

        for g in finished:
            games.remove(g)
            winner = g.state.winner
            result.games += 1
            result.moves += g.state.num_moves
            result.game_lengths.append(g.state.num_moves)
            result.first_player_wins += int(winner == 1)
            result.draws += int(winner == 0)
            result.game_records.append({"moves": g.moves, "winner": winner})
            w = sp.value_target_q_weight
            for planes, pi, to_play, q in g.records:
                z = float(winner * to_play)
                planes_out.append(planes)
                policy_out.append(pi)
                value_out.append((1.0 - w) * z + w * q)

    if planes_out:
        result.planes = np.stack(planes_out)
        result.policy = np.stack(policy_out).astype(np.float32)
        result.value = np.asarray(value_out, dtype=np.float32)
    else:
        empty = SelfPlayResult.empty(cfg)
        result.planes, result.policy, result.value = empty.planes, empty.policy, empty.value
    result.nn_positions = nn_positions
    result.elapsed = time.perf_counter() - start
    return result


# --------------------------------------------------------------- multiprocess
def _worker_init(threads: int) -> None:
    torch.set_num_threads(max(1, threads))


def _worker_play(cfg: Config, model_cfg: ModelConfig, state_dict: dict, num_games: int, seed: int) -> SelfPlayResult:
    torch.manual_seed(seed)
    model = HexNet(model_cfg)
    model.load_state_dict(state_dict)
    model.eval()
    evaluator = NeuralEvaluator(model, "cpu", cfg.selfplay.nn_cache_size)
    return play_games(cfg, evaluator, num_games, np.random.default_rng(seed))


class SelfPlayEngine:
    """Runs self-play either in-process or on a persistent pool of worker processes."""

    def __init__(self, cfg: Config, device: torch.device):
        self.cfg = cfg
        self.device = device
        cpu = mp.cpu_count() or 1
        self.workers = cfg.selfplay.num_workers
        if self.workers < 0:
            # Small networks are latency-bound: several single-threaded CPU processes beat one
            # multi-threaded process by a wide margin, and also beat Apple-Silicon MPS (high
            # per-call latency). Only on CUDA is in-process batching on the GPU preferable.
            self.workers = 0 if device.type == "cuda" else max(1, (cpu * 3) // 4)
        self.pool: ProcessPoolExecutor | None = None
        if self.workers > 0:
            threads = max(1, cpu // self.workers // 2)
            self.pool = ProcessPoolExecutor(self.workers, mp_context=mp.get_context("spawn"),
                                            initializer=_worker_init, initargs=(threads,))

    def run(self, model: HexNet, num_games: int, seed: int) -> SelfPlayResult:
        if self.pool is None:
            evaluator = NeuralEvaluator(model, self.device, self.cfg.selfplay.nn_cache_size)
            model.eval()
            return play_games(self.cfg, evaluator, num_games, np.random.default_rng(seed))
        state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        shares = [num_games // self.workers + (i < num_games % self.workers) for i in range(self.workers)]
        futures = [self.pool.submit(_worker_play, self.cfg, model.cfg, state_dict, n, seed * 1000 + i)
                   for i, n in enumerate(shares) if n > 0]
        return SelfPlayResult.merge([f.result() for f in futures], self.cfg)

    def close(self) -> None:
        if self.pool is not None:
            self.pool.shutdown(cancel_futures=True)
            self.pool = None
