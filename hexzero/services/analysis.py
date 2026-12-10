"""Position analysis for Play, Game review and Analysis (cached networks, MCTS)."""
from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict
from typing import Any

import numpy as np

from ..arena import Player
from ..config import MCTSConfig, ModelConfig, config_from_dict
from ..evaluator import NeuralEvaluator, RolloutEvaluator
from ..game import HexState
from ..mcts import MCTS
from ..network import HexNet
from ..utils import load_checkpoint
from .common import RANDOM, ROLLOUT, ServiceError, check_device
from .workspace import Workspace


class ModelCache:
    """Loads networks on demand on ``device`` (CPU by default: lowest latency for the single-position
    searches of play and analysis; a GPU pays off for large networks)."""

    def __init__(self, ws: Workspace, capacity: int = 6, device: str = "cpu"):
        self.ws = ws
        self.device = device
        self.capacity = capacity
        self._models: OrderedDict[str, tuple[float, NeuralEvaluator, Any, threading.Lock]] = OrderedDict()
        self._lock = threading.Lock()

    def mtime(self, rel: str) -> float:
        path = self.ws.resolve(rel)
        if not path.exists():
            raise ServiceError(f"checkpoint {rel!r} not found", 404)
        return path.stat().st_mtime

    def get(self, rel: str, keep: bool = True) -> tuple[NeuralEvaluator, Any, threading.Lock]:
        """The network ``rel``; ``keep=False`` loads it without displacing the cached ones (a one-off)."""
        path = self.ws.resolve(rel)
        if not path.exists():
            raise ServiceError(f"checkpoint {rel!r} not found", 404)
        mtime = path.stat().st_mtime
        with self._lock:
            hit = self._models.get(rel)
            if hit is not None and hit[0] == mtime:
                self._models.move_to_end(rel)
                return hit[1], hit[2], hit[3]
        ckpt = load_checkpoint(path, "cpu")
        model = HexNet(ModelConfig(**ckpt["model_config"]))
        model.load_state_dict(ckpt["model"])
        model.to(self.device).eval()
        cfg = config_from_dict(ckpt["config"])
        entry = (mtime, NeuralEvaluator(model, self.device, 100_000), cfg, threading.Lock())
        if not keep:
            return entry[1], entry[2], entry[3]
        with self._lock:
            self._models[rel] = entry
            while len(self._models) > self.capacity:
                self._models.popitem(last=False)
        return entry[1], entry[2], entry[3]

    def set_device(self, device: str) -> None:
        with self._lock:
            self.device = device
            self._models.clear()


TRACE_STEPS = 12  # snapshots of the search for the "control room" view


def _tree_stats(root) -> tuple[int, int]:
    """Number of expanded nodes and the depth of the deepest one."""
    nodes, depth, todo = 0, 0, [(root, 0)]
    while todo:
        node, d = todo.pop()
        if node is None or not node.expanded:
            continue
        nodes += 1
        depth = max(depth, d)
        todo.extend((child, d + 1) for child in node.children if child is not None)
    return nodes, depth


def _line_from(node, first: int, max_len: int = 10) -> list[int]:
    """The most visited continuation after the root move ``first``."""
    line = [first]
    while node is not None and node.expanded and node.N.sum() > 0 and len(line) < max_len:
        idx = int(node.N.argmax())
        line.append(int(node.actions[idx]))
        node = node.children[idx]
    return line


def _snapshot(tree, simulations: int) -> dict:
    root = tree.root
    total = max(root.N.sum(), 1.0)
    order = root.N.argsort()[::-1][:4]
    return {"simulations": int(simulations), "value": tree.root_value(), "best": int(root.actions[order[0]]),
            "top": [{"move": int(root.actions[i]), "share": float(root.N[i] / total)} for i in order]}


def replay(size: int, moves: list[int]) -> HexState:
    state = HexState(size)
    for m in moves:
        try:
            state.play(int(m))
        except ValueError as exc:
            raise ServiceError(str(exc)) from exc
    return state


class Analyzer:
    def __init__(self, ws: Workspace):
        self.ws = ws
        self.models = ModelCache(ws)
        self._rollout_lock = threading.Lock()
        # network outputs without search never change for a checkpoint file: the Analysis page asks for
        # the same ones on every visit
        self._raw: OrderedDict[tuple, dict] = OrderedDict()
        self._raw_lock = threading.Lock()

    @property
    def device(self) -> str:
        return self.models.device

    def set_device(self, device: str) -> dict:
        """Device for play, analysis and arena jobs started from now on."""
        self.models.set_device(check_device(device, allow_auto=False))
        return {"device": self.device}

    def analyse(self, player: str, size: int, moves: list[int], simulations: int,
                seed: int | None = None, board: list[int] | None = None, to_play: int | None = None,
                detail: bool = False) -> dict:
        """Search a position given by ``moves`` (or by ``board`` + ``to_play``).
        ``simulations == 0`` returns the raw network output only. ``detail`` adds how the search
        developed (``trace``), the best continuation of each candidate move (``lines``) and the size
        of the search tree (``tree``): the data of the control room view."""
        if board is not None:
            if len(board) != size * size or any(v not in (-1, 0, 1) for v in board):
                raise ServiceError("board must contain size*size values from {-1, 0, 1}")
            if to_play not in (None, 1, -1):
                raise ServiceError("to_play must be 1 or -1")
            state = HexState.from_board(np.asarray(board).reshape(size, size), to_play)
        else:
            state = replay(size, moves)
        n2 = size * size
        result: dict[str, Any] = {"to_play": state.to_play, "winner": state.winner,
                                  "num_moves": state.num_moves}
        if state.is_terminal():
            return result
        rng = np.random.default_rng(seed)
        legal = state.legal_actions()
        if player == RANDOM:
            result.update({"best": int(rng.choice(legal)), "value": None})
            return result
        if player == ROLLOUT:
            evaluator, mcts_cfg, lock = RolloutEvaluator(1, seed), MCTSConfig(), self._rollout_lock
            simulations = max(simulations, 1)
        else:
            raw_key = None
            if simulations <= 0:
                raw_key = (player, self.models.mtime(player), self.models.device, size, tuple(moves),
                           None if board is None else tuple(board), to_play)
                with self._raw_lock:
                    if raw_key in self._raw:
                        self._raw.move_to_end(raw_key)
                        return dict(self._raw[raw_key])
            evaluator, cfg, lock = self.models.get(player, keep=simulations > 0)
            if cfg.game.board_size != size:
                raise ServiceError(f"this network was trained on {cfg.game.board_size}x{cfg.game.board_size}; "
                                   f"the board is {size}x{size}")
            mcts_cfg = cfg.mcts
        mcts_cfg = MCTSConfig(**{**vars(mcts_cfg), "dirichlet_epsilon": 0.0, "reuse_tree": False})
        t0 = time.perf_counter()
        with lock:
            priors, values = evaluator.evaluate([state])
            result["prior"] = [float(x) for x in priors[0]]
            result["net_value"] = float(values[0])
            if simulations <= 0:
                result["best"] = int(np.argmax(priors[0]))
                result["value"] = float(values[0])
                if player not in (RANDOM, ROLLOUT):
                    with self._raw_lock:
                        self._raw[raw_key] = dict(result)
                        while len(self._raw) > 256:
                            self._raw.popitem(last=False)
                return result
            tree = MCTS(mcts_cfg, rng)
            tree.set_root(state)
            if detail:  # the same search, paused at a few points to record how its opinion develops
                trace = []
                steps = sorted({max(1, round(simulations * k / TRACE_STEPS)) for k in range(1, TRACE_STEPS + 1)})
                for target in steps:
                    tree.search(evaluator, target)
                    trace.append(_snapshot(tree, target))
                result["trace"] = trace
            else:
                tree.search(evaluator, simulations)
        root = tree.root
        visits = np.zeros(n2)
        q = np.full(n2, np.nan)
        visits[root.actions] = root.N
        with np.errstate(invalid="ignore", divide="ignore"):
            q[root.actions] = np.where(root.N > 0, root.W / np.maximum(root.N, 1e-9), np.nan)
        total = max(root.N.sum(), 1.0)
        order = np.argsort(-root.N)[:8]
        result.update({
            "best": tree.select_action(0.0),
            "value": tree.root_value(),
            "visits": [float(v / total) for v in visits],
            "q": [None if math.isnan(x) else float(x) for x in q],
            "top": [{"move": int(root.actions[i]), "share": float(root.N[i] / total),
                     "prior": float(root.raw_priors[i]),
                     "q": float(root.W[i] / root.N[i]) if root.N[i] > 0 else None} for i in order],
            "pv": tree.principal_variation(12),
            "simulations": int(total),
            "seconds": time.perf_counter() - t0,
        })
        if detail:
            result["trace"][-1]["best"] = result["best"]  # equal visit counts: the move actually chosen
            nodes, depth = _tree_stats(root)
            result["tree"] = {"nodes": nodes, "depth": depth}
            result["lines"] = [{"move": int(root.actions[i]), "share": float(root.N[i] / total),
                                "prior": float(root.raw_priors[i]),
                                "q": float(root.W[i] / root.N[i]) if root.N[i] > 0 else None,
                                "line": _line_from(root.children[i], int(root.actions[i]))}
                               for i in order[:4] if root.N[i] > 0]
        return result

    def player(self, spec: str, simulations: int, size: int) -> tuple[Player, MCTSConfig | None]:
        if spec == RANDOM:
            return Player(RANDOM, None, 0), None
        if spec == ROLLOUT:
            return Player(ROLLOUT, RolloutEvaluator(1), simulations), None
        path = self.ws.resolve(spec)
        if not path.exists():
            raise ServiceError(f"checkpoint {spec!r} not found", 404)
        # a private evaluator per job: matches run in their own thread
        ckpt = load_checkpoint(path, "cpu")
        model = HexNet(ModelConfig(**ckpt["model_config"]))
        model.load_state_dict(ckpt["model"])
        device = self.device
        model.to(device).eval()
        cfg = config_from_dict(ckpt["config"])
        if cfg.game.board_size != size:
            raise ServiceError(f"{spec} was trained on {cfg.game.board_size}x{cfg.game.board_size}, "
                               f"the match is {size}x{size}")
        return Player(spec, NeuralEvaluator(model, device, 100_000), simulations), cfg.mcts
