"""Leaf evaluators used by MCTS.

An evaluator maps a batch of non-terminal states to ``(priors, values)``:

* ``priors``: ``(B, n*n)`` float32, indexed by *real* board cells, zero on
  occupied cells and summing to one;
* ``values``: ``(B,)`` float32 in ``[-1, 1]`` from the perspective of the
  player to move in each state.
"""
from __future__ import annotations

import random
from collections import OrderedDict
from collections.abc import Sequence
from typing import Protocol

import numpy as np
import torch

from .games import GameState
from .network import HexNet, build_input


class Evaluator(Protocol):
    def evaluate(self, states: Sequence[GameState]) -> tuple[np.ndarray, np.ndarray]: ...


class NeuralEvaluator:
    """Batched network inference with symmetry handling and an LRU transposition cache."""

    def __init__(self, model: HexNet, device: torch.device | str = "cpu", cache_size: int = 100_000):
        self.model = model
        self.device = torch.device(device)
        self.cache_size = cache_size
        self._cache: OrderedDict[bytes, tuple[np.ndarray, float]] = OrderedDict()
        self.calls = 0
        self.positions = 0
        self.cache_hits = 0

    @torch.inference_mode()
    def evaluate(self, states: Sequence[GameState]) -> tuple[np.ndarray, np.ndarray]:
        num = len(states)
        n2 = states[0].num_actions
        priors = np.empty((num, n2), dtype=np.float32)
        values = np.empty(num, dtype=np.float32)
        self.positions += num

        keys: list[bytes] = []
        planes: list[np.ndarray] = []
        masks: list[np.ndarray] = []
        misses: list[list[int]] = []  # per position to evaluate: the batch entries that need it
        pending: dict[bytes, int] = {}
        for i, s in enumerate(states):
            enc = s.encode()
            # The canonical encoding fully determines the position for the side to move.
            key = enc.tobytes()
            hit = self._cache.get(key) if self.cache_size else None
            if hit is not None:
                self._cache.move_to_end(key)
                canon_policy, value = hit
                priors[i] = s.policy_from_canonical(canon_policy)
                values[i] = value
                self.cache_hits += 1
            elif key in pending:  # the same position twice in one batch (common early in self-play)
                misses[pending[key]].append(i)
                self.cache_hits += 1
            else:
                pending[key] = len(keys)
                keys.append(key)
                planes.append(enc)
                masks.append(s.policy_to_canonical(s.legal_mask()))
                misses.append([i])

        if misses:
            self.calls += 1
            if self.model.training:
                self.model.eval()
            x = build_input(torch.from_numpy(np.stack(planes))).to(self.device)
            logits, value = self.model(x)
            legal = torch.from_numpy(np.stack(masks)).to(self.device)
            logits = logits.float().masked_fill(~legal, float("-inf"))
            canon = torch.softmax(logits, dim=1).cpu().numpy()
            vals = value.float().cpu().numpy()
            for j, entries in enumerate(misses):
                for i in entries:
                    priors[i] = states[i].policy_from_canonical(canon[j])
                    values[i] = vals[j]
                if self.cache_size:
                    self._cache[keys[j]] = (canon[j], float(vals[j]))
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return priors, values


class UniformEvaluator:
    """Uniform priors, neutral value. Useful for tests."""

    def evaluate(self, states: Sequence[GameState]) -> tuple[np.ndarray, np.ndarray]:
        masks = np.stack([s.legal_mask() for s in states]).astype(np.float32)
        return masks / masks.sum(axis=1, keepdims=True), np.zeros(len(states), dtype=np.float32)


class RolloutEvaluator:
    """Classic MCTS baseline: uniform priors, value = mean of random playouts.

    This is independent of any learning and therefore provides a fixed yard-stick
    to measure training progress against.
    """

    def __init__(self, rollouts: int = 1, seed: int | None = None):
        self.rollouts = rollouts
        self.rng = random.Random(seed)

    def evaluate(self, states: Sequence[GameState]) -> tuple[np.ndarray, np.ndarray]:
        priors, _ = UniformEvaluator().evaluate(states)
        values = np.empty(len(states), dtype=np.float32)
        for i, s in enumerate(states):
            total = sum(s.random_playout_winner(self.rng) for _ in range(self.rollouts))
            values[i] = s.to_play * total / self.rollouts  # a draw counts 0
        return priors, values
