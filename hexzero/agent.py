"""High-level playing agent, and an adapter for engines that pass a 2-D board and a list of legal moves."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from .config import MCTSConfig
from .evaluator import Evaluator, NeuralEvaluator
from .game import HexState, action_to_str
from .mcts import MCTS
from .utils import model_from_checkpoint, resolve_device


@dataclass
class MoveInfo:
    action: int
    value: float                 # expected outcome for the player to move, in [-1, 1]
    top_moves: list[tuple[int, float, float]]  # (action, visit share, prior)
    principal_variation: list[int]

    def describe(self, size: int) -> str:
        win = 50.0 * (self.value + 1.0)
        top = ", ".join(f"{action_to_str(a, size)} {100 * v:.0f}%" for a, v, _ in self.top_moves)
        pv = " ".join(action_to_str(a, size) for a in self.principal_variation)
        return f"win prob {win:.1f}% | visits: {top} | pv: {pv}"


class AlphaZeroAgent:
    """Deterministic (temperature 0) MCTS player backed by an evaluator."""

    def __init__(self, evaluator: Evaluator, mcts_cfg: MCTSConfig, simulations: int, seed: int | None = None):
        self.evaluator = evaluator
        self.cfg = replace(mcts_cfg, dirichlet_epsilon=0.0, reuse_tree=False)
        self.simulations = simulations
        self.rng = np.random.default_rng(seed)

    @classmethod
    def from_checkpoint(cls, path: str | Path, simulations: int | None = None, device: str = "auto",
                        seed: int | None = None) -> "AlphaZeroAgent":
        dev = resolve_device(device)
        model, cfg, _ = model_from_checkpoint(path, dev)
        return cls(NeuralEvaluator(model, dev, 50_000), cfg.mcts, simulations or cfg.eval.simulations, seed)

    def analyse(self, state: HexState, simulations: int | None = None) -> MoveInfo:
        tree = MCTS(self.cfg, self.rng)
        tree.set_root(state)
        tree.search(self.evaluator, simulations or self.simulations)
        root = tree.root
        share = root.N / max(root.N.sum(), 1)
        order = np.argsort(-share)[:5]
        top = [(int(root.actions[i]), float(share[i]), float(root.raw_priors[i])) for i in order]
        return MoveInfo(tree.select_action(0.0), tree.root_value(), top, tree.principal_variation())

    def select_action(self, state: HexState) -> int:
        return self.analyse(state).action

    def as_engine_machine(self):
        """Return ``machine(board, action_set) -> (row, col)``: a move function for Hex engines that
        pass the board as rows of 1 / -1 / 0 and the legal moves as (row, col) pairs."""

        def machine(board, action_set):
            state = HexState.from_board(board)
            action = self.select_action(state)
            move = divmod(action, state.size)
            if move not in [tuple(a) for a in action_set]:  # defensive: never return an illegal move
                move = tuple(action_set[0])
            return move

        return machine


@torch.inference_mode()
def raw_policy_move(evaluator: Evaluator, state: HexState) -> int:
    """Greedy move from the network policy alone (no search)."""
    priors, _ = evaluator.evaluate([state])
    return int(np.argmax(priors[0]))
