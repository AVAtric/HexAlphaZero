"""High-level playing agent, and an adapter for engines that pass a 2-D board and a list of legal moves."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .config import MCTSConfig
from .evaluator import Evaluator, NeuralEvaluator
from .games.hex import HexState
from .games import GameSpec, get_game
from .mcts import MCTS
from .utils import model_from_checkpoint, resolve_device


@dataclass
class MoveInfo:
    action: int
    value: float                 # expected outcome for the player to move, in [-1, 1]
    top_moves: list[tuple[int, float, float]]  # (action, visit share, prior)
    principal_variation: list[int]

    def describe(self, state, game: GameSpec | None = None) -> str:
        """The analysis in words, moves written as players write them in ``state``."""
        game = game or get_game(getattr(state, "game", None))
        win = 50.0 * (self.value + 1.0)
        top = ", ".join(f"{game.move_text(state, a)} {100 * v:.0f}%" for a, v, _ in self.top_moves)
        return f"win prob {win:.1f}% | visits: {top} | pv: {game.line_text(state, self.principal_variation)}"


class AlphaZeroAgent:
    """Deterministic (temperature 0) MCTS player backed by an evaluator."""

    def __init__(self, evaluator: Evaluator, mcts_cfg: MCTSConfig, simulations: int, seed: int | None = None,
                 game: str = "hex", board_size: int | None = None):
        self.evaluator = evaluator
        self.game = get_game(game)
        self.board_size = board_size
        self.cfg = replace(mcts_cfg, dirichlet_epsilon=0.0, reuse_tree=False)
        self.simulations = simulations
        self.rng = np.random.default_rng(seed)

    @classmethod
    def from_checkpoint(cls, path: str | Path, simulations: int | None = None, device: str = "auto",
                        seed: int | None = None) -> "AlphaZeroAgent":
        dev = resolve_device(device)
        model, cfg, _ = model_from_checkpoint(path, dev)
        return cls(NeuralEvaluator(model, dev, 50_000), cfg.mcts, simulations or cfg.eval.simulations, seed,
                   cfg.game.name, cfg.game.board_size)

    def new_game(self):
        """The starting position of the game and board size the agent was trained for."""
        return self.game.new(self.board_size)

    def analyse(self, state, simulations: int | None = None) -> MoveInfo:
        tree = MCTS(self.cfg, self.rng)
        tree.set_root(state)
        tree.search(self.evaluator, simulations or self.simulations)
        root = tree.root
        share = root.N / max(root.N.sum(), 1)
        order = np.argsort(-share)[:5]
        top = [(int(root.actions[i]), float(share[i]), float(root.raw_priors[i])) for i in order]
        return MoveInfo(tree.select_action(0.0), tree.root_value(), top, tree.principal_variation())

    def select_action(self, state) -> int:
        return self.analyse(state).action

    def as_engine_machine(self):
        """Return ``machine(board, action_set) -> (row, col)``: a move function for Hex engines that
        pass the board as rows of 1 / -1 / 0 and the legal moves as (row, col) pairs."""
        if self.game.name != "hex":
            raise ValueError("the engine adapter is for Hex agents")

        def machine(board, action_set):
            state = HexState.from_board(board)
            action = self.select_action(state)
            move = divmod(action, state.size)
            if move not in [tuple(a) for a in action_set]:  # defensive: never return an illegal move
                move = tuple(action_set[0])
            return move

        return machine

