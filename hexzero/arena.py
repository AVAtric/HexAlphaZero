"""Head-to-head evaluation between two players.

Games are played in lock-step (batched inference, like self-play). Each random
opening is played twice with colours swapped, which removes the first-move
advantage from the comparison. A draw (Checkers) counts half a point for each side.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .config import MCTSConfig
from .evaluator import Evaluator
from .games import get_game
from .mcts import MCTS, batched_search


@dataclass
class Player:
    """A search-based player. ``evaluator=None`` means a uniformly random mover (sanity baseline)."""
    name: str
    evaluator: Evaluator | None
    simulations: int


@dataclass
class MatchResult:
    wins: int = 0
    losses: int = 0
    draws: int = 0
    wins_as_first: int = 0
    games_as_first: int = 0
    records: list = field(default_factory=list)  # {"moves", "a_colour", "winner", "opening"} per game

    @property
    def games(self) -> int:
        return self.wins + self.losses + self.draws

    @property
    def score(self) -> float:
        return (self.wins + 0.5 * self.draws) / self.games if self.games else 0.0

    @property
    def elo(self) -> float:
        """Elo difference of player A over B implied by the score (clamped)."""
        s = min(max(self.score, 1e-3), 1 - 1e-3)
        return -400.0 * math.log10(1.0 / s - 1.0)

    def elo_ci95(self) -> tuple[float, float]:
        """95 % interval of the Elo difference from the Wilson score interval, which (unlike the
        normal approximation) stays meaningful for scores of 0 % or 100 %."""
        n, s, z = max(1, self.games), self.score, 1.96
        centre = (s + z * z / (2 * n)) / (1 + z * z / n)
        half = z * math.sqrt(s * (1 - s) / n + z * z / (4 * n * n)) / (1 + z * z / n)

        def to_elo(x: float) -> float:
            x = min(max(x, 1e-3), 1 - 1e-3)
            return -400.0 * math.log10(1.0 / x - 1.0)

        return to_elo(centre - half), to_elo(centre + half)

    def summary(self, a: str, b: str) -> str:
        lo, hi = self.elo_ci95()
        draws = f"-{self.draws}" if self.draws else ""
        return (f"{a} vs {b}: {self.wins}-{self.losses}{draws} (score {self.score:.3f}, "
                f"Elo {self.elo:+.0f} [{lo:+.0f}, {hi:+.0f}])")


def _search_cfg(base: MCTSConfig) -> MCTSConfig:
    cfg = MCTSConfig(**vars(base))
    cfg.dirichlet_epsilon = 0.0
    return cfg


def play_match(a: Player, b: Player, mcts_cfg: MCTSConfig, board_size: int, num_games: int,
               opening_moves: int = 2, seed: int = 0, max_concurrent: int = 64,
               progress: Callable[[MatchResult, int], None] | None = None,
               should_stop: Callable[[], bool] | None = None, game: str = "hex") -> MatchResult:
    """Play ``num_games`` (rounded up to even) between ``a`` and ``b`` and report from A's side.

    ``progress(result, total_games)`` is called after every finished batch; ``should_stop()``
    is polled between moves and ends the match early (finished games are kept)."""
    rng = np.random.default_rng(seed)
    spec = get_game(game)
    cfg = _search_cfg(mcts_cfg)
    pairs = (num_games + 1) // 2
    jobs: list[tuple[list[int], int]] = []  # (opening, colour of A)
    for _ in range(pairs):
        s = spec.new(board_size)
        opening = []
        for _ in range(min(opening_moves, board_size * board_size - 1)):
            if s.is_terminal():
                break
            legal = s.legal_actions()
            move = int(rng.choice(legal))
            s.play(move)
            opening.append(move)
        if s.is_terminal():  # an opening must leave a game to play: drop its last move
            opening.pop()
        jobs.append((opening, 1))
        jobs.append((opening, -1))

    result = MatchResult()
    pending = list(jobs)
    while pending:
        batch, pending = pending[:max_concurrent], pending[max_concurrent:]
        games = []
        for opening, a_colour in batch:
            state = spec.new(board_size)
            for m in opening:
                state.play(m)
            trees = {}
            for key in (0, 1):  # 0 = player A, 1 = player B
                t = MCTS(cfg, rng)
                t.set_root(state)
                trees[key] = t
            games.append({"state": state, "a_colour": a_colour, "trees": trees, "moves": list(opening),
                          "opening": len(opening)})

        active = [g for g in games if not g["state"].is_terminal()]
        while active:
            for player, is_a in ((a, True), (b, False)):
                movers = [g for g in active if (g["state"].to_play == g["a_colour"]) == is_a]
                if movers and player.evaluator is None:
                    for g in movers:
                        g["move"] = int(rng.choice(g["state"].legal_actions()))
                elif movers:
                    trees = [g["trees"][0 if is_a else 1] for g in movers]
                    batched_search(trees, player.evaluator, [player.simulations] * len(trees),
                                   [False] * len(trees))
                    for g, t in zip(movers, trees):
                        g["move"] = t.select_action(0.0)
            for g in active:
                move = g.pop("move")
                g["state"].play(move)
                g["moves"].append(move)
                for t in g["trees"].values():
                    t.advance(move)
            active = [g for g in active if not g["state"].is_terminal()]

            if should_stop is not None and should_stop():
                break
        for g in games:
            if not g["state"].is_terminal():
                continue  # interrupted
            winner = g["state"].winner
            a_won = winner == g["a_colour"]
            result.wins += int(a_won)
            result.draws += int(winner == 0)
            result.losses += int(winner == -g["a_colour"])
            if g["a_colour"] == 1:
                result.games_as_first += 1
                result.wins_as_first += int(a_won)
            result.records.append({"moves": g["moves"], "a_colour": g["a_colour"],
                                   "winner": g["state"].winner, "opening": g["opening"]})
        if progress is not None:
            progress(result, len(jobs))
        if should_stop is not None and should_stop():
            break
    return result
