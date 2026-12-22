"""The games HexAlphaZero can learn, behind one interface.

Every game state offers what search, self-play, training and the window need::

    size, board, to_play (+1 / -1), winner (0 while running and for a draw), num_moves, last_move,
    copy(), play(action), is_terminal(), terminal_value(), legal_actions(), legal_mask(),
    num_actions, encode() (compact int8 planes, canonical: seen by the player to move),
    policy_from_canonical(p), policy_to_canonical(p), random_playout_winner(rng), render()

and a :class:`GameSpec` describes the rest (sizes, network planes, symmetry, notation).
"""
from __future__ import annotations

import random
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from . import checkers, game as hex_game


class GameState(Protocol):
    """What search, self-play, training and the window use of a position (see the module text)."""
    game: str
    size: int
    board: list[int]
    to_play: int
    winner: int
    num_moves: int
    last_move: int

    @property
    def num_actions(self) -> int: ...
    def copy(self) -> "GameState": ...
    def play(self, action: int) -> "GameState": ...
    def is_terminal(self) -> bool: ...
    def terminal_value(self) -> float: ...
    def legal_actions(self) -> list[int]: ...
    def legal_mask(self) -> np.ndarray: ...
    def encode(self) -> np.ndarray: ...
    def policy_from_canonical(self, policy: np.ndarray) -> np.ndarray: ...
    def policy_to_canonical(self, policy: np.ndarray) -> np.ndarray: ...
    def random_playout_winner(self, rng: random.Random) -> int: ...


@dataclass(frozen=True)
class GameSpec:
    name: str
    title: str
    sizes: tuple[int, ...]           # board sizes that can be played
    default_size: int
    planes: int                      # compact input planes of ``encode()``
    policy_planes: int               # network policy outputs per square
    symmetry: str                    # "rot180": a 180-degree rotation is a symmetry of the data; "none"
    players: tuple[str, str]         # short names of player +1 and player -1
    colours: tuple[str, str]         # colour words used in texts
    draws: bool
    length_factor: float             # typical self-play game length / board squares (estimates)
    rules: str
    new_state: Callable[[int], Any]
    _to_str: Callable[[int, int], str]
    _from_str: Callable[[str, int], int]

    @property
    def input_planes(self) -> int:
        """Network input planes: the compact planes plus a constant plane of ones."""
        return self.planes + 1

    def new(self, size: int | None = None):
        return self.new_state(size or self.default_size)

    def num_actions(self, size: int) -> int:
        return self.policy_planes * size * size

    def check_size(self, size: int) -> None:
        if size not in self.sizes:
            raise ValueError(f"{self.title} is played on boards of {self.size_text()}, not {size}")

    def size_text(self) -> str:
        s = self.sizes
        if len(s) > 4 and list(s) == list(range(s[0], s[-1] + 1)):
            return f"{s[0]} to {s[-1]}"
        return ", ".join(map(str, s[:-1])) + f" or {s[-1]}" if len(s) > 1 else str(s[0])

    def player(self, p: int) -> str:
        return self.players[0 if p == 1 else 1]

    def move_name(self, action: int, size: int) -> str:
        return self._to_str(int(action), size)

    def parse_move(self, text: str, size: int) -> int:
        return self._from_str(text, size)

    def replay(self, moves: Iterable[int], size: int):
        """The position after ``moves``; raises ``ValueError`` for an illegal move."""
        state = self.new(size)
        for m in moves:
            state.play(int(m))
        return state

    def from_board(self, board, size: int, to_play: int | None = None):
        """A set-up position from a flat board (``size * size`` values)."""
        arr = np.asarray(list(board), dtype=np.int64)
        if len(arr) != size * size:
            raise ValueError("the board must have size*size squares")
        if self.name == "hex":
            if any(v not in (-1, 0, 1) for v in arr):
                raise ValueError("a hex board holds -1, 0 and 1")
            return hex_game.HexState.from_board(arr.reshape(size, size), to_play)
        return checkers.CheckersState.from_board(arr, 1 if to_play is None else to_play, size)


HEX = GameSpec(
    name="hex", title="Hex", sizes=tuple(range(3, 20)), default_size=7, planes=2, policy_planes=1,
    symmetry="rot180", players=("X", "O"), colours=("red", "blue"), draws=False,
    length_factor=0.6,
    rules="Players place stones in turn. X (red) moves first and wins by connecting the left and right "
          "edges, O (blue) by connecting top and bottom. Hex has no draws.",
    new_state=hex_game.HexState, _to_str=hex_game.action_to_str, _from_str=hex_game.str_to_action)

CHECKERS = GameSpec(
    name="checkers", title="Checkers", sizes=checkers.SIZES, default_size=8, planes=checkers.PLANES,
    policy_planes=checkers.KINDS, symmetry="none", players=("Red", "Blue"), colours=("red", "blue"),
    draws=True, length_factor=1.3,
    rules="English draughts. Red moves first, upwards. Men move one square diagonally forward, kings "
          "in every direction. Capturing is compulsory and a piece that can capture again must go on "
          "(click the next square). A man reaching the far row becomes a king. You lose when you "
          "cannot move; 40 moves each without a capture or a man move are a draw.",
    new_state=checkers.CheckersState, _to_str=checkers.action_to_str, _from_str=checkers.str_to_action)

GAMES: dict[str, GameSpec] = {g.name: g for g in (HEX, CHECKERS)}
DEFAULT_GAME = "hex"


def get_game(name: str | None) -> GameSpec:
    """The game called ``name`` (``None``: Hex, the game of runs made before games could be chosen)."""
    try:
        return GAMES[name or DEFAULT_GAME]
    except KeyError:
        raise ValueError(f"unknown game {name!r} (choose {', '.join(GAMES)})") from None


def game_of(values: dict | None) -> str:
    """Game name of a configuration dictionary (``config.json``, a checkpoint's config, a template)."""
    return ((values or {}).get("game") or {}).get("name") or DEFAULT_GAME
