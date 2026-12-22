"""What every game offers: the state interface and the :class:`GameSpec` that describes a game.

A game is one module in this package with a state class and a ``SPEC``. Nothing else in HexAlphaZero
knows the rules of a game: search, self-play, training, the learning engine, the wizard and the
window all read the spec. To add a game, write ``hexzero/games/<name>.py`` with both, add the name to
``GAME_MODULES`` in ``hexzero/games/__init__.py``, add a base template and the piece pictures.

Every state offers::

    size, board (flat list), to_play (+1 / -1), winner (0 while running and for a draw), num_moves,
    last_move, copy(), play(action), is_terminal(), terminal_value(), legal_actions(), legal_mask(),
    num_actions, encode() (compact int8 planes, canonical: seen by the player to move),
    policy_from_canonical(p), policy_to_canonical(p), random_playout_winner(rng), render()

Actions are integers ``plane * size**2 + square``: games where a piece moves use ``square`` for the
square it moves from (``move_from``) and say where it goes with ``move_to``.
"""
from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np


class GameState(Protocol):
    """What search, self-play, training and the window use of a position."""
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
class Look:
    """How the window shows a game.

    ``style``: ``"hex"`` (rhombus of hexagons) or ``"squares"``. ``playable``: ``"all"`` squares or
    only the ``"dark"`` ones. ``input``: ``"place"`` (click a cell) or ``"move"`` (click a piece,
    then where it goes). ``pieces``: board value -> picture name in ``hexzero/desktop/pieces``;
    ``crowned``: values drawn with a crown on the picture (checkers kings). ``setup``: the pieces of
    the position editor, ``(value, label)``. ``colours``: text colours of player +1 and -1 on the dark
    window. ``light``/``dark``/``hover``: colours of the squares. ``piece_fill``: how much of a square
    the largest piece of the set covers (what is seen of it, without the picture's margin and shadow).
    ``letters``: piece letters for the flat pieces drawn when a picture is missing. ``move_numbers``:
    stones carry the number of their move (default: games where stones are placed and stay).
    ``grid``: colour of lines between the squares (a board of one colour). ``rows_from_top``: row 1 is
    the top row (Othello), else the bottom row (chess, draughts). ``show_legal``: mark the legal moves
    of the player to move."""
    style: str = "squares"
    playable: str = "all"
    input: str = "move"
    pieces: Mapping[int, str] = field(default_factory=dict)
    crowned: frozenset[int] = frozenset()
    setup: tuple[tuple[int, str], ...] = ()
    colours: tuple[str, str] = ("#d9573f", "#3f86d0")
    light: str = "#b9b2a3"
    dark: str = "#6f7889"
    hover: str = "#8592a8"
    piece_fill: float = 0.8
    letters: Mapping[int, str] = field(default_factory=dict)
    move_numbers: bool | None = None
    grid: str = ""
    rows_from_top: bool = False
    show_legal: bool = False

    @property
    def numbered(self) -> bool:
        """Stones that never move or change can carry the number of their move."""
        return self.input == "place" if self.move_numbers is None else self.move_numbers


@dataclass(frozen=True)
class Planning:
    """What the wizard and the time estimates need to know about a game.

    ``length_ratio``: typical self-play game length / squares (before runs measured it);
    ``schedule_ratio``: the same, as assumed for the learning-rate schedule of a run.
    ``branching(n)``: typical number of legal moves (the exploration noise is ~10 / moves).
    ``profile(n)``: the Hex board size whose network and search budget suit this board.
    ``temperature(n)``: opening moves played by sampling in self-play. ``gpu_from``: from this board
    size a GPU is recommended; ``cpu_choice``: what to recommend without one. ``sizes``: a note per
    board size for the wizard. ``expectation(n)``: what to expect from a first run.
    ``default_template``: the base template the pages start with. ``balance``: a note on the first
    player's chances (Analysis page)."""
    length_ratio: float
    schedule_ratio: float
    branching: Callable[[int], float]
    profile: Callable[[int], int]
    temperature: Callable[[int], int]
    gpu_from: int
    cpu_choice: str
    sizes: Mapping[int, str]
    expectation: Callable[[int], str]
    default_template: str
    balance: str = ""


@dataclass(frozen=True)
class GameSpec:
    name: str
    title: str
    sizes: tuple[int, ...]           # board sizes offered in the window
    default_size: int
    planes: int                      # compact input planes of ``encode()``
    policy_planes: int               # network policy outputs per square
    symmetry: str                    # symmetries of the canonical data: "rot180", "dihedral" (all 8), "none"
    players: tuple[str, str]         # names of player +1 and player -1
    draws: bool
    rules: str
    new_state: Callable[[int], Any]
    to_str: Callable[[int, int], str]
    from_str: Callable[[str, int], int]
    board_state: Callable[..., Any]  # (board values, size, to_play) -> state; ValueError if impossible
    look: Look
    planning: Planning
    notation: str = ""               # how a move is typed, for the command line
    accepts: Callable[[int], bool] | None = None   # sizes valid in a config (default: ``sizes``)
    move_from: Callable[[int, int], int] | None = None  # (action, size) -> square; None: placing games
    move_to: Callable[[int, int], int] | None = None
    prune: Callable[[Any], Any] | None = None  # canonical planes (torch) -> actions that are never legal
    size_name: Callable[[int], str] | None = None  # how a board size is called ("8x8", "Los Alamos 6x6")
    describe: Callable[[Any, int], str] | None = None  # (state, action) -> the move as players write it
    passes: bool = False             # a player without a move passes (else the same player moving twice
                                     # continues a move, as a checkers multi-jump)

    # ------------------------------------------------------------- shape
    @property
    def input_planes(self) -> int:
        """Network input planes: the compact planes plus a constant plane of ones."""
        return self.planes + 1

    def num_actions(self, size: int) -> int:
        return self.policy_planes * size * size

    # ------------------------------------------------------------- sizes
    def size_ok(self, size: int) -> bool:
        return self.accepts(size) if self.accepts else size in self.sizes

    def check_size(self, size: int) -> None:
        if not self.size_ok(size):
            raise ValueError(f"{self.title} is played on boards of {self.size_text()}, not {size}")

    def size_text(self) -> str:
        s = self.sizes
        if len(s) > 4 and list(s) == list(range(s[0], s[-1] + 1)):
            return f"{s[0]} to {s[-1]}"
        return ", ".join(map(str, s[:-1])) + f" or {s[-1]}" if len(s) > 1 else str(s[0])

    def size_label(self, size: int) -> str:
        """The board size as players call it: ``8x8``, or a variant's name (``Los Alamos 6x6``)."""
        return self.size_name(size) if self.size_name else f"{size}x{size}"

    def board_text(self, size: int) -> str:
        """``7x7`` for Hex (its runs of older versions say so), ``Checkers 8x8`` for the others; a
        variant's own name stands alone (``Los Alamos 6x6``)."""
        base = self.size_label(size)
        return base if self.name == "hex" or not base[0].isdigit() else f"{self.title} {base}"

    def size_key(self, size: int) -> str:
        """Key of a game and board size in the learned knowledge (Hex keeps the plain size)."""
        return str(size) if self.name == "hex" else f"{self.name}{size}"

    def dirichlet_alpha(self, size: int) -> float:
        """About 10 / legal moves, the AlphaZero rule (Go 0.03, chess 0.3)."""
        return 10 / max(1.0, self.planning.branching(size))

    # ------------------------------------------------------------- states and moves
    def new(self, size: int | None = None):
        return self.new_state(size or self.default_size)

    def player(self, p: int) -> str:
        return self.players[0 if p == 1 else 1]

    def move_name(self, action: int, size: int) -> str:
        return self.to_str(int(action), size)

    def move_text(self, state, action: int) -> str:
        """The move as players write it in this position (chess: ``Nf3``, ``O-O``, ``e8=Q+``)."""
        return self.describe(state, int(action)) if self.describe else self.move_name(action, state.size)

    def line_text(self, state, moves, limit: int | None = None) -> str:
        """A line of moves from ``state``, each written in its own position."""
        s, out = state.copy(), []
        for m in list(moves)[:limit]:
            try:
                out.append(self.move_text(s, m))
                s.play(int(m))
            except ValueError:  # not legal here (an old analysis): the plain notation, and stop
                out.append(self.move_name(m, state.size))
                break
        return " ".join(out)

    def parse_move(self, text: str, size: int, state=None) -> int:
        """A move from text: the game's own notation (``e2-e4``), or, given the position, the move as
        players write it (``e4``, ``Nf3``, ``O-O``, ``c3xa1``); check and comment marks are ignored."""
        try:
            return self.from_str(text, size)
        except ValueError:
            if state is None:
                raise
        clean = lambda t: t.strip().rstrip("+#!?")  # noqa: E731
        want = {"0-0": "O-O", "0-0-0": "O-O-O"}.get(clean(text), clean(text))
        found = [a for a in state.legal_actions() if clean(self.move_text(state, a)) == want]
        if len(found) == 1:
            return found[0]
        raise ValueError(f"{text!r} is not a legal move here")

    def replay(self, moves: Iterable[int], size: int):
        """The position after ``moves``; raises ``ValueError`` for an illegal move."""
        state = self.new(size)
        for m in moves:
            state.play(int(m))
        return state

    def from_board(self, board, size: int, to_play: int | None = None):
        """A set-up position from a flat board (``size * size`` values)."""
        arr = [int(v) for v in np.asarray(list(board), dtype=np.int64)]
        if len(arr) != size * size:
            raise ValueError("the board must have size*size squares")
        return self.board_state(arr, size, to_play)

    def endpoints(self, action: int, size: int) -> tuple[int, int]:
        """(from, to) squares of a move; placing games give the cell twice."""
        if self.move_from is None or self.move_to is None:
            cell = int(action) % (size * size)
            return cell, cell
        return self.move_from(action, size), self.move_to(action, size)


def area_profile(squares: float) -> int:
    """The Hex board size with about ``squares`` cells (to pick a network and search budget)."""
    return max(3, round(math.sqrt(squares)))
