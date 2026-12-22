"""Gomoku engine (freestyle five in a row) with the interface of :mod:`hexzero.games.base`.

Rules
-----
* The board is ``size x size`` (9 to 19; 15 is the standard board), empty at the start. Player ``+1``
  (Black) moves first; the players place one stone of their colour on an empty square in turn.
* The first player with an unbroken line of five or more own stones (horizontal, vertical or
  diagonal) wins ("freestyle": an overline of six or more also wins). A full board without such a
  line is a draw.

Actions
-------
One action per square: ``action = row * size + col``; one policy plane. Squares are written as in
renju: the column letter from the left and the row number counted from the bottom (``h8`` is the
centre of the 15x15 board).

Canonical form and symmetry
---------------------------
The network sees own and opponent stones (two planes); the rules treat both colours alike, so the
policy maps to itself. All eight symmetries of the square keep the rules (``symmetry = "dihedral"``).

Known result: freestyle Gomoku on 15x15 is a win for the first player (Allis, 1994).
"""
from __future__ import annotations

import random
from functools import lru_cache

import numpy as np

from .base import GameSpec, Look, Planning

BLACK, WHITE = 1, -1
SIZES = (9, 11, 13, 15)
MIN_SIZE, MAX_SIZE = 7, 19
PLANES = 2                # own stones, opponent stones
WIN = 5
COLUMN_NAMES = "abcdefghijklmnopqrstuvwxyz"
AXES = ((0, 1), (1, 0), (1, 1), (1, -1))


def check_size(size: int) -> None:
    if not MIN_SIZE <= size <= MAX_SIZE:
        raise ValueError(f"gomoku is played on boards of {MIN_SIZE} to {MAX_SIZE} squares, not {size}")


@lru_cache(maxsize=None)
def _lines(size: int) -> tuple[tuple[tuple[tuple[int, ...], tuple[int, ...]], ...], ...]:
    """Per square and axis: the squares in the two opposite directions, nearest first (at most four
    each: a longer run is decided by the five nearest)."""
    n = size
    out = []
    for cell in range(n * n):
        r0, c0 = divmod(cell, n)
        axes = []
        for dr, dc in AXES:
            sides = []
            for sign in (1, -1):
                ray, r, c = [], r0 + sign * dr, c0 + sign * dc
                while 0 <= r < n and 0 <= c < n and len(ray) < n:
                    ray.append(r * n + c)
                    r, c = r + sign * dr, c + sign * dc
                sides.append(tuple(ray))
            axes.append((sides[0], sides[1]))
        out.append(tuple(axes))
    return tuple(out)


@lru_cache(maxsize=None)
def _neighbours(size: int) -> tuple[tuple[int, ...], ...]:
    """Per square: the up to eight squares around it."""
    n = size
    return tuple(tuple((r + dr) * n + c + dc for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                       if (dr or dc) and 0 <= r + dr < n and 0 <= c + dc < n)
                 for r, c in (divmod(i, n) for i in range(n * n)))


class GomokuState:
    """A mutable Gomoku position. ``board`` holds ``0``, ``+1`` (black) and ``-1`` (white)."""

    __slots__ = ("size", "board", "to_play", "winner", "over", "num_moves", "last_move", "line", "reason",
                 "_empty")
    game = "gomoku"

    def __init__(self, size: int = 15):
        check_size(size)
        self.size = size
        self.board = [0] * (size * size)
        self.to_play = BLACK
        self.winner = 0
        self.over = False
        self.num_moves = 0
        self.last_move = -1
        self.line: tuple[int, ...] = ()   # the winning line
        self.reason = ""
        self._empty = size * size

    # ------------------------------------------------------------------ basics
    def copy(self) -> "GomokuState":
        s = GomokuState.__new__(GomokuState)
        s.size = self.size
        s.board = self.board.copy()
        s.to_play = self.to_play
        s.winner = self.winner
        s.over = self.over
        s.num_moves = self.num_moves
        s.last_move = self.last_move
        s.line = self.line
        s.reason = self.reason
        s._empty = self._empty
        return s

    @property
    def num_actions(self) -> int:
        return self.size * self.size

    def is_terminal(self) -> bool:
        return self.over

    def terminal_value(self) -> float:
        """Outcome for the player to move in a finished game: -1 lost, 0 drawn."""
        return float(self.winner * self.to_play)

    def legal_actions(self) -> list[int]:
        if self.over:
            return []
        return [i for i, v in enumerate(self.board) if v == 0]

    def legal_mask(self) -> np.ndarray:
        if self.over:
            return np.zeros(self.num_actions, dtype=bool)
        return np.asarray(self.board) == 0

    def run_through(self, cell: int, player: int) -> tuple[int, ...]:
        """The longest line of ``player`` stones through ``cell`` (counting ``cell`` as one)."""
        board, best = self.board, (cell,)
        for fwd, back in _lines(self.size)[cell]:
            run = [cell]
            for ray in (fwd, back):
                for sq in ray:
                    if board[sq] != player:
                        break
                    run.append(sq)
            if len(run) > len(best):
                best = tuple(run)
        return best

    def play(self, action: int) -> "GomokuState":
        if self.over:
            raise ValueError("the game is already over")
        cell = int(action)
        if not 0 <= cell < self.num_actions or self.board[cell]:
            raise ValueError(f"illegal move {action_to_str(cell, self.size) if 0 <= cell < self.num_actions else cell}")
        me = self.to_play
        self.board[cell] = me
        self.num_moves += 1
        self.last_move = cell
        self._empty -= 1
        run = self.run_through(cell, me)
        if len(run) >= WIN:
            self.over, self.winner = True, me
            self.line = tuple(sorted(run))
            self.reason = f"{len(run)} in a row"
        elif self._empty == 0:
            self.over, self.reason = True, "board full"
        self.to_play = -me
        return self

    def winning_line(self) -> tuple[int, ...]:
        return self.line

    # ------------------------------------------------------ canonical encoding
    def canonical_board(self) -> np.ndarray:
        return np.asarray(self.board, dtype=np.int8).reshape(self.size, self.size) * self.to_play

    def encode(self) -> np.ndarray:
        """Compact int8 planes ``(2, n, n)``: own stones, opponent stones."""
        b = self.canonical_board()
        return np.stack((b > 0, b < 0)).astype(np.int8)

    def policy_from_canonical(self, policy: np.ndarray) -> np.ndarray:
        return policy

    policy_to_canonical = policy_from_canonical

    # ------------------------------------------------------------- utilities
    def random_playout_winner(self, rng: random.Random) -> int:
        """Random moves to the end; 0 for a draw. Four of five moves go next to a stone already on the
        board: uniformly random stones far from all others rarely decide a game."""
        s, n = self.copy(), self.size
        empty = set(s.legal_actions())
        near = {sq for sq in empty if any(s.board[x] for x in _neighbours(n)[sq])}
        while not s.over:
            pool = near if near and rng.random() < 0.8 else empty
            cell = rng.choice(tuple(pool))
            s.play(cell)
            empty.discard(cell)
            near.discard(cell)
            near.update(x for x in _neighbours(n)[cell] if x in empty)
        return s.winner

    @classmethod
    def from_board(cls, board, to_play: int | None = None, size: int | None = None) -> "GomokuState":
        """A set-up position (values -1, 0, 1). Without ``to_play`` the side with fewer stones moves
        (Black when equal). A position with a line of five is finished (won by its owner)."""
        arr = [int(v) for v in np.asarray(board, dtype=np.int64).reshape(-1)]
        n = size or int(round(len(arr) ** 0.5))
        if n * n != len(arr):
            raise ValueError("the board must have size*size squares")
        if any(v not in (-1, 0, 1) for v in arr):
            raise ValueError("stones must be -1, 0 or 1")
        state = cls(n)
        state.board = arr
        black, white = arr.count(BLACK), arr.count(WHITE)
        state.num_moves = black + white
        state._empty = n * n - black - white
        state.to_play = to_play if to_play in (BLACK, WHITE) else (BLACK if black <= white else WHITE)
        for player in (BLACK, WHITE):
            for cell, v in enumerate(arr):
                if v == player:
                    run = state.run_through(cell, player)
                    if len(run) >= WIN:
                        state.over, state.winner, state.line = True, player, tuple(sorted(run))
                        state.reason = f"{len(run)} in a row"
                        return state
        if state._empty == 0:
            state.over, state.reason = True, "board full"
        return state

    def to_2d(self) -> list[list[int]]:
        n = self.size
        return [self.board[r * n:(r + 1) * n] for r in range(n)]

    def render(self, highlight: int | None = None) -> str:
        """ASCII board: x black, o white; the last stone in brackets."""
        n = self.size
        symbols = {0: ".", BLACK: "x", WHITE: "o"}
        lines = ["    " + " ".join(COLUMN_NAMES[:n])]
        mark = self.last_move if highlight is None else highlight
        for r in range(n):
            row = "".join((f"({symbols[self.board[r * n + c]]})" if r * n + c == mark else
                           f" {symbols[self.board[r * n + c]]}") for c in range(n))
            lines.append(f"{n - r:>3}{row}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (f"GomokuState(size={self.size}, to_play={self.to_play}, winner={self.winner}, "
                f"over={self.over}, moves={self.num_moves})")


# ------------------------------------------------------------------ notation (rows from the bottom)
def square_name(cell: int, size: int) -> str:
    r, c = divmod(int(cell), size)
    return f"{COLUMN_NAMES[c]}{size - r}"


def parse_square(text: str, size: int) -> int:
    text = text.strip().lower()
    if len(text) < 2 or text[0] not in COLUMN_NAMES[:size] or not text[1:].isdigit():
        raise ValueError(f"cannot parse square {text!r} (write it like h8)")
    row = int(text[1:])
    if not 1 <= row <= size:
        raise ValueError(f"row out of range in {text!r}")
    return (size - row) * size + COLUMN_NAMES.index(text[0])


def action_to_str(action: int, size: int) -> str:
    return square_name(action, size)


def str_to_action(text: str, size: int) -> int:
    return parse_square(text, size)


# ------------------------------------------------------------------ the game for the registry
def _board_state(board: list[int], size: int, to_play: int | None) -> GomokuState:
    check_size(size)
    return GomokuState.from_board(board, to_play, size)


def _prune(planes):
    """Occupied squares are never legal."""
    return (planes[:, 0] + planes[:, 1]).flatten(1) > 0


def _expectation(n: int) -> str:
    if n <= 9:
        return "9x9 is the quickest start; the evaluation chart shows when it overtakes the rollout MCTS."
    if n <= 11:
        return "11x11 takes several hours on a CPU; a GPU helps."
    return f"{n}x{n} needs many hours and a GPU for strong play. Start with 9x9 to see progress sooner."


SPEC = GameSpec(
    name="gomoku", title="Gomoku", sizes=SIZES, default_size=15, planes=PLANES, policy_planes=1,
    symmetry="dihedral", players=("Black", "White"), draws=True,
    rules="Freestyle Gomoku. Black moves first; the players place a stone on any empty square in turn. "
          "Five or more stones in an unbroken line (across, down or diagonally) win. A full board is a "
          "draw.",
    new_state=GomokuState, to_str=action_to_str, from_str=str_to_action, board_state=_board_state,
    notation="'h8' (column letter, row number counted from the bottom)", prune=_prune,
    accepts=lambda n: MIN_SIZE <= n <= MAX_SIZE,
    look=Look(input="place", pieces={BLACK: "stone-black", WHITE: "stone-white"},
              setup=((BLACK, "Black stone"), (WHITE, "White stone")), colours=("#9aa3b5", "#ece6da"),
              light="#c8a165", dark="#c8a165", hover="#d6b47c", grid="#7a5a2c", piece_fill=0.84),
    planning=Planning(
        length_ratio=0.3, schedule_ratio=0.35, branching=lambda n: 0.8 * n * n,
        profile=lambda n: min(11, max(7, n - 2)), temperature=lambda n: 4, gpu_from=13,
        cpu_choice="9x9 or 11x11",
        sizes={9: "The quickest board to learn; good for a first run on a CPU.",
               11: "A good compromise; several hours on a CPU.",
               13: "Larger board; a GPU helps.",
               15: "The standard board; a GPU and many hours for strong play."},
        expectation=_expectation, default_template="gomoku9",
        balance="Freestyle Gomoku favours Black, who moves first (15x15 is a proven win for Black): a "
                "rising share of Black wins in self-play is expected."),
)
