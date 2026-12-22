"""Reversi engine (the rules of Othello) with the interface of :mod:`hexzero.games.base`.

Rules
-----
* The board is ``size x size`` with an even size (6, 8 or 10; 8 is the Othello board). The four
  centre squares start with two stones each, placed diagonally: White on d4 and e5, Black on d5 and
  e4 on 8x8 (Othello coordinates: columns ``a``... from the left, rows ``1``... from the top).
* Player ``+1`` (Black) moves first. A move places a stone so that it encloses at least one straight
  line (horizontal, vertical or diagonal) of the opponent's stones between it and another own stone;
  all enclosed stones in all eight directions turn to the mover's colour.
* A player without a legal move passes, and the other player moves again. The game ends when neither
  player can move (always when the board is full). More stones win; equal numbers are a draw.

Actions
-------
One action per square: ``action = square = row * size + col``; one policy plane. A pass is not an
action: it happens inside :meth:`ReversiState.play`, so the same player may move twice in a row (the
search backs values up by the player to move at each node, as for checkers multi-jumps).

Canonical form and symmetry
---------------------------
The network sees own and opponent stones (two planes): the rules treat both colours alike, so no
geometric transformation is needed and the policy maps to itself. All eight symmetries of the square
(rotations and reflections) keep the rules, so the replay buffer augments positions with them
(``symmetry = "dihedral"``).

Known results: 6x6 Othello is solved as a win for White (the second player) by 16 to 20 with perfect
play (Feinstein, 1993); 8x8 Othello was weakly solved as a draw (Takizawa, 2023).
"""
from __future__ import annotations

import random
from functools import lru_cache

import numpy as np

from .base import GameSpec, Look, Planning

BLACK, WHITE = 1, -1
SIZES = (6, 8, 10)
PLANES = 2                # own stones, opponent stones
COLUMN_NAMES = "abcdefghijklmnopqrstuvwxyz"
DIRECTIONS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def check_size(size: int) -> None:
    if size not in SIZES:
        raise ValueError(f"reversi is played on {', '.join(map(str, SIZES))} squares, not {size}")


@lru_cache(maxsize=None)
def _rays(size: int) -> tuple[tuple[tuple[int, ...], ...], ...]:
    """Per square: the squares in each of the eight directions, nearest first (rays of length >= 2:
    a shorter ray can never enclose a stone)."""
    n = size
    out = []
    for cell in range(n * n):
        r0, c0 = divmod(cell, n)
        rays = []
        for dr, dc in DIRECTIONS:
            ray, r, c = [], r0 + dr, c0 + dc
            while 0 <= r < n and 0 <= c < n:
                ray.append(r * n + c)
                r, c = r + dr, c + dc
            if len(ray) >= 2:
                rays.append(tuple(ray))
        out.append(tuple(rays))
    return tuple(out)


def start_board(size: int) -> list[int]:
    n, m = size, size // 2
    board = [0] * (n * n)
    board[(m - 1) * n + m - 1] = board[m * n + m] = WHITE
    board[(m - 1) * n + m] = board[m * n + m - 1] = BLACK
    return board


class ReversiState:
    """A mutable Reversi position. ``board`` holds ``0``, ``+1`` (black) and ``-1`` (white)."""

    __slots__ = ("size", "board", "to_play", "winner", "over", "num_moves", "last_move", "passed", "reason",
                 "_legal")
    game = "reversi"

    def __init__(self, size: int = 8):
        check_size(size)
        self.size = size
        self.board = start_board(size)
        self.to_play = BLACK
        self.winner = 0
        self.over = False
        self.num_moves = 0
        self.last_move = -1
        self.passed = False       # the player not to move had no move after the last move
        self.reason = ""
        self._legal: list[int] | None = None

    # ------------------------------------------------------------------ basics
    def copy(self) -> "ReversiState":
        s = ReversiState.__new__(ReversiState)
        s.size = self.size
        s.board = self.board.copy()
        s.to_play = self.to_play
        s.winner = self.winner
        s.over = self.over
        s.num_moves = self.num_moves
        s.last_move = self.last_move
        s.passed = self.passed
        s.reason = self.reason
        s._legal = self._legal
        return s

    @property
    def num_actions(self) -> int:
        return self.size * self.size

    def is_terminal(self) -> bool:
        return self.over

    def terminal_value(self) -> float:
        """Outcome for the player to move in a finished game: -1 lost, 0 drawn, +1 won."""
        return float(self.winner * self.to_play)

    def count(self) -> tuple[int, int]:
        """Stones of Black and of White."""
        return self.board.count(BLACK), self.board.count(WHITE)

    def flips(self, cell: int, player: int | None = None) -> list[int]:
        """The stones a stone of ``player`` on ``cell`` would turn (empty: not a legal move)."""
        board = self.board
        if board[cell]:
            return []
        me = self.to_play if player is None else player
        out: list[int] = []
        for ray in _rays(self.size)[cell]:
            run = 0
            for sq in ray:
                v = board[sq]
                if v == -me:
                    run += 1
                    continue
                if v == me and run:
                    out.extend(ray[:run])
                break
        return out

    def _moves(self, player: int) -> list[int]:
        return [cell for cell in range(self.size * self.size) if self.flips(cell, player)]

    def legal_actions(self) -> list[int]:
        if self.over:
            return []
        if self._legal is None:
            self._legal = self._moves(self.to_play)
        return self._legal

    def legal_mask(self) -> np.ndarray:
        mask = np.zeros(self.num_actions, dtype=bool)
        mask[self.legal_actions()] = True
        return mask

    def play(self, action: int) -> "ReversiState":
        """Place a stone (returns ``self``); passes and the end of the game follow automatically."""
        if self.over:
            raise ValueError("the game is already over")
        cell = int(action)
        flipped = self.flips(cell) if 0 <= cell < self.size * self.size else []
        if not flipped:
            raise ValueError(f"illegal move {action_to_str(cell, self.size) if 0 <= cell < self.num_actions else cell}")
        me = self.to_play
        self.board[cell] = me
        for sq in flipped:
            self.board[sq] = me
        self.num_moves += 1
        self.last_move = cell
        self._advance(-me)
        return self

    def _advance(self, nxt: int) -> None:
        """Give the move to ``nxt``; it passes back if ``nxt`` cannot move; the game ends if neither can."""
        self._legal = None
        self.passed = False
        self.to_play = nxt
        if self.legal_actions():
            return
        self.to_play = -nxt
        self._legal = None
        if self.legal_actions():
            self.passed = True
            return
        self.to_play = nxt  # neither can move: the game ends with the turn where it was due
        self._finish()

    def _finish(self) -> None:
        black, white = self.count()
        self.over = True
        self._legal = []
        self.winner = (black > white) - (black < white)
        self.reason = f"{max(black, white)} to {min(black, white)}" if black != white else f"{black} to {white}"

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
        """Uniformly random moves to the end (at most the empty squares); 0 for a draw."""
        s = self.copy()
        while not s.over:
            s.play(rng.choice(s.legal_actions()))
        return s.winner

    @classmethod
    def from_board(cls, board, to_play: int = BLACK, size: int | None = None) -> "ReversiState":
        """A set-up position (values -1, 0, 1). A side to move without a move passes; a position where
        neither side can move is finished."""
        arr = [int(v) for v in np.asarray(board, dtype=np.int64).reshape(-1)]
        n = size or int(round(len(arr) ** 0.5))
        if n * n != len(arr):
            raise ValueError("the board must have size*size squares")
        if any(v not in (-1, 0, 1) for v in arr):
            raise ValueError("stones must be -1, 0 or 1")
        state = cls(n)
        state.board = arr
        state.num_moves = max(0, sum(1 for v in arr if v) - 4)  # stones placed since the start
        state._advance(to_play)
        return state

    def to_2d(self) -> list[list[int]]:
        n = self.size
        return [self.board[r * n:(r + 1) * n] for r in range(n)]

    def render(self, highlight: int | None = None) -> str:
        """ASCII board: x black, o white, * a legal move of the player to move."""
        n = self.size
        legal = set(self.legal_actions())
        symbols = {0: ".", BLACK: "x", WHITE: "o"}
        lines = ["   " + " ".join(COLUMN_NAMES[:n])]
        for r in range(n):
            row = ["*" if r * n + c in legal else symbols[self.board[r * n + c]] for c in range(n)]
            lines.append(f"{r + 1:>2} " + " ".join(row))
        black, white = self.count()
        lines.append(f"   x: Black {black}, o: White {white}, *: legal moves")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (f"ReversiState(size={self.size}, to_play={self.to_play}, winner={self.winner}, "
                f"over={self.over}, moves={self.num_moves})")


# ------------------------------------------------------------------ notation (Othello: rows from the top)
def square_name(cell: int, size: int) -> str:
    r, c = divmod(int(cell), size)
    return f"{COLUMN_NAMES[c]}{r + 1}"


def parse_square(text: str, size: int) -> int:
    text = text.strip().lower()
    if len(text) < 2 or text[0] not in COLUMN_NAMES[:size] or not text[1:].isdigit():
        raise ValueError(f"cannot parse square {text!r} (write it like d3)")
    r = int(text[1:]) - 1
    if not 0 <= r < size:
        raise ValueError(f"row out of range in {text!r}")
    return r * size + COLUMN_NAMES.index(text[0])


def action_to_str(action: int, size: int) -> str:
    return square_name(action, size)


def str_to_action(text: str, size: int) -> int:
    return parse_square(text, size)


# ------------------------------------------------------------------ the game for the registry
def _board_state(board: list[int], size: int, to_play: int | None) -> ReversiState:
    check_size(size)
    return ReversiState.from_board(board, BLACK if to_play is None else to_play, size)


def _prune(planes):
    """Occupied squares are never legal."""
    return (planes[:, 0] + planes[:, 1]).flatten(1) > 0


def _expectation(n: int) -> str:
    if n <= 6:
        return ("6x6 is small (at most 32 moves) and solved: with perfect play White wins 20 to 16. A good "
                "first run on a CPU.")
    if n <= 8:
        return "8x8 is the Othello board; strong play needs many hours, and a GPU helps."
    return "10x10 needs a GPU and days of training."


SPEC = GameSpec(
    name="reversi", title="Reversi", sizes=SIZES, default_size=8, planes=PLANES, policy_planes=1,
    symmetry="dihedral", players=("Black", "White"), draws=True,
    rules="Reversi with the Othello start. Black moves first. Place a stone so that it encloses a line "
          "of the opponent's stones (in any of the eight directions) between it and one of your stones: "
          "the enclosed stones turn to your colour. Without a legal move you pass. The game ends when "
          "neither player can move; more stones win. The dots mark your legal moves.",
    new_state=ReversiState, to_str=action_to_str, from_str=str_to_action, board_state=_board_state,
    notation="'d3' (column letter, row number counted from the top)", prune=_prune, passes=True,
    look=Look(input="place", pieces={BLACK: "stone-black", WHITE: "stone-white"}, move_numbers=False,
              setup=((BLACK, "Black stone"), (WHITE, "White stone")), colours=("#9aa3b5", "#ece6da"),
              light="#3f7d59", dark="#3f7d59", hover="#4f9670", grid="#264d37", rows_from_top=True,
              show_legal=True),
    planning=Planning(
        length_ratio=0.9, schedule_ratio=0.9, branching=lambda n: 1.2 * n,
        profile=lambda n: n, temperature=lambda n: n, gpu_from=10, cpu_choice="6x6 or 8x8",
        sizes={6: "Small board, at most 32 moves; solved (White wins with perfect play). Quick on a CPU.",
               8: "The Othello board. Many hours of training; a GPU helps.",
               10: "Large board. GPU and days of training."},
        expectation=_expectation, default_template="reversi6",
        balance="6x6 Reversi is a win for White (the second player) with perfect play, 8x8 a draw: as the "
                "agent gets stronger, Black's share of the self-play wins on 6x6 should fall."),
)
