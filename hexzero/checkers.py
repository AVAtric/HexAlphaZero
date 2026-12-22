"""Checkers (English draughts) engine with the same interface as :class:`hexzero.game.HexState`.

Rules
-----
* The board is ``size x size`` (6, 8 or 10); pieces stand on the dark squares, ``(row + col)`` odd.
  Each side starts with ``size / 2 - 1`` rows of men.
* Player ``+1`` (red) moves first and starts at the bottom (moving up, towards row 0); player ``-1``
  (blue) starts at the top.
* Men move one square diagonally forward; kings one square diagonally in any direction.
* Capturing is mandatory. A capture jumps over an adjacent enemy piece onto the empty square behind
  it; men capture forward only. A piece that can capture again must continue (the same player moves
  again); a man that reaches the far row is crowned and its move ends.
* A player without a legal move loses. The game is drawn after ``QUIET_PLIES`` moves without a
  capture or a man move, or after ``max_plies(size)`` moves in total.

Actions
-------
One action is one step or one single jump: ``action = kind * size**2 + cell`` where ``cell`` is the
square the piece starts on and ``kind = 4 * jump + direction`` with the directions
``(-1, -1), (-1, +1), (+1, -1), (+1, +1)``. A multi-jump is a sequence of jump actions by the same
player. The network has ``8`` policy planes, one per kind.

Canonical form
--------------
The network sees the position from the side to move: for player ``-1`` the board is rotated by 180
degrees and the colours are swapped, so the side to move always moves up. The rotation maps
direction ``d`` to ``3 - d`` and the cell ``i`` to ``size**2 - 1 - i``.
"""
from __future__ import annotations

import random
from functools import lru_cache

import numpy as np

PLAYER_ONE = 1
PLAYER_TWO = -1
MAN, KING = 1, 2
DIRECTIONS = ((-1, -1), (-1, 1), (1, -1), (1, 1))
KINDS = 8
SIZES = (6, 8, 10)
QUIET_PLIES = 80          # 40 moves of each side without a capture or a man move: draw
COLUMN_NAMES = "abcdefghijklmnopqrstuvwxyz"
PLANES = 5                # own men, own kings, opponent men, opponent kings, piece that must jump on


def max_plies(size: int) -> int:
    return 5 * size * size


@lru_cache(maxsize=None)
def _tables(size: int):
    """Per square and direction: the neighbour and the square behind it (-1 if off the board)."""
    n = size
    step = [[-1] * 4 for _ in range(n * n)]
    jump = [[-1] * 4 for _ in range(n * n)]
    for cell in range(n * n):
        r, c = divmod(cell, n)
        for d, (dr, dc) in enumerate(DIRECTIONS):
            if 0 <= r + dr < n and 0 <= c + dc < n:
                step[cell][d] = (r + dr) * n + c + dc
            if 0 <= r + 2 * dr < n and 0 <= c + 2 * dc < n:
                jump[cell][d] = (r + 2 * dr) * n + c + 2 * dc
    dark = tuple(i for i in range(n * n) if sum(divmod(i, n)) % 2 == 1)
    # canonical <-> real action index for player -1 (an involution)
    kinds = np.arange(KINDS)
    rotated_kind = (kinds // 4) * 4 + 3 - kinds % 4
    perm = (rotated_kind[:, None] * n * n + (n * n - 1 - np.arange(n * n))[None, :]).reshape(-1)
    perm.setflags(write=False)
    return tuple(map(tuple, step)), tuple(map(tuple, jump)), dark, perm


def check_size(size: int) -> None:
    if size not in SIZES:
        raise ValueError(f"checkers is played on {', '.join(map(str, SIZES))} squares, not {size}")


class CheckersState:
    """A mutable checkers position. ``board`` holds ``0``, ``+-1`` (men) and ``+-2`` (kings)."""

    __slots__ = ("size", "board", "to_play", "winner", "over", "num_moves", "last_move", "chain", "quiet",
                 "_legal")
    game = "checkers"

    def __init__(self, size: int = 8):
        check_size(size)
        self.size = size
        n = size
        rows = n // 2 - 1
        board = [0] * (n * n)
        for cell in _tables(n)[2]:
            r = cell // n
            if r < rows:
                board[cell] = PLAYER_TWO * MAN
            elif r >= n - rows:
                board[cell] = PLAYER_ONE * MAN
        self.board = board
        self.to_play = PLAYER_ONE
        self.winner = 0
        self.over = False
        self.num_moves = 0
        self.last_move = -1
        self.chain = -1           # square of the piece that has to continue capturing
        self.quiet = 0            # moves since the last capture or man move
        self._legal: list[int] | None = None

    # ------------------------------------------------------------------ basics
    def copy(self) -> "CheckersState":
        s = CheckersState.__new__(CheckersState)
        s.size = self.size
        s.board = self.board.copy()
        s.to_play = self.to_play
        s.winner = self.winner
        s.over = self.over
        s.num_moves = self.num_moves
        s.last_move = self.last_move
        s.chain = self.chain
        s.quiet = self.quiet
        s._legal = self._legal
        return s

    @property
    def num_actions(self) -> int:
        return KINDS * self.size * self.size

    def is_terminal(self) -> bool:
        return self.over

    def terminal_value(self) -> float:
        """Outcome for the player to move in a finished game: -1 lost, 0 drawn."""
        return float(self.winner * self.to_play)

    def legal_actions(self) -> list[int]:
        if self.over:
            return []
        if self._legal is None:
            self._legal = self._generate()
        return self._legal

    def legal_mask(self) -> np.ndarray:
        mask = np.zeros(self.num_actions, dtype=bool)
        mask[self.legal_actions()] = True
        return mask

    def _directions(self, piece: int) -> tuple[int, ...]:
        if abs(piece) == KING:
            return (0, 1, 2, 3)
        return (0, 1) if piece > 0 else (2, 3)

    def _jumps_from(self, cell: int) -> list[int]:
        n2 = self.size * self.size
        step, jump, _, _ = _tables(self.size)
        board, piece = self.board, self.board[cell]
        out = []
        for d in self._directions(piece):
            over, land = step[cell][d], jump[cell][d]
            if land >= 0 and board[land] == 0 and board[over] * piece < 0:
                out.append((4 + d) * n2 + cell)
        return out

    def _generate(self) -> list[int]:
        if self.chain >= 0:
            return self._jumps_from(self.chain)
        n2 = self.size * self.size
        step, _, dark, _ = _tables(self.size)
        board, me = self.board, self.to_play
        own = [cell for cell in dark if board[cell] * me > 0]
        jumps = [a for cell in own for a in self._jumps_from(cell)]
        if jumps:
            return jumps
        return [d * n2 + cell for cell in own for d in self._directions(board[cell])
                if step[cell][d] >= 0 and board[step[cell][d]] == 0]

    def play(self, action: int) -> "CheckersState":
        """Play ``action`` in place (returns ``self`` for chaining)."""
        if self.over:
            raise ValueError("the game is already over")
        if action not in self.legal_actions():
            raise ValueError(f"illegal move {action_to_str(action, self.size)}")
        n = self.size
        kind, cell = divmod(int(action), n * n)
        is_jump, d = divmod(kind, 4)
        step, jump, _, _ = _tables(n)
        board = self.board
        piece = board[cell]
        target = jump[cell][d] if is_jump else step[cell][d]
        board[cell] = 0
        if is_jump:
            board[step[cell][d]] = 0
        crowned = abs(piece) == MAN and target // n == (0 if piece > 0 else n - 1)
        board[target] = piece * KING if crowned else piece
        self.num_moves += 1
        self.last_move = int(action)
        self.quiet = 0 if is_jump or abs(piece) == MAN else self.quiet + 1
        self.chain = -1
        self._legal = None
        if is_jump and not crowned:
            more = self._jumps_from(target)
            if more:  # the same piece captures again: the same player moves
                self.chain = target
                self._legal = more
                return self
        self.to_play = -self.to_play
        if not self.legal_actions():
            self.winner = -self.to_play
            self.over = True
        elif self.quiet >= QUIET_PLIES or self.num_moves >= max_plies(n):
            self.over = True  # drawn
        return self

    # ------------------------------------------------------ canonical encoding
    def canonical_board(self) -> np.ndarray:
        b = np.asarray(self.board, dtype=np.int8).reshape(self.size, self.size)
        if self.to_play == PLAYER_TWO:
            b = -b[::-1, ::-1]
        return b

    def encode(self) -> np.ndarray:
        """Compact int8 planes ``(5, n, n)``: own men, own kings, opponent men, opponent kings and the
        piece that has to continue capturing."""
        n = self.size
        b = self.canonical_board()
        chain = np.zeros((n, n), dtype=bool)
        if self.chain >= 0:
            c = self.chain if self.to_play == PLAYER_ONE else n * n - 1 - self.chain
            chain.flat[c] = True
        return np.stack((b == MAN, b == KING, b == -MAN, b == -KING, chain)).astype(np.int8)

    def policy_from_canonical(self, policy: np.ndarray) -> np.ndarray:
        return policy if self.to_play == PLAYER_ONE else policy[_tables(self.size)[3]]

    policy_to_canonical = policy_from_canonical

    # ------------------------------------------------------------- utilities
    def random_playout_winner(self, rng: random.Random) -> int:
        """Play uniformly random moves to the end; 0 for a draw."""
        s = self.copy()
        while not s.over:
            s.play(rng.choice(s.legal_actions()))
        return s.winner

    @classmethod
    def from_board(cls, board, to_play: int = PLAYER_ONE, size: int | None = None) -> "CheckersState":
        """A position from a flat or 2-D board (values -2..2 on dark squares)."""
        arr = np.asarray(board, dtype=np.int64).reshape(-1)
        n = size or int(round(len(arr) ** 0.5))
        if n * n != len(arr):
            raise ValueError("the board must have size*size squares")
        state = cls(n)
        dark = set(_tables(n)[2])
        if any(v not in (-2, -1, 0, 1, 2) for v in arr) or any(arr[i] and i not in dark for i in range(n * n)):
            raise ValueError("pieces must be -2..2 and stand on dark squares")
        state.board = [int(v) for v in arr]
        state.to_play = to_play
        if not state.legal_actions():
            state.winner, state.over = -to_play, True
        return state

    def to_2d(self) -> list[list[int]]:
        n = self.size
        return [self.board[r * n:(r + 1) * n] for r in range(n)]

    def render(self, highlight: int | None = None) -> str:
        """ASCII board: r/R red man/king (moves up), b/B blue man/king."""
        n = self.size
        symbols = {0: ".", MAN: "r", KING: "R", -MAN: "b", -KING: "B"}
        dark = set(_tables(n)[2])
        lines = ["   " + " ".join(COLUMN_NAMES[:n])]
        for r in range(n):
            row = [symbols[self.board[r * n + c]] if r * n + c in dark else " " for c in range(n)]
            lines.append(f"{n - r:>2} " + " ".join(row))
        lines.append("   " + " ".join(COLUMN_NAMES[:n]) + "   (r: red, moves up; b: blue; capitals: kings)")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (f"CheckersState(size={self.size}, to_play={self.to_play}, winner={self.winner}, "
                f"over={self.over}, moves={self.num_moves})")


# ------------------------------------------------------------------ notation
def square_name(cell: int, size: int) -> str:
    r, c = divmod(int(cell), size)
    return f"{COLUMN_NAMES[c]}{size - r}"


def parse_square(text: str, size: int) -> int:
    text = text.strip().lower()
    if len(text) < 2 or text[0] not in COLUMN_NAMES[:size] or not text[1:].isdigit():
        raise ValueError(f"cannot parse square {text!r}")
    r = size - int(text[1:])
    if not 0 <= r < size:
        raise ValueError(f"row out of range in {text!r}")
    return r * size + COLUMN_NAMES.index(text[0])


def action_target(action: int, size: int) -> int:
    kind, cell = divmod(int(action), size * size)
    is_jump, d = divmod(kind, 4)
    table = _tables(size)[1 if is_jump else 0]
    return table[cell][d]


def action_source(action: int, size: int) -> int:
    return int(action) % (size * size)


def action_to_str(action: int, size: int) -> str:
    """``"c3-d4"`` for a step, ``"c3xe5"`` for a capture."""
    kind = int(action) // (size * size)
    return f"{square_name(action_source(action, size), size)}{'x' if kind >= 4 else '-'}" \
           f"{square_name(action_target(action, size), size)}"


def str_to_action(text: str, size: int) -> int:
    """``"c3-d4"``, ``"c3xe5"`` or ``"c3 d4"`` -> action. Raises ``ValueError``."""
    t = text.strip().lower().replace("x", " ").replace("-", " ").split()
    if len(t) != 2:
        raise ValueError(f"cannot parse move {text!r} (write it like c3-d4)")
    a, b = parse_square(t[0], size), parse_square(t[1], size)
    (ra, ca), (rb, cb) = divmod(a, size), divmod(b, size)
    dr, dc = rb - ra, cb - ca
    if abs(dr) != abs(dc) or abs(dr) not in (1, 2):
        raise ValueError(f"{text!r} is not a diagonal step or jump")
    d = DIRECTIONS.index((dr // abs(dr), dc // abs(dc)))
    return ((4 if abs(dr) == 2 else 0) + d) * size * size + a
