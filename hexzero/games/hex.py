"""Fast Hex game engine used by search, self-play and training.

Conventions:

* The board is ``size x size``; cell ``(row, col)`` has the flat index ``row * size + col``.
* Player ``+1`` ("white") moves first and connects the *left* edge (column 0)
  with the *right* edge (column ``size-1``).
* Player ``-1`` ("black") connects the *top* edge (row 0) with the *bottom*
  edge (row ``size-1``).
* Neighbours of ``(r, c)``: ``(r±1, c)``, ``(r, c±1)``, ``(r-1, c+1)``, ``(r+1, c-1)``.

Hex has no draws, and a win can only be created by the move just played, so
win detection is a single flood fill from the last stone.

Canonical form
--------------
The network always sees the position from the perspective of the player to
move, oriented so that this player connects left-right. For player ``-1``
this is the transpose of the board with colours swapped. Transposition maps
the neighbour set onto itself, so it is an exact symmetry of the game. The
other symmetry used for data augmentation is the 180° rotation, which keeps
every edge assignment intact.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .base import GameSpec, Look, Planning

PLAYER_ONE = 1
PLAYER_TWO = -1
COLUMN_NAMES = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_NEIGHBOUR_OFFSETS = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, 1), (1, -1))


@dataclass(frozen=True)
class HexGeometry:
    """Static, size-dependent lookup tables (built once per board size)."""

    size: int
    num_cells: int
    neighbours: tuple[tuple[int, ...], ...]
    rows: tuple[int, ...]
    cols: tuple[int, ...]
    transpose_perm: np.ndarray  # canonical index <-> real index for player -1 (an involution)
    rot180_perm: np.ndarray


@lru_cache(maxsize=None)
def get_geometry(size: int) -> HexGeometry:
    if not 2 <= size <= 26:
        raise ValueError(f"board size must be within [2, 26], got {size}")
    neighbours = []
    for r in range(size):
        for c in range(size):
            cells = []
            for dr, dc in _NEIGHBOUR_OFFSETS:
                rr, cc = r + dr, c + dc
                if 0 <= rr < size and 0 <= cc < size:
                    cells.append(rr * size + cc)
            neighbours.append(tuple(cells))
    idx = np.arange(size * size)
    transpose_perm = (idx % size) * size + idx // size
    transpose_perm.setflags(write=False)
    rot180 = idx[::-1].copy()
    rot180.setflags(write=False)
    return HexGeometry(
        size=size,
        num_cells=size * size,
        neighbours=tuple(neighbours),
        rows=tuple(int(i) // size for i in idx),
        cols=tuple(int(i) % size for i in idx),
        transpose_perm=transpose_perm,
        rot180_perm=rot180,
    )


class HexState:
    """A mutable Hex position. ``copy()`` is cheap (one list copy)."""

    __slots__ = ("size", "geo", "board", "to_play", "winner", "num_moves", "last_move")
    game = "hex"

    def __init__(self, size: int = 7):
        self.geo = get_geometry(size)
        self.size = size
        self.board: list[int] = [0] * self.geo.num_cells
        self.to_play = PLAYER_ONE
        self.winner = 0
        self.num_moves = 0
        self.last_move = -1

    # ------------------------------------------------------------------ basics
    def copy(self) -> "HexState":
        s = HexState.__new__(HexState)
        s.size = self.size
        s.geo = self.geo
        s.board = self.board.copy()
        s.to_play = self.to_play
        s.winner = self.winner
        s.num_moves = self.num_moves
        s.last_move = self.last_move
        return s

    @property
    def num_actions(self) -> int:
        return self.geo.num_cells

    def is_terminal(self) -> bool:
        return self.winner != 0

    def terminal_value(self) -> float:
        """Outcome for the player to move in a finished game: Hex has no draws, so always -1."""
        return float(self.winner * self.to_play)

    def legal_actions(self) -> list[int]:
        if self.winner:
            return []
        return [i for i, v in enumerate(self.board) if v == 0]

    def legal_mask(self) -> np.ndarray:
        mask = np.asarray(self.board, dtype=np.int8) == 0
        if self.winner:
            mask[:] = False
        return mask

    def play(self, action: int) -> "HexState":
        """Play ``action`` in place (returns ``self`` for chaining)."""
        if self.winner:
            raise ValueError("the game is already over")
        if not 0 <= action < self.geo.num_cells or self.board[action] != 0:
            raise ValueError(f"illegal move {action_to_str(action, self.size)}")
        player = self.to_play
        self.board[action] = player
        self.num_moves += 1
        self.last_move = action
        if self._connects(action):
            self.winner = player
        self.to_play = -player
        return self

    def _connects(self, action: int) -> bool:
        """Does the group containing ``action`` touch both of its owner's edges?"""
        board = self.board
        colour = board[action]
        coord = self.geo.cols if colour == PLAYER_ONE else self.geo.rows
        neighbours = self.geo.neighbours
        last = self.size - 1
        start = end = False
        stack = [action]
        seen = {action}
        while stack:
            cell = stack.pop()
            k = coord[cell]
            if k == 0:
                start = True
            elif k == last:
                end = True
            if start and end:
                return True
            for nb in neighbours[cell]:
                if board[nb] == colour and nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        return False

    # ------------------------------------------------------ canonical encoding
    def canonical_board(self) -> np.ndarray:
        """``(size, size)`` int8 board seen by the player to move (+1 = own stones),
        oriented so that the player to move connects left-right."""
        b = np.asarray(self.board, dtype=np.int8).reshape(self.size, self.size)
        if self.to_play == PLAYER_TWO:
            b = -b.T
        return b

    def encode(self) -> np.ndarray:
        """Compact 2-plane int8 encoding ``(2, n, n)``: own stones, opponent stones."""
        b = self.canonical_board()
        return np.stack((b == 1, b == -1)).astype(np.int8)

    def to_canonical_action(self, action: int) -> int:
        return action if self.to_play == PLAYER_ONE else int(self.geo.transpose_perm[action])

    def policy_from_canonical(self, policy: np.ndarray) -> np.ndarray:
        """Re-index a canonical policy vector into real board indices."""
        return policy if self.to_play == PLAYER_ONE else policy[self.geo.transpose_perm]

    policy_to_canonical = policy_from_canonical

    # ------------------------------------------------------------- utilities
    def random_playout_winner(self, rng: random.Random) -> int:
        """Fill the board uniformly at random and return the winner.

        On a full Hex board exactly one player is connected, so it suffices to
        check whether player +1 connects left-right.
        """
        if self.winner:
            return self.winner
        board = self.board.copy()
        empty = [i for i, v in enumerate(board) if v == 0]
        rng.shuffle(empty)
        player = self.to_play
        for cell in empty:
            board[cell] = player
            player = -player
        return PLAYER_ONE if _connected_left_right(board, self.geo) else PLAYER_TWO

    @classmethod
    def from_board(cls, board, to_play: int | None = None) -> "HexState":
        """Build a state from a 2-D board (lists of rows with 1, -1 and 0)."""
        arr = np.asarray(board, dtype=np.int64)
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
            raise ValueError("board must be a square 2-D array")
        state = cls(arr.shape[0])
        state.board = [int(v) for v in arr.reshape(-1)]
        n_one = state.board.count(PLAYER_ONE)
        n_two = state.board.count(PLAYER_TWO)
        state.num_moves = n_one + n_two
        if to_play is None:
            to_play = PLAYER_ONE if n_one == n_two else PLAYER_TWO
        state.to_play = to_play
        if _connected_left_right(state.board, state.geo, PLAYER_ONE):
            state.winner = PLAYER_ONE
        elif _connected_top_bottom(state.board, state.geo):
            state.winner = PLAYER_TWO
        return state

    def to_2d(self) -> list[list[int]]:
        n = self.size
        return [self.board[r * n:(r + 1) * n] for r in range(n)]

    def render(self, highlight: int | None = None) -> str:
        """ASCII rendering. ``X`` = player +1 (left-right), ``O`` = player -1 (top-bottom)."""
        n = self.size
        if highlight is None:
            highlight = self.last_move
        symbols = {0: ".", PLAYER_ONE: "X", PLAYER_TWO: "O"}
        lines = ["   " + " ".join(COLUMN_NAMES[:n]) + "      (X: left-right, O: top-bottom)"]
        for r in range(n):
            cells = []
            for c in range(n):
                i = r * n + c
                ch = symbols[self.board[i]]
                cells.append(ch.lower() if i == highlight and ch != "." else ch)
            lines.append(" " * r + f"{r + 1:>2} " + " ".join(cells) + f" {r + 1}")
        lines.append(" " * n + "   " + " ".join(COLUMN_NAMES[:n]))
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"HexState(size={self.size}, to_play={self.to_play}, winner={self.winner}, moves={self.num_moves})"


def _connected_left_right(board, geo: HexGeometry, colour: int = PLAYER_ONE) -> bool:
    n = geo.size
    stack = [r * n for r in range(n) if board[r * n] == colour]
    seen = set(stack)
    while stack:
        cell = stack.pop()
        if geo.cols[cell] == n - 1:
            return True
        for nb in geo.neighbours[cell]:
            if board[nb] == colour and nb not in seen:
                seen.add(nb)
                stack.append(nb)
    return False


def _connected_top_bottom(board, geo: HexGeometry, colour: int = PLAYER_TWO) -> bool:
    n = geo.size
    stack = [c for c in range(n) if board[c] == colour]
    seen = set(stack)
    while stack:
        cell = stack.pop()
        if geo.rows[cell] == n - 1:
            return True
        for nb in geo.neighbours[cell]:
            if board[nb] == colour and nb not in seen:
                seen.add(nb)
                stack.append(nb)
    return False


def action_to_str(action: int, size: int) -> str:
    """Flat index -> human notation, e.g. ``(row=2, col=0)`` -> ``"A3"``."""
    r, c = divmod(int(action), size)
    return f"{COLUMN_NAMES[c]}{r + 1}"


def str_to_action(text: str, size: int) -> int:
    """Human notation (``"c4"``, ``"C4"``) -> flat index. Raises ``ValueError``."""
    text = text.strip().upper()
    if len(text) < 2 or text[0] not in COLUMN_NAMES[:size] or not text[1:].isdigit():
        raise ValueError(f"cannot parse move {text!r}")
    c = COLUMN_NAMES.index(text[0])
    r = int(text[1:]) - 1
    if not 0 <= r < size:
        raise ValueError(f"row out of range in {text!r}")
    return r * size + c


# ---------------------------------------------------------------------------- the game for the registry
def _board_state(board: list[int], size: int, to_play: int | None) -> HexState:
    if any(v not in (-1, 0, 1) for v in board):
        raise ValueError("a hex board holds -1, 0 and 1")
    return HexState.from_board(np.asarray(board).reshape(size, size), to_play)


def _prune(planes):
    """Occupied cells are never legal."""
    return (planes[:, 0] + planes[:, 1]).flatten(1) > 0


def _expectation(n: int) -> str:
    if n <= 5:
        return "5x5 and smaller are learned almost perfectly within minutes."
    if n <= 7:
        return ("On 7x7 the reference run beat a 400-simulation MCTS in 90 % of the games after about 10 "
                "iterations and became clearly stronger than casual human players within 1 to 2 hours.")
    if n <= 9:
        return "9x9 needs many hours; expect steady progress, measured by the evaluation chart."
    return "Boards of 11x11 and larger need a GPU and days of training to play well."


SPEC = GameSpec(
    name="hex", title="Hex", sizes=tuple(range(3, 20)), default_size=7, planes=2, policy_planes=1,
    symmetry="rot180", players=("X", "O"), draws=False,
    rules="Players place stones in turn. X (red) moves first and wins by connecting the left and right "
          "edges, O (blue) by connecting top and bottom. Hex has no draws.",
    new_state=HexState, to_str=action_to_str, from_str=str_to_action, board_state=_board_state,
    notation="a cell such as 'c3'", accepts=lambda n: 2 <= n <= 26, prune=_prune,
    look=Look(style="hex", input="place", pieces={1: "stone-red", -1: "stone-blue"},
              setup=((1, "Place X"), (-1, "Place O")), colours=("#d9573f", "#3f86d0")),
    planning=Planning(
        length_ratio=0.45, schedule_ratio=0.6, branching=lambda n: 0.75 * n * n, profile=lambda n: n,
        temperature=lambda n: max(2, n + 1), gpu_from=9, cpu_choice="7x7",
        sizes={5: "Learned in minutes; good to see AlphaZero work end to end.",
               7: "Recommended start. Strong play within an hour or two on a modern CPU or Mac.",
               9: "Much deeper game. Needs a GPU or a long time on a CPU (many hours).",
               11: "Classic tournament size. GPU and a day or more.",
               13: "Very demanding: a strong GPU and several days."},
        expectation=_expectation, default_template="hex7",
        balance="In Hex the first player has a winning strategy; strong self-play therefore often favours X, "
                "unless the first move is restricted."),
)
