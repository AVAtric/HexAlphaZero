"""Chess engine with the same interface as the other games, in plain Python (no chess library).

Boards
------
* ``8``: chess under the FIDE rules: castling, en passant, promotion to any piece, check, checkmate
  and stalemate; draws by the fifty-move rule, threefold repetition and insufficient material.
* ``6``: Los Alamos chess (1956, the first chess played by a computer program): no bishops, the back
  rank R N Q K N R, pawns move one square only (no en passant), no castling, promotion to queen, rook
  or knight. The same draw rules. Learned far faster than 8x8 and a good start on a CPU.

A game longer than ``max_plies(size)`` is drawn as well (self-play of an untrained network wanders).

Squares and pieces
------------------
``board`` is flat, row 0 at the top (Black's back rank), square ``row * size + col``. Values: 1 pawn,
2 knight, 3 bishop, 4 rook, 5 queen, 6 king, positive for White (player ``+1``, moves first, moves up)
and negative for Black (player ``-1``).

Actions (as AlphaZero)
----------------------
``action = plane * size**2 + from_square`` with 73 planes: 56 "queen" moves (8 directions x distance
1..7; also pawn moves, king moves, castling as a two-square king move and promotion to a queen), 8
knight moves and 9 under-promotions (to knight, bishop, rook x capture left / straight / capture right,
seen from the moving side). The network sees the board from the side to move: for Black the rows are
mirrored and the colours swapped (``policy_to_canonical``).
"""
from __future__ import annotations

import random
from functools import lru_cache

import numpy as np

from .base import GameSpec, Look, Planning, area_profile

WHITE, BLACK = 1, -1
PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING = 1, 2, 3, 4, 5, 6
SIZES = (6, 8)
FILES = "abcdefghijklmnopqrstuvwxyz"
LETTERS = {PAWN: "P", KNIGHT: "N", BISHOP: "B", ROOK: "R", QUEEN: "Q", KING: "K"}
VALUES = {PAWN: 1, KNIGHT: 3, BISHOP: 3, ROOK: 5, QUEEN: 9, KING: 0}

DIRECTIONS = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))  # N NE E SE S SW W NW
KNIGHT_JUMPS = ((-2, -1), (-2, 1), (-1, 2), (1, 2), (2, 1), (2, -1), (1, -2), (-1, -2))
MAX_DISTANCE = 7
KNIGHT_PLANE = 8 * MAX_DISTANCE                  # 56
UNDER_PLANE = KNIGHT_PLANE + len(KNIGHT_JUMPS)   # 64
UNDER_PIECES = (KNIGHT, BISHOP, ROOK)
PLANES = UNDER_PLANE + 9                         # 73
INPUT_PLANES = 20   # 12 pieces, 4 castling rights, en passant, repetition, 50-move clock >= 50 and >= 80

ORTHOGONAL = (0, 2, 4, 6)
DIAGONAL = (1, 3, 5, 7)
# castling (8x8): right bit, king from, king to, rook from, rook to, squares that must be empty,
# squares the king passes (must not be attacked)
WK, WQ, BK, BQ = 1, 2, 4, 8


def max_plies(size: int) -> int:
    return 300 if size <= 6 else 512


def check_size(size: int) -> None:
    if size not in SIZES:
        raise ValueError(f"chess is played on {', '.join(map(str, SIZES))} squares, not {size}")


def start_rank(size: int) -> tuple[int, ...]:
    if size == 6:
        return (ROOK, KNIGHT, QUEEN, KING, KNIGHT, ROOK)
    return (ROOK, KNIGHT, BISHOP, QUEEN, KING, BISHOP, KNIGHT, ROOK)


@lru_cache(maxsize=None)
def _tables(size: int):
    """Rays, knight and king targets per square, the action of every (from, plane), and the
    canonical permutation (rows mirrored) of the actions."""
    n = size
    rays = []
    knights = []
    kings = []
    for sq in range(n * n):
        r, c = divmod(sq, n)
        sq_rays = []
        for dr, dc in DIRECTIONS:
            ray = []
            rr, cc = r + dr, c + dc
            while 0 <= rr < n and 0 <= cc < n:
                ray.append(rr * n + cc)
                rr, cc = rr + dr, cc + dc
            sq_rays.append(tuple(ray))
        rays.append(tuple(sq_rays))
        knights.append(tuple((i, (r + dr) * n + c + dc) for i, (dr, dc) in enumerate(KNIGHT_JUMPS)
                             if 0 <= r + dr < n and 0 <= c + dc < n))
        kings.append(tuple(ray[0] for ray in sq_rays if ray))
    # canonical: rows mirrored. Directions (dr, dc) -> (-dr, dc); under-promotions are relative to the mover
    flip_dir = [DIRECTIONS.index((-dr, dc)) for dr, dc in DIRECTIONS]
    flip_knight = [KNIGHT_JUMPS.index((-dr, dc)) for dr, dc in KNIGHT_JUMPS]
    plane_map = list(range(PLANES))
    for d in range(8):
        for k in range(MAX_DISTANCE):
            plane_map[d * MAX_DISTANCE + k] = flip_dir[d] * MAX_DISTANCE + k
    for i in range(8):
        plane_map[KNIGHT_PLANE + i] = KNIGHT_PLANE + flip_knight[i]
    cells = np.arange(n * n)
    mirrored = (n - 1 - cells // n) * n + cells % n
    perm = (np.asarray(plane_map)[:, None] * n * n + mirrored[None, :]).reshape(-1)
    perm.setflags(write=False)
    return tuple(rays), tuple(knights), tuple(kings), perm


@lru_cache(maxsize=None)
def _castling(size: int):
    if size != 8:
        return ()
    n = size
    out = []
    for colour, row in ((WHITE, n - 1), (BLACK, 0)):
        king = row * n + 4
        out.append((WK if colour == WHITE else BK, colour, king, king + 2, row * n + 7, king + 1,
                    (king + 1, king + 2), (king + 1, king + 2)))
        out.append((WQ if colour == WHITE else BQ, colour, king, king - 2, row * n, king - 1,
                    (king - 1, king - 2, king - 3), (king - 1, king - 2)))
    return tuple(out)


class ChessState:
    """A mutable chess position."""

    __slots__ = ("size", "board", "to_play", "winner", "over", "num_moves", "last_move", "castling", "ep",
                 "clock", "history", "kings", "reason", "_legal")
    game = "chess"

    def __init__(self, size: int = 8):
        check_size(size)
        n = size
        self.size = size
        board = [0] * (n * n)
        for c, piece in enumerate(start_rank(n)):
            board[c] = -piece
            board[(n - 1) * n + c] = piece
            board[n + c] = -PAWN
            board[(n - 2) * n + c] = PAWN
        self.board = board
        self.to_play = WHITE
        self.winner = 0
        self.over = False
        self.num_moves = 0
        self.last_move = -1
        self.castling = (WK | WQ | BK | BQ) if n == 8 else 0
        self.ep = -1                 # en passant target square
        self.clock = 0               # plies since the last capture or pawn move
        self.kings = [board.index(KING), board.index(-KING)]  # white, black
        self.history: list[int] = [self._key()]  # positions since the last capture or pawn move
        self.reason = ""
        self._legal: list[int] | None = None

    # ------------------------------------------------------------------ basics
    def copy(self) -> "ChessState":
        s = ChessState.__new__(ChessState)
        s.size = self.size
        s.board = self.board.copy()
        s.to_play = self.to_play
        s.winner = self.winner
        s.over = self.over
        s.num_moves = self.num_moves
        s.last_move = self.last_move
        s.castling = self.castling
        s.ep = self.ep
        s.clock = self.clock
        s.history = self.history.copy()
        s.kings = self.kings.copy()
        s.reason = self.reason
        s._legal = self._legal
        return s

    @property
    def num_actions(self) -> int:
        return PLANES * self.size * self.size

    def is_terminal(self) -> bool:
        return self.over

    def terminal_value(self) -> float:
        """Outcome for the player to move in a finished game: -1 lost (checkmated), 0 drawn."""
        return float(self.winner * self.to_play)

    def _key(self) -> int:
        return hash((tuple(self.board), self.to_play, self.castling, self.ep))

    def king(self, colour: int) -> int:
        return self.kings[0 if colour == WHITE else 1]

    # ------------------------------------------------------------------ attacks
    def attacked(self, sq: int, by: int) -> bool:
        """Is square ``sq`` attacked by a piece of colour ``by``?"""
        n, board = self.size, self.board
        rays, knights, kings, _ = _tables(n)
        for _, t in knights[sq]:
            if board[t] == by * KNIGHT:
                return True
        for t in kings[sq]:
            if board[t] == by * KING:
                return True
        r, c = divmod(sq, n)
        pr = r + by  # a white pawn (moving up) attacks from the row below
        if 0 <= pr < n:
            for pc in (c - 1, c + 1):
                if 0 <= pc < n and board[pr * n + pc] == by * PAWN:
                    return True
        sq_rays = rays[sq]
        for d in ORTHOGONAL:
            for t in sq_rays[d]:
                v = board[t]
                if v:
                    if v == by * ROOK or v == by * QUEEN:
                        return True
                    break
        for d in DIAGONAL:
            for t in sq_rays[d]:
                v = board[t]
                if v:
                    if v == by * BISHOP or v == by * QUEEN:
                        return True
                    break
        return False

    def in_check(self, colour: int | None = None) -> bool:
        colour = self.to_play if colour is None else colour
        return self.attacked(self.king(colour), -colour)

    # ------------------------------------------------------------------ move generation
    def legal_actions(self) -> list[int]:
        if self.over:
            return []
        if self._legal is None:
            self._legal = [a for a in self._pseudo() if self._is_safe(a)]
        return self._legal

    def legal_mask(self) -> np.ndarray:
        mask = np.zeros(self.num_actions, dtype=bool)
        mask[self.legal_actions()] = True
        return mask

    def _pseudo(self) -> list[int]:
        n, board, me = self.size, self.board, self.to_play
        n2 = n * n
        rays, knights, kings, _ = _tables(n)
        out: list[int] = []
        last_row = 0 if me == WHITE else n - 1
        home_row = n - 2 if me == WHITE else 1
        for sq in range(n2):
            v = board[sq] * me
            if v <= 0:
                continue
            if v == PAWN:
                r, c = divmod(sq, n)
                fr = r - me
                if not 0 <= fr < n:
                    continue
                ahead = fr * n + c
                promote = fr == last_row
                if board[ahead] == 0:
                    d = 0 if me == WHITE else 4
                    out.append((d * MAX_DISTANCE) * n2 + sq)
                    if promote:
                        out.extend((UNDER_PLANE + 3 * i + 1) * n2 + sq for i in range(3) if n == 8 or i != 1)
                    elif n == 8 and r == home_row and board[ahead - me * n] == 0:
                        out.append((d * MAX_DISTANCE + 1) * n2 + sq)
                for dc, side in ((-1, 0), (1, 2)):
                    cc = c + dc
                    if not 0 <= cc < n:
                        continue
                    t = fr * n + cc
                    if board[t] * me < 0 or t == self.ep:
                        d = DIRECTIONS.index((-me, dc))
                        out.append((d * MAX_DISTANCE) * n2 + sq)
                        if promote:
                            out.extend((UNDER_PLANE + 3 * i + side) * n2 + sq for i in range(3) if n == 8 or i != 1)
            elif v == KNIGHT:
                out.extend((KNIGHT_PLANE + i) * n2 + sq for i, t in knights[sq] if board[t] * me <= 0)
            elif v == KING:
                for d, ray in enumerate(rays[sq]):
                    if ray and board[ray[0]] * me <= 0:
                        out.append((d * MAX_DISTANCE) * n2 + sq)
            else:
                dirs = ORTHOGONAL if v == ROOK else DIAGONAL if v == BISHOP else range(8)
                for d in dirs:
                    for k, t in enumerate(rays[sq][d]):
                        x = board[t] * me
                        if x > 0:
                            break
                        out.append((d * MAX_DISTANCE + k) * n2 + sq)
                        if x < 0:
                            break
        for right, colour, king, king_to, rook, rook_to, empty, passes in _castling(n):
            if colour == me and self.castling & right and board[king] == me * KING and board[rook] == me * ROOK \
                    and all(board[s] == 0 for s in empty) and not self.attacked(king, -me) \
                    and not any(self.attacked(s, -me) for s in passes):
                d = 2 if king_to > king else 6
                out.append((d * MAX_DISTANCE + 1) * n2 + king)
        return out

    def _decode(self, action: int) -> tuple[int, int, int]:
        """(from, to, promotion piece or 0) of an action."""
        n = self.size
        n2 = n * n
        plane, sq = divmod(int(action), n2)
        r, c = divmod(sq, n)
        if plane < KNIGHT_PLANE:
            d, k = divmod(plane, MAX_DISTANCE)
            dr, dc = DIRECTIONS[d]
            to = (r + dr * (k + 1)) * n + c + dc * (k + 1)
            promo = QUEEN if abs(self.board[sq]) == PAWN and to // n in (0, n - 1) else 0
            return sq, to, promo
        if plane < UNDER_PLANE:
            dr, dc = KNIGHT_JUMPS[plane - KNIGHT_PLANE]
            return sq, (r + dr) * n + c + dc, 0
        piece, side = divmod(plane - UNDER_PLANE, 3)
        me = 1 if self.board[sq] > 0 else -1
        return sq, (r - me) * n + c + side - 1, UNDER_PIECES[piece]

    def _is_safe(self, action: int) -> bool:
        """Does the move leave the own king out of check? (made and taken back on the board)"""
        board, me = self.board, self.to_play
        frm, to, _ = self._decode(action)
        piece, taken = board[frm], board[to]
        board[to], board[frm] = piece, 0
        ep_square = -1
        if abs(piece) == PAWN and to == self.ep and taken == 0:
            ep_square = to + me * self.size
            taken_ep, board[ep_square] = board[ep_square], 0
        king = to if abs(piece) == KING else self.king(me)
        safe = not self.attacked(king, -me)
        board[frm], board[to] = piece, taken
        if ep_square >= 0:
            board[ep_square] = taken_ep
        return safe

    # ------------------------------------------------------------------ playing
    def play(self, action: int) -> "ChessState":
        """Play ``action`` in place (returns ``self`` for chaining)."""
        if self.over:
            raise ValueError("the game is already over")
        if action not in self.legal_actions():
            raise ValueError(f"illegal move {action_to_str(action, self.size)}")
        n, board, me = self.size, self.board, self.to_play
        frm, to, promo = self._decode(action)
        piece, taken = board[frm], board[to]
        kind = abs(piece)
        board[frm] = 0
        board[to] = me * promo if promo else piece
        if kind == PAWN and to == self.ep and taken == 0:
            board[to + me * n] = 0
            taken = -me * PAWN
        if kind == KING:
            self.kings[0 if me == WHITE else 1] = to
            if abs(to - frm) == 2:  # castling: the rook jumps over the king
                for _, colour, king, king_to, rook, rook_to, _, _ in _castling(n):
                    if colour == me and king == frm and king_to == to:
                        board[rook_to], board[rook] = board[rook], 0
        self.ep = (frm + to) // 2 if kind == PAWN and abs(to - frm) == 2 * n else -1
        if self.castling:
            for right, colour, king, _, rook, _, _, _ in _castling(n):
                if frm in (king, rook) or to == rook:
                    self.castling &= ~right
        irreversible = kind == PAWN or taken != 0
        self.clock = 0 if irreversible else self.clock + 1
        self.num_moves += 1
        self.last_move = int(action)
        self.to_play = -me
        self._legal = None
        key = self._key()
        if irreversible:
            self.history = [key]
        else:
            self.history.append(key)
        self._finish(key)
        return self

    def _finish(self, key: int) -> None:
        if not self.legal_actions():
            self.over = True
            if self.in_check():
                self.winner, self.reason = -self.to_play, "checkmate"
            else:
                self.reason = "stalemate"
        elif self.clock >= 100:
            self.over, self.reason = True, "fifty-move rule"
        elif self.history.count(key) >= 3:
            self.over, self.reason = True, "threefold repetition"
        elif self._insufficient():
            self.over, self.reason = True, "insufficient material"
        elif self.num_moves >= max_plies(self.size):
            self.over, self.reason = True, "move limit"

    def _insufficient(self) -> bool:
        """Kings alone, or king and one knight or bishop against a king."""
        minor = 0
        for v in self.board:
            a = abs(v)
            if a in (PAWN, ROOK, QUEEN):
                return False
            if a in (KNIGHT, BISHOP):
                minor += 1
        return minor <= 1

    # ------------------------------------------------------------------ network view
    def canonical_board(self) -> np.ndarray:
        b = np.asarray(self.board, dtype=np.int8).reshape(self.size, self.size)
        return b if self.to_play == WHITE else -b[::-1, :]

    def encode(self) -> np.ndarray:
        """Compact int8 planes ``(20, n, n)`` from the side to move: own pawn, knight, bishop, rook,
        queen, king, the same of the opponent, castling rights (own king side, own queen side, the
        opponent's), the en passant square, a repeated position, and the fifty-move clock (>= 50 and
        >= 80 plies)."""
        n = self.size
        b = self.canonical_board()
        planes = np.zeros((INPUT_PLANES, n, n), dtype=np.int8)
        for p in range(1, 7):
            planes[p - 1] = b == p
            planes[p + 5] = b == -p
        me = self.to_play
        rights = (WK, WQ, BK, BQ) if me == WHITE else (BK, BQ, WK, WQ)
        for i, right in enumerate(rights):
            if self.castling & right:
                planes[12 + i] = 1
        if self.ep >= 0:
            r, c = divmod(self.ep, n)
            planes[16, r if me == WHITE else n - 1 - r, c] = 1
        if self.history.count(self.history[-1]) > 1:
            planes[17] = 1
        if self.clock >= 50:
            planes[18] = 1
        if self.clock >= 80:
            planes[19] = 1
        return planes

    def policy_from_canonical(self, policy: np.ndarray) -> np.ndarray:
        return policy if self.to_play == WHITE else policy[_tables(self.size)[3]]

    policy_to_canonical = policy_from_canonical

    # ------------------------------------------------------------- utilities
    def material(self) -> int:
        """Material balance in pawns, White minus Black."""
        return sum(VALUES[abs(v)] * (1 if v > 0 else -1) for v in self.board if v)

    def random_playout_winner(self, rng: random.Random, plies: int = 60) -> int:
        """Random moves for at most ``plies`` plies; an unfinished game is scored by material (a lead of
        three pawns or more wins). Random chess games last hundreds of moves and are decided by
        blunders, so the truncated playout is the useful baseline."""
        s = self.copy()
        for _ in range(plies):
            if s.over:
                return s.winner
            s.play(rng.choice(s.legal_actions()))
        if s.over:
            return s.winner
        m = s.material()
        return 1 if m >= 3 else -1 if m <= -3 else 0

    @classmethod
    def from_board(cls, board, to_play: int = WHITE, size: int | None = None) -> "ChessState":
        """A set-up position (values -6..6). Castling is allowed where king and rook stand on their
        starting squares; there is no en passant square."""
        arr = [int(v) for v in np.asarray(board, dtype=np.int64).reshape(-1)]
        n = size or int(round(len(arr) ** 0.5))
        if n * n != len(arr):
            raise ValueError("the board must have size*size squares")
        check_size(n)
        if any(not -6 <= v <= 6 for v in arr):
            raise ValueError("pieces are -6..6")
        if arr.count(KING) != 1 or arr.count(-KING) != 1:
            raise ValueError("each side needs exactly one king")
        if any(abs(arr[c]) == PAWN or abs(arr[(n - 1) * n + c]) == PAWN for c in range(n)):
            raise ValueError("pawns cannot stand on the first or last row")
        if n == 6 and any(abs(v) == BISHOP for v in arr):
            raise ValueError("Los Alamos chess (6x6) has no bishops")
        state = cls(n)
        state.board = arr
        state.to_play = to_play
        state.kings = [arr.index(KING), arr.index(-KING)]
        state.castling = 0
        for right, colour, king, _, rook, _, _, _ in _castling(n):
            if arr[king] == colour * KING and arr[rook] == colour * ROOK:
                state.castling |= right
        state.history = [state._key()]
        if state.in_check(-to_play):
            raise ValueError("the side that is not to move is in check")
        state._legal = None
        state._finish(state.history[-1])
        return state

    def to_2d(self) -> list[list[int]]:
        n = self.size
        return [self.board[r * n:(r + 1) * n] for r in range(n)]

    def render(self, highlight: int | None = None) -> str:
        """ASCII board: capitals White (moves up), small letters Black."""
        n = self.size
        lines = ["   " + " ".join(FILES[:n])]
        for r in range(n):
            row = []
            for c in range(n):
                v = self.board[r * n + c]
                row.append(LETTERS[abs(v)] if v > 0 else LETTERS[-v].lower() if v < 0 else ".")
            lines.append(f"{n - r:>2} " + " ".join(row))
        lines.append("   " + " ".join(FILES[:n]) + "   (capitals: White, moves up; small: Black)")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (f"ChessState(size={self.size}, to_play={self.to_play}, winner={self.winner}, over={self.over}, "
                f"moves={self.num_moves}{', ' + self.reason if self.reason else ''})")


# ------------------------------------------------------------------ notation
def square_name(sq: int, size: int) -> str:
    r, c = divmod(int(sq), size)
    return f"{FILES[c]}{size - r}"


def parse_square(text: str, size: int) -> int:
    text = text.strip().lower()
    if len(text) < 2 or text[0] not in FILES[:size] or not text[1:].isdigit():
        raise ValueError(f"cannot parse square {text!r}")
    r = size - int(text[1:])
    if not 0 <= r < size:
        raise ValueError(f"row out of range in {text!r}")
    return r * size + FILES.index(text[0])


def action_source(action: int, size: int) -> int:
    return int(action) % (size * size)


def action_target(action: int, size: int) -> int:
    """Where the moving piece lands (-1 if the action leaves the board)."""
    n = size
    plane, sq = divmod(int(action), n * n)
    r, c = divmod(sq, n)
    if plane < KNIGHT_PLANE:
        d, k = divmod(plane, MAX_DISTANCE)
        dr, dc = DIRECTIONS[d]
        rr, cc = r + dr * (k + 1), c + dc * (k + 1)
    elif plane < UNDER_PLANE:
        dr, dc = KNIGHT_JUMPS[plane - KNIGHT_PLANE]
        rr, cc = r + dr, c + dc
    else:
        side = (plane - UNDER_PLANE) % 3
        rr, cc = (r - 1 if r == 1 else r + 1), c + side - 1  # a pawn on the second row moves up
    return rr * n + cc if 0 <= rr < n and 0 <= cc < n else -1


def action_to_str(action: int, size: int) -> str:
    """``"e2-e4"``; an under-promotion adds the piece: ``"e7-e8=N"`` (promotion to a queen has none)."""
    plane = int(action) // (size * size)
    text = f"{square_name(action_source(action, size), size)}-"
    target = action_target(action, size)
    text += square_name(target, size) if target >= 0 else "?"
    if plane >= UNDER_PLANE:
        text += "=" + LETTERS[UNDER_PIECES[(plane - UNDER_PLANE) // 3]]
    return text


def str_to_action(text: str, size: int) -> int:
    """``"e2e4"``, ``"e2-e4"``, ``"e7e8n"``, ``"e7-e8=N"``, ``"e7e8q"`` -> action. Raises ``ValueError``."""
    t = text.strip().lower().replace("-", "").replace("x", "").replace("=", "").replace(" ", "")
    promo = ""
    if t and t[-1] in "qrbn" and not t[-1].isdigit():
        t, promo = t[:-1], t[-1]
    split = next((i for i in range(2, len(t)) if t[i].isalpha()), None)
    if split is None:
        raise ValueError(f"cannot parse move {text!r} (write it like e2-e4)")
    a, b = parse_square(t[:split], size), parse_square(t[split:], size)
    n = size
    (ra, ca), (rb, cb) = divmod(a, n), divmod(b, n)
    dr, dc = rb - ra, cb - ca
    if promo in ("r", "b", "n"):
        if abs(dr) != 1 or abs(dc) > 1:
            raise ValueError(f"{text!r} is not a pawn promotion")
        return (UNDER_PLANE + 3 * "nbr".index(promo) + dc + 1) * n * n + a
    if (dr, dc) in KNIGHT_JUMPS:
        return (KNIGHT_PLANE + KNIGHT_JUMPS.index((dr, dc))) * n * n + a
    k = max(abs(dr), abs(dc))
    if k == 0 or (dr and dc and abs(dr) != abs(dc)):
        raise ValueError(f"{text!r} is not a chess move")
    d = DIRECTIONS.index((dr // k if dr else 0, dc // k if dc else 0))
    return (d * MAX_DISTANCE + k - 1) * n * n + a


def san(state: ChessState, action: int) -> str:
    """Standard algebraic notation of a legal move: ``e4``, ``Nbd7``, ``exd6``, ``O-O``, ``e8=Q+``, ``Qh7#``."""
    n = state.size
    frm, to, promo = state._decode(action)
    piece = abs(state.board[frm])
    if piece == KING and abs(to - frm) == 2:
        text = "O-O" if to > frm else "O-O-O"
    else:
        capture = state.board[to] != 0 or (piece == PAWN and to == state.ep)
        if piece == PAWN:
            text = (FILES[frm % n] + "x" if capture else "") + square_name(to, n)
            if promo:
                text += "=" + LETTERS[promo]
        else:
            rivals = [action_source(a, n) for a in state.legal_actions()
                      if action_source(a, n) != frm and abs(state.board[action_source(a, n)]) == piece
                      and state._decode(a)[1] == to]
            which = ""
            if rivals:
                if all(s % n != frm % n for s in rivals):
                    which = FILES[frm % n]
                elif all(s // n != frm // n for s in rivals):
                    which = str(n - frm // n)
                else:
                    which = square_name(frm, n)
            text = LETTERS[piece] + which + ("x" if capture else "") + square_name(to, n)
    after = state.copy().play(action)
    if after.reason == "checkmate":
        text += "#"
    elif after.in_check():
        text += "+"
    return text


# ------------------------------------------------------------------ the game for the registry
def _board_state(board: list[int], size: int, to_play: int | None) -> ChessState:
    return ChessState.from_board(board, WHITE if to_play is None else to_play, size)


def _prune(planes):
    """Moves from squares without an own piece are never legal."""
    own = planes[:, :6].sum(dim=1).flatten(1) > 0
    return (~own).repeat(1, PLANES)


def _expectation(n: int) -> str:
    if n <= 6:
        return ("Los Alamos chess (6x6) is learned within hours on a CPU: first the agent stops giving away "
                "pieces, then it learns to checkmate.")
    return ("8x8 chess is a long project: on a CPU expect a beginner's play after a day; a GPU and many days "
            "are needed for good play. Start with 6x6 to see the progress sooner.")


SPEC = GameSpec(
    name="chess", title="Chess", sizes=SIZES, default_size=8, planes=INPUT_PLANES, policy_planes=PLANES,
    symmetry="none", players=("White", "Black"), draws=True,
    rules="White moves first, upwards. Checkmate wins; stalemate, the fifty-move rule, threefold "
          "repetition and insufficient material are draws. 8x8: the FIDE rules with castling and en "
          "passant. 6x6: Los Alamos chess (no bishops, no castling, pawns move one square). To move, click a "
          "piece and then its target square; to castle, move the king two squares.",
    new_state=ChessState, to_str=action_to_str, from_str=str_to_action, board_state=_board_state,
    notation="'e2-e4' (castling: the king's move 'e1-g1'; under-promotion: 'e7-e8=N')", prune=_prune,
    move_from=action_source, move_to=action_target, describe=san,
    size_name=lambda n: "Los Alamos 6x6" if n == 6 else f"{n}x{n}",
    look=Look(pieces={**{p: f"white-{name}" for p, name in
                         ((PAWN, "pawn"), (KNIGHT, "knight"), (BISHOP, "bishop"), (ROOK, "rook"),
                          (QUEEN, "queen"), (KING, "king"))},
                      **{-p: f"black-{name}" for p, name in
                         ((PAWN, "pawn"), (KNIGHT, "knight"), (BISHOP, "bishop"), (ROOK, "rook"),
                          (QUEEN, "queen"), (KING, "king"))}},
              setup=tuple((colour * p, f"{name} {LETTERS[p]}") for colour, name in ((WHITE, "White"), (BLACK, "Black"))
                          for p in (KING, QUEEN, ROOK, BISHOP, KNIGHT, PAWN)),
              colours=("#ece6da", "#9aa3b5"), piece_scale=0.94, letters=LETTERS),
    planning=Planning(
        length_ratio=2.5, schedule_ratio=2.5, branching=lambda n: 30.0 if n == 8 else 18.0,
        profile=lambda n: area_profile(n * n) + (2 if n == 8 else 1), temperature=lambda n: 30 if n == 8 else 16,
        gpu_from=8, cpu_choice="Los Alamos 6x6",
        sizes={6: "Los Alamos chess: no bishops, no castling. Learned within hours on a CPU.",
               8: "Chess. A long project: a GPU and many days for good play."},
        expectation=_expectation, default_template="chess6",
        balance="White's first move is a small advantage; between strong players most games are drawn."),
)
