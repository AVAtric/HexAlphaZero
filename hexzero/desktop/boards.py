"""The game layer of the window: one :class:`GameView` per game with its board widget, move input
and texts. Pages use it and the game's :class:`~hexzero.games.base.Look`; none of them knows the
rules of a game.

Both boards take the same ``render(**state)`` arguments (see :class:`hexzero.desktop.widgets.HexBoard`):
``board`` (square values), ``last`` (last action), ``heat`` (one value per action), ``labels``,
``pv`` (actions), ``to_play``, ``clickable``, ``tooltips``, ``winner`` and, on square boards,
``selected`` (a square), ``targets`` (squares the selected piece can move to) and ``check`` (the
square of a king in check). Clicks report a square; :class:`MoveInput` turns squares into moves.
"""
from __future__ import annotations

import math
import tkinter as tk
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ..games import GameSpec, get_game
from . import theme
from .pieces import pieces
from .theme import px
from .widgets import HexBoard, diverging_colour, heat_colour

GOLD = "#f2c14e"
FILES = "abcdefghijklmnopqrstuvwxyz"


def square_name(cell: int, size: int, rows_from_top: bool = False) -> str:
    r, c = divmod(int(cell), size)
    return f"{FILES[c]}{r + 1 if rows_from_top else size - r}"


def is_dark(cell: int, size: int) -> bool:
    """Dark squares: a1 (bottom left) is dark, as on chess and draughts boards."""
    return sum(divmod(cell, size)) % 2 == 1


class SquareBoard(tk.Canvas):
    """A board of squares for games with moving pieces (Checkers, Chess); scales with its widget.
    Player +1 starts at the bottom. What it draws comes from the game's ``Look``."""

    def __init__(self, parent: tk.Misc, size: int = 8, on_click: Callable[[int], None] | None = None,
                 coords: bool = True, min_radius: int = 8, height: int | None = None, background: str = theme.BG,
                 game: GameSpec | None = None):
        super().__init__(parent, background=background, highlightthickness=0, borderwidth=0,
                         height=height or px(420), width=px(480))
        self.game = game or get_game("checkers")
        self.look = self.game.look
        self._extent = pieces().set_extent(self.look.pieces.values())  # visible share of the pictures
        self.size = size
        self.on_click = on_click
        self.coords = coords
        self.min_square = 2 * min_radius
        self.state: dict = {}
        self._hover: int | None = None
        self._geom = (40.0, 0.0, 0.0)  # square size, left, top
        self.bind("<Configure>", lambda e: self._draw())
        self.bind("<Button-1>", self._click)
        self.bind("<Motion>", self._motion)
        self.bind("<Leave>", lambda e: self._set_hover(None))

    # ------------------------------------------------------------ geometry
    def _layout(self) -> None:
        n, w, h = self.size, max(self.winfo_width(), 50), max(self.winfo_height(), 50)
        margin = px(22) if self.coords else px(4)
        s = max(self.min_square, min((w - 2 * margin) / n, (h - 2 * margin) / n))
        self._geom = (s, (w - n * s) / 2, (h - n * s) / 2)

    def center(self, idx: int) -> tuple[float, float]:
        s, ox, oy = self._geom
        r, c = divmod(idx, self.size)
        return ox + (c + 0.5) * s, oy + (r + 0.5) * s

    def cell_at(self, x: float, y: float) -> int | None:
        s, ox, oy = self._geom
        c, r = math.floor((x - ox) / s), math.floor((y - oy) / s)
        if 0 <= r < self.size and 0 <= c < self.size:
            return r * self.size + c
        return None

    def playable(self, idx: int) -> bool:
        return self.look.playable == "all" or is_dark(idx, self.size)

    # ------------------------------------------------------------ public (as HexBoard)
    def set_size(self, size: int) -> None:
        if size != self.size:
            self.size = size
            self.state = {}
            self._draw()

    def set_coords(self, show: bool) -> None:
        self.coords = show
        self._draw()

    def render(self, **state) -> None:
        self.state = state
        self._draw()

    # ------------------------------------------------------------ drawing
    def _square_heat(self, values: Sequence[float | None] | None) -> list[float | None] | None:
        """Per-move values summed onto the square the piece moves from, scaled to [0, 1]; values per
        square (one per square of the board) are taken as they are."""
        n2 = self.size * self.size
        if not values or len(values) % n2:
            return None
        if len(values) == n2:
            return list(values)
        out = [0.0] * n2
        for a, v in enumerate(values):
            if v:
                out[a % n2] += v
        mx = max(out)
        return [v / mx for v in out] if mx > 0 else None

    def _arrow(self, a: int, colour: str, width: float, text: str = "", dash=None) -> None:
        n = self.size
        source, target = self.game.endpoints(a, n)
        if target < 0 or source == target:
            return
        (x0, y0), (x1, y1) = self.center(source), self.center(target)
        self.create_line(x0, y0, x1, y1, fill=colour, width=width, arrow="last", dash=dash,
                         arrowshape=(width * 3, width * 3.6, width * 1.3))
        if text:
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2
            r = self._geom[0] * 0.17
            self.create_oval(mx - r, my - r, mx + r, my + r, fill=theme.BG, outline=colour)
            self.create_text(mx, my, text=text, fill=colour, font=("HexSmall",))

    def _piece(self, v: int, cx: float, cy: float, s: float) -> None:
        look = self.look
        seen = s * look.piece_fill  # what is seen of the piece
        name = look.pieces.get(v)
        image = pieces().get(self, name, round(seen / self._extent)) if name else None
        if image is not None:
            self.create_image(round(cx), round(cy), image=image)
        else:  # a flat piece if the picture is missing
            r = seen / 2
            self.create_oval(cx - r, cy - r, cx + r, cy + r, fill=look.colours[0 if v > 0 else 1], outline=theme.BG)
            if look.letters:
                self.create_text(cx, cy, text=look.letters.get(abs(v), ""), fill=theme.BG, font=("HexBold",))
        if v in look.crowned:  # a gold ring with a dot (checkers kings)
            k = seen * 0.3
            self.create_oval(cx - k, cy - k, cx + k, cy + k, outline=GOLD, width=max(2, round(s * 0.07)))
            d = seen * 0.09
            self.create_oval(cx - d, cy - d, cx + d, cy + d, fill=GOLD, outline="")

    def _draw(self) -> None:
        self.delete("all")
        self._layout()
        n, st, look = self.size, self.state, self.look
        s, ox, oy = self._geom
        board = st.get("board") or [0] * (n * n)
        if len(board) != n * n:
            board = [0] * (n * n)
        heat = self._square_heat(st.get("heat"))
        mode = st.get("heat_mode", "heat")
        selected, targets = st.get("selected"), set(st.get("targets") or ())
        last = st.get("last")
        last_squares = set(self.game.endpoints(last, n)) if last is not None and last >= 0 else set()
        clickable, check = st.get("clickable"), st.get("check")
        line = max(2, round(s * 0.06))
        for idx in range(n * n):
            r, c = divmod(idx, n)
            x0, y0 = ox + c * s, oy + r * s
            playable = self.playable(idx)
            fill = look.dark if is_dark(idx, n) else look.light
            if playable and heat is not None and heat[idx] is not None and abs(heat[idx]) > 0.02:
                fill = diverging_colour(heat[idx]) if mode == "diverging" else heat_colour(heat[idx])
            if idx == check:
                fill = theme.BAD
            elif playable and idx == self._hover and clickable:
                fill = look.hover
            self.create_rectangle(x0, y0, x0 + s, y0 + s, fill=fill, outline=look.grid,
                                  width=max(1, round(s * 0.03)) if look.grid else 1)
            if idx in last_squares:
                self.create_rectangle(x0 + line / 2, y0 + line / 2, x0 + s - line / 2, y0 + s - line / 2,
                                      outline=theme.ACCENT, width=line)
            if idx == selected:
                self.create_rectangle(x0 + line, y0 + line, x0 + s - line, y0 + s - line, outline=GOLD,
                                      width=max(2, round(s * 0.08)))
        self.create_rectangle(ox, oy, ox + n * s, oy + n * s, outline=theme.BORDER)
        for idx, v in enumerate(board):
            if v:
                self._piece(v, *self.center(idx), s)
        for idx in st.get("win_line") or ():  # the stones that won (five in a row): a white ring
            cx, cy = self.center(idx)
            d = s * look.piece_fill * 0.56
            self.create_oval(cx - d, cy - d, cx + d, cy + d, outline="#ffffff", width=max(2, round(s * 0.07)))
        for t in targets:
            cx, cy = self.center(t)
            if board[t]:  # a capture: a ring around the piece
                d = s * 0.46
                self.create_oval(cx - d, cy - d, cx + d, cy + d, outline=GOLD, width=max(2, round(s * 0.06)))
            else:
                d = s * 0.13
                self.create_oval(cx - d, cy - d, cx + d, cy + d, fill=GOLD, outline="")
        for i, a in enumerate(st.get("pv") or []):  # expected continuation: numbered arrows
            self._arrow(a, theme.ACCENT if i else GOLD, max(2, s * 0.06), str(i + 1), dash=(4, 3) if i else None)
        if self.coords:
            for c in range(n):
                x = ox + (c + 0.5) * s
                for y in (oy - px(10), oy + n * s + px(10)):
                    self.create_text(x, y, text=FILES[c], fill=theme.MUTED, font=("HexSmall",))
            for r in range(n):
                y = oy + (r + 0.5) * s
                for x in (ox - px(10), ox + n * s + px(10)):
                    self.create_text(x, y, text=str(r + 1 if look.rows_from_top else n - r), fill=theme.MUTED,
                                     font=("HexSmall",))
        if self._hover is not None:
            self.create_text(px(6), px(6), text=square_name(self._hover, n, look.rows_from_top), anchor="nw",
                             fill=theme.MUTED,
                             font=("HexSmall",))

    # ------------------------------------------------------------ events
    def _click(self, event) -> None:
        idx = self.cell_at(event.x, event.y)
        if idx is not None and self.on_click:
            self.on_click(idx)

    def _motion(self, event) -> None:
        self._set_hover(self.cell_at(event.x, event.y))

    def _set_hover(self, idx: int | None) -> None:
        if idx != self._hover:
            self._hover = idx
            self.configure(cursor="hand2" if idx is not None and self.state.get("clickable") else "")
            self._draw()


class MoveInput:
    """Turns clicks on squares into moves. Placing games: the clicked cell. Moving games: click a
    piece, then the square it moves to; when only one piece can move (a capture that must go on, a
    compulsory capture) it is selected already."""

    def __init__(self, game: GameSpec):
        self.game = game
        self.selected: int | None = None

    def reset(self) -> None:
        self.selected = None

    def _sources(self, state) -> set[int]:
        n = state.size
        return {self.game.move_from(a, n) for a in state.legal_actions()}

    def click(self, state, cell: int) -> list[int]:
        """The moves the click completes: none (a piece was selected or the click missed), one, or
        several that differ only in the promotion piece (the page asks which)."""
        legal = state.legal_actions()
        if self.game.look.input == "place":
            return [cell] if cell in legal else []
        n = state.size
        sources = self._sources(state)
        if len(sources) == 1:
            self.selected = next(iter(sources))
        if self.selected is not None:
            hits = [a for a in legal
                    if self.game.move_from(a, n) == self.selected and self.game.move_to(a, n) == cell]
            if hits:
                self.selected = None
                return hits
        if cell in sources:
            self.selected = cell
        elif len(sources) != 1:
            self.selected = None
        return []

    def decorations(self, state, active: bool) -> dict:
        """``selected`` and ``targets`` for the board while the user is to move."""
        if not active or state.is_terminal():
            return {}
        if self.game.look.input == "place":
            return {"targets": list(state.legal_actions())} if self.game.look.show_legal else {}
        n = state.size
        legal = state.legal_actions()
        sources = self._sources(state)
        if self.selected is None and len(sources) == 1:  # only one piece can move (e.g. a compulsory capture)
            self.selected = next(iter(sources))
        if self.selected not in sources:
            return {}
        return {"selected": self.selected,
                "targets": sorted({self.game.move_to(a, n) for a in legal
                                   if self.game.move_from(a, n) == self.selected})}


@dataclass(frozen=True)
class GameView:
    """What a page needs to show one game."""
    spec: GameSpec

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def title(self) -> str:
        return self.spec.title

    @property
    def look(self):
        return self.spec.look

    @property
    def numbered(self) -> bool:
        """Cells carry numbers (move numbers, search shares): games where stones are placed."""
        return self.spec.look.numbered

    def player(self, p: int) -> str:
        return self.spec.player(p)

    def colour(self, p: int) -> str:
        return self.spec.look.colours[0 if p == 1 else 1]

    def move_name(self, action: int, size: int) -> str:
        return self.spec.move_name(action, size)

    def move_text(self, state, action: int) -> str:
        """The move as players write it in the position ``state`` (before the move)."""
        return self.spec.move_text(state, action)

    def line_text(self, state, moves: Sequence[int], limit: int | None = None) -> str:
        """A line of moves from ``state``, each written in its own position."""
        return self.spec.line_text(state, moves, limit)

    def move_list(self, states: Sequence, moves: Sequence[int]) -> list[tuple[str, int]]:
        """The game as (text, mover) pieces: placing games number every stone (``1.c3 2.d4``), games
        with moving pieces number each round as players write them (``1.e4 e5 2.Nf3``). In games with
        passes, a player who could not move gets a ``pass``."""
        out, number, previous = [], 0, None
        for i, m in enumerate(moves):
            mover = states[i].to_play
            text = self.move_text(states[i], m)
            if self.numbered:
                out.append((f"{i + 1}.{text} ", mover))
                continue
            if self.spec.passes and previous == mover:  # the other player had no move
                if mover == -1:
                    number += 1
                out.append((f"{number}.pass " if mover == -1 else "pass ", -mover))
                previous = -mover
            if mover == 1 and previous != 1:
                number += 1
                text = f"{number}.{text}"
            elif i == 0:  # a set-up position with the second player to move
                number = 1
                text = f"1...{text}"
            previous = mover
            out.append((text + " ", mover))
        return out

    def board_text(self, size: int) -> str:
        return self.spec.board_text(size)

    def board(self, parent: tk.Misc, size: int | None = None, **kw) -> HexBoard | SquareBoard:
        size = size or self.spec.default_size
        if self.spec.look.style == "hex":
            return HexBoard(parent, size, **kw)
        return SquareBoard(parent, size, game=self.spec, **kw)

    def playable(self, cell: int, size: int) -> bool:
        return self.spec.look.playable == "all" or is_dark(cell, size)

    def clamp_size(self, value, default: int | None = None) -> int:
        """The nearest playable board size."""
        try:
            v = round(float(value))
        except (TypeError, ValueError):
            return default or self.spec.default_size
        return min(self.spec.sizes, key=lambda s: (abs(s - v), s))

    def start_board(self, size: int) -> list[int]:
        return list(self.spec.new(size).board)

    def replay(self, moves: Sequence[int], size: int) -> list:
        """The states after 0, 1, ..., len(moves) moves (a broken move list stops early)."""
        state = self.spec.new(size)
        out = [state.copy()]
        for m in moves:
            try:
                state.play(int(m))
            except ValueError:
                break
            out.append(state.copy())
        return out

    def winning_line(self, state) -> tuple[int, ...]:
        """The stones that decided the game (a line of five), for the board."""
        line = getattr(state, "winning_line", None)
        return tuple(line()) if line is not None and state.is_terminal() else ()

    def check_square(self, state) -> int | None:
        """The square of a king in check (chess), for the board."""
        in_check = getattr(state, "in_check", None)
        if in_check is None or (state.is_terminal() and not state.winner):
            return None
        return state.king(state.to_play) if in_check() else None

    def result_text(self, winner: int, moves: int, state=None) -> str:
        reason = getattr(state, "reason", "") if state is not None else ""
        why = f" ({reason})" if reason else ""
        if winner == 0:
            return f"Draw after {moves} moves{why}"
        return f"{self.player(winner)} wins after {moves} moves{why}"

    def labels_of_moves(self, moves: Sequence[int], size: int) -> list[str] | None:
        """Placed stones numbered by their move; moving pieces have no such labels."""
        if not self.numbered:
            return None
        labels = [""] * (size * size)
        for i, m in enumerate(moves):
            labels[m] = str(i + 1)
        return labels

    def chart_title(self) -> str:
        return f"Win probability of {self.player(1)}"


def game_view(name: str | None) -> GameView:
    return GameView(get_game(name))
