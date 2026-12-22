"""The game layer of the window: one :class:`GameView` per game with its board widget, move input
and texts. Pages use it instead of knowing the rules of Hex or Checkers.

Both boards take the same ``render(**state)`` arguments (see :class:`hexzero.desktop.widgets.HexBoard`):
``board`` (square values), ``last`` (last action), ``heat`` (one value per action), ``labels``,
``pv`` (actions), ``to_play``, ``clickable``, ``tooltips``, ``winner`` and, for checkers,
``selected`` (a square) and ``targets`` (squares the selected piece can move to). Clicks report a
square; :class:`MoveInput` turns squares into moves.
"""
from __future__ import annotations

import math
import tkinter as tk
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ..checkers import KING, action_source, action_target, square_name
from ..games import GameSpec, get_game
from . import theme
from .stones import stones
from .theme import px
from .widgets import HexBoard, heat_colour, diverging_colour

GOLD = "#f2c14e"
LIGHT_SQUARE = "#454d62"  # the unused squares: clearly lighter than the playing (dark) squares


class CheckersBoard(tk.Canvas):
    """A checkers board that scales with its widget. Red moves up, blue down; kings carry a gold ring."""

    def __init__(self, parent: tk.Misc, size: int = 8, on_click: Callable[[int], None] | None = None,
                 coords: bool = True, min_radius: int = 8, height: int | None = None, background: str = theme.BG):
        super().__init__(parent, background=background, highlightthickness=0, borderwidth=0,
                         height=height or px(420), width=px(480))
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

    # geometry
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

    # public (as HexBoard)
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

    # drawing
    def _square_heat(self, values: Sequence[float | None] | None) -> list[float] | None:
        """Per-move values summed onto the square the piece moves from, scaled to [0, 1]."""
        n2 = self.size * self.size
        if not values or len(values) % n2:
            return None
        out = [0.0] * n2
        for a, v in enumerate(values):
            if v:
                out[a % n2] += v
        mx = max(out)
        return [v / mx for v in out] if mx > 0 else None

    def _arrow(self, a: int, colour: str, width: float, text: str = "", dash=None) -> None:
        n = self.size
        target = action_target(a, n)
        if target < 0:
            return
        (x0, y0), (x1, y1) = self.center(action_source(a, n)), self.center(target)
        self.create_line(x0, y0, x1, y1, fill=colour, width=width, arrow="last", dash=dash,
                         arrowshape=(width * 3, width * 3.6, width * 1.3))
        if text:
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2
            r = self._geom[0] * 0.17
            self.create_oval(mx - r, my - r, mx + r, my + r, fill=theme.BG, outline=colour)
            self.create_text(mx, my, text=text, fill=colour, font=("HexSmall",))

    def _draw(self) -> None:
        self.delete("all")
        self._layout()
        n, st = self.size, self.state
        s, ox, oy = self._geom
        board = st.get("board") or [0] * (n * n)
        if len(board) != n * n:
            board = [0] * (n * n)
        heat = self._square_heat(st.get("heat"))
        mode = st.get("heat_mode", "heat")
        selected, targets = st.get("selected"), set(st.get("targets") or ())
        last = st.get("last")
        last_squares = {action_source(last, n), action_target(last, n)} if last is not None and last >= 0 else set()
        clickable = st.get("clickable")
        for idx in range(n * n):
            r, c = divmod(idx, n)
            x0, y0 = ox + c * s, oy + r * s
            dark = (r + c) % 2 == 1
            fill = theme.CELL if dark else LIGHT_SQUARE
            if dark and heat is not None and heat[idx] > 0.02:
                fill = diverging_colour(heat[idx]) if mode == "diverging" else heat_colour(heat[idx])
            if dark and idx == self._hover and clickable:
                fill = theme.CELL_HOVER
            self.create_rectangle(x0, y0, x0 + s, y0 + s, fill=fill, outline="")
            if idx in last_squares:
                self.create_rectangle(x0 + 2, y0 + 2, x0 + s - 2, y0 + s - 2, outline=theme.ACCENT,
                                      width=max(1, round(s * 0.04)))
            if idx == selected:
                self.create_rectangle(x0 + 2, y0 + 2, x0 + s - 2, y0 + s - 2, outline=GOLD,
                                      width=max(2, round(s * 0.07)))
        self.create_rectangle(ox, oy, ox + n * s, oy + n * s, outline=theme.BORDER)
        for idx in range(n * n):
            v = board[idx]
            if not v:
                continue
            cx, cy = self.center(idx)
            player = 1 if v > 0 else -1
            radius = s * 0.4
            image = stones().get(self, player, round(2 * radius))
            if image is not None:
                self.create_image(round(cx), round(cy), image=image)
            else:
                self.create_oval(cx - radius, cy - radius, cx + radius, cy + radius,
                                 fill=theme.X_COLOUR if player == 1 else theme.O_COLOUR, outline="")
            if abs(v) == KING:  # crown: a gold ring with a dot
                k = radius * 0.5
                self.create_oval(cx - k, cy - k, cx + k, cy + k, outline=GOLD, width=max(2, round(s * 0.07)))
                d = radius * 0.14
                self.create_oval(cx - d, cy - d, cx + d, cy + d, fill=GOLD, outline="")
        for t in targets:
            cx, cy = self.center(t)
            d = s * 0.13
            self.create_oval(cx - d, cy - d, cx + d, cy + d, fill=GOLD, outline="")
        for i, a in enumerate(st.get("pv") or []):  # expected continuation: numbered arrows
            self._arrow(a, theme.ACCENT if i else GOLD, max(2, s * 0.06), str(i + 1), dash=(4, 3) if i else None)
        if self.coords:
            for c in range(n):
                x = ox + (c + 0.5) * s
                for y in (oy - px(10), oy + n * s + px(10)):
                    self.create_text(x, y, text="abcdefghijklmnopqrstuvwxyz"[c], fill=theme.MUTED, font=("HexSmall",))
            for r in range(n):
                y = oy + (r + 0.5) * s
                for x in (ox - px(10), ox + n * s + px(10)):
                    self.create_text(x, y, text=str(n - r), fill=theme.MUTED, font=("HexSmall",))
        if self._hover is not None:
            self.create_text(px(6), px(6), text=square_name(self._hover, n), anchor="nw", fill=theme.MUTED,
                             font=("HexSmall",))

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
    """Turns clicks on squares into moves. Hex: the clicked cell. Checkers: click a piece, then the
    square it moves to (a piece that has to capture again stays selected)."""

    def __init__(self, game: GameSpec):
        self.game = game
        self.selected: int | None = None

    def reset(self) -> None:
        self.selected = None

    def click(self, state, cell: int) -> int | None:
        legal = state.legal_actions()
        if self.game.name == "hex":
            return cell if cell in legal else None
        n = state.size
        if state.chain >= 0:
            self.selected = state.chain
        if self.selected is not None:
            for a in legal:
                if action_source(a, n) == self.selected and action_target(a, n) == cell:
                    self.selected = None
                    return a
        sources = {action_source(a, n) for a in legal}
        self.selected = cell if cell in sources else (state.chain if state.chain >= 0 else None)
        return None

    def decorations(self, state, active: bool) -> dict:
        """``selected`` and ``targets`` for the board while the user is to move."""
        if self.game.name == "hex" or not active or state.is_terminal():
            return {}
        n = state.size
        legal = state.legal_actions()
        sel = state.chain if state.chain >= 0 else self.selected
        sources = {action_source(a, n) for a in legal}
        if sel is None and len(sources) == 1:  # only one piece can move (e.g. a compulsory capture)
            sel = next(iter(sources))
            self.selected = sel
        if sel not in sources:
            return {}
        return {"selected": sel, "targets": [action_target(a, n) for a in legal if action_source(a, n) == sel]}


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

    def player(self, p: int) -> str:
        return self.spec.player(p)

    def colour(self, p: int) -> str:
        return theme.X_COLOUR if p == 1 else theme.O_COLOUR

    def move_name(self, action: int, size: int) -> str:
        return self.spec.move_name(action, size)

    def board(self, parent: tk.Misc, size: int | None = None, **kw) -> HexBoard | CheckersBoard:
        cls = HexBoard if self.name == "hex" else CheckersBoard
        return cls(parent, size or self.spec.default_size, **kw)

    def clamp_size(self, value, default: int | None = None) -> int:
        """The nearest playable board size."""
        try:
            v = round(float(value))
        except (TypeError, ValueError):
            return default or self.spec.default_size
        return min(self.spec.sizes, key=lambda s: (abs(s - v), s))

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

    def result_text(self, winner: int, moves: int) -> str:
        if winner == 0:
            return f"Draw after {moves} moves"
        return f"{self.player(winner)} wins after {moves} moves"

    def labels_of_moves(self, moves: Sequence[int], size: int) -> list[str] | None:
        """Hex: each stone numbered by its move; Checkers has no such labels."""
        if self.name != "hex":
            return None
        labels = [""] * (size * size)
        for i, m in enumerate(moves):
            labels[m] = str(i + 1)
        return labels

    def chart_title(self) -> str:
        return f"Win probability of {self.player(1)}"


def game_view(name: str | None) -> GameView:
    return GameView(get_game(name))
