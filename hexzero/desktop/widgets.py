"""Reusable widgets of the desktop application: background tasks, layout helpers, the hex board and
charts (drawn on Tk canvases, no web engine or plotting library)."""
from __future__ import annotations

import logging
import math
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk
from typing import Any, Callable, Sequence

from . import theme
from ..games import get_game
from .pieces import pieces
from .theme import px

log = logging.getLogger("hexalphazero.gui")
COLS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
HEX_LOOK = get_game("hex").look
NEIGHBOURS = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, 1), (1, -1))  # as in hexzero/game.py


# ---------------------------------------------------------------- formatting
def move_name(idx: int, size: int) -> str:
    return f"{COLS[idx % size]}{idx // size + 1}"


def pct(v: float | None, digits: int = 0) -> str:
    return "-" if v is None else f"{100 * v:.{digits}f}%"


def fmt(v: Any) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "-"
    if isinstance(v, float):
        return f"{v:.3g}" if abs(v) < 1000 else f"{v:,.0f}"
    if isinstance(v, int) and not isinstance(v, bool):
        return f"{v:,}"
    return str(v)


def duration(seconds: float | None) -> str:
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return "-"
    if seconds < 60:
        return f"{seconds:.0f} s"
    if seconds < 3600:
        return f"{seconds / 60:.0f} min"
    if seconds < 86400:
        h, m = divmod(round(seconds / 60), 60)
        return f"{h} h {m:02d} min"
    return f"{seconds / 86400:.1f} days"


def hours(h: float | None) -> str:
    return "-" if h is None else duration(h * 3600)


def time_ago(stamp: float | None) -> str:
    if not stamp:
        return "-"
    d = time.time() - stamp
    if d < 60:
        return "just now"
    if d < 3600:
        return f"{d / 60:.0f} min ago"
    if d < 86400:
        return f"{d / 3600:.0f} h ago"
    return f"{d / 86400:.0f} days ago"


def board_from_moves(moves: Sequence[int], size: int) -> list[int]:
    board = [0] * (size * size)
    for i, m in enumerate(moves):
        board[m] = 1 if i % 2 == 0 else -1
    return board


def winning_chain(board: Sequence[int], size: int, winner: int) -> set[int]:
    """Cells of the group that connects both edges of ``winner`` (X: left-right, O: top-bottom)."""
    if not winner:
        return set()
    coord = (lambda i: i % size) if winner == 1 else (lambda i: i // size)
    seen: set[int] = set()
    for start in range(len(board)):
        if board[start] != winner or start in seen or coord(start) != 0:
            continue
        group, stack, end = {start}, [start], False
        seen.add(start)
        while stack:
            cell = stack.pop()
            end |= coord(cell) == size - 1
            r, c = divmod(cell, size)
            for dr, dc in NEIGHBOURS:
                rr, cc = r + dr, c + dc
                nb = rr * size + cc
                if 0 <= rr < size and 0 <= cc < size and board[nb] == winner and nb not in seen:
                    seen.add(nb)
                    group.add(nb)
                    stack.append(nb)
        if end:
            return group
    return set()


def winner_of(board: Sequence[int], size: int) -> int:
    for p in (1, -1):
        if winning_chain(board, size, p):
            return p
    return 0


# ---------------------------------------------------------------- background work
class Tasks:
    """Runs blocking work on daemon threads and delivers the result to the Tk main thread. Daemon threads
    never keep the application alive after its window is closed. With a ``key`` only the newest request
    of that key reports back.

    Two lanes: page data (file scans, small computations) and ``heavy`` work (loading networks, searches).
    A page that is opened never waits behind searches, matches or network loads."""

    POLL_MS = 20

    def __init__(self, root: tk.Misc, on_error: Callable[[BaseException], None], workers: int = 3,
                 heavy_workers: int = 2):
        self.root = root
        self.on_error = on_error
        self._jobs: queue.Queue = queue.Queue()
        self._heavy: queue.Queue = queue.Queue()
        self._done: queue.Queue = queue.Queue()
        self._latest: dict[str, int] = {}
        self._counter = 0
        self._closed = False
        for lane, count in ((self._jobs, workers), (self._heavy, heavy_workers)):
            for i in range(count):
                name = f"gui-{'heavy' if lane is self._heavy else 'worker'}-{i}"
                threading.Thread(target=self._work, args=(lane,), daemon=True, name=name).start()
        self._poll()

    def run(self, fn: Callable[[], Any], done: Callable[[Any], None] | None = None,
            error: Callable[[BaseException], None] | None = None, key: str | None = None,
            heavy: bool = False) -> None:
        self._counter += 1
        if key:
            self._latest[key] = self._counter
        (self._heavy if heavy else self._jobs).put((self._counter, key, fn, done, error))

    def _work(self, lane: queue.Queue) -> None:
        while True:
            token, key, fn, done, error = lane.get()
            if key and self._latest.get(key) != token:
                continue  # superseded before it started
            try:
                result, exc = fn(), None
            except BaseException as e:  # noqa: BLE001 - reported on the main thread
                result, exc = None, e
            self._done.put((token, key, result, exc, done, error))

    def _poll(self) -> None:
        if self._closed:
            return
        deadline = time.perf_counter() + 0.05  # deliver, but never block the window for long
        try:
            while time.perf_counter() < deadline:
                token, key, result, exc, done, error = self._done.get_nowait()
                if key and self._latest.get(key) != token:
                    continue
                try:
                    if exc is not None:
                        (error or self.on_error)(exc)
                    elif done is not None:
                        done(result)
                except Exception as e:  # noqa: BLE001
                    self.on_error(e)
        except queue.Empty:
            pass
        self.root.after(self.POLL_MS, self._poll)

    def close(self) -> None:
        self._closed = True


# ---------------------------------------------------------------- layout helpers
class ScrollFrame(ttk.Frame):
    """A vertically scrolling area; put widgets into ``.body``."""

    def __init__(self, parent: tk.Misc, style: str = "Page.TFrame", **kw):
        super().__init__(parent, style=style, **kw)
        bg = ttk.Style().lookup(style, "background") or theme.BG
        self.canvas = tk.Canvas(self, background=bg, highlightthickness=0, borderwidth=0)
        self.bar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.body = ttk.Frame(self.canvas, style=style)
        self._win = self.canvas.create_window(0, 0, anchor="nw", window=self.body)
        self.canvas.configure(yscrollcommand=self.bar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self._width = 0
        self._bar_shown = False
        self.body.bind("<Configure>", lambda e: self._update())
        self.canvas.bind("<Configure>", self._resized)
        for widget in (self.canvas, self.body):
            widget.bind("<Enter>", self._bind_wheel, add="+")
            widget.bind("<Leave>", self._unbind_wheel, add="+")

    def _resized(self, event) -> None:
        # The width of the scrollbar is always reserved (it floats in that margin when needed), so showing
        # or hiding it never changes the layout of the content: no re-wrapping, no flicker.
        width = max(1, event.width - self.bar.winfo_reqwidth())
        if width != self._width:
            self._width = width
            self.canvas.itemconfigure(self._win, width=width)
        self._update()

    def _update(self) -> None:
        """Scroll region follows the content; the scrollbar only shows when there is something to scroll."""
        self.canvas.configure(scrollregion=(0, 0, self._width, self.body.winfo_reqheight()))
        needed = self.body.winfo_reqheight() > self.canvas.winfo_height() + 1
        if needed and not self._bar_shown:
            self.bar.place(relx=1.0, rely=0, relheight=1.0, anchor="ne")
            self._bar_shown = True
        elif not needed and self._bar_shown:
            self.bar.place_forget()
            self._bar_shown = False
            self.canvas.yview_moveto(0)

    def _bind_wheel(self, _e=None) -> None:
        if sys.platform.startswith("linux"):
            self.bind_all("<Button-4>", lambda e: self._scroll(-1), add=False)
            self.bind_all("<Button-5>", lambda e: self._scroll(1), add=False)
        else:
            self.bind_all("<MouseWheel>", self._wheel, add=False)

    def _unbind_wheel(self, _e=None) -> None:
        for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.unbind_all(seq)

    def _wheel(self, event) -> None:
        if isinstance(event.widget, (tk.Text, ttk.Treeview)) and not str(event.widget).startswith(str(self)):
            return
        if isinstance(event.widget, tk.Text) or isinstance(event.widget, ttk.Treeview):
            return  # those scroll themselves
        step = -event.delta if sys.platform == "darwin" else -event.delta // 120
        self._scroll(step)

    def _scroll(self, units: int) -> None:
        if self.canvas.yview() != (0.0, 1.0):
            self.canvas.yview_scroll(units, "units")

    def to_top(self) -> None:
        self.canvas.yview_moveto(0)


def card(parent: tk.Misc, title: str | None = None, subtitle: str | None = None) -> ttk.Frame:
    """A panel with an optional heading; returns the frame to fill (heading already packed)."""
    outer = ttk.Frame(parent, style="Card.TFrame", padding=px(14))
    if title:
        head = ttk.Frame(outer)
        head.pack(fill="x", pady=(0, px(8)))
        ttk.Label(head, text=title.upper(), style="Small.TLabel", font="HexLabel").pack(side="left")
        if subtitle:
            ttk.Label(head, text="  " + subtitle, style="Small.TLabel").pack(side="left")
        outer.head = head
    return outer


def page_header(parent: tk.Misc, title: str, text: str) -> ttk.Frame:
    head = ttk.Frame(parent, style="Page.TFrame")
    ttk.Label(head, text=title, style="Page.Title.TLabel").pack(anchor="w")
    ttk.Label(head, text=text, style="Page.Muted.TLabel", wraplength=px(900), justify="left").pack(anchor="w", pady=(px(2), 0))
    return head


class WrapLabel(ttk.Label):
    """A label whose text wraps to the width it is given."""

    def __init__(self, parent: tk.Misc, **kw):
        super().__init__(parent, justify="left", **kw)
        self._wrap = 0
        self.bind("<Configure>", self._resized)

    def _resized(self, event) -> None:
        wrap = max(px(80), event.width - px(4))
        if abs(wrap - self._wrap) > px(6):  # ignore jitter: re-wrapping changes the height, and so the layout
            self._wrap = wrap
            self.configure(wraplength=wrap)


class Stats(ttk.Frame):
    """A grid of key/value tiles."""

    def __init__(self, parent: tk.Misc, columns: int = 4):
        super().__init__(parent)
        self.columns = columns
        self._tiles: list[tuple[ttk.Frame, ttk.Label, ttk.Label]] = []
        for c in range(columns):
            self.columnconfigure(c, weight=1, uniform="stat")

    def set(self, items: Sequence[tuple[str, str]]) -> None:
        while len(self._tiles) < len(items):
            tile = ttk.Frame(self, style="Inset.TFrame", padding=(px(10), px(6)))
            k = ttk.Label(tile, style="StatKey.TLabel")
            v = ttk.Label(tile, style="StatValue.TLabel")
            k.pack(anchor="w")
            v.pack(anchor="w")
            n = len(self._tiles)
            tile.grid(row=n // self.columns, column=n % self.columns, sticky="nsew", padx=px(3), pady=px(3))
            self._tiles.append((tile, k, v))
        for i, (tile, k, v) in enumerate(self._tiles):
            if i < len(items):
                k.configure(text=items[i][0])
                v.configure(text=items[i][1])
                tile.grid()
            else:
                tile.grid_remove()


def make_tree(parent: tk.Misc, columns: Sequence[tuple], height: int = 8,
              selectmode: str = "browse") -> ttk.Treeview:
    """A table with a scrollbar. ``columns``: (id, heading, width[, anchor]); the first is the tree column."""
    frame = ttk.Frame(parent)
    columns = [(*c, "w") if len(c) == 3 else tuple(c) for c in columns]
    ids = [c[0] for c in columns[1:]]
    tree = ttk.Treeview(frame, columns=ids, height=height, selectmode=selectmode)
    cid, head, width, anchor = columns[0]
    tree.heading("#0", text=head, anchor="w")
    tree.column("#0", width=px(width), minwidth=px(60), anchor="w", stretch=True)
    for cid, head, width, anchor in columns[1:]:
        tree.heading(cid, text=head, anchor=anchor)
        tree.column(cid, width=px(width), minwidth=px(40), anchor=anchor, stretch=False)
    bar = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
    tree.configure(yscrollcommand=bar.set)
    tree.pack(side="left", fill="both", expand=True)
    bar.pack(side="right", fill="y")
    tree.frame = frame
    for state, colour in theme.STATE_COLOURS.items():
        tree.tag_configure(state, foreground=colour)
    tree.tag_configure("muted", foreground=theme.MUTED)
    return tree


def fill_tree(tree: ttk.Treeview, rows: Sequence[tuple[str, str, Sequence[Any], Sequence[str]]]) -> None:
    """Show exactly these rows (iid, text, values, tags) in this order. Rows are updated in place, so
    refreshing every second neither flickers nor loses the selection or the scroll position."""
    wanted = [r[0] for r in rows]
    keep = set(wanted)
    gone = [iid for iid in tree.get_children() if iid not in keep]
    if gone:
        tree.delete(*gone)
    for pos, (iid, text, values, tags) in enumerate(rows):
        values, tags = [str(v) for v in values], tuple(tags)
        if tree.exists(iid):
            item = tree.item(iid)
            if item["text"] != text or [str(v) for v in item["values"]] != values or tuple(item["tags"] or ()) != tags:
                tree.item(iid, text=text, values=values, tags=tags)
            if tree.index(iid) != pos:
                tree.move(iid, "", pos)
        else:
            tree.insert("", pos, iid=iid, text=text, values=values, tags=tags)


class LogView(ttk.Frame):
    """Read-only monospaced text with a scrollbar."""

    def __init__(self, parent: tk.Misc, height: int = 14):
        super().__init__(parent)
        self.text = tk.Text(self, height=height, wrap="none", font="TkFixedFont", **theme.text_widget_options())
        bar = ttk.Scrollbar(self, orient="vertical", command=self.text.yview)
        self.text.configure(yscrollcommand=bar.set, state="disabled")
        self.text.pack(side="left", fill="both", expand=True)
        bar.pack(side="right", fill="y")
        self._content: str | None = None

    def set(self, text: str, follow: bool = True) -> None:
        if text == self._content:
            return  # unchanged: keep the view (and a selection the user is making) as it is
        self._content = text
        pos = self.text.yview()
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.insert("1.0", text)
        self.text.configure(state="disabled")
        if follow:
            self.text.see("end")
        else:
            self.text.yview_moveto(pos[0])


class Tooltip:
    """Shows ``text`` (a string or a function returning one) after hovering for a moment."""

    def __init__(self, widget: tk.Misc, text: str | Callable[[], str]):
        self.widget, self.text, self.tip, self.job = widget, text, None, None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")

    def _schedule(self, _e=None) -> None:
        self._hide()
        self.job = self.widget.after(500, self._show)

    def _show(self) -> None:
        text = self.text() if callable(self.text) else self.text
        if not text:
            return
        x = self.widget.winfo_rootx() + px(12)
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + px(4)
        self.tip = tk.Toplevel(self.widget)
        self.tip.wm_overrideredirect(True)
        self.tip.wm_geometry(f"+{x}+{y}")
        tk.Label(self.tip, text=text, justify="left", background=theme.PANEL_2, foreground=theme.TEXT,
                 relief="solid", borderwidth=1, wraplength=px(380), padx=px(8), pady=px(5),
                 font="HexSmall").pack()

    def _hide(self, _e=None) -> None:
        if self.job:
            self.widget.after_cancel(self.job)
            self.job = None
        if self.tip is not None:
            self.tip.destroy()
            self.tip = None


# ---------------------------------------------------------------- colours
def _mix(a: tuple[int, int, int], b: tuple[int, int, int], f: float) -> str:
    return "#%02x%02x%02x" % tuple(round(x + (y - x) * f) for x, y in zip(a, b))


def heat_colour(v: float) -> str:
    """[0, 1] -> dark, violet, coral, bright yellow."""
    v = min(1.0, max(0.0, v))
    stops = [(38, 44, 59), (120, 70, 160), (232, 98, 80), (255, 209, 102)]
    t = v * (len(stops) - 1)
    i = min(int(t), len(stops) - 2)
    return _mix(stops[i], stops[i + 1], t - i)


def diverging_colour(v: float) -> str:
    """[-1, 1] -> red, neutral, green."""
    v = min(1.0, max(-1.0, v))
    return _mix((38, 44, 59), (61, 214, 140) if v >= 0 else (242, 85, 90), abs(v))


# ---------------------------------------------------------------- hex board
class HexBoard(tk.Canvas):
    """A Hex board that scales with its widget. X (red) connects left-right, O (blue) top-bottom.

    ``render(board=..., last=..., winner=..., heat=..., heat_mode="heat"|"diverging", labels=...,
    pv=[...], to_play=..., clickable=..., tooltips=...)``"""

    def __init__(self, parent: tk.Misc, size: int = 7, on_click: Callable[[int], None] | None = None,
                 coords: bool = True, min_radius: int = 8, height: int | None = None, background: str = theme.BG):
        super().__init__(parent, background=background, highlightthickness=0, borderwidth=0,
                         height=height or px(420), width=px(480))
        self.size = size
        self.on_click = on_click
        self.coords = coords
        self.min_radius = min_radius
        self._extent = pieces().set_extent(HEX_LOOK.pieces.values())
        self.state: dict = {}
        self._hover: int | None = None
        self._geom = (10.0, 0.0, 0.0)
        self.bind("<Configure>", lambda e: self._draw())
        self.bind("<Button-1>", self._click)
        self.bind("<Motion>", self._motion)
        self.bind("<Leave>", lambda e: self._set_hover(None))

    # geometry
    def _layout(self) -> None:
        n, w, h = self.size, max(self.winfo_width(), 50), max(self.winfo_height(), 50)
        margin = px(26) if self.coords else px(8)
        s = min((w - 2 * margin) / (math.sqrt(3) * (1 + 1.5 * (n - 1))),
                (h - 2 * margin) / (2 + 1.5 * (n - 1)))
        s = max(self.min_radius, s)
        width = math.sqrt(3) * s * (1 + 1.5 * (n - 1))
        height = s * (2 + 1.5 * (n - 1))
        self._geom = (s, (w - width) / 2 + math.sqrt(3) * s / 2, (h - height) / 2 + s)

    def center(self, idx: int) -> tuple[float, float]:
        s, ox, oy = self._geom
        r, c = divmod(idx, self.size)
        return ox + (c + r / 2) * math.sqrt(3) * s, oy + r * 1.5 * s

    def _hex(self, cx: float, cy: float, scale: float = 0.97) -> list[float]:
        s = self._geom[0] * scale
        pts = []
        for d in (30, 90, 150, 210, 270, 330):
            a = math.radians(d)
            pts += [cx + s * math.cos(a), cy + s * math.sin(a)]
        return pts

    def cell_at(self, x: float, y: float) -> int | None:
        s = self._geom[0]
        best, dist = None, s * 0.95
        for idx in range(self.size * self.size):
            cx, cy = self.center(idx)
            d = math.hypot(x - cx, y - cy)
            if d < dist:
                best, dist = idx, d
        return best

    # public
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
    def _draw(self) -> None:
        self.delete("all")
        self._layout()
        n, st = self.size, self.state
        s = self._geom[0]
        board = st.get("board") or [0] * (n * n)
        if len(board) != n * n:
            board = [0] * (n * n)
        chain = winning_chain(board, n, st.get("winner") or 0)
        heat, mode = st.get("heat"), st.get("heat_mode", "heat")
        labels = st.get("labels")
        pv = {m: i for i, m in enumerate(st.get("pv") or [])}
        to_play = st.get("to_play") or 1
        edge = max(2, round(s * 0.16))
        for i in range(n):  # coloured edges: X left/right, O top/bottom
            for idx, degs, colour in ((i * n, (90, 150, 210), theme.X_COLOUR),
                                      (i * n + n - 1, (270, 330, 30), theme.X_COLOUR),
                                      (i, (210, 270, 330), theme.O_COLOUR),
                                      ((n - 1) * n + i, (30, 90, 150), theme.O_COLOUR)):
                cx, cy = self.center(idx)
                pts = []
                for d in degs:
                    a = math.radians(d)
                    pts += [cx + s * 1.04 * math.cos(a), cy + s * 1.04 * math.sin(a)]
                self.create_line(*pts, fill=colour, width=edge, capstyle="round", joinstyle="round")
        small = ("HexSmall",) if s < 18 else ("HexLabel",)
        for idx in range(n * n):
            cx, cy = self.center(idx)
            v = board[idx]
            fill = theme.CELL
            if v == 0 and heat is not None and idx < len(heat) and heat[idx] is not None:
                fill = diverging_colour(heat[idx]) if mode == "diverging" else heat_colour(heat[idx])
            if v == 0 and idx == self._hover and st.get("clickable"):
                fill = theme.CELL_HOVER
            self.create_polygon(*self._hex(cx, cy), fill=fill, outline=theme.BG, width=max(1, round(s * 0.06)))
            if idx in chain:
                self.create_polygon(*self._hex(cx, cy, 0.86), fill="", outline="#ffffff", width=max(2, round(s * 0.1)))
            player = v or (to_play * (1 if pv[idx] % 2 == 0 else -1) if v == 0 and idx in pv else 0)
            if player:
                base, light = ((theme.X_COLOUR, theme.X_LIGHT) if player == 1 else (theme.O_COLOUR, theme.O_LIGHT))
                # what is seen of a stone: the same share of the cell's width (between two opposite
                # sides) as of a square on the square boards (Look.piece_fill)
                seen = math.sqrt(3) * s * 0.97 * HEX_LOOK.piece_fill
                r = seen / 2
                image = pieces().get(self, HEX_LOOK.pieces[player], round(seen / self._extent)) if v else None
                if image is not None:  # the stone picture (hexzero/desktop/pieces/)
                    self.create_image(round(cx), round(cy), image=image)
                elif v:  # flat stone if the picture is not available
                    self.create_oval(cx - r, cy - r, cx + r, cy + r, fill=base, outline="")
                else:  # expected continuation: hollow "ghost" stone with its order
                    self.create_oval(cx - r, cy - r, cx + r, cy + r, fill=theme.CELL, outline=base,
                                     width=max(2, round(s * 0.12)))  # dark inside: the number reads on any heat
                    self.create_text(cx, cy, text=str(pv[idx] + 1), fill=light, font=small)
            if v and idx == st.get("last"):  # last move: a thin ring inside the stone
                d = s * 0.34
                self.create_oval(cx - d, cy - d, cx + d, cy + d, outline=light, width=max(2, round(s * 0.07)))
            text = labels[idx] if labels and idx < len(labels) and labels[idx] and not (v == 0 and idx in pv) else ""
            if text and not (v and idx == st.get("last")):
                self.create_text(cx, cy, text=text, fill="#ffffff" if v else theme.TEXT, font=small)
        if self.coords:
            for c in range(n):
                x, y = self.center(c)
                self.create_text(x, y - s - px(12), text=COLS[c], fill=theme.MUTED, font=("HexSmall",))
                x, y = self.center((n - 1) * n + c)
                self.create_text(x, y + s + px(12), text=COLS[c], fill=theme.MUTED, font=("HexSmall",))
            for r in range(n):
                x, y = self.center(r * n)
                self.create_text(x - s - px(10), y, text=str(r + 1), fill=theme.MUTED, font=("HexSmall",))
                x, y = self.center(r * n + n - 1)
                self.create_text(x + s + px(10), y, text=str(r + 1), fill=theme.MUTED, font=("HexSmall",))
        if self._hover is not None:
            tips = st.get("tooltips")
            tip = move_name(self._hover, n) + (f"   {tips[self._hover]}" if tips and tips[self._hover] else "")
            self.create_text(px(6), px(6), text=tip, anchor="nw", fill=theme.MUTED, font=("HexSmall",))

    def _click(self, event) -> None:
        idx = self.cell_at(event.x, event.y)
        if idx is not None and self.on_click:
            self.on_click(idx)

    def _motion(self, event) -> None:
        self._set_hover(self.cell_at(event.x, event.y))

    def _set_hover(self, idx: int | None) -> None:
        if idx != self._hover:
            self._hover = idx
            self.configure(cursor="hand2" if idx is not None and self.state.get("clickable")
                           and (self.state.get("board") or [0] * self.size ** 2)[idx] == 0 else "")
            self._draw()


# ---------------------------------------------------------------- charts
def _nice_ticks(lo: float, hi: float, count: int = 5, integer: bool = False) -> list[float]:
    """Round tick values between ``lo`` and ``hi``; ``integer``: whole numbers only (moves,
    iterations), so a short axis gets fewer ticks instead of fractions."""
    if hi <= lo:
        hi = lo + 1
    raw = (hi - lo) / max(1, count)
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    if integer:
        step = max(1, round(step))
    start = math.ceil(lo / step) * step
    return [start + i * step for i in range(int((hi - start) / step + 1e-9) + 1)]


def _tick_text(v: float) -> str:
    if abs(v) >= 1000:
        return f"{v / 1000:.0f}k" if abs(v) >= 10000 else f"{v / 1000:.1f}k"
    return f"{v:.3g}"


class LineChart(tk.Canvas):
    """Line chart: ``set(series=[(name, [(x, y), ...], colour)], y_min=, y_max=, ref=[y], x_label=)``."""

    def __init__(self, parent: tk.Misc, title: str = "", height: int = 170,
                 on_click: Callable[[float], None] | None = None, background: str = theme.PANEL):
        super().__init__(parent, height=px(height), width=px(300), background=background, highlightthickness=0)
        self.title = title
        self.on_click = on_click
        self.data: dict = {"series": []}
        self._xmap: tuple[float, float, float, float] | None = None
        self.bind("<Configure>", lambda e: self._draw())
        self.bind("<Button-1>", self._clicked)

    def set(self, series: Sequence[tuple[str, Sequence[tuple[float, float]], str]], **opts) -> None:
        self.data = {"series": series, **opts}
        self._draw()

    def _draw(self) -> None:
        self.delete("all")
        w, h = max(self.winfo_width(), 100), max(self.winfo_height(), 60)
        series = [(n, [(float(x), float(y)) for x, y in pts if y is not None and math.isfinite(y)], c)
                  for n, pts, c in self.data.get("series", [])]
        left, right, top = px(42), px(10), px(30 if self.title else 10)
        bottom = px(36 if self.data.get("x_label") else 22)
        if self.title:
            self.create_text(px(4), px(4), text=self.title, anchor="nw", fill=theme.TEXT, font=("HexBold",))
        pts_all = [p for _, pts, _ in series for p in pts]
        if not pts_all:
            self.create_text(w / 2, h / 2, text="no data yet", fill=theme.MUTED, font=("HexSmall",))
            self._xmap = None
            return
        xs, ys = [p[0] for p in pts_all], [p[1] for p in pts_all]
        x0, x1 = min(xs), max(xs)
        if x1 == x0:
            x0, x1 = x0 - 1, x1 + 1
        y0 = self.data.get("y_min", min(ys))
        y1 = self.data.get("y_max", max(ys))
        if y0 is None:
            y0 = min(ys)
        if y1 is None:
            y1 = max(ys)
        if y1 - y0 < 1e-12:
            y0, y1 = y0 - 0.5, y1 + 0.5
        elif "y_min" not in self.data and "y_max" not in self.data:
            pad = (y1 - y0) * 0.08
            y0, y1 = y0 - pad, y1 + pad
        X = lambda x: left + (x - x0) / (x1 - x0) * (w - left - right)  # noqa: E731
        Y = lambda y: top + (1 - (y - y0) / (y1 - y0)) * (h - top - bottom)  # noqa: E731
        for t in _nice_ticks(y0, y1, 4):
            self.create_line(left, Y(t), w - right, Y(t), fill=theme.BORDER)
            self.create_text(left - px(4), Y(t), text=_tick_text(t), anchor="e", fill=theme.MUTED, font=("HexSmall",))
        whole = all(float(x).is_integer() for x in xs)  # moves, iterations, simulations
        for t in _nice_ticks(x0, x1, 5, integer=whole):
            self.create_text(X(t), h - bottom + px(4), text=_tick_text(t), anchor="n", fill=theme.MUTED, font=("HexSmall",))
        for ref in self.data.get("ref", []):
            if y0 <= ref <= y1:
                self.create_line(left, Y(ref), w - right, Y(ref), fill=theme.MUTED, dash=(3, 3))
        if self.data.get("x_label"):
            self.create_text(w - right, h - px(2), text=self.data["x_label"], anchor="se", fill=theme.MUTED,
                             font=("HexSmall",))
        legend_x = w - right
        for name, pts, colour in reversed(series):
            if len(series) > 1 and name:
                t = self.create_text(legend_x, px(4), text=name, anchor="ne", fill=colour, font=("HexSmall",))
                legend_x = self.bbox(t)[0] - px(10)
            if len(pts) == 1:
                x, y = X(pts[0][0]), Y(pts[0][1])
                self.create_oval(x - 3, y - 3, x + 3, y + 3, fill=colour, outline="")
            elif pts:
                flat = [c for x, y in pts for c in (X(x), Y(y))]
                self.create_line(*flat, fill=colour, width=px(2), smooth=False)
                x, y = X(pts[-1][0]), Y(pts[-1][1])
                self.create_oval(x - 3, y - 3, x + 3, y + 3, fill=colour, outline="")
        self._xmap = (x0, x1, left, w - right)

    def _clicked(self, event) -> None:
        if self.on_click and self._xmap:
            x0, x1, a, b = self._xmap
            self.on_click(x0 + (event.x - a) / max(1, b - a) * (x1 - x0))


class BarChart(tk.Canvas):
    """Horizontal bars: ``set([(label, value)], fmt=callable)``; values may be negative (Elo)."""

    def __init__(self, parent: tk.Misc, background: str = theme.PANEL):
        super().__init__(parent, height=px(60), width=px(300), background=background, highlightthickness=0)
        self.items: list[tuple[str, float]] = []
        self.fmt: Callable[[float], str] = lambda v: f"{v:+.0f}"
        self.bind("<Configure>", lambda e: self._draw())

    def set(self, items: Sequence[tuple[str, float]], fmt: Callable[[float], str] | None = None) -> None:
        self.items = list(items)
        if fmt:
            self.fmt = fmt
        self.configure(height=px(26) * max(1, len(self.items)) + px(6))
        self._draw()

    def _draw(self) -> None:
        self.delete("all")
        if not self.items:
            return
        w = max(self.winfo_width(), 200)
        label_w, value_w = px(170), px(60)
        lo, hi = min(0.0, *(v for _, v in self.items)), max(0.0, *(v for _, v in self.items))
        span = (hi - lo) or 1.0
        bar_w = w - label_w - value_w
        zero = label_w + (0 - lo) / span * bar_w
        for i, (label, v) in enumerate(self.items):
            y = px(4) + i * px(26)
            self.create_text(label_w - px(8), y + px(10), text=label, anchor="e", fill=theme.TEXT, font=("HexSmall",))
            x = label_w + (v - lo) / span * bar_w
            self.create_rectangle(min(zero, x), y + px(3), max(zero, x) + 1, y + px(19),
                                  fill=theme.GOOD if v >= 0 else theme.BAD, outline="")
            self.create_text(w - px(4), y + px(10), text=self.fmt(v), anchor="e", fill=theme.MUTED, font=("HexSmall",))
        self.create_line(zero, 0, zero, px(26) * len(self.items) + px(6), fill=theme.MUTED)


class SplitBar(ttk.Frame):
    """A bar split into coloured parts with a legend: ``set([(label, seconds, colour)])``."""

    def __init__(self, parent: tk.Misc):
        super().__init__(parent)
        self.canvas = tk.Canvas(self, height=px(10), background=theme.PANEL, highlightthickness=0)
        self.canvas.pack(fill="x", pady=(px(6), px(4)))
        self.legend = ttk.Frame(self)
        self.legend.pack(fill="x")
        self.parts: list[tuple[str, float, str]] = []
        self.canvas.bind("<Configure>", lambda e: self._draw())

    def set(self, parts: Sequence[tuple[str, float, str]]) -> None:
        self.parts = list(parts)
        for child in self.legend.winfo_children():
            child.destroy()
        for label, value, colour in self.parts:
            tk.Label(self.legend, text="■", foreground=colour, background=theme.PANEL).pack(side="left")
            ttk.Label(self.legend, text=f"{label} {duration(value)}   ", style="Small.TLabel").pack(side="left")
        self._draw()

    def _draw(self) -> None:
        self.canvas.delete("all")
        total = sum(v for _, v, _ in self.parts) or 1.0
        w, x = max(self.canvas.winfo_width(), 50), 0.0
        for _, v, colour in self.parts:
            dx = w * v / total
            self.canvas.create_rectangle(x, 0, x + dx, px(10), fill=colour, outline="")
            x += dx


class EvalBar(tk.Canvas):
    """Win probability of player +1 (left) against player -1 (right)."""

    def __init__(self, parent: tk.Misc, background: str = theme.BG, names: tuple[str, str] = ("X", "O"),
                 colours: tuple[str, str] = (theme.X_COLOUR, theme.O_COLOUR)):
        super().__init__(parent, height=px(22), background=background, highlightthickness=0)
        self.names, self.colours = names, colours
        self.value: float | None = None
        self.bind("<Configure>", lambda e: self._draw())

    def set(self, value_x: float | None) -> None:
        self.value = value_x
        self._draw()

    def _draw(self) -> None:
        self.delete("all")
        w, h = max(self.winfo_width(), 50), px(22)
        if self.value is None:
            self.create_rectangle(0, 0, w, h, fill=theme.PANEL_2, outline="")
            self.create_text(w / 2, h / 2, text="no evaluation yet", fill=theme.MUTED, font=("HexSmall",))
            return
        p = (self.value + 1) / 2
        (a, b), (ca, cb) = self.names, self.colours
        self.create_rectangle(0, 0, w * p, h, fill=ca, outline="")
        self.create_rectangle(w * p, 0, w, h, fill=cb, outline="")
        self.create_text(px(8), h / 2, text=f"{a} {100 * p:.0f}%", anchor="w", fill=readable_on(ca), font=("HexBold",))
        self.create_text(w - px(8), h / 2, text=f"{b} {100 * (1 - p):.0f}%", anchor="e", fill=readable_on(cb),
                         font=("HexBold",))


def readable_on(colour: str) -> str:
    """Black or white text, whichever reads better on ``colour`` ("#rrggbb")."""
    r, g, b = (int(colour[i:i + 2], 16) for i in (1, 3, 5))
    return "#111111" if 0.299 * r + 0.587 * g + 0.114 * b > 150 else "#ffffff"


def labelled(parent: tk.Misc, text: str, widget_factory: Callable[[tk.Misc], tk.Widget],
             tip: str | None = None) -> tk.Widget:
    """A small caption above an input; returns the input."""
    box = ttk.Frame(parent)
    lab = ttk.Label(box, text=text, style="Small.TLabel")
    lab.pack(anchor="w")
    widget = widget_factory(box)
    widget.pack(fill="x", pady=(px(2), 0))
    if tip:
        Tooltip(lab, tip)
        Tooltip(widget, tip)
    widget.box = box
    return widget


def size_box(parent: tk.Misc, var: tk.Variable, sizes: Sequence[int], width: int = 5) -> ttk.Spinbox:
    """A spin box of the board sizes of a game (a range, or a few values such as 6, 8, 10)."""
    if list(sizes) == list(range(sizes[0], sizes[-1] + 1)):
        return spin(parent, var, sizes[0], sizes[-1], width=width)
    return ttk.Spinbox(parent, values=[str(s) for s in sizes], textvariable=var, width=width, wrap=False)


def spin(parent: tk.Misc, var: tk.Variable, lo: float, hi: float, step: float = 1, width: int = 8) -> ttk.Spinbox:
    return ttk.Spinbox(parent, textvariable=var, from_=lo, to=hi, increment=step, width=width)


def int_of(var: tk.Variable, default: int, lo: int | None = None, hi: int | None = None) -> int:
    """Value of an input as int, clamped; invalid text gives ``default``."""
    try:
        v = int(float(str(var.get()).strip()))
    except (ValueError, tk.TclError):
        v = default
    if lo is not None:
        v = max(lo, v)
    if hi is not None:
        v = min(hi, v)
    return v
