"""Analysis: what a run learned about openings, how its network developed, and a position explorer."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from .. import theme
from ..theme import px
from ..widgets import (HexBoard, LineChart, ScrollFrame, Stats, WrapLabel, card, int_of, labelled, move_name, pct, spin,
                       winner_of)
from ..app import Page
from ...services import ROLLOUT, opening_statistics
from .common import PlayerChoice, clamp_size

OVERLAYS = [("visits", "Search (visit share)"), ("prior", "Network intuition"), ("q", "Win chance per move")]


def norm(values: list[float]) -> list[float]:
    m = max(max(values, default=0.0), 1e-9)
    return [v / m for v in values]


class AnalysisPage(Page):
    def __init__(self, app, parent):
        super().__init__(app, parent)
        self.load_token = 0
        self.tabs = ttk.Notebook(self)
        self.tabs.pack(fill="both", expand=True, padx=px(18), pady=px(16))
        runs = ScrollFrame(self.tabs)
        self.tabs.add(runs, text="What a run learned")
        explorer = ttk.Frame(self.tabs, style="Page.TFrame", padding=px(10))
        self.tabs.add(explorer, text="Position explorer")
        self._build_runs(runs.body)
        self._build_explorer(explorer)

    # ------------------------------------------------------------ run statistics
    def _build_runs(self, body: ttk.Frame) -> None:
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=1)
        bar = ttk.Frame(body, style="Page.TFrame")
        bar.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(px(10), px(10)))
        ttk.Label(bar, text="Run ", style="Page.Plain.TLabel").pack(side="left")
        self.run = tk.StringVar()
        self.run_box = ttk.Combobox(bar, textvariable=self.run, state="readonly", width=28)
        self.run_box.pack(side="left")
        self.run_box.bind("<<ComboboxSelected>>", lambda e: self.load())
        ttk.Label(bar, text="   last iterations (0 = all) ", style="Page.Plain.TLabel").pack(side="left")
        self.last = tk.StringVar(value="0")
        spin(bar, self.last, 0, 100000, width=6).pack(side="left")
        ttk.Button(bar, text="Load", command=self.load).pack(side="left", padx=px(8))
        share = card(body, "First move: how often it is played")
        share.grid(row=1, column=0, sticky="nsew", padx=(0, px(6)), pady=(0, px(10)))
        self.share_board = HexBoard(share, 7, height=px(300), background=theme.PANEL)
        self.share_board.pack(fill="x")
        rate = card(body, "First move: how often X wins with it")
        rate.grid(row=1, column=1, sticky="nsew", padx=(px(6), 0), pady=(0, px(10)))
        self.rate_board = HexBoard(rate, 7, height=px(300), background=theme.PANEL)
        self.rate_board.pack(fill="x")
        self.open_note = WrapLabel(body, style="Page.Muted.TLabel")
        self.open_note.grid(row=2, column=0, columnspan=2, sticky="ew")
        stats = card(body)
        stats.grid(row=3, column=0, sticky="nsew", padx=(0, px(6)), pady=(0, px(10)))
        self.stats = Stats(stats, columns=3)
        self.stats.pack(fill="x")
        WrapLabel(stats, style="Small.TLabel", text="In Hex the first player has a winning strategy; strong self-play "
                  "therefore often favours X, unless the first move is restricted.").pack(fill="x", pady=(px(8), 0))
        lengths = card(body)
        lengths.grid(row=3, column=1, sticky="nsew", padx=(px(6), 0), pady=(0, px(10)))
        self.lengths = LineChart(lengths, title="Mean self-play game length", height=170)
        self.lengths.pack(fill="x")
        evo = card(body, "How the network's intuition developed", "first move on an empty board, network only")
        evo.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(0, px(10)))
        self.evo = ttk.Frame(evo)
        self.evo.pack(fill="x")
        for c in range(4):
            self.evo.columnconfigure(c, weight=1, uniform="evo")

    def on_show(self, **_):
        s = self.s

        def done(d):
            names = [r["name"] for r in d["runs"]]
            self.run_box.configure(values=names)
            self.net.set_checkpoints(d["checkpoints"])
            self._fit_explorer_to_net()
            if names and self.run.get() not in names:
                self.run.set(names[0])
                self.load()
            elif not names:
                self.open_note.configure(text="No training runs yet.")

        self.app.tasks.run(lambda: {"runs": s.ws.runs(), "checkpoints": s.ws.checkpoints()}, done, key="analysis-load")

    def load(self) -> None:
        run = self.run.get()
        if not run:
            return
        self.load_token += 1
        token, last, s = self.load_token, int_of(self.last, 0, 0), self.s

        def done(d):
            if token != self.load_token:
                return
            self._render_openings(d["openings"])
            self._render_evolution(d["detail"], token)

        self.app.tasks.run(lambda: {"openings": opening_statistics(s.ws, run, last), "detail": s.run_detail(run)},
                           done, key="analysis-run")

    def _render_openings(self, o: dict) -> None:
        if not o.get("games"):
            self.open_note.configure(text="No stored self-play games for this run yet (they are saved after every iteration).")
            for b in (self.share_board, self.rate_board):
                b.render()
            self.stats.set([])
            self.lengths.set([])
            return
        n = o["board_size"]
        share, rate = o["first_move_share"], o["first_move_winrate"]
        self.share_board.set_size(n)
        self.rate_board.set_size(n)
        self.share_board.render(heat=norm(share), labels=[f"{round(100 * v)}" if v >= 0.005 else "" for v in share],
                                tooltips=[f"played in {pct(v, 1)} of the games" for v in share])
        self.rate_board.render(heat=[None if v is None else 2 * v - 1 for v in rate], heat_mode="diverging",
                               labels=["" if v is None or share[i] < 0.005 else f"{round(100 * v)}" for i, v in enumerate(rate)],
                               tooltips=["" if v is None else f"X won {pct(v)} of the games that started here" for v in rate])
        self.open_note.configure(text="Green: X usually wins after this first move; red: O usually wins.")
        self.stats.set([("Games", f"{o['games']:,}"), ("Iterations", str(o["files"])), ("X win rate", pct(o["first_player_winrate"]))])
        self.lengths.set([("mean game length", [(l["iteration"], l["mean"]) for l in o["lengths"]], theme.ACCENT)],
                         x_label="iteration")

    def _render_evolution(self, detail: dict, token: int) -> None:
        for child in self.evo.winfo_children():
            child.destroy()
        cks = sorted((c for c in detail["checkpoints"] if c["name"].startswith("iter_") or c["name"] == "best"),
                     key=lambda c: c.get("iteration") or 0)
        if len(cks) > 8:
            step = -(-len(cks) // 7)
            cks = [c for i, c in enumerate(cks) if i % step == 0] + [cks[-1]]
        if not cks:
            ttk.Label(self.evo, text="No checkpoints yet.", style="Muted.TLabel").grid(row=0, column=0, sticky="w")
            return
        size = detail["config"]["game"]["board_size"]
        for i, c in enumerate(cks):
            cell = ttk.Frame(self.evo)
            cell.grid(row=i // 4, column=i % 4, sticky="nsew", padx=px(4), pady=px(4))
            board = HexBoard(cell, size, coords=False, height=px(170), min_radius=4, background=theme.PANEL)
            board.pack(fill="x")
            caption = ttk.Label(cell, text=f"{c['name']} (iteration {c.get('iteration', '?')})", style="Small.TLabel")
            caption.pack()

            def done(a, board=board, caption=caption, c=c):
                if token != self.load_token:
                    return
                board.render(heat=norm(a["prior"]), labels=[f"{round(100 * v)}" if v >= 0.03 else "" for v in a["prior"]])
                caption.configure(text=f"{c['name']} (it. {c.get('iteration', '?')}): X wins {50 * (a['net_value'] + 1):.0f}%")

            def failed(exc, caption=caption):
                caption.configure(text=str(exc))

            path = c["path"]
            self.app.tasks.run(lambda p=path: self.s.analyzer.analyse(p, size, [], 0), done, failed,
                               heavy=True)

    # ------------------------------------------------------------ explorer
    def _build_explorer(self, frame: ttk.Frame) -> None:
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)
        self.tool = 1
        self.ex_board: list[int] = [0] * 49
        self.explorer = HexBoard(frame, 7, on_click=self._ex_click)
        self.explorer.grid(row=0, column=0, sticky="nsew", padx=(0, px(10)))
        side = ttk.Frame(frame, style="Page.TFrame")
        side.grid(row=0, column=1, sticky="ns")
        box = card(side, "Set up a position")
        box.pack(fill="x", pady=(0, px(10)))
        tools = ttk.Frame(box)
        tools.pack(fill="x", pady=(0, px(6)))
        self.tool_buttons = {}
        for value, text in ((1, "Place X"), (-1, "Place O"), (0, "Erase")):
            b = ttk.Button(tools, text=text, command=lambda v=value: self._set_tool(v))
            b.pack(side="left", padx=(0, px(4)))
            self.tool_buttons[value] = b
        self._set_tool(1)
        row = ttk.Frame(box)
        row.pack(fill="x", pady=(0, px(6)))
        self.ex_size = tk.StringVar(value="7")
        sz = labelled(row, "Board size", lambda p: spin(p, self.ex_size, 3, 19, width=5))
        sz.configure(command=self._reset)
        sz.bind("<Return>", lambda e: self._reset())
        sz.box.pack(side="left", padx=(0, px(10)))
        self.to_move = tk.StringVar(value="X")
        tm = labelled(row, "To move", lambda p: ttk.Combobox(p, textvariable=self.to_move, values=["X", "O"],
                                                             state="readonly", width=4))
        tm.bind("<<ComboboxSelected>>", lambda e: self._render_ex(None))
        tm.box.pack(side="left")
        ttk.Button(box, text="Clear board", command=self._reset).pack(anchor="w")
        an = card(side, "Analyse")
        an.pack(fill="x")
        ttk.Label(an, text="Network", style="Small.TLabel").pack(anchor="w")
        self.net = PlayerChoice(an, rollout=True, width=32, on_change=self._fit_explorer_to_net)
        self.net.pack(fill="x", pady=(px(2), px(6)))
        row = ttk.Frame(an)
        row.pack(fill="x")
        self.ex_sims = tk.StringVar(value="400")
        labelled(row, "Simulations", lambda p: spin(p, self.ex_sims, 0, 20000, 50, width=7)).box.pack(side="left", padx=(0, px(10)))
        self.overlay = tk.StringVar(value=OVERLAYS[0][1])
        ov = labelled(row, "Show", lambda p: ttk.Combobox(p, textvariable=self.overlay, values=[o[1] for o in OVERLAYS],
                                                          state="readonly", width=20))
        ov.bind("<<ComboboxSelected>>", lambda e: self._render_ex(self.ex_result))
        ov.box.pack(side="left")
        ttk.Button(an, text="Analyse position", style="Accent.TButton", command=self._analyse).pack(anchor="w", pady=(px(10), 0))
        self.ex_big = ttk.Label(an, text="", style="Big.TLabel")
        self.ex_big.pack(anchor="w", pady=(px(8), 0))
        self.ex_info = WrapLabel(an, style="Muted.TLabel", text="Place stones by clicking the board, then analyse.")
        self.ex_info.pack(fill="x")
        self.ex_result: dict | None = None
        self._render_ex(None)

    def _set_tool(self, value: int) -> None:
        self.tool = value
        for v, b in self.tool_buttons.items():
            b.configure(style="Accent.TButton" if v == value else "TButton")

    def _ex_click(self, idx: int) -> None:
        self.ex_board[idx] = 0 if self.ex_board[idx] == self.tool else self.tool
        self._render_ex(None)

    def _reset(self) -> None:
        n = clamp_size(self.ex_size.get())
        self.ex_size.set(str(n))
        self.ex_board = [0] * (n * n)
        self.explorer.set_size(n)
        note = self.net.fit(n)
        self.ex_big.configure(text="")
        self.ex_info.configure(text=(note.capitalize() + ".") if note else "Place stones by clicking the board, then analyse.")
        self._render_ex(None)

    def _fit_explorer_to_net(self) -> None:
        size = self.net.size()
        if size and size != self.explorer.size:
            self.ex_size.set(str(size))
            self._reset()

    def _render_ex(self, a: dict | None) -> None:
        self.ex_result = a
        mode = next((k for k, t in OVERLAYS if t == self.overlay.get()), "visits")
        heat, labels, heat_mode = None, None, "heat"
        if a and a.get("prior"):
            if mode == "q" and a.get("q"):
                heat, heat_mode = a["q"], "diverging"
                labels = ["" if v is None else f"{round(50 * (v + 1))}" for v in a["q"]]
            else:
                src = a["prior"] if mode == "prior" or not a.get("visits") else a["visits"]
                heat, labels = norm(src), [f"{round(100 * v)}" if v >= 0.03 else "" for v in src]
        n = self.explorer.size
        self.explorer.render(board=self.ex_board, heat=heat, heat_mode=heat_mode, labels=labels, clickable=True,
                             pv=(a.get("pv") or [])[:5] if a else [], to_play=1 if self.to_move.get() == "X" else -1,
                             winner=winner_of(self.ex_board, n))

    def _analyse(self) -> None:
        spec, n = self.net.get_spec(), self.explorer.size
        board, to_play, sims = list(self.ex_board), 1 if self.to_move.get() == "X" else -1, int_of(self.ex_sims, 400, 0)

        def done(a):
            if self.explorer.size != n:
                return
            self._render_ex(a)
            if a.get("winner"):
                self.ex_big.configure(text=f"{'X' if a['winner'] == 1 else 'O'} has already won", foreground=theme.TEXT)
                self.ex_info.configure(text="")
                return
            side = "X" if a["to_play"] == 1 else "O"
            self.ex_big.configure(text=f"{50 * (a['value'] + 1):.1f}%", foreground=theme.X_COLOUR if side == "X" else theme.O_COLOUR)
            text = f"win probability for {side}"
            if spec != ROLLOUT and a.get("net_value") is not None:
                text += f"; network alone: {50 * (a['net_value'] + 1):.1f}%"
            text += f". Best move: {move_name(a['best'], n)}"
            if a.get("pv"):
                text += " - expected line: " + " ".join(move_name(m, n) for m in a["pv"])
            self.ex_info.configure(text=text, foreground=theme.MUTED)

        def failed(exc):
            self.ex_big.configure(text="")
            self.ex_info.configure(text=str(exc), foreground=theme.BAD)

        self.ex_info.configure(text="Analysing...", foreground=theme.MUTED)
        self.app.tasks.run(lambda: self.s.analyzer.analyse(spec, n, [], sims, None, board, to_play), done, failed,
                           key="explorer", heavy=True)
