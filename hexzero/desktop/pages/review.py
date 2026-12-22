"""Game review: replay stored games (played, arena, self-play and evaluation games) move by move, with
the opinion of a network and a search for every position."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from .. import theme
from ..theme import px
from ..widgets import EvalBar, LineChart, Tooltip, WrapLabel, card, fill_tree, int_of, make_tree, pct, spin, time_ago
from ..app import Page
from .common import PlayerChoice, of_game

KINDS = ["all", "play", "match", "tournament", "selfplay", "eval"]


class ReviewPage(Page):
    def __init__(self, app, parent):
        super().__init__(app, parent)
        self.library: list[dict] = []
        self.file: str | None = None
        self.data: dict | None = None
        self.game: dict | None = None
        self.states: list = []      # position after each move of the open game
        self.ply = 0
        self.cache: dict[str, dict] = {}
        self.values: dict[int, float] = {}
        self.playing = None
        self.full_token = 0
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)
        self._build_lists()
        self._build_board()
        self._build_side()
        # on the window, not bind_all: removed again in destroy(), so switching projects adds none
        self._key_binding = self.winfo_toplevel().bind("<KeyPress>", self._key, add="+")

    def destroy(self) -> None:
        try:
            self.winfo_toplevel().unbind("<KeyPress>", self._key_binding)
        except tk.TclError:
            pass
        super().destroy()

    # ------------------------------------------------------------ layout
    def _build_lists(self) -> None:
        left = ttk.Frame(self, style="Page.TFrame")
        left.grid(row=0, column=0, sticky="ns", padx=(px(18), px(6)), pady=px(16))
        left.rowconfigure(2, weight=3)
        left.rowconfigure(4, weight=2)
        ttk.Label(left, text="Game review", style="Page.Title.TLabel").grid(row=0, column=0, sticky="w", pady=(0, px(8)))
        filt = ttk.Frame(left, style="Page.TFrame")
        filt.grid(row=1, column=0, sticky="ew", pady=(0, px(4)))
        ttk.Label(filt, text="Files", style="Page.H2.TLabel").pack(side="left")
        self.kind = tk.StringVar(value="all")
        box = ttk.Combobox(filt, textvariable=self.kind, values=KINDS, state="readonly", width=11)
        box.pack(side="right")
        box.bind("<<ComboboxSelected>>", lambda e: self._render_library())
        self.files = make_tree(left, [("title", "File", 230), ("games", "Games", 55, "e"), ("when", "Saved", 80, "e")], height=12)
        self.files.frame.grid(row=2, column=0, sticky="nsew")
        self.files.bind("<<TreeviewSelect>>", lambda e: self._file_selected())
        ttk.Label(left, text="Games in the file", style="Page.H2.TLabel").grid(row=3, column=0, sticky="w", pady=(px(10), px(4)))
        self.games = make_tree(left, [("players", "Players", 230), ("result", "Result", 60, "w"), ("moves", "Moves", 55, "e")], height=8)
        self.games.frame.grid(row=4, column=0, sticky="nsew")
        self.games.bind("<<TreeviewSelect>>", lambda e: self._game_selected())

    def _build_board(self) -> None:
        mid = ttk.Frame(self, style="Page.TFrame")
        mid.grid(row=0, column=1, sticky="nsew", padx=px(6), pady=px(16))
        mid.rowconfigure(1, weight=1)
        mid.columnconfigure(0, weight=1)
        self.title = ttk.Label(mid, text="Choose a file and a game", style="Page.H2.TLabel")
        self.title.grid(row=0, column=0, sticky="w", pady=(0, px(6)))
        self.board = self.view.board(mid)
        self.board.grid(row=1, column=0, sticky="nsew")
        self.eval_bar = EvalBar(mid, names=self.view.spec.players, colours=self.view.look.colours)
        self.eval_bar.grid(row=2, column=0, sticky="ew", pady=(px(8), px(6)))
        nav = ttk.Frame(mid, style="Page.TFrame")
        nav.grid(row=3, column=0, sticky="ew")
        for text, fn in (("|<", lambda: self.set_ply(0)), ("<", lambda: self.set_ply(self.ply - 1))):
            ttk.Button(nav, text=text, width=3, command=fn).pack(side="left", padx=(0, px(3)))
        self.play_button = ttk.Button(nav, text="Play", width=6, command=self.toggle_play)
        self.play_button.pack(side="left", padx=(0, px(3)))
        for text, fn in ((">", lambda: self.set_ply(self.ply + 1)), (">|", lambda: self.set_ply(10 ** 6))):
            ttk.Button(nav, text=text, width=3, command=fn).pack(side="left", padx=(0, px(3)))
        self.pos = ttk.Label(nav, text="0 / 0", style="Page.Muted.TLabel", width=9)
        self.pos.pack(side="right")
        self.slider_var = tk.DoubleVar(value=0)
        self.slider = ttk.Scale(mid, from_=0, to=1, variable=self.slider_var, command=self._slid)
        self.slider.grid(row=4, column=0, sticky="ew", pady=(px(8), 0))
        Tooltip(self.slider, "Arrow keys: step; Home/End: start/end; space: play")

    def _build_side(self) -> None:
        right = ttk.Frame(self, style="Page.TFrame")
        right.grid(row=0, column=2, sticky="ns", padx=(px(6), px(18)), pady=px(16))
        box = card(right, "Analysis")
        box.pack(fill="x", pady=(0, px(10)))
        ttk.Label(box, text="Network", style="Small.TLabel").pack(anchor="w")
        self.net = PlayerChoice(box, rollout=False, width=32, on_change=self._settings_changed, game=self.view.name)
        self.net.pack(fill="x", pady=(px(2), px(6)))
        row = ttk.Frame(box)
        row.pack(fill="x")
        ttk.Label(row, text="Simulations ").pack(side="left")
        self.sims = tk.StringVar(value="200")
        s = spin(row, self.sims, 0, 5000, 50, width=7)
        s.pack(side="left")
        s.configure(command=self._settings_changed)
        s.bind("<Return>", lambda e: self._settings_changed())
        self.heat = tk.BooleanVar(value=False)
        ttk.Checkbutton(box, text="Show the analysis on the board", variable=self.heat, command=self._heat_changed).pack(anchor="w", pady=(px(6), 0))
        self.full_button = ttk.Button(box, text="Analyse whole game", command=self.analyse_game)
        self.full_button.pack(fill="x", pady=(px(8), 0))
        Tooltip(self.full_button, "Evaluates every position (up to 400 simulations each) and lists the biggest mistakes.")
        self.info_big = ttk.Label(box, text="", style="Big.TLabel")
        self.info_big.pack(anchor="w", pady=(px(8), 0))
        self.info = WrapLabel(box, style="Muted.TLabel")
        self.info.pack(fill="x")
        self.mistakes = ttk.Frame(box)
        self.mistakes.pack(fill="x", pady=(px(6), 0))
        chart = card(right)
        chart.pack(fill="x")
        self.chart = LineChart(chart, title=f"{self.view.chart_title()} (click to jump)", height=170,
                               on_click=lambda x: self.set_ply(round(x)))
        self.chart.configure(width=px(330))
        self.chart.pack(fill="x")

    # ------------------------------------------------------------ data
    def on_show(self, file: str | None = None, **_):
        s = self.s

        def done(d):
            self.net.set_checkpoints(d["checkpoints"])
            self.library = of_game(d["library"], self.view.name)
            self._render_library()
            if file:
                self.open_file(file)

        self.app.tasks.run(lambda: {"library": s.ws.library(), "checkpoints": s.ws.checkpoints()}, done, key="review-load")

    def on_hide(self) -> None:
        self.stop_play()
        self.full_token += 1

    def _render_library(self) -> None:
        kind = self.kind.get()
        rows = []
        for i in self.library:
            if kind != "all" and i["kind"] != kind:
                continue
            sub = f"{i['kind']}" + (f", {i['run']}" if i.get("run") else "") + f", {i['board_size']}x{i['board_size']}"
            rows.append((i["path"], f"{i['title']}  ({sub})", [i["count"], time_ago(i["modified"])], []))
        fill_tree(self.files, rows)
        if self.file and self.files.exists(self.file):
            self.files.selection_set(self.file)

    def _file_selected(self) -> None:
        sel = self.files.selection()
        if sel and sel[0] != self.file:
            self.open_file(sel[0])

    def open_file(self, path: str) -> None:
        def done(data):
            self.file, self.data = path, data
            if self.files.exists(path):
                self.files.selection_set(path)
                self.files.see(path)
            rows = []
            v = self.view
            for i, g in enumerate(data.get("games") or []):
                p = g.get("players") or [v.player(1), v.player(-1)]
                res = {1: f"{v.player(1)} won", -1: f"{v.player(-1)} won",
                       0: "draw" if v.spec.draws else "-"}.get(g.get("winner"), "-")
                rows.append((str(i), f"{p[0]} vs {p[1]}", [res, len(g["moves"])], ["muted"] if not g["moves"] else []))
            fill_tree(self.games, rows)
            if rows:
                self.games.selection_set("0")
                self.open_game(0)

        self.app.tasks.run(lambda: self.s.ws.load_games(path), done, key="review-file")

    def _game_selected(self) -> None:
        sel = self.games.selection()
        if sel and self.data and self.game is not self.data["games"][int(sel[0])]:
            self.open_game(int(sel[0]))

    def open_game(self, i: int) -> None:
        self.stop_play()
        self.full_token += 1
        self.full_button.configure(state="normal", text="Analyse whole game")
        self.game = self.data["games"][i]
        self.values, self.cache = {}, {}
        size = self.data["board_size"]
        self.states = self.view.replay(self.game["moves"], size)
        self.board.set_size(size)
        v = self.view
        p = self.game.get("players") or [v.player(1), v.player(-1)]
        self.title.configure(text=f"{p[0]} ({v.player(1)}) vs {p[1]} ({v.player(-1)})")
        if self.net.size() != size:
            nets = [o for o in self.net.options if o[2] == size]
            if nets:
                self.net.set_spec(next((o[0] for o in nets if o[0].endswith("/best.pt")), nets[0][0]))
        for child in self.mistakes.winfo_children():
            child.destroy()
        self.info_big.configure(text="")
        self.info.configure(text="" if self.net.size() == size else f"No trained network plays {size}x{size}.")
        self.slider.configure(to=max(1, len(self.game["moves"])))
        self.set_ply(len(self.game["moves"]))
        self._draw_chart()

    # ------------------------------------------------------------ navigation
    def set_ply(self, ply: int) -> None:
        if not self.game:
            return
        self.ply = max(0, min(len(self.game["moves"]), int(ply)))
        self.slider_var.set(self.ply)
        self.pos.configure(text=f"{self.ply} / {len(self.game['moves'])}")
        self.render()
        if self.heat.get():
            self.analyse_current()

    def _slid(self, value) -> None:
        ply = round(float(value))
        if ply != self.ply:
            self.set_ply(ply)

    def toggle_play(self) -> None:
        if self.playing:
            self.stop_play()
            return
        if not self.game:
            return
        if self.ply >= len(self.game["moves"]):
            self.set_ply(0)
        self.play_button.configure(text="Pause")
        self._step_play()

    def _step_play(self) -> None:
        if self.ply >= len(self.game["moves"]):
            self.stop_play()
            return
        self.set_ply(self.ply + 1)
        self.playing = self.after(600, self._step_play)

    def stop_play(self) -> None:
        if self.playing:
            self.after_cancel(self.playing)
        self.playing = None
        self.play_button.configure(text="Play")

    def _key(self, event) -> None:
        if not self.winfo_exists() or self.app.current != "review" or not self.game:
            return
        if isinstance(event.widget, (tk.Entry, ttk.Entry, ttk.Spinbox, ttk.Combobox, tk.Text)):
            return
        if event.keysym == "Left":
            self.set_ply(self.ply - 1)
        elif event.keysym == "Right":
            self.set_ply(self.ply + 1)
        elif event.keysym == "Home":
            self.set_ply(0)
        elif event.keysym == "End":
            self.set_ply(10 ** 6)
        elif event.keysym == "space" and not isinstance(event.widget, ttk.Button):
            self.toggle_play()

    # ------------------------------------------------------------ analysis
    def _key_for(self, ply: int, sims: int | None = None) -> str:
        return f"{self.net.get_spec()}|{self.sims_value() if sims is None else sims}|{ply}"

    def sims_value(self) -> int:
        return int_of(self.sims, 200, 0, 100000)

    def _settings_changed(self) -> None:
        self.values = {}
        self.full_token += 1
        self.full_button.configure(state="normal", text="Analyse whole game")
        self._draw_chart()
        if self.heat.get():
            self.analyse_current()
        else:
            self.render()

    def _heat_changed(self) -> None:
        if self.heat.get():
            self.analyse_current()
        else:
            self.render()

    def _search(self, ply: int, sims: int, done, key: str | None = None) -> None:
        net, size, moves = self.net.get_spec(), self.data["board_size"], self.game["moves"][:ply]
        cache_key = f"{net}|{sims}|{ply}"
        game = self.game

        def finished(a):
            if game is not self.game:
                return
            self.cache[cache_key] = a
            if a.get("value") is not None:
                self.values[ply] = a["value"] * a["to_play"]
            elif "value" not in a:  # the game is over here: the result itself (a draw is 0)
                self.values[ply] = float(a.get("winner") or 0)
            done(a)

        def failed(exc):
            self.info.configure(text=str(exc), foreground=theme.BAD)
            self.full_button.configure(state="normal", text="Analyse whole game")

        # ``key`` lets a newer request replace an older one (stepping through the game); the whole-game
        # analysis passes none, so none of its steps can be dropped
        game_name = self.view.name
        self.app.tasks.run(lambda: self.s.analyzer.analyse(net, size, moves, sims, game=game_name), finished, failed,
                           key=key, heavy=True)

    def analyse_current(self) -> None:
        if not self.game or not self.net.get_spec() or self.net.size() != self.data["board_size"]:
            self.render()
            return
        if self._key_for(self.ply) in self.cache:
            self.render()
            return
        ply = self.ply
        self._search(ply, self.sims_value(), lambda a: (self.render() if self.ply == ply else None, self._draw_chart()),
                     key="review-analyse")

    def analyse_game(self) -> None:
        if not self.game or not self.net.get_spec() or self.net.size() != self.data["board_size"]:
            self.app.notify("Choose a network trained on this board size.", "warn")
            return
        self.full_token += 1
        token, game, sims = self.full_token, self.game, min(self.sims_value(), 400)
        self.full_button.configure(state="disabled")
        n = len(game["moves"])

        def step(ply: int) -> None:
            if token != self.full_token or game is not self.game:
                return
            if ply >= n:
                self.values[n] = game.get("winner") or 0
                self._draw_chart()
                self._show_mistakes(game)
                self.full_button.configure(state="normal", text="Analyse whole game")
                return
            self.full_button.configure(text=f"Analysing {ply + 1} / {n}")
            if f"{self.net.get_spec()}|{sims}|{ply}" in self.cache:
                step(ply + 1)
                return
            self._search(ply, sims, lambda a: (self._draw_chart() if ply % 3 == 0 else None, step(ply + 1)))

        step(0)

    def _show_mistakes(self, game: dict) -> None:
        for child in self.mistakes.winfo_children():
            child.destroy()
        swings = []
        for ply in range(len(game["moves"])):
            if ply in self.values and ply + 1 in self.values and ply < len(self.states):
                mover = self.states[ply].to_play
                swings.append((ply, (self.values[ply] - self.values[ply + 1]) * mover / 2))
        bad = sorted((s for s in swings if s[1] > 0.15), key=lambda s: -s[1])[:5]
        if not bad:
            ttk.Label(self.mistakes, text="No clear mistakes found by this network.", style="Plain.TLabel").pack(anchor="w")
            return
        ttk.Label(self.mistakes, text="Biggest mistakes (drop of the mover's win chance):", style="Bold.TLabel").pack(anchor="w")
        for ply, loss in bad:
            mover = self.view.player(self.states[ply].to_play)
            text = f"{ply + 1}. {mover} {self.view.move_text(self.states[ply], game['moves'][ply])}   -{100 * loss:.0f}%"
            ttk.Button(self.mistakes, text=text, style="Small.TButton",
                       command=lambda p=ply: (self.heat.set(True), self.set_ply(p))).pack(anchor="w", pady=px(1))

    # ------------------------------------------------------------ rendering
    def render(self) -> None:
        if not self.game:
            return
        size, moves, view = self.data["board_size"], self.game["moves"][:self.ply], self.view
        state = self.states[min(self.ply, len(self.states) - 1)]
        labels = view.labels_of_moves(moves, size)
        a = self.cache.get(self._key_for(self.ply)) if self.heat.get() else None
        heat = None
        if a and a.get("visits"):
            mx = max(max(a["visits"]), 1e-9)
            heat = [v / mx for v in a["visits"]]
            if labels is not None:
                labels = [l or (f"{round(100 * v)}" if v >= 0.03 else "") for l, v in zip(labels, a["visits"])]
        elif a and a.get("prior"):
            mx = max(max(a["prior"]), 1e-9)
            heat = [v / mx for v in a["prior"]]
        winner = self.game.get("winner") if self.ply == len(self.game["moves"]) else 0
        self.board.render(board=state.board, last=moves[-1] if moves else None, winner=winner,
                          labels=labels, heat=heat, to_play=state.to_play, check=self.view.check_square(state),
                          win_line=self.view.winning_line(state))
        self.eval_bar.set(self.values.get(self.ply))
        if a and "value" not in a and state.is_terminal():
            self.info_big.configure(text=view.result_text(state.winner, a["num_moves"], state).split(" after")[0],
                                    foreground=view.colour(state.winner) if state.winner else theme.TEXT)
            self.info.configure(text=f"after {a['num_moves']} moves", foreground=theme.MUTED)
        elif a:
            side = view.player(a["to_play"])
            self.info_big.configure(text=f"{50 * (a['value'] + 1):.1f}%" if a.get("value") is not None else "-",
                                    foreground=view.colour(a["to_play"]))
            nxt = self.game["moves"][self.ply] if self.ply < len(self.game["moves"]) else None
            text = f"win chance of {side}, who is to move."
            if a.get("top"):
                text += f" The engine prefers {view.move_text(state, a['best'])}"
                if nxt is not None:
                    played = next((t for t in a["top"] if t["move"] == nxt), None)
                    text += f"; the game continued with {view.move_text(state, nxt)}" + (
                        f" ({pct(played['share'])} of the search)." if played else " (outside the engine's top moves).")
                else:
                    text += "."
            self.info.configure(text=text, foreground=theme.MUTED)
        elif self.heat.get():
            self.info_big.configure(text="")

    def _draw_chart(self) -> None:
        pts = sorted((k, (v + 1) / 2) for k, v in self.values.items())
        self.chart.set([(f"P({self.view.player(1)} wins)", pts, self.view.colour(1))], y_min=0, y_max=1, ref=[0.5],
                       x_label="move")
