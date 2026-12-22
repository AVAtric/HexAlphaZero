"""Play: against a network, between two networks or between two people, with live analysis and, in
expert mode, the control room (what the AI thinks while it searches)."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from .. import theme
from ..theme import px
from ..boards import MoveInput
from ..widgets import (EvalBar, LineChart, ScrollFrame, Tooltip, WrapLabel, card, int_of, labelled, pct, size_box,
                       spin)
from ..app import Page
from .common import PlayerChoice, run_checkpoint


def modes(view) -> list[tuple[str, str]]:
    return [("human-x", f"You play {view.player(1)} (first move)"), ("human-o", f"You play {view.player(-1)}"),
            ("ava", "Agent vs agent"), ("hvh", "Two people (with analysis)")]


def normalise(values: list[float]) -> list[float]:
    m = max(max(values, default=0.0), 1e-9)
    return [v / m for v in values]


class PlayPage(Page):
    def __init__(self, app, parent):
        super().__init__(app, parent)
        self.size = self.view.spec.default_size
        self.modes = modes(self.view)
        self.input = MoveInput(self.view.spec)
        self.moves: list[int] = []
        self.states = self.view.replay([], self.size)  # position after each move
        self.values: dict[int, float] = {}  # ply -> value for X
        self.analysis: dict | None = None    # {"ply", "data"} of the current position
        self.last_search: dict | None = None
        self.token = 0
        self.paused = False
        self.thinking = False
        self._checkpoints: list[dict] = []
        self._cr_shown = None
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)
        self._build_controls()
        self._build_board()
        self._build_side()
        self.on_expert(bool(app.expert.get()))

    # ------------------------------------------------------------ layout
    def _build_controls(self) -> None:
        left = ScrollFrame(self)
        left.grid(row=0, column=0, sticky="ns", padx=(px(18), px(6)), pady=px(16))
        left.canvas.configure(width=px(260))
        body = left.body
        ttk.Label(body, text="Play", style="Page.Title.TLabel").pack(anchor="w", pady=(0, px(10)))
        box = card(body, "Game")
        box.pack(fill="x")
        self.mode = tk.StringVar(value=self.modes[0][1])
        mode = labelled(box, "Mode", lambda p: ttk.Combobox(p, textvariable=self.mode, values=[m[1] for m in self.modes],
                                                            state="readonly"))
        mode.box.pack(fill="x", pady=(0, px(6)))
        mode.bind("<<ComboboxSelected>>", lambda e: self._mode_changed())
        self.agent_a_label = ttk.Label(box, text="Agent", style="Small.TLabel")
        self.agent_a_label.pack(anchor="w")
        game = self.view.name
        self.agent_a = PlayerChoice(box, rollout=True, random=True, width=26, game=game,
                                    on_change=lambda: self._agent_changed(self.agent_a))
        self.agent_a.pack(fill="x", pady=(px(2), px(6)))
        self.agent_b_box = ttk.Frame(box)
        ttk.Label(self.agent_b_box, text=f"Agent {self.view.player(-1)}", style="Small.TLabel").pack(anchor="w")
        self.agent_b = PlayerChoice(self.agent_b_box, rollout=True, random=True, width=26, game=game,
                                    on_change=lambda: self._agent_changed(self.agent_b))
        self.agent_b.pack(fill="x", pady=(px(2), px(6)))
        row = ttk.Frame(box)
        row.pack(fill="x", pady=(0, px(6)))
        self.size_var = tk.StringVar(value=str(self.size))
        size = labelled(row, "Board size", lambda p: size_box(p, self.size_var, self.view.spec.sizes))
        size.configure(command=self.new_game)
        size.bind("<Return>", lambda e: self.new_game())
        size.box.pack(side="left", padx=(0, px(10)))
        self.sims_var = tk.StringVar(value=str(self.app.settings.get("play_sims", 400)))
        sims = labelled(row, "Simulations", lambda p: spin(p, self.sims_var, 0, 20000, 50, width=7),
                        "Search budget per move: more is stronger but slower. 0 = network only.")
        sims.box.pack(side="left")
        self.heat = tk.BooleanVar(value=bool(self.app.settings.get("show_analysis", False)))
        ttk.Checkbutton(box, text="Show what the agent thinks", variable=self.heat, command=self._heat_changed).pack(anchor="w")
        self.coords = tk.BooleanVar(value=True)
        ttk.Checkbutton(box, text="Coordinates", variable=self.coords,
                        command=lambda: self.board.set_coords(self.coords.get())).pack(anchor="w")
        buttons = ttk.Frame(box)
        buttons.pack(fill="x", pady=(px(10), 0))
        for c in range(2):
            buttons.columnconfigure(c, weight=1)
        ttk.Button(buttons, text="New game", style="Accent.TButton", command=self.new_game).grid(row=0, column=0, sticky="ew", padx=(0, px(3)))
        ttk.Button(buttons, text="Undo", command=self.undo).grid(row=0, column=1, sticky="ew", padx=(px(3), 0))
        ttk.Button(buttons, text="Hint", command=self.hint).grid(row=1, column=0, sticky="ew", padx=(0, px(3)), pady=(px(6), 0))
        ttk.Button(buttons, text="Save game", command=self.save).grid(row=1, column=1, sticky="ew", padx=(px(3), 0), pady=(px(6), 0))
        self.pause_button = ttk.Button(buttons, text="Pause", command=self._toggle_pause)
        self.pause_button.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(px(6), 0))
        self.msg = WrapLabel(box, style="Small.TLabel")
        self.msg.pack(fill="x", pady=(px(6), 0))
        rules = card(body, "Rules")
        rules.pack(fill="x", pady=(px(12), 0))
        WrapLabel(rules, style="Muted.TLabel", text=self.view.spec.rules).pack(fill="x")

    def _build_board(self) -> None:
        mid = ttk.Frame(self, style="Page.TFrame")
        mid.grid(row=0, column=1, sticky="nsew", padx=px(6), pady=px(16))
        mid.rowconfigure(1, weight=1)
        mid.columnconfigure(0, weight=1)
        self.turn = ttk.Label(mid, text="", style="Page.H2.TLabel")
        self.turn.grid(row=0, column=0, sticky="w", pady=(0, px(6)))
        self.board = self.view.board(mid, self.size, on_click=self._clicked)
        self.board.grid(row=1, column=0, sticky="nsew")
        self.eval_bar = EvalBar(mid, names=self.view.spec.players, colours=self.view.look.colours)
        self.eval_bar.grid(row=2, column=0, sticky="ew", pady=(px(8), px(6)))
        self.move_list = tk.Text(mid, height=3, wrap="word", font="TkFixedFont", **theme.text_widget_options())
        self.move_list.tag_configure("x", foreground=self.view.colour(1))
        self.move_list.tag_configure("o", foreground=self.view.colour(-1))
        self.move_list.configure(state="disabled")
        self.move_list.grid(row=3, column=0, sticky="ew")

    def _build_side(self) -> None:
        right = ScrollFrame(self)
        right.grid(row=0, column=2, sticky="ns", padx=(px(6), px(18)), pady=px(16))
        right.canvas.configure(width=px(340))
        body = right.body
        info = card(body, "Analysis")
        info.pack(fill="x", pady=(0, px(10)))
        self.info_caption = WrapLabel(info, style="Small.TLabel")
        self.info_caption.pack(fill="x")
        self.info_big = ttk.Label(info, text="", style="Big.TLabel")
        self.info_big.pack(anchor="w")
        self.info_text = WrapLabel(info, style="Muted.TLabel")
        self.info_text.pack(fill="x")
        self.top_table = ttk.Treeview(info, columns=("visits", "prior", "win"), height=6, selectmode="none")
        for cid, head, w in (("#0", "Move", 70), ("visits", "Search", 70), ("prior", "Intuition", 70), ("win", "Win %", 70)):
            self.top_table.heading(cid, text=head)
            self.top_table.column(cid, width=px(w), anchor="w" if cid == "#0" else "e", stretch=cid == "#0")
        self.top_table.pack(fill="x", pady=(px(6), 0))
        Tooltip(self.top_table, "Search: share of the simulations spent on the move. Intuition: the network's "
                                "probability before searching. Win %: the expected chance after the move.")
        self.pv = WrapLabel(info, style="Small.TLabel")
        self.pv.pack(fill="x", pady=(px(6), 0))
        chart = card(body)
        chart.pack(fill="x", pady=(0, px(10)))
        self.chart = LineChart(chart, title=self.view.chart_title(), height=160)
        self.chart.pack(fill="x")
        self.control = card(body, "Control room", "what the AI thinks while it searches")
        self.control.pack(fill="x")
        self.cr_body = ttk.Frame(self.control)
        self.cr_body.pack(fill="x")
        self._build_control_room()

    def _build_control_room(self) -> None:
        b = self.cr_body
        self.cr_note = WrapLabel(b, style="Muted.TLabel", text="Shown for the next position the AI searches.")
        self.cr_note.pack(fill="x")
        self.cr_content = ttk.Frame(b)
        boards = ttk.Frame(self.cr_content)
        boards.pack(fill="x")
        boards.columnconfigure(0, weight=1)
        boards.columnconfigure(1, weight=1)
        self.cr_prior = self.view.board(boards, coords=False, height=px(150), min_radius=4, background=theme.PANEL)
        self.cr_visits = self.view.board(boards, coords=False, height=px(150), min_radius=4, background=theme.PANEL)
        self.cr_prior.grid(row=0, column=0, sticky="ew")
        self.cr_visits.grid(row=0, column=1, sticky="ew")
        self.cr_prior_caption = ttk.Label(boards, text="Intuition: the network alone", style="Small.TLabel")
        self.cr_prior_caption.grid(row=1, column=0)
        self.cr_visits_caption = ttk.Label(boards, text="After the search", style="Small.TLabel")
        self.cr_visits_caption.grid(row=1, column=1)
        from ..widgets import Stats
        self.cr_stats = Stats(self.cr_content, columns=2)
        self.cr_stats.pack(fill="x", pady=(px(8), 0))
        self.cr_trace = LineChart(self.cr_content, title="Opinion while searching", height=130)
        self.cr_trace.pack(fill="x", pady=(px(8), 0))
        self.cr_switch = WrapLabel(self.cr_content, style="Plain.TLabel")
        self.cr_switch.pack(fill="x", pady=(px(4), 0))
        ttk.Label(self.cr_content, text="Lines it considered (search / intuition / win chance)",
                  style="Small.TLabel").pack(anchor="w", pady=(px(10), px(2)))
        self.cr_lines = ttk.Frame(self.cr_content)
        self.cr_lines.pack(fill="x")

    def on_expert(self, expert: bool) -> None:
        self.control.pack(fill="x") if expert else self.control.pack_forget()
        self._cr_shown = None
        self.render()

    # ------------------------------------------------------------ state
    def mode_key(self) -> str:
        return next((k for k, text in self.modes if text == self.mode.get()), "human-x")

    @property
    def state(self):
        return self.states[-1]

    def to_play(self) -> int:
        return self.state.to_play

    def over(self) -> bool:
        return self.state.is_terminal()

    def winner(self) -> int:
        return self.state.winner

    def push(self, action: int) -> None:
        nxt = self.state.copy()
        nxt.play(int(action))
        self.moves.append(int(action))
        self.states.append(nxt)
        self.input.reset()

    def pop(self) -> None:
        self.moves.pop()
        self.states.pop()
        self.input.reset()

    def human_colour(self) -> int:
        return {"human-x": 1, "human-o": -1, "hvh": self.to_play()}.get(self.mode_key(), 0)

    def human_turn(self) -> bool:
        return not self.over() and self.human_colour() == self.to_play()

    def agent_for(self, player: int) -> str:
        if self.mode_key() == "ava" and player == -1:
            return self.agent_b.get_spec()
        return self.agent_a.get_spec()

    def sims(self) -> int:
        return int_of(self.sims_var, 400, 0, 100000)

    # ------------------------------------------------------------ page events
    def on_show(self, agent: str | None = None, run: str | None = None, **_):
        def done(checkpoints):
            self._checkpoints = checkpoints
            for choice in (self.agent_a, self.agent_b):
                choice.set_checkpoints(checkpoints)
            want = agent or (run_checkpoint(checkpoints, run) if run else None)
            if run and not want:
                self.app.notify(f'"{run}" has no checkpoint yet: wait for its first iteration.', "warn")
            if want and self.agent_a.set_spec(want):
                self.mode.set(self.modes[0][1])
                self._mode_changed(start=False)
                self.size_var.set(str(self.agent_a.size() or self.size))
                self.new_game()
            elif not self.moves:
                if self.agent_a.size():
                    self.size_var.set(str(self.agent_a.size()))
                self.new_game()
            else:
                self.render()

        self.app.tasks.run(self.s.ws.checkpoints, done, key="play-checkpoints")

    def on_hide(self) -> None:
        if self.mode_key() == "ava":
            self.paused = True
            self.token += 1

    # ------------------------------------------------------------ game flow
    def new_game(self) -> None:
        self.token += 1
        self.size = self.view.clamp_size(self.size_var.get(), self.size)
        self.size_var.set(str(self.size))
        self.moves, self.values = [], {}
        self.states = self.view.replay([], self.size)
        self.input.reset()
        self.analysis = self.last_search = None
        self.paused = False
        self.board.set_size(self.size)
        self._sync_agents()
        self.after_move()

    def _sync_agents(self) -> None:
        choices = [self.agent_a, self.agent_b] if self.mode_key() == "ava" else [self.agent_a]
        notes = sorted({n for n in (c.fit(self.size) for c in choices) if n})
        self.msg.configure(text="; ".join(notes).capitalize() + ("." if notes else ""), foreground=theme.MUTED)

    def _mode_changed(self, start: bool = True) -> None:
        mode = self.mode_key()
        if mode == "ava":
            self.agent_b_box.pack(fill="x", after=self.agent_a)
            self.agent_a_label.configure(text=f"Agent {self.view.player(1)}")
        else:
            self.agent_b_box.pack_forget()
            self.agent_a_label.configure(text="Analysis engine" if mode == "hvh" else "Agent")
        if start:
            self._continue()

    def _agent_changed(self, choice: PlayerChoice) -> None:
        size = choice.size()
        if size and size != self.size:
            self.size_var.set(str(size))
            self.new_game()
        else:
            self._continue()

    def _continue(self) -> None:
        """Apply new settings to the running game (e.g. let two agents finish a game you started)."""
        self.token += 1
        self.paused = False
        self._sync_agents()
        self.after_move()

    def _heat_changed(self) -> None:
        if self.heat.get() and self.human_turn():
            self.after_move()
        else:
            self.render()

    def _toggle_pause(self) -> None:
        self.paused = not self.paused
        self.token += 1
        self.after_move()

    def _clicked(self, idx: int) -> None:
        if not self.human_turn():
            return
        actions = self.input.click(self.state, idx)
        if not actions:  # a piece was selected, or the cell cannot be played
            self.render()
            return
        if len(actions) > 1:  # a promotion: which piece?
            self._choose(actions)
            return
        self._play_human(actions[0])

    def _play_human(self, action: int) -> None:
        if not self.human_turn() or action not in self.state.legal_actions():
            return
        self.token += 1
        self.push(action)
        self.after_move()

    def _choose(self, actions: list[int]) -> None:
        """A menu at the pointer for moves that differ only in the piece a pawn becomes."""
        menu = tk.Menu(self, tearoff=False)
        for a in actions:
            menu.add_command(label=self.view.move_text(self.state, a), command=lambda a=a: self._play_human(a))
        x, y = self.winfo_pointerxy()
        try:
            menu.tk_popup(x, y)
        finally:
            menu.grab_release()
        self.render()

    def undo(self) -> None:
        self.token += 1
        if not self.moves:
            return
        self.pop()
        while self.mode_key() in ("human-x", "human-o") and self.moves and not self.human_turn():
            self.pop()  # the agent's reply (several moves for a checkers multi-capture)
        self.values = {k: v for k, v in self.values.items() if k <= len(self.moves)}
        self.analysis = None
        if self.mode_key() == "ava":
            self.paused = True
        self.after_move()

    def hint(self) -> None:
        if self.over():
            return

        def done(d):
            if d:
                self.heat.set(True)
                self.render()
                self.app.notify(f"Suggested move: {self.view.move_name(d['best'], self.size)}", "ok")
        self.analyse(self.agent_for(self.to_play()) or self.agent_a.get_spec(), done)

    def save(self) -> None:
        mode = self.mode_key()
        a, b = self.agent_a.label(), self.agent_b.label()
        players = {"human-x": ["you", a], "human-o": [a, "you"], "ava": [a, b]}.get(mode, ["human", "human"])
        moves, size, winner, game = list(self.moves), self.size, self.winner(), self.view.name
        self.app.tasks.run(lambda: self.s.save_game(f"{players[0]} vs {players[1]}", size, moves, winner, players,
                                                    game),
                           lambda path: self.app.notify(f"Saved to {path} (open it in Game review).", "ok"))

    def analyse(self, player: str, done) -> None:
        """Search the current position in the background; results of outdated positions are dropped."""
        if not player:
            self.msg.configure(text="Choose an agent first.", foreground=theme.WARN)
            return
        token, ply, moves, size, sims = self.token, len(self.moves), list(self.moves), self.size, self.sims()
        detail = bool(self.app.expert.get())
        self.thinking = True
        self.render()

        def finished(data):
            if token != self.token or ply != len(self.moves):
                return
            self.thinking = False
            self.analysis = self.last_search = {"ply": ply, "data": data}
            if data.get("value") is not None:
                self.values[ply] = data["value"] * data["to_play"]
            elif "value" not in data:  # the game is over: the result itself (a draw is 0)
                self.values[ply] = float(data.get("winner") or 0)
            self.msg.configure(text="")
            done(data)

        def failed(exc):
            if token == self.token:
                self.thinking = False
                self.msg.configure(text=str(exc), foreground=theme.BAD)
                self.render()

        game = self.view.name
        self.app.tasks.run(lambda: self.s.analyzer.analyse(player, size, moves, sims, None, None, None, detail, game),
                           finished, failed, key="play-analyse", heavy=True)

    def after_move(self) -> None:
        self.thinking = False
        self.render()
        if self.over():
            self.app.notify(self.view.result_text(self.winner(), len(self.moves)) + ".", "ok")
            return
        mode = self.mode_key()
        if self.human_turn():
            if self.heat.get() and self.agent_a.get_spec():
                self.analyse(self.agent_a.get_spec(), lambda d: self.render())
            return
        if mode == "hvh" or (mode == "ava" and self.paused):
            return
        token = self.token

        def play(d):
            if token != self.token or d.get("best") is None:
                return
            delay = 250 if mode == "ava" else 0

            def move():
                if token == self.token and not (mode == "ava" and self.paused):
                    self.push(int(d["best"]))
                    self.after_move()
            self.after(delay, move)

        self.analyse(self.agent_for(self.to_play()), play)

    # ------------------------------------------------------------ rendering
    def render(self) -> None:
        over, w, v = self.over(), self.winner(), self.view
        numbered = v.numbered
        current = self.analysis["data"] if self.analysis and self.analysis["ply"] == len(self.moves) else None
        heat = current is not None and self.heat.get() and current.get("visits") and not over
        self.board.render(board=self.state.board, last=self.moves[-1] if self.moves else None, winner=w,
                          clickable=self.human_turn(), to_play=self.to_play(),
                          heat=normalise(current["visits"]) if heat else None,
                          labels=[f"{round(100 * x)}" if x >= 0.03 else "" for x in current["visits"]]
                          if heat and numbered else None,
                          pv=(current.get("pv") or [])[:6] if heat else [],
                          tooltips=self._tooltips(current) if heat and numbered else None,
                          check=v.check_square(self.state), win_line=v.winning_line(self.state),
                          **self.input.decorations(self.state, self.human_turn()))
        if over:
            self.turn.configure(text=v.result_text(w, len(self.moves), self.state),
                                foreground=v.colour(w) if w else theme.TEXT)
        else:
            side = v.player(self.to_play())
            who = " (you)" if self.human_turn() else "" if self.mode_key() == "hvh" else \
                " (paused)" if self.mode_key() == "ava" and self.paused else " (agent thinking...)"
            again = len(self.states) > 1 and self.states[-2].to_play == self.to_play()
            more = "" if not again else f"  -  {v.player(-self.to_play())} has no move and passes" \
                if v.spec.passes else "  -  the same piece captures again"
            self.turn.configure(text=f"{side} to move{who}{more}" + ("  -  analysing..." if self.thinking and self.human_turn() else ""),
                                foreground=v.colour(self.to_play()))
        self.eval_bar.set(float(w) if over else self._latest_value())
        self.move_list.configure(state="normal")
        self.move_list.delete("1.0", "end")
        for text, mover in v.move_list(self.states, self.moves):
            self.move_list.insert("end", text, "x" if mover == 1 else "o")
        self.move_list.configure(state="disabled")
        self.move_list.see("end")
        pts = sorted((k, (v + 1) / 2) for k, v in self.values.items())
        self.chart.set([(f"P({v.player(1)} wins)", pts, v.colour(1))], y_min=0, y_max=1, ref=[0.5], x_label="move")
        self.pause_button.configure(text="Resume" if self.paused else "Pause",
                                    state="normal" if self.mode_key() == "ava" and not over else "disabled")
        shown, caption, at = current, "", self.state
        if shown is None and self.last_search and self.last_search["ply"] < len(self.moves) and not over:
            ply = self.last_search["ply"]
            shown, at = self.last_search["data"], self.states[ply]
            caption = f"Search before move {ply + 1} ({v.move_text(at, self.moves[ply])} was played):"
        self._render_info(shown, caption, at)
        entry = self.analysis if current is not None else self.last_search if shown is not None else None
        self._render_control_room(entry)

    def _tooltips(self, d: dict) -> list[str]:
        q = d.get("q") or []
        return [f"search {pct(v)}, intuition {pct(d['prior'][i]) if d.get('prior') else '-'}"
                + (f", win {50 * (q[i] + 1):.0f}%" if i < len(q) and q[i] is not None else "") if v > 0 else ""
                for i, v in enumerate(d["visits"])]

    def _latest_value(self) -> float | None:
        keys = [k for k in self.values if k <= len(self.moves)]
        return self.values[max(keys)] if keys else None

    def _render_info(self, d: dict | None, caption: str, state) -> None:
        self.top_table.delete(*self.top_table.get_children())
        details = bool(self.heat.get())  # no hints unless asked for: only the win probability
        if details and not self.top_table.winfo_ismapped():
            self.top_table.pack(fill="x", pady=(px(6), 0), before=self.pv)
        elif not details:
            self.top_table.pack_forget()
        if not d or d.get("value") is None:
            self.info_caption.configure(text="")
            self.info_big.configure(text="")
            self.info_text.configure(text="No analysis for this position yet.")
            self.pv.configure(text="")
            return
        side = self.view.player(d["to_play"])
        self.info_caption.configure(text=caption)
        self.info_big.configure(text=f"{50 * (d['value'] + 1):.1f}%", foreground=self.view.colour(d["to_play"]))
        speed = f", {d['seconds']:.2f} s" if d.get("seconds") else ""
        self.info_text.configure(text=f"win probability for {side} ({d.get('simulations', 0)} simulations{speed})")
        if not details:
            self.pv.configure(text='Tick "Show what the agent thinks" to see the moves it considers.')
            return
        for t in (d.get("top") or [])[:6]:
            self.top_table.insert("", "end", text=self.view.move_text(state, t["move"]),
                                  values=(pct(t["share"]), pct(t["prior"]), "-" if t["q"] is None else f"{50 * (t['q'] + 1):.1f}"))
        pv = d.get("pv") or []
        self.pv.configure(text="Expected line: " + self.view.line_text(state, pv) if pv else "")

    def _render_control_room(self, entry: dict | None) -> None:
        if not self.app.expert.get():
            return
        d = entry["data"] if entry else None
        if not d or not d.get("trace"):
            if not d:
                self._cr_shown = None
                self.cr_content.pack_forget()
                self.cr_note.pack(fill="x")
            return
        if self._cr_shown is d:
            return
        self._cr_shown = d
        self.cr_note.pack_forget()
        self.cr_content.pack(fill="x")
        n, side, view = self.size, self.view.player(d["to_play"]), self.view
        at = self.states[entry["ply"]] if entry["ply"] < len(self.states) else self.state
        base = at.board

        def move_name(m, _n):
            return view.move_text(at, m)
        for b in (self.cr_prior, self.cr_visits):
            b.set_size(n)
        self.cr_prior.render(board=base, heat=normalise(d["prior"]), to_play=d["to_play"])
        self.cr_visits.render(board=base, heat=normalise(d["visits"]), pv=[d["best"]], to_play=d["to_play"])
        self.cr_visits_caption.configure(text=f"After {d['simulations']} simulations")
        win = lambda v: f"{50 * (v + 1):.0f}%"  # noqa: E731
        sps = round(d["simulations"] / d["seconds"]) if d.get("seconds") else 0
        rollout = d.get("rollout", False)
        self.cr_prior_caption.configure(text="No network: every move alike" if rollout else "Intuition: the network alone")
        self.cr_stats.set([(f"Win chance {side}", win(d["value"])),
                           ("One random playout" if rollout else "Network alone", win(d["net_value"])),
                           ("Positions / s", f"{sps:,}"), ("Tree: nodes, depth", f"{d['tree']['nodes']}, {d['tree']['depth']}")])
        self.cr_trace.set([(f"win chance {side}", [(t["simulations"], (t["value"] + 1) / 2) for t in d["trace"]],
                            self.view.colour(d["to_play"]))],
                          y_min=0, y_max=1, ref=[0.5], x_label="simulations")
        switches = [f"{move_name(a['best'], n)} -> {move_name(b['best'], n)} after {b['simulations']}"
                    for a, b in zip(d["trace"], d["trace"][1:]) if a["best"] != b["best"]]
        self.cr_switch.configure(text="Changed its mind: " + "; ".join(switches) if switches else
                                 f"Kept {move_name(d['best'], n)} as the best move throughout the search.")
        for child in self.cr_lines.winfo_children():
            child.destroy()
        for line in d.get("lines") or []:
            row = ttk.Frame(self.cr_lines)
            row.pack(fill="x", pady=px(1))
            ttk.Label(row, text=move_name(line["move"], n), style="Bold.TLabel",
                      width=4 if self.view.numbered else 8).pack(side="left")
            bar = tk.Canvas(row, width=px(60), height=px(8), background=theme.BORDER, highlightthickness=0)
            bar.create_rectangle(0, 0, px(60) * line["share"], px(8), fill=theme.ACCENT, outline="")
            bar.pack(side="left", padx=px(4))
            ttk.Label(row, text=f"{pct(line['share'])} / {pct(line['prior'])} / {'-' if line['q'] is None else win(line['q'])}",
                      style="Small.TLabel").pack(side="left", padx=px(4))
            after = at.copy()
            try:
                after.play(line["move"])
                rest = view.line_text(after, line["line"][1:7])
            except ValueError:
                rest = ""
            ttk.Label(row, text=rest, style="Muted.TLabel").pack(side="left")
