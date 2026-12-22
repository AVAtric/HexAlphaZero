"""Arena: matches and round-robin tournaments between networks, with Elo ratings."""
from __future__ import annotations

import time
import tkinter as tk
from tkinter import ttk

from .. import theme
from ..theme import px
from ..widgets import BarChart, ScrollFrame, WrapLabel, card, int_of, labelled, page_header, pct, size_box, spin
from ..app import Page
from ...services import RANDOM, ROLLOUT
from .common import PlayerChoice, of_game

STATE_STYLE = {"running": "AccentBold.TLabel", "finished": "GoodBold.TLabel", "stopped": "WarnBold.TLabel",
               "error": "BadBold.TLabel"}


def elo(v) -> str:
    if v is None:
        return "-"
    if v in (float("inf"), float("-inf")):
        return "+inf" if v > 0 else "-inf"
    return "0" if round(v) == 0 else f"{v:+.0f}"


class ArenaPage(Page):
    def __init__(self, app, parent):
        super().__init__(app, parent)
        self._checkpoints: list[dict] = []
        self._job_widgets: dict[str, dict] = {}
        scroll = ScrollFrame(self)
        scroll.pack(fill="both", expand=True)
        body = scroll.body
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=1)
        page_header(body, "Arena", f"Let {self.view.title} networks play each other to measure their strength. Each pair "
                    "plays both colours; the games are saved for Game review."
                    + (" A draw counts half a point." if self.view.spec.draws else "")).grid(row=0, column=0, columnspan=2, sticky="w",
                                                                 padx=px(18), pady=(px(16), px(12)))
        self._build_match(body)
        self._build_tournament(body)
        jobs = card(body, "Jobs", "they end when HexAlphaZero is closed")
        jobs.grid(row=2, column=0, columnspan=2, sticky="ew", padx=px(18), pady=(0, px(14)))
        self.jobs = ttk.Frame(jobs)
        self.jobs.pack(fill="x")
        self.empty = ttk.Label(jobs, text="No jobs yet.", style="Muted.TLabel")

    def _build_match(self, body) -> None:
        box = card(body, "Match")
        box.grid(row=1, column=0, sticky="nsew", padx=(px(18), px(7)), pady=(0, px(14)))
        game = self.view.name
        self.a = labelled(box, "Player A", lambda p: PlayerChoice(p, rollout=True, random=True, on_change=self._fit_match,
                                                                  game=game))
        self.a.box.pack(fill="x", pady=(0, px(6)))
        self.b = labelled(box, "Player B", lambda p: PlayerChoice(p, rollout=True, random=True, on_change=self._fit_match,
                                                                  game=game))
        self.b.box.pack(fill="x", pady=(0, px(6)))
        grid = ttk.Frame(box)
        grid.pack(fill="x")
        self.m_vars = {k: tk.StringVar(value=v) for k, v in
                       (("size", str(self.view.spec.default_size)), ("games", "20"), ("sims_a", "200"), ("sims_b", "200"),
                        ("open", "2"))}
        sizes = self.view.spec.sizes
        first = self.view.player(1)
        for i, (key, label, lo, hi, step, tip) in enumerate((
                ("size", "Board size", sizes[0], sizes[-1], 1, None),
                ("games", "Games", 2, 1000, 2, f"An even number: both play {first} equally often."),
                ("sims_a", "Sims A", 0, 20000, 50, None), ("sims_b", "Sims B", 0, 20000, 50, None),
                ("open", "Random opening moves", 0, 10, 1, "Random first moves make the games differ."))):
            w = labelled(grid, label, lambda p, k=key, lo=lo, hi=hi, st=step: (
                size_box(p, self.m_vars[k], sizes, width=7) if k == "size" else spin(p, self.m_vars[k], lo, hi, st, width=7)), tip)
            w.box.grid(row=i // 3, column=i % 3, sticky="ew", padx=(0, px(8)), pady=px(3))
        row = ttk.Frame(box)
        row.pack(fill="x", pady=(px(10), 0))
        ttk.Button(row, text="Start match", style="Accent.TButton", command=self._start_match).pack(side="left")

    def _build_tournament(self, body) -> None:
        box = card(body, "Tournament", "every player against every other")
        box.grid(row=1, column=1, sticky="nsew", padx=(px(7), px(18)), pady=(0, px(14)))
        ttk.Label(box, text="Players (click to select two or more)", style="Small.TLabel").pack(anchor="w")
        frame = ttk.Frame(box)
        frame.pack(fill="x", pady=(px(2), px(6)))
        self.players = tk.Listbox(frame, selectmode="multiple", height=9, exportselection=False, activestyle="none",
                                  background=theme.PANEL_2, foreground=theme.TEXT, selectbackground=theme.ACCENT,
                                  selectforeground=theme.BG, highlightthickness=1, highlightbackground=theme.BORDER,
                                  highlightcolor=theme.ACCENT, relief="flat", borderwidth=0)
        bar = ttk.Scrollbar(frame, orient="vertical", command=self.players.yview)
        self.players.configure(yscrollcommand=bar.set)
        self.players.pack(side="left", fill="x", expand=True)
        bar.pack(side="right", fill="y")
        self.players.bind("<<ListboxSelect>>", lambda e: self._fit_tournament())
        self.player_specs: list[str] = []
        grid = ttk.Frame(box)
        grid.pack(fill="x")
        sizes = self.view.spec.sizes
        self.t_vars = {k: tk.StringVar(value=v) for k, v in (("size", str(self.view.spec.default_size)), ("games", "10"),
                                                              ("sims", "200"), ("open", "2"))}
        for i, (key, label, lo, hi, step) in enumerate((("size", "Board size", 3, 19, 1), ("games", "Games per pair", 2, 500, 2),
                                                        ("sims", "Simulations", 0, 20000, 50), ("open", "Random opening moves", 0, 10, 1))):
            w = labelled(grid, label, lambda p, k=key, lo=lo, hi=hi, st=step: (
                size_box(p, self.t_vars[k], sizes, width=7) if k == "size" else spin(p, self.t_vars[k], lo, hi, st, width=7)))
            w.box.grid(row=i // 2, column=i % 2, sticky="ew", padx=(0, px(8)), pady=px(3))
        ttk.Button(box, text="Start tournament", style="Accent.TButton", command=self._start_tournament).pack(anchor="w", pady=(px(10), 0))

    # ------------------------------------------------------------ data
    def on_show(self, **_):
        def done(checkpoints):
            self._checkpoints = checkpoints
            for choice in (self.a, self.b):
                choice.set_checkpoints(checkpoints)
            if self.b.get_spec() == self.a.get_spec():
                self.b.set_spec(ROLLOUT)
            self._fit_match()
            self._fill_players(checkpoints)
        self.app.tasks.run(self.s.ws.checkpoints, done, key="arena-checkpoints")
        self.tick()

    def _fill_players(self, checkpoints) -> None:
        chosen = set(self._selected_players())
        options = [(c["path"], f"{c['label']} ({c['board_size']}x{c['board_size']})", c["board_size"])
                   for c in of_game(checkpoints, self.view.name) if not c.get("error")] + [(ROLLOUT, "MCTS rollout", None), (RANDOM, "Random", None)]
        self._player_sizes = {spec: size for spec, _, size in options}
        self.player_specs = [spec for spec, _, _ in options]
        self.players.delete(0, "end")
        for i, (spec, text, _) in enumerate(options):
            self.players.insert("end", text)
            if spec in chosen:
                self.players.selection_set(i)

    def _selected_players(self) -> list[str]:
        return [self.player_specs[i] for i in self.players.curselection() if i < len(self.player_specs)]

    def _fit_match(self) -> None:
        size = self.a.size() or self.b.size()
        if size:
            self.m_vars["size"].set(str(size))

    def _fit_tournament(self) -> None:
        sizes = [self._player_sizes.get(k) for k in self._selected_players()]
        sizes = [s for s in sizes if s]
        if sizes:
            self.t_vars["size"].set(str(sizes[0]))

    def _start_match(self) -> None:
        v = self.m_vars
        args = (self.a.get_spec(), self.b.get_spec(), int_of(v["games"], 20, 2, 1000), int_of(v["sims_a"], 200, 0),
                int_of(v["sims_b"], 200, 0), self.view.clamp_size(v["size"].get()), int_of(v["open"], 2, 0, 10),
                int(time.time()) % 100000, self.view.name)
        self.app.tasks.run(lambda: self.s.jobs.start_match(*args),
                           lambda r: (self.app.notify("Match started.", "ok"), self.tick()))

    def _start_tournament(self) -> None:
        players = self._selected_players()
        v = self.t_vars
        args = (players, int_of(v["games"], 10, 2, 500), int_of(v["sims"], 200, 0), self.view.clamp_size(v["size"].get()),
                int_of(v["open"], 2, 0, 10), int(time.time()) % 100000, self.view.name)
        self.app.tasks.run(lambda: self.s.jobs.start_tournament(*args),
                           lambda r: (self.app.notify("Tournament started.", "ok"), self.tick()))

    def tick(self):
        game = self.view.name
        self.app.tasks.run(lambda: [j for j in self.s.jobs.list() if j["params"].get("game", "hex") == game],
                           self._render_jobs, key="arena-jobs")

    # ------------------------------------------------------------ jobs
    def _render_jobs(self, jobs: list[dict]) -> None:
        ids = [j["id"] for j in jobs]
        for jid in list(self._job_widgets):
            if jid not in ids:
                self._job_widgets.pop(jid)["frame"].destroy()
        if not jobs:
            self.empty.pack(anchor="w")
        else:
            self.empty.pack_forget()
        for j in jobs:
            w = self._job_widgets.get(j["id"]) or self._make_job(j)
            sig = repr((j["state"], j["progress"], j.get("message"), j.get("result")))
            if w["sig"] == sig:
                continue
            w["sig"] = sig
            self._update_job(w, j)

    def _make_job(self, j: dict) -> dict:
        frame = ttk.Frame(self.jobs, style="Inset.TFrame", padding=px(10))
        frame.pack(fill="x", pady=px(3))
        head = ttk.Frame(frame, style="Inset.TFrame")
        head.pack(fill="x")
        ttk.Label(head, text=f"{j['kind'].capitalize()} #{j['id']}", style="Inset.Bold.TLabel").pack(side="left")
        state = ttk.Label(head, text="")
        state.pack(side="left", padx=px(10))
        stop = ttk.Button(head, text="Stop", style="Warn.TButton", command=lambda: self._stop(j["id"]))
        review = ttk.Button(head, text="Review games", command=lambda: None)
        bar = ttk.Progressbar(frame, maximum=1.0)
        bar.pack(fill="x", pady=px(6))
        sub = WrapLabel(frame, style="Inset.Muted.TLabel")
        sub.pack(fill="x")
        result = WrapLabel(frame, style="Inset.Plain.TLabel")
        result.pack(fill="x")
        chart = BarChart(frame, background=theme.PANEL_2)
        w = {"frame": frame, "state": state, "stop": stop, "review": review, "bar": bar, "sub": sub, "result": result,
             "chart": chart, "sig": None}
        self._job_widgets[j["id"]] = w
        return w

    def _update_job(self, w: dict, j: dict) -> None:
        p, r = j["params"], j.get("result") or {}
        w["state"].configure(text=j["state"], style=STATE_STYLE.get(j["state"], "Muted.TLabel"))
        w["state"].configure(background=theme.PANEL_2)
        w["bar"].configure(value=j["progress"])
        if j["state"] == "running":
            w["stop"].pack(side="right")
        else:
            w["stop"].pack_forget()
        if r.get("file"):
            w["review"].configure(command=lambda f=r["file"]: self.app.show("review", file=f))
            w["review"].pack(side="right", padx=px(6))
        sims = lambda spec, n: "" if spec == RANDOM else f" ({n} sims)"  # noqa: E731
        first = self.view.player(1)
        if j["kind"] == "match":
            w["sub"].configure(text=f"{p['label_a']}{sims(p['a'], p['sims_a'])} vs {p['label_b']}{sims(p['b'], p['sims_b'])}, "
                                    f"{p['size']}x{p['size']}, {p['games']} games")
            if r.get("games"):
                draws = f" - {r['draws']} draws" if r.get("draws") else ""
                w["result"].configure(text=f"{r['wins']} - {r['losses']}{draws}   score {pct(r['score'])}   "
                                           f"Elo difference {elo(r['elo'])} "
                                           f"(95% range {elo(r['elo_low'])} to {elo(r['elo_high'])})   "
                                           f"A won {r['wins_as_first']} of {r['games_as_first']} games as {first}")
        else:
            w["sub"].configure(text=f"{len(p['labels'])} players, {p['games_per_pair']} games per pair, {p['sims']} sims"
                                    + (f" - now: {j['message']}" if j.get("message") else ""))
            if r.get("ratings"):
                w["chart"].pack(fill="x", pady=(px(6), 0))
                w["chart"].set([(x["player"], x["elo"]) for x in r["ratings"]])
        if j["state"] == "error":
            w["result"].configure(text=j.get("message") or "failed", foreground=theme.BAD)

    def _stop(self, job_id: str) -> None:
        self.app.tasks.run(lambda: self.s.jobs.stop(job_id), lambda r: self.tick())
