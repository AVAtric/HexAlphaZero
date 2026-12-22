"""Overview: getting-started guide, training runs, background jobs and networks."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from .. import theme
from ..theme import px
from ..widgets import ScrollFrame, WrapLabel, card, fill_tree, fmt, make_tree, page_header, pct, time_ago
from ..app import Page
from .common import of_game


def run_state(run: dict) -> str:
    return run["status"].get("state", "unknown")


class OverviewPage(Page):
    def __init__(self, app, parent):
        super().__init__(app, parent)
        scroll = ScrollFrame(self)
        scroll.pack(fill="both", expand=True)
        body = scroll.body
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=1)
        pad = {"padx": px(18), "pady": (0, px(14))}
        page_header(body, "Overview", f"{self.view.title}: training runs, background jobs and the networks of this "
                    "project. The game is chosen at the top left."
                    ).grid(row=0, column=0, columnspan=2, sticky="w", padx=px(18), pady=(px(16), px(12)))

        self.guide = card(body, f"Your own {self.view.title} agent in three steps")
        self.guide.grid(row=1, column=0, columnspan=2, sticky="ew", **pad)
        ttk.Button(self.guide.head, text="Hide", style="Small.TButton", command=self._hide_guide).pack(side="right")
        self.steps = ttk.Frame(self.guide)
        self.steps.pack(fill="x")
        for c in range(3):
            self.steps.columnconfigure(c, weight=1, uniform="step")
        self.show_guide = ttk.Button(body, text="Show the getting-started guide", style="Small.TButton",
                                     command=lambda: self._set_guide(True))
        self.show_guide.grid(row=1, column=0, sticky="w", **pad)

        runs = card(body, "Training runs", "double-click to open")
        runs.grid(row=2, column=0, sticky="nsew", padx=(px(18), px(7)), pady=(0, px(14)))
        self.runs = make_tree(runs, [("name", "Run", 150), ("board", "Board", 60, "center"),
                                     ("progress", "Iterations", 90, "center"), ("state", "State", 120, "w"),
                                     ("rollout", "vs test opponent", 120, "center"), ("updated", "Updated", 100, "e")],
                              height=7)
        self.runs.frame.pack(fill="both", expand=True)
        self.runs.bind("<Double-1>", lambda e: self._open_run())

        jobs = card(body, "Matches and tournaments")
        jobs.grid(row=2, column=1, sticky="nsew", padx=(px(7), px(18)), pady=(0, px(14)))
        self.jobs = make_tree(jobs, [("job", "Job", 220), ("state", "State", 90, "w"), ("progress", "Progress", 80, "center")],
                              height=7)
        self.jobs.frame.pack(fill="both", expand=True)
        self.jobs.bind("<Double-1>", lambda e: self.app.show("arena"))

        nets = card(body, "Networks", "trained checkpoints and the pretrained network")
        nets.grid(row=3, column=0, columnspan=2, sticky="nsew", **pad)
        self.nets = make_tree(nets, [("label", "Network", 260), ("board", "Board", 70, "center"),
                                     ("iteration", "Iteration", 80, "center"), ("model", "Blocks x channels", 130, "center"),
                                     ("saved", "Saved", 110, "e")], height=8)
        self.nets.frame.pack(fill="both", expand=True)
        self.nets.bind("<Double-1>", lambda e: self._play())
        row = ttk.Frame(nets)
        row.pack(fill="x", pady=(px(8), 0))
        ttk.Button(row, text="Play against the selected network", command=self._play).pack(side="left")
        ttk.Button(row, text="Analyse it", command=lambda: self._play("analysis")).pack(side="left", padx=px(6))
        self._data: dict = {}
        self._guide_signature: tuple | None = None
        self._user_templates: list[dict] = []

    # ------------------------------------------------------------ data
    def on_show(self, guide: bool = False, **_):
        if guide:
            self._set_guide(True)
        self._set_guide(not self.app.settings.get("guide_hidden", False))
        self.tick(full=True)

    def tick(self, full: bool = False):
        s = self.s

        def load():
            game = self.view.name
            data = {"runs": of_game(s.ws.runs(), game),
                    "jobs": of_game(s.jobs.list(), game)}
            if full or "checkpoints" not in self._data:
                data["checkpoints"] = of_game(s.ws.checkpoints(), game)
                data["templates"] = [t for t in of_game(s.templates.store.list(), game)
                                     if not t.get("base") and not t.get("legacy") and not t.get("error")]
            return data

        self.app.tasks.run(load, self._render, key="overview")

    def _render(self, data: dict) -> None:
        self._data.update(data)
        if "templates" in data:
            self._user_templates = sorted(data["templates"], key=lambda t: t.get("modified") or 0, reverse=True)
        rows = []
        for r in self._data["runs"]:
            st, ev = run_state(r), r.get("last_eval") or {}
            phase = r["status"].get("phase")
            rows.append((r["name"], r["name"], [f"{r['board_size']}x{r['board_size']}", f"{r['completed']} / {r['iterations']}",
                                                st + (f" ({phase})" if phase and st == "running" else ""),
                                                pct(ev.get("eval/vs_rollout_score")), time_ago(r["status"].get("updated") or r["modified"])],
                         [st]))
        fill_tree(self.runs, rows)
        fill_tree(self.jobs, [(j["id"], self._job_text(j), [j["state"], pct(j["progress"])], [j["state"]])
                              for j in self._data["jobs"][:12]])
        if "checkpoints" in data:
            fill_tree(self.nets, [(c["path"], c["label"], [f"{c.get('board_size') or '-'}x{c.get('board_size') or '-'}",
                                                           fmt(c.get("iteration")),
                                                           f"{c['model']['blocks']} x {c['model']['channels']}" if c.get("model") else "-",
                                                           time_ago(c["modified"])],
                                   ["muted"] if c.get("error") else [])
                                  for c in self._data["checkpoints"]])
        self._render_guide()

    @staticmethod
    def _job_text(j: dict) -> str:
        p = j["params"]
        return f"{p['label_a']} vs {p['label_b']}" if j["kind"] == "match" else f"Tournament, {len(p['labels'])} players"

    # ------------------------------------------------------------ guide
    def _hide_guide(self) -> None:
        self._set_guide(False)
        self.app.notify("Guide hidden. The button at the top of the Overview, or Help > Getting started, shows it again.")

    def _set_guide(self, visible: bool) -> None:
        self.app.settings.set("guide_hidden", not visible)
        if visible:
            self.guide.grid()
            self.show_guide.grid_remove()
            self._render_guide()
        else:
            self.guide.grid_remove()
            self.show_guide.grid()

    def _render_guide(self) -> None:
        if not self.guide.winfo_ismapped() and self.app.settings.get("guide_hidden", False):
            return
        runs = self._data.get("runs", [])
        trained = sorted((r for r in runs if r["completed"] > 0),
                         key=lambda r: r["status"].get("updated") or r["modified"], reverse=True)
        running = next((r for r in runs if run_state(r) == "running"), None)
        newest = self._user_templates[0]["name"] if self._user_templates else None
        steps = [
            (bool(self._user_templates), "Plan your agent",
             "Answer four questions: goal, board size, how long the computer may train and which device. The wizard "
             "chooses every setting, explains it and estimates the training time on this computer."
             + (f"\nYour newest template: {newest}" if newest else ""),
             "Open the wizard", lambda: self.app.show("templates", wizard=True)),
            (bool(trained) and not running, "Train it",
             f"{running['name']} is training: iteration {running['completed']} of {running['iterations']}. It keeps "
             "running when HexAlphaZero is closed (you are asked)." if running else
             "Start the training. It runs in the background and can be stopped and resumed at any time.",
             "Watch the training" if running else "Go to Training",
             (lambda r=running: self.app.show("training", run=r["name"])) if running
             else (lambda t=newest: self.app.show("training", template=t))),
            (False, "Play against it",
             f"Your agent {trained[0]['name']} is ready" + (" (and still improving)." if running and running["name"] == trained[0]["name"] else ".")
             + " Play against it, or let it play other networks in the Arena." if trained else
             "As soon as the first training iteration is done you can play against your agent. Until then, try "
             + ("the pretrained network." if any(c["path"].startswith("pretrained/")
                                                 for c in self._data.get("checkpoints", []))
                else "the MCTS with random rollouts."),
             "Play", (lambda r=trained[0]["name"]: self.app.show("play", run=r)) if trained else (lambda: self.app.show("play"))),
        ]
        current = next((i for i, st in enumerate(steps) if not st[0]), 2)
        signature = (current, *((done, title, text, button) for done, title, text, button, _ in steps))
        if signature == self._guide_signature:
            return  # unchanged: rebuilding it every refresh would make the page flicker
        self._guide_signature = signature
        for child in self.steps.winfo_children():
            child.destroy()
        for i, (done, title, text, button, action) in enumerate(steps):
            box = ttk.Frame(self.steps, style="Inset.TFrame", padding=px(12))
            box.grid(row=0, column=i, sticky="nsew", padx=px(4))
            head = ttk.Frame(box, style="Inset.TFrame")
            head.pack(fill="x")
            mark = tk.Label(head, text="✓" if done else str(i + 1), width=2, font="HexBold",
                            background=theme.GOOD if done else (theme.ACCENT if i == current else theme.BORDER),
                            foreground=theme.BG if done or i == current else theme.TEXT)
            mark.pack(side="left")
            ttk.Label(head, text="  " + title, style="Inset.Bold.TLabel").pack(side="left")
            WrapLabel(box, text=text, style="Inset.Muted.TLabel").pack(fill="x", pady=(px(6), px(10)))
            ttk.Button(box, text=button, style="Accent.TButton" if i == current else "TButton",
                       command=action).pack(anchor="w")

    # ------------------------------------------------------------ actions
    def _open_run(self) -> None:
        sel = self.runs.selection()
        if sel:
            self.app.show("training", run=sel[0])

    def _play(self, page: str = "play") -> None:
        sel = self.nets.selection()
        if not sel:
            self.app.notify("Select a network in the list first.", "warn")
            return
        self.app.show(page, agent=sel[0])
