"""Training: start or resume a run from a template, monitor it live, stop it or move it to another device."""
from __future__ import annotations

import time
import tkinter as tk
from tkinter import messagebox, ttk

from .. import theme
from ..theme import px
from ..widgets import (LineChart, LogView, ScrollFrame, Stats, Tooltip, WrapLabel, card, duration, fill_tree, fmt,
                       hours, labelled, make_tree, page_header, pct, spin)
from ..app import Page
from .common import of_game
from ...services import available_devices
from ...utils import size_text

# (key, label, section, setting, expert only, architecture: fixed once a run exists, tooltip)
FIELDS = [
    ("iterations", "Iterations", "train", "iterations", False, False,
     "Training rounds. Each round plays games, learns from them and tests the result."),
    ("board_size", "Board size", "game", "board_size", True, True, "Board size (fixed for a run)."),
    ("blocks", "Res. blocks", "model", "blocks", True, True, "Depth of the network (fixed for a run)."),
    ("channels", "Channels", "model", "channels", True, True, "Width of the network (fixed for a run)."),
    ("sims", "Simulations", "mcts", "num_simulations", True, False, "Search budget per move in self-play."),
    ("fast", "Fast sims", "mcts", "fast_simulations", True, False, "Smaller search budget of the fast moves."),
    ("games", "Games / iter", "selfplay", "games_per_iteration", True, False, "Self-play games per iteration."),
    ("workers", "Workers", "selfplay", "num_workers", True, False, "Self-play processes (-1 = automatic, 0 = in-process)."),
    ("eval", "Eval every", "eval", "every", True, False, "Evaluate every N iterations (0 = never)."),
]
CHARTS = [
    ("Loss", [("train/policy_loss", "policy"), ("train/value_loss", "value")], {}),
    ("Evaluation score", [("eval/vs_best_score", "vs previous best"), ("eval/vs_rollout_score", "vs test opponent")],
     {"y_min": 0, "y_max": 1, "ref": [0.5]}),
    ("Policy entropy / KL", [("train/policy_entropy", "entropy"), ("train/policy_kl", "KL to target")], {}),
    ("Self-play game length", [("selfplay/avg_game_length", "moves")], {}),
    ("First-player win rate", [("selfplay/first_player_winrate", "first player wins"), ("selfplay/draw_rate", "draws")],
     {"y_min": 0, "y_max": 1, "ref": [0.5]}),
    ("Self-play speed (moves / s)", [("selfplay/moves_per_sec", "moves / s")], {}),
    ("Iteration time (s)", [("iteration_seconds", "total"), ("selfplay/seconds", "self-play"), ("train/seconds", "training")], {}),
    ("Learning rate", [("train/lr", "lr")], {}),
]


class TrainingPage(Page):
    def __init__(self, app, parent):
        super().__init__(app, parent)
        self.templates: list[dict] = []
        self.selected: str | None = None
        self.detail: dict | None = None
        self._metrics_len = -1
        self._device_run = None
        self._runs: list[dict] = []
        self._disk: dict[str, dict] = {}
        self._ticks = 0
        self.columnconfigure(1, weight=1)
        self.rowconfigure(1, weight=1)
        page_header(self, "Training", f"Start, resume and monitor {self.view.title} runs. Runs keep going while the "
                    "window is closed (you are asked when you close it).").grid(row=0, column=0, columnspan=2, sticky="w",
                                                                padx=px(18), pady=(px(16), px(10)))
        left = ScrollFrame(self)
        left.grid(row=1, column=0, sticky="ns", padx=(px(18), px(6)), pady=(0, px(12)))
        left.configure(width=px(400))
        left.canvas.configure(width=px(390))
        self._build_form(left.body)
        right = ScrollFrame(self)
        right.grid(row=1, column=1, sticky="nsew", padx=(px(6), px(12)), pady=(0, px(12)))
        self._build_monitor(right.body)
        self.on_expert(bool(app.expert.get()))

    # ------------------------------------------------------------ form
    def _build_form(self, body: ttk.Frame) -> None:
        form = card(body, "Start or resume")
        form.pack(fill="x", pady=(0, px(12)))
        self.template = tk.StringVar()
        tpl = self.template_box = labelled(form, "Template", lambda p: ttk.Combobox(p, textvariable=self.template,
                                                                                    state="readonly"))
        tpl.box.pack(fill="x")
        tpl.bind("<<ComboboxSelected>>", lambda e: self._apply_template())
        self.template_info = WrapLabel(form, style="Small.TLabel")
        self.template_info.pack(fill="x", pady=(px(4), px(2)))
        ttk.Button(form, text="Template details", style="Small.TButton",
                   command=lambda: self.app.show("templates", name=self.template.get())).pack(anchor="w", pady=(0, px(8)))
        self.run_name = tk.StringVar()
        labelled(form, "Run name", lambda p: ttk.Entry(p, textvariable=self.run_name),
                 "Folder name of the run in runs/. Choose a new name, or tick Resume to continue a run.").box.pack(fill="x")
        self.resume = tk.BooleanVar()
        ttk.Checkbutton(form, text="Resume the existing run with this name", variable=self.resume,
                        command=self._sync_resume).pack(anchor="w", pady=(px(6), px(6)))
        grid = ttk.Frame(form)
        grid.pack(fill="x")
        self.vars: dict[str, tk.StringVar] = {}
        self.inputs: dict[str, ttk.Spinbox] = {}
        self.expert_boxes: list[ttk.Frame] = []
        for i, (key, label, _sec, _name, expert, _arch, tip) in enumerate(FIELDS):
            self.vars[key] = tk.StringVar()
            w = labelled(grid, label, lambda p, k=key: spin(p, self.vars[k], -1, 100000), tip)
            self.inputs[key] = w
            if expert:
                self.expert_boxes.append(w.box)
            w.box.grid(row=i // 2, column=i % 2, sticky="ew", padx=(0, px(6)), pady=px(3))
        grid.columnconfigure(0, weight=1)
        grid.columnconfigure(1, weight=1)
        self.device = tk.StringVar(value="auto")
        dev = labelled(grid, "Device", lambda p: ttk.Combobox(p, textvariable=self.device, state="readonly",
                                                              values=["auto", *available_devices()]),
                       "auto trains on the fastest device of this computer.")
        dev.box.grid(row=0, column=1, sticky="ew", padx=(0, px(6)), pady=px(3))
        self.inputs["iterations"].box.grid(row=0, column=0)
        for i, box in enumerate(self.expert_boxes):
            box.grid(row=1 + i // 2, column=i % 2)
        self.simple_note = WrapLabel(form, style="Small.TLabel",
                                     text="All other settings come from the template. Change them on the Templates page, "
                                          "or turn on Expert mode (File > Settings) to adjust them here.")
        self.simple_note.pack(fill="x", pady=(px(8), 0))
        self.overrides_box = ttk.Frame(form)
        ttk.Label(self.overrides_box, text="Extra overrides (one section.key=value per line)", style="Small.TLabel").pack(anchor="w")
        self.overrides = tk.Text(self.overrides_box, height=3, font="TkFixedFont", **theme.text_widget_options())
        self.overrides.pack(fill="x", pady=(px(2), 0))
        self.start_button = ttk.Button(form, text="Start training", style="Accent.TButton", command=self._start)
        self.start_button.pack(anchor="w", pady=(px(12), 0))

        runs = card(body, "Runs")
        runs.pack(fill="both", expand=True)
        self.runs = make_tree(runs, [("name", "Run", 150), ("state", "State", 90, "w"), ("progress", "Iterations", 80, "center")],
                              height=8)
        self.runs.frame.pack(fill="both", expand=True)
        self.runs.bind("<<TreeviewSelect>>", lambda e: self._select_from_tree())
        row = ttk.Frame(runs)
        row.pack(fill="x", pady=(px(8), 0))
        self.resume_button = ttk.Button(row, text="Resume selected", command=self._resume_selected)
        self.resume_button.pack(side="left")
        Tooltip(self.resume_button, "Fills the form to continue the selected run with more iterations.")
        clean = ttk.Button(row, text="Free space", command=self._clean)
        clean.pack(side="left", padx=(px(6), 0))
        Tooltip(clean, "Deletes what is only needed while training (replay buffer, old iteration checkpoints, "
                       "old stored games). The networks for playing, the charts and resuming keep working.")
        delete = ttk.Button(row, text="Delete", style="Danger.TButton", command=self._delete)
        delete.pack(side="left", padx=(px(6), 0))
        Tooltip(delete, "Deletes the run with its networks, games and logs.")

    def on_expert(self, expert: bool) -> None:
        for box in self.expert_boxes:
            box.grid() if expert else box.grid_remove()
        if expert:
            self.simple_note.pack_forget()
            self.overrides_box.pack(fill="x", pady=(px(8), 0), before=self.start_button)
        else:
            self.overrides_box.pack_forget()
            self.simple_note.pack(fill="x", pady=(px(8), 0), before=self.start_button)

    # ------------------------------------------------------------ monitor
    def _build_monitor(self, body: ttk.Frame) -> None:
        mon = card(body)
        mon.pack(fill="x", pady=(0, px(12)))
        head = ttk.Frame(mon)
        head.pack(fill="x")
        self.title = ttk.Label(head, text="Select a run", style="H2.TLabel")
        self.title.pack(side="left")
        bar = ttk.Frame(head)
        bar.pack(side="right")
        self.play_button = ttk.Button(bar, text="Play against it", style="Accent.TButton", command=self._play)
        self.stop_button = ttk.Button(bar, text="Stop after iteration", style="Warn.TButton", command=self._stop)
        self.kill_button = ttk.Button(bar, text="Stop now", style="Danger.TButton", command=self._kill)
        self.switch_device = tk.StringVar(value="cpu")
        self.switch_box = ttk.Combobox(bar, textvariable=self.switch_device, values=["auto", *available_devices()],
                                       state="readonly", width=6)
        self.switch_button = ttk.Button(bar, text="Switch device", command=self._switch)
        for w in (self.play_button, self.stop_button, self.kill_button, self.switch_box, self.switch_button):
            w.pack(side="left", padx=(px(6), 0))
        Tooltip(self.stop_button, "Finishes the current iteration, saves and stops.")
        Tooltip(self.kill_button, "Ends the training process and all its workers at once; resume continues from the last checkpoint.")
        Tooltip(self.switch_button, "Finishes the current iteration, then continues on the selected device "
                                    "(keep the window open until then).")
        self.status = WrapLabel(mon, style="Muted.TLabel")
        self.status.pack(fill="x", pady=(px(8), px(6)))
        self.progress = ttk.Progressbar(mon, maximum=1.0)
        self.progress.pack(fill="x", pady=(0, px(8)))
        self.stats = Stats(mon, columns=4)
        self.stats.pack(fill="x")
        self.summary = WrapLabel(mon, style="Plain.TLabel")
        self.summary.pack(fill="x", pady=(px(10), 0))

        charts = ttk.Frame(body, style="Page.TFrame")
        charts.pack(fill="x")
        charts.columnconfigure(0, weight=1)
        charts.columnconfigure(1, weight=1)
        self.charts: list[LineChart] = []
        for i, (title, _, _) in enumerate(CHARTS):
            box = card(charts)
            box.grid(row=i // 2, column=i % 2, sticky="ew", padx=(0 if i % 2 == 0 else px(6), 0 if i % 2 else px(6)),
                     pady=(0, px(12)))
            chart = LineChart(box, title=title, height=170)
            chart.pack(fill="x")
            self.charts.append(chart)
        logs = card(body, "Log")
        logs.pack(fill="both", expand=True)
        self.follow = tk.BooleanVar(value=True)
        ttk.Checkbutton(logs.head, text="follow", variable=self.follow).pack(side="right")
        self.log = LogView(logs, height=16)
        self.log.pack(fill="both", expand=True)
        self._set_buttons(running=False, done=0, can_switch=False)

    # ------------------------------------------------------------ data
    def on_show(self, template: str | None = None, run: str | None = None, **_):
        self._load_templates(template)
        if run:
            self.select(run)
        self.tick()

    def tick(self):
        s, name, game = self.s, self.selected, self.view.name

        self._ticks += 1
        disk_due = self._ticks % 8 == 1  # sizes change slowly: every ~12 s

        def load():
            out = {"runs": of_game(s.ws.runs(), game)}
            if name:
                try:
                    out["detail"] = s.run_detail(name)
                    out["log"] = s.ws.run_log(name, 300)
                    if disk_due or name not in self._disk:
                        out["disk"] = s.ws.disk_usage(name)
                except Exception as exc:  # noqa: BLE001 - the run may have been deleted
                    out["detail_error"] = str(exc)
            return out

        self.app.tasks.run(load, lambda d: self._render(d, name), key="training")

    def _load_templates(self, wanted: str | None = None) -> None:
        def done(data):
            self.templates = [t for t in of_game(data["templates"], self.view.name) if not t.get("error")]
            names = [t["name"] for t in self.templates]
            self.template_box.configure(values=names)
            prev = self.template.get()
            default = {"hex": "hex7", "checkers": "checkers6"}.get(self.view.name)
            pick = wanted if wanted in names else prev if prev in names else default if default in names else (names or [""])[0]
            self.template.set(pick)
            if pick != prev or wanted:
                self.resume.set(False)
                self._sync_resume()
                self._apply_template()
            else:
                self._template_info()
            if wanted:
                self.app.notify(f'Template "{wanted}" loaded: check the run name and press Start training.', "ok")

        self.app.tasks.run(self.s.templates.list, done, key="training-templates")

    def _current_template(self) -> dict | None:
        return next((t for t in self.templates if t["name"] == self.template.get()), None)

    def _template_info(self) -> None:
        t = self._current_template()
        if not t:
            self.template_info.configure(text="")
            return
        est = t.get("estimate") or {}
        text = (t.get("description") or "").strip()
        if est:
            text += f"\nAbout {hours(est.get('total_hours'))} on this computer ({est.get('confidence')})."
        self.template_info.configure(text=text)

    def _apply_template(self) -> None:
        t = self._current_template()
        if not t:
            return
        v = t["values"]
        for key, _l, sec, name, *_ in FIELDS:
            self.vars[key].set(str(v[sec][name]))
        self.device.set(v.get("device") or "auto")
        if not self.resume.get():
            self.run_name.set(v.get("run_name") or t["name"])
        self.overrides.delete("1.0", "end")
        self._template_info()

    def _sync_resume(self) -> None:
        state = "disabled" if self.resume.get() else "normal"
        for key, _l, _s, _n, _e, arch, _t in FIELDS:
            if arch:
                self.inputs[key].configure(state=state)

    def _start(self) -> None:
        name = self.run_name.get().strip()
        if not name:
            self.app.notify("Enter a run name.", "warn")
            return
        resume = self.resume.get()
        overrides = []
        for key, _l, sec, setting, expert, arch, _t in FIELDS:
            if resume and arch:
                continue  # the network shape of a run cannot change
            if expert and not self.app.expert.get():
                continue  # simple mode: the template decides
            value = self.vars[key].get().strip()
            if value:
                overrides.append(f"{sec}.{setting}={value}")
        overrides.append(f"device={self.device.get()}")
        if self.app.expert.get():
            overrides += [ln.strip() for ln in self.overrides.get("1.0", "end").splitlines() if ln.strip()]
        template = self.template.get() or None
        self.start_button.configure(state="disabled")

        def done(r):
            self.start_button.configure(state="normal")
            self.app.notify(f'Training "{name}" started (process {r["pid"]}).', "ok")
            self.select(name)

        def failed(exc):
            self.start_button.configure(state="normal")
            self.app.error(exc)

        self.app.tasks.run(lambda: self.s.training.start(template, name, resume, overrides), done, failed)

    def _select_from_tree(self) -> None:
        sel = self.runs.selection()
        if sel and sel[0] != self.selected:
            self.select(sel[0])

    def select(self, name: str) -> None:
        self.selected = name
        self.detail = None
        self._metrics_len = -1
        self.title.configure(text=name)
        self.log.set("")
        if self.runs.exists(name):
            self.runs.selection_set(name)
            self.runs.see(name)
        self.tick()

    def _resume_selected(self) -> None:
        sel = self.runs.selection()
        if not sel:
            self.app.notify("Select a run in the list first.", "warn")
            return
        self.run_name.set(sel[0])
        self.resume.set(True)
        self._sync_resume()
        run = next((r for r in self._runs if r["name"] == sel[0]), None)
        if run:
            self.vars["iterations"].set(str(max(run["iterations"] or 0, run["completed"] + 10)))
        self.app.notify(f'Resume "{sel[0]}": set the total number of iterations and press Start training.')

    # ------------------------------------------------------------ rendering
    def _render(self, data: dict, name: str | None) -> None:
        self._runs = data["runs"]
        fill_tree(self.runs, [(r["name"], r["name"], [r["status"].get("state", "?"), f"{r['completed']} / {r['iterations']}"],
                               [r["status"].get("state", "unknown")]) for r in self._runs])
        if name != self.selected or not name:
            return
        if "detail_error" in data:
            self.status.configure(text=data["detail_error"])
            return
        d = self.detail = data["detail"]
        if "disk" in data:
            self._disk[name] = data["disk"]
        disk = self._disk.get(name) or {}
        self.log.set("\n".join(data["log"]), follow=self.follow.get())
        st, metrics = d["status"] or {}, d["metrics"]
        last = metrics[-1] if metrics else {}
        total = d["config"]["train"]["iterations"]
        done = last["iteration"] + 1 if "iteration" in last else 0
        state = st.get("state", "unknown")
        running = state == "running"
        recent = [m["iteration_seconds"] for m in metrics[-5:] if m.get("iteration_seconds")]
        avg = sum(recent) / len(recent) if recent else None
        parts = [state.upper()]
        if running and st.get("phase"):
            since = f" for {duration(max(1, time.time() - st['phase_started']))}" if st.get("phase_started") else ""
            parts.append(f"phase: {st['phase']}{since}")
            if st["phase"] != "launching":
                parts.append(f"iteration {min(total, (st.get('iteration') or done) + 1)} of {total}")
                if avg:
                    parts.append(f"about {duration(avg * (total - done))} left")
        if running and st.get("stop_requested") and not d.get("pending_device"):
            parts.append("stops after this iteration")
        if d.get("pending_device"):
            parts.append(f"continues on {d['pending_device']} after this iteration")
        notes = {"interrupted": "The training process is gone (crashed, ended outside HexAlphaZero, or the computer "
                                "restarted). Resume to continue from the last checkpoint.",
                 "error": st.get("error") or "The run failed; see the log below.",
                 "stopped": "Stopped with 'Stop now'; resume to continue from the last checkpoint." if st.get("killed") else ""}
        if notes.get(state):
            parts.append(notes[state])
        elif st.get("error"):
            parts.append(st["error"])
        self.status.configure(text="  -  ".join(parts), foreground=theme.STATE_COLOURS.get(state, theme.MUTED))
        self.progress.configure(value=min(1.0, done / max(1, total)))
        evals = [m for m in metrics if "eval/vs_best_score" in m]
        ev = evals[-1] if evals else {}
        device = st.get("device") if running and st.get("device") else d["config"].get("device") or "auto"
        if running and st.get("selfplay_workers"):
            device += f" + {st['selfplay_workers']} CPU workers"
        self.stats.set([
            ("Iteration", f"{done} / {total}"), ("Board", f"{d['config']['game']['board_size']}x{d['config']['game']['board_size']}"),
            ("Network", f"{d['config']['model']['blocks']} x {d['config']['model']['channels']}"), ("Avg iteration", duration(avg)),
            ("Device", device), ("Policy loss", fmt(last.get("train/policy_loss"))), ("Value loss", fmt(last.get("train/value_loss"))),
            ("vs previous best", pct(ev.get("eval/vs_best_score"))), ("vs test opponent", pct(ev.get("eval/vs_rollout_score"))),
            ("Buffer", fmt(last.get("buffer/size"))), ("Moves / s", fmt(last.get("selfplay/moves_per_sec"))),
            ("Checkpoints", str(len(d["checkpoints"]))),
            ("On disk", size_text(disk.get("total"))),
        ])
        self.summary.configure(text=self._plain_summary(state, done, total, evals))
        can_switch = running and st.get("phase") != "launching" and not d.get("pending_device")
        self._set_buttons(running, done, can_switch, bool(st.get("stop_requested")))
        if name != self._device_run or not can_switch:
            self._device_run = name
            self.switch_device.set(d.get("pending_device") or (st.get("device") or d["config"].get("device") or "auto").split(":")[0])
        if len(metrics) != self._metrics_len:
            self._metrics_len = len(metrics)
            for chart, (_title, keys, opts) in zip(self.charts, CHARTS):
                series = [(label, [(m["iteration"], m[k]) for m in metrics if isinstance(m.get(k), (int, float))],
                           theme.SERIES[i]) for i, (k, label) in enumerate(keys)]
                chart.set(series, x_label="iteration", **opts)

    @staticmethod
    def _plain_summary(state: str, done: int, total: int, evals: list[dict]) -> str:
        """What the numbers mean, for people who are not into machine learning."""
        if not done:
            return ("The agent is playing its first games against itself. The first results appear after the "
                    "first iteration." if state == "running" else "")
        scored = [m["eval/vs_rollout_score"] for m in evals if m.get("eval/vs_rollout_score") is not None]
        parts = []
        if scored:
            score = scored[-1]
            verdict = ("clearly stronger than" if score >= 0.9 else "stronger than" if score >= 0.6
                       else "about as strong as" if score >= 0.4 else "still weaker than")
            parts.append(f"In its last test the agent scored {pct(score)} against a fixed search engine (Monte-Carlo "
                         f"search with random games): it is {verdict} that opponent"
                         + (f" (first test: {pct(scored[0])})." if len(scored) > 1 else "."))
        else:
            parts.append("The first strength test comes after the next evaluation.")
        if state == "finished":
            parts.append("Training is finished: press 'Play against it' to try it.")
        elif state == "running":
            parts.append(f"{total - done} of {total} iterations to go; you can already play against the current network.")
        return " ".join(parts)

    def _set_buttons(self, running: bool, done: int, can_switch: bool, stop_requested: bool = False) -> None:
        self.play_button.configure(state="normal" if done else "disabled")
        self.stop_button.configure(state="normal" if running and not stop_requested else "disabled")
        self.kill_button.configure(state="normal" if running else "disabled")
        self.switch_box.configure(state="readonly" if can_switch else "disabled")
        self.switch_button.configure(state="normal" if can_switch else "disabled")

    # ------------------------------------------------------------ actions
    def _selected_run(self) -> str | None:
        sel = self.runs.selection()
        if not sel:
            self.app.notify("Select a run in the list first.", "warn")
        return sel[0] if sel else None

    def _clean(self) -> None:
        name = self._selected_run()
        if not name:
            return

        def ask(usage):
            if not usage["freeable"]:
                self.app.notify(f'"{name}" has nothing to clean up ({size_text(usage["total"])} on disk).')
                return
            if messagebox.askyesno("Free disk space", f'Free {size_text(usage["freeable"])} of "{name}"?\n\n'
                                   "Deleted: the replay buffer, iteration checkpoints except every milestone, and "
                                   "stored games except those of the last 10 iterations. Kept: the best and latest "
                                   "network, charts, logs. Resuming works; it refills the buffer with new games first.",
                                   parent=self):
                self.app.tasks.run(lambda: self.s.ws.clean_run(name), cleaned)

        def cleaned(r):
            self._disk.pop(name, None)
            self.app.notify(f'Freed {size_text(r["freed"])} of "{name}".', "ok")
            self.tick()

        self.app.tasks.run(lambda: self.s.ws.disk_usage(name), ask)

    def _delete(self) -> None:
        name = self._selected_run()
        if not name or not messagebox.askyesno(
                "Delete run", f'Delete the run "{name}" with its networks, stored games and logs?\n\n'
                "This cannot be undone.", icon="warning", parent=self):
            return

        def deleted(r):
            self._disk.pop(name, None)
            if self.selected == name:
                self.selected = None
                self.title.configure(text="Select a run")
                self.status.configure(text="")
                self.summary.configure(text="")
                self.progress.configure(value=0)
                self.stats.set([])
                self.log.set("")
                for chart in self.charts:
                    chart.set([])
                self._set_buttons(running=False, done=0, can_switch=False)
            self.app.notify(f'Deleted "{name}" ({size_text(r["freed"])}).', "ok")
            self.tick()

        self.app.tasks.run(lambda: self.s.ws.delete_run(name), deleted)

    def _play(self) -> None:
        if self.selected:
            self.app.show("play", run=self.selected)

    def _stop(self) -> None:
        name = self.selected
        self.app.tasks.run(lambda: self.s.training.stop(name, force=False),
                           lambda r: (self.app.notify(f'"{name}" stops after the current iteration.', "ok"), self.tick()))

    def _kill(self) -> None:
        name = self.selected
        if not messagebox.askyesno("Stop now", f'End "{name}" immediately?\n\nThe current iteration is lost; resume '
                                   "continues from the last checkpoint.", parent=self):
            return
        self.app.tasks.run(lambda: self.s.training.stop(name, force=True),
                           lambda r: (self.app.notify(f'"{name}" was stopped.', "ok"), self.tick()))

    def _switch(self) -> None:
        name, device = self.selected, self.switch_device.get()
        if not messagebox.askyesno("Switch device", f'Continue "{name}" on {device}?\n\nThe run finishes its current '
                                   f"iteration, stops and resumes on {device}. Keep HexAlphaZero open until then.",
                                   parent=self):
            return
        self.app.tasks.run(lambda: self.s.training.switch_device(name, device),
                           lambda r: (self.app.notify(f'"{name}" continues on {device} after this iteration.', "ok"),
                                      self.tick()))
