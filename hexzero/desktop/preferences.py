"""The Settings dialog: options of the whole application (stored per user) and of the open project."""
from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk

from ..services import ServiceError, available_devices
from ..utils import size_text
from . import theme
from .theme import px
from .widgets import Tooltip, int_of

ON_CLOSE = [("ask", "Ask me"), ("keep", "Keep training in the background"),
            ("stop", "Stop after the current iteration"), ("kill", "Stop at once")]
TEXT_SIZES = [("small", "Small"), ("normal", "Normal"), ("large", "Large"), ("larger", "Larger")]


class PreferencesDialog(tk.Toplevel):
    def __init__(self, app):
        super().__init__(app.tk, background=theme.PANEL)
        self.app = app
        st = app.settings
        self.title("Settings")
        self.transient(app.tk)
        self.resizable(False, False)
        body = ttk.Frame(self, padding=px(18))
        body.pack(fill="both", expand=True)

        def section(text: str) -> ttk.Frame:
            ttk.Label(body, text=text.upper(), style="Small.TLabel", font="HexLabel").pack(anchor="w", pady=(px(12), px(4)))
            frame = ttk.Frame(body)
            frame.pack(fill="x")
            frame.columnconfigure(1, weight=1)
            return frame

        def row(frame: ttk.Frame, r: int, label: str, widget: tk.Widget, tip: str | None = None) -> None:
            lab = ttk.Label(frame, text=label)
            lab.grid(row=r, column=0, sticky="w", padx=(0, px(14)), pady=px(3))
            widget.grid(row=r, column=1, sticky="w", pady=px(3))
            if tip:
                Tooltip(lab, tip)
                Tooltip(widget, tip)

        look = section("General")
        self.text_size = tk.StringVar(value=dict(TEXT_SIZES).get(st.get("text_size", "normal"), "Normal"))
        row(look, 0, "Text size", ttk.Combobox(look, textvariable=self.text_size, values=[t for _, t in TEXT_SIZES],
                                               state="readonly", width=12), "Takes effect when HexAlphaZero starts again.")
        self.expert = tk.BooleanVar(value=bool(app.expert.get()))
        row(look, 1, "Expert mode", ttk.Checkbutton(look, text="every training setting and the control room",
                                                    variable=self.expert),
            "Shows every training setting and, on the Play page, the control room: how the AI decides.")

        play = section("Play and analysis")
        self.device = tk.StringVar(value=app.device.get())
        row(play, 0, "Device", ttk.Combobox(play, textvariable=self.device, values=available_devices(), state="readonly",
                                            width=12), "Where Play, Game review, Analysis and Arena run their networks. cpu has the lowest "
                                            "latency for small networks.")
        self.sims = tk.StringVar(value=str(st.get("play_sims", 400)))
        row(play, 1, "Simulations", ttk.Spinbox(play, textvariable=self.sims, from_=0, to=20000, increment=50, width=8),
            "Search budget per move of the agent on the Play page: more is stronger but slower.")
        self.analysis = tk.BooleanVar(value=bool(st.get("show_analysis", False)))
        row(play, 2, "Analysis", ttk.Checkbutton(play, text="show what the agent thinks on the board",
                                                 variable=self.analysis))

        train = section("Training")
        self.on_close = tk.StringVar(value=dict(ON_CLOSE).get(st.get("on_close", "ask"), "Ask me"))
        row(train, 0, "When I close the window", ttk.Combobox(train, textvariable=self.on_close, state="readonly",
                                                              values=[t for _, t in ON_CLOSE], width=32),
            "What happens to training runs that are running when HexAlphaZero is closed.")
        self.adapt = tk.BooleanVar(value=True)
        row(train, 1, "Learning", ttk.Checkbutton(train, text="improve adaptive templates automatically",
                                                  variable=self.adapt),
            "The software changes values of adaptive templates when its evidence is certain. Every change is "
            "logged on the Templates page and can be reverted. This setting belongs to the project folder.")

        disk = section("Disk space")
        self.disk_text = ttk.Label(disk, text="Measuring...", style="Muted.TLabel")
        self.disk_text.grid(row=0, column=0, columnspan=2, sticky="w")
        self.clean_button = ttk.Button(disk, text="Free space of all runs that are not training", command=self._clean,
                                       state="disabled")
        self.clean_button.grid(row=1, column=0, columnspan=2, sticky="w", pady=(px(6), 0))
        Tooltip(self.clean_button, "Deletes replay buffers, old iteration checkpoints (milestones stay) and old "
                                   "stored games. The best and latest networks, charts and logs stay; resuming works.")

        buttons = ttk.Frame(body)
        buttons.pack(fill="x", pady=(px(18), 0))
        ttk.Button(buttons, text="Save", style="Accent.TButton", command=self._save).pack(side="right")
        ttk.Button(buttons, text="Cancel", command=self.destroy).pack(side="right", padx=px(6))
        self.bind("<Escape>", lambda e: self.destroy())
        self.bind("<Return>", lambda e: self._save())

        app.tasks.run(app.services.templates.learning_state,
                      lambda ls: self.winfo_exists() and self.adapt.set(bool((ls.get("settings") or {}).get("auto_adapt", True))))
        self._measure()
        self.update_idletasks()
        x = app.tk.winfo_rootx() + (app.tk.winfo_width() - self.winfo_width()) // 2
        y = app.tk.winfo_rooty() + (app.tk.winfo_height() - self.winfo_height()) // 3
        self.geometry(f"+{max(0, x)}+{max(0, y)}")
        self.grab_set()

    def _measure(self) -> None:
        ws = self.app.services.ws

        def measure():
            total = freeable = 0
            for r in ws.runs():
                u = ws.disk_usage(r["name"])
                total += u["total"]
                if r["status"].get("state") not in ("running", "active"):
                    freeable += u["freeable"]
            return total, freeable

        def show(result):
            if not self.winfo_exists():
                return
            total, freeable = result
            self.disk_text.configure(text=f"The training runs of this project use {size_text(total)}; "
                                          f"{size_text(freeable)} can be freed without losing a network.")
            self.clean_button.configure(state="normal" if freeable else "disabled")

        self.app.tasks.run(measure, show)

    def _clean(self) -> None:
        ws = self.app.services.ws
        if not messagebox.askyesno("Free disk space", "Free the space of every run that is not training?\n\n"
                                   "The networks for playing, the charts and the logs are kept.", parent=self):
            return

        def clean():
            freed = 0
            for r in ws.runs():
                if r["status"].get("state") not in ("running", "active"):
                    try:
                        freed += ws.clean_run(r["name"])["freed"]
                    except ServiceError:  # started training in the meantime
                        pass
            return freed

        def done(freed):
            self.app.notify(f"Freed {size_text(freed)}.", "ok")
            if self.winfo_exists():
                self._measure()

        self.clean_button.configure(state="disabled")
        self.app.tasks.run(clean, done)

    def _save(self) -> None:
        app, st = self.app, self.app.settings
        size = next(k for k, t in TEXT_SIZES if t == self.text_size.get())
        restart = size != st.get("text_size", "normal")
        st.set("text_size", size)
        st.set("on_close", next(k for k, t in ON_CLOSE if t == self.on_close.get()))
        st.set("play_sims", int_of(self.sims, 400, 0, 100000))
        st.set("show_analysis", bool(self.analysis.get()))
        play = app.pages.get("play")
        if play is not None:  # the open Play page follows at once
            play.sims_var.set(str(st.get("play_sims")))
            if bool(play.heat.get()) != bool(self.analysis.get()):
                play.heat.set(bool(self.analysis.get()))
                play._heat_changed()
        if bool(self.expert.get()) != bool(app.expert.get()):
            app.expert.set(bool(self.expert.get()))
            app._expert_changed()
        if self.device.get() != app.device.get():
            app.device.set(self.device.get())
            app._device_changed()
        adapt = bool(self.adapt.get())
        app.tasks.run(lambda: app.services.templates.set_settings(adapt))
        self.destroy()
        app.notify("Settings saved." + (" The new text size applies when HexAlphaZero starts again." if restart else ""),
                   "ok")
