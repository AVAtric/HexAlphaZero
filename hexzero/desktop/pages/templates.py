"""Templates: the wizard, the editor (form and TOML), estimates, checks and what the software learned."""
from __future__ import annotations

import copy
import re
import time
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk
from typing import Any

from .. import theme
from ..theme import px
from ..widgets import ScrollFrame, SplitBar, Stats, Tooltip, WrapLabel, card, duration, fill_tree, hours, make_tree, page_header
from ..app import Page
from .common import of_game
from ...services import available_devices

CHECKERS_SIZE_TEXT = {
    6: "Small board, two rows of men each. Sound play within about an hour on a CPU.",
    8: "The standard board. Learns steadily over many hours; a GPU helps.",
    10: "Large board, four rows of men each. GPU and days of training.",
}
DEFAULT_TEMPLATE = {"hex": "hex7", "checkers": "checkers6"}
SIZE_TEXT = {
    5: "Learned in minutes; good to see AlphaZero work end to end.",
    7: "Recommended start. Strong play within an hour or two on a modern CPU or Mac.",
    9: "Much deeper game. Needs a GPU or a long time on a CPU (many hours).",
    11: "Classic tournament size. GPU and a day or more.",
    13: "Very demanding: a strong GPU and several days.",
}
GOAL_TEXT = {
    "test": "Runs a few tiny iterations. Use it to check that your installation and computer work.",
    "casual": "A smaller network that learns quickly. Good for a first real agent.",
    "strong": "The full network for the board size. Uses all the time you give it.",
}
HOUR_PRESETS = [(0.25, "15 min"), (1, "1 h"), (2, "2 h"), (4, "4 h"), (8, "8 h"), (24, "1 day"), (72, "3 days")]
SEVERITY_COLOURS = {"error": theme.BAD, "warning": theme.WARN, "learned": theme.GOOD, "info": theme.ACCENT}


def getv(values: dict, key: str) -> Any:
    v: Any = values
    for part in key.split("."):
        if not isinstance(v, dict):
            return None
        v = v.get(part)
    return v


def setv(values: dict, key: str, value: Any) -> None:
    parts = key.split(".")
    for part in parts[:-1]:
        values = values.setdefault(part, {})
    values[parts[-1]] = value


def show(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return f"{v:,}"
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def fix_text(fix: dict | None) -> str:
    return ", ".join(f"{k} = {show(v)}" for k, v in (fix or {}).items())


def clear(frame: tk.Misc) -> None:
    for child in frame.winfo_children():
        child.destroy()


def estimate_block(parent: tk.Misc, e: dict | None) -> None:
    """Expected time on this computer: tiles, split bar and notes."""
    if not e:
        return
    stats = Stats(parent, columns=4)
    stats.pack(fill="x")
    rng = e.get("range_hours") or [None, None]
    stats.set([("Per iteration", duration(e.get("iteration_s"))), ("Total", hours(e.get("total_hours"))),
               ("Likely range", f"{hours(rng[0])} - {hours(rng[1])}"), ("Basis", str(e.get("confidence", "-"))),
               ("Samples / iteration", f"{round(e.get('samples_per_iteration') or 0):,}"),
               ("Training steps", f"{e.get('steps_per_iteration') or 0:,}"),
               ("Self-play", f"{e['workers']} CPU workers" if e.get("workers") else f"in-process ({e.get('device')})"),
               ("Training device", str(e.get("device", "-")))])
    bar = SplitBar(parent)
    bar.pack(fill="x")
    bar.set([("self-play", e.get("selfplay_s") or 0, theme.O_COLOUR), ("training", e.get("train_s") or 0, theme.X_COLOUR),
             ("evaluation", e.get("eval_amortised_s") or 0, theme.WARN), ("overhead", e.get("overhead_s") or 0, theme.MUTED)])
    for note in e.get("notes") or []:
        WrapLabel(parent, text=note, style="Small.TLabel").pack(fill="x", pady=(px(4), 0))


def checks_block(parent: tk.Misc, checks: list[dict] | None, on_apply=None) -> None:
    if not checks:
        ttk.Label(parent, text="No problems found.", style="Muted.TLabel").pack(anchor="w")
        return
    for c in checks:
        row = ttk.Frame(parent, style="Inset.TFrame", padding=(px(10), px(6)))
        row.pack(fill="x", pady=px(2))
        sev = c.get("severity", "info")
        label = f"learned ({c.get('source')})" if sev == "learned" else sev
        tk.Label(row, text=label, background=theme.PANEL_2, foreground=SEVERITY_COLOURS.get(sev, theme.MUTED),
                 font="HexLabel").pack(side="left", anchor="n", padx=(0, px(10)))
        text = ttk.Frame(row, style="Inset.TFrame")
        text.pack(side="left", fill="x", expand=True)
        WrapLabel(text, text=c.get("message", ""), style="Inset.Plain.TLabel").pack(fill="x")
        if c.get("fix"):
            ttk.Label(text, text="suggested: " + fix_text(c["fix"]), style="Inset.Small.TLabel").pack(anchor="w")
            if on_apply:
                ttk.Button(row, text="Apply", style="Small.TButton", command=lambda c=c: on_apply(c)).pack(side="right")


class TemplatesPage(Page):
    def __init__(self, app, parent):
        super().__init__(app, parent)
        self.items: list[dict] = []
        self.selected: str | None = None
        self.mode = "detail"  # detail | editor | wizard
        self.schema: dict | None = None
        self.learning: dict | None = None
        self.editor: dict | None = None
        self.wiz: dict | None = None
        self._live_job = None
        self._signature = None
        self.columnconfigure(1, weight=1)
        self.rowconfigure(1, weight=1)
        page_header(self, "Templates", "A template holds every setting of a training run. The wizard creates one from four "
                    "questions; the software learns from your runs and improves its estimates."
                    ).grid(row=0, column=0, columnspan=2, sticky="w", padx=px(18), pady=(px(16), px(10)))
        left = ttk.Frame(self, style="Page.TFrame")
        left.grid(row=1, column=0, sticky="ns", padx=(px(18), px(6)), pady=(0, px(12)))
        buttons = ttk.Frame(left, style="Page.TFrame")
        buttons.pack(fill="x", pady=(0, px(8)))
        ttk.Button(buttons, text="Wizard", style="Accent.TButton", command=self.open_wizard).pack(side="left")
        ttk.Button(buttons, text="New template", command=self._new).pack(side="left", padx=px(6))
        box = card(left)
        box.pack(fill="both", expand=True)
        self.tree = make_tree(box, [("name", "Template", 170), ("kind", "Kind", 70, "w"), ("time", "Est. time", 80, "e")],
                              height=18)
        self.tree.frame.pack(fill="both", expand=True)
        self.tree.bind("<<TreeviewSelect>>", lambda e: self._tree_selected())
        self.tabs = ttk.Notebook(self)
        self.tabs.grid(row=1, column=1, sticky="nsew", padx=(px(6), px(18)), pady=(0, px(12)))
        self.main_scroll = ScrollFrame(self.tabs)
        self.learn_scroll = ScrollFrame(self.tabs)
        self.tabs.add(self.main_scroll, text="Template")
        self.tabs.add(self.learn_scroll, text="What the software learned")
        self.main = self.main_scroll.body
        self._build_learning(self.learn_scroll.body)

    # ------------------------------------------------------------ data
    def on_show(self, name: str | None = None, wizard: bool = False, **_):
        if name:
            self.selected, self.mode, self.editor, self.wiz = name, "detail", None, None
            self.tabs.select(0)
        self._load(then_wizard=wizard)

    def tick(self):
        if self.mode == "detail" and int(time.time()) % 15 < 2:  # templates change rarely: every ~15 s
            self._load()

    def _load(self, then_wizard: bool = False) -> None:
        s = self.s
        self._want_wizard = getattr(self, "_want_wizard", False) or then_wizard

        def load():
            out = {"list": s.templates.list(), "learning": s.templates.learning_state()}
            if self.schema is None:
                out["schema"] = s.templates.schema()
            return out

        def done(d):
            if "schema" in d:
                self.schema = d["schema"]
            self.items = of_game(d["list"]["templates"], self.view.name)
            self.learning = d["learning"]
            for c in d["list"].get("adapted_now", []) + d["learning"].get("adapted_now", []):
                self.app.notify(f"Template {c['template']} adapted: {fix_text(c['after'])}", "ok")
            self._render_list()
            self._render_learning()
            if self._want_wizard:
                self._want_wizard = False
                self.open_wizard()
            elif self.mode == "detail":
                sig = repr(self.current())
                if sig != self._signature:
                    first = self._signature is None
                    self._signature = sig
                    self._render_detail(keep_scroll=not first)

        self.app.tasks.run(load, done, key="templates")

    def current(self) -> dict | None:
        return next((t for t in self.items if t["name"] == self.selected), None)

    def unique_name(self, base: str) -> str:
        clean = re.sub(r"[^A-Za-z0-9_-]", "-", str(base)).lstrip("-_")[:34] or "template"
        name, i = clean, 2
        while any(t["name"] == name for t in self.items):
            name, i = f"{clean}-{i}", i + 1
        return name

    def _render_list(self) -> None:
        rows = []
        for t in self.items:
            kind = "error" if t.get("error") else "base" if t["base"] else "old" if t.get("legacy") else "own"
            est = (t.get("estimate") or {}).get("total_hours")
            rows.append((t["name"], t["name"], [kind, hours(est) if est else "-"],
                         ["error"] if t.get("error") else ["muted"] if t["base"] else []))
        fill_tree(self.tree, rows)
        if self.selected is None and self.items:
            self.selected = next((t["name"] for t in self.items if t["name"] == DEFAULT_TEMPLATE.get(self.view.name)),
                                 self.items[0]["name"])
        if self.selected and self.tree.exists(self.selected) and self.tree.selection() != (self.selected,):
            self.tree.selection_set(self.selected)
            self.tree.see(self.selected)

    def _discard_ok(self) -> bool:
        return self.mode == "detail" or messagebox.askyesno("Discard changes", "Discard the unsaved template?", parent=self)

    def _tree_selected(self) -> None:
        sel = self.tree.selection()
        if not sel or sel[0] == self.selected:  # also the echo of a programmatic selection
            return
        if not self._discard_ok():
            self.tree.selection_set(self.selected) if self.selected and self.tree.exists(self.selected) else None
            return
        self.selected, self.mode, self.editor, self.wiz = sel[0], "detail", None, None
        self.tabs.select(0)
        self._signature = repr(self.current())
        self._render_detail()

    # ------------------------------------------------------------ detail
    def _render_detail(self, keep_scroll: bool = False) -> None:
        """Show the selected template; a refresh (new estimate while training runs) keeps the scroll position."""
        pos = self.main_scroll.canvas.yview()[0]
        clear(self.main)
        if keep_scroll:
            self.after_idle(lambda: self.main_scroll.canvas.yview_moveto(pos))
        else:
            self.main_scroll.to_top()
        t = self.current()
        if not t:
            ttk.Label(self.main, text="Select a template or create a new one.", style="Page.Muted.TLabel").pack(padx=px(12), pady=px(12))
            return
        head = card(self.main)
        head.pack(fill="x", pady=(0, px(10)))
        row = ttk.Frame(head)
        row.pack(fill="x")
        ttk.Label(row, text=t["name"], style="Title.TLabel").pack(side="left")
        bar = ttk.Frame(row)
        bar.pack(side="right")
        in_use = t.get("in_use_by") or []
        if not t.get("error"):
            ttk.Button(bar, text="Train with this template", style="Accent.TButton",
                       command=lambda: self.app.show("training", template=t["name"])).pack(side="left", padx=px(3))
            if not t.get("read_only"):
                ttk.Button(bar, text="Edit", command=lambda: self.open_editor(t, False)).pack(side="left", padx=px(3))
            ttk.Button(bar, text="Copy", command=lambda: self._copy(t)).pack(side="left", padx=px(3))
        delete = ttk.Button(bar, text="Delete", style="Danger.TButton", command=lambda: self._delete(t),
                            state="normal" if t.get("deletable") else "disabled")
        delete.pack(side="left", padx=px(3))
        Tooltip(delete, "base templates cannot be deleted" if t["base"] else
                f"in use by {', '.join(in_use)}" if in_use else "delete this template")
        tags = [x for x, on in (("base", t["base"]), ("adaptive", t.get("adaptive")), ("old configs/ folder", t.get("legacy")),
                                ("in use", in_use)) if on]
        if tags:
            ttk.Label(head, text="  ".join(f"[{x}]" for x in tags), style="Accent.TLabel").pack(anchor="w", pady=(px(4), 0))
        if t.get("description"):
            WrapLabel(head, text=t["description"], style="Plain.TLabel").pack(fill="x", pady=(px(6), 0))
        notes = []
        if t.get("read_only"):
            notes.append("Base template: read-only so it stays a reliable reference. Copy it to change values."
                         if t["base"] else "In the old configs/ folder: copy it to edit it.")
        if in_use:
            notes.append(f"Used by the running run(s) {', '.join(in_use)}: it cannot be deleted or adapted until they end. "
                         "Changes do not affect a running run.")
        if t.get("copied_from"):
            notes.append(f"Copied from {t['copied_from']}" + (f" on {t['created']}." if t.get("created") else "."))
        for n in notes:
            WrapLabel(head, text=n, style="Small.TLabel").pack(fill="x", pady=(px(4), 0))
        if t.get("error"):
            WrapLabel(head, text=t["error"], style="Bad.TLabel").pack(fill="x", pady=(px(6), 0))
            return
        est = card(self.main, "Estimated time on this computer")
        est.pack(fill="x", pady=(0, px(10)))
        estimate_block(est, t.get("estimate"))
        chk = card(self.main, "Checks and suggestions")
        chk.pack(fill="x", pady=(0, px(10)))
        can_apply = not t.get("read_only") and not in_use
        checks_block(chk, t.get("checks"), (lambda c: self._apply_fix(t, c)) if can_apply else None)
        if t.get("read_only") and any(c.get("fix") for c in t.get("checks") or []):
            ttk.Label(chk, text="Copy the template to apply suggestions.", style="Small.TLabel").pack(anchor="w", pady=(px(4), 0))
        settings = card(self.main, "Settings")
        settings.pack(fill="x", pady=(0, px(10)))
        self._settings_block(settings, t["values"])
        if t.get("adaptations"):
            ch = card(self.main, "Changes to this template")
            ch.pack(fill="x", pady=(0, px(10)))
            for c in reversed(t["adaptations"]):
                WrapLabel(ch, style="Small.TLabel", text=f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(c['time']))} - "
                          f"{c['source']}{' (reverted)' if c.get('reverted') else ''}: " + ", ".join(
                              f"{k} {show(c['before'].get(k))} -> {show(v)}" for k, v in c["after"].items())).pack(fill="x")

    def _settings_block(self, parent: tk.Misc, values: dict) -> None:
        if not self.schema:
            return
        fields = self.schema["fields"]
        grid = ttk.Frame(parent)
        grid.pack(fill="x")
        grid.columnconfigure(1, weight=1)
        row = 0
        for f in fields:
            if f["level"] != "basic":
                continue
            k = ttk.Label(grid, text=f["label"], style="Muted.TLabel")
            k.grid(row=row, column=0, sticky="w", padx=(0, px(16)), pady=px(1))
            Tooltip(k, f.get("help", ""))
            ttk.Label(grid, text=show(getv(values, f["key"]))).grid(row=row, column=1, sticky="w")
            row += 1
        changed = [f for f in fields if f["level"] != "basic" and getv(values, f["key"]) != f["default"]]
        if changed:
            ttk.Label(parent, text=f"{len(changed)} advanced setting(s) differ from the defaults:",
                      style="Small.TLabel").pack(anchor="w", pady=(px(10), px(2)))
            g2 = ttk.Frame(parent)
            g2.pack(fill="x")
            for i, f in enumerate(changed):
                k = ttk.Label(g2, text=f["label"], style="Muted.TLabel")
                k.grid(row=i, column=0, sticky="w", padx=(0, px(16)))
                Tooltip(k, f.get("help", ""))
                ttk.Label(g2, text=f"{show(getv(values, f['key']))}   (default {show(f['default'])})").grid(row=i, column=1, sticky="w")

    # ------------------------------------------------------------ actions
    def _after_change(self, name: str | None, message: str) -> None:
        self.app.notify(message, "ok")
        self.selected, self.mode, self.editor, self.wiz = name, "detail", None, None
        self._signature = None
        self._load()

    def _copy(self, t: dict) -> None:
        name = simpledialog.askstring("Copy template", "Name of the copy (letters, digits, - and _):",
                                      initialvalue=self.unique_name(t["name"] + "-copy"), parent=self)
        if name:
            self.app.tasks.run(lambda: self.s.templates.copy(t["name"], name.strip()),
                               lambda r: self._after_change(r["name"], f'Copied to "{r["name"]}".'))

    def _delete(self, t: dict) -> None:
        if messagebox.askyesno("Delete template", f'Delete template "{t["name"]}"?\n\nThe file templates/{t["name"]}.toml '
                               "is removed. Runs started from it are not affected.", parent=self):
            self.app.tasks.run(lambda: self.s.templates.delete(t["name"]),
                               lambda r: self._after_change(None, f'Template "{t["name"]}" deleted.'))

    def _apply_fix(self, t: dict, c: dict) -> None:
        self.app.tasks.run(lambda: self.s.templates.apply(t["name"], c["fix"], c["message"][:200], "manual",
                                                          c["id"] if c.get("severity") == "learned" else None),
                           lambda r: self._after_change(t["name"], "Applied: " + fix_text(c["fix"])))

    def _new(self) -> None:
        if not self._discard_ok():
            return
        base = next((t for t in self.items if t["name"] == DEFAULT_TEMPLATE.get(self.view.name) and not t.get("error")),
                    next((t for t in self.items if not t.get("error")), None))
        self.open_editor(base, True, base["values"] if base else None, name="my-template", description="")

    # ------------------------------------------------------------ editor
    def open_editor(self, t: dict | None, is_new: bool, values: dict | None = None, name: str | None = None,
                    description: str | None = None, wizard: dict | None = None) -> None:
        values = copy.deepcopy(values or (t and t["values"]) or self._defaults())
        self.editor = {"name": self.unique_name(name or (t["name"] + "-copy" if t else "my-template")) if is_new else t["name"],
                       "is_new": is_new, "values": values, "original": copy.deepcopy(values), "wizard": wizard,
                       "description": description if description is not None else (t["description"] if t and not t["base"] else ""),
                       "adaptive": bool(t.get("adaptive")) if t and not is_new else True, "show_all": False,
                       "text": t.get("text", "") if t and not is_new else ""}
        if is_new:
            self.editor["values"]["run_name"] = self.editor["name"]
        self.mode = "editor"
        self.tabs.select(0)
        self._render_editor()

    def _defaults(self) -> dict:
        out: dict = {}
        for f in self.schema["fields"]:
            setv(out, f["key"], f["default"])
        setv(out, "game.name", self.view.name)
        setv(out, "game.board_size", self.view.spec.default_size)
        return out

    def _render_editor(self) -> None:
        e = self.editor
        self.main_scroll.to_top()
        clear(self.main)
        head = card(self.main)
        head.pack(fill="x", pady=(0, px(10)))
        row = ttk.Frame(head)
        row.pack(fill="x")
        ttk.Label(row, text="New template" if e["is_new"] else f"Edit {e['name']}", style="Title.TLabel").pack(side="left")
        ttk.Button(row, text="Cancel", command=self._cancel).pack(side="right")
        self.save_button = ttk.Button(row, text="Create template" if e["is_new"] else "Save", style="Accent.TButton",
                                      command=self._save)
        self.save_button.pack(side="right", padx=px(6))
        self.editor_msg = WrapLabel(head, style="Bad.TLabel")
        self.editor_msg.pack(fill="x")
        if e["is_new"]:
            ttk.Label(head, text="Name (letters, digits, - and _; also the default run name)", style="Small.TLabel").pack(anchor="w", pady=(px(6), 0))
            self.name_var = tk.StringVar(value=e["name"])
            ttk.Entry(head, textvariable=self.name_var).pack(fill="x")
        ttk.Label(head, text="Description", style="Small.TLabel").pack(anchor="w", pady=(px(6), 0))
        self.desc_var = tk.StringVar(value=e["description"])
        ttk.Entry(head, textvariable=self.desc_var).pack(fill="x")
        self.adaptive_var = tk.BooleanVar(value=e["adaptive"])
        ttk.Checkbutton(head, text="Adaptive: the software may change values here when its evidence is certain "
                                   "(logged, can be reverted)", variable=self.adaptive_var).pack(anchor="w", pady=(px(8), 0))
        self.editor_tabs = ttk.Notebook(self.main)
        self.editor_tabs.pack(fill="x", pady=(0, px(10)))
        form = ttk.Frame(self.editor_tabs, padding=px(12))
        self.editor_tabs.add(form, text="Settings")
        self.toml = None
        if not e["is_new"]:
            tfr = ttk.Frame(self.editor_tabs, padding=px(12))
            self.editor_tabs.add(tfr, text="TOML file")
            ttk.Label(tfr, text=f"The file as stored in templates/{e['name']}.toml. It is checked before saving; comments are kept.",
                      style="Small.TLabel").pack(anchor="w", pady=(0, px(4)))
            self.toml = tk.Text(tfr, height=30, font="TkFixedFont", undo=True, **theme.text_widget_options())
            self.toml.insert("1.0", e["text"])
            self.toml.pack(fill="both", expand=True)
        self._build_form(form)
        self.live = card(self.main, "Estimate and checks", "updates while you edit")
        self.live.pack(fill="x")
        self._schedule_live(0)

    def _build_form(self, form: ttk.Frame) -> None:
        e = self.editor
        advanced = sum(1 for f in self.schema["fields"] if f["level"] != "basic")
        ttk.Button(form, text="Show basic settings only" if e["show_all"] else f"Show all settings (+{advanced})",
                   style="Small.TButton", command=self._toggle_all).pack(anchor="e")
        self.field_vars: dict[str, tuple[dict, tk.Variable, ttk.Label]] = {}
        sections: dict[str, list[dict]] = {}
        for f in self.schema["fields"]:
            if (e["show_all"] or f["level"] == "basic") and not (f["key"] == "run_name" and e["is_new"]):
                sections.setdefault(f["section"], []).append(f)
        for fields in sections.values():
            group = ttk.LabelFrame(form, text=fields[0]["section_label"], padding=px(10))
            group.pack(fill="x", pady=(px(8), 0))
            for c in range(2):
                group.columnconfigure(c, weight=1, uniform="field")
            for i, f in enumerate(fields):
                cell = ttk.Frame(group)
                cell.grid(row=i // 2, column=i % 2, sticky="new", padx=px(6), pady=px(4))
                v = getv(e["values"], f["key"])
                title = f["label"] + (f" ({f['unit']})" if f.get("unit") else "")
                label = ttk.Label(cell, text=title, style="Bold.TLabel")
                label.pack(anchor="w")
                if f["type"] == "bool":
                    var: tk.Variable = tk.BooleanVar(value=bool(v))
                    w = ttk.Checkbutton(cell, text="on", variable=var)
                elif f["type"] == "choice":
                    var = tk.StringVar(value=str(v))
                    w = ttk.Combobox(cell, textvariable=var, values=f["choices"], state="readonly")
                elif f["type"] in ("int", "float"):
                    var = tk.StringVar(value=show(v).replace(",", "") if f["type"] == "int" else repr(v) if isinstance(v, float) else str(v))
                    step = f.get("step")
                    if not isinstance(step, (int, float)) or step <= 0:
                        step = 1 if f["type"] == "int" else 0.01
                    lo, hi = f.get("min"), f.get("max")
                    w = ttk.Spinbox(cell, textvariable=var, increment=step,
                                    from_=lo if isinstance(lo, (int, float)) else -1e9,
                                    to=hi if isinstance(hi, (int, float)) else 1e12)
                else:
                    var = tk.StringVar(value=str(v))
                    w = ttk.Entry(cell, textvariable=var)
                w.pack(fill="x", pady=(px(2), 0))
                WrapLabel(cell, text=f.get("help", ""), style="Small.TLabel").pack(fill="x")
                self.field_vars[f["key"]] = (f, var, label)
                var.trace_add("write", lambda *_a, k=f["key"]: self._field_changed(k))
                self._mark_changed(f["key"])

    def _field_changed(self, key: str) -> None:
        f, var, _ = self.field_vars[key]
        try:
            raw = var.get()
        except tk.TclError:
            return
        if f["type"] == "int":
            try:
                raw = int(float(str(raw).replace(",", "")))
            except ValueError:
                pass
        elif f["type"] == "float":
            try:
                raw = float(raw)
            except ValueError:
                pass
        setv(self.editor["values"], key, raw)
        self._mark_changed(key)
        self._schedule_live()

    def _mark_changed(self, key: str) -> None:
        _, _, label = self.field_vars[key]
        changed = getv(self.editor["values"], key) != getv(self.editor["original"], key)
        label.configure(style="AccentBold.TLabel" if changed else "Bold.TLabel")

    def _toggle_all(self) -> None:
        self._collect_meta()
        self.editor["show_all"] = not self.editor["show_all"]
        self._render_editor()

    def _collect_meta(self) -> None:
        e = self.editor
        e["description"] = self.desc_var.get()
        e["adaptive"] = bool(self.adaptive_var.get())
        if e["is_new"]:
            e["name"] = self.name_var.get().strip()
            e["values"]["run_name"] = e["name"]
        if self.toml is not None:
            e["text"] = self.toml.get("1.0", "end-1c")

    def _schedule_live(self, ms: int = 350) -> None:
        if self._live_job:
            self.after_cancel(self._live_job)
        self._live_job = self.after(ms, self._run_live)

    def _run_live(self) -> None:
        self._live_job = None
        if self.mode != "editor" or not self.editor:
            return
        values = copy.deepcopy(self.editor["values"])
        self.app.tasks.run(lambda: self.s.templates.evaluate(values), self._render_live, key="template-live")

    def _render_live(self, r: dict) -> None:
        if self.mode != "editor" or not self.live.winfo_exists():
            return
        for child in self.live.winfo_children():
            if child is not getattr(self.live, "head", None):
                child.destroy()
        if r.get("error"):
            WrapLabel(self.live, text=r["error"], style="Bad.TLabel").pack(fill="x")
            return
        estimate_block(self.live, r.get("estimate"))
        ttk.Label(self.live, text="Checks", style="H2.TLabel").pack(anchor="w", pady=(px(12), px(4)))
        checks_block(self.live, r.get("checks"), self._apply_live_fix)

    def _apply_live_fix(self, c: dict) -> None:
        for k, v in c["fix"].items():
            if k in self.field_vars:
                f, var, _ = self.field_vars[k]
                var.set(v if f["type"] == "bool" else str(v))
            else:
                setv(self.editor["values"], k, v)
        self._schedule_live(0)

    def _cancel(self) -> None:
        self.mode, self.editor = "detail", None
        self._render_detail()

    def _save(self) -> None:
        self._collect_meta()
        e = copy.deepcopy(self.editor)
        toml_tab = self.toml is not None and self.editor_tabs.index("current") == 1
        if not e["is_new"] and toml_tab:
            fn = lambda: self.s.templates.update(e["name"], None, None, None, e["text"])  # noqa: E731
        elif e["is_new"]:
            fn = lambda: self.s.templates.create(e["name"], e["values"], e["description"], e["adaptive"], e["wizard"])  # noqa: E731
        else:
            fn = lambda: self.s.templates.update(e["name"], e["values"], e["description"], e["adaptive"], None)  # noqa: E731
        self.save_button.configure(state="disabled")

        def failed(exc):
            if self.save_button.winfo_exists():
                self.save_button.configure(state="normal")
                self.editor_msg.configure(text=str(exc))
            if not hasattr(exc, "status"):
                self.app.error(exc)

        self.app.tasks.run(fn, lambda r: self._after_change(r["name"], f'Template "{r["name"]}" saved.'), failed)

    # ------------------------------------------------------------ wizard
    def open_wizard(self) -> None:
        if self.mode != "detail" and self.mode != "wizard" and not self._discard_ok():
            return
        self.wiz = {"step": 0, "answers": {"goal": "casual", "game": self.view.name,
                                           "board_size": 7 if self.view.name == "hex" else 6,
                                           "hours": 2.0, "device": "auto"}, "result": None}
        self.mode = "wizard"
        self.tabs.select(0)
        self._render_wizard()

    def _render_wizard(self) -> None:
        w, a = self.wiz, self.wiz["answers"]
        hw = (self.learning or {}).get("hardware") or {}
        self.main_scroll.to_top()
        clear(self.main)
        box = card(self.main)
        box.pack(fill="x")
        row = ttk.Frame(box)
        row.pack(fill="x")
        ttk.Label(row, text="Template wizard", style="Title.TLabel").pack(side="left")
        ttk.Button(row, text="Cancel", command=self._cancel).pack(side="right")
        steps = ttk.Frame(box)
        steps.pack(fill="x", pady=(px(10), px(12)))
        for i, name in enumerate(("Goal", "Board size", "Time and hardware", "Review")):
            ttk.Label(steps, text=f"{i + 1}. {name}", style="AccentBold.TLabel" if i == w["step"] else
                      "Good.TLabel" if i < w["step"] else "Muted.TLabel").pack(side="left", padx=(0, px(18)))
        body = ttk.Frame(box)
        body.pack(fill="x")
        if w["step"] == 0:
            WrapLabel(body, text="What do you want to achieve? The wizard chooses all technical settings for you and "
                                 "explains each of them.").pack(fill="x", pady=(0, px(8)))
            goals = (self.schema or {}).get("goals") or {k: k for k in GOAL_TEXT}
            self._choices(body, [(k, text.split(":")[0].split(" (")[0], GOAL_TEXT.get(k, "")) for k, text in goals.items()],
                          a["goal"], lambda k: self._answer("goal", k))
        elif w["step"] == 1:
            WrapLabel(body, text="Which board size? Larger boards are harder and need much more computation.").pack(fill="x", pady=(0, px(8)))
            hex_game = self.view.name == "hex"
            texts = SIZE_TEXT if hex_game else CHECKERS_SIZE_TEXT
            self._choices(body, [(n, f"{n}x{n}", texts[n]) for n in texts], a["board_size"],
                          lambda n: self._answer("board_size", n), columns=3)
            self.size_var = tk.StringVar(value=str(a["board_size"]))
            if hex_game:
                other = ttk.Frame(body)
                other.pack(anchor="w", pady=(px(10), 0))
                ttk.Label(other, text="Other size (3 to 19): ").pack(side="left")
                ttk.Spinbox(other, from_=3, to=19, textvariable=self.size_var, width=5,
                            command=lambda: self._answer("board_size", self._int(self.size_var, 7, 3, 19))).pack(side="left")
            if a["board_size"] >= (9 if hex_game else 10) and not hw.get("cuda") and not hw.get("mps"):
                better = "7x7" if hex_game else "6x6 or 8x8"
                ttk.Label(body, text=f"No GPU found on this computer: {better} is a much better choice.",
                          style="Warn.TLabel").pack(anchor="w", pady=(px(8), 0))
        elif w["step"] == 2:
            WrapLabel(body, text="How much time can the computer train? The wizard fits the number of iterations to this "
                                 "budget, using the speed it measured on this computer. You can stop and resume training "
                                 "at any time.").pack(fill="x", pady=(0, px(8)))
            presets = ttk.Frame(body)
            presets.pack(anchor="w")
            for h, label in HOUR_PRESETS:
                ttk.Button(presets, text=label, style="Accent.TButton" if float(a["hours"]) == h else "TButton",
                           command=lambda h=h: self._answer("hours", h)).pack(side="left", padx=(0, px(4)))
            form = ttk.Frame(body)
            form.pack(anchor="w", pady=(px(10), 0))
            ttk.Label(form, text="Hours").grid(row=0, column=0, sticky="w", padx=(0, px(8)))
            self.hours_var = tk.StringVar(value=f"{a['hours']:g}")
            ttk.Spinbox(form, from_=0.05, to=1440, increment=0.25, textvariable=self.hours_var, width=8).grid(row=0, column=1, sticky="w")
            ttk.Label(form, text="Training device").grid(row=1, column=0, sticky="w", padx=(0, px(8)), pady=(px(6), 0))
            self.wdev_var = tk.StringVar(value=a["device"])
            ttk.Combobox(form, textvariable=self.wdev_var, values=["auto", *available_devices()], state="readonly",
                         width=10).grid(row=1, column=1, sticky="w", pady=(px(6), 0))
            gpu = (", Apple GPU (mps)" if hw.get("mps") else "") + (f", NVIDIA GPU {hw.get('cuda_name') or ''}" if hw.get("cuda") else "")
            measured = any(i.get("kind") == "train-device" and i.get("confidence") == "certain"
                           for i in (self.learning or {}).get("insights", []))
            WrapLabel(body, style="Small.TLabel", text=f"This computer: {hw.get('cpus', '?')} CPU cores{gpu}. 'auto' trains on "
                      f"the GPU if there is one; self-play runs on {'the GPU' if hw.get('cuda') else str(hw.get('auto_workers') or 'several') + ' CPU worker processes'}."
                      + (" The software measured which device trains faster here and uses it." if measured else "")
                      ).pack(fill="x", pady=(px(10), 0))
        else:
            self._render_review(body)
        nav = ttk.Frame(box)
        nav.pack(fill="x", pady=(px(16), 0))
        if w["step"] > 0:
            ttk.Button(nav, text="Back", command=lambda: self._step(-1)).pack(side="left")
        if w["step"] < 3:
            ttk.Button(nav, text="Next", style="Accent.TButton", command=lambda: self._step(1)).pack(side="right")
        elif w["result"]:
            ttk.Button(nav, text="Create and train", style="Accent.TButton", command=lambda: self._finish(True)).pack(side="right")
            ttk.Button(nav, text="Create", command=lambda: self._finish(False)).pack(side="right", padx=px(6))
            ttk.Button(nav, text="Adjust in the editor", command=self._wizard_to_editor).pack(side="right")

    def _choices(self, parent, options, current, on_pick, columns: int = 3) -> None:
        """Large clickable cards (title and explanation); the chosen one has an accent border."""
        grid = ttk.Frame(parent)
        grid.pack(fill="x")
        for c in range(columns):
            grid.columnconfigure(c, weight=1, uniform="choice")
        for i, (key, title, text) in enumerate(options):
            active = key == current
            bg = "#232a40" if active else theme.PANEL_2
            box = tk.Frame(grid, background=bg, highlightthickness=2, cursor="hand2",
                           highlightbackground=theme.ACCENT if active else theme.BORDER, padx=px(12), pady=px(10))
            box.grid(row=i // columns, column=i % columns, sticky="nsew", padx=px(3), pady=px(3))
            head = tk.Label(box, text=title, background=bg, foreground=theme.TEXT, font="HexBold", anchor="w",
                            justify="left")
            head.pack(fill="x")
            body = tk.Label(box, text=text, background=bg, foreground=theme.MUTED, justify="left", anchor="w")
            body.pack(fill="x")
            box.bind("<Configure>", lambda e, h=head, b=body: [w.configure(wraplength=max(px(100), e.width - px(30)))
                                                               for w in (h, b)])
            for w in (box, head, body):
                w.bind("<Button-1>", lambda e, k=key: on_pick(k))

    @staticmethod
    def _int(var, default, lo, hi) -> int:
        try:
            return max(lo, min(hi, int(float(var.get()))))
        except (ValueError, tk.TclError):
            return default

    def _answer(self, key: str, value) -> None:
        self.wiz["answers"][key] = value
        self._render_wizard()

    def _read_step(self) -> None:
        a, step = self.wiz["answers"], self.wiz["step"]
        if step == 1:
            a["board_size"] = self.view.clamp_size(self._int(self.size_var, a["board_size"], 3, 19))
        if step == 2:
            try:
                a["hours"] = max(0.05, min(1440.0, float(self.hours_var.get())))
            except ValueError:
                a["hours"] = 2.0
            a["device"] = self.wdev_var.get()
        if step == 3 and self.wiz["result"]:
            self.wiz["result"]["name"] = self.wname_var.get().strip()
            self.wiz["result"]["description"] = self.wdesc_var.get()

    def _step(self, delta: int) -> None:
        self._read_step()
        self.wiz["step"] = max(0, min(3, self.wiz["step"] + delta))
        if self.wiz["step"] == 3:
            self.wiz["result"] = None
            answers = dict(self.wiz["answers"])

            def done(r):
                if self.mode == "wizard" and self.wiz and self.wiz["step"] == 3:
                    r["name"] = self.unique_name(r["name"])
                    r["values"]["run_name"] = r["name"]
                    self.wiz["result"] = r
                    self._render_wizard()

            self.app.tasks.run(lambda: self.s.templates.wizard(answers), done, key="wizard")
        self._render_wizard()

    def _render_review(self, body: ttk.Frame) -> None:
        r = self.wiz["result"]
        if not r:
            ttk.Label(body, text="Calculating...", style="Muted.TLabel").pack(anchor="w")
            return
        form = ttk.Frame(body)
        form.pack(fill="x")
        form.columnconfigure(1, weight=1)
        self.wname_var, self.wdesc_var = tk.StringVar(value=r["name"]), tk.StringVar(value=r["description"])
        ttk.Label(form, text="Name").grid(row=0, column=0, sticky="w", padx=(0, px(8)))
        ttk.Entry(form, textvariable=self.wname_var).grid(row=0, column=1, sticky="ew")
        ttk.Label(form, text="Description").grid(row=1, column=0, sticky="w", padx=(0, px(8)), pady=(px(4), 0))
        ttk.Entry(form, textvariable=self.wdesc_var).grid(row=1, column=1, sticky="ew", pady=(px(4), 0))
        for note in r.get("notes") or []:
            WrapLabel(body, text=note, style="Plain.TLabel").pack(fill="x", pady=(px(6), 0))
        ttk.Label(body, text="Expected time", style="H2.TLabel").pack(anchor="w", pady=(px(12), px(4)))
        estimate_block(body, r.get("estimate"))
        if r.get("learned"):
            ttk.Label(body, text="Applied from what the software learned", style="H2.TLabel").pack(anchor="w", pady=(px(12), px(4)))
            for item in r["learned"]:
                WrapLabel(body, text=f"{item['title']}: {fix_text(item.get('changes'))}", style="Bold.TLabel").pack(fill="x")
                WrapLabel(body, text=item.get("detail", ""), style="Small.TLabel").pack(fill="x")
        ttk.Label(body, text="Why these settings", style="H2.TLabel").pack(anchor="w", pady=(px(12), px(4)))
        for key, text in (r.get("why") or {}).items():
            line = ttk.Frame(body)
            line.pack(fill="x", pady=px(1))
            ttk.Label(line, text=f"{key} = {show(getv(r['values'], key))}", style="Accent.TLabel", font="TkFixedFont").pack(anchor="w")
            WrapLabel(line, text=text, style="Muted.TLabel").pack(fill="x")
        ttk.Label(body, text="Checks", style="H2.TLabel").pack(anchor="w", pady=(px(12), px(4)))
        checks_block(body, r.get("checks"))
        WrapLabel(body, style="Small.TLabel", text="All other values use proven defaults. 'Adjust in the editor' shows every "
                                                   "setting with an explanation.").pack(fill="x", pady=(px(8), 0))

    def _finish(self, train: bool) -> None:
        self._read_step()
        r, answers = copy.deepcopy(self.wiz["result"]), dict(self.wiz["answers"])
        name = r["name"]
        r["values"]["run_name"] = name

        def done(_):
            self._after_change(name, f'Template "{name}" created.')
            if train:
                self.app.show("training", template=name)

        self.app.tasks.run(lambda: self.s.templates.create(name, r["values"], r["description"], True, answers), done)

    def _wizard_to_editor(self) -> None:
        self._read_step()
        r = self.wiz["result"]
        self.open_editor(None, True, r["values"], name=r["name"], description=r["description"],
                         wizard=dict(self.wiz["answers"]))

    # ------------------------------------------------------------ learning
    def _build_learning(self, body: ttk.Frame) -> None:
        top = card(body, "What the software learned from your runs")
        top.pack(fill="x", pady=(0, px(10)))
        self.learn_summary = WrapLabel(top, style="Plain.TLabel")
        self.learn_summary.pack(fill="x")
        self.auto_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(top, text="Adapt adaptive templates automatically when the evidence is certain",
                        variable=self.auto_var, command=self._set_auto).pack(anchor="w", pady=(px(8), 0))
        self.insights = card(body, "Findings")
        self.insights.pack(fill="x", pady=(0, px(10)))
        self.changes = card(body, "Changes made to templates")
        self.changes.pack(fill="x")

    def _set_auto(self) -> None:
        on = bool(self.auto_var.get())
        self.app.tasks.run(lambda: self.s.templates.set_settings(on),
                           lambda r: (self.app.notify("Automatic adaptation " + ("on" if on else "off"), "ok"), self._load()))

    def _render_learning(self) -> None:
        ls = self.learning
        if not ls:
            return
        sig = repr((ls.get("runs_analysed"), ls.get("iterations_analysed"), ls.get("insights"), ls.get("changes"),
                    ls.get("settings")))
        if sig == getattr(self, "_learn_sig", None):
            return
        self._learn_sig = sig
        sp, measured = ls.get("speed") or {}, []
        if (sp.get("selfplay") or {}).get("source") == "measured":
            measured.append(f"self-play with worker processes ({sp['selfplay'].get('samples')} run(s))")
        for dev, m in (sp.get("inprocess") or {}).items():
            measured.append(f"in-process self-play on {dev} ({m.get('samples')} iterations)")
        for dev, m in (sp.get("train") or {}).items():
            if m.get("samples"):
                measured.append(f"training steps on {dev} ({m['samples']} iterations)")
        if (sp.get("eval_cost") or {}).get("samples"):
            measured.append(f"evaluation cost ({sp['eval_cost']['samples']} run(s))")
        sizes = list(((sp.get("length_ratio") or {}).get("by_size") or {}).keys())
        if sizes:
            measured.append("game length on " + ", ".join(f"{n}x{n}" for n in sizes))
        self.learn_summary.configure(text=f"Learned from {ls.get('runs_analysed', 0)} run(s) with "
                                          f"{ls.get('iterations_analysed', 0):,} iterations (this computer: {ls.get('machine')}). "
                                          + ("Measured here: " + ", ".join(measured) + "." if measured else
                                             "Nothing measured yet: estimates use defaults from a reference machine."))
        self.auto_var.set(bool((ls.get("settings") or {}).get("auto_adapt", True)))
        for frame in (self.insights, self.changes):
            for child in frame.winfo_children():
                if child is not getattr(frame, "head", None):
                    child.destroy()
        colours = {"certain": theme.GOOD, "likely": theme.ACCENT, "observation": theme.MUTED}
        for i in ls.get("insights") or []:
            box = ttk.Frame(self.insights, style="Inset.TFrame", padding=(px(10), px(6)))
            box.pack(fill="x", pady=px(2))
            line = ttk.Frame(box, style="Inset.TFrame")
            line.pack(fill="x")
            tk.Label(line, text=i.get("confidence", ""), background=theme.PANEL_2,
                     foreground=colours.get(i.get("confidence"), theme.MUTED), font="HexLabel").pack(side="left", padx=(0, px(8)))
            ttk.Label(line, text=i.get("title", ""), style="Inset.Bold.TLabel").pack(side="left")
            WrapLabel(box, text=i.get("detail", ""), style="Inset.Muted.TLabel").pack(fill="x")
        if not ls.get("insights"):
            WrapLabel(self.insights, style="Muted.TLabel", text="No findings yet. Every finished iteration adds evidence: "
                                                               "train a few runs and the software starts to learn.").pack(fill="x")
        for c in ls.get("changes") or []:
            box = ttk.Frame(self.changes, style="Inset.TFrame", padding=(px(10), px(6)))
            box.pack(fill="x", pady=px(2))
            line = ttk.Frame(box, style="Inset.TFrame")
            line.pack(fill="x")
            ttk.Label(line, text=c["template"], style="Inset.Bold.TLabel").pack(side="left")
            ttk.Label(line, text=f"  {time.strftime('%Y-%m-%d %H:%M', time.localtime(c['time']))} - {c['source']}",
                      style="Inset.Small.TLabel").pack(side="left")
            if c.get("reverted"):
                ttk.Label(line, text="reverted", style="Inset.Small.TLabel").pack(side="right")
            else:
                ttk.Button(line, text="Revert", style="Small.TButton", command=lambda c=c: self._revert(c)).pack(side="right")
            WrapLabel(box, style="Inset.Muted.TLabel", text=", ".join(f"{k} {show(c['before'].get(k))} -> {show(v)}"
                                                                      for k, v in c["after"].items())
                      + (f" - {c['reason']}" if c.get("reason") else "")).pack(fill="x")
        if not ls.get("changes"):
            ttk.Label(self.changes, text="No changes yet.", style="Muted.TLabel").pack(anchor="w")

    def _revert(self, c: dict) -> None:
        def done(r):
            self.app.notify("Change reverted." if r["restored"] else
                            "Marked as reverted (the values had been changed since).", "ok")
            self._signature = None
            self._load()

        self.app.tasks.run(lambda: self.s.templates.revert(c["id"]), done)
