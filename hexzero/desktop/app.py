"""The HexAlphaZero desktop application: one native window (Tkinter) on Windows, macOS and Linux.

All work happens in this process (searches and file scans on background threads); training runs are
separate processes that the window starts, monitors and stops. Nothing runs in a browser and nothing
keeps running after the window is closed, except training runs the user chose to keep.
"""
from __future__ import annotations

import json
import logging
import logging.handlers
import os
import subprocess
import sys
import threading
import tkinter as tk
import traceback
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from .. import __version__
from ..runtime import HOME_ENV, config_dir, default_root, looks_like_project, prepare_root
from ..services import ServiceError, Services, available_devices
from . import theme
from ..games import DEFAULT_GAME, GAMES
from .boards import GameView, game_view
from .theme import px
from .widgets import Tasks, Tooltip
from ..fileio import replace_file

log = logging.getLogger("hexalphazero.gui")
SOURCE_URL = "https://github.com/AVAtric/HexAlphaZero"
TICK_MS = 1500
PAGES = (("overview", "Overview"), ("templates", "Templates"), ("training", "Training"), ("play", "Play"),
         ("arena", "Arena"), ("review", "Game review"), ("analysis", "Analysis"))


class Settings:
    """Preferences of this user (window size, expert mode, last project), kept between starts."""

    def __init__(self, path: Path):
        self.path = path
        try:
            self.data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.data = {}

    def get(self, key: str, default=None):
        return self.data.get(key, default)

    def set(self, key: str, value) -> None:
        self.data[key] = value
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, indent=1), encoding="utf-8")
            replace_file(tmp, self.path)
        except OSError as exc:
            log.warning("could not save settings: %s", exc)


def setup_logging() -> Path:
    folder = config_dir() / "logs"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "hexalphazero.log"
    handler = logging.handlers.RotatingFileHandler(path, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger("hexalphazero")
    root.setLevel(logging.INFO)
    if not any(isinstance(h, logging.handlers.RotatingFileHandler) for h in root.handlers):
        root.addHandler(handler)
    return path


def open_folder(path: Path) -> None:
    """Show a folder in the file manager of the system."""
    if sys.platform == "win32":
        os.startfile(str(path))  # noqa: S606 - a local folder chosen by the program
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def limit_torch_threads() -> None:
    """The window searches single positions with small networks: a few threads give the lowest latency,
    and all cores would compete with a training run that uses them already."""
    import torch
    torch.set_num_threads(max(1, min(4, (os.cpu_count() or 2) // 2)))


class Page(ttk.Frame):
    """Base class of the pages. ``on_show`` runs when the page appears, ``tick`` periodically while
    it is visible (refresh from disk), ``on_hide`` when another page is shown."""

    def __init__(self, app: "App", parent: tk.Misc):
        super().__init__(parent, style="Page.TFrame")
        self.app = app

    @property
    def s(self) -> Services:
        return self.app.services

    def on_show(self, **params) -> None:  # noqa: D102
        pass

    def on_hide(self) -> None:
        pass

    def tick(self) -> None:
        pass

    def on_expert(self, expert: bool) -> None:
        pass

    @property
    def view(self) -> "GameView":
        """The game shown in the window (pages are rebuilt when it changes)."""
        return self.app.view


class App:
    def __init__(self, root_dir: Path, smoke_test: bool = False):
        self.log_path = setup_logging()
        self.settings = Settings(config_dir() / "settings.json")
        self.smoke_test = smoke_test
        self.smoke_errors: list[str] = []
        theme.enable_high_dpi()
        self.tk = tk.Tk(className="HexAlphaZero")
        self.tk.withdraw()
        self.tk.title("HexAlphaZero")
        theme.apply(self.tk, self.settings.get("text_size", "normal"))
        self._set_icon()
        self.tk.report_callback_exception = self._callback_error
        threading.excepthook = self._thread_error
        self.tasks = Tasks(self.tk, self.error)
        limit_torch_threads()
        self.expert = tk.BooleanVar(value=bool(self.settings.get("expert", False)))
        game = self.settings.get("game", DEFAULT_GAME)
        self.game = tk.StringVar(value=game if game in GAMES else DEFAULT_GAME)
        self._shown_game = self.game.get()
        devices = available_devices()
        self.device = tk.StringVar(value=self.settings.get("play_device") if self.settings.get("play_device") in devices
                                   else "cpu")
        self.services = Services(prepare_root(root_dir))
        if self.device.get() != "cpu":
            self.services.analyzer.set_device(self.device.get())
        self.pages: dict[str, Page] = {}
        self.current: str | None = None
        self._closed = False
        self._notify_job = None
        self._error_dialog_open = False
        self._build()
        geometry = self.settings.get("geometry")
        self.tk.geometry(geometry if geometry and not smoke_test else f"{px(1360)}x{px(860)}")
        self.tk.minsize(px(1000), px(640))
        self.tk.protocol("WM_DELETE_WINDOW", self.close)
        self.tk.deiconify()
        log.info("HexAlphaZero %s started, project %s", __version__, self.services.root)
        self.show(self.settings.get("page", "overview") if not smoke_test else "overview")
        self.tk.after(TICK_MS, self._tick)
        if not smoke_test:
            self.tk.after(800, self._prebuild)

    def _prebuild(self) -> None:
        """Build the pages not visited yet, one at a time while the window is idle, so that the first
        visit of every page shows it at once instead of constructing it first."""
        missing = [name for name, _ in PAGES if name not in self.pages]
        if not missing:
            return
        try:
            self._create(missing[0])
        except Exception as exc:  # noqa: BLE001 - it is built again (and reported) when it is opened
            log.warning("could not prepare page %s: %s", missing[0], exc)
            return
        self.tk.after(120, lambda: self.tk.after_idle(self._prebuild))

    def _create(self, name: str) -> "Page":
        page = self.page_class(name)(self, self.content)
        page.grid(row=0, column=0, sticky="nsew")
        if name != self.current:
            page.grid_remove()
        self.pages[name] = page
        return page

    # ------------------------------------------------------------ window
    def _set_icon(self) -> None:
        icon = Path(__file__).resolve().parent / "icon.png"
        if icon.exists():
            try:
                self._icon = tk.PhotoImage(file=str(icon))
                self.tk.iconphoto(True, self._icon)
            except tk.TclError:
                pass

    def _build(self) -> None:
        self.tk.columnconfigure(1, weight=1)
        self.tk.rowconfigure(0, weight=1)
        side = ttk.Frame(self.tk, style="Sidebar.TFrame", padding=(px(10), px(14)))
        side.grid(row=0, column=0, rowspan=2, sticky="ns")
        ttk.Label(side, text="HexAlphaZero", style="Brand.TLabel").pack(anchor="w", padx=px(6))
        ttk.Label(side, text="AlphaZero for board games", style="Small.TLabel").pack(anchor="w", padx=px(6))
        titles = [g.title for g in GAMES.values()]
        self.game_title = tk.StringVar(value=GAMES[self.game.get()].title)
        chooser = ttk.Combobox(side, textvariable=self.game_title, values=titles, state="readonly", width=14,
                               takefocus=False)
        chooser.pack(anchor="w", fill="x", padx=px(6), pady=(px(8), px(14)))
        chooser.bind("<<ComboboxSelected>>", lambda e: self.set_game(
            next(g.name for g in GAMES.values() if g.title == self.game_title.get())))
        Tooltip(chooser, "The game: templates, runs, networks and boards of every page follow it.")
        self.nav: dict[str, ttk.Button] = {}
        for i, (name, label) in enumerate(PAGES, start=1):
            b = ttk.Button(side, text=label, style="Nav.TButton", command=lambda n=name: self.show(n), takefocus=False)
            b.pack(fill="x", pady=1)
            self.nav[name] = b
            self.tk.bind_all(f"<Control-Key-{i}>", lambda e, n=name: self.show(n))
        ttk.Frame(side, style="Sidebar.TFrame").pack(fill="both", expand=True)
        self.project_label = ttk.Label(side, style="Small.TLabel", wraplength=px(170), justify="left")
        self.project_label.pack(anchor="w", padx=px(6))
        Tooltip(self.project_label, lambda: f"Project folder: {self.services.root}\nFile > Open project folder... changes it.")
        ttk.Label(side, text=f"Version {__version__}", style="Small.TLabel").pack(anchor="w", padx=px(6), pady=(px(4), 0))
        ttk.Button(side, text="Settings", style="Small.TButton", command=self.preferences,
                   takefocus=False).pack(anchor="w", padx=px(6), pady=(px(8), 0))
        self.content = ttk.Frame(self.tk, style="Page.TFrame")
        self.content.grid(row=0, column=1, sticky="nsew")
        self.content.rowconfigure(0, weight=1)
        self.content.columnconfigure(0, weight=1)
        bar = ttk.Frame(self.tk, style="Sidebar.TFrame", padding=(px(12), px(4)))
        bar.grid(row=1, column=1, sticky="ew")
        self.status = ttk.Label(bar, text="", style="Small.TLabel")
        self.status.pack(side="left", fill="x", expand=True)
        self._update_project_label()
        self._build_menu()

    def _build_menu(self) -> None:
        menu = tk.Menu(self.tk)
        file = tk.Menu(menu, tearoff=False)
        file.add_command(label="Open project folder...", command=self.choose_root)
        file.add_command(label="Show project folder", command=lambda: open_folder(self.services.root))
        file.add_command(label="Show log files", command=lambda: open_folder(self.log_path.parent))
        file.add_separator()
        file.add_command(label="Settings...", command=self.preferences, accelerator="Ctrl+,")
        file.add_separator()
        file.add_command(label="Quit", command=self.close, accelerator="Ctrl+Q")
        menu.add_cascade(label="File", menu=file)
        view = tk.Menu(menu, tearoff=False)
        for i, (name, label) in enumerate(PAGES, start=1):
            view.add_command(label=label, accelerator=f"Ctrl+{i}", command=lambda n=name: self.show(n))
        view.add_separator()
        games = tk.Menu(view, tearoff=False)
        for g in GAMES.values():
            games.add_radiobutton(label=g.title, value=g.name, variable=self.game,
                                  command=lambda n=g.name: self.set_game(n))
        view.add_cascade(label="Game", menu=games)
        view.add_checkbutton(label="Expert mode", variable=self.expert, command=self._expert_changed)
        view.add_command(label="Settings...", command=self.preferences)
        menu.add_cascade(label="View", menu=view)
        helpm = tk.Menu(menu, tearoff=False)
        helpm.add_command(label="Getting started", command=lambda: self.show("overview", guide=True))
        helpm.add_command(label="Documentation (README)", command=lambda: webbrowser.open(SOURCE_URL + "#readme"))
        helpm.add_command(label="Report a problem", command=lambda: webbrowser.open(SOURCE_URL + "/issues"))
        helpm.add_separator()
        helpm.add_command(label="About HexAlphaZero", command=self.about)
        menu.add_cascade(label="Help", menu=helpm)
        self.tk.configure(menu=menu)
        self.tk.bind_all("<Control-q>", lambda e: self.close())
        self.tk.bind_all("<Control-comma>", lambda e: self.preferences())

    def _update_project_label(self) -> None:
        root = self.services.root
        home = Path.home()
        text = f"~/{root.relative_to(home)}" if home in root.parents else str(root)
        self.project_label.configure(text=f"Project: {text}")

    # ------------------------------------------------------------ navigation
    def page_class(self, name: str):
        from .pages import PAGE_CLASSES
        return PAGE_CLASSES[name]

    def show(self, name: str, **params) -> None:
        if self.current and self.current in self.pages:
            try:
                self.pages[self.current].on_hide()
            except Exception as exc:  # noqa: BLE001
                self.error(exc)
            self.pages[self.current].grid_remove()
        self.current = name
        if name not in self.pages:
            self._create(name)
        for n, b in self.nav.items():
            b.configure(style="NavActive.TButton" if n == name else "Nav.TButton")
        self.pages[name].grid()
        self.settings.set("page", name)
        self.pages[name].on_show(**params)

    def _tick(self) -> None:
        if self.current in self.pages:
            try:
                self.pages[self.current].tick()
            except Exception as exc:  # noqa: BLE001
                self.error(exc)
        self.tk.after(TICK_MS, self._tick)

    def _expert_changed(self) -> None:
        self.settings.set("expert", bool(self.expert.get()))
        for page in self.pages.values():
            page.on_expert(bool(self.expert.get()))

    @property
    def view(self) -> GameView:
        return game_view(self._shown_game)

    def set_game(self, name: str) -> None:
        """Show another game: every page is built again for it (training runs and jobs go on)."""
        if name not in GAMES or name == self._shown_game:
            self.game.set(self._shown_game)
            return
        self._shown_game = name
        self.game.set(name)
        self.game_title.set(GAMES[name].title)
        self.settings.set("game", name)
        current = self.current or "overview"
        self._rebuild_pages()
        self.show(current)
        self.notify(f"Game: {GAMES[name].title}.", "ok")

    def _rebuild_pages(self) -> None:
        for page in self.pages.values():
            try:
                page.on_hide()
            except Exception as exc:  # noqa: BLE001
                log.warning("page %s: %s", type(page).__name__, exc)
            page.destroy()
        self.pages.clear()
        self.current = None
        if not self.smoke_test:
            self.tk.after(800, self._prebuild)

    def _device_changed(self) -> None:
        device = self.device.get()
        self.settings.set("play_device", device)
        self.tasks.run(lambda: self.services.analyzer.set_device(device),
                       lambda r: self.notify(f"Play and analysis now run on {r['device']}."))

    def choose_root(self) -> None:
        folder = filedialog.askdirectory(parent=self.tk, title="Open a HexAlphaZero project folder",
                                         initialdir=str(self.services.root))
        if folder:
            self.switch_root(Path(folder))

    def switch_root(self, folder: Path) -> None:
        for job in self.services.jobs.list():  # matches of the old project end; training runs go on
            if job["state"] == "running":
                self.services.jobs.stop(job["id"])
        self._rebuild_pages()
        self.services = Services(prepare_root(folder))
        self.settings.set("project", str(self.services.root))
        self._update_project_label()
        self.notify(f"Project folder: {self.services.root}")
        self.show("overview")

    # ------------------------------------------------------------ messages and errors
    def notify(self, text: str, kind: str = "info") -> None:
        colour = {"info": theme.MUTED, "ok": theme.GOOD, "warn": theme.WARN, "error": theme.BAD}.get(kind, theme.MUTED)
        self.status.configure(text=text, foreground=colour)
        if self._notify_job:
            self.tk.after_cancel(self._notify_job)
        self._notify_job = self.tk.after(10000, lambda: self.status.configure(text=""))
        if kind == "error":
            log.warning(text)

    def error(self, exc: BaseException) -> None:
        """Expected problems (ServiceError) go to the status bar; anything else is logged and shown."""
        if isinstance(exc, ServiceError):
            self.notify(str(exc), "error")
            return
        detail = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        log.error("unexpected error\n%s", detail)
        if self.smoke_test:
            self.smoke_errors.append(detail)
            return
        self.notify(f"Unexpected error: {exc}", "error")
        if not self._error_dialog_open:
            self._error_dialog_open = True
            try:
                messagebox.showerror("HexAlphaZero", f"Something went wrong:\n\n{type(exc).__name__}: {exc}\n\n"
                                     f"The details are in the log file:\n{self.log_path}\n\nYou can continue working.",
                                     parent=self.tk)
            finally:
                self._error_dialog_open = False

    def _callback_error(self, exc_type, exc, tb) -> None:
        self.error(exc.with_traceback(tb) if exc is not None else exc_type())

    def _thread_error(self, args) -> None:
        log.error("error in thread %s", args.thread.name if args.thread else "?",
                  exc_info=(args.exc_type, args.exc_value, args.exc_traceback))

    def preferences(self) -> None:
        from .preferences import PreferencesDialog
        PreferencesDialog(self)

    def about(self) -> None:
        import torch
        messagebox.showinfo(
            "About HexAlphaZero",
            f"HexAlphaZero {__version__}\nAlphaZero reinforcement learning for the board games Hex and Checkers.\n\n"
            f"Python {sys.version.split()[0]}, PyTorch {torch.__version__}, Tk {self.tk.call('info', 'patchlevel')}\n"
            f"Project folder: {self.services.root}\nLog files: {self.log_path.parent}\n\n"
            "License: GNU AGPL-3.0 or a commercial license (see LICENSING.md).\n"
            f"Source code: {SOURCE_URL}", parent=self.tk)

    # ------------------------------------------------------------ closing
    def close(self) -> None:
        """Close the window. Training runs are separate processes: the user decides what happens to
        them. Matches and analyses end with the window. Closing twice does nothing."""
        if self._closed:
            return
        if not self.smoke_test:
            running = [r["name"] for r in self.services.ws.runs() if r["status"].get("state") == "running"]
            jobs = [j for j in self.services.jobs.list() if j["state"] == "running"]
            if running or jobs:
                choice = self.settings.get("on_close", "ask") if running else "keep"
                pending = dict(self.services.training.pending_device)  # a device switch needs the window
                if choice not in ("keep", "stop", "kill") or (jobs and not running) or pending:
                    choice = CloseDialog(self.tk, running, len(jobs), pending).result
                if choice is None:
                    return
                for j in jobs:
                    self.services.jobs.stop(j["id"])
                for name in running:
                    try:
                        if choice == "stop":
                            self.services.training.stop(name, force=False)
                        elif choice == "kill":
                            self.services.training.stop(name, force=True)
                    except ServiceError as exc:
                        log.warning("could not stop %s: %s", name, exc)
            if self.tk.state() == "normal":
                self.settings.set("geometry", self.tk.geometry())
        self._closed = True
        self.tasks.close()
        log.info("window closed")
        self.tk.destroy()


class CloseDialog(tk.Toplevel):
    """Asks what happens to running training runs when the window is closed."""

    def __init__(self, parent: tk.Tk, runs: list[str], jobs: int, pending: dict[str, str]):
        super().__init__(parent, background=theme.PANEL)
        self.title("Close HexAlphaZero")
        self.result: str | None = None
        self.transient(parent)
        self.resizable(False, False)
        body = ttk.Frame(self, padding=px(18))
        body.pack(fill="both", expand=True)
        lines = []
        if runs:
            lines.append(f"Training is running: {', '.join(runs)}.\n\nTraining runs are separate processes. They can "
                         "keep running without this window; open HexAlphaZero again to watch or stop them.")
            if pending:
                lines.append("A device switch is pending; it only happens while the window is open (the run "
                             "stops after the current iteration instead).")
        if jobs:
            lines.append(f"{jobs} match(es) or tournament(s) are running and will be cancelled.")
        ttk.Label(body, text="\n\n".join(lines), wraplength=px(460), justify="left").pack(anchor="w")
        row = ttk.Frame(body)
        row.pack(fill="x", pady=(px(16), 0))
        buttons = [("Cancel", None, "TButton")]
        if runs:
            buttons = [("Keep training", "keep", "Accent.TButton"), ("Stop after this iteration", "stop", "Warn.TButton"),
                       ("Stop now", "kill", "Danger.TButton"), *buttons]
        else:
            buttons = [("Close", "keep", "Accent.TButton"), *buttons]
        for text, value, style in buttons:
            ttk.Button(row, text=text, style=style, command=lambda v=value: self._done(v)).pack(side="left", padx=(0, px(6)))
        self.protocol("WM_DELETE_WINDOW", lambda: self._done(None))
        self.bind("<Escape>", lambda e: self._done(None))
        self.update_idletasks()
        x = parent.winfo_rootx() + (parent.winfo_width() - self.winfo_width()) // 2
        y = parent.winfo_rooty() + (parent.winfo_height() - self.winfo_height()) // 3
        self.geometry(f"+{max(0, x)}+{max(0, y)}")
        self.grab_set()
        self.wait_window()

    def _done(self, value: str | None) -> None:
        self.result = value
        self.destroy()


def _run_smoke_test(app: App) -> int:
    """Open every page once in every game (CI check of the packaged application); returns the exit code."""
    first = app.view.name
    steps: list[tuple[str, str]] = []
    for game in [first] + [g for g in GAMES if g != first]:
        steps += [(game, name) for name, _ in PAGES]
    steps.append((first, "overview"))

    def step(i: int = 0) -> None:
        if i < len(steps):
            game, page = steps[i]
            if game != app.view.name:
                app.set_game(game)
            app.show(page)
            app.tk.after(400, lambda: step(i + 1))
        else:
            app.expert.set(True)
            app._expert_changed()
            app.tk.after(400, app.close)

    app.tk.after(800, step)
    app.tk.mainloop()
    for err in app.smoke_errors:
        print(err, file=sys.stderr)
    print("smoke test: " + ("FAILED" if app.smoke_errors else f"all {len(PAGES)} pages opened in {len(GAMES)} games"))
    return 1 if app.smoke_errors else 0


def choose_start_root(root: Path | None) -> Path:
    """An explicit folder, else $HEXALPHAZERO_HOME or a project in the current folder, else the project
    opened last, else the default folder."""
    if root is not None:
        return root
    if os.environ.get(HOME_ENV) or looks_like_project(Path.cwd()):
        return default_root()
    last = Settings(config_dir() / "settings.json").get("project")
    if last and Path(last).is_dir():
        return Path(last)
    return default_root()


def run_gui(root: Path | None = None, smoke_test: bool = False) -> int:
    """Open the window and return when it is closed (the exit code of a smoke test)."""
    root = choose_start_root(root)
    try:
        app = App(root, smoke_test=smoke_test)
    except tk.TclError as exc:
        raise SystemExit(f"error: the window cannot be opened ({exc}). On Linux this needs a desktop session "
                         "(DISPLAY); remote machines can use the command line.") from exc
    if smoke_test:
        return _run_smoke_test(app)
    app.tk.mainloop()
    return 0
