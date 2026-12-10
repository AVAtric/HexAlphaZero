"""Colours, fonts and the ttk theme of the desktop application (dark, high-DPI aware)."""
from __future__ import annotations

import sys
import tkinter as tk
import tkinter.font as tkfont
from tkinter import ttk

BG = "#0e1016"
PANEL = "#161a23"
PANEL_2 = "#1d2230"
BORDER = "#2a3142"
TEXT = "#e6e9ef"
MUTED = "#8a93a6"
ACCENT = "#7c9cff"
ACCENT_DARK = "#5b78d6"
X_COLOUR = "#d9573f"   # close to the red stone picture, bright enough for text on the dark background
O_COLOUR = "#3f86d0"   # close to the blue stone picture
X_LIGHT = "#f4b2a3"    # numbers and marks on red stones
O_LIGHT = "#a9cdf2"    # numbers and marks on blue stones
GOOD = "#3dd68c"
WARN = "#f5a524"
BAD = "#f2555a"
CELL = "#262c3b"
CELL_HOVER = "#323a4e"
SERIES = ["#7c9cff", "#d9573f", "#3dd68c", "#f5a524", "#c084fc", "#3f86d0", "#f472b6", "#94a3b8"]
STATE_COLOURS = {"running": ACCENT, "active": ACCENT, "finished": GOOD, "stopped": WARN, "interrupted": WARN,
                 "error": BAD, "idle": MUTED, "unknown": MUTED, "launching": ACCENT}

_scale = 1.0
_FONTS: dict[str, tkfont.Font] = {}


def px(value: float) -> int:
    """Logical pixels -> screen pixels (Windows and Linux report their DPI; macOS scales by itself)."""
    return max(1, round(value * _scale))


def enable_high_dpi() -> None:
    """Sharp text on high-DPI Windows screens (must run before the first Tk window exists)."""
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass


TEXT_SIZES = {"small": -1, "normal": 0, "large": 2, "larger": 4}


def apply(root: tk.Tk, text_size: str = "normal") -> None:
    """Install fonts, the 'hexalphazero' ttk theme and colours of the classic Tk widgets."""
    global _scale
    _scale = 1.0 if sys.platform == "darwin" else max(1.0, root.winfo_fpixels("1i") / 96.0)
    base = (13 if sys.platform == "darwin" else 10) + TEXT_SIZES.get(text_size, 0)
    _scale *= 1 + 0.08 * TEXT_SIZES.get(text_size, 0)  # spacing grows with the text
    default = tkfont.nametofont("TkDefaultFont")
    family = {"win32": "Segoe UI"}.get(sys.platform, default.actual("family"))
    for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont"):
        tkfont.nametofont(name).configure(family=family, size=base)
    tkfont.nametofont("TkFixedFont").configure(size=base - (2 if sys.platform == "darwin" else 1))
    for name, size, weight in (("HexTitle", base + 7, "bold"), ("HexH2", base + 1, "bold"),
                               ("HexBig", base + 8, "bold"), ("HexBold", base, "bold"),
                               ("HexSmall", base - (2 if sys.platform == "darwin" else 1), "normal"),
                               ("HexLabel", base - (2 if sys.platform == "darwin" else 1), "bold")):
        try:
            tkfont.nametofont(name).configure(family=family, size=size, weight=weight)
        except tk.TclError:  # keep a reference: Tk deletes a named font with its Python object
            _FONTS[name] = tkfont.Font(root, name=name, family=family, size=size, weight=weight)

    root.configure(background=BG)
    for pattern, value in (("*TCombobox*Listbox.background", PANEL_2), ("*TCombobox*Listbox.foreground", TEXT),
                           ("*TCombobox*Listbox.selectBackground", ACCENT),
                           ("*TCombobox*Listbox.selectForeground", BG), ("*Menu.background", PANEL),
                           ("*Menu.foreground", TEXT), ("*Menu.activeBackground", ACCENT),
                           ("*Menu.activeForeground", BG)):
        root.option_add(pattern, value)

    style = ttk.Style(root)
    if "hexalphazero" not in style.theme_names():
        style.theme_create("hexalphazero", parent="clam")
    style.theme_use("hexalphazero")
    pad = (px(12), px(6))
    style.configure(".", background=PANEL, foreground=TEXT, fieldbackground=PANEL_2, bordercolor=BORDER,
                    lightcolor=PANEL_2, darkcolor=PANEL_2, troughcolor=BORDER, focuscolor=ACCENT,
                    selectbackground=ACCENT, selectforeground=BG, insertcolor=TEXT, arrowcolor=TEXT,
                    font="TkDefaultFont")
    style.map(".", foreground=[("disabled", MUTED)])
    # frames
    style.configure("TFrame", background=PANEL)
    style.configure("Page.TFrame", background=BG)
    style.configure("Sidebar.TFrame", background=PANEL)
    style.configure("Card.TFrame", background=PANEL, bordercolor=BORDER, relief="solid", borderwidth=1)
    style.configure("Inset.TFrame", background=PANEL_2)
    # labels
    style.configure("TLabel", background=PANEL, foreground=TEXT)
    for prefix, bg in (("", PANEL), ("Page.", BG), ("Inset.", PANEL_2)):
        style.configure(f"{prefix}Muted.TLabel", background=bg, foreground=MUTED)
        style.configure(f"{prefix}Title.TLabel", background=bg, foreground=TEXT, font="HexTitle")
        style.configure(f"{prefix}H2.TLabel", background=bg, foreground=TEXT, font="HexH2")
        style.configure(f"{prefix}Small.TLabel", background=bg, foreground=MUTED, font="HexSmall")
        style.configure(f"{prefix}Big.TLabel", background=bg, foreground=TEXT, font="HexBig")
        style.configure(f"{prefix}Bold.TLabel", background=bg, foreground=TEXT, font="HexBold")
        style.configure(f"{prefix}Plain.TLabel", background=bg, foreground=TEXT)
    for name, colour in (("Good", GOOD), ("Warn", WARN), ("Bad", BAD), ("Accent", ACCENT),
                         ("X", X_COLOUR), ("O", O_COLOUR)):
        style.configure(f"{name}.TLabel", background=PANEL, foreground=colour)
        style.configure(f"{name}Bold.TLabel", background=PANEL, foreground=colour, font="HexBold")
    style.configure("StatKey.TLabel", background=PANEL_2, foreground=MUTED, font="HexSmall")
    style.configure("StatValue.TLabel", background=PANEL_2, foreground=TEXT, font="HexBold")
    style.configure("Brand.TLabel", background=PANEL, foreground=TEXT, font="HexH2")
    # buttons
    style.configure("TButton", background=PANEL_2, foreground=TEXT, bordercolor=BORDER, padding=pad,
                    lightcolor=PANEL_2, darkcolor=PANEL_2, focusthickness=1, anchor="center")
    style.map("TButton", background=[("disabled", PANEL), ("pressed", BORDER), ("active", "#252b3b")],
              bordercolor=[("active", ACCENT), ("focus", ACCENT)], foreground=[("disabled", MUTED)])
    style.configure("Accent.TButton", background=ACCENT, foreground=BG, bordercolor=ACCENT,
                    lightcolor=ACCENT, darkcolor=ACCENT, font="HexBold")
    style.map("Accent.TButton", background=[("disabled", BORDER), ("pressed", ACCENT_DARK), ("active", "#93adff")],
              foreground=[("disabled", MUTED)])
    for name, colour in (("Danger", BAD), ("Warn", WARN)):
        style.configure(f"{name}.TButton", foreground=colour)
        style.map(f"{name}.TButton", foreground=[("disabled", MUTED)])
    style.configure("Small.TButton", padding=(px(8), px(2)), font="HexSmall")
    style.configure("Nav.TButton", background=PANEL, foreground=MUTED, bordercolor=PANEL, lightcolor=PANEL,
                    darkcolor=PANEL, anchor="w", padding=(px(14), px(8)))
    style.map("Nav.TButton", background=[("active", PANEL_2)], foreground=[("active", TEXT)],
              bordercolor=[("active", PANEL), ("focus", PANEL)])
    style.configure("NavActive.TButton", background=PANEL_2, foreground=TEXT, bordercolor=PANEL_2,
                    lightcolor=PANEL_2, darkcolor=PANEL_2, anchor="w", padding=(px(14), px(8)), font="HexBold")
    style.map("NavActive.TButton", bordercolor=[("focus", PANEL_2)])
    # check and radio buttons
    for widget in ("TCheckbutton", "TRadiobutton"):
        style.configure(widget, background=PANEL, foreground=TEXT, indicatorbackground=BG,
                        indicatorforeground=ACCENT, upperbordercolor=BORDER, lowerbordercolor=BORDER)
        style.map(widget, background=[("active", PANEL)], indicatorbackground=[("selected", ACCENT), ("active", BORDER)],
                  indicatorforeground=[("selected", BG)])
        style.configure(f"Inset.{widget}", background=PANEL_2)
        style.map(f"Inset.{widget}", background=[("active", PANEL_2)])
    # inputs
    for widget in ("TEntry", "TSpinbox", "TCombobox"):
        style.configure(widget, fieldbackground=PANEL_2, foreground=TEXT, bordercolor=BORDER,
                        lightcolor=PANEL_2, darkcolor=PANEL_2, padding=(px(6), px(4)), arrowsize=px(12))
        style.map(widget, bordercolor=[("focus", ACCENT)], fieldbackground=[("disabled", PANEL), ("readonly", PANEL_2)],
                  foreground=[("disabled", MUTED)], lightcolor=[("focus", PANEL_2)])
    style.configure("TSpinbox", background=PANEL_2)
    style.configure("TCombobox", background=PANEL_2)
    style.map("TCombobox", selectbackground=[("readonly", PANEL_2)], selectforeground=[("readonly", TEXT)])
    # lists and tables
    style.configure("Treeview", background=PANEL_2, fieldbackground=PANEL_2, foreground=TEXT, bordercolor=BORDER,
                    rowheight=px(26) if sys.platform != "darwin" else 24, lightcolor=PANEL_2, darkcolor=PANEL_2)
    style.map("Treeview", background=[("selected", "#2c3550")], foreground=[("selected", TEXT)])
    style.configure("Treeview.Heading", background=PANEL, foreground=MUTED, bordercolor=BORDER, relief="flat",
                    lightcolor=PANEL, darkcolor=PANEL, padding=(px(6), px(4)), font="HexSmall")
    style.map("Treeview.Heading", background=[("active", PANEL_2)])
    # other
    style.configure("TNotebook", background=BG, bordercolor=BORDER, tabmargins=0)
    style.configure("TNotebook.Tab", background=PANEL, foreground=MUTED, bordercolor=BORDER,
                    lightcolor=PANEL, darkcolor=PANEL, padding=(px(14), px(6)))
    style.map("TNotebook.Tab", background=[("selected", PANEL_2)], foreground=[("selected", TEXT)],
              lightcolor=[("selected", ACCENT)])
    style.configure("Horizontal.TProgressbar", background=ACCENT, troughcolor=BORDER, bordercolor=BORDER,
                    lightcolor=ACCENT, darkcolor=ACCENT, thickness=px(6))
    for orient in ("Vertical", "Horizontal"):
        style.configure(f"{orient}.TScrollbar", background=PANEL_2, troughcolor=PANEL, bordercolor=PANEL,
                        lightcolor=PANEL_2, darkcolor=PANEL_2, arrowcolor=MUTED, gripcount=0)
        style.map(f"{orient}.TScrollbar", background=[("active", BORDER)])
    style.configure("Horizontal.TScale", background=ACCENT, troughcolor=BORDER, bordercolor=BORDER,
                    lightcolor=ACCENT, darkcolor=ACCENT)
    style.configure("TLabelframe", background=PANEL, bordercolor=BORDER)
    style.configure("TLabelframe.Label", background=PANEL, foreground=MUTED, font="HexSmall")
    style.configure("TSeparator", background=BORDER)
    style.configure("TPanedwindow", background=BG)


def text_widget_options() -> dict:
    """Colours of tk.Text widgets (logs, TOML editor)."""
    return {"background": PANEL_2, "foreground": TEXT, "insertbackground": TEXT, "selectbackground": ACCENT,
            "selectforeground": BG, "relief": "flat", "borderwidth": 0, "highlightthickness": 1,
            "highlightbackground": BORDER, "highlightcolor": ACCENT, "padx": px(8), "pady": px(6)}
