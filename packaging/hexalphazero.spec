# PyInstaller build of the HexAlphaZero desktop application.
#
#   python -m PyInstaller packaging/hexalphazero.spec --noconfirm
#
# Result in dist/:
#   macOS    HexAlphaZero.app            (double-click; the command line is HexAlphaZero.app/Contents/MacOS/HexAlphaZero)
#   Windows  HexAlphaZero/HexAlphaZero.exe       (window, no console)
#            HexAlphaZero/hexalphazero-cli.exe   (command line; also used for training processes)
#   Linux    HexAlphaZero/HexAlphaZero          (window, and the command line)
# A folder build (not one-file): PyTorch is large and unpacking it at every start would be slow.
import re
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

ROOT = Path(SPECPATH).parent
PKG = ROOT / "hexzero"
sys.path.insert(0, str(ROOT))
from hexzero import __version__  # noqa: E402

BUNDLE_VERSION = re.match(r"\d+\.\d+\.\d+", __version__).group(0)  # macOS wants numbers only

ICONS = ROOT / "packaging" / "icons"
datas = [(str(PKG / "gui" / "static"), "hexzero/gui/static"),
         (str(ROOT / "build" / "THIRD-PARTY-NOTICES.txt"), "."),
         (str(PKG / "base_templates"), "hexzero/base_templates"),
         (str(PKG / "pretrained"), "hexzero/pretrained"),
         (str(ROOT / "LICENSE"), "."), (str(ROOT / "LICENSING.md"), ".")]
hidden = (collect_submodules("uvicorn") + collect_submodules("hexzero") + collect_submodules("websockets")
          + ["webview"])
# Never bundled: unused heavy packages, and everything under a copyleft license (GNU readline from the
# Python build, Qt bindings, GTK bindings). packaging/licenses.py checks the result.
excludes = ["matplotlib", "tkinter", "_tkinter", "pytest", "IPython", "jupyter", "torch.utils.tensorboard",
            "PIL", "readline", "_readline", "rlcompleter", "_gdbm", "dbm.gnu", "curses", "_curses",
            "PyQt5", "PyQt6", "PySide2", "PySide6", "qtpy", "gi", "webview.platforms.qt", "webview.platforms.gtk",
            "webview.platforms.cef", "webview.platforms.android"]

a = Analysis([str(ROOT / "packaging" / "launcher.py")], pathex=[str(ROOT)], datas=datas,
             hiddenimports=hidden, excludes=excludes, noarchive=False)
pyz = PYZ(a.pure)

icon = {"darwin": ICONS / "HexAlphaZero.icns", "win32": ICONS / "HexAlphaZero.ico"}.get(sys.platform)
icon = str(icon) if icon and icon.exists() else None

gui_exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="HexAlphaZero",
              console=sys.platform.startswith("linux"),  # Linux: no separate console flavour exists
              icon=icon, upx=False)
executables = [gui_exe]
if sys.platform == "win32":
    executables.append(EXE(pyz, a.scripts, [], exclude_binaries=True, name="hexalphazero-cli",
                           console=True, icon=icon, upx=False))

coll = COLLECT(*executables, a.binaries, a.datas, name="HexAlphaZero", upx=False)

if sys.platform == "darwin":
    app = BUNDLE(coll, name="HexAlphaZero.app", icon=icon, bundle_identifier="io.github.avatric.hexalphazero",
                 version=BUNDLE_VERSION,
                 info_plist={"CFBundleShortVersionString": BUNDLE_VERSION, "CFBundleVersion": BUNDLE_VERSION,
                             "NSHighResolutionCapable": True, "LSMinimumSystemVersion": "14.0",
                             "NSHumanReadableCopyright": "Copyright (c) 2026 AVAtric. AGPL-3.0 or commercial license."})
