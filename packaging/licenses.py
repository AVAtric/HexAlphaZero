"""License policy and third-party notices of the HexAlphaZero executables.

HexAlphaZero is dual-licensed by its copyright holder: AGPL-3.0, or a commercial license (see
LICENSING.md). Commercial licenses are only possible if no component imposes its own terms, so the
executables may only contain components under permissive licenses (MIT, BSD, Apache, PSF, ISC,
Zlib, ...). Copyleft (GPL, LGPL, AGPL, ...) and noncommercial licenses are refused for components.

    python packaging/licenses.py notices              # writes build/THIRD-PARTY-NOTICES.txt; fails on a refused license
    python packaging/licenses.py check-dist dist      # fails if a refused native library was bundled

The release workflow runs both: the first before PyInstaller (the file is bundled with the app), the
second on the result.
"""
from __future__ import annotations

import re
import sys
import sysconfig
from importlib.metadata import Distribution, distributions
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "build" / "THIRD-PARTY-NOTICES.txt"

# Tools that build the executable but are not part of it. PyInstaller's bootloader, which is part of
# it, is GPL-2.0 with an exception that explicitly allows distributing the result under any license.
BUILD_ONLY = {"pyinstaller", "pyinstaller-hooks-contrib", "altgraph", "macholib", "pefile", "pywin32-ctypes",
              "pip", "setuptools", "wheel", "packaging", "pytest", "pluggy", "iniconfig", "pygments", "pillow",
              "hexzero"}
REFUSED = re.compile(r"\b(A?GPL|LGPL|GNU (Lesser |Affero )?General Public|SSPL|EUPL|OSL|"
                     r"Commons Clause|Non-?Commercial|CC-BY-NC)", re.I)
REFUSED_NATIVE = re.compile(r"(^|[/\\])(lib)?(readline|gdbm|Qt6?\w*|gtk|gdk|webkit2gtk|gnutls|"
                            r"mysqlclient|ffmpeg|x264)[^/\\]*\.(so|dylib|dll)", re.I)
LICENSE_FILE = re.compile(r"(^|/)(LICEN[CS]E|COPYING|NOTICE|AUTHORS|COPYRIGHT)[^/]*$", re.I)


def license_of(dist: Distribution) -> str:
    meta = dist.metadata
    expr = meta.get("License-Expression")
    if expr:
        return expr
    classifiers = [c.split("::")[-1].strip() for c in meta.get_all("Classifier") or [] if c.startswith("License")]
    text = (meta.get("License") or "").strip().splitlines()
    return "; ".join(classifiers) or (text[0][:120] if text else "UNKNOWN")


def bundled() -> list[Distribution]:
    seen, out = set(), []
    for dist in distributions():
        name = (dist.metadata["Name"] or "").lower().replace("_", "-")
        if name and name not in BUILD_ONLY and name not in seen:
            seen.add(name)
            out.append(dist)
    return sorted(out, key=lambda d: d.metadata["Name"].lower())


def license_texts(dist: Distribution) -> list[tuple[str, str]]:
    texts = []
    for f in dist.files or []:
        if LICENSE_FILE.search(str(f)):
            try:
                texts.append((str(f), Path(dist.locate_file(f)).read_text(encoding="utf-8", errors="replace")))
            except OSError:
                pass
    return texts


def python_license() -> str:
    for base in (sys.base_prefix, sysconfig.get_paths()["stdlib"]):
        for cand in (Path(base) / "LICENSE.txt", Path(base) / "LICENSE",
                     Path(sysconfig.get_paths()["stdlib"]) / "LICENSE.txt"):
            if cand.is_file():
                return cand.read_text(encoding="utf-8", errors="replace")
    return "Python Software Foundation License Version 2 (see https://docs.python.org/3/license.html)"


def tcltk_license() -> str:
    """The license of Tcl/Tk (BSD-style), which Python's tkinter brings along for the window."""
    try:
        import tkinter
        library = Path(tkinter.Tcl().eval("info library"))
    except Exception:  # noqa: BLE001 - no Tk in this Python: nothing is bundled
        return ""
    for cand in (library / "license.terms", library.parent / "license.terms"):
        if cand.is_file():
            return cand.read_text(encoding="utf-8", errors="replace")
    return "Tcl/Tk license (BSD-style): https://www.tcl-lang.org/software/tcltk/license.html"


def notices() -> int:
    refused, parts = [], []
    dists = bundled()
    for d in dists:
        lic = license_of(d)
        if REFUSED.search(lic):
            refused.append(f"{d.metadata['Name']} {d.version}: {lic}")
    header = ("HexAlphaZero bundles the following third-party components. Each is used under its own\n"
              "license, reproduced below. HexAlphaZero itself: see LICENSE and LICENSING.md.\n\n")
    summary = "".join(f"  {d.metadata['Name']} {d.version}  ({license_of(d)})\n" for d in dists)
    tk = tcltk_license()
    parts.append(header + f"  Python {sys.version.split()[0]}  (PSF-2.0)\n"
                 + ("  Tcl/Tk  (BSD-style Tcl/Tk license)\n" if tk else "") + summary)
    parts.append(f"{'=' * 78}\nPython {sys.version.split()[0]}\n{'=' * 78}\n{python_license()}")
    if tk:
        parts.append(f"{'=' * 78}\nTcl/Tk (the window toolkit used through Python's tkinter)\n{'=' * 78}\n{tk}")
    for d in dists:
        body = "\n\n".join(f"--- {name}\n{text}" for name, text in license_texts(d)) or f"License: {license_of(d)}"
        parts.append(f"{'=' * 78}\n{d.metadata['Name']} {d.version} ({license_of(d)})\n{'=' * 78}\n{body}")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(dists)} components)")
    for line in refused:
        print(f"REFUSED license: {line}", file=sys.stderr)
    return 1 if refused else 0


def check_dist(folder: Path) -> int:
    bad = [p for p in folder.rglob("*") if REFUSED_NATIVE.search(str(p))]
    for p in bad:
        print(f"REFUSED native library in the build: {p}", file=sys.stderr)
    print(f"checked {sum(1 for _ in folder.rglob('*'))} files in {folder}: {'FAILED' if bad else 'ok'}")
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "notices":
        sys.exit(notices())
    if len(sys.argv) == 3 and sys.argv[1] == "check-dist":
        sys.exit(check_dist(Path(sys.argv[2])))
    sys.exit(__doc__)
