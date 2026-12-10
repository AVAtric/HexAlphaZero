"""Release helper of the CI workflow (.github/workflows/release.yml). Standard library only.

A commit on main whose message contains ``#id<version>`` releases that version, e.g.
``Better wizard texts #id1.1.3`` or ``#id1.2.0-beta.1`` (a suffix makes a pre-release). The workflow
then sets the version everywhere (``bump``), commits that, tags ``v<version>``, builds the
executables and publishes the release with notes from CHANGELOG.md (``notes``).

    python packaging/release.py version                # 1.0.0-beta.1   (semantic version of the package)
    python packaging/release.py tag                    # v1.0.0-beta.1
    python packaging/release.py from-message "<text>"  # the version requested with #id..., or nothing
    python packaging/release.py bump 1.1.3             # writes the version into the files below
    python packaging/release.py notes 1.1.3            # release notes (CHANGELOG section + downloads)

The package version follows PEP 440 (1.0.0b1); tags, file names and CHANGELOG headings use semantic
versioning (1.0.0-beta.1).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INIT = ROOT / "hexzero" / "__init__.py"
README = ROOT / "README.md"
CHANGELOG = ROOT / "CHANGELOG.md"
REPO = "https://github.com/AVAtric/HexAlphaZero"
STAGES = {"a": "alpha", "b": "beta", "rc": "rc"}
PEP440_STAGES = {v: k for k, v in STAGES.items()}
SEMVER = r"\d+\.\d+\.\d+(?:-(?:alpha|beta|rc)\.\d+)?"
TRIGGER = re.compile(r"#id(" + SEMVER + r")(?![\w.-])")
ASSETS = [("win64", "Windows 10/11, x64"), ("OSXarm64", "macOS 14 or newer, Apple Silicon"),
          ("linux64", "Linux x64 (glibc 2.35 or newer, e.g. Ubuntu 22.04)")]


class ReleaseError(Exception):
    pass


def to_semver(version: str) -> str:
    m = re.fullmatch(r"(\d+\.\d+\.\d+)(?:(a|b|rc)(\d+))?", version)
    if not m:
        raise ReleaseError(f"unsupported package version {version!r}")
    base, stage, num = m.groups()
    return base if not stage else f"{base}-{STAGES[stage]}.{num}"


def to_pep440(version: str) -> str:
    m = re.fullmatch(r"(\d+\.\d+\.\d+)(?:-(alpha|beta|rc)\.(\d+))?", version)
    if not m:
        raise ReleaseError(f"{version!r} is not a version like 1.2.3 or 1.2.3-beta.1")
    base, stage, num = m.groups()
    return base if not stage else f"{base}{PEP440_STAGES[stage]}{num}"


def current() -> str:
    m = re.search(r'__version__\s*=\s*"([^"]+)"', INIT.read_text(encoding="utf-8"))
    if not m:
        raise ReleaseError(f"no __version__ in {INIT}")
    return to_semver(m.group(1))


def from_message(message: str) -> str | None:
    found = TRIGGER.findall(message)
    if len(set(found)) > 1:
        raise ReleaseError(f"the commit message asks for several versions: {', '.join(sorted(set(found)))}")
    return found[0] if found else None


def badge(version: str) -> str:
    return f"badge/download-{version.replace('-', '--')}-"


def _sub_once(pattern: str, repl: str, text: str, what: str) -> str:
    new, n = re.subn(pattern, repl, text, count=1)
    if n != 1:
        raise ReleaseError(f"could not find {what}")
    return new


def bump(version: str) -> list[str]:
    """Write ``version`` into the package, the README and the CHANGELOG; returns the changed files."""
    pep = to_pep440(version)
    changed = []
    text = INIT.read_text(encoding="utf-8")
    new = _sub_once(r'__version__\s*=\s*"[^"]+"', f'__version__ = "{pep}"', text, "__version__")
    if new != text:
        INIT.write_text(new, encoding="utf-8")
        changed.append(str(INIT.relative_to(ROOT)))
    text = README.read_text(encoding="utf-8")
    new = _sub_once(r"\[!\[Download [^\]]+\]\(https://img\.shields\.io/badge/download-.+?-brightgreen\)\]",
                    f"[![Download {version}](https://img.shields.io/{badge(version)}brightgreen)]", text,
                    "the download badge in README.md")
    new = _sub_once(r"The current version is \*\*[^*]+\*\*", f"The current version is **{version}**", new,
                    "'The current version is **...**' in README.md")
    if new != text:
        README.write_text(new, encoding="utf-8")
        changed.append(str(README.relative_to(ROOT)))
    text = CHANGELOG.read_text(encoding="utf-8")
    if not re.search(rf"^## {re.escape(version)}\s*$", text, re.M):
        if re.search(r"^## Unreleased\s*$", text, re.M):
            text = re.sub(r"^## Unreleased\s*$", f"## {version}", text, count=1, flags=re.M)
        else:  # no notes were written: the release notes fall back to the commit message
            text = re.sub(r"^(## )", f"## {version}\n\nSee the commit history.\n\n\\1", text, count=1, flags=re.M)
        CHANGELOG.write_text(text, encoding="utf-8")
        changed.append(str(CHANGELOG.relative_to(ROOT)))
    return changed


def changelog_section(version: str) -> str:
    out, inside = [], False
    for line in CHANGELOG.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            inside = line[3:].strip() == version
            continue
        if inside:
            out.append(line)
    return "\n".join(out).strip()


def notes(version: str, fallback: str = "") -> str:
    body = changelog_section(version)
    if not body or body == "See the commit history.":
        body = TRIGGER.sub("", fallback).strip() or "See the commit history."
    table = "\n".join(f"| `HexAlphaZero-{version}-{name}.zip` | {text} |" for name, text in ASSETS)
    return (f"{body}\n\n### Downloads\n\n| File | For |\n|---|---|\n{table}\n\n"
            f"Unpack the file and start HexAlphaZero; no Python is needed. The source code is attached by "
            f"GitHub below. Installation and first steps: [README]({REPO}#readme).\n")


def main(argv: list[str]) -> int:
    cmd, args = (argv[0], argv[1:]) if argv else ("", [])
    try:
        if cmd == "version":
            print(current())
        elif cmd == "tag":
            print("v" + current())
        elif cmd == "from-message":
            found = from_message(" ".join(args) if args else sys.stdin.read())
            if found:
                print(found)
        elif cmd == "bump" and len(args) == 1:
            for f in bump(args[0]):
                print(f"updated {f}")
        elif cmd == "notes" and args:
            sys.stdout.write(notes(args[0], " ".join(args[1:])))
        else:
            print(__doc__, file=sys.stderr)
            return 2
    except ReleaseError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
