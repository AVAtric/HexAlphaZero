"""Release helper of the CI workflow (.github/workflows/release.yml). Standard library only.

A commit on main whose message contains one of these markers starts the matching action:

    #r1.2.0   release 1.2.0: sets the version, tags v1.2.0, builds, publishes the latest release
    #b1.2.0   beta of 1.2.0: version 1.2.0b<n> (n counts up), tags v1.2.0-beta.<n>, builds and
              publishes a pre-release named "beta1.2.0"
    #v1.2.0   only sets the version 1.2.0 in the code and commits it: no tag, no build, no release

    python packaging/release.py version                 # 1.2.0-beta.1 (semantic version of the package)
    python packaging/release.py from-message "<text>"   # "release 1.2.0", "beta 1.2.0", "version 1.2.0" or nothing
    python packaging/release.py next-beta 1.2.0 <tags>  # 1.2.0-beta.<n>: the first beta number not tagged yet
    python packaging/release.py bump 1.2.0 [--code-only]
    python packaging/release.py title 1.2.0-beta.1      # HexAlphaZero beta1.2.0
    python packaging/release.py notes 1.2.0 "<commit message>"

The package version follows PEP 440 (1.2.0b1); tags, file names and CHANGELOG headings use semantic
versioning (1.2.0-beta.1).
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
MARKER = re.compile(r"(?<![\w#])#([rbv])(\d+\.\d+\.\d+)(?![\w.-])")
KINDS = {"r": "release", "b": "beta", "v": "version"}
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


def from_message(message: str) -> tuple[str, str] | None:
    """(kind, version) asked for by a commit message, or None."""
    found = {(KINDS[k], v) for k, v in MARKER.findall(message)}
    if len(found) > 1:
        raise ReleaseError("the commit message has several release markers: "
                           + ", ".join(f"{k} {v}" for k, v in sorted(found)))
    return found.pop() if found else None


def next_beta(base: str, tags: list[str]) -> str:
    taken = {int(m.group(1)) for t in tags if (m := re.fullmatch(rf"v{re.escape(base)}-beta\.(\d+)", t.strip()))}
    n = 1
    while n in taken:
        n += 1
    return f"{base}-beta.{n}"


def title(version: str) -> str:
    """Release name: "HexAlphaZero 1.2.0", or "HexAlphaZero beta1.2.0" ("beta1.2.0.2" for the second)."""
    m = re.fullmatch(r"(\d+\.\d+\.\d+)-beta\.(\d+)", version)
    if m:
        return f"HexAlphaZero beta{m.group(1)}" + (f".{m.group(2)}" if m.group(2) != "1" else "")
    return f"HexAlphaZero {version}"


def badge(version: str) -> str:
    return f"badge/download-{version.replace('-', '--')}-"


def _sub_once(pattern: str, repl: str, text: str, what: str) -> str:
    new, n = re.subn(pattern, repl, text, count=1)
    if n != 1:
        raise ReleaseError(f"could not find {what}")
    return new


def bump(version: str, code_only: bool = False) -> list[str]:
    """Write ``version`` into the package and, unless ``code_only``, into the README (download badge and
    text; full releases only) and the CHANGELOG (``## Unreleased`` becomes ``## <version>``). Returns the
    changed files."""
    pep = to_pep440(version)
    changed = []
    text = INIT.read_text(encoding="utf-8")
    new = _sub_once(r'__version__\s*=\s*"[^"]+"', f'__version__ = "{pep}"', text, "__version__")
    if new != text:
        INIT.write_text(new, encoding="utf-8")
        changed.append(str(INIT.relative_to(ROOT)))
    if code_only:
        return changed
    if "-" not in version:  # the README advertises full releases only
        text = README.read_text(encoding="utf-8")
        new = _sub_once(r'badge/download-[^"]+?-brightgreen" alt="Download [^"]+"',
                        f'{badge(version)}brightgreen" alt="Download {version}"', text,
                        "the download badge in README.md")
        new = _sub_once(r"The current version is \*\*[^*]+\*\*", f"The current version is **{version}**", new,
                        "'The current version is **...**' in README.md")
        new, files = re.subn(r"HexAlphaZero-\d+\.\d+\.\d+(?:-[a-z]+\.\d+)?-(win64|OSXarm64|linux64)\.zip",
                             lambda m: f"HexAlphaZero-{version}-{m.group(1)}.zip", new)
        if not files:
            raise ReleaseError("could not find the download links in README.md")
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
        body = MARKER.sub("", fallback).strip() or "See the commit history."
    table = "\n".join(f"| `HexAlphaZero-{version}-{name}.zip` | {text} |" for name, text in ASSETS)
    beta = ("This is a **beta** for testing: please report problems as "
            f"[GitHub issues]({REPO}/issues).\n\n" if "-beta." in version else "")
    return (f"{beta}{body}\n\n### Downloads\n\n| File | For |\n|---|---|\n{table}\n\n"
            f"Unpack the file and start HexAlphaZero; no Python is needed. The source code is attached by "
            f"GitHub below. Installation and first steps: [README]({REPO}#readme).\n")


def main(argv: list[str]) -> int:
    cmd, args = (argv[0], argv[1:]) if argv else ("", [])
    try:
        if cmd == "version":
            print(current())
        elif cmd == "from-message":
            found = from_message(" ".join(args) if args else sys.stdin.read())
            if found:
                print(*found)
        elif cmd == "next-beta" and args:
            print(next_beta(args[0], " ".join(args[1:]).split()))
        elif cmd == "bump" and args:
            for f in bump(args[0], code_only="--code-only" in args[1:]):
                print(f"updated {f}")
        elif cmd == "title" and len(args) == 1:
            print(title(args[0]))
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
