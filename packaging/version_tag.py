"""Git tag (or CHANGELOG heading) of the version in hexzero/__init__.py.

The package version follows PEP 440 (1.0.0b1), tags and CHANGELOG headings follow semantic
versioning (v1.0.0-beta.1, 1.0.0-beta.1). Reads the file instead of importing the package, so it
also works without the dependencies installed.

    python packaging/version_tag.py              # v1.0.0-beta.1
    python packaging/version_tag.py --changelog  # 1.0.0-beta.1
"""
import re
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parent.parent / "hexzero" / "__init__.py"
STAGES = {"a": "alpha", "b": "beta", "rc": "rc"}


def semver(version: str) -> str:
    m = re.fullmatch(r"(\d+\.\d+\.\d+)(?:(a|b|rc)(\d+))?", version)
    if not m:
        raise SystemExit(f"unsupported version {version!r}")
    base, stage, num = m.groups()
    return base if not stage else f"{base}-{STAGES[stage]}.{num}"


if __name__ == "__main__":
    version = re.search(r'__version__\s*=\s*"([^"]+)"', SOURCE.read_text(encoding="utf-8")).group(1)
    print(("" if "--changelog" in sys.argv else "v") + semver(version))
