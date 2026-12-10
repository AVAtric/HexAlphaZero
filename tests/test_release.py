"""The release helper behind the "#id<version>" commit trigger (packaging/release.py)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packaging"))
import release  # noqa: E402


def test_versions_convert_both_ways():
    for semver, pep in (("1.1.3", "1.1.3"), ("1.2.0-beta.1", "1.2.0b1"), ("2.0.0-rc.2", "2.0.0rc2"),
                        ("1.0.0-alpha.3", "1.0.0a3")):
        assert release.to_pep440(semver) == pep and release.to_semver(pep) == semver
    with pytest.raises(release.ReleaseError):
        release.to_pep440("1.2")
    assert release.badge("1.2.0-beta.1") == "badge/download-1.2.0--beta.1-"


def test_commit_message_trigger():
    assert release.from_message("Better texts #id1.1.3") == "1.1.3"
    assert release.from_message("Fix\n\nDetails.\n\n#id1.2.0-beta.1") == "1.2.0-beta.1"
    assert release.from_message("#id1.1.3 and again #id1.1.3") == "1.1.3"
    for text in ("no release", "#id1.1", "#id1.1.3x", "#id1.1.3.4", "issue #12"):
        assert release.from_message(text) is None, text
    with pytest.raises(release.ReleaseError):
        release.from_message("#id1.1.3 #id1.1.4")


def test_bump_and_notes(tmp_path, monkeypatch):
    init, readme, log = tmp_path / "__init__.py", tmp_path / "README.md", tmp_path / "CHANGELOG.md"
    init.write_text('__all__ = []\n__version__ = "1.0.0"  # comment\n')
    readme.write_text("[![Download 1.0.0](https://img.shields.io/badge/download-1.0.0-brightgreen)](x)\n"
                      "The current version is **1.0.0**. More.\n")
    log.write_text("# Changelog\n\n## Unreleased\n\n- New window.\n\n## 1.0.0\n\n- First.\n")
    monkeypatch.setattr(release, "ROOT", tmp_path)
    monkeypatch.setattr(release, "INIT", init)
    monkeypatch.setattr(release, "README", readme)
    monkeypatch.setattr(release, "CHANGELOG", log)
    assert len(release.bump("1.1.0-beta.2")) == 3
    assert '__version__ = "1.1.0b2"  # comment' in init.read_text() and release.current() == "1.1.0-beta.2"
    assert "badge/download-1.1.0--beta.2-brightgreen" in readme.read_text()
    assert "The current version is **1.1.0-beta.2**. More." in readme.read_text()
    notes = release.notes("1.1.0-beta.2", "msg #id1.1.0-beta.2")
    assert notes.startswith("- New window.") and "HexAlphaZero-1.1.0-beta.2-win64.zip" in notes
    assert release.notes("1.0.0").startswith("- First.")
    release.bump("1.1.1")  # no Unreleased section: the commit message becomes the notes
    assert release.notes("1.1.1", "Small fix #id1.1.1").startswith("Small fix")
