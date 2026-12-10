"""The release helper behind the #r / #b / #v commit markers (packaging/release.py)."""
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


def test_commit_message_markers():
    assert release.from_message("Better texts #r1.1.3") == ("release", "1.1.3")
    assert release.from_message("Fix\n\nDetails.\n\n#b1.2.0") == ("beta", "1.2.0")
    assert release.from_message("#v2.0.0 and again #v2.0.0") == ("version", "2.0.0")
    for text in ("no release", "#r1.1", "#r1.1.3x", "#r1.1.3.4", "issue #12", "x#r1.0.0", "##r1.0.0"):
        assert release.from_message(text) is None, text
    with pytest.raises(release.ReleaseError):
        release.from_message("#r1.1.3 #b1.1.3")


def test_beta_numbers_and_titles():
    assert release.next_beta("1.2.0", []) == "1.2.0-beta.1"
    assert release.next_beta("1.2.0", ["v1.2.0-beta.1", "v1.2.0-beta.2", "v1.1.0-beta.3"]) == "1.2.0-beta.3"
    assert release.title("1.2.0") == "HexAlphaZero 1.2.0"
    assert release.title("1.2.0-beta.1") == "HexAlphaZero beta1.2.0"
    assert release.title("1.2.0-beta.2") == "HexAlphaZero beta1.2.0.2"


def test_bump_and_notes(tmp_path, monkeypatch):
    init, readme, log = tmp_path / "__init__.py", tmp_path / "README.md", tmp_path / "CHANGELOG.md"
    init.write_text('__all__ = []\n__version__ = "1.0.0"  # comment\n')
    readme.write_text('<img src="https://img.shields.io/badge/download-1.0.0-brightgreen" alt="Download 1.0.0">\n'
                      "The current version is **1.0.0**. More.\n"
                      '<a href="x/HexAlphaZero-1.0.0-win64.zip">HexAlphaZero-1.0.0-win64.zip</a> '
                      '<a href="x/HexAlphaZero-1.0.0-linux64.zip">\n')
    log.write_text("# Changelog\n\n## Unreleased\n\n- New window.\n\n## 1.0.0\n\n- First.\n")
    monkeypatch.setattr(release, "ROOT", tmp_path)
    monkeypatch.setattr(release, "INIT", init)
    monkeypatch.setattr(release, "README", readme)
    monkeypatch.setattr(release, "CHANGELOG", log)
    assert len(release.bump("1.1.0-beta.2")) == 2
    assert '__version__ = "1.1.0b2"  # comment' in init.read_text() and release.current() == "1.1.0-beta.2"
    notes = release.notes("1.1.0-beta.2", "msg #b1.1.0")
    assert "- New window." in notes and "HexAlphaZero-1.1.0-beta.2-win64.zip" in notes
    assert release.notes("1.0.0").startswith("- First.")
    assert "beta" in release.notes("1.1.0-beta.2")
    assert "badge/download-1.1.0--beta.2" not in readme.read_text()  # betas do not change the README
    release.bump("1.1.1")  # no Unreleased section: the commit message becomes the notes
    assert release.notes("1.1.1", "Small fix #r1.1.1").startswith("Small fix")
    assert "badge/download-1.1.1-brightgreen\" alt=\"Download 1.1.1\"" in readme.read_text()
    assert readme.read_text().count("HexAlphaZero-1.1.1-") == 3 and "1.0.0" not in readme.read_text()
    assert release.bump("1.2.0", code_only=True) == ["__init__.py"] and "## 1.2.0" not in log.read_text()
