# Contributing

Thank you for helping to improve HexAlphaZero.

## License of contributions

HexAlphaZero is dual-licensed: under the [GNU AGPL-3.0](LICENSE) and under commercial licenses from its
copyright holder (see [LICENSING.md](LICENSING.md)). To keep that possible, every contribution has to be
licensable on both terms. By submitting a contribution (a pull request, patch, issue attachment or
any other material) you agree that:

1. you wrote it yourself, or have the right to submit it under these terms;
2. you grant the copyright holder of HexAlphaZero (AVAtric) a perpetual, worldwide, non-exclusive,
   royalty-free, irrevocable license to use, modify, sublicense and distribute it as part of
   HexAlphaZero under any license, including the AGPL-3.0 and commercial licenses;
3. it adds no dependency, code or asset under a copyleft (GPL, LGPL, AGPL and similar) or
   noncommercial license. Permissive licenses such as MIT, BSD, Apache 2.0, PSF, ISC or Zlib are fine.

## Development

Set up Python 3.14 as described in the README ("Installation from source"), then:

```bash
python -m pip install -r requirements.txt
python -m pytest                 # all tests must pass
python main.py                   # the GUI
```

A pull request should

- keep to one topic and describe what it changes and why;
- add or adapt tests for changed behaviour (GitHub Actions runs them on Linux, Windows and macOS);
- update the README or the [wiki](https://github.com/AVAtric/HexAlphaZero/wiki/Home) (a separate repository: `HexAlphaZero.wiki.git`), and the `## Unreleased` section at the top of `CHANGELOG.md` when users notice the change;
- keep the interface on Tkinter and the standard library (no GUI or web frameworks), and put logic that
  is not about the window into `hexzero/services/`, where it can be tested without a display.

### Releases

The release executables are built with `python -m PyInstaller packaging/hexalphazero.spec` after
`python packaging/licenses.py notices` (see [.github/workflows/release.yml](.github/workflows/release.yml)).

Releases start from a marker in the message of the newest commit of a push to `main`. Only one
marker per message is allowed, and it must stand on its own (`#r1.2.0`, not `#r1.2.0x`):

| Marker | Example | What GitHub Actions does |
|---|---|---|
| `#r<version>` | `Better wizard texts #r1.2.0` | **Release**: sets 1.2.0 in `hexzero/__init__.py`, in the README and in `CHANGELOG.md` (the `## Unreleased` section becomes `## 1.2.0`), commits `Release 1.2.0`, tags `v1.2.0`, builds and tests the applications for Windows, macOS and Linux, and publishes the latest release "HexAlphaZero 1.2.0" with the three downloads and the CHANGELOG section as notes (without one, the commit message). |
| `#b<version>` | `Try the new search #b1.2.0` | **Beta**: the same as version `1.2.0-beta.<n>` (package version `1.2.0b<n>`; n counts up with every beta of 1.2.0), published as the pre-release "HexAlphaZero beta1.2.0" (the second as "beta1.2.0.2"). The README keeps pointing to the latest full release. |
| `#v<version>` | `Start 1.3 #v1.3.0` | **Version only**: sets 1.3.0 in `hexzero/__init__.py` and commits `Version 1.3.0`. Nothing is tagged, built or released; a later `#r1.3.0` releases it. |

A version (and every beta number) can only be released once. Pushing a tag `v<version>` that matches
`hexzero/__init__.py` also releases, and **Run workflow** on the release workflow builds without
releasing. The logic is in [`packaging/release.py`](packaging/release.py) and tested in
`tests/test_release.py`.
