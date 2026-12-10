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
- update the README and the topmost section of `CHANGELOG.md` when users notice the change;
- keep the frontend free of external libraries (plain ES modules in `hexzero/gui/static/js/`).

The release executables are built with `python -m PyInstaller packaging/hexalphazero.spec` after
`python packaging/licenses.py notices` (see [.github/workflows/release.yml](.github/workflows/release.yml)).
A release is published by pushing a tag `v<version>` that matches `hexzero/__init__.py`; the README must
name that version and `CHANGELOG.md` must have a section for it.
