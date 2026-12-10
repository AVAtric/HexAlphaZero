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
- update the README, and the `## Unreleased` section at the top of `CHANGELOG.md` when users notice the change;
- keep the interface on Tkinter and the standard library (no GUI or web frameworks), and put logic that
  is not about the window into `hexzero/services/`, where it can be tested without a display.

### Releases

The release executables are built with `python -m PyInstaller packaging/hexalphazero.spec` after
`python packaging/licenses.py notices` (see [.github/workflows/release.yml](.github/workflows/release.yml)).

To publish a release, write `#id<version>` into the message of a commit on `main`, for example
`Improve the wizard texts #id1.1.3` (or `#id1.2.0-beta.1` for a pre-release). GitHub Actions then

1. sets the version in `hexzero/__init__.py` and in the README, and renames the `## Unreleased`
   section of `CHANGELOG.md` to `## 1.1.3`;
2. commits this as `Release 1.1.3` and tags it `v1.1.3`;
3. builds and tests the applications for Windows, macOS and Linux;
4. publishes the release with the three downloads and the CHANGELOG section as notes (without one,
   the commit message). A plain version becomes the latest release; one with a suffix a pre-release.

A version can only be released once. Pushing a tag `v<version>` that matches `hexzero/__init__.py` also
releases, and **Run workflow** on the release workflow builds without releasing.
