# Licensing

Copyright (c) 2026 AVAtric (https://github.com/AVAtric/HexAlphaZero)

HexAlphaZero is dual-licensed. You can use it under either of these licenses:

## 1. GNU Affero General Public License 3.0 (free)

The full text is in [LICENSE](LICENSE). In short:

- Everyone may use, study and modify HexAlphaZero for any purpose, free of charge.
- Whoever **distributes** HexAlphaZero or a modified version of it (as source code or as an
  application), or **lets others use a modified version over a network** (for example a hosted GUI),
  must publish the complete corresponding source code, including their changes, under the AGPL-3.0,
  and keep the copyright and license notices.
- Software that includes or is built on HexAlphaZero and is distributed is covered by the AGPL-3.0 as a
  whole, so its complete source code must be published under the AGPL-3.0 as well.
- There is no warranty.

Private use and changes that you only use yourself carry no obligations.

## 2. Commercial license (paid)

If you want to sell, distribute or host HexAlphaZero or a product that contains or is built on it
**without** publishing your source code under the AGPL-3.0, for example as part of a closed-source
product, you need a commercial license from the copyright holder. It replaces the obligations of the
AGPL-3.0 with terms agreed individually.

For a commercial license, contact AVAtric through https://github.com/AVAtric.

## Development history

HexAlphaZero 1.0.0 is the first release; it and every later version are licensed as described above.
The git history also contains development snapshots from before 1.0.0. The snapshots from commit
`4bd3f19` up to commit `d6755ca` include a `LICENSE.md` with the PolyForm Noncommercial License 1.0.0,
which applies to those snapshots only.

## Third-party components

HexAlphaZero only depends on, and the applications only contain, components under permissive
licenses (MIT, BSD, Apache 2.0, PSF, ISC, Zlib), which are compatible with both the AGPL-3.0 and
commercial licensing. The main ones are PyTorch (BSD-3-Clause), NumPy (BSD-3-Clause), psutil
(BSD-3-Clause), Python (PSF) and Tcl/Tk, the toolkit of the window through Python's tkinter (BSD-style
Tcl/Tk license). PyInstaller, which builds the executables, is GPL-2.0 with an exception that explicitly
allows any license for the programs it builds.

Every application contains `THIRD-PARTY-NOTICES.txt` with the license texts of all bundled components,
including Python and Tcl/Tk. The release build refuses copyleft (GPL, LGPL, AGPL) and noncommercial
licenses, and native libraries such as GNU readline or Qt: see
[`packaging/licenses.py`](packaging/licenses.py). Optional tools that are not part of the applications
(matplotlib, pytest, tensorboard) are also permissively licensed.

## Contributions

Contributions are accepted under the terms in [CONTRIBUTING.md](CONTRIBUTING.md), which allow them to be
offered under both licenses.
