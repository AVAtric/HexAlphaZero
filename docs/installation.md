[Documentation](README.md) - [Main README](../README.md)

# Installation from source

## Requirements

| | |
|---|---|
| Python | **3.14** (older versions are not supported). The commands below pin 3.14 on purpose: a bare `python3 -m venv` uses whatever version happens to be installed. |
| OS | macOS 14 (Sonoma) or newer on Apple Silicon, Linux (x86-64 or ARM64), Windows 10/11 (x86-64, or ARM64 with the CPU build of PyTorch). The ready-made applications cover macOS on Apple Silicon, Windows x64 and Linux x64; ARM64 Linux and Windows use the source installation. Current PyTorch has no builds for Intel Macs or older macOS versions. |
| Hardware | Any modern CPU is enough for the 5x5 and 7x7 templates. An Apple Silicon or NVIDIA GPU speeds up training of larger networks (9x9, 11x11). |
| Disk | About 2 GB for PyTorch and the other packages |
| Tools | [git](https://git-scm.com/downloads) (or download the ZIP from GitHub) |

## 1. Get the code

```bash
git clone https://github.com/AVAtric/HexAlphaZero.git
cd HexAlphaZero
```

Or download **Source code (zip)** from the [latest release](https://github.com/AVAtric/HexAlphaZero/releases/latest),
unzip it and open a terminal in the unzipped folder.

All further commands are run from this folder.

## 2. Create an environment with Python 3.14

Pick **one** of the options. Conda (Miniforge) is the easiest way to get an exact Python version on
every operating system.

<details open>
<summary><b>Option A: conda / Miniforge (macOS, Linux, Windows)</b></summary>

Install [Miniforge](https://github.com/conda-forge/miniforge) (or use an existing Anaconda/Miniconda), then:

```bash
conda create -n hexalphazero python=3.14 -y
conda activate hexalphazero
```

On Windows run this in the "Miniforge Prompt". Install the packages with `pip` (next step), not
`conda install`: the versions in `requirements.txt` are the official PyPI builds.
</details>

<details>
<summary><b>Option B: venv on macOS</b></summary>

Install Python 3.14 from [python.org](https://www.python.org/downloads/macos/) or with Homebrew
(`brew install python@3.14`), then:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
```
</details>

<details>
<summary><b>Option B: venv on Linux</b></summary>

Install Python 3.14 and its `venv` module with your package manager, for example:

```bash
sudo dnf install python3.14                   # Fedora
sudo apt install python3.14 python3.14-venv   # Debian/Ubuntu releases that ship 3.14
```

If your distribution does not ship Python 3.14 yet (Ubuntu 24.04 ships 3.12), use option A or C,
which install 3.14 for this project only. Then:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
```
</details>

<details>
<summary><b>Option B: venv on Windows (PowerShell)</b></summary>

Install Python 3.14 from [python.org](https://www.python.org/downloads/windows/) (it includes the
`py` launcher), then:

```powershell
py -3.14 -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell refuses to run the activation script, allow it once for your user:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
</details>

<details>
<summary><b>Option C: uv (macOS, Linux, Windows)</b></summary>

[uv](https://docs.astral.sh/uv/) downloads the requested Python version by itself:

```bash
uv venv --python 3.14 .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

In step 3 use `uv pip install -r requirements.txt` instead of `python -m pip install ...`.
</details>

Check that the environment is active and uses the right version:

```bash
python --version                 # Python 3.14.x
```

## 3. Install the packages

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

This installs current versions of PyTorch, NumPy, psutil, matplotlib and pytest (see
[`requirements.txt`](../requirements.txt)). The window uses Tkinter, which comes with Python. Only some
Linux distributions ship it as a separate package: if `python -c "import tkinter"` fails, install it
(Debian/Ubuntu: `sudo apt install python3-tk`, Fedora: `sudo dnf install python3-tkinter`; conda and
uv environments include it).

**GPU support**

- **Apple Silicon (M1 and newer):** nothing to do; PyTorch uses the GPU through `mps`.
- **NVIDIA on Linux:** the default PyTorch wheels from PyPI include CUDA support; you only need a
  recent NVIDIA driver.
- **NVIDIA on Windows:** the default PyTorch wheel is CPU-only. Install the CUDA build with the command
  from the [PyTorch "Get Started" page](https://pytorch.org/get-started/locally/) (select pip,
  Windows, CUDA), then run `python -m pip install -r requirements.txt` again.

Optional: `python -m pip install -e .` additionally installs a `hexalphazero` command
(`hexalphazero train ...` instead of `python -m hexzero train ...`). `python -m pip install tensorboard` enables
TensorBoard logs of the training metrics.

## 4. Verify the installation

```bash
python -c "import torch; print(torch.__version__, 'cuda:', torch.cuda.is_available(), 'mps:', torch.backends.mps.is_available())"
python -m pytest                 # about 20 s; all tests should pass
```

## Updating

```bash
git pull
python -m pip install --upgrade -r requirements.txt
```

Restart HexAlphaZero afterwards. Training runs and checkpoints are kept.
