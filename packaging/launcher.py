"""Entry point of the HexAlphaZero executables (PyInstaller). Without arguments the window opens.

The windowed executables have no console: an error that ends the program before or outside the window
is shown in a message box and written to the log folder, so it never disappears silently."""
import sys
import traceback


def _report(text: str) -> None:
    try:
        from hexzero.runtime import config_dir
        folder = config_dir() / "logs"
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / "startup-error.log", "a", encoding="utf-8") as fh:
            fh.write(text + "\n")
    except OSError:
        pass
    if sys.stderr is not None and getattr(sys.stderr, "isatty", lambda: False)():
        return  # started from a terminal: the message is printed there
    try:
        if sys.platform == "win32":
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, text[-3000:], "HexAlphaZero", 0x10)
        else:
            import tkinter
            from tkinter import messagebox
            root = tkinter.Tk()
            root.withdraw()
            messagebox.showerror("HexAlphaZero", text[-3000:])
            root.destroy()
    except Exception:  # noqa: BLE001 - nothing else is left to show it with
        pass


if __name__ == "__main__":
    from hexzero.cli import main
    try:
        main()
    except SystemExit as exc:
        if isinstance(exc.code, str):
            _report(exc.code)
        raise
    except BaseException:
        _report("HexAlphaZero stopped because of an unexpected error:\n\n" + traceback.format_exc())
        raise SystemExit(1)
