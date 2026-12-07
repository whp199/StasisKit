# SPDX-License-Identifier: AGPL-3.0-or-later
"""Frozen Windows entry point for StasisKit.exe (PyInstaller --onefile --windowed)."""

import multiprocessing as mp
import os
import sys
import traceback

_CLI_FLAGS = frozenset({
    "-h", "--help", "--version", "--list", "--init-config",
    "--snapshot", "--export-audio", "--console",
})


def _wants_cli(argv):
    return any(a in _CLI_FLAGS or a.startswith(("--snapshot=", "--export-audio=")) for a in argv)


def _setup_stdio(argv):
    """Ensure sys.stdout / sys.stderr are writable even in a GUI-subsystem (--windowed) exe."""
    if sys.platform != "win32":
        return
    if sys.stdout is not None and sys.stderr is not None:
        for stream in (sys.stdout, sys.stderr):
            reconf = getattr(stream, "reconfigure", None)
            if reconf is not None:
                try:
                    reconf(encoding="utf-8", errors="replace")
                except Exception:
                    pass
        return
    attached = False
    if _wants_cli(argv):
        try:
            import ctypes
            k32 = ctypes.WinDLL("kernel32")
            k32.AttachConsole.argtypes = [ctypes.c_uint32]
            k32.AttachConsole.restype = ctypes.c_int32
            if k32.AttachConsole(0xFFFFFFFF):  # ATTACH_PARENT_PROCESS
                sys.stdout = open("CONOUT$", "w", encoding="utf-8", errors="replace")
                sys.stderr = open("CONOUT$", "w", encoding="utf-8", errors="replace")
                if sys.stdin is None:
                    sys.stdin = open("CONIN$", "r", encoding="utf-8", errors="replace")
                attached = True
        except OSError:
            pass
    if not attached:
        if sys.stdout is None:
            sys.stdout = open(os.devnull, "w", encoding="utf-8")
        if sys.stderr is None:
            sys.stderr = open(os.devnull, "w", encoding="utf-8")


def _show_fatal(exc):
    """Write a crash log and show a friendly Windows dialog instead of closing silently."""
    tb = "".join(traceback.format_exception(exc))
    log_path = None
    try:
        from stasiskit.config import cache_dir
        d = cache_dir()
        os.makedirs(d, exist_ok=True)
        log_path = os.path.join(d, "crash.log")
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(tb)
    except Exception:
        pass
    if sys.platform == "win32" and not _wants_cli(sys.argv[1:]):
        try:
            import ctypes
            u32 = ctypes.WinDLL("user32")
            u32.MessageBoxW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32]
            u32.MessageBoxW.restype = ctypes.c_int32
            msg = f"StasisKit ran into an unexpected error:\n\n{type(exc).__name__}: {exc}"
            if log_path:
                msg += f"\n\nDetails were saved to:\n{log_path}"
            u32.MessageBoxW(None, msg, "StasisKit", 0x10)  # MB_ICONERROR
            return
        except Exception:
            pass
    try:
        sys.stderr.write(tb)
    except Exception:
        pass


def run():
    _setup_stdio(sys.argv[1:])
    from stasiskit.__main__ import main
    try:
        main()
    except (SystemExit, KeyboardInterrupt):
        raise
    except Exception as exc:
        _show_fatal(exc)
        sys.exit(1)


if __name__ == "__main__":
    mp.freeze_support()
    run()
