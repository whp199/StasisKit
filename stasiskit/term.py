# SPDX-License-Identifier: AGPL-3.0-or-later
"""Raw terminal control: alternate screen, non-blocking key input, safe restore.

Supports POSIX TTYs (termios/select) and Windows consoles (Win32 Console API
with Virtual Terminal Processing + ReadConsoleInputW).
"""

import ctypes
import os
import select
import signal
import sys

if sys.platform != "win32":
    import termios

_CSI_KEYS = {
    "A": "up", "B": "down", "C": "right", "D": "left",
    "H": "home", "F": "end", "Z": "shift-tab",
    "P": "f1", "Q": "f2", "R": "f3", "S": "f4",
}
_TILDE_KEYS = {
    "1": "home", "2": "insert", "3": "delete", "4": "end",
    "5": "pgup", "6": "pgdn", "7": "home", "8": "end",
    "11": "f1", "12": "f2", "13": "f3", "14": "f4", "15": "f5",
}

# Win32 virtual key codes shared by the Windows console and native GUI window.
_WIN_VK_KEYS = {
    0x08: "backspace",
    0x0D: "enter",
    0x1B: "esc",
    0x21: "pgup",
    0x22: "pgdn",
    0x23: "end",
    0x24: "home",
    0x25: "left",
    0x26: "up",
    0x27: "right",
    0x28: "down",
    0x2D: "insert",
    0x2E: "delete",
    0x70: "f1",
    0x71: "f2",
    0x72: "f3",
    0x73: "f4",
    0x74: "f5",
}
_WIN_CTRL_KEYS = {
    0x43: "ctrl-c",
    0x44: "ctrl-d",
    0x4C: "ctrl-l",
    0x5A: "ctrl-z",
}

# Win32 Console API constants
_STD_INPUT_HANDLE = -10
_STD_OUTPUT_HANDLE = -11
_ENABLE_WINDOW_INPUT = 0x0008
_ENABLE_EXTENDED_FLAGS = 0x0080
_ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004
_DISABLE_NEWLINE_AUTO_RETURN = 0x0008
_KEY_EVENT = 0x0001
_WAIT_OBJECT_0 = 0x00000000
_RIGHT_ALT_PRESSED = 0x0001
_LEFT_ALT_PRESSED = 0x0002
_RIGHT_CTRL_PRESSED = 0x0004
_LEFT_CTRL_PRESSED = 0x0008
_SHIFT_PRESSED = 0x0010


class _COORD(ctypes.Structure):
    _fields_ = [("X", ctypes.c_int16), ("Y", ctypes.c_int16)]


class _SMALL_RECT(ctypes.Structure):
    _fields_ = [("Left", ctypes.c_int16), ("Top", ctypes.c_int16),
                ("Right", ctypes.c_int16), ("Bottom", ctypes.c_int16)]


class _CONSOLE_SCREEN_BUFFER_INFO(ctypes.Structure):
    _fields_ = [
        ("dwSize", _COORD),
        ("dwCursorPosition", _COORD),
        ("wAttributes", ctypes.c_uint16),
        ("srWindow", _SMALL_RECT),
        ("dwMaximumWindowSize", _COORD),
    ]


class _KEY_EVENT_CHAR(ctypes.Union):
    _fields_ = [("UnicodeChar", ctypes.c_uint16), ("AsciiChar", ctypes.c_char)]


class _KEY_EVENT_RECORD(ctypes.Structure):
    _fields_ = [
        ("bKeyDown", ctypes.c_int32),
        ("wRepeatCount", ctypes.c_uint16),
        ("wVirtualKeyCode", ctypes.c_uint16),
        ("wVirtualScanCode", ctypes.c_uint16),
        ("uChar", _KEY_EVENT_CHAR),
        ("dwControlKeyState", ctypes.c_uint32),
    ]


class _INPUT_EVENT_UNION(ctypes.Union):
    _fields_ = [("KeyEvent", _KEY_EVENT_RECORD), ("_pad", ctypes.c_uint8 * 16)]


class _INPUT_RECORD(ctypes.Structure):
    _fields_ = [
        ("EventType", ctypes.c_uint16),
        ("_pad", ctypes.c_uint16),
        ("Event", _INPUT_EVENT_UNION),
    ]


def win_vk_to_key(vk, ch="", *, shift=False, ctrl=False, alt=False):
    """Translate a Windows virtual key + optional Unicode character -> StasisKit key name or None.

    AltGr on international keyboards sets both Ctrl and Alt simultaneously, so Ctrl-only
    shortcuts check `ctrl and not alt` and leave AltGr printable characters untouched.
    """
    if vk == 0x09:
        return "shift-tab" if shift else "tab"
    if ctrl and not alt and vk in _WIN_CTRL_KEYS:
        return _WIN_CTRL_KEYS[vk]
    if vk in _WIN_VK_KEYS:
        return _WIN_VK_KEYS[vk]
    if ch and len(ch) == 1:
        code = ord(ch)
        if code == 3:
            return "ctrl-c"
        if code == 4:
            return "ctrl-d"
        if code == 12:
            return "ctrl-l"
        if code == 26:
            return "ctrl-z"
        if code == 32:
            return "space"
        if code >= 32 and code != 127:
            if alt and not ctrl:
                return "alt-" + ch
            return ch
    return None


def split_keys(text):
    """Parse decoded terminal input -> (keys, rest).

    `rest` is an escape sequence cut off at the end of the chunk (possibly a
    lone ESC); the caller may wait for more input or settle it with parse_keys.
    """
    keys = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "\x1b":
            if i + 1 >= n:
                return keys, text[i:]
            nxt = text[i + 1]
            if nxt in "[O":
                if i + 2 >= n:
                    return keys, text[i:]
                if nxt == "[" and text[i + 2] == "[":   # Linux console F1-F5: ESC [ [ A..E
                    if i + 3 >= n:
                        return keys, text[i:]
                    if text[i + 3] in "ABCDE":
                        keys.append(f"f{'ABCDE'.index(text[i + 3]) + 1}")
                    i += 4
                    continue
                j = i + 2
                while j < n and " " <= text[j] <= "?":   # parameter / intermediate bytes
                    j += 1
                if j >= n:
                    return keys, text[i:]
                final = text[j]
                if not ("@" <= final <= "~"):   # aborted (e.g. by a new ESC): drop it
                    i = j
                    continue
                params = text[i + 2:j]
                if final == "~":
                    keys.append(_TILDE_KEYS.get(params.split(";")[0], "unknown"))
                elif final in _CSI_KEYS:
                    keys.append(_CSI_KEYS[final])
                i = j + 1
                continue
            if nxt == "\x1b":
                keys.append("esc")
                i += 1
                continue
            keys.append("alt-" + nxt)
            i += 2
            continue
        if c in "\r\n":
            keys.append("enter")
        elif c in "\x7f\x08":
            keys.append("backspace")
        elif c == "\t":
            keys.append("tab")
        elif c == " ":
            keys.append("space")
        elif c == "\x03":
            keys.append("ctrl-c")
        elif c == "\x04":
            keys.append("ctrl-d")
        elif c == "\x0c":
            keys.append("ctrl-l")
        elif c == "\x1a":
            keys.append("ctrl-z")
        elif ord(c) >= 32:
            keys.append(c)
        i += 1
    return keys, ""


def parse_keys(text):
    """Turn a chunk of decoded terminal input into a list of key names."""
    keys, rest = split_keys(text)
    # only a lone ESC is "esc"; a bare ESC [ / ESC O is alt-[ / alt-O, and an
    # unfinished longer sequence is dropped (never "esc", which would quit)
    if rest == "\x1b":
        keys.append("esc")
    elif len(rest) == 2:
        keys.append("alt-" + rest[1])
    return keys


def _bind_win_console(k32):
    k32.GetStdHandle.argtypes = [ctypes.c_int32]
    k32.GetStdHandle.restype = ctypes.c_void_p
    k32.GetConsoleMode.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
    k32.GetConsoleMode.restype = ctypes.c_int32
    k32.SetConsoleMode.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    k32.SetConsoleMode.restype = ctypes.c_int32
    k32.GetConsoleOutputCP.argtypes = []
    k32.GetConsoleOutputCP.restype = ctypes.c_uint32
    k32.SetConsoleOutputCP.argtypes = [ctypes.c_uint32]
    k32.SetConsoleOutputCP.restype = ctypes.c_int32
    k32.GetConsoleCP.argtypes = []
    k32.GetConsoleCP.restype = ctypes.c_uint32
    k32.SetConsoleCP.argtypes = [ctypes.c_uint32]
    k32.SetConsoleCP.restype = ctypes.c_int32
    k32.WriteConsoleW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32,
                                  ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]
    k32.WriteConsoleW.restype = ctypes.c_int32
    k32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    k32.WaitForSingleObject.restype = ctypes.c_uint32
    k32.GetNumberOfConsoleInputEvents.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
    k32.GetNumberOfConsoleInputEvents.restype = ctypes.c_int32
    k32.ReadConsoleInputW.argtypes = [ctypes.c_void_p, ctypes.POINTER(_INPUT_RECORD), ctypes.c_uint32,
                                      ctypes.POINTER(ctypes.c_uint32)]
    k32.ReadConsoleInputW.restype = ctypes.c_int32
    k32.GetConsoleScreenBufferInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_CONSOLE_SCREEN_BUFFER_INFO)]
    k32.GetConsoleScreenBufferInfo.restype = ctypes.c_int32


class Terminal:
    """Context manager owning the tty / console for the lifetime of the app."""

    def __init__(self):
        self.fd_in = sys.stdin.fileno() if sys.stdin is not None else -1
        self.fd_out = sys.stdout.fileno() if sys.stdout is not None else -1
        self._old = None
        self._active = False
        # Windows console state
        self._k32 = None
        self._h_in = None
        self._h_out = None
        self._win_saved = None

    # -- lifecycle -------------------------------------------------------
    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()
        return False

    def start(self):
        if sys.platform == "win32":
            self._start_win()
            return
        if self.fd_in < 0 or self.fd_out < 0 or not os.isatty(self.fd_in) or not os.isatty(self.fd_out):
            raise RuntimeError("StasisKit needs an interactive terminal (a TTY).")
        self._old = termios.tcgetattr(self.fd_in)
        new = termios.tcgetattr(self.fd_in)
        new[0] &= ~(termios.IXON | termios.ICRNL | termios.INLCR | termios.IGNCR)
        new[3] &= ~(termios.ECHO | termios.ICANON | termios.ISIG | termios.IEXTEN)
        new[6][termios.VMIN] = 0
        new[6][termios.VTIME] = 0
        termios.tcsetattr(self.fd_in, termios.TCSANOW, new)
        for sig in (getattr(signal, "SIGTERM", None), getattr(signal, "SIGHUP", None)):
            if sig is not None:
                signal.signal(sig, self._on_signal)
        self._active = True
        # alt screen, hide cursor, no autowrap, clear, set window title
        self.write("\x1b[?1049h\x1b[?25l\x1b[?7l\x1b[0m\x1b[2J\x1b[H\x1b]2;StasisKit\x07")

    def _start_win(self):
        k32 = ctypes.WinDLL("kernel32")
        _bind_win_console(k32)
        h_in = k32.GetStdHandle(_STD_INPUT_HANDLE)
        h_out = k32.GetStdHandle(_STD_OUTPUT_HANDLE)
        in_mode = ctypes.c_uint32()
        out_mode = ctypes.c_uint32()
        if (not h_in or not h_out
                or not k32.GetConsoleMode(h_in, ctypes.byref(in_mode))
                or not k32.GetConsoleMode(h_out, ctypes.byref(out_mode))):
            raise RuntimeError("StasisKit needs an interactive terminal (a TTY).")
        self._k32 = k32
        self._h_in = h_in
        self._h_out = h_out
        self._win_saved = (in_mode.value, out_mode.value,
                           int(k32.GetConsoleCP()), int(k32.GetConsoleOutputCP()))
        k32.SetConsoleCP(65001)
        k32.SetConsoleOutputCP(65001)
        want_out = out_mode.value | _ENABLE_VIRTUAL_TERMINAL_PROCESSING | _DISABLE_NEWLINE_AUTO_RETURN
        if not k32.SetConsoleMode(h_out, want_out):
            k32.SetConsoleMode(h_out, out_mode.value | _ENABLE_VIRTUAL_TERMINAL_PROCESSING)
        k32.SetConsoleMode(h_in, _ENABLE_WINDOW_INPUT | _ENABLE_EXTENDED_FLAGS)
        sig = getattr(signal, "SIGTERM", None)
        if sig is not None:
            try:
                signal.signal(sig, self._on_signal)
            except (ValueError, OSError):
                pass
        self._active = True
        self.write("\x1b[?1049h\x1b[?25l\x1b[?7l\x1b[0m\x1b[2J\x1b[H\x1b]2;StasisKit\x07")

    def stop(self):
        if not self._active:
            return
        self._active = False
        # the tty may already be gone (hang-up: EIO / EPIPE); restoring must never raise
        try:
            self.write("\x1b[?2026l\x1b[0m\x1b[2J\x1b[H\x1b[?7h\x1b[?25h\x1b[?1049l")
        except OSError:
            pass
        if sys.platform == "win32":
            if self._win_saved is not None and self._k32 is not None:
                in_m, out_m, in_cp, out_cp = self._win_saved
                try:
                    self._k32.SetConsoleMode(self._h_in, in_m)
                    self._k32.SetConsoleMode(self._h_out, out_m)
                    self._k32.SetConsoleCP(in_cp)
                    self._k32.SetConsoleOutputCP(out_cp)
                except Exception:
                    pass
                self._win_saved = None
            return
        if self._old is not None:
            try:
                termios.tcsetattr(self.fd_in, termios.TCSADRAIN, self._old)
            except (OSError, termios.error):
                pass

    def _on_signal(self, signum, frame):
        raise SystemExit(128 + signum)

    # -- io ----------------------------------------------------------------
    def write(self, data):
        if sys.platform == "win32" and self._k32 is not None and self._h_out:
            text = data.decode("utf-8", "replace") if isinstance(data, (bytes, bytearray, memoryview)) else str(data)
            written = ctypes.c_uint32()
            idx, n = 0, len(text)
            while idx < n:
                chunk = text[idx:idx + 32768]
                if not self._k32.WriteConsoleW(self._h_out, chunk, len(chunk), ctypes.byref(written), None):
                    break
                if written.value == 0:
                    break
                idx += written.value
            return
        if isinstance(data, str):
            data = data.encode("utf-8", "replace")
        view = memoryview(data)
        while view:
            try:
                written = os.write(self.fd_out, view)
            except InterruptedError:
                continue
            except BlockingIOError:
                select.select([], [self.fd_out], [], 0.05)
                continue
            view = view[written:]

    def size(self):
        if sys.platform == "win32" and self._k32 is not None and self._h_out:
            info = _CONSOLE_SCREEN_BUFFER_INFO()
            if self._k32.GetConsoleScreenBufferInfo(self._h_out, ctypes.byref(info)):
                w = info.srWindow.Right - info.srWindow.Left + 1
                h = info.srWindow.Bottom - info.srWindow.Top + 1
                return max(20, int(w)), max(10, int(h))
        try:
            sz = os.get_terminal_size(self.fd_out)
            return max(20, sz.columns), max(10, sz.lines)
        except OSError:
            return 80, 24

    def _wait(self, timeout):
        try:
            return bool(select.select([self.fd_in], [], [], max(0.0, timeout))[0])
        except InterruptedError:
            return False

    def _drain(self):
        chunks = []
        while True:
            try:
                b = os.read(self.fd_in, 4096)
            except (BlockingIOError, InterruptedError):
                break
            if not b:
                break
            chunks.append(b)
            if len(b) < 4096:
                break
        return b"".join(chunks)

    def _read_keys_win(self, timeout):
        ms = int(max(0.0, timeout) * 1000)
        if self._k32.WaitForSingleObject(self._h_in, ms) != _WAIT_OBJECT_0:
            return []
        pending = ctypes.c_uint32()
        if not self._k32.GetNumberOfConsoleInputEvents(self._h_in, ctypes.byref(pending)) or pending.value == 0:
            return []
        n = min(pending.value, 64)
        buf = (_INPUT_RECORD * n)()
        read = ctypes.c_uint32()
        if not self._k32.ReadConsoleInputW(self._h_in, buf, n, ctypes.byref(read)):
            return []
        keys = []
        for i in range(read.value):
            rec = buf[i]
            if rec.EventType != _KEY_EVENT:
                continue
            ke = rec.Event.KeyEvent
            if not ke.bKeyDown:
                continue
            st = ke.dwControlKeyState
            shift = bool(st & _SHIFT_PRESSED)
            ctrl = bool(st & (_LEFT_CTRL_PRESSED | _RIGHT_CTRL_PRESSED))
            alt = bool(st & (_LEFT_ALT_PRESSED | _RIGHT_ALT_PRESSED))
            uc = ke.uChar.UnicodeChar
            ch = chr(uc) if uc else ""
            key = win_vk_to_key(ke.wVirtualKeyCode, ch, shift=shift, ctrl=ctrl, alt=alt)
            if key is not None:
                keys.extend([key] * max(1, min(int(ke.wRepeatCount), 16)))
        return keys

    def read_keys(self, timeout):
        """Wait up to `timeout` seconds for input; return list of key names."""
        if sys.platform == "win32" and self._k32 is not None and self._h_in:
            return self._read_keys_win(timeout)
        if not self._wait(timeout):
            return []
        data = self._drain()
        # a sequence (or ESC) cut off by the read: give its tail a moment to arrive
        for _ in range(4):
            if not split_keys(data.decode("utf-8", "ignore"))[1] or not self._wait(0.05):
                break
            data += self._drain()
        return parse_keys(data.decode("utf-8", "ignore"))
