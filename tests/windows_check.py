# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline tests for Windows audio (winmm), key mapping, paths, GUI renderer, and icon generation.

Runs on Linux, macOS, and Windows without touching user config or playing audio:
  python3 -I tests/windows_check.py
"""

import ctypes
import multiprocessing as mp
import os
import sys
import tempfile
import threading
import time
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TMP = tempfile.mkdtemp(prefix="stasiskit-win-check-")
os.environ["XDG_CONFIG_HOME"] = _TMP
os.environ["XDG_CACHE_HOME"] = _TMP
os.environ["STASISKIT_OFFLINE"] = "1"
sys.path.insert(0, REPO)

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from stasiskit import config, gui, term, ui  # noqa: E402
from stasiskit.app import App  # noqa: E402
from stasiskit.audio import engine, winmm  # noqa: E402
from stasiskit.audio.dsp import BLOCK, SR  # noqa: E402
from stasiskit.canvas import Canvas  # noqa: E402

fails = []


def check(cond, msg):
    if not cond:
        fails.append(msg)


# =============================================================================
# Fake WinMM + Kernel32 mocks (in-memory, zero OS audio calls)
# =============================================================================
class FakeKernel32:
    def __init__(self, create_fail=False):
        self.create_fail = create_fail
        self.handles_live = set()
        self.signaled = False
        self._next = 500

    def CreateEventW(self, attrs, manual, initial, name):
        if self.create_fail:
            return None
        h = self._next
        self._next += 1
        self.handles_live.add(h)
        return h

    def WaitForSingleObject(self, handle, ms):
        if self.signaled:
            self.signaled = False
            return winmm.WAIT_OBJECT_0
        time.sleep(min(ms / 1000.0, 0.005))
        return winmm.WAIT_TIMEOUT

    def CloseHandle(self, handle):
        h = handle.value if hasattr(handle, "value") else handle
        self.handles_live.discard(h)
        return 1


class FakeWinMMLib:
    def __init__(self, *, open_rc=winmm.MMSYSERR_NOERROR, prep_rc=winmm.MMSYSERR_NOERROR,
                 write_script=None, auto_done=False):
        self.open_rc = open_rc
        self.prep_rc = prep_rc
        self.write_script = list(write_script or [])
        self.auto_done = auto_done
        self.devices_live = set()
        self.prepared_hdrs = set()
        self.in_flight = []
        self.written = bytearray()
        self.opened_wfx = None
        self.reset_called = False
        self._next = 100

    def waveOutOpen(self, phwo, dev_id, pwfx, cb, inst, flags):
        if self.open_rc != winmm.MMSYSERR_NOERROR:
            return self.open_rc
        self.opened_wfx = pwfx._obj
        check(dev_id == winmm.WAVE_MAPPER, f"expected WAVE_MAPPER, got {dev_id}")
        check(flags == winmm.CALLBACK_EVENT, f"expected CALLBACK_EVENT, got {flags}")
        h = self._next
        self._next += 1
        self.devices_live.add(h)
        phwo._obj.value = h
        return winmm.MMSYSERR_NOERROR

    def waveOutPrepareHeader(self, hwo, pwh, cbwh):
        check(cbwh == ctypes.sizeof(winmm.WAVEHDR), f"unexpected WAVEHDR size {cbwh}")
        if self.prep_rc != winmm.MMSYSERR_NOERROR:
            return self.prep_rc
        hdr = pwh._obj
        hdr.dwFlags |= winmm.WHDR_PREPARED
        self.prepared_hdrs.add(id(hdr))
        return winmm.MMSYSERR_NOERROR

    def waveOutUnprepareHeader(self, hwo, pwh, cbwh):
        hdr = pwh._obj
        hdr.dwFlags &= ~winmm.WHDR_PREPARED
        self.prepared_hdrs.discard(id(hdr))
        return winmm.MMSYSERR_NOERROR

    def waveOutWrite(self, hwo, pwh, cbwh):
        if self.write_script:
            rc = self.write_script.pop(0)
            if rc != winmm.MMSYSERR_NOERROR:
                return rc
        hdr = pwh._obj
        raw = ctypes.string_at(hdr.lpData, hdr.dwBufferLength)
        self.written.extend(raw)
        if self.auto_done:
            hdr.dwFlags |= winmm.WHDR_DONE
        else:
            self.in_flight.append(hdr)
        return winmm.MMSYSERR_NOERROR

    def complete_one(self, k32=None):
        if self.in_flight:
            hdr = self.in_flight.pop(0)
            hdr.dwFlags |= winmm.WHDR_DONE
            if k32 is not None:
                k32.signaled = True

    def waveOutReset(self, hwo):
        self.reset_called = True
        for hdr in self.in_flight:
            hdr.dwFlags |= winmm.WHDR_DONE
        self.in_flight.clear()
        return winmm.MMSYSERR_NOERROR

    def waveOutClose(self, hwo):
        h = hwo.value if hasattr(hwo, "value") else hwo
        self.devices_live.discard(h)
        return winmm.MMSYSERR_NOERROR

    def waveOutGetErrorTextW(self, rc, buf, size):
        buf.value = f"WINMM_ERR_{rc}"
        return winmm.MMSYSERR_NOERROR


# =============================================================================
# Tests
# =============================================================================
def test_struct_layouts():
    is_64 = ctypes.sizeof(ctypes.c_void_p) == 8
    check(ctypes.sizeof(winmm.WAVEFORMATEX) == 18, f"WAVEFORMATEX size {ctypes.sizeof(winmm.WAVEFORMATEX)}")
    check(ctypes.sizeof(winmm.WAVEHDR) == (48 if is_64 else 32), f"WAVEHDR size {ctypes.sizeof(winmm.WAVEHDR)}")
    check(ctypes.sizeof(term._INPUT_RECORD) == 20, f"INPUT_RECORD size {ctypes.sizeof(term._INPUT_RECORD)}")
    check(ctypes.sizeof(term._CONSOLE_SCREEN_BUFFER_INFO) == 22,
          f"CSBI size {ctypes.sizeof(term._CONSOLE_SCREEN_BUFFER_INFO)}")
    check(ctypes.sizeof(gui._BITMAPINFOHEADER) == 40,
          f"BITMAPINFOHEADER size {ctypes.sizeof(gui._BITMAPINFOHEADER)}")
    check(ctypes.sizeof(gui._WNDCLASSEXW) == (80 if is_64 else 48),
          f"WNDCLASSEXW size {ctypes.sizeof(gui._WNDCLASSEXW)}")
    check(ctypes.sizeof(gui._MSG) == (48 if is_64 else 28), f"MSG size {ctypes.sizeof(gui._MSG)}")
    check(ctypes.sizeof(gui._PAINTSTRUCT) == (72 if is_64 else 64),
          f"PAINTSTRUCT size {ctypes.sizeof(gui._PAINTSTRUCT)}")
    print("ok   Win32/Win64 ctypes structure layouts")


def test_winmm_lifecycle():
    k32 = FakeKernel32()
    lib = FakeWinMMLib()
    sink = winmm.open_stream(sr=SR, channels=2, block=BLOCK, _winmm=lib, _kernel32=k32)
    check(sink is not None, "winmm open_stream returned None")
    check(len(lib.devices_live) == 1 and len(k32.handles_live) == 1, "expected 1 device and 1 event handle")
    wfx = lib.opened_wfx
    check(wfx.wFormatTag == 1 and wfx.nChannels == 2 and wfx.nSamplesPerSec == SR and wfx.wBitsPerSample == 16
          and wfx.nBlockAlign == 4 and wfx.nAvgBytesPerSec == SR * 4, "unexpected WAVEFORMATEX fields")

    # Fill all 4 buffers (including embedded NUL bytes), 5th write returns 0 until one completes
    pcm = np.arange(BLOCK * 2, dtype="<i2")
    pcm[0:8] = 0
    raw = pcm.tobytes()
    mv = memoryview(raw)
    for i in range(winmm.NUM_BUFFERS):
        n = sink.write(mv)
        check(n == len(raw), f"buffer {i}: expected {len(raw)} bytes, got {n}")
    check(sink.write(mv) == 0, "5th write with all buffers in-flight should return 0")
    check(bytes(lib.written[:len(raw)]) == raw, "PCM bytes (including embedded NULs) corrupted")

    # Complete one buffer, reclaim and accept another write
    lib.complete_one(k32)
    n = sink.write(mv)
    check(n == len(raw), f"expected reclaimed slot to accept {len(raw)} bytes, got {n}")

    # Close cleanly (and verify idempotency + zero leaked handles/headers)
    sink.close()
    sink.close()
    check(lib.reset_called, "waveOutReset was not called on close")
    check(not lib.devices_live and not lib.prepared_hdrs and not k32.handles_live,
          f"leaked handles: devs={lib.devices_live} hdrs={lib.prepared_hdrs} ev={k32.handles_live}")
    print("ok   winmm lifecycle, ring saturation, reclamation, embedded NULs, clean close")


def test_winmm_errors_and_recovery():
    # Open failures must not leak event or device handles
    for label, k32, lib in [
        ("event fail", FakeKernel32(create_fail=True), FakeWinMMLib()),
        ("open fail", FakeKernel32(), FakeWinMMLib(open_rc=2)),
    ]:
        sink = winmm.open_stream(sr=SR, channels=2, block=BLOCK, _winmm=lib, _kernel32=k32)
        check(sink is None, f"{label}: expected None")
        check(not lib.devices_live and not k32.handles_live, f"{label}: leaked handle")

    # audio_main reconnect recovery on write failure
    sinks = []

    def fake_open(preferred=None):
        idx = len(sinks)
        script = [0, 0, 11] if idx == 0 else []  # 3rd write returns MMSYSERR error on first sink
        k32 = FakeKernel32()
        lib = FakeWinMMLib(write_script=script, auto_done=True)
        sink = winmm.open_stream(sr=SR, channels=2, block=BLOCK, _winmm=lib, _kernel32=k32)
        sinks.append((sink, lib, k32))
        return sink, "winmm"

    parent, child = mp.Pipe()
    orig_open = engine._open_backend
    orig_sig = engine.signal.signal
    orig_dup2 = engine.os.dup2
    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    try:
        engine._open_backend = fake_open
        engine.signal.signal = lambda *a, **k: None
        engine.os.dup2 = lambda *a, **k: None
        init = dict(levels={"drone": 0.5}, presets={}, master=0.5, muted=False, seed=1, ppid=os.getppid())
        th = threading.Thread(target=engine.audio_main, args=(child, init, "auto"), daemon=True)
        th.start()
        msgs = []
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and len(msgs) < 2:
            if parent.poll(0.05):
                msgs.append(parent.recv())
        parent.send(("quit",))
        th.join(timeout=3.0)
        check(not th.is_alive(), "audio_main did not exit on quit")
        check(msgs == [("ready", "winmm"), ("ready", "winmm")], f"expected ready + reconnect, got {msgs}")
        check(len(sinks) == 2, f"expected 2 winmm sinks, got {len(sinks)}")
        check(all(not lib.devices_live and not k32.handles_live for _, lib, k32 in sinks),
              "winmm handles leaked after recovery/exit")
    finally:
        sys.stdout, sys.stderr = orig_stdout, orig_stderr
        engine._open_backend = orig_open
        engine.signal.signal = orig_sig
        engine.os.dup2 = orig_dup2
        parent.close()
        child.close()
    print("ok   winmm error cleanup and audio_main disconnect recovery")


def test_win_key_mapping():
    cases = [
        ((0x25, ""), {}, "left"),
        ((0x26, ""), {}, "up"),
        ((0x27, ""), {}, "right"),
        ((0x28, ""), {}, "down"),
        ((0x1B, ""), {}, "esc"),
        ((0x0D, ""), {}, "enter"),
        ((0x08, ""), {}, "backspace"),
        ((0x09, ""), {"shift": False}, "tab"),
        ((0x09, ""), {"shift": True}, "shift-tab"),
        ((0x70, ""), {}, "f1"),
        ((0x21, ""), {}, "pgup"),
        ((0x22, ""), {}, "pgdn"),
        ((0x43, ""), {"ctrl": True}, "ctrl-c"),
        ((0x4C, ""), {"ctrl": True}, "ctrl-l"),
        ((0x20, " "), {}, "space"),
        ((0x56, "v"), {}, "v"),
        ((0x56, "V"), {"shift": True}, "V"),
        ((0x58, "x"), {"alt": True}, "alt-x"),
        # International AltGr (Ctrl + Alt simultaneously): must deliver printable char untouched
        ((0x38, "["), {"ctrl": True, "alt": True}, "["),
        ((0x39, "]"), {"ctrl": True, "alt": True}, "]"),
    ]
    for (vk, ch), kw, want in cases:
        got = term.win_vk_to_key(vk, ch, **kw)
        check(got == want, f"win_vk_to_key({vk:#x}, {ch!r}, {kw}) -> {got!r}, want {want!r}")
    print("ok   Win32 key translation (arrows, Ctrl, Shift-Tab, AltGr)")


def test_windows_paths():
    orig_plat = config.sys.platform
    saved = {k: os.environ.get(k) for k in ("XDG_CONFIG_HOME", "XDG_CACHE_HOME", "APPDATA", "LOCALAPPDATA")}
    try:
        config.sys.platform = "win32"
        os.environ.pop("XDG_CONFIG_HOME", None)
        os.environ.pop("XDG_CACHE_HOME", None)
        os.environ["APPDATA"] = os.path.join(_TMP, "Roaming")
        os.environ["LOCALAPPDATA"] = os.path.join(_TMP, "Local")
        check(config.config_dir() == os.path.join(_TMP, "Roaming", "StasisKit"), f"bad win config_dir: {config.config_dir()}")
        check(config.cache_dir() == os.path.join(_TMP, "Local", "StasisKit", "cache"), f"bad win cache_dir: {config.cache_dir()}")
        # XDG override still wins (used by offline tests on Windows)
        os.environ["XDG_CONFIG_HOME"] = os.path.join(_TMP, "xdg")
        check(config.config_dir() == os.path.join(_TMP, "xdg", "stasiskit"), "XDG_CONFIG_HOME did not win")
    finally:
        config.sys.platform = orig_plat
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    print("ok   Windows APPDATA / LOCALAPPDATA paths + XDG test override")


def test_gui_renderer_and_glyphs():
    r = gui.CellRenderer(cw=9)
    # Every UI/scene glyph used in StasisKit must rasterize to a non-empty mask
    glyphs = "◆│⏾⟳♪✗◀▌▸•·─━│┃┌┐└┘┏┓┗┛├┤╌╎═║╔╗╚╝╭╮╯╰╱╲╳▁▂▃▄▅▆▇█▉▊▋▌▍▎▏▐▔▲▶▼◀◂▸●◢◣◤◥♥✦←↑→↓⇄°±²½×—…‹›™−∞≈"
    for c in glyphs:
        gid = r.atlas.get_id(c)
        mask = r.atlas.masks[gid]
        check(mask.shape == (18, 9) and int(mask.max()) > 0, f"glyph U+{ord(c):04X} ({c!r}) rendered empty")

    # Verify pixel-exact half-block rendering (top=red, bottom=blue in BGRA!)
    cv = Canvas(40, 12)
    cv.clear((0.0, 0.0, 0.0))
    cv.put(2, 3, "▀", (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    # Control chars must be sanitized to blank background
    cv.ch[4, 5] = "\x1b"
    cv.fg[4, 5] = (1.0, 1.0, 1.0)
    cv.bg[4, 5] = (0.0, 0.5, 0.0)
    check(r.render(cv, 1.0) is True, "initial render should return True")
    check(r.render(cv, 1.0) is False, "identical frame should return False")
    rgb = r.to_rgb()
    check(tuple(rgb[3 * 18 + 1, 2 * 9 + 4]) == (255, 0, 0), f"top half-block wrong: {rgb[3 * 18 + 1, 2 * 9 + 4]}")
    check(tuple(rgb[3 * 18 + 14, 2 * 9 + 4]) == (0, 0, 255), f"bot half-block wrong: {rgb[3 * 18 + 14, 2 * 9 + 4]}")
    check(tuple(rgb[4 * 18 + 9, 5 * 9 + 4]) == (0, 128, 0), "control char was not sanitized to background")

    # Zoom resizes cell grid cleanly
    check(r.set_cell_width(12) is True and r.cw == 12 and r.ch == 24, "zoom failed")
    check(r.render(cv, 1.0) is True and r.fb.shape == (12 * 24, 40 * 12, 4), f"bad resized fb {r.fb.shape}")
    print("ok   GUI CellRenderer, glyph coverage, half-blocks, control sanitization, zoom")


def test_app_gui_integration():
    """Verify App calls term.present(), shows GUI help hints, and quits on window-close from any state."""
    class FakeGuiTerm:
        is_gui = True

        def __init__(self, script):
            self.script = list(script)
            self.presented = 0
            self.invalidated = 0

        def size(self):
            return 100, 32

        def read_keys(self, timeout):
            return self.script.pop(0) if self.script else ["window-close"]

        def present(self, cv, gain):
            self.presented += 1

        def invalidate(self):
            self.invalidated += 1

        def write(self, s):
            raise AssertionError("App called write() instead of present() for GUI terminal")

    cfg = dict(config.DEFAULTS, audio=False, boot_sequence=False)
    opts = types.SimpleNamespace(scene="viewport", mode="ascii", no_audio=True, no_boot=True)
    # Trigger ctrl-l on main view, open mixer panel, then click window X -> must exit cleanly immediately
    ft = FakeGuiTerm([["ctrl-l"], ["m"], ["window-close"]])
    app = App(cfg, {}, opts)
    app.run(term=ft)
    check(ft.presented >= 1, f"expected GUI present() calls, got {ft.presented}")
    check(ft.invalidated >= 1, "ctrl-l did not invalidate GUI terminal")
    check(not app.running, "window-close did not stop app from mixer panel")

    # Verify GUI help includes F11 and Ctrl zoom lines
    cv = Canvas(100, 32)
    app.term = ft
    ui.draw_help(cv, app)
    text = "\n".join("".join(row) for row in cv.ch)
    check("F11" in text and "Ctrl +/-/0" in text, "GUI help missing F11/zoom controls")
    print("ok   App GUI integration (present, ctrl-l, window-close from panels, GUI help)")


def test_icon_generator():
    sys.path.insert(1, os.path.join(REPO, "packaging", "windows"))
    import make_icon
    ico_path = os.path.join(_TMP, "StasisKit.ico")
    master = make_icon.render_icon(256)
    master.save(ico_path, format="ICO", sizes=[(16, 16), (32, 32), (48, 48), (256, 256)])
    check(os.path.getsize(ico_path) > 4000, f"icon unexpectedly small: {os.path.getsize(ico_path)}")
    with Image.open(ico_path) as im:
        check(im.format == "ICO" and im.size[0] >= 32, f"invalid ICO: {im.format} {im.size}")
    print("ok   Windows .ico generator")


if __name__ == "__main__":
    t0 = time.time()
    test_struct_layouts()
    test_winmm_lifecycle()
    test_winmm_errors_and_recovery()
    test_win_key_mapping()
    test_windows_paths()
    test_gui_renderer_and_glyphs()
    test_app_gui_integration()
    test_icon_generator()
    for f in fails:
        print("FAIL", f)
    print(f"\nwindows check: {'all ok' if not fails else f'{len(fails)} failed'} ({time.time() - t0:.1f}s wall)")
    sys.exit(1 if fails else 0)
