# SPDX-License-Identifier: AGPL-3.0-or-later
"""StasisKit audio backend & Android AAudio checks (offline, never plays anything).

  python3 -I tests/audio_backend_check.py
"""
import multiprocessing as mp
import os
import sys
import tempfile
import threading
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TMP = tempfile.mkdtemp(prefix="stasiskit-audio-backend-")
os.environ["XDG_CONFIG_HOME"] = _TMP
os.environ["XDG_CACHE_HOME"] = _TMP
sys.path.insert(0, REPO)

import numpy as np  # noqa: E402

from stasiskit import config  # noqa: E402
from stasiskit.audio import aaudio, engine  # noqa: E402
from stasiskit.audio.dsp import BLOCK, SR  # noqa: E402

fails = []


def check(cond, msg):
    if not cond:
        fails.append(msg)


class FakeAAudioLib:
    """In-memory mock of Android's libaaudio.so C API."""

    def __init__(self, *, fmt=aaudio.AAUDIO_FORMAT_PCM_I16, channels=2, sr=SR,
                 cap=BLOCK * 4, open_rc=aaudio.AAUDIO_OK, start_rc=aaudio.AAUDIO_OK,
                 create_rc=aaudio.AAUDIO_OK, api28=True, write_script=None):
        self.fmt = fmt
        self.channels = channels
        self.sr = sr
        self.cap = cap
        self.buf_size = BLOCK * 2
        self.xruns = 0
        self.open_rc = open_rc
        self.start_rc = start_rc
        self.create_rc = create_rc
        self.write_script = list(write_script or [])
        self.calls = []
        self.props = {}
        self.builders_live = set()
        self.streams_live = set()
        self.started = False
        self.stopped = False
        self.written = bytearray()
        self.prime_bytes = 0
        self._next_handle = 100
        if not api28:
            self.AAudioStreamBuilder_setUsage = None
            self.AAudioStreamBuilder_setContentType = None
            self.AAudio_convertResultToText = None
            self.AAudioStream_getXRunCount = None

    def AAudio_createStreamBuilder(self, out_ptr):
        self.calls.append("createStreamBuilder")
        if self.create_rc != aaudio.AAUDIO_OK:
            return self.create_rc
        h = self._next_handle
        self._next_handle += 1
        self.builders_live.add(h)
        out_ptr._obj.value = h
        return aaudio.AAUDIO_OK

    def AAudioStreamBuilder_delete(self, builder):
        self.calls.append("deleteBuilder")
        self.builders_live.discard(builder.value if hasattr(builder, "value") else builder)
        return aaudio.AAUDIO_OK

    def AAudioStreamBuilder_setDirection(self, builder, v):
        self.props["direction"] = v

    def AAudioStreamBuilder_setSharingMode(self, builder, v):
        self.props["sharing"] = v

    def AAudioStreamBuilder_setPerformanceMode(self, builder, v):
        self.props["perf"] = v

    def AAudioStreamBuilder_setSampleRate(self, builder, v):
        self.props["sr"] = v

    def AAudioStreamBuilder_setChannelCount(self, builder, v):
        self.props["ch"] = v

    def AAudioStreamBuilder_setFormat(self, builder, v):
        self.props["fmt"] = v

    def AAudioStreamBuilder_setBufferCapacityInFrames(self, builder, v):
        self.props["cap"] = v

    def AAudioStreamBuilder_setUsage(self, builder, v):
        self.props["usage"] = v

    def AAudioStreamBuilder_setContentType(self, builder, v):
        self.props["content"] = v

    def AAudioStreamBuilder_openStream(self, builder, out_ptr):
        self.calls.append("openStream")
        if self.open_rc != aaudio.AAUDIO_OK:
            return self.open_rc
        h = self._next_handle
        self._next_handle += 1
        self.streams_live.add(h)
        out_ptr._obj.value = h
        return aaudio.AAUDIO_OK

    def AAudioStream_getSampleRate(self, stream):
        return self.sr

    def AAudioStream_getChannelCount(self, stream):
        return self.channels

    def AAudioStream_getFormat(self, stream):
        return self.fmt

    def AAudioStream_getBufferCapacityInFrames(self, stream):
        return self.cap

    def AAudioStream_setBufferSizeInFrames(self, stream, n):
        self.buf_size = min(self.cap, n)
        return self.buf_size

    def AAudioStream_getBufferSizeInFrames(self, stream):
        return self.buf_size

    def AAudioStream_getXRunCount(self, stream):
        return self.xruns

    def AAudioStream_requestStart(self, stream):
        self.calls.append("requestStart")
        if self.start_rc != aaudio.AAUDIO_OK:
            return self.start_rc
        self.started = True
        return aaudio.AAUDIO_OK

    def AAudioStream_requestStop(self, stream):
        self.calls.append("requestStop")
        self.stopped = True
        return aaudio.AAUDIO_OK

    def AAudioStream_close(self, stream):
        self.calls.append("close")
        self.streams_live.discard(stream.value if hasattr(stream, "value") else stream)
        return aaudio.AAUDIO_OK

    def AAudioStream_write(self, stream, buf, nframes, timeout_ns):
        sample_bytes = 4 if self.fmt == aaudio.AAUDIO_FORMAT_PCM_FLOAT else 2
        frame_bytes = self.channels * sample_bytes
        if not self.started:
            self.calls.append("primeWrite")
            check(timeout_ns == 0, f"prime write must be non-blocking, got timeout_ns={timeout_ns}")
            self.prime_bytes += len(buf)
            return nframes
        self.calls.append("write")
        if self.write_script:
            action = self.write_script.pop(0)
            if action < 0:
                return action
            take = min(nframes, action)
        else:
            take = nframes
        self.written.extend(buf[:take * frame_bytes])
        return take

    def AAudio_convertResultToText(self, rc):
        return f"AAUDIO_ERR_{rc}".encode("ascii")


def test_aaudio_lifecycle():
    lib = FakeAAudioLib(write_script=[500, 0, aaudio.AAUDIO_ERROR_TIMEOUT, aaudio.AAUDIO_ERROR_WOULD_BLOCK,
                                      BLOCK, aaudio.AAUDIO_ERROR_DISCONNECTED])
    sink = aaudio.open_stream(sr=SR, channels=2, block=BLOCK, _lib=lib)
    check(sink is not None, "open_stream returned None for valid fake lib")
    check(not lib.builders_live, "builder was leaked")
    check(len(lib.streams_live) == 1, "stream should be live")
    check(lib.props == {
        "direction": aaudio.AAUDIO_DIRECTION_OUTPUT,
        "sharing": aaudio.AAUDIO_SHARING_MODE_SHARED,
        "perf": aaudio.AAUDIO_PERFORMANCE_MODE_NONE,
        "sr": SR,
        "ch": 2,
        "fmt": aaudio.AAUDIO_FORMAT_PCM_I16,
        "cap": BLOCK * 4,
        "usage": aaudio.AAUDIO_USAGE_MEDIA,
        "content": aaudio.AAUDIO_CONTENT_TYPE_MUSIC,
    }, f"unexpected builder props: {lib.props}")
    check(lib.calls.index("primeWrite") < lib.calls.index("requestStart"), "must prime buffer before start")
    check(lib.prime_bytes == BLOCK * 2 * 4, f"unexpected prime size: {lib.prime_bytes}")

    # Test partial writes, embedded NULs, timeout/would_block, and disconnect
    pcm = np.arange(BLOCK * 2, dtype="<i2")
    pcm[0:4] = 0    # ensure embedded NUL bytes survive intact
    raw = pcm.tobytes()
    mv = memoryview(raw)

    n1 = sink.write(mv)
    check(n1 == 500 * 4, f"expected partial write of 2000 bytes, got {n1}")
    check(sink.write(mv[n1:]) == 0, "0 frames written should return 0")
    check(sink.write(mv[n1:]) == 0, "AAUDIO_ERROR_TIMEOUT should return 0")
    check(sink.write(mv[n1:]) == 0, "AAUDIO_ERROR_WOULD_BLOCK should return 0")
    n2 = sink.write(mv[n1:])
    check(n2 == len(raw) - n1, f"expected remainder {len(raw) - n1}, got {n2}")
    check(bytes(lib.written) == raw, "written PCM bytes did not match original buffer (including NULs)")
    check(sink.write(mv) == -1, "AAUDIO_ERROR_DISCONNECTED should return -1")

    sink.close()
    sink.close()    # idempotent
    check(lib.stopped and not lib.streams_live, "stream was not stopped and closed cleanly")
    print("ok   aaudio lifecycle, partial writes, timeout/would_block, disconnect, close")


def test_aaudio_float_and_api26():
    lib = FakeAAudioLib(fmt=aaudio.AAUDIO_FORMAT_PCM_FLOAT, api28=False)
    sink = aaudio.open_stream(sr=SR, channels=2, block=BLOCK, _lib=lib)
    check(sink is not None, "API 26 + PCM_FLOAT open_stream failed")
    check("usage" not in lib.props and "content" not in lib.props, "API 28 props should be skipped on API 26")
    samples = np.array([0, 16384, -16384, 32767], dtype="<i2")
    n = sink.write(memoryview(samples.tobytes()))
    check(n == 8, f"float sink should report 8 input bytes consumed, got {n}")
    got = np.frombuffer(lib.written, "<f4")
    expected = samples.astype("<f4") / 32768.0
    check(np.allclose(got, expected, atol=1e-6), f"float conversion mismatch: {got} vs {expected}")
    sink.close()
    print("ok   aaudio API 26 fallback & PCM_FLOAT conversion")


def test_aaudio_buffer_depth():
    pcm = memoryview(bytes(BLOCK * 4))
    lib = FakeAAudioLib(cap=BLOCK * 12)
    sink = aaudio.open_stream(_lib=lib)
    check(lib.buf_size == BLOCK * 3, f"the buffer starts at 3 blocks, got {lib.buf_size / BLOCK}")
    sink.write(pcm)
    check(lib.buf_size == BLOCK * 3, "no dropout, no change")
    lib.xruns += 2
    sink.write(pcm)
    sink.write(pcm)
    check(lib.buf_size == BLOCK * 4, f"a dropout adds one block, got {lib.buf_size / BLOCK}")
    sink.set_deep(True)
    check(lib.buf_size == BLOCK * 12, "screen off: the whole buffer")
    lib.xruns += 1
    sink.write(pcm)
    check(lib.buf_size == BLOCK * 12, "a dropout while deep changes nothing")
    sink.set_deep(False)
    check(lib.buf_size == BLOCK * 4, "screen on: back to the size learned before")
    for _ in range(20):
        lib.xruns += 1
        sink.write(pcm)
    check(lib.buf_size == BLOCK * 12, "never more than the device's capacity")
    sink.close()
    sink.set_deep(True)                       # after close: nothing to resize
    lib = FakeAAudioLib(api28=False)          # no dropout counter: a fixed size, as before
    sink = aaudio.open_stream(_lib=lib)
    lib.xruns = 9
    sink.write(pcm)
    check(lib.buf_size == BLOCK * 3, "without a counter the size stays")
    print("ok   aaudio buffer grows after dropouts and deepens on request")


def test_aaudio_failures_cleanup():
    for label, kw in [
        ("create fail", dict(create_rc=-889)),
        ("open fail", dict(open_rc=-889)),
        ("bad channels", dict(channels=1)),
        ("bad format", dict(fmt=99)),
        ("start fail", dict(start_rc=-895)),
    ]:
        lib = FakeAAudioLib(**kw)
        sink = aaudio.open_stream(sr=SR, channels=2, block=BLOCK, _lib=lib)
        check(sink is None, f"{label}: expected None")
        check(not lib.builders_live, f"{label}: leaked builder")
        check(not lib.streams_live, f"{label}: leaked stream")
    print("ok   aaudio error paths clean up builders and streams")


def test_backend_selection_and_config():
    expected_backends = ("auto",) + tuple(name for name, _ in engine.BACKENDS)
    check(config.AUDIO_BACKENDS == expected_backends,
          f"config.AUDIO_BACKENDS {config.AUDIO_BACKENDS} != {expected_backends}")
    for name in expected_backends:
        check(config.clean_value("audio_backend", name) == name, f"config rejected backend {name!r}")

    # Verify desktop skips aaudio/winmm as appropriate, Android prefers aaudio, Windows prefers winmm
    calls = []
    orig_is_android = engine._is_android
    orig_open_aaudio = engine._open_aaudio
    orig_is_windows = engine._is_windows
    orig_open_winmm = engine._open_winmm
    orig_which = engine.shutil.which
    try:
        engine._open_aaudio = lambda: (calls.append("aaudio") or object())
        engine._open_winmm = lambda: (calls.append("winmm") or object())
        engine.shutil.which = lambda cmd: (calls.append(cmd) and None)

        engine._is_android = lambda: False
        engine._is_windows = lambda: False
        calls.clear()
        sink, name = engine._open_backend("auto")
        check(sink is None and "aaudio" not in calls and "winmm" not in calls,
              f"Linux desktop auto probed aaudio/winmm: {calls}")

        engine._is_android = lambda: True
        engine._is_windows = lambda: False
        calls.clear()
        sink, name = engine._open_backend("auto")
        check(sink is not None and name == "aaudio" and calls == ["aaudio"],
              f"Android auto did not pick aaudio first: {name}, {calls}")

        engine._is_android = lambda: False
        engine._is_windows = lambda: True
        calls.clear()
        sink, name = engine._open_backend("auto")
        check(sink is not None and name == "winmm" and calls == ["winmm"],
              f"Windows auto did not pick winmm first: {name}, {calls}")

        engine._is_android = lambda: True
        engine._is_windows = lambda: False
        calls.clear()
        sink, name = engine._open_backend("paplay")
        check(calls[0] == "paplay" and name == "aaudio",
              f"Android preferred paplay should try paplay first then fall back to aaudio: {calls}, {name}")

        engine._is_android = lambda: False
        engine._is_windows = lambda: False
        calls.clear()
        sink, name = engine._open_backend("aaudio")
        check(sink is not None and name == "aaudio", "explicit aaudio should be attempted on any OS")

        calls.clear()
        sink, name = engine._open_backend("winmm")
        check(sink is not None and name == "winmm", "explicit winmm should be attempted on any OS")
    finally:
        engine._is_android = orig_is_android
        engine._open_aaudio = orig_open_aaudio
        engine._is_windows = orig_is_windows
        engine._open_winmm = orig_open_winmm
        engine.shutil.which = orig_which
    print("ok   backend priority, Android/Windows auto-detection, and config choices")


def test_audio_main_restart_loop():
    """Run audio_main on a background thread with fake AAudio sinks that disconnect once and recover."""
    sinks = []

    def fake_open(preferred=None):
        idx = len(sinks)
        # First sink plays 2 blocks then disconnects (e.g. headphones unplugged); second plays cleanly
        script = [BLOCK, BLOCK, aaudio.AAUDIO_ERROR_DISCONNECTED] if idx == 0 else []
        lib = FakeAAudioLib(write_script=script)
        sink = aaudio.open_stream(sr=SR, channels=2, block=BLOCK, _lib=lib)
        sinks.append((sink, lib))
        return sink, "aaudio"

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
        parent.send(("deep", True))            # the screen is off
        th.start()

        msgs = []
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and len(msgs) < 2:
            if parent.poll(0.05):
                msgs.append(parent.recv())
        parent.send(("quit",))
        th.join(timeout=3.0)
        check(not th.is_alive(), "audio_main did not exit on quit")
        check(msgs == [("ready", "aaudio"), ("ready", "aaudio")], f"expected ready + reconnect ready, got {msgs}")
        check(len(sinks) == 2, f"expected 2 sinks (initial + restarted), got {len(sinks)}")
        check(all(lib.buf_size == BLOCK * 4 for _, lib in sinks),
              "a restarted player should keep the deep buffer")
        check(all(not lib.streams_live for _, lib in sinks), "not all AAudio streams were closed on exit")
    finally:
        sys.stdout, sys.stderr = orig_stdout, orig_stderr
        engine._open_backend = orig_open
        engine.signal.signal = orig_sig
        engine.os.dup2 = orig_dup2
        parent.close()
        child.close()
    print("ok   audio_main disconnect recovery and clean shutdown")


if __name__ == "__main__":
    t0 = time.time()
    test_aaudio_lifecycle()
    test_aaudio_float_and_api26()
    test_aaudio_buffer_depth()
    test_aaudio_failures_cleanup()
    test_backend_selection_and_config()
    test_audio_main_restart_loop()
    for f in fails:
        print("FAIL", f)
    print(f"\naudio backend check: {'all ok' if not fails else f'{len(fails)} failed'} ({time.time() - t0:.1f}s wall)")
    sys.exit(1 if fails else 0)
