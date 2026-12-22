# SPDX-License-Identifier: AGPL-3.0-or-later
"""Native Android AAudio output via ctypes (for Termux on Android 8.0+).

Talks directly to Android's public NDK library (libaaudio.so) using blocking
writes with a short timeout inside the dedicated audio process - no callbacks,
no extra packages, and no PulseAudio daemon required.
"""

import ctypes
import os
import select
import sys
import time

import numpy as np

from .dsp import BLOCK, SR

# Constants from Android NDK <aaudio/AAudio.h>
AAUDIO_OK = 0
AAUDIO_DIRECTION_OUTPUT = 0
AAUDIO_FORMAT_PCM_I16 = 1
AAUDIO_FORMAT_PCM_FLOAT = 2
AAUDIO_SHARING_MODE_EXCLUSIVE = 0
AAUDIO_SHARING_MODE_SHARED = 1
AAUDIO_PERFORMANCE_MODE_NONE = 10
AAUDIO_USAGE_MEDIA = 1           # API 28+
AAUDIO_CONTENT_TYPE_MUSIC = 2    # API 28+
AAUDIO_ERROR_DISCONNECTED = -899
AAUDIO_ERROR_TIMEOUT = -885
AAUDIO_ERROR_WOULD_BLOCK = -884

# How much sound is kept ready, in blocks of 42.7 ms. A phone slows its processor down when the
# screen goes off, and a block then sometimes takes far longer than usual to synthesise.
START_BLOCKS = 3       # ~128 ms (matches paplay/pw-cat): controls and taps are heard at once
CAPACITY_BLOCKS = 4    # the most: reached a block at a time after dropouts, or at once with set_deep().
                       # Android never keeps less than half of it (the Android app sets this higher)

_REQUIRED_SIGNATURES = (
    ("AAudio_createStreamBuilder", [ctypes.POINTER(ctypes.c_void_p)], ctypes.c_int32),
    ("AAudioStreamBuilder_delete", [ctypes.c_void_p], ctypes.c_int32),
    ("AAudioStreamBuilder_setDirection", [ctypes.c_void_p, ctypes.c_int32], None),
    ("AAudioStreamBuilder_setSampleRate", [ctypes.c_void_p, ctypes.c_int32], None),
    ("AAudioStreamBuilder_setChannelCount", [ctypes.c_void_p, ctypes.c_int32], None),
    ("AAudioStreamBuilder_setFormat", [ctypes.c_void_p, ctypes.c_int32], None),
    ("AAudioStreamBuilder_setSharingMode", [ctypes.c_void_p, ctypes.c_int32], None),
    ("AAudioStreamBuilder_setPerformanceMode", [ctypes.c_void_p, ctypes.c_int32], None),
    ("AAudioStreamBuilder_setBufferCapacityInFrames", [ctypes.c_void_p, ctypes.c_int32], None),
    ("AAudioStreamBuilder_openStream", [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)], ctypes.c_int32),
    ("AAudioStream_getSampleRate", [ctypes.c_void_p], ctypes.c_int32),
    ("AAudioStream_getChannelCount", [ctypes.c_void_p], ctypes.c_int32),
    ("AAudioStream_getFormat", [ctypes.c_void_p], ctypes.c_int32),
    ("AAudioStream_getBufferCapacityInFrames", [ctypes.c_void_p], ctypes.c_int32),
    ("AAudioStream_getBufferSizeInFrames", [ctypes.c_void_p], ctypes.c_int32),
    ("AAudioStream_setBufferSizeInFrames", [ctypes.c_void_p, ctypes.c_int32], ctypes.c_int32),
    ("AAudioStream_requestStart", [ctypes.c_void_p], ctypes.c_int32),
    ("AAudioStream_requestStop", [ctypes.c_void_p], ctypes.c_int32),
    ("AAudioStream_close", [ctypes.c_void_p], ctypes.c_int32),
    ("AAudioStream_write", [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32, ctypes.c_int64], ctypes.c_int32),
)

_OPTIONAL_SIGNATURES = (
    ("AAudioStreamBuilder_setUsage", [ctypes.c_void_p, ctypes.c_int32], None),
    ("AAudioStreamBuilder_setContentType", [ctypes.c_void_p, ctypes.c_int32], None),
    ("AAudioStream_getXRunCount", [ctypes.c_void_p], ctypes.c_int32),
    ("AAudio_convertResultToText", [ctypes.c_int32], ctypes.c_char_p),
)


def is_android():
    """True when running on Android (including Termux)."""
    return (sys.platform == "android"
            or "ANDROID_ROOT" in os.environ
            or "TERMUX_VERSION" in os.environ
            or os.path.exists("/system/bin/app_process"))


def _log(msg):
    try:
        sys.stderr.write(msg + "\n")
        sys.stderr.flush()
    except OSError:
        pass


def _err_text(lib, rc):
    fn = getattr(lib, "AAudio_convertResultToText", None)
    if fn is not None:
        try:
            raw = fn(rc)
            if raw:
                return f"{raw.decode('utf-8', 'replace')} ({rc})"
        except Exception:
            pass
    return str(rc)


def _bind(lib):
    for name, argtypes, restype in _REQUIRED_SIGNATURES:
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = restype
    for name, argtypes, restype in _OPTIONAL_SIGNATURES:
        fn = getattr(lib, name, None)
        if fn is not None:
            fn.argtypes = argtypes
            fn.restype = restype


def _load_lib():
    """Load libaaudio.so inside the audio child process (never before fork)."""
    sys_dir = "/system/lib64" if ctypes.sizeof(ctypes.c_void_p) == 8 else "/system/lib"
    for candidate in ("libaaudio.so", os.path.join(sys_dir, "libaaudio.so")):
        try:
            lib = ctypes.CDLL(candidate)
            _bind(lib)
            return lib
        except (OSError, AttributeError):
            continue
    return None


class AAudioSink:
    """Output sink backed by an open, started AAudioStream."""

    def __init__(self, lib, stream, fmt=AAUDIO_FORMAT_PCM_I16, channels=2, write_timeout_ns=25_000_000,
                 block=BLOCK, size=0, capacity=0):
        self._lib = lib
        self._stream = stream
        self._fmt = fmt
        self._channels = channels
        self._in_frame_bytes = channels * 2      # engine always supplies s16le stereo
        self._timeout_ns = write_timeout_ns
        self._last_write_dur = 0.0
        self._block = block
        self._size = size                        # frames kept ready, and the most there can be
        self._capacity = capacity
        self._deep = False
        self._xrun_count = getattr(lib, "AAudioStream_getXRunCount", None)
        self._xruns = self._count_xruns()

    def _count_xruns(self):
        return max(0, int(self._xrun_count(self._stream))) if self._xrun_count is not None else 0

    def set_deep(self, deep):
        """Keep much more sound ready (at the price of slower reactions), or go back to normal."""
        if self._stream and bool(deep) != self._deep:
            self._deep = bool(deep)
            self._lib.AAudioStream_setBufferSizeInFrames(self._stream, self._capacity if deep else self._size)

    def _after_dropouts(self):
        """The device ran dry since the last look: keep a little more ready from now on."""
        n = self._count_xruns()
        if n > self._xruns and not self._deep and self._size < self._capacity:
            self._size = min(self._size + self._block, self._capacity)
            self._lib.AAudioStream_setBufferSizeInFrames(self._stream, self._size)
        self._xruns = n

    def write(self, data):
        """Write s16le PCM bytes. Returns bytes consumed, 0 if buffer full, or -1 on error."""
        if not self._stream:
            return -1
        nframes = len(data) // self._in_frame_bytes
        if nframes <= 0:
            return 0
        nbytes = nframes * self._in_frame_bytes
        chunk = data[:nbytes]
        if self._fmt == AAUDIO_FORMAT_PCM_FLOAT:
            raw = (np.frombuffer(chunk, "<i2").astype("<f4") / 32768.0).tobytes()
        else:
            raw = chunk.tobytes() if isinstance(chunk, memoryview) else bytes(chunk)
        t0 = time.monotonic()
        written = int(self._lib.AAudioStream_write(self._stream, raw, nframes, self._timeout_ns))
        self._last_write_dur = time.monotonic() - t0
        if written > 0:
            self._after_dropouts()
            return written * self._in_frame_bytes
        if written in (0, AAUDIO_ERROR_TIMEOUT, AAUDIO_ERROR_WOULD_BLOCK):
            return 0
        _log(f"aaudio: write failed: {_err_text(self._lib, written)}")
        return -1

    def wait(self, conn, timeout=0.1):
        """Poll the UI pipe without busy-spinning if AAudioStream_write returned early."""
        dt = 0.0 if self._last_write_dur >= 0.005 else min(timeout, 0.02)
        try:
            select.select([conn], [], [], dt)
        except (OSError, ValueError, TypeError):
            time.sleep(dt)

    def close(self):
        stream = self._stream
        self._stream = None
        if stream:
            try:
                self._lib.AAudioStream_requestStop(stream)
            except Exception:
                pass
            try:
                self._lib.AAudioStream_close(stream)
            except Exception:
                pass


def open_stream(sr=SR, channels=2, block=BLOCK, _lib=None):
    """Open, prime and start a shared AAudio output stream, or return None."""
    lib = _lib if _lib is not None else _load_lib()
    if lib is None:
        return None
    builder = ctypes.c_void_p()
    rc = int(lib.AAudio_createStreamBuilder(ctypes.byref(builder)))
    if rc != AAUDIO_OK or not builder.value:
        _log(f"aaudio: createStreamBuilder failed: {_err_text(lib, rc)}")
        return None
    stream = ctypes.c_void_p()
    try:
        lib.AAudioStreamBuilder_setDirection(builder, AAUDIO_DIRECTION_OUTPUT)
        lib.AAudioStreamBuilder_setSharingMode(builder, AAUDIO_SHARING_MODE_SHARED)
        lib.AAudioStreamBuilder_setPerformanceMode(builder, AAUDIO_PERFORMANCE_MODE_NONE)
        lib.AAudioStreamBuilder_setSampleRate(builder, sr)
        lib.AAudioStreamBuilder_setChannelCount(builder, channels)
        lib.AAudioStreamBuilder_setFormat(builder, AAUDIO_FORMAT_PCM_I16)
        lib.AAudioStreamBuilder_setBufferCapacityInFrames(builder, block * CAPACITY_BLOCKS)
        set_usage = getattr(lib, "AAudioStreamBuilder_setUsage", None)
        if set_usage is not None:
            set_usage(builder, AAUDIO_USAGE_MEDIA)
        set_content = getattr(lib, "AAudioStreamBuilder_setContentType", None)
        if set_content is not None:
            set_content(builder, AAUDIO_CONTENT_TYPE_MUSIC)
        rc = int(lib.AAudioStreamBuilder_openStream(builder, ctypes.byref(stream)))
    finally:
        lib.AAudioStreamBuilder_delete(builder)
    if rc != AAUDIO_OK or not stream.value:
        _log(f"aaudio: openStream failed: {_err_text(lib, rc)}")
        return None

    try:
        actual_sr = int(lib.AAudioStream_getSampleRate(stream))
        actual_ch = int(lib.AAudioStream_getChannelCount(stream))
        actual_fmt = int(lib.AAudioStream_getFormat(stream))
        if actual_ch != channels or actual_fmt not in (AAUDIO_FORMAT_PCM_I16, AAUDIO_FORMAT_PCM_FLOAT):
            _log(f"aaudio: unsupported stream format (sr={actual_sr}, ch={actual_ch}, fmt={actual_fmt})")
            lib.AAudioStream_close(stream)
            return None

        cap = int(lib.AAudioStream_getBufferCapacityInFrames(stream))
        target = min(cap, block * START_BLOCKS) if cap > 0 else block * START_BLOCKS
        if target > 0:
            lib.AAudioStream_setBufferSizeInFrames(stream, target)
        buf_size = int(lib.AAudioStream_getBufferSizeInFrames(stream))

        # Prime the buffer with silence before starting to avoid an initial underflow.
        prime_frames = min(buf_size if buf_size > 0 else block * 2, block * 2)
        if prime_frames > 0:
            sample_bytes = 4 if actual_fmt == AAUDIO_FORMAT_PCM_FLOAT else 2
            silence = bytes(prime_frames * channels * sample_bytes)
            lib.AAudioStream_write(stream, silence, prime_frames, 0)

        rc = int(lib.AAudioStream_requestStart(stream))
        if rc != AAUDIO_OK:
            _log(f"aaudio: requestStart failed: {_err_text(lib, rc)}")
            lib.AAudioStream_close(stream)
            return None

        _log(f"aaudio: opened {actual_sr} Hz, {actual_ch} ch, fmt={actual_fmt}, buf={buf_size}/{cap}")
        return AAudioSink(lib, stream, fmt=actual_fmt, channels=actual_ch, block=block,
                          size=buf_size, capacity=max(cap, buf_size))
    except Exception as e:
        _log(f"aaudio: setup failed: {e}")
        try:
            lib.AAudioStream_close(stream)
        except Exception:
            pass
        return None
