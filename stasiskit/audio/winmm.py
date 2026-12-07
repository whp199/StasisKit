# SPDX-License-Identifier: AGPL-3.0-or-later
"""Native Windows audio output via ctypes + winmm.dll (waveOut).

Streams raw 16-bit stereo PCM directly to Windows' built-in multimedia API
(WAVE_MAPPER, which routes through WASAPI on Windows Vista+ and follows the
default output device). Zero third-party packages or external executables.
"""

import ctypes
import sys
import time

from .dsp import BLOCK, SR

WAVE_MAPPER = 0xFFFFFFFF
WAVE_FORMAT_PCM = 1
MMSYSERR_NOERROR = 0
CALLBACK_EVENT = 0x00050000
WHDR_DONE = 0x00000001
WHDR_PREPARED = 0x00000002
WAIT_OBJECT_0 = 0x00000000
WAIT_TIMEOUT = 0x00000102

NUM_BUFFERS = 4


class WAVEFORMATEX(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("wFormatTag", ctypes.c_uint16),
        ("nChannels", ctypes.c_uint16),
        ("nSamplesPerSec", ctypes.c_uint32),
        ("nAvgBytesPerSec", ctypes.c_uint32),
        ("nBlockAlign", ctypes.c_uint16),
        ("wBitsPerSample", ctypes.c_uint16),
        ("cbSize", ctypes.c_uint16),
    ]


class WAVEHDR(ctypes.Structure):
    # Natural alignment matches <mmsystem.h> on both Win32 (32 B) and Win64 (48 B).
    _fields_ = [
        ("lpData", ctypes.c_void_p),
        ("dwBufferLength", ctypes.c_uint32),
        ("dwBytesRecorded", ctypes.c_uint32),
        ("dwUser", ctypes.c_size_t),
        ("dwFlags", ctypes.c_uint32),
        ("dwLoops", ctypes.c_uint32),
        ("lpNext", ctypes.c_void_p),
        ("reserved", ctypes.c_size_t),
    ]


_WINMM_SIGNATURES = (
    ("waveOutOpen", [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32, ctypes.POINTER(WAVEFORMATEX),
                     ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint32], ctypes.c_uint32),
    ("waveOutPrepareHeader", [ctypes.c_void_p, ctypes.POINTER(WAVEHDR), ctypes.c_uint32], ctypes.c_uint32),
    ("waveOutUnprepareHeader", [ctypes.c_void_p, ctypes.POINTER(WAVEHDR), ctypes.c_uint32], ctypes.c_uint32),
    ("waveOutWrite", [ctypes.c_void_p, ctypes.POINTER(WAVEHDR), ctypes.c_uint32], ctypes.c_uint32),
    ("waveOutReset", [ctypes.c_void_p], ctypes.c_uint32),
    ("waveOutClose", [ctypes.c_void_p], ctypes.c_uint32),
)

_WINMM_OPTIONAL = (
    ("waveOutGetErrorTextW", [ctypes.c_uint32, ctypes.c_wchar_p, ctypes.c_uint32], ctypes.c_uint32),
)

_KERNEL32_SIGNATURES = (
    ("CreateEventW", [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_wchar_p], ctypes.c_void_p),
    ("WaitForSingleObject", [ctypes.c_void_p, ctypes.c_uint32], ctypes.c_uint32),
    ("CloseHandle", [ctypes.c_void_p], ctypes.c_int32),
)


def is_windows():
    return sys.platform == "win32"


def _log(msg):
    try:
        if sys.stderr is not None:
            sys.stderr.write(msg + "\n")
            sys.stderr.flush()
    except OSError:
        pass


def _err_text(lib, rc):
    fn = getattr(lib, "waveOutGetErrorTextW", None)
    if fn is not None:
        try:
            buf = ctypes.create_unicode_buffer(256)
            if int(fn(rc, buf, len(buf))) == MMSYSERR_NOERROR and buf.value:
                return f"{buf.value} ({rc})"
        except Exception:
            pass
    return str(rc)


def _bind(lib, sigs, optional=()):
    for name, argtypes, restype in sigs:
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = restype
    for name, argtypes, restype in optional:
        fn = getattr(lib, name, None)
        if fn is not None:
            fn.argtypes = argtypes
            fn.restype = restype


def _load_libs():
    if not hasattr(ctypes, "WinDLL"):
        return None, None
    try:
        winmm = ctypes.WinDLL("winmm")
        kernel32 = ctypes.WinDLL("kernel32")
        _bind(winmm, _WINMM_SIGNATURES, _WINMM_OPTIONAL)
        _bind(kernel32, _KERNEL32_SIGNATURES)
        return winmm, kernel32
    except (OSError, AttributeError):
        return None, None


class _Slot:
    __slots__ = ("buf", "hdr", "in_flight", "prepared")

    def __init__(self, cap):
        self.buf = ctypes.create_string_buffer(cap)
        self.hdr = WAVEHDR()
        self.hdr.lpData = ctypes.addressof(self.buf)
        self.hdr.dwBufferLength = cap
        self.in_flight = False
        self.prepared = False


class WinMMSink:
    """Output sink backed by an open Windows waveOut device with a ring of buffers."""

    def __init__(self, winmm, kernel32, hwo, event, channels=2, block=BLOCK, num_buffers=NUM_BUFFERS):
        self._winmm = winmm
        self._k32 = kernel32
        self._hwo = hwo
        self._event = event
        self._frame_bytes = channels * 2
        self._slot_cap = block * self._frame_bytes
        self._slots = [_Slot(self._slot_cap) for _ in range(num_buffers)]

    def _reclaim(self):
        hdr_size = ctypes.sizeof(WAVEHDR)
        for s in self._slots:
            if s.in_flight and (s.hdr.dwFlags & WHDR_DONE):
                if s.prepared:
                    self._winmm.waveOutUnprepareHeader(self._hwo, ctypes.byref(s.hdr), hdr_size)
                    s.prepared = False
                s.in_flight = False

    def write(self, data):
        """Queue s16le PCM bytes. Returns bytes consumed, 0 if all buffers are full, or -1 on error."""
        if not self._hwo:
            return -1
        self._reclaim()
        slot = next((s for s in self._slots if not s.in_flight), None)
        if slot is None:
            return 0
        nbytes = min(len(data), self._slot_cap)
        nbytes -= nbytes % self._frame_bytes
        if nbytes <= 0:
            return 0
        chunk = data[:nbytes]
        raw = chunk.tobytes() if isinstance(chunk, memoryview) else bytes(chunk)
        slot.buf[:nbytes] = raw
        slot.hdr.lpData = ctypes.addressof(slot.buf)
        slot.hdr.dwBufferLength = nbytes
        slot.hdr.dwFlags = 0
        slot.hdr.dwLoops = 0
        hdr_size = ctypes.sizeof(WAVEHDR)
        rc = int(self._winmm.waveOutPrepareHeader(self._hwo, ctypes.byref(slot.hdr), hdr_size))
        if rc != MMSYSERR_NOERROR:
            _log(f"winmm: waveOutPrepareHeader failed: {_err_text(self._winmm, rc)}")
            return -1
        slot.prepared = True
        rc = int(self._winmm.waveOutWrite(self._hwo, ctypes.byref(slot.hdr), hdr_size))
        if rc != MMSYSERR_NOERROR:
            _log(f"winmm: waveOutWrite failed: {_err_text(self._winmm, rc)}")
            self._winmm.waveOutUnprepareHeader(self._hwo, ctypes.byref(slot.hdr), hdr_size)
            slot.prepared = False
            return -1
        slot.in_flight = True
        return nbytes

    def wait(self, conn, timeout=0.1):
        """Wait briefly for a buffer completion event while staying responsive to UI pipe messages."""
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            try:
                if conn.poll():
                    return
            except (OSError, ValueError):
                return
            self._reclaim()
            if any(not s.in_flight for s in self._slots):
                return
            left = deadline - time.monotonic()
            if left <= 0:
                return
            ms = max(1, int(min(left, 0.015) * 1000))
            if self._event:
                res = int(self._k32.WaitForSingleObject(self._event, ms))
                if res == WAIT_OBJECT_0:
                    return
            else:
                time.sleep(ms / 1000.0)

    def close(self):
        hwo = self._hwo
        self._hwo = None
        if hwo:
            try:
                self._winmm.waveOutReset(hwo)
            except Exception:
                pass
            hdr_size = ctypes.sizeof(WAVEHDR)
            for s in self._slots:
                if s.prepared or s.in_flight:
                    try:
                        self._winmm.waveOutUnprepareHeader(hwo, ctypes.byref(s.hdr), hdr_size)
                    except Exception:
                        pass
                    s.prepared = False
                    s.in_flight = False
            try:
                self._winmm.waveOutClose(hwo)
            except Exception:
                pass
        ev = self._event
        self._event = None
        if ev:
            try:
                self._k32.CloseHandle(ev)
            except Exception:
                pass


def open_stream(sr=SR, channels=2, block=BLOCK, _winmm=None, _kernel32=None):
    """Open the Windows default audio output device for s16le PCM, or return None."""
    if _winmm is not None and _kernel32 is not None:
        winmm, kernel32 = _winmm, _kernel32
    else:
        winmm, kernel32 = _load_libs()
    if winmm is None or kernel32 is None:
        return None
    event = kernel32.CreateEventW(None, 0, 0, None)
    if not event:
        _log("winmm: CreateEventW failed")
        return None
    wfx = WAVEFORMATEX(
        wFormatTag=WAVE_FORMAT_PCM,
        nChannels=channels,
        nSamplesPerSec=sr,
        nAvgBytesPerSec=sr * channels * 2,
        nBlockAlign=channels * 2,
        wBitsPerSample=16,
        cbSize=0,
    )
    hwo = ctypes.c_void_p()
    ev_val = event.value if isinstance(event, ctypes.c_void_p) else int(event)
    rc = int(winmm.waveOutOpen(ctypes.byref(hwo), WAVE_MAPPER, ctypes.byref(wfx),
                               ev_val, 0, CALLBACK_EVENT))
    if rc != MMSYSERR_NOERROR or not hwo.value:
        _log(f"winmm: waveOutOpen failed: {_err_text(winmm, rc)}")
        try:
            kernel32.CloseHandle(event)
        except Exception:
            pass
        return None
    _log(f"winmm: opened {sr} Hz, {channels} ch, 16-bit PCM ({NUM_BUFFERS}x{block} frames)")
    return WinMMSink(winmm, kernel32, hwo.value, event, channels=channels, block=block)
