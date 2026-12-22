# SPDX-License-Identifier: AGPL-3.0-or-later
"""Audio engine: a mixer running in its own process, streaming raw PCM to a
native sink (Android AAudio) or system player (paplay / pw-cat / pacat /
aplay / sox / ffplay / mpv).

The UI process talks to it through a multiprocessing pipe with small tuples,
so heavy numpy synthesis never stalls the animation (no shared GIL).
"""

import collections
import math
import multiprocessing as mp
import os
import select
import shutil
import signal
import subprocess
import sys
import threading
import time
import wave

import numpy as np

from ..config import cache_dir
from .dsp import BLOCK, SR, Param, Reverb
from .sources import LAYER_KEYS, LAYER_LABELS, LAYER_PRESETS, LAYERS

DEFAULT_LEVELS = {
    "drone": 0.6, "noise": 0.3, "ambience": 0.5, "rain": 0.0, "ocean": 0.0, "wind": 0.0,
    "stream": 0.0, "crickets": 0.0, "fire": 0.0, "deepsea": 0.0, "shiphum": 0.0, "taps": 0.8,
}
DEFAULT_PRESETS = {k: (p[0] if p else None) for k, p in LAYER_PRESETS.items()}

BACKENDS = [
    ("aaudio", None),   # Android / Termux native AAudio (libaaudio.so via ctypes)
    ("winmm", None),    # Windows native audio (winmm.dll waveOut via ctypes)
    ("paplay", ["paplay", "--raw", "--format=s16le", f"--rate={SR}", "--channels=2",
                "--latency-msec=120", "--client-name=StasisKit", "--stream-name=StasisKit"]),
    ("pw-cat", ["pw-cat", "--playback", "--raw", "--format", "s16", "--rate", str(SR), "--channels", "2",
                "--latency", "120ms", "-"]),
    ("pacat", ["pacat", "--playback", "--raw", "--format=s16le", f"--rate={SR}", "--channels=2",
               "--latency-msec=120", "--client-name=StasisKit"]),
    ("aplay", ["aplay", "-q", "-t", "raw", "-f", "S16_LE", "-r", str(SR), "-c", "2", "--buffer-time=200000"]),
    ("sox", ["play", "-q", "-t", "raw", "-r", str(SR), "-e", "signed", "-b", "16", "-c", "2", "-"]),
    ("ffplay", ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", "-f", "s16le", "-ar", str(SR),
                "-ch_layout", "stereo", "-i", "-"]),
    ("mpv", ["mpv", "--no-video", "--no-terminal", "--no-config", "--really-quiet", "--cache=no",
             "--audio-buffer=0.12", "--demuxer=rawaudio", f"--demuxer-rawaudio-rate={SR}",
             "--demuxer-rawaudio-channels=2", "--demuxer-rawaudio-format=s16le", "-"]),
]

STATE_EVENTS = {"drone"}   # layers whose events are state hints, not sounds: kept while silent or busy
STALL_SECS = 5.0       # a player that accepts nothing for this long is restarted
HEALTHY_SECS = 60.0    # this much good playback forgives earlier player crashes
# RIFF sizes are 32-bit: whole 16-bit stereo blocks that fit (~372 min)
WAV_MAX_BLOCKS = (0xFFFFFFFF - 36) // (BLOCK * 4)
WAV_MAX_SECONDS = WAV_MAX_BLOCKS * BLOCK / SR


def vol_curve(v):
    """Slider position 0..1 -> linear gain (roughly perceptual)."""
    v = max(0.0, min(1.0, v))
    return v * v


class Mixer:
    def __init__(self, seed=None, levels=None, presets=None, master=0.8):
        self.rng = np.random.default_rng(seed)
        self.sources = {cls.key: cls(self.rng) for cls in LAYERS}
        self.vol = {k: Param(0.0, 0.35) for k in LAYER_KEYS}
        self.master = Param(vol_curve(master), 0.3)
        self.fade = Param(1.0, 2.0)
        self.muted = False
        self.reverb = Reverb(self.rng, 4.8)
        levels = dict(DEFAULT_LEVELS, **(levels or {}))
        for k, v in levels.items():
            if k in self.vol:
                self.vol[k].jump(vol_curve(v))
        for k, p in (presets or {}).items():
            if k in self.sources and p:
                self.sources[k].set_preset(p, instant=True)   # saved state: no crossfade from defaults

    def apply(self, msg):
        op = msg[0]
        if op == "vol" and msg[1] in self.vol:
            self.vol[msg[1]].set(vol_curve(msg[2]))
        elif op == "preset" and msg[1] in self.sources:
            self.sources[msg[1]].set_preset(msg[2])
        elif op == "master":
            self.master.set(vol_curve(msg[1]))
        elif op == "mute":
            self.muted = bool(msg[1])
        elif op == "fade":
            self.fade.set(msg[1], max(0.05, msg[2] / 4.0))
        elif op == "ambience":
            self.sources["ambience"].set_scene(msg[1])
        elif op == "event":
            layer = msg[2].get("layer", "taps")
            src = self.sources.get(layer)
            # a silent layer skips one-shot sounds; the drone's events are hints it keeps
            # (which chants suit the view) and make no sound, so they always get through
            if src is not None and layer in self.vol and (layer in STATE_EVENTS or self.vol[layer].v > 1e-4):
                kw = {k: v for k, v in msg[2].items() if k != "layer"}
                if any(isinstance(v, (float, np.floating)) and not math.isfinite(v) for v in kw.values()):
                    return      # NaN / inf would slip through min()/max() clamps and only break in render()
                try:
                    src.event(msg[1], **kw)
                except Exception:
                    pass    # a malformed event must never take the audio process down (not only a TypeError: an
                    #         OverflowError from a huge int, say, would end the sound for the rest of the night)

    def _fresh(self, old):
        """A new instance of a broken source, with its preset (or, for the scene ambience, its scene)."""
        new = type(old)(self.rng)
        try:
            if getattr(old, "preset", None):
                new.set_preset(old.preset, instant=True)
            if getattr(old, "current", None) is not None and hasattr(new, "set_scene"):
                new.set_scene(old.current)
        except Exception:
            pass
        return new

    def render(self):
        dry = np.zeros((2, BLOCK))
        send = np.zeros(BLOCK)
        for key, src in self.sources.items():
            vp = self.vol[key]
            if vp.v < 1e-5 and vp.target < 1e-5:
                if key == "taps":
                    src.render()   # drain the grain bus
                continue
            g = vp.ramp()
            try:
                sig = src.render()
                ok = np.isfinite(sig).all()
            except Exception:
                ok = False
            if not ok:
                # A source that breaks (a value that only goes wrong inside its synthesis) is restarted, silent
                # for this block, instead of ending the sound - or sending NaN to the speakers - for the night.
                src = self.sources[key] = self._fresh(src)
                sig = np.zeros((2, BLOCK))
            sig = sig * g
            dry += sig * (1.0 - 0.4 * src.wet)
            if src.wet > 0:
                send += (sig[0] + sig[1]) * (0.5 * src.wet)
        out = dry + self.reverb.process(send) * 0.6
        m = self.master.ramp() * self.fade.ramp()
        if self.muted:
            m = 0.0
        out = np.tanh(out * m * 2.6)
        return out


def _close_player(proc, grace=0.3):
    """Stop and reap a player. It is signalled before stdin is closed, so the
    close can never block on a full pipe (and never leaves an orphan behind)."""
    if proc is None:
        return
    for stop in (proc.terminate, proc.kill):
        try:
            stop()
            proc.wait(timeout=grace)
            break
        except Exception:
            pass
    try:
        proc.stdin.close()
    except Exception:
        pass


class _PipeSink:
    """Subprocess player reading raw 16-bit stereo PCM from stdin."""

    def __init__(self, proc):
        self.proc = proc
        self.fd = proc.stdin.fileno()

    def write(self, data):
        try:
            return os.write(self.fd, data)
        except BlockingIOError:
            return 0
        except OSError:
            return -1

    def wait(self, conn, timeout=0.1):
        if sys.platform == "win32":
            try:
                conn.poll(min(timeout, 0.02))
            except (OSError, ValueError):
                time.sleep(min(timeout, 0.02))
        else:
            select.select([conn], [self.proc.stdin], [], timeout)

    def close(self):
        _close_player(self.proc)
        self.proc = None


def _is_android():
    from .aaudio import is_android
    return is_android()


def _open_aaudio():
    from .aaudio import open_stream
    return open_stream(sr=SR, channels=2, block=BLOCK)


def _is_windows():
    from .winmm import is_windows
    return is_windows()


def _open_winmm():
    from .winmm import open_stream
    return open_stream(sr=SR, channels=2, block=BLOCK)


def _open_backend(preferred=None):
    order = BACKENDS
    if preferred and preferred != "auto":
        order = [b for b in BACKENDS if b[0] == preferred] + [b for b in BACKENDS if b[0] != preferred]
    for name, cmd in order:
        if name == "aaudio":
            if preferred != "aaudio" and not _is_android():
                continue
            sink = _open_aaudio()
            if sink is not None:
                return sink, name
            continue
        if name == "winmm":
            if preferred != "winmm" and not _is_windows():
                continue
            sink = _open_winmm()
            if sink is not None:
                return sink, name
            continue
        if not shutil.which(cmd[0]):
            continue
        popen_kw = dict(stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if sys.platform == "win32":
            popen_kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        else:
            popen_kw["start_new_session"] = True
        try:
            proc = subprocess.Popen(cmd, **popen_kw)
        except OSError:
            continue
        fd = proc.stdin.fileno()
        try:
            import fcntl
            fcntl.fcntl(fd, fcntl.F_SETPIPE_SZ, BLOCK * 4 * 2)
        except (OSError, AttributeError, ImportError):
            pass
        # all writes go straight to the fd, non-blocking, so a stuck player can never hang us
        if hasattr(os, "set_blocking"):
            os.set_blocking(fd, False)
        try:
            os.write(fd, bytes(BLOCK * 4 * 2))
        except BlockingIOError:
            pass
        except OSError:
            _close_player(proc)
            continue
        time.sleep(0.25)
        if proc.poll() is None:
            return _PipeSink(proc), name
        _close_player(proc)
    return None, None


def _log_path():
    d = cache_dir()
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "audio.log")


def _layer(msg):
    """The mixer layer an ("event", name, kwargs) message is for."""
    kw = msg[2] if len(msg) > 2 and isinstance(msg[2], dict) else {}
    return kw.get("layer", "taps")


def _tell(conn, msg):
    """Status message to the UI; dropped rather than blocking if the UI is not reading."""
    try:
        if sys.platform == "win32" or select.select([], [conn], [], 0)[1]:
            conn.send(msg)
    except (OSError, ValueError):
        pass


class _ParentWatch:
    """Detect whether the UI process that spawned audio_main is still alive."""

    def __init__(self, ppid0):
        self._ppid0 = ppid0
        self._handle = None
        self._k32 = None
        self._dead = False
        if sys.platform == "win32" and ppid0:
            try:
                import ctypes
                k32 = ctypes.WinDLL("kernel32", use_last_error=True)
                k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint32]
                k32.OpenProcess.restype = ctypes.c_void_p
                k32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
                k32.WaitForSingleObject.restype = ctypes.c_uint32
                k32.CloseHandle.argtypes = [ctypes.c_void_p]
                k32.CloseHandle.restype = ctypes.c_int32
                h = k32.OpenProcess(0x00100000, 0, int(ppid0))   # SYNCHRONIZE
                if h:
                    self._handle = h
                    self._k32 = k32
                elif ctypes.get_last_error() == 87:              # ERROR_INVALID_PARAMETER: already gone
                    self._dead = True
            except Exception:
                pass

    def alive(self):
        if self._dead:
            return False
        if sys.platform == "win32":
            if self._handle is not None:
                return int(self._k32.WaitForSingleObject(self._handle, 0)) == 0x00000102  # WAIT_TIMEOUT
            return True
        return os.getppid() == self._ppid0

    def close(self):
        h = self._handle
        self._handle = None
        if h is not None and self._k32 is not None:
            try:
                self._k32.CloseHandle(h)
            except Exception:
                pass


def _set_deep(sink, deep):
    """Ask a player that can (AAudio) to keep more sound ready."""
    fn = getattr(sink, "set_deep", None)
    if fn is not None:
        fn(deep)


def audio_main(conn, init, backend="auto", ui_conn=None):
    """Entry point of the audio process."""
    if ui_conn is not None:
        ui_conn.close()   # drop the inherited UI end, so recv() sees EOF if the UI dies
    ppid0 = init.get("ppid") or os.getppid()
    parent_watch = _ParentWatch(ppid0)
    log_file = None
    try:
        if sys.platform == "win32":
            log_file = open(_log_path(), "a", encoding="utf-8", buffering=1)
            sys.stdout = log_file
            sys.stderr = log_file
        else:
            fd = os.open(_log_path(), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
            os.dup2(fd, 1)
            os.dup2(fd, 2)
            devnull = os.open(os.devnull, os.O_RDONLY)
            os.dup2(devnull, 0)
    except OSError:
        pass
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))
    except (ValueError, OSError):
        pass
    try:
        mixer = Mixer(init.get("seed"), init.get("levels"), init.get("presets"), init.get("master", 0.8))
        mixer.muted = bool(init.get("muted"))
        if init.get("ambience"):
            mixer.sources["ambience"].set_scene(init["ambience"])
    except Exception as e:  # pragma: no cover - logged for the user
        _tell(conn, ("error", f"synth init failed: {e}"))
        parent_watch.close()
        raise
    sink, name = _open_backend(backend)
    if sink is None:
        if _is_android():
            hint = "AAudio unavailable and no player found (try: pkg install pulseaudio or mpv)"
        elif _is_windows():
            hint = "Windows audio device unavailable (check output device)"
        else:
            hint = "no audio player found (install pulseaudio-utils/pipewire, alsa-utils, sox or mpv)"
        _tell(conn, ("error", hint))
        parent_watch.close()
        if log_file is not None:
            log_file.close()
        return
    _tell(conn, ("ready", name))
    restarts = 0
    started = last_io = time.monotonic()
    pending = b""          # rendered PCM the player has not taken yet
    announce = False       # tell the UI once a restarted player takes data
    deep = False           # nobody is watching: smooth playback matters more than quick reactions
    try:
        while True:
            stuck = pending and time.monotonic() - last_io > 0.5
            while conn.poll():
                try:
                    msg = conn.recv()
                except (EOFError, OSError):
                    return
                if msg[0] == "quit":
                    return
                if msg[0] == "deep":
                    deep = bool(msg[1])
                    _set_deep(sink, deep)
                if not (stuck and msg[0] == "event" and _layer(msg) not in STATE_EVENTS):
                    mixer.apply(msg)    # (but don't pile up taps while the player is stuck)
            if not parent_watch.alive():   # orphaned (parent exited)
                return
            if not pending:
                block = mixer.render()
                pending = memoryview((np.clip(block.T, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())
            n = sink.write(pending)
            now = time.monotonic()
            if n > 0:
                pending = pending[n:]
                last_io = now
                if announce:
                    announce = False
                    _tell(conn, ("ready", name))
                continue
            if n == 0 and now - last_io < STALL_SECS:
                sink.wait(conn, 0.1)   # room in the pipe, or a message
                continue
            # the player died or stopped taking data: replace it
            sink.close()
            pending = b""              # start the new sink on a clean frame boundary
            if n == 0:
                _tell(conn, ("error", f"{name} stopped taking audio - restarting it"))
            else:
                if last_io - started >= HEALTHY_SECS:
                    restarts = 0
                restarts += 1
                if restarts > 5:
                    _tell(conn, ("error", f"{name} keeps exiting"))
                    return
                time.sleep(0.15)       # let audio routing / Bluetooth switches settle
            sink, name = _open_backend(backend)
            if sink is None:
                time.sleep(0.35)
                sink, name = _open_backend(backend)
            if sink is None:
                _tell(conn, ("error", "audio player died"))
                return
            _set_deep(sink, deep)
            started = last_io = time.monotonic()
            announce = True
    finally:
        if sink is not None:
            sink.close()
        parent_watch.close()
        if log_file is not None:
            try:
                log_file.close()
            except OSError:
                pass


class AudioClient:
    """UI-side handle. Keeps a mirror of mixer state for drawing the mixer."""

    def __init__(self, enabled=True, levels=None, presets=None, master=0.8, muted=False, backend="auto"):
        self.enabled = enabled
        self.levels = dict(DEFAULT_LEVELS, **(levels or {}))
        self.presets = dict(DEFAULT_PRESETS, **{k: v for k, v in (presets or {}).items() if k in DEFAULT_PRESETS})
        for k, v in list(self.presets.items()):
            ps = LAYER_PRESETS.get(k)
            if ps and v not in ps:
                self.presets[k] = ps[0]
        self.master = master
        self.muted = muted
        self.backend = backend
        self.status = "off" if not enabled else "starting"
        self.backend_name = None
        self.conn = None
        self.proc = None
        self.unsent = {}          # settings waiting for room in the pipe, latest per control
        self._tx_lock = threading.Lock()
        self._tx_wake = threading.Event()
        self._tx_events = collections.deque(maxlen=8)
        self._tx_stop = False
        self._tx_lost = False
        self._tx_thread = None
        self.fade_level = 1.0
        self.ambience_key = None

    # -- process control --------------------------------------------------
    def start(self, ambience=None):
        if not self.enabled:
            return
        self.ambience_key = ambience
        method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
        ctx = mp.get_context(method)
        parent, child = ctx.Pipe()
        init = dict(levels=self.levels, presets=self.presets, master=self.master, muted=self.muted,
                    ambience=ambience, seed=int(time.time()) & 0xFFFFFF, ppid=os.getpid())
        # under fork, the child also inherits our end and closes its copy so EOF works if the UI dies
        ui_end = parent if method == "fork" else None
        self.proc = ctx.Process(target=audio_main, args=(child, init, self.backend, ui_end), daemon=True,
                                name="stasiskit-audio")
        self.proc.start()
        child.close()
        self.conn = parent
        if sys.platform == "win32":
            self._tx_stop = False
            self._tx_lost = False
            self._tx_thread = threading.Thread(target=self._tx_loop, name="stasiskit-audio-tx", daemon=True)
            self._tx_thread.start()

    def _tx_loop(self):
        """Windows non-blocking sender: drains coalesced controls so the UI thread never blocks."""
        conn = self.conn
        while True:
            self._tx_wake.wait(0.2)
            self._tx_wake.clear()
            while True:
                with self._tx_lock:
                    if ("quit",) in self.unsent:
                        msg = self.unsent.pop(("quit",))
                    elif self._tx_stop:
                        return
                    elif self.unsent:
                        msg = self.unsent.pop(next(iter(self.unsent)))
                    elif self._tx_events:
                        msg = self._tx_events.popleft()
                    else:
                        break
                try:
                    conn.send(msg)
                except (OSError, ValueError):
                    self._tx_lost = True
                    return
                if msg[0] == "quit":
                    return

    def poll(self):
        if not self.conn:
            return
        if self._tx_lost:
            self._lost()
            return
        try:
            while self.conn.poll():
                msg = self.conn.recv()
                if msg[0] == "ready":
                    self.status = "on"
                    self.backend_name = msg[1]
                elif msg[0] == "error":
                    self.status = "error: " + msg[1]
        except (EOFError, OSError):
            self._lost()
        if sys.platform != "win32" and self.unsent:
            self._flush()

    def _lost(self):
        if not self.status.startswith("error"):   # keep the reason the audio process gave
            self.status = "stopped"
        self._tx_stop = True
        self._tx_wake.set()
        try:
            self.conn.close()
        except Exception:
            pass
        self.conn = None
        with self._tx_lock:
            self.unsent.clear()
            self._tx_events.clear()

    def stop(self):
        self._send("quit")    # best effort, never blocks
        if self._tx_thread is not None:
            with self._tx_lock:
                self._tx_stop = True
            self._tx_wake.set()
            self._tx_thread.join(timeout=0.4)
            self._tx_thread = None
        if self.proc is not None:
            self.proc.join(timeout=1.5)
            for kill in (self.proc.terminate, self.proc.kill):
                if not self.proc.is_alive():
                    break
                kill()
                self.proc.join(timeout=1.0)
        if self.conn:
            try:
                self.conn.close()
            except OSError:
                pass
        self.conn = None

    def _send(self, *msg):
        """Never blocks the UI. If the audio process is not draining its pipe (e.g. stuck
        on a player), taps are dropped; settings, and the drone's hints, wait in `unsent`
        (the latest of each) until there is room."""
        if not self.conn:
            return
        if sys.platform == "win32":
            with self._tx_lock:
                if msg[0] == "event" and _layer(msg) not in STATE_EVENTS:
                    self._tx_events.append(msg)
                else:
                    self.unsent[msg[:2] if msg[0] in ("vol", "preset", "event") else msg[:1]] = msg
            self._tx_wake.set()
            return
        if msg[0] == "event" and _layer(msg) not in STATE_EVENTS:
            self._flush(msg)
        else:
            self.unsent[msg[:2] if msg[0] in ("vol", "preset", "event") else msg[:1]] = msg
            self._flush()

    def _flush(self, event=None):
        if not self.conn:
            return

        def room():
            return select.select([], [self.conn], [], 0)[1]
        try:
            while self.unsent and room():
                self.conn.send(self.unsent.pop(next(iter(self.unsent))))
            if event and not self.unsent and room():
                self.conn.send(event)
        except (OSError, ValueError):
            self._lost()

    # -- controls -----------------------------------------------------------
    @property
    def active(self):
        return self.status == "on"

    def set_level(self, layer, v):
        v = round(max(0.0, min(1.0, v)), 3)
        self.levels[layer] = v
        self._send("vol", layer, v)

    def set_preset(self, layer, name):
        self.presets[layer] = name
        self._send("preset", layer, name)

    def cycle_preset(self, layer, step=1):
        ps = LAYER_PRESETS.get(layer)
        if not ps:
            return None
        cur = self.presets.get(layer) or ps[0]
        i = (ps.index(cur) + step) % len(ps) if cur in ps else 0
        self.set_preset(layer, ps[i])
        return ps[i]

    def set_master(self, v):
        self.master = round(max(0.0, min(1.0, v)), 3)
        self._send("master", self.master)

    def toggle_mute(self):
        self.muted = not self.muted
        self._send("mute", self.muted)
        return self.muted

    def fade_to(self, level, seconds):
        self.fade_level = level
        self._send("fade", float(level), float(seconds))

    def ambience(self, key):
        if key != self.ambience_key:
            self.ambience_key = key
            self._send("ambience", key)

    def event(self, name, **kw):
        """Scene-triggered sound (nail taps, breaking waves...).  `layer` picks the
        mixer layer that plays it (default "taps"); muted layers drop it here.  The
        drone's events are hints (the cathedral's hymn theme), sent even while it is
        silent so it has them when it is raised."""
        layer = kw.get("layer", "taps")
        if layer in STATE_EVENTS or self.levels.get(layer, 0) > 0:
            self._send("event", name, kw)

    def summary(self):
        parts = []
        for k in LAYER_KEYS:
            v = self.levels.get(k, 0)
            if v > 0.01 and k != "taps":
                p = self.presets.get(k)
                lbl = LAYER_LABELS[k].lower()
                parts.append(f"{lbl}{':' + p if p and k in ('drone', 'noise') else ''}")
        return " · ".join(parts) if parts else "silence"


def render_wav(path, seconds, levels=None, presets=None, master=0.8, ambience=None, seed=None,
               progress=None):
    """Offline render of the current mix to a 16-bit stereo WAV file."""
    nblocks = seconds * SR / BLOCK
    if not nblocks <= WAV_MAX_BLOCKS + 1e-6:   # checked up front, not after hours of rendering (also NaN/inf)
        m = int(WAV_MAX_SECONDS // 60)
        raise ValueError(f"WAV files are limited to {m // 60} h {m % 60} min of 48 kHz stereo audio "
                         f"({seconds / 60:g} min requested); export {m} min or less")
    nblocks = min(int(math.ceil(nblocks)), WAV_MAX_BLOCKS)
    mixer = Mixer(seed, levels, presets, master)
    if ambience:
        mixer.sources["ambience"].set_scene(ambience)
    fade_blocks = int(min(10.0, seconds * 0.1) * SR / BLOCK)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        for i in range(nblocks):
            blk = mixer.render()
            if i < fade_blocks:
                blk *= np.linspace(i, i + 1, BLOCK) / fade_blocks
            elif i >= nblocks - fade_blocks:
                j = nblocks - i
                blk *= np.linspace(j, j - 1, BLOCK) / fade_blocks
            wf.writeframes((np.clip(blk.T, -1, 1) * 32767).astype("<i2").tobytes())
            if progress and i % 50 == 0:
                progress(i / nblocks)
    return path
