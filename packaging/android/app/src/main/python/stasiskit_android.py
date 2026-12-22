# SPDX-License-Identifier: AGPL-3.0-or-later
"""StasisKit inside an Android app (run by Chaquopy; the Java half is packaging/android/app/src/main/java).

Two processes, as on the desktop:

* the app process runs `run()` on its own thread: the ordinary StasisKit `App`, with `Phone` as its terminal.
  `Phone` sends each frame to the GPU as a grid of cells (glyph number and two colours a cell) and takes
  commands ("key:right", "timer:45", ...) from the Java side's queue;
* the `:audio` process runs `audio_service()`: the ordinary `audio_main`, reached through a Unix socket in the
  app's private folder, since an Android app cannot fork.
"""

import collections
import json
import os
import re
import socket
import sys
import time
import traceback
import types
from multiprocessing.connection import Connection

import numpy as np

SOCKET = "audio.sock"
KEY_HINT = re.compile(r"\[[A-Za-z?]\]")       # companion lines about keys ("Press [b] ...") make no sense here
DETAIL = {"small": 0.78, "normal": 1.0, "large": 1.3}     # letter size, as a factor of the normal cell width
CELL_DP = 6.0                                 # normal cell width in dp
MIN_COLS = 66                                 # the companion's portrait needs 64 columns
MAX_CELLS = 7000                              # keeps big screens (tablets) at a workable frame rate
UNKNOWN = 0xFFFF
SOUND_BLOCKS = 12                             # sound kept ready with the screen off: ~0.5 s; Android then never keeps
                                              # less than half of that, so with the screen on it is ~0.25 s
PICTURE_DELAY = 3                             # frames: the picture waits for that sound, so taps are heard when seen
IDLE_END_SECS = 600                           # paused, or asleep with the screen still lit, for this long: stop


def _setup_env(files, cache):
    os.environ["HOME"] = files
    os.environ["XDG_CONFIG_HOME"] = os.path.join(files, "config")
    os.environ["XDG_CACHE_HOME"] = cache
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


# =============================================================================
# The audio process
# =============================================================================
def audio_service(files, cache):
    """Serve the app process for as long as Android keeps the service alive."""
    _setup_env(files, cache)
    from stasiskit.audio import aaudio
    from stasiskit.audio.engine import audio_main
    aaudio.CAPACITY_BLOCKS = SOUND_BLOCKS
    path = os.path.join(files, SOCKET)
    while True:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.connect(path)
        except OSError:                       # the app is not listening yet (or any more)
            s.close()
            time.sleep(0.2)
            continue
        conn = Connection(s.detach())
        t0 = time.monotonic()
        try:
            init = conn.recv()
            init["ppid"] = os.getppid()       # both processes are children of Android's zygote
            audio_main(conn, init)
        except (EOFError, OSError):
            pass
        except Exception:
            traceback.print_exc()
        finally:
            conn.close()
        time.sleep(0.3 if time.monotonic() - t0 > 5.0 else 2.0)


def _service_audio_class():
    from stasiskit.audio.engine import AudioClient

    class ServiceAudio(AudioClient):
        """AudioClient whose audio process is the app's `:audio` service."""

        bridge = None
        paused = False                        # by a call, another app, or the lock-screen button
        deep = False                          # the screen is off: keep more sound ready
        _srv = None

        def start(self, ambience=None):
            if not self.enabled:
                return
            self.ambience_key = ambience
            path = os.path.join(os.environ["HOME"], SOCKET)
            try:
                os.unlink(path)
            except OSError:
                pass
            self._srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self._srv.bind(path)
            self._srv.listen(1)
            self._srv.setblocking(False)
            self.bridge.startAudio()

        def _accept(self):
            """A new audio process (the first, or one Android restarted) gets the settings as they are now."""
            try:
                s, _ = self._srv.accept()
            except OSError:
                return
            s.setblocking(True)
            if self.conn is not None:
                self._lost()
            self.unsent.clear()
            conn = Connection(s.detach())
            try:
                conn.send(dict(levels=self.levels, presets=self.presets, master=self.master,
                               muted=self.muted or self.paused, ambience=self.ambience_key,
                               seed=int(time.time()) & 0xFFFFFF))
            except OSError:
                conn.close()
                return
            self.conn = conn
            self.status = "starting"
            if self.fade_level != 1.0:
                self._send("fade", float(self.fade_level), 0.05)
            if self.deep:
                self._send("deep", True)

        def poll(self):
            if self._srv is not None:
                self._accept()
            super().poll()

        def _send(self, *msg):
            if msg[0] == "mute":
                msg = ("mute", bool(self.muted or self.paused))
            super()._send(*msg)

        def set_deep(self, deep):
            if deep != self.deep:
                self.deep = deep
                self._send("deep", deep)

        def set_paused(self, paused):
            if paused != self.paused:
                self.paused = paused
                self._send("mute", paused)

        def stop(self):
            super().stop()
            if self._srv is not None:
                self._srv.close()
                self._srv = None

    return ServiceAudio


# =============================================================================
# The app process
# =============================================================================
def cell_width(w, h, density, detail="normal"):
    """Cell width in pixels for a w x h screen: about CELL_DP wide, fitted to narrow and very large screens."""
    cw = max(min(CELL_DP * density, min(w, h) / MIN_COLS), (w * h / (2.0 * MAX_CELLS)) ** 0.5)
    return max(6, min(40, int(cw * DETAIL.get(detail, 1.0))))


class Phone:
    """The App's terminal: a touch screen drawn by the GPU, and the Java side's command queue."""

    touch = True

    def __init__(self, bridge, app, prefs, save_prefs):
        self.bridge, self.app = bridge, app
        self.prefs, self._save_prefs = prefs, save_prefs
        self.hidden = False
        self.screen = None                    # (width, height, density) in pixels
        self.cols, self.rows = 68, 72
        self.atlas = None
        self._lut = None
        self._sent_glyphs = 0
        self._last = None                     # the cells on screen; None: show the next picture at once
        self.delay = PICTURE_DELAY
        self._waiting = collections.deque(maxlen=PICTURE_DELAY + 1)
        self._state = None
        self._state_t = 0.0
        self._save_at = None
        self._idle_t0 = None

    # -- the terminal interface ---------------------------------------------
    def size(self):
        return self.cols, self.rows

    def invalidate(self):
        self._last = None

    def read_keys(self, timeout):
        keys = []
        t_end = time.perf_counter() + timeout
        self._tick()
        cmd = self.bridge.poll(max(0, int(timeout * 1000)))
        while cmd is not None:
            try:
                k = self.command(str(cmd))
            except Exception:                 # a bad command must not end the night
                traceback.print_exc()
                k = None
            if k:
                keys.append(k)
            cmd = self.bridge.poll(0)
        # pictures go out here, when a frame is due, so their pace stays even however long each took to draw
        if len(self._waiting) >= self.delay and self._last is not None and time.perf_counter() >= t_end - 0.002:
            self._show(*self._waiting.popleft())
        return keys

    def _show(self, data, cols, rows):
        if data != self._last:
            self._last = data
            self.bridge.frame(data, cols, rows)

    def present(self, cv, gain=1.0):
        if self.atlas is None:
            return
        codes = np.ascontiguousarray(cv.ch).view(np.uint32).reshape(cv.h, cv.w)
        lut = self._lut
        ids = lut[np.minimum(codes, len(lut) - 1)]
        if (ids == UNKNOWN).any():
            for c in np.unique(codes[ids == UNKNOWN]).tolist():
                blank = c < 32 or 0x7F <= c <= 0x9F or c >= len(lut) - 1
                lut[min(c, len(lut) - 1)] = 0 if blank else self.atlas.get_id(chr(c))
            ids = lut[np.minimum(codes, len(lut) - 1)]
        if self.atlas._count != self._sent_glyphs:
            self._sent_glyphs = n = self.atlas._count
            self.bridge.atlas(self.atlas.masks[:n].tobytes(), n, self.atlas.cw, self.atlas.ch)
        cells = np.empty((2, cv.h, cv.w, 4), np.uint8)
        for i, col in enumerate((cv.fg, cv.bg)):
            cells[i, ..., :3] = np.clip(np.nan_to_num(col * (gain * 255.0)) + 0.5, 0, 255)
        cells[0, ..., 3] = ids & 0xFF
        cells[1, ..., 3] = ids >> 8
        data = cells.tobytes()
        if self._last is None or not self.delay:
            self._waiting.clear()
            self._show(data, cv.w, cv.h)
        else:
            self._waiting.append((data, cv.w, cv.h))

    # -- screen ---------------------------------------------------------------
    def _resize(self):
        from stasiskit import gui
        gui.MAX_CELL_W = 40                   # phones have far more pixels per inch than desktop screens
        w, h, density = self.screen
        cw = cell_width(w, h, density, self.prefs.get("detail"))
        if self.atlas is None or self.atlas.cw != cw:
            self.atlas = gui.GlyphAtlas(cw)
            self._lut = np.full(0x30000 + 1, UNKNOWN, np.uint16)
            self._sent_glyphs = 0
        self.cols, self.rows = max(20, w // self.atlas.cw), max(10, h // self.atlas.ch)
        self._last = None

    def wait_for_screen(self, timeout=5.0):
        """The first commands, up to the one that says how large the screen is."""
        end = time.monotonic() + timeout
        while self.screen is None and time.monotonic() < end:
            cmd = self.bridge.poll(100)
            if cmd is not None:
                self.command(str(cmd))

    # -- commands from the Java side --------------------------------------------
    def command(self, cmd):
        """Carry out one command; returns a key for App.on_key, or None."""
        op, _, arg = cmd.partition(":")
        app, au = self.app, self.app.audio
        now = time.time()
        if op == "key":
            return arg
        if op == "size":
            w, h, density = arg.split(":")
            if int(w) > 0 and int(h) > 0:
                self.screen = (int(w), int(h), float(density))
                self._resize()
        elif op == "visible":
            self.hidden = arg != "1"
            au.set_deep(self.hidden)
            self._last = None
            self._save_at = now
        elif op == "scene":
            app.goto(int(arg))
        elif op == "variant":
            sc = app.scene
            sc.set_variant(int(arg))
            app.variants[sc.key] = sc.variant
        elif op == "master":
            au.set_master(float(arg))
        elif op == "mute":
            if au.muted != (arg == "1"):
                au.toggle_mute()
        elif op == "pause":
            au.set_paused(arg == "1")
        elif op == "level":
            key, v = arg.split(":")
            au.set_level(key, float(v))
        elif op == "preset":
            key, name = arg.split(":", 1)
            au.set_preset(key, name)
        elif op == "timer":
            m = float(arg)
            if m >= 1:
                app.timer_sel = int(m)
            app.start_timer(m)
        elif op == "end":
            self.prefs["on_timer_end"] = app.cfg["on_timer_end"] = arg if arg in ("dark", "dim") else "dark"
            self._save_prefs(self.prefs)
        elif op == "companion":
            from stasiskit.companion import Companion
            if arg in app.companions and arg != app.companion.id:
                app.companion = Companion(app.companions[arg], app.cfg.get("human_name") or None)
                app.say("greeting")
        elif op == "pin":
            app.always_show_companion = arg == "1"
        elif op == "mode":
            app.mode = arg if arg in ("ascii", "blocks") else "ascii"
        elif op == "bright":
            app.brightness = max(0.1, min(1.0, float(arg)))
        elif op == "auto":
            app.autocycle = arg == "1"
            app.cycle_at = now + app._cycle_secs()
        elif op == "detail":
            self.prefs["detail"] = arg if arg in DETAIL else "normal"
            self._save_prefs(self.prefs)
            if self.screen:
                self._resize()
        elif op == "quit":
            app.running = False
        elif op == "selftest":
            import stasiskit_selftest         # part of debug builds only
            stasiskit_selftest.run(arg)
        self._state_t = 0.0                   # show the result at once
        return None

    # -- housekeeping, once a frame ------------------------------------------------
    def _tick(self):
        app, now = self.app, time.time()
        if self.hidden:
            app.cycle_at = max(app.cycle_at, now + 30.0)      # the view (and its sound) stays while nobody looks
        asleep = app.timer_phase == "asleep"
        # Android would let silent synthesis run the battery down: once the night is over, or the sound was
        # paused and forgotten, end the session (the next tap on the icon starts a fresh one)
        if asleep and self.hidden and now - app.asleep_t0 > 4.0:
            app.running = False
        idle = (asleep and app.cfg["on_timer_end"] != "dim") or (self.hidden and app.audio.paused)
        self._idle_t0 = (self._idle_t0 or now) if idle else None
        if self._idle_t0 and now - self._idle_t0 > IDLE_END_SECS:
            app.running = False
        if now - self._state_t >= 0.1 or now < self._state_t:
            self._state_t = now
            st = json.dumps(self.state())
            if st != self._state:
                if self._state is not None:
                    self._save_at = self._save_at or now + 2.0
                self._state = st
                self.bridge.state(st)
        if self._save_at and now >= self._save_at:
            self._save_at = None
            app._save()

    def state(self):
        """Everything the touch controls show."""
        from stasiskit.audio.sources import LAYER_KEYS, LAYER_LABELS, LAYER_PRESETS
        app, au = self.app, self.app.audio
        idx = app._target()
        sc = app.scene
        asleep = app.timer_phase == "asleep"
        return dict(
            scene=idx, scenes=[c.title for c in app.scene_classes], title=app.scene_classes[idx].title,
            variant=sc.variant, variants=list(sc.variants), variantName=sc.variant_name,
            mode=app.mode, brightness=app.brightness, auto=app.autocycle, detail=self.prefs.get("detail", "normal"),
            companion=app.companion.id, pinned=app.always_show_companion,
            companions=[dict(id=k, name=str(d.get("name", k))) for k, d in sorted(app.companions.items())],
            accent="#%02x%02x%02x" % tuple(int(max(0.0, min(1.0, float(v))) * 255) for v in app.companion.accent),
            master=au.master, muted=au.muted, paused=au.paused, audio=au.status,
            layers=[dict(key=k, label=LAYER_LABELS[k], level=au.levels.get(k, 0.0), preset=au.presets.get(k) or "",
                         presets=list(LAYER_PRESETS.get(k) or ())) for k in LAYER_KEYS],
            timerEnd=int(app.timer_end * 1000) if app.timer_end and not asleep else 0,
            asleep=asleep, end=app.cfg["on_timer_end"], panel=app.panel or "",
            keepOn=not asleep or app.cfg["on_timer_end"] == "dim")


def _touch_lines(lines):
    """Companion lines without those that explain keyboard keys."""
    if isinstance(lines, dict):
        return {k: _touch_lines(v) for k, v in lines.items()}
    if isinstance(lines, list):
        return [s for s in lines if not (isinstance(s, str) and KEY_HINT.search(s))] or lines
    return lines


def _load_companions():
    from stasiskit.companion import load_all
    return {k: {**d, "lines": _touch_lines(d.get("lines", {}))} for k, d in load_all().items()}


def _prefs_file(files):
    path = os.path.join(files, "android.json")

    def save(prefs):
        try:
            with open(path + ".tmp", "w", encoding="utf-8") as f:
                json.dump(prefs, f)
            os.replace(path + ".tmp", path)
        except OSError:
            pass
    try:
        with open(path, encoding="utf-8") as f:
            prefs = json.load(f)
    except (OSError, ValueError):
        prefs = {}
    return (prefs if isinstance(prefs, dict) else {}), save


def make_app(bridge, files, cache):
    """The App and its Phone, wired together but not started."""
    _setup_env(files, cache)
    import stasiskit.app as appmod
    from stasiskit.config import load_config, load_state
    prefs, save = _prefs_file(files)
    appmod.AudioClient = _service_audio_class()
    appmod.load_all = _load_companions
    cfg = load_config()
    cfg["on_timer_end"] = prefs.get("on_timer_end") if prefs.get("on_timer_end") in ("dark", "dim") else "dark"
    app = appmod.App(cfg, load_state(), types.SimpleNamespace())
    app.audio.bridge = bridge
    app.hud_pin = False                       # the touch controls take the place of the text HUD
    return app, Phone(bridge, app, prefs, save)


def run(bridge, files, cache):
    """Run a whole session; returns None, or the traceback if it ended with an error."""
    try:
        app, phone = make_app(bridge, files, cache)
        phone.wait_for_screen()
        if app.running:
            app.run(term=phone)
        return None
    except Exception:
        tb = traceback.format_exc()
        sys.stderr.write(tb)
        return tb
