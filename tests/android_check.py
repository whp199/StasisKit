#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Checks of the Android app's Python half (packaging/android), on any Linux machine: no phone, no sound.

A fake Java side feeds commands to the real App and rebuilds the picture from what would go to the GPU; the
sound process is replaced by a thread that speaks the same protocol over the same socket."""

import json
import os
import queue
import socket
import sys
import tempfile
import threading
import time
from multiprocessing.connection import Connection

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "packaging", "android", "app", "src", "main", "python")]
os.environ["STASISKIT_OFFLINE"] = "1"

import stasiskit_android as sa  # noqa: E402
from stasiskit.gui import CellRenderer  # noqa: E402

fails = []


def check(name, ok, extra=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  {extra}" if extra and not ok else ""))
    if not ok:
        fails.append(name)


class Bridge:
    """What Session.java offers to Python."""

    def __init__(self):
        self.q, self.states, self.frames, self.audio, self.at = queue.Queue(), [], 0, 0, None
        self.cells = None

    def poll(self, ms):
        try:
            return self.q.get(timeout=ms / 1000) if ms > 0 else self.q.get_nowait()
        except queue.Empty:
            return None

    def atlas(self, masks, n, cw, ch):
        assert isinstance(masks, bytes) and len(masks) == n * cw * ch
        self.at = np.frombuffer(masks, np.uint8).reshape(n, ch, cw)

    def frame(self, data, cols, rows):
        assert isinstance(data, bytes) and len(data) == 2 * cols * rows * 4 and self.at is not None
        self.cells = np.frombuffer(data, np.uint8).reshape(2, rows, cols, 4)
        self.frames += 1

    def state(self, s):
        self.states.append(json.loads(s))

    def startAudio(self):
        self.audio += 1

    def picture(self):
        """The fragment shader, in numpy."""
        f, b = self.cells[0].astype(np.float32), self.cells[1].astype(np.float32)
        m = self.at[self.cells[0, ..., 3].astype(int) + 256 * self.cells[1, ..., 3].astype(int)].astype(np.float32) / 255
        px = b[:, :, None, None, :3] * (1 - m[..., None]) + f[:, :, None, None, :3] * m[..., None]
        r, c, h, w, _ = px.shape
        return px.transpose(0, 2, 1, 3, 4).reshape(r * h, c * w, 3)


def wait(cond, secs=8.0):
    end = time.monotonic() + secs
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def fake_audio(home, got, conns):
    """The `:audio` process: connect, take the settings, report ready, record what arrives."""
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    if not wait(lambda: s.connect_ex(os.path.join(home, sa.SOCKET)) == 0):
        return
    c = Connection(s.detach())
    conns.append(c)
    try:
        got.append(("init", c.recv()))
        c.send(("ready", "aaudio"))
        while True:
            got.append(c.recv())
    except (EOFError, OSError):
        pass


def cell_sizes():
    for name, w, h, d in (("phone", 1080, 2300, 2.625), ("small phone", 720, 1480, 2.0), ("1440p phone", 1440, 3050, 3.5),
                          ("tablet", 1600, 2560, 2.0), ("sideways", 2300, 1080, 2.625)):
        cw = sa.cell_width(w, h, d)
        cols, rows = w // cw, h // (2 * cw)
        check(f"{name}: {cols}x{rows} cells of {cw} px", min(w, h) // cw >= 64 and rows >= 24 and cols * rows <= 8000)
        check(f"{name}: small < normal < large letters",
              sa.cell_width(w, h, d, "small") < cw < sa.cell_width(w, h, d, "large"))


def companions():
    left = [s for d in sa._load_companions().values() for v in _strings(d["lines"]) for s in [v] if sa.KEY_HINT.search(s)]
    check("no companion talks about keyboard keys", not left, str(left[:2]))


def _strings(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from _strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from _strings(v)


def drawing(home):
    """What the GPU shows is what the Windows window shows, for every view in both styles."""
    from stasiskit import gui
    br = Bridge()
    app, phone = sa.make_app(br, home, home)
    phone.command("size:640:900:1.5")
    app.cv.resize(*phone.size())
    phone.delay = 0
    worst = 0.0
    for i in range(len(app.scene_classes)):
        app.scene_idx = i
        sc = app.scene
        sc.ensure_size(app.cv.w, app.cv.h)
        for mode in ("ascii", "blocks"):
            for _ in range(3):
                sc.update(1 / 24)
            sc.render(app.cv, mode)
            app.cv.text(1, 1, "\x07⏾♥✦ñ", (1, 1, 1))
            phone.present(app.cv, 0.8)
            ref = CellRenderer(phone.atlas.cw)
            ref.render(app.cv, 0.8)
            worst = max(worst, float(np.abs(br.picture() - ref.to_rgb().astype(np.float32)).max()))
    check("GPU picture matches the Windows renderer", worst <= 1.01, f"off by {worst:.2f} of 255")
    n = br.frames
    phone.present(app.cv, 0.8)
    check("an unchanged frame is not sent again", br.frames == n)
    phone.delay = sa.PICTURE_DELAY
    seen, app.cv.ch[:] = [], " "
    for i in range(8):
        app.cv.bg[:] = (i + 1) / 10
        phone.present(app.cv)
        phone.read_keys(0)
        seen.append(round(br.cells[1, 0, 0, 0] / 25.5))
    check("the picture waits three frames for the sound", seen[2:] == [1, 2, 3, 4, 5, 6], str(seen))
    phone.command("size:900:640:1.5")
    phone.read_keys(0)
    app.cv.resize(*phone.size())
    app.cv.bg[:] = 1.0
    phone.present(app.cv)
    check("...but not after the screen turned", br.cells.shape[1:3] == (app.cv.h, app.cv.w) and br.cells[1, 0, 0, 0] == 255)
    gui.MAX_CELL_W = 20


def session(home):
    """A whole session, driven the way the Java side drives it."""
    br, got, conns, result = Bridge(), [], [], []
    br.q.put("size:640:900:1.5")
    t = threading.Thread(target=lambda: result.append(sa.run(br, home, home)), daemon=True)
    t.start()
    check("asks for the sound service", wait(lambda: br.audio == 1, 15))
    a = threading.Thread(target=fake_audio, args=(home, got, conns), daemon=True)
    a.start()
    st = lambda: br.states[-1] if br.states else {}         # noqa: E731
    check("sound comes on", wait(lambda: st().get("audio") == "on"), str(st().get("audio")))
    check("frames arrive", wait(lambda: br.frames > 5))
    br.q.put("key:tap")
    check("a tap ends the start-up panel", wait(lambda: st().get("panel") == ""))
    for cmd, test in (("master:0.42", lambda: st()["master"] == 0.42), ("mute:1", lambda: st()["muted"]),
                      ("mute:1", lambda: st()["muted"]), ("mute:0", lambda: not st()["muted"]),
                      ("level:rain:0.7", lambda: st()["layers"][3]["level"] == 0.7),
                      ("preset:rain:on a tent", lambda: st()["layers"][3]["preset"] == "on a tent"),
                      ("scene:3", lambda: st()["scene"] == 3), ("mode:blocks", lambda: st()["mode"] == "blocks"),
                      ("companion:claude", lambda: st()["companion"] == "claude"), ("pin:1", lambda: st()["pinned"]),
                      ("auto:0", lambda: not st()["auto"]), ("bright:0.5", lambda: st()["brightness"] == 0.5),
                      ("detail:large", lambda: st()["detail"] == "large"), ("end:dim", lambda: st()["end"] == "dim"),
                      ("end:dark", lambda: st()["end"] == "dark"), ("timer:30", lambda: st()["timerEnd"] > 0),
                      ("timer:0", lambda: st()["timerEnd"] == 0), ("key:b", lambda: st()["panel"] == "breathe"),
                      ("key:tap", lambda: st()["panel"] == "")):
        br.q.put(cmd)
        check(f"command {cmd}", wait(test))
    for bad in ("level:rain", "scene:x", "size:0:0:0", "nonsense", "preset:drone"):
        br.q.put(bad)
    br.q.put("pause:1")
    check("pausing mutes the sound but not the setting",
          wait(lambda: st()["paused"]) and not st()["muted"] and wait(lambda: ("mute", True) in got[-2:]))
    br.q.put("pause:0")
    check("bad commands are survived", wait(lambda: not st()["paused"]) and t.is_alive())
    check("levels reach the sound process", ("vol", "rain", 0.7) in got and ("preset", "rain", "on a tent") in got)

    conns[0].close()                                     # Android killed the sound process
    n = len(got)
    threading.Thread(target=fake_audio, args=(home, got, conns), daemon=True).start()
    check("a restarted sound process is taken back, with the settings as they are",
          wait(lambda: any(m[0] == "init" and m[1]["levels"]["rain"] == 0.7 and m[1]["ambience"] for m in got[n:])))

    br.q.put("visible:0")
    time.sleep(0.4)
    n = br.frames
    time.sleep(0.6)
    check("nothing is drawn with the screen off", br.frames == n)
    check("the sound process is told to keep more ready", wait(lambda: ("deep", True) in got))
    conns[-1].close()
    k = len(got)
    threading.Thread(target=fake_audio, args=(home, got, conns), daemon=True).start()
    check("...and so is one restarted meanwhile", wait(lambda: ("deep", True) in got[k:]))
    br.q.put("visible:1")
    check("drawing resumes", wait(lambda: br.frames > n + 3))
    check("...and the sound reacts quickly again", wait(lambda: got[-1] == ("deep", False)))
    br.q.put("quit")
    t.join(8)
    check("quit ends the session cleanly", not t.is_alive() and result == [None], str(result))
    saved = json.load(open(os.path.join(home, "config", "stasiskit", "state.json")))
    check("settings are saved", saved["master"] == 0.42 and saved["companion"] == "claude" and saved["scene"] == "surf")


def night(home):
    """The sleep timer with the screen off: fade the sound, then end the session by itself."""
    br, got, conns, result = Bridge(), [], [], []
    for c in ("size:640:900:1.5", "visible:0", "timer:0.05"):
        br.q.put(c)
    t0 = time.monotonic()
    t = threading.Thread(target=lambda: result.append(sa.run(br, home, home)), daemon=True)
    t.start()
    threading.Thread(target=fake_audio, args=(home, got, conns), daemon=True).start()
    t.join(30)
    check("the night ends by itself", not t.is_alive() and result == [None], str(result))
    check("the sound faded out first", any(m[0] == "fade" and m[1] == 0.0 for m in got), str(got[-3:]))
    print(f"     (after {time.monotonic() - t0:.1f} s)")


if __name__ == "__main__":
    parts = {"sizes": lambda d: (cell_sizes(), companions()), "drawing": drawing, "session": session, "night": night}
    for part in sys.argv[1:] or parts:                   # e.g. `android_check.py session`; all of them by default
        with tempfile.TemporaryDirectory() as home:
            parts[part](home)
    print("FAILED: " + ", ".join(fails) if fails else "all Android checks passed")
    sys.exit(bool(fails))
