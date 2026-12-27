# SPDX-License-Identifier: AGPL-3.0-or-later
"""StasisKit audio event robustness check (renders offline, never plays anything).

  python3 -I tests/audio_events_check.py

Views send sound events from the frame loop (bird calls, card sounds, whale song, water rush, taps, waves,
rosary beads...).  A bad argument must never end the sound for the rest of the night, and a view that sends
far too many events must not hurt anyone's ears.  So:
  1. garbage, straight into the event() of every source that takes the views' events: odd types, NaN, inf,
     huge ints, wrong names, unknown keywords.  Nothing may raise; render() must stay finite and bounded.
  2. the same garbage through the Mixer for every layer and every scene ambience: nothing may escape apply().
  3. bursts: 200 valid events per block for 5 s, then 12 s of rendering: bounded, finite, nothing raised.
"""
import itertools
import os
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TMP = tempfile.mkdtemp(prefix="stasiskit-audio-events-")
os.environ["XDG_CONFIG_HOME"] = _TMP        # never touch the real config/state
os.environ["XDG_CACHE_HOME"] = _TMP
sys.path.insert(0, REPO)

import numpy as np  # noqa: E402

from stasiskit.audio import engine, sources  # noqa: E402
from stasiskit.audio.cardtable import CardTable  # noqa: E402
from stasiskit.audio.dsp import BLOCK, SR  # noqa: E402
from stasiskit.audio.garden import NightGarden  # noqa: E402

DT = BLOCK / SR
VALUES = [None, 0, 1, -1, 0.5, -0.0, 1e308, -1e308, float("nan"), float("inf"), -float("inf"), 10 ** 400,
          -10 ** 400, True, "0.5", "left", "", b"x", [0.3], (0.1, 0.2), {"a": 1}, 1j, np.float32(0.4), np.int64(3),
          np.array([0.1, 0.2]), np.array(0.3), object(), "nan", "1e999"]
NAMES = ["bird", "gust", "water", "card", "whale", "rush", "bead", "wave", "tap", "drop", None, 42, b"bird", "", "BIRD",
         ["bird"]]
KINDS = ["songbird", "owl", "flock", "wings", "tear", "crinkle", "slide", "flip", "place", "riffle", "shimmer",
         None, 7, "dragon", " Owl ", b"owl", ["owl"], "", "x" * 10000]
KEYS = ("kind", "pan", "vel", "level", "dur", "amp", "zzz")
VALID = {  # what the views really send
    "garden": [("bird", dict(kind=k, pan=p, vel=1.0)) for k in ("songbird", "owl", "flock", "wings")
               for p in (-1, 0, 1)] + [("gust", dict(pan=0.3, vel=1.0)), ("water", dict(pan=-0.5))],
    "cardtable": [("card", dict(kind=k, pan=p, vel=1.0))
                  for k in ("tear", "crinkle", "slide", "flip", "place", "riffle", "shimmer") for p in (-1, 0, 1)],
    "deepsea": [("whale", dict(level=1.0, pan=p)) for p in (-1, 0, 1)],
    "pool": [("rush", dict(level=1.0, pan=p)) for p in (-1, 0, 1)],
    "rain": [("drop", dict(pan=p, vel=1.0)) for p in (-1, 0, 1)],
}
fails = []


def check_block(label, b, limit=2.0):
    if not np.isfinite(b).all() or np.abs(b).max() > limit:
        fails.append(f"{label}: render gave max {np.abs(b).max()} (finite: {bool(np.isfinite(b).all())})")
        return False
    return True


def direct():
    """Garbage and bursts straight into the sources that take the views' events."""
    made = {"garden": NightGarden, "cardtable": CardTable, "deepsea": sources.DeepSea, "pool": sources.Pool,
            "rain": sources.Rain}
    for label, cls in made.items():
        src, rng = cls(np.random.default_rng(1)), np.random.default_rng(5)
        for i in range(3000):
            name = NAMES[int(rng.integers(len(NAMES)))]
            kw = {}
            for key in KEYS:
                if rng.random() < 0.5:
                    pick = KINDS if key == "kind" and rng.random() < 0.7 else VALUES
                    kw[key] = pick[int(rng.integers(len(pick)))]
            try:
                src.event(name, **kw)
            except Exception as e:                       # noqa: BLE001 - any exception is a failure here
                fails.append(f"{label}: event({name!r}, {sorted(kw)}) raised {type(e).__name__}: {e}"[:300])
                break
            if i % 50 == 0 and not check_block(label + " after garbage", src.render()):
                break
        peak, b = 0.0, np.zeros((2, BLOCK))
        for blk in range(int(5.0 / DT)):
            for j in range(200):
                name, kw = VALID[label][(blk + j) % len(VALID[label])]
                try:
                    src.event(name, **kw)
                except Exception as e:                   # noqa: BLE001
                    fails.append(f"{label}: valid event in a burst raised {type(e).__name__}: {e}"[:300])
                    return
            b = src.render()
            peak = max(peak, float(np.abs(b).max()))
        for _ in range(int(12.0 / DT)):
            b = src.render()
            peak = max(peak, float(np.abs(b).max()))
        check_block(label + " after a burst", b)
        if peak > 2.0:
            fails.append(f"{label}: a burst of events peaked at {peak:.2f}")
        print(f"ok   {label:10s} 3000 garbage events, then bursts: peak {peak:.3f}")


def mixer():
    """The same garbage through the Mixer, for every layer and for every scene ambience."""
    mx = engine.Mixer(seed=2, levels={k: 0.5 for k in engine.LAYER_KEYS})
    layers = list(engine.LAYER_KEYS) + ["nope", None, 3]
    for amb in list(sources.AMBIENCE_MAP) + ["nope"]:
        mx.apply(("ambience", amb))
        n = 0
        for name, v, key in itertools.product(NAMES, VALUES, ("kind", "pan", "vel", "level")):
            layer = layers[n % len(layers)]
            n += 1
            try:
                mx.apply(("event", name, {"layer": layer, key: v}))
            except Exception as e:                       # noqa: BLE001
                fails.append(f"mixer ({amb}): event {name!r} {key}={v!r} on {layer!r} raised {type(e).__name__}"[:300])
                return
            if n % 97 == 0 and not check_block(f"mixer ({amb})", mx.render(), 1.0):
                return
        for _ in range(10):
            check_block(f"mixer ({amb})", mx.render(), 1.0)
        print(f"ok   mixer with ambience {amb!r}: {n} garbage events on every layer")


def broken():
    """NaN that a source's clamps let through, and a source whose synthesis breaks, must not end the sound."""
    nan = float("nan")
    for amb in sources.AMBIENCE_MAP:
        mx = engine.Mixer(seed=3, levels={k: 0.5 for k in engine.LAYER_KEYS})
        mx.apply(("ambience", amb))
        for name in ("wave", "bird", "card", "whale", "rush", "bead", "tap", "gust", "water", "drop"):
            mx.apply(("event", name, {"layer": "ambience", "amp": nan, "rise": nan, "fall": nan, "pan": nan,
                                      "vel": nan, "level": float("inf"), "dur": nan}))
        try:
            for _ in range(20):
                check_block(f"NaN events ({amb})", mx.render(), 1.0)
        except Exception as e:                           # noqa: BLE001
            fails.append(f"NaN events with ambience {amb!r}: render raised {type(e).__name__}: {e}"[:300])
    mx = engine.Mixer(seed=4, levels={k: 0.5 for k in engine.LAYER_KEYS})
    mx.apply(("ambience", "garden"))
    for key, how in (("rain", "raise"), ("ambience", "nan")):
        src = mx.sources[key]

        def bad(how=how):
            if how == "raise":
                raise ValueError("synthesis broke")
            return np.full((2, BLOCK), np.nan)
        src.render = bad
        try:
            b = [mx.render() for _ in range(8)]
        except Exception as e:                           # noqa: BLE001
            fails.append(f"a {key} source that breaks ({how}) ended the mix: {type(e).__name__}: {e}"[:300])
            continue
        check_block(f"broken {key} ({how})", b[-1], 1.0)
        if mx.sources[key] is src:
            fails.append(f"a broken {key} source ({how}) was not restarted")
        elif key == "ambience" and mx.sources[key].current != "garden":
            fails.append("the restarted scene ambience lost its scene")
    print("ok   NaN events and broken sources: the mix carries on")


if __name__ == "__main__":
    t0 = time.time()
    direct()
    mixer()
    broken()
    for f in fails:
        print("FAIL", f)
    print(f"\naudio events check: {'all ok' if not fails else f'{len(fails)} failed'} ({time.time() - t0:.0f}s wall)")
    sys.exit(1 if fails else 0)
