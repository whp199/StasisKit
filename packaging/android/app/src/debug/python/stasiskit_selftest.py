# SPDX-License-Identifier: AGPL-3.0-or-later
"""On-device checks, in debug builds only: every variant of every view, and every sound, with the phone's own
Python and NumPy.  Start it with
    adb shell am start -n io.github.whp199.stasiskit/.MainActivity --es cmd selftest:PART      (PART of PARTS)
and read the result with  adb logcat -s python.stdout"""

import sys
import time
import traceback
import warnings

import numpy as np

PARTS = ("views", "bodies", "sounds", "crash")
SIZE = (72, 76)


def views():
    from stasiskit.canvas import Canvas
    from stasiskit.scenes import SCENES
    bad = 0
    for cls in SCENES:
        ms = []
        for v in range(len(cls.variants)):
            sc = cls(None, seed=v + 1)
            sc.set_variant(v)
            sc.ensure_size(*SIZE)
            cv = Canvas(*SIZE)
            for i in range(40):
                t = time.perf_counter()
                sc.update(1 / 24)
                sc.render(cv, "ascii" if i % 4 else "blocks")
                ms.append((time.perf_counter() - t) * 1000)
                if not (np.isfinite(cv.fg).all() and np.isfinite(cv.bg).all()):
                    print(f"BAD   {cls.key} / {cls.variants[v]}: not finite at frame {i}")
                    bad += 1
                    break
        ms.sort()
        print(f"view  {cls.key:10} {len(cls.variants)} variants  median {ms[len(ms) // 2]:5.1f} ms  "
              f"95% {ms[int(len(ms) * 0.95)]:5.1f} ms")
    return bad


def bodies():
    """The planets of the Forward Viewport: their textures must not contain a NaN."""
    from stasiskit.scenes import viewport_tex as vt
    x = np.concatenate([np.linspace(-1, 1, 100001), [1.0, -1.0]])
    bad = 0
    for dt in (np.float32, np.float64):
        a = np.arccos(np.clip(x.astype(dt), -1, 1))
        n = int((~np.isfinite(a)).sum())
        bad += n
        print(f"arccos {dt.__name__}: {n} bad of {len(a)}")
    # ARM phones raise the same kind of false flag for a picture times the three brightness weights
    luma = np.array([0.2126, 0.7152, 0.0722], np.float32)
    rng, off = np.random.default_rng(1), 0.0
    for h in range(1, 90):
        c = rng.random((h, 163 - h, 3), np.float32) * 4
        for part in (c, c[::2, 1:]):
            got = part @ luma
            want = part[..., 0] * luma[0] + part[..., 1] * luma[1] + part[..., 2] * luma[2]
            if not np.isfinite(got).all():
                bad += 1
            elif got.size:
                off = max(off, float(np.abs(got - want).max()))
    print(f"matmul: largest difference from the plain sum {off:.1e}")
    bad += off > 1e-5
    for name, f in sorted(vars(vt).items()):
        if not name.startswith("bake_"):
            continue
        n = 0
        for seed in range(3):
            out = f(np.random.default_rng(seed))
            stack = [vt.run(out) if hasattr(out, "__next__") else out]      # (most bake a step at a time)
            while stack:
                a = stack.pop()
                if isinstance(a, np.ndarray) and a.dtype.kind == "f":
                    n += 1
                    if not np.isfinite(a).all():
                        bad += 1
                        print(f"BAD   {name} seed {seed}: {int((~np.isfinite(a)).sum())} of {a.size} not finite")
                elif isinstance(a, dict):
                    stack.extend(a.values())
                elif isinstance(a, (tuple, list)):
                    stack.extend(a)
                elif hasattr(a, "__dict__"):
                    stack.extend(vars(a).values())
        print(f"body  {name:14} {n} float arrays checked")
    return bad


def sounds():
    from stasiskit.audio.dsp import BLOCK, SR
    from stasiskit.audio.engine import Mixer
    from stasiskit.audio.sources import LAYER_KEYS, LAYER_PRESETS
    from stasiskit.scenes import SCENES
    bad = 0
    for key in LAYER_KEYS:
        out = []
        kinds = sorted({c.ambience for c in SCENES if c.ambience}) if key == "ambience" else LAYER_PRESETS[key]
        for p in kinds:
            m = Mixer(1, {k: 0.8 * (k == key) for k in LAYER_KEYS}, {key: p} if key != "ambience" else None, 0.8)
            if key == "ambience":
                m.sources["ambience"].set_scene(p)
            src, t, peak = m.sources[key], time.perf_counter(), 0.0
            for i in range(24):
                if key == "taps" and i % 6 == 0:
                    m.apply(("event", "tap", {"pan": 0.0, "vel": 0.8}))
                b = m.render()
                peak = max(peak, float(np.abs(b).max()))
                if not np.isfinite(b).all():
                    peak = float("nan")
                    break
            if not np.isfinite(peak) or m.sources[key] is not src:      # (the mixer replaces a source that breaks)
                bad += 1
                print(f"BAD   sound {key} / {p}")
            out.append((100 * (time.perf_counter() - t) / (24 * BLOCK / SR), peak))
        print(f"sound {key:9} {len(out)} kinds  up to {max(o[0] for o in out):4.1f}% of real time  "
              f"peak {max(o[1] for o in out):.2f}")
    return bad


def crash():
    """Break the drawing, to see what the user would see."""
    import stasiskit.app

    def draw(self, now):
        raise RuntimeError("a crash made on purpose")
    stasiskit.app.App.draw = draw


def run(part):
    seen = {}
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.showwarning = lambda m, c, f, n, *a: seen.__setitem__(f"{f.rsplit('/', 1)[-1]}:{n} {m}", 1)
        try:
            bad = globals()[part]() if part in PARTS else 1
        except Exception:
            traceback.print_exc(file=sys.stdout)
            bad = 1
    for w in seen:
        print("warn ", w)
    print(f"SELFTEST {part}: " + ("FAILED" if bad else "passed") + f" (Python {sys.version.split()[0]}, numpy {np.__version__})")


if __name__ == "__main__":
    run(sys.argv[1])
