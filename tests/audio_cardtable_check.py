# SPDX-License-Identifier: AGPL-3.0-or-later
"""Checks of the card table: the hearth, and the one-shots of a booster being opened on it (no playback,
never touches your config).

  python3 -I tests/audio_cardtable_check.py [--seed 7] [--wav DIR]

Everything is rendered offline, block by block, exactly as the mixer would ask for it.  Without events the
card table must be the "fire" ambience sample for sample, so the one-shots can be looked at alone: the
table minus the hearth of the same seed.  A scripted pack opening (tear, crinkle, fifteen times slide -
flip - rest - slide - place, a riffle, two shimmers, and garbage in between) and every kind on its own at
several velocities are judged by numbers: finiteness, level (the room must not change; a one-shot at full
velocity may reach about 6 dB over the hearth's short-term level, A-weighted over 50 ms, and at ordinary
velocities sits at or under it; peaks stay under the fire's own crackle), audibility (the loudest 5 ms of
a third-octave band against the hearth's level in that band), durations, clicks (every one-shot begins
and ends in silence; largest step and fourth difference relative to its peak: a sound that is cut off
shows there), the rules (one tear and one shimmer at a time, six sounds at once, garbage ignored) and the
time one block takes on average, events included.  --wav DIR also writes the pack opening as a WAV file
(nothing is played).
"""
import argparse
import math
import os
import sys
import tempfile
import time
import wave

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TMP = tempfile.mkdtemp(prefix="stasiskit-audio-")
os.environ["XDG_CONFIG_HOME"] = _TMP        # never touch the real config/state
os.environ["XDG_CACHE_HOME"] = _TMP
sys.path.insert(0, REPO)

import numpy as np  # noqa: E402

from stasiskit.audio import cardtable, sources  # noqa: E402
from stasiskit.audio.dsp import BLOCK, SR  # noqa: E402

DT = BLOCK / SR
FAILS = []
clock = time.process_time        # CPU time, not wall time: a busy machine must not make a block look slow
KINDS = ("tear", "crinkle", "slide", "flip", "place", "riffle", "shimmer")
# seconds a one-shot may last (the brief's ranges; a tick or a tail rings a few ms past the last onset)
LASTS = dict(tear=(1.2, 2.53), crinkle=(0.25, 0.93), slide=(0.15, 0.51), flip=(0.2, 0.5), place=(0.08, 0.25),
             riffle=(0.4, 0.93), shimmer=(3.0, 4.3))


def check(ok, what):
    print(f"   {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        FAILS.append(what)


def hearth(seed):
    cls, preset = sources.AMBIENCE_MAP["fire"]
    src = cls(np.random.default_rng(seed))
    if preset:
        src.set_preset(preset)
    return src


def table(seed, eseed=None):
    t = cardtable.CardTable(np.random.default_rng(seed))
    if eseed is not None:
        t.erng = np.random.default_rng(eseed)       # other one-shots over the same hearth
    return t


def render(src, seconds, events=()):
    """`seconds` of a source; events = [(time, name, kwargs)], each sent before the block it falls in.
    The time of a block includes the events sent before it."""
    nb = int(round(seconds / DT))
    out = np.empty((2, nb * BLOCK))
    times = np.empty(nb)
    ev = sorted(events, key=lambda e: e[0])
    j = 0
    for i in range(nb):
        t0 = clock()
        while j < len(ev) and ev[j][0] <= i * DT:
            src.event(ev[j][1], **ev[j][2])
            j += 1
        blk = src.render()
        times[i] = clock() - t0
        assert blk.shape == (2, BLOCK), blk.shape
        out[:, i * BLOCK:(i + 1) * BLOCK] = blk
    return out, times


def db(p):
    return 10.0 * math.log10(max(float(p), 1e-30))


def a_weighted(x):
    """x through the A-weighting curve (zero-phase, in the frequency domain)."""
    n = x.shape[1]
    f2 = np.maximum(np.fft.rfftfreq(n, 1.0 / SR), 1e-3) ** 2
    w = (12194.0 ** 2 * f2 * f2) / ((f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2))
                                    * (f2 + 12194.0 ** 2)) * 10 ** 0.1
    return np.fft.irfft(np.fft.rfft(x, axis=1) * w, n=n, axis=1)


def levels(x, ms):
    """Short-term rms levels in dB (both channels pooled, windows of `ms`, half overlapping)."""
    win = int(SR * ms / 1000)
    c = np.concatenate([[0.0], np.cumsum((x * x).mean(axis=0))])
    i = np.arange(0, x.shape[1] - win + 1, win // 2)
    return 10.0 * np.log10(np.maximum((c[i + win] - c[i]) / win, 1e-30))


def bands(x):
    """Third-octave band powers from 1 to 10 kHz in 5 ms frames (256-point Hann, both channels)."""
    n, hop = 256, 64
    idx = np.arange(n)[None, :] + hop * np.arange((x.shape[1] - n) // hop + 1)[:, None]
    S = sum(np.abs(np.fft.rfft(x[c][idx] * np.hanning(n), axis=1)) ** 2 for c in range(2))
    f = np.fft.rfftfreq(n, 1.0 / SR)
    fc = 1000.0 * 2.0 ** (np.arange(0, 11) / 3.0)
    return np.stack([S[:, (f >= c * 2 ** (-1 / 6)) & (f < c * 2 ** (1 / 6))].sum(axis=1) for c in fc], axis=1)


def smooth(ev):
    """Largest step and largest fourth difference of a one-shot, relative to its peak."""
    pk = float(np.abs(ev).max()) + 1e-30
    return float(np.abs(np.diff(ev, axis=1)).max()) / pk, float(np.abs(np.diff(ev, 4, axis=1)).max()) / pk


def span(ev):
    """First and last sounding sample of an events-only signal (None if it is silent)."""
    on = np.flatnonzero(np.abs(ev).max(axis=0) > 0.0)
    return (int(on[0]), int(on[-1])) if len(on) else None


def write_wav(path, x):
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes((np.clip(x.T, -1, 1) * 32767).astype("<i2").tobytes())
    print(f"   wrote {path}")


GARBAGE = [("card", {}), ("card", dict(kind=None)), ("card", dict(kind="dragon", pan=0.2, vel=0.9)),
           ("card", dict(kind=7, pan="left", vel="loud")), ("card", dict(kind="slide", pan=float("nan"), vel=0.0)),
           ("card", dict(kind=["flip"], pan=None, vel=None)), ("card", dict(kind="tear", pan=1e30, vel=-3.0)),
           ("card", dict(kind=b"flip", pan=np.array([0.1, 0.2]), vel=np.float32(0.4))),
           (None, {}), (42, dict(kind="flip")), ("", {}), ("bird", dict(kind="owl", pan=0.0, vel=1.0)),
           ("bead", dict(kind="small")), ("card", dict(kind="shuffle", vel=1.0, dur=3)), ("wave", dict(amp=1.0))]


def pack_script(seed):
    """A pack opening as the view would send it: (time, name, kwargs), and its length in seconds."""
    r = np.random.default_rng(seed)
    ev = [(2.0, "card", dict(kind="tear", pan=-0.1, vel=0.7)), (5.2, "card", dict(kind="crinkle", pan=-0.3, vel=0.6))]
    t = 8.0
    for i in range(15):                              # slide - flip - a rest - slide - place
        ev += [(t, "card", dict(kind="slide", pan=-0.25, vel=r.uniform(0.45, 0.7))),
               (t + 0.8, "card", dict(kind="flip", pan=0.0, vel=r.uniform(0.45, 0.7))),
               (t + 8.8, "card", dict(kind="slide", pan=0.05, vel=r.uniform(0.4, 0.65))),
               (t + 9.4, "card", dict(kind="place", pan=0.3 + 0.02 * i, vel=r.uniform(0.4, 0.65)))]
        if i in (9, 14):
            ev.append((t + 1.5, "card", dict(kind="shimmer", pan=0.0, vel=0.8)))
        t += 10.0
    ev.append((t + 1.5, "card", dict(kind="riffle", pan=0.2, vel=0.6)))
    ev += [(3.0 + 9.7 * i, name, kw) for i, (name, kw) in enumerate(GARBAGE)]
    return ev, t + 5.0


def check_hearth(a):
    print("\n################ THE ROOM ################")
    seed = a.seed
    x, _ = render(table(seed), 20.0)
    ref, _ = render(hearth(seed), 20.0)
    check(np.array_equal(x, ref), 'without events the card table is the "fire" ambience, sample for sample')
    t = table(seed)
    try:
        for name, kw in GARBAGE:
            t.event(name, **kw)
        x, _ = render(t, 5.0)
        check(np.array_equal(x, ref[:, :x.shape[1]]), "garbage events are ignored: still the hearth, sample for sample")
    except Exception as e:                       # event() must never raise
        check(False, f"a garbage event raised {type(e).__name__}: {e}")


def check_pack(a):
    print("\n################ A PACK OPENING ################")
    seed = a.seed
    events, secs = pack_script(seed)
    t = table(seed)
    try:
        x, times = render(t, secs, events)
    except Exception as e:
        check(False, f"the pack opening raised {type(e).__name__}: {e}")
        return
    bed, _ = render(hearth(seed), secs)
    ev = x - bed
    xa, ba = a_weighted(x), a_weighted(bed)
    b50 = float(np.median(levels(ba, 50)))
    rise = db((x * x).mean()) - db((bed * bed).mean())
    rise_a = db((xa * xa).mean()) - db((ba * ba).mean())
    l50 = levels(xa, 50)
    e50 = float(levels(a_weighted(ev), 50).max()) - b50
    sounding = float((np.abs(ev).max(axis=0) > 0).mean())
    n_real = len(events) - len(GARBAGE)
    print(f"== pack opening, {secs:.0f} s, {n_real} events and {len(GARBAGE)} garbage ones")
    print(f"   hearth alone: rms {db((bed * bed).mean()):.1f} dBFS, A-weighted {db((ba * ba).mean()):.1f} dB, peak "
          f"{np.abs(bed).max():.3f};  A-weighted 50 ms level: median {b50:.1f}, max {levels(ba, 50).max():.1f} dB")
    print(f"   card table:   rms {db((x * x).mean()):.1f} dBFS, A-weighted {db((xa * xa).mean()):.1f} dB, peak "
          f"{np.abs(x).max():.3f};  A-weighted 50 ms level: median {np.median(l50):.1f}, max {l50.max():.1f} dB")
    print(f"   the cards alone: peak {np.abs(ev).max():.3f}, loudest 50 ms {e50:+.1f} dB(A) re the hearth's median; "
          f"something sounds {100 * sounding:.0f} % of the time")
    ms = times * 1e3
    print(f"   block time (CPU), events included: mean {ms.mean():.2f} ms, p99 {np.quantile(ms, 0.99):.2f} ms, max "
          f"{ms.max():.2f} ms  (a block lasts {DT * 1e3:.1f} ms)")
    check(bool(np.isfinite(x).all()), "every sample is finite")
    check(np.abs(x).max() < np.abs(bed).max() + 0.1,
          f"peak {np.abs(x).max():.3f}: the cards do not raise the hearth's own ({np.abs(bed).max():.3f})")
    check(abs(rise) < 0.2 and rise_a < 0.5, f"the room does not change: {rise:+.3f} dB rms, {rise_a:+.2f} dB(A) over "
                                             f"the whole opening")
    check(e50 < 3.0, f"at ordinary velocities (0.4-0.7) the cards sit at or under the bed: loudest 50 ms "
                     f"{e50:+.1f} dB(A)")
    check(np.abs(ev).max() < 0.3, f"and stay small: peak {np.abs(ev).max():.3f} (limit 0.3)")
    step, kink = smooth(ev)
    check(step < 1.0 and kink < 1.2, f"no click: largest step {step:.2f} x peak (limit 1.0), fourth difference "
                                     f"{kink:.2f} x peak (limit 1.2)")
    check(0.02 < sounding < 0.4, "the table is still most of the time")
    check(ms.mean() < 5.0, f"a block takes {ms.mean():.2f} ms on average, events included (limit 5)")
    check(not t.trains and not t.glints and len(t.busy) <= t.MAX and not ev[:, -SR:].any(),
          "it ends in silence, with nothing left over")
    if a.wav:
        write_wav(os.path.join(a.wav, "cardtable_pack_opening.wav"), x)


def check_kinds(a):
    print("\n################ EVERY ONE-SHOT ################")
    seed = a.seed
    secs = 7.0
    at = math.ceil(1.0 / DT) * DT                # an event "at 1 s" is sent before the block that begins here
    bed, _ = render(hearth(seed), secs)
    ref, _ = render(hearth(seed + 1), 60.0)      # a long stretch of hearth: what "the bed's level" is
    b50 = float(np.median(levels(a_weighted(ref), 50)))
    bb = np.median(bands(ref), axis=0)
    print(f"   hearth: A-weighted 50 ms level, median {b50:.1f} dB")
    for kind in KINDS:
        rows = {}
        for vel in (1.0, 0.5):
            for k in range(4):
                x, _ = render(table(seed, 1000 + 17 * k), secs,
                              [(1.0, "card", dict(kind=kind, pan=(-0.8, 0.0, 0.5, 1.0)[k], vel=vel))])
                ev = x - bed
                sp = span(ev)
                if sp is None:
                    rows.setdefault(vel, []).append(None)
                    continue
                seg = ev[:, sp[0]:sp[1] + 1]
                rows.setdefault(vel, []).append((levels(a_weighted(ev), 50).max() - b50, np.abs(ev).max(),
                                                 10.0 * np.log10((bands(ev) / bb).max()), (sp[1] - sp[0]) / SR,
                                                 sp[0] / SR, *smooth(seg), float(np.abs(seg[:, [0, -1]]).max())))
        if any(r is None for v in rows.values() for r in v):
            check(False, f"{kind}: it makes a sound")
            continue
        full, half = np.array(rows[1.0]), np.array(rows[0.5])
        print(f"== {kind}")
        for vel, v in ((1.0, full), (0.5, half)):
            print(f"   vel {vel}: loudest 50 ms {v[:, 0].mean():+5.1f} dB(A) re bed (max {v[:, 0].max():+5.1f}), peak "
                  f"{v[:, 1].max():.3f}, loudest 5 ms band {v[:, 2].mean():+5.1f} dB re the hearth's")
        both = np.concatenate([full, half])
        d0, d1, s0, s1 = both[:, 3].min(), both[:, 3].max(), both[:, 4].min(), both[:, 4].max()
        print(f"   lasts {d0:.2f}-{d1:.2f} s; largest step {full[:, 5].max():.2f} x peak, fourth difference "
              f"{full[:, 6].max():.2f} x peak, first and last sample {full[:, 7].max():.1e}")
        lo, hi = LASTS[kind]
        top, low, heard, peak = full[:, 0].max(), half[:, 0].max(), half[:, 2].min(), full[:, 1].max()
        if kind == "shimmer":
            check(top < -8.0, f"{kind}: stays well under the bed even at full velocity ({top:+.1f} dB(A), limit -8)")
            check(full[:, 2].min() > 3.0, f"{kind}: but can be heard: its partials stand {full[:, 2].min():+.1f} dB "
                                          f"over the hearth in their band (at least +3)")
        else:
            check(top <= 6.5, f"{kind}: at full velocity at most 6.5 dB(A) over the bed's short-term level "
                              f"({top:+.1f})")
            check(low <= 0.0, f"{kind}: at vel 0.5 it sits under the bed ({low:+.1f} dB(A))")
            check(heard > 8.0, f"{kind}: and is still heard: {heard:+.1f} dB over the hearth in its band (at least +8)")
            check(peak < 0.45, f"{kind}: peak {peak:.3f} stays under the fire's own crackle (0.45)")
        check(lo <= d0 and d1 <= hi and at - 1e-6 <= s0 and s1 < at + 0.01,
              f"{kind}: starts when asked and lasts {d0:.2f}-{d1:.2f} s (allowed {lo}-{hi})")
        check(full[:, 5].max() < 1.0 and full[:, 6].max() < 1.2 and full[:, 7].max() < 0.05 * full[:, 1].min(),
              f"{kind}: begins and ends in silence, nothing is cut off")
    # no two alike
    for kind in KINDS:
        t = table(seed)
        x, _ = render(t, 12.0, [(u, "card", dict(kind=kind, pan=0.2, vel=0.8)) for u in (1.0, 6.0)])
        ev = x - render(hearth(seed), 12.0)[0]
        p, q = ev[:, SR:6 * SR], ev[:, 6 * SR:11 * SR]
        c = abs(float((p * q).sum())) / math.sqrt(float((p * p).sum() * (q * q).sum()) + 1e-30)
        if c > 0.5:
            check(False, f"{kind}: two of them are alike (correlation {c:.2f})")
            break
    else:
        check(True, "no two one-shots of a kind are alike")
    # the riffle's ticks, and a duration asked for by the view
    n = []
    for k in range(40):
        t = table(seed, 3000 + k)
        t.event("card", kind="riffle", vel=0.6)
        gaps = np.diff(t.trains[0]["t"])
        n.append((len(t.trains[0]["t"]), gaps[-1] / gaps[0]))
    n = np.array(n)
    k0, k1, g0, g1 = n[:, 0].min(), n[:, 0].max(), n[:, 1].min(), n[:, 1].max()
    check(6 <= k0 and k1 <= 14 and 0.4 < g0 and g1 < 2.5,
          f"riffle: {k0:.0f}-{k1:.0f} ticks, the last gap {g0:.2f}-{g1:.2f} times the first")
    for kind, ask, want in (("tear", 2.0, 2.0), ("slide", 9.0, 0.5), ("crinkle", 0.0, 0.3), ("slide", "long", None)):
        x, _ = render(table(seed, 5), 5.0, [(1.0, "card", dict(kind=kind, vel=0.8, dur=ask))])
        sp = span(x - bed[:, :x.shape[1]])
        got = (sp[1] - sp[0]) / SR
        lo, hi = LASTS[kind]
        ok = lo - 0.1 <= got <= hi if want is None else abs(got - want) < 0.25
        check(ok, f"{kind} with dur={ask!r} lasts {got:.2f} s")


def check_rules(a):
    print("\n################ THE RULES ################")
    seed = a.seed
    bed, _ = render(hearth(seed), 8.0)
    one, _ = render(table(seed), 8.0, [(1.0, "card", dict(kind="tear", pan=0.0, vel=0.8))])
    two, _ = render(table(seed), 8.0, [(1.0, "card", dict(kind="tear", pan=0.0, vel=0.8)),
                                       (1.6, "card", dict(kind="tear", pan=0.5, vel=1.0))])
    check(np.array_equal(one, two), "a second tear while one is sounding is ignored")
    late, _ = render(table(seed), 8.0, [(1.0, "card", dict(kind="tear", pan=0.0, vel=0.8)),
                                        (4.5, "card", dict(kind="tear", pan=0.5, vel=1.0))])
    check(not np.array_equal(one, late), "... and another one may follow when it is over")
    one, _ = render(table(seed), 8.0, [(1.0, "card", dict(kind="shimmer", pan=0.0, vel=0.8))])
    two, _ = render(table(seed), 8.0, [(1.0, "card", dict(kind="shimmer", pan=0.0, vel=0.8)),
                                       (2.5, "card", dict(kind="shimmer", pan=0.5, vel=1.0))])
    check(np.array_equal(one, two) and not np.array_equal(one, bed), "nor do two shimmers sound at once")
    t = table(seed)
    t.SHIMMER = False
    x, _ = render(t, 8.0, [(1.0, "card", dict(kind="shimmer", pan=0.0, vel=1.0))])
    check(np.array_equal(x, bed), "with SHIMMER = False a shimmer is accepted and plays nothing")
    # six at once, and they must not add up to something loud
    t = table(seed)
    most = 0
    ev = []
    for i in range(12):
        for j in range(3):
            t.event("card", kind=("slide", "flip", "crinkle", "place")[(i + j) % 4], pan=math.sin(i + j), vel=1.0)
        most = max(most, len(t.busy))
        ev.append(t.render())
    for _ in range(60):
        ev.append(t.render())
    ev = np.concatenate(ev, axis=1) - bed[:, :72 * BLOCK]
    b50 = float(np.median(levels(a_weighted(bed), 50)))
    e50 = float(levels(a_weighted(ev), 50).max()) - b50
    check(most == t.MAX, f"at most {t.MAX} one-shots sound at once (36 asked for, {most} at the same time)")
    check(e50 < 10.0, f"and together, all at full velocity, they stay within 10 dB of the bed ({e50:+.1f} dB(A))")
    # a storm of events
    t = table(seed)
    for _ in range(2000):
        t.event("card", kind="slide", pan=0.1, vel=1.0)
    kinds = KINDS + ("nope",)
    peak, times = 0.0, []
    try:
        for i in range(500):
            t0 = clock()
            for j in range(50):
                t.event("card", kind=kinds[(i + j) % 8], pan=math.sin(i + j), vel=1.0, dur=j * 0.1)
            blk = t.render()
            times.append(clock() - t0)
            peak = max(peak, float(np.abs(blk).max())) if np.isfinite(blk).all() else float("inf")
        ok = peak < 1.2 and len(t.trains) <= t.MAX and len(t.busy) <= t.MAX and len(t.glints) <= t.MAX
        check(ok, f"an event storm stays bounded (peak {peak:.3f} with the hearth, {len(t.trains)} trains, "
                  f"{len(t.glints)} shimmers, {len(t.busy)} sounding)")
        ms = np.array(times) * 1e3
        check(ms.mean() < 5.0, f"... and cheap: a block with 50 events takes {ms.mean():.2f} ms on average, "
                               f"{ms.max():.2f} ms at most")
        ref = hearth(seed)
        for _ in range(500 + 140):                   # (the storm, then six seconds for it to die away)
            ref.render()
            if _ >= 500:
                t.render()
        check(not t.trains and not t.glints and np.array_equal(render(t, 2.0)[0], render(ref, 2.0)[0]),
              "... and when it is over the table is the hearth again, sample for sample")
    except Exception as e:
        check(False, f"the event storm raised {type(e).__name__}: {e}")
    # every building block starts and ends at zero
    r = np.random.default_rng(seed)
    grains = ([cardtable._snap(r, r.uniform(2800, 5200), r.uniform(0.0004, 0.0009)) for _ in range(20)]
              + [cardtable._thump(r.uniform(140, 400), r.uniform(0.012, 0.024), r.uniform(0.0025, 0.006))
                 for _ in range(20)])
    ends = max(max(abs(g[0]), abs(g[-1])) / np.abs(g).max() for g in grains)
    check(ends < 2e-3, f"every tick and thump starts and ends at zero (largest edge {ends:.1e} of its peak)")


def detector_self_test(a):
    """The click limits must be tight enough to notice a sound that is cut off."""
    print("\n################ SELF-TEST ################")
    seed = a.seed
    bed, _ = render(hearth(seed), 4.0)
    for kind in ("slide", "flip", "tear"):
        x, _ = render(table(seed), 4.0, [(1.0, "card", dict(kind=kind, vel=1.0))])
        ev = x - bed
        pk = int(np.argmax(np.abs(ev).max(axis=0)))
        ev[:, pk + 1:] = 0.0                         # cut off at its peak
        step, kink = smooth(ev)
        check(step >= 1.0 or kink >= 1.2, f"a {kind} cut off at its peak is caught (step {step:.2f}, fourth "
                                          f"difference {kink:.2f} x peak)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--wav", metavar="DIR", help="also write the pack opening as a WAV file into DIR")
    a = ap.parse_args()
    if a.wav:
        os.makedirs(a.wav, exist_ok=True)
    t0 = time.time()
    check_hearth(a)
    check_pack(a)
    check_kinds(a)
    check_rules(a)
    detector_self_test(a)
    verdict = "all ok" if not FAILS else f"{len(FAILS)} FAILED"
    print(f"\naudio card table check: {verdict} ({time.time() - t0:.0f}s wall)")
    for f in FAILS:
        print("  FAIL", f)
    sys.exit(1 if FAILS else 0)
