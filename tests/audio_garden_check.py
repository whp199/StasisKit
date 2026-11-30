# SPDX-License-Identifier: AGPL-3.0-or-later
"""Checks of the garden sound: the NIGHT GARDEN ambience and the Stream presets (no playback, never touches
your config).

  python3 -I tests/audio_garden_check.py [--seconds 60] [--seed 7] [--wav DIR]

Everything is rendered offline, block by block, exactly as the mixer would ask for it, and judged by
numbers: finiteness, level (|x| well under 1 before the mixer, rms where the other ambiences sit), clicks
(the largest sample-to-sample step, and the largest fourth difference, relative to the rms level: the
sounds have next to nothing above 10 kHz, so a discontinuity stands out there), where the energy lies
(running water between 200 Hz and 3 kHz, nothing hissy above 6 kHz), stereo width, the time one block
takes, and whether anything repeats at the block rate (a line at 23.4 Hz in the modulation spectrum of the
envelope; and the wash must not change its timbre from block to block, as the old Stream did 23 times a
second).  The garden is also sent events, garbage included: birds must sit at most about 10 dB over the
bed's short-term level, even four at once, the bed must be the same with or without them, the garden must
only add calls of its own after 90 s without events, and a storm of events must stay bounded.  --wav DIR
also writes what was rendered as WAV files (to listen to later; nothing is played).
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

from stasiskit.audio import garden, sources  # noqa: E402
from stasiskit.audio.dsp import BLOCK, SR  # noqa: E402

DT = BLOCK / SR
FAILS = []
clock = time.process_time        # CPU time, not wall time: a busy machine must not make a block look slow


def check(ok, what):
    print(f"   {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        FAILS.append(what)


def render(src, seconds, events=(), hook=None):
    """`seconds` of a source; events = [(time, name, kwargs)], each sent before the block it falls in;
    hook(i) is called after block i."""
    nb = int(round(seconds / DT))
    out = np.empty((2, nb * BLOCK))
    times = np.empty(nb)
    ev = sorted(events, key=lambda e: e[0])
    j = 0
    for i in range(nb):
        while j < len(ev) and ev[j][0] <= i * DT:
            src.event(ev[j][1], **ev[j][2])
            j += 1
        t0 = clock()
        blk = src.render()
        times[i] = clock() - t0
        assert blk.shape == (2, BLOCK), blk.shape
        out[:, i * BLOCK:(i + 1) * BLOCK] = blk
        if hook is not None:
            hook(i)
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


def spectrum(x):
    """Long-term power spectrum (Welch, 16384-point Hann): f, P."""
    n = 16384
    win = np.hanning(n)
    acc = np.zeros(n // 2 + 1)
    for c in range(2):
        for i in range(0, x.shape[1] - n + 1, n // 2):
            X = np.fft.rfft(x[c, i:i + n] * win)
            acc += X.real ** 2 + X.imag ** 2
    return np.fft.rfftfreq(n, 1.0 / SR), acc


def block_line(x, lo=0.0, hi=SR / 2):
    """A line at the block rate (or twice it) in the modulation spectrum of the envelope of the band lo..hi.
    The render is a whole number of blocks, so the block rate falls exactly on one Fourier bin of its
    envelope: that bin's power against the mean of its neighbours, in dB (the larger of the two lines;
    without a line the ratio is exponentially distributed: over 10 dB once in e^10 tries)."""
    if lo > 0.0 or hi < SR / 2:
        f = np.fft.rfftfreq(x.shape[1], 1.0 / SR)
        x = np.fft.irfft(np.fft.rfft(x, axis=1) * ((f >= lo) & (f < hi)), n=x.shape[1], axis=1)
    hop = 64                                                             # 32 envelope values per block
    env = (x ** 2).reshape(2, -1, hop).mean(axis=(0, 2))
    X = np.fft.rfft(env - env.mean())
    P = X.real ** 2 + X.imag ** 2
    worst = -99.0
    for k in (len(env) * hop // BLOCK, 2 * len(env) * hop // BLOCK):     # 23.4 and 46.9 Hz
        worst = max(worst, db(P[k] / np.concatenate([P[k - 80:k - 2], P[k + 3:k + 81]]).mean()))
    return worst


def stats(name, x, times=None):
    """Print the statistics of a render and return them."""
    s = {}
    ms = float((x * x).mean())
    s["rms"] = math.sqrt(ms)
    s["rms_db"] = db(ms)
    s["a_db"] = db((a_weighted(x) ** 2).mean())
    s["peak"] = float(np.abs(x).max())
    s["crest"] = 20 * math.log10(s["peak"] / s["rms"])
    f, P = spectrum(x)
    tot = P.sum()
    s["centroid"] = float((f * P).sum() / tot)
    s["mid"] = float(P[(f >= 200) & (f < 3000)].sum() / tot)
    s["low"] = float(P[f < 200].sum() / tot)
    s["high_db"] = db(P[f >= 6000].sum() / tot)
    s["air_db"] = db(P[f >= 10000].sum() / tot)
    s["corr"] = float(np.corrcoef(x[0], x[1])[0, 1])
    # clicks: the largest step, and the largest fourth difference (it weighs 10 kHz a hundred times more than
    # 3 kHz, and a discontinuity of height h gives 3 h: band-limited sound stays small, a click cannot)
    s["step"] = float(np.abs(np.diff(x, axis=1)).max() / s["rms"])
    s["kink"] = float(np.abs(np.diff(x, 4, axis=1)).max() / s["rms"])
    s["finite"] = bool(np.isfinite(x).all())
    if x.shape[1] >= 30 * SR:                    # (a shorter render cannot resolve it)
        s["line"] = max(block_line(x), block_line(x, 800.0, 3000.0))
    l50, l400 = levels(x, 50), levels(x, 400)
    q50, q400 = np.quantile(l50, [0.05, 0.5, 0.95]), np.quantile(l400, [0.05, 0.5, 0.95])
    s["l50"], s["l400"] = q50, q400
    print(f"== {name}")
    print(f"   rms {s['rms']:.4f} ({s['rms_db']:.1f} dBFS, A-weighted {s['a_db']:.1f} dB)   peak {s['peak']:.3f}   "
          f"crest {s['crest']:.1f} dB   stereo correlation {s['corr']:+.2f}")
    print(f"   centroid {s['centroid']:.0f} Hz   energy below 200 Hz {100 * s['low']:.0f} %, 200 Hz-3 kHz "
          f"{100 * s['mid']:.0f} %, above 6 kHz {s['high_db']:.1f} dB, above 10 kHz {s['air_db']:.1f} dB")
    print(f"   level over 50 ms: p5 {q50[0]:.1f}  p50 {q50[1]:.1f}  p95 {q50[2]:.1f}  max {l50.max():.1f} dBFS;   "
          f"over 400 ms: p5 {q400[0]:.1f}  p50 {q400[1]:.1f}  p95 {q400[2]:.1f} dBFS")
    print(f"   largest step {s['step']:.2f} x rms, largest fourth difference {s['kink']:.2f} x rms")
    if times is not None:
        s["ms"] = float(times.mean() * 1e3)
        print(f"   block time (CPU): mean {s['ms']:.2f} ms, p99 {np.quantile(times, 0.99) * 1e3:.2f} ms, "
              f"max {times.max() * 1e3:.2f} ms  (a block lasts {DT * 1e3:.1f} ms)")
    return s


def common_checks(s, peak_max, rms_lo, rms_hi, step_max=4.0, kink_max=1.0):
    check(s["finite"], "every sample is finite")
    check(s["peak"] < peak_max, f"peak {s['peak']:.3f} is well under 1 (limit {peak_max})")
    check(rms_lo < s["rms_db"] < rms_hi, f"rms {s['rms_db']:.1f} dBFS lies in {rms_lo}..{rms_hi}")
    check(s["step"] < step_max and s["kink"] < kink_max,
          f"no click: largest step {s['step']:.2f} x rms (limit {step_max}), fourth difference "
          f"{s['kink']:.2f} x rms (limit {kink_max})")
    check(s["air_db"] < -40.0, f"nothing above 10 kHz ({s['air_db']:.1f} dB of the energy): band-limited, no hiss")
    if "line" in s:
        check(s["line"] < 11.0, f"nothing repeats at the block rate (line in the envelope's modulation spectrum: "
                                f"{s['line']:+.1f} dB over its neighbourhood, limit 11)")
    if "ms" in s:
        check(s["ms"] < 5.0, f"a block takes {s['ms']:.2f} ms on average (limit 5)")


def write_wav(path, x):
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes((np.clip(x.T, -1, 1) * 32767).astype("<i2").tobytes())
    print(f"   wrote {path}")


def new_garden(seed, auto=True):
    g = garden.NightGarden(np.random.default_rng(seed))
    g.auto = auto
    return g


GARBAGE = [("bird", {}), ("bird", dict(kind=None)), ("bird", dict(kind="dragon", pan=0.2, vel=0.9)),
           ("bird", dict(kind=7, pan="left", vel="loud")), ("bird", dict(kind="owl", pan=float("nan"), vel=0.0)),
           ("bird", dict(kind=["owl"], pan=None, vel=None)), ("bird", dict(kind="wings", pan=1e30, vel=-3.0)),
           ("bird", dict(kind=" Songbird ", pan=-9, vel=float("inf"), feathers=True, layer="ambience")),
           ("bird", dict(kind=b"owl", pan=np.array([0.1, 0.2]), vel=np.float32(0.4))),
           (None, {}), (42, dict(kind="owl")), ("", {}), ("thunder", dict(pan=0.0, vel=1.0)),
           ("gust", dict(pan="x", vel=None)), ("gust", dict(vel=0.5, pan=-0.4)), ("water", dict(pan=0.3)),
           ("water", dict(pan=object())), ("bird", dict(kind="flock", pan=0.5, vel=0.7, vel2=3))]


def check_garden(a):
    secs, seed = a.seconds, a.seed
    print("\n################ NIGHT GARDEN ################")
    events = [(t, "bird", dict(kind=k, pan=p, vel=v)) for t, k, p, v in (
        (4.0, "songbird", -0.5, 0.8), (11.0, "owl", 0.6, 0.7), (19.0, "flock", 0.2, 0.8), (25.0, "wings", -0.3, 0.9),
        (25.1, "wings", -0.3, 0.9), (31.0, "songbird", 0.7, 1.0), (40.0, "owl", -0.8, 1.0),
        (47.0, "songbird", 0.0, 0.4))]
    events += [(33.0, "gust", dict(pan=0.0, vel=1.0)), (52.0, "water", dict(pan=0.5))]
    events += [(8.0 + 2.9 * i, name, kw) for i, (name, kw) in enumerate(GARBAGE)]
    g = new_garden(seed)
    try:
        x, times = render(g, secs, events)
    except Exception as e:                       # event() must never raise
        check(False, f"render with events raised {type(e).__name__}: {e}")
        return
    s = stats(f"NightGarden, {secs:g} s with {len(events)} events ({len(GARBAGE)} of them garbage)", x, times)
    common_checks(s, 0.7, -32.0, -22.0)
    check(s["mid"] + s["low"] > 0.9, f"{100 * (s['mid'] + s['low']):.0f} % of the energy lies below 3 kHz")
    check(abs(s["corr"]) < 0.5, f"wide in stereo (correlation {s['corr']:+.2f})")
    check(len(g.plan) < 100 and len(g.busy) <= 4 and len(g.gusts) <= 8, "state stays bounded")
    if a.wav:
        write_wav(os.path.join(a.wav, "night_garden.wav"), x)

    # the bed alone (no birds at all), and each bird against it
    bed, _ = render(new_garden(seed, auto=False), 14.0)
    stats("NightGarden bed alone (14 s, no birds)", bed)
    b50, b50a = np.median(levels(bed, 50)), np.median(levels(a_weighted(bed), 50))
    print(f"   bed short-term level (50 ms, median): {b50:.1f} dBFS, A-weighted {b50a:.1f} dB")
    worst = {}
    for kind in ("songbird", "owl", "flock", "wings"):
        over = []
        for k in range(4):
            g = new_garden(seed, auto=False)
            g.erng = np.random.default_rng(1000 + 17 * k)       # another call, the same bed
            x, _ = render(g, 14.0, [(1.0, "bird", dict(kind=kind, pan=(-0.8, 0.0, 0.5, 1.0)[k], vel=1.0))])
            ev = x - bed
            if k == 0:
                check(not ev[:, :int(0.95 * SR)].any() and ev[:, SR:].any(),
                      f"{kind}: sounds after its event and leaves the bed as it was")
            over.append((levels(ev, 50).max() - b50, levels(a_weighted(ev), 50).max() - b50a, np.abs(ev).max()))
        over = np.array(over)
        worst[kind] = over.max(axis=0)
        print(f"   {kind:8s} at vel 1: loudest 50 ms {over[:, 0].max():+5.1f} dB re bed, A-weighted "
              f"{over[:, 1].max():+5.1f} dB re bed, peak amplitude {over[:, 2].max():.3f}")
    check(all(max(w[0], w[1]) <= 10.0 for w in worst.values()),
          "every bird at full velocity stays within 10 dB of the bed's short-term level")
    check(all(w[1] >= -6.0 for w in worst.values()), "and none is lost under it")
    g = new_garden(seed, auto=False)
    g.erng = np.random.default_rng(2000)
    x, _ = render(g, 14.0, [(1.0, "bird", dict(kind="songbird", pan=p, vel=1.0)) for p in (-1.0, -0.5, 0.5, 1.0)])
    four = levels(a_weighted(x - bed), 50).max() - b50a
    check(four <= 10.0, f"four songbirds at once, all at full velocity: {four:+.1f} dB(A) re bed (limit 10)")
    # the optional events: a breeze passes, the rill moves; garbage moves nothing.  While the view shows its
    # gusts the garden adds none of its own, so the reference is the bed with the garden's own gusts held off
    def calm(seed_):
        g_ = new_garden(seed_, auto=False)
        g_.gust_view = 0.0                       # (as if the view had just shown a gust)
        return g_
    still, _ = render(calm(seed), 30.0)
    x, _ = render(new_garden(seed, auto=False), 30.0, [(0.5, "gust", dict(pan=-0.5, vel=1.0))])
    d = x - still
    up = levels(d[:, SR:7 * SR], 400).max() - np.median(levels(still, 400))
    gone = np.flatnonzero(np.abs(d).max(axis=0) > 0)
    check(-20.0 < up < 0.0 and len(gone) and gone[-1] < 26 * SR,
          f"a gust from the view passes ({up:+.1f} dB re bed at its height, over after {gone[-1] / SR:.1f} s) and "
          f"leaves the bed as it was")
    g = new_garden(seed, auto=False)
    own = []
    render(g, 120.0, [(1.0, "gust", dict(pan=0.0, vel=0.8))], hook=lambda i: own.extend(
        q for q in g.gusts if not q["view"] and all(q is not o for o in own)))
    h = new_garden(seed, auto=False)
    alone = []
    render(h, 95.0, hook=lambda i: alone.extend(q for q in h.gusts if all(q is not o for o in alone)))
    check(not any(q["tp"] < 91.0 for q in own) and len(alone) > 2,
          f"while the view shows gusts the garden adds none of its own ({len(alone)} in 95 s without the view)")
    g = new_garden(seed, auto=False)
    most = [0]
    x, _ = render(g, 24.0, [(1.0 + 4.6 * i, "gust", dict(pan=p, vel=0.6)) for i, p in enumerate((-1.0, 0.0, 1.0))],
                  hook=lambda i: most.__setitem__(0, max(most[0], sum(q["view"] for q in g.gusts))))
    d = x - still[:, :x.shape[1]]

    def lr_at(a_, b_):
        seg = d[:, int(a_ * SR):int(b_ * SR)]
        return db((seg[0] ** 2).mean() / ((seg[1] ** 2).mean() + 1e-30))
    check(most[0] == 1 and lr_at(2.0, 5.0) > 3.0 and lr_at(11.0, 15.0) < -3.0,
          f"one gust reported three times as it crosses is one gust that follows it (left/right "
          f"{lr_at(2.0, 5.0):+.1f} dB -> {lr_at(11.0, 15.0):+.1f} dB)")
    g = new_garden(seed, auto=False)
    side = math.copysign(1.0, g.side)            # the rill starts on this side: send it to the other
    x, _ = render(g, 14.0, [(0.5, "water", dict(pan=-side)), (3.0, "water", dict(pan="nowhere"))])

    def lr(y):                                   # left / right balance of the last 4 s, in dB
        return db((y[0, -4 * SR:] ** 2).mean() / (y[1, -4 * SR:] ** 2).mean())
    check((lr(x) - lr(bed)) * side > 1.0, f"the rill glides to where the view puts it (left/right balance "
                                          f"{lr(bed):+.1f} dB -> {lr(x):+.1f} dB)")

    # scripted or on its own
    quiet, _ = render(new_garden(seed, auto=True), 85.0)
    ref, _ = render(new_garden(seed, auto=False), 85.0)
    check(np.array_equal(quiet, ref), "no calls of its own during the first 85 s without events")
    g = new_garden(seed, auto=True)
    render(g, 300.0)
    check(len(g.last) > 0, f"left alone for 5 minutes it places calls of its own ({', '.join(sorted(g.last))})")
    ev = [(10.0 + 40.0 * i, "bird", dict(kind=("songbird", "wings", "owl")[i % 3], pan=0.3, vel=0.6))
          for i in range(5)]
    x1, _ = render(new_garden(seed, auto=True), 200.0, ev)
    x2, _ = render(new_garden(seed, auto=False), 200.0, ev)
    check(np.array_equal(x1, x2), "while events keep arriving it plays only what is asked")

    # a storm of events
    g = new_garden(seed)
    for _ in range(2000):
        g.event("bird", kind="songbird", pan=0.1, vel=1.0)
    kinds = ("songbird", "owl", "flock", "wings", "nope")
    peak = 0.0
    for i in range(400):
        for j in range(50):
            g.event("bird", kind=kinds[(i + j) % 5], pan=math.sin(i + j), vel=1.0)
            g.event("gust", vel=1.0, pan=math.cos(j))
        blk = g.render()
        peak = max(peak, float(np.abs(blk).max()))
        if not np.isfinite(blk).all():
            peak = float("inf")
            break
    check(peak < 0.9 and len(g.plan) < 200 and len(g.busy) <= 4 and len(g.gusts) <= 8,
          f"an event storm stays bounded (peak {peak:.3f}, {len(g.plan)} syllables planned, {len(g.gusts)} gusts)")

    # every one-shot starts and ends at zero
    r = np.random.default_rng(seed)
    w = garden.Water(r, "brook")
    c = garden._Crickets(r)
    grains = ([garden._whistle(r, r.uniform(0.04, 0.45), r.uniform(1800, 4500), r.uniform(1800, 4500),
                               ("steady", "glide", "slur", "arch")[i % 4], (0.0, 0.04)[i % 2], 20.0) for i in range(40)]
              + [garden._hoot(r, r.uniform(0.13, 0.7), r.uniform(300, 440)) for _ in range(10)]
              + [garden._flutter(r, r.uniform(0.45, 0.95), -0.5, 0.5) for _ in range(6)]
              + [w._grain(int(k)) for k in r.integers(0, w.BANK, 80)] + [c._build(i) for i in range(4)]
              + [garden.NightGarden._tick(r) for _ in range(40)])
    ends = max(max(np.abs(np.atleast_2d(g)[:, 0]).max(), np.abs(np.atleast_2d(g)[:, -1]).max()) / np.abs(g).max()
               for g in grains)
    check(ends < 1e-3, f"every grain, call and leaf touch starts and ends at zero (largest edge {ends:.1e} of its "
                       f"peak)")


def check_stream(a):
    secs, seed = a.seconds, a.seed
    print("\n################ STREAM ################")
    for preset, lo, hi in (("brook", -30.0, -21.0), ("trickle", -33.0, -23.0), ("river", -27.0, -18.0)):
        src = sources.Stream(np.random.default_rng(seed))
        src.set_preset(preset, instant=True)
        n = [0]
        inner = src.water.render

        def counted():
            blk = inner()
            n[0] += src.water.last
            return blk
        src.water.render = counted
        x, times = render(src, secs)
        s = stats(f"Stream '{preset}', {secs:g} s   ({n[0] / secs:.0f} bubbles a second)", x, times)
        common_checks(s, 0.7, lo, hi)
        check(s["mid"] > 0.8, f"{100 * s['mid']:.0f} % of the energy lies between 200 Hz and 3 kHz")
        check(s["high_db"] < -25.0 and s["centroid"] < 1800.0,
              f"never hissy: centroid {s['centroid']:.0f} Hz, {s['high_db']:.1f} dB of the energy above 6 kHz")
        check(abs(s["corr"]) < 0.6, f"wide in stereo (correlation {s['corr']:+.2f})")
        spread = s["l50"][2] - s["l50"][0]
        check(spread < 12.0, f"even: 50 ms levels spread {spread:.1f} dB (p5..p95)")
        check(n[0] / secs > 300, "it is made of bubbles")
        # the wash alone must be steady: the old Stream re-rolled its spectrum every block, and its centroid
        # jumped by 300-500 Hz from one 43 ms frame to the next (a fluttering, frying timbre)
        w = garden.Water(np.random.default_rng(seed), preset)
        w.p = w.p.copy()
        w.p[[garden._RATE, garden._GLUG]] = 0.0
        w.target = w.p
        y = render(w, 20.0)[0].mean(axis=0)
        fr = y[:len(y) // BLOCK * BLOCK].reshape(-1, BLOCK) * np.hanning(BLOCK)
        S = np.abs(np.fft.rfft(fr, axis=1)) ** 2
        cen = (S * np.fft.rfftfreq(BLOCK, 1.0 / SR)).sum(axis=1) / S.sum(axis=1)
        jump = float(np.abs(np.diff(cen)).mean())
        check(jump < 150.0, f"steady wash: its centroid moves {jump:.0f} Hz from one 43 ms frame to the next")
        if a.wav:
            write_wav(os.path.join(a.wav, f"stream_{preset}.wav"), x)
    # presets glide into each other
    src = sources.Stream(np.random.default_rng(seed))
    parts = []
    for preset in ("river", "trickle", "brook", "river"):
        src.set_preset(preset)
        parts.append(render(src, 6.0)[0])
    src.set_preset("no such preset")
    parts.append(render(src, 2.0)[0])
    s = stats("Stream gliding brook > river > trickle > brook > river", np.concatenate(parts, axis=1))
    common_checks(s, 0.7, -33.0, -18.0)


def detector_self_test():
    """The click limits must be tight enough to notice a real discontinuity."""
    print("\n################ SELF-TEST ################")
    for name, src in (("the garden", new_garden(3, auto=False)),
                      ("the brook", sources.Stream(np.random.default_rng(3)))):
        x, _ = render(src, 5.0)
        rms = math.sqrt(float((x * x).mean()))
        x[0, 100000:] += 0.03                    # a step of 0.03 (-30 dBFS): a faint click
        kink = float(np.abs(np.diff(x, 4, axis=1)).max()) / rms
        check(kink > 1.0, f"a step of 0.03 injected into {name} is caught (fourth difference {kink:.2f} x rms > 1)")
    x, _ = render(sources.Stream(np.random.default_rng(3)), 60.0)
    x *= np.tile(1.0 + 0.12 * np.arange(BLOCK) / BLOCK, x.shape[1] // BLOCK)
    line = block_line(x)        # (bubbling water flickers by itself: a jump under about 8 % would hide in it)
    check(line > 11.0, f"a gain that jumps by 1 dB at every block boundary is caught (line {line:+.1f} dB > 11)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--wav", metavar="DIR", help="also write the renders as WAV files into DIR")
    a = ap.parse_args()
    if a.wav:
        os.makedirs(a.wav, exist_ok=True)
    t0 = time.time()
    check_garden(a)
    check_stream(a)
    detector_self_test()
    verdict = "all ok" if not FAILS else f"{len(FAILS)} FAILED"
    print(f"\naudio garden check: {verdict} ({time.time() - t0:.0f}s wall)")
    for f in FAILS:
        print("  FAIL", f)
    sys.exit(1 if FAILS else 0)
