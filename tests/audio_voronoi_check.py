# SPDX-License-Identifier: AGPL-3.0-or-later
"""Checks of the chapel-garden Voronoi ambience ("chapel_garden").

  python3 -I tests/audio_voronoi_check.py [--seconds 45] [--seed 7] [--wav DIR]

Renders offline block by block (never plays anything, never touches user config) and checks:
  1. AMBIENCE_MAP registration, Ambience scene switching, and Mixer integration.
  2. Output shape (2, 2048), dtype float64, finiteness, bounds (|x| < 1), RMS level, stereo
     width, band-limiting (no hiss above 10 kHz), and CPU speed per block.
  3. Block-boundary & spectral cleanliness: no clicks (step and fourth-difference limits),
     no 23.4 Hz / 46.9 Hz block-rate modulation lines, exact-zero grain endpoints, and smooth
     chapel chord transitions.
  4. All three reactive events ("bloom", "gust", "morph"), including pitch and pan response
     and differential cleanliness against the ambient bed.
  5. Malformed / NaN / inf / out-of-range / unknown-key resilience and 200-events/block bursts
     with zero exceptions, zero clipping, and strictly bounded voice/state tables.
"""
import argparse
import math
import os
import sys
import tempfile
import time
import wave

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TMP = tempfile.mkdtemp(prefix="stasiskit-audio-voronoi-")
os.environ["XDG_CONFIG_HOME"] = _TMP
os.environ["XDG_CACHE_HOME"] = _TMP
sys.path.insert(0, REPO)

import numpy as np  # noqa: E402

from stasiskit.audio import chapel_garden, engine, sources  # noqa: E402
from stasiskit.audio.chapel_garden import ChapelGarden  # noqa: E402
from stasiskit.audio.dsp import BLOCK, SR  # noqa: E402

DT = BLOCK / SR
FAILS = []
clock = time.process_time


def check(ok, what):
    print(f"   {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        FAILS.append(what)


def db(p):
    return 10.0 * math.log10(max(float(p), 1e-30))


def render(src, seconds, events=()):
    """Render `seconds` of a source, dispatching sorted `(time, name, kwargs)` events."""
    nb = int(round(seconds / DT))
    out = np.empty((2, nb * BLOCK), dtype=np.float64)
    times = np.empty(nb, dtype=np.float64)
    ev = sorted(events, key=lambda e: e[0])
    j = 0
    for i in range(nb):
        while j < len(ev) and ev[j][0] <= i * DT:
            src.event(ev[j][1], **ev[j][2])
            j += 1
        t0 = clock()
        blk = src.render()
        times[i] = clock() - t0
        if blk.shape != (2, BLOCK) or blk.dtype != np.float64:
            raise AssertionError(f"bad block shape/dtype: {blk.shape}, {blk.dtype}")
        out[:, i * BLOCK:(i + 1) * BLOCK] = blk
    return out, times


def spectrum(x):
    """Long-term Welch power spectrum (16384-point Hann)."""
    n = 16384
    win = np.hanning(n)
    acc = np.zeros(n // 2 + 1, dtype=np.float64)
    for c in range(2):
        for i in range(0, x.shape[1] - n + 1, n // 2):
            X = np.fft.rfft(x[c, i:i + n] * win)
            acc += X.real ** 2 + X.imag ** 2
    return np.fft.rfftfreq(n, 1.0 / SR), acc


def band_rms_db(x, lo, hi):
    """RMS level in dB of x restricted to frequency band [lo, hi)."""
    f = np.fft.rfftfreq(x.shape[1], 1.0 / SR)
    y = np.fft.irfft(np.fft.rfft(x, axis=1) * ((f >= lo) & (f < hi)), n=x.shape[1], axis=1)
    return db((y * y).mean())


def block_line(x, lo=0.0, hi=SR / 2):
    """Strength (dB over local neighbourhood) of 23.4 Hz / 46.9 Hz lines in envelope spectrum."""
    if lo > 0.0 or hi < SR / 2:
        f = np.fft.rfftfreq(x.shape[1], 1.0 / SR)
        x = np.fft.irfft(np.fft.rfft(x, axis=1) * ((f >= lo) & (f < hi)), n=x.shape[1], axis=1)
    hop = 64
    env = (x ** 2).reshape(2, -1, hop).mean(axis=(0, 2))
    X = np.fft.rfft(env - env.mean())
    P = X.real ** 2 + X.imag ** 2
    worst = -99.0
    for k in (len(env) * hop // BLOCK, 2 * len(env) * hop // BLOCK):
        nbr = np.concatenate([P[max(1, k - 80):k - 2], P[k + 3:min(len(P), k + 81)]])
        worst = max(worst, db(P[k] / (nbr.mean() + 1e-30)))
    return worst


def write_wav(path, x):
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes((np.clip(x.T, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())
    print(f"   wrote {path}")


def test_registration_and_mixer():
    print("\n== 1. AMBIENCE_MAP registration & Mixer wiring")
    entry = sources.AMBIENCE_MAP.get("chapel_garden")
    check(entry == (ChapelGarden, None), f"AMBIENCE_MAP['chapel_garden'] == (ChapelGarden, None) (got {entry!r})")

    amb = sources.Ambience(np.random.default_rng(11))
    amb.set_scene("chapel_garden")
    check(amb.current == "chapel_garden" and isinstance(amb.gens.get("chapel_garden"), ChapelGarden),
          "Ambience.set_scene('chapel_garden') instantiates ChapelGarden")
    amb.event("bloom", strength=0.8, pitch=0.5, pan=-0.2)
    amb.event("gust", strength=0.7)
    amb.event("morph", strength=0.6)
    blk = amb.render()
    check(blk.shape == (2, BLOCK) and blk.dtype == np.float64 and np.isfinite(blk).all()
          and float(np.abs(blk).max()) < 1.0,
          f"Ambience renders valid float64 (2, {BLOCK}) block (peak {float(np.abs(blk).max()):.4f})")

    mx = engine.Mixer(seed=13, levels={"ambience": 0.8, "drone": 0.0, "noise": 0.0})
    mx.apply(("ambience", "chapel_garden"))
    mx.apply(("event", "bloom", {"layer": "ambience", "strength": 0.9, "pitch": 0.7, "pan": 0.3}))
    mx.apply(("event", "gust", {"layer": "ambience", "strength": 0.8}))
    mx.apply(("event", "morph", {"layer": "ambience", "strength": 0.7}))
    mx.apply(("event", "bloom", {"layer": "ambience", "strength": float("nan"), "pan": float("inf")}))
    peak_mx = 0.0
    finite_mx = True
    for _ in range(30):
        b = mx.render()
        finite_mx &= bool(np.isfinite(b).all())
        peak_mx = max(peak_mx, float(np.abs(b).max()))
    check(finite_mx and peak_mx < 1.0 and peak_mx > 1e-4,
          f"Mixer with ambience='chapel_garden' renders cleanly (finite={finite_mx}, peak={peak_mx:.4f})")


def test_long_render_and_cleanliness(seconds, seed, wav_dir):
    print(f"\n== 2. Long render ({seconds:g} s), spectral profile & block-boundary cleanliness")
    src = ChapelGarden(np.random.default_rng(seed))
    events = [
        (3.5, "bloom", dict(strength=0.8, pitch=0.2, pan=-0.6)),
        (7.0, "gust", dict(strength=0.75, pan=-0.4)),
        (11.0, "morph", dict(strength=0.8)),
        (15.5, "bloom", dict(strength=0.9, pitch=0.65, pan=0.4)),
        (19.0, "bloom", dict(strength=0.7, pitch=0.9, pan=0.7)),
        (24.0, "gust", dict(strength=0.85, pan=0.5)),
        (28.5, "morph", dict(strength=0.9, pan=-0.3)),
        (33.0, "bloom", dict(strength=0.85)),
        (38.0, "gust", dict(strength=0.6)),
        (41.0, "bloom", dict(strength=0.75, pitch=0.4, pan=0.0)),
    ]
    x, times = render(src, seconds, events)
    ms = float((x * x).mean())
    rms = math.sqrt(ms)
    rms_db = db(ms)
    pk = float(np.abs(x).max())
    corr = float(np.corrcoef(x[0], x[1])[0, 1])
    step = float(np.abs(np.diff(x, axis=1)).max()) / (rms + 1e-12)
    kink = float(np.abs(np.diff(x, 4, axis=1)).max()) / (rms + 1e-12)
    start_pop = float(np.abs(x[:, 0]).max())

    f, P = spectrum(x)
    tot = float(P.sum()) + 1e-30
    low_chapel = float(P[(f >= 50.0) & (f < 650.0)].sum() / tot)
    under_3k = float(P[f < 3000.0].sum() / tot)
    air_db = db(P[f >= 10000.0].sum() / tot)
    mean_ms = float(times.mean() * 1e3)
    p99_ms = float(np.quantile(times, 0.99) * 1e3)

    line_full = block_line(x)
    line_chapel = block_line(x, 60.0, 650.0)
    line_mid = block_line(x, 700.0, 3200.0)
    worst_line = max(line_full, line_chapel, line_mid)

    print(f"   rms {rms:.4f} ({rms_db:.1f} dBFS)  peak {pk:.3f}  corr {corr:+.2f}  "
          f"chapel 50-650 Hz {100 * low_chapel:.0f}%  <3 kHz {100 * under_3k:.0f}%  >10 kHz {air_db:.1f} dB")
    print(f"   step {step:.2f}x rms  kink {kink:.2f}x rms  block lines (full/chapel/mid): "
          f"{line_full:+.1f}/{line_chapel:+.1f}/{line_mid:+.1f} dB")
    print(f"   CPU/block: mean {mean_ms:.2f} ms, p99 {p99_ms:.2f} ms, max {times.max() * 1e3:.2f} ms "
          f"(budget {DT * 1e3:.1f} ms)")

    check(bool(np.isfinite(x).all()), "every sample is strictly finite")
    check(pk < 0.70, f"peak {pk:.3f} well under 1.0 (limit 0.70)")
    check(-32.0 < rms_db < -20.0, f"rms {rms_db:.1f} dBFS sits in meditative ambience range -32..-20 dBFS")
    check(start_pop < 0.01, f"clean startup without pop (sample 0 peak {start_pop:.5f})")
    check(step < 4.0 and kink < 1.0, f"click-free waveform (step {step:.2f} < 4.0, 4th diff {kink:.2f} < 1.0)")
    check(worst_line < 11.0,
          f"zero 23.4/46.9 Hz block-rate artifacts (worst modulation line {worst_line:+.1f} dB < 11.0)")
    check(air_db < -40.0, f"band-limited, no harsh hiss above 10 kHz ({air_db:.1f} dB < -40)")
    check(low_chapel > 0.25 and under_3k > 0.85,
          f"warm chapel+garden tonal balance (50-650 Hz {100 * low_chapel:.0f}%, <3 kHz {100 * under_3k:.0f}%)")
    check(abs(corr) < 0.75, f"natural stereo width (correlation {corr:+.2f})")
    check(mean_ms < 5.0, f"fast CPU render ({mean_ms:.2f} ms/block < 5.0 ms)")

    # Verify all synthesized grain types have exact-zero endpoints
    r = np.random.default_rng(seed + 101)
    cr = chapel_garden._DistantCrickets(r)
    cg = ChapelGarden(np.random.default_rng(seed + 102))
    grains = ([ChapelGarden._bloom_grain(r, m, 0.8, 0) for m in chapel_garden._BLOOM_MIDI]
              + [cg._morph_grain(r, 0.8, p) for p in (-0.5, 0.0, 0.5)]
              + [ChapelGarden._leaf_tick(r) for _ in range(20)]
              + [cr._build(i) for i in range(4)])
    worst_edge = max(
        max(float(np.abs(np.atleast_2d(g)[:, 0]).max()), float(np.abs(np.atleast_2d(g)[:, -1]).max()))
        / (float(np.abs(g).max()) + 1e-12)
        for g in grains
    )
    check(worst_edge < 1e-3, f"every grain starts and ends at zero (worst edge {worst_edge:.2e} of peak)")

    # Verify chapel harmonic drone alone is warm, low-passed, and smoothly changes chords
    ch = chapel_garden._ChapelHarmonics(np.random.default_rng(seed + 202))
    ch.chord_timer = 1.5                       # force a chord change early
    c_blocks = np.concatenate([ch.render(0.0) for _ in range(int(round(8.0 / DT)))], axis=1)
    c_rms = math.sqrt(float((c_blocks * c_blocks).mean()))
    c_kink = float(np.abs(np.diff(c_blocks, 4, axis=1)).max()) / (c_rms + 1e-12)
    cf, cP = spectrum(c_blocks)
    c_warm = float(cP[cf < 800.0].sum() / (cP.sum() + 1e-30))
    check(ch.chord_idx != 0 and c_rms > 0.005 and c_kink < 0.25 and c_warm > 0.90,
          f"distant chapel drone warm & click-free across chord change "
          f"(rms {db(c_rms * c_rms):.1f} dBFS, <800 Hz {100 * c_warm:.0f}%, kink {c_kink:.3f})")

    if wav_dir:
        write_wav(os.path.join(wav_dir, "chapel_garden.wav"), x)


def test_reactive_events(seed):
    print("\n== 3. Reactive events: bloom, gust, morph")

    def calm_source():
        g = ChapelGarden(np.random.default_rng(seed))
        g.gust_view = 0.0                      # hold off autonomous breezes for clean diff
        return g

    bed, _ = render(calm_source(), 10.0)

    # -- bloom: presence, pitch mapping, and stereo pan -----------------------
    xb_lo, _ = render(calm_source(), 10.0, [(1.0, "bloom", dict(strength=0.9, pitch=0.0, pan=-0.9))])
    xb_hi, _ = render(calm_source(), 10.0, [(1.0, "bloom", dict(strength=0.9, pitch=1.0, pan=0.9))])
    d_lo = xb_lo - bed
    d_hi = xb_hi - bed
    pre_ok = not d_lo[:, :int(0.95 * SR)].any() and not d_hi[:, :int(0.95 * SR)].any()
    pk_lo, pk_hi = float(np.abs(d_lo).max()), float(np.abs(d_hi).max())
    f_lo, P_lo = spectrum(d_lo[:, SR:5 * SR])
    f_hi, P_hi = spectrum(d_hi[:, SR:5 * SR])
    cen_lo = float((f_lo * P_lo).sum() / (P_lo.sum() + 1e-30))
    cen_hi = float((f_hi * P_hi).sum() / (P_hi.sum() + 1e-30))
    lr_lo = db((d_lo[0, SR:4 * SR] ** 2).mean() / ((d_lo[1, SR:4 * SR] ** 2).mean() + 1e-30))
    lr_hi = db((d_hi[0, SR:4 * SR] ** 2).mean() / ((d_hi[1, SR:4 * SR] ** 2).mean() + 1e-30))
    check(pre_ok and 0.015 < pk_lo < 0.25 and 0.015 < pk_hi < 0.25,
          f"bloom sounds cleanly after event and leaves bed intact (peaks {pk_lo:.4f}, {pk_hi:.4f})")
    check(cen_hi > cen_lo * 2.0,
          f"bloom pitch=0..1 maps low->high centroid ({cen_lo:.0f} Hz -> {cen_hi:.0f} Hz)")
    check(lr_lo > 4.0 and lr_hi < -4.0,
          f"bloom pan=-0.9..+0.9 steers L/R balance ({lr_lo:+.1f} dB vs {lr_hi:+.1f} dB)")

    # default bloom (no optional kwargs)
    xb_def, _ = render(calm_source(), 6.0, [(1.0, "bloom", {})])
    d_def = xb_def - bed[:, :xb_def.shape[1]]
    check(float(np.abs(d_def[:, SR:]).max()) > 0.01,
          f"bloom with default arguments sounds (peak {float(np.abs(d_def).max()):.4f})")

    # -- gust: leafy wind swell + decay + optional pan ------------------------
    xg_l, _ = render(calm_source(), 18.0, [(1.0, "gust", dict(strength=0.95, pan=-0.85))])
    xg_r, _ = render(calm_source(), 18.0, [(1.0, "gust", dict(strength=0.95, pan=0.85))])
    bed18, _ = render(calm_source(), 18.0)
    dg_l = xg_l - bed18
    dg_r = xg_r - bed18
    g_mid_bed = band_rms_db(bed18[:, 2 * SR:7 * SR], 700.0, 3500.0)
    g_mid_on = band_rms_db(xg_l[:, 2 * SR:7 * SR], 700.0, 3500.0)
    g_mid_end = band_rms_db(dg_l[:, 15 * SR:18 * SR], 700.0, 3500.0)
    g_mid_peak = band_rms_db(dg_l[:, 2 * SR:6 * SR], 700.0, 3500.0)
    glr_l = db((dg_l[0, 2 * SR:6 * SR] ** 2).mean() / ((dg_l[1, 2 * SR:6 * SR] ** 2).mean() + 1e-30))
    glr_r = db((dg_r[0, 2 * SR:6 * SR] ** 2).mean() / ((dg_r[1, 2 * SR:6 * SR] ** 2).mean() + 1e-30))
    check(not dg_l[:, :int(0.95 * SR)].any() and g_mid_on > g_mid_bed + 2.0 and g_mid_end < g_mid_peak - 10.0,
          f"gust swells leafy mid-band ({g_mid_bed:.1f} -> {g_mid_on:.1f} dB) and settles smoothly "
          f"(diff {g_mid_peak:.1f} -> {g_mid_end:.1f} dB)")
    check(glr_l > 3.0 and glr_r < -3.0,
          f"gust pan steers breeze L/R ({glr_l:+.1f} dB vs {glr_r:+.1f} dB)")

    # -- morph: warm harmonic stained-glass shimmer ---------------------------
    xm, _ = render(calm_source(), 14.0, [(1.0, "morph", dict(strength=0.95))])
    bed14, _ = render(calm_source(), 14.0)
    dm = xm - bed14
    m_peak = float(np.abs(dm[:, SR:7 * SR]).max())
    m_early = db((dm[:, 2 * SR:5 * SR] ** 2).mean())
    m_late = db((dm[:, 11 * SR:14 * SR] ** 2).mean())
    check(not dm[:, :int(0.95 * SR)].any() and 0.01 < m_peak < 0.20 and m_late < m_early - 8.0,
          f"morph blooms warm shimmer (peak {m_peak:.4f}, level {m_early:.1f} -> {m_late:.1f} dBFS)")


def test_malformed_and_bursts(seed):
    print("\n== 4. Malformed / NaN / inf inputs & 200-events/block bursts")
    values = [None, 0, 1, -1, 0.5, -0.0, 1e308, -1e308, float("nan"), float("inf"), -float("inf"),
              10 ** 400, -10 ** 400, True, False, "0.5", "loud", "", b"x", [0.3], (0.1, 0.2), {"a": 1},
              1j, np.float32(0.4), np.int64(3), np.array([0.1, 0.2]), np.array(0.3), object(), "nan", "1e999"]
    names = ["bloom", "gust", "morph", "bird", "unknown", "", None, 42, b"bloom", ["bloom"], "BLOOM"]
    keys = ("strength", "pitch", "pan", "vel", "level", "kind", "zzz", "extra")

    # Verify NaN/inf strength does not emit a sound or corrupt state
    def calm():
        g = ChapelGarden(np.random.default_rng(seed))
        g.gust_view = 0.0
        return g

    ref, _ = render(calm(), 4.0)
    bad_ev = [
        (0.5, "bloom", dict(strength=float("nan"), pitch=float("nan"), pan=float("nan"))),
        (0.5, "gust", dict(strength=float("inf"), pan=-float("inf"))),
        (0.5, "morph", dict(strength=-float("inf"), pan="left")),
        (0.5, "bloom", dict(strength=None)),
        (0.5, "bloom", dict(strength="nan")),
        (0.5, "bloom", dict(strength=10 ** 400)),
        (0.5, "bloom", dict(strength=True)),
        (0.5, "bloom", dict(strength=-5.0)),
    ]
    got, _ = render(calm(), 4.0, bad_ev)
    check(np.array_equal(ref, got), "NaN / inf / invalid / negative strength events are cleanly ignored")

    # 3000 randomized garbage events directly into ChapelGarden.event()
    src = ChapelGarden(np.random.default_rng(seed + 1))
    rng = np.random.default_rng(seed + 2)
    raised = None
    peak_g = 0.0
    finite_g = True
    for i in range(3000):
        name = names[int(rng.integers(len(names)))]
        kw = {}
        for k in keys:
            if rng.random() < 0.45:
                kw[k] = values[int(rng.integers(len(values)))]
        try:
            src.event(name, **kw)
        except Exception as e:  # noqa: BLE001
            raised = f"event({name!r}, {sorted(kw)}) raised {type(e).__name__}: {e}"
            break
        if i % 50 == 0:
            b = src.render()
            finite_g &= bool(np.isfinite(b).all())
            peak_g = max(peak_g, float(np.abs(b).max()))
    check(raised is None and finite_g and peak_g < 1.0,
          f"3000 garbage events survived safely (raised={raised}, finite={finite_g}, peak={peak_g:.4f})")

    # 200-events/block bursts (mixed and per-event-type) for 5 s + 6 s tail
    burst_src = ChapelGarden(np.random.default_rng(seed + 3))
    burst_peak = 0.0
    burst_finite = True
    max_blooms = 0
    max_gusts = 0
    max_notes = 0
    n_burst_blocks = int(round(5.0 / DT))
    valid_events = [
        ("bloom", dict(strength=1.0, pitch=0.1, pan=-0.9)),
        ("bloom", dict(strength=1.0, pitch=0.5, pan=0.0)),
        ("bloom", dict(strength=1.0, pitch=0.9, pan=0.9)),
        ("gust", dict(strength=1.0, pan=-0.6)),
        ("gust", dict(strength=1.0, pan=0.6)),
        ("morph", dict(strength=1.0, pan=0.0)),
        ("bloom", dict(strength=999.0, pitch=-5.0, pan=42.0)),
        ("gust", dict(strength=1e308, pan=-1e308)),
        ("morph", dict(strength=50.0, pan=1e20)),
    ]
    for blk in range(n_burst_blocks):
        for j in range(200):
            en, ekw = valid_events[(blk + j) % len(valid_events)]
            burst_src.event(en, **ekw)
        b = burst_src.render()
        burst_finite &= bool(np.isfinite(b).all())
        burst_peak = max(burst_peak, float(np.abs(b).max()))
        max_blooms = max(max_blooms, len(burst_src._bloom_busy))
        max_gusts = max(max_gusts, len(burst_src.gusts))
        max_notes = max(max_notes, len(burst_src._bloom_note_free))
    for _ in range(int(round(6.0 / DT))):
        b = burst_src.render()
        burst_finite &= bool(np.isfinite(b).all())
        burst_peak = max(burst_peak, float(np.abs(b).max()))

    check(burst_finite and burst_peak < 0.90,
          f"200-events/block mixed burst (5 s + 6 s tail) finite & unclipped (peak {burst_peak:.4f} < 0.90)")
    check(max_blooms <= ChapelGarden.MAX_BLOOMS_ACTIVE
          and max_gusts <= ChapelGarden.MAX_GUSTS
          and max_notes <= len(chapel_garden._BLOOM_MIDI),
          f"zero voice/state leaks under burst (blooms {max_blooms}<={ChapelGarden.MAX_BLOOMS_ACTIVE}, "
          f"gusts {max_gusts}<={ChapelGarden.MAX_GUSTS}, note cooldowns {max_notes}<={len(chapel_garden._BLOOM_MIDI)})")

    # Individual 200-events/block bursts per event type
    for ev_name, kw_fn in (
        ("bloom", lambda j: dict(strength=1.0, pitch=(j % 10) / 9.0, pan=math.sin(j))),
        ("gust", lambda j: dict(strength=1.0, pan=math.cos(j))),
        ("morph", lambda j: dict(strength=1.0, pan=math.sin(j))),
    ):
        s_ind = ChapelGarden(np.random.default_rng(seed + 10))
        pk_i = 0.0
        fin_i = True
        for _ in range(int(round(2.0 / DT))):
            for j in range(200):
                s_ind.event(ev_name, **kw_fn(j))
            b = s_ind.render()
            fin_i &= bool(np.isfinite(b).all())
            pk_i = max(pk_i, float(np.abs(b).max()))
        check(fin_i and pk_i < 0.90 and len(s_ind._bloom_busy) <= ChapelGarden.MAX_BLOOMS_ACTIVE
              and len(s_ind.gusts) <= ChapelGarden.MAX_GUSTS,
              f"200/block '{ev_name}'-only burst finite, bounded & leak-free (peak {pk_i:.4f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seconds", type=float, default=45.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--wav", metavar="DIR", help="also write rendered WAV into DIR")
    args = ap.parse_args()
    if args.wav:
        os.makedirs(args.wav, exist_ok=True)
    t0 = time.time()
    test_registration_and_mixer()
    test_long_render_and_cleanliness(args.seconds, args.seed, args.wav)
    test_reactive_events(args.seed)
    test_malformed_and_bursts(args.seed)
    verdict = "all ok" if not FAILS else f"{len(FAILS)} FAILED"
    print(f"\naudio voronoi check: {verdict} ({time.time() - t0:.1f}s wall)")
    for fail in FAILS:
        print("  FAIL", fail)
    sys.exit(1 if FAILS else 0)
