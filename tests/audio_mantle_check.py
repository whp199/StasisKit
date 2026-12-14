# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline check of the "mantle" drone preset (never plays audio or touches your config).

  python3 -I tests/audio_mantle_check.py [--seconds 90] [--seed 7] [--wav FILE]

Verifies the 1531 tilma star/flower catalog, renders the Mantle drone offline block by
block, and checks finiteness, steady loudness and headroom (matched to the other drones),
absence of silences, clicks/kinks, block-rate modulation lines (23.4 / 46.9 Hz), spectral
balance (velvet-dark above 4.8 kHz, clean below 160 Hz, warm luminous choir core), stereo
width and L/R balance, bounded voice count, traversal coverage, CPU cost per block, and
clean preset crossfades & event resilience inside Mixer.
"""
import argparse
import math
import os
import sys
import tempfile
import time
import wave

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TMP = tempfile.mkdtemp(prefix="stasiskit-audio-mantle-")
os.environ["XDG_CONFIG_HOME"] = _TMP        # never touch the real config/state
os.environ["XDG_CACHE_HOME"] = _TMP
sys.path.insert(0, REPO)

import numpy as np  # noqa: E402

from stasiskit.audio import engine, mantle, sources  # noqa: E402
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


def spectrum(x):
    n = 16384
    win = np.hanning(n)
    acc = np.zeros(n // 2 + 1)
    for c in range(2):
        for i in range(0, x.shape[1] - n + 1, n // 2):
            X = np.fft.rfft(x[c, i:i + n] * win)
            acc += X.real ** 2 + X.imag ** 2
    return np.fft.rfftfreq(n, 1.0 / SR), acc


def block_line(x, lo=0.0, hi=SR / 2):
    """Strength of a 23.4 or 46.9 Hz block-rate line in the envelope spectrum (dB over neighbours)."""
    if lo > 0.0 or hi < SR / 2:
        f = np.fft.rfftfreq(x.shape[1], 1.0 / SR)
        x = np.fft.irfft(np.fft.rfft(x, axis=1) * ((f >= lo) & (f < hi)), n=x.shape[1], axis=1)
    hop = 64
    env = (x ** 2).reshape(2, -1, hop).mean(axis=(0, 2))
    X = np.fft.rfft(env - env.mean())
    P = X.real ** 2 + X.imag ** 2
    worst = -99.0
    for k in (len(env) * hop // BLOCK, 2 * len(env) * hop // BLOCK):
        worst = max(worst, db(P[k] / np.concatenate([P[k - 80:k - 2], P[k + 3:k + 81]]).mean()))
    return worst


def check_catalog():
    print("== catalog")
    cat = mantle.CATALOG
    stars = [p for p in cat if p["kind"] == "star"]
    flowers = [p for p in cat if p["kind"] == "flower"]
    check(len(stars) == 44 and len(flowers) == 9, f"44 visible tilma stars + 9 tunic flowers (got {len(stars)}+{len(flowers)})")
    in_range = all(0.0 <= p["x"] <= 1.0 and 0.0 <= p["y"] <= 1.0 for p in cat)
    check(in_range, "all coordinates normalised in [0, 1]")
    scale = set(mantle._SOPRANO_SCALE)
    on_scale = all(p["midi_x"] in scale and p["midi_y"] in scale for p in cat)
    check(on_scale, "all mapped pitches stay on the pure A-minor/C-major soprano ladder (G4..A5)")
    check("mantle" in sources.DRONES and sources.DRONES["mantle"] is mantle.Mantle,
          '"mantle" registered in sources.DRONES')


def check_render(seconds, seed, wav_path, cpu_limit):
    print(f"== mantle ({seconds:.0f} s, seed {seed})")
    src = mantle.Mantle(np.random.default_rng(seed))
    src.log = []
    nb = int(round(seconds / DT))
    out = np.empty((2, nb * BLOCK))
    times = np.empty(nb)
    max_voices = 0
    for i in range(nb):
        t0 = clock()
        blk = src.render()
        times[i] = clock() - t0
        assert blk.shape == (2, BLOCK), blk.shape
        out[:, i * BLOCK:(i + 1) * BLOCK] = blk
        if len(src.voices) > max_voices:
            max_voices = len(src.voices)

    if wav_path:
        pcm = np.clip(out.T * 32767.0, -32768, 32767).astype(np.int16)
        with wave.open(wav_path, "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(SR)
            wf.writeframes(pcm.tobytes())
        print(f"   wrote {wav_path}")

    # Skip the initial 3 s bloom when measuring steady-state statistics
    ys = out[:, 3 * SR:]
    finite = bool(np.isfinite(out).all())
    rms = math.sqrt(float((ys * ys).mean()))
    rms_db = db(rms * rms)
    peak = float(np.abs(out).max())
    corr = float(np.corrcoef(ys[0], ys[1])[0, 1])
    lr_diff = abs(db((ys[0] ** 2).mean()) - db((ys[1] ** 2).mean()))
    step = float(np.abs(np.diff(ys, axis=1)).max() / rms)
    kink = float(np.abs(np.diff(ys, 4, axis=1)).max() / rms)

    w = 5 * SR
    w_dbs = [db((ys[:, i:i + w] ** 2).mean()) for i in range(0, ys.shape[1] - w + 1, w)]
    f, P = spectrum(ys)
    tot = float(P.sum())
    low_db = db(P[f < 160.0].sum() / tot)
    core = float(P[(f >= 160.0) & (f < 2400.0)].sum() / tot)
    hi_db = db(P[f >= 4800.0].sum() / tot)
    ms_mean = float(times.mean() * 1e3)
    ms_p99 = float(np.quantile(times, 0.99) * 1e3)

    print(f"   rms {rms:.4f} ({rms_db:.1f} dBFS)  peak {peak:.3f}  corr {corr:+.2f}  L/R diff {lr_diff:.2f} dB")
    print(f"   5 s windows {min(w_dbs):.1f}..{max(w_dbs):.1f} dBFS  step {step:.2f}x  4th-diff {kink:.2f}x")
    print(f"   bands: <160 Hz {low_db:.1f} dB, 160-2400 Hz {100 * core:.1f} %, >=4.8 kHz {hi_db:.1f} dB")
    print(f"   CPU: mean {ms_mean:.2f} ms, p99 {ms_p99:.2f} ms (block {DT * 1e3:.1f} ms)  "
          f"max voices {max_voices}  traversals {src.traversal}")

    check(finite, "all samples finite")
    check(-23.0 <= rms_db <= -17.0, f"steady rms in drone band (-23..-17 dBFS): {rms_db:.1f} dBFS")
    check(peak < 0.50, f"headroom peak < 0.50: {peak:.3f}")
    check(min(w_dbs) > -28.0, f"no silent drop across 5 s windows (min {min(w_dbs):.1f} dBFS)")
    check(step < 2.0 and kink < 1.0, f"click-free (step {step:.2f}x < 2.0, 4th-diff {kink:.2f}x < 1.0)")
    check(low_db < -25.0 and core > 0.95 and hi_db < -30.0,
          f"ethereal spectral profile (<160 {low_db:.1f} dB, core {100 * core:.1f}%, >=4.8k {hi_db:.1f} dB)")
    check(0.05 <= corr <= 0.70 and lr_diff < 1.5,
          f"balanced wide stereo halo (corr {corr:+.2f}, L/R diff {lr_diff:.2f} dB)")
    check(max_voices <= 40, f"bounded active voice count ({max_voices} <= 40)")
    check(ms_mean < cpu_limit, f"real-time CPU budget (mean {ms_mean:.2f} ms < {cpu_limit:.1f} ms)")
    if seconds >= 60:
        line = max(block_line(ys), block_line(ys, 600.0, 2400.0))
        check(line < 11.0, f"no block-rate modulation line at 23.4/46.9 Hz ({line:+.1f} dB < 11 dB)")
    if seconds >= 90:
        check(src.traversal >= 5, f"exercises all 5 geometric tilma traversals ({src.traversal})")


def check_mixer():
    print("== mixer integration")
    mx = engine.Mixer(seed=11, levels={k: (0.7 if k == "drone" else 0.0) for k in engine.LAYER_KEYS})
    mx.apply(("preset", "drone", "stasis"))
    chunks = [mx.render() for _ in range(30)]
    mx.apply(("preset", "drone", "mantle"))
    # Cathedral view sends hymn hints to the drone layer; Mantle must stay undisturbed
    mx.apply(("event", "hymn", {"layer": "drone", "theme": "marian"}))
    mx.apply(("event", "hymn", {"layer": "drone", "theme": None}))
    mx.apply(("event", "bogus", {"layer": "drone", "x": 123}))
    for _ in range(120):
        chunks.append(mx.render())
    mx.apply(("preset", "drone", "organ"))
    for _ in range(80):
        chunks.append(mx.render())
    y = np.concatenate(chunks, axis=1)
    finite = bool(np.isfinite(y).all())
    peak = float(np.abs(y).max())
    rms = math.sqrt(float((y * y).mean()))
    step = float(np.abs(np.diff(y, axis=1)).max() / max(rms, 1e-12))
    check(finite and peak <= 1.0, f"crossfade stasis -> mantle -> organ finite and bounded (peak {peak:.3f})")
    check(step < 2.5, f"crossfade click-free (step {step:.2f}x rms)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seconds", type=float, default=90.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--wav", default="")
    ap.add_argument("--cpu-limit", type=float, default=5.0)
    args = ap.parse_args()
    t0 = time.time()
    check_catalog()
    check_render(args.seconds, args.seed, args.wav, args.cpu_limit)
    check_mixer()
    print(f"\naudio mantle check: {'all ok' if not FAILS else f'{len(FAILS)} failed'} ({time.time() - t0:.1f}s wall)")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
