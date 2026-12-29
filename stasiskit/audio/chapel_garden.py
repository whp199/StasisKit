# SPDX-License-Identifier: AGPL-3.0-or-later
"""Chapel garden soundscape: the "chapel_garden" scene ambience for the revamped Voronoi scene.

Sitting in the peaceful night garden outside the StasisArk chapel, watching procedural vines
creep and bloom across morphing stained-glass windows.  Every layer is synthesised procedurally
in pure Python + NumPy (no scipy, no samples, never loops):

* night-garden air & stone presence: soft nocturnal air below 260 Hz, a whisper of open-sky
  twilight hush, and faint architectural stone-wall resonance gently breathing around D2/D3.
* foliage breeze & leaf rustle: gentle night breezes drifting across the vines and garden
  leaves (two-stage S-curved envelopes through 50%-overlap STFT noise, brightening softly as a
  gust crests, accompanied by delicate band-limited leaf touches whose firing rate glides
  linearly across each block so nothing modulates at the 23.4 Hz block rate).
* distant nocturnal insects: a quiet, far-off chorus of ten meadow crickets with warm,
  low-passed distance tails and weak Kuramoto phase coupling that shimmers softly without ever
  turning busy or harsh.
* distant chapel harmonic drone: a fixed bank of fourteen muted organ pipes in tritone-free
  D-modal harmony ({C, D, E, F, G, A}) with subtle stereo celeste pairs, heavily low-pass
  filtered as if heard through thick stone walls and leaded stained glass.  Chords glide slowly
  by crossfading pipe amplitudes over many seconds with exact phase continuity and per-sample
  amplitude ramps.

Reactive events (all arguments clamped/validated, unknown names or keywords ignored, nothing
raises, bursts of 200+ events/block remain strictly bounded and click-free):
    event("bloom", strength=0.6, pitch=None, pan=None)
        Delicate glass-harp / celesta harmonic chime when blossoms unfurl.
        `strength` in [0, 1]; optional `pitch` in [0, 1] maps low-to-high across the consonant
        glass-harp scale (None picks organically from the current chapel chord); optional `pan`
        in [-1, 1] (None places organically across the window).
    event("gust", strength=0.6, pan=None)
        Gentle leafy wind swell when a breeze sways the vines (`strength` in [0, 1], optional
        `pan` in [-1, 1]).
    event("morph", strength=0.6, pan=None)
        Subtle warm harmonic stained-glass shimmer (`strength` in [0, 1], optional `pan` in
        [-1, 1]): gently lifts the chapel's warm resonance and blooms a soft stereo glass halo.
"""

import math

import numpy as np

from .dsp import (BLOCK, SR, TAU, GrainBus, RandomWalks, SpectralNoise, bandpass, highpass,
                  lowpass, normalize, pan_gains, peak, tilt)

DT = BLOCK / SR
_IDX = np.arange(BLOCK, dtype=np.float64)
_RAMP = _IDX / float(BLOCK)
_MISSING = object()

# Tritone-free D-modal pitch pool {C, D, E, F, G, A}: every chord transition, morph shimmer,
# and bloom chime stays purely consonant with every other sounding voice.
_PIPE_MIDI = (36, 38, 41, 43, 45, 48, 50, 52, 53, 55, 57, 60, 62, 64)
_PIPE_IDX = {m: i for i, m in enumerate(_PIPE_MIDI)}
_CHORDS = (
    (38, 45, 50, 52, 57),  # D5(add9):  D2 A2 D3 E3 A3
    (38, 45, 50, 55, 62),  # Gsus4/D:   D2 A2 D3 G3 D4
    (38, 45, 53, 57, 60),  # Dm7/D:     D2 A2 F3 A3 C4
    (41, 48, 52, 57, 60),  # Fmaj7/F:   F2 C3 E3 A3 C4
    (36, 43, 50, 52, 55),  # Cadd9/C:   C2 G2 D3 E3 G3
    (45, 52, 55, 60, 64),  # Am7/A:     A2 E3 G3 C4 E4
)
_CHORD_WEIGHTS = np.array([0.26, 0.20, 0.18, 0.13, 0.11, 0.12], dtype=np.float64)
# Consonant upper glass-harp / celesta scale (A4 .. A6, D minor pentatonic: zero semitone rubs).
_BLOOM_MIDI = (69, 74, 76, 79, 81, 84, 86, 88, 91, 93)
# Stained-glass shimmer partials (D4, A4, D5, E5, G5, A5).
_SHIMMER_MIDI = (62, 69, 74, 76, 79, 81)


def _hz(m):
    return 440.0 * 2.0 ** ((float(m) - 69.0) / 12.0)


def _finite_float(v):
    """Parse v into a finite Python float, or return None for anything invalid or non-finite."""
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, np.ndarray) and v.ndim > 0:
        return None
    try:
        x = float(v)
    except (TypeError, ValueError, OverflowError):
        return None
    return x if math.isfinite(x) else None


def _edges(n, attack, release):
    """Raised-cosine fade-in and fade-out envelope: exact 0.0 with zero slope at both ends."""
    env = np.ones(n, dtype=np.float64)
    a = max(2, min(int(attack * SR), n // 2))
    r = max(2, min(int(release * SR), n - a))
    env[:a] = 0.5 - 0.5 * np.cos(np.pi * np.arange(a, dtype=np.float64) / a)
    env[n - r:] = 0.5 + 0.5 * np.cos(np.pi * (np.arange(r, dtype=np.float64) + 1.0) / r)
    return env


def _noise(r, n, shape):
    """n samples of unit-RMS noise whose magnitude spectrum is shape(f) (single power-of-2 iFFT)."""
    nf = 1024
    while nf < n:
        nf <<= 1
    mag = shape(np.maximum(np.fft.rfftfreq(nf, 1.0 / SR), 1.0))
    spec = (r.standard_normal(nf // 2 + 1) + 1j * r.standard_normal(nf // 2 + 1)) * mag
    x = np.fft.irfft(spec, nf)[:n]
    return x / (math.sqrt(float((x * x).sum()) / n) + 1e-12)


# =============================================================================
# DISTANT NOCTURNAL INSECTS
# =============================================================================
class _DistantCrickets:
    """Quiet far-off meadow crickets: ten cached stereo chirps smeared by low-passed distance
    tails and loosely coupled via Kuramoto oscillators (built lazily, one per block)."""

    N = 10

    def __init__(self, rng):
        self.rng = rng
        n = self.N
        self.grain = [None] * n
        self.built = 0
        self.fc = rng.uniform(3850.0, 4650.0, n)
        self.pan = rng.uniform(-0.9, 0.9, n)
        self.amp = rng.uniform(0.45, 1.0, n)
        self.omega = TAU * rng.normal(2.2, 0.14, n)
        self.theta = rng.uniform(0.0, TAU, n)
        self.gain = np.zeros(n, dtype=np.float64)
        self.sing = rng.random(n) < 0.70
        self.mood = rng.uniform(8.0, 55.0, n)
        self.walk = RandomWalks(3, rng, rate=0.025, smooth=9.0)
        self.bus = GrainBus(1.0)

    def _build(self, i):
        r = self.rng
        pulses = int(r.choice([3, 3, 4, 4]))
        pd, gap = r.uniform(0.017, 0.022), r.uniform(0.013, 0.017)
        n = int((pulses * (pd + gap) + 0.004) * SR)
        t = np.arange(n, dtype=np.float64) / SR
        env = np.zeros(n, dtype=np.float64)
        for p in range(pulses):
            e = np.sin(np.pi * np.clip((t - p * (pd + gap)) / pd, 0.0, 1.0))
            env += e * np.sqrt(e)
        dry = (np.sin(TAU * self.fc[i] * t) + 0.015 * np.sin(2.0 * TAU * self.fc[i] * t)) * env
        # Warm, heavily damped distance smear (steep roll-off above 5.8 kHz so nothing hisses)
        tail_n = int(0.18 * SR)
        tl = np.arange(tail_n, dtype=np.float64) / SR
        ir = r.standard_normal((2, tail_n)) * np.exp(-tl / 0.052) * np.minimum(1.0, tl / 0.005)
        nf = 1
        while nf < n + tail_n:
            nf <<= 1
        f = np.maximum(np.fft.rfftfreq(nf, 1.0 / SR), 1.0)
        lp = 1.0 / np.sqrt(1.0 + (f / 5800.0) ** 8)
        wet = np.fft.irfft(np.fft.rfft(dry, nf) * np.fft.rfft(ir, nf, axis=1) * lp, nf, axis=1)[:, :n + tail_n]
        wet *= math.sqrt(1.8 * float((dry * dry).sum()) / (float((wet * wet).sum()) * 0.5 + 1e-20))
        gl, gr = pan_gains(self.pan[i])
        wet[0, :n] += dry * gl * 0.85
        wet[1, :n] += dry * gr * 0.85
        # Smooth exact-zero edges at both ends
        fade_in = 0.5 - 0.5 * np.cos(np.pi * np.arange(64, dtype=np.float64) / 64.0)
        fade_out = 0.5 + 0.5 * np.cos(np.pi * (np.arange(256, dtype=np.float64) + 1.0) / 256.0)
        wet[:, :64] *= fade_in
        wet[:, -256:] *= fade_out
        return wet

    def render(self, level):
        r = self.rng
        w = self.walk.step()
        self.mood -= DT
        for i in np.flatnonzero(self.mood <= 0.0):
            self.sing[i] = r.random() < 0.70
            self.mood[i] = r.uniform(18.0, 75.0)
        self.gain += (self.sing * self.amp - self.gain) * 0.035
        if self.built < self.N:
            self.grain[self.built] = self._build(self.built)
            self.built += 1
        z = np.exp(1j * self.theta).mean()
        k = 1.4 * w[1] ** 2
        d = (self.omega * (0.93 + 0.14 * w[2]) + k * abs(z) * np.sin(np.angle(z) - self.theta)) * DT
        new = self.theta + d
        swell = level * (0.35 + 0.65 * w[0])
        for i in np.flatnonzero(new >= TAU):
            g = self.grain[i]
            if g is not None and self.gain[i] > 1e-3:
                off = int((TAU - self.theta[i]) / d[i] * BLOCK)
                self.bus.add(g, min(max(off, 0), BLOCK - 1), self.gain[i] * swell * r.uniform(0.8, 1.0))
        self.theta = new % TAU
        return self.bus.pull()


# =============================================================================
# DISTANT CHAPEL HARMONIC DRONE & STAINED-GLASS SHIMMER
# =============================================================================
class _ChapelHarmonics:
    """Muted stone-walled chapel organ drone + phase-continuous stained-glass shimmer halo.

    Every oscillator runs at a fixed frequency with continuous float64 phase and per-sample
    linear amplitude ramping across every block, so chord crossfades and morph swells are
    completely free of clicks and 23.4 Hz block-rate modulation.
    """

    ORGAN_LEVEL = 0.026
    SHIMMER_LEVEL = 0.0085

    def __init__(self, rng):
        self.rng = rng
        n_pipes = len(_PIPE_MIDI)
        # 4 primary muted-organ harmonics + 2 celeste-detuned stereo twins per pipe
        harm_k = (1, 2, 3, 4)
        harm_w = (1.0, 0.36, 0.22, 0.09)
        cel_k = (1, 2)
        cel_w = (0.44, 0.16)

        freqs = []
        pans = []
        pipe_of = []
        base_w = []
        is_shimmer = []

        # Organ pipe oscillators
        for idx, m in enumerate(_PIPE_MIDI):
            f0 = _hz(m) * 2.0 ** (rng.normal(0.0, 0.45) / 1200.0)
            # C and C# chests gently centered ahead of the viewer
            side = 1.0 if m % 2 == 0 else -1.0
            pan = side * (0.14 + 0.10 * ((idx % 3) * 0.5))
            # Regulate lowest bass and highest treble pipes for velvety balance
            reg = 0.78 if m <= 41 else (0.72 if m >= 62 else 1.0)
            for k, w in zip(harm_k, harm_w):
                freqs.append(f0 * k)
                pans.append(pan)
                pipe_of.append(idx)
                base_w.append(w * reg)
                is_shimmer.append(False)
            # Subtle celeste twin (+1.7..+2.5 cents, opposite side) for slow living breath
            det = 2.0 ** (rng.uniform(1.7, 2.5) / 1200.0)
            for k, w in zip(cel_k, cel_w):
                freqs.append(f0 * det * k)
                pans.append(-pan * 0.85)
                pipe_of.append(idx)
                base_w.append(w * reg)
                is_shimmer.append(False)

        # Stained-glass morph shimmer oscillators (6 notes x stereo detuned pair)
        shimmer_pans = (-0.58, 0.52, -0.38, 0.42, -0.66, 0.62)
        for j, m in enumerate(_SHIMMER_MIDI):
            f0 = _hz(m)
            beat = rng.uniform(0.55, 1.15)
            reg = (520.0 / max(f0, 520.0)) ** 0.85
            p = shimmer_pans[j]
            for sign, df in ((-1.0, -0.5 * beat), (1.0, 0.5 * beat)):
                freqs.append(f0 + df)
                pans.append(p * sign)
                pipe_of.append(-1)
                base_w.append(reg)
                is_shimmer.append(True)

        self.freqs = np.array(freqs, dtype=np.float64)
        self.inc = TAU * self.freqs / SR
        self.phase = rng.uniform(0.0, TAU, len(freqs))
        self.prev_amp = np.zeros(len(freqs), dtype=np.float64)
        gl, gr = pan_gains(np.array(pans, dtype=np.float64))
        self.gl = np.asarray(gl, dtype=np.float64)
        self.gr = np.asarray(gr, dtype=np.float64)
        self.pipe_of = np.array(pipe_of, dtype=np.int64)
        self.base_w = np.array(base_w, dtype=np.float64)
        self.shimmer_mask = np.array(is_shimmer, dtype=bool)
        self.organ_mask = ~self.shimmer_mask
        self.organ_pipe_idx = self.pipe_of[self.organ_mask]
        self.organ_freqs = self.freqs[self.organ_mask]
        self.organ_base_w = self.base_w[self.organ_mask]
        self.shimmer_base_w = self.base_w[self.shimmer_mask]

        # Pipe state & slow modal chord meditation
        self.chord_idx = 0
        self.chord_timer = float(rng.uniform(18.0, 30.0))
        self.pipe_target = np.zeros(n_pipes, dtype=np.float64)
        self.pipe_env = np.zeros(n_pipes, dtype=np.float64)
        self._set_chord(0)
        # Warm initial bloom so the chapel hums softly within the first second without popping
        self.pipe_env[:] = self.pipe_target * 0.35
        self.pipe_slew = 1.0 - math.exp(-DT / 4.8)
        self.pipe_walk = RandomWalks(n_pipes, rng, rate=0.03, smooth=8.5)
        self.wall_walk = RandomWalks(2, rng, rate=0.025, smooth=10.0)
        self.shimmer_walk = RandomWalks(len(_SHIMMER_MIDI) * 2, rng, rate=0.14, smooth=2.2)

    def _set_chord(self, idx):
        self.chord_idx = idx
        self.pipe_target[:] = 0.0
        for m in _CHORDS[idx]:
            self.pipe_target[_PIPE_IDX[m]] = 1.0

    @property
    def active_pitch_classes(self):
        return {m % 12 for m in _CHORDS[self.chord_idx]}

    def render(self, morph_env):
        # Advance slow modal chord progression
        self.chord_timer -= DT
        if self.chord_timer <= 0.0:
            self.chord_timer = float(self.rng.uniform(20.0, 34.0))
            w = _CHORD_WEIGHTS.copy()
            w[self.chord_idx] = 0.0
            w /= w.sum()
            nxt = int(self.rng.choice(len(_CHORDS), p=w))
            self._set_chord(nxt)

        # Smooth per-pipe envelope crossfades + gentle individual breathing
        self.pipe_env += (self.pipe_target - self.pipe_env) * self.pipe_slew
        pw = 0.68 + 0.56 * self.pipe_walk.step()
        ww = self.wall_walk.step()
        # Stone-wall + stained-glass acoustic low-pass (~340..540 Hz, opening softly on morph)
        fc = 340.0 + 200.0 * ww[0] + 280.0 * morph_env
        wall_lp = 1.0 / np.sqrt(1.0 + (self.organ_freqs / fc) ** 6)
        organ_swell = (0.78 + 0.36 * ww[1]) * (1.0 + 0.18 * morph_env) * self.ORGAN_LEVEL

        amp = np.zeros(len(self.freqs), dtype=np.float64)
        amp[self.organ_mask] = (self.pipe_env[self.organ_pipe_idx] * pw[self.organ_pipe_idx]
                                * self.organ_base_w * wall_lp * organ_swell)

        sw = self.shimmer_walk.step()
        if morph_env > 1e-5:
            amp[self.shimmer_mask] = (self.shimmer_base_w * (0.45 + 0.85 * sw)
                                      * (morph_env * self.SHIMMER_LEVEL))

        live = (amp > 1e-6) | (self.prev_amp > 1e-6)
        out = np.zeros((2, BLOCK), dtype=np.float64)
        if live.any():
            idx = np.flatnonzero(live)
            ph = self.phase[idx, None] + self.inc[idx, None] * _IDX[None, :]
            a0 = self.prev_amp[idx, None]
            a = a0 + (amp[idx, None] - a0) * _RAMP[None, :]
            sa = np.sin(ph) * a
            out[0] = (self.gl[idx, None] * sa).sum(axis=0)
            out[1] = (self.gr[idx, None] * sa).sum(axis=0)

        self.phase = (self.phase + self.inc * BLOCK) % TAU
        self.prev_amp[:] = amp
        return out


# =============================================================================
# CHAPEL GARDEN (scene ambience "chapel_garden")
# =============================================================================
class ChapelGarden:
    """Peaceful night garden outside the StasisArk chapel, with distant muffled chapel
    harmonics and reactive bloom chimes, leafy gusts, and stained-glass morph shimmers.

    Matches the sources.Source interface so sources.py can register it in AMBIENCE_MAP.
    """

    key = "chapel_garden"
    label = "CHAPEL GARDEN"
    presets = None
    wet = 0.3
    gain = 1.0

    # Bed layer levels (combined bed sits near -27.5 dBFS, matching NightGarden/CathedralAir)
    AIR = 0.025
    SKY = 0.0065
    STONE = 0.008
    LEAVES = 0.030
    CRICKETS = 0.013
    RUSTLE = 250.0
    TICK = 0.016

    # Reactive event levels & strict burst/voice caps
    BLOOM_AMP = 0.075
    MORPH_GRAIN_AMP = 0.038
    MAX_BLOOMS_ACTIVE = 6
    MAX_BLOOMS_PER_BLOCK = 2
    MAX_GUSTS = 4
    GUST_QUIET = 45.0        # seconds after a scene gust before autonomous breezes resume
    KNEE = 0.55              # soft-knee safety ceiling: untouched during normal play, < 0.85 on storms
    CEIL = 0.85

    def __init__(self, rng):
        # Private RNG streams: reactive events never perturb the ambient night-garden bed
        self.rng = r = np.random.default_rng(int(rng.integers(1 << 62)))
        self.erng = np.random.default_rng(int(rng.integers(1 << 62)))
        self.lrng = np.random.default_rng(int(rng.integers(1 << 62)))
        self.preset = None
        self.t = 0.0

        # Night air, sky hush, stone-wall resonance & foliage breeze (single stereo SpectralNoise)
        self.air = SpectralNoise(r)
        self._hp = highpass(34.0, 2)
        self._air = normalize(lowpass(260.0, 2) * self._hp * tilt(-0.75), 1.0)
        self._sky = normalize(bandpass(220.0, 1150.0, 2) * tilt(-0.65) * lowpass(4500.0, 2), 1.0)
        self._stone_hi = normalize(peak(146.83, 0.38) * self._hp, 1.0)
        self.breath = RandomWalks(3, r, rate=0.025, smooth=9.0)

        # Foliage breeze bands (warm leafy hush, strictly band-limited well under 6 kHz)
        top = lowpass(4800.0, 2)
        self._dark = normalize(peak(1150.0, 0.85) * tilt(-0.60) * highpass(160.0, 2) * top, 1.0)
        self._bright = normalize(peak(2050.0, 0.85) * tilt(-0.55) * highpass(220.0, 2) * top, 1.0)
        self.gusts = []
        self.gust_next = float(r.uniform(8.0, 20.0))
        self.gust_view = -1e9
        self.rustle_was = 0.0
        self.ticks = [self._leaf_tick(self.lrng) for _ in range(24)]
        self.leafbus = GrainBus(0.5)
        self.leafacc = np.zeros((2, BLOCK + int(0.009 * SR) + 1), dtype=np.float64)

        # Distant insects & distant warm chapel organ
        self.crickets = _DistantCrickets(r)
        self.chapel = _ChapelHarmonics(r)

        # Reactive events state (bounded fixed-size buffers & strict voice caps)
        self.ebus = GrainBus(6.0)
        self._bloom_busy = []
        self._bloom_note_free = {}
        self._bloom_block_count = 0
        self._last_bloom_idx = -1
        self._morph_target = 0.0
        self._morph_hold = -1e9
        self._morph_e1 = 0.0
        self._morph_e2 = 0.0
        self._morph_grain_free = -1e9

    def set_preset(self, name, instant=False):
        pass

    # -- reactive events ------------------------------------------------------
    def event(self, name, strength=_MISSING, pitch=None, pan=None, **kw):
        """Handle scene events: ("bloom", strength, pitch, pan), ("gust", strength, pan),
        ("morph", strength, pan).  Unknown names/kwargs and malformed values are safely ignored."""
        if not isinstance(name, str) or name not in ("bloom", "gust", "morph"):
            return

        # Parse strength (also gently accepts vel/level if strength was omitted)
        raw_s = strength
        if raw_s is _MISSING:
            if "vel" in kw:
                raw_s = kw["vel"]
            elif "level" in kw:
                raw_s = kw["level"]
            else:
                raw_s = 0.6
        s = _finite_float(raw_s)
        if s is None:
            return
        s = min(max(s, 0.0), 1.0)
        if s <= 1e-4:
            return

        # Optional pan in [-1, 1] (invalid/NaN falls back safely to None -> organic/centered)
        p = _finite_float(pan)
        if p is not None:
            p = min(max(p, -1.0), 1.0)

        if name == "bloom":
            pt = _finite_float(pitch)
            if pt is not None:
                pt = min(max(pt, 0.0), 1.0)
            self._on_bloom(s, pt, p)
        elif name == "gust":
            self._on_gust(s, p)
        elif name == "morph":
            self._on_morph(s, p)

    def _on_bloom(self, strength, pitch, pan):
        t = self.t
        if self._bloom_block_count >= self.MAX_BLOOMS_PER_BLOCK:
            return
        self._bloom_busy = [end for end in self._bloom_busy if end > t]
        active = len(self._bloom_busy)
        if active >= self.MAX_BLOOMS_ACTIVE:
            return

        r = self.erng
        n_scale = len(_BLOOM_MIDI)
        if pitch is not None:
            idx = int(round(pitch * (n_scale - 1)))
        else:
            # Prefer consonant tones matching the currently sounding chapel chord
            pcs = self.chapel.active_pitch_classes
            weights = np.array([2.4 if (_BLOOM_MIDI[i] % 12) in pcs else 1.0 for i in range(n_scale)],
                               dtype=np.float64)
            if 0 <= self._last_bloom_idx < n_scale:
                weights[self._last_bloom_idx] *= 0.15
            weights /= weights.sum()
            idx = int(r.choice(n_scale, p=weights))

        # Avoid rapid comb-filtering on the exact same pitch
        if t < self._bloom_note_free.get(idx, -1.0):
            return

        self._last_bloom_idx = idx
        self._bloom_block_count += 1
        midi_note = _BLOOM_MIDI[idx]
        if pan is None:
            pan = float(r.uniform(-0.72, 0.72))

        grain = self._bloom_grain(r, midi_note, strength, active)
        off = int(r.integers(0, min(BLOCK // 2, 512)))
        dur = len(grain) / SR
        self._bloom_busy.append(t + dur)
        self._bloom_note_free[idx] = t + 0.18

        # Direct glass chime + three faint courtyard stone reflections
        self.ebus.add(grain, off, 1.0, pan * 0.80, itd=0.00035 * abs(pan))
        refl = ((0.036, 0.20, -pan * 0.55 + r.uniform(-0.2, 0.2)),
                (0.084, 0.13, pan * 0.35 + r.uniform(-0.3, 0.3)),
                (0.152, 0.07, float(r.uniform(-0.75, 0.75))))
        for delay, gain, rpan in refl:
            self.ebus.add(grain, off + int(delay * SR), gain, min(max(rpan, -0.95), 0.95))

    @classmethod
    def _bloom_grain(cls, r, midi_note, strength, active):
        """One delicate glass-harp / celesta harmonic chime (exact zero edges, band-limited)."""
        f0 = _hz(midi_note) * 2.0 ** (r.uniform(-3.0, 3.0) / 1200.0)
        # Higher chimes ring slightly shorter and softer for natural bell-like delicacy
        pitch_scale = (587.33 / max(f0, 587.33)) ** 0.32
        dur = float(r.uniform(2.3, 3.1)) * pitch_scale
        n = int(dur * SR)
        t = np.arange(n, dtype=np.float64) / SR

        bright = 0.45 + 0.55 * strength
        tau1 = dur * 0.34
        beat = float(r.uniform(0.55, 1.25))
        ph0 = float(r.uniform(0.0, TAU))
        ph1 = float(r.uniform(0.0, TAU))

        # Glass-harp fundamental + gently beating glass twin
        g = (np.sin(TAU * f0 * t + ph0) + 0.30 * np.sin(TAU * (f0 + beat) * t + ph1)) * np.exp(-t / tau1)

        # Sympathetic glass fifth shimmer (slow soft bloom)
        f_fifth = 1.5 * f0
        if f_fifth < 5200.0:
            g += (0.04 * bright * np.sin(TAU * f_fifth * t + r.uniform(0.0, TAU))
                  * (1.0 - np.exp(-t / 0.14)) * np.exp(-t / (tau1 * 0.58)))

        # Warm celesta octave overtone
        f2 = 2.0 * f0
        if f2 < 5800.0:
            g += 0.22 * bright * np.sin(TAU * f2 * t + r.uniform(0.0, TAU)) * np.exp(-t / (tau1 * 0.48))

        # Delicate glass third harmonic
        f3 = 3.002 * f0
        if f3 < 6200.0:
            g += 0.065 * bright * np.sin(TAU * f3 * t + r.uniform(0.0, TAU)) * np.exp(-t / (tau1 * 0.24))

        # Faint soft felt/finger touch at onset (strictly band-limited)
        touch_n = min(n, int(0.09 * SR))
        fc_touch = min(max(1.4 * f0, 700.0), 3600.0)
        touch = _noise(r, touch_n, lambda f: np.exp(-0.5 * np.square(np.log2(f / fc_touch) / 0.55)))
        tt = t[:touch_n]
        g[:touch_n] += 0.022 * bright * touch * np.exp(-tt / 0.016)

        # Smooth raised-cosine onset & release: exact 0.0 at both endpoints
        g *= _edges(n, float(r.uniform(0.024, 0.048)), 0.18)
        ear_taper = (1000.0 / max(f0, 1000.0)) ** 0.72
        amp = cls.BLOOM_AMP * (0.28 + 0.72 * (strength ** 1.15)) * (0.78 ** active) * ear_taper
        return g * (amp / (float(np.abs(g).max()) + 1e-12))

    def _on_gust(self, strength, pan):
        self.gust_view = self.t
        if pan is None:
            pan = float(self.erng.uniform(-0.75, 0.75))
        self._add_gust(self.erng, 0.30 + 0.70 * strength, pan, view=True)

    def _add_gust(self, r, amp, pan, view=False, add=True):
        """Add or smoothly steer a leafy breeze gust (always same draws from r)."""
        rise = float(r.uniform(1.5, 3.2))
        fall = float(r.uniform(3.4, 6.8))
        drift = float(r.uniform(-0.85, 0.85))
        t = self.t
        # Steer an active scene gust instead of piling up duplicates
        for g in reversed(self.gusts):
            if view and g["view"] and t < g["until"] + 0.9:
                g["p0"] = self._gust_pan(g, t)
                g["tp"] = t
                g["glide"] = 3.6
                g["to"] = pan
                g["amp"] = min(1.0, max(g["amp"], amp))
                g["until"] = max(g["until"], t + 3.0)
                return
        if add and len(self.gusts) < self.MAX_GUSTS:
            to_pan = min(max(pan + drift, -0.9), 0.9)
            self.gusts.append(dict(
                e1=0.0, e2=0.0, amp=min(1.0, amp), rise=rise, fall=fall,
                until=t + (2.8 if view else rise),
                p0=pan, tp=t, glide=3.6 if view else rise + fall,
                view=view, to=pan if view else to_pan,
            ))

    @staticmethod
    def _gust_pan(g, t):
        return g["p0"] + (g["to"] - g["p0"]) * min(1.0, (t - g["tp"]) / max(g["glide"], 1e-4))

    def _on_morph(self, strength, pan):
        t = self.t
        self._morph_target = min(1.0, max(self._morph_target, strength))
        self._morph_hold = max(self._morph_hold, t + 1.4)
        if t >= self._morph_grain_free:
            self._morph_grain_free = t + 1.4
            grain = self._morph_grain(self.erng, strength, 0.0 if pan is None else pan)
            self.ebus.add(grain, int(self.erng.integers(0, min(BLOCK // 2, 512))))

    def _morph_grain(self, r, strength, pan):
        """Ethereal stereo stained-glass harmonic shimmer (slow raised-cosine swell, < 4.5 kHz)."""
        dur = float(r.uniform(2.4, 3.1))
        n = int(dur * SR)
        t = np.arange(n, dtype=np.float64) / SR
        x = t / dur

        # Anchor on the current chapel chord's upper fifth / octave
        chord = _CHORDS[self.chapel.chord_idx]
        root_m = chord[0] + 24                       # two octaves up (C4..A4)
        base_f = _hz(root_m)
        ratios = (1.0, 1.5, 2.0)
        weights = (0.55, 0.42, 0.25)

        left = np.zeros(n, dtype=np.float64)
        right = np.zeros(n, dtype=np.float64)
        for ratio, w in zip(ratios, weights):
            f = base_f * ratio
            if f >= 4200.0:
                continue
            df = float(r.uniform(0.45, 0.95))
            # Ultra-gentle crystalline pitch drift (+0.4% over the shimmer arc)
            drift = 1.0 + 0.004 * np.sin(np.pi * x)
            ph_l = np.cumsum(f * drift - 0.5 * df) * (TAU / SR) + float(r.uniform(0.0, TAU))
            ph_r = np.cumsum(f * drift + 0.5 * df) * (TAU / SR) + float(r.uniform(0.0, TAU))
            left += w * np.sin(ph_l)
            right += w * np.sin(ph_r)

        # Whisper of warm stained-glass air resonance (700..2200 Hz)
        air_l = _noise(r, n, lambda f: np.exp(-0.5 * np.square(np.log2(f / 1250.0) / 0.72)))
        air_r = _noise(r, n, lambda f: np.exp(-0.5 * np.square(np.log2(f / 1320.0) / 0.72)))
        left += 0.055 * air_l
        right += 0.055 * air_r

        # Smooth slow swell and stereo sweep
        env = _edges(n, 0.50, 0.85) * (0.45 + 0.55 * np.sin(np.pi * x))
        sweep = np.clip(pan + float(r.choice([-1.0, 1.0])) * 0.35 * (2.0 * x - 1.0), -0.85, 0.85)
        gl, gr = pan_gains(sweep)
        stereo = np.stack([left * env * gl, right * env * gr])
        amp = self.MORPH_GRAIN_AMP * (0.30 + 0.70 * (strength ** 1.1))
        return stereo * (amp / (float(np.abs(stereo).max()) + 1e-12))

    # -- leaf rustle ----------------------------------------------------------
    @staticmethod
    def _leaf_tick(r):
        """One delicate touch of leaf on leaf: 2.5-8 ms band-limited burst (1.2-3.4 kHz), DC-free."""
        n = int(r.uniform(0.0025, 0.008) * SR)
        fc = math.exp(r.uniform(math.log(1200.0), math.log(3400.0)))
        tau = float(r.uniform(0.0008, 0.0022))
        att = float(r.uniform(0.0007, 0.0014))
        g = _noise(r, n, lambda f: np.exp(-0.5 * np.square(np.log2(f / fc) / 0.48))
                   / np.sqrt(1.0 + (f / 5200.0) ** 6))
        env = np.exp(np.arange(n, dtype=np.float64) * (-1.0 / (tau * SR))) * _edges(n, att, min(0.0012, 0.3 * n / SR))
        g *= env
        g -= env * (float(g.sum()) / (float(env.sum()) + 1e-12))
        return g / (float(np.abs(g).max()) + 1e-12)

    def _rustle(self, lv):
        """Delicate leaf rustle whose firing rate glides linearly across the block (no 23.4 Hz line)."""
        lr, m = self.lrng, 32
        u = lr.random(m)
        k = lr.integers(len(self.ticks), size=m)
        off = lr.integers(BLOCK, size=m)
        a = lr.exponential(1.0, m)
        sp = lr.uniform(-1.0, 1.0, m)
        self.ticks[int(lr.integers(len(self.ticks)))] = self._leaf_tick(lr)

        tot = float(lv.sum())
        s0 = self.rustle_was
        s1 = min(math.hypot(float(lv[0]), float(lv[1])), 1.1)
        self.rustle_was = s1
        rate = self.RUSTLE * (s0 + (s1 - s0) * off * (1.0 / BLOCK))
        fire = np.flatnonzero(u < rate * (DT / m)) if max(s0, s1) > 1e-3 else ()
        if len(fire):
            acc = self.leafacc
            acc[:] = 0.0
            centre = float(lv[1] - lv[0]) / tot if tot > 1e-6 else 0.0
            gl, gr = pan_gains(np.clip(centre + 0.45 * sp[fire], -0.95, 0.95))
            amp = self.TICK * np.minimum(a[fire], 2.8)
            for j, o, al, ar in zip(k[fire].tolist(), off[fire].tolist(), (amp * gl).tolist(), (amp * gr).tolist()):
                g = self.ticks[j]
                acc[0, o:o + len(g)] += g * al
                acc[1, o:o + len(g)] += g * ar
            self.leafbus.add(acc, 0)
        return self.leafbus.pull()

    # -- render ---------------------------------------------------------------
    def render(self):
        r, t = self.rng, self.t
        b = self.breath.step()

        # Night-garden air + open-sky hush + warm stone-wall architectural presence
        stone_lo = normalize(peak(73.42 + 4.5 * (b[2] - 0.5), 0.36) * self._hp, 1.0)
        air_m = self._air * (self.AIR * (0.78 + 0.44 * b[0]))
        sky_m = self._sky * (self.SKY * (0.65 + 0.70 * b[1]))
        stone_m = (stone_lo + 0.52 * self._stone_hi) * (self.STONE * (0.65 + 0.70 * b[2]))
        mag = np.sqrt(air_m * air_m + sky_m * sky_m + stone_m * stone_m)

        # Gentle autonomous night breezes (suppressed while scene sends gusts; draws stay invariant)
        if t >= self.gust_next:
            self.gust_next = t + float(r.uniform(10.0, 26.0))
            amp = min(0.85, 0.22 + float(r.exponential(0.20)))
            pan = float(r.uniform(-0.8, 0.8))
            self._add_gust(r, amp, pan, view=False, add=(t - self.gust_view) > self.GUST_QUIET)

        lv = np.zeros(2, dtype=np.float64)
        keep = []
        for g in self.gusts:
            tgt = g["amp"] if t < g["until"] else 0.0
            tau = g["rise"] if tgt > g["e1"] else g["fall"]
            c = 1.0 - math.exp(-DT * 4.0 / max(tau, 0.1))
            g["e1"] += (tgt - g["e1"]) * c
            g["e2"] += (g["e1"] - g["e2"]) * c
            if tgt == 0.0 and g["e2"] < 2e-3 * max(g["amp"], 1e-3):
                continue
            keep.append(g)
            gl, gr = pan_gains(self._gust_pan(g, t))
            lv[0] += gl * g["e2"]
            lv[1] += gr * g["e2"]
        self.gusts = keep
        lv = np.minimum(lv, 1.1)

        if float(lv.max()) > 1e-5:
            br = np.minimum(0.18 + 0.85 * lv, 1.0)[:, None]
            leaves = (self._dark * (1.0 - br) + self._bright * br) * (lv[:, None] * self.LEAVES)
            mag = np.sqrt(mag * mag + leaves * leaves)

        # Smooth stained-glass morph swell envelope (two-stage S-curve: no corners)
        if t >= self._morph_hold:
            self._morph_target = 0.0
        mtau = 1.1 if self._morph_target > self._morph_e1 else 3.8
        mc = 1.0 - math.exp(-DT * 3.5 / mtau)
        self._morph_e1 += (self._morph_target - self._morph_e1) * mc
        self._morph_e2 += (self._morph_e1 - self._morph_e2) * mc
        if self._morph_target == 0.0 and self._morph_e2 < 1e-5:
            self._morph_e1 = self._morph_e2 = 0.0

        out = self.air.render(mag)
        out += self._rustle(lv)
        out += self.crickets.render(self.CRICKETS)
        out += self.chapel.render(self._morph_e2)
        out += self.ebus.pull()

        # Soft-knee safety ceiling (zero work during normal play; prevents clipping under storms)
        if float(np.abs(out).max()) > self.KNEE:
            a = np.abs(out)
            over = a > self.KNEE
            span = self.CEIL - self.KNEE
            out[over] = np.sign(out[over]) * (self.KNEE + span * np.tanh((a[over] - self.KNEE) / span))

        self._bloom_block_count = 0
        self.t = t + DT
        return np.ascontiguousarray(out, dtype=np.float64)
