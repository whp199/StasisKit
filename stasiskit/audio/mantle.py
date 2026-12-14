# SPDX-License-Identifier: AGPL-3.0-or-later
"""Celestial choir drone based on the stars of Our Lady of Guadalupe's mantle.

Inspired by the geometric star-to-music mappings of the 1531 tilma (Dr. Fernando
Ojeda Llanes's golden-ratio grid across the mantle's stars and the tunic's
flowers), and voiced as a slow, ethereal wordless choir in a vast stone space.

Star & flower coordinates:
  Measured directly from the public-domain Basilica photograph of the 1531 tilma
  (Wikimedia Commons `File:Virgen_de_guadalupe1.jpg`, 788 x 1226 px).  Of the
  tilma's traditional 46 golden eight-pointed stars (22 on her right / northern
  sky, 24 on her left / southern sky), 44 appear clearly on the photograph (19
  viewer-left, 25 viewer-right; two partial edge/fold stars lie in deep shadow).
  Nine prominent floral centres on her rose tunic are included as well, anchored
  by the four-petaled Nahui Ollin blossom directly beneath her black sash at the
  mantle's horizontal symmetry axis (x = 0.470).

Musical mapping:
  Horizontal position across the mantle and tunic projects onto a pure nine-step
  diatonic ladder in A natural minor / C major (G4..A5, centered near Middle C /
  C5-D5 at the Nahui Ollin axis), and places each singing star softly left or
  right across the stereo field.  Vertical spacing between consecutive stars
  shapes how long each soprano note blooms and lingers: flowing two- or
  three-star motifs launch into radiant suspended landmark stars (the crown arc,
  wide shoulder spans, and low stars near the crescent moon) whose onset guides
  the underlying choral harmony.  When two stars sit nearly level across opposite
  wings of the mantle, a delicate two-voice duet may flower in a consonant third,
  fifth or sixth.

  To stay alive through an entire night without ever looping mechanically, each
  contemplative phrase reads the real star map along one of five geometric
  traversals (descending from the crown to the crescent moon, ascending from the
  moon toward the crown, sweeping left-to-right or right-to-left across the
  golden-ratio columns, or dwelling inside a single northern/southern wing),
  separated by quiet choral breaths.

Harmonic bed & vocal synthesis:
  Underneath the soprano stars, a weightless three-voice choir hums slow, smooth,
  tritone-free diatonic triads (Am, F/A, C/G, Dm/A, G, Em/G) in G3..F4, holding
  common tones while moving voices crossfade gently.  Each soprano star is voiced
  as a luminous lead singer wrapped in two softer unison backing sopranos, with
  subtle human onset pitch settling, delayed expressive vibrato with faint
  formant-coupled shimmer, dynamic vowel-formant bloom ("oo" opening softly into
  "oh" around 1.4 kHz at the crest of a swell, steep roll-off above ~2.1 kHz for
  velvety darkness), and a whisper of formant-shaped vocal air.  The whole choir
  swims in a ~7 s low-band stereo cathedral tail (directional early bloom feeding
  a wide decorrelated diffuse halo, built incrementally a few partitions per
  block so start-up never stalls), with a slow leveller and soft knee matching
  the other drones.
"""

import heapq
import itertools
import math

import numpy as np

from .dsp import (BLOCK, F_SAFE, NFFT, SR, TAU, Param, SpectralNoise,
                  bandpass, highpass, lowpass, normalize, pan_gains, peak)

DT = BLOCK / SR
_IDX = np.arange(BLOCK)
_TT = _IDX / SR
_TT32 = _TT.astype(np.float32)
_RAMP = _TT / DT
_RAMP32 = _RAMP.astype(np.float32)
_EXP_SCOOP32 = np.exp(-_TT32 / np.float32(0.19))
PHI = 0.5 * (1.0 + math.sqrt(5.0))


def _hz(m):
    return 440.0 * 2.0 ** ((m - 69) / 12.0)


# =============================================================================
# 1531 TILMA STAR & FLOWER CATALOG (normalised x, y in [0, 1])
# =============================================================================
# Measured from File:Virgen_de_guadalupe1.jpg (788 x 1226 px).
# Viewer-left = Our Lady's right mantle (northern sky constellations, 19 visible).
_LEFT_STARS_PX = (
    (274, 198), (244, 232), (213, 270), (270, 271), (240, 306),
    (192, 335), (173, 381), (224, 378), (184, 426), (234, 443),
    (164, 474), (204, 487), (174, 526), (237, 521), (203, 557),
    (179, 604), (221, 606), (178, 667), (215, 1011),
)
# Viewer-right = Our Lady's left mantle (southern sky + hood/crown, 25 visible).
_RIGHT_STARS_PX = (
    (379, 10), (381, 38), (402, 97), (430, 159), (456, 208),
    (515, 226), (445, 265), (493, 276), (544, 282), (445, 321),
    (494, 331), (550, 333), (531, 384), (468, 396), (572, 418),
    (504, 424), (479, 455), (543, 456), (577, 485), (511, 487),
    (541, 519), (518, 544), (566, 554), (557, 613), (526, 889),
)
# Floral centres on the rose tunic (first entry is the four-petaled Nahui Ollin).
_FLOWERS_PX = (
    (370, 543), (424, 588), (325, 650), (413, 735), (318, 775),
    (438, 820), (335, 895), (422, 945), (478, 1022),
)

_IMG_W, _IMG_H = 788.0, 1226.0
X_AXIS = 370.5 / _IMG_W         # mantle midpoint and Nahui Ollin symmetry axis (~0.470)

# Pure diatonic soprano ladder in A natural minor / C major: G4 .. A5
_SOPRANO_SCALE = (67, 69, 71, 72, 74, 76, 77, 79, 81)


def _build_catalog():
    """Return tuple of dicts: {x, y, kind, side, midi_x, midi_y, pan}."""
    raw = ([(x / _IMG_W, y / _IMG_H, "star", -1) for x, y in _LEFT_STARS_PX]
           + [(x / _IMG_W, y / _IMG_H, "star", 1) for x, y in _RIGHT_STARS_PX]
           + [(x / _IMG_W, y / _IMG_H, "flower", 0) for x, y in _FLOWERS_PX])
    xs = [p[0] for p in raw]
    ys = [p[1] for p in raw]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    n = len(_SOPRANO_SCALE) - 1
    out = []
    for x, y, kind, side in raw:
        ux = (x - x0) / (x1 - x0)
        # Golden-ratio vertical scale opens the dense upper mantle across all nine scale steps
        dy = (y - y0) / (y1 - y0)
        uy = 1.0 - (dy ** (1.0 / PHI))
        ix = min(n, max(0, int(round(ux * n))))
        iy = min(n, max(0, int(round(uy * n))))
        pan = max(-0.50, min(0.50, (x - X_AXIS) / 0.27 * 0.46))
        out.append(dict(x=x, y=y, kind=kind, side=side,
                        midi_x=_SOPRANO_SCALE[ix], midi_y=_SOPRANO_SCALE[iy], pan=pan))
    out.sort(key=lambda p: (p["y"], p["x"]))
    return tuple(out)


CATALOG = _build_catalog()


# =============================================================================
# HARMONIC PALETTE (A natural minor / C major Marian voicings)
# =============================================================================
# Each chord: (name, choir_midis_in_G3..F4, pitch_classes, weight)
# Close-voiced a cappella hum: A3 and C4 serve as serene common-tone anchors.
_CHORDS = {
    "Am":   ((57, 60, 64), frozenset((9, 0, 4)),  1.45),   # A3 C4 E4
    "F/A":  ((57, 60, 65), frozenset((5, 9, 0)),  1.35),   # A3 C4 F4
    "C/G":  ((55, 60, 64), frozenset((0, 4, 7)),  1.30),   # G3 C4 E4
    "Dm/A": ((57, 62, 65), frozenset((2, 5, 9)),  0.75),   # A3 D4 F4
    "G":    ((55, 59, 62), frozenset((7, 11, 2)), 0.55),   # G3 B3 D4
    "Em/G": ((55, 59, 64), frozenset((4, 7, 11)), 0.50),   # G3 B3 E4
}
# Smooth modal neighbours (peaceful plagal / Aeolian drift; no tritone/dominant pull)
_NEXT_CHORD = {
    "Am":   ("F/A", "C/G", "Dm/A", "Em/G", "G"),
    "F/A":  ("C/G", "Am", "Dm/A", "G"),
    "C/G":  ("Am", "F/A", "Em/G", "G"),
    "Dm/A": ("Am", "F/A", "C/G", "G"),
    "G":    ("Am", "C/G", "Em/G", "F/A"),
    "Em/G": ("Am", "C/G", "F/A", "Dm/A"),
}
# Sweet non-chord tensions that shimmer gently over each triad (9ths, 6ths, 4ths, maj7)
_TENDER_TENSIONS = {
    "Am":   frozenset((11, 2, 5)),    # B (add9), D (11), F (tender b6 passing)
    "F/A":  frozenset((2, 4, 7)),     # D (6), E (maj7), G (add9)
    "C/G":  frozenset((2, 9, 11)),    # D (add9), A (6), B (maj7)
    "Dm/A": frozenset((4, 0, 7)),     # E (add9), C (7), G (11)
    "G":    frozenset((9, 4, 0)),     # A (add9), E (6), C (sus4)
    "Em/G": frozenset((2, 9, 0)),     # D (7), A (11), C (b6 passing)
}


# =============================================================================
# VOCAL HARMONIC FORMANT SHAPER
# =============================================================================
def _soprano_harmonics(f0, bloom):
    """Harmonic amplitudes (H1..H4) of an ethereal soprano singing 'oo' -> 'oh'.

    F1 (~580 Hz) supports a luminous fundamental across G4..A5; a narrow vocal
    F2 resonance (~1380 Hz) blooms gracefully on E5/F5/G5 swells (matching the
    radiant angelic soprano shimmer around 1.3-1.6 kHz) while a steep 5th-order
    roll-off above 2 kHz keeps the top end completely velvet-dark.
    """
    f2_c = 1310.0 + 95.0 * bloom
    f2_g = 0.45 + 1.45 * bloom
    amps = np.empty(4, np.float32)
    for k in range(1, 5):
        fk = f0 * k
        fm1 = 0.88 + 0.44 * math.exp(-0.5 * ((fk - 590.0) / 215.0) ** 2)
        fm2 = f2_g * math.exp(-0.5 * ((fk - f2_c) / 220.0) ** 2)
        roll = 1.0 / (1.0 + (fk / 2080.0) ** 5.0)
        base = (1.0, 0.24, 0.030, 0.007)[k - 1]
        if k == 2:
            a = (base * fm1 + 0.64 * fm2) * roll
            a = min(a, 1.12 * float(amps[0]))
        elif k == 1:
            a = base * fm1 * roll
        else:
            a = base * (fm1 + 0.35 * fm2) * roll
            a = min(a, 0.065 * float(amps[0]) if k == 3 else 0.016 * float(amps[0]))
        amps[k - 1] = a
    norm = math.sqrt(float(np.sum(amps * amps))) + 1e-12
    return amps / norm


def _bed_harmonics(f0):
    """Harmonic amplitudes (H1..H4) of a weightless cathedral choir hum ('oo/oh').

    Gentle chest-free attenuation below 250 Hz and warm F1 support around 470 Hz
    keep the harmony floating transparently in 300-600 Hz rather than booming.
    """
    amps = np.empty(4, np.float32)
    for k in range(1, 5):
        fk = f0 * k
        # Natural chest-free vocal taper below 250 Hz + warm F1 around 470 Hz
        r = fk / 245.0
        hp = (r ** 1.35) / math.sqrt(1.0 + (r ** 2.7))
        fm1 = 0.65 + 0.75 * math.exp(-0.5 * ((fk - 470.0) / 170.0) ** 2)
        roll = 1.0 / (1.0 + (fk / 1280.0) ** 4.0)
        base = (1.0, 0.56, 0.14, 0.035)[k - 1]
        amps[k - 1] = base * hp * fm1 * roll
    norm = math.sqrt(float(np.sum(amps * amps))) + 1e-12
    return amps / norm


# =============================================================================
# CHORAL VOICE CLUSTER (data container; rendered in one batched float32 pass)
# =============================================================================
class _ChoirVoice:
    """One sounding vocal note: lead + backing unison singers."""
    __slots__ = ("kind", "midi", "f0", "ton", "toff", "ta", "tr", "lvl", "pan",
                 "k", "ph", "f0_step", "vrate", "vph", "vdepth_rad", "am_dep",
                 "wph", "wrate", "scoop", "gl", "gr", "h_lo", "h_hi", "b_prev")

    def __init__(self, rng, kind, midi, ton, toff, ta, tr, lvl, pan, bloom=0.5):
        self.kind = kind            # "star" or "bed"
        self.midi = midi
        self.f0 = _hz(midi)
        self.ton = ton
        self.toff = toff
        self.ta = ta
        self.tr = tr
        self.lvl = lvl
        self.pan = pan
        self.b_prev = 0.0
        if kind == "star":
            k = 3                   # prominent human lead + 2 softer backing sopranos
            det_c = np.array([0.0, -8.5, 8.5]) + rng.normal(0.0, 1.6, k)
            self.vrate = np.array([rng.uniform(4.6, 5.3),
                                   rng.uniform(3.9, 4.7),
                                   rng.uniform(4.0, 4.8)], np.float32)
            vdep_c = np.array([rng.uniform(15.0, 22.0),
                               rng.uniform(10.0, 15.0),
                               rng.uniform(10.0, 15.0)], np.float32)
            self.am_dep = np.array([0.06, 0.03, 0.03], np.float32)
            # Subtle human pitch-onset settling (usually slightly under, rising smoothly to pitch)
            sign = -1.0 if rng.random() < 0.80 else 1.0
            lead_sc = sign * rng.uniform(11.0, 19.0)
            sc_c = np.array([lead_sc, rng.normal(-4.0, 5.0), rng.normal(-4.0, 5.0)], np.float32)
            self.scoop = (sc_c * (math.log(2.0) / 1200.0)).astype(np.float32)
            pans = np.clip(pan + np.array([0.0, -0.20, 0.20]), -0.82, 0.82)
            w = np.array([1.0, 0.34, 0.34], np.float32)
            self.h_lo = _soprano_harmonics(self.f0, 0.06)
            self.h_hi = _soprano_harmonics(self.f0, bloom)
        else:
            k = 2                   # airy stereo choir hum pair
            det_c = np.array([-6.5, 6.5]) + rng.normal(0.0, 1.3, k)
            self.vrate = rng.uniform(3.8, 4.6, k).astype(np.float32)
            vdep_c = rng.uniform(6.0, 10.0, k).astype(np.float32)
            self.am_dep = np.array([0.025, 0.025], np.float32)
            self.scoop = np.zeros(k, np.float32)
            pans = np.clip(pan + np.array([-0.18, 0.18]), -0.75, 0.75)
            w = np.array([1.0, 1.0], np.float32)
            self.h_lo = _bed_harmonics(self.f0)
            self.h_hi = self.h_lo
        self.k = k
        w = w / math.sqrt(float(np.sum(w * w)))
        det = 2.0 ** (det_c / 1200.0)
        self.f0_step = ((TAU * self.f0 / SR) * det).astype(np.float32)
        self.vdepth_rad = (vdep_c * (math.log(2.0) / 1200.0)).astype(np.float32)
        self.ph = rng.uniform(0.0, TAU, k)                  # float64 phase across blocks (zero drift)
        self.vph = rng.uniform(0.0, TAU, k)
        self.wph = rng.uniform(0.0, TAU, k)
        self.wrate = rng.uniform(0.18, 0.38, k)
        gl, gr = pan_gains(pans)
        self.gl = (gl * w).astype(np.float32)
        self.gr = (gr * w).astype(np.float32)


# =============================================================================
# LUMINOUS CATHEDRAL REVERB TAIL (directional early bloom + wide diffuse halo)
# =============================================================================
class _CelestialTail:
    """~7.0 s velvety low-band (< 2.6 kHz) stereo cathedral convolution tail.

    Combines a directional stereo-preserving early bloom (~0.6 s, so left/right
    mantle stars radiate from their own wing first) with a wide, decorrelated
    mono-in/stereo-out diffuse late halo (built incrementally a few partitions
    per block so start-up never stalls).  Steep damping above ~2.1 kHz keeps
    soprano swells glowing like pure liquid light without any harshness.
    """

    def __init__(self, rng, seconds=7.0, fmax=2600.0, per_block=6):
        self.K = int(seconds * SR / BLOCK)
        self.Ke = min(14, self.K)                       # ~0.6 s stereo early bloom
        self.nb = int(fmax * NFFT / SR) + 1
        self.He = np.zeros((2, self.Ke, self.nb), np.complex64)
        self.Hl = np.zeros((2, self.K, self.nb), np.complex64)
        self.fdl_s = np.zeros((2, self.Ke, self.nb), np.complex64)
        self.fdl_m = np.zeros((self.K, self.nb), np.complex64)
        self.pe = 0
        self.pl = 0
        self.prev = np.zeros((2, BLOCK))
        self.ord_e = np.arange(self.Ke)
        self.ord_l = np.arange(self.K)
        self.built = 0
        self.per_block = per_block
        self.n_early = SpectralNoise(rng)
        self.n_late = SpectralNoise(rng)
        self.n_com = SpectralNoise(rng, channels=1)
        # Balanced interaural coherence: solid warm center below ~350 Hz, lush stereo shimmer above
        kd = TAU * F_SAFE * 0.28 / 343.0
        c = np.clip(np.sin(kd) / kd, 0.0, 1.0) ** 1.15
        self.coh, self.sep = np.sqrt(c), np.sqrt(1.0 - c)
        self.edge = np.ones(BLOCK)
        self.edge[:32] = 0.5 - 0.5 * np.cos(np.pi * (np.arange(32) + 0.5) / 32)
        self.edge[-32:] = self.edge[31::-1]
        self.top = np.ones(self.nb)
        self.top[-32:] = 0.5 + 0.5 * np.cos(np.pi * np.arange(1, 33) / 33)
        f = F_SAFE
        t60 = 7.2 / (1.0 + (f / 1350.0) ** 1.15)        # ~6.8 s at 250 Hz, ~4.5 s at 1 kHz, ~2.6 s at 2 kHz
        self.decay = 10.0 ** (-3.0 * DT / t60)
        self.colour = lowpass(2180.0, 4) * highpass(160.0, 2)
        tk = (np.arange(self.K) + 0.5) * DT
        xe = np.clip((tk - 0.040) / 0.16, 0.0, 1.0)     # 40 ms pre-delay for early directional glow
        on_e = xe * xe * (3.0 - 2.0 * xe)
        xl = np.clip((tk - 0.110) / 0.34, 0.0, 1.0)     # late diffuse halo blooms smoothly behind early glow
        on_l = xl * xl * (3.0 - 2.0 * xl)
        # Fade early directional energy smoothly into the late diffuse field
        fade_e = np.clip(1.0 - (tk - 0.25) / 0.35, 0.0, 1.0)
        self.w_e = 0.55 * on_e * fade_e
        self.w_l = on_l
        i = int(600.0 * NFFT / SR)
        g2 = float(np.sum((self.colour[i] * (self.decay[i] ** np.arange(self.K)) * self.w_l) ** 2))
        self.scale = 1.0 / math.sqrt(max(g2 * float(np.mean(self.edge ** 2)) * 1.12, 1e-12))

    def _build(self, n):
        z = np.zeros((2, BLOCK))
        for _ in range(n):
            k = self.built
            if k >= self.K:
                return
            base = self.colour * (self.decay ** k) * self.scale
            if k < self.Ke and self.w_e[k] > 1e-5:
                be = self.n_early.render(base * self.w_e[k]) * self.edge
                self.He[:, k] = np.fft.rfft(np.concatenate([be, z], axis=1), axis=1)[:, :self.nb] * self.top
            ml = base * self.w_l[k]
            bl = (self.n_com.render(ml * self.coh) + self.n_late.render(ml * self.sep)) * self.edge
            self.Hl[:, k] = np.fft.rfft(np.concatenate([bl, z], axis=1), axis=1)[:, :self.nb] * self.top
            self.built += 1

    def process(self, x):
        if self.built < self.K:
            self._build(self.per_block)
        buf = np.concatenate([self.prev, x], axis=1)
        self.prev = x.copy()
        X2 = np.fft.rfft(buf, axis=1)[:, :self.nb].astype(np.complex64)
        self.pe = (self.pe + 1) % self.Ke
        self.pl = (self.pl + 1) % self.K
        self.fdl_s[:, self.pe] = X2
        self.fdl_m[self.pl] = np.float32(0.70710678) * (X2[0] + X2[1])
        Ye = np.einsum("ckf,ckf->cf", self.fdl_s[:, (self.pe - self.ord_e) % self.Ke], self.He)
        Yl = np.einsum("kf,ckf->cf", self.fdl_m[(self.pl - self.ord_l) % self.K], self.Hl)
        full = np.zeros((2, NFFT // 2 + 1), np.complex64)
        full[:, :self.nb] = Ye + Yl
        return np.fft.irfft(full, n=NFFT, axis=1)[:, BLOCK:]


# =============================================================================
# THE MANTLE DRONE (drone preset "mantle")
# =============================================================================
class Mantle:
    """Ethereal wordless choir mapped from the stars of Our Lady of Guadalupe's mantle."""

    GAIN = 0.275          # matched to stasis / halo / organ (~-20 dBFS RMS)
    DRY = 0.60            # clear floating voices inside a wide cathedral space
    TAIL = 0.74           # lush stereo celestial tail balance
    WET = 0.18            # light mixer hall send (owns its own stereo cathedral tail)
    LEVEL = 0.105         # gentle leveller above -19.6 dBFS
    KNEE, CEIL = 0.30, 0.38

    def __init__(self, rng):
        self.rng = r = np.random.default_rng(int(rng.integers(1 << 62)))
        self.t = 0.0
        self.voices = []                  # active _ChoirVoice instances
        self.q = []                       # timed actions (heap)
        self._seq = itertools.count()
        self.chord = "Am"
        self.planned_chord = "Am"         # tracks scheduled chord while laying out a phrase
        self.bed_voices = {}              # slot (0..2) -> _ChoirVoice
        self.tail = _CelestialTail(r)
        # Whispered vocal air (very quiet, formant-band shaped, tracks active soprano level)
        self.air = SpectralNoise(r)
        self.air_mag = normalize(
            bandpass(520.0, 1750.0, 2) * (0.45 + peak(680.0, 0.40, 0.7) + peak(1380.0, 0.45, 0.55)),
            0.0065,
        )
        self.air_env = Param(0.0, 0.45)
        self.lev_ms, self.lev_g = 0.0, 1.0
        self.traversal = 0
        # Begin near a real tilma constellation whose opening stars naturally love Am
        am_ok = frozenset((9, 0, 4, 11, 2))
        good_starts = [i for i in range(len(CATALOG))
                       if (CATALOG[i]["midi_x"] % 12) in am_ok
                       and (CATALOG[(i + 1) % len(CATALOG)]["midi_x"] % 12) in am_ok]
        self.star_cursor = int(r.choice(good_starts)) if good_starts else 2
        self.log = None                   # optional list for offline inspection/tests
        self._at(0.0, self._open)

    # -- scheduling & logging -------------------------------------------------
    def _at(self, t, fn, *args):
        heapq.heappush(self.q, (t, next(self._seq), fn, args))

    def _log(self, t, what):
        if self.log is not None:
            self.log.append((round(t, 2), what))

    # -- choir bed ------------------------------------------------------------
    def _set_chord(self, t, name, attack=1.9, release=2.3):
        """Crossfade the hushed choir hum to `name`, holding common tones smoothly."""
        upper, _, _ = _CHORDS[name]
        pans = (-0.30, 0.0, 0.30)
        lvls = (0.115, 0.145, 0.160)
        old_by_m = {}
        for slot in range(3):
            v = self.bed_voices.get(slot)
            if v is not None:
                old_by_m[v.midi] = v
        used = set()
        new_map = {}
        for slot, m in enumerate(upper):
            if m in old_by_m and m not in used:
                new_map[slot] = old_by_m[m]
                used.add(m)
            else:
                v = _ChoirVoice(self.rng, "bed", m, max(t, self.t), math.inf,
                                attack, release, lvls[slot], pans[slot])
                self.voices.append(v)
                new_map[slot] = v
        for m, v in old_by_m.items():
            if m not in used:
                v.toff = max(t, v.ton)
                v.tr = release
        for slot, v in new_map.items():
            self.bed_voices[slot] = v
        self.chord = name
        self._log(t, f"chord {name}")

    def _choose_chord(self, cur_chord, star_midis, anchor_midi=None, allow_same=False):
        """Pick the voice-led chord that best cradles the upcoming soprano star pitches."""
        pcs = [m % 12 for m in star_midis]
        anchor_pc = (anchor_midi % 12) if anchor_midi is not None else (pcs[0] if pcs else 9)
        cands = list(_NEXT_CHORD[cur_chord])
        if allow_same:
            cands.append(cur_chord)
        scores = []
        for name in cands:
            _, ch_pcs, weight = _CHORDS[name]
            tender = _TENDER_TENSIONS[name]
            s = math.log(weight)
            # Strongly reward chords containing the suspended landmark star as a pure triad tone
            if anchor_pc in ch_pcs:
                s += 3.2
            elif anchor_pc in tender:
                s += 0.6
            else:
                s -= 3.5
            for idx, pc in enumerate(pcs):
                imp = 1.4 if idx == 0 else (1.0 if idx == 1 else 0.65)
                if pc in ch_pcs:
                    s += 1.8 * imp
                elif pc in tender:
                    s += 0.65 * imp
                else:
                    s -= 2.0 * imp
            # Avoid harsh semitone rub against the anchor note (e.g. F5 over Em, B4 over F)
            if any((anchor_pc - cp) % 12 == 1 for cp in ch_pcs):
                s -= 3.5
            scores.append(s)
        arr = np.array(scores, float)
        arr -= arr.max()
        p = np.exp(arr * 1.15)
        p /= p.sum()
        return cands[int(self.rng.choice(len(cands), p=p))]

    # -- star traversals across the 1531 tilma --------------------------------
    def _next_star_phrase(self):
        """Select a 7..10-star sequence from the real tilma catalog along one geometric reading.

        Returns list of (midi, pan, hold_secs, gap_secs, bloom, long_star, duet_or_None).
        """
        r = self.rng
        mode = self.traversal % 5
        self.traversal += 1

        if mode == 0:
            seq = list(CATALOG)                                     # crown -> crescent moon
            pitch_key = "midi_x"
        elif mode == 1:
            seq = list(reversed(CATALOG))                           # crescent moon -> crown
            pitch_key = "midi_x"
        elif mode == 2:
            seq = sorted(CATALOG, key=lambda p: (p["x"], p["y"]))   # left -> right golden columns
            pitch_key = "midi_y"
        elif mode == 3:
            side = int(r.choice((-1, 1)))                           # northern or southern wing + flowers
            seq = [p for p in CATALOG if p["side"] in (side, 0)]
            if r.random() < 0.5:
                seq.reverse()
            pitch_key = "midi_x" if side == 1 else "midi_y"
        else:
            seq = sorted(CATALOG, key=lambda p: (-p["x"], p["y"]))  # right -> left golden columns
            pitch_key = "midi_y"

        n_take = int(r.integers(7, 11))
        start = self.star_cursor % len(seq)
        # Advance cursor by a golden-ratio fraction so successive sweeps visit fresh constellations
        self.star_cursor = (self.star_cursor + max(6, int(round(len(seq) / PHI)))) % len(seq)
        chosen = [seq[(start + i) % len(seq)] for i in range(n_take)]

        # Place 2-3 radiant suspended landmark stars inside the phrase (never back-to-back)
        events = []
        last_m = None
        since_long = 1
        for i, st in enumerate(chosen):
            m = st[pitch_key]
            if m == last_m:
                alt = st["midi_y" if pitch_key == "midi_x" else "midi_x"]
                m = alt if alt != last_m else _SOPRANO_SCALE[(_SOPRANO_SCALE.index(m) + 2) % len(_SOPRANO_SCALE)]
            last_m = m
            nxt = chosen[i + 1] if i + 1 < len(chosen) else None
            dist = math.hypot(nxt["x"] - st["x"], nxt["y"] - st["y"]) if nxt is not None else 0.24
            is_last = (i == n_take - 1)
            want_long = is_last or (since_long >= 2 and (since_long >= 3 or (dist > 0.17 and r.random() < 0.70)))
            if want_long and i > 0:
                long_star = True
                since_long = 0
            else:
                long_star = False
                since_long += 1
            if long_star:
                hold = r.uniform(3.4, 4.7)
                gap = hold * (r.uniform(0.78, 0.88) if not is_last else 0.78)
                bloom = r.uniform(0.72, 1.00)
            else:
                hold = r.uniform(1.5, 2.3)
                gap = r.uniform(0.95, 1.55)
                bloom = r.uniform(0.32, 0.65)
            # Occasional angelic two-voice duet across opposite wings at matching tilma height
            duet = None
            if long_star and st["kind"] == "star" and r.random() < 0.34:
                opp = [q for q in CATALOG if q["side"] == -st["side"] and abs(q["y"] - st["y"]) < 0.032]
                if opp:
                    q = min(opp, key=lambda c: abs(c["y"] - st["y"]))
                    dm = q[pitch_key]
                    if abs(dm - m) in (3, 4, 5, 7, 8, 9):
                        duet = (dm, q["pan"])
            events.append((m, st["pan"], hold, gap, bloom, long_star, duet))
        return events

    def _sing_star(self, t, midi, pan, hold, bloom, long_star, duet):
        r = self.rng
        ta = r.uniform(0.40, 0.65) if long_star else r.uniform(0.24, 0.44)
        tr = r.uniform(1.85, 2.50) if long_star else r.uniform(1.15, 1.65)
        # Natural soprano projection: middle-upper tessitura (D5..G5) shines warmly, low G4/A4 hushed
        if midi <= 72:
            reg = 0.84 + 0.14 * ((midi - 67) / 5.0)
        elif midi <= 79:
            reg = 0.98 + 0.08 * math.sin(math.pi * (midi - 72) / 7.0)
        else:
            reg = 0.92
        lvl = r.uniform(0.50, 0.62) * reg
        v = _ChoirVoice(r, "star", midi, max(t, self.t), t + hold, ta, tr, lvl, pan, bloom=bloom)
        self.voices.append(v)
        self._log(t, f"star midi={midi} pan={pan:+.2f} hold={hold:.1f}s")
        if duet is not None:
            dm, dpan = duet
            dreg = 0.92 if dm >= 80 else (0.86 if dm <= 69 else 1.0)
            v2 = _ChoirVoice(r, "star", dm, max(t + 0.32, self.t), t + hold + 0.2,
                             ta * 1.15, tr * 1.1, lvl * 0.54 * dreg / reg, dpan, bloom=bloom * 0.65)
            self.voices.append(v2)

    def _open(self, t):
        """Opening breath: the hushed choir blooms in Am, then the first constellation rises."""
        self._set_chord(t, "Am", attack=1.4, release=2.3)
        self.planned_chord = "Am"
        self._at(t + 0.65, self._schedule_phrase, True)

    def _schedule_phrase(self, t, is_opening=False):
        r = self.rng
        events = self._next_star_phrase()
        # Split the phrase into harmonic spans anchored on each suspended landmark star
        groups = []
        cur = []
        for ev in events:
            if ev[5] and cur:                               # start a fresh chord span on each landmark star
                groups.append(cur)
                cur = [ev]
            else:
                cur.append(ev)
        if cur:
            groups.append(cur)

        cur_t = t
        for g_idx, grp in enumerate(groups):
            star_ms = [e[0] for e in grp]
            anchor = grp[0][0] if grp[0][5] else star_ms[0]
            if is_opening and g_idx == 0:
                want = self.planned_chord                   # let opening Am hold calmly through the first motif
            else:
                want = self._choose_chord(self.planned_chord, star_ms, anchor_midi=anchor,
                                          allow_same=(g_idx == 0))
            if want != self.planned_chord:
                self._at(max(t, cur_t - 0.15), self._set_chord, want,
                         r.uniform(1.5, 2.2), r.uniform(2.0, 2.8))
                self.planned_chord = want
            for m, pan, hold, gap, bloom, long_star, duet in grp:
                self._at(cur_t, self._sing_star, m, pan, hold, bloom, long_star, duet)
                cur_t += gap

        # Quiet choral breath between constellations (final star releases cleanly across the bed)
        breath = r.uniform(1.6, 3.0)
        if r.random() < 0.45:
            rest_chord = self._choose_chord(self.planned_chord, (69, 72, 76), allow_same=False)
            self._at(cur_t + 0.4, self._set_chord, rest_chord, 2.2, 2.6)
            self.planned_chord = rest_chord
        self._at(cur_t + breath, self._schedule_phrase, False)

    # -- batched float32 vocal renderer ---------------------------------------
    def _render_voices(self, t0, t1):
        """Synthesise all active choir voices in a single vectorised float32 pass."""
        live = []
        active = []
        envs = []
        b0s = []
        b1s = []
        air_acc = 0.0
        tt32 = _TT32
        for v in self.voices:
            if v.toff < t0 and (t0 - v.toff) > 7.5 * v.tr:
                continue
            live.append(v)
            if v.ton >= t1:
                continue
            dt_on = np.float32(t0 - v.ton) + tt32
            xa = np.clip(dt_on / np.float32(v.ta), np.float32(0.0), np.float32(1.0))
            env = xa * xa * (np.float32(3.0) - np.float32(2.0) * xa)
            if v.kind == "star" and math.isfinite(v.toff):
                dur = np.float32(max(0.5, v.toff - v.ton))
                u = np.clip(dt_on / dur, np.float32(0.0), np.float32(1.0))
                env *= np.float32(0.76) + np.float32(0.24) * np.sin(np.float32(math.pi) * u)
            rel_end = t1 - v.toff
            if rel_end > 0.0:
                rel = np.maximum(np.float32(t0 - v.toff) + tt32, np.float32(0.0)) / np.float32(v.tr)
                env *= np.exp(-rel)
                if rel_end > 7.0 * v.tr:
                    # Smooth final taper to literal zero between 7.0*tr and 7.5*tr (-65 dB)
                    env *= np.clip((np.float32(7.5) - rel) * np.float32(2.0), np.float32(0.0), np.float32(1.0))
            m_env = float(env.mean())
            if m_env < 1e-6 and float(env.max()) < 1e-6:
                continue
            active.append(v)
            envs.append(env * np.float32(v.lvl))
            if v.kind == "star":
                b1 = min(1.0, max(0.0, (float(env[-1]) - 0.10) / 0.90))
                b0s.append(v.b_prev)
                b1s.append(b1)
                v.b_prev = b1
                # Subtle extra vocal breathiness on onset attack
                atk_air = 0.55 if (t0 - v.ton) < v.ta else 0.0
                air_acc += m_env + atk_air
            else:
                b0s.append(0.0)
                b1s.append(0.0)
                air_acc += m_env * 0.15
        self.voices = live

        dry = np.zeros((2, BLOCK))
        if not active:
            return dry, air_acc

        ns = sum(v.k for v in active)
        ph0 = np.empty(ns, np.float32)
        f0_step = np.empty(ns, np.float32)
        vph = np.empty(ns, np.float32)
        vrate = np.empty(ns, np.float32)
        vdep = np.empty(ns, np.float32)
        am_dep = np.empty(ns, np.float32)
        vin0 = np.empty(ns, np.float32)
        vin1 = np.empty(ns, np.float32)
        w0 = np.empty(ns, np.float32)
        w1 = np.empty(ns, np.float32)
        sc0 = np.empty(ns, np.float32)
        h_a = np.empty((ns, 4), np.float32)
        h_d = np.empty((ns, 4), np.float32)
        gl = np.empty(ns, np.float32)
        gr = np.empty(ns, np.float32)
        env_s = np.empty((ns, BLOCK), np.float32)

        idx = 0
        for v, ev, b0, b1 in zip(active, envs, b0s, b1s):
            k = v.k
            sl = slice(idx, idx + k)
            ph0[sl] = v.ph.astype(np.float32)
            f0_step[sl] = v.f0_step
            vph[sl] = v.vph.astype(np.float32)
            vrate[sl] = v.vrate
            vdep[sl] = v.vdepth_rad
            am_dep[sl] = v.am_dep
            age0 = max(0.0, t0 - v.ton)
            age1 = max(0.0, t1 - v.ton)
            vin0[sl] = 1.0 - math.exp(-age0 / 0.62)
            vin1[sl] = 1.0 - math.exp(-age1 / 0.62)
            w_end = v.wph + TAU * v.wrate * DT
            w0[sl] = (0.0020 * np.sin(v.wph)).astype(np.float32)
            w1[sl] = (0.0020 * np.sin(w_end)).astype(np.float32)
            v.wph = w_end % TAU
            v.vph = (v.vph + TAU * v.vrate.astype(np.float64) * DT) % TAU
            sc0[sl] = v.scoop * math.exp(-age0 / 0.19) if age0 < 1.5 else 0.0
            hs = v.h_lo * (1.0 - b0) + v.h_hi * b0
            he = v.h_lo * (1.0 - b1) + v.h_hi * b1
            h_a[sl] = hs
            h_d[sl] = he - hs
            gl[sl] = v.gl
            gr[sl] = v.gr
            env_s[sl] = ev
            idx += k

        vin = vin0[:, None] + (vin1 - vin0)[:, None] * _RAMP32[None, :]
        w_mod = w0[:, None] + (w1 - w0)[:, None] * _RAMP32[None, :]
        vib_s = np.sin(vph[:, None] + (np.float32(TAU) * vrate)[:, None] * _TT32[None, :])
        pitch_mod = (np.float32(1.0)
                     + vdep[:, None] * vin * vib_s
                     + w_mod
                     + sc0[:, None] * _EXP_SCOOP32[None, :])
        inc = f0_step[:, None] * pitch_mod
        ph_off = np.cumsum(inc, axis=1)

        # Keep master oscillator phase in float64 across blocks so tuning never drifts
        idx = 0
        for v in active:
            v.ph = (v.ph + ph_off[idx:idx + v.k, -1].astype(np.float64)) % TAU
            idx += v.k

        ph = ph0[:, None] + ph_off
        s1 = np.sin(ph)
        c1 = np.cos(ph)
        s1sq = s1 * s1
        s2 = np.float32(2.0) * s1 * c1
        c2 = np.float32(1.0) - np.float32(2.0) * s1sq
        s3 = s1 * (np.float32(3.0) - np.float32(4.0) * s1sq)
        s4 = np.float32(2.0) * s2 * c2

        # Sample-continuous vowel bloom across the block, factored to minimise temporary arrays
        sig = h_a[:, 0:1] * s1
        sig += h_a[:, 1:2] * s2
        sig += h_a[:, 2:3] * s3
        sig += h_a[:, 3:4] * s4
        delta = h_d[:, 0:1] * s1
        delta += h_d[:, 1:2] * s2
        delta += h_d[:, 2:3] * s3
        delta += h_d[:, 3:4] * s4
        delta *= _RAMP32[None, :]
        sig += delta
        env_s *= np.float32(1.0) + am_dep[:, None] * vin * vib_s
        sig *= env_s
        dry[0] = (gl @ sig).astype(np.float64)
        dry[1] = (gr @ sig).astype(np.float64)
        return dry, air_acc

    # -- render ---------------------------------------------------------------
    def render(self):
        t0 = self.t
        t1 = t0 + DT
        while self.q and self.q[0][0] < t1:
            ta, _, fn, args = heapq.heappop(self.q)
            fn(max(ta, t0), *args)
        if not self.q:                                  # never fall silent
            self._at(t1 + 1.0, self._schedule_phrase, False)

        dry, air_acc = self._render_voices(t0, t1)
        self.air_env.set(min(1.6, air_acc))
        dry += self.air.render(self.air_mag) * self.air_env.ramp()

        out = dry * self.DRY + self.tail.process(dry) * self.TAIL
        out *= self.GAIN
        self.t = t1

        # Gentle leveller (1.5 s detector, 1.0 s gain) + transparent soft knee
        self.lev_ms += (float(np.mean(out * out)) - self.lev_ms) * (1.0 - math.exp(-DT / 1.5))
        over = 10.0 * math.log10(max(self.lev_ms, 1e-12) / self.LEVEL ** 2)
        g = 10.0 ** (-max(over, 0.0) * (2.0 / 3.0) / 20.0)
        g = self.lev_g + (g - self.lev_g) * (1.0 - math.exp(-DT / 1.0))
        out *= self.lev_g + (g - self.lev_g) * _RAMP
        self.lev_g = g

        a = np.abs(out)
        ov = a > self.KNEE
        if ov.any():
            k, c = self.KNEE, self.CEIL
            out[ov] = np.sign(out[ov]) * (k + (c - k) * np.tanh((a[ov] - k) / (c - k)))
        return out
