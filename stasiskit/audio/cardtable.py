# SPDX-License-Identifier: AGPL-3.0-or-later
"""Card table: the hearth of the Arcane Archive, and the small sounds of a booster being opened on it.

The room is the "fire" scene ambience itself (the same Fire source with the same preset, at the same level,
fed from the same random numbers: without events this ambience is that hearth, sample for sample).  On top
of it the view asks for one-shots, each modelled on what makes the sound rather than on a recording:

* film.  A crumpled or tearing sheet of thin metallised film gives off discrete snaps: each is a patch of
  the sheet buckling or a bit of the seal letting go, a click of well under a millisecond coloured by the
  bending resonances of the patch (a few kHz), and their sizes are heavy-tailed (crackling noise: many
  tiny ones, now and then a larger one).  A snap here is two damped modes with a smooth onset of three
  quarters of a cycle.  "tear" is a train of ticks from the crimp (stiffer, 2.3-3.6 kHz) and the film
  (3.8-6.2 kHz) whose rate swells and ebbs with two to four pulls of the fingers, 5-10 a second in the
  ebbs and 35-60 in the swells, always irregular (a Poisson train: never a zip) and never fused into noise
  (never a rip), over a quieter crackle of the wrapper being deformed.  "crinkle" is the crackle alone.
* card stock.  Paper sliding on paper or felt is stick-slip noise; a card is small and well damped, so its
  bending modes overlap into a smooth band between about 1.5 and 7 kHz with a few broad humps (each card
  and stroke its own), brighter while the card moves fast and falling as it slows: "slide".  A card
  landing flat squeezes out its cushion of air (a damped thump at 150-400 Hz whose pitch sinks a little),
  its face slaps the table (a short burst of band noise) and an edge touches first (a tiny bright tick):
  "flip", after the faint whiff of air the turning card pushes aside; "place" is the same landing from a
  finger's height, softer and duller.  "riffle" is a stack being squared: 6-14 edge ticks (a papery
  2.3-3.9 kHz with the knock of the stack under it), a little faster or slower as they go.
* "shimmer": a glint for a rare card: two or three high partials a fifth, a fourth or an octave apart,
  each doubled a hertz away so that it shimmers, swelling over a third of a second and dying over three.
  It has no onset to speak of and stays 12 dB and more under the bed, a few dB over what the hearth leaves
  audible at 2-3 kHz; set SHIMMER = False to mute it (the event is then accepted and plays nothing).

Events (arguments are clamped; unknown kinds, names and arguments are ignored; nothing raises):
    event("card", kind="tear" | "crinkle" | "slide" | "flip" | "place" | "riffle" | "shimmer",
          pan=-1..1, vel=0..1, dur=seconds)
`dur` is optional (tear 1.2-2.5 s, crinkle 0.3-0.9, slide 0.15-0.5, riffle 0.4-0.9; otherwise drawn from
that range).  A harder touch (vel) is louder (as vel^1.5) and a little brighter.  It is all quiet.  At
vel = 1 a slide reaches about 5 dB (A-weighted, over 50 ms) above the hearth's short-term level.  The pats
and the ticks are over in milliseconds and are bounded by their peaks instead (0.2-0.3 at vel = 1, under
the fire's own crackle): over 50 ms that leaves them 1-8 dB under the bed, over 10 ms from level with it
to 4 dB above, and in their own third-octave band they stand 20 dB and more over the hearth while they
last.  At vel 0.4-0.7 everything sits at or under the bed and can still be heard (10-20 dB over the hearth
in its band).  A second "tear" while one sounds is ignored, and so is a second "shimmer" (two glints of
unrelated pitch would clash); at most six one-shots sound at once and four start per block, and a sound
that starts while others are sounding is 2.5 dB softer for each of them.
"""

import copy
import math

import numpy as np

from .dsp import BLOCK, SR, TAU, GrainBus, pan_gains

DT = BLOCK / SR
_T = np.arange(int(0.05 * SR)) / SR                    # time axis of the longest tick
_TB = np.arange(BLOCK) / SR                            # ... and of a block
_FALL = 0.5 + 0.5 * np.cos(np.pi * (np.arange(24) + 0.5) / 24)
_F = {}                                                # FFT size -> (frequencies, their log2)


def _num(v, lo, hi, default):
    """Event argument -> float in [lo, hi]; anything odd (None, text, NaN, inf, arrays) gives `default`."""
    try:
        x = float(v)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(x):
        return default
    return min(max(x, lo), hi)


def _side_rng(rng):
    """A generator for the one-shots that takes nothing from `rng`: the hearth must get every number it
    would get as the plain "fire" ambience (the seed is what a copy of rng would have drawn next)."""
    try:
        return np.random.default_rng(int(copy.deepcopy(rng).integers(1 << 62)))
    except Exception:                                  # not a numpy Generator: any seed will do
        return np.random.default_rng()


def _freqs(nf):
    f = _F.get(nf)
    if f is None:
        fr = np.maximum(np.fft.rfftfreq(nf, 1.0 / SR), 1.0)
        f = _F[nf] = (fr, np.log2(fr))
    return f


def _band(f, lo, hi, order=2):
    """Magnitude of a soft band-pass lo..hi: Butterworth-like skirts of `order` below and twice as steep
    above, where nothing may hiss (whole powers only: this runs per sound)."""
    a, b = np.square(f / lo), np.square(np.square(f / hi))
    if order == 2:
        a, b = a * a, b * b
    return np.sqrt(a / ((1.0 + a) * (1.0 + b)))


def _noise(r, n, *shapes):
    """n samples of noise through each magnitude shape(f, log2 f) (all from the same white spectrum, so a
    crossfade between them is a filter that moves); the first has unit rms, the others keep their ratio."""
    nf = 2048
    while nf < n:
        nf <<= 1
    f, lf = _freqs(nf)
    w = r.standard_normal(nf // 2 + 1) + 1j * r.standard_normal(nf // 2 + 1)
    out = [np.fft.irfft(w * s(f, lf), nf)[:n] for s in shapes]
    k = 1.0 / (math.sqrt(float(np.square(out[0]).sum()) / n) + 1e-12)
    return [x * k for x in out]


def _edges(n, attack, release):
    """Envelope of n samples with a raised-cosine fade-in and fade-out (seconds): starts and ends at zero
    with zero slope, so a one-shot can never click."""
    env = np.ones(n)
    a = max(2, min(int(attack * SR), n // 2))
    r = max(2, min(int(release * SR), n - a))
    env[:a] = 0.5 - 0.5 * np.cos(np.pi * np.arange(a) / a)
    env[n - r:] = 0.5 + 0.5 * np.cos(np.pi * (np.arange(r) + 1) / r)
    return env


def _smooth(r, n, rate):
    """Smooth random signal of n samples, about unit variance, wandering at about `rate` Hz."""
    k = max(4, int(n * rate * 2.0 / SR) + 3)
    v = r.standard_normal(k)
    x = np.arange(n) * ((k - 1.0) / n)
    i = x.astype(np.int64)
    u = x - i
    return v[i] + (v[i + 1] - v[i]) * (u * u * (3.0 - 2.0 * u))


def _heavy(r, n, alpha, cap):
    """n sizes in (1 / cap, 1] with a power-law tail: most near the bottom, a few at the top."""
    return np.minimum(1.0 + r.pareto(alpha, n), cap) / cap


def _pulls(r, k):
    """How hard the film is being worked over the course of a sound: a low floor with k smooth surges, zero
    at both ends.  Returns (x in 0..1, activity 0..1, the window that takes both ends to zero)."""
    x = np.linspace(0.0, 1.0, 256)
    s = np.full(256, 0.14)
    for c in r.uniform(0.12, 0.88, k):
        s += r.uniform(0.5, 1.0) * np.exp(-0.5 * np.square((x - c) / r.uniform(0.09, 0.2)))
    e = np.clip(x / 0.08, 0.0, 1.0) * np.clip((1.0 - x) / 0.12, 0.0, 1.0)
    e = e * e * (3.0 - 2.0 * e)
    s *= e
    return x, s / s.max(), e


def _spread(r, x, dens, rate, dur):
    """Times (0..1, sorted) of a Poisson train whose rate follows dens(x) and peaks at `rate` a second."""
    cdf = np.cumsum(dens)
    n = int(r.poisson(rate * dur * float(dens.mean())))
    return np.interp(np.sort(r.random(n)), cdf / cdf[-1], x)


def _thump(f0, tau, rise):
    """The air cushion under a landing card: a damped tone whose pitch sinks a little.  Unit peak (about)."""
    n = int(min(7.0 * tau, 0.16) * SR)
    t = np.arange(n) / SR
    d = np.exp(t * (-1.0 / tau))
    g = np.sin(np.cumsum(f0 * (0.88 + 0.12 * d)) * (TAU / SR)) * d
    k = max(8, int(rise * SR))
    g[:k] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(k) / k)
    g[-24:] *= _FALL
    return g


def _snap(r, f, tau, a2=0.35):
    """One tick of card stock: two damped modes, a smooth onset of three quarters of a cycle."""
    n = int(6.5 * tau * SR) + 24
    t = _T[:n]
    g = np.sin(TAU * f * t + r.uniform(0, TAU)) * np.exp(t * (-1.0 / tau))
    g += a2 * np.sin(TAU * min(f * r.uniform(1.5, 2.0), 8000.0) * t) * np.exp(t * (-1.7 / tau))
    k = max(4, int(0.75 * SR / f))
    g[:k] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(k) / k)
    g[-24:] *= _FALL
    return g


class CardTable:
    """A quiet card table at night: the hearth, and the one-shots of a pack being opened (event "card").

    Same interface as sources.Source (it cannot subclass it: sources.py imports this module)."""

    key = "cardtable"
    label = "CARD TABLE"
    presets = None
    wet = 0.1
    gain = 1.0
    SHIMMER = True
    GLINT = 4.2           # seconds a shimmer lasts
    MAX = 6               # one-shots sounding at once
    # amplitude at vel = 1: the peak of the largest tick, the rms of a slide, the thump of a pat, the first
    # partial of a shimmer (tests/audio_cardtable_check.py prints what that is against the hearth)
    LEVEL = {"tear": 0.32, "crinkle": 0.32, "slide": 0.066, "flip": 0.15, "place": 0.14, "riffle": 0.24,
             "shimmer": 0.010}
    DUR = {"tear": (1.2, 2.5), "crinkle": (0.3, 0.9), "slide": (0.15, 0.5), "riffle": (0.4, 0.9)}

    def __init__(self, rng):
        from . import sources                          # (here, not above: sources.py imports this module)
        self.erng = _side_rng(rng)                     # before the hearth takes anything from rng
        cls, preset = sources.AMBIENCE_MAP.get("fire", (sources.Fire, "hearth"))
        self.fire = cls(rng)
        if preset:
            self.fire.set_preset(preset)
        self.rng = rng
        self.preset = None
        self.t = 0.0
        self.bus = GrainBus(5.0)
        self.hold = 0.0                                # the bus is empty from this time on
        self.trains = []                               # tick trains still running (at most MAX)
        self.glints = []                               # shimmers still sounding
        self.busy = []                                 # end times of the one-shots now sounding
        self.until = {"tear": -1.0, "shimmer": -1.0}   # one of each at a time: when the current one ends
        self.n_ev = 0

    def set_preset(self, name, instant=False):
        pass

    # -- events -----------------------------------------------------------------
    def event(self, name, kind=None, pan=0.0, vel=0.6, dur=None, **kw):
        """("card", kind=..., pan=-1..1, vel=0..1[, dur=seconds]); anything else is ignored."""
        if not isinstance(name, str) or name != "card" or not isinstance(kind, str):
            return
        kind = kind.strip().lower()
        if kind not in self.LEVEL or self.n_ev >= 4:
            return
        pan = _num(pan, -1.0, 1.0, 0.0) * 0.8
        vel = _num(vel, 0.0, 1.0, 0.6)
        t = self.t
        self.busy = [b for b in self.busy if b > t]
        if vel <= 0.0 or len(self.busy) >= self.MAX or t < self.until.get(kind, -1.0):
            return
        self.n_ev += 1
        r = self.erng
        lo, hi = self.DUR.get(kind, (0.0, 0.0))
        dur = _num(dur, lo, hi, r.uniform(lo + 0.15 * (hi - lo), hi - 0.1 * (hi - lo)))
        # (what starts while other things sound is a little softer: a busy table must not grow loud)
        amp = self.LEVEL[kind] * vel ** 1.5 * 0.75 ** (len(self.busy) - len(self.glints))
        end = getattr(self, "_" + kind)(r, pan, amp, 0.55 + 0.45 * vel, dur)
        self.busy.append(end)
        if kind in self.until:
            self.until[kind] = end

    def _add(self, g, off, pan=0.0, itd=0.0):
        """Mix a grain in `off` samples from now; returns the time at which it has ended."""
        self.bus.add(g, off, 1.0, pan, itd=itd)
        end = self.t + (off + g.shape[-1]) / SR
        self.hold = max(self.hold, end + 2.0 * DT)
        return end

    def _train(self, t, dur, a, f1, tau1, f2, tau2, a2, pan):
        """Start a train of ticks (arrays, one entry per tick), spread so that the first sounds now and the
        last `dur` seconds from now."""
        o = np.argsort(t)
        if len(t) > 1:
            t = (t - t[o[0]]) * (dur / max(float(t[o[-1]] - t[o[0]]), 1e-6))
        tr = dict(t=self.t + t[o], a=a[o], f1=f1[o], tau1=tau1[o], f2=f2[o], tau2=tau2[o], a2=a2[o],
                  pan=np.clip(pan[o], -0.95, 0.95), i=0,
                  n=int(6.5 * max(float(tau1.max(initial=1e-4)), float(tau2.max(initial=1e-4))) * SR) + 24)
        self.trains.append(tr)
        return float(tr["t"][-1]) + tr["n"] / SR if len(t) else self.t

    # -- film -------------------------------------------------------------------
    def _film(self, r, n, lo, hi, tau_lo, tau_hi, bright):
        """Colours of n snaps of film whose main mode lies in lo..hi Hz: (f1, tau1, f2, tau2, a2)."""
        f1 = r.uniform(lo, hi, n)
        tau1 = r.uniform(tau_lo, tau_hi, n)
        return f1, tau1, np.minimum(f1 * r.uniform(1.35, 1.9, n), 8000.0), tau1 * 0.6, r.uniform(0.2, 0.5, n) * bright

    @staticmethod
    def _taper(xt, x, e):
        """The first and the last snaps of a train are the smallest: it begins and ends softly."""
        return 0.35 + 0.65 * np.interp(xt, x, e)

    def _tear(self, r, pan, amp, bright, dur):
        x, s, e = _pulls(r, int(r.integers(2, 5)))
        # the crimp letting go, tick by tick ...
        xt = _spread(r, x, s, r.uniform(34.0, 58.0), dur)
        n = len(xt)
        crimp = r.random(n) < 0.6
        f1, tau1, f2, tau2, a2 = self._film(r, n, 3800.0, 6200.0, 0.00035, 0.0007, bright)
        f1 = np.where(crimp, r.uniform(2300.0, 3600.0, n), f1)
        tau1 = np.where(crimp, r.uniform(0.0006, 0.0012, n), tau1)
        a = amp * _heavy(r, n, 1.7, 6.0) * (0.55 + 0.45 * np.interp(xt, x, s)) * self._taper(xt, x, e)
        p = pan + r.normal(0.0, 0.04, n)
        # ... over the crackle of the wrapper in the fingers
        xc = _spread(r, x, 0.3 * e + 0.7 * s, r.uniform(90.0, 150.0), dur)
        m = len(xc)
        c1, ct1, c2, ct2, ca2 = self._film(r, m, 4000.0, 6500.0, 0.0002, 0.0004, bright)
        ca = amp * 0.24 * _heavy(r, m, 1.5, 8.0) * (0.5 + 0.5 * np.interp(xc, x, s)) * self._taper(xc, x, e)
        cat = np.concatenate
        return self._train(cat([xt, xc]), dur, cat([a, ca]), cat([f1, c1]), cat([tau1, ct1]), cat([f2, c2]),
                           cat([tau2, ct2]), cat([a2, ca2]), cat([p, pan + r.normal(0.0, 0.1, m)]))

    def _crinkle(self, r, pan, amp, bright, dur):
        x, s, e = _pulls(r, int(r.integers(1, 3)))
        xt = _spread(r, x, s, r.uniform(150.0, 260.0), dur)
        n = len(xt)
        f1, tau1, f2, tau2, a2 = self._film(r, n, 3000.0, 6200.0, 0.0003, 0.0006, bright)
        a = amp * _heavy(r, n, 1.5, 8.0) * (0.4 + 0.6 * np.interp(xt, x, s)) * self._taper(xt, x, e)
        drift = r.uniform(-0.2, 0.2)                   # the wrapper is moved aside
        return self._train(xt, dur, a, f1, tau1, f2, tau2, a2, pan + drift * xt + r.normal(0.0, 0.08, n))

    # -- card stock -------------------------------------------------------------
    def _riffle(self, r, pan, amp, bright, dur):
        n = int(r.integers(6, 15))
        gaps = r.uniform(0.96, 1.04) ** np.arange(n) * r.uniform(0.86, 1.14, n)       # a little faster or slower
        t = np.cumsum(gaps)
        x = np.arange(n) / (n - 1.0)
        a = amp * r.uniform(0.55, 1.0, n) * (1.0 + r.uniform(-0.35, 0.35) * (x - 0.5))
        f1 = r.uniform(2300.0, 3900.0) * r.uniform(0.93, 1.07, n)
        knock = r.uniform(380.0, 680.0) * r.uniform(0.96, 1.04, n)
        return self._train(t, dur, a, f1, r.uniform(0.0005, 0.001, n), knock, r.uniform(0.0025, 0.004, n),
                           r.uniform(0.3, 0.5, n) * (1.3 - 0.5 * bright), pan + r.normal(0.0, 0.05, n))

    def _slide(self, r, pan, amp, bright, dur):
        n = int(dur * SR)
        lo, hi = r.uniform(1500.0, 2100.0), r.uniform(6000.0, 7500.0) * (0.6 + 0.4 * bright)
        end = hi * r.uniform(0.58, 0.74)               # the band falls as the card slows
        humps = [(math.log2(r.uniform(2200.0, 5200.0)), r.uniform(0.4, 1.0)) for _ in range(2)]

        def colour(top):
            def shape(f, lf):
                m = _band(f, lo, top)
                for c, g in humps:                     # this card's own broad resonances
                    m = m * (1.0 + g * np.exp(-0.5 * np.square((lf - c) / 0.3)))
                return m
            return shape
        fast, slow = _noise(r, n, colour(hi), colour(end))
        x = np.arange(n) / n
        u = x * x * (3.0 - 2.0 * x)
        g = fast + (slow - fast) * u
        g *= _edges(n, min(r.uniform(0.035, 0.07), 0.3 * dur), r.uniform(0.3, 0.5) * dur)
        g *= 0.8 + 0.2 * np.sin(np.pi * x)
        g *= np.clip(1.0 + 0.2 * _smooth(r, n, r.uniform(35.0, 80.0)), 0.4, 1.5) * amp      # the grain of the paper
        (l0, r0), (l1, r1) = pan_gains(pan), pan_gains(min(max(pan + r.uniform(-0.15, 0.15), -0.95), 0.95))
        return self._add(np.stack([g * (l0 + (l1 - l0) * x), g * (r0 + (r1 - r0) * x)]), int(r.integers(0, 64)))

    def _pat(self, r, amp, f0, tau, top, slap, tick, rise):
        """A card landing: the thump of its air cushion, the slap of its face, an edge touching first."""
        g = np.zeros(int(0.2 * SR))
        o = int(r.uniform(0.001, 0.004) * SR)          # the edge is there a moment before the face
        th = _thump(f0, tau, rise)
        g[o:o + len(th)] += th
        n = int(0.09 * SR)
        t = np.arange(n) / SR
        lo = r.uniform(380.0, 560.0)
        ns = _noise(r, n, lambda f, lf: _band(f, lo, top))[0]
        g[o:o + n] += slap * ns * _edges(n, rise, 0.02) * np.exp(t * (-1.0 / r.uniform(0.009, 0.016)))
        if tick:
            sn = _snap(r, r.uniform(2800.0, 5200.0), r.uniform(0.0004, 0.0009))
            g[:len(sn)] += tick * sn
        if r.random() < 0.55:                          # the far edge settles a moment later
            o2 = o + int(r.uniform(0.025, 0.06) * SR)
            th = _thump(f0 * r.uniform(1.05, 1.3), tau * 0.7, rise)
            g[o2:o2 + len(th)] += r.uniform(0.2, 0.4) * th
        return g * amp

    def _flip(self, r, pan, amp, bright, dur):
        n = int(r.uniform(0.13, 0.22) * SR)            # the whiff of the card turning through the air
        x = np.arange(n) / n
        air = _noise(r, n, lambda f, lf: _band(f, 280.0, 2300.0, 1))[0]
        air *= np.square(np.sin(0.5 * np.pi * np.minimum(x / 0.86, 1.0))) * np.clip((1.0 - x) / 0.14, 0.0, 1.0) ** 2
        off = int(r.integers(0, 64))
        self._add(air * (amp * 0.11), off, pan * 0.7)
        pat = self._pat(r, amp, r.uniform(150.0, 400.0), r.uniform(0.012, 0.022), r.uniform(2600.0, 4200.0) * bright,
                        r.uniform(0.5, 0.8), r.uniform(0.25, 0.4) * bright, r.uniform(0.0025, 0.004))
        return self._add(pat, off + n - int(0.01 * SR), pan, 0.0005 * abs(pan))

    def _place(self, r, pan, amp, bright, dur):
        pat = self._pat(r, amp, r.uniform(140.0, 250.0), r.uniform(0.014, 0.024), r.uniform(1700.0, 2500.0) * bright,
                        r.uniform(0.5, 0.7), 0.0, r.uniform(0.004, 0.006))
        return self._add(pat, int(r.integers(0, 64)), pan, 0.0005 * abs(pan))

    def _shimmer(self, r, pan, amp, bright, dur):
        """Partials (each with a twin a hertz away: it shimmers), rendered block by block in _glint."""
        if not self.SHIMMER:
            return self.t
        f0 = math.exp(r.uniform(math.log(1850.0), math.log(2500.0)))
        ratios = ((1.0, 1.5), (1.0, 1.5, 2.0), (1.0, 4.0 / 3.0, 2.0), (1.0, 2.0, 3.0))[int(r.integers(4))]
        rows = []
        for i, q in enumerate(ratios):
            f = f0 * q * r.uniform(0.997, 1.003)
            ta, tau = r.uniform(0.25, 0.45) / (1.0 + 0.3 * i), r.uniform(0.9, 1.3) / (1.0 + 0.5 * i)
            top = (2.0 * tau / (2.0 * tau + ta)) ** 2 * (ta / (2.0 * tau + ta)) ** (ta / tau)   # of the envelope
            a = amp * r.uniform(0.8, 1.0) / ((1.0 + i) ** 1.2 * top)
            side = 0.3 * (1.0 if i % 2 else -1.0)
            rows += [(f, a, ta, tau, pan + side), (f + r.uniform(0.5, 1.3), 0.6 * a, ta, tau, pan - side)]
        f, a, ta, tau, pp = (np.array(c)[:, None] for c in zip(*rows))
        gl, gr = pan_gains(np.clip(pp[:, 0], -0.95, 0.95))
        self.glints.append(dict(t0=self.t, f=f, a=a, ta=ta, tau=tau, gl=gl, gr=gr,
                                ph=r.uniform(0, TAU, (len(rows), 1))))
        return self.t + self.GLINT

    def _glint(self, g, t):
        """One block of a shimmer: every partial swells without an onset, dies away and is faded out."""
        x = (t - g["t0"]) + _TB
        env = np.square(1.0 - np.exp(x * (-1.0 / g["ta"]))) * np.exp(x * (-1.0 / g["tau"])) * g["a"]
        env *= 0.5 + 0.5 * np.cos(np.pi * np.clip((x - (self.GLINT - 0.8)) / 0.8, 0.0, 1.0))
        s = np.sin(g["ph"] + (TAU * g["f"]) * x) * env
        return np.stack([g["gl"] @ s, g["gr"] @ s])

    # -- render -----------------------------------------------------------------
    def _ticks(self, tr, t):
        """Synthesise the ticks of one train that start within this block (all of them at once)."""
        i = tr["i"]
        j = int(np.searchsorted(tr["t"], t + DT))
        tr["i"] = j
        if j <= i:
            return
        r, n = self.erng, tr["n"]
        tt = _T[:n]
        s = slice(i, j)
        f1 = tr["f1"][s, None]
        g = np.sin((TAU * f1) * tt + r.uniform(0, TAU, (j - i, 1))) * np.exp(tt * (-1.0 / tr["tau1"][s, None]))
        g += tr["a2"][s, None] * np.sin((TAU * tr["f2"][s, None]) * tt) * np.exp(tt * (-1.0 / tr["tau2"][s, None]))
        on = np.minimum(tt * (f1 * (1.0 / 0.75)), 1.0)                    # three quarters of a cycle
        g *= 0.5 - 0.5 * np.cos(np.pi * on)
        g[:, -24:] *= _FALL
        g *= tr["a"][s, None] / np.abs(g).max(axis=1, keepdims=True)      # no tick peaks higher than its size
        gl, gr = pan_gains(tr["pan"][s])
        buf = np.zeros((2, BLOCK + n))
        off = np.clip(((tr["t"][s] - t) * SR).astype(np.int64), 0, BLOCK - 1)
        for k, o in enumerate(off.tolist()):
            buf[0, o:o + n] += g[k] * gl[k]
            buf[1, o:o + n] += g[k] * gr[k]
        self._add(buf, 0)

    def render(self):
        out = self.fire.render()                       # untouched while the table is still: the hearth itself
        t = self.t
        if self.trains:
            for tr in self.trains:
                self._ticks(tr, t)
            self.trains = [tr for tr in self.trains if tr["i"] < len(tr["t"])]
        if t < self.hold:
            out = out + self.bus.pull()
        if self.glints:
            for g in self.glints:
                out = out + self._glint(g, t)
            self.glints = [g for g in self.glints if t + DT - g["t0"] < self.GLINT]
        self.n_ev = 0
        self.t = t + DT
        return out
