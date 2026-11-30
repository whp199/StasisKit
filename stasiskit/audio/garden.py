# SPDX-License-Identifier: AGPL-3.0-or-later
"""Garden sound: running water (the "stream" mixer layer) and the NIGHT GARDEN scene ambience.

Water.  Running water is the sound of air: thousands of entrained bubbles, each ringing for a moment at
its Minnaert resonance (about 3.26 m*Hz / radius: a 5 mm bubble sings at 650 Hz, a 0.5 mm one at 6.5 kHz).
A bubble here is a sinusoid with a fast, smooth onset (a cycle and a half), the exponential decay that
radiation, heat and viscosity give a real one (d = 0.043 f + 0.0014 f^1.5 per second, van den Doel 2005:
12 ms at 1 kHz, 5 ms at 2 kHz, 2 ms at 4 kHz) and an upward drift of a few percent at most while it can be
heard: a plink of nearly constant pitch, never a sweep.  There are three layers:

* small bubbles, hundreds to two thousand a second.  Their count rises with pitch up to the Hinze scale and
  falls beyond it while their amplitude falls as 1/f (many small and quiet, few large), which puts the energy
  between a few hundred Hz and 3 kHz and rolls the highs off at about 6 and then 12 dB per octave.  They come
  in short runs of related pitches from a handful of spots spread across the stereo field (a bubble on one
  side also reaches the far ear a little later, as with spaced microphones), each spot busier or calmer and
  leaning to larger or smaller bubbles for a while.  Most are faint; a few stand out.
* glugs: now and then a cavity lets go a short run of larger bubbles whose pitch climbs or sinks a little.
* a quiet wash below about 1 kHz, where the very many bubbles nobody can tell apart blur into turbulence.

Bubbles are read from a bank of grains (one per 20 cents) that is built on demand and renewed all the time,
so two thousand a second cost a few slice additions each and nothing ever repeats.  The kinds of water
("brook", "trickle", "river", and the garden's "rill") are rows of numbers; Water glides from one row to
another, so changing the preset swells or thins the stream instead of cutting it.

Night garden.  The ambience of the hydroponics dome at night, as quiet slow layers:

* air: the dome's low breath (soft noise below 250 Hz with a warm resonance wandering around 70 Hz, never a
  steady pitch that could clash with the drone) and, now and then, a breeze passing through leaves: a hush
  of band noise that brightens as it swells, and the rustle in it, touches of leaf on leaf (bursts of band
  noise a few milliseconds long, more of them the stronger the gust); it drifts across, dies away, stops;
* a small rill off to one side (the water above, sparser, darker and narrower);
* a far chorus of crickets: each is one cached chirp of a few tone pulses smeared by distance, and their
  chirp clocks are coupled (Kuramoto) with a strength that wanders and is mostly weak: a shimmer that now
  and then gathers into a soft common pulse and dissolves again;
* birds, as one-shots from the view (event "bird") or, when the view has been silent for a minute and a
  half, placed sparsely by the garden itself: a sleepy robin-like phrase (a few pure whistles, glides, soft
  warbles and little trills between 1.8 and 4.5 kHz), a far owl (two to four hoarse, breathy hoots around
  300-450 Hz), a few overlapping peeps of a roosting flock, and wings (puffs of air at 12-18 Hz for under a
  second).  Each has raised-cosine edges and is different every time, though a bird keeps its voice by its
  place.  Songs and hoots are answered by the dome (a short diffuse tail convolved with every syllable: a
  far bird is heard more through the room than directly) and are synthesised syllable by syllable just
  before they sound, so no block ever pays for a whole call.

Events (all arguments are clamped, anything unknown is ignored, nothing raises):
    event("bird", kind="songbird" | "owl" | "flock" | "wings", pan=-1..1, vel=0..1)
    event("gust", pan=-1..1, vel=0..1)       a visible breeze through the leaves (optional): sent again every
                                             few seconds while it crosses, it steers that one gust and keeps it
                                             up; while the view sends gusts the garden adds none of its own
    event("water", pan=-1..1)                where the rill is on screen (optional; it glides there)
Defaults are kind="songbird", pan=0, vel=0.6; a few synonyms of the kinds are understood (see _KINDS).  A
bird that is still calling is not started again, and at most four calls sound at once, so a view may send
"bird" as often as it likes.  vel = 1 puts the loudest moment of a call 2-7 dB (A-weighted) over the bed's
short-term level, 0.7 at it and 0.4 about 6 dB under it: a bird heard across the garden.  A call that starts
while others are sounding is a little softer (2 dB for each of them), so that even four at full velocity
stay within 10 dB of the bed.  While "bird" events keep arriving, and for 90 s after the last one, the
garden plays only what is asked; "gust" events do the same for the breeze, and a "gust" or "water" event
changes nothing but the breeze or the rill.
"""

import heapq
import math

import numpy as np

from .dsp import (BLOCK, SR, TAU, GrainBus, Param, RandomWalks, SpectralNoise, highpass, lowpass, normalize,
                  pan_gains, peak, tilt)

DT = BLOCK / SR
_T = np.arange(int(0.16 * SR)) / SR                    # time axis of the longest bubble
_RISE = {}                                             # raised-cosine onsets by length


def _rise(k):
    r = _RISE.get(k)
    if r is None:
        r = _RISE[k] = 0.5 - 0.5 * np.cos(np.pi * (np.arange(k) + 0.5) / k)
    return r


_FALL = _rise(24)[::-1].copy()


def _num(v, lo, hi, default):
    """Event argument -> float in [lo, hi]; anything odd (None, text, NaN, inf, arrays) gives `default`."""
    try:
        x = float(v)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(x):
        return default
    return min(max(x, lo), hi)


def _edges(n, attack, release):
    """Envelope of n samples with a raised-cosine fade-in and fade-out (seconds): a one-shot starts and ends
    at zero with zero slope, so it can never click."""
    env = np.ones(n)
    a = max(2, min(int(attack * SR), n // 2))
    r = max(2, min(int(release * SR), n - a))
    env[:a] = 0.5 - 0.5 * np.cos(np.pi * np.arange(a) / a)
    env[n - r:] = 0.5 + 0.5 * np.cos(np.pi * (np.arange(r) + 1) / r)
    return env


def _noise(r, n, shape):
    """n samples of unit-rms noise whose magnitude spectrum is shape(f): a random spectrum through one inverse
    FFT of power-of-two length (always fast, whatever n is)."""
    nf = 1024
    while nf < n:
        nf <<= 1
    mag = shape(np.maximum(np.fft.rfftfreq(nf, 1.0 / SR), 1.0))
    x = np.fft.irfft((r.standard_normal(nf // 2 + 1) + 1j * r.standard_normal(nf // 2 + 1)) * mag, nf)[:n]
    return x / (math.sqrt(float((x * x).sum()) / n) + 1e-12)     # (not x @ x: BLAS threads would stall us)


def _smooth(r, n, rate):
    """Smooth random signal of n samples, roughly unit variance, wandering at about `rate` Hz: random values
    joined by smoothstep curves (no corners: corners at a regular spacing would buzz)."""
    k = max(4, int(n * rate * 2.0 / SR) + 3)
    v = r.standard_normal(k)
    x = np.arange(n) * ((k - 1.0) / n)
    i = x.astype(np.int64)
    u = x - i
    return v[i] + (v[i + 1] - v[i]) * (u * u * (3.0 - 2.0 * u))


# =============================================================================
# WATER
# =============================================================================
class _Ring:
    """Stereo look-ahead ring that the bubbles are mixed into."""

    def __init__(self, seconds):
        size = 1
        while size < seconds * SR + BLOCK:
            size <<= 1
        self.size = size
        self.buf = np.zeros((2, size))
        self.pos = 0

    def wrap_add(self, c, start, g):
        """Mix g into channel c from `start`, around the end of the ring."""
        k = min(len(g), self.size - start)
        self.buf[c, start:start + k] += g[:k]
        self.buf[c, :len(g) - k] += g[k:]

    def pull(self):
        p = self.pos
        out = self.buf[:, p:p + BLOCK].copy()
        self.buf[:, p:p + BLOCK] = 0.0
        self.pos = (p + BLOCK) % self.size
        return out


# One row per kind of water (Water glides between rows, so everything is a number):
#   rate   small bubbles per second          f0, fk, fhi  their pitch range: most energy at f0, the count rises
#   up     ... as (f/f0)^up up to fk, then falls; none above fhi      slope  amplitude ~ (f/f0)^-slope
#   amp    amplitude of the largest bubble at f0      even  how alike they are (mean of the exponential
#   run, gap   mean bubbles per run, mean seconds between them          that amplitudes are drawn from)
#   glug   runs per second from the cavities, g_lo..g_hi their pitch range, g_amp their amplitude
#   wash   rms of the turbulent wash, w_lo..w_hi its band     width  how far the water spreads across the stereo
_WATER = {
    #           rate    f0     fk     fhi    up   slope  amp    even  run  gap
    #           glug   g_lo   g_hi   g_amp  wash    w_lo   w_hi   width
    "brook":   (2100.,  900., 2800., 6000., 1.2, 1.0, 0.275, 0.20, 2.6, 0.012,
                3.0,   420.,  900., 0.160, 0.0325, 250.,  900., 0.75),
    "trickle": (2000., 1150., 3400., 6500., 1.2, 1.0, 0.190, 0.35, 2.2, 0.014,
                0.5,   800., 1400., 0.075, 0.0110, 350., 1100., 0.55),
    "river":   (2000.,  650., 2200., 5000., 1.2, 1.0, 0.200, 0.20, 2.8, 0.011,
                6.0,   300.,  700., 0.130, 0.0570, 120.,  800., 0.90),
    "rill":    (1600., 1000., 2400., 4200., 1.0, 1.0, 0.100, 0.35, 2.4, 0.014,
                1.2,   480.,  900., 0.070, 0.0180, 300.,  900., 0.30),
}
(_RATE, _F0, _FK, _FHI, _UP, _SLOPE, _AMP, _EVEN, _RUN, _GAP, _GLUG, _GLO, _GHI, _GAMP, _WASH, _WLO, _WHI,
 _WIDTH) = range(18)
_ITD = 0.00065 * SR                # samples by which the far ear hears a fully panned bubble later


class Water:
    """Running water: ringing air bubbles over a soft wash (see the module docstring).

    render() returns one stereo block.  `pan` moves the whole water sideways, `level` scales it, and
    `last` is the number of bubbles started in the latest block."""

    SPOTS = 6                        # places where small bubbles form (each has a pan and an activity)
    CAVES = 3                        # cavities that glug
    BANK = 320                       # bubble grains, one per ~20 cents from F_MIN to F_MAX
    F_MIN, F_MAX = 170.0, 6800.0

    def __init__(self, rng, kind="brook", pan=0.0):
        self.rng = rng
        self.p = np.array(_WATER[kind], float)
        self.target = self.p
        self.pan = pan
        self.level = 1.0
        self.last = 0
        self.ring = _Ring(2.0)
        self.noise = SpectralNoise(rng)
        S, K = self.SPOTS, self.CAVES
        self.act = RandomWalks(S + K, rng, rate=0.12, smooth=2.0)     # how busy each spot and cavity is
        self.flow = RandomWalks(2, rng, rate=0.04, smooth=7.0)        # the whole stream, and its wash
        self.lean = RandomWalks(S, rng, rate=0.05, smooth=4.0)        # larger or smaller bubbles for a while
        a, b = np.linspace(-1.0, 1.0, S), np.linspace(-0.7, 0.7, K)
        rng.shuffle(a)
        rng.shuffle(b)
        self.spread = np.concatenate([a, b])           # where each spot and cavity sits across the water
        self._step = math.log(self.F_MAX / self.F_MIN) / self.BANK
        self.bank = [None] * self.BANK
        self.filled = []                               # bank slots in use (at most BANK of them)
        self._table()
        self.cave = rng.random(K)                      # each cavity's pitch, 0..1 across g_lo..g_hi ...
        self.cave_to = self.cave.copy()                # ... drifts to a new one now and then

    def set(self, kind, instant=False):
        """Glide to another kind of water over a few seconds (at once if `instant`)."""
        if kind in _WATER:
            self.target = np.array(_WATER[kind], float)
            if instant:
                self.p = self.target
                self._table()

    def _table(self):
        """Inverse CDF of the small bubbles' pitch over ln f, and the spectrum of the wash."""
        p = self.p
        x = np.linspace(math.log(p[_F0] / 2.0), math.log(p[_FHI]), 192)
        f = np.exp(x)
        dens = np.where(f < p[_F0], (f / p[_F0]) ** 3.0, (f / p[_F0]) ** p[_UP])
        dens = np.where(f > p[_FK], dens * (f / p[_FK]) ** -1.83, dens)     # beyond the Hinze scale
        dens *= np.clip((x[-1] - x) / 0.3, 0.0, 1.0) ** 0.5                 # soft upper edge
        cdf = np.cumsum(dens)
        self._cdf, self._x = cdf / cdf[-1], x
        self._wash = normalize(highpass(p[_WLO], 2) * lowpass(p[_WHI], 1.5) * lowpass(2500.0, 2), 1.0)

    def _grain(self, k):
        """A bubble: a sinusoid at its Minnaert resonance, damped as radiation, heat and viscosity damp a real
        one (but about 22 ms at most: a large bubble in a brook is not alone in a tank), drifting up a little."""
        rng = self.rng
        f = self.F_MIN * math.exp((k + rng.random()) * self._step)
        d = max(45.0, 0.043 * f + 0.0014 * f ** 1.5) * rng.uniform(0.75, 1.35)
        n = min(len(_T), int(5.0 * SR / d) + 24)
        t = _T[:n]
        g = np.sin(t * (TAU * f) * (1.0 + (0.5 * rng.uniform(0.0, 0.02) * d) * t))     # +0..2 % per time constant
        g *= np.exp(t * -d)
        m = min(max(int(1.5 * SR / f), 12), n // 2)
        g[:m] *= _rise(m)                              # a cycle and a half: fast, but no click
        g[-24:] *= _FALL
        return g

    def render(self):
        rng = self.rng
        if self.target is not self.p:
            self.p = self.p + (self.target - self.p) * (1.0 - math.exp(-DT / 1.2))
            if np.abs(self.target - self.p).max() < 1e-3:
                self.p = self.target
            self._table()
        p = self.p
        S, K = self.SPOTS, self.CAVES
        act = self.act.step()
        fl = self.flow.step()
        flow = 0.8 + 0.4 * fl[0]
        lean = self.lean.step()
        redraw = rng.random(K) < DT / 5.0              # a cavity finds a new voice every few seconds
        if redraw.any():
            self.cave_to[redraw] = rng.random(int(redraw.sum()))
        self.cave += (self.cave_to - self.cave) * (DT / 1.5)
        busy = (0.3 + 1.4 * act * act) / 0.72          # ~1 on average
        # runs of small bubbles from the spots, runs of larger ones from the cavities
        n1 = rng.poisson(p[_RATE] * flow * busy[:S] * (DT / (p[_RUN] * S)))
        n2 = rng.poisson(p[_GLUG] * flow * busy[S:] * (DT / K))
        C1, C2 = int(n1.sum()), int(n2.sum())
        C = C1 + C2
        self.last = 0
        if C:
            src = np.concatenate([np.repeat(np.arange(S), n1), S + np.repeat(np.arange(K), n2)])
            glug = np.arange(C) >= C1
            k = np.minimum(np.where(glug, 2 + rng.poisson(2.0, C), rng.geometric(1.0 / p[_RUN], C)), 10)
            M = int(k.sum())
            first = np.cumsum(k) - k                   # (everything below is per run, then per bubble)
            rid = np.repeat(np.arange(C), k)
            j = np.arange(M) - first[rid]
            gm = glug[rid]
            gaps = np.where(gm, 0.012 + rng.exponential(0.02, M), 0.004 + rng.exponential(p[_GAP], M))
            gaps[first] = 0.0
            cg = np.cumsum(gaps)
            cg -= cg[first][rid]
            off = np.minimum((rng.integers(0, BLOCK, C)[rid] + cg * SR).astype(np.int64),
                             self.ring.size - BLOCK - len(_T) - 64)
            # related pitches: a run drifts, mostly upward (the cavity closes), with a little scatter
            steps = rng.normal(0.0, 0.03, M) + np.where(glug, rng.uniform(-0.05, 0.09, C),
                                                        rng.uniform(-0.02, 0.05, C))[rid]
            steps[first] = 0.0
            cs = np.cumsum(steps)
            cs -= cs[first][rid]
            u = rng.random(C) ** np.exp((lean[np.minimum(src, S - 1)] - 0.5) * 1.6)
            cav = np.clip(src - S, 0, K - 1)
            lnf = np.where(glug, math.log(p[_GLO]) + self.cave[cav] * math.log(p[_GHI] / p[_GLO])
                           + rng.normal(0.0, 0.07, C), np.interp(u, self._cdf, self._x))[rid] + cs
            hi = math.log(p[_FHI])
            lnf = np.where(lnf > hi, 2.0 * hi - lnf, lnf)
            rel = np.exp(lnf - math.log(p[_F0]))
            a = (np.where(gm, p[_GAMP], p[_AMP] * np.where(rel > 1.0, rel ** -p[_SLOPE], rel ** 0.5))
                 * (np.where(glug, rng.uniform(0.45, 1.0, C), np.clip(rng.exponential(p[_EVEN], C), 0.04, 1.0))
                    * (0.7 + 0.5 * act[src]))[rid]
                 * np.sin(np.pi * (j + 0.7) / (k[rid] + 0.4)) * rng.uniform(0.7, 1.0, M) * self.level)
            pan = np.clip(self.pan + p[_WIDTH] * self.spread[src] + rng.normal(0.0, 0.13, C), -0.97, 0.97)[rid]
            ang = (pan + 1.0) * (math.pi / 4)
            slot = np.clip(((lnf - math.log(self.F_MIN)) / self._step).astype(np.int64), 0, self.BANK - 1)
            lag = np.rint(pan * _ITD).astype(np.int64)
            ring, bank, size = self.ring, self.bank, self.ring.size
            ia = (ring.pos + off + np.maximum(lag, 0)) % size          # left: later for a bubble on the right
            ib = (ring.pos + off + np.maximum(-lag, 0)) % size
            b0, b1 = ring.buf
            for s, i0, i1, l, r in zip(slot.tolist(), ia.tolist(), ib.tolist(), (a * np.cos(ang)).tolist(),
                                       (a * np.sin(ang)).tolist()):
                g = bank[s]
                if g is None:
                    g = bank[s] = self._grain(s)
                    self.filled.append(s)
                n = len(g)
                if i0 + n <= size and i1 + n <= size:
                    b0[i0:i0 + n] += g * l
                    b1[i1:i1 + n] += g * r
                else:
                    ring.wrap_add(0, i0, g * l)
                    ring.wrap_add(1, i1, g * r)
            self.last = M
        if self.filled:                                # the bank is renewed all the time: nothing repeats
            s = self.filled[int(rng.integers(len(self.filled)))]
            self.bank[s] = self._grain(s)
        out = self.ring.pull()
        w = p[_WASH] * self.level * (0.75 + 0.5 * fl[1]) * (0.85 + 0.3 * float(act.mean()))
        if w > 1e-7:
            out += self.noise.render(self._wash * w)
        return out


# =============================================================================
# THE NIGHT GARDEN (scene ambience "garden")
# =============================================================================
class _Crickets:
    """A far chorus: every cricket is one cached stereo chirp (a few tone pulses near 4.7 kHz, smeared by
    distance) and a chirp clock.  The clocks are coupled (Kuramoto) with a strength that wanders and is
    mostly weak, so the chorus is a shimmer that now and then gathers into a common pulse."""

    N = 14

    def __init__(self, rng):
        self.rng = rng
        N = self.N
        self.grain = [None] * N                        # built one per block: no stall when the garden starts
        self.built = 0
        self.fc = rng.uniform(4250.0, 5150.0, N)
        self.pan = rng.uniform(-0.9, 0.9, N)
        self.amp = rng.uniform(0.45, 1.0, N)
        self.omega = TAU * rng.normal(2.3, 0.14, N)    # chirps per second, as an angular rate
        self.theta = rng.uniform(0.0, TAU, N)
        self.gain = np.zeros(N)                        # each one eases in and out of singing
        self.sing = rng.random(N) < 0.75
        self.mood = rng.uniform(5.0, 50.0, N)
        self.walk = RandomWalks(3, rng, rate=0.03, smooth=8.0)       # chorus swell, coupling, tempo
        self.bus = GrainBus(1.0)

    def _build(self, i):
        r = self.rng
        pulses = int(r.choice([3, 3, 4, 4, 5]))
        pd, gap = r.uniform(0.016, 0.021), r.uniform(0.012, 0.016)
        n = int((pulses * (pd + gap) + 0.004) * SR)
        t = np.arange(n) / SR
        env = np.zeros(n)
        for p in range(pulses):
            e = np.sin(np.pi * np.clip((t - p * (pd + gap)) / pd, 0.0, 1.0))
            env += e * np.sqrt(e)
        dry = (np.sin(TAU * self.fc[i] * t) + 0.03 * np.sin(2 * TAU * self.fc[i] * t)) * env
        # distance: the chirp arrives with a diffuse tail (decaying noise, a different one at each ear)
        L = int(0.2 * SR)
        tl = np.arange(L) / SR
        ir = r.standard_normal((2, L)) * np.exp(-tl / 0.055) * np.minimum(1.0, tl / 0.004)
        nf = 1
        while nf < n + L:
            nf <<= 1
        wet = np.fft.irfft(np.fft.rfft(dry, nf) * np.fft.rfft(ir, nf, axis=1), nf, axis=1)[:, :n + L]
        wet *= math.sqrt(1.5 * float((dry * dry).sum()) / (float((wet * wet).sum()) * 0.5 + 1e-20))
        gl, gr = pan_gains(self.pan[i])
        wet[0, :n] += dry * gl
        wet[1, :n] += dry * gr
        wet[:, -256:] *= np.linspace(1.0, 0.0, 256)
        return wet

    def render(self, level):
        r = self.rng
        w = self.walk.step()
        self.mood -= DT
        for i in np.flatnonzero(self.mood <= 0):
            self.sing[i] = r.random() < 0.75
            self.mood[i] = r.uniform(15.0, 70.0)
        self.gain += (self.sing * self.amp - self.gain) * 0.04
        if self.built < self.N:
            self.grain[self.built] = self._build(self.built)
            self.built += 1
        z = np.exp(1j * self.theta).mean()             # the chorus' common beat
        k = 1.8 * w[1] ** 2                            # mostly too weak to lock them: a shimmer
        d = (self.omega * (0.92 + 0.16 * w[2]) + k * abs(z) * np.sin(np.angle(z) - self.theta)) * DT
        new = self.theta + d
        swell = level * (0.3 + 0.7 * w[0])
        for i in np.flatnonzero(new >= TAU):
            g = self.grain[i]
            if g is not None and self.gain[i] > 1e-3:
                off = int((TAU - self.theta[i]) / d[i] * BLOCK)
                self.bus.add(g, min(max(off, 0), BLOCK - 1), self.gain[i] * swell * r.uniform(0.8, 1.0))
        self.theta = new % TAU
        return self.bus.pull()


class _Dome:
    """The dome's answer to a call: a diffuse tail (decaying noise, a different one at each ear) convolved
    with the call, as a far bird is heard more through the room than directly."""

    L = int(0.4 * SR)

    def __init__(self, rng):
        t = np.arange(self.L) / SR
        self.ir = rng.standard_normal((2, self.L)) * np.exp(-t / 0.09) * np.minimum(1.0, t / 0.012)
        self.ir[:, -256:] *= np.linspace(1.0, 0.0, 256)
        self.spec = {}                                 # FFT size -> spectrum of the tail (two sizes in use)

    def tail(self, g, energy):
        """Stereo tail of mono g carrying `energy` times its energy (both ears together)."""
        n = len(g) + self.L
        nf = 32768
        while nf < n:
            nf <<= 1
        H = self.spec.get(nf)
        if H is None:
            H = self.spec[nf] = np.fft.rfft(self.ir, nf, axis=1)
        wet = np.fft.irfft(np.fft.rfft(g, nf) * H, nf, axis=1)[:, :n]
        return wet * math.sqrt(energy * float((g * g).sum()) / (float((wet * wet).sum()) + 1e-30))


def _whistle(r, dur, fa, fb, shape, warble=0.0, rate=20.0):
    """One syllable of a small bird: a nearly pure tone that holds ("steady"), slides ("glide"), steps
    ("slur") or rises and returns ("arch") from fa to fb, optionally with a liquid warble (FM, and the AM
    that goes with it in a syrinx).  Unit peak, raised-cosine edges."""
    n = int(dur * SR)
    x = np.arange(n) / n
    t = x * dur
    if shape == "slur":
        s = np.clip((x - r.uniform(0.35, 0.6)) / 0.16 + 0.5, 0.0, 1.0)
        s = s * s * (3.0 - 2.0 * s)
    elif shape == "arch":
        s = np.sin(np.pi * x)
    else:
        s = x * x * (3.0 - 2.0 * x)
    lf = math.log(fa) + math.log(fb / fa) * s + 0.004 * np.sin(TAU * r.uniform(5.0, 7.0) * t + r.uniform(0, TAU))
    if r.random() < 0.5:
        lf -= r.uniform(0.02, 0.06) * np.exp(t * (-1.0 / 0.012))        # the note is scooped up from just below
    env = _edges(n, min(r.uniform(0.014, 0.034), 0.3 * dur), min(r.uniform(0.03, 0.075), 0.45 * dur))
    env *= 1.0 - 0.3 * x                               # a breath that tapers
    if warble:
        wob = np.sin(TAU * rate * t + r.uniform(0, TAU))
        lf += warble * wob * np.sqrt(np.sin(np.pi * x))
        env *= 1.0 - 0.22 * (0.5 - 0.5 * wob)
    ph = np.cumsum(np.exp(lf)) * (TAU / SR)
    return (np.sin(ph) + 0.03 * np.sin(2.0 * ph + r.uniform(0, TAU))) * env


def _hoot(r, dur, f0):
    """One hoot of a far owl: a soft tone that scoops up, holds and sinks, slightly hoarse (its phase and
    loudness wander a little) with a breath of noise around it.  Unit peak, slow raised-cosine edges."""
    n = int(dur * SR)
    x = np.arange(n) / n
    up = np.clip(x / 0.14, 0.0, 1.0)
    dn = np.clip((x - 0.5) / 0.5, 0.0, 1.0)
    f = f0 * (1.0 - 0.035 * (1.0 - up * up * (3 - 2 * up)) - 0.055 * dn * dn * (3 - 2 * dn))
    ph = np.cumsum(f) * (TAU / SR) + 0.18 * _smooth(r, n, 70.0)
    g = np.sin(ph) + 0.10 * np.sin(2 * ph + r.uniform(0, TAU)) + 0.035 * np.sin(3 * ph + r.uniform(0, TAU))
    g *= 1.0 + 0.07 * _smooth(r, n, 25.0)
    g += 0.07 * _noise(r, n, lambda fr: np.exp(-0.5 * (np.log2(fr / (2.2 * f0)) / 0.9) ** 2))    # breath
    env = _edges(n, min(r.uniform(0.07, 0.1), 0.35 * dur), min(r.uniform(0.13, 0.2), 0.5 * dur))
    return g * env * (1.0 - 0.15 * (2.0 * x - 1.0) ** 2)


def _wing_air(f):
    """Spectrum of the air a wing moves: nothing below 150 Hz, soft above 1.1 kHz, gone above 3.5 kHz
    (plain products: a fractional power over thirty thousand bins would cost milliseconds)."""
    a, b, c = np.square(np.square(f / 150.0)), f / 1100.0, np.square(np.square(f / 3500.0))
    return np.sqrt(a / ((1.0 + a) * (1.0 + b * b * b) * (1.0 + c)))


def _flutter(r, dur, pan0, pan1):
    """Wings: puffs of low air noise at 12-18 Hz, fading as the bird moves from pan0 to pan1.  Stereo."""
    n = int(dur * SR)
    x = np.arange(n) / n
    air = _noise(r, n, _wing_air)
    beat = r.uniform(12.0, 18.0) * (1.0 + r.uniform(-0.18, 0.18) * x)       # speeding up or settling
    puff = 0.5 - 0.5 * np.cos(TAU * np.cumsum(beat) / SR)
    puff *= np.sqrt(puff)                              # (x^1.5 without a slow fractional power)
    g = air * _edges(n, 0.05, 0.4 * dur) * (0.12 + 0.88 * puff) * (1.0 - 0.45 * x)
    (l0, r0), (l1, r1) = pan_gains(pan0), pan_gains(pan1)          # a short flight: the gains just glide
    return np.stack([g * (l0 + (l1 - l0) * x), g * (r0 + (r1 - r0) * x)])


_KINDS = {"songbird": "songbird", "bird": "songbird", "robin": "songbird", "song": "songbird",
          "owl": "owl", "hoot": "owl", "flock": "flock", "birds": "flock", "peeps": "flock",
          "wings": "wings", "wing": "wings", "flap": "wings", "flutter": "wings"}
# owl calls: (seconds of each hoot, pause after it); "hoo, hoo-hoo, hooo" and its relatives
_HOOTS = (((0.34, 0.50), (0.17, 0.15), (0.20, 0.55), (0.50, 0.0)),
          ((0.22, 0.20), (0.26, 0.60), (0.48, 0.0)),
          ((0.50, 0.75), (0.55, 0.0)),
          ((0.15, 0.14), (0.16, 0.20), (0.52, 0.0)),
          ((0.42, 0.55), (0.20, 0.16), (0.46, 0.0)))


class NightGarden:
    """The hydroponics dome at night: air, leaves, a rill, far crickets, and birds from the view.

    Same interface as sources.Source (it cannot subclass it: sources.py imports this module)."""

    key = "garden"
    label = "NIGHT GARDEN"
    presets = None
    wet = 0.3
    gain = 1.0
    QUIET = 90.0          # seconds without a bird event before the garden places calls of its own
    # peak amplitude at vel = 1 (4-7 dB(A) over the bed's short-term level; see tests/audio_garden_check.py)
    LEVEL = {"songbird": 0.098, "owl": 0.115, "flock": 0.075, "wings": 0.10}
    # a bird finishes before it starts again: seconds after a call's end (wings: after its start) until the
    # same source may call again, however often the view asks (each songbird has its own turn)
    REST = {"songbird": 0.2, "owl": 1.0, "flock": -0.5, "wings": 0.6}
    AIR, DOME, LEAVES, WATER, CRICKETS = 0.027, 0.009, 0.03, 1.0, 0.018   # levels of the bed's layers
    RUSTLE, TICK = 450.0, 0.028    # touches of leaf on leaf a second in a full gust, and a typical one's peak

    def __init__(self, rng):
        # private generators: the bed is the same whether or not birds call (events never shift it); the
        # rustle has a stream of its own that no event shifts either (see _rustle)
        self.rng = r = np.random.default_rng(int(rng.integers(1 << 62)))
        self.erng = np.random.default_rng(int(rng.integers(1 << 62)))
        self.lrng = np.random.default_rng(int(rng.integers(1 << 62)))
        self.preset = None
        self.t = 0.0
        self.auto = True                               # False: only what the view asks for, never its own
        # the air: the dome's breath and the leaves (one noise generator: their spectra just add in power)
        self.air = SpectralNoise(r)
        self._hp = highpass(36, 2)
        self._air = normalize(lowpass(260, 2) * self._hp * tilt(-0.7), 1.0)
        self.breath = RandomWalks(3, r, rate=0.03, smooth=8.0)
        top = lowpass(5500, 2)                                             # a soft band with no long skirts:
        self._dark = normalize(peak(1700.0, 0.8) * tilt(-0.5) * top, 1.0)      # a hush, never a hiss
        self._bright = normalize(peak(2600.0, 0.85) * tilt(-0.5) * top, 1.0)
        self.gusts = []
        self.gust_next = r.uniform(4.0, 14.0)
        self.gust_view = -1e9                          # when the view last showed a gust
        self.rustle_was = 0.0                          # the rustle's strength in the block before
        self.ticks = [self._tick(self.lrng) for _ in range(24)]
        self.leafbus = GrainBus(0.5)
        self.leafacc = np.zeros((2, BLOCK + int(0.007 * SR) + 1))
        # water, crickets
        self.side = float(r.choice([-1.0, 1.0])) * r.uniform(0.4, 0.6)
        self.water = Water(r, "rill", pan=self.side)
        self.water.level = self.WATER
        self.water_pan = Param(self.side, 2.0)
        self.crickets = _Crickets(r)
        # birds
        self.bus = GrainBus(3.0)
        self.dome = _Dome(self.erng)
        self.plan = []                                 # heap of (time, serial, function, arguments)
        self.serial = 0
        self.voices = {}                               # (kind, place) -> that bird's voice
        self.last = {}                                 # kind -> time of its latest call
        self.free = {}                                 # (kind, which bird) -> when it may call again
        self.busy = []                                 # end times of the calls now sounding
        self.n_ev = 0
        self.scripted_until = self.QUIET               # the view gets a minute and a half to speak first
        self.scripted = True
        self.next = {}                                 # kind -> time of our own next call
        e = self.erng                                  # our own birds: three perches and two roosts, apart
        self.perch = {"songbird": np.array([-0.6, 0.0, 0.6]) + e.uniform(-0.2, 0.2, 3),
                      "owl": np.array([-0.6, 0.6]) + e.uniform(-0.3, 0.3, 2)}

    def set_preset(self, name, instant=False):
        pass

    # -- events -----------------------------------------------------------------
    def event(self, name, kind="songbird", pan=0.0, vel=0.6, **kw):
        """("bird", kind=..., pan=-1..1, vel=0..1), ("gust", pan, vel), ("water", pan); the rest is ignored."""
        if not isinstance(name, str):
            return
        if name == "water":                            # (a pan that is no number leaves the rill where it is)
            self.water_pan.set(_num(pan, -1.0, 1.0, self.water_pan.target / 0.8) * 0.8)
            return
        pan = _num(pan, -1.0, 1.0, 0.0)
        vel = _num(vel, 0.0, 1.0, 0.6)
        if name == "gust":
            self.gust_view = self.t                    # the view shows its gusts: the garden adds none of its own
            if vel > 0.0:
                self._gust(self.erng, 0.35 + 0.65 * vel, pan, view=True)
        elif name == "bird":
            self.scripted_until = self.t + self.QUIET  # the view is in charge: nothing of our own meanwhile
            self.scripted = True
            kind = _KINDS.get(kind.strip().lower()) if isinstance(kind, str) else None
            if kind is not None and vel > 0.0 and self.n_ev < 4:
                self.n_ev += 1
                self._call(kind, pan, vel)

    def _call(self, kind, pan, vel):
        """Plan one call, unless that bird is still calling or too much is sounding already."""
        t = self.t
        self.busy = [b for b in self.busy if b > t]
        who = (kind, int(round(pan * 2.0)) if kind == "songbird" else 0)
        if t < self.free.get(who, -1.0) or len(self.busy) >= 4 or len(self.plan) > 48:
            return
        self.last[kind] = t
        r = self.erng
        amp = self.LEVEL[kind] * vel ** 1.2 * 0.8 ** len(self.busy)       # a chorus must not add up to a shout
        end = getattr(self, "_plan_" + kind)(r, t + r.uniform(0.0, 0.03), pan, amp)
        self.free[who] = (t if kind == "wings" else end) + self.REST[kind]
        self.busy.append(end)

    def _at(self, t, fn, *args):
        self.serial = (self.serial + 1) & 0xFFFFFF     # only breaks ties between equal times
        heapq.heappush(self.plan, (t, self.serial, fn, args))

    def _voice(self, kind, pan):
        """The bird at this place keeps its voice (five places across the dome): a songbird its pitch centre
        and how much it warbles, an owl its pitch and its favourite call."""
        k = (kind, int(round(pan * 2.0)))
        v = self.voices.get(k)
        if v is None:
            r = self.erng
            if kind == "owl":
                v = (r.uniform(310.0, 430.0), int(r.integers(len(_HOOTS))))
            else:
                v = (math.exp(r.uniform(math.log(2350.0), math.log(3300.0))), r.uniform(0.1, 0.4))
            self.voices[k] = v
        return v

    def _plan_songbird(self, r, t, pan, amp):
        centre, warbly = self._voice("songbird", pan)
        semis = r.uniform(-1.0, 3.0)
        n = int(r.choice([2, 3, 3, 4, 4, 5, 6]))
        for i in range(n):
            shape = str(r.choice(["steady", "steady", "glide", "glide", "slur", "arch", "trill"]))
            fa = centre * 2.0 ** (semis / 12.0)
            if shape == "trill":                       # one small glide, repeated quickly and fading
                fa = min(max(fa, 2000.0), 4300.0)
                fb, dur, gap = max(fa * r.uniform(0.84, 0.93), 1800.0), r.uniform(0.04, 0.055), r.uniform(0.022, 0.035)
                a = amp * r.uniform(0.5, 0.8) * (2600.0 / max(fa, 2600.0)) ** 0.9
                for j in range(int(r.integers(4, 8))):
                    self._at(t, self._sing, dur, fa, fb, "glide", 0.0, 20.0, a * 0.9 ** j, pan, 0.4)
                    t += dur + gap
                    fa, fb = fa * 0.99, max(fb * 0.99, 1800.0)
                t += r.uniform(0.05, 0.15)
                semis = min(max(semis + r.normal(-0.6, 2.2), -5.0), 5.0)
                continue
            if shape == "steady":
                fb, dur = fa * r.uniform(0.972, 0.995), r.uniform(0.16, 0.36)
            elif shape == "glide":
                fb, dur = fa * 2.0 ** (r.choice([-1.0, -1.0, 1.0]) * r.uniform(1.5, 4.5) / 12.0), r.uniform(0.09, 0.22)
            elif shape == "slur":
                fb, dur = fa * 2.0 ** (r.choice([-1.0, 1.0]) * r.uniform(2.0, 5.0) / 12.0), r.uniform(0.18, 0.3)
            else:
                fb, dur = fa * 2.0 ** (r.uniform(1.0, 3.0) / 12.0), r.uniform(0.1, 0.2)
            fa, fb = min(max(fa, 1800.0), 4500.0), min(max(fb, 1800.0), 4500.0)
            warble = r.uniform(0.02, 0.05) if shape == "steady" and r.random() < warbly else 0.0
            if i == n - 1:
                dur *= 1.25                            # the last note lingers and is softer
            # the ear is keenest near 3-4 kHz: high notes are sung a little softer
            a = amp * r.uniform(0.6, 1.0) * (0.8 if i == n - 1 else 1.0) * (2600.0 / max(fa, fb, 2600.0)) ** 0.9
            self._at(t, self._sing, dur, fa, fb, shape, warble, r.uniform(14.0, 26.0), a, pan, 0.4)
            t += dur + (r.uniform(0.25, 0.45) if r.random() < 0.15 else r.uniform(0.05, 0.15))
            semis = min(max(semis + r.normal(-0.6, 2.2), -5.0), 5.0)
        return t

    def _plan_flock(self, r, t, pan, amp):
        end = t
        for _ in range(int(r.integers(3, 6))):         # a few birds stir on their roost
            p = min(max(pan + r.uniform(-0.35, 0.35), -1.0), 1.0)
            f = math.exp(r.uniform(math.log(2600.0), math.log(4000.0)))
            tt = t + r.uniform(0.0, 1.5)
            for _ in range(int(r.integers(1, 4))):
                fa = f * r.uniform(0.97, 1.03)
                arch = r.random() < 0.3
                fb = min(fa * (r.uniform(1.04, 1.1) if arch else r.uniform(0.8, 0.93)), 4500.0)
                dur = r.uniform(0.055, 0.12)
                self._at(tt, self._sing, dur, fa, fb, "arch" if arch else "glide", 0.0, 20.0,
                         amp * r.uniform(0.5, 1.0) * (2600.0 / max(fa, 2600.0)) ** 0.9, p, 0.6)
                end = max(end, tt + dur)
                tt += dur + r.uniform(0.06, 0.3)
        return end

    def _plan_owl(self, r, t, pan, amp):
        f0, habit = self._voice("owl", pan)
        scale = r.uniform(0.9, 1.12)
        call = _HOOTS[habit if r.random() < 0.8 else int(r.integers(len(_HOOTS)))]
        for i, (dur, rest) in enumerate(call):
            dur *= scale * r.uniform(0.92, 1.08)
            f = f0 * r.uniform(0.985, 1.015) * (0.98 if i == len(call) - 1 else 1.0)
            self._at(t, self._hoots, dur, f, amp * r.uniform(0.75, 1.0), pan)
            t += dur + rest * scale * r.uniform(0.9, 1.15)
        return t

    def _plan_wings(self, r, t, pan, amp):
        dur = r.uniform(0.45, 0.95)
        self._at(t, self._flap, dur, amp, pan, min(max(pan + r.uniform(-0.35, 0.35), -1.0), 1.0))
        return t + dur

    # -- one-shots, synthesised when they are due -------------------------------
    def _far(self, g, off, pan, wet):
        """The direct sound from its place, then the dome's diffuse answer from all around."""
        self.bus.add(g, off, 1.0, pan * 0.85, itd=0.0004 * abs(pan))
        self.bus.add(self.dome.tail(g, wet), off + int(0.018 * SR))

    def _sing(self, off, dur, fa, fb, shape, warble, rate, amp, pan, wet):
        self._far(_whistle(self.erng, dur, fa, fb, shape, warble, rate) * amp, off, pan, wet)

    def _hoots(self, off, dur, f0, amp, pan):
        self._far(_hoot(self.erng, dur, f0) * amp, off, pan, 0.9)

    def _flap(self, off, dur, amp, pan0, pan1):
        self.bus.add(_flutter(self.erng, dur, pan0 * 0.85, pan1 * 0.85) * amp, off)

    def _own(self):
        """Nobody has asked for a bird in a while: place sparse calls ourselves."""
        r, t = self.erng, self.t
        if self.scripted:                              # just left to ourselves: do not start all at once
            self.scripted = False
            self.next = {"songbird": t + r.uniform(2.0, 25.0), "owl": t + r.uniform(20.0, 120.0),
                         "flock": t + r.uniform(60.0, 300.0)}
        for kind, lo, hi in (("songbird", 35.0, 110.0), ("owl", 120.0, 300.0), ("flock", 180.0, 480.0)):
            if t >= self.next[kind]:
                self.next[kind] = t + r.uniform(lo, hi)
                pan = float(r.choice(self.perch[kind])) if kind in self.perch else r.uniform(-0.8, 0.8)
                self._call(kind, pan, r.uniform(0.3, 0.6))
                if kind == "songbird" and r.random() < 0.3:        # ... and flits off
                    self._at(t + r.uniform(2.5, 4.5), self._later, "wings", pan, r.uniform(0.3, 0.5))

    def _later(self, off, kind, pan, vel):
        self._call(kind, pan, vel)

    def _gust(self, r, amp, pan, view=False, add=True):
        """A breeze through the leaves: it swells over about `rise` seconds, holds while it lasts, dies away
        over about `fall` and drifts across.  The view reports one passing gust every few seconds while it
        crosses the garden: such a report steers the gust it belongs to and keeps it up (a new one only
        starts when none of the view's is still up).  Always the same draws from r, used or not."""
        rise, fall, drift = r.uniform(1.5, 4.0), r.uniform(3.5, 8.0), r.uniform(-0.9, 0.9)
        t = self.t
        g = self.gusts[-1] if self.gusts else None
        if view and g is not None and g["view"] and t < g["until"] + 1.0:
            g["p0"], g["tp"], g["glide"] = self._gust_pan(g, t), t, 4.5     # glide on to where it is now
            g["to"], g["amp"], g["until"] = pan, max(g["amp"], amp), t + 4.8
            return
        if add and len(self.gusts) < 6:
            self.gusts.append(dict(e1=0.0, e2=0.0, amp=amp, rise=rise, fall=fall, until=t + (4.8 if view else rise),
                                   p0=pan, tp=t, glide=4.5 if view else rise + fall, view=view,
                                   to=pan if view else min(max(pan + drift, -0.9), 0.9)))

    @staticmethod
    def _gust_pan(g, t):
        return g["p0"] + (g["to"] - g["p0"]) * min(1.0, (t - g["tp"]) / g["glide"])

    @staticmethod
    def _tick(r):
        """One touch of leaf on leaf: a burst of band noise (centre 1.3-4 kHz, under an octave wide) a few
        milliseconds long, with a smooth onset of about a millisecond.  Unit peak; always the same draws."""
        n = int(r.uniform(0.002, 0.007) * SR)
        fc = math.exp(r.uniform(math.log(1300.0), math.log(4000.0)))
        tau, att = r.uniform(0.0007, 0.002), r.uniform(0.0006, 0.0012)
        g = _noise(r, n, lambda f: np.exp(-0.5 * np.square(np.log2(f / fc) / 0.45)))
        env = np.exp(np.arange(n) * (-1.0 / (tau * SR))) * _edges(n, att, min(0.001, 0.3 * n / SR))
        g *= env
        g -= env * (g.sum() / env.sum())             # no net push of air: a short burst must not thump
        return g / (np.abs(g).max() + 1e-12)

    def _rustle(self, lv):
        """The leaves' rustle: touches of leaf on leaf, the more the stronger the gust, panned where it
        is.  The same count of numbers is drawn every block, gust or none, so the rustle's own random
        stream never depends on events."""
        lr, m = self.lrng, 40
        u, k, off = lr.random(m), lr.integers(len(self.ticks), size=m), lr.integers(BLOCK, size=m)
        a, sp = lr.exponential(1.0, m), lr.uniform(-1.0, 1.0, m)
        self.ticks[int(lr.integers(len(self.ticks)))] = self._tick(lr)          # renewed: no two alike for long
        tot, s0, s1 = float(lv.sum()), self.rustle_was, min(math.hypot(lv[0], lv[1]), 1.2)
        self.rustle_was = s1
        # how often they touch glides across the block (a step at every block would flutter at the block rate)
        rate = self.RUSTLE * (s0 + (s1 - s0) * off * (1.0 / BLOCK))
        fire = np.flatnonzero(u < rate * (DT / m)) if max(s0, s1) > 1e-3 else ()
        if len(fire):
            acc = self.leafacc
            acc[:] = 0.0
            centre = (lv[1] - lv[0]) / tot if tot > 1e-6 else 0.0
            gl, gr = pan_gains(np.clip(centre + 0.45 * sp[fire], -0.95, 0.95))
            amp = self.TICK * np.minimum(a[fire], 3.0)
            for j, o, al, ar in zip(k[fire].tolist(), off[fire].tolist(), (amp * gl).tolist(), (amp * gr).tolist()):
                g = self.ticks[j]
                acc[0, o:o + len(g)] += g * al
                acc[1, o:o + len(g)] += g * ar
            self.leafbus.add(acc, 0)
        return self.leafbus.pull()

    # -- render -----------------------------------------------------------------
    def render(self):
        r, t = self.rng, self.t
        b = self.breath.step()
        # the dome's breath: low air with a warm resonance that wanders, so it never settles on a pitch
        mag = self._air * (self.AIR * (0.75 + 0.5 * b[0])) + normalize(peak(62.0 + 24.0 * b[2], 0.4) * self._hp,
                                                                       self.DOME * (0.5 + b[1]))
        # leaves: every gust swells, drifts across and dies away; the noise brightens with it.  While the
        # view shows its own gusts the garden adds none (its numbers are still drawn: the bed stays the bed)
        if t >= self.gust_next:
            self.gust_next = t + r.uniform(7.0, 30.0)
            amp, pan = min(1.0, 0.25 + r.exponential(0.22)), r.uniform(-0.8, 0.8)
            self._gust(r, amp, pan, add=t - self.gust_view > self.QUIET)
        lv = np.zeros(2)
        keep = []
        for g in self.gusts:                           # (two smoothings: an S-shaped swell, no corners)
            tgt = g["amp"] if t < g["until"] else 0.0
            c = 1.0 - math.exp(-DT * 4.0 / (g["rise"] if tgt > g["e1"] else g["fall"]))
            g["e1"] += (tgt - g["e1"]) * c
            g["e2"] += (g["e1"] - g["e2"]) * c
            if tgt == 0.0 and g["e2"] < 2e-3 * g["amp"]:
                continue
            keep.append(g)
            lv += np.array(pan_gains(self._gust_pan(g, t))) * g["e2"]
        self.gusts = keep
        lv = np.minimum(lv, 1.2)                       # however many gusts overlap, it stays a breeze
        if lv.max() > 1e-5:
            br = np.minimum(0.2 + lv, 1.0)[:, None]
            leaves = (self._dark * (1.0 - br) + self._bright * br) * (lv[:, None] * self.LEAVES)
            mag = np.sqrt(mag * mag + leaves * leaves)
        out = self.air.render(mag) + self._rustle(lv)
        self.water.pan = float(np.mean(self.water_pan.ramp()))
        out += self.water.render()
        out += self.crickets.render(self.CRICKETS)
        # birds
        if self.auto and t >= self.scripted_until:
            self._own()
        while self.plan and self.plan[0][0] < t + DT:
            when, _, fn, args = heapq.heappop(self.plan)
            fn(max(0, int((when - t) * SR)), *args)
        out += self.bus.pull()
        self.n_ev = 0
        self.t = t + DT
        return out
