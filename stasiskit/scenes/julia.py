# SPDX-License-Identifier: AGPL-3.0-or-later
"""JULIA DRIFT - a slowly morphing Julia set: one quiet equation, endlessly.

z -> z^2 + c, and nothing else.  What changes is how it is looked at.

Depth.  Every sample carries its orbit and the derivative dz of that orbit.
|dz| times the pixel size is the sample's footprint after n steps, and the
running sum of footprints is its "exposure".  A step counts toward the depth
only while the exposure is small, so the count stops by itself once the
sample has been stretched over a whole piece of the set.  Far from the set
this is the usual smooth escape time; on the set it is the depth of the
structure at pixel scale.  It is a distance-estimate rendering in spirit (the
derivative says how far the set is, and for a sample that escapes that
distance is kept too), but it stays smooth where the set is dense: filaments
thinner than a pixel become even luminous threads, and a creeping c makes the
picture flow instead of boil.

Time.  Each frame samples the picture once, at a sub-pixel offset that cycles,
and what is shown is the mean of the last frames: sixteen samples per pixel
for the price of one, where the picture is still.  Where the camera has since
carried it away (the views are similar, so it is known exactly how far, pixel
by pixel) only the newest frames count, and those are taken without the
offset; a zoom neither smears the rim of the frame nor makes it twinkle.  A
window just begun (the first frame, a new size) gets a light spatial blur in
place of the temporal mean it does not have yet, so even the first frame is
about as sharp as the full window, and as calm.  Last, every pixel takes the
median of its last three values: what would go up and straight back down (the
aliasing of foliage finer than a pixel while the view moves) keeps still.

Light.  The logarithm of the depth is levelled against the frame by rank (a
room at night wants most of the picture dark and little of it bright, whether
the view is a whole set or the heart of a spiral), coloured by a slow cyclic
palette and embossed from the upper left like carved glass.  The depths a
frame holds always span a good part of the palette's cycle (a deep view holds
a narrow band of them, and would be one hue), and dim light is purer than
bright: in "ember" it cools all the way to the red of coals, and pale colours
(cream, peach, mint) give way to the night's own hue before they can turn
khaki or tan.  Where the view is open the set has an aura that falls off with
the distance to it; the gaps a dense set encloses stay dark.  Orbits
that never leave (true interiors, and the unresolved hearts of slow spirals)
are drawn as pearls, with nacre rings that follow how long the orbit took to
be captured.

Glyphs.  In ASCII mode the canvas lays a quiet field of dots, the brightest
few cells become beads (* o), and over it every crest of the light is drawn
as a line of strokes that run along it: lace, not a halftone screen.  Every
glyph decision leans on the last frame's, so the lace does not twinkle (see
draw_overlay).

The path of c.  c = w - w^2 maps the circle |w| = 1/2 onto the main cardioid
of the Mandelbrot set, and w is also the fixed point alpha of the map.  The
tour is a cubic B-spline in the w plane that goes round that circle, never
further out than a precomputed envelope (where the set would thin to sparse
dust), and calls at famous neighbourhoods on the way.  It sets off away from
the cusp c = 1/4 and turns back before it: there the set is a fat blob or the
dust of its implosion, and so sensitive to c that the tour would crawl past
it for minutes, while beyond it the sets of conj(c) are only the mirror
images of those already seen.  Its speed is set by probing how much the
picture changes per unit of c, so the morphing is always visible and always
calm, whether the set is fat or about to fall apart.  The same probe (a few
hundred points of the view, every 0.7 s) tells
how much work a frame will be, how empty the view is and how much of it is
pearl; the iteration cap, the framing and the dive follow.  It runs in
update(), so the scene behaves the same whether or not it is being drawn.

The camera turns slowly, frames the set from the tips of its tree of
preimages (drawing a sparse set in until it fills the frame), and every so
often dives toward a hub of the set (alpha or the 2-cycle, whichever is
nearest to indifferent: the centre of the spirals), lingers, and rises again.
Its zoom follows the plan like a heavy camera: nothing can make it jump.  When
the hub lies at the edge of the structure, the view leans toward the lit set
(the probe measures where it lies) and the hub drifts off the middle.

Debug hooks: pin(c, zoom, center, rot), goto(waypoint), dive(depth).
"""

import cmath
import math

import numpy as np

from .base import Scene
from ..util import Drift, smoothstep

R_S = 3.0                      # bailout radius of the main loop
LN_RS = math.log(R_S)
POST = 3                       # squarings applied after bailout, so the smooth count is exact
SHARP = 1.0 / (3.0 * R_S * LN_RS)   # exposure per unit of footprint: a pixel counts while the set is > ~1/3 px away
E_HI = 24.0                    # exposure at which a sample has nothing more to say
DZ_LO = 1e-6                   # |dz| below this: captured by an attracting cycle
NU0 = 4.0                      # softens the logarithm of the depth near zero
PEARL = (0.55, 0.97)           # share of the iteration cap between which a sample turns into pearl
TAPS = 16                      # most frames in the sliding window; each is sampled at its own sub-pixel offset
WINDOW = 0.75                  # a frame leaves the window when it is this old (seconds)
SMEAR = 1.5                    # how far the camera may carry the picture under the window before it is cut short (px)
# the offsets: a low-discrepancy sequence, so any run of consecutive frames covers the pixel evenly
JITTER = [complex((0.5 + k * 0.7548776662) % 1.0 - 0.5, (0.5 + k * 0.5698402910) % 1.0 - 0.5) for k in range(TAPS)]
N_MAX, N_MIN = 300, 90         # iteration cap, and how far the load governor may lower it
N_CAM = 200                    # the cap the camera plans its dives for
STEP_COST = 4000.0             # what one turn of the iteration loop costs by itself, in sample-steps
TWO_PI = 2.0 * math.pi
# the glyphs of the ASCII picture, by code: blank 0, strokes 1..5, half-lit dots 6..9, the canvas ramp's dots 10..11
# and beads 12..13 (draw_overlay decides every cell by code, and writes the glyphs once)
GLYPH = np.array(list(" |/\\-_'.\",·:*o"))
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
PALE = 1.0                     # how far pale colours (cream, peach, pale mint) give way to the shadow hue when dim
# The tone curve.  The log depth found at these ranks of the frame (percentiles) is given these luminances: a
# room at night wants most of the picture dark and little of it bright, whatever the view holds.
TONE_Q = (3.0, 20.0, 40.0, 60.0, 75.0, 87.0, 95.0, 99.7)
TONE_L = np.array([0.0, 0.03, 0.07, 0.12, 0.20, 0.36, 0.58, 0.90])
TONE_N = TONE_L ** (1.0 / 2.2)     # where between black and white a plain gamma curve would put the same values
TONE_MIX = 0.65                    # how far the curve follows the ranks (1) rather than the plain curve (0)

# name -> (palette stops around the cycle, highlight, pearl dark, pearl light, background, shadow hue)
PALETTES = {
    "moonlit": ([(0.00, (0.16, 0.24, 0.62)), (0.20, (0.30, 0.50, 0.90)), (0.42, (0.72, 0.82, 0.98)),
                 (0.58, (0.96, 0.90, 0.76)), (0.76, (0.62, 0.62, 0.90)), (0.90, (0.26, 0.26, 0.66))],
                (0.93, 0.96, 1.0), (0.20, 0.27, 0.56), (0.62, 0.72, 0.95), (0.010, 0.014, 0.034), (0.22, 0.34, 0.85)),
    "ember": ([(0.00, (0.50, 0.06, 0.03)), (0.22, (0.88, 0.24, 0.05)), (0.44, (1.00, 0.52, 0.12)),
               (0.60, (1.00, 0.64, 0.24)), (0.78, (0.84, 0.26, 0.14)), (0.92, (0.48, 0.07, 0.10))],
              (1.0, 0.84, 0.58), (0.50, 0.10, 0.05), (1.00, 0.52, 0.20), (0.030, 0.008, 0.006), (0.78, 0.13, 0.05)),
    "aurora": ([(0.00, (0.05, 0.42, 0.44)), (0.20, (0.12, 0.78, 0.50)), (0.40, (0.50, 0.98, 0.66)),
                (0.56, (0.74, 0.96, 0.90)), (0.74, (0.30, 0.50, 0.96)), (0.90, (0.44, 0.24, 0.78))],
               (0.86, 1.0, 0.93), (0.08, 0.30, 0.42), (0.40, 0.86, 0.78), (0.005, 0.020, 0.028), (0.05, 0.50, 0.62)),
    "nebula": ([(0.00, (0.34, 0.14, 0.70)), (0.20, (0.72, 0.18, 0.72)), (0.40, (0.98, 0.40, 0.60)),
                (0.56, (1.00, 0.68, 0.44)), (0.72, (0.94, 0.52, 0.56)), (0.88, (0.46, 0.22, 0.82))],
               (1.0, 0.92, 0.84), (0.32, 0.14, 0.56), (0.86, 0.52, 0.88), (0.022, 0.008, 0.036), (0.42, 0.18, 0.85)),
}
# how far dim light is purified toward the palette's own colour squared (weight per unit of darkness, squarings)
PURITY = {"ember": (1.0, 2)}

# Neighbourhoods of the Mandelbrot boundary worth calling at: (name, c, wander radius in the w plane)
WAYPOINTS = [
    ("elephants", 0.285 + 0.01j, 0.004), ("elephant valley", 0.2945 + 0.0185j, 0.004),
    ("starfish", 0.37 + 0.1j, 0.004), ("five arms", 0.355 + 0.355j, 0.005), ("rabbit", -0.123 + 0.745j, 0.02),
    ("dendrite", 1j, 0.004), ("three arms", -0.1 + 0.651j, 0.004), ("triskelion", -0.194 + 0.6557j, 0.004),
    ("dragon", -0.4 + 0.6j, 0.005), ("pinwheels", -0.54 + 0.54j, 0.005),
    ("galaxies", -0.7269 + 0.1889j, 0.004), ("seahorse valley", -0.75 + 0.1j, 0.005),
    ("spirals", -0.8 + 0.156j, 0.004), ("twin spirals", -0.77568377 + 0.13646737j, 0.004),
    ("san marco", -0.75 + 0.008j, 0.004), ("basilica", -1.0 + 0.0j, 0.03),
    ("whirlpools", -0.835 - 0.2321j, 0.004), ("lightning", -0.70176 - 0.3842j, 0.004),
    ("siegel disc", -0.391 - 0.587j, 0.003), ("southern rabbit", -0.1226 - 0.7449j, 0.02),
    ("stardust", 0.11031 - 0.67037j, 0.004), ("southern five", 0.355534 - 0.337292j, 0.004),
]
OPENERS = ("spirals", "twin spirals", "pinwheels", "dragon", "elephant valley", "starfish", "whirlpools", "lightning")
FAT = ("rabbit", "southern rabbit", "basilica", "san marco", "siegel disc")   # connected sets: called at less often


def _alpha(c):
    """The fixed point of z^2 + c that the main cardioid makes indifferent (so c = w - w*w)."""
    return (1.0 - cmath.sqrt(1.0 - 4.0 * c)) / 2.0


def _wrap(a):
    return (a + math.pi) % TWO_PI - math.pi


def _cmax(a):
    """Brightest channel of an (..., 3) array (a reduction over a last axis of 3 is slow in numpy)."""
    return np.maximum(np.maximum(a[..., 0], a[..., 1]), a[..., 2])


def _dim(col, L, shade, pure):
    """Light seen dim, in place: the colours `col` (rows of rgb, brightest channel about 1) as they should look at
    light level L (rows, 1).  Shadows keep the palette's shadow hue; dim light is purer (one squaring, two in
    "ember": never the brown of a dim orange); and pale colours (cream, peach, pale mint), which turn khaki, tan or
    grey when dim, give way to the shadow hue over a wider range of light.  The picture uses it for its own
    light, and the ASCII mode again for the background of a cell, which shows the cell's colour dimmer still."""
    w_pure, n_pure = pure
    col += (shade - col) * (1.0 - smoothstep(0.0, 0.3, L))
    tgt = col * col
    if n_pure > 1:
        tgt *= tgt
    col += (tgt - col) * np.minimum(w_pure * np.clip(1.0 - L, 0.0, 1.0), 1.0)
    pale = np.minimum(np.minimum(col[:, 0], col[:, 1]), col[:, 2]) / np.maximum(_cmax(col), np.float32(1e-3))
    col += (shade - col) * (PALE * pale[:, None] * (1.0 - smoothstep(0.15, 0.55, L)))
    return col


def _lut(stops, n=256):
    """Cyclic colour table through (position, rgb) stops, eased so no stop leaves a crease."""
    pos = np.array([p for p, _ in stops] + [stops[0][0] + 1.0])
    col = np.array([c for _, c in stops] + [stops[0][1]])
    x = (np.arange(n) + 0.5) / n
    x = np.where(x < pos[0], x + 1.0, x)
    i = np.clip(np.searchsorted(pos, x, "right") - 1, 0, len(pos) - 2)
    f = (x - pos[i]) / (pos[i + 1] - pos[i])
    f = (f * f * (3.0 - 2.0 * f))[:, None]
    return (col[i] * (1.0 - f) + col[i + 1] * f).astype(np.float32)


def _envelope(steps=13, n=720):
    """How far outside the main cardioid c may go, per half degree, before its Julia set thins to sparse dust:
    walking outward, the first place where the critical orbit escapes within `steps` iterations."""
    th = np.arange(n) * (TWO_PI / n)
    eps = np.arange(1, 161) * 0.004
    w = (1.0 + eps[None, :]) * 0.5 * np.exp(1j * th[:, None])
    c = w - w * w
    z = np.zeros_like(c)
    with np.errstate(all="ignore"):
        for _ in range(steps):
            z = z * z + c
        out = ~(np.abs(z) <= 2.0)
    first = np.where(out.any(1), out.argmax(1), len(eps))
    env = np.concatenate([[0.0], eps])[first]
    # the boundary is jagged at every scale: take the lower envelope over +-1.5 degrees, then round it off
    for k in (1, 2, 3):
        env = np.minimum(env, np.minimum(np.roll(env, k), np.roll(env, -k)))
    ker = np.array([1, 2, 3, 2, 1], float) / 9.0
    return np.convolve(np.concatenate([env[-2:], env, env[:2]]), ker, "valid")


def _box(a, r):
    """Sums over the (2r+1) x (2r+1) window round every pixel of a (H, W, k) array (clipped at the borders)."""
    for ax in (0, 1):
        n = a.shape[ax]
        c = np.cumsum(a, axis=ax)
        i = np.arange(n)
        a = c.take(np.minimum(i + r, n - 1), ax)
        lo = i - r - 1
        a[(slice(None),) * ax + (slice(r + 1, None),)] -= c.take(lo[r + 1:], ax)
    return a


def _field(z0, c, n_cap, px):
    """Iterate z -> z*z + c for every sample (complex z0; c a scalar, or an array matching z0; px the pixel size).

    Returns (nu, ex, live): the footprint-limited depth of each sample, its exposure (for a sample that
    escaped, restated as pixel size over distance to the set, which has no steps in it), and the number of
    samples that each step of the loop had to carry (their sum is the work done).
    """
    n = z0.size
    ftype = z0.real.dtype
    kw = px * SHARP
    S = np.empty((2, n), z0.dtype)           # the live samples: z and dz ...
    S[0], S[1] = z0, 1.0
    F = np.zeros((2, n), ftype)              # ... their exposure (running sum of the footprint) and their depth
    Sq = np.zeros((2, n), z0.dtype)          # the same, for every sample, as it was when the sample stopped
    Fq = np.zeros((2, n), np.float32)
    idx = np.arange(n)
    a, b, w = np.empty(n, ftype), np.empty(n, ftype), np.empty(n, ftype)
    per_sample_c = isinstance(c, np.ndarray)
    c0 = c
    mul, add, absolute, fnz = np.multiply, np.add, np.absolute, np.flatnonzero
    (z, dz), (ex, acc) = S, F
    dead = 0
    live = []
    with np.errstate(all="ignore"):
        for i in range(1, n_cap + 1):
            k = z.size
            if k == 0:
                break
            live.append(k)
            mul(dz, z, out=dz)
            mul(dz, 2.0, out=dz)
            mul(z, z, out=z)
            add(z, c, out=z)
            av = absolute(z, out=a[:k])
            bv = absolute(dz, out=b[:k])
            wv = mul(bv, kw, out=w[:k])
            add(ex, wv, out=ex)
            mul(ex, ex, out=wv)
            add(wv, 1.0, out=wv)
            np.reciprocal(wv, out=wv)
            add(acc, wv, out=acc)            # a step counts for 1 / (1 + exposure^2)
            done = av > R_S
            if not i & 3:
                done |= ex > E_HI            # stretched over the whole set: the count has long stopped
                done |= bv < DZ_LO           # captured: nothing will change any more
            if i == n_cap:
                done = np.isfinite(av)       # the cap: whoever is still alive stops here
            if done.any():
                j = fnz(done)
                g = idx[j]
                Sq[:, g] = S[:, j]
                Fq[:, g] = F[:, j]
                if not i & 3:
                    got = bv[j] < DZ_LO      # captured: it would have kept its weight through every step left,
                    if got.any():
                        Fq[1, g] += (n_cap - i) * wv[j] * got
                        # ... and what it has to show is how long the capture took: quick at the heart of a
                        # basin, slow toward its rim.  That goes out in place of the exposure (as the exposure
                        # e with e / (e + 0.5) = log time over log cap), smooth although the test is not made
                        # at every step: |dz| shrinks geometrically, so the step at which it passed DZ_LO is known
                        took = i * (math.log(DZ_LO) / np.log(np.maximum(bv[j], 1e-30)))
                        took = np.minimum(np.log1p(took) / math.log1p(n_cap), 0.999)
                        Fq[0, g] = np.where(got, 0.5 * took / (1.0 - took), Fq[0, g])
                dead += j.size
                if dead * 4 > k:
                    keep = fnz(~done & np.isfinite(av))
                    # (take, not S[:, keep]: fancy indexing returns the rows interleaved, Fortran order, and every
                    # step after would run on strided memory, three times slower)
                    S, F, idx = S.take(keep, 1), F.take(keep, 1), idx[keep]
                    (z, dz), (ex, acc) = S, F
                    if per_sample_c:
                        c = c[keep]
                    dead = 0
                else:                        # too few to be worth compacting: park them as NaN
                    S[:, j] = np.nan
        # escaped samples: a few more squarings make the fractional step and the distance estimate exact,
        # so neither the depth nor the exposure has a seam where the escape step changes
        nu, eo = Fq[1], Fq[0]
        j = fnz(absolute(Sq[0]) > R_S)
        if j.size:
            zz, dd = Sq[0, j], Sq[1, j]
            cc = c0[j] if per_sample_c else c
            for _ in range(POST):
                dd = dd * zz * 2.0
                zz = zz * zz + cc
            r = np.abs(zz)
            lr = np.log(r)
            frac = np.clip(1.0 + POST - np.log2(lr / LN_RS), 0.0, 1.0)
            nu[j] -= (1.0 - frac) / (1.0 + eo[j] * eo[j])
            eo[j] = px * np.abs(dd) / (r * lr)
        np.nan_to_num(nu, copy=False, nan=0.0, posinf=float(n_cap), neginf=0.0)     # (a derivative can overflow
        np.nan_to_num(eo, copy=False, nan=1e6, posinf=1e6, neginf=0.0)              # a hair from the set)
        np.clip(nu, 0.0, n_cap, out=nu)
        np.minimum(eo, 1e6, out=eo)
    return nu, eo, live


class Tour:
    """The path of c = w - w*w: a cubic B-spline through control points laid along the Mandelbrot boundary."""

    STEP = math.radians(2.5)       # spacing of control points along the cardioid
    E_IN = 0.004                   # the cruise stays this far outside the cardioid: inside it, sets are plain blobs
    E_OUT = 0.06                   # ... and no further, even where a bulb sits on the cardioid: fat sets are dull too
    CUSP = math.radians(10.0)      # the cruise keeps this far from the cusp of the cardioid (angle of w)

    def __init__(self, rng, start=None):
        self.rng = rng
        self.env = _envelope()
        self.wp = [(name, _alpha(c), rad) for name, c, rad in WAYPOINTS]
        self.name = ""
        self.route = self._route(start)
        self.P = [next(self.route) for _ in range(4)]
        self.u = 0.0
        self._eval()

    # -- the route ------------------------------------------------------------
    def _cruise(self, th, k1, k2):
        """A control point at angle th, somewhere between just outside the cardioid and the envelope."""
        f = (th % TWO_PI) / TWO_PI * len(self.env)
        i = int(f) % len(self.env)
        hi = self.env[i] + (self.env[(i + 1) % len(self.env)] - self.env[i]) * (f - int(f))
        # (at the cusp c = w - w*w folds over: w a little outside the circle is c outside the Mandelbrot set only
        # while e < theta^2, in the thin valley between the two flanks of the cardioid; beyond it is inside again)
        hi = max(min(hi, self.E_OUT, 0.5 * _wrap(th) ** 2), self.E_IN + 0.002)
        u = 0.5 + 0.5 * math.sin(3.1 * th + k1) * math.sin(1.3 * th + k2)
        e = self.E_IN + (hi - self.E_IN) * u * u            # mostly close in, now and then right out
        return (1.0 + e) * 0.5 * cmath.exp(1j * th)

    def _route(self, start):
        rng = self.rng
        names = [n for n, _, _ in self.wp]
        j = names.index(start) if start in names else names.index(OPENERS[int(rng.integers(len(OPENERS)))])
        recent = [j]
        th = cmath.phase(self.wp[j][1])
        # which way round: away from the cusp, where it will turn back (see below) - so that is a long time off,
        # and so is the first place it sees twice.  (The draw that once chose the way is still made, so that the
        # dice after it fall as before.)
        rng.random()
        sense = math.copysign(1.0, _wrap(th))
        w_from = None
        while True:
            name, w, rad = self.wp[j]
            if w_from is not None:                           # go to the waypoint (the tour opens at one),
                m = int(min(4, abs(w - w_from) / 0.03))
                for i in range(1, m + 1):
                    yield w_from + (w - w_from) * i / (m + 1), 1.0, name
            ph = rng.uniform(0, TWO_PI)                      # pass close by it, once or twice,
            for i in range(int(rng.integers(2, 4))):
                yield w + rad * rng.uniform(0.35, 1.0) * cmath.exp(1j * (ph + i * 2.2)), 0.8, name
            cand = [i for i in range(len(self.wp)) if i not in recent]
            ang = np.array([_wrap(cmath.phase(self.wp[i][1]) - th) for i in cand])
            for _ in range(2):
                # how far ahead each one lies, and the way there, which must not pass the cusp (never back: round
                # seahorse valley eight waypoints lie within 23 degrees, and a tour free to go either way there
                # went to and fro among them)
                ahead = (sense * ang) % TWO_PI
                way = sense * ahead
                lo, hi = np.minimum(way, 0.0) + th - self.CUSP, np.maximum(way, 0.0) + th + self.CUSP
                cusp = np.floor(hi / TWO_PI) >= np.ceil(lo / TWO_PI)
                p = np.exp(-ahead / 0.8) * ~cusp                 # mostly the next neighbourhoods along,
                p *= np.where(ahead < 0.2, 0.35, 1.0)            # but seldom next door: a place has been seen
                p *= np.array([0.45 if self.wp[i][0] in FAT else 1.0 for i in cand])
                if p.sum() > 0.0:
                    break
                # (at the cusp c = 1/4 the sets are a fat blob or the dust of its implosion, and the picture
                # is so sensitive to c that the tour would crawl past it for minutes: it turns back instead.
                # The sets of conj(c) are mirror images, so the other side would only show the same again)
                sense = -sense
            else:
                p = np.exp(-ahead / 0.8)
            k = int(rng.choice(len(cand), p=p / p.sum()))
            delta = float(way[k])
            n = max(1, int(abs(delta) / self.STEP))
            k1, k2 = rng.uniform(0, TWO_PI, 2)
            cruise = [self._cruise(th + delta * i / n, k1, k2) for i in range(1, n)]
            if cruise:                                       # and leave it for the cruise, forward: never back
                m = int(min(4, abs(cruise[0] - w) / 0.03))   # the way it came
                for i in range(1, m + 1):
                    yield w + (cruise[0] - w) * i / (m + 1), 1.0, name
                for q in cruise:
                    yield q, 1.0, ""
            w_from = cruise[-1] if cruise else w
            th += delta
            j = cand[k]
            recent.append(j)
            del recent[:-10]

    # -- the spline -------------------------------------------------------------
    def _eval(self):
        u = self.u
        (p0, a0, _), (p1, a1, n1), (p2, a2, _), (p3, a3, _) = self.P
        v = 1.0 - u
        b0, b3 = v * v * v / 6.0, u * u * u / 6.0
        b1 = (3 * u * u * u - 6 * u * u + 4) / 6.0
        b2 = (-3 * u * u * u + 3 * u * u + 3 * u + 1) / 6.0
        self.w = w = b0 * p0 + b1 * p1 + b2 * p2 + b3 * p3
        self.pace = b0 * a0 + b1 * a1 + b2 * a2 + b3 * a3
        dw = (-v * v * p0 + (3 * u * u - 4 * u) * p1 + (-3 * u * u + 2 * u + 1) * p2 + u * u * p3) / 2.0
        self.c = w - w * w
        self.dc = (1.0 - 2.0 * w) * dw           # dc/du
        self.name = n1

    def advance(self, dist):
        """Move c along the path by about `dist` in the c plane (slower where the path says so)."""
        self.u += min(0.25, dist * self.pace / max(abs(self.dc), 2e-3))
        while self.u >= 1.0:
            self.u -= 1.0
            self.P.pop(0)
            self.P.append(next(self.route))
        self._eval()


class Julia(Scene):
    key = "julia"
    title = "JULIA DRIFT"
    subtitle = "the math garden on deck nine"
    kind = "pixels"
    variants = tuple(PALETTES)
    ambience = "wind"
    # ASCII: a quiet field of dots from the canvas, and beads (* o) for the brightest few cells only - the
    # highlights that make the blocks picture sparkle; draw_overlay draws the lace over the dots
    ramp = " ···::::*o"
    bgfill = 0.52
    gamma = 0.9
    floor = 0.12
    edges = 0.0

    FLOW = 0.009                   # how fast the morph may carry the picture along: frame heights per second
    RATE = 0.06                    # ... and how much of the picture's light it may change per second, on average
    V_MAX, V_MIN = 0.0025, 3e-7    # limits of |dc/dt|
    ZOOM_MAX = 0.04                # fastest zoom, in e-folds per second
    FAR, CROP_MAX = 0.45, 0.8      # share of the whole-set view that may be far from the set; most it is drawn in
    # the centre's lean toward the set: most (share of the half frame), ease (s), gain, fastest (half frames/s)
    LEAN = (0.5, 8.0, 0.5, 0.04)
    # the dive plans for the unresolved heart of the spiral (a pearl) to be 1/6 of the half frame: the heart is the
    # disc where the depth passes this share of the cap
    HEART = 0.8
    THREAD = 0.3                   # light given to a pixel for lying on the set, however shallow the set is there
    THREAD_FADE = (2.35, 2.5)      # ... times (a - b * the share of the frame that lies on the set), within 0..1
    PEARL_RIM = 0.6                # how much of the light around it a pearl takes on at its rim
    PEARL_REACH = 1.0 / 32.0       # ... and how far in that light reaches, in frame heights
    AURA, AURA_AT = 0.22, 0.06     # glow round the set where the view is open: strength, reach (frame heights)
    PLATEAU = 0.25                 # how much dimmer the light of the depth is far from the set than on it
    # a cell carries a stroke when no neighbour across the crest is brighter than it by more than 1 - CREST[0],
    # it stands above the cells around it by CREST[1] + CREST[2] * its own light, and the slopes about it agree
    CREST = (0.94, 0.004, 0.03, 0.2)
    CLEAR = 1                      # (0: leave the dots that touch a stroke)
    SHINE = (1.5, 1.3, 0.9)        # ASCII glyph brightness, as a factor of the canvas's: strokes, beads, dots
    FAINT = 0.7                    # ... a stroke on the faintest crest (strokes go from FAINT to SHINE[0])
    HYST = 0.3                     # hysteresis of the ramp's steps (in steps)
    INKQ = 0.35                    # rate of the running mean of a stroke's evidence, per frame
    MEDIAN = True                  # features pass a median of the last three frames (no one-frame flicker)
    RELIEF, GLINT = 1.4, 0.2       # strength of the carved-glass relief, and of its highlights
    # spatial prefilter of a window one frame old (1: a full 1-2-1 blur).  Against a 16-sample reference of the
    # same view a full blur doubles the error and halves the gradient energy; 0.4 is at the least error and
    # keeps the first frame about as sharp as the reference, without the speckle of a bare sample
    YOUNG = 0.4
    HUE_SPAN = 0.7                 # least share of the palette's cycle that the depths of a frame span
    # what a pass over the frame may cost, in sample-steps: a fixed part and a part per pixel.  Calibrated on the
    # heaviest view, the heart of a slow spiral (every sample lives to the cap): about 10 ms at 160x48 and 24 ms
    # at 274x75 for the whole frame, shading, blit and ASCII overlay included, on a quiet machine
    AFFORD = (1.0e6, 170.0)

    def __init__(self, app=None, seed=None):
        super().__init__(app, seed)
        rng = self.rng
        self.tour = Tour(rng)
        self.pal = {k: (_lut(v[0]),) + tuple(np.array(x, np.float32) for x in v[1:]) for k, v in PALETTES.items()}
        self.vc = self.vc_goal = 0.002
        self.probe_in = 0.0
        self.rot = self.axis = self.free = 0.0     # view rotation = long axis of the set + sway + free turn
        self.spin = float(rng.choice((-1.0, 1.0))) * 0.007
        self.sway, self.sway2 = (float(v) for v in rng.uniform(0, TWO_PI, 2))
        self.dx = Drift(47.0, int(rng.integers(1 << 30)))
        self.dy = Drift(37.0, int(rng.integers(1 << 30)))
        self.phase, self.ph_t, self.ph_T = "wide", 0.0, float(rng.uniform(12, 18))
        self.q = 0.0                       # dive progress, 0 = whole set .. 1 = deepest
        self.zoom = self.zv = 0.0          # log magnification of the dive right now, and its speed
        self.Z = 1.0                       # magnification at the bottom of the current dive
        self.zlim = 0.0                    # log of the magnification the target can bear right now
        self.zback = 0.0                   # log zoom given back because the view turned dull
        self.dull = 0.0                    # how dull the probe found the view (> 0: back off)
        self.far = 0.0                     # share of the view that is far from the set (the probe again)
        self.crop = 0.0                    # log of how far the whole-set view is drawn in, for a sparse set
        self.fat = 0.0                     # share of the whole-set view that is pearl (a fat, connected set)
        self.hub = None                    # (family, sign, position) of the dive target
        self.shift = self.shift_goal = 0j  # where the view centre leans, toward the set (screen units: half heights)
        self.sv = 0j                       # ... and how fast it moves
        self.s_full = None                 # half height of the whole-set view (plane units)
        self.m2 = 0j
        self.al = 0j                       # the fixed point alpha of the present c
        self.nf = self.nf_goal = float(N_MAX)   # iteration cap, and where the load governor wants it
        self.tone = None                   # the tone curve: log depth at each of the TONE_Q ranks, eased
        self.thread = self.THREAD          # light given to a pixel for lying on the set (less where all do)
        self.aura = 0.0                    # strength of the glow round the set in an open view
        self.tone_goal = None              # ... and where the last look at the frame put the three of them
        self.tone_t = 0.0
        self.ring = None                   # the last frames of per-pixel features (at most TAPS); None = start afresh
        self.taps = self.tap_i = 0         # frames in the window, and the slot the next one goes to
        self.tap_j = np.zeros(TAPS, int)   # which sub-pixel offset each frame in the ring was taken at,
        self.tap_t = np.zeros(TAPS)        # when ...
        self.tap_cen = np.zeros(TAPS, complex)   # ... and where the camera stood: centre,
        self.tap_px = np.ones(TAPS, complex)     # and one pixel step to the right, in the plane
        self.pinned = {}
        self.G = self._flat = self._ink = None
        # the ASCII overlay's memory of the last frame (see draw_overlay)
        self._ri = self._inkq = self._besq = self._besb = self._want = self._shown = None
        self._ov_t, self._fresh = -1.0, True
        self._hist, self._hist_t = None, -1.0          # the last two frames of features (see draw_pixels)
        self._ramp_code = np.array(["".join(GLYPH).index(ch) for ch in self.ramp], np.int8)
        self.prng = np.random.default_rng(int(rng.integers(1 << 30)))   # the probe's own dice
        self._settle()

    def _dive_goal(self):
        """Log magnification the dive is heading for: the plan, held back by what the target can bear right now
        and by what was given back because the view had turned dull."""
        return max(0.0, self.q * min(math.log(self.Z), self.zlim) - self.zback)

    def _settle(self):
        """Snap the slow followers (framing, long axis, zoom, tone, sliding window) to the present c."""
        self.s_full = self.tone = self.tone_goal = self.ring = None
        self.shift = self.shift_goal = self.sv = 0j
        self.zoom, self.zv = self._dive_goal(), 0.0
        self._track(0.0)
        self.axis = cmath.phase(self.m2) / 2.0
        self._turn(0.0)
        self.probe_in = 0.7
        for _ in range(6 if self.zoom < 0.1 and "zoom" not in self.pinned else 2):
            self.s_full = None
            self._track(0.0)
            self._probe(snap=True)                           # (it also draws a sparse set in: let that settle)
            self.nf = self.nf_goal                           # nothing is on show: the cap may jump

    # ------------------------------------------------------------------ debug hooks
    def pin(self, c=None, zoom=None, center=None, rot=None):
        """Freeze parts of the view for previews: c, zoom (magnification of the whole-set view), center
        (a point of the plane) and rot (radians).  pin() with no arguments releases everything."""
        self.pinned = {k: v for k, v in (("c", c), ("zoom", zoom), ("center", center), ("rot", rot)) if v is not None}
        self._settle()

    def goto(self, name):
        """Restart the tour at a named waypoint (see WAYPOINTS) and return to the whole-set view."""
        self.tour = Tour(self.rng, start=name)
        self.phase, self.ph_t, self.ph_T, self.q, self.hub = "wide", 0.0, 15.0, 0.0, None
        self.free = 0.0
        self._settle()

    def dive(self, depth=None):
        """Start a dive now (depth = magnification at the bottom; default: as deep as the hub allows)."""
        self.phase, self.ph_t, self.ph_T = "wide", 0.0, 0.0
        self._next_phase(depth, force=True)

    # ------------------------------------------------------------------ setup
    def resize(self, w, h):
        W, H = w, h * 2
        ys, xs = np.mgrid[0:H, 0:W]
        self.G = ((xs + 0.5 - W / 2) + 1j * (ys + 0.5 - H / 2)).ravel()
        self.Gs = self.G.astype(np.complex64)
        r2 = ((xs + 0.5 - W / 2) ** 2 + (ys + 0.5 - H / 2) ** 2) / ((W / 2) ** 2 + (H / 2) ** 2)
        self.vig = (1.0 - 0.3 * r2).astype(np.float32)
        self.box_r = r = max(1, round(H * self.PEARL_REACH))  # reach of a pearl's borrowed rim light
        self.box_k = np.float32(2.2 / (2 * r + 1) ** 2)
        self._settle()

    def _aspect(self):
        return self.w / (2.0 * self.h) if self.w and self.h else 1.7

    # ------------------------------------------------------------------ the set's own geometry
    def _hubs(self, near=None):
        """Dive targets: the fixed point alpha and a point of the 2-cycle (the one nearer to `near`, if
        given), as (family, z, rate, zmax).

        rate is the growth of a small disc around the point per step (log); zmax the magnification the point
        can bear: closer in, the heart of its spiral is beyond the iteration cap and shows as a bare pearl.
        """
        c = self.c
        w = self.al
        r = cmath.sqrt(-3.0 - 4.0 * c)
        if near is not None and abs((-1.0 - r) / 2.0 - near) < abs((-1.0 + r) / 2.0 - near):
            r = -r                                           # the other point of the cycle: stay with ours
        out = []
        res = min(1.0, max(0.35, self.h / 48.0)) if self.h else 1.0
        for fam, z, lam, feat in ((1, w, 2.0 * w, min(abs(2.0 * w), abs(1.0 - 2.0 * w))),
                                  (2, (-1.0 + r) / 2.0, 4.0 * (c + 1.0), min(abs(r), abs(r - 1.0)))):
            rate = math.log(max(abs(lam), 1e-9)) / fam
            feat *= 0.45                                     # rough radius of the structure round the point
            # (planned for a fixed iteration cap, not for the one in force: a camera that went deeper whenever
            # the load governor let the cap rise would make the load rise, the cap fall, and itself come back)
            core = feat * math.exp(-min(max(rate, 0.0) * self.HEART * N_CAM, 40.0))
            zmax = math.exp(self.s_full) / max(6.0 * core, feat / 14.0) if rate > 0.002 else 1.0
            # a small terminal has no pixels for what lies deep in a spiral: below 48 rows it dives less deep
            out.append((fam, z, rate, min(zmax, 60.0) ** res))
        return out

    def _track(self, dt):
        """Follow the things that move with c: the tips of the set (for framing) and the dive target."""
        self.c = c = complex(self.pinned.get("c", self.tour.c))
        # alpha: the tour's own w, which is continuous (the square root in _alpha() is cut along real c > 1/4)
        self.al = _alpha(c) if "c" in self.pinned else complex(self.tour.w)
        # tips: the tree of preimages of the fixed point beta reaches every extremity of the set
        z = np.array([1.0 - self.al])
        tips = [z]
        for _ in range(6):
            z = np.sqrt(z - c)
            z = np.concatenate([z, -z])
            tips.append(z)
        self.tips = tips = np.concatenate(tips)
        k = 1.0 if self.s_full is None else 1.0 - math.exp(-dt / 2.5)
        # second moment: its argument is twice the direction of the long axis (the set is symmetric in 0)
        self.m2 += (complex(np.mean(tips * tips) / np.mean(np.abs(tips) ** 2)) - self.m2) * k
        rot = self.pinned.get("rot", self.rot)
        p = tips * cmath.exp(-1j * rot)
        ax, ay = float(np.abs(p.real).max()), float(np.abs(p.imag).max())
        A = self._aspect()
        fit = 1.1 * max(ax / A, ay)                          # the whole set, with a margin
        fill = ax / (0.72 * A) if A >= 1.0 else ay / 0.72      # ... but never a small set in an empty frame,
        s = math.log(max(min(fit, fill), 1e-3)) - self.crop  # and a sparse one is drawn in until it fills it
        self.s_full = s if self.s_full is None else self.s_full + (s - self.s_full) * k
        if self.hub is not None:
            fam, sgn, old = self.hub
            _, zh, _, zmax = self._hubs(old * sgn)[fam - 1]
            self.hub = (fam, sgn, sgn * zh)
            # if c drifts and the target turns slow, the camera backs off by itself
            self.zlim += (math.log(max(zmax, 1.0)) - self.zlim) * (1.0 - math.exp(-dt / 4.0))

    # ------------------------------------------------------------------ camera
    def _next_phase(self, depth=None, force=False):
        rng = self.rng
        self.ph_t = 0.0
        if self.phase == "wide":
            # dive toward a hub of the set; the best are mildly repelling (rate ~ 0.03): open, many-armed spirals
            # (a fat connected set has only pinched bubbles to show up close, so it is watched from afar)
            hubs = [h for h in self._hubs() if h[3] > 1.6 and self.fat < 0.2]
            if not hubs and not force:                      # nothing worth a dive here: look again later
                self.ph_T = float(rng.uniform(15, 30))
                return
            hubs = hubs or self._hubs()
            score = np.array([-abs(math.log(max(h[2], 1e-4) / 0.035)) + 0.5 * math.log(h[3]) for h in hubs])
            p = np.exp(1.5 * (score - score.max()))
            fam, z, _, zmax = hubs[int(rng.choice(len(hubs), p=p / p.sum()))]
            sgn = float(rng.choice((-1.0, 1.0)))
            self.hub = (fam, sgn, sgn * z)
            self.zlim, self.zback = math.log(max(zmax, 1.0)), 0.0
            self.Z = float(depth) if depth else zmax ** float(rng.uniform(0.6, 1.0))
            self.phase, self.ph_T = "in", math.log(self.Z) / 0.018 + 14.0
        elif self.phase == "in":
            self.phase, self.ph_T = "deep", float(rng.uniform(25, 55))
        elif self.phase == "deep":
            self.phase, self.ph_T = "out", math.log(self.Z) / 0.019 + 14.0
        else:
            self.phase, self.ph_T = "wide", float(rng.uniform(18, 36))

    def _turn(self, dt):
        """The view lies along the set's long axis (so a wide terminal is filled), rocks gently about it,
        and turns freely only deep in a dive, where there is no long axis; it comes back aligned."""
        m2 = self.m2
        if abs(m2) > 1e-9:                                   # (never faster than a slow turn of the head)
            self.axis += 0.02 * math.tanh(10.0 * abs(m2) * math.sin(cmath.phase(m2) - 2.0 * self.axis)) * dt
        self.free += (self.spin * self.q - 0.02 * (1.0 - self.q) * math.sin(2.0 * self.free)) * dt
        rock = 0.3 * math.sin(0.011 * self.t + self.sway) + 0.2 * math.sin(0.017 * self.t + self.sway2)
        self.rot = self.axis + rock + self.free - (math.pi / 2 if self._aspect() < 1.0 else 0.0)

    def _view(self):
        """Centre (plane), half height (plane units) and rotation of the current view."""
        pin = self.pinned
        rot = pin.get("rot", self.rot)
        s_full = math.exp(self.s_full)
        if "zoom" in pin:
            dive = 1.0 / max(float(pin["zoom"]), 1e-6)
            s = s_full * dive
        else:
            dive = math.exp(-self.zoom)
            s = s_full * dive * (1.0 + 0.05 * math.sin(0.031 * self.t + self.sway))   # ... and breathing
        hub = self.hub[2] if self.hub is not None else 0j
        if "center" in pin:
            cen = complex(pin["center"])
        else:
            # the target glides to the middle of the screen as the dive closes in on it (from nothing: a new
            # target is chosen in the whole-set view, and must not move the picture when it is)
            f = 1.0 - min(dive, 1.0) ** 1.4
            drift = complex(self.dx.value(), self.dy.value()) * (0.05 + 0.1 * f)
            cen = hub * f + s * cmath.exp(1j * rot) * (drift + self.shift)
        return cen, s, rot

    # ------------------------------------------------------------------ simulation
    def update(self, dt):
        super().update(dt)
        self.ph_t += dt
        if self.ph_t >= self.ph_T:
            self._next_phase()
        x = min(1.0, self.ph_t / max(self.ph_T, 1e-6))
        e = x * x * x * (x * (6.0 * x - 15.0) + 10.0)        # velocity and acceleration vanish at both ends
        self.q = {"wide": 0.0, "in": e, "deep": 1.0, "out": 1.0 - e}[self.phase]
        # whatever the dive's goal does (the plan is eased, but a target can turn slow in a moment), the zoom
        # follows it like a heavy camera: its speed is bounded, and so is the change of its speed
        # (bounded on the screen: when the view leans, the zoom centres on a point off the middle and the far
        # corner moves faster, so the zoom is slower in proportion)
        A = self._aspect()
        zmax = self.ZOOM_MAX * math.hypot(A, 1.0) / math.hypot(A + abs(self.shift.real), 1.0 + abs(self.shift.imag))
        want = min(max(0.3 * (self._dive_goal() - self.zoom), -zmax), zmax)
        self.zv += (want - self.zv) * (1.0 - math.exp(-dt / 0.8))
        self.zoom = max(0.0, self.zoom + self.zv * dt)
        self._turn(dt)
        self.dx.step(dt)
        self.dy.step(dt)
        # c creeps at whatever speed makes the picture flow at a steady, calm rate
        self.probe_in -= dt
        if self.probe_in <= 0.0:
            self.probe_in = 0.7
            self._probe()
        self.vc *= math.exp(math.log(self.vc_goal / self.vc) * (1.0 - math.exp(-dt / 2.0)))
        self.nf += (self.nf_goal - self.nf) * (1.0 - math.exp(-dt / 1.5))     # slowly: the cap shows
        # the lean follows its goal like the zoom: bounded speed, and the speed itself eased, so a goal that jumps
        # (a new hub) starts no sudden move
        want = (self.shift_goal - self.shift) / self.LEAN[1]
        if abs(want) > self.LEAN[3]:
            want *= self.LEAN[3] / abs(want)
        self.sv += (want - self.sv) * (1.0 - math.exp(-dt / 1.5))
        self.shift += self.sv * dt
        # a view that is mostly pearl or mostly empty is given back, slowly
        self.zback = min(max(self.zback + (0.05 * min(self.dull, 1.0) if self.dull > 0 else -0.012) * dt, 0.0),
                         self.q * min(math.log(self.Z), self.zlim))
        if "c" not in self.pinned:
            busy = 16.0 * x * x * (1.0 - x) ** 2 if self.phase in ("in", "out") else 0.0   # 1 at full zoom speed
            # (a fat connected set changes little, and is not where to linger: move on faster)
            self.tour.advance(self.vc * dt * (1.0 - 0.5 * busy) * (1.0 + 3.0 * self.fat))
        self._track(dt)

    def _probe(self, snap=False):
        """Measure how fast the picture would flow per unit of c (along the path); set the speed goal from it.

        Random points of the view are shaded four times: as they are, one pixel to the right, one pixel down,
        and with c nudged.  Change over gradient is the speed at which structure passes by.
        """
        cen, s, rot = self._view()
        A = self._aspect()
        H = max(24, self.h * 2)
        px = 2.0 * s / H
        rng = self.prng
        k = 300
        e = cmath.exp(1j * rot)
        u = rng.uniform(-A, A, k) + 1j * rng.uniform(-1, 1, k)      # (screen units: half heights)
        z = cen + s * e * u
        step = max(self.vc * 0.4, 3e-7)
        d = self.tour.dc
        dc = step * (d / abs(d) if abs(d) > 1e-12 else 1.0)
        ctype = np.complex64 if px > 3e-5 else np.complex128
        z0 = np.concatenate([z, z + px * e, z + 1j * px * e, z]).astype(ctype)
        cs = np.full(4 * k, self.c, ctype)
        cs[3 * k:] += ctype(dc)
        n_cap = int(self.nf)
        nu, ex, live = _field(z0, cs, n_cap, px)
        if self.w:
            # load governor: the iteration cap follows what a pass over the frame can afford.  It is judged
            # here, from the probe, and not from the frames themselves, so that the scene runs the same
            # whether or not it is being drawn.
            goal = min(max(self._afford(np.array(live, float) / (4 * k), n_cap), N_MIN), N_MAX)
            goal = min(max(goal, 0.8 * self.nf_goal), 1.06 * self.nf_goal)     # down at once, up with patience
            self.nf_goal += (goal - self.nf_goal) * 0.4
        e2 = ex * ex
        L, cap, glow = self._light(np.log(nu + NU0), e2 / (1.0 + e2), ex / (ex + 0.5), self.nf)
        L = (L + (glow - L) * cap).reshape(4, k)
        d, gx, gy = L[3] - L[0], L[1] - L[0], L[2] - L[0]
        # for a picture that just slides, change^2 = speed^2 * gradient^2 / 2 on average
        flow = math.sqrt(float((d * d).sum()) / (0.5 * float((gx * gx + gy * gy).sum()) + k * 1e-4)) / step
        change = float(np.abs(d).mean()) / step                 # light changed per unit of c
        zoom = s / math.exp(self.s_full)
        goal = min(self.FLOW * H / max(flow, 1e-9), self.RATE / max(change, 1e-9))
        self.vc_goal = min(self.V_MAX * min(1.0, zoom), max(self.V_MIN, goal))
        pearl = float(cap[:k].mean())
        # far: further from the set than a twentieth of the frame's height (ex is pixels over distance there)
        self.far = far = float(((ex[:k] < 20.0 / H) & (cap[:k] < 0.5)).mean())
        # composition: the centre leans toward where the lit set lies in the view, so that a dive toward a hub at
        # the edge of the structure shows the structure, not the void beside it (the hub drifts off the middle,
        # by a share of the frame, so the zoom still closes in on it).  In the whole-set view the set is
        # symmetric about 0 and the lean comes to nothing.
        lit = (ex[:k] >= 20.0 / H) & (cap[:k] < 0.5)
        m = complex(u[lit].mean()) if lit.sum() > 20 else 0j
        g = self.shift + self.LEAN[2] * m
        lim = self.LEAN[0]
        self.shift_goal = complex(min(max(g.real, -lim * A), lim * A), min(max(g.imag, -lim), lim))
        if snap:
            self.shift = self.shift_goal
        self.dull = max((pearl - 0.4) / 0.3, (far - 0.75) / 0.15)
        if zoom > 0.8:
            self.fat += (pearl - self.fat) * 0.2
        if self.zoom < 0.1 and "zoom" not in self.pinned:
            # the whole-set view: a set that leaves most of the frame empty is drawn in (its tips go out of sight),
            # at leisure when the picture is on show
            step = 0.5 * (far - self.FAR)
            self.crop = min(max(self.crop + (step if snap else min(max(step, -0.012), 0.012)), 0.0), self.CROP_MAX)

    # ------------------------------------------------------------------ rendering
    def _afford(self, load, n_cap):
        """The iteration cap that a pass over the frame can afford, judged from `load`: the share of the
        samples that each step of a pass up to n_cap had to carry.  A step costs its samples and its own
        overhead; the budget is what keeps a frame inside its time at any size."""
        n = self.w * self.h * 2
        budget = self.AFFORD[0] + self.AFFORD[1] * n
        cost = np.cumsum(load) * n + STEP_COST * np.arange(1, len(load) + 1)
        k = int(np.searchsorted(cost, budget))
        if k < len(cost):
            return float(max(k, 1))
        if len(cost) < n_cap:                               # every sample was done before the cap
            return float(N_MAX)
        return n_cap + (budget - cost[-1]) / (load[-1] * n + STEP_COST)

    def _sample(self, cen, px, still=None):
        """One pass over the frame (centre cen, pixel step px) at the next sub-pixel offset, into the window.
        still: per pixel, how much of the offset to apply (None: all of it)."""
        H, W = self.h * 2, self.w
        n_cap = int(self.nf)
        ctype = np.complex64 if abs(px) > 3e-5 else np.complex128    # float32 runs out below this pixel size
        i = self.tap_i
        # the offset: the first one that no frame in the window has.  At a steady frame rate that is the offset
        # of the frame that has just left, whatever the rate: the window always holds the same set of offsets,
        # so a still picture stays still even when the window holds fewer frames than there are offsets
        held = self.tap_j[(i - np.arange(1, self.taps + 1 - (self.taps == TAPS))) % TAPS]
        jit = JITTER[min(set(range(TAPS)).difference(held.tolist()))]
        z0 = (cen + px * (self.G + (jit if still is None else jit * still))).astype(ctype)
        nu, ex, _ = _field(z0, ctype(self.c), n_cap, abs(px))
        # A sample caught in the slow layer round a speck of interior smaller than a pixel counts far too
        # deep.  It stands alone, so it is cut down to its second deepest neighbour; a thread, whose pixels
        # have company along it, is left as it is.
        h = np.log(nu + NU0).reshape(H, W)
        P = np.pad(h, 1, mode="edge")
        m1 = P[:-2, :-2].copy()
        m2 = np.full_like(m1, -1.0)
        for dy, dx in ((0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2)):
            v = P[dy:dy + H, dx:dx + W]
            np.maximum(m2, np.minimum(m1, v), out=m2)
            np.maximum(m1, v, out=m1)
        m2 += 0.06
        row = self.ring[i]
        if self.taps == TAPS:                                 # the ring is full: the oldest frame makes room
            self.acc -= row
            self.taps -= 1
        np.minimum(h, m2, out=row[0].reshape(H, W))          # log depth
        np.multiply(ex, ex, out=row[1])
        np.divide(row[1], row[1] + 1.0, out=row[1])            # thread: how much of the footprint is on the set
        np.divide(ex, ex + 0.5, out=row[2])                    # the same, softer: the rim light of a pearl
        self.acc += row
        self.tap_j[i], self.tap_t[i], self.tap_cen[i], self.tap_px[i] = JITTER.index(jit), self.t, cen, px
        self.taps += 1
        self.tap_i = i = (i + 1) % TAPS
        if i == 0:                                            # shed the rounding of a running sum
            self.acc[:] = self.ring[TAPS - self.taps:].sum(0)

    def _window(self):
        """Sample the frame once more and return (features, fresh): the per-pixel means over the sliding
        window, and whether the window has just been started anew.

        Every frame is sampled once, at a sub-pixel offset that cycles through TAPS positions, and the
        picture is made from the mean of the frames in the window: anti-aliasing for free where the scene
        hardly moves in two thirds of a second, and it is needed, for the depth has spikes far finer than a
        pixel round every speck of a slow spiral, which one sample per pixel would turn into twinkling.

        But the camera moves, and a mean over frames smears what moves.  The views are similar (shift, turn,
        zoom), so it is known exactly how far each pixel of an old frame has been carried since.  Where that
        is more than SMEAR for the oldest frame, the picture comes from the newest few frames only (those
        the camera has not carried that far even at the corners), and new samples are taken without the
        sub-pixel offset there: a short window of a jittered sequence would flicker.  So the middle of a dive,
        where the spiral's heart hardly moves, keeps the whole window, and the rim of the frame stays sharp.

        The window starts afresh, from one frame, when nothing in it is of use: the first frame, a new size,
        a jump, a pause.  That costs one pass, like any frame (and the picture sharpens over the next few).
        """
        H, W = self.h * 2, self.w
        cen, s, rot = self._view()
        px = 2.0 * s / H * cmath.exp(1j * rot)
        if self.ring is None or self.ring.shape[2] != W * H:
            self.ring = np.zeros((TAPS, 3, W * H), np.float32)
            self.acc = np.zeros((3, W * H), np.float32)
            self.taps = 0
        old = (self.tap_i - np.arange(1, self.taps + 1)) % TAPS      # the frames in the window, newest first
        while self.taps and not 0.0 <= self.t - self.tap_t[old[self.taps - 1]] <= WINDOW:
            self.taps -= 1
            self.acc -= self.ring[old[self.taps]]
        if not self.taps:
            self.acc[:] = 0.0
            self.tap_i = 0
        old = old[:self.taps]
        # where are the pixels of each old frame now?  p -> b + (1 + a) p, so they have moved by b + a p
        a, b = self.tap_px[old] / px - 1.0, (self.tap_cen[old] - cen) / px
        q = complex(W, H) / 2.0
        moved = np.maximum(np.maximum(abs(b + a * q), abs(b - a * q)),
                           np.maximum(abs(b + a * q.conjugate()), abs(b - a * q.conjugate())))
        near = int(np.argmax(moved > SMEAR)) if (moved > SMEAR).any() else self.taps
        w = None
        if near < self.taps:
            w = np.abs(np.complex64(b[-1]) + np.complex64(a[-1]) * self.Gs)   # the oldest frame: moved how far?
            w *= 1.0 / SMEAR
            w -= 1.0
            np.clip(w, 0.0, 1.0, out=w)                       # 0: the whole window .. 1: the newest frames only
        self._sample(cen, px, None if w is None else 1.0 - w)
        feat = self.acc * np.float32(1.0 / self.taps)
        if w is not None:
            new = (self.tap_i - np.arange(1, self.taps + 1)) % TAPS
            k = near + 1                                       # the new frame, and the old ones still in place
            if k <= self.taps // 2:
                short = self.ring[new[:k]].sum(0)
            else:
                short = self.acc - self.ring[new[k:]].sum(0)
            short *= np.float32(1.0 / k)
            short -= feat
            short *= w
            feat += short
        # Few frames at one offset are point samples, and fans of threads finer than a pixel would come out as
        # moire.  What the window cannot yet average in time is averaged in space: a 1-2-1 blur, YOUNG of it for
        # a window one frame old and all of it where the camera has cut the window short, fading as frames come in.
        young = self.YOUNG * max(0.0, 1.0 - (self.taps - 1) / 6.0)
        if young > 0.0 or w is not None:
            P = np.pad(feat.reshape(3, H, W), ((0, 0), (1, 1), (1, 1)), mode="edge")
            B = P[:, :-2] + P[:, 2:]
            B += P[:, 1:-1]
            B += P[:, 1:-1]
            B = B[:, :, :-2] + 2.0 * B[:, :, 1:-1] + B[:, :, 2:]
            B *= np.float32(1.0 / 16.0)
            B = B.reshape(3, -1)
            B -= feat
            B *= np.float32(young) if w is None else np.maximum(w, np.float32(young))
            feat += B
        return feat, self.taps == 1

    def _light(self, h, thr, rim, n_cap):
        """Per-pixel light from log depth h, thread (how much of the footprint has reached the set) and rim (the
        same for a pearl): (L, pearl, base) = luminance, how much of a pearl the pixel is (it never left: an
        interior, or the unresolved heart of a slow spiral), and a pearl's own glow.  All three come from
        small tables, rebuilt for every frame: the tone curve changes with the frame."""
        kn = self.tone
        if kn is None:
            lo, hi = math.log(NU0 + 0.5), math.log(NU0 + 60.0)
            kn = lo + (hi - lo) * TONE_N
        h0, h1 = math.log(NU0), math.log(n_cap + NU0)
        x = np.linspace(h0, h1, 4096, dtype=np.float32)
        tone = np.interp(x, kn, TONE_L)
        tone = np.convolve(np.pad(tone, 24, mode="edge"), np.full(49, 1.0 / 49.0), "valid")   # no creases at the knots
        g = np.maximum((x - kn[-1]) / (kn[-1] - kn[0]), 0.0)
        tone = (tone + 0.12 * (1.0 - np.exp(-3.0 * g))).astype(np.float32)   # a shoulder: beyond white, still a slope
        k = ((h - np.float32(h0)) * np.float32(4095.0 / (h1 - h0))).astype(np.int32)
        np.clip(k, 0, 4095, out=k)
        L = tone[k]
        pearl = smoothstep(math.log(PEARL[0] * n_cap + NU0), math.log(PEARL[1] * n_cap + NU0), x)[k]
        # away from the set the light of the depth is a little dimmer: where a dense set encloses gaps of
        # nearly one depth (seahorse valley), the gaps are night between threads, not a flat haze
        if self.tone is not None:
            L = L * (1.0 - self.PLATEAU * (1.0 - rim) * (1.0 - thr))
        # the thread: a pixel whose footprint has reached the set is lit, however shallow the set is there;
        # and in an open view the set has an aura, a glow that falls off with the distance to it (rim is
        # 1 / (1 + distance / 2 pixels); the aura has fallen to half at AURA_AT of the frame's height).  The aura
        # is for open space only (low depth): in the gaps a dense set encloses it would be a haze over them
        lift = self.thread * thr
        if self.aura > 0.002:
            d = np.float32(self.AURA_AT * 2.0 * max(self.h, 12))
            au = self.aura * (rim * d / (rim * (d - 2.0) + 2.0)) * (1.0 - thr)
            if self.tone is not None:
                au *= 1.0 - smoothstep(float(self.tone[1]), float(self.tone[4]), h)
            lift = lift + au
        L += (1.0 - np.minimum(L, 1.0)) * lift
        # inside a pearl the exposure tells how near the rim is: a soft inner light, and slow nacre rings
        r = np.linspace(0.0, 1.0, 512, dtype=np.float32)
        nac = np.cos(TWO_PI * (0.6 * np.log(r / (1.004 - r) + 0.004) - 0.012 * self.t)) * (1.0 - r)
        glow = (0.19 + 0.13 * r + 0.09 * nac) * (1.0 + 0.08 * math.sin(0.21 * self.t))
        return L, pearl, glow[(rim * 511.0).astype(np.int32)]

    def draw_pixels(self, mode):
        feat, self._fresh = self._window()
        if self.MEDIAN:
            # each feature is the median of its last three values: a pixel that would go up and straight back down
            # (sub-pixel foliage aliasing while the camera or c moves) keeps still, and steady change only arrives a
            # frame later.  A new window, a gap or a new size starts the history afresh.
            hist = self._hist
            if self._fresh or hist is None or hist[0].shape != feat.shape or not 0.0 <= self.t - self._hist_t < 0.15:
                hist = self._hist = [feat.copy(), feat.copy()]
            a, b = hist
            med = np.maximum(np.minimum(a, b), np.minimum(np.maximum(a, b), feat))
            a[:] = feat                                      # (the oldest slot takes the newest raw values)
            self._hist = [b, a]
            self._hist_t = self.t
            feat = med
        return self._shade(mode, feat, self._fresh)

    def _shade(self, mode, feat, fresh):
        """The picture from the per-pixel features (fresh: they come from a window that has just begun)."""
        H, W = self.h * 2, self.w
        img = self.image()
        t = self.t
        n_cap = self.nf                                       # (not rounded: a cap that steps would show)
        h, thr, rim = feat

        # level the log depth against the frame: where its ranks lie, mixed with a plain curve from black
        # point to white point (ranks alone would pull a flat view apart)
        if fresh or self.tone_goal is None or not self.tap_i & 3:
            sub = h[::3]
            sub = sub[sub < math.log(PEARL[0] * n_cap + NU0)]  # pearls have their own light
            if sub.size > 16:
                q = np.percentile(sub, TONE_Q)
                lo, hi = q[0], max(q[-1], q[0] + 0.5)
                new = TONE_MIX * q + (1.0 - TONE_MIX) * (lo + (hi - lo) * TONE_N)
                # the thread is for fine lines in an open view; where the set is everywhere it would be a haze
                a, b = self.THREAD_FADE
                self.tone_goal = (np.maximum.accumulate(new + 0.02 * np.arange(len(new))),
                                  self.THREAD * min(max(a - b * float(thr[::3].mean()), 0.0), 1.0),
                                  self.AURA * min(self.far / 0.4, 1.0))
        if self.tone_goal is not None:
            dt = t - self.tone_t
            if self.tone is None or not 0.0 <= dt < 2.0:
                self.tone, self.thread, self.aura = self.tone_goal
            else:                                             # slow, so the exposure never pumps
                k = 1.0 - math.exp(-dt / 2.5)
                self.tone = self.tone + (self.tone_goal[0] - self.tone) * k
                self.thread += (self.tone_goal[1] - self.thread) * k
                self.aura += (self.tone_goal[2] - self.aura) * k
        self.tone_t = t
        L, pearl, glow = self._light(h, thr, rim, n_cap)
        if pearl.max() > 0.01:
            # Where the set gives way to a pearl the depth runs off the top of the scale within a pixel or
            # two.  So a pearl borrows the light (and hue) of the set around it at its rim, and turns to its
            # own glow only further in: its edge is no edge, and an interior a few pixels thin is not drawn.
            ext = 1.0 - pearl
            S = np.empty((H, W, 3), np.float32)
            S[..., 0], S[..., 1], S[..., 2] = (L * ext).reshape(H, W), (h * ext).reshape(H, W), ext.reshape(H, W)
            S = _box(S, self.box_r).reshape(-1, 3)
            inv = 1.0 / np.maximum(S[:, 2], 1e-3)
            edge = np.minimum(S[:, 2] * self.box_k, 1.0)      # 1 at a rim, 0 deep inside
            L += (glow + (S[:, 0] * inv * self.PEARL_RIM - glow) * edge - L) * pearl
            h = h + (S[:, 1] * inv - h) * (pearl * edge)
            pearl *= 1.0 - edge
        else:
            pearl = None
        L = L.reshape(H, W)
        self._flat = L                                        # (the light before the relief: glyphs follow it)
        # carved-glass relief: emboss the luminance, lit from the upper left
        e = np.zeros_like(L)
        e[:, 1:-1] += L[:, :-2] - L[:, 2:]
        e[1:-1] += (L[:-2] - L[2:]) * 1.2
        L = L * (1.0 + self.RELIEF * e / (1.0 + 3.0 * np.abs(e))) + self.GLINT * np.maximum(e, 0.0)
        L *= self.vig
        lut, hot, p0, p1, bg, shade = self.pal[self.variant_name]
        # hue by log depth.  A deep view holds a narrow band of depths, which would be one hue: the band the
        # tone curve spans is given at least HUE_SPAN of the palette's cycle (eased with the tone: no jumps),
        # and the depths outside it keep the plain slope
        hue = 0.42 * h + 0.004 * t
        if self.tone is not None:
            k0, span = float(self.tone[0]), max(float(self.tone[-1] - self.tone[0]), 1e-3)
            extra = max(self.HUE_SPAN / span - 0.42, 0.0)
            if extra > 0.0:
                hue = hue + np.float32(extra) * np.clip(h - np.float32(k0), 0.0, np.float32(span))
        col = lut[(hue * 256.0).astype(np.int32) & 255]
        if pearl is not None:
            col += (p0 + (p1 - p0) * np.clip(glow * 3.0 - 0.4, 0.0, 1.0)[:, None] - col) * pearl[:, None]
        Lf = L.reshape(-1, 1)
        _dim(col, Lf, shade, PURITY.get(self.variant_name, (0.7, 1)))     # no muddy haze in the dim light
        col += (hot - col) * (smoothstep(0.7, 1.3, Lf) * 0.6)
        col *= Lf
        col += bg
        np.clip(col.reshape(H, W, 3), 0.0, 1.0, out=img)
        return img

    def draw_overlay(self, cv, mode):
        """ASCII: the lace.  A quiet field of dots from the canvas's ramp; over it every crest of the light (a
        thread of the set, the rim of a pearl) is drawn as a line of strokes that run along it: | / - \\ .

        The direction comes from the slope of the light around the cell (a structure tensor, so that the two
        flanks of a thread agree), and a stroke is written only on the crest itself: no neighbour across it is
        brighter, and it stands above its surroundings.  A flat stroke in the lower half of its cell is _ , and
        a dot whose light is all in one half of its cell moves there (' or .): half a cell of detail.  The
        ramp's beads (* o, the brightest few cells) are left as they are: they are the highlights.  A stroke is
        as bright as its crest is strong, so a faint ridge in the dark is a faint line, not a scratch.

        Calm: every decision leans on the last frame's.  The ramp's step has hysteresis, a stroke (and the
        clearing of the dots beside it) comes and goes only when the evidence has held for a few frames, and a
        glyph that would stand for a single frame is not shown at all; so a drifting picture changes its glyphs
        where it has moved, and nowhere else.  Every cell is decided by code (GLYPH), and written once.

        The background of a cell is its colour dimmed (the canvas's bgfill), and a bright colour shown dim is
        a muddy one (cream turns khaki, orange brown): it is seen as dim light (_dim), at the same lightness.
        """
        V, img = self._flat, self._img
        h, W = self.h, self.w
        if (mode == "blocks" or V is None or V.shape != (2 * h, W) or img is None or img.shape != (2 * h, W, 3)
                or cv.ch.shape != (h, W) or h < 3 or W < 3):
            return
        # the decisions lean on the last frame's: after a gap (blocks mode, a pause) or a new window they start
        # afresh, for a stale state would hold old glyphs
        if self._fresh or not 0.0 <= self.t - self._ov_t < 0.15 or self._ink is None or self._ink.shape != (h, W):
            self._ink = np.zeros((h, W), np.int8)
            self._ri = self._inkq = self._besq = self._besb = self._want = self._shown = None
        self._ov_t = self.t
        old = self._ink
        # the canvas's glyph once more (a function of the cell's colour), with hysteresis: near a step of the ramp
        # the glyph of the last frame stays (the canvas alone toggles a dot on and off wherever the light sits)
        c = img[0::2] + img[1::2]
        c *= 0.5
        raw = np.clip(0.55 * (c @ LUMA) + 0.45 * _cmax(c), 0.0, 1.0)
        x = np.clip((raw - self.floor) * (1.0 / (1.0 - self.floor)), 0.0, 1.0) ** self.gamma * (len(self.ramp) - 1)
        ri = np.minimum((x + 0.5).astype(np.int8), len(self.ramp) - 1)
        if self._ri is not None:
            ri = np.where(np.abs(x - self._ri) < 0.5 + self.HYST, self._ri, ri).astype(np.int8)
        self._ri = ri
        base = self._ramp_code[ri]                             # 0 blank, 10 11 dots, 12 13 beads
        bead = base >= 12
        was = (old > 0) & (old < 6)                           # a stroke stood here: it stays a little more easily
        gx, gy = np.zeros_like(V), np.zeros_like(V)
        gx[:, 1:-1] = V[:, 2:] - V[:, :-2]
        gy[1:-1] = V[2:] - V[:-2]
        T = np.stack([gx * gx - gy * gy, 2.0 * gx * gy, gx * gx + gy * gy])
        T = T[:, 0::2] + T[:, 1::2]                           # per cell, then over the cells around it
        P = np.pad(T, ((0, 0), (1, 1), (1, 1)), mode="edge")
        T = P[:, :-2] + 2.0 * P[:, 1:-1] + P[:, 2:]
        d1, d2, E = T[:, :, :-2] + 2.0 * T[:, :, 1:-1] + T[:, :, 2:]
        hyp = np.hypot(d1, d2)
        c2 = d1 / (hyp + 1e-12)                               # cosine of twice the slope's angle: 1 = it falls sideways
        top, bot = V[0::2], V[1::2]
        v = (top + bot) * 0.5
        P = np.pad(v, 1, mode="edge")
        side = np.maximum(P[1:-1, :-2], P[1:-1, 2:])
        updn = np.maximum(P[:-2, 1:-1], P[2:, 1:-1])
        around = (P[:-2, :-2] + P[:-2, 1:-1] + P[:-2, 2:] + P[1:-1, :-2] + P[1:-1, 2:]
                  + P[2:, :-2] + P[2:, 1:-1] + P[2:, 2:]) * 0.125
        # the stroke that fits the slope: a slanted glyph leans 63 degrees in a cell twice as high as wide, so
        # | serves to 13 degrees off, - from 58; a stroke of the last frame keeps its place 5 degrees further
        slant = (old == 2) | (old == 3)
        upright = c2 > np.where(old == 1, 0.80, np.where(slant, 0.96, 0.894))
        lying = c2 < np.where((old == 4) | (old == 5), -0.29, np.where(slant, -0.60, -0.447))
        tol, hat, rel, coh = self.CREST
        ease = np.where(was, 0.6, 1.0)                        # (what a stroke of the last frame is let off)
        crest = v >= np.where(lying, updn, side) * (1.0 - (1.0 - tol) * (2.6 - 1.6 * ease))
        ink = crest & (v - around > (hat + rel * v) * ease) & (hyp > E * coh * ease) & (v > 0.07) & ~bead
        P = np.pad(ink, 1)
        ink &= (P[:-2, :-2] | P[:-2, 1:-1] | P[:-2, 2:] | P[1:-1, :-2] | P[1:-1, 2:]
                | P[2:, :-2] | P[2:, 1:-1] | P[2:, 2:])        # a stroke alone is noise
        # a stroke comes (goes) when the crest has been there (gone) for about three frames: a running mean of
        # the evidence with a Schmitt trigger, so a crest that sits on the edge of the test does not flicker
        q = ink.astype(np.float32) if self._inkq is None else self._inkq
        q += (ink - q) * self.INKQ
        self._inkq = q
        ink = np.where(was, q > 0.3, q > 0.7) & ~bead
        P = np.pad(ink, 1)
        beside = P[1:-1, :-2] | P[1:-1, 2:] | P[:-2, 1:-1] | P[2:, 1:-1]      # room for a line to stand in
        qb = beside.astype(np.float32) if self._besq is None else self._besq
        qb += (beside - qb) * self.INKQ                       # (the same calm for the dots a line clears)
        self._besq = qb
        clear = np.where(beside if self._besb is None else self._besb, qb > 0.3, qb > 0.7)
        self._besb = clear
        lean = (top - bot) / (top + bot + 1e-3)               # which half of the cell holds the light
        code = np.where(upright, 1, np.where(lying, np.where(lean < np.where(old == 5, -0.12, -0.3), 5, 4),
                                             np.where(d2 > 0.0, 2, 3)))
        if self.CLEAR:
            base = np.where(clear & ~ink & ~bead, 0, base)
        dot = ~ink & ~bead & (base > 0)
        high = dot & (lean > np.where((old == 6) | (old == 8), 0.14, 0.26))
        low = dot & (lean < np.where((old == 7) | (old == 9), -0.14, -0.26))
        bright = base == 11
        code = np.where(ink, code, np.where(high, np.where(bright, 8, 6), np.where(low, np.where(bright, 9, 7), 0)))
        self._ink = code = code.astype(np.int8)
        want = np.where(code > 0, code, base).astype(np.int8)
        # a glyph asked for in one frame only is not shown: a cell changes when its new glyph is asked for twice
        # in a row (one frame late, for a picture that drifts by tenths of a cell a frame)
        shown = want
        if self._shown is not None:
            shown = np.where((want != self._shown) & (want != self._want), self._shown, want)
        self._want, self._shown = want, shown
        cv.ch[:] = GLYPH[shown]
        k_ink, k_bead, k_dot = self.SHINE                     # threads and beads shine, the field is quiet
        k_ink = self.FAINT + (k_ink - self.FAINT) * smoothstep(0.03, 0.3, (v - around) / (v + 0.03))
        stroke = (shown >= 1) & (shown <= 5)
        fg = cv.fg
        fg *= np.where(stroke, k_ink, np.where(shown >= 12, np.float32(k_bead), np.float32(k_dot)))[..., None]
        np.minimum(fg, 1.0, out=fg)
        # the background: the cell's colour seen as dim light, at the lightness the canvas gave it
        bg = cv.bg.reshape(-1, 3)
        m = np.maximum(_cmax(bg), np.float32(1e-4))
        r0 = 0.55 * (bg @ LUMA) + 0.45 * m
        cn = bg / m[:, None]
        w_pure = PURITY.get(self.variant_name, (0.7, 1))[0]
        _dim(cn, m[:, None], self.pal[self.variant_name][5], (w_pure, 1))     # (ember: a red-orange ground, not red)
        r1 = 0.55 * (cn @ LUMA) + 0.45 * _cmax(cn)
        cn *= (np.minimum(r0 / np.maximum(r1 * m, 1e-6), 3.0) * m)[:, None]
        np.minimum(cn, 1.0, out=cn)
        cv.bg[:] = cn.reshape(cv.bg.shape)
