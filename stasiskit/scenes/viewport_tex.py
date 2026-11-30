# SPDX-License-Identifier: AGPL-3.0-or-later
"""Procedural surface maps for the bodies the Forward Viewport drifts past (see viewport.py).

Every world is baked once, when its encounter is scheduled, into an equirectangular
mip pyramid of packed channels (albedo, one auxiliary mask, two bump slopes) that the
sphere shader in viewport_bodies.py samples every frame.  The noise is laid on the
sphere tri-planar (three planar projections of one tileable field, blended by the
normal), so nothing pinches at the poles; craters, canyons and ice cracks are stamped
with great-circle distances for the same reason.

The bakers are generators: they `yield` between the heavy steps so the scene can spread
a bake over several frames in the long quiet gap before an encounter, and they return
the keyword arguments of `viewport_bodies.Sphere`.  All randomness comes from the
Generator passed in, so a seed fixes a world completely.
"""

import math

import numpy as np

from ..util import hexrgb, periodic_noise, smoothstep

F32 = np.float32
TW, TH = 512, 256           # planet map: one texel per pixel at a radius of ~75 px
PI = math.pi


def run(gen):
    """Drive a baker generator to completion and return its result."""
    try:
        while True:
            next(gen)
    except StopIteration as e:
        return e.value


def rgb(c):
    return np.array(hexrgb(c) if isinstance(c, str) else c, F32)


def lerp(a, b, t):
    return a + (b - a) * t


# =============================================================================
# the texel grid and noise on the sphere
# =============================================================================
class _Grid:
    """Texel centres of an equirect map as points on the unit sphere, and the tri-planar weights.
    (Built on the first bake that needs it, inside one frame: so no float32 `** 4`, which is a slow
    pow - squaring twice made the full-size grid 1 ms of work instead of 20, a visible hitch.)"""

    def __init__(self, th, tw):
        self.th, self.tw = th, tw
        self.lat = ((np.arange(th, dtype=F32) + 0.5) / th - 0.5) * PI
        self.lon = ((np.arange(tw, dtype=F32) + 0.5) / tw - 0.5) * 2 * PI
        cl = np.cos(self.lat)[:, None]
        self.x = cl * np.cos(self.lon)[None, :]
        self.y = np.ascontiguousarray(np.broadcast_to(np.sin(self.lat)[:, None], (th, tw)))
        self.z = cl * np.sin(self.lon)[None, :]
        w = np.stack([self.x, self.y, self.z])
        w *= w
        w *= w
        w /= w.sum(0)
        self.w3 = w
        self.inorm = 1.0 / np.sqrt(np.einsum("kij,kij->ij", w, w))


_grids = {}


def grid(th=TH, tw=TW):
    g = _grids.get((th, tw))
    if g is None:
        g = _grids[(th, tw)] = _Grid(th, tw)
    return g


def src(rng, beta, size=256):
    """A tileable fractal noise field (0..1, power-of-two square) to project onto spheres."""
    return periodic_noise(size, size, beta=beta, seed=int(rng.integers(1 << 30)))


def tri(noise, g, scale, rng, x=None, y=None, z=None, smooth=False):
    """Noise on the sphere without pole pinching: three planar projections of `noise`
    (a tileable square field), blended by the normal, contrast restored after blending.
    `scale` tiles per sphere diameter; x, y, z override the sample position (domain warps);
    `smooth` interpolates the field (needed for heights, whose slopes get shaded)."""
    S = noise.shape[0]
    m = S - 1
    flat = noise.ravel()
    k = F32(scale * 0.5 * S)
    x = g.x if x is None else x
    y = g.y if y is None else y
    z = g.z if z is None else z
    o = rng.uniform(0, S, 6).astype(F32) + F32((math.ceil(scale) + 4) * S)   # keeps coordinates positive

    def samp(a, b, oa, ob):
        a, b = a * k + oa, b * k + ob
        i, j = a.astype(np.int32), b.astype(np.int32)
        if not smooth:
            return flat.take((i & m) * S + (j & m))
        fa, fb = a - i.astype(F32), b - j.astype(F32)
        r0, r1, j0, j1 = (i & m) * S, ((i + 1) & m) * S, j & m, (j + 1) & m
        top = flat.take(r0 + j0)
        top += (flat.take(r0 + j1) - top) * fb
        bot = flat.take(r1 + j0)
        bot += (flat.take(r1 + j1) - bot) * fb
        top += (bot - top) * fa
        return top

    v = g.w3[0] * samp(y, z, o[0], o[1])
    v += g.w3[1] * samp(z, x, o[2], o[3])
    v += g.w3[2] * samp(x, y, o[4], o[5])
    v -= 0.5
    v *= g.inorm
    v += 0.5
    return v


def up2(a):
    """Double a map's resolution (wrapping in longitude) with linear interpolation."""
    a = np.repeat(np.repeat(a, 2, 0), 2, 1)
    a = (a + np.roll(a, 1, 1)) * 0.5
    a[1:] = (a[1:] + a[:-1]) * 0.5
    return a


def eq(a, lo=0.0, hi=1.0, n=2048):
    """Equalise a field to a roughly uniform 0..1 distribution (quantiles of a subsample),
    so thresholds mean area fractions - a sea level of 0.6 floods 60 % of the globe.
    (The quantile curve is read from an interpolated table: np.interp over a whole map
    would be most of a frame's budget, and a bake must never be felt.)"""
    knots = np.quantile(a.ravel()[::23], np.linspace(0, 1, 41))
    knots += np.arange(41) * 1e-7                    # strictly increasing for interp
    k0, k1 = float(knots[0]), float(knots[-1])
    lut = (lo + (hi - lo) * np.interp(np.linspace(k0, k1, n), knots, np.linspace(0, 1, 41))).astype(F32)
    q = (a - F32(k0)) * F32((n - 1) / (k1 - k0))
    np.clip(q, 0.0, n - 1.001, out=q)
    i = q.astype(np.int32)
    q -= i
    out = lut.take(i, mode="clip")
    out += (lut.take(i + 1, mode="clip") - out) * q
    return out


def ramp(t, stops, n=1024):
    """Piecewise-linear colour ramp: stops = [(t0, rgb), (t1, rgb), ...] with rising t.
    Whole maps go through a lookup table of n colours (see eq); short profiles are exact."""
    ts = np.array([s[0] for s in stops], F32)
    cs = np.array([rgb(s[1]) for s in stops], F32)
    if t.size <= 4 * n:
        return np.stack([np.interp(t, ts, cs[:, i]) for i in range(3)], -1).astype(F32)
    lo, hi = float(ts[0]), float(ts[-1])
    x = np.linspace(lo, hi, n)
    idx = np.clip((t - lo) * ((n - 1) / (hi - lo)) + 0.5, 0, n - 1).astype(np.int32)
    out = np.empty(t.shape + (3,), F32)
    for i in range(3):
        out[..., i] = np.interp(x, ts, cs[:, i]).astype(F32).take(idx, mode="clip")
    return out


def slopes(h, g, gain=1.0):
    """East and north slopes of a height map (per radian of arc), for bump shading."""
    de = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * (g.tw / (4 * PI))
    de /= np.maximum(np.cos(g.lat), 0.12)[:, None]
    dn = np.gradient(h, axis=0) * (g.th / PI)
    return (de * gain).astype(F32), (dn * gain).astype(F32)


class Map:
    """Mip pyramid of a packed equirect map: levels[i] = (flat (th*tw, C) float32, tw, th).
    Texels are padded to 1, 2, 4 or 8 channels: numpy gathers rows of those sizes several
    times faster than odd ones (5 floats a row is 30 times slower than 8)."""

    def __init__(self, arr):
        a = np.ascontiguousarray(arr, F32)
        if a.ndim == 2:
            a = a[..., None]
        c = a.shape[2]
        wide = next(n for n in (1, 2, 4, 8, c) if n >= c)
        if wide != c:
            a = np.concatenate([a, np.zeros(a.shape[:2] + (wide - c,), F32)], 2)
        self.levels = []
        while True:
            th, tw = a.shape[:2]
            self.levels.append((np.ascontiguousarray(a.reshape(th * tw, -1)), tw, th))
            if th % 2 or th <= 6:
                break
            b = a[0::2, 0::2] + a[0::2, 1::2]       # (the mean of each 2x2 block, six times faster
            b += a[1::2, 0::2]                      # than reshape().mean())
            b += a[1::2, 1::2]
            b *= F32(0.25)
            a = b
        self.top = len(self.levels) - 1
        self.tw = self.levels[0][1]

    def channel(self, k):
        """Channel k alone as its own pyramid (made once, then cached): when only that channel
        is wanted, gathering one float a texel is several times cheaper than the packed texel."""
        cache = self.__dict__.setdefault("_chan", {})
        m = cache.get(k)
        if m is None:
            m = cache[k] = Map.__new__(Map)
            m.levels = [(np.ascontiguousarray(f[:, k:k + 1]), tw, th) for f, tw, th in self.levels]
            m.top, m.tw = self.top, self.tw
        return m

    def tap(self, lvl, u, v, rowshift=None, smooth=False):
        """The texel at (u, v) on level lvl - or, with `smooth`, the four around it blended
        (bilinear).  A body sliding or turning under the pixels moves its map by a fraction of a
        texel a frame: the nearest texel then hops to the next every few frames, a fizzing crawl
        over the whole disc, where the blend changes each pixel a little every frame."""
        flat, tw, th = self.levels[lvl]
        if smooth:
            return self._gather(flat, self._corners(lvl, u, v, rowshift))
        row = np.minimum((v * th).astype(np.int32), th - 1)
        if rowshift is None:
            col = (u * tw).astype(np.int32) % tw
        else:                                   # every latitude row slides at its own rate
            col = ((u + np.take(rowshift[lvl], row)) * tw).astype(np.int32) % tw
        return np.take(flat, row * tw + col, axis=0)

    def _corners(self, lvl, u, v, rowshift=None, k=1.0):
        """The four texels around (u, v) on level lvl as (flat index, bilinear weight x k) pairs.
        Latitude clamps at the poles, longitude wraps."""
        _, tw, th = self.levels[lvl]

        def columns(uu):
            x = uu * F32(tw) - F32(0.5)
            c0 = np.floor(x)
            fx = x - c0
            c0 = c0.astype(np.int32) % tw
            c1 = c0 + 1
            c1[c1 == tw] = 0
            return c0, c1, fx

        y = v * F32(th) - F32(0.5)                       # (v is 0..1, so the row above is -1 at worst
        r0 = np.floor(y)                                 # and the row below th at worst)
        fy = y - r0
        r0 = r0.astype(np.int32)
        r1 = np.minimum(r0 + 1, th - 1)
        np.maximum(r0, 0, out=r0)
        shared = columns(u) if rowshift is None else None                 # (no row slides: one set of columns)
        out = []
        for r, wy in ((r0, (1.0 - fy) * F32(k)), (r1, fy * F32(k))):
            c0, c1, fx = shared or columns(u + np.take(rowshift[lvl], r))
            r = r * tw
            out += [(r + c0, wy * (1.0 - fx)), (r + c1, wy * fx)]
        return out

    @staticmethod
    def _gather(flat, taps):
        """Sum of weighted texels: one gather and one multiply-add per tap, in place."""
        acc = None
        for idx, wt in taps:
            t = np.take(flat, idx, axis=0)
            t *= wt[..., None]
            if acc is None:
                acc = t
            else:
                acc += t
        return acc

    def sample(self, u, v, lod, soft=None, rowshift=None, smooth=False):
        """Texels at lon fraction u (>= 0, wraps) and lat fraction v (0..1), blended between the
        two mip levels around `lod`; `soft` (0..1 per pixel) pushes toward the coarser one;
        `smooth` filters within each level too (see tap) - trilinear, as one sum of eight taps."""
        lod = min(max(lod, 0.0), float(self.top))
        l0 = min(int(lod), self.top)
        fr = lod - l0
        if l0 == self.top or (soft is None and fr < 0.03):
            return self.tap(l0, u, v, rowshift, smooth)
        w = fr if soft is None else np.clip(soft + fr, 0.0, 1.0)
        if smooth:
            if soft is None:
                t0, t1 = self._corners(l0, u, v, rowshift, 1.0 - w), self._corners(l0 + 1, u, v, rowshift, w)
            else:
                t0 = [(i, wt * (1.0 - w)) for i, wt in self._corners(l0, u, v, rowshift)]
                t1 = [(i, wt * w) for i, wt in self._corners(l0 + 1, u, v, rowshift)]
            acc = self._gather(self.levels[l0][0], t0)
            acc += self._gather(self.levels[l0 + 1][0], t1)
            return acc
        a = self.tap(l0, u, v, rowshift)
        b = self.tap(l0 + 1, u, v, rowshift)
        b -= a
        b *= w if soft is None else w[..., None]
        a += b
        return a


# =============================================================================
# stamps: craters and great-circle lines
# =============================================================================
def _window(g, lat0, lon0, r):
    """Row and column indices of the texel block around a spot of angular radius r."""
    i0 = int((lat0 - r) / PI * g.th + g.th / 2)
    i1 = int((lat0 + r) / PI * g.th + g.th / 2) + 2
    rows = np.arange(max(0, i0), min(g.th, i1))
    cl = max(0.02, math.cos(min(PI / 2, abs(lat0) + r)))
    half = min(g.tw // 2, int(r / cl / (2 * PI) * g.tw) + 2)
    j0 = int(lon0 / (2 * PI) * g.tw + g.tw / 2)
    cols = np.arange(j0 - half, j0 + half + 1) % g.tw
    return rows[:, None], cols[None, :]


def _centre(lat0, lon0):
    return math.cos(lat0) * math.cos(lon0), math.sin(lat0), math.cos(lat0) * math.sin(lon0)


def crater_list(rng, n, rmin, rmax, power=2.0):
    """(lat, lon, radius) of n craters, uniform over the sphere, radii from a power law."""
    u = rng.uniform(0, 1, n)
    r = (rmin ** -power + u * (rmax ** -power - rmin ** -power)) ** (-1.0 / power)
    lat = np.arcsin(rng.uniform(-1, 1, n))
    lon = rng.uniform(-PI, PI, n)
    order = np.argsort(-r)                      # big old basins first, small fresh ones on top
    return lat[order], lon[order], r[order]


def stamp_crater(g, h, lat0, lon0, r, depth=1.0, alb=None, bright=0.0, rays=None):
    """Add a bowl with a raised rim (and optionally bright ejecta rays) to height map h."""
    rows, cols = _window(g, lat0, lon0, r * (6.0 if rays is not None else 2.6))
    if rows.size == 0:
        return
    cx, cy, cz = _centre(lat0, lon0)
    dot = g.x[rows, cols] * cx + g.y[rows, cols] * cy + g.z[rows, cols] * cz
    d = np.arccos(np.clip(dot, -1, 1)) / r
    inner = np.minimum(d, 1.0)
    prof = np.where(d < 1.0, -0.2 * (1 - inner * inner) + 0.05 * inner ** 4, 0.05 / np.maximum(d, 1.0) ** 3.5)
    if r > 0.07:                                # big craters keep a central peak
        prof += 0.07 * np.exp(-(d / 0.16) ** 2)
    h[rows, cols] += (prof * (r * depth)).astype(F32)
    if alb is not None and bright:
        glow = np.exp(-(d / 1.15) ** 2)
        if rays is not None:
            # ejecta rays: streaks radiating from the rim, picked out of 1D noise over azimuth
            ex, ey, ez = -math.sin(lon0), 0.0, math.cos(lon0)
            nx_, ny_, nz_ = -math.sin(lat0) * math.cos(lon0), math.cos(lat0), -math.sin(lat0) * math.sin(lon0)
            az = np.arctan2(g.x[rows, cols] * nx_ + g.y[rows, cols] * ny_ + g.z[rows, cols] * nz_,
                            g.x[rows, cols] * ex + g.y[rows, cols] * ey + g.z[rows, cols] * ez)
            streak = rays[((az / (2 * PI) + 0.5) * len(rays)).astype(np.int32) % len(rays)]
            glow = glow + streak * np.clip(1.0 - d / 6.0, 0, 1) ** 1.5 * (d > 0.9) * 0.9
        alb[rows, cols] += (glow * bright).astype(F32)[..., None]


def great_arcs(g, rng, n, width, length=(0.5, 2.2), wobble=None):
    """Mask (0..1) of n thin great-circle arcs: ice cracks, canyons, dark lineae.  A generator
    (it yields every few arcs); the mask is its return value."""
    out = np.zeros((g.th, g.tw), F32)
    for i in range(n):
        p = rng.normal(size=3)
        p /= np.linalg.norm(p)                          # pole of the circle
        a = np.cross(p, rng.normal(size=3))
        a /= np.linalg.norm(a)                          # where the arc is centred
        b = np.cross(p, a)
        off = g.x * F32(p[0]) + g.y * F32(p[1]) + g.z * F32(p[2])
        if wobble is not None:
            off = off + (wobble - 0.5) * F32(rng.uniform(0.02, 0.12))
        along = np.arctan2(g.x * F32(b[0]) + g.y * F32(b[1]) + g.z * F32(b[2]),
                           g.x * F32(a[0]) + g.y * F32(a[1]) + g.z * F32(a[2]))
        half = rng.uniform(*length) * 0.5
        w = width * rng.uniform(0.6, 1.5)
        line = np.exp(-(off / w) ** 2) * np.clip((half - np.abs(along)) / 0.25, 0, 1)
        np.maximum(out, line * rng.uniform(0.5, 1.0), out=out)
        if i % 5 == 4:
            yield
    return out


def voronoi(g, rng, n, x=None, y=None, z=None):
    """Cells on the sphere around n random seeds.  Generator (yields between row blocks);
    returns (gap, cell): how much nearer the nearest seed is than the runner-up - zero on the
    borders, so `gap < w` draws the crack network - and the index of the nearest seed."""
    seeds = rng.normal(size=(n, 3))
    seeds = (seeds / np.linalg.norm(seeds, axis=1, keepdims=True)).astype(F32)
    sx, sy, sz = (np.ascontiguousarray(seeds[:, i]) for i in range(3))
    chunk = max(4, int(48.0 / (1.0 + 0.01 * n)))    # rows a stage: about 2 ms of work whatever n is
    x = g.x if x is None else x
    y = g.y if y is None else y
    z = g.z if z is None else z
    gap = np.empty((g.th, g.tw), F32)
    cell = np.empty((g.th, g.tw), np.int32)
    D, tmp = np.empty((chunk * g.tw, n), F32), np.empty((chunk * g.tw, n), F32)
    for r0 in range(0, g.th, chunk):
        k = min(chunk, g.th - r0) * g.tw
        d, t = D[:k], tmp[:k]
        # the dot products point by seed, written out: a matrix product of this shape is slow
        # in a reference BLAS (twenty times slower than these five passes)
        np.multiply(x[r0:r0 + chunk].reshape(-1, 1), sx, out=d)
        np.multiply(y[r0:r0 + chunk].reshape(-1, 1), sy, out=t)
        d += t
        np.multiply(z[r0:r0 + chunk].reshape(-1, 1), sz, out=t)
        d += t
        c = d.argmax(1)
        rows = np.arange(k)
        best = d[rows, c]
        d[rows, c] = -2.0
        gap[r0:r0 + chunk] = (best - d.max(1)).reshape(-1, g.tw)
        cell[r0:r0 + chunk] = c.reshape(-1, g.tw)
        yield
    return gap, cell


def pack(alb, aux=None, h=None, g=None, bump=1.0):
    """Assemble albedo (3), auxiliary mask (1) and the two bump slopes into one Map."""
    th, tw = alb.shape[:2]
    out = np.zeros((th, tw, 8), F32)            # (six channels, in the eight a Map would pad them to)
    np.clip(alb, 0.0, 1.0, out=out[..., :3])
    if aux is not None:
        out[..., 3] = aux
    if h is not None:
        out[..., 4], out[..., 5] = slopes(h, g, bump)
    return Map(out)


# =============================================================================
# rocky, airless worlds
# =============================================================================
def relief(rng, g, noise, scale, amp):
    """Smooth rolling terrain (height in radii): interpolated noise at half resolution, doubled."""
    return (up2(tri(noise, grid(g.th // 2, g.tw // 2), scale, rng, smooth=True)) - 0.5) * F32(amp)


def bake_rocky(rng, style=None):
    """A cratered world: highlands, dark maria, bowls with lit rims, a few rayed craters."""
    style = style or rng.choice(["lunar", "lunar", "mercurian", "callisto", "sulfur"])
    g = grid()
    n1, n2 = src(rng, 3.1), src(rng, 2.3)
    yield
    base = eq(tri(n1, g, 1.0, rng))
    yield
    mid = tri(n2, g, 2.0, rng)
    yield
    fine = tri(n2, g, 6.0, rng)
    yield
    lowland = smoothstep(0.52, 0.70, eq(tri(n1, g, 0.9, rng)) * 0.8 + mid * 0.2)
    yield
    if style == "sulfur":
        return (yield from _bake_sulfur(rng, g, base, mid, fine, lowland))
    look = {
        #             highland            mare               brightest         mare share, craters, rays, spots
        "lunar": ((0.62, 0.60, 0.57), (0.27, 0.27, 0.29), (0.92, 0.92, 0.90), 1.0, 520, 0.30, 0.05),
        "mercurian": ((0.56, 0.50, 0.44), (0.36, 0.31, 0.28), (0.90, 0.86, 0.78), 0.45, 700, 0.30, 0.05),
        "callisto": ((0.34, 0.29, 0.24), (0.22, 0.19, 0.17), (0.86, 0.88, 0.90), 0.3, 620, 0.5, 0.22),
    }[style]
    hi, mare, bright, mare_k, ncr, ray_k, spot_k = look
    mare_m = lowland * mare_k
    alb = lerp(rgb(hi), rgb(mare), mare_m[..., None]) * (0.80 + 0.40 * mid + 0.16 * (fine - 0.5))[..., None]
    alb = alb.astype(F32)
    yield
    h = relief(rng, g, n1, 2.0, 0.014) * (1 - 0.8 * mare_m)
    yield
    lat, lon, rad = crater_list(rng, ncr, 0.018, 0.28, power=1.3)
    rays = [smoothstep(0.45, 0.8, periodic_noise(2, 256, beta=1.2, seed=int(rng.integers(1 << 30)))[0])
            for _ in range(3)]
    young = np.flatnonzero((rad > 0.025) & (rad < 0.06))
    fresh = set(rng.choice(young, min(len(young), int(rng.integers(2, 6))), replace=False).tolist())
    work = 0.0
    for i in range(ncr):
        # craters in the maria are younger, fewer and shallower: the lava flooded the old ones
        row = min(g.th - 1, int((lat[i] / PI + 0.5) * g.th))
        flooded = mare_m[row, int((lon[i] / (2 * PI) + 0.5) * g.tw) % g.tw]
        if flooded > 0.5 and rng.random() < 0.55 and rad[i] < 0.08:
            continue
        # a bowl only a few texels wide would be pepper noise at the terminator: keep small ones shallow
        depth = rng.uniform(0.55, 1.15) * (1 - 0.4 * flooded) * min(1.0, rad[i] / 0.035) ** 0.7
        if i in fresh:
            stamp_crater(g, h, lat[i], lon[i], rad[i], 1.0, alb, ray_k, rays[i % 3])
        else:
            stamp_crater(g, h, lat[i], lon[i], rad[i], depth, alb, spot_k * rng.random() ** 2)
        work += 1.0 + (rad[i] * (160.0 if i in fresh else 70.0)) ** 2    # big bowls and ray systems cost more
        if work > 40.0:
            work = 0.0
            yield
    alb = np.minimum(alb, rgb(bright))
    yield
    return dict(map=pack(alb, None, h, g, bump=1.7), kt=4.0, bt=0.03, ld=0.0, expo=0.86,
                amb=0.004, flat=0.55, cls="CRATERED WORLD", radius_km=float(rng.uniform(900, 2700)))


def _bake_sulfur(rng, g, base, mid, fine, lowland):
    """An Io: sulphur yellows and whites, black calderas ringed with red fallout, no craters."""
    n3 = src(rng, 2.6)
    yield
    t = eq(tri(n3, g, 1.6, rng) * 0.6 + base * 0.4)
    alb = ramp(t, [(0.0, "#b8632a"), (0.25, "#d99a3a"), (0.5, "#e6c659"), (0.75, "#efe0a0"), (1.0, "#f5f0dc")])
    yield
    alb *= (0.85 + 0.3 * mid)[..., None]
    alb = lerp(alb, rgb("#8f8a5e") * (0.7 + 0.5 * fine)[..., None], (lowland * 0.5)[..., None]).astype(F32)
    h = (base * 0.03 + (mid - 0.5) * 0.02).astype(F32)
    yield
    hot = np.zeros((g.th, g.tw), F32)
    n = int(rng.integers(14, 26))
    lat = np.arcsin(rng.uniform(-0.95, 0.95, n))
    lon = rng.uniform(-PI, PI, n)
    rad = rng.uniform(0.02, 0.075, n) ** 1.0
    for i in range(n):
        rows, cols = _window(g, lat[i], lon[i], rad[i] * 4.2)
        cx, cy, cz = _centre(lat[i], lon[i])
        d = np.arccos(np.clip(g.x[rows, cols] * cx + g.y[rows, cols] * cy + g.z[rows, cols] * cz, -1, 1)) / rad[i]
        d = d * (1 + 0.35 * (mid[rows, cols] - 0.5))          # ragged outlines
        ring = np.exp(-((d - 2.4) / 0.8) ** 2) * (0.75 if i % 3 == 0 else 0.0)   # red plume fallout
        dark = smoothstep(1.15, 0.8, d)
        a = alb[rows, cols]
        a = lerp(a, rgb("#b0341c"), ring[..., None])
        a = lerp(a, rgb("#16110e"), dark[..., None])
        alb[rows, cols] = a
        hot[rows, cols] = np.maximum(hot[rows, cols], smoothstep(0.75, 0.2, d) * (i % 2))
        h[rows, cols] -= (dark * rad[i] * 0.25).astype(F32)
        if i % 5 == 4:
            yield
    yield
    return dict(map=pack(alb, hot * 0.55, h, g, bump=3.0), kt=6.0, bt=0.03, ld=0.0, expo=0.80, amb=0.004,
                flat=0.5, emis=((1.0, 0.42, 0.10), 0.5), cls="SULPHUR MOON",
                radius_km=float(rng.uniform(1300, 2200)))


def soften(a, n=1):
    """A small wrap-around box blur (n passes of 3x3), for bump heights cut from crisp masks."""
    for _ in range(n):
        a = (a + np.roll(a, 1, 1) + np.roll(a, -1, 1)) * F32(1 / 3)
        b = a.copy()
        b[1:-1] = (a[1:-1] + a[:-2] + a[2:]) * F32(1 / 3)
        a = b
    return a


def spot(g, lat0, lon0, r):
    """Texel block around a spot: rows, cols, distance from its centre in units of r, azimuth."""
    rows, cols = _window(g, lat0, lon0, r)
    cx, cy, cz = _centre(lat0, lon0)
    gx, gy, gz = g.x[rows, cols], g.y[rows, cols], g.z[rows, cols]
    d = np.arccos(np.clip(gx * cx + gy * cy + gz * cz, -1, 1)) / r
    az = np.arctan2(-gx * math.sin(lat0) * math.cos(lon0) + gy * math.cos(lat0) - gz * math.sin(lat0) * math.sin(lon0),
                    -gx * math.sin(lon0) + gz * math.cos(lon0))
    return rows, cols, d.astype(F32), az.astype(F32)


# =============================================================================
# worlds with air
# =============================================================================
def bake_ocean(rng):
    """Seas and continents under a drifting cloud deck: biomes by climate, ice caps, weather."""
    g = grid()
    n1, n2, n3 = src(rng, 3.0), src(rng, 2.4), src(rng, 2.8)
    yield
    wx = tri(n3, g, 1.3, rng)
    yield
    wz = tri(n3, g, 1.3, rng)
    yield
    hc = tri(n1, g, 0.85, rng, x=g.x + (wx - 0.5) * F32(0.3), z=g.z + (wz - 0.5) * F32(0.3))
    yield
    hd = tri(n2, g, 2.6, rng)
    yield
    h = eq(hc * 0.74 + hd * 0.26)
    sea = float(rng.uniform(0.56, 0.74))
    land = smoothstep(sea - 0.006, sea + 0.006, h)
    elev = np.clip((h - sea) / (1 - sea), 0, 1)
    depth = np.clip((sea - h) / sea, 0, 1)
    alat = np.broadcast_to((np.abs(g.lat) / (PI / 2))[:, None], h.shape)
    yield
    moist = eq(tri(n3, g, 1.7, rng))
    yield
    fine = tri(n2, g, 7.0, rng)
    yield
    temp = 1.0 - alat ** 1.6 * 1.12 - elev * 0.38 + (hd - 0.5) * 0.18
    look = rng.choice(["terran", "terran", "terran", "archipelago", "amber"])
    if look == "archipelago":
        sea = 0.0                                   # (colours only: the land mask is already cut)
    seac = ramp(depth, [(0.0, "#2f8f93"), (0.06, "#16607f"), (0.25, "#0c3566"), (1.0, "#061a40")])
    if look == "amber":                             # rust-red vegetation under a paler sun
        veg, lush, dry = rgb("#6a3a1c"), rgb("#4a1a16"), rgb("#b08a52")
    else:
        veg, lush, dry = rgb("#4a6a26"), rgb("#16401a"), rgb("#b89a5c")
    yield
    col = np.empty(h.shape + (3,), F32)
    col[:] = veg
    col = lerp(col, dry, (smoothstep(0.52, 0.30, moist) * smoothstep(0.42, 0.62, temp))[..., None])
    col = lerp(col, lush, (smoothstep(0.45, 0.70, moist) * smoothstep(0.38, 0.58, temp))[..., None])
    yield
    col = lerp(col, rgb("#6a5c50"), smoothstep(0.42, 0.75, elev)[..., None])
    col = lerp(col, rgb("#6f6a58"), smoothstep(0.30, 0.14, temp)[..., None])
    col = lerp(col, rgb("#e6eaf0"), smoothstep(0.13, 0.04, temp)[..., None])
    col *= (0.86 + 0.28 * fine)[..., None]
    yield
    alb = lerp(seac, col, land[..., None])
    ice = smoothstep(0.80, 0.86, alat + (hd - 0.5) * 0.16 + (moist - 0.5) * 0.05)
    alb = lerp(alb, rgb("#e9eef4") * (0.9 + 0.1 * fine)[..., None], ice[..., None]).astype(F32)
    water = (1 - land) * (1 - ice) + ice * 0.2
    hb = soften(elev * land * 0.05 + ice * 0.004, 1)
    yield
    # --- weather: a swirled deck, thicker along the equator and the storm tracks, with cyclones
    gh = grid(g.th // 2, g.tw // 2)
    cw = tri(n3, gh, 2.0, rng, smooth=True)
    cv2 = tri(n3, gh, 2.0, rng, smooth=True)
    yield
    c1 = tri(n2, gh, 1.4, rng, x=gh.x + (cw - 0.5) * F32(0.55), y=gh.y + (cv2 - 0.5) * F32(0.3), smooth=True)
    c2 = tri(n1, gh, 3.6, rng, x=gh.x + (cv2 - 0.5) * F32(0.3), z=gh.z + (cw - 0.5) * F32(0.3), smooth=True)
    yield
    belt = np.cos(gh.lat * 6.4)[:, None] * 0.07
    cov = eq(c1 * 0.64 + c2 * 0.36) + belt
    cloud = smoothstep(0.56, 0.90, cov) ** 1.2
    for _ in range(int(rng.integers(4, 9))):
        lat0 = float(rng.choice([-1, 1]) * rng.uniform(0.5, 1.05))
        r = float(rng.uniform(0.18, 0.34))
        rows, cols, d, az = spot(gh, lat0, float(rng.uniform(-PI, PI)), r * 1.2)
        arms = 0.5 + 0.5 * np.cos(2 * az + math.copysign(7.5, lat0) * np.sqrt(d) + float(rng.uniform(0, 6.28)))
        swirl = smoothstep(1.0, 0.25, d) * (0.2 + 0.8 * arms ** 2) * smoothstep(0.03, 0.14, d)
        cloud[rows, cols] = np.maximum(cloud[rows, cols] * (1 - 0.7 * smoothstep(1.0, 0.5, d)), swirl)
    yield
    # fine wisps break up the edges without speckling the deck
    cloud = up2(cloud) * (0.62 + 0.76 * soften(fine, 1))
    cloud = Map((np.clip(cloud, 0, 1) * float(rng.uniform(0.82, 0.97))).astype(F32))
    yield
    blue = look != "amber"
    return dict(map=pack(alb, water, hb, g, bump=0.9), clouds=cloud, cloud_rate=float(rng.uniform(0.0006, 0.0012)),
                kt=2.6, bt=0.10, flat=0.12, ld=0.18, expo=0.9, amb=0.014, spec=(160.0, 0.7, (1.0, 0.93, 0.8)),
                atm=dict(col=(0.30, 0.56, 1.0) if blue else (0.55, 0.62, 0.95), rim=0.50, pw=3, halo=0.035,
                         veil=0.30, dusk=(1.0, 0.70, 0.52), twi=(0.07, 0.10), glow=0.045),
                cls="OCEAN WORLD", radius_km=float(rng.uniform(5200, 7600)))


DESERTS = {
    "rust": [(0.0, "#4a2012"), (0.3, "#8a4424"), (0.55, "#b5693a"), (0.8, "#d29a62"), (1.0, "#e6c592")],
    "gold": [(0.0, "#6a4a22"), (0.3, "#a87c3a"), (0.6, "#d0a658"), (0.85, "#e6cf8e"), (1.0, "#f2e6bc")],
    "salt": [(0.0, "#5c4a40"), (0.35, "#9a8068"), (0.6, "#c8b79c"), (0.85, "#e6dcc8"), (1.0, "#f4efe4")],
    "umber": [(0.0, "#2c1c1a"), (0.3, "#5a3a30"), (0.6, "#8a6450"), (0.85, "#b8967a"), (1.0, "#d8c0a0")],
}


def bake_desert(rng):
    """A dry world: dune seas and dark basalt provinces, a canyon system, worn craters, small caps."""
    g = grid()
    n1, n2 = src(rng, 3.0), src(rng, 2.3)
    yield
    base = eq(tri(n1, g, 1.0, rng))
    yield
    mid = tri(n2, g, 2.2, rng)
    yield
    fine = tri(n2, g, 7.0, rng)
    yield
    name = str(rng.choice(list(DESERTS)))
    alb = ramp(eq(base * 0.62 + mid * 0.38), DESERTS[name])
    yield
    dark = smoothstep(0.60, 0.78, eq(tri(n1, g, 0.8, rng)) * 0.85 + mid * 0.15)
    yield
    alb = lerp(alb, alb * rgb("#5a4a48") * 1.4, (dark * 0.75)[..., None])
    # wind streaks: the fine grain smeared along latitude
    streak = (fine + np.roll(fine, 1, 1) + np.roll(fine, 2, 1) + np.roll(fine, 3, 1)) * 0.25
    alb *= (0.86 + 0.28 * streak)[..., None]
    yield
    h = relief(rng, g, n1, 2.2, 0.03)
    yield
    arcs = yield from great_arcs(g, rng, int(rng.integers(2, 5)), 0.016, (0.5, 1.5), wobble=mid)
    yield
    alb *= (1 - 0.5 * arcs)[..., None]
    h -= arcs * 0.02
    lat, lon, rad = crater_list(rng, 110, 0.02, 0.2, power=1.3)
    for i in range(len(rad)):                              # (biggest first: the early ones cost the most)
        stamp_crater(g, h, lat[i], lon[i], rad[i], rng.uniform(0.2, 0.55) * min(1.0, rad[i] / 0.04))
        if i < 24 and i % 6 == 5 or i % 24 == 23:
            yield
    yield
    for _ in range(int(rng.integers(1, 4))):               # shield volcanoes with a dark caldera
        r = float(rng.uniform(0.07, 0.14))
        rows, cols, d, az = spot(g, float(rng.uniform(-0.8, 0.8)), float(rng.uniform(-PI, PI)), r * 1.5)
        h[rows, cols] += (np.clip(1 - d, 0, 1) ** 1.5 * r * 0.35 - smoothstep(0.16, 0.08, d) * r * 0.12).astype(F32)
        alb[rows, cols] *= (1 - 0.3 * smoothstep(1.2, 0.3, d) * (0.6 + 0.4 * np.cos(az * 9 + d * 5)))[..., None]
    alat = np.broadcast_to((np.abs(g.lat) / (PI / 2))[:, None], base.shape)
    cap = smoothstep(0.86, 0.91, alat + (mid - 0.5) * 0.14) * float(rng.uniform(0.3, 1.0))
    alb = lerp(alb, rgb("#f2efe8"), cap[..., None]).astype(F32)
    yield
    air = {"rust": (0.95, 0.62, 0.42), "gold": (0.95, 0.78, 0.5), "salt": (0.7, 0.8, 0.95),
           "umber": (0.8, 0.6, 0.5)}[name]
    return dict(map=pack(alb, None, h, g, bump=1.5), kt=3.6, bt=0.05, flat=0.35, ld=0.1, expo=0.86, amb=0.010,
                atm=dict(col=air, rim=0.26, pw=3, halo=0.02, veil=0.12, twi=(0.04, 0.08), glow=0.03),
                cls="DESERT WORLD",
                radius_km=float(rng.uniform(2400, 5600)))


def bake_ice(rng, style=None):
    """A frozen world: bright plains scored with dark lineae, or pale glaciers over rusty ground."""
    style = style or str(rng.choice(["europa", "europa", "glacier", "snowball"]))
    g = grid()
    n1, n2 = src(rng, 3.0), src(rng, 2.3)
    yield
    base = eq(tri(n1, g, 1.0, rng))
    yield
    mid = tri(n2, g, 2.4, rng)
    yield
    fine = tri(n2, g, 7.0, rng)
    yield
    h = relief(rng, g, n1, 2.5, 0.01)
    yield
    atm = None
    if style == "glacier":
        # rusty highlands, a few great pale basins, dark maculae along the equator, a blue haze
        alb = ramp(eq(base * 0.5 + mid * 0.5),
                   [(0.0, "#4a2e26"), (0.4, "#8a5e48"), (0.75, "#b89478"), (1.0, "#d8c4a8")])
        yield
        basin = smoothstep(0.62, 0.70, eq(tri(n1, g, 0.7, rng)))
        yield
        alb = lerp(alb, rgb("#efe9da") * (0.93 + 0.1 * fine)[..., None], basin[..., None])
        mac = smoothstep(0.68, 0.8, eq(tri(n1, g, 1.4, rng))) * np.exp(-(g.lat / 0.35) ** 2)[:, None] * (1 - basin)
        yield
        alb = lerp(alb, rgb("#33201c"), (mac * 0.85)[..., None])
        h *= (1 - 0.9 * basin)
        yield
        ncr, kcr = 120, 1 - basin
        atm = dict(col=(0.45, 0.66, 1.0), rim=0.30, pw=2, halo=0.05, veil=0.0, twi=(0.03, 0.08), glow=0.035)
        cls = "ICE DWARF"
    else:
        tone = [(0.0, "#b3c2d2"), (0.5, "#dce4ec"), (1.0, "#f3f5f7")] if style == "europa" else \
               [(0.0, "#c2d6e8"), (0.5, "#e2ecf4"), (1.0, "#f6f8fa")]
        alb = ramp(eq(mid * 0.7 + base * 0.3), tone)
        yield
        chaos = smoothstep(0.60, 0.80, eq(tri(n1, g, 1.2, rng)))
        yield
        stain = rgb("#a17a58") if style == "europa" else rgb("#7fb4dc")
        alb = lerp(alb, stain * (0.8 + 0.4 * fine)[..., None],
                   (chaos * (0.55 if style == "europa" else 0.35))[..., None])
        yield
        arcs = yield from great_arcs(g, rng, 40 if style == "europa" else 22, 0.008, (0.5, 2.6), wobble=mid)
        yield
        alb = lerp(alb, rgb("#855338") if style == "europa" else rgb("#4f93c8"), (arcs * 0.8)[..., None])
        h += arcs * 0.0035
        ncr, kcr = 30, None
        cls = "ICE WORLD"
    lat, lon, rad = crater_list(rng, ncr, 0.02, 0.14, power=1.4)
    for i in range(ncr):
        row = min(g.th - 1, int((lat[i] / PI + 0.5) * g.th))
        if kcr is not None and kcr[row, int((lon[i] / (2 * PI) + 0.5) * g.tw) % g.tw] < 0.5:
            continue
        stamp_crater(g, h, lat[i], lon[i], rad[i], rng.uniform(0.3, 0.7) * min(1.0, rad[i] / 0.04), alb, 0.06)
        if i % 10 == 9:
            yield
    alb = alb.astype(F32)
    yield
    sheen = np.full(base.shape, 0.6, F32)
    # (exposed a little lower than the other worlds: fresh ice is the brightest thing a pass can bring,
    # and at closest approach it can light a quarter of the window in a dark room)
    return dict(map=pack(alb, sheen, h, g, bump=1.5), kt=4.5, bt=0.03, flat=0.45, ld=0.05, expo=0.68,
                amb=0.004, spec=(9.0, 0.16, (0.85, 0.93, 1.0)), atm=atm, sun=(1.0, 0.98, 0.96), cls=cls,
                radius_km=float(rng.uniform(700, 2800)))


def bake_lava(rng):
    """A molten world: dark crust plates split by glowing rifts, magma seas with rafts of crust,
    open vents - all of it lighting the night side."""
    g = grid()
    gh = grid(g.th // 2, g.tw // 2)
    n1, n2, n3 = src(rng, 3.0), src(rng, 2.5), src(rng, 2.2)
    yield
    # wobble the sample positions so plate borders run crooked instead of ruler-straight
    wob = [up2(tri(n1, gh, 2.2, rng, smooth=True)) - 0.5 for _ in range(3)]
    yield
    wx, wy, wz = g.x + wob[0] * F32(0.3), g.y + wob[1] * F32(0.3), g.z + wob[2] * F32(0.3)
    yield
    gap1, cell1 = yield from voronoi(g, rng, int(rng.integers(26, 44)), wx, wy, wz)
    fx, fy, fz = g.x + wob[1] * F32(0.15), g.y + wob[2] * F32(0.15), g.z + wob[0] * F32(0.15)
    yield
    gap2, cell2 = yield from voronoi(g, rng, int(rng.integers(150, 240)), fx, fy, fz)
    mid = tri(n3, g, 2.5, rng)
    yield
    low = eq(up2(tri(n1, gh, 0.9, rng, smooth=True)))
    yield
    region = smoothstep(0.70, 0.30, low)                                # where the crust is thin
    rift = smoothstep(0.016, 0.0, gap1)                                 # the great rifts between plates
    seam = smoothstep(0.008, 0.0, gap2) * region                        # hairline seams, where it is thin
    # a few plates have foundered into magma seas: small rafts of crust float there
    molten = (rng.random(int(cell1.max()) + 1) < 0.10)[cell1] * smoothstep(0.0, 0.012, gap1)
    sea = molten * (0.16 + 0.74 * smoothstep(0.02, 0.0, gap2))
    yield
    heat = np.maximum(np.maximum(rift * (0.5 + 0.5 * region), seam * 0.55), sea)
    for _ in range(int(rng.integers(3, 9))):                 # open vents with a glowing apron
        rows, cols, d, az = spot(g, float(np.arcsin(rng.uniform(-0.9, 0.9))), float(rng.uniform(-PI, PI)),
                                 float(rng.uniform(0.04, 0.08)))
        heat[rows, cols] = np.maximum(heat[rows, cols], smoothstep(1.0, 0.0, d) ** 2)
    heat = np.clip(heat, 0, 1).astype(F32)
    yield
    plate = rng.uniform(0.75, 1.2, int(cell1.max()) + 1).astype(F32)[cell1]      # each plate its own grey
    alb = ramp(eq(mid), [(0.0, "#141110"), (0.5, "#2c2422"), (1.0, "#58483f")])
    yield
    alb *= (plate * (0.8 + 0.4 * tri(n3, g, 7.0, rng)))[..., None]
    alb = lerp(alb, alb * rgb("#7a6a66") * 2.0, (smoothstep(0.55, 0.85, low) * 0.6)[..., None])   # ashy highlands
    alb *= (1 - 0.9 * heat)[..., None]
    alb = alb.astype(F32)
    yield
    h = relief(rng, g, n1, 2.4, 0.02) - soften(np.maximum(rift, molten), 1) * 0.012
    yield
    return dict(map=pack(alb, heat, h, g, bump=1.5), kt=4.0, bt=0.04, flat=0.3, ld=0.1, expo=0.95,
                amb=0.002, emis=((0.95, 0.27, 0.03), 0.9, (0.30, 0.45, 0.22)),
                atm=dict(col=(1.0, 0.40, 0.14), rim=0.16, pw=3, halo=0.03, veil=0.0, glow=0.07),
                cls="LAVA WORLD", radius_km=float(rng.uniform(2800, 6800)))


# =============================================================================
# gas giants, rings, moons
# =============================================================================
GIANTS = {
    #          belts (dark) ................. zones (light)          storm      polar      rim air
    "jovian": (["#4f3223", "#8f5a38", "#c08f62", "#e2caa2", "#f3e7d0"], "#b8482a", "#6b5a52", (0.95, 0.85, 0.7)),
    "saturnian": (["#8f7748", "#b89c62", "#d3bb80", "#e6d5a2", "#f1e6c4"], "#e8dcc0", "#8c8266", (0.95, 0.9, 0.7)),
    "neptunian": (["#0d1f58", "#173a94", "#2a5fc4", "#4f8ce0", "#9cc6f2"], "#081238", "#12266a", (0.4, 0.6, 1.0)),
    "uranian": (["#4fa3a8", "#6fbcbc", "#8fd0cc", "#a8dfd8", "#c4ece6"], "#e8f6f4", "#5aa6b0", (0.6, 0.95, 0.95)),
    "crimson": (["#24080e", "#5c121c", "#96302a", "#c9603a", "#e8a064"], "#f0c080", "#3a0e18", (1.0, 0.5, 0.35)),
    "lavender": (["#2a2050", "#51408c", "#8168ba", "#b6a2dc", "#e6dcf4"], "#f4eefc", "#3a2c66", (0.75, 0.65, 1.0)),
    "viridian": (["#0e3530", "#1c6052", "#4a9a74", "#98cc98", "#dcecc0"], "#f0f4d0", "#164a44", (0.6, 1.0, 0.8)),
    "umber": (["#33240f", "#6e4f1a", "#a87c2a", "#d6b458", "#f0e4a4"], "#7a2c14", "#4a3a20", (1.0, 0.85, 0.5)),
}


def _noise1(rng, n, beta):
    return periodic_noise(2, n, beta=beta, seed=int(rng.integers(1 << 30)))[0]


def bake_gas(rng, style=None, ringed=None):
    """A gas giant: a band profile over latitude (looked up through sheared turbulence by the
    shader), storm ovals the bands flow around, and each latitude's own zonal wind."""
    style = style or str(rng.choice(list(GIANTS)))
    stops, storm_c, polar_c, air = GIANTS[style]
    g = grid()
    NB = 2048
    lat = np.linspace(-PI / 2, PI / 2, NB).astype(F32)
    # --- belts and zones: random-width bands, alternately dark and light, widest at the equator
    calm = style in ("uranian", "saturnian")
    edges, tones = [-PI / 2], []
    x, light = -PI / 2, bool(rng.integers(2))
    while x < PI / 2:
        wdt = rng.uniform(0.07, 0.19) * (0.55 + 0.75 * math.cos(x) ** 2) * (1.5 if calm else 1.0)
        x += wdt
        edges.append(min(x, PI / 2))
        tones.append(rng.uniform(0.58, 0.98) if light else rng.uniform(0.06, 0.45))
        light = not light
    tone = np.zeros(NB, F32)
    for i, tn in enumerate(tones):
        soft = rng.uniform(0.012, 0.045)
        tone += tn * (smoothstep(edges[i] - soft, edges[i] + soft, lat)
                      - smoothstep(edges[i + 1] - soft, edges[i + 1] + soft, lat))
    tone += (_noise1(rng, NB, 1.6) - 0.5) * 0.34 + (_noise1(rng, NB, 0.8) - 0.5) * 0.12
    if calm:
        tone = 0.55 + (tone - 0.55) * 0.45
    hue = _noise1(rng, NB, 2.5)                               # slow colour drift between the hemispheres
    cols = np.array([rgb(c) for c in stops])
    prof = ramp(np.clip(tone, 0, 1), list(zip(np.linspace(0, 1, len(stops)), stops)))
    prof = lerp(prof, prof * (rgb(storm_c) * 0.6 + 0.6), (smoothstep(0.55, 0.9, hue) * 0.35)[:, None])
    pole = smoothstep(0.95, 1.4, np.abs(lat))[:, None]
    prof = lerp(prof, rgb(polar_c) * (0.8 + 0.4 * tone[:, None]), pole * 0.85).astype(F32)
    bands = [prof]
    while len(bands[-1]) > 32:
        bands.append(bands[-1].reshape(-1, 2, 3).mean(1))
    yield
    # --- turbulence and fine streaks, both stretched along the wind (the shader shears them
    # with the zonal jets)
    seed = int(rng.integers(1 << 30))
    turb = periodic_noise(g.th, g.tw, beta=3.3, seed=seed, aspect=0.4)
    turb = (turb - turb.mean()) / (4.0 * turb.std())
    yield
    streak = periodic_noise(g.th, g.tw, beta=1.9, seed=seed + 1, aspect=0.12)
    yield
    row_lat = g.lat
    # more churn where belts meet zones, less inside the calm bands - but changing gently from
    # row to row: a jump in amplitude would itself fold the bands into ribbons
    dtone = np.abs(np.gradient(np.interp(row_lat, lat, tone)))
    churn = np.clip(0.45 + dtone / max(1e-6, np.percentile(dtone, 90)), 0.45, 1.5)
    churn = np.convolve(np.pad(churn, 8, mode="edge"), np.hanning(17) / np.hanning(17).sum(), "valid")
    churn *= 0.35 if calm else 1.0
    flow = Map(np.stack([0.5 + turb * churn[:, None], streak], -1))
    yield
    # --- zonal wind: alternating jets, a fast equator
    jets = (_noise1(rng, g.th, 2.2) - 0.5) * 0.5 + 0.10 * np.exp(-(row_lat / 0.22) ** 2)
    # --- storms: ovals the bands bend around, riding their latitude's wind.  The decal holds
    # their premultiplied colour, coverage, and how far they push the band lookup aside.
    dec = np.zeros((g.th, g.tw, 8), F32)                      # (five channels, padded as a Map wants them)
    disp = 0.062 if not calm else 0.04

    def oval(lon0, lat0, a, b, colour, strength=1.0, collar=0.35):
        # only the block of texels the oval and its wake can reach
        i0, i1 = np.clip(((np.array([lat0 - 3.2 * b, lat0 + 3.2 * b]) / PI + 0.5) * g.th).astype(int), 0, g.th)
        half = min(g.tw // 2, int(3.2 * a / max(0.2, math.cos(lat0)) / (2 * PI) * g.tw) + 2)
        j0 = int((lon0 / (2 * PI) + 0.5) * g.tw)
        rows, cols = np.arange(i0, i1)[:, None], (np.arange(j0 - half, j0 + half + 1) % g.tw)[None, :]
        dx = ((g.lon[cols] - lon0 + PI) % (2 * PI) - PI) * math.cos(lat0) / a
        dy = (row_lat[rows] - lat0) / b
        e = np.sqrt(dx * dx + dy * dy)
        swirl = 0.84 + 0.16 * np.cos(np.arctan2(dy, dx) * 2 + e * 6.5)
        al = smoothstep(1.05, 0.55, e) * strength
        ring = np.exp(-((e - 1.05) / 0.2) ** 2) * collar * strength
        d = dec[rows, cols]
        d[..., :3] *= (1 - al - ring * (1 - al))[..., None]
        d[..., 3] = d[..., 3] * (1 - al) * (1 - ring) + al + ring * (1 - al)
        d[..., :3] += (al * swirl)[..., None] * rgb(colour) + (ring * (1 - al))[..., None] * rgb("#f2eadc")
        # streamlines part around the oval: pull the band lookup toward it
        d[..., 4] -= np.tanh(dy * 2.2) * np.exp(-0.5 * e * e) * smoothstep(2.1, 1.2, e) * (0.8 * b / PI)
        dec[rows, cols] = d
        # every row the decal touches rides one wind, or the jets would shear it to ribbons
        jets[:] = lerp(jets, jets[int((lat0 / PI + 0.5) * g.th)], smoothstep(2.9 * b, 2.2 * b, np.abs(row_lat - lat0)))

    nst = int(rng.integers(0, 3)) if not calm else int(rng.integers(0, 2))
    for _ in range(nst):
        a = float(rng.uniform(0.13, 0.30))
        oval(float(rng.uniform(-PI, PI)), float(rng.choice([-1, 1]) * rng.uniform(0.2, 0.75)), a,
             a * float(rng.uniform(0.45, 0.65)), storm_c, 0.85, 0.15)
    yield
    if rng.random() < 0.6:                                    # a string of pearls: small white ovals
        lat0 = float(rng.choice([-1, 1]) * rng.uniform(0.35, 0.9))
        lon0, n = float(rng.uniform(-PI, PI)), int(rng.integers(4, 10))
        for i in range(n):
            a = float(rng.uniform(0.035, 0.06))
            oval(lon0 + i * float(rng.uniform(0.2, 0.3)), lat0 + float(rng.normal(0, 0.01)), a, a * 0.7,
                 "#f4efe6", 0.75, 0.0)
    yield
    omega0 = float(rng.uniform(1 / 420.0, 1 / 260.0)) * float(rng.choice([-1, 1]))   # turns per second
    m = Map(dec)
    jet, j = [], (jets * omega0).astype(F32)                  # each row's wind over the mean spin, per level
    for _ in m.levels:
        jet.append(j)
        j = j.reshape(-1, 2).mean(1) if len(j) > 1 else j
    yield
    out = dict(map=m, flow=flow, bands=bands, disp=disp, omega0=omega0, jet=jet, kt=2.3, bt=0.07, flat=0.35, ld=0.6,
               expo=0.92, amb=0.02, bump=0.0,
               atm=dict(col=air, rim=0.20, pw=4, halo=0.012, veil=0.25, wrap=1.3, twi=(0.06, 0.15), glow=0.03),
               cls="GAS GIANT" if style not in ("neptunian", "uranian") else "ICE GIANT",
               radius_km=float(rng.uniform(24000, 71000)), style=style)
    if ringed if ringed is not None else rng.random() < 0.45:
        out["ring"] = bake_ring(rng, style)
        out["cls"] = "RINGED GIANT"
    return out


def bake_ring(rng, style="jovian"):
    """Optical depth and colour of a ring system over radius: broad rings, gaps, fine grooves."""
    from .viewport_bodies import Ring
    n = 512
    x = np.linspace(0, 1, n).astype(F32)
    cuts = np.sort(np.concatenate([[0.0, 1.0], rng.uniform(0.12, 0.9, int(rng.integers(2, 5)))]))
    tau = np.zeros(n, F32)
    for i in range(len(cuts) - 1):
        level = float(rng.choice([rng.uniform(0.06, 0.25), rng.uniform(0.5, 1.6), rng.uniform(0.25, 0.7)]))
        tau += level * (smoothstep(cuts[i] - 0.006, cuts[i] + 0.006, x)
                        - smoothstep(cuts[i + 1] - 0.006, cuts[i + 1] + 0.006, x))
    if tau.max() < 0.6:                                       # always one substantial ring
        tau *= 0.9 / max(float(tau.max()), 1e-3)
    tau *= 0.6 + 0.8 * _noise1(rng, n, 1.4)
    tau *= 1 - 0.75 * smoothstep(0.72, 0.9, _noise1(rng, n, 0.4))         # fine grooves
    for _ in range(int(rng.integers(1, 4))):                              # clean gaps
        c, wd = float(rng.uniform(0.2, 0.9)), float(rng.uniform(0.012, 0.045))
        tau *= 1 - 0.97 * np.exp(-((x - c) / wd) ** 4)
    tau *= smoothstep(0.0, 0.1, x) * smoothstep(1.0, 0.985, x)            # faint inner edge, sharp outer
    tint = {"jovian": (0.78, 0.66, 0.55), "saturnian": (0.92, 0.84, 0.66), "neptunian": (0.62, 0.72, 0.9),
            "uranian": (0.66, 0.78, 0.82), "crimson": (0.85, 0.62, 0.5), "lavender": (0.82, 0.78, 0.92),
            "viridian": (0.8, 0.86, 0.72), "umber": (0.9, 0.78, 0.55)}.get(style, (0.9, 0.84, 0.7))
    shade = 0.72 + 0.4 * _noise1(rng, n, 2.0)
    col = rgb(tint)[None, :] * shade[:, None] * (0.8 + 0.2 * smoothstep(0.0, 0.6, tau))[:, None]
    lut = np.concatenate([np.clip(col, 0, 1), tau[:, None]], 1).astype(F32)
    rin = float(rng.uniform(1.22, 1.5))
    return Ring(lut, rin, rin + float(rng.uniform(0.6, 1.05)))


MOON_TINTS = ["#8e8a82", "#a89880", "#b8b4ac", "#9a6e48", "#b0a050", "#70767e", "#a4b2be"]


def bake_moon(rng):
    """A small companion moon: mottled, lightly cratered, on a low-resolution map."""
    g = grid(64, 128)
    n = src(rng, 2.6, 128)
    mott = tri(n, g, 1.4, rng)
    tint = rgb(str(rng.choice(MOON_TINTS)))
    alb = (tint[None, None, :] * (0.55 + 0.75 * mott)[..., None]).astype(F32)
    dark = smoothstep(0.6, 0.7, tri(n, g, 0.9, rng))
    alb *= (1 - 0.45 * dark)[..., None]
    h = np.zeros(mott.shape, F32)
    lat, lon, rad = crater_list(rng, 30, 0.07, 0.4, power=1.3)
    for i in range(len(rad)):
        stamp_crater(g, h, lat[i], lon[i], rad[i], 0.8)
    return dict(map=pack(alb, None, h, g, bump=1.3), kt=5.0, bt=0.03, flat=0.5, expo=0.9, amb=0.003, cls="MOON")


# =============================================================================
# asteroids
# =============================================================================
ROCK_TYPES = {      # colour, albedo swing
    "carbon": ((0.50, 0.49, 0.50), 0.30), "stony": ((0.66, 0.56, 0.46), 0.35),
    "metal": ((0.66, 0.66, 0.70), 0.22), "rust": ((0.62, 0.44, 0.34), 0.35),
}


def bake_rock(rng, size=128, kind=None):
    """Radius-over-direction map of a lumpy, faceted, cratered rock (see viewport_bodies.Rock)."""
    kind = kind or str(rng.choice(list(ROCK_TYPES)))
    g = grid(size, size * 2)
    n1, n2 = src(rng, 3.2, 128), src(rng, 2.4, 128)
    rho = 1.0 + (tri(n1, g, 0.7, rng, smooth=True) - 0.5) * 0.62 + (tri(n1, g, 1.6, rng, smooth=True) - 0.5) * 0.18
    yield
    # a few flat faces: clip against random planes, like a chipped stone
    for _ in range(int(rng.integers(2, 7))):
        nrm = rng.normal(size=3)
        nrm /= np.linalg.norm(nrm)
        cosang = g.x * F32(nrm[0]) + g.y * F32(nrm[1]) + g.z * F32(nrm[2])
        plane = float(rng.uniform(0.72, 1.0)) / np.maximum(cosang, 0.05)
        rho = np.minimum(rho, plane * 0.6 + rho * 0.4)
    yield
    h = np.zeros(rho.shape, F32)
    lat, lon, rad = crater_list(rng, int(rng.integers(8, 22)), 0.14, 0.7, power=1.0)
    for i in range(len(rad)):
        stamp_crater(g, h, lat[i], lon[i], rad[i], rng.uniform(0.35, 0.8))
        if i % 4 == 3:
            yield
    yield
    rho = soften((rho + h * 0.5 + (tri(n2, g, 3.0, rng, smooth=True) - 0.5) * 0.03).astype(F32), 1)
    rho = np.minimum(rho / float(np.percentile(rho, 97)), 1.24)       # Rock.BOUND
    yield
    de, dn = slopes(rho, g)
    tint, swing = ROCK_TYPES[kind]
    alb = (1.0 - swing * 0.5) + swing * (tri(n2, g, 2.2, rng) - 0.5) * 2.0 + 0.10 * (tri(n2, g, 7.0, rng) - 0.5)
    alb -= np.clip(-h * 1.5, 0, 0.15)                          # crater floors a little darker
    tex = np.stack([rho, de, dn, np.clip(alb, 0.25, 1.2)], -1).astype(F32)
    stretch = np.sort(rng.uniform(0.55, 1.0, 3))[::-1].copy()
    stretch[0] = 1.0
    return dict(map=Map(tex), axes=tuple(stretch), colour=tint, kind=kind)


# =============================================================================
# stars
# =============================================================================
STARS = {       # disc colour, glow colour, class label, radius range (km), exposure of the disc
    "red": ((1.0, 0.40, 0.18), (1.0, 0.36, 0.16), "RED DWARF", (90e3, 260e3), 0.95),
    "orange": ((1.0, 0.60, 0.30), (1.0, 0.55, 0.26), "ORANGE DWARF", (420e3, 560e3), 0.92),
    "yellow": ((1.0, 0.84, 0.58), (1.0, 0.80, 0.52), "YELLOW DWARF", (600e3, 800e3), 0.86),
    "blue": ((0.70, 0.83, 1.0), (0.55, 0.72, 1.0), "WHITE STAR", (900e3, 1500e3), 0.80),
}


def bake_star(rng, style=None):
    """A star's face: granulation, a few spot groups along its active latitudes."""
    style = style or str(rng.choice(["red", "red", "orange", "orange", "yellow", "blue"]))
    disc, glow, cls, (r0, r1), expo = STARS[style]
    g = grid(128, 256)
    n = src(rng, 2.0, 128)
    gran = tri(n, g, 5.0, rng)
    cells = tri(n, g, 1.8, rng)
    yield
    bright = 0.76 + 0.20 * gran + 0.16 * cells
    # spot groups: broad and soft - on a disc a dozen pixels across, a small black umbra would be
    # one dead pixel
    for _ in range(int(rng.integers(2, 9)) if style in ("red", "orange") else int(rng.integers(0, 4))):
        lat0 = float(rng.choice([-1, 1]) * rng.uniform(0.1, 0.6))
        r = float(rng.uniform(0.10, 0.26))
        rows, cols, d, az = spot(g, lat0, float(rng.uniform(-PI, PI)), r * 1.6)
        d = d * 1.6 * (1 + 0.5 * (gran[rows, cols] - 0.5))
        bright[rows, cols] *= 1 - 0.22 * smoothstep(1.5, 0.7, d) - 0.2 * smoothstep(0.8, 0.3, d)
    alb = np.clip(bright, 0, 1.05)[..., None] * rgb(disc)
    cool = np.clip(bright, 0, 1)
    alb[..., 1] *= cool ** 0.25                                # cooler patches run a little redder
    alb[..., 2] *= cool ** 0.5
    out = np.zeros((g.th, g.tw, 8), F32)
    out[..., :3] = np.clip(alb, 0, 1)
    # (limb darkening as a star's is: dimmer and redder toward the edge, which is what makes the
    # disc a ball of light and not a paper circle)
    return dict(map=Map(out), shine=True, ld=0.62, limb=(1.0, 0.86, 0.70), expo=expo, bump=0.0, cls=cls, glow=glow,
                style=style, radius_km=float(rng.uniform(r0, r1)))
