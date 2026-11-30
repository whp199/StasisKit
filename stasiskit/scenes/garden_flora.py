# SPDX-License-Identifier: AGPL-3.0-or-later
"""Plant models for the HYDROPONICS BAY garden walk.

Every species is a small procedural generator that returns a *point model*: a
cloud of little discs in the plant's own frame (metres, y up, origin at the
root).  Each disc carries everything the renderer needs:

    P    position                C    albedo (ambient occlusion baked in)
    R    radius (m)              N    shading normal
    LOD  the scale (pixels per metre) above which the disc is worth drawing
    SW   sway amplitude (m)      PH   sway phase offset
    B/D  birth / death on the plant's growth clock (see below)
    TR   translucency (thin leaves and petals light up from behind)
    GL   emission (lamps, luminous species)
    CAP  largest radius it may be drawn with, in pixels (keeps filler discs small close up)

Level of detail is a prefix: models are sorted by LOD, so "everything visible
at scale s" is the first k(s) discs.  A leaf that would cover a tenth of a
pixel is kept with a probability of a tenth, limbs are thinned along their
length with a low-discrepancy sequence, so a far tree is a sparse, stable
subset of the near one and nothing pops as the camera walks up to it.

Growth is a clock G per plant: roughly 0 .. 0.55 the skeleton extends (discs
are born root-first), leaves and buds follow, flowers open towards G = 1 and
shed after it.  The renderer masks discs by B <= G < D, so one static cloud
plays the whole time-lapse.

From afar a plant is drawn by *mip blobs* instead of its leaves: the discs of
every mass (foliage, blossom, tufts, stones) are merged per voxel into larger
discs that carry the mean colour and normal of what they replace.  A blob is
always drawn about a pixel big; from afar only some of them are drawn, each
standing for more, and a leaf joins when it is half a pixel itself.  So at any
distance a crown is covered by discs of about a pixel, pre-averaged, which the
renderer blends by coverage: it holds still as the camera drifts, where a
sprinkle of sub-pixel leaves would crawl and sparkle.

Each disc also says what it is (K: leaf, wood, flower, light, stone, blade,
pad, node, spray), which the ASCII renderer uses to pick its glyphs.

Building a big tree takes a tenth of a second, too long for one frame.  So
every builder that takes a while is a generator that yields between its limbs,
fronds or flowers, and ModelBank.work() advances one of them a fraction of a
millisecond per frame, well before the walk reaches the room that needs it (and
in bigger slices while plants wait for a species nobody has built yet: a new
garden, see Garden._grow).
"""

import math
import time

import numpy as np

GOLD = 0.6180339887498949
UP = np.array([0.0, 1.0, 0.0])
FIELDS = ("P", "C", "R", "LOD", "SW", "PH", "B", "D", "N", "TR", "GL", "CAP", "K")
DMIN = 0.012          # default finest sampling step along a limb (m)
# what a disc is (K), for the renderer that draws with glyphs
K_LEAF, K_WOOD, K_FLOWER, K_LIGHT, K_STONE, K_BLADE, K_PAD, K_NODE = range(8)
K_SPRAY = 15          # a limb that is part of a plume: laid out like wood, but foliage to the glyph renderer
VOX = 0.24            # side of the voxels the mip blobs are gathered in (m)
MIP_MIN, MIP_CAP = 1.0, 1.18   # a blob is always drawn this big (px radius): from afar fewer of them, each
#                       standing for more (see _mip); the cap is just under the size from which the renderer
#                       stamps a disc instead of blending it
MIP_THIN = 1.7        # how sparsely the blobs are laid: > 1 = fewer, down to bare cover
K_DET = 0.45          # a leaf of a mass joins when its own disc is this big (px radius)
K_CORE = 0.6          # ... and the shaded lumps behind the leaves once the leaves are this big


def _unit(v):
    v = np.asarray(v, np.float64)
    return v / max(1e-9, float(np.linalg.norm(v)))


def _units(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _perp(d):
    """Two unit vectors orthogonal to d (and to each other)."""
    a = np.array([1.0, 0.0, 0.0]) if abs(d[1]) > 0.9 else UP
    e1 = _unit(np.cross(d, a))
    return e1, np.cross(d, e1)


def _rgb(*c):
    return np.array(c, np.float64)


def arc(base, az, elev, length, droop, n=10, power=1.4, twist=0.0):
    """A frond-like curve: it leaves `base` at `elev` above the horizon heading `az`, and
    bends down by `droop` radians along its length.  Returns (n + 1, 3) points."""
    u = np.linspace(0.0, 1.0, n + 1)
    e = elev - droop * u ** power
    a = az + twist * u
    seg = length / n
    d = np.stack([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)], 1)
    pts = np.concatenate([[np.zeros(3)], np.cumsum((d[:-1] + d[1:]) * 0.5 * seg, 0)])
    return pts + np.asarray(base, np.float64)


class Model:
    """A finished point model (arrays sorted by LOD) plus what the world needs to place it."""

    def __init__(self, arrays, info, bounds=None):
        self.arrays = arrays            # dropped once ModelBank has copied them into its flat store
        self.LOD = arrays["LOD"]
        self.n = len(self.LOD)
        self.info = info
        P = arrays["P"]
        # chunks: [first disc, end) of each, with the sphere that holds it (see ModelBank)
        bounds = [0, self.n] if bounds is None else bounds
        self.chunks = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            c = P[a:b].mean(0) if b > a else np.zeros(3)
            rad = float(np.sqrt(((P[a:b] - c) ** 2).sum(1).max()) + arrays["R"][a:b].max()) if b > a else 0.0
            self.chunks.append((int(a), int(b), c, rad))
        self.height = float(P[:, 1].max()) if self.n else 0.0
        self.radius = float(np.sqrt(P[:, 0] ** 2 + P[:, 2] ** 2).max()) if self.n else 0.0
        self.perches = info.get("perches", [])
        self.lights = info.get("lights", [])
        # the mass that throws a shadow: the upper half of the plant
        top = P[P[:, 1] > 0.45 * self.height] if self.n else P
        if len(top) > 8:
            self.crown = (float(top[:, 0].mean()), float(top[:, 1].mean()), float(top[:, 2].mean()),
                          float(1.6 * np.sqrt(top[:, 0].var() + top[:, 2].var()) + 0.05))
        else:
            self.crown = (0.0, self.height * 0.6, 0.0, max(0.1, self.radius))


def drain(steps):
    """Run a generator to its end and hand back what it returns."""
    try:
        while True:
            next(steps)
    except StopIteration as e:
        return e.value


def _hue_bin(c):
    """Coarse hue class of the colours (n, 3): 0..5 round the colour wheel, 6 = pale."""
    a = np.argmax(c, 1)
    i = np.arange(len(c))
    h = a * 2 + (c[i, (a + 1) % 3] > c[i, (a + 2) % 3])
    return np.where(c.max(1) - c.min(1) < 0.22 * c.max(1), 6, h)


class Builder:
    """Accumulates discs; the helpers know how to sample limbs, tubes, leaves and clumps."""

    def __init__(self, rng, fine=DMIN):
        self.rng = rng
        self.fine = fine                # finest sampling step along a limb (m)
        self.parts = {k: [] for k in FIELDS}
        self.mass, self.mw = [], []     # per disc: does it belong to a mass (-> mip blobs), its weight in their colour
        self.info = {"perches": [], "lights": []}

    # -- raw discs ------------------------------------------------------------------
    def add(self, p, c, r, n=None, sw=0.0, ph=0.0, b=0.0, d=9.0, tr=0.0, gl=0.0, lod=None, keep=1.0, area=None,
            cap=99.0, k=None, mass=True, mw=1.0):
        p = np.asarray(p, np.float64).reshape(-1, 3)
        m = len(p)
        if not m:
            return
        r = np.broadcast_to(np.asarray(r, np.float64), (m,))
        if k is None:                   # what it is: a lamp, a petal (petals keep a little glow), else a leaf
            g = np.asarray(gl, np.float64)
            k = np.where(g >= 0.75, K_LIGHT, np.where(g >= 0.12, K_FLOWER, K_LEAF))
        if lod is None:
            # a disc smaller than a pixel survives with probability ~ its area in pixels ...
            lod = 0.5 / (np.maximum(r, 1e-4) * keep)
            if area:
                # ... and a mass of them never needs more than ~2 discs per pixel of its silhouette
                lod = np.maximum(lod, math.sqrt(m / (1.35 * area)))
            lod = lod * np.sqrt(self.rng.random(m))
            if mass:
                # ... but in a mass it only joins once it is K_DET pixels big, or twice that: until then the
                # mass is drawn by its mip blobs, which hold still where a sprinkle of sub-pixel leaves would crawl
                lod = np.maximum(lod, K_DET / np.maximum(r, 1e-4) * self.rng.uniform(0.8, 2.0, m))
        vals = (p, c, r, lod, sw, ph, b, d, UP if n is None else n, tr, gl, cap, k)
        for key, v in zip(FIELDS, vals):
            self.parts[key].append(np.broadcast_to(np.asarray(v, np.float32), (m, 3) if key in "PCN" else (m,)))
        self.mass.append(np.full(m, bool(mass)))
        self.mw.append(np.full(m, float(mw)))

    # -- curves -----------------------------------------------------------------------
    def line(self, pts, r0, r1=None, c0=(1, 1, 1), c1=None, sw=0.0, ph=0.0, b=0.0, d=9.0, tr=0.0, gl=0.0,
             thin=0.3, step=0.5, prof=None, n=None, keep=1.0, k=K_WOOD, mass=None):
        """Discs along a polyline.  r, colour, sway `sw` and birth `b` may be (start, end) pairs;
        the kind `k` may be a function of the way along (0..1)."""
        pts = np.asarray(pts, np.float64)
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        L = float(cum[-1])
        if L < 1e-6:
            return None
        r1 = r0 if r1 is None else r1
        dl = max(step * 0.5 * (r0 + r1), self.fine)
        m = max(2, int(math.ceil(L / dl)))
        u = (np.arange(m) + 0.5) / m
        s = u * L
        P = np.stack([np.interp(s, cum, pts[:, i]) for i in range(3)], 1)
        if prof == "leaf":                       # pointed at both ends, widest a third of the way up
            r = max(r0, r1) * np.sin(np.pi * u ** 0.75) ** 0.8 + 0.15 * min(r0, r1)
        else:
            r = r0 + (r1 - r0) * u
        if mass is None:                          # hair-thin things (blades, stalks, twigs) join the mass from afar
            mass = 0.5 * (r0 + r1) < 0.0125
        # even coverage for any prefix of the samples: one per pixel.  (The sequence starts somewhere else
        # on every limb: a grove of like culms would otherwise show its gaps at the same heights, as bands.)
        q = ((np.arange(m) + 1) * GOLD + self.rng.random()) % 1.0
        # A limb too thin to see is dropped whole (one rank for the lot), never dotted; one that belongs to a
        # mass comes late, its blobs standing in for it till then.
        whole = max(thin, 0.2) * (self.rng.random() * 0.5 + 0.5) if mass else thin * self.rng.random()
        lod = np.maximum(q / (L / m), whole / np.maximum(r.mean(), 1e-4)) / keep
        c0 = np.asarray(c0, np.float64)
        col = c0 if c1 is None else c0 + (np.asarray(c1, np.float64) - c0) * u[:, None]
        if n is None:
            # tops of limbs catch the light: normal = up, made perpendicular to the tangent
            i = np.minimum(np.searchsorted(cum, s, "right") - 1, len(seg) - 1)
            t = (pts[i + 1] - pts[i]) / np.maximum(seg[i], 1e-9)[:, None]
            nn = UP - t * t[:, 1:2]
            flat = np.linalg.norm(nn, axis=1) < 0.25
            if flat.any():                        # vertical limb: face outward from the plant's axis
                nn[flat] = P[flat] * np.array([1.0, 0.0, 1.0]) + np.array([1e-3, 0.3, 0.0])
            n = _units(nn)
        pair = lambda v: v[0] + (v[1] - v[0]) * u if isinstance(v, (tuple, list)) else v
        self.add(P, col, r, n, pair(sw), pair(ph), pair(b), d, tr, pair(gl), lod, k=k(u) if callable(k) else k,
                 mass=mass)
        return P

    def tube(self, pts, r0, r1, col, sw=0.0, ph=0.0, b=0.0, d=9.0, bark=0.35, rings=None, gl=0.0, ring_col=None,
             k=K_WOOD):
        """A thick limb: centre discs give the silhouette, surface points give it roundness
        and bark once it is more than a couple of pixels wide."""
        col = np.asarray(col, np.float64)
        self.line(pts, r0, r1, col * 0.8, sw=sw, ph=ph, b=b, d=d, gl=gl, step=0.6, k=k, mass=False)
        if max(r0, r1) < 0.03:
            return
        rng = self.rng
        pts = np.asarray(pts, np.float64)
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        L = float(cum[-1])
        rm = 0.5 * (r0 + r1)
        m = int(np.clip(2 * math.pi * rm / 0.035, 5, 16))
        dl = max(2 * math.pi * rm / m, self.fine * 1.6, 0.03)
        k_ = max(2, int(L / dl))
        u = (np.arange(k_) + 0.5) / k_
        s = u * L
        A = np.stack([np.interp(s, cum, pts[:, i]) for i in range(3)], 1)
        i = np.minimum(np.searchsorted(cum, s, "right") - 1, len(seg) - 1)
        t = (pts[i + 1] - pts[i]) / np.maximum(seg[i], 1e-9)[:, None]
        e1 = _units(np.cross(t, np.array([0.31, 0.0, 0.95]) + 0.0 * t))
        e2 = np.cross(t, e1)
        # (rings staggered half a step close the gaps on a stout limb; on a slim one - a few discs round, each lit
        # differently - they would checker it, so there the rings line up and the shading runs along the limb)
        a = (np.arange(m) / m * 2 * math.pi)[None, :] + (np.arange(k_) % 2)[:, None] * (math.pi / m if m > 6 else 0.0)
        nrm = e1[:, None, :] * np.cos(a)[..., None] + e2[:, None, :] * np.sin(a)[..., None]
        r = (r0 + (r1 - r0) * u)[:, None]
        P = A[:, None, :] + nrm * r[..., None]
        # bark: furrows run along the limb, with a little mottling
        furrow = rng.uniform(1 - bark, 1 + bark, m)[None, :] * rng.uniform(1 - bark * 0.6, 1 + bark * 0.6, (k_, m))
        c = col[None, None, :] * furrow[..., None]
        if rings is not None:                     # e.g. birch lenticels, bamboo nodes
            mark = rings(s)[:, None]
            dark = np.asarray(ring_col if ring_col is not None else col * 0.3)
            c = c * (1 - mark[..., None]) + dark * mark[..., None]
        rank = (((np.arange(m) + 1) * GOLD + rng.random()) % 1.0)[None, :]
        q = (((np.arange(k_) + 1) * GOLD + rng.random()) % 1.0)[:, None]
        lod = np.maximum((1.2 + 1.6 * rank) / np.maximum(r, 1e-3), 0.8 * q / dl)
        pair = lambda v: np.broadcast_to((v[0] + (v[1] - v[0]) * u if isinstance(v, (tuple, list)) else
                                         np.full(k_, v))[:, None], (k_, m)).ravel()
        self.add(P.reshape(-1, 3), c.reshape(-1, 3), np.broadcast_to(0.62 * dl, (k_ * m,)), nrm.reshape(-1, 3),
                 pair(sw), ph, pair(b), d, 0.0, gl, lod.ravel(), k=np.repeat(k(u), m) if callable(k) else k, mass=False)

    def leaves(self, base, direc, length, width, col, sw=0.0, ph=0.0, b=0.0, d=9.0, tr=0.55, droop=0.0,
               keep=1.0, npts=None, gl=0.0, k=None):
        """Many lance-shaped leaves at once: base (k,3), unit direc (k,3), length/width (k,).
        Each leaf is a short row of discs, widest in the middle."""
        base = np.asarray(base, np.float64).reshape(-1, 3)
        direc = np.asarray(direc, np.float64).reshape(-1, 3)
        nl = max(len(base), len(direc))
        if not nl:
            return
        base, direc = np.broadcast_to(base, (nl, 3)), np.broadcast_to(direc, (nl, 3))
        rng = self.rng
        length = np.broadcast_to(np.asarray(length, np.float64), (nl,))
        width = np.broadcast_to(np.asarray(width, np.float64), (nl,))
        m = npts or int(np.clip(np.ceil(np.median(length / np.maximum(width, 1e-3)) * 1.1), 2, 7))
        u = (np.arange(m) + 0.5) / m
        P = base[:, None, :] + direc[:, None, :] * (length[:, None] * u[None, :])[..., None]
        P[..., 1] -= (np.broadcast_to(np.asarray(droop, np.float64), (nl,)) * length)[:, None] * u[None, :] ** 2
        r = width[:, None] * (np.sin(np.pi * u ** 0.8) ** 0.7)[None, :] * 0.5 + width[:, None] * 0.08
        nn = UP - direc * direc[:, 1:2]
        nn = _units(nn + 1e-3)
        col = np.broadcast_to(np.asarray(col, np.float64), (nl, 3))
        c = col[:, None, :] * (0.82 + 0.3 * u)[None, :, None]
        # one random rank per leaf (the whole leaf comes and goes together), centre disc first ...
        rank = np.sqrt(rng.random(nl))[:, None] * (1.0 + 0.6 * np.abs(u - 0.5))[None, :]
        lod = 0.5 * rank / (np.maximum(r, 1e-4) * keep)
        # ... and not before the leaf is worth half a pixel (see add): the mip blobs stand in till then.
        # Its middle comes first, the rest as it grows on screen.
        req = np.sqrt(np.maximum(length * width, 1e-8) / math.pi)
        join = K_DET / req * rng.uniform(0.8, 2.4, nl)
        lod = np.maximum(lod, join[:, None] * (1.0 + 1.6 * np.abs(u - 0.5))[None, :])
        bc = lambda v: np.repeat(np.broadcast_to(np.asarray(v, np.float64), (nl,)), m)
        self.add(P.reshape(-1, 3), c.reshape(-1, 3), r.ravel(), np.repeat(nn, m, 0),
                 (np.broadcast_to(np.asarray(sw, np.float64), (nl,))[:, None] * (0.6 + 0.8 * u)[None, :]).ravel(),
                 bc(ph), bc(b), bc(d), tr, bc(gl), lod.ravel(), k=k)

    def clumps(self, cen, rad, n, col, r, crown=None, crown_r=1.0, sw=0.0, ph=0.0, b=(0.5, 0.9), d=9.0, tr=0.5,
               gl=0.0, squash=0.85, jit=0.35, keep=1.0, ao=0.5, shell=0.5, area=None, core=0.0, core_k=0.7, k=None):
        """Balls of foliage (or blossom): n discs around each centre, normals pushed outward
        from the ball and from the whole crown, darker towards the inside.  `core` adds dark
        lumps behind each ball (a fraction of its radius), so that close up a crown is a solid
        mass with lit leaves on it rather than a cloud of specks."""
        cen = np.asarray(cen, np.float64).reshape(-1, 3)
        T = len(cen)
        if not T or n <= 0:
            return
        rng = self.rng
        rad = np.broadcast_to(np.asarray(rad, np.float64), (T,))
        crown = cen.mean(0) if crown is None else np.asarray(crown, np.float64)
        area = area or 2.3 * (crown_r + float(np.mean(rad))) ** 2
        if core > 0:
            # several small overlapping lumps per ball: a solid, knobbly mass with a soft shade
            # (small, so that even a branch right overhead never turns into flat plates).  They
            # arrive once the leaves they back are big enough to show gaps, and count for less
            # in the colour of the mip blobs.
            K = 7
            spread = np.repeat(rad, K)[:, None] * np.array([1, squash, 1])
            cs = np.repeat(cen, K, 0) + rng.normal(0, 0.36, (T * K, 3)) * spread
            out = (cs - crown) / max(crown_r, 1e-3)
            dist = np.clip(np.linalg.norm(out, axis=-1, keepdims=True), 0, 1.2)
            cc = (np.asarray(col, np.float64).reshape(-1, 3).mean(0) * (0.5 + 0.5 * core_k)
                  * ((1 - 0.6 * ao) + 0.6 * ao * dist ** 1.3))
            lo, hi = (b if isinstance(b, (tuple, list)) else (b, b))
            dd = (0.5 * (d[0] + d[1]) if isinstance(d, (tuple, list)) else d)
            rk = lambda val: np.repeat(np.broadcast_to(np.asarray(val, np.float64), (T,)), K)
            self.add(cs, cc * rng.uniform(0.8, 1.2, (T * K, 1)),
                     np.repeat(rad, K) * core * rng.uniform(0.34, 0.56, T * K),
                     _units(out * 0.6 + np.array([0.0, 0.8, 0.0])), rk(sw), rk(ph),
                     lo + (hi - lo) * rng.uniform(0.25, 0.6, T * K), dd, 0.5 + 0.5 * tr, gl,
                     K_CORE / max(r, 1e-4) * rng.uniform(0.9, 1.2, T * K), cap=rng.uniform(1.3, 2.7, T * K), k=k,
                     mw=0.45)
        v = _units(rng.normal(0, 1, (T, n, 3)))
        rr = rng.random((T, n, 1)) ** shell                   # shell < 1/3 crowds the surface
        off = v * rr * rad[:, None, None] * np.array([1.0, squash, 1.0])
        P = cen[:, None, :] + off
        out = (P - crown) / max(crown_r, 1e-3)
        dist = np.clip(np.linalg.norm(out, axis=-1, keepdims=True), 0, 1.3)
        nn = _units(v * 0.6 + out * 0.55 + rng.normal(0, jit, (T, n, 3)) + np.array([0.0, 0.25, 0.0]))
        shade = (1 - ao) + ao * np.clip(0.35 * rr + 0.65 * dist, 0, 1) ** 1.3
        m = T * n
        cols = np.asarray(col, np.float64).reshape(-1, 3)
        col = cols[rng.integers(0, len(cols), m)]
        c = col * shade.reshape(-1, 1) * rng.uniform(0.85, 1.15, (m, 1))
        rep = lambda val: np.repeat(np.broadcast_to(np.asarray(val, np.float64), (T,)), n)
        bb = rng.uniform(b[0], b[1], m) if isinstance(b, (tuple, list)) else rep(b)
        dd = rng.uniform(d[0], d[1], m) if isinstance(d, (tuple, list)) else rep(d)
        rpt = r * rng.uniform(0.75, 1.25, m)
        self.add(P.reshape(-1, 3), c, rpt, nn.reshape(-1, 3), rep(sw) * rng.uniform(0.8, 1.4, m),
                 rep(ph) + rng.uniform(0, 0.9, m), bb, dd, tr, gl, keep=keep, area=area, k=k)

    # -- result --------------------------------------------------------------------------
    def finish(self, **info):
        """Done planning: the builder itself goes back to the ModelBank, which runs model_steps()."""
        self.info.update(info)
        return self

    def _mip(self, src, v, heart):
        """The mip blobs (a generator that returns them): the discs of `src` merged per voxel of side v
        into blobs that carry their mean colour, sway and growth clock.  Flowers are kept apart from
        greenery, and by hue, so that a far bed is dots of colour rather than mud; what falls (buds,
        petals) is kept apart from what stays, so a far tree still goes from blossom to leaf.
        A blob faces outward from `heart`, the middle of the plant, more than its leaves do: from afar
        a crown is one shaded mass, bright on its moonlit side.
        The renderer draws every blob about a pixel big whatever the distance.  So their LOD ranks are
        spread to let their number grow with the square of the scale: the nearer the plant, the more
        blobs, each standing for less, at the same density on screen - until all are there, about when
        the leaves themselves begin to join."""
        P, K = src["P"], src["K"].astype(np.int64)
        W = src["W"]
        dbin = np.where(src["D"] < 1.0, 0, np.where(src["D"] < 8.0, 1, 2))
        hue = _hue_bin(src["C"])
        grp = np.where(K == K_FLOWER, 1 + hue, np.where(K == K_LIGHT, 8 + hue,
                                                        np.where(K == K_STONE, 15, np.where(K == K_PAD, 16, 0))))
        yield
        ijk = np.floor(P / v).astype(np.int64) + 512
        key = (((ijk[:, 0] << 20) | (ijk[:, 1] << 10) | ijk[:, 2]) * 4 + dbin) * 32 + grp
        yield
        # group by key; a big model is done in slices of the voxel grid, to keep each step short
        nsl = int(np.clip(len(key) // 8000, 1, 8))
        sl = ijk[:, 1] % nsl
        uniq, inv = [], np.zeros(len(key), np.int64)
        for j in range(nsl):
            m = np.flatnonzero(sl == j)
            u, i = np.unique(key[m], return_inverse=True)
            inv[m] = i + sum(len(q) for q in uniq)
            uniq.append(u)
            yield
        uniq = np.concatenate(uniq)
        n = len(uniq)
        tot = np.maximum(np.bincount(inv, W, n), 1e-12)
        avg = lambda a: np.bincount(inv, W * a, n) / tot
        out = {"P": np.stack([avg(P[:, i]) for i in range(3)], 1)}
        yield
        out["C"] = np.stack([avg(src["C"][:, i]) for i in range(3)], 1)
        yield
        nrm = _units(np.stack([avg(src["N"][:, i]) for i in range(3)], 1) + np.array([0.0, 1e-3, 0.0]))
        outw = _units(out["P"] - heart)
        out["N"] = _units(0.35 * nrm + 0.65 * outw + np.array([0.0, 0.25, 0.0]))
        # blossom and the leaves behind it share a voxel: the blossom's blob stands a little further out
        # (and the greenery's further in), or the two would fight for every pixel as the camera moves
        petal = ((uniq // 32) % 4 != 2) | ((uniq % 32 > 0) & (uniq % 32 < 15))
        out["P"] = out["P"] + outw * (np.where(petal, 0.3, -0.12) * v)[:, None]
        yield
        for f in ("SW", "PH", "B", "TR", "GL"):
            out[f] = avg(src[f])
        yield
        out["D"] = np.where((uniq // 32) % 4 == 2, 9.0, avg(np.minimum(src["D"], 9.0)))
        g = uniq % 32
        # the commonest kind among leaf / wood / blade names a green blob
        kinds = np.array([K_LEAF, K_WOOD, K_BLADE])
        green = kinds[np.argmax(np.stack([np.bincount(inv, W * (K == q), n) for q in kinds]), 0)]
        out["K"] = np.where(g == 0, green, np.where(g < 8, K_FLOWER, np.where(g < 15, K_LIGHT,
                                                                             np.where(g == 15, K_STONE, K_PAD))))
        yield
        out["A"] = A = np.bincount(inv, src["A"], n)
        out["W"] = tot
        # as big as what it stands for, but never more than its voxel; strays are not worth a blob
        r = np.sqrt(np.minimum(1.25 * A, 1.15 * v * v) / math.pi)
        out["R"] = r
        out["LOD"] = MIP_THIN * MIP_MIN / np.maximum(r, 1e-4) * np.sqrt(self.rng.random(n))
        out["CAP"] = np.full(n, MIP_CAP)
        ok = r >= np.where((g > 0) & (g < 15), 0.1, 0.2) * v
        yield
        # a blob walled in on all six sides by full voxels cannot be seen: leave it out
        vox = uniq // 128
        full = np.unique(vox[1.25 * A >= 0.9 * v * v])
        inner = np.ones(n, bool)
        for d in (1 << 20, 1 << 10, 1):
            yield
            inner &= np.isin(vox + d, full) & np.isin(vox - d, full)
        ok &= ~inner
        return {f: a[ok] for f, a in out.items()}

    def model_steps(self):
        """Assemble the Model, a little at a time (a generator; its return value is the Model):
        join the parts, add the mip blobs, cut it into chunks, sort each by LOD."""
        arr = {}
        for key, v in self.parts.items():
            arr[key] = np.concatenate(v) if v else np.zeros((0, 3) if key in "PCN" else (0,), np.float32)
            yield
        m = np.flatnonzero(np.concatenate(self.mass)) if self.mass else np.zeros(0, np.int64)
        if len(m):
            src = {}
            for key in FIELDS:
                src[key] = arr[key][m].astype(np.float64)
                if key in "PCN":
                    yield
            src["A"] = math.pi * src["R"] ** 2
            src["W"] = src["A"] * np.concatenate(self.mw)[m]
            yield
            heart = (src["P"] * src["W"][:, None]).sum(0) / max(float(src["W"].sum()), 1e-12)
            blobs = yield from self._mip(src, VOX, heart)
            for key in FIELDS:
                arr[key] = np.concatenate([arr[key], blobs[key].astype(np.float32)])
                if key in "PCNK":
                    yield
        # order: by chunk (a big plant is cut into cells CHUNK wide, so that the renderer can cull and
        # detail each part by itself), then by LOD within the chunk
        n = len(arr["LOD"])
        cell = np.zeros(n, np.int64)
        if n > 2 * CHUNK_MIN:
            g = np.floor(arr["P"] / CHUNK + np.array([0.5, 0.0, 0.5])).astype(np.int64) + 64
            uniq, cell, cnt = np.unique((g[:, 0] << 16) | (g[:, 1] << 8) | g[:, 2], return_inverse=True,
                                        return_counts=True)
            yield
            # a cell with only a few discs joins its nearest full neighbour
            cen = np.stack([np.bincount(cell, arr["P"][:, i], len(uniq)) for i in range(3)], 1) / cnt[:, None]
            big = np.flatnonzero(cnt >= min(CHUNK_MIN, cnt.max()))
            to = big[np.argmin(((cen[:, None, :] - cen[None, big, :]) ** 2).sum(-1), 1)]
            to[big] = big
            cell = to[cell]
            yield
        order = np.lexsort((arr["LOD"], cell))
        yield
        out = {}
        for key, v in arr.items():
            out[key] = np.ascontiguousarray(v[order], np.float32)
            yield
        cell = cell[order]
        bounds = np.concatenate([[0], np.flatnonzero(np.diff(cell)) + 1, [n]])
        return Model(out, self.info, bounds)

    def model(self):
        """The Model, in one go."""
        return drain(self.model_steps())


# =====================================================================================
# woody skeletons
# =====================================================================================
def skeleton(rng, trunk, radius, depth, branches, spread, decay, up=0.1, gnarl=0.12, lean=0.06, taper=0.72,
             rmin=0.006, weep=0.0, budget=420):
    """Recursive 3D branching.  Returns limbs [(pts, r0, r1, order, dist0, dist1)] and the
    tips (pos, dir, order, dist), where `dist` is path length from the root (it times growth).
    (A generator, like every builder that takes a while: it yields between limbs, so that a
    model can be built a millisecond at a time.  Use `limbs, tips = yield from skeleton(...)`.)"""
    limbs, tips = [], []

    def grow(p, d, L, r, order, dist):
        nseg = 4 if order == 0 else 3 if order < 3 else 2
        pts = [p]
        for i in range(nseg):
            bias = up * (1.0 if order else 0.3) - weep * max(0, order - 1) * 0.5
            d = _unit(d + rng.normal(0, gnarl, 3) + np.array([0.0, bias, 0.0]))
            p = p + d * (L / nseg)
            pts.append(p)
        r1 = r * taper
        limbs.append((np.array(pts), r, r1, order, dist, dist + L))
        yield
        if order >= depth or r1 < rmin or len(limbs) > budget:
            tips.append((p, d, order, dist + L))
            return
        nb = int(rng.integers(branches[0], branches[1] + 1))
        e1, e2 = _perp(d)
        phi0 = rng.uniform(0, 2 * math.pi)
        for j in range(nb):
            a = math.radians(rng.uniform(*spread)) * (0.55 if (j == 0 and nb > 2) else 1.0)
            phi = phi0 + j * 2 * math.pi / nb + rng.normal(0, 0.35)
            cd = d * math.cos(a) + (e1 * math.cos(phi) + e2 * math.sin(phi)) * math.sin(a)
            yield from grow(p, _unit(cd), L * rng.uniform(*decay), r1 * (0.78 if nb > 1 else 0.92), order + 1,
                            dist + L)

    d0 = _unit(np.array([rng.normal(0, lean), 1.0, rng.normal(0, lean)]))
    yield from grow(np.zeros(3), d0, trunk, radius, 0, 0.0)
    return limbs, tips


def wood(b, limbs, col, tgrow=0.55, sway=0.05, twig=None, bark=0.35, rings=None, ring_col=None, glow=None):
    """Draw a skeleton (a generator; returns the longest path from the root).  Limbs are born as
    growth reaches them (root first) and sway more the further they are from the root.
    `glow` = (root, tip) emission for luminous species."""
    rng = b.rng
    far = max(l[5] for l in limbs)
    col = np.asarray(col, np.float64)
    twig = col * 0.9 if twig is None else np.asarray(twig, np.float64)
    for i, (pts, r0, r1, order, d0, d1) in enumerate(limbs):
        if i % 4 == 3:
            yield
        f0, f1 = d0 / far, d1 / far
        sw = (sway * f0 ** 1.8, sway * f1 ** 1.8)
        bb = (tgrow * f0, tgrow * f1)
        ph = 0.0 if order < 2 else rng.uniform(0, 1.0)
        c0, c1 = col + (twig - col) * f0, col + (twig - col) * f1
        gl = 0.0 if glow is None else glow[0] + (glow[1] - glow[0]) * 0.5 * (f0 + f1)
        if r0 >= 0.03:
            b.tube(pts, r0, r1, 0.5 * (c0 + c1), sw=sw, ph=ph, b=bb, bark=bark, rings=rings if order == 0 else None,
                   ring_col=ring_col, gl=gl)
        else:
            b.line(pts, max(r0, 0.007), max(r1, 0.005), c0 * 0.85, c1 * 0.85, sw=sw, ph=ph, b=bb, gl=gl,
                   thin=0.25 if order < 4 else 0.5)
    return far


def crown_of(limbs, tips, far, sway, tgrow=0.55, mids=3):
    """Where the foliage goes: every tip plus the middle of the outer twigs.
    Returns centres, their sway, the crown's centre and its radius."""
    pos = np.array([t[0] for t in tips])
    dist = np.array([t[3] for t in tips]) / far
    tw = [l for l in limbs if l[3] >= mids]
    if tw:
        pos = np.concatenate([pos, np.array([l[0][len(l[0]) // 2] for l in tw])])
        dist = np.concatenate([dist, np.array([0.5 * (l[4] + l[5]) for l in tw]) / far])
    crown = pos.mean(0)
    return pos, sway * dist ** 1.8, crown, float(np.linalg.norm(pos - crown, axis=1).max()) + 0.3


def along(pts, u):
    """Point(s) at fraction u (by node index) of a polyline."""
    pts = np.asarray(pts, np.float64)
    x = np.asarray(u, np.float64) * (len(pts) - 1)
    i = np.clip(np.floor(x).astype(int), 0, len(pts) - 2)
    f = (x - i)[..., None]
    return pts[i] * (1 - f) + pts[i + 1] * f


def outside(cen, crown, reach, lift=0.04):
    """Perches on the outside of a crown: each point pushed out from the crown's middle (mostly sideways) by
    `reach`, so that a small bird sits on the foliage where it can be seen, not inside the blossom."""
    cen = np.asarray(cen, np.float64).reshape(-1, 3)
    d = _units((cen - np.asarray(crown, np.float64)) * np.array([1.0, 0.35, 1.0]) + np.array([0.0, 0.05, 0.0]))
    return [tuple(p) for p in cen + d * reach + np.array([0.0, lift, 0.0])]


def scatter(rng, n, rx, rz=None):
    """n points in an ellipse on the ground."""
    a = rng.uniform(0, 2 * math.pi, n)
    r = np.sqrt(rng.random(n))
    return np.stack([np.cos(a) * r * rx, np.zeros(n), np.sin(a) * r * (rx if rz is None else rz)], 1)


# =====================================================================================
# trees
# =====================================================================================
BARK_CHERRY = _rgb(0.24, 0.15, 0.13)
BARK_OAK = _rgb(0.27, 0.21, 0.16)
LEAF = _rgb(0.20, 0.42, 0.17)
LEAF_LT = _rgb(0.36, 0.60, 0.25)
GREENS = [LEAF, LEAF_LT, _rgb(0.16, 0.36, 0.18), _rgb(0.28, 0.50, 0.20)]
STEM = _rgb(0.22, 0.46, 0.20)

PETAL_GLOW = 0.16     # flowers keep a little of their colour in the dark, as they seem to at night

BLOSSOM = {
    "pink": [_rgb(1.0, 0.80, 0.90), _rgb(1.0, 0.66, 0.82), _rgb(0.98, 0.90, 0.95), _rgb(0.93, 0.50, 0.70)],
    "white": [_rgb(1.0, 0.97, 0.95), _rgb(0.97, 0.93, 0.97), _rgb(1.0, 0.88, 0.92), _rgb(0.93, 0.95, 0.88)],
    "plum": [_rgb(0.95, 0.45, 0.66), _rgb(0.86, 0.33, 0.58), _rgb(1.0, 0.62, 0.78), _rgb(0.75, 0.30, 0.55)],
}


def blossom_tree(rng, kind="pink", weep=0.0):
    """Cherry / plum / pear: a short dark trunk, an umbrella of branches, clouds of blossom.
    Buds, then flowers, then the petals fall as the leaves come."""
    b = Builder(rng, fine=0.02)
    limbs, tips = yield from skeleton(rng, trunk=rng.uniform(1.0, 1.5) * (1.3 if weep else 1.0),
                                      radius=rng.uniform(0.075, 0.1), depth=5, branches=(2, 3), spread=(24, 50),
                                      decay=(0.74, 0.92) if weep else (0.66, 0.84), up=0.07, gnarl=0.16, lean=0.1,
                                      weep=weep)
    far = yield from wood(b, limbs, BARK_CHERRY, sway=0.07, bark=0.3)
    cen, sw, crown, cr = crown_of(limbs, tips, far, 0.07)
    ph = rng.uniform(0, 1.0, len(cen))
    pal = np.array(BLOSSOM[kind])
    b.clumps(cen, 0.22, 5, pal[3] * 0.8, 0.022, crown, cr, sw, ph, b=(0.5, 0.68), d=(0.72, 0.9), tr=0.3, keep=1.6,
             k=K_FLOWER)
    yield
    b.clumps(cen, rng.uniform(0.26, 0.38, len(cen)), 20, pal, 0.036, crown, cr, sw, ph, b=(0.66, 0.95),
             d=(1.22, 1.6), tr=0.6, keep=1.6, ao=0.42, shell=0.45, core=0.7, core_k=0.66, gl=PETAL_GLOW)
    yield
    b.clumps(cen, 0.3, 7, [LEAF, LEAF_LT, _rgb(0.45, 0.42, 0.2)], 0.05, crown, cr, sw, ph, b=(1.1, 1.5), tr=0.55,
             core=0.6, core_k=0.5)
    out = cen[np.argsort(-np.linalg.norm(cen - crown, axis=1))[:3]]
    b.info["perches"] = outside(out, crown, 0.36)
    return b.finish(kind="tree", petal=tuple(pal[0]), petals=1.0, gmax=1.7, shadow=0.6, g0=(0.62, 1.25))


def canopy_tree(rng):
    """A big spreading tree whose crown reaches over the path."""
    b = Builder(rng, fine=0.05)
    limbs, tips = yield from skeleton(rng, trunk=rng.uniform(3.0, 3.8), radius=rng.uniform(0.26, 0.34), depth=5,
                                      branches=(2, 3), spread=(28, 56), decay=(0.72, 0.86), up=0.05, gnarl=0.13,
                                      lean=0.05, taper=0.74)
    far = yield from wood(b, limbs, BARK_OAK, sway=0.09, bark=0.4)
    cen, sw, crown, cr = crown_of(limbs, tips, far, 0.09)
    ph = rng.uniform(0, 1.2, len(cen))
    b.clumps(cen, rng.uniform(0.55, 0.85, len(cen)), 16, GREENS, 0.065, crown, cr, sw, ph, b=(0.4, 0.95), tr=0.5,
             ao=0.6, shell=0.42, core=0.9, core_k=0.62, keep=1.25)
    b.info["perches"] = outside(cen[np.argsort(cen[:, 1])[:2]], crown, 0.8)
    return b.finish(kind="tree", shadow=0.7, leaf=(0.30, 0.34, 0.14))


MAPLE = {
    "red": [_rgb(0.78, 0.12, 0.08), _rgb(0.92, 0.26, 0.08), _rgb(0.60, 0.07, 0.10), _rgb(0.96, 0.46, 0.10)],
    "gold": [_rgb(0.95, 0.72, 0.12), _rgb(0.88, 0.58, 0.10), _rgb(1.0, 0.85, 0.30), _rgb(0.75, 0.62, 0.15)],
}


def maple(rng, kind="red"):
    """A small spreading maple in layered tiers of fine leaves: the garden's warm accent."""
    b = Builder(rng, fine=0.02)
    limbs, tips = yield from skeleton(rng, trunk=rng.uniform(0.7, 1.1), radius=rng.uniform(0.06, 0.085), depth=5,
                                      branches=(2, 3), spread=(32, 64), decay=(0.72, 0.88), up=0.0, gnarl=0.2,
                                      lean=0.2)
    far = yield from wood(b, limbs, _rgb(0.20, 0.15, 0.14), sway=0.06, bark=0.3)
    cen, sw, crown, cr = crown_of(limbs, tips, far, 0.06)
    ph = rng.uniform(0, 1.0, len(cen))
    pal = np.array(MAPLE[kind])
    b.clumps(cen, rng.uniform(0.34, 0.5, len(cen)), 22, pal, 0.032, crown, cr, sw, ph, b=(0.4, 0.95), tr=0.85,
             squash=0.4, ao=0.5, shell=0.45, core=0.6, core_k=0.62, keep=1.5, gl=0.08)
    b.info["perches"] = [tuple(cen[int(np.argmax(cen[:, 1]))] + np.array([0, 0.42, 0]))]      # (on top)
    return b.finish(kind="tree", shadow=0.6, leaf=tuple(pal[1]), petals=0.25, petal=tuple(pal[1]))


LEAF_WILLOW = _rgb(0.40, 0.58, 0.30)


def willow(rng):
    """A weeping willow: a stout trunk, a few great boughs, and curtains of withes
    that swing like slow pendulums (the wave runs down each one)."""
    b = Builder(rng, fine=0.03)
    limbs, tips = yield from skeleton(rng, trunk=rng.uniform(1.7, 2.3), radius=rng.uniform(0.2, 0.26), depth=3,
                                      branches=(3, 4), spread=(28, 58), decay=(0.78, 0.95), up=0.14, gnarl=0.13,
                                      lean=0.08, taper=0.7)
    far = yield from wood(b, limbs, _rgb(0.25, 0.22, 0.16), sway=0.05, bark=0.45)
    for pts, r0, r1, order, d0, d1 in limbs:
        if order < 2:
            continue
        n = max(1, int((d1 - d0) / 0.62))
        for u in (np.arange(n) + rng.random(n)) / n:
            p = along(pts, u)
            L = min(p[1] - rng.uniform(0.25, 0.9), rng.uniform(2.2, 4.4))
            if L < 0.6:
                continue
            az = math.atan2(p[0], p[2]) + rng.normal(0, 0.6)
            w = arc(p, az, math.radians(rng.uniform(-5, 30)), L, math.radians(rng.uniform(85, 110)), 8, power=0.55)
            ph, swt, tb = rng.uniform(0, 1.5), 0.05 + 0.07 * L, 0.5 * (d0 + (d1 - d0) * u) / far
            b.line(w, 0.006, 0.004, _rgb(0.30, 0.33, 0.16), sw=(0.01, swt), ph=(ph, ph + 0.9), b=(tb, tb + 0.35),
                   thin=0.6)
            k = int(L / 0.09)
            uu = (np.arange(k) + 0.5) / k
            d = _units(rng.normal(0, 0.5, (k, 3)) + np.array([0.0, -1.0, 0.0]))
            b.leaves(along(w, uu), d, rng.uniform(0.09, 0.13, k), 0.04, LEAF_WILLOW * rng.uniform(0.75, 1.2, (k, 1)),
                     sw=0.01 + (swt - 0.01) * uu ** 1.5, ph=ph + 0.9 * uu, b=tb + 0.35 * uu + 0.05, tr=0.7, keep=2.6,
                     npts=2)
            yield
    top = max(tips, key=lambda t: t[0][1])[0]
    b.info["perches"] = [tuple(top)]
    return b.finish(kind="tree", shadow=0.6, leaf=(0.36, 0.44, 0.2), petals=0.12, petal=(0.36, 0.44, 0.2))


def birch(rng):
    """A silver birch: the white trunk is the brightest thing in the wood at night."""
    b = Builder(rng, fine=0.025)
    h = rng.uniform(6.0, 8.5)
    u = np.linspace(0, 1, 9)
    wob = rng.normal(0, 0.07, (9, 2)).cumsum(0) * 0.5 + rng.normal(0, 0.05, 2) * h * u[:, None]
    pts = np.stack([wob[:, 0], h * u, wob[:, 1]], 1)
    white = _rgb(0.80, 0.83, 0.82)
    marks = rng.uniform(0.2, h, 46)
    rings = lambda s: (np.abs(s[:, None] - marks[None, :]).min(1) < 0.04) * 1.0
    b.tube(pts, 0.095, 0.02, white, sw=(0, 0.12), b=(0, 0.5), bark=0.12, rings=rings, ring_col=_rgb(0.07, 0.06, 0.06))
    cen, sws = [], []
    nb = int(rng.integers(16, 24))
    for i in range(nb):
        uu = 0.3 + 0.68 * (i + rng.random()) / nb
        L = (1.0 - 0.55 * uu) * rng.uniform(1.6, 2.6)
        br = arc(along(pts, uu), i * 2.399 + rng.normal(0, 0.3), math.radians(rng.uniform(40, 62)), L,
                 math.radians(rng.uniform(60, 105)), 7, power=1.8)
        swb = 0.12 * uu ** 1.5
        b.line(br, 0.018 * (1 - 0.5 * uu), 0.005, _rgb(0.24, 0.21, 0.20), sw=(swb, swb + 0.06), ph=rng.uniform(0, 1.2),
               b=(0.5 * uu, 0.5 * uu + 0.2), thin=0.3)
        for j in (3, 5, 6, 7):
            cen.append(br[j] + rng.normal(0, 0.1, 3))
            sws.append(swb + 0.06 * j / 7)
        yield
    cen = np.array(cen)
    crown = cen.mean(0)
    cr = float(np.linalg.norm(cen - crown, axis=1).max()) + 0.3
    b.clumps(cen, rng.uniform(0.3, 0.5, len(cen)), 9, [_rgb(0.42, 0.62, 0.22), _rgb(0.55, 0.70, 0.25), LEAF_LT],
             0.035, crown, cr, np.array(sws), rng.uniform(0, 1.2, len(cen)), b=(0.45, 0.95), tr=0.8, squash=1.1,
             ao=0.3, core=0.45, core_k=0.6, keep=1.4)
    b.info["perches"] = outside(cen[int(np.argmin(cen[:, 1]))], crown, 0.45)
    return b.finish(kind="tree", shadow=0.4, leaf=(0.5, 0.55, 0.2), petals=0.1, petal=(0.5, 0.55, 0.2))


def cypress(rng):
    """A dark flame of a tree: the garden's exclamation mark."""
    b = Builder(rng, fine=0.03)
    h, R = rng.uniform(6.0, 9.5), rng.uniform(0.55, 0.85)
    b.tube([[0, 0, 0], [0, 0.45, 0], [0, 0.9, 0]], 0.11, 0.09, _rgb(0.22, 0.17, 0.13), bark=0.4)
    prof = lambda t: R * np.sin(np.pi * np.clip(t, 0, 1) ** 0.62) ** 0.55 * (1 - 0.15 * t) + 0.04
    n = int(2400 * h / 8)
    t = rng.random(n) ** 0.85
    y = 0.45 + (h - 0.45) * t
    a = rng.uniform(0, 2 * math.pi, n)
    flame = 1 + 0.13 * np.sin(a * 5 + y * 2.2) + rng.normal(0, 0.06, n)          # ridges that spiral up
    rr = prof(t) * flame * rng.uniform(0.82, 1.0, n)
    P = np.stack([rr * np.cos(a), y, rr * np.sin(a)], 1)
    nrm = _units(np.stack([np.cos(a), np.full(n, 0.35), np.sin(a)], 1) + rng.normal(0, 0.25, (n, 3)))
    col = _rgb(0.09, 0.25, 0.16) * (0.55 + 0.9 * np.clip(flame - 0.85, 0, 0.5))[:, None] * rng.uniform(0.8, 1.2, (n, 1))
    b.add(P, col, 0.055, n=nrm, sw=0.10 * t ** 2, ph=y * 0.25, b=0.05 + 0.85 * t, tr=0.15, area=1.5 * R * h)
    tc = np.linspace(0.02, 0.97, int(h / 0.2))
    yc = 0.45 + (h - 0.45) * tc
    b.add(np.stack([np.zeros_like(yc), yc, np.zeros_like(yc)], 1), _rgb(0.07, 0.19, 0.13), prof(tc) * 0.86,
          n=_unit([0.0, 0.5, 0.0]), sw=0.10 * tc ** 2, ph=yc * 0.25, b=0.05 + 0.85 * tc, keep=1.5)
    b.info["perches"] = [(0.0, h + 0.02, 0.0)]
    return b.finish(kind="tree", shadow=0.8)


def frond(b, base, az, elev, length, droop, col, tipcol, pin_len, sw, ph, b0, b1, rach=0.012, npin=None,
          pin_r=0.013, twist=0.0, tr=0.6, crozier=True, keep=1.0, pin_droop=0.25, gl=0.0):
    """A pinnate frond: an arching rachis with a comb of leaflets either side.  It unrolls
    from b0 to b1 on the growth clock, a curled crozier riding the tip while it does.
    (A generator, like the builders that call it: `yield from frond(...)`.)"""
    rng = b.rng
    n = 14
    pts = arc(base, az, elev, length, droop, n, twist=twist)
    u_nodes = np.linspace(0, 1, n + 1)
    b.line(pts, rach, rach * 0.4, col * 0.7, col * 0.9, sw=(0.0, sw), ph=ph, b=(b0, b1), thin=0.12, gl=gl * 0.5)
    yield
    npin = npin or max(8, int(length / 0.045))
    u = (np.arange(npin) + 0.7) / (npin + 0.5)
    P = np.stack([np.interp(u, u_nodes, pts[:, i]) for i in range(3)], 1)
    t = _units(np.stack([np.gradient(pts[:, i], u_nodes) for i in range(3)], 1))
    T = np.stack([np.interp(u, u_nodes, t[:, i]) for i in range(3)], 1)
    side = _units(np.cross(T, UP) + 1e-6)
    ln = pin_len * np.sin(np.pi * u ** 0.62) ** 0.9 * (1.0 - 0.25 * u) + 0.01      # leaf-shaped outline
    c = col[None, :] + (tipcol - col)[None, :] * u[:, None]
    for sgn in (-1.0, 1.0):
        d = _units(side * sgn + T * 0.45 + rng.normal(0, 0.05, T.shape))
        b.leaves(P, d, ln, np.minimum(ln * 0.5, pin_r * 2), c * rng.uniform(0.85, 1.15, (npin, 1)),
                 sw=sw * u ** 2, ph=ph, b=b0 + (b1 - b0) * u + 0.02, tr=tr, droop=pin_droop, keep=keep, gl=gl * u)
        yield
    if crozier:
        # the fiddlehead: a small spiral that rides the unrolling tip (drawn at a few stations)
        K = 6
        for i in range(K):
            uu = (i + 0.3) / K
            c0 = along(pts, uu)
            tt = _unit(along(t, uu))
            a = np.linspace(0.3, 3.6 * math.pi * (1 - 0.5 * uu), 14)
            rad = (0.02 + 0.05 * (1 - uu)) * length * (1 - a / a[-1] * 0.8)
            sp = c0 + tt[None, :] * (rad * np.sin(a))[:, None] + UP[None, :] * (rad * (1 - np.cos(a)))[:, None]
            b.line(sp, rach * 1.3, rach * 0.8, tipcol * 0.8, sw=sw * uu ** 2, ph=ph,
                   b=b0 + (b1 - b0) * (uu - 0.5 / K), d=b0 + (b1 - b0) * (uu + 0.5 / K) + 0.01, thin=0.1, gl=gl)
            if i % 3 == 2:
                yield


FERN = _rgb(0.22, 0.55, 0.22)
FERN_TIP = _rgb(0.42, 0.72, 0.30)


def fern(rng, size=1.0):
    """A shuttlecock of arching fronds; the youngest are still unrolling in the middle."""
    b = Builder(rng)
    nf = int(rng.integers(8, 12))
    for i in range(nf):
        az = i * 2 * math.pi * GOLD + rng.normal(0, 0.2)
        age = i / nf                                           # older fronds lie lower and longer
        L = size * rng.uniform(0.75, 1.15) * (0.75 + 0.35 * (1 - age))
        b0 = 0.05 + 0.75 * age
        yield from frond(b, np.array([0.03 * math.sin(az), 0.02, 0.03 * math.cos(az)]), az,
                         math.radians(rng.uniform(52, 72) + 18 * age), L, math.radians(rng.uniform(70, 105) - 25 * age),
                         FERN * rng.uniform(0.85, 1.1), FERN_TIP, 0.15 * size * rng.uniform(0.85, 1.15), 0.05 * L,
                         rng.uniform(0, 1.2), b0, b0 + 0.3, keep=1.4)
        yield
    return b.finish(kind="ground", gmax=1.25, shadow=0.4, grow=2.2)


def tree_fern(rng):
    """A fibrous trunk carrying a wide parasol of long fronds, with a skirt of old ones."""
    b = Builder(rng, fine=0.02)
    h = rng.uniform(1.9, 3.4)
    lean = rng.normal(0, 0.12, 2)
    u = np.linspace(0, 1, 7)
    pts = np.stack([lean[0] * h * u ** 1.6, h * u, lean[1] * h * u ** 1.6], 1)
    b.tube(pts, 0.13, 0.10, _rgb(0.20, 0.13, 0.09), sw=(0.0, 0.03), b=(0.0, 0.45), bark=0.5)
    top = pts[-1]
    nf = int(rng.integers(11, 15))
    for i in range(nf):
        az = i * 2 * math.pi * GOLD + rng.normal(0, 0.15)
        age = i / nf
        L = rng.uniform(1.7, 2.5)
        b0 = 0.3 + 0.6 * age
        yield from frond(b, top, az, math.radians(rng.uniform(28, 50) + 30 * age), L,
                         math.radians(rng.uniform(75, 110) - 35 * age), FERN * rng.uniform(0.75, 1.0), FERN_TIP * 0.95,
                         0.32, 0.06 * L, rng.uniform(0, 1.2), b0, b0 + 0.3, rach=0.018, pin_r=0.022,
                         npin=int(L / 0.07), pin_droop=0.35, keep=1.5)
        yield
    for i in range(5):                                         # the dead skirt
        yield from frond(b, top - np.array([0, 0.1, 0]), rng.uniform(0, 2 * math.pi), math.radians(-25),
                         rng.uniform(0.9, 1.4), math.radians(55), _rgb(0.30, 0.22, 0.12), _rgb(0.36, 0.28, 0.14), 0.2,
                         0.05, rng.uniform(0, 1.2), 0.45, 0.5, pin_r=0.018, npin=14, tr=0.2, crozier=False)
        yield
    return b.finish(kind="tree", gmax=1.25, shadow=0.6)


def palm(rng):
    """A leaning ringed trunk and a fountain of long drooping fronds."""
    b = Builder(rng, fine=0.03)
    h = rng.uniform(5.0, 8.0)
    az0, bend = rng.uniform(0, 2 * math.pi), rng.uniform(0.05, 0.28)
    u = np.linspace(0, 1, 10)
    pts = np.stack([math.sin(az0) * bend * h * u ** 2, h * u, math.cos(az0) * bend * h * u ** 2], 1)
    b.tube(pts, 0.17, 0.11, _rgb(0.33, 0.27, 0.20), sw=(0, 0.15), b=(0, 0.5), bark=0.25,
           rings=lambda s: ((s % 0.28) < 0.05) * 1.0, ring_col=_rgb(0.16, 0.12, 0.09))
    top = pts[-1]
    nf = int(rng.integers(13, 18))
    for i in range(nf):
        age = i / nf
        L = rng.uniform(2.4, 3.3)
        b0 = 0.35 + 0.55 * age
        yield from frond(b, top, i * 2 * math.pi * GOLD + rng.normal(0, 0.15),
                         math.radians(-22 + 88 * age + rng.uniform(-8, 8)), L,
                         math.radians(72 + rng.uniform(0, 30) - 30 * age),
                         _rgb(0.20, 0.45, 0.18) * rng.uniform(0.8, 1.1), _rgb(0.36, 0.60, 0.24), 0.55, 0.15 + 0.07 * L,
                         rng.uniform(0, 1.2), b0, b0 + 0.3, rach=0.022,
                         pin_r=0.024, npin=int(L / 0.085), pin_droop=0.75, crozier=False, keep=1.6)
        yield
    nuts = top + rng.normal(0, 0.14, (4, 3)) - np.array([0, 0.22, 0])
    b.add(nuts, _rgb(0.30, 0.22, 0.12), 0.09, sw=0.15, b=0.9, keep=1.5)
    return b.finish(kind="tree", shadow=0.45)


def bamboo(rng):
    """A clump of jointed culms that arch at the top and rustle with thin leaves."""
    b = Builder(rng, fine=0.035)
    n = int(rng.integers(9, 16))
    tops = []
    for i in range(n):
        a0, r0 = rng.uniform(0, 2 * math.pi), rng.uniform(0, 0.6)
        h = rng.uniform(4.8, 8.2)
        az = a0 + rng.normal(0, 0.5)
        pts = arc([math.sin(a0) * r0, 0.0, math.cos(a0) * r0], az, math.radians(rng.uniform(83, 89)), h,
                  math.radians(rng.uniform(8, 24)), 10, power=2.4)
        ph, t0 = rng.uniform(0, 1.5), rng.uniform(0.0, 0.25)
        c = _rgb(0.36, 0.54, 0.20) * rng.uniform(0.8, 1.2)
        swt = 0.035 * h
        rc = rng.uniform(0.028, 0.045)
        # (what a thing is, for the glyph renderer: the bare lower half of a culm is a stroke, the leafy,
        # arching upper half is part of the grove's plume - a mass, not a tangle of crossing strokes)
        b.tube(pts, rc, 0.012, c, sw=(0.0, swt), ph=ph, b=(t0, t0 + 0.45), bark=0.12,
               rings=lambda s: ((s % 0.4) < 0.04) * 1.0, ring_col=c * 1.5 + 0.12,
               k=lambda u: np.where(u < PLUME, K_WOOD, K_SPRAY))
        # the joints once more as discs of their own: they join when the culm is near enough for them
        # to be told apart, and are what the glyph renderer marks the nodes by
        un = np.arange(rng.uniform(0.25, 0.65), h - 0.3, 0.4) / h
        pn = along(pts, un)
        b.add(pn, c * 1.15 + 0.03, rc + (0.012 - rc) * un,
              _units(pn * np.array([1.0, 0.0, 1.0]) + [1e-3, 0.3, 0.0]), sw=swt * un, ph=ph, b=t0 + 0.45 * un,
              lod=NODE_LOD * rng.uniform(0.9, 1.3, len(un)), k=np.where(un < PLUME, K_NODE, K_SPRAY), mass=False)
        tops.append(pts[-1])
        for k in range(int(rng.integers(8, 13))):               # leafy branchlets from the upper nodes
            uu = rng.uniform(0.38, 1.0)
            br = arc(along(pts, uu), rng.uniform(0, 2 * math.pi), math.radians(rng.uniform(10, 45)),
                     rng.uniform(0.45, 0.9), math.radians(rng.uniform(30, 70)), 4)
            sw_ = swt * uu ** 2
            tb = t0 + 0.45 * uu
            b.line(br, 0.006, 0.004, c * 0.8, sw=(sw_, sw_ + 0.05), ph=ph + 0.3, b=(tb, tb + 0.1), thin=0.5, k=K_SPRAY)
            m = int(rng.integers(4, 8))
            um = rng.uniform(0.3, 1.0, m)
            d = _units(rng.normal(0, 0.6, (m, 3)) + np.array([0.0, -0.55, 0.0]) + (br[-1] - br[0]))
            b.leaves(along(br, um), d, rng.uniform(0.14, 0.22, m), 0.03,
                     _rgb(0.30, 0.52, 0.20) * rng.uniform(0.8, 1.25, (m, 1)), sw=sw_ + 0.06,
                     ph=ph + 0.3 + rng.uniform(0, 0.8, m), b=tb + 0.12, tr=0.75, droop=0.3, keep=2.2)
            yield
    b.info["perches"] = []
    return b.finish(kind="tree", shadow=0.5, leaf=(0.4, 0.5, 0.2), petals=0.1, petal=(0.4, 0.5, 0.2))


def banana(rng):
    """A soft trunk and enormous paddle leaves, torn along the veins, glowing when backlit."""
    b = Builder(rng, fine=0.03)
    h = rng.uniform(1.6, 2.5)
    lean = rng.normal(0, 0.08, 2) * h
    b.tube([[0, 0, 0], [lean[0] * 0.4, h * 0.5, lean[1] * 0.4], [lean[0], h, lean[1]]], 0.14, 0.09,
           _rgb(0.30, 0.36, 0.17), sw=(0, 0.03), b=(0, 0.4), bark=0.3)
    top = np.array([lean[0], h, lean[1]])
    nl = int(rng.integers(6, 10))
    for i in range(nl):
        age = i / nl
        az = i * 2 * math.pi * GOLD + rng.normal(0, 0.2)
        L = rng.uniform(1.5, 2.3)
        mid = arc(top, az, math.radians(18 + 62 * age + rng.uniform(-8, 8)), L, math.radians(95 - 60 * age), 16,
                  power=1.7)
        ph, swt, b0 = rng.uniform(0, 1.2), 0.07 * L, 0.3 + 0.6 * age
        b.line(mid, 0.022, 0.008, _rgb(0.42, 0.60, 0.26), sw=(0, swt), ph=ph, b=(b0, b0 + 0.25), thin=0.1)
        na, nc = 34, 9
        u = (np.arange(na) + 0.5) / na * 0.9 + 0.1
        v = np.linspace(-1, 1, nc)
        A = along(mid, u)
        T = _units(along(mid, np.minimum(u + 0.02, 1.0)) - along(mid, np.maximum(u - 0.02, 0.0)))
        side = _units(np.cross(T, UP) + 1e-6)
        W = rng.uniform(0.24, 0.34) * np.sin(np.pi * u ** 0.85) ** 0.55
        P = (A[:, None, :] + side[:, None, :] * (W[:, None] * v[None, :])[..., None]
             - UP[None, None, :] * (W[:, None] * np.abs(v[None, :]) ** 1.6 * 0.45)[..., None])
        nrm = _units(np.cross(side, T)[:, None, :] + side[:, None, :] * (0.5 * v[None, :, None]) + 0.0 * P)
        tear = np.ones((na, nc), bool)                           # wind tears run from the edge to the midrib
        for _ in range(int(rng.integers(3, 7))):
            k, sgn = int(rng.integers(3, na - 1)), rng.choice([-1, 1])
            tear[k, (v * sgn) > 0.25] = False
        col = (_rgb(0.16, 0.48, 0.16) * (0.85 + 0.3 * rng.random((na, nc, 1)))
               + _rgb(0.20, 0.14, 0.02) * (np.abs(v) > 0.9)[None, :, None])
        uu = np.repeat(u, nc).reshape(na, nc)
        b.add(P[tear], col[tear], 0.036, n=nrm[tear], sw=(swt * uu ** 2)[tear], ph=ph, b=(b0 + 0.25 * uu)[tear],
              tr=0.75, keep=1.3, area=1.6 * L * 0.5)
        yield
    return b.finish(kind="tree", shadow=0.55)


def monstera(rng):
    """Split-leaf philodendron: big glossy hearts with slots and holes, on long stalks."""
    b = Builder(rng, fine=0.02)
    nl = int(rng.integers(9, 14))
    for i in range(nl):
        az = i * 2 * math.pi * GOLD + rng.normal(0, 0.25)
        age = i / nl
        pet = arc([0.0, 0.0, 0.0], az, math.radians(rng.uniform(48, 82)), rng.uniform(0.55, 1.25),
                  math.radians(rng.uniform(25, 60)), 8)
        ph, swt, b0 = rng.uniform(0, 1.2), 0.05, 0.1 + 0.7 * age
        b.line(pet, 0.012, 0.008, _rgb(0.16, 0.36, 0.15), sw=(0, swt), ph=ph, b=(b0, b0 + 0.15), thin=0.1)
        R = rng.uniform(0.26, 0.42)
        # the blade faces up and outward; x = across, y = towards the tip
        tipd = _unit(np.array([math.sin(az), -0.55, math.cos(az)]))
        acr = _unit(np.cross(tipd, UP))
        nrm = _unit(np.cross(acr, tipd))
        g = np.mgrid[-1:1:27j, -1.1:1:27j].reshape(2, -1)
        x, y = g[0], g[1]
        heart = (x * x + (y - 0.28 * np.abs(x) ** 0.7 + 0.1) ** 2 < 0.92) & ~((np.abs(x) < 0.07) & (y < -0.72))
        th = np.arctan2(x, y)
        rr = np.hypot(x, y)
        slots = np.zeros_like(heart)
        for sgn in (-1, 1):
            for a0 in (0.55, 1.05, 1.55, 2.1):
                a1 = a0 + rng.normal(0, 0.06)
                slots |= (np.abs(th * sgn - a1) < 0.105) & (rr > 0.42)
                hx, hy = 0.3 * math.sin(a1 - 0.25) * sgn, 0.3 * math.cos(a1 - 0.25)
                slots |= ((x - hx) ** 2 + ((y - hy) * 1.6) ** 2 < 0.004)
        ok = heart & ~slots
        P = pet[-1] + (acr[None, :] * x[ok, None] + tipd[None, :] * (y[ok, None] + 0.85)) * R
        vein = np.abs(x[ok]) < 0.05
        col = _rgb(0.07, 0.33, 0.13) * rng.uniform(0.85, 1.15, (int(ok.sum()), 1))
        col = col + _rgb(0.16, 0.22, 0.08) * vein[:, None]
        b.add(P, col, R * 0.05, n=nrm + rng.normal(0, 0.12, (int(ok.sum()), 3)), sw=swt, ph=ph,
              b=b0 + 0.15 + 0.12 * rr[ok], tr=0.4, keep=1.3, area=3.0 * R * R)
        yield
    return b.finish(kind="ground", shadow=0.5)


# =====================================================================================
# shrubs and grasses
# =====================================================================================
BUSH = {
    "box": dict(leaf=[_rgb(0.12, 0.32, 0.14), _rgb(0.18, 0.40, 0.16)]),
    "hydrangea": dict(leaf=[_rgb(0.16, 0.38, 0.16), _rgb(0.22, 0.46, 0.18)],
                      heads=[[_rgb(0.45, 0.58, 1.0), _rgb(0.62, 0.55, 0.98), _rgb(0.75, 0.82, 1.0)],
                             [_rgb(1.0, 0.62, 0.82), _rgb(0.95, 0.50, 0.75), _rgb(1.0, 0.82, 0.92)],
                             [_rgb(0.95, 0.97, 0.90), _rgb(0.85, 0.95, 0.85), _rgb(1.0, 1.0, 0.95)]]),
    "azalea": dict(leaf=[_rgb(0.14, 0.34, 0.14), _rgb(0.2, 0.42, 0.16)],
                   dots=[[_rgb(1.0, 0.28, 0.62), _rgb(0.95, 0.42, 0.72), _rgb(1.0, 0.6, 0.8)],
                         [_rgb(1.0, 0.45, 0.25), _rgb(1.0, 0.62, 0.35), _rgb(0.95, 0.3, 0.3)],
                         [_rgb(1.0, 0.97, 0.95), _rgb(1.0, 0.85, 0.9), _rgb(0.95, 0.92, 1.0)]]),
    "rose": dict(leaf=[_rgb(0.12, 0.30, 0.14), _rgb(0.2, 0.40, 0.17)],
                 roses=[[_rgb(0.92, 0.10, 0.16), _rgb(0.75, 0.06, 0.14)], [_rgb(1.0, 0.62, 0.72), _rgb(1.0, 0.8, 0.84)],
                        [_rgb(1.0, 0.96, 0.88), _rgb(1.0, 0.88, 0.7)]]),
}


def bush(rng, kind="box", shape=None):
    """A rounded shrub of leaf balls; hydrangeas carry mopheads, azaleas a dusting of flowers,
    roses a scatter of blooms.  `shape` = "ball" or "cone" clips it like topiary."""
    b = Builder(rng)
    o = BUSH[kind]
    R, Hh = rng.uniform(0.55, 0.95), rng.uniform(0.7, 1.2)
    if shape:
        R, Hh = rng.uniform(0.45, 0.6), rng.uniform(1.3, 1.9) if shape == "cone" else rng.uniform(0.9, 1.1)
    n = int(rng.integers(10, 16)) if not shape else 26
    v = _units(rng.normal(0, 1, (n, 3)) * np.array([1, 0.6, 1]) + np.array([0, 0.35, 0]))
    cen = v * np.array([R, Hh * 0.5, R]) * rng.uniform(0.55, 0.9, (n, 1)) + np.array([0, Hh * 0.5, 0])
    rad = rng.uniform(0.22, 0.36, n)
    if shape == "cone":
        t = rng.random(n) ** 0.7
        a = rng.uniform(0, 2 * math.pi, n)
        cen = np.stack([np.cos(a) * R * (1 - t) * 0.8, 0.15 + Hh * t, np.sin(a) * R * (1 - t) * 0.8], 1)
        rad = 0.14 + 0.2 * (1 - t)
    elif shape == "ball":
        cen = v * R * 0.62 + np.array([0, Hh + R * 0.5, 0])
        b.tube([[0, 0, 0], [0, Hh * 0.5, 0], [0, Hh + 0.1, 0]], 0.035, 0.03, _rgb(0.22, 0.16, 0.12), bark=0.3)
    crown = cen.mean(0)
    cr = float(np.linalg.norm(cen - crown, axis=1).max()) + 0.25
    sw, ph = 0.02 + 0.02 * cen[:, 1], rng.uniform(0, 1.2, n)
    b.clumps(cen, rad, 28, o["leaf"], 0.04, crown, cr, sw, ph, b=(0.1, 0.8), tr=0.4, core=0.92, core_k=0.8,
             jit=0.12 if shape else 0.35, shell=0.3 if shape else 0.42, ao=0.4)
    yield
    out = cen + _units(cen - crown + np.array([0, 0.25, 0])) * rad[:, None] * 0.75
    if "heads" in o:
        pal = o["heads"][int(rng.integers(len(o["heads"])))]
        pick = rng.permutation(n)[:max(4, n * 2 // 3)]
        b.clumps(out[pick], 0.14, 16, pal, 0.04, crown, cr, sw[pick], ph[pick], b=(0.75, 1.0), tr=0.6, keep=2.6,
                 ao=0.3, core=0.85, core_k=0.8, gl=PETAL_GLOW)
    if "dots" in o:
        pal = o["dots"][int(rng.integers(len(o["dots"])))]
        b.clumps(cen, rad * 1.02, 18, pal, 0.034, crown, cr, sw, ph, b=(0.72, 1.0), tr=0.6, keep=2.4, shell=0.12,
                 ao=0.3, gl=PETAL_GLOW)
    if "roses" in o:
        pal = o["roses"][int(rng.integers(len(o["roses"])))]
        m = int(rng.integers(12, 20))
        pos = out[rng.integers(0, n, m)] + rng.normal(0, 0.08, (m, 3))
        b.clumps(pos, 0.045, 5, pal, 0.034, crown, cr, 0.03, rng.uniform(0, 1.2, m), b=(0.78, 1.0), tr=0.5, keep=2.8,
                 ao=0.3, core=1.0, core_k=0.8, gl=PETAL_GLOW)
    return b.finish(kind="shrub", shadow=0.55, gmax=1.15)


GRASS = _rgb(0.20, 0.44, 0.20)


def grass(rng, tall=False):
    """A tuft of blades (or, tall, a fountain of ornamental grass with pale plumes)."""
    b = Builder(rng)
    n = int(rng.integers(46, 64)) if tall else int(rng.integers(26, 38))
    for i in range(n):
        az = rng.uniform(0, 2 * math.pi)
        L = rng.uniform(0.9, 1.5) if tall else rng.uniform(0.18, 0.42)
        r0 = rng.uniform(0, 0.12 if tall else 0.16)
        base = np.array([math.sin(az) * r0, 0.0, math.cos(az) * r0])
        pts = arc(base, az, math.radians(rng.uniform(62, 86)), L, math.radians(rng.uniform(40, 95)), 6, power=1.8)
        c = GRASS * rng.uniform(0.75, 1.25) * (_rgb(1.1, 1.05, 0.8) if tall else 1.0)
        t0 = rng.uniform(0, 0.4)
        b.line(pts, 0.009 if tall else 0.007, 0.003, c * 0.8, c * 1.25, sw=(0.0, 0.10 * L), ph=rng.uniform(0, 1.5),
               b=(t0, t0 + 0.5), tr=0.5, thin=0.12, k=K_BLADE)
        yield
        if tall and rng.random() < 0.3:                        # a feathery plume on a stiff stalk
            st = arc(base, az, math.radians(rng.uniform(78, 88)), L * rng.uniform(1.15, 1.4), math.radians(22), 5)
            ph = rng.uniform(0, 1.5)
            b.line(st, 0.006, 0.004, _rgb(0.5, 0.48, 0.3), sw=(0.0, 0.12 * L), ph=ph, b=(0.4, 0.8), thin=0.1)
            pl = arc(st[-1], az, math.radians(80), 0.34, math.radians(50), 5)
            b.line(pl, 0.035, 0.012, _rgb(0.86, 0.82, 0.70), _rgb(0.95, 0.92, 0.82), sw=0.13 * L, ph=ph + 0.2,
                   b=(0.8, 1.0), tr=0.8, prof="leaf", keep=1.8, k=K_FLOWER, mass=True)
    return b.finish(kind="ground", gmax=1.1, shadow=0.35 if tall else 0.12)


def reeds(rng):
    """Reedmace at the water's edge: sword leaves and brown velvet heads."""
    b = Builder(rng)
    n = int(rng.integers(28, 44))
    base = scatter(rng, n, 0.45, 0.3)
    for i in range(n):
        az = rng.uniform(0, 2 * math.pi)
        L = rng.uniform(1.1, 2.0)
        pts = arc(base[i], az, math.radians(rng.uniform(78, 88)), L, math.radians(rng.uniform(12, 45)), 6, power=2.2)
        c = _rgb(0.24, 0.44, 0.22) * rng.uniform(0.75, 1.2)
        t0, ph = rng.uniform(0, 0.35), rng.uniform(0, 1.5)
        b.line(pts, 0.011, 0.004, c * 0.8, c * 1.2, sw=(0.0, 0.09 * L), ph=ph, b=(t0, t0 + 0.5), tr=0.5, thin=0.12,
               k=K_BLADE)
        yield
        if rng.random() < 0.26:
            st = arc(base[i], az, math.radians(rng.uniform(84, 89)), L * 1.05, math.radians(8), 5)
            b.line(st, 0.007, 0.005, c, sw=(0.0, 0.08 * L), ph=ph, b=(0.3, 0.75), thin=0.1)
            b.line([st[-1] - np.array([0, 0.22, 0]), st[-1] - np.array([0, 0.04, 0])], 0.024, 0.022,
                   _rgb(0.30, 0.17, 0.09), sw=0.08 * L, ph=ph, b=0.8, keep=2.0)
    return b.finish(kind="edge", gmax=1.1, shadow=0.3)


def lavender(rng):
    """A grey-green mound bristling with violet spikes."""
    b = Builder(rng)
    n = int(rng.integers(60, 90))
    viol = [_rgb(0.56, 0.42, 0.90), _rgb(0.46, 0.34, 0.80), _rgb(0.68, 0.55, 0.95)]
    for i in range(n):
        az = rng.uniform(0, 2 * math.pi)
        tilt = rng.uniform(40, 88)
        L = rng.uniform(0.38, 0.62)
        r0 = rng.uniform(0, 0.12)
        pts = arc([math.sin(az) * r0, 0.0, math.cos(az) * r0], az, math.radians(tilt), L,
                  math.radians(rng.uniform(5, 25)), 5)
        t0, ph = rng.uniform(0, 0.3), rng.uniform(0, 1.5)
        b.line(pts, 0.006, 0.004, _rgb(0.36, 0.46, 0.36), sw=(0.0, 0.05), ph=ph, b=(t0, t0 + 0.45), thin=0.12)
        sp = along(pts, np.linspace(0.68, 1.0, 6))
        b.add(sp, viol[int(rng.integers(3))] * rng.uniform(0.8, 1.2, (6, 1)), 0.018, sw=0.05, ph=ph,
              b=t0 + 0.5 + np.linspace(0, 0.3, 6), tr=0.5, keep=2.6, gl=PETAL_GLOW)
        yield
    cen = scatter(rng, 7, 0.22) + np.array([0, 0.14, 0])
    b.clumps(cen, 0.16, 10, _rgb(0.30, 0.42, 0.33), 0.03, None, 0.4, 0.01, 0.0, b=(0.05, 0.4), core=0.9)
    return b.finish(kind="ground", gmax=1.15, shadow=0.3)


# =====================================================================================
# flower beds
# =====================================================================================
TULIP_SETS = {
    "red": [_rgb(0.95, 0.16, 0.14), _rgb(0.85, 0.10, 0.18), _rgb(1.0, 0.32, 0.16)],
    "gold": [_rgb(1.0, 0.80, 0.18), _rgb(1.0, 0.62, 0.12), _rgb(1.0, 0.90, 0.45)],
    "pink": [_rgb(1.0, 0.55, 0.72), _rgb(0.95, 0.38, 0.62), _rgb(1.0, 0.78, 0.86)],
    "white": [_rgb(1.0, 0.98, 0.92), _rgb(0.95, 0.92, 1.0), _rgb(1.0, 0.90, 0.80)],
    "mixed": [_rgb(0.95, 0.16, 0.14), _rgb(1.0, 0.80, 0.18), _rgb(1.0, 0.55, 0.72), _rgb(0.72, 0.36, 0.86),
              _rgb(1.0, 0.98, 0.92)],
}


def tulips(rng, kind="mixed"):
    """A drift of tulips: a stem, two strap leaves and a cup that colours up and opens."""
    b = Builder(rng)
    n = int(rng.integers(34, 52))
    base = scatter(rng, n, rng.uniform(0.7, 1.1), rng.uniform(0.5, 0.8))
    pal = np.array(TULIP_SETS[kind])
    for i in range(n):
        h = rng.uniform(0.32, 0.5)
        p0 = base[i]
        lean = rng.normal(0, 0.05, 2)
        top = p0 + np.array([lean[0], h, lean[1]])
        t0, ph = rng.uniform(0.0, 0.25), rng.uniform(0, 1.5)
        b.line([p0, (p0 + top) / 2 + np.array([lean[0] * 0.2, 0, lean[1] * 0.2]), top], 0.007, 0.006, STEM, STEM * 1.1,
               sw=(0.0, 0.035), ph=ph, b=(t0, t0 + 0.4), thin=0.08)
        az = rng.uniform(0, 2 * math.pi, 2)
        d = _units(np.stack([np.sin(az) * 0.5, np.ones(2), np.cos(az) * 0.5], 1))
        b.leaves(p0 + np.array([0, 0.02, 0]), d, rng.uniform(0.2, 0.3, 2), 0.035, STEM * rng.uniform(0.9, 1.2),
                 sw=0.02, ph=ph, b=t0 + 0.12, droop=0.5, tr=0.4)
        c = pal[rng.integers(len(pal))]
        b.add(top + np.array([0, 0.012, 0]), c * 0.45 + STEM * 0.5, 0.017, sw=0.035, ph=ph, b=t0 + 0.4, d=t0 + 0.62,
              keep=2.0)
        cup = top + np.array([[0, 0.02, 0], [0.014, 0.045, 0], [-0.014, 0.045, 0], [0, 0.045, 0.014],
                              [0, 0.05, -0.012]])
        b.add(cup, c * rng.uniform(0.85, 1.1, (5, 1)), [0.034, 0.028, 0.028, 0.028, 0.026],
              n=_units(cup - top + np.array([0, 0.03, 0])), sw=0.035, ph=ph, b=t0 + 0.6 + rng.uniform(0, 0.08, 5),
              tr=0.6, keep=2.5, gl=PETAL_GLOW)
        yield
    return b.finish(kind="bed", gmax=1.15, shadow=0.25, grow=2.2)


def daffodils(rng):
    """Daffodils nodding in the grass: six pale petals round a deeper trumpet."""
    b = Builder(rng)
    n = int(rng.integers(26, 40))
    base = scatter(rng, n, rng.uniform(0.6, 1.0), rng.uniform(0.45, 0.7))
    for i in range(n):
        h = rng.uniform(0.26, 0.4)
        az = rng.uniform(0, 2 * math.pi)
        t0, ph = rng.uniform(0.0, 0.25), rng.uniform(0, 1.5)
        st = arc(base[i], az, math.radians(86), h, math.radians(55), 5, power=3.0)
        b.line(st, 0.006, 0.005, STEM, sw=(0, 0.03), ph=ph, b=(t0, t0 + 0.4), thin=0.08)
        a2 = rng.uniform(0, 2 * math.pi, 3)
        b.leaves(base[i], _units(np.stack([np.sin(a2) * 0.3, np.ones(3), np.cos(a2) * 0.3], 1)),
                 rng.uniform(0.2, 0.3, 3), 0.02, STEM * rng.uniform(0.9, 1.15), sw=0.02, ph=ph, b=t0 + 0.1, droop=0.3,
                 tr=0.4)
        face = _unit(np.array([math.sin(az), 0.25, math.cos(az)]))
        e1, e2 = _perp(face)
        a = np.arange(6) * math.pi / 3
        pet = st[-1] + (e1[None, :] * np.cos(a)[:, None] + e2[None, :] * np.sin(a)[:, None]) * 0.03
        yel = _rgb(1.0, 0.88, 0.30) if rng.random() < 0.7 else _rgb(1.0, 0.97, 0.80)
        b.add(pet, yel * rng.uniform(0.9, 1.1, (6, 1)), 0.024, n=face, sw=0.03, ph=ph, b=t0 + 0.62, tr=0.6, keep=2.6,
              gl=PETAL_GLOW)
        b.add(st[-1] + face * 0.02, _rgb(1.0, 0.62, 0.10), 0.018, n=face, sw=0.03, ph=ph, b=t0 + 0.7, keep=2.6,
              gl=PETAL_GLOW)
        yield
    return b.finish(kind="bed", gmax=1.15, grow=2.2, shadow=0.2)


def daisies(rng):
    """Ox-eye daisies scattered through the grass: white rays, a yellow eye."""
    b = Builder(rng)
    n = int(rng.integers(40, 64))
    base = scatter(rng, n, rng.uniform(0.8, 1.3), rng.uniform(0.6, 0.9))
    for i in range(n):
        h = rng.uniform(0.14, 0.34)
        t0, ph = rng.uniform(0.0, 0.3), rng.uniform(0, 1.5)
        top = base[i] + np.array([rng.normal(0, 0.03), h, rng.normal(0, 0.03)])
        b.line([base[i], top], 0.005, 0.004, STEM, sw=(0, 0.03), ph=ph, b=(t0, t0 + 0.4), thin=0.08)
        face = _unit(np.array([rng.normal(0, 0.3), 1.0, rng.normal(0, 0.3)]))
        e1, e2 = _perp(face)
        a = np.arange(8) * math.pi / 4
        ray = top + (e1[None, :] * np.cos(a)[:, None] + e2[None, :] * np.sin(a)[:, None]) * 0.024
        b.add(ray, _rgb(1.0, 0.99, 0.95), 0.017, n=face, sw=0.03, ph=ph, b=t0 + 0.6, tr=0.5, keep=2.8, gl=PETAL_GLOW)
        b.add(top + face * 0.01, _rgb(1.0, 0.80, 0.15), 0.014, n=face, sw=0.03, ph=ph, b=t0 + 0.5, keep=2.8,
              gl=PETAL_GLOW)
        yield
    for i in range(18):
        p = scatter(rng, 1, 1.0, 0.7)[0]
        a = rng.uniform(0, 2 * math.pi, 5)
        b.leaves(p, _units(np.stack([np.sin(a), np.full(5, 0.6), np.cos(a)], 1)), 0.09, 0.03,
                 GRASS * rng.uniform(0.9, 1.3), b=0.05, tr=0.3)
        yield
    return b.finish(kind="bed", gmax=1.15, grow=2.2, shadow=0.12)


def poppies(rng):
    """Field poppies: paper cups of red on hairy threads."""
    b = Builder(rng)
    n = int(rng.integers(24, 38))
    base = scatter(rng, n, rng.uniform(0.7, 1.1), rng.uniform(0.5, 0.8))
    reds = [_rgb(1.0, 0.16, 0.08), _rgb(0.92, 0.10, 0.10), _rgb(1.0, 0.34, 0.12)]
    for i in range(n):
        h = rng.uniform(0.35, 0.65)
        t0, ph = rng.uniform(0.0, 0.3), rng.uniform(0, 1.5)
        st = arc(base[i], rng.uniform(0, 6.28), math.radians(rng.uniform(78, 88)), h, math.radians(rng.uniform(5, 30)),
                 5)
        b.line(st, 0.005, 0.004, STEM * 0.9, sw=(0, 0.06), ph=ph, b=(t0, t0 + 0.45), thin=0.08)
        c = reds[int(rng.integers(3))]
        a = np.arange(4) * math.pi / 2 + rng.uniform(0, 1.5)
        cup = st[-1] + np.stack([np.cos(a) * 0.028, np.full(4, 0.018), np.sin(a) * 0.028], 1)
        b.add(cup, c * rng.uniform(0.85, 1.1, (4, 1)), 0.03, n=_units(cup - st[-1] + np.array([0, 0.03, 0])), sw=0.06,
              ph=ph, b=t0 + 0.62, tr=0.85, keep=2.4, gl=PETAL_GLOW)
        b.add(st[-1] + np.array([0, 0.012, 0]), _rgb(0.08, 0.05, 0.08), 0.012, sw=0.06, ph=ph, b=t0 + 0.6, keep=2.0)
        yield
    return b.finish(kind="bed", gmax=1.15, grow=2.2, shadow=0.15)


def bluebells(rng):
    """A drift of bluebells: seen from afar, a violet haze over the ground."""
    b = Builder(rng)
    n = int(rng.integers(150, 210))
    base = scatter(rng, n, rng.uniform(1.3, 1.8), rng.uniform(0.9, 1.3))
    blues = np.array([_rgb(0.36, 0.38, 0.95), _rgb(0.48, 0.42, 1.0), _rgb(0.30, 0.30, 0.85)])
    for i in range(n):
        h = rng.uniform(0.16, 0.3)
        az = rng.uniform(0, 6.28)
        t0, ph = rng.uniform(0.0, 0.3), rng.uniform(0, 1.5)
        st = arc(base[i], az, math.radians(86), h, math.radians(70), 5, power=2.5)
        b.line(st, 0.004, 0.003, STEM, sw=(0, 0.03), ph=ph, b=(t0, t0 + 0.4), thin=0.08)
        bell = along(st, np.linspace(0.6, 1.0, 4)) - np.array([0, 0.012, 0])
        b.add(bell, blues[rng.integers(0, 3, 4)], 0.016, sw=0.03, ph=ph, b=t0 + 0.5 + np.linspace(0, 0.3, 4), tr=0.5,
              keep=3.0, area=5.0, gl=PETAL_GLOW)
        yield
    return b.finish(kind="bed", gmax=1.15, grow=2.2, shadow=0.1)


SPIRES = {
    "foxglove": [_rgb(0.85, 0.42, 0.78), _rgb(0.95, 0.62, 0.86), _rgb(0.98, 0.92, 0.95), _rgb(0.70, 0.30, 0.68)],
    "delphinium": [_rgb(0.30, 0.38, 0.98), _rgb(0.42, 0.52, 1.0), _rgb(0.55, 0.42, 0.95), _rgb(0.75, 0.82, 1.0)],
}


def spires(rng, kind="foxglove"):
    """Foxgloves or delphiniums: tall spikes whose bells open from the bottom upward."""
    b = Builder(rng)
    n = int(rng.integers(6, 11))
    base = scatter(rng, n, 0.55, 0.4)
    pal = np.array(SPIRES[kind])
    for i in range(n):
        h = rng.uniform(1.0, 1.65)
        t0, ph = rng.uniform(0.0, 0.2), rng.uniform(0, 1.5)
        st = arc(base[i], rng.uniform(0, 6.28), math.radians(rng.uniform(84, 89)), h, math.radians(rng.uniform(3, 14)),
                 6)
        b.line(st, 0.009, 0.005, STEM, sw=(0, 0.07), ph=ph, b=(t0, t0 + 0.5), thin=0.08)
        a = rng.uniform(0, 2 * math.pi, 6)
        b.leaves(base[i] + np.array([0, 0.02, 0]), _units(np.stack([np.sin(a), np.full(6, 0.55), np.cos(a)], 1)),
                 rng.uniform(0.18, 0.28, 6), 0.07, STEM * rng.uniform(0.8, 1.1), sw=0.01, ph=ph, b=t0 + 0.05,
                 droop=0.5, tr=0.4)
        k = int(h / 0.035)
        u = np.linspace(0.42, 0.99, k)
        ang = np.arange(k) * 2.4
        c = pal[int(rng.integers(len(pal)))]
        P = along(st, u) + np.stack([np.cos(ang), np.full(k, -0.3), np.sin(ang)], 1) * (0.035 * (1.15 - u))[:, None]
        b.add(P, c * rng.uniform(0.82, 1.12, (k, 1)), 0.024 * (1.2 - 0.6 * u),
              n=_units(P - along(st, u) + np.array([0, 0.02, 0])), sw=0.07 * u ** 2, ph=ph,
              b=t0 + 0.5 + 0.45 * (u - 0.42) / 0.57, tr=0.6, keep=2.4, gl=PETAL_GLOW)
        yield
    return b.finish(kind="bed", gmax=1.2, shadow=0.25, grow=2.0)


def sunflowers(rng):
    """A stand of sunflowers, heads a little bowed for the night."""
    b = Builder(rng)
    n = int(rng.integers(5, 9))
    base = scatter(rng, n, 0.8, 0.5)
    for i in range(n):
        h = rng.uniform(1.5, 2.3)
        az = rng.normal(math.pi, 0.4)                              # every head is turned the same way: towards us
        t0, ph = rng.uniform(0.0, 0.2), rng.uniform(0, 1.5)
        st = arc(base[i], az, math.radians(88), h, math.radians(rng.uniform(12, 32)), 8, power=4.0)
        b.line(st, 0.018, 0.012, STEM * 0.9, STEM, sw=(0, 0.08), ph=ph, b=(t0, t0 + 0.55), thin=0.08)
        m = int(h / 0.22)
        u = np.linspace(0.15, 0.85, m)
        a = np.arange(m) * 2.4 + rng.uniform(0, 6.28)
        b.leaves(along(st, u), _units(np.stack([np.sin(a), np.full(m, 0.25), np.cos(a)], 1)),
                 rng.uniform(0.22, 0.32, m), 0.17, _rgb(0.20, 0.42, 0.16) * rng.uniform(0.85, 1.15, (m, 1)),
                 sw=0.08 * u ** 2, ph=ph, b=t0 + 0.55 * u + 0.05, droop=0.6, tr=0.5)
        face = _unit(np.array([math.sin(az), -0.12, math.cos(az)]))
        e1, e2 = _perp(face)
        c = st[-1] + face * 0.03
        g = scatter(rng, 20, 0.085)
        b.add(c + e1[None, :] * g[:, :1] + e2[None, :] * g[:, 2:],
              _rgb(0.26, 0.15, 0.06) * rng.uniform(0.7, 1.3, (20, 1)), 0.022, n=face, sw=0.08, ph=ph, b=t0 + 0.75,
              keep=2.2)
        a = np.arange(18) * 2 * math.pi / 18
        ray = e1[None, :] * np.cos(a)[:, None] + e2[None, :] * np.sin(a)[:, None]
        b.leaves(c + ray * 0.08, _units(ray + face * 0.15), rng.uniform(0.09, 0.12, 18), 0.04,
                 _rgb(1.0, 0.78, 0.10) * rng.uniform(0.85, 1.1, (18, 1)), sw=0.08, ph=ph,
                 b=t0 + 0.8 + rng.uniform(0, 0.15, 18), tr=0.8, keep=2.6, gl=PETAL_GLOW)
        yield
    return b.finish(kind="bed", gmax=1.2, shadow=0.35, face=True)


def lilies(rng, glow=0.0):
    """Trumpet lilies on tall leafy stems.  With `glow` they are the moon lilies of the
    luminous garden: the flowers themselves give light."""
    b = Builder(rng)
    n = int(rng.integers(4, 8))
    base = scatter(rng, n, 0.45, 0.35)
    pal = [_rgb(0.96, 0.94, 1.0), _rgb(0.79, 0.72, 1.0), _rgb(1.0, 0.95, 0.69)] if glow else \
        [_rgb(1.0, 0.98, 0.94), _rgb(1.0, 0.90, 0.86), _rgb(1.0, 0.96, 0.78)]
    for i in range(n):
        h = rng.uniform(0.8, 1.3)
        t0, ph = rng.uniform(0.0, 0.2), rng.uniform(0, 1.5)
        st = arc(base[i], rng.uniform(0, 6.28), math.radians(rng.uniform(82, 89)), h, math.radians(rng.uniform(4, 20)),
                 6)
        b.line(st, 0.010, 0.006, STEM * 0.9, STEM, sw=(0, 0.06), ph=ph, b=(t0, t0 + 0.5), thin=0.08)
        m = int(h / 0.07)
        u = np.linspace(0.08, 0.85, m)
        a = np.arange(m) * 2.4
        b.leaves(along(st, u), _units(np.stack([np.sin(a), np.full(m, 0.5), np.cos(a)], 1)), rng.uniform(0.12, 0.2, m),
                 0.03, _rgb(0.18, 0.42, 0.22) * rng.uniform(0.85, 1.15, (m, 1)), sw=0.06 * u ** 2, ph=ph,
                 b=t0 + 0.5 * u, droop=0.4)
        for k in range(int(rng.integers(1, 4))):
            fa = rng.uniform(0, 6.28)
            face = _unit(np.array([math.sin(fa), rng.uniform(0.05, 0.5), math.cos(fa)]))
            e1, e2 = _perp(face)
            c0 = st[-1] + face * 0.03 + np.array([0, -0.05 * k, 0])
            a = np.arange(6) * math.pi / 3
            ray = e1[None, :] * np.cos(a)[:, None] + e2[None, :] * np.sin(a)[:, None]
            col = pal[int(rng.integers(2))]
            tb = t0 + 0.62 + 0.1 * k
            # six petals flare out of a narrow throat and curl back
            b.leaves(c0 + ray * 0.012, _units(face * 1.2 + ray * 0.9), rng.uniform(0.11, 0.15, 6), 0.045,
                     col * rng.uniform(0.9, 1.08, (6, 1)), sw=0.06, ph=ph, b=tb + rng.uniform(0, 0.1, 6), tr=0.7,
                     droop=-0.15, keep=2.8, gl=max(glow, PETAL_GLOW))
            b.add(c0 + face * 0.05 + ray[::2] * 0.012, pal[2] if glow else _rgb(1.0, 0.55, 0.12), 0.01, sw=0.06, ph=ph,
                  b=tb + 0.12, keep=2.5, gl=min(1.0, glow * 1.5), k=K_LIGHT if glow else K_FLOWER)
        yield
    return b.finish(kind="bed", gmax=1.2, shadow=0.25, grow=2.0)


def iris(rng):
    """Flag irises: fans of sword leaves, violet falls with a yellow blaze.  They like wet feet."""
    b = Builder(rng)
    n = int(rng.integers(5, 9))
    base = scatter(rng, n, 0.4, 0.3)
    for i in range(n):
        t0, ph = rng.uniform(0.0, 0.25), rng.uniform(0, 1.5)
        fan = rng.uniform(0, 6.28)
        for k in range(6):
            a = fan + (k - 2.5) * 0.12
            lf = arc(base[i], a, math.radians(84 - abs(k - 2.5) * 7), rng.uniform(0.45, 0.75),
                     math.radians(rng.uniform(5, 30)), 5)
            c = _rgb(0.24, 0.46, 0.26) * rng.uniform(0.8, 1.15)
            b.line(lf, 0.014, 0.004, c * 0.8, c * 1.15, sw=(0, 0.04), ph=ph, b=(t0, t0 + 0.45), tr=0.5, thin=0.12,
                   k=K_BLADE, mass=True)
            if k % 3 == 2:
                yield
        st = arc(base[i], fan, math.radians(88), rng.uniform(0.6, 0.85), math.radians(6), 4)
        b.line(st, 0.006, 0.005, STEM, sw=(0, 0.05), ph=ph, b=(t0 + 0.2, t0 + 0.6), thin=0.08)
        viol = _rgb(0.50, 0.32, 0.92) if rng.random() < 0.75 else _rgb(0.98, 0.85, 0.25)
        a = np.arange(3) * 2 * math.pi / 3 + fan
        ray = np.stack([np.sin(a), np.zeros(3), np.cos(a)], 1)
        b.leaves(st[-1], _units(ray + np.array([0, -0.5, 0])), 0.085, 0.05, viol, sw=0.05, ph=ph, b=t0 + 0.72, tr=0.7,
                 keep=2.6, gl=PETAL_GLOW)
        b.leaves(st[-1], _units(ray[:, [2, 1, 0]] * 0.4 + np.array([0, 1.0, 0])), 0.07, 0.04, viol * 1.15, sw=0.05,
                 ph=ph, b=t0 + 0.78, tr=0.7, keep=2.6)
        b.add(st[-1] + ray * 0.03 - np.array([0, 0.012, 0]), _rgb(1.0, 0.85, 0.2), 0.009, sw=0.05, ph=ph, b=t0 + 0.8,
              keep=2.2, k=K_FLOWER)
        yield
    return b.finish(kind="edge", gmax=1.15, shadow=0.2, grow=2.0)


# =====================================================================================
# on and around the water
# =====================================================================================
def _pad(b, c, r, col, tilt=0.0, az=0.0, b0=0.2, notch=True):
    """One lily pad: a disc of points lying on the water (or tilted on a stalk)."""
    rng = b.rng
    n = int(max(8, 2.6 * (r / 0.03) ** 2))
    a = rng.uniform(0, 2 * math.pi, n)
    rr = np.sqrt(rng.random(n))
    if notch:
        keep = (np.abs((a - az + math.pi) % (2 * math.pi) - math.pi) > 0.2) | (rr < 0.12)
        a, rr = a[keep], rr[keep]
    x, z = np.cos(a) * rr * r, np.sin(a) * rr * r
    y = x * math.sin(tilt) * math.cos(az) + z * math.sin(tilt) * math.sin(az)
    P = np.asarray(c, np.float64) + np.stack([x, y, z], 1)
    nrm = _unit(np.array([-math.sin(tilt) * math.cos(az), math.cos(tilt), -math.sin(tilt) * math.sin(az)]))
    b.add(P, np.asarray(col) * (0.75 + 0.45 * rr ** 2)[:, None] * rng.uniform(0.9, 1.1, (len(rr), 1)), 0.032, n=nrm,
          b=b0 + 0.3 * rr, tr=0.3, keep=1.7, area=3.3 * r * r, sw=0.004, ph=rng.uniform(0, 3), k=K_PAD)


def waterlilies(rng, lotus=False):
    """Pads on the pond with starry flowers; as lotus, big leaves and pink cups held above the water."""
    b = Builder(rng)
    n = int(rng.integers(9, 16))
    base = scatter(rng, n, rng.uniform(0.9, 1.5), rng.uniform(0.6, 1.0))
    green = _rgb(0.14, 0.40, 0.20)
    for i in range(n):
        r = rng.uniform(0.14, 0.32) * (1.3 if lotus else 1.0)
        t0 = rng.uniform(0.0, 0.3)
        if lotus and rng.random() < 0.55:
            h = rng.uniform(0.25, 0.6)
            az = rng.uniform(0, 6.28)
            st = arc(base[i], az, math.radians(86), h, math.radians(14), 4)
            b.line(st, 0.008, 0.006, green * 0.8, sw=(0, 0.04), b=(t0, t0 + 0.4), thin=0.08)
            _pad(b, st[-1], r, green * rng.uniform(0.9, 1.2), tilt=rng.uniform(0.1, 0.45), az=az, b0=t0 + 0.35,
                 notch=False)
        else:
            _pad(b, base[i] + np.array([0, 0.012, 0]), r, green * rng.uniform(0.85, 1.2), az=rng.uniform(0, 6.28),
                 b0=t0)
        yield
    for i in range(int(rng.integers(3, 7))):
        p = base[int(rng.integers(n))] + np.array([rng.normal(0, 0.2), 0.0, rng.normal(0, 0.2)])
        t0, ph = rng.uniform(0.3, 0.5), rng.uniform(0, 3)
        pink = rng.random() < (0.85 if lotus else 0.4)
        col = _rgb(1.0, 0.62, 0.80) if pink else _rgb(1.0, 0.98, 0.95)
        if lotus:
            h = rng.uniform(0.35, 0.75)
            st = arc(p, rng.uniform(0, 6.28), math.radians(87), h, math.radians(10), 4)
            b.line(st, 0.008, 0.006, green * 0.8, sw=(0, 0.05), ph=ph, b=(t0, t0 + 0.3), thin=0.08)
            c0 = st[-1]
            for ring, (k, tilt, ln) in enumerate(((7, 0.35, 0.10), (9, 0.75, 0.12), (10, 1.2, 0.11))):
                a = np.arange(k) * 2 * math.pi / k + ring * 0.4
                d = np.stack([np.cos(a) * math.sin(tilt), np.full(k, math.cos(tilt)), np.sin(a) * math.sin(tilt)], 1)
                b.leaves(c0 + d * 0.01, d, ln, 0.05, col * (0.82 + 0.1 * ring), sw=0.05, ph=ph,
                         b=t0 + 0.3 + 0.12 * ring + rng.uniform(0, 0.06, k), tr=0.75, keep=2.8, droop=-0.2,
                         gl=PETAL_GLOW)
            b.add(c0 + np.array([0, 0.03, 0]), _rgb(1.0, 0.85, 0.3), 0.022, sw=0.05, ph=ph, b=t0 + 0.6, keep=2.5,
                  k=K_FLOWER)
        else:
            c0 = p + np.array([0, 0.03, 0])
            for ring, (k, tilt, ln) in enumerate(((8, 1.35, 0.085), (7, 0.9, 0.07), (5, 0.45, 0.05))):
                a = np.arange(k) * 2 * math.pi / k + ring * 0.4
                d = np.stack([np.cos(a) * math.sin(tilt), np.full(k, math.cos(tilt)), np.sin(a) * math.sin(tilt)], 1)
                b.leaves(c0, d, ln, 0.035, col * (0.9 + 0.08 * ring), sw=0.004, ph=ph, b=t0 + 0.2 + 0.12 * ring, tr=0.7,
                         keep=3.0, gl=PETAL_GLOW)
            b.add(c0 + np.array([0, 0.02, 0]), _rgb(1.0, 0.82, 0.2), 0.016, sw=0.004, ph=ph, b=t0 + 0.5, keep=2.6,
                  k=K_FLOWER)
        yield
    return b.finish(kind="water", gmax=1.1, shadow=0.0)


# =====================================================================================
# small things, stones and furniture
# =====================================================================================
def mushrooms(rng, glow=0.0):
    """A troop of toadstools; with `glow`, the pale blue-green lamps of the fern grotto."""
    b = Builder(rng)
    n = int(rng.integers(6, 13))
    base = scatter(rng, n, 0.35, 0.25)
    for i in range(n):
        h, R = rng.uniform(0.06, 0.2), rng.uniform(0.035, 0.09)
        t0 = rng.uniform(0, 0.5)
        top = base[i] + np.array([rng.normal(0, 0.012), h, rng.normal(0, 0.012)])
        b.line([base[i], top], 0.014, 0.011, _rgb(0.85, 0.82, 0.72) if not glow else _rgb(0.55, 0.85, 0.80),
               b=(t0, t0 + 0.3), gl=glow * 0.5, thin=0.08)
        k = int(26 + 300 * R)
        v = _units(rng.normal(0, 1, (k, 3)))
        v[:, 1] = np.abs(v[:, 1])
        spot = rng.random(k) < 0.14
        if glow:
            col = np.where(spot[:, None], _rgb(0.6, 0.9, 0.85), _rgb(0.16, 0.62, 0.52) * rng.uniform(0.7, 1.1, (k, 1)))
        else:
            col = np.where(spot[:, None], _rgb(0.98, 0.96, 0.9), _rgb(0.82, 0.14, 0.10) * rng.uniform(0.8, 1.1, (k, 1)))
        b.add(top + v * np.array([R, R * 0.6, R]), col, R * 0.3, n=v, b=t0 + 0.3 + 0.2 * (1 - v[:, 1]), gl=glow,
              keep=2.2, k=K_LIGHT if glow else K_FLOWER)
        yield
    return b.finish(kind="ground", gmax=1.1, shadow=0.1, grow=2.5)


def boulder(rng, moss=0.6):
    """A weathered rock with moss on its shoulders."""
    b = Builder(rng)
    rx, ry, rz = rng.uniform(0.35, 0.75), rng.uniform(0.22, 0.45), rng.uniform(0.3, 0.6)
    n = int(1400 * (rx * rz + ry * (rx + rz)) / 0.5)
    v = _units(rng.normal(0, 1, (n, 3)))
    v[:, 1] = np.abs(v[:, 1])
    lump = 1.0 + sum(0.09 * np.sin(v @ rng.normal(0, 2.4, 3) + rng.uniform(0, 6.28)) for _ in range(4))
    P = v * np.array([rx, ry, rz]) * lump[:, None]
    nrm = _units(v / np.array([rx, ry, rz]) + rng.normal(0, 0.12, (n, 3)))
    grey = _rgb(0.36, 0.37, 0.40) * rng.uniform(0.75, 1.15, (n, 1))
    green = _rgb(0.20, 0.40, 0.14) * rng.uniform(0.7, 1.3, (n, 1))
    m = np.clip((nrm[:, 1] - (1.0 - moss)) * 3.0 + rng.normal(0, 0.25, n), 0, 1)[:, None]
    b.add(P, grey * (1 - m) + green * m, 0.03, n=nrm, keep=1.3, k=K_STONE)
    b.add([[0, ry * 0.45, 0]], _rgb(0.13, 0.14, 0.15), min(rx, rz) * 0.8, keep=1.2, k=K_STONE,
          mw=0.3)                                                                       # no gaps between the points
    b.info["perches"] = [(0.0, float(P[:, 1].max()) + 0.02, 0.0)]
    return b.finish(kind="rock", shadow=0.5, static=True)


def log(rng):
    """A fallen trunk gone soft with moss, a few toadstools along it."""
    b = Builder(rng, fine=0.03)
    L, r = rng.uniform(1.6, 3.0), rng.uniform(0.14, 0.22)
    pts = np.stack([np.linspace(-L / 2, L / 2, 6), r * 0.85 + rng.normal(0, 0.02, 6), rng.normal(0, 0.05, 6)], 1)
    b.tube(pts, r, r * 0.85, _rgb(0.24, 0.17, 0.12), bark=0.45)
    k = int(L * 160)
    x = rng.uniform(-L / 2, L / 2, k)
    a = rng.normal(0, 0.6, k)
    P = np.stack([x, r * 0.85 + np.cos(a) * r * 1.02, np.sin(a) * r * 1.02], 1)
    b.add(P, _rgb(0.20, 0.42, 0.15) * rng.uniform(0.7, 1.3, (k, 1)), 0.03,
          n=_units(np.stack([np.zeros(k), np.cos(a), np.sin(a)], 1)), keep=1.3)
    for i in range(int(rng.integers(3, 7))):
        x0 = rng.uniform(-L / 2, L / 2)
        top = np.array([x0, r * 1.75 + rng.uniform(0.04, 0.1), rng.normal(0, 0.05)])
        b.line([[x0, r * 1.6, top[2]], top], 0.012, 0.01, _rgb(0.8, 0.78, 0.7), thin=0.08)
        v = _units(rng.normal(0, 1, (22, 3)))
        v[:, 1] = np.abs(v[:, 1])
        b.add(top + v * np.array([0.05, 0.03, 0.05]), _rgb(0.72, 0.52, 0.30) * rng.uniform(0.8, 1.2, (22, 1)), 0.018,
              n=v, keep=2.0, k=K_FLOWER)
    b.info["perches"] = [(float(rng.uniform(-L / 3, L / 3)), r * 1.75, 0.0)]
    return b.finish(kind="rock", shadow=0.4, static=True)


IRON = _rgb(0.10, 0.10, 0.12)


def lantern(rng):
    """A slim iron post with a warm lamp: the path's only artificial light."""
    b = Builder(rng)
    h = 2.15
    b.tube([[0, 0, 0], [0, h * 0.5, 0], [0, h, 0]], 0.035, 0.028, IRON, bark=0.1, k=K_STONE)
    hook = np.array([[0, h, 0], [0.02, h + 0.14, 0], [0.16, h + 0.2, 0], [0.3, h + 0.12, 0], [0.32, h + 0.02, 0]])
    b.line(hook, 0.014, 0.012, IRON, thin=0.1, k=K_STONE)
    lamp = np.array([0.32, h - 0.12, 0.0])
    v = _units(rng.normal(0, 1, (26, 3)))
    b.add(lamp + v * np.array([0.075, 0.1, 0.075]), _rgb(1.0, 0.74, 0.36), 0.035, n=v, gl=1.0, keep=4.0, mass=False)
    b.add(lamp + np.array([[0, 0.12, 0], [0, -0.12, 0]]), IRON, 0.05, keep=2.0, k=K_STONE, mass=False)
    b.info["lights"] = [(0.32, h - 0.12, 0.0, 1.0, 0.62, 0.28, 3.2)]
    b.info["perches"] = [(0.16, h + 0.21, 0.0)]
    return b.finish(kind="post", shadow=0.15, static=True)


def stone_lantern(rng):
    """A mossy stone lantern, the kind that sits by water: a candle behind four small windows."""
    b = Builder(rng)
    stone = _rgb(0.34, 0.35, 0.37)

    def block(y0, y1, w0, w1, n, col=stone, gl=0.0, sides=False):
        y = rng.uniform(y0, y1, n)
        w = w0 + (w1 - w0) * (y - y0) / max(y1 - y0, 1e-6)
        a = rng.uniform(0, 4, n)
        f = a % 1 * 2 - 1
        q = a.astype(int)
        x = np.where(q % 2 == 0, f, np.where(q == 1, 1.0, -1.0)) * w
        z = np.where(q % 2 == 1, f, np.where(q == 0, 1.0, -1.0)) * w
        nrm = np.stack([(q == 1) * 1.0 - (q == 3) * 1.0, np.full(n, 0.35), (q == 0) * 1.0 - (q == 2) * 1.0], 1)
        c = np.asarray(col)[None, :] * rng.uniform(0.75, 1.15, (n, 1))
        if not gl:
            moss = np.clip((y - y0) / max(y1 - y0, 1e-6) - 0.6 + rng.normal(0, 0.2, n), 0, 1)[:, None] * 0.7
            c = c * (1 - moss) + _rgb(0.2, 0.38, 0.15) * moss
        b.add(np.stack([x, y, z], 1), c, 0.028, n=_units(nrm), gl=gl, keep=1.6 if not gl else 4.0,
              k=K_LIGHT if gl else K_STONE, mass=not gl)

    block(0.0, 0.12, 0.22, 0.18, 120)
    block(0.12, 0.62, 0.075, 0.07, 200)
    block(0.62, 0.72, 0.20, 0.20, 110)
    block(0.72, 0.98, 0.15, 0.15, 150)
    block(0.77, 0.93, 0.152, 0.152, 44, col=_rgb(1.0, 0.72, 0.34), gl=1.0)
    block(0.98, 1.05, 0.30, 0.26, 130)
    block(1.05, 1.22, 0.24, 0.04, 150)
    b.add([[0, 1.27, 0]], stone, 0.05, keep=2.0, k=K_STONE)
    b.add([[0, 0.3, 0], [0, 0.67, 0], [0, 0.85, 0], [0, 1.08, 0]], stone * 0.45, [0.07, 0.17, 0.13, 0.2], keep=1.5,
          k=K_STONE, mw=0.3)
    b.info["lights"] = [(0.0, 0.85, 0.0, 1.0, 0.60, 0.26, 2.3)]
    b.info["perches"] = [(0.0, 1.33, 0.0)]
    return b.finish(kind="post", shadow=0.3, static=True)


def growbed(rng):
    """The bay showing through: a hydroponic tray of seedlings under a magenta grow-light strip,
    with a labelled stake and the cyan pilot lights of the irrigation line."""
    b = Builder(rng)
    w, d, h = 0.85, 0.32, 0.95
    frame = _rgb(0.16, 0.17, 0.2)
    for sx in (-1, 1):
        b.line([[sx * w, 0, 0], [sx * w, h, 0]], 0.014, 0.014, frame, thin=0.08, k=K_STONE)
    b.line([[-w, h, 0], [w, h, 0]], 0.02, 0.02, frame, thin=0.08, k=K_STONE)
    k = 34
    b.add(np.stack([np.linspace(-w * 0.92, w * 0.92, k), np.full(k, h - 0.03), np.zeros(k)], 1), _rgb(1.0, 0.30, 0.78),
          0.022, n=[0, -1, 0], gl=1.0, keep=4.0, mass=False)
    for z in (-d, d):                                             # the tray
        b.line([[-w, 0.16, z], [w, 0.16, z]], 0.018, 0.018, _rgb(0.07, 0.08, 0.10), thin=0.08, k=K_STONE)
    b.add(np.stack([rng.uniform(-w, w, 60), np.full(60, 0.15), rng.uniform(-d, d, 60)], 1), _rgb(0.06, 0.07, 0.09),
          0.05, keep=1.5, k=K_STONE, mass=False)
    b.add(np.stack([np.linspace(-w * 0.8, w * 0.8, 5), np.full(5, 0.19), np.full(5, d + 0.01)], 1),
          _rgb(0.2, 0.9, 0.8), 0.011, gl=1.0, keep=5.0, mass=False)
    m = int(rng.integers(20, 30))
    for i in range(m):                                            # seedlings: two seed leaves, then true leaves
        p = np.array([rng.uniform(-w * 0.9, w * 0.9), 0.17, rng.uniform(-d * 0.8, d * 0.8)])
        t0, hh = rng.uniform(0.0, 0.7), rng.uniform(0.06, 0.22)
        top = p + np.array([rng.normal(0, 0.01), hh, rng.normal(0, 0.01)])
        b.line([p, top], 0.005, 0.004, _rgb(0.45, 0.75, 0.35), b=(t0, t0 + 0.25), sw=(0, 0.01), thin=0.06)
        a = rng.uniform(0, 3.14)
        for j, (yy, ln) in enumerate(((1.0, 0.035), (0.6, 0.05))):
            dd = np.array([[math.cos(a + j * 1.57), 0.5, math.sin(a + j * 1.57)],
                           [-math.cos(a + j * 1.57), 0.5, -math.sin(a + j * 1.57)]])
            b.leaves(p + (top - p) * yy, _units(dd), ln, 0.028, _rgb(0.36, 0.78, 0.30) * rng.uniform(0.85, 1.15),
                     b=t0 + 0.2 + 0.2 * j, tr=0.6, keep=2.5, sw=0.01)
        yield
    st = np.array([w + 0.18, 0.0, d])                              # the labelled stake
    b.line([st, st + np.array([0, 0.34, 0])], 0.006, 0.006, _rgb(0.5, 0.45, 0.35), thin=0.06, k=K_STONE, mass=False)
    b.add(st + np.array([[0, 0.33, 0], [0.03, 0.33, 0], [0, 0.37, 0], [0.03, 0.37, 0]]), _rgb(0.85, 0.88, 0.92), 0.02,
          keep=3.0, k=K_STONE, mass=False)
    b.info["lights"] = [(0.0, h - 0.1, 0.0, 0.8, 0.2, 0.58, 1.0)]       # (a pool under the tray, not a pink path)
    return b.finish(kind="post", shadow=0.25, gmax=1.3, grow=3.0, g0=(0.2, 0.8))


def _vine(b, path, rad, n, leaf, flowers=None, b0=0.1, b1=0.9, fl_r=0.032, fl_n=3):
    """Foliage climbing along a polyline: it is born foot first, so the vine visibly climbs.  (A generator.)"""
    rng = b.rng
    k = max(2, int(np.linalg.norm(np.diff(path, axis=0), axis=1).sum() / (rad * 1.1)))
    u = (np.arange(k) + rng.random(k) * 0.8) / k
    cen = along(path, u) + rng.normal(0, rad * 0.35, (k, 3))
    crown = cen.mean(0)
    cr = float(np.linalg.norm(cen - crown, axis=1).max()) + 0.2
    ph = rng.uniform(0, 1.2, k)
    for i in range(k):                                            # per ball, so each has its own birth
        tb = b0 + (b1 - b0) * u[i]
        b.clumps(cen[i:i + 1], rad * rng.uniform(0.8, 1.2), n, leaf, 0.04, crown, cr, 0.03, ph[i], b=(tb, tb + 0.12),
                 tr=0.5, core=0.75, core_k=0.5, area=0.6)
        if flowers is not None and rng.random() < 0.8:
            b.clumps(cen[i:i + 1] + rng.normal(0, rad * 0.5, (1, 3)), rad * 0.9, fl_n, flowers, fl_r, crown, cr, 0.03,
                     ph[i], b=(tb + 0.15, tb + 0.3), tr=0.6, keep=2.6, shell=0.15, ao=0.3, area=0.6, gl=PETAL_GLOW)
        yield
    return cen


def rose_arch(rng, kind=0):
    """An iron arch over the path, a rambler rose climbing both sides to meet at the top."""
    b = Builder(rng, fine=0.03)
    w, hp, rise = 1.35, 1.95, 0.8
    a = np.linspace(math.pi, 0, 13)
    hoop = np.concatenate([[[-w, 0, 0]], np.stack([np.cos(a) * w, hp + np.sin(a) * rise, np.zeros(13)], 1),
                           [[w, 0, 0]]])
    for z in (-0.22, 0.22):
        b.line(hoop + np.array([0, 0, z]), 0.016, 0.016, IRON, thin=0.06, k=K_STONE)
    for i in range(1, 14, 2):
        b.line([hoop[i] + np.array([0, 0, -0.22]), hoop[i] + np.array([0, 0, 0.22])], 0.01, 0.01, IRON, thin=0.06,
               k=K_STONE, mass=False)
    pal = BUSH["rose"]["roses"][kind % 3]
    half = len(hoop) // 2 + 1
    for side in (hoop[:half], hoop[::-1][:half]):
        yield from _vine(b, side + rng.normal(0, 0.03, side.shape), 0.2, 9, BUSH["rose"]["leaf"], pal, b0=0.05,
                         b1=0.85)
    b.info["perches"] = [(0.0, hp + rise + 0.08, 0.0)]
    return b.finish(kind="arch", shadow=0.3, gmax=1.25, g0=(0.55, 1.2), grow=1.5)


def pergola(rng, kind="violet"):
    """One bay of a timber pergola hung with wisteria: the racemes sway overhead as you pass under."""
    b = Builder(rng, fine=0.03)
    w, h, L = 1.5, 2.55, 2.5
    oak = _rgb(0.30, 0.24, 0.18)
    for sx in (-1, 1):
        b.tube([[sx * w, 0, 0], [sx * w, h * 0.5, 0], [sx * w, h, 0]], 0.06, 0.055, oak, bark=0.25)
        b.line([[sx * w, h, -L / 2], [sx * w, h, L / 2]], 0.045, 0.045, oak * 0.9, thin=0.06)
    b.line([[-w - 0.25, h + 0.06, 0], [w + 0.25, h + 0.06, 0]], 0.05, 0.05, oak, thin=0.06)
    for x in (-0.9, -0.3, 0.3, 0.9):
        b.line([[x, h + 0.1, -L / 2], [x, h + 0.1, L / 2]], 0.022, 0.022, oak * 0.85, thin=0.08)
    leaf = [_rgb(0.26, 0.50, 0.20), _rgb(0.36, 0.60, 0.24)]
    side = 1 if rng.random() < 0.5 else -1
    stem = np.array([[side * (w - 0.05), 0, 0.05], [side * (w + 0.06), h * 0.35, -0.05],
                     [side * (w - 0.06), h * 0.7, 0.06], [side * w, h + 0.1, 0.0]])
    b.line(stem, 0.03, 0.02, _rgb(0.26, 0.2, 0.15), b=(0.0, 0.3), thin=0.1)
    top = np.array([[side * w, h + 0.15, 0], [side * w * 0.4, h + 0.2, rng.uniform(-0.8, 0.8)],
                    [-side * w * 0.4, h + 0.2, rng.uniform(-0.8, 0.8)], [-side * w, h + 0.15, rng.uniform(-0.8, 0.8)]])
    yield from _vine(b, top, 0.3, 9, leaf, b0=0.3, b1=0.75)
    yield from _vine(b, np.array([[side * w, h + 0.12, -L / 2], [side * w, h + 0.12, L / 2]]), 0.26, 8, leaf,
                     b0=0.35, b1=0.7)
    pal = np.array([_rgb(0.62, 0.50, 0.96), _rgb(0.72, 0.60, 1.0), _rgb(0.52, 0.40, 0.88)] if kind == "violet" else
                   [_rgb(0.97, 0.96, 1.0), _rgb(0.92, 0.90, 0.98), _rgb(1.0, 0.95, 0.98)])
    for i in range(int(rng.integers(36, 50))):                    # the hanging racemes
        p = np.array([rng.uniform(-w, w), h + rng.uniform(-0.05, 0.15), rng.uniform(-L / 2, L / 2)])
        ln = rng.uniform(0.28, 0.65)
        k = int(ln / 0.035)
        u = (np.arange(k) + 0.5) / k
        ph, tb = rng.uniform(0, 1.5), rng.uniform(0.6, 0.85)
        P = p + np.stack([rng.normal(0, 0.012, k), -ln * u, rng.normal(0, 0.012, k)], 1)
        c = pal[int(rng.integers(3))]
        b.add(P, c * (1.0 - 0.3 * u)[:, None] * rng.uniform(0.85, 1.1, (k, 1)), 0.036 * (1 - 0.6 * u),
              sw=0.015 + 0.06 * u, ph=ph + 0.5 * u, b=tb + 0.3 * u, tr=0.7, keep=2.4, n=[0.0, 0.3, -1.0],
              gl=PETAL_GLOW)
        yield
    b.info["perches"] = [(side * w, h + 0.2, 0.0)]
    return b.finish(kind="arch", shadow=0.45, gmax=1.25, petal=tuple(pal[0]), petals=0.5, g0=(0.8, 1.2))


# =====================================================================================
# the luminous garden
# =====================================================================================
LUMEN = dict(root=_rgb(0.11, 0.37, 0.48), tip=_rgb(0.30, 0.86, 0.95),
             polyp=[_rgb(0.40, 1.0, 0.85), _rgb(0.72, 0.58, 1.0), _rgb(0.70, 0.95, 1.0)])


def coral_tree(rng, hue=0):
    """Lumen coral: a forking tree that brightens towards its tips, each tip a glowing polyp."""
    b = Builder(rng, fine=0.02)
    limbs, tips = yield from skeleton(rng, trunk=rng.uniform(0.9, 1.6), radius=rng.uniform(0.09, 0.13), depth=6,
                                      branches=(2, 2), spread=(14, 30), decay=(0.74, 0.86), up=0.04, gnarl=0.1,
                                      lean=0.06, taper=0.8)
    root, tip = (LUMEN["root"], LUMEN["tip"]) if hue == 0 else (_rgb(0.30, 0.14, 0.48), _rgb(0.85, 0.55, 1.0))
    far = yield from wood(b, limbs, root, twig=tip, sway=0.05, bark=0.18, glow=(0.06, 0.62))
    pos = np.array([t[0] for t in tips])
    crown = pos.mean(0)
    cr = float(np.linalg.norm(pos - crown, axis=1).max()) + 0.2
    pal = LUMEN["polyp"] if hue == 0 else [_rgb(1.0, 0.6, 0.92), _rgb(0.74, 0.58, 1.0), _rgb(0.9, 0.8, 1.0)]
    b.clumps(pos, 0.07, 4, pal, 0.028, crown, cr, 0.05, rng.uniform(0, 1.2, len(pos)), b=(0.6, 1.0), tr=0.0, gl=0.9,
             keep=2.2, ao=0.0)
    b.info["perches"] = []
    return b.finish(kind="tree", shadow=0.25, glowing=True, spores=tuple(pal[0]))


def glow_fern(rng):
    """A fern whose fronds carry light out to their tips."""
    b = Builder(rng)
    nf = int(rng.integers(7, 11))
    for i in range(nf):
        az = i * 2 * math.pi * GOLD + rng.normal(0, 0.2)
        age = i / nf
        L = rng.uniform(0.8, 1.3) * (0.75 + 0.35 * (1 - age))
        b0 = 0.05 + 0.75 * age
        yield from frond(b, [0.0, 0.02, 0.0], az, math.radians(rng.uniform(50, 75) + 15 * age), L,
                         math.radians(rng.uniform(60, 100)), _rgb(0.10, 0.34, 0.40), _rgb(0.55, 1.0, 0.92), 0.15,
                         0.05 * L, rng.uniform(0, 1.2), b0, b0 + 0.3, keep=1.5, gl=0.85)
        yield
    return b.finish(kind="ground", gmax=1.25, shadow=0.15, glowing=True, grow=2.2)


def spore_pod(rng):
    """A cluster of translucent bulbs on stalks; they breathe light and shed drifting spores."""
    b = Builder(rng)
    n = int(rng.integers(3, 7))
    base = scatter(rng, n, 0.3)
    for i in range(n):
        h, R = rng.uniform(0.3, 0.9), rng.uniform(0.07, 0.14)
        t0, ph = rng.uniform(0, 0.3), rng.uniform(0, 1.5)
        st = arc(base[i], rng.uniform(0, 6.28), math.radians(rng.uniform(75, 88)), h, math.radians(rng.uniform(5, 30)),
                 5)
        b.line(st, 0.012, 0.008, _rgb(0.14, 0.30, 0.42), _rgb(0.4, 0.7, 0.9), sw=(0, 0.05), ph=ph, b=(t0, t0 + 0.4),
               gl=0.3, thin=0.08)
        k = int(40 + 500 * R)
        v = _units(rng.normal(0, 1, (k, 3)))
        col = _rgb(0.75, 0.55, 1.0) if rng.random() < 0.5 else _rgb(0.45, 0.95, 1.0)
        b.add(st[-1] + v * np.array([R, R * 1.25, R]), col * rng.uniform(0.6, 1.1, (k, 1)), R * 0.28, n=v, sw=0.05,
              ph=ph, b=t0 + 0.4 + 0.25 * (1 - v[:, 1]) * 0.5, gl=0.8, keep=2.4)
        b.add(st[-1], col * 0.5, R * 0.8, sw=0.05, ph=ph, b=t0 + 0.45, gl=0.5, keep=2.0)
        yield
    return b.finish(kind="ground", gmax=1.1, shadow=0.1, glowing=True, spores=(0.7, 0.75, 1.0))


# =====================================================================================
# registry
# =====================================================================================
SPECIES = {
    # name: (generator, kwargs, how many different individuals to keep)
    "cherry": (blossom_tree, dict(kind="pink"), 3),
    "plum": (blossom_tree, dict(kind="plum"), 2),
    "pear": (blossom_tree, dict(kind="white"), 2),
    "weeping cherry": (blossom_tree, dict(kind="pink", weep=0.55), 2),
    "canopy": (canopy_tree, {}, 3),
    "maple": (maple, dict(kind="red"), 2),
    "ginkgo": (maple, dict(kind="gold"), 1),
    "willow": (willow, {}, 2),
    "birch": (birch, {}, 3),
    "cypress": (cypress, {}, 2),
    "palm": (palm, {}, 2),
    "tree fern": (tree_fern, {}, 2),
    "bamboo": (bamboo, {}, 3),
    "banana": (banana, {}, 2),
    "monstera": (monstera, {}, 2),
    "fern": (fern, {}, 3),
    "box": (bush, dict(kind="box"), 2),
    "topiary ball": (bush, dict(kind="box", shape="ball"), 1),
    "topiary cone": (bush, dict(kind="box", shape="cone"), 1),
    "hydrangea": (bush, dict(kind="hydrangea"), 3),
    "azalea": (bush, dict(kind="azalea"), 3),
    "rose": (bush, dict(kind="rose"), 3),
    "grass": (grass, {}, 3),
    "pampas": (grass, dict(tall=True), 2),
    "reeds": (reeds, {}, 2),
    "lavender": (lavender, {}, 2),
    "tulips": (tulips, dict(kind="mixed"), 2),
    "tulips red": (tulips, dict(kind="red"), 1),
    "tulips gold": (tulips, dict(kind="gold"), 1),
    "tulips pink": (tulips, dict(kind="pink"), 1),
    "tulips white": (tulips, dict(kind="white"), 1),
    "daffodils": (daffodils, {}, 2),
    "daisies": (daisies, {}, 2),
    "poppies": (poppies, {}, 2),
    "bluebells": (bluebells, {}, 2),
    "foxgloves": (spires, dict(kind="foxglove"), 2),
    "delphiniums": (spires, dict(kind="delphinium"), 2),
    "sunflowers": (sunflowers, {}, 2),
    "lilies": (lilies, {}, 2),
    "iris": (iris, {}, 2),
    "waterlilies": (waterlilies, {}, 3),
    "lotus": (waterlilies, dict(lotus=True), 2),
    "mushrooms": (mushrooms, {}, 2),
    "glowcaps": (mushrooms, dict(glow=0.7), 2),
    "boulder": (boulder, {}, 3),
    "log": (log, {}, 2),
    "lantern": (lantern, {}, 1),
    "stone lantern": (stone_lantern, {}, 1),
    "growbed": (growbed, {}, 2),
    "rose arch": (rose_arch, {}, 2),
    "pergola": (pergola, dict(kind="violet"), 3),
    "pergola white": (pergola, dict(kind="white"), 2),
    "lumen coral": (coral_tree, {}, 3),
    "violet coral": (coral_tree, dict(hue=1), 2),
    "moon lily": (lilies, dict(glow=0.6), 2),
    "glow fern": (glow_fern, {}, 2),
    "spore pod": (spore_pod, {}, 2),
}
# the species whose builders finish with static=True (fully grown, never growing): the scene draws a plant's random
# numbers before its model exists (see Garden.spawn), and a static plant draws two fewer
STATIC = frozenset(("boulder", "log", "lantern", "stone lantern"))

NODE_LOD = 20.0          # bamboo joints show from this scale on (px per metre): where they lie four cells apart
PLUME = 0.5              # ... and from this far up a culm (0..1) it counts as foliage, not as a stroke
S0 = 0.5                 # coarsest scale in the LOD table (px per metre)
LSTEP = 8                # table steps per octave of scale
NLEV = 88                # ... up to S0 * 2 ** 11 px per metre
RESERVE = 900_000        # discs the bank makes room for at the start (the whole flora, mip levels and all)
CHUNK = 3.2              # side of the cells a big model is cut into (m)
CHUNK_MIN = 500          # ... a cell with fewer discs than this joins a neighbour
NCHUNK = 1024            # ... and how many chunks the bank makes room for


class ModelBank:
    """Builds models and keeps them all in flat arrays for the renderer.  A model is built in
    small steps (see `work`), a slice of a millisecond per frame, well before the walk reaches the
    room that needs it.  A species nobody has built yet is built in larger slices while plants wait
    for it (Garden._grow), and on the spot only when asked to (get, for the debug hooks)."""

    def __init__(self, seed):
        self.seed = int(seed)
        self.models = []                # Model objects, index = model id
        self.ids = {}                   # species -> [model id or None per individual]
        self.job = None                 # (species, individual, generator) being built in the background
        self.npts = 0
        self.cap = 0
        self.levels = S0 * 2.0 ** (np.arange(NLEV) / LSTEP)
        # per chunk: where its discs start, how many are worth drawing at each scale level, its bounding sphere
        self.nchunk = 0
        self.off = np.zeros(NCHUNK, np.int64)
        self.cnt = np.zeros((NCHUNK, NLEV), np.int64)
        self.ccen = np.zeros((NCHUNK, 3), np.float32)
        self.crad = np.zeros(NCHUNK, np.float32)
        self.meta = {k: np.zeros(0, np.float32) for k in ("height", "radius", "shadow", "gmax", "nlights", "grow")}
        self.crown = np.zeros((0, 4), np.float32)
        self._reserve(RESERVE)

    def _reserve(self, cap):
        """Room for `cap` discs.  (Zeroed pages cost nothing until they are written, so the whole
        flora is reserved at once and no frame ever pays for moving the arrays.)"""
        for k in FIELDS:
            old = getattr(self, k, None)
            new = np.zeros((cap, 3) if k in "PCN" else (cap,), np.float32)
            if old is not None:
                new[:self.npts] = old[:self.npts]
            setattr(self, k, new)
        self.cap = cap

    def _steps(self, species, v):
        """Generator that builds individual v of a species and registers it: the species' own
        planning, then the assembly of the model, then one copy into the flat store."""
        fn, kw, nvar = SPECIES[species]
        rng = np.random.default_rng([self.seed, sum(map(ord, species)), v])
        b = fn(rng, **(dict(kw, kind=v) if fn is rose_arch else kw))
        if not isinstance(b, Builder):
            b = yield from b
        yield
        m = yield from b.model_steps()
        yield
        self.ids.setdefault(species, [None] * nvar)[v] = yield from self._append(m, species)

    def ready(self, species):
        """Whether an individual of the species is built (so that get() returns at once)."""
        ids = self.ids.get(species)
        return ids is not None and any(i is not None for i in ids)

    def get(self, species, pick):
        """Model id for a species; `pick` (any int) chooses among the individuals built so far.
        (The background builder adds the others in time; only when there is none is one built now.)"""
        ids = self.ids.setdefault(species, [None] * SPECIES[species][2])
        ready = [i for i in ids if i is not None]
        if ready:
            return ready[pick % len(ready)]
        v = pick % len(ids)
        if self.job is not None and self.job[0] == species:      # half built already: finish that one
            v, steps, self.job = self.job[1], self.job[2], None
        else:
            steps = self._steps(species, v)
        for _ in steps:
            pass
        return ids[v]

    def missing(self, species_list, prefer=None, firsts=False):
        """The next (species, individual) to build for the list: first one of each species (`prefer`: which
        individual, by species; default the first), then the rest (unless `firsts`)."""
        later = None
        for sp in species_list:
            ids = self.ids.get(sp) or [None] * SPECIES[sp][2]
            if all(i is None for i in ids):
                return sp, (prefer or {}).get(sp, 0)
            if later is None and None in ids:
                later = (sp, ids.index(None))
        return None if firsts else later

    def work(self, wanted, budget=0.0008, prefer=None, firsts=False):
        """Background building: spend about `budget` seconds on the models the list `wanted` lacks, in its order
        (`prefer`, `firsts`: see missing).  A model under way is finished first, whatever it is for."""
        t_end = time.perf_counter() + budget
        while True:
            if self.job is None:
                nxt = self.missing(wanted, prefer, firsts)
                if nxt is None:
                    return
                self.job = (nxt[0], nxt[1], self._steps(*nxt))
            try:
                while time.perf_counter() < t_end:
                    next(self.job[2])
                return
            except StopIteration:
                self.job = None                 # (done: on to the next one while there is time)

    def _append(self, m, species):
        """Copy a finished model into the flat store and register it (a generator, a field or two per step;
        it returns the model's id).  Its room in the store is taken at once and everything else is done in the
        last step, so a model built meanwhile (see get) simply goes after it."""
        m.species = species
        n0, n1 = self.npts, self.npts + m.n
        if n1 > self.cap:
            self._reserve(max(n1, self.cap + self.cap // 2))
        self.npts = n1
        for k in FIELDS:
            getattr(self, k)[n0:n1] = m.arrays[k]
            if k in "PCNKB":
                yield
        m.arrays = None
        self.models.append(m)
        c0 = self.nchunk
        if c0 + len(m.chunks) > len(self.off):                # (never in practice: NCHUNK holds the whole flora)
            grow = max(len(self.off), len(m.chunks))
            self.off, self.crad = np.append(self.off, np.zeros(grow, np.int64)), np.append(self.crad, np.zeros(grow))
            self.cnt = np.concatenate([self.cnt, np.zeros((grow, NLEV), np.int64)])
            self.ccen = np.concatenate([self.ccen, np.zeros((grow, 3), np.float32)])
        for j, (a, b, c, rad) in enumerate(m.chunks, c0):
            self.off[j] = n0 + a
            self.cnt[j] = np.searchsorted(m.LOD[a:b], self.levels, "right")
            self.ccen[j], self.crad[j] = c, rad
        self.nchunk = m.c1 = c0 + len(m.chunks)
        m.c0 = c0
        m.LOD = None
        info = m.info
        for k, v in (("height", m.height), ("radius", m.radius), ("shadow", info.get("shadow", 0.5)),
                     ("gmax", info.get("gmax", 1.2)), ("nlights", len(m.lights)), ("grow", info.get("grow", 1.0))):
            self.meta[k] = np.append(self.meta[k], np.float32(v))
        self.crown = np.concatenate([self.crown, np.array([m.crown], np.float32)])
        return len(self.models) - 1
