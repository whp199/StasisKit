# SPDX-License-Identifier: AGPL-3.0-or-later
"""POOL ROOMS renderer: a sector column caster with per-pixel surface shading, all in float32.

Geometry.  Every screen column walks the cell grid once (a DDA shared by all columns).  At each
cell boundary the floor and ceiling heights on both sides project to screen rows; taking running
minima / maxima of those rows gives, per column, a stack of spans (floor of this cell, the riser
up to the next one, ...; the same from the top for ceilings and lintels).  A histogram plus a
cumulative sum turns the stacks into a span index for every pixel, and each span carries the two
coefficients of its inverse depth (linear in the screen row for horizontal surfaces, constant for
vertical ones) and a material code.  From the depth every pixel gets its world position, so all
texturing is done in world space and nothing swims.

Shading.  Tile joints are box-filtered with the pixel's footprint on the surface (no moire);
lighting comes from two small light maps (ambient occlusion, glow of nearby water) and a few
analytic terms; anything below the water level is seen through the water: refraction wobble,
absorption along the path, caustics, and on the surface a Fresnel mirror of the ceiling lights.
Skylights throw sheared Gaussian shafts that are integrated along each view ray up to the depth
buffer.  Free-standing objects are drawn afterwards by poolrooms_prims against the same buffer.

For the ASCII rendition (see poolrooms.py) the same pass also yields an "ink" buffer - how much
glyph each pixel deserves on top of its tone: none for plain tile, more for lamps, glints, water
and caustics - and the thin strokes of the drawing (tile joints, edges), each with the direction
it runs in on screen.
"""

import math

import numpy as np

from .poolrooms_world import (BIG, C_DOWN, C_PANEL, C_SKY, C_STRIPX, C_STRIPY, D_LAMP, F_ACCENT, F_BASIN, F_COPING,
                              F_DEEP, F_KIDS, F_LANEX, F_LANEY, F_RIVER, F_SOIL, F_STILL, F_TILE, LM, NW, SIGN_H,
                              SIGN_W, W_ACCENT, W_FALL, W_GLASS, W_PLANTER, WL)

f32 = np.float32
TAU = 2 * math.pi
KMAX = 72               # most cell boundaries a column may cross
WARM = (1.0, 0.84, 0.58)  # wall lamps
FAR = 34.0              # everything dissolves into haze by here (the window guarantees 36 cells)

LOOKS = {
    # haze, wall tile, water, lamp, sky light, sun shaft colour, sun shear (x, y), fog, ambient, lamp level, glow...
    # ink: for the ASCII rendition - the strength of a tile joint's stroke, and the ink left in the far haze
    "daylight": dict(haze=(0.80, 0.89, 0.91), wall=(0.90, 0.95, 0.96), water=(0.20, 0.70, 0.78),
                     deep=(0.05, 0.46, 0.60), lamp=(1.0, 0.98, 0.92), sky=(0.80, 0.91, 0.97), sun=(1.0, 0.95, 0.8),
                     shear=(0.30, 0.18), fog=0.060, amb=1.0, lampk=0.97, glow=0.10, shaft=0.30, night=0.0, dim=1.0,
                     bounce=0.16, crisp=0.0, ink=(0.75, 0.04)),
    "night swim": dict(haze=(0.012, 0.035, 0.055), wall=(0.13, 0.17, 0.20), water=(0.10, 0.80, 0.92),
                       deep=(0.02, 0.30, 0.50), lamp=(0.62, 0.80, 0.95), sky=(0.10, 0.16, 0.30), sun=(0.45, 0.6, 1.0),
                       shear=(0.28, -0.2), fog=0.085, amb=1.0, lampk=0.36, glow=0.40, shaft=0.22, night=1.0, dim=0.4,
                       bounce=0.55, crisp=0.8, ink=(0.4, 0.04)),
    "vapor dusk": dict(haze=(0.86, 0.70, 0.82), wall=(0.95, 0.86, 0.92), water=(0.30, 0.76, 0.90),
                       deep=(0.20, 0.34, 0.66), lamp=(1.0, 0.85, 0.95), sky=(1.0, 0.80, 0.70), sun=(1.0, 0.62, 0.45),
                       shear=(0.75, 0.30), fog=0.068, amb=0.92, lampk=0.97, glow=0.11, shaft=0.46, night=0.0,
                       dim=1.0, bounce=0.14, crisp=0.0, ink=(0.75, 0.04)),
}
LEVEL = 1.5             # ASCII: strokes flatter than this (pixel rows per column) are written with - and _
TONE_POOL = 0.16        # ASCII: how much brighter the floor is right under a ceiling lamp
TRIMS = {
    "daylight": ((0.30, 0.62, 0.70), (0.22, 0.42, 0.74), (0.93, 0.60, 0.50), (0.44, 0.74, 0.62)),
    "night swim": ((0.06, 0.18, 0.24), (0.05, 0.10, 0.26), (0.24, 0.12, 0.12), (0.07, 0.20, 0.16)),
    "vapor dusk": ((0.55, 0.42, 0.78), (0.36, 0.40, 0.84), (0.96, 0.52, 0.60), (0.50, 0.66, 0.80)),
}


def _cov(u, f, w):
    """Box-filtered coverage of lines of half-width w centred on the integers of u, filter width f."""
    a = u - 0.5 * f + 0.5
    b = a + f
    fa = np.floor(a)
    fb = np.floor(b)
    ia = fa * (2 * w) + np.clip(a - fa - (0.5 - w), 0.0, 2 * w)
    ib = fb * (2 * w) + np.clip(b - fb - (0.5 - w), 0.0, 2 * w)
    return (ib - ia) / f


def _sat(x):
    return np.clip(x, 0.0, 1.0)


def _w(x):
    """Wrap a phase: scalars that grow with time stay small enough for float32 arithmetic."""
    return x % TAU


CAUS_N, CAUS_F, CAUS_LOOP, CAUS_PERIOD = 96, 64, 16.0, 3.0     # texels, frames, seconds, world units


class Caustics:
    """A looping stack of tileable caustic images at three sharpnesses, made frame by frame as
    they are first needed (so nothing stalls when the view opens).

    Light is refracted through a sum of ripples whose wave vectors fit the tile and whose phases
    advance by whole turns over the loop, so the web of light is seamless in space and in time:
    a fine grid of rays is displaced by the surface slope and accumulated where it lands."""

    SS, LO, HI = 3, 2.2, 6.0        # rays per texel edge; the band of ripple wave numbers

    def __init__(self):
        n = CAUS_N
        self.tex = [np.zeros((CAUS_F, n + 1, n + 1), f32) for _ in range(3)]    # sharp, blurred, soft
        self.flat = [a.reshape(-1) for a in self.tex]
        self.have = np.zeros(CAUS_F, bool)
        self.mean = 0.3
        self.waves = None

    def _setup(self):
        rng = np.random.default_rng(11)
        m = CAUS_N * self.SS
        yy, xx = (np.mgrid[0:m, 0:m] / m).astype(f32)
        self.waves = []
        while len(self.waves) < 14:
            kx, ky = (int(v) for v in rng.integers(-int(self.HI), int(self.HI) + 1, 2))
            kk = math.hypot(kx, ky)
            if self.LO <= kk <= self.HI:        # shorter ripples run faster
                spin = int(round(1 + 2 * (kk - self.LO) / (self.HI - self.LO))) * (1 if rng.random() < 0.5 else -1)
                arg = (TAU * (kx * xx + ky * yy) + rng.uniform(0, TAU)).astype(f32)
                self.waves.append((kx, ky, 1.0 / kk ** 1.3, spin, arg))
        self.by, self.bx = np.mgrid[0:m, 0:m].astype(f32) * f32(1.0 / self.SS)

    def frame(self, f):
        if self.have[f]:
            return
        if self.waves is None:
            self._setup()
        n = CAUS_N
        gx, gy = np.zeros_like(self.bx), np.zeros_like(self.bx)
        for kx, ky, a, spin, arg in self.waves:
            sn = np.sin(arg + f32(TAU * spin * f / CAUS_F)) * f32(a)
            gx -= kx * sn
            gy -= ky * sn
        X, Y = self.bx + gx * f32(0.016 * n), self.by + gy * f32(0.016 * n)
        x0, y0 = np.floor(X), np.floor(Y)
        fx, fy = X - x0, Y - y0
        x0, y0 = x0.astype(np.int64) % n, y0.astype(np.int64) % n
        x1, y1 = (x0 + 1) % n, (y0 + 1) % n
        acc = np.zeros(n * n)
        for xi, yi, w in ((x0, y0, (1 - fx) * (1 - fy)), (x1, y0, fx * (1 - fy)), (x0, y1, (1 - fx) * fy),
                          (x1, y1, fx * fy)):
            acc += np.bincount((yi * n + xi).ravel(), weights=w.ravel(), minlength=n * n)
        v = np.clip((acc.reshape(n, n) / (self.SS * self.SS) - 0.7) * 0.5, 0.0, 1.3).astype(f32)
        levels = [v]
        for steps in ((1, 1), (2, 4)):          # blurred: for surfaces seen small; soft: light thrown on walls
            for step in steps:
                for ax in (0, 1):
                    v = (np.roll(v, 2 * step, ax) + np.roll(v, -2 * step, ax)
                         + 4 * (np.roll(v, step, ax) + np.roll(v, -step, ax)) + 6 * v) / 16.0
            levels.append(v)
        for tex, v in zip(self.tex, levels):
            tex[f, :n, :n] = v
            tex[f, n, :n] = v[0]                # wrap-around margin, so no index needs clamping
            tex[f, :, n] = tex[f, :, 0]
        self.have[f] = True
        k = int(self.have.sum())
        self.mean += (float(levels[0].mean()) - self.mean) / k

    def need(self, f0):
        """The flat stacks, with frames f0 and f0 + 1 ready."""
        self.frame(f0)
        self.frame((f0 + 1) % CAUS_F)
        return self.flat

    def warm(self, count=2):
        """Make a few of the frames still missing (called once per update until all exist)."""
        if self.have.all():
            return
        for f in np.flatnonzero(~self.have)[:count]:
            self.frame(int(f))


CAUSTICS = Caustics()


class Renderer:
    def __init__(self):
        self.W = self.H = 0

    def resize(self, W, H):
        self.W, self.H = W, H
        self.motion = (0.0, 0.0, 0.0, 1.0 / 24.0)     # camera motion: forward, sideways, turn (cells, rad / s), frame s
        # one focal length for both axes (pixels are square): tan(hfov / 2) = sqrt(W / H) / 2 gives
        # about 66 degrees at 80x24 and keeps the view area constant; clamped for extreme shapes
        self.tf = min(1.557, max(0.255, 0.5 * math.sqrt(W / H)))
        self.foc = 0.5 * W / self.tf
        self.camt = ((2.0 * (np.arange(W) + 0.5) / W - 1.0) * self.tf).astype(f32)
        self.rows = (np.arange(H, dtype=f32) + 0.5)[:, None]
        self.xr = np.arange(W, dtype=np.int64)[None, :]
        self.D = np.zeros((KMAX, W), f32)
        self.CI = np.zeros((KMAX, W), np.int64)
        self.S = np.zeros((KMAX, W), bool)
        self.R = np.zeros((H, W), f32)
        self.G = np.zeros((H, W), f32)
        self.B = np.zeros((H, W), f32)
        self.Z = np.zeros((H, W), f32)
        self.cls = np.zeros((H, W), np.int64)
        self.wet = np.zeros((H, W), f32)
        self.A = np.zeros((H, W), f32)
        self.line = np.zeros((H, W), f32)       # ASCII: strength of the thin stroke through a pixel (0 = none)
        self.ldir = np.zeros((H, W), np.int8)   # ...and its glyph: 1 level, 2 rising, 3 falling, 4 upright
        self.odd = (np.arange(H) % 2 == 1)[:, None]     # pixel rows that are the lower half of a character cell
        self.obj = np.zeros((H, W), bool)       # pixels covered by a free-standing object
        self.run = np.zeros((H, W), bool)       # ...and those of them that show running water (flumes, jets)
        self.overt = np.zeros((H, W), bool)     # ...and those that stand upright on screen (columns, boxes)
        self.bub = np.zeros((H, W), f32)        # bubbles (the ride's splash-down), for the ASCII glyphs
        self.mirr = np.zeros((H, W), f32)       # how strongly open water mirrors, per pixel
        self.ripx = np.zeros((H, W), f32)
        self.ripy = np.zeros((H, W), f32)

    # ------------------------------------------------------------------ geometry
    def cast(self, win, px, py, ang, eye, hor):
        """Resolve visibility: per pixel depth, world position and material code."""
        W, H, foc = self.W, self.H, self.foc
        dx, dy = math.cos(ang), math.sin(ang)
        rdx = dx - dy * self.camt
        rdy = dy + dx * self.camt
        rdx = np.where(np.abs(rdx) < 1e-6, f32(1e-6), rdx)
        rdy = np.where(np.abs(rdy) < 1e-6, f32(1e-6), rdy)
        mx, my = int(math.floor(px)), int(math.floor(py))
        ddx, ddy = np.abs(1.0 / rdx), np.abs(1.0 / rdy)
        negx, negy = rdx < 0, rdy < 0
        sty = np.where(negy, -NW, NW)
        stq = np.where(negx, -1, 1) - sty
        sdx = np.where(negx, f32(px - mx), f32(mx + 1.0 - px)) * ddx
        sdy = np.where(negy, f32(py - my), f32(my + 1.0 - py)) * ddy
        ci0 = my * NW + mx
        ci = np.full(W, ci0, np.int64)
        opn = np.ones(W, bool)
        solid = win.solid
        D, CI, S = self.D, self.CI, self.S
        zwall = np.full(W, FAR, f32)                # depth at which each column meets a full-height wall
        n = 0
        for k in range(KMAX):
            m = sdx < sdy
            D[k] = np.minimum(sdx, sdy)
            ci = ci + (sty + stq * m) * opn          # columns that hit a solid cell stay in it
            sdx = sdx + ddx * m
            sdy = sdy + ddy * ~m
            CI[k] = ci
            S[k] = m
            n = k + 1
            shut = opn & solid[ci]
            zwall = np.where(shut, D[k], zwall)
            opn &= ~shut
            if not opn.any():
                break
        self.zwall = zwall
        D, CI, S = np.maximum(D[:n], 1e-4), CI[:n], S[:n]
        Fb, Cb = win.F[CI], win.C[CI]
        if win.has_prof:
            Fb, Cb = self._profiles(win, CI, D, px, py, rdx, rdy, Fb, Cb)
        Fa, Ca = np.empty_like(Fb), np.empty_like(Cb)
        Fa[0], Ca[0] = float(win.F[ci0]), float(win.C[ci0])
        Fa[1:], Ca[1:] = Fb[:-1], Cb[:-1]
        inv = foc / D
        hh = hor - 0.5

        def row(h):         # first pixel row whose centre lies below height h at the boundary
            return np.clip(np.ceil(hh + (eye - h) * inv), 0, H).astype(np.int64)
        yfa, yfb, yca, ycb = row(Fa), row(Fb), row(Ca), row(Cb)
        L = np.empty((2 * n, W), np.int64)
        U = np.empty((2 * n, W), np.int64)
        L[0::2] = yfa
        L[1::2] = np.minimum(yfa, yfb)
        U[0::2] = yca
        U[1::2] = np.maximum(yca, ycb)
        np.minimum.accumulate(L, axis=0, out=L)
        np.maximum.accumulate(U, axis=0, out=U)
        xr = self.xr
        size = (H + 1) * W
        jl = 2 * n - np.cumsum(np.bincount((L * W + xr).ravel(), minlength=size).reshape(H + 1, W)[:H], axis=0)
        ju = np.cumsum(np.bincount((U * W + xr).ravel(), minlength=size).reshape(H + 1, W)[:H], axis=0)
        # a pixel belongs to whichever stack claimed it first; index 2n is "nothing" (open haze)
        flat = (jl + (ju < jl) * (2 * n + 1 + ju - jl)) * W + xr
        # per-span attributes: inverse depth = a + b * (row - horizon), and a material code
        A = np.zeros((4 * n + 1, W), f32)
        Bc = np.zeros((4 * n + 1, W), f32)
        code = np.zeros((4 * n + 1, W), np.int64)
        idist = 1.0 / D
        ifoc = 1.0 / foc
        CIa = np.empty_like(CI)
        CIa[0] = ci0
        CIa[1:] = CI[:-1]
        wall = win.MW[CI] * 8 + (2 - S) + win.DEC[CI] * 512
        A[1:2 * n:2] = idist
        A[2 * n] = 1.0 / 1000.0
        A[2 * n + 2::2] = idist
        Bc[0:2 * n:2] = ifoc / np.maximum(eye - Fa, 1e-3)
        Bc[2 * n + 1::2] = -ifoc / np.maximum(Ca - eye, 1e-3)
        code[0:2 * n:2] = win.MF[CIa] * 8
        code[1:2 * n:2] = wall
        code[2 * n] = 4
        code[2 * n + 1::2] = win.MC[CIa] * 8 + 3
        code[2 * n + 2::2] = wall
        yrel = self.rows - hor
        invd = np.take(A, flat) + np.take(Bc, flat) * yrel
        dist = 1.0 / np.maximum(invd, 1e-3)
        self.code = np.take(code, flat)
        self.dist = dist
        self.fx = px + dist * rdx
        self.fy = py + dist * rdy
        self.hz = eye - yrel * dist * ifoc
        self.yrel, self.rdx, self.rdy = yrel, rdx, rdy
        self.cam = (px, py, ang, eye, hor)

    def _profiles(self, win, CI, D, px, py, rdx, rdy, Fb, Cb):
        """Cells whose opening depends on where the ray enters them: arches and round windows."""
        pk = win.PROF[CI]
        if not pk.any():
            return Fb, Cb
        hx = px + D * rdx
        hy = py + D * rdy
        Fb, Cb = Fb.copy(), Cb.copy()
        for pid, along in ((1, hx), (2, hy)):                   # segmental arch over a 3-cell doorway
            m = pk == pid
            if m.any():
                s = ((along - 1.0) % 12.0 - 6.5) / 1.5
                arch = 0.56 + 0.40 * np.sqrt(np.clip(1.0 - s * s, 0.0, 1.0))
                Cb = np.where(m, np.minimum(Cb, arch), Cb)
        for pid, along in ((3, hx), (4, hy)):                   # round window through a wall cell
            m = pk == pid
            if m.any():
                su = along - np.floor(along) - 0.5
                hgt = np.sqrt(np.clip(0.105 - su * su, 0.0, 1.0))
                inside = np.abs(su) < 0.32
                Fb = np.where(m, np.where(inside, 0.56 - hgt, BIG), Fb)
                Cb = np.where(m, np.where(inside, 0.56 + hgt, -BIG), Cb)
        return Fb, Cb

    # ------------------------------------------------------------------ shading
    def shade(self, win, look_name, t, phase, ascii_=False):
        """Colour every pixel.  `phase(k)` gives the world-anchored phase offsets (x, y) of a
        spatial frequency k, so animated patterns do not jump when the window is re-centred.
        With ascii_ it also fills self.A, the "ink" of the ASCII rendition (what is to be written
        in glyphs on top of the tone), and the strokes (see _strokes)."""
        look = LOOKS[look_name]
        foc = self.foc
        ifoc = 1.0 / foc
        px, py, ang, eye, hor = self.cam
        code, dist, fx, fy, hz, yrel = self.code, self.dist, self.fx, self.fy, self.hz, self.yrel
        rdx, rdy = self.rdx, self.rdy
        night = look["night"]
        wallc = look["wall"]
        waterc = look["water"]
        cls = code & 7
        mat = (code >> 3) & 63
        m1 = (cls == 1).astype(f32)             # wall whose plane is x = const
        m2 = (cls == 2).astype(f32)
        mw = m1 + m2
        mfl = (cls == 0).astype(f32)
        mce = (cls == 3).astype(f32)
        # ---- water: everything below the water level is seen through it
        uw = (hz < WL - 1e-3).astype(f32)
        ypos = np.maximum(yrel, 0.5)
        dw = (eye - WL) * foc / ypos            # distance to the water surface along each row
        rl = np.sqrt(rdx * rdx + rdy * rdy)
        sx = px + dw * rdx                      # where the view ray meets the surface
        sy = py + dw * rdy
        (p1x, p1y), (p2x, p2y) = phase(2.3), phase(3.7)
        calm = 1.0 - (0.8 * mfl) * (mat == F_STILL)
        rip_x = (np.sin(sx * 2.3 + sy * 1.1 + _w(p1x + 0.48 * p1y + t * 0.9))
                 + 0.6 * np.sin(sy * 3.7 - sx * 0.9 + _w(p2y - 0.24 * p2x - t * 1.25)))
        rip_y = (np.cos(sy * 2.3 - sx * 1.3 + _w(p1y - 0.56 * p1x + t * 0.8))
                 + 0.6 * np.cos(sx * 3.7 + sy * 1.2 + _w(p2x + 0.32 * p2y + t * 1.1)))
        foam = self._foam(win, sx, sy, dw, t) if uw.any() else None
        self.ripx[:] = rip_x * calm              # for the mirror images of objects (poolrooms_prims)
        self.ripy[:] = rip_y * calm
        dep = np.maximum(WL - hz, 0.0)
        wob = uw * np.minimum(dep, 0.6) * 0.07 * calm
        fxr = fx + rip_x * wob                  # refraction wobble of what lies under water
        fyr = fy + rip_y * wob
        # ---- texture coordinates and pixel footprints on the surface
        s = fxr + (fyr - fxr) * m1
        tt = fyr + (hz - fyr) * mw
        npitch = 3.0 + 3.0 * mw
        fp = dist * ifoc
        avx, avy = np.abs(rdx) / rl, np.abs(rdy) / rl
        erow = foc / np.maximum(np.abs(yrel), 0.5)
        hsx = avy + avx * erow                  # footprint growth along world x / y on level surfaces
        hsy = avx + avy * erow
        ws = 1.0 / np.maximum(avy, 0.05) + (1.0 / np.maximum(avx, 0.05) - 1.0 / np.maximum(avy, 0.05)) * m1
        fs = fp * (hsx + (ws - hsx) * mw)
        ft = fp * (hsy + (1.0 - hsy) * mw)
        if not ascii_:          # (the ASCII rendition draws the joints as strokes instead, see _strokes)
            gu = _cov(s * npitch, np.maximum(fs * npitch, 1e-3), 0.035)
            gv = _cov(tt * npitch, np.maximum(ft * npitch, 1e-3), 0.035)
            grout = np.maximum(gu, gv)
        # ---- light maps (bilinear): ambient occlusion at 4 texels per cell, water glow per cell
        lx = fx - np.sign(rdx) * (0.16 * m1)    # walls sample just in front of themselves
        ly = fy - np.sign(rdy) * (0.16 * m2)
        ai, aw = self._bilin_setup(lx * LM - 0.5, ly * LM - 0.5, NW * LM)
        ao = self._bilin_take(win.ao, ai, aw, NW * LM)
        gi, gw = self._bilin_setup(lx - 0.5, ly - 0.5, NW)
        glow = self._bilin_take(win.glow, gi, gw, NW)
        lampl = self._bilin_take(win.lamp, gi, gw, NW)
        lite = self._bilin_take(win.lite, gi, gw, NW)
        # ---- base colour per surface (r, g, b tables indexed by class and material)
        pr, pg, pb, pgr = self._palette(look_name)
        tix = code & 511
        cr, cg, cb = np.take(pr, tix), np.take(pg, tix), np.take(pb, tix)
        grs = np.take(pgr, tix)
        # walls: trim bands at fixed heights, a dark waterline course inside basins
        trim = self._trim(look_name)
        ifp = 1.0 / fp
        band = (_sat((hz - 0.84) * ifp + 0.5) * _sat((1.0 - hz) * ifp + 0.5)
                + _sat((hz - 0.30) * ifp + 0.5) * _sat((0.345 - hz) * ifp + 0.5)) * mw * (mat < 4)
        tr_, tg_, tb_ = (np.take(c, np.minimum(mat, 3)) for c in trim)
        # the bands are mosaic: small tiles in two tones of the trim colour, while they can be told apart
        par = (np.floor(s * 12.0) + np.floor(hz * 12.0)) * 0.5
        par = (par - np.floor(par)) * 2.0                        # 0 or 1, in a checkerboard
        mos = band * (1.0 - (0.09 * _sat(1.5 - fs * 14.0)) * par)
        cr += (tr_ - cr) * band
        cg += (tg_ - cg) * band
        cb += (tb_ - cb) * band
        cr -= cr * (band - mos)
        cg -= cg * (band - mos)
        cb -= cb * (band - mos)
        below = (hz < 0.0) * mw
        wline = _sat((hz + 0.125) * ifp + 0.5) * below
        poolr, poolg, poolb = self._pool
        cr += (poolr - cr) * below
        cg += (poolg - cg) * below
        cb += (poolb - cb) * below
        cr += (trim[0][1] - cr) * wline * 0.85
        cg += (trim[1][1] - cg) * wline * 0.85
        cb += (trim[2][1] - cb) * wline * 0.85
        # lane lines on the bottom of lap pools
        lane = ((mat == F_LANEX) | (mat == F_LANEY)) * mfl
        if lane.any():
            lc = fyr + (fxr - fyr) * (mat == F_LANEY)
            lf = fp * (hsy + (hsx - hsy) * (mat == F_LANEY))
            ln = _cov(lc - 0.5, np.maximum(lf, 1e-3), 0.085) * lane
            cr += (0.05 - cr) * ln
            cg += (0.16 - cg) * ln
            cb += (0.40 - cb) * ln
        # coping: a trim-coloured course along the water's edge
        cop = self._box((mat == F_COPING) & (cls == 0))
        if cop is not None:
            fx_, fy_, fpc = fx[cop], fy[cop], fp[cop]
            nb = np.take(win.NBR, self._cell(fx_, fy_))
            gx, gy = fx_ - np.floor(fx_), fy_ - np.floor(fy_)
            wx_, wy_ = fpc * hsx[cop], fpc * hsy[cop]            # pixel footprint along x and y
            ex, ey = 1.0 / wx_, 1.0 / wy_
            # the course is an overflow grating: slots across it, seen while they can be told apart
            slx = 1.0 - 0.5 * _cov(fx_ * 10.0, wx_ * 10.0, 0.22) * _sat(1.6 - wx_ * 18.0)
            sly = 1.0 - 0.5 * _cov(fy_ * 10.0, wy_ * 10.0, 0.22) * _sat(1.6 - wy_ * 18.0)
            e = np.maximum(np.maximum(((nb & 1) > 0) * _sat((0.17 - gy) * ey + 0.5),
                                      ((nb & 4) > 0) * _sat((gy - 0.83) * ey + 0.5)) * slx,
                           np.maximum(((nb & 2) > 0) * _sat((gx - 0.83) * ex + 0.5),
                                      ((nb & 8) > 0) * _sat((0.17 - gx) * ex + 0.5)) * sly)
            e *= (mat[cop] == F_COPING) * mfl[cop] * 0.85
            cr[cop] += (trim[0][0] - cr[cop]) * e
            cg[cop] += (trim[1][0] - cg[cop]) * e
            cb[cop] += (trim[2][0] - cb[cop]) * e
        gk = 1.0 - grs * grout if not ascii_ else 1.0
        # ---- light
        amb = look["amb"]
        ws_ = np.where(rdx < 0, f32(1.0), f32(0.93))            # the four wall orientations differ a little
        wy_ = np.where(rdy < 0, f32(0.86), f32(0.80))
        orient = 0.97 * mfl + 0.90 * mce + ws_ * m1 + wy_ * m2
        hup = np.maximum(hz, 0.0)
        # walls: darker toward the floor (contact) and a little brighter toward the lights
        contact = 1.0 - mw * (0.24 * np.exp(hup * -8.0) + 0.07 * np.exp(hup * -1.6) - 0.03)
        occ = 1.0 - 0.5 * _sat(ao * (1.0 + 0.9 * mfl) - 0.40 * mw) * (1.0 - mce)
        lit = gk * orient * contact * occ * (amb * (1.0 - look["dim"]) + (amb * look["dim"]) * lite)
        gl = glow * look["glow"] * (1.0 + 0.6 * mw + 0.4 * mce)
        lw = lampl * (0.05 + 0.5 * night) * (1.0 - mce)
        lr, lg_, lb = WARM
        R = cr * (lit + lw * lr) + waterc[0] * gl
        G = cg * (lit + lw * lg_) + waterc[1] * gl
        Bl = cb * (lit + lw * lb) + waterc[2] * gl
        # ---- caustics: one web of light for pool bottoms and for the walls and ceilings it dances on
        fpos = (t * (CAUS_F / CAUS_LOOP)) % CAUS_F
        f0 = int(fpos) % CAUS_F
        tex0, tex1, tex2 = CAUSTICS.need(f0)
        stride = (CAUS_N + 1) * (CAUS_N + 1)
        su = s * (1.0 / CAUS_PERIOD) + (0.004 * t) % 1.0
        sv = tt * (1.0 / CAUS_PERIOD) + (0.003 * t) % 1.0
        ci = (((sv - np.floor(sv)) * CAUS_N).astype(np.int64) * (CAUS_N + 1)
              + ((su - np.floor(su)) * CAUS_N).astype(np.int64))
        i0, i1 = ci + f0 * stride, ci + ((f0 + 1) % CAUS_F) * stride
        wfr = fpos - int(fpos)
        sharp = np.take(tex0, i0)
        sharp += (np.take(tex0, i1) - sharp) * wfr
        blur = np.take(tex1, i0)
        blur += (np.take(tex1, i1) - blur) * wfr
        ftex = np.maximum(fs, ft) * (CAUS_N / CAUS_PERIOD)       # texels under one pixel
        caus = sharp + (blur - sharp) * _sat((ftex - 0.6) * 0.7)
        caus += (CAUSTICS.mean - caus) * _sat((ftex - 2.5) * 0.2)
        # on pool bottoms the web is sharp; thrown back up onto walls and ceilings it is soft and
        # broad by day (the room is full of light) and crisper in the dark
        crisp = look["crisp"]
        thrown = caus
        if crisp < 1.0:
            soft = np.take(tex2, i0)
            soft += (np.take(tex2, i1) - soft) * wfr
            thrown = soft * (1.6 * (1.0 - crisp)) + caus * crisp
        ck = (uw * (0.42 + 0.5 * night) * caus
              + (look["bounce"] * _sat(glow * 2.4 - 0.15)) * (mw * (hz > WL) + 0.8 * mce) * thrown)
        R += ck * (0.55 + 0.3 * waterc[0])
        G += ck * (0.65 + 0.3 * waterc[1])
        Bl += ck * (0.60 + 0.3 * waterc[2])
        # ---- special walls and decals
        xink = np.zeros_like(R) if ascii_ else None
        R, G, Bl = self._walls(win, look, t, R, G, Bl, mat, mw, m1, m2, s, hz, fp, fs, phase, xink)
        # ---- ceiling lights, seen directly and mirrored in wet floors and water
        hs = hz + (WL - hz) * uw                 # height of the mirroring surface
        ds = dist + (dw - dist) * uw
        gloss_ok = (mfl + uw) > 0
        eh = np.maximum(eye - hs, 0.05)          # only level surfaces below the eye mirror anything
        k0 = np.minimum(ds * (1.0 + np.abs(1.0 - hs) / eh), 2000.0)
        cq = np.take(win.C, self._cell(px + rdx * k0, py + rdy * k0))
        cq = np.where(cq < 0.5, f32(1.0), cq)
        dq = np.where(cls == 3, dist, np.minimum(ds * (1.0 + np.abs(cq - hs) / eh), 2000.0))
        rsc = uw * (cq - WL) * 0.07 * calm       # ripples shake the mirror image
        qx = px + rdx * dq + rip_x * rsc
        qy = py + rdy * dq + rip_y * rsc
        soft = 0.05 * uw * calm                  # ...and smear it a little
        emis, sky = self._ceiling(win, qx, qy, dq * ifoc * hsx + soft, dq * ifoc * hsy + soft,
                                  np.where(cls == 3, mat, np.take(win.MC, self._cell(qx, qy))))
        seen = (cls == 3) | (dq < self.zwall)    # (a mirror shows no lamp that hangs beyond a wall)
        emis, sky = emis * seen, sky * seen
        lk = look["lampk"]
        er, eg, eb = (lk * c for c in look["lamp"])
        skr, skg, skb = look["sky"]
        R += (er * emis + skr * sky - R) * (emis + sky) * mce
        G += (eg * emis + skg * sky - G) * (emis + sky) * mce
        Bl += (eb * emis + skb * sky - Bl) * (emis + sky) * mce
        self.emis = (emis + sky) * mce
        # ---- under water: absorption along the path, then the mirror on top
        cosv = np.maximum(yrel, 0.0) * ifoc / np.sqrt(rl * rl + (yrel * ifoc) ** 2)
        if uw.any():
            path = (dist - dw) * (rl / np.maximum(1.0 - cosv * cosv, 0.05) ** 0.5) * uw
            tr = np.exp(path * -(0.5 if night else 0.62))
            deep = look["deep"]
            wr, wg, wb = waterc
            mixk = 0.30 + 0.25 * night                           # the water's own colour, even when shallow
            t3 = tr * tr * tr
            st = np.sqrt(tr)
            ur = (R * (1 - mixk) + wr * mixk * (1.0 + night)) * t3 + deep[0] * (1.0 - t3)
            ug = (G * (1 - mixk) + wg * mixk * (1.0 + night)) * tr + deep[1] * (1.0 - tr)
            ub = (Bl * (1 - mixk) + wb * mixk * (1.0 + night)) * st + deep[2] * (1.0 - st)
            if night:
                # lit from below: the water glows, more where it is deep
                gn = 0.5 + 0.5 * tr
                ur, ug, ub = ur * 1.25 + 0.01 * gn, ug * 1.25 + 0.10 * gn, ub * 1.25 + 0.12 * gn
            R += (ur - R) * uw
            G += (ug - G) * uw
            Bl += (ub - Bl) * uw
        # mirror: Fresnel on water, a faint wet gloss on the deck
        om = 1.0 - cosv
        fres = om * om * om
        fres = fres * fres
        refk = (uw * (0.04 + 0.6 * fres) + (1.0 - uw) * mfl * (0.05 + 0.34 * fres)
                * np.take(self._gloss, np.minimum(mat, 15))) * gloss_ok
        fogq = np.exp(-dq * look["fog"])
        hr, hg, hb = look["haze"]
        cealb = 0.9 * (1 - sky)
        tint = 0.25 * uw                                         # water keeps some of its own colour
        rr = ((wallc[0] * cealb + er * emis * 1.25 + skr * sky * 1.1) * fogq + hr * (1 - fogq))
        rg = ((wallc[1] * cealb + eg * emis * 1.25 + skg * sky * 1.1) * fogq + hg * (1 - fogq))
        rb = ((wallc[2] * cealb + eb * emis * 1.25 + skb * sky * 1.1) * fogq + hb * (1 - fogq))
        R += (rr + (waterc[0] - rr) * tint - R) * refk
        G += (rg + (waterc[1] - rg) * tint - G) * refk
        Bl += (rb + (waterc[2] - rb) * tint - Bl) * refk
        if foam is not None:
            fk = foam * uw * (0.85 * amb)
            w0 = 0.93 if not night else 0.42
            R += (w0 - R) * fk
            G += (w0 * 1.04 - G) * fk
            Bl += (w0 * 1.06 - Bl) * fk
        self.wet[:] = uw
        # how strongly each pixel mirrors free-standing things (poolrooms_prims): open water, and
        # faintly the wet deck (not in the ASCII rendition, where it would not show)
        self.mirr[:] = np.minimum(refk * 1.8 + 0.07, 0.9) * uw
        if not ascii_:
            self.mirr += refk * 1.5 * (np.abs(hz) < 0.02) * mfl
        self.obj[:] = False
        self.run[:] = False
        self.overt[:] = False
        self.bub[:] = 0.0
        # ---- fog
        fog = 1.0 - np.exp(-dist * look["fog"]) * _sat((FAR - dist) * 0.25)
        if ascii_:
            jn, hz_ink = look["ink"]
            # The scene gives every character cell the tone of the true picture as its background, so
            # plain, evenly lit tile needs no glyph at all (its ink stays below the first step of the
            # ramp).  The ink is what joints, light, water and fittings add on top of that tone, kept
            # level along each feature so that a line is written in one glyph and not in a mixture.
            # The pools of light under the ceiling fittings go into the tone itself.
            pool = self._bilin_take(win.pool, ai, aw, NW * LM) * (mfl * (1.0 - uw))
            pk = 1.0 + TONE_POOL * pool
            R *= pk
            G *= pk
            Bl *= pk
            a = 0.045 * (occ * contact) + (band + wline) * (0.3 * _sat(2.0 - 5.0 * fog))
            if lane.any():
                a += ln * 0.4
            if cop is not None:
                a[cop] += e * 0.4
            # (a faint mirror image of a lamp is left to the tone: only real glints are written)
            a += (emis + 0.45 * sky) * (mce * 0.95 + refk * _sat(refk * 5.0 - 0.3) * 1.05) + lw * 0.5 + xink
            # open water in waves: calm swell to the crests of the caustics, never beyond the wave glyph
            # (only foam and real glints go higher); the light the pools throw on walls and ceilings
            # stays in the tone, and only its brightest threads are written, by night
            a += uw * np.minimum(0.18 + ck * 0.9, 0.62)
            if night:
                a += (1.0 - uw) * _sat(ck - 0.16) * 1.1
            if foam is not None:
                a += foam * uw * 0.6
            self.A[:] = a + (hz_ink - a) * fog
            self._strokes(cls, dist, hz, s, tt, npitch, fp, ws, erow, m1, mfl + mce,
                          jn * (1.0 - 0.45 * uw) * (1.0 - _sat(self.emis * 4.0)), _sat(1.6 - 2.6 * fog))
        self.R[:] = R + (hr - R) * fog
        self.G[:] = G + (hg - G) * fog
        self.B[:] = Bl + (hb - Bl) * fog
        self.Z[:] = dist
        self.cls[:] = cls

    def _strokes(self, cls, dist, hz, s, tt, npitch, fp, ws, erow, m1, level, jk, fade):
        """ASCII line work: fills self.line with the strength of the thin stroke through each pixel
        (0 = none) and self.ldir with the glyph it is to be written in (1 level, 2 rising, 3 falling,
        4 upright).  The scene draws them in a darker (by night: lighter) shade of the tone they
        cross.  Strokes are the tile joints - one line each while the tiles are large on screen,
        fading out with distance - and the creases and silhouettes of the architecture.  Every one
        of them runs along world x, world y or the vertical, so its direction on screen follows
        from the vanishing point of that axis, and each is rasterised one pixel thick along the
        screen axis it crosses faster: that lets a row of glyphs follow it without breaks or
        doubled cells.  `level` marks floors and ceilings, `ws` is the reach of a pixel along a
        wall, `jk` the strength of a joint."""
        W = self.W
        ang = self.cam[2]
        dx, dy = math.cos(ang), math.sin(ang)
        rdx, rdy = self.rdx, self.rdy
        iy = self.yrel * f32(1.0 / self.foc)
        sx = (dx * iy) / rdy                    # screen slope (rows per column) of a line along world x
        sy = (-dy * iy) / rdx                   # ...and of one along world y
        flat = level > 0
        # ---- joints: su, sv are the slopes of the two families (on walls the first is upright, the
        # second runs along the wall), fu, fv how far one pixel reaches across them, in tiles (the
        # larger of its reach along a row and along a column)
        nf = npitch * fp
        su = np.where(flat, sy, f32(1e6))
        sv = np.where(flat, sx, np.where(m1 > 0, sy, sx))
        au, av = np.abs(su), np.abs(sv)
        fu = nf * np.where(flat, np.maximum(np.abs(rdx) * erow, f32(abs(dy))), ws)
        fv = nf * np.where(flat, np.maximum(np.abs(rdy) * erow, f32(abs(dx))), np.maximum(av, f32(1.0)))
        best = None
        for u, f, sl, asl in ((s * npitch, fu, su, au), (tt * npitch, fv, sv, av)):
            d = np.abs(u - np.floor(u + f32(0.5)))              # distance to the nearest joint
            # lines closer together than three character cells are not drawn (a cell is two pixels
            # high, which counts double for strokes that lie flat)
            wgt = (d < f * f32(0.5)) * _sat(f32(1.0 / 3.0) / (f + f * (asl < LEVEL)) - f32(1.0))
            if best is None:
                best, slope = wgt, sl
            else:
                slope = np.where(wgt > best, sl, slope)
                best = np.maximum(best, wgt)
        strength = best * jk
        # ---- edges: where the surface class changes, where a wall stands before a farther one,
        # where a level surface ends above or below the next.  Candidates are found on the whole
        # picture (between rows, between columns); their directions only for the few that are.
        zi = 1.0 / dist
        wall = (cls == 1) | (cls == 2)
        lev = ~wall & (cls != 4)
        cf, zf, wf, sf, mf = cls.reshape(-1), zi.reshape(-1), wall.reshape(-1), strength.reshape(-1), slope.reshape(-1)
        fxf, fyf, sxf, syf = self.fx.reshape(-1), self.fy.reshape(-1), sx.reshape(-1), sy.reshape(-1)
        for ax_ in (0, 1):
            a_, b_ = (slice(None, -1), slice(1, None)) if ax_ == 0 else \
                ((slice(None), slice(None, -1)), (slice(None), slice(1, None)))
            z0, z1 = zi[a_], zi[b_]
            dz = np.abs(z1 - z0) > f32(0.07) * np.maximum(z0, z1)
            k = np.flatnonzero((cls[a_] != cls[b_]) | (dz & wall[b_]) | ((np.abs(hz[b_] - hz[a_]) > 0.03) & lev[b_]))
            if not len(k):
                continue
            i0 = k if ax_ == 0 else k + k // (W - 1)            # the upper / left pixel of each pair
            i1 = i0 + (W if ax_ == 0 else 1)                    # the lower / right one, where the stroke goes
            c0, c1, w0, w1 = cf[i0], cf[i1], wf[i0], wf[i1]
            ok = (c0 != 4) & (c1 != 4)
            near1 = zf[i1] >= zf[i0]
            # the direction of the edge: that of the wall in the pair (the nearer one, if both are
            # walls), or of the cell boundary where the nearer of two level surfaces ends
            wc = np.where(w1 & (~w0 | near1), c1, c0)
            pn = np.where(near1, i1, i0)
            gx, gy = fxf[pn], fyf[pn]
            on_x = np.abs(gx - np.floor(gx + 0.5)) < np.abs(gy - np.floor(gy + 0.5))
            m = np.where(np.where(w0 | w1, wc == 1, on_x), syf[i1], sxf[i1])
            if ax_ == 0:
                ok &= np.abs(m) < 1.0                           # between rows: the flatter edges
            else:
                # beside a wall that stands in front of something farther: its upright edge
                m = np.where((w0 & w1) | ((w0 | w1) & dz.reshape(-1)[k]), f32(1e6), m)
                ok &= np.abs(m) >= 1.0                          # between columns: the steeper ones
            i1 = i1[ok]
            sf[i1] = 1.0
            mf[i1] = m[ok]
        vz, vx, om, fdt = self.motion
        if vz or vx or om:
            # A stroke that sweeps across itself faster than about a cell per frame would only hop
            # from cell to cell: it gives way to the tone while the view moves fast (a turn, a door
            # frame going by, the floor under the eye) and comes back as the view settles - motion
            # blur, as far as glyphs allow.  Optical flow of the static picture, in cells per frame,
            # worked out only where there is a stroke:
            k = np.flatnonzero(strength)
            col = (k % W).astype(f32) + f32(0.5 - W * 0.5)
            iz = 1.0 / dist.reshape(-1)[k]
            foc = self.foc
            spin = f32(foc * om * fdt) * (1.0 + (col * f32(1.0 / foc)) ** 2)
            u = (col * f32(vz * fdt) - f32(foc * vx * fdt)) * iz - spin
            v = self.yrel.reshape(-1)[k // W] * iz * f32(vz * fdt * 0.5)
            sl = slope.reshape(-1)[k] * f32(0.5)    # (rows per column, in cells)
            strength.reshape(-1)[k] *= _sat((1.7 - np.abs(u * sl - v) / np.sqrt(1.0 + sl * sl)) * 1.25)
        am = np.abs(slope)
        # steep strokes are written once per character row (from its upper pixel row)
        self.line[:] = strength * fade * ~((am >= 2.0) & self.odd)
        i8 = np.int8
        self.ldir[:] = np.where(am < LEVEL, i8(1), np.where(am >= 4.0, i8(4), np.where(slope > 0, i8(3), i8(2))))

    def _span(self, pts, reach):
        """Screen rectangle (row slice, column slice) that can show water within `reach` of the
        given points (window x, y), or None when all of it is off screen."""
        px, py, ang, eye, hor = self.cam
        dx, dy = math.cos(ang), math.sin(ang)
        zs = [(x - px) * dx + (y - py) * dy for x, y in pts]
        xs = [(y - py) * dx - (x - px) * dy for x, y in pts]
        z0, z1 = min(zs) - reach, max(zs) + reach
        if z1 < 0.3:
            return None
        k = (eye - WL) * self.foc
        r0 = int(min(max(hor + k / z1 - 1, 0), self.H))
        if z0 < 0.4:                    # reaches under the camera: all of the lower screen
            return slice(r0, self.H), slice(0, self.W)
        r1 = int(min(max(hor + k / z0 + 2, 0), self.H))
        x0, x1 = min(xs) - reach, max(xs) + reach
        c0 = int(min(max(self.W / 2 + self.foc * min(x0 / z0, x0 / z1) - 1, 0), self.W))
        c1 = int(min(max(self.W / 2 + self.foc * max(x1 / z0, x1 / z1) + 2, 0), self.W))
        return (slice(r0, r1), slice(c0, c1)) if r1 > r0 and c1 > c0 else None

    def _foam(self, win, sx, sy, dw, t):
        """White water where slides and water curtains land, at surface point (sx, sy).  Each
        patch is worked out only on the screen rectangle it can reach."""
        px, py = self.cam[0], self.cam[1]
        out = None
        sp = win.splash
        if len(sp):
            d = np.hypot(sp[:, 0] - px, sp[:, 1] - py)
            for i in np.argsort(d)[:7]:
                if d[i] > 22.0:
                    break
                cx, cy, rad, k = (float(v) for v in sp[i])
                b = self._span(((cx, cy),), rad * 2.4)
                if b is None:
                    continue
                dx_, dy_ = sx[b] - cx, sy[b] - cy
                r2 = (dx_ * dx_ + dy_ * dy_) * (1.0 / (rad * rad))
                rr = np.sqrt(r2)
                f = np.exp(r2 * -2.2) * (0.62 + 0.38 * np.sin(rr * 9.0 - _w(t * 2.6) + np.sin(dx_ * 3.1 + _w(t)) * 1.5))
                f += 0.24 * np.exp(r2 * -0.5) * np.sin(rr * 14.0 - _w(t * 3.4)) ** 2      # rings running outward
                if out is None:
                    out = np.zeros(sx.shape, f32)
                out[b] += f * (np.exp(dw[b[0]] * -0.12) * k)
        fl = win.falls
        if len(fl):
            mx_, my_ = (fl[:, 0] + fl[:, 2]) * 0.5, (fl[:, 1] + fl[:, 3]) * 0.5
            d = np.hypot(mx_ - px, my_ - py)
            for i in np.argsort(d)[:2]:
                if d[i] > 24.0:
                    break
                x0, y0, x1, y1 = (float(v) for v in fl[i])
                b = self._span(((x0, y0), (x1, y1)), 2.6)
                if b is None:
                    continue
                if abs(x1 - x0) > abs(y1 - y0):
                    dn, al = np.abs(sy[b] - y0), sx[b]
                    inside = _sat((al - x0) * 2.0 + 0.5) * _sat((x1 - al) * 2.0 + 0.5)
                else:
                    dn, al = np.abs(sx[b] - x0), sy[b]
                    inside = _sat((al - y0) * 2.0 + 0.5) * _sat((y1 - al) * 2.0 + 0.5)
                churn = np.sin(al * 5.0 + dn * 7.0 - _w(t * 3.0) + np.sin(al * 1.7 - _w(t)) * 2.0)
                f = np.exp(dn * -2.6) * (0.7 + 0.3 * churn)
                f += 0.14 * np.exp(dn * -0.7) * np.sin(dn * 9.0 - _w(t * 3.0)) ** 2
                if out is None:
                    out = np.zeros(sx.shape, f32)
                out[b] += f * inside * np.exp(dw[b[0]] * -0.12)
        return None if out is None else _sat(out)

    @staticmethod
    def _box(m):
        """Row and column slices bounding the True part of a mask, or None if there is none."""
        rows = np.flatnonzero(m.any(axis=1))
        if not len(rows):
            return None
        cols = np.flatnonzero(m.any(axis=0))
        return slice(int(rows[0]), int(rows[-1]) + 1), slice(int(cols[0]), int(cols[-1]) + 1)

    # ---- helpers
    @staticmethod
    def _cell(x, y):
        """Flat window cell index of a position (clamped to the window)."""
        return (np.clip(y, 0.0, NW - 1.0).astype(np.int64) * NW + np.clip(x, 0.0, NW - 1.0).astype(np.int64))

    @staticmethod
    def _bilin_setup(u, v, n):
        u = np.clip(u, 0.0, n - 1.001)
        v = np.clip(v, 0.0, n - 1.001)
        fu, fv = np.floor(u), np.floor(v)
        return fv.astype(np.int64) * n + fu.astype(np.int64), (u - fu, v - fv)

    @staticmethod
    def _bilin_take(tex, idx, wgt, n):
        fu, fv = wgt
        a = np.take(tex, idx)
        b = np.take(tex, idx + 1)
        c = np.take(tex, idx + n)
        d = np.take(tex, idx + n + 1)
        a += (b - a) * fu
        c += (d - c) * fu
        return a + (c - a) * fv

    def _bilin(self, tex, u, v, n):
        idx, wgt = self._bilin_setup(u, v, n)
        return self._bilin_take(tex, idx, wgt, n)

    _pal_cache = {}

    def _palette(self, look_name):
        """Colour tables indexed by (class + 8 * material): r, g, b and grout strength."""
        pal = self._pal_cache.get(look_name)
        if pal is not None:
            self._pool, self._gloss = pal[4], pal[5]
            return pal[:4]
        look = LOOKS[look_name]
        wall = np.array(look["wall"])
        night = look["night"]
        k = 0.3 if night else 1.0
        tab = np.zeros((512, 4))
        tab[:, :3] = wall
        tab[:, 3] = 0.16
        pool = wall * np.array([0.86, 0.99, 1.0]) if not night else wall * np.array([0.8, 1.2, 1.3])
        accent = np.array([0.99, 0.80, 0.72]) * k
        floors = {F_TILE: (wall * 0.985, 0.15), F_COPING: (np.minimum(wall * 1.03 + 0.01, 1.0), 0.12),
                  F_BASIN: (pool, 0.2), F_LANEX: (pool, 0.2), F_LANEY: (pool, 0.2), F_STILL: (pool * 0.97, 0.2),
                  F_DEEP: (pool * np.array([0.8, 0.9, 1.0]), 0.2), F_RIVER: (pool, 0.2),
                  F_KIDS: (wall * np.array([1.0, 0.98, 0.84]), 0.2), F_ACCENT: (accent, 0.1),
                  F_SOIL: (np.array([0.30, 0.22, 0.15]) * k, 0.0)}
        for m, (c, g) in floors.items():
            tab[m * 8, :3], tab[m * 8, 3] = c, g
        walls = {W_GLASS: (np.array([0.72, 0.93, 0.95]) * (0.55 if night else 1.0), 0.0), W_ACCENT: (accent, 0.1),
                 W_FALL: (wall * np.array([0.80, 0.93, 0.97]), 0.05),
                 W_PLANTER: (np.array([0.82, 0.55, 0.42]) * k, 0.0)}
        for m in range(8):
            c, g = walls.get(m, (wall, 0.2))
            tab[m * 8 + 1, :3], tab[m * 8 + 1, 3] = c, g
            tab[m * 8 + 2, :3], tab[m * 8 + 2, 3] = c, g
        for m in range(8):
            tab[m * 8 + 3, :3], tab[m * 8 + 3, 3] = wall * (0.92 * (0.75 + 0.25 * look["amb"])) / 0.97, 0.13
        tab[4::8, :3] = look["haze"]
        gloss = np.ones(16, f32)
        gloss[F_SOIL] = 0.0
        gloss[F_ACCENT] = 0.5
        pal = tuple(tab[:, i].astype(f32) for i in range(4)) + (tuple(float(v) for v in pool), gloss)
        self._pal_cache[look_name] = pal
        self._pool, self._gloss = pal[4], pal[5]
        return pal[:4]

    _trim_cache = {}

    def _trim(self, look_name):
        tr = self._trim_cache.get(look_name)
        if tr is None:
            a = np.array(TRIMS[look_name], f32)
            tr = self._trim_cache[look_name] = (a[:, 0].copy(), a[:, 1].copy(), a[:, 2].copy())
        return tr

    def _ceiling(self, win, qx, qy, fqx, fqy, mc):
        """Light fittings of the ceiling at (qx, qy): coverage of lamps and of skylight glass."""
        ix = 1.0 / np.maximum(fqx, 1e-3)
        iy = 1.0 / np.maximum(fqy, 1e-3)
        has = win.ceilings
        emis = sky = 0.0
        if has & {C_PANEL, C_STRIPX, C_STRIPY}:
            p3x = (qx - 1.0) * (1.0 / 3.0)          # fittings repeat every third cell
            p3y = (qy - 1.0) * (1.0 / 3.0)
            ax = np.abs((p3x - np.floor(p3x)) * 3.0 - 1.5)
            ay = np.abs((p3y - np.floor(p3y)) * 3.0 - 1.5)
            if C_PANEL in has:
                emis = _sat((0.32 - ax) * ix + 0.5) * _sat((0.32 - ay) * iy + 0.5) * (mc == C_PANEL)
            if C_STRIPX in has:
                emis = emis + _sat((0.11 - ay) * iy + 0.5) * (mc == C_STRIPX)
            if C_STRIPY in has:
                emis = emis + _sat((0.11 - ax) * ix + 0.5) * (mc == C_STRIPY)
        if has & {C_DOWN, C_SKY}:
            gx = qx - np.floor(qx) - 0.5
            gy = qy - np.floor(qy) - 0.5
            if C_DOWN in has:
                small = np.minimum(ix, iy)
                emis = emis + (_sat((0.15 - np.sqrt(gx * gx + gy * gy)) * small + 0.5) * (mc == C_DOWN)
                               * _sat(1.6 - 4.0 / small))
            if C_SKY in has:
                bar = np.maximum(_sat((np.abs(gx) - 0.455) * ix + 0.5), _sat((np.abs(gy) - 0.455) * iy + 0.5))
                sky = (mc == C_SKY) * (1.0 - 0.45 * bar)
        return emis, sky

    def _walls(self, win, look, t, R, G, Bl, mat, mw, m1, m2, s, hz, fp, fs, phase, xink):
        """Glass block, water curtains, lamps, underwater lights and mosaic lettering, each worked
        out on the bounding rectangle of its pixels.  `xink` collects their share of the ASCII ink
        (None when not needed; lettering gets none - the scene writes it there as real text)."""
        night = look["night"]
        wall = mw > 0
        dec = self.code >> 9
        did = dec & 31
        b = self._box((mat == W_GLASS) & wall) if win.has_glass else None
        if b is not None:
            g = (mat[b] == W_GLASS) * mw[b]
            bu, bv = s[b] * 3.0, hz[b] * 3.0
            edge = np.maximum(np.abs(bu - np.floor(bu) - 0.5), np.abs(bv - np.floor(bv) - 0.5))
            blk = (1.0 - 1.5 * edge * edge) * _sat((0.46 - edge) / (fp[b] * 3.0) + 0.5)
            k = g * (0.5 + 0.5 * blk) * (0.55 + 0.75 * night)
            R[b] += (0.80 * blk + 0.1 - R[b]) * k
            G[b] += (1.0 * blk + 0.1 - G[b]) * k
            Bl[b] += (0.98 * blk + 0.12 - Bl[b]) * k
            if xink is not None:
                xink[b] += g * (0.16 + 0.34 * blk)
        b = self._box((mat == W_FALL) & wall & (hz > WL)) if win.has_fall else None
        if b is not None:
            # strands of falling water: fixed in place along the wall, brightness sliding down
            s_, h_, m1_ = s[b], hz[b], m1[b]
            g = (mat[b] == W_FALL) * mw[b] * (h_ > WL)
            (q1x, q1y), (q2x, q2y), (q3x, q3y) = phase(23.0), phase(7.1), phase(3.3)
            o1, o2, o3 = q1x + (q1y - q1x) * m1_, q2x + (q2y - q2x) * m1_, q3x + (q3y - q3x) * m1_
            strand = np.sin(s_ * 23.0 + o1 + 1.2 * np.sin(s_ * 7.1 + o2))
            lane = np.sin(s_ * 3.3 + o3)
            flow = np.sin(h_ * 5.0 + _w(t * 3.2) + 0.9 * lane) * (0.55 + 0.45 * strand)
            fine = np.sin(h_ * 14.0 + _w(t * 7.0) + 2.0 * strand + 1.5 * lane)
            sheet = _sat(0.5 + 0.22 * strand + 0.12 * np.sin(s_ * 7.1 + o2 + 1.0) + 0.17 * flow + 0.07 * fine
                         + 0.34 * np.exp(h_ * -5.0))
            ifp = 1.0 / fp[b]
            k = g * _sat((1.26 - h_) * ifp + 0.5) * 0.92
            wc = look["water"]
            top = 0.97 if not night else 0.62
            R[b] += (wc[0] * 0.7 + (top * (0.6 + 0.4 * wc[0]) - wc[0] * 0.7) * sheet - R[b]) * k
            G[b] += (wc[1] * 0.8 + (top * (0.6 + 0.4 * wc[1]) - wc[1] * 0.8) * sheet - G[b]) * k
            Bl[b] += (wc[2] * 0.88 + (top * (0.6 + 0.4 * wc[2]) - wc[2] * 0.88) * sheet - Bl[b]) * k
            if xink is not None:
                xink[b] += k * (0.2 + 0.6 * sheet * sheet)
            slot = g * _sat((h_ - 1.26) * ifp + 0.5) * _sat((1.33 - h_) * ifp + 0.5)     # where it pours from
            R[b] -= R[b] * slot * 0.6
            G[b] -= G[b] * slot * 0.55
            Bl[b] -= Bl[b] * slot * 0.5
        for under in (False, True):
            # wall lamps, and the lights set into basin walls below the water line
            if under:
                m = ((dec & 32) > 0) & wall & (hz < WL) if win.has_uw else None
            else:
                m = (did == D_LAMP) & wall if win.has_lamp else None
            b = self._box(m) if m is not None else None
            if b is None:
                continue
            s_, h_ = s[b], hz[b]
            du = s_ - np.floor(s_) - 0.5
            dv = h_ + 0.25 if under else h_ - 0.66
            r2 = du * du + dv * dv
            core = _sat(((0.055 if under else 0.06) - np.sqrt(r2)) / fp[b] + 0.5) * m[b]
            if under:
                halo = np.exp(r2 * -14.0) * m[b] * (0.10 + 0.55 * night)
                lr, lg, lb = 0.7, 1.0, 0.95
                cr_, cg_, cb_ = 1.0, 1.0, 0.95
            else:
                halo = np.exp(r2 * -22.0) * m[b] * (0.16 + 0.5 * night) * (h_ > 0)
                lr, lg, lb = WARM[0], WARM[1] * 0.9, WARM[2] * 0.75
                cr_, cg_, cb_ = WARM[0], WARM[1] * 0.95, WARM[2] * 0.85
            R[b] += halo * lr + (cr_ - R[b]) * core
            G[b] += halo * lg + (cg_ - G[b]) * core
            Bl[b] += halo * lb + (cb_ - Bl[b]) * core
            if xink is not None:
                xink[b] += core + halo * (0.6 if under else 0.8)
        b = self._box((did >= 2) & wall & (hz > 0.42) & (hz < 0.795)) if win.has_sign else None
        if b is not None:
            s_, h_, d_ = s[b], hz[b], did[b]
            sign = (d_ >= 2) * mw[b] * (h_ > 0.42) * (h_ < 0.795)
            flip = (self.rdx[b[1]] < 0) * m1[b] + (self.rdy[b[1]] > 0) * m2[b]   # reads left to right from both sides
            ut = (s_ - np.floor(s_) + ((dec[b] & 64) > 0)) * 0.5
            ut = ut + (1.0 - 2.0 * ut) * flip
            tu = np.clip((ut * SIGN_W).astype(np.int64), 0, SIGN_W - 1)
            tv = np.clip(((0.795 - h_) * 32.0).astype(np.int64), 0, SIGN_H - 1)
            # letters seen small are taken from a blurred copy (so they smudge instead of sparkling)
            # and fade out altogether before they turn to noise
            tpp = np.maximum(fs[b], fp[b]) * 32.0               # texels of lettering under one pixel
            ti = d_ * (SIGN_H * SIGN_W) + tv * SIGN_W + tu
            ink = np.take(win.signs, ti)
            ink += (np.take(win.signs2, ti) - ink) * _sat((tpp - 0.7) * 1.2)
            ink *= sign * _sat(1.9 - tpp * 0.45)
            tr = self._trim("night swim" if night else "daylight")
            R[b] += (tr[0][1] - R[b]) * ink
            G[b] += (tr[1][1] - G[b]) * ink
            Bl[b] += (tr[2][1] - Bl[b]) * ink
        return R, G, Bl

    # ------------------------------------------------------------------ light shafts and finish
    def shafts(self, win, look_name, t, ascii_=False):
        """Sunlight (or moonlight) through the skylights: sheared Gaussian columns of lit haze,
        integrated along every view ray up to the depth buffer, plus the pools of light they throw."""
        look = LOOKS[look_name]
        sh = win.shafts
        if not len(sh):
            return
        px, py, ang, eye, hor = self.cam
        dxv, dyv = math.cos(ang), math.sin(ang)
        d = np.hypot(sh[:, 0] - px, sh[:, 1] - py)
        fwd = (sh[:, 0] - px) * dxv + (sh[:, 1] - py) * dyv
        score = np.where((d < 30.0) & (fwd > -4.0), d, 1e9)
        order = np.argsort(score)[:3]
        sx_, sy_ = look["shear"]
        sx_ += 0.05 * math.sin(t * 0.021)
        sy_ += 0.05 * math.sin(t * 0.017 + 1.0)
        vz = -self.yrel * (1.0 / self.foc)              # vertical slope of each view ray
        Z = self.Z
        rdx, rdy = self.rdx, self.rdy
        cr, cg, cb = look["sun"]
        fogk = look["fog"]
        hzs = eye + vz * Z                               # height of the visible surface
        fxs = px + rdx * Z
        fys = py + rdy * Z
        for i in order:
            if score[i] > 1e8:
                continue
            cx, cy, sig, ztop, strength = (float(v) for v in sh[i])
            fade = min(1.0, max(0.0, (30.0 - float(d[i])) / 6.0)) * strength
            # in coordinates sheared so the shaft is vertical: u(tau) = u0 + tau * w
            u0x = px - cx - sx_ * (ztop - eye)
            u0y = py - cy - sy_ * (ztop - eye)
            wx = rdx + sx_ * vz
            wy = rdy + sy_ * vz
            ww = np.maximum(wx * wx + wy * wy, 1e-4)
            uw_ = u0x * wx + u0y * wy
            tau0 = -uw_ / ww
            b2 = np.maximum(u0x * u0x + u0y * u0y - uw_ * uw_ / ww, 0.0)
            isg = 1.0 / sig
            wn = np.sqrt(ww) * isg
            core = np.exp(b2 * -(isg * isg))
            # only the part of the ray below the skylight and in front of the surface is lit
            tcap = np.where(vz > 1e-4, (ztop - eye) / np.maximum(vz, 1e-4), f32(1e3))
            tend = np.minimum(Z, tcap)
            amount = core * (np.tanh((tend - tau0) * wn * 1.2) + np.tanh(tau0 * wn * 1.2)) / wn
            amount *= np.exp(-np.maximum(tau0, 0.0) * fogk) * (look["shaft"] * fade * 0.9)
            ux = fxs - cx - sx_ * (ztop - hzs)
            uy = fys - cy - sy_ * (ztop - hzs)
            pool = np.exp((ux * ux + uy * uy) * -(isg * isg)) * (hzs < ztop - 0.02) * np.exp(-Z * fogk)
            amount += pool * (0.5 * fade * (0.4 + 0.6 * (1.0 - look["night"])))
            amount = 0.72 * (1.0 - np.exp(amount * -1.6))       # a soft shoulder...
            self.R += amount * np.maximum(cr * 0.97 - self.R, 0.0)   # ...toward the light's own colour: never white
            self.G += amount * np.maximum(cg * 0.97 - self.G, 0.0)
            self.B += amount * np.maximum(cb * 0.97 - self.B, 0.0)
            if ascii_:
                self.A += _sat(amount - 0.34) * 0.5      # (the shaft is in the tone: a light stipple at its core)

