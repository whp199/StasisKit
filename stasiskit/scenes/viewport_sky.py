# SPDX-License-Identifier: AGPL-3.0-or-later
"""Deep-sky set pieces for the Forward Viewport: a far spiral galaxy, a planetary nebula.

These are not encounters - they are infinitely far, so they do not grow or slide past.
Each is painted once as a small sprite of pure light and then rides the painted nebula's
slow drift across the window (many minutes edge to edge), so the flybys of viewport_enc.py
pass in front of it and the foreground stars shine through.  The scene lays the sprite
into the sky the way it draws the nebula itself: as half-block pixels in "blocks" mode,
as plain cell colour in "ascii".  A sprite is repainted from its own seed when the window
is resized.
"""

import math

import numpy as np

from ..util import periodic_noise, smoothstep

F32 = np.float32
PI = math.pi
KINDS = ("galaxy", "nebula")


def _lookup(noise, a, b):
    S = noise.shape[0]
    return noise.ravel().take((a.astype(np.int32) % S) * S + (b.astype(np.int32) % S))


def paint_galaxy(rng, A):
    """An inclined spiral: warm bulge, blue clumpy arms, dust lanes on their inner edges,
    pink star-forming knots.  A: radius of the disc in pixels."""
    n1 = periodic_noise(128, 128, beta=2.2, seed=int(rng.integers(1 << 30)))
    n2 = periodic_noise(128, 128, beta=1.2, seed=int(rng.integers(1 << 30)))
    inc = math.radians(rng.uniform(38, 74))
    pa = rng.uniform(0, PI)
    arms = int(rng.choice([2, 2, 2, 3, 4]))
    pitch = math.tan(math.radians(rng.uniform(14, 24)))
    turn = float(rng.choice([-1, 1]))
    ph0 = rng.uniform(0, 2 * PI)
    half = int(A * 1.08) + 2
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1].astype(F32)
    xr = (xx * math.cos(pa) + yy * math.sin(pa)) / A
    yr = (yy * math.cos(pa) - xx * math.sin(pa)) / A
    yd = yr / math.cos(inc)
    r = np.sqrt(xr * xr + yd * yd)
    th = np.arctan2(yd, xr)
    phase = arms * (turn * th - np.log(r + 0.03) / pitch) + ph0
    ridge = (0.5 + 0.5 * np.cos(phase)) ** 2.2
    lane = (0.5 + 0.5 * np.cos(phase + 1.0)) ** 3                  # dust hugging the arms' inner edge
    clump = _lookup(n1, xr * 70 + 300, yd * 70 + 300)
    fine = _lookup(n2, xr * 140 + 300, yd * 140 + 300)
    edge = smoothstep(1.0, 0.72, r)
    disc = np.exp(-r / 0.30) * edge
    bulge = np.exp(-np.sqrt(xr * xr + (yr * 1.5) ** 2) / 0.065)
    arm = disc * (0.25 + 2.0 * ridge * (0.45 + 1.1 * clump)) * smoothstep(0.05, 0.2, r)
    dust = 1.0 - 0.55 * lane * smoothstep(0.08, 0.2, r) * smoothstep(1.0, 0.4, r) * (0.6 + 0.4 * (yr > 0))
    knots = smoothstep(0.80, 0.93, fine) * ridge * disc * 2.2
    img = (arm * 0.34)[..., None] * np.array([0.62, 0.78, 1.0], F32)
    img += (disc * 0.10)[..., None] * np.array([1.0, 0.9, 0.75], F32)
    img += knots[..., None] * np.array([1.0, 0.45, 0.6], F32) * 0.35
    img *= dust[..., None]
    img += (bulge * 0.55)[..., None] * np.array([1.0, 0.84, 0.6], F32) * (0.75 + 0.25 * dust[..., None])
    return np.clip(img, 0, 1).astype(F32)


def paint_nebula(rng, A):
    """A planetary nebula: a limb-brightened shell (teal inside, red at the rim), filaments,
    a faint outer halo and the white dwarf that lights it.  A: shell radius in pixels."""
    n1 = periodic_noise(128, 128, beta=1.8, seed=int(rng.integers(1 << 30)))
    pa = rng.uniform(0, PI)
    squash = rng.uniform(0.72, 1.0)
    lobes = rng.uniform(0.15, 0.5)
    double = rng.random() < 0.4
    half = int(A * 1.9) + 2
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1].astype(F32)
    xr = (xx * math.cos(pa) + yy * math.sin(pa)) / A
    yr = (yy * math.cos(pa) - xx * math.sin(pa)) / (A * squash)
    r = np.sqrt(xr * xr + yr * yr)
    th = np.arctan2(yr, xr)
    fil = _lookup(n1, th * (64 / PI) + 256 + r * 9, r * 40 + 64)
    wisp = _lookup(n1, xr * 40 + 300, yr * 40 + 300)
    shell = np.exp(-((r - 0.82) / 0.13) ** 2) * (1.0 + lobes * np.cos(2 * th)) * (0.55 + 0.9 * fil)
    if double:
        shell += 0.5 * np.exp(-((r - 0.52) / 0.09) ** 2) * (0.6 + 0.8 * wisp)
    fill = smoothstep(0.86, 0.3, r) * (0.30 + 0.25 * wisp)
    halo = np.exp(-np.maximum(r - 0.85, 0) / 0.32) * (r > 0.85) * (0.10 + 0.10 * fil) * smoothstep(1.85, 1.3, r)
    img = (fill * 0.42)[..., None] * np.array([0.22, 0.85, 0.78], F32)
    img += (shell * 0.36)[..., None] * (np.array([0.35, 0.8, 0.7], F32) * smoothstep(0.95, 0.7, r)[..., None]
                                        + np.array([1.0, 0.36, 0.26], F32) * smoothstep(0.7, 0.92, r)[..., None])
    img += (halo * 0.5)[..., None] * np.array([0.85, 0.3, 0.3], F32)
    d2 = (xx * xx + yy * yy)
    img += (np.exp(-d2 / 1.1) * 0.8 + 0.12 / (1.0 + d2 * 0.35))[..., None] * np.array([0.8, 0.9, 1.0], F32)
    return np.clip(img, 0, 1).astype(F32)


class DeepSky:
    """One sprite, pinned to the nebula texture: x in nebula columns (0..2w), y in layer rows."""

    def __init__(self, rng, kind=None):
        self.kind = kind or str(rng.choice(KINDS))
        self.seed = int(rng.integers(1 << 30))
        self.scale = float(rng.uniform(0.0, 1.0))
        self.u = 0.0                 # position along the nebula texture, as a fraction of its 2w columns
        self.v = float(rng.uniform(0.18, 0.62))
        self.img = None
        self.size = (0, 0)
        self.gain = 1.0

    def paint(self, w, h2):
        rng = np.random.default_rng(self.seed)
        ref = min(w, h2 * 1.7)
        if self.kind == "galaxy":
            self.img = paint_galaxy(rng, max(4.0, ref * (0.13 + 0.10 * self.scale)))
        else:
            self.img = paint_nebula(rng, max(3.0, ref * (0.05 + 0.04 * self.scale)))
        self.size = (w, h2)

    def screen_x(self, off, w):
        """Layer x of the sprite's centre for nebula offset `off` (wraps every 2w)."""
        return ((self.u * 2 * w - off + w * 0.5) % (2 * w)) - w * 0.5

    def half_width(self):
        return self.img.shape[1] * 0.5

    def light(self, off, w, h2):
        """This frame's pixels: ((x0, x1, y0, y1), rgb) clipped to the window, or None when the
        sprite is outside it."""
        if self.img is None or self.size != (w, h2):
            self.paint(w, h2)
        img = self.img
        hs, ws = img.shape[:2]
        fx = self.screen_x(off, w) - ws * 0.5
        y0 = int(self.v * h2 - hs * 0.5)
        ix = math.floor(fx)
        fr = fx - ix
        xa, xb, ya, yb = max(0, ix), min(w, ix + ws + 1), max(0, y0), min(h2, y0 + hs)
        if xa >= xb or ya >= yb:
            return None
        # shift by the sub-pixel remainder so the slow drift is smooth, not a column at a time
        sh = np.zeros((hs, ws + 1, 3), F32)
        sh[:, :-1] = img * (1.0 - fr)
        sh[:, 1:] += img * fr
        return (xa, xb, ya, yb), sh[ya - y0:yb - y0, xa - ix:xb - ix]
