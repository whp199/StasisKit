# SPDX-License-Identifier: AGPL-3.0-or-later
"""POOL ROOMS: the inside of a covered slide, for the rare slow ride down one.

A classic tunnel, solved per pixel: the tube's axis bends away quadratically with distance (two
slow, eased curvatures), so each view ray is intersected with the bent cylinder by a few
fixed-point steps; that gives the angle around the tube and the distance along it, and from those
the shell is shaded: translucent fibreglass glowing from outside, brighter overhead, a pale rib at
every joint, a lighter panel every other section, a sheet of water running down the floor of the
tube, and haze toward the far end.  The view banks gently into the bends.  At the end the outlet
shows as a disc of the hall's light that grows until it fills the picture - and then the rider
slips under the splash pool: the rippling underside of the surface overhead, webs of light on the
floor below, a cloud of bubbles rising past (under(); the scene lets the hall back in above a
waterline that sinks down the picture as the eye comes up).

Everything moves at walking pace: a rib passes about every second and a half.
"""

import math

import numpy as np

from .poolrooms_prims import OBJ
from .poolrooms_render import CAUS_LOOP, CAUS_N, CAUS_F, CAUSTICS, LOOKS, _w

f32 = np.float32
LENGTH = 82.0           # tube radii travelled in one ride
SEG = 5.2               # radii between ribs
EYE_DROP = 0.38         # the rider's eye sits this far below the axis
FAR = 46.0              # radii: beyond this the tube is lost in its own haze
MARCH = 10              # samples of the outward march
DIVE_IN = 0.7           # seconds: from the full outlet into the water
BUBBLES = 70


def _sat(x):
    return np.clip(x, 0.0, 1.0)


def _caus(x, y, t):
    """Soft caustic web (the blurred level of the shared stack) at world-ish coordinates x, y."""
    fpos = (t * (CAUS_F / CAUS_LOOP)) % CAUS_F
    f0 = int(fpos) % CAUS_F
    tex = CAUSTICS.need(f0)[1]
    n1 = CAUS_N + 1
    ix = ((x - np.floor(x)) * CAUS_N).astype(np.int64)
    iy = ((y - np.floor(y)) * CAUS_N).astype(np.int64)
    i0 = iy * n1 + ix
    a = np.take(tex, i0 + f0 * n1 * n1)
    b = np.take(tex, i0 + ((f0 + 1) % CAUS_F) * n1 * n1)
    return a + (b - a) * f32(fpos - int(fpos))


def under(ren, look_name, t, dive, seed, ascii_=False):
    """The splash pool from inside, `dive` seconds after going under: written straight into the
    renderer's buffers (colour, ASCII ink, wet mask, bubble coverage)."""
    look = LOOKS[look_name]
    W, H, foc = ren.W, ren.H, ren.foc
    night = look["night"]
    x = (ren.xr.astype(f32) + (0.5 - W * 0.5)) * f32(1.0 / foc)
    # (a slow upward drift of the gaze as the body floats up, and a gentle sway)
    y = (H * 0.5 - ren.rows) * f32(1.0 / foc) + f32(0.10 * _sat(np.float32(dive / 3.0)) + 0.02 * math.sin(t * 0.9))
    x = x + f32(0.03 * math.sin(t * 0.6 + seed))
    wr, wg, wb = look["water"]
    dr, dg, db = look["deep"]
    amb = 0.5 if night else 0.85
    up = _sat(0.45 + y * 1.4)
    # the surface overhead, seen from below: a bright moving web that fades with distance
    ys = np.maximum(y, f32(0.02))
    ds = f32(0.32) / ys
    # (the drifts are wrapped to whole tiles of the web, so float32 keeps its precision for hours)
    sweb = _caus(x * ds * f32(0.33) + f32((0.05 * t) % 1.0), ds * f32(0.33) - f32((0.11 * t) % 1.0), t)
    surf = np.exp(ds * f32(-0.3)) * (0.25 + 0.75 * sweb) * _sat((y - 0.015) * 25.0)
    # the floor below, with its own webs of light
    yf = np.maximum(-y, f32(0.02))
    df = f32(0.95) / yf
    fweb = _caus(x * df * f32(0.33) + f32(0.3), df * f32(0.33) + f32((0.07 * t) % 1.0), t * 0.8 + 3.0)
    flo = np.exp(df * f32(-0.30)) * (0.25 + 0.6 * fweb) * _sat((-y - 0.015) * 25.0)
    k = amb * (1.0 - 0.25 * _sat(np.float32(dive / 4.0)))      # (the first rush of light dims a little)
    sky = 0.9 if not night else 0.5
    for c, w_, d_ in ((ren.R, wr, dr), (ren.G, wg, dg), (ren.B, wb, db)):
        c[:] = (d_ + (w_ - d_) * up) * k * 0.8 + surf * (sky * (0.5 + 0.5 * w_)) + flo * (0.55 * w_) * k
    # bubbles: a cloud released by the plunge, rising and wobbling, thinning out (laid out by a hash
    # of the ride's seed, so every frame of the ride agrees on them)
    i = np.arange(BUBBLES)

    def h(k):
        return (np.sin(i * 12.9898 + k * 78.233 + seed * 37.719) * 43758.5453) % 1.0
    bx = h(1) * 1.2 - 0.1
    sp = 0.35 + 0.65 * h(2)                                     # rise speed, screen heights per second
    y0 = 1.0 + h(3) * 1.6                                       # start below the picture
    rad = (0.6 + 1.4 * h(4) ** 2) * (H / 75.0)
    by = (y0 - sp * dive * 0.55) * H
    bxp = (bx + 0.012 * np.sin(dive * (2.0 + 2.0 * sp) + 7.0 * bx)) * W
    fade = 1.0 - _sat(np.float32((dive - 3.5) / 2.0))            # (the last of them leave the picture)
    ren.bub[:] = 0.0
    if ascii_:
        # one glyph per bubble: its centre cell is marked with its size, and lit in the ink
        on = (by >= 0) & (by < H) & (bxp >= 0) & (bxp < W) & (fade > 0.3)
        cy, cx = by[on].astype(np.int64), bxp[on].astype(np.int64)
        ren.bub[cy, cx] = rad[on] * (75.0 / H)
        ren.A[:] = 0.05 + _sat(surf - 0.35) * 0.9 + _sat(flo - 0.3) * 0.5
        ren.A[cy, cx] = 0.75
        ren.line[:] = 0.0
        ren.wet[:] = 1.0
        ren.obj[:] = False
        ren.run[:] = False
        ren.overt[:] = False
        return
    on = (by > -4) & (by < H + 4)
    bub = np.zeros((H, W), f32)
    if on.any():
        cx, cy, r = bxp[on], by[on], np.maximum(rad[on], 0.6)
        ox, oy = np.meshgrid(np.arange(-3, 4), np.arange(-3, 4))
        px = (np.floor(cx)[:, None] + ox.ravel()[None, :]).astype(np.int64)
        py = (np.floor(cy)[:, None] + oy.ravel()[None, :]).astype(np.int64)
        d = np.hypot(px + 0.5 - cx[:, None], py + 0.5 - cy[:, None])
        cov = np.clip(r[:, None] + 0.5 - d, 0.0, 1.0)
        ok = (px >= 0) & (px < W) & (py >= 0) & (py < H) & (cov > 0)
        np.add.at(bub, (py[ok], px[ok]), cov[ok].astype(f32))
        np.minimum(bub, 1.0, out=bub)
    bub *= f32(fade)
    bl = (0.85 if not night else 0.55)
    for c in (ren.R, ren.G, ren.B):
        c += (bl - c) * bub * 0.8
    ren.wet[:] = 1.0
    ren.obj[:] = False
    ren.run[:] = False
    ren.overt[:] = False


def progress(u):
    """Distance travelled (in radii) at ride fraction u in 0..1: eased off the start and into
    the splash-out."""
    u = min(max(u, 0.0), 1.0)
    return LENGTH * (u * u * (3.0 - 2.0 * u) * 0.35 + u * 0.65)


def frame(ren, look_name, colour, u, t, seed, ascii_=False, dive=-1.0):
    """Draw the tube into the renderer's buffers; u is the ride fraction 0..1, t the scene time,
    dive the seconds since the rider went under at the outlet (negative before)."""
    if dive >= DIVE_IN:
        under(ren, look_name, t, dive, seed, ascii_)
        return
    _tube(ren, look_name, colour, u, t, seed, ascii_)
    if dive > 0.0:
        k = dive / DIVE_IN
        k = f32(k * k * (3.0 - 2.0 * k))
        keep = [a.copy() for a in (ren.R, ren.G, ren.B, ren.A)]
        under(ren, look_name, t, dive, seed, ascii_)
        for a, b in zip((ren.R, ren.G, ren.B, ren.A), keep):
            a[:] = b + (a - b) * k
        ren.bub *= k > 0.5


def _tube(ren, look_name, colour, u, t, seed, ascii_):
    look = LOOKS[look_name]
    W, H, foc = ren.W, ren.H, ren.foc
    night = look["night"]
    s0 = progress(u)
    # two slow bends (per radius of travel), eased to straight at both ends
    ease = math.sin(math.pi * min(max(u, 0.0), 1.0)) ** 0.7
    kx = (0.034 * math.sin(s0 * 0.105 + seed) + 0.016 * math.sin(s0 * 0.047 + 2.0 * seed)) * ease
    ky = (0.012 * math.sin(s0 * 0.071 + 1.7 * seed) - 0.010) * ease
    roll = -5.5 * kx                                             # lean into the bend
    cr_, sr_ = math.cos(roll), math.sin(roll)
    x = (ren.xr.astype(f32) + (0.5 - W * 0.5)) * f32(1.0 / foc)
    y = (H * 0.5 - ren.rows) * f32(1.0 / foc) + f32(0.035 * math.sin(t * 0.7))      # a slow nod
    dx = x * cr_ - y * sr_
    dy = x * sr_ + y * cr_
    # where does each ray meet the bent tube?  March outward until the ray has left the tube
    # (a bracket that cannot miss, whatever the bend), then polish with Newton steps inside it
    hx, hy = 0.5 * kx, 0.5 * ky
    lo = np.zeros((H, W), f32)
    hi = np.full((H, W), FAR, f32)
    inside = np.ones((H, W), bool)
    for j in range(MARCH):
        zj = 0.6 * (FAR / 0.6) ** (j / (MARCH - 1.0))
        qx = dx * zj - hx * zj * zj
        qy = dy * zj - (hy * zj * zj + EYE_DROP)
        left = (qx * qx + qy * qy >= 1.0) & inside
        hi = np.where(left, f32(zj), hi)
        inside &= ~left
        lo = np.where(inside, f32(zj), lo)
    z = 0.5 * (lo + hi)
    for _ in range(3):
        qx = dx * z - hx * z * z
        qy = dy * z - hy * z * z - EYE_DROP
        slope = 2.0 * (qx * (dx - kx * z) + qy * (dy - ky * z))
        z = np.clip(z - (qx * qx + qy * qy - 1.0) / np.where(np.abs(slope) < 1e-3, f32(1e-3), slope), lo, hi)
    qx = dx * z - hx * z * z
    qy = dy * z - hy * z * z - EYE_DROP
    up = qy / np.maximum(np.sqrt(qx * qx + qy * qy), 0.05)      # 1 overhead, -1 underfoot
    fog = 1.0 - np.exp(z * -0.11)
    near = (1.0 - fog) * (1.0 - fog)                             # detail dissolves into the haze down the tube
    s = z + f32(s0 % (2.0 * SEG))                                # along the tube, in joint periods
    q = s * (1.0 / SEG)
    fr = np.abs(q - np.floor(q) - 0.5)
    rib = np.clip(1.5 - fr * (SEG / 0.2), 0.0, 1.0) * near       # a pale band at each joint...
    groove = np.clip(1.0 - np.abs(fr * (SEG / 0.2) - 2.6), 0.0, 1.0) * near    # ...and its shadow beside it
    q2 = q * 0.5
    pane = np.clip(1.5 - np.abs(q2 - np.floor(q2) - 0.5) * 6.0, 0.0, 1.0)    # every other section lets more light in
    wet = np.clip((-up - 0.80) * 9.0, 0.0, 1.0) * np.minimum(near * 4.0, 1.0)   # water runs along the bottom
    run = np.sin(s * 2.6 - _w(t * 3.4) + np.sin(qx * 5.0 + s * 0.7) * 1.6) * 0.5 + 0.5
    amb = 0.36 if night else 1.0
    lit = (0.52 + 0.22 * up + 0.20 * pane * (0.55 + 0.45 * up) + 0.17 * rib - 0.07 * groove) * amb
    cr, cg, cb = (float(c) for c in OBJ[colour])
    wc = look["water"]
    R = cr * lit
    G = cg * lit
    B = cb * lit
    wk = wet * (0.78 + 0.22 * run)
    wl = (0.55 + 0.45 * run * run) * amb
    R += (wc[0] * 0.6 + 0.4 * wl - R) * wk
    G += (wc[1] * 0.6 + 0.4 * wl - G) * wk
    B += (wc[2] * 0.6 + 0.4 * wl - B) * wk
    # haze down the tube, and the outlet: a disc that grows as it comes, showing the hall's haze
    # above and the pool it empties into below
    hr, hg, hb = look["haze"]
    k0 = 0.8 * amb if not night else 1.0
    out = np.clip((z - (LENGTH - s0)) * 0.6 + 0.5, 0.0, 1.0)
    pool = np.clip(0.5 - dy * 2.2 + 0.05 * np.sin(dx * 9.0 + _w(t * 1.3)), 0.0, 1.0) * (0.55 if night else 0.75)
    for c, shell, haze, water in ((ren.R, R, hr, wc[0]), (ren.G, G, hg, wc[1]), (ren.B, B, hb, wc[2])):
        far = (0.5 * float(OBJ[colour][0 if c is ren.R else 1 if c is ren.G else 2]) * amb + 0.42 * haze)
        end = (haze + (water * (1.0 + 0.4 * night) - haze) * pool) * k0
        c[:] = shell + (far - shell) * fog
        c += (end - c) * out
    if ascii_:
        # (the shell is left to its tone; glyphs for the lighter panels going by, and the water)
        a = 0.03 + 0.03 * up + 0.16 * pane * near + wet * (0.16 + 0.42 * run * run)
        a += (0.04 - a) * fog
        ren.A[:] = a + (0.05 + 0.3 * pool - a) * out
        # the ribs are strokes: level overhead and underfoot, upright at the sides; they fade down
        # the tube and stop where the rings would crowd closer than a few cells
        band = np.clip(1.5 - fr * (SEG / 0.2), 0.0, 1.0)
        ren.line[:] = ((band > 0.6) & (wet < 0.5) & (out < 0.5) & (z < 11.0)) * (0.75 * np.exp(z * -0.09))
        side = (qx > 0) == (qy > 0)
        ren.ldir[:] = np.where(np.abs(up) > 0.8, 1, np.where(np.abs(up) < 0.35, 4, np.where(side, 3, 2)))
    ren.wet[:] = ((wet > 0.5) | (pool > 0.5) & (out > 0.5))
    ren.bub[:] = 0.0
    ren.obj[:] = False
    ren.run[:] = False
    ren.overt[:] = False
