# SPDX-License-Identifier: AGPL-3.0-or-later
"""POOL ROOMS objects: slides, ladders, floats, palms... as analytic primitives.

Every free-standing thing is a handful of capsules, "troughs" (cylinder shells cut open by a
plane: flumes with water running in them, palm leaves) and boxes.  Each frame the visible ones
are projected to screen rectangles (tightened row by row around the projected axis), and every
(primitive, pixel) pair in those rectangles is intersected analytically with the pixel's view ray
- all pairs of all primitives at once, as flat arrays.  The nearest hit per pixel in front of the
renderer's depth buffer wins (np.minimum.at), so objects and architecture occlude each other
exactly; the winners are then shaded (soft sky light, chrome, flowing water, glow from lit pools,
haze with distance, tint under water) and written back together with their depth.  Thin tubes
never get narrower than about a pixel: they fade instead, so ladders and rails do not shimmer.
For the ASCII rendition each hit also gets its "ink" - how dense a glyph it is written in - from
its form (the light across it, its silhouette, a highlight), not from its colour, which the cell
tone already carries; so a white column and a pastel slide are drawn alike, in shading.

A second pass draws the same primitives mirrored in the water plane, only on pixels that show
open water (or, faintly, the wet deck), with the view rays nudged by the ripples: slides and
columns lie reflected on the pools, trembling a little.
"""

import math

import numpy as np

from .poolrooms_render import FAR, LOOKS, _w
from .poolrooms_world import (NW, O_BLUE, O_RED, O_WHITE, O_YELLOW, S_BALL, S_CHROME, S_FLUME, S_JET, S_LEAF, T_BOX,
                              T_CAPSULE, T_TROUGH, WL)

f32 = np.float32
NEAR = 0.2
REACH = 7.0                             # how far behind the water a mirrored thing may be
MIRR_MIN = 0.03                         # pixels that mirror less than this show no mirror images
OBJ = np.array([
    (0.95, 0.96, 0.95), (0.62, 0.70, 0.76), (1.00, 0.86, 0.36), (1.00, 0.55, 0.47), (0.50, 0.90, 0.72),
    (0.76, 0.64, 0.97), (0.92, 0.22, 0.20), (0.20, 0.42, 0.86), (0.52, 0.42, 0.32), (0.26, 0.62, 0.30),
    (0.18, 0.48, 0.26), (0.83, 0.52, 0.38), (0.80, 0.63, 0.42), (0.52, 0.86, 0.90), (0.16, 0.17, 0.20),
    (1.00, 0.52, 0.16), (0.93, 0.90, 0.82), (0.66, 0.84, 0.95)], f32)
BALL = np.array([O_WHITE, O_RED, O_WHITE, O_BLUE, O_WHITE, O_YELLOW], np.int64)
LIGHT = (0.38, 0.80, -0.46)             # key light in world terms: x, up, y
# ASCII: how strongly a colour slot is written in glyphs (white, cream and steel things are mostly tone;
# the pastel slides, floats and palms carry a little more ink so that they read as the features)
VIVID = np.clip((OBJ.max(1) - OBJ.min(1)) / OBJ.max(1) * 2.0, 0.0, 1.0).astype(f32)


def prepare(win):
    """Per-window constants for culling: bounding spheres, which things stand by water."""
    pr = win.prims
    box = pr[:, 0] == T_BOX
    mid = np.where(box[:, None], pr[:, 1:4], (pr[:, 1:4] + pr[:, 4:7]) * 0.5)
    rad = np.where(box, np.linalg.norm(pr[:, 4:7], axis=1),
                   0.5 * np.linalg.norm(pr[:, 4:7] - pr[:, 1:4], axis=1) + pr[:, 7])
    win.pcx, win.pcy, win.pcz = (np.ascontiguousarray(mid[:, i]) for i in range(3))
    win.prad = (rad + 0.9 * (pr[:, 19] > 0)).astype(f32)       # floats drift a little
    gi = (np.clip(mid[:, 1], 0, NW - 1).astype(np.int64) * NW + np.clip(mid[:, 0], 0, NW - 1).astype(np.int64))
    low = np.where(box, pr[:, 3] - pr[:, 6], np.minimum(pr[:, 3], pr[:, 6]) - pr[:, 7])
    win.pmirror = (mid[:, 2] > WL) & (pr[:, 8] != S_JET)       # things that may show in a mirror at all...
    win.pwater = win.glow[gi] > 0.04                            # ...those near a pool from further away
    win.plow = low < 1.2


def _pairs(x0, x1, y0, y1, xa, ya, xb, yb, rm):
    """(primitive, x, y) for every pixel of every rectangle, narrowed on each row to a strip of
    half-width rm around the projected axis (xa, ya)-(xb, yb); rm < 0 keeps the whole rectangle."""
    n = len(x0)
    nh = y1 - y0 + 1
    rows = int(nh.sum())
    pid = np.repeat(np.arange(n), nh)
    yy = np.arange(rows) - np.repeat(np.cumsum(nh) - nh, nh) + np.repeat(y0, nh)
    dxs, dys = xb - xa, yb - ya
    steep = (np.abs(dys) > 0.5) & (rm >= 0)
    sdy = np.where(steep, dys, f32(1.0))
    slope = (dxs / sdy)[pid]
    hw = np.where(steep, rm * np.hypot(dxs, dys) / np.abs(sdy) + 1.5, f32(1e6))[pid]
    xl = xa[pid] + (yy + 0.5 - ya[pid]) * slope
    lo = np.maximum(x0[pid], np.floor(np.maximum(xl - hw, -1.0)).astype(np.int64))
    hi = np.minimum(x1[pid], np.ceil(np.minimum(xl + hw, 1e6)).astype(np.int64))
    nw = np.maximum(hi - lo + 1, 0)
    tot = int(nw.sum())
    xs = np.arange(tot) - np.repeat(np.cumsum(nw) - nw, nw) + np.repeat(lo, nw)
    return np.repeat(pid, nw), xs, np.repeat(yy, nw)


def draw(ren, win, look_name, t, ascii_=False):
    """Draw the window's primitives into the renderer's colour and depth buffers (and, for the
    ASCII rendition, their ink: objects keep their full shading, so they stand out as figures),
    then their mirror images on the water.  Returns the number of ray tests, for profiling."""
    if not len(win.prims):
        return 0
    n = _pass(ren, win, look_name, t, ascii_, False)
    if win.pmirror.any() and float(ren.mirr.max()) > MIRR_MIN:
        n += _pass(ren, win, look_name, t, ascii_, True)
    return n


def _pass(ren, win, look_name, t, ascii_, mirror, budget=4.0):
    pr = win.prims
    look = LOOKS[look_name]
    px, py, ang, eye, hor = ren.cam
    W, H, foc = ren.W, ren.H, ren.foc
    dx, dy = math.cos(ang), math.sin(ang)
    yw = WL - eye                                               # the water plane in camera space
    # ---- cull by bounding sphere against the view frustum
    cx, cy = win.pcx - px, win.pcy - py
    zc = cx * dx + cy * dy
    xc = cy * dx - cx * dy
    yc = win.pcz - eye
    rad = win.prad
    if mirror:
        yc = 2.0 * yw - yc
    vis = ((zc + rad > NEAR) & (zc - rad < FAR) & (np.abs(xc) < zc * ren.tf + rad * 1.3)
           & (yc - rad < zc * (hor / foc) + rad * 0.5) & (-yc - rad < zc * ((H - hor) / foc) + rad * 0.5))
    if mirror:
        # by water from afar; over the wet deck only what stands close and low
        vis &= win.pmirror & ((win.pwater & (zc < 26.0)) | (win.plow & (zc < 11.0) & (not ascii_)))
    idx = np.flatnonzero(vis)
    if not len(idx):
        return 0
    q = pr[idx[np.argsort(pr[idx, 0], kind="stable")]]          # capsules, then boxes, then troughs
    kind = q[:, 0]
    an = q[:, 19]
    if (an > 0).any():
        # floats drift and bob gently on their pools
        mv = an > 0
        ox = np.where(mv, 0.42 * np.sin(_w(t * 0.07) + an * 1.7) + 0.2 * np.sin(_w(t * 0.13) + an * 2.9), 0)
        oy = np.where(mv, 0.42 * np.cos(_w(t * 0.06) + an * 2.3) + 0.2 * np.sin(_w(t * 0.11) + an * 0.7), 0)
        oz = np.where(mv, 0.012 * np.sin(_w(t * 1.1) + an), 0)
        ox, oy, oz = ox.astype(f32), oy.astype(f32), oz.astype(f32)
        q[:, 1] += ox
        q[:, 2] += oy
        q[:, 3] += oz
        rnd = kind != T_BOX
        q[:, 4] += ox * rnd
        q[:, 5] += oy * rnd
        q[:, 6] += oz * rnd
    isbox = kind == T_BOX
    # ---- camera space (X right, Y up, Z forward); boxes keep centre in A and half sizes in B
    ax_, ay_ = q[:, 1] - f32(px), q[:, 2] - f32(py)
    AX, AZ, AY = ay_ * f32(dx) - ax_ * f32(dy), ax_ * f32(dx) + ay_ * f32(dy), q[:, 3] - f32(eye)
    bx_, by_ = q[:, 4] - f32(px), q[:, 5] - f32(py)
    BX = np.where(isbox, AX, by_ * f32(dx) - bx_ * f32(dy))
    BZ = np.where(isbox, AZ, bx_ * f32(dx) + by_ * f32(dy))
    BY = np.where(isbox, AY, q[:, 6] - f32(eye))
    UY = q[:, 16]
    if mirror:
        AY, BY, UY = f32(2.0 * yw) - AY, f32(2.0 * yw) - BY, -UY
    hb = np.sqrt(q[:, 4] ** 2 + q[:, 5] ** 2 + q[:, 6] ** 2)    # bounding radius of a box
    zmid = np.maximum(0.5 * (AZ + BZ), NEAR)
    r = np.where(isbox, hb, q[:, 7])
    reff = np.where(isbox, r, np.maximum(r, 0.6 * zmid / foc))  # never thinner than ~1.2 px...
    alpha = np.where(isbox, f32(1.0), r / reff)                  # ...fade instead
    # ---- screen rectangles
    za, zb = np.maximum(AZ, NEAR), np.maximum(BZ, NEAR)
    xa, ya = W * 0.5 + foc * AX / za, hor - foc * AY / za
    xb, yb = W * 0.5 + foc * BX / zb, hor - foc * BY / zb
    rpa = reff * foc / np.maximum(AZ - reff, 0.15)
    rpb = reff * foc / np.maximum(BZ - reff, 0.15)
    close = np.minimum(AZ, BZ) - reff < NEAR                     # reaches the near plane: whole screen
    x0 = np.where(close, 0, np.floor(np.minimum(xa - rpa, xb - rpb))).clip(0, W).astype(np.int64)
    x1 = np.where(close, W - 1, np.ceil(np.maximum(xa + rpa, xb + rpb))).clip(-1, W - 1).astype(np.int64)
    y0 = np.where(close, 0, np.floor(np.minimum(ya - rpa, yb - rpb))).clip(0, H).astype(np.int64)
    y1 = np.where(close, H - 1, np.ceil(np.maximum(ya + rpa, yb + rpb))).clip(-1, H - 1).astype(np.int64)
    if mirror:
        y0 = np.maximum(y0, int(min(max(0.0, hor), H)))          # water only shows below the horizon
    ok = (x1 >= x0) & (y1 >= y0) & (alpha > (0.3 if mirror else 0.04))
    area = (x1 - x0 + 1) * (y1 - y0 + 1) * ok
    if area.sum() > budget * W * H:
        # too much on screen at once (never in a normal walk): keep the nearest things
        order = np.argsort(zmid)
        ok[order[np.cumsum(area[order]) > budget * W * H]] = False
    if not ok.any():
        return 0
    keep = np.flatnonzero(ok)
    q, kind, isbox = q[keep], kind[keep], isbox[keep]
    upright = (isbox | (np.abs(yb - ya) >= np.abs(xb - xa))[keep]) if ascii_ else None   # (for the glyphs)
    AX, AY, AZ, BX, BY, BZ, UY, reff, alpha = (a[keep] for a in (AX, AY, AZ, BX, BY, BZ, UY, reff, alpha))
    rm = np.where(isbox | close[keep], f32(-1.0), np.maximum(rpa, rpb)[keep])
    pid, xs, ys = _pairs(x0[keep], x1[keep], y0[keep], y1[keep], xa[keep], ya[keep], xb[keep], yb[keep], rm)
    if not len(pid):
        return 0
    lin = ys * W + xs
    dxr = ((xs + 0.5) - W * 0.5).astype(f32) * f32(1.0 / foc)    # view ray (dxr, dyr, 1): t is depth
    dyr = (hor - (ys + 0.5)).astype(f32) * f32(1.0 / foc)
    tests = len(pid)
    if mirror:
        # only where open water shows; the ripples tilt the mirror a little
        sel = np.flatnonzero((np.take(ren.mirr.reshape(-1), lin) > MIRR_MIN) & ~np.take(ren.obj.reshape(-1), lin))
        if not len(sel):
            return tests
        pid, xs, ys, lin = pid[sel], xs[sel], ys[sel], lin[sel]
        dxr = dxr[sel] + np.take(ren.ripx.reshape(-1), lin) * 0.008
        dyr = np.minimum(dyr[sel] + np.take(ren.ripy.reshape(-1), lin) * 0.006, -1e-3)
    dd = dxr * dxr + dyr * dyr + 1.0
    n_cap = int((kind == T_CAPSULE).sum())
    n_box = int(isbox.sum())
    c1 = int(np.searchsorted(pid, n_cap))                        # pairs are grouped by primitive
    c2 = int(np.searchsorted(pid, n_cap + n_box))
    tt = np.full(len(pid), 1e9, f32)
    aux = np.zeros(len(pid), f32)                                # axis parameter / box face / inner flag
    # per-primitive constants of the cylinder equation (ray origin is the camera)
    bax, bay, baz = BX - AX, BY - AY, BZ - AZ
    baba = np.maximum(bax * bax + bay * bay + baz * baz, 1e-9)
    baoa = -(bax * AX + bay * AY + baz * AZ)
    oaoa = AX * AX + AY * AY + AZ * AZ
    r2 = reff * reff
    ccc = baba * (oaoa - r2) - baoa * baoa

    def g(a, s):
        return np.take(a, pid[s])
    # ---- capsules: body, else the sphere at the nearer end
    if c1:
        s = slice(0, c1)
        dX, dY, D2 = dxr[s], dyr[s], dd[s]
        bard = g(bax, s) * dX + g(bay, s) * dY + g(baz, s)
        da = g(AX, s) * dX + g(AY, s) * dY + g(AZ, s)
        bb, bo = g(baba, s), g(baoa, s)
        a = np.maximum(bb * D2 - bard * bard, 1e-9)
        b = -bb * da - bo * bard
        h = b * b - a * g(ccc, s)
        tb = (-b - np.sqrt(np.maximum(h, 0.0))) / a
        y = bo + tb * bard
        body = (h >= 0) & (y > 0) & (y < bb)
        end = (y > 0).astype(f32)                                # which end cap
        b2 = -(da + end * bard)
        c2_ = g(oaoa - r2, s) + end * (bb - 2.0 * bo)            # |oa - end * ba|^2 - r^2
        h2 = b2 * b2 - D2 * c2_
        tc = (-b2 - np.sqrt(np.maximum(h2, 0.0))) / D2
        tt[s] = np.where(body, tb, np.where(h2 >= 0, tc, f32(1e9)))
        aux[s] = np.where(body, y / bb, end)                     # position along the axis
    # ---- boxes: slabs in the box frame (boxes only turn about the vertical axis)
    rel = q[:, 7] - f32(ang)
    X1, Z1 = np.sin(rel), np.cos(rel)
    if c2 > c1:
        s = slice(c1, c2)
        dX, dY = dxr[s], dyr[s]
        o1 = -(AX * X1 + AZ * Z1)
        o2 = -(AX * Z1 - AZ * X1)
        d1 = dX * g(X1, s) + g(Z1, s)
        d2 = dX * g(Z1, s) - g(X1, s)
        tn, tf_, face = None, None, None
        for k, (d, o, hh) in enumerate(((d1, g(o1, s), g(q[:, 4], s)), (d2, g(o2, s), g(q[:, 5], s)),
                                        (dY, g(-AY, s), g(q[:, 6], s)))):
            inv = 1.0 / np.where(np.abs(d) < 1e-6, f32(1e-6), d)
            ta, tb = (-hh - o) * inv, (hh - o) * inv
            lo_, hi_ = np.minimum(ta, tb), np.maximum(ta, tb)
            if k == 0:
                tn, tf_, face = lo_, hi_, np.zeros(len(lo_), f32)
            else:
                face = np.where(lo_ > tn, f32(k), face)
                tn, tf_ = np.maximum(tn, lo_), np.minimum(tf_, hi_)
        tt[s] = np.where(tf_ >= tn, tn, f32(1e9))
        aux[s] = face
    # ---- troughs: both roots of the cylinder, keeping the first that is on the kept side
    ux, uy = q[:, 14], q[:, 15]                                  # the cut direction, in camera space
    UX, UZ = uy * f32(dx) - ux * f32(dy), ux * f32(dx) + uy * f32(dy)
    if c2 < len(pid):
        s = slice(c2, len(pid))
        dX, dY, D2 = dxr[s], dyr[s], dd[s]
        au = AX * UX + AY * UY + AZ * UZ
        bard = g(bax, s) * dX + g(bay, s) * dY + g(baz, s)
        da = g(AX, s) * dX + g(AY, s) * dY + g(AZ, s)
        du = g(UX, s) * dX + g(UY, s) * dY + g(UZ, s)
        bb, bo = g(baba, s), g(baoa, s)
        a = np.maximum(bb * D2 - bard * bard, 1e-9)
        b = -bb * da - bo * bard
        h = b * b - a * g(ccc, s)
        sq = np.sqrt(np.maximum(h, 0.0))
        ir = g(q[:, 18] / reff, s)                               # sign / radius
        gau, cut = g(au, s), g(q[:, 17], s)
        best = np.full(len(a), 1e9, f32)
        far = np.zeros(len(a), f32)
        for isfar, sg in ((0.0, -1.0), (1.0, 1.0)):              # near root: the outside of the shell
            tk = (-b + sg * sq) / a
            yk = bo + tk * bard
            good = (h >= 0) & (yk >= 0) & (yk <= bb) & ((tk * du - gau) * ir < cut) & (tk > NEAR)
            take = good & (tk < best)
            best = np.where(take, tk, best)
            far = np.where(take, f32(isfar), far)
        tt[s] = best
        aux[s] = far                                              # 1 = seen from inside the shell
    # ---- nearest hit per pixel: in front of the architecture, or (mirrored) behind the water
    Zf = ren.Z.reshape(-1)
    if mirror:
        dws = yw / dyr                                            # depth at which the ray meets the water
        # (...and in front of the next full wall: nothing is mirrored through a wall)
        tt = np.where((tt > dws) & ((tt - dws) * np.sqrt(dd) < REACH) & (tt < np.take(ren.zwall, xs)), tt, f32(1e9))
    else:
        tt = np.where((tt > NEAR) & (tt < np.take(Zf, lin) - 0.004), tt, f32(1e9))
    zbuf = np.full(H * W, 1e9, f32)
    np.minimum.at(zbuf, lin, tt)
    w = np.flatnonzero((tt <= np.take(zbuf, lin)) & (tt < 1e8))
    if not len(w):
        return tests
    pw, lw, tw, dX, dY, D2, av, xw = pid[w], lin[w], tt[w], dxr[w], dyr[w], dd[w], aux[w], xs[w]
    kw = kind[pw]
    isb, ist = kw == T_BOX, kw == T_TROUGH

    def gw(a):
        return np.take(a, pw)
    # ---- surface normal in camera space
    hx_, hy_, hz_ = tw * dX, tw * dY, tw                          # hit point
    ir = 1.0 / gw(reff)
    hpar = np.where(ist, np.clip((gw(baoa) + tw * (gw(bax) * dX + gw(bay) * dY + gw(baz))) / gw(baba), 0, 1), av)
    nx = (hx_ - gw(AX) - gw(bax) * hpar) * ir
    ny = (hy_ - gw(AY) - gw(bay) * hpar) * ir
    nz = (hz_ - gw(AZ) - gw(baz) * hpar) * ir
    inside = ist & (av > 0.5)
    flip = np.where(inside, f32(-1.0), f32(1.0))
    nx, ny, nz = nx * flip, ny * flip, nz * flip
    if isb.any():
        X1w, Z1w = gw(X1), gw(Z1)
        d1 = dX * X1w + Z1w
        d2 = dX * Z1w - X1w
        f0, f1 = av == 0, av == 1
        sgn = -np.sign(np.where(f0, d1, np.where(f1, d2, dY)))
        nx = np.where(isb, np.where(f0, X1w, np.where(f1, Z1w, f32(0))) * sgn, nx)
        nz = np.where(isb, np.where(f0, Z1w, np.where(f1, -X1w, f32(0))) * sgn, nz)
        ny = np.where(isb, np.where(av == 2, sgn, f32(0)), ny)
    down = -(nx * gw(UX) + ny * gw(UY) + nz * gw(UZ))             # for flumes: -1 at the channel's bottom
    dws = yw / np.minimum(dY, -1e-3)                              # where this ray meets the water plane
    if mirror:
        ny, dY = -ny, -dY                                         # shade the real thing, not its image
    # ---- colour: stripes along the axis, beach-ball gores
    shade = gw(q[:, 8]).astype(np.int64)
    c1i, c2i = gw(q[:, 9]).astype(np.int64), gw(q[:, 10]).astype(np.int64)
    sax = gw(q[:, 13]) + hpar * np.sqrt(gw(baba))                 # arc length along a chain
    fr = sax * gw(q[:, 11])
    stripe = ((fr - np.floor(fr)) < gw(q[:, 12])) & (gw(q[:, 11]) > 0)
    ci = np.where(stripe, c2i, c1i)
    ball = shade == S_BALL
    if ball.any():
        az = np.arctan2(nx, nz) + (_w(ang + 0.25 * t) + 1.3 * gw(q[:, 19]))
        ci = np.where(ball & (np.abs(ny) < 0.93), BALL[(np.floor(az * (3 / math.pi)).astype(np.int64)) % 6], ci)
    night = look["night"]
    pal = OBJ * (np.array(look["wall"], f32) / max(look["wall"]) * 0.5 + 0.5) if not night else OBJ
    cr, cg, cb = np.take(pal[:, 0], ci), np.take(pal[:, 1], ci), np.take(pal[:, 2], ci)
    # ---- light: soft sky from above, a key light, glow from lit water below
    lx, ly, lz = LIGHT
    key = np.maximum(nx * f32(lz * dx - lx * dy) + ny * f32(ly) + nz * f32(lx * dx + lz * dy), 0.0)
    il = 1.0 / np.sqrt(D2)
    ndv = np.abs(nx * dX + ny * dY + nz) * il
    amb = look["amb"] * (0.34 if night else 1.0)
    # the hall is white and bright all round, and slides are translucent fibreglass: undersides
    # stay luminous, form comes from a gentle top-to-bottom ramp and darker silhouette edges
    rim = (1.0 - ndv) ** 2
    lit = (0.74 + 0.16 * ny + 0.16 * key - 0.20 * rim) * amb
    spec = np.maximum(ny * 0.8 + key * 0.5 - 0.66, 0.0) * 0.5 * amb
    R = cr * lit + spec
    G = cg * lit + spec
    B = cb * lit + spec
    wc = look["water"]
    hr, hg, hb_ = look["haze"]
    chrome = shade == S_CHROME
    if chrome.any():
        # a studio sweep: bright from above, a dark band at the horizon, the floor below
        ry = dY * il - 2.0 * (nx * dX + ny * dY + nz) * il * ny  # reflected ray, up component
        env = np.where(ry > 0.10, 0.66 + 0.34 * np.minimum(ry * 1.6, 1.0),
                       np.where(ry > -0.08, 0.22 + 0.3 * (ry + 0.08), 0.56 - 0.25 * ry)) * amb
        # a tube only a few pixels wide cannot show that: it would break into dashes, so it greys out
        env += (0.62 * amb - env) * np.clip(1.45 - gw(reff) * (foc / 2.2) / tw, 0.0, 1.0)
        R = np.where(chrome, env * (0.85 + 0.15 * hr), R)
        G = np.where(chrome, env * (0.9 + 0.1 * hg), G)
        B = np.where(chrome, env * (0.94 + 0.06 * hb_), B)
    leaf = shade == S_LEAF
    if leaf.any():
        lk = (0.46 + 0.34 * np.abs(ny) + 0.3 * key + 0.22 * hpar * (1 - np.abs(ny))) * amb
        R = np.where(leaf, cr * lk, R)
        G = np.where(leaf, cg * lk * 1.05, G)
        B = np.where(leaf, cb * lk, B)
    flume = (shade == S_FLUME) & inside
    wet = None
    if flume.any():
        # inside an open flume: paler shell, and a sheet of water running along the bottom
        # (a deep channel is wet across its floor, a shallow dish along its middle)
        wet = np.clip((-down - np.where(gw(q[:, 17]) < 0, f32(0.80), f32(0.55))) * 5.0, 0.0, 1.0)
        run = np.sin(sax * 9.0 - _w(t * 5.0) + np.sin(sax * 2.3 + down * 6.0) * 2.0) * 0.5 + 0.5
        fo = 0.72 + 0.28 * run * run
        R = np.where(flume, R * 1.12 + (wc[0] * 0.55 + 0.45 * fo - R * 1.12) * wet * 0.85 * amb, R)
        G = np.where(flume, G * 1.12 + (wc[1] * 0.55 + 0.45 * fo - G * 1.12) * wet * 0.85 * amb, G)
        B = np.where(flume, B * 1.12 + (wc[2] * 0.55 + 0.45 * fo - B * 1.12) * wet * 0.85 * amb, B)
    jet = shade == S_JET
    if jet.any():
        # a fountain jet: white water with brighter beads running along the arc
        bead = np.sin(sax * 13.0 - _w(t * 6.5)) * 0.5 + 0.5
        jw = (0.66 + 0.34 * bead * bead) * (0.5 if night else 0.97) * look["amb"]
        R = np.where(jet, wc[0] * 0.25 + (0.75 + 0.2 * night) * jw, R)
        G = np.where(jet, wc[1] * 0.25 + (0.78 + 0.2 * night) * jw, G)
        B = np.where(jet, wc[2] * 0.25 + (0.80 + 0.2 * night) * jw, B)
    # world position of the hit, for the water glow
    wx = px + tw * np.take(ren.rdx, xw)
    wy = py + tw * np.take(ren.rdy, xw)
    gidx = (np.clip(wy, 0, NW - 1).astype(np.int64) * NW + np.clip(wx, 0, NW - 1).astype(np.int64))
    gl = np.take(win.glow, gidx) * look["glow"] * (1.0 - 0.6 * ny) * (1.0 + 0.9 * night)
    R += wc[0] * gl
    G += wc[1] * gl
    B += wc[2] * gl
    # ---- haze, then into the picture: mirror images as strong as the water's reflection there
    fog = 1.0 - np.exp(-tw * look["fog"]) * np.clip((FAR - tw) * 0.25, 0.0, 1.0)
    ink = None
    if ascii_:
        # The glyphs show FORM, not colour: the cell tone already carries the object's colour and the
        # glow of the water under it, so the density follows the shading (sky from above, the key
        # light), thickens toward the silhouette (an outline without strokes) and on highlights, is a
        # little richer on the pastel features than on white fittings, and thins out as the object
        # grows on screen - close up the tone carries it, far away the glyphs keep it legible.
        fm = (lit * (1.0 / amb) - 0.38) * 1.5
        if chrome.any():
            fm = np.where(chrome, env * (1.0 / amb) - 0.1, fm)
        if leaf.any():
            fm = np.where(leaf, lk * (1.0 / amb) - 0.3, fm)
        if jet.any():
            fm = np.where(jet, 0.45 + 0.45 * bead, fm)
        viv = np.take(VIVID, ci)
        big = np.clip((gw(reff) * foc / tw - 5.0) * (1.0 / 15.0), 0.0, 1.0)     # half-width in pixels
        ink = (0.14 + (0.36 + 0.24 * viv) * np.clip(fm, 0.0, 1.0) + 0.1 * viv + 0.2 * rim
               + spec * (1.6 / amb)) * ((1.0 - 0.4 * big) * (1.0 - 0.25 * night))
        ink = np.clip(ink, 0.12, 0.85)
        ink += (look["ink"][1] - ink) * fog
    R += (hr - R) * fog
    G += (hg - G) * fog
    B += (hb_ - B) * fog
    al = gw(alpha)
    if jet.any():
        al = np.where(jet, al * 0.85, al)
    if mirror:
        al = al * np.take(ren.mirr.reshape(-1), lw) * np.clip(1.25 - (tw - dws) * np.sqrt(D2) * (1.25 / REACH), 0, 1)
    else:
        sub = (eye + tw * dY) < WL
        if sub.any():                                             # under water: seen through it
            through = np.exp(np.minimum((dws - tw) * np.sqrt(D2), 0.0) * 1.6)
            al = np.where(sub, al * through * 0.9, al)
            R = np.where(sub, R * 0.75 + wc[0] * 0.2, R)
            G = np.where(sub, G * 0.9 + wc[1] * 0.2, G)
            B = np.where(sub, B * 0.95 + wc[2] * 0.2, B)
    Rf, Gf, Bf = ren.R.reshape(-1), ren.G.reshape(-1), ren.B.reshape(-1)
    r0, g0, b0 = np.take(Rf, lw), np.take(Gf, lw), np.take(Bf, lw)
    Rf[lw] = r0 + (R - r0) * al
    Gf[lw] = g0 + (G - g0) * al
    Bf[lw] = b0 + (B - b0) * al
    if ascii_:
        Af = ren.A.reshape(-1)
        a0 = np.take(Af, lw)
        Af[lw] = a0 + (ink - a0) * al
    if not mirror:
        solid = al > 0.5
        Zf[lw[solid]] = tw[solid]
        ren.obj.reshape(-1)[lw] = True
        if ascii_:
            ren.overt.reshape(-1)[lw] = gw(upright)
        if ascii_ and (wet is not None or jet.any()):
            water = jet if wet is None else (jet | (flume & (wet > 0.5)))
            ren.run.reshape(-1)[lw[water]] = True
    return tests
