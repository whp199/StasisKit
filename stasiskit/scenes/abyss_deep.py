# SPDX-License-Identifier: AGPL-3.0-or-later
"""ABYSSAL TANK - the midnight zone.

Angler       an anglerfish.  The fish itself is black in black water: all that is ever seen of it is
             what its own lure lights.  So it is a point cloud with surface normals, shaded every
             frame from the lure's position (which sways on a stalk, a chain) with the falloff of a
             small lamp: the brow, the gape and the needle teeth stand out, the flank dims away, the
             tail is a rumour.  It hangs in the water, turns slowly (by way of looking straight at
             the viewer), and its lure lights the marine snow that drifts past.
Dumbo        a dumbo octopus: a pale bell of webbed arms under a round mantle, rowing with two
             ear-like fins.  Now and then it closes its web like a medusa, rises, and parachutes.

Both are clouds of light points (see abyss_kit); the angler also paints its dark bulk, and both
paint their eyes.
"""

import math

import numpy as np

from .abyss_kit import BACK, CORE, FRONT, F, TAU, Chains, Cloud, Swimmer, make_lut, profile, rot, smooth
from ..util import Drift

LURE = np.array([0.5, 0.9, 1.0], F)       # the colour of the anglerfish's light
SOFT = 0.8                                # extra bloom for distant animals (as for the jellies)


def _dark_eye(env, img, cl, cx, cy, r, vis, depth, shine):
    """A solid dark eye at (cx, cy), radius r, with a point of light; cl gets its rim."""
    k = int(r + 1.5)
    x0, y0 = int(round(cx)) - k, int(round(cy)) - k
    gx = np.arange(x0, x0 + 2 * k + 1, dtype=F) - F(cx)
    gy = np.arange(y0, y0 + 2 * k + 1, dtype=F) - F(cy)
    alpha = np.clip(r + 0.5 - np.hypot(gy[:, None], gx[None, :]), 0.0, 1.0) * (0.92 * vis)
    env.paint(img, x0, y0, np.zeros(alpha.shape + (3,), F) + env.fog(np.array([0.0, 0.008, 0.02], F), depth), alpha)
    n = int(np.clip(TAU * r / 0.9, 5, 30))
    a = np.arange(n) / n * TAU
    cl.add(cx + (r + 0.2) * np.cos(a), cy + (r + 0.2) * np.sin(a),
           shine[:, None] * np.full(n, 0.05 * vis * TAU * r / n, F), FRONT)
    cl.add(np.array([cx - 0.35 * r]), np.array([cy - 0.35 * r]),
           shine[:, None] * F(0.3 * vis * min(1.0, r / 2.0)), FRONT)


# =============================================================================================
class Angler(Swimmer):
    """An anglerfish.  R: half the height of its body in pixels, more or less (it is about two R long,
    and the lure reaches another R ahead); (x, y): the middle of its body."""

    margin = 3.0
    haunt = (0.34, 0.62)
    HY = ((0.0, 0.3), (0.06, 0.52), (0.2, 0.7), (0.36, 0.76), (0.55, 0.62), (0.75, 0.36), (0.9, 0.17), (1.0, 0.1))
    GAPE = 0.25          # how far back along the body the mouth runs
    ROD = 1.15           # length of the lure's stalk, in R

    def __init__(self, rng, W, H, look, kind="angler", R=18.0, depth=1.0, x=None, y=None, role="lead"):
        self._stage(rng, W, H, R, depth, x, y, role)
        self.kind = kind
        self.right = bool(rng.random() < 0.5)                     # which way it means to look
        self.yaw = -0.4 if self.right else -math.pi + 0.4         # 0 looks right, -pi/2 at the viewer, -pi left
        self._look = Drift(period=float(rng.uniform(18, 30)), seed=int(rng.integers(1 << 30)))
        self._nod = Drift(period=float(rng.uniform(14, 22)), seed=int(rng.integers(1 << 30)))
        self._rod = [Drift(period=float(rng.uniform(6, 11)), seed=int(rng.integers(1 << 30))) for _ in range(2)]
        self.tail_ph, self.glow_ph = float(rng.uniform(0, TAU)), float(rng.uniform(0, TAU))
        self.nod = 0.0
        self.arrived = False                                      # (it glides in, then hangs)
        self.reach = 3.0 * self.R
        self._build()
        self.chain = Chains([self.ROD * self.R / 6.0], 7)
        self.Bs = Chains.basis(7, int(np.clip(self.ROD * self.R / 0.8, 6, 90)))
        self.stiff = (0.42 * (1.0 - np.arange(7) / 7.0) ** 1.2)[None, :]
        self._frame()
        a, d = self._rod_root()
        self.chain.hang(a[None, :], d[None, :])
        self.cost = len(self.px) + self.teeth.shape[0] * 5 + self.rays.shape[0] * 6 + 60

    # ------------------------------------------------------------------ static geometry
    def _build(self):
        """Everything in the fish's own frame: x toward the snout, y up, z toward its left side (the
        viewer's side when it looks right)."""
        R, rng = self.R, self.rng
        Lb = self.Lb = 2.1 * R
        step = 0.85 + 0.3 * min(1.0, max(0.0, (R - 18.0) / 22.0))
        ns = int(np.clip(Lb / step, 8, 170))
        s = (np.arange(ns) + 0.5) / ns
        hy = profile(self.HY, s, soft=0.05) * R
        hz = 0.74 * hy
        cy = R * (0.04 - 0.1 * np.sin(np.pi * s) ** 2)            # the belly sags
        dh = np.gradient(hy) * (ns / Lb)
        self.shape = (s, hy, hz, cy)
        parts = []
        for i in range(ns):
            n = int(max(6, math.ceil(TAU * math.sqrt(0.5 * (hy[i] ** 2 + hz[i] ** 2)) / step)))
            parts.append((np.full(n, i), (np.arange(n) + (0.5 if i % 2 else 0.0)) / n * TAU,
                          np.full(n, TAU * math.sqrt(0.5 * (hy[i] ** 2 + hz[i] ** 2)) / n * (Lb / ns))))
        ri, th, area = (np.concatenate(p) for p in zip(*parts))
        sv, st, ct = s[ri], np.sin(th), np.cos(th)
        lat = np.arcsin(st)                                       # 0 on the flank, + toward the back
        # the mouth: a wide frown.  It crosses the front of the face and runs back and down on both sides;
        # below it the lower jaw juts out
        gape = self.GAPE
        em = 0.1 - 1.2 * np.clip(sv / gape, 0.0, 1.0) ** 0.75
        wid = 0.2 * np.clip(1.0 - sv / gape, 0.0, 1.0) ** 0.35
        inside = np.exp(-((lat - em) / np.maximum(wid, 1e-3)) ** 2) * (sv < gape)
        jaw = smooth(0.0, -0.3, lat - em) * smooth(gape, 0.0, sv)
        self.px = (Lb * (0.5 - sv) + 0.2 * R * jaw).astype(F)
        self.py = (cy[ri] + hy[ri] * st - 0.06 * R * jaw).astype(F)
        self.pz = (hz[ri] * ct).astype(F)
        ny, nz = hz[ri] * st, hy[ri] * ct
        k = np.maximum(np.hypot(ny, nz), 1e-6)
        n = np.stack([dh[ri], ny / k, nz / k])
        self.pn = (n / np.linalg.norm(n, axis=0)).astype(F)
        lip = np.exp(-((np.abs(lat - em) - 1.7 * wid) / np.maximum(0.7 * wid, 1e-3)) ** 2) * (sv < gape)
        self.pa = (area * (0.5 * rng.uniform(0.75, 1.25, len(sv)) * (1.0 - 0.94 * inside) + 0.34 * lip)).astype(F)
        self.bend = (smooth(0.5, 1.0, sv) ** 2).astype(F)
        # teeth: needles from both lips, longest in front, on both sides of the face
        K = int(np.clip(R / 4.5, 3, 7))
        ts = np.sort(np.linspace(0.012, gape * 0.86, K) + rng.uniform(-0.3, 0.3, K) * gape / K)   # (uneven teeth)
        ts = np.clip(ts, 0.008, gape * 0.9)
        roots, tips = [], []
        hy_, hz_, cy_ = (np.interp(ts, s, a) for a in (hy, hz, cy))

        def lip(side, upper):                                     # points along one lip, at the stations ts
            e = 0.1 - 1.2 * (ts / gape) ** 0.75 + upper * 0.2 * (1.0 - ts / gape) ** 0.35
            low = upper < 0
            return np.stack([Lb * (0.5 - ts) + (0.2 * R if low else 0.0) * smooth(gape, 0.0, ts),
                             cy_ + hy_ * np.sin(e) - (0.06 * R if low else 0.0), side * hz_ * np.cos(e)], 1)

        for side in (1.0, -1.0):
            for upper in (1.0, -1.0):                             # every tooth reaches across the gape toward the
                p0, p1 = lip(side, upper), lip(side, -upper)      # other lip, some of them past the middle
                reach = rng.uniform(0.3, 0.95, K) ** 1.3
                reach[rng.integers(0, max(1, K // 2))] = 1.1      # one fang stands out
                out = np.stack([0.06 * R * np.ones(K), 0 * ts, 0.08 * R * side * np.ones(K)], 1)
                roots.append(p0)
                tips.append(p0 + (p1 - p0) * reach[:, None] + out)
        roots, tips = np.concatenate(roots), np.concatenate(tips)
        q = np.linspace(0.0, 1.0, 5)[None, :, None]
        self.teeth = (roots[:, None, :] * (1 - q) + tips[:, None, :] * q).astype(F)          # (teeth, 5, 3)
        self.tooth_w = ((np.linalg.norm(tips - roots, axis=1) / 5.0)[:, None]
                        * (1.0 - 0.6 * q[0, :, 0])[None, :]).astype(F)
        # eyes: small, high on the head
        ey = float(np.interp(0.19, s, cy) + np.interp(0.19, s, hy) * math.sin(0.62))
        self.eye = np.array([Lb * (0.5 - 0.19), ey, float(np.interp(0.19, s, hz)) * math.cos(0.62)])
        self.rod0 = np.array([Lb * (0.5 - 0.09), float(np.interp(0.09, s, cy) + np.interp(0.09, s, hy)) * 0.97, 0.0])
        # fins: fans of rays (root, direction per ray, length), and the direction in which each flutters
        rays, flut, bend = [], [], []

        def fan(root, dirs, lens, wave, sb):
            for r0, d, ln in zip(np.atleast_2d(root) + np.zeros((len(dirs), 3)), dirs, lens):
                d = np.asarray(d, float) / np.linalg.norm(d)
                rays.append(r0[None, :] + np.linspace(0.0, 1.0, 6)[:, None] * d[None, :] * ln)
                flut.append(np.asarray(wave, float))
                bend.append(sb)

        for side in (1.0, -1.0):                                  # pectoral fins: small fans behind the gill
            r0 = [Lb * (0.5 - 0.5), float(np.interp(0.5, s, cy)) - 0.12 * R, side * float(np.interp(0.5, s, hz)) * 0.98]
            fan(r0, [(-0.6, a, 0.75 * side) for a in np.linspace(-0.6, 0.5, 6)], np.full(6, 0.46 * R),
                (0.5, 0.0, 0.6 * side), 0.0)
        ds = np.linspace(0.68, 0.88, 6)                           # dorsal and anal fin, far back
        top = np.stack([Lb * (0.5 - ds), np.interp(ds, s, cy) + np.interp(ds, s, hy), 0 * ds], 1)
        fan(top, [(-0.55, 1.0, 0.0)] * 6, R * np.linspace(0.34, 0.2, 6), (0, 0, 1.0), 0.5)
        ds = np.linspace(0.74, 0.9, 5)
        low = np.stack([Lb * (0.5 - ds), np.interp(ds, s, cy) - np.interp(ds, s, hy), 0 * ds], 1)
        fan(low, [(-0.55, -1.0, 0.0)] * 5, R * np.linspace(0.28, 0.17, 5), (0, 0, 1.0), 0.6)
        ta = np.linspace(-0.62, 0.62, 9)                          # the tail fin
        fan([-0.5 * Lb, float(cy[-1]), 0.0], [(-1.0, a, 0.0) for a in ta], R * (0.62 - 0.2 * np.abs(ta)),
            (0, 0, 1.0), 1.0)
        self.rays = np.array(rays).astype(F)                      # (rays, 6, 3)
        self.flut = np.array(flut).astype(F)
        self.ray_bend = np.array(bend).astype(F)
        self.ray_ph = rng.uniform(0, TAU, len(rays)).astype(F)
        self.ray_w = ((np.linalg.norm(self.rays[:, -1] - self.rays[:, 0], axis=1) / 6.0)[:, None]
                      * (1.0 - 0.5 * np.linspace(0, 1, 6))[None, :]).astype(F)
        self.esca = np.concatenate([np.stack([np.cos(a_), np.sin(a_)]) * 0.075 * R
                                    for a_ in [np.arange(7) / 7.0 * TAU]] + [np.zeros((2, 1))], axis=1)

    # ------------------------------------------------------------------ pose
    def _frame(self):
        """The fish's frame in view space: rows of V take (x, y, z) of the fish to screen right, up and
        toward the viewer.  It nods a little."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        cn, sn = math.cos(self.nod), math.sin(self.nod)
        yaw = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        nod = np.array([[cn, -sn, 0.0], [sn, cn, 0.0], [0.0, 0.0, 1.0]])
        self.V = (yaw @ nod).astype(F)

    def _rod_root(self):
        """Where the stalk of the lure leaves the brow (x right, y DOWN, z to the viewer) and which way."""
        V = self.V.astype(float)
        p = V @ self.rod0
        sway = np.array([0.62, 0.8 + 0.2 * self._rod[0].value(), 0.35 * self._rod[1].value()])
        d = V @ (sway / np.linalg.norm(sway))
        return np.array([self.x + p[0], self.y - p[1], p[2]]), np.array([d[0], -d[1], d[2]])

    # ------------------------------------------------------------------ simulation
    def update(self, dt, t, env):
        self.env, self.t = env, t
        R = self.R
        # it hangs in the water and barely swims: a slow drift to where it means to be
        tx, ty = self.target
        dx, dy = tx - self.x, ty - self.y
        dist = math.hypot(dx, dy) + 1e-6
        # a newcomer glides in from the dark with some purpose; once the whole fish is in view it barely swims
        self.arrived = self.arrived or (R < self.x < self.W - R and 0.8 * R < self.y < self.H - 0.8 * R)
        sp = (0.16 if self.leaving else 0.05 if self.arrived else 0.14) * R * min(1.0, dist / R)
        k = 1.0 - math.exp(-dt / 4.0)
        self.vx += (dx / dist * sp - self.vx) * k
        self.vy += (dy / dist * sp - self.vy) * k
        self.x += self.vx * dt
        self.y += (self.vy + 0.02 * R * math.sin(0.31 * t + self.tail_ph)) * dt
        # it faces the way it drifts, a little toward the viewer; when it turns, it turns by way of the viewer
        if abs(dx) > 1.6 * R:
            self.right = dx > 0
        want = (-0.42 if self.right else -math.pi + 0.42) + 0.3 * self._look.step(dt)
        self.yaw += max(-0.11 * dt, min(0.11 * dt, want - self.yaw))
        self.nod = 0.12 * self._nod.step(dt)
        for d in self._rod:
            d.step(dt)
        self._frame()
        self._route(dt, env, self.reach)
        # the lure: a stalk that holds an arc and sways, with a light at its end
        a, d = self._rod_root()
        P = self.chain.P
        fx, fy, fz = env.flow(P[..., 0], P[..., 1], P[..., 2]) if env is not None else (0.0, 0.0, 0.0)
        flow = np.empty_like(P)
        flow[..., 0], flow[..., 1], flow[..., 2] = 1.5 * fx, 1.5 * fy + 0.3 * R, 1.5 * fz      # (the lure hangs)
        self.chain.step(a[None, :], flow, dt, root=d[None, :], stiff=self.stiff)
        self.pulse = 0.74 + 0.26 * math.sin(0.5 * t + self.glow_ph) * math.sin(0.19 * t + 1.0)
        lx, ly, _ = P[0, -1]
        if env is not None:
            env.lamp(lx, ly, 1.25 * R, LURE * (0.75 * self.pulse * self.depth))
        self.lure_xy = (lx, ly)

    def leave(self):
        """Drift off the way it is looking."""
        self.leaving = True
        self.target = (self.x + (4.0 if self.right else -4.0) * (self.W + self.H), self.y - 0.1 * self.H)

    def settle(self, env, steps=20):
        x, y, tm = self.x, self.y, (self.dwell, self.retarget)
        for _ in range(steps):
            self.update(0.1, self.t, env)
            self.x, self.y = x, y
        self.vx = self.vy = 0.0
        self.dwell, self.retarget = tm

    # ------------------------------------------------------------------ render
    def _lit(self, P, n, lure):
        """Light of the lure on points P (3, k) with normals n (3, k), or without (thin things): Lambert's
        law and the falloff of a small lamp."""
        d = lure[:, None] - P
        d2 = (d * d).sum(0)
        fall = 1.0 / (1.0 + d2 / (1.0 * self.R) ** 2)
        if n is None:
            return 0.65 * fall
        return np.clip((n * d).sum(0), 0.0, None) / np.sqrt(d2 + 1e-6) * fall

    def draw(self, img, glow, t):
        env, R, V = self.env, self.R, self.V
        if env is None:
            return
        ink = env.ink is not None
        x0, y0 = self.x, self.y
        col = env.fog(LURE, self.depth)
        tail = 0.13 * R * math.sin(0.9 * t + self.tail_ph)
        # its bulk hides what is behind it: a dark shape, softer than the fish
        a = 0.5 * self.Lb * abs(math.cos(self.yaw)) + 0.6 * R * abs(math.sin(self.yaw)) + 1.0
        b = 0.76 * R
        k = int(a) + 2
        kx0, ky0 = int(round(x0)) - k, int(round(y0 + 0.08 * R)) - int(b) - 2
        gx = (np.arange(kx0, kx0 + 2 * k + 1, dtype=F) - F(x0)) / F(a)
        gy = (np.arange(ky0, ky0 + 2 * int(b) + 5, dtype=F) - F(y0 + 0.08 * R)) / F(b)
        alpha = np.clip((1.0 - gx[None, :] ** 2 - gy[:, None] ** 2) * 2.5, 0.0, 0.9)
        env.paint(img, kx0, ky0, np.zeros(alpha.shape + (3,), F) + np.array([0.0, 0.003, 0.008], F), alpha)
        # the lure, in the fish's view space (y up)
        tipx, tipy, tipz = self.chain.P[0, -1]
        lure = np.array([tipx - x0, -(tipy - y0), tipz], F)
        power = 2.0 * self.pulse
        cl = Cloud()
        # ---- body: every point that faces the viewer, lit from the lure
        Pz = self.pz + tail * self.bend
        P = np.stack([V[0, 0] * self.px + V[0, 1] * self.py + V[0, 2] * Pz,
                      V[1, 0] * self.px + V[1, 1] * self.py + V[1, 2] * Pz,
                      V[2, 0] * self.px + V[2, 1] * self.py + V[2, 2] * Pz])
        n = V @ self.pn
        see = np.clip(n[2], 0.0, 1.0)
        b = self.pa * see * (power * self._lit(P, n, lure)        # (and a breath of light on its back, so that
                             + 0.035 * (1.0 - see) * np.clip(n[1] + 0.5, 0.0, 1.0) + 0.006)   # it is just there)
        # the faintest rim where the body turns away, brightest along the back: its silhouette against the dark.
        # In ASCII it is drawn as an outline, without which the fish is only a brow, a hatch of teeth and a lure
        rim = self.pa * np.exp(-((n[2] - 0.05) / 0.18) ** 2) * np.clip(0.35 + 0.65 * n[1], 0.0, 1.0) \
            * (0.05 if ink else 0.015)
        b = b + rim
        sx_, sy_ = x0 + P[0], y0 - P[1]
        cl.add(sx_, sy_, col[:, None] * b, CORE)
        if ink:
            e = np.flatnonzero(rim > 0.2 * float(rim.max(initial=0.0)))
            env.stroke(sx_[e], sy_[e], n[1, e], n[0, e], rim[e] * 6.0)
        # ---- teeth: glass needles; they catch the light whichever way they face
        T = np.einsum("ij,tkj->itk", V, self.teeth)               # (3, teeth, 5)
        front = (T[2, :, 0] > -0.15 * R)[:, None]
        tb = self.tooth_w * (1.0 * power * self._lit(T.reshape(3, -1), None, lure).reshape(T.shape[1:])) * front
        cl.add(x0 + T[0], y0 - T[1], (env.fog(np.array([0.9, 1.0, 0.95], F), self.depth))[:, None] * tb.ravel(), FRONT)
        if ink:
            dx, dy = T[0, :, -1] - T[0, :, 0], -(T[1, :, -1] - T[1, :, 0])
            env.stroke(x0 + T[0], y0 - T[1], dx[:, None] + 0 * T[0], dy[:, None] + 0 * T[0], tb * 2.5)
        # ---- fins: fans of rays that flutter; the tail sweeps slowly
        wv = np.sin(1.7 * t + self.ray_ph)[:, None, None] * (np.linspace(0, 1, 6) ** 1.5)[None, :, None] * (0.1 * R)
        Rl = self.rays + self.flut[:, None, :] * wv
        Rl[..., 2] += tail * self.ray_bend[:, None]
        Rv = np.einsum("ij,tkj->itk", V, Rl)
        rb = self.ray_w * (0.55 * power * self._lit(Rv.reshape(3, -1), None, lure).reshape(Rv.shape[1:]) + 0.012) \
            * (Rv[2, :, :1] > -0.2 * R)                           # (the fin on the far flank is behind the fish)
        rx, ry = x0 + Rv[0], y0 - Rv[1]
        if ink:
            rx, ry = env.crisp(rx, ry)
            env.stroke(rx, ry, np.gradient(rx, axis=1), np.gradient(ry, axis=1), rb, fine=True)
        cl.add(rx, ry, col[:, None] * rb.ravel(), CORE)
        # ---- the stalk and the lure itself
        S = self.Bs @ self.chain.P[0]
        m = len(S)
        sb = (self.ROD * R / m) * (0.04 + 0.3 * np.linspace(0, 1, m) ** 3) * power
        sx, sy = (S[:, 0], S[:, 1])
        if ink:
            sx, sy = env.crisp(sx, sy)
            env.stroke(sx, sy, np.gradient(sx), np.gradient(sy), sb, fine=True)
        cl.add(sx, sy, col[:, None] * sb.astype(F), FRONT)
        eb = np.append(np.full(7, 0.2), 1.6) * power * min(1.0, R / 10.0)
        cl.add(tipx + self.esca[0], tipy + self.esca[1], env.fog(np.array([0.7, 1.0, 1.0], F), self.depth)[:, None]
               * eb.astype(F), FRONT)
        if ink:
            env.bead(np.array([tipx]), np.array([tipy]), np.array([1.5 * power]))
        cl.flush(img, glow, env, veil=(0.0, 0.0, 0.0), bloom=0.55 + SOFT * (1.0 - self.depth))
        env.halo(img, tipx, tipy, 0.55 * R, col * (0.055 * power))
        # ---- the eyes: beads that throw the lure's light back
        ec = Cloud()
        for side in (1.0, -1.0):
            e = V.astype(float) @ (self.eye * np.array([1.0, 1.0, side]))
            if e[2] > 0.1 * R:
                g = float(self._lit(np.asarray(e, F)[:, None], None, lure)[0])
                ec.add(np.array([x0 + e[0]]), np.array([y0 - e[1]]),
                       col[:, None] * F((0.4 + 2.0 * g) * power * min(1.0, R / 12.0)), FRONT)
                if ink:
                    env.bead(np.array([x0 + e[0]]), np.array([y0 - e[1]]), np.array([0.6 + g]))
        ec.flush(img, glow, env, bloom=0.6)


# =============================================================================================
DUMBO = make_lut([(0.00, (1.00, 0.70, 0.55)), (0.25, (1.00, 0.55, 0.52)), (0.50, (0.96, 0.78, 0.86)),
                  (0.75, (0.80, 0.76, 1.00)), (0.90, (1.00, 0.86, 0.66))])


class Dumbo(Swimmer):
    """A dumbo octopus.  R: the radius of its web in pixels (it is about one and a half R tall);
    (x, y): its centre, at the neck."""

    margin = 2.2
    haunt = (0.2, 0.62)
    # the meridian from the top of the mantle (0) over the neck (0.45) to the edge of the web (1), then the
    # free arm tips, which curl outward: radius and height in units of R
    T = (0.0, 0.08, 0.2, 0.32, 0.42, 0.5, 0.62, 0.78, 0.9, 1.0, 1.12)
    RR = (0.0, 0.34, 0.56, 0.62, 0.56, 0.6, 0.78, 0.98, 1.06, 1.0, 1.1)
    YY = (1.0, 0.96, 0.8, 0.58, 0.38, 0.24, 0.1, -0.12, -0.34, -0.52, -0.5)

    def __init__(self, rng, W, H, look, kind="dumbo", R=12.0, depth=0.65, x=None, y=None, role="hero"):
        self._stage(rng, W, H, R, depth, x, y, role)
        self.kind = kind
        self.hue = float(rng.uniform(0, 1))
        self.tilt = 0.0
        self.spin = float(rng.uniform(0, TAU))
        self.spin_rate = float(rng.choice((-1, 1)) * rng.uniform(0.03, 0.06))
        self._pitch = Drift(period=float(rng.uniform(14, 24)), seed=int(rng.integers(1 << 30)))
        self._wob = Drift(period=float(rng.uniform(7, 11)), seed=int(rng.integers(1 << 30)))
        self.side = 1.0 if rng.random() < 0.6 else -1.0           # seen a little from above, or from below
        self.period = float(rng.uniform(2.4, 3.1)) * (0.6 + 0.4 * min(1.0, self.R / (0.14 * H)))
        self.fph = float(rng.uniform(0, TAU))                     # phase of the fin stroke
        self.effort = 0.4
        self.close, self.pulse_t, self.pulse_in = 0.0, 99.0, float(rng.uniform(20, 60))
        self._build()
        self._view(0.0)
        self._pose()
        self.reach = 1.9 * self.R
        self.cost = len(self.pc) + len(self.fa)

    def _build(self):
        R, rng = self.R, self.rng
        step = 0.82 + 0.3 * min(1.0, max(0.0, (R - 18.0) / 22.0))
        t_end = self.T[-1]
        nt = int(np.clip(3.0 * R / step, 8, 150))
        t = (np.arange(nt) + 0.5) / nt * t_end
        r0 = profile(list(zip(self.T, self.RR)), t, soft=0.04) * R
        y0 = profile(list(zip(self.T, self.YY)), t, soft=0.04) * R
        dr, dy = np.gradient(r0), np.gradient(y0)
        k = np.maximum(np.hypot(dr, dy), 1e-6)
        self.r0, self.y0 = r0, y0
        self.web = smooth(0.5, 1.0, t)
        parts = []
        for i in range(nt):
            n = int(max(6, math.ceil(TAU * r0[i] / step)))
            parts.append((np.full(n, i), (np.arange(n) + (0.5 if i % 2 else 0.0)) / n * TAU,
                          np.full(n, TAU * max(r0[i], 0.3) / n * float(k[i]))))
        ri, th, area = (np.concatenate(p) for p in zip(*parts))
        tv = t[ri]
        arm = (0.5 + 0.5 * np.cos(8.0 * th)) ** 6                 # eight arms run down the web as ridges
        edge = 1.0 - 0.09 * (1.0 - arm)                           # between them the web is cut in a scallop
        keep = (tv <= edge) | ((tv > 1.0) & (arm > 0.55))         # past the web only the arm tips go on
        ri, th, area, tv, arm, edge = (a[keep] for a in (ri, th, area, tv, arm, edge))
        rim = np.exp(-((edge - tv) / (1.5 * t_end / nt)) ** 2) * (tv <= 1.0)
        on = smooth(0.4, 0.56, tv)
        b = 0.05 * (1.0 + 1.3 * smooth(0.45, 0.0, tv)) * rng.uniform(0.8, 1.2, len(tv)) + 0.26 * arm * on \
            + 0.3 * rim + 0.2 * (tv > 1.0)
        self.pri = ri.astype(np.intp)
        self.pc, self.ps = np.cos(th).astype(F), np.sin(th).astype(F)
        self.pnr, self.pny = (-dy / k)[ri].astype(F), (dr / k)[ri].astype(F)     # outward normal: radial, axial part
        self.pb = (b * area).astype(F)
        self.ph = ((0.04 + 0.18 * tv + 0.1 * arm * on) * 256.0).astype(F)
        self.rim_i = np.flatnonzero(rim > 0.5)
        self.arm_i = np.flatnonzero((arm > 0.9) & (tv > 0.5))
        # the two fins: paddles on the sides of the mantle (a outward along the fin, b across it)
        na, nb = int(np.clip(0.85 * R / 0.9, 3, 60)), int(np.clip(0.75 * R / 0.9, 3, 50)) | 1
        A, B = (g.ravel() for g in np.meshgrid((np.arange(na) + 1.0) / na, np.linspace(-1.0, 1.0, nb), indexing="ij"))
        self.fa, self.fb = A, B
        self.fwid = 0.36 * R * np.sin(np.pi * np.clip(A, 0.0, 1.0) ** 0.7) ** 0.6 + 0.1 * R * (1.0 - A)
        tip, flank = A > 1.0 - 0.6 / na, np.abs(B) > 1.0 - 1.2 / nb
        self.fw = (0.05 * (0.85 * R / na) * (2.0 * self.fwid / nb) * (1.0 + 3.5 * (tip | flank))).astype(F)
        self.f_tip, self.f_flank = np.tile(tip, 2), np.tile(flank & ~tip, 2)
        self.f_at = np.array([0.56 * R, 0.66 * R])                # where a fin leaves the mantle: off the axis, up

    def _view(self, dt):
        self.pitch = self.side * (0.2 + 0.16 * (1.0 + self._pitch.step(dt)))
        self.spin += self.spin_rate * dt
        self.M = rot(self.tilt, self.pitch, self.spin)

    def _pose(self):
        """Meridian tables for now: the web closes (and reaches down) when the animal pulses."""
        c = self.close
        self.mr = (self.r0 * (1.0 - 0.4 * c * self.web)).astype(F)
        self.my = (self.y0 - 0.3 * self.R * c * self.web).astype(F)

    def update(self, dt, t, env):
        self.env, self.t = env, t
        R = self.R
        # the fins row: a slow stroke, down faster than up; each down-stroke lifts the animal a little
        self.fph = (self.fph + dt * TAU / (self.period * (1.3 - 0.5 * self.effort))) % TAU
        stroke = max(0.0, math.sin(self.fph)) ** 2
        # now and then it closes its web like a medusa, shoots up a little, and opens it to parachute
        self.pulse_in -= dt
        if self.pulse_in <= 0.0:
            self.pulse_in, self.pulse_t = float(self.rng.uniform(35, 80)), 0.0
        self.pulse_t += dt
        a = self.pulse_t
        shut = math.sin(math.pi * min(a / 2.6, 1.0)) ** 2 if a < 2.6 else 0.06 * (1.0 + math.sin(0.8 * t))
        self.close += (shut - self.close) * (1.0 - math.exp(-dt / 0.5))
        jet = max(0.0, shut - self.close) * 3.0
        M = self.M
        ax, ay = float(M[0, 1]), float(M[1, 1])
        cur = env.drift if env is not None else 0.0
        acc = R * (0.34 * stroke * self.effort + 0.9 * jet)
        self.vx += (1.5 * ax * acc - 0.9 * (self.vx - 0.35 * cur)) * dt
        self.vy += (ay * acc - 0.9 * self.vy + 0.05 * R) * dt
        self.x += self.vx * dt
        self.y += self.vy * dt
        tx, ty = self.target
        want = 0.5 * math.tanh((tx - self.x) / (2.5 * R)) + 0.08 * self._wob.step(dt)
        self.tilt += (want - self.tilt) * (1.0 - math.exp(-dt / 4.0))
        eff = min(1.0, max(0.12, 0.35 + (self.y - ty) / (2.5 * R)))
        self.effort += (eff - self.effort) * (1.0 - math.exp(-dt / 2.5))
        self._view(dt)
        self._pose()
        self._route(dt, env, self.reach)

    def flash(self):
        """Debug hook: close the web and pulse now."""
        self.pulse_in = 0.0

    def draw(self, img, glow, t):
        env, M, R = self.env, self.M, self.R
        lut = DUMBO if env is None else env.fog(DUMBO, self.depth, axis=0)
        ink = env is not None and env.ink is not None
        hs = self.hue * 256.0
        cl = Cloud()
        # ---- mantle, web and arms: one surface of revolution
        c, s = self.pc, self.ps
        rr, yy = self.mr[self.pri], self.my[self.pri]
        ex, ey = M[0, 0] * c + M[0, 2] * s, M[1, 0] * c + M[1, 2] * s
        X = rr * ex + (M[0, 1] * yy + self.x)
        Y = rr * ey + (M[1, 1] * yy + self.y)
        nz = self.pnr * (M[2, 0] * c + M[2, 2] * s) + self.pny * M[2, 1]
        front = nz > 0
        b = self.pb * (np.abs(nz) + 0.08) ** 0.3 * np.where(front, F(1.0), F(0.45))
        cl.add(X, Y, lut[:, (self.ph + F(hs)).astype(np.intp) & 255] * b, np.where(front, FRONT, BACK))
        if ink:
            e = self.rim_i
            env.stroke(X[e], Y[e], M[0, 2] * c[e] - M[0, 0] * s[e], M[1, 2] * c[e] - M[1, 0] * s[e], b[e])
            e = np.flatnonzero(np.abs(nz) < 0.3)              # the outline runs across the projected normal
            env.stroke(X[e], Y[e], -(self.pnr[e] * ey[e] + self.pny[e] * M[1, 1]),
                       self.pnr[e] * ex[e] + self.pny[e] * M[0, 1], b[e] * 1.5)
        # ---- the fins: each swings about its root, the tip a little behind the root
        ang = 0.15 + 0.75 * np.sin(self.fph - 1.0 * self.fa) * (0.45 + 0.55 * self.effort)
        fx, fy, rx, ry, face = [], [], [], [], []
        for side in (1.0, -1.0):
            lx = side * (self.f_at[0] + self.fa * (0.85 * R) * np.cos(ang))
            ly = self.f_at[1] + self.fa * (0.85 * R) * np.sin(ang)
            lz = self.fb * self.fwid
            fx.append(M[0, 0] * lx + M[0, 1] * ly + M[0, 2] * lz + self.x)
            fy.append(M[1, 0] * lx + M[1, 1] * ly + M[1, 2] * lz + self.y)
            rx.append(np.full(len(lx), M[0, 0] * side * self.f_at[0] + M[0, 1] * self.f_at[1] + self.x))
            ry.append(np.full(len(lx), M[1, 0] * side * self.f_at[0] + M[1, 1] * self.f_at[1] + self.y))
            # how squarely the paddle faces the viewer (its normal is (sin a, -side cos a, 0) in the body): seen
            # edge-on, all its light would fall on one line and the fin would turn into a bright stick
            face.append(np.abs(M[2, 0] * np.sin(ang) - side * M[2, 1] * np.cos(ang)))
        fx, fy, rx, ry, face = (np.concatenate(a) for a in (fx, fy, rx, ry, face))
        fw = np.concatenate([self.fw, self.fw]) * (0.2 + 0.8 * face).astype(F)
        cl.add(fx, fy, lut[:, [int(0.3 * 256 + hs) & 255]] * fw, CORE)
        if ink:                                               # a paddle's sides run out from its root, its
            e = self.f_flank                                  # tip runs across
            env.stroke(fx[e], fy[e], fx[e] - rx[e], fy[e] - ry[e], fw[e])
            e = self.f_tip
            env.stroke(fx[e], fy[e], -(fy[e] - ry[e]), fx[e] - rx[e], fw[e])
        cl.flush(img, glow, env, veil=(0.0, 1.2, 1.6), bloom=0.4 + SOFT * (1.0 - self.depth), lit=0.3)
        # ---- eyes: on the front of the neck
        if env is not None:
            ec = Cloud()
            shine = lut[:, int(0.5 * 256 + hs) & 255]
            for side in (1.0, -1.0):
                lx, ly, lz = side * 0.33 * R, 0.3 * R, 0.5 * R
                zv = M[2, 0] * lx + M[2, 1] * ly + M[2, 2] * lz
                vis = float(smooth(-0.1 * R, 0.2 * R, zv))
                if vis > 0.03:
                    _dark_eye(env, img, ec, M[0, 0] * lx + M[0, 1] * ly + M[0, 2] * lz + self.x,
                              M[1, 0] * lx + M[1, 1] * ly + M[1, 2] * lz + self.y, max(0.11 * R, 0.8), vis,
                              self.depth, shine)
            ec.flush(img, glow, env, bloom=0.4)


# kind -> class, for the scene's CREATURES table
KINDS = dict(angler=Angler, dumbo=Dumbo)
