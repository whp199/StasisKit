# SPDX-License-Identifier: AGPL-3.0-or-later
"""ABYSSAL TANK - the jellyfish's drifting relatives.

Comb          a ctenophore: a glassy egg with eight comb rows of travelling rainbow light and two
              feathered fishing lines.  It glides; it does not pulse.
Siphonophore  a rare visitor: a long colonial chain that crosses the tank trailing a curtain of
              fine lines, lights running down its stem.
Smack         the far background: many tiny jellies simulated and drawn as one batch of arrays.

Like the medusae in abyss_jelly.py, all three are clouds of light points (see abyss_kit).
"""

import math

import numpy as np

from .abyss_jelly import LUTS, SOFT
from .abyss_kit import BACK, CORE, FRONT, F, TAU, Chains, Cloud, Creature, Swimmer, pulse, rot
from ..util import Drift


# =============================================================================================
class Comb(Swimmer):
    """A comb jelly (ctenophore): a glassy egg with eight meridional comb rows whose beating plates
    scatter travelling rainbows, and two long fishing lines feathered with side branches.  It has
    no bell to pulse: it glides wherever its mouth points."""

    def __init__(self, rng, W, H, look, kind="comb", R=14.0, depth=1.0, x=None, y=None, role="hero"):
        self._stage(rng, W, H, R, depth, x, y, role)
        self.kind = kind
        self.a, self.b = 0.95 * self.R, 0.63 * self.R          # half length (along the axis) and half width
        self.head = float(rng.uniform(-0.5, 0.5))              # heading: 0 = up, clockwise positive
        self.spin = float(rng.uniform(0, TAU))
        self.spin_rate = float(rng.choice((-1, 1)) * rng.uniform(0.05, 0.11))
        self._pitch = Drift(period=float(rng.uniform(12, 20)), seed=int(rng.integers(1 << 30)))
        self._wob = Drift(period=float(rng.uniform(7, 12)), seed=int(rng.integers(1 << 30)))
        self.speed = float(rng.uniform(0.09, 0.14)) * self.R
        self.lut, self.rain = LUTS["crystal"], LUTS["rainbow"]
        self.hue = float(rng.uniform(0, 1))
        a, b, R = self.a, self.b, self.R
        # shell: rings along the axis v = -1 (rear) .. +1 (mouth); an egg, a little fuller at the rear
        nv = int(np.clip(2 * a / 0.85, 8, 120))
        v = (np.arange(nv) + 0.5) / nv * 2 - 1
        prof = lambda q: b * np.sqrt(np.clip(1 - q * q, 0, 1)) * (1 - 0.13 * q)
        rv = prof(v)
        slope = (prof(v + 1e-3) - prof(v - 1e-3)) / (2e-3 * a)   # dr/dy
        nrm = np.hypot(1.0, slope)
        parts = []
        for i in range(nv):
            n = int(max(5, math.ceil(TAU * rv[i] / 0.85)))
            parts.append((np.full(n, i), (np.arange(n) + (0.5 if i % 2 else 0.0)) / n * TAU,
                          np.full(n, TAU * rv[i] / n * (2 * a / nv) * nrm[i])))
        ri, th, area = (np.concatenate(q) for q in zip(*parts))
        self.sc, self.ss = np.cos(th).astype(F), np.sin(th).astype(F)
        self.sr, self.sy = rv[ri].astype(F), (v[ri] * a).astype(F)
        self.snr, self.sny = (1.0 / nrm)[ri].astype(F), (-slope / nrm)[ri].astype(F)
        self.sb = (0.03 * area).astype(F)
        self.sh = ((0.05 + 0.1 * (v[ri] * 0.5 + 0.5)) * 256).astype(F)
        # eight comb rows: two close lines of points along each meridian
        m = int(np.clip(1.7 * a / 0.6, 8, 260))
        cv = np.linspace(-0.86, 0.86, m)
        rows = np.arange(8) / 8 * TAU + 0.2
        cth = (rows[:, None, None] + np.array([-1.0, 1.0])[None, None, :] * (0.55 / max(b, 2.0))
               + 0 * cv[None, :, None]).reshape(-1)
        cvv = np.broadcast_to(cv[None, :, None], (8, m, 2)).reshape(-1)
        self.cc, self.cs = np.cos(cth).astype(F), np.sin(cth).astype(F)
        self.cr, self.cy = prof(cvv).astype(F), (cvv * a).astype(F)
        sl = (prof(cvv + 1e-3) - prof(cvv - 1e-3)) / (2e-3 * a)
        self.cnr, self.cny = (1.0 / np.hypot(1.0, sl)).astype(F), (-sl / np.hypot(1.0, sl)).astype(F)
        self.cv = cvv.astype(F)
        self.crow = np.repeat(np.arange(8), m * 2)
        self.cw = F(1.7 * a / m * 0.5)
        self.cph = rng.uniform(0, 1, 8)
        # gut: a faint line down the axis, a bright statocyst at the rear pole, two tentacle bulbs
        g = np.linspace(-0.55, 0.8, max(6, int(a)))
        self.gy = np.concatenate([g * a, [-0.97 * a, -0.25 * a, -0.25 * a]])
        self.gx = np.concatenate([0 * g, [0.0, 0.42 * b, -0.42 * b]])
        self.gb = np.concatenate([np.full(len(g), 0.135 * a / len(g)), [0.9, 0.55, 0.55]]) * min(1.0, R / 9.0)
        # two fishing lines with side branches
        tl = rng.uniform(3.6, 5.2, 2) * R
        n = self.nn = int(np.clip(tl.max() / 5.0, 5, 16))
        self.chains = Chains(tl / (n - 1), n)
        self.reach = a + float(tl.max()) + 0.8 * R
        mt = int(np.clip(tl.max() / 0.8, 6, 400))
        self.Bt = Chains.basis(n, mt)
        self.tu = np.linspace(0, 1, mt)
        self.tw = (tl / mt)[:, None]
        kb = np.arange(2, mt, max(3, int(round(5.0 + R / 5.0))))           # samples that carry a side branch
        self.kb = kb
        self.bj = np.linspace(0.08, 1.0, int(np.clip(0.6 * R / 0.9, 3, 22)))
        # the branches are longest mid-way down the line, and every one a little different
        self.blen = 0.6 * R * np.sin(np.pi * np.clip(self.tu[kb] * 1.1, 0, 1)) ** 0.6 * rng.uniform(0.6, 1.2, len(kb))
        self.bph = rng.uniform(0, TAU, (2, len(kb)))
        self._orient(0.0)
        self.A = self._anchors()
        self.chains.drape(self.A, rng, sway=0.2)
        self.cost = len(self.sb) + len(self.cv) + 2 * mt + 2 * len(kb) * len(self.bj)

    def _orient(self, dt):
        self.pitch = 0.5 * self._pitch.step(dt)
        self.spin += self.spin_rate * dt
        self.M = rot(self.head, self.pitch, self.spin)

    def _anchors(self):
        M = self.M
        loc = np.array([[0.5 * self.b, -0.55 * self.a, 0.0], [-0.5 * self.b, -0.55 * self.a, 0.0]])
        return loc @ M.T + np.array([self.x, self.y, 0.0])

    def update(self, dt, t, env):
        self.env, self.t = env, t
        tx, ty = self.target
        want = math.atan2(tx - self.x, -(ty - self.y))
        d = (want - self.head + math.pi) % TAU - math.pi
        self.head += (max(-1.0, min(1.0, d)) * 0.09 + 0.05 * self._wob.step(dt)) * dt
        self._orient(dt)
        M = self.M
        cur = env.drift if env is not None else 0.0
        k = 1 - math.exp(-dt / 2.0)
        self.vx += (M[0, 1] * self.speed + cur * 0.35 - self.vx) * k
        self.vy += (M[1, 1] * self.speed - self.vy) * k
        self.x += self.vx * dt
        self.y += self.vy * dt
        self._route(dt, env, self.reach)
        A = self._anchors()
        P = self.chains.P
        fx, fy, fz = env.flow(P[..., 0], P[..., 1], P[..., 2]) if env is not None else (0.0, 0.0, 0.0)
        flow = np.empty_like(P)
        flow[..., 0], flow[..., 1], flow[..., 2] = fx, fy + 0.1 * self.R, fz
        self.chains.step(A, flow, dt, root=np.tile(-M[:, 1], (2, 1)))
        self.A = A

    def leave(self):
        """Glide straight on and out through whichever edge is ahead."""
        self.leaving = True
        far = 4.0 * (self.W + self.H)
        self.target = (self.x + float(self.M[0, 1]) * far, self.y + float(self.M[1, 1]) * far)

    def settle(self, env, steps=10):
        """Let the fishing lines take their set before the animal is first seen."""
        x, y, tm = self.x, self.y, (self.dwell, self.retarget)
        for _ in range(steps):
            self.update(0.1, self.t, env)
            self.x, self.y = x, y
        self.vx = self.vy = 0.0
        self.dwell, self.retarget = tm

    def draw(self, img, glow, t):
        env, M = self.env, self.M
        cl = Cloud()
        lut, rain = self.lut, self.rain
        ink = env is not None and env.ink is not None
        if env is not None:
            lut, rain = env.fog(lut, self.depth, axis=0), env.fog(rain, self.depth, axis=0)
        # glassy shell
        c, s = self.sc, self.ss
        X = self.sr * (M[0, 0] * c + M[0, 2] * s) + (M[0, 1] * self.sy + self.x)
        Y = self.sr * (M[1, 0] * c + M[1, 2] * s) + (M[1, 1] * self.sy + self.y)
        nz = self.snr * (M[2, 0] * c + M[2, 2] * s) + self.sny * M[2, 1]
        front = nz > 0
        b = self.sb * np.sqrt(np.abs(nz) + 0.05) * np.where(front, F(1.0), F(0.55))
        idx = (self.sh + self.hue * 256.0).astype(np.intp) & 255
        cl.add(X, Y, lut[:, idx] * b, np.where(front, FRONT, BACK))
        if ink:
            e = np.flatnonzero(np.abs(nz) < 0.3)
            nx = self.snr[e] * (M[0, 0] * c[e] + M[0, 2] * s[e]) + self.sny[e] * M[0, 1]
            ny = self.snr[e] * (M[1, 0] * c[e] + M[1, 2] * s[e]) + self.sny[e] * M[1, 1]
            env.stroke(X[e], Y[e], -ny, nx, b[e] * 4.0)
        # comb rows: waves of beating plates run from the rear pole to the mouth, splitting the light
        c, s = self.cc, self.cs
        X = self.cr * (M[0, 0] * c + M[0, 2] * s) + (M[0, 1] * self.cy + self.x)
        Y = self.cr * (M[1, 0] * c + M[1, 2] * s) + (M[1, 1] * self.cy + self.y)
        nz = self.cnr * (M[2, 0] * c + M[2, 2] * s) + self.cny * M[2, 1]
        front = nz > 0
        ph = self.cph[self.crow]
        beat = (0.5 + 0.5 * np.sin(TAU * (2.6 * self.cv - 0.55 * t + ph))) ** 2
        b = self.cw * (0.25 + 1.1 * beat) * (0.45 + 0.55 * np.sqrt(np.abs(nz))) * np.where(front, F(1.0), F(0.4)) \
            * (1.0 - self.cv * self.cv * 0.6)
        idx = ((0.9 * self.cv - 0.22 * t + ph * 1.7) * 256.0).astype(np.intp) & 255
        cl.add(X, Y, rain[:, idx] * b.astype(F), np.where(front, FRONT, BACK))
        # gut, statocyst, tentacle bulbs
        gx = M[0, 0] * self.gx + M[0, 1] * self.gy + self.x
        gy = M[1, 0] * self.gx + M[1, 1] * self.gy + self.y
        gi = np.full(len(gx), int((0.45 + self.hue) * 256) & 255)
        cl.add(gx, gy, lut[:, gi] * self.gb.astype(F), CORE)
        # fishing lines and their side branches, which hang and sway
        pts = self.chains.curve(self.Bt)
        b = self.tw * (0.5 - 0.3 * self.tu) * (0.6 + 0.4 * np.sin(TAU * (self.tu * 9 - 0.2 * t)) ** 2)
        ti = np.full(pts.shape[0] * pts.shape[1], int((0.75 + self.hue) * 256) & 255)
        px, py = (pts[..., 0], pts[..., 1]) if env is None else env.crisp(pts[..., 0], pts[..., 1])
        cl.add(px, py, lut[:, ti] * b.ravel().astype(F), BACK)
        base = pts[:, self.kb]                                            # (2, nb, 3)
        sway = 0.22 * np.sin(0.5 * t + self.bph)[..., None] * self.bj + 0.1 * (self.vx / max(self.speed, 1e-3))
        bx = base[..., 0, None] - sway * self.blen[None, :, None] * self.bj
        by = base[..., 1, None] + self.blen[None, :, None] * self.bj * (1.0 - 0.5 * sway * sway)
        bb = np.broadcast_to((self.blen / len(self.bj))[None, :, None] * (0.3 - 0.22 * self.bj), bx.shape)
        bi = np.full(bx.size, int((0.62 + self.hue) * 256) & 255)
        if env is not None:
            bx, by = env.crisp(bx, by)
        cl.add(bx, by, lut[:, bi] * bb.ravel().astype(F), BACK)
        if ink:
            d = np.gradient(pts[..., :2], axis=1)
            env.stroke(px, py, d[..., 0], d[..., 1], b, fine=True)
            env.stroke(bx, by, -sway * np.ones_like(bx), np.ones_like(bx), bb, fine=True)
        cl.flush(img, glow, env, veil=(0.0, 0.4, 0.25), bloom=0.4 + SOFT * (1.0 - self.depth), lit=0.5)


# =============================================================================================
class Siphonophore(Creature):
    """A rare visitor: a colonial chain that crosses the tank.  A float and a cluster of pulsing
    swimming bells lead; behind them the stem carries a bead of light for every member of the
    colony, each trailing a fine fishing line, so the whole animal draws a slow luminous curtain."""

    role = "rare"

    def __init__(self, rng, W, H, look, kind="siphonophore", R=14.0, depth=0.55, x=None, y=None, role="rare"):
        self.rng, self.W, self.H = rng, W, H
        self.R, self.depth, self.role, self.kind = float(R), float(depth), role, kind
        self.dir = float(rng.choice((-1, 1))) if x is None else (1.0 if x < W / 2 else -1.0)
        self.y0 = float(H * rng.uniform(0.18, 0.5)) if y is None else float(y)
        self.x = float(-4.0 if self.dir > 0 else W + 4.0) if x is None else float(x)
        self.y = self.y0
        self.speed = float(rng.uniform(0.045, 0.065)) * H
        self.len = float(np.clip(rng.uniform(1.0, 1.5) * W, 1.6 * H, 4.0 * H))
        n = self.nn = int(np.clip(self.len / 9.0, 8, 30))
        self.chains = Chains([self.len / (n - 1)], n)
        self.chains.hang(np.array([[self.x, self.y, 0.0]]), (-self.dir, 0.12, 0.0))
        m = self.m = int(np.clip(self.len / 1.1, 12, 900))
        self.B = Chains.basis(n, m)
        self.u = np.linspace(0, 1, m)
        self.unit = H / 96.0
        # the colony: one member every few pixels behind the swimming bells
        gap = max(3.0, 4.6 * self.unit)
        self.ci = np.arange(int(0.14 * m), m - 2, max(2, int(gap / 1.1)))
        nc = len(self.ci)
        # their fishing lines: most of them short and a few long, each with its own lean and its own curve
        self.cl_len = (0.05 + 0.27 * rng.random(nc) ** 2.0) * H * np.sin(np.pi * np.linspace(0.06, 1, nc)) ** 0.4
        self.cl_lean = rng.uniform(0.12, 0.45, nc)[:, None]
        self.cl_k = rng.uniform(1.5, 4.5, nc)[:, None]
        self.cj = np.linspace(0.05, 1.0, int(np.clip(0.2 * H / 1.1, 4, 40)))
        self.cph = rng.uniform(0, TAU, nc)
        self.cbr = rng.uniform(0.6, 1.2, nc)
        nb = self.nb = int(np.clip(0.12 * m / 3.0, 4, 14))                   # swimming bells
        self.bi = np.linspace(int(0.012 * m) + 1, int(0.12 * m), nb).astype(int)
        self.bside = np.where(np.arange(nb) % 2 == 0, 1.0, -1.0)
        ring = np.linspace(0, TAU, 8, endpoint=False)                         # a bell: a rim and a soft core
        self.ring = np.stack([np.append(np.cos(ring), 0.0), np.append(np.sin(ring), 0.0)])
        self.ring_w = np.append(np.full(8, 0.75), 3.0)
        self.lut = LUTS["abyssal"]
        self.hue = float(rng.uniform(0.02, 0.2))
        self.leaving, self.done, self.t, self.env = False, False, 0.0, None
        self.target = (self.x, self.y)
        self.cost = m + nc * len(self.cj) + nb * 9

    def extent(self):
        return self.x, self.y, 0.0

    def update(self, dt, t, env):
        self.env, self.t = env, t
        self.x += self.dir * self.speed * dt
        self.y = self.y0 + 0.07 * self.H * math.sin(t * 0.045 + self.y0)
        P = self.chains.P
        fx, fy, fz = env.flow(P[..., 0], P[..., 1], P[..., 2]) if env is not None else (0.0, 0.0, 0.0)
        flow = np.empty_like(P)
        flow[..., 0], flow[..., 1], flow[..., 2] = fx * 0.6, fy * 0.6 + 0.35 * self.unit, 0.0
        self.chains.step(np.array([[self.x, self.y, 0.0]]), flow, dt, keep=0.2)
        xs = P[0, :, 0]
        if float(xs.min()) > self.W + 0.3 * self.H or float(xs.max()) < -0.3 * self.H:
            self.done = True

    def draw(self, img, glow, t):
        env = self.env
        cl = Cloud()
        lut = self.lut if env is None else env.fog(self.lut, self.depth, axis=0)
        ink = env is not None and env.ink is not None
        pts = (self.B @ self.chains.P[0])                                   # (m, 3)
        X, Y, u = pts[:, 0], pts[:, 1], self.u
        h0 = self.hue * 256.0
        k = min(1.0, self.unit)
        # light runs down the stem in slow pulses
        run = sum(np.exp(-(((u - 0.11 * t + o) % 0.7) / 0.05) ** 2) for o in (0.0, 0.33))
        b = 1.1 * (0.3 + 0.9 * run) * (1.0 - 0.45 * u)
        cl.add(X, Y, lut[:, ((0.14 + 0.1 * u) * 256 + h0).astype(np.intp) & 255] * b.astype(F), CORE)
        if ink:
            d = np.gradient(pts[:, :2], axis=0)
            env.stroke(X, Y, d[:, 0], d[:, 1], b)
        # the float, then the swimming bells: small rings either side of the stem, beating in sequence
        cl.add(X[:1], Y[:1], lut[:, [int(h0 + 190) & 255]] * F(2.6 * k), CORE)
        bi = self.bi
        tx, ty = X[bi + 1] - X[bi - 1], Y[bi + 1] - Y[bi - 1]
        tn = np.maximum(np.hypot(tx, ty), 1e-6)
        nx, ny = -ty / tn * self.bside, tx / tn * self.bside
        beat = 0.5 + 0.5 * np.sin(1.7 * t - 0.9 * np.arange(self.nb))
        rad = (0.9 + 0.75 * self.unit) * (1.0 - 0.25 * beat)
        bx = X[bi, None] + nx[:, None] * rad[:, None] * 1.25 + self.ring[0][None, :] * rad[:, None]
        by = Y[bi, None] + ny[:, None] * rad[:, None] * 1.25 + self.ring[1][None, :] * rad[:, None]
        bb = (0.3 + 0.4 * beat)[:, None] * k * self.ring_w[None, :]
        cl.add(bx, by, lut[:, np.full(bx.size, int(h0 + 15) & 255)] * bb.ravel().astype(F), CORE)
        # colony members: a warm bead each, and a fine beaded line that hangs behind and sways
        ci = self.ci
        cx, cy = X[ci], Y[ci]
        glowm = 0.4 + 0.6 * run[ci]
        cl.add(cx, cy, lut[:, ((0.56 + 0.12 * np.sin(self.cph)) * 256 + h0).astype(np.intp) & 255]
               * (self.cbr * glowm * 1.7 * k).astype(F), CORE)
        j = self.cj
        sway = self.cl_lean * self.dir + 0.2 * np.sin(0.4 * t + self.cph)[:, None] * j \
            + 0.22 * np.sin(self.cl_k * j + self.cph[:, None] * 3.0 - 0.15 * t)
        lx = cx[:, None] - sway * self.cl_len[:, None] * j
        ly = cy[:, None] + self.cl_len[:, None] * j * (1.0 - 0.4 * sway * sway)
        lb = (self.cl_len / len(j) * self.cbr * (0.5 + 0.5 * glowm))[:, None] * (1.0 - 0.7 * j) \
            * (0.35 + 0.65 * np.cos(TAU * (j * 2.5 + self.cph[:, None])) ** 6)
        if env is not None:
            lx, ly = env.crisp(lx, ly)
        cl.add(lx, ly, lut[:, ((0.3 + 0.2 * j) * 256 + h0 + 0 * lx).astype(np.intp).ravel() & 255]
               * lb.ravel().astype(F), CORE)
        if ink:
            env.stroke(lx, ly, -sway * np.ones_like(lx), np.ones_like(lx), lb, fine=True)
        cl.flush(img, glow, env, veil=(0.0, 0.0, 0.0), bloom=0.6, lit=0.4)


# =============================================================================================
SMACKS = {
    # colour ramp, dome height, tentacle and arm length (bell radii), spread of hues across the smack
    "mixed": dict(lut="abyssal", tall=0.78, tent=2.6, arm=1.2, hue=1.0),
    "moon": dict(lut="moon", tall=0.42, tent=0.5, arm=0.55, hue=1.0),
    "ember": dict(lut="ember", tall=0.7, tent=1.9, arm=0.0, hue=1.0),
}


class Smack(Creature):
    """The far background: n tiny jellies simulated and drawn as one batch of arrays.  Each has a
    pulsing dome, a rim, a few trailing tentacles and its own depth; they rise and sink slowly and
    wrap around the frame edges (never in view), so the distance is always softly alive."""

    role = "far"

    def __init__(self, rng, W, H, look, kind="smack", R=4.0, depth=0.3, role="far", style="mixed", n=16, **_):
        self.rng, self.W, self.H, self.kind, self.role = rng, W, H, kind, role
        st = self.st = SMACKS[style]
        self.depth, self.n = float(depth), int(n)
        self.lut = LUTS[st["lut"]]
        self.z = np.sort(rng.uniform(0.1, 0.42, n))                       # far to near
        self.rho = R * (0.3 + 0.7 * ((self.z - 0.1) / 0.32) ** 1.3)       # radius in pixels: R is the largest
        self.x, self.y = np.zeros(n), np.zeros(n)
        for i in range(n):                                               # spread out: the best of a few tries
            self.y[i] = rng.uniform(0, H)
            self.x[i] = self._place(i, self.y[i], i)
        self.phase = rng.uniform(0, 1, n)
        self.period = rng.uniform(1.9, 3.0, n)
        self.tilt0 = rng.uniform(-0.35, 0.35, n)
        self.tw = rng.uniform(0.03, 0.08, n)
        self.tph = rng.uniform(0, TAU, n)
        self.pitch = rng.choice((-1, 1), n) * rng.uniform(0.25, 0.6, n)
        self.eff = rng.uniform(0.25, 1.0, n)
        self.hue = rng.uniform(0, st["hue"], n)
        self.vy = np.zeros(n)
        # template in bell radii, fine enough for the largest member: dome rings, a brighter rim,
        # a few trailing tentacles, one arm.  Every point carries the light of the area it stands for.
        big = float(self.rho.max())
        nr = int(np.clip(round(1.7 * big), 3, 12))
        tp, th, wt, hu = [], [], [], []
        for i in range(nr):
            p = (i + 0.5) / nr * 1.56
            k = int(max(5, round(TAU * math.sin(p) * big * 1.1)))
            tp.append(np.full(k, p))
            th.append((np.arange(k) + 0.5 * (i % 2)) / k * TAU)
            wt.append(np.full(k, 0.2 * TAU * math.sin(p) * (1.56 / nr) / k))
            hu.append(np.full(k, 0.3 * i / nr))
        k = int(max(8, round(TAU * big * 1.3)))                           # the rim
        tp.append(np.full(k, 1.7))
        th.append(np.arange(k) / k * TAU)
        wt.append(np.full(k, 0.8 / k))                                    # (a soft cap, not a hoop)
        hu.append(np.full(k, 0.3))
        self.d_phi, self.d_th = np.concatenate(tp), np.concatenate(th)
        self.d_w, self.d_h = np.concatenate(wt), np.concatenate(hu)
        nt, ks = 6, int(np.clip(round(st["tent"] * big * 1.2), 4, 18))
        self.t_th = np.repeat((np.arange(nt) + 0.5) / nt * TAU, ks)
        self.t_u = np.tile((np.arange(ks) + 1.0) / ks, nt)
        self.t_ph = np.repeat(rng.uniform(0, TAU, nt), ks)
        self.t_w = 0.1 * st["tent"] / ks * (1.0 - 0.75 * self.t_u)
        ka = int(np.clip(round(st["arm"] * big * 1.2), 3, 14))
        self.a_u = (np.arange(ka) + 0.5) / ka
        self.a_w = 0.16 * st["arm"] / ka * (1.0 - 0.6 * self.a_u)
        self.cost = n * (len(self.d_phi) + len(self.t_u) + ka)
        self.done, self.leaving, self.env, self.t = False, False, None, 0.0
        self.target = (W / 2, H / 2)
        self.update(0.0, 0.0, None)

    def extent(self):
        return 0.0, 0.0, 0.0

    def _place(self, i, y, n=None):
        """An x for member i at height y: of a few random tries, the one with most room around it
        (among the first n members), so the smack never bunches up."""
        n = self.n if n is None else n
        xs = self.rng.uniform(0, self.W, 6)
        if n < 1:
            return float(xs[0])
        d = np.hypot(xs[:, None] - self.x[None, :n], y - self.y[None, :n])
        if i < n:
            d[:, i] = np.inf
        return float(xs[int(np.argmax(d.min(axis=1)))])

    def update(self, dt, t, env):
        self.env, self.t = env, t
        W, H = self.W, self.H
        self.phase = (self.phase + dt / self.period) % 1.0
        c = pulse(self.phase)
        self.c = c
        self.tilt = self.tilt0 + 0.25 * np.sin(self.tw * t + self.tph)
        self.vy += ((-(0.9 * c * self.eff) + 0.12) * self.rho * 1.1 - 0.9 * self.vy) * dt
        cur = env.drift if env is not None else 0.0
        self.x += (-self.vy * np.sin(self.tilt) * 0.8 + cur * (0.3 + self.z)) * dt
        self.y += self.vy * np.cos(self.tilt) * dt
        m = self.rho * (2.0 + self.st["tent"])                            # wrap only when fully out of view
        up, dn = self.y < -m, self.y > H + m
        if up.any() or dn.any():
            self.y[up] = H + self.rho[up] * 1.5
            self.y[dn] = -self.rho[dn] * (1.5 + self.st["tent"])    # its strands must be out of view too
            for i in np.flatnonzero(up | dn):                       # (a rare event, one member at a time)
                self.x[i] = self._place(i, self.y[i])
            self.eff[up] = self.rng.uniform(0.45, 1.0, int(up.sum()))
            self.eff[dn] = self.rng.uniform(0.2, 0.5, int(dn.sum()))
        self.x = (self.x + m) % (W + 2 * m) - m

    def draw(self, img, glow, t):
        env, st = self.env, self.st
        c = self.c[:, None]
        cp, sp_ = np.cos(self.pitch)[:, None], np.sin(self.pitch)[:, None]
        ct, sn = np.cos(self.tilt)[:, None], np.sin(self.tilt)[:, None]
        # dome: an ellipsoid cap that narrows and deepens with the stroke, most at the margin
        sphi, cphi = np.sin(self.d_phi)[None, :], np.cos(self.d_phi)[None, :]
        rr = sphi * (1.0 - 0.3 * c * (self.d_phi[None, :] / 1.7) ** 2)
        ly = (cphi - 0.35) * st["tall"] * (1.0 + 0.2 * c)
        lx, lz = rr * np.cos(self.d_th)[None, :], rr * np.sin(self.d_th)[None, :]
        full = lambda a, like: np.broadcast_to(a, like.shape)
        parts = [(lx, ly, lz, full(self.d_w, lx), full(self.d_h, lx))]
        # tentacles trail below the rim and sway
        u = self.t_u[None, :]
        rim_r = math.sin(1.7) * (1.0 - 0.3 * c)
        rim_y = (math.cos(1.7) - 0.35) * st["tall"] * (1.0 + 0.2 * c)
        sway = 0.3 * np.sin(1.1 * t + self.t_ph[None, :] + 2.4 * u + self.tph[:, None]) * u ** 1.4
        tx = rim_r * np.cos(self.t_th)[None, :] * (1.0 - 0.25 * u) + sway
        tz = rim_r * np.sin(self.t_th)[None, :] * (1.0 - 0.25 * u)
        ty = rim_y - u * st["tent"] * (1.0 - 0.3 * c)
        parts.append((tx, ty, tz, full(self.t_w, tx), full(0.55, tx)))
        if st["arm"]:
            u = self.a_u[None, :]
            ax = 0.3 * np.sin(0.9 * t + 3.0 * u + self.tph[:, None]) * u
            ay = -0.1 * st["tall"] - u * st["arm"] + 0 * c
            parts.append((ax, ay, 0 * ax, full(self.a_w, ax), full(0.72, ax)))
        lx, ly, lz, w, hu = (np.concatenate(a, axis=1) for a in zip(*parts))
        y2 = ly * cp - lz * sp_
        rho = self.rho[:, None]
        X = self.x[:, None] + rho * (lx * ct + y2 * sn)
        Y = self.y[:, None] - rho * (y2 * ct - lx * sn)
        # distance: dimmer, greyer, sinking into the haze
        z = self.z[:, None]
        lit = (0.25 + 0.75 * ((z - 0.1) / 0.32)) * (0.75 + 0.5 * self.c[:, None]) * rho * rho * 0.68
        idx = ((hu + self.hue[:, None]) * 256.0).astype(np.intp) & 255
        lut = self.lut if env is None else env.fog(self.lut, 0.42, axis=0)
        col = lut[:, idx.ravel()] * (w * lit).ravel().astype(F)
        cl = Cloud()
        cl.add(X, Y, col, 0)
        cl.flush(img, glow, env, veil=(0.0,), bloom=0.3, lit=0.6)


# kind -> class, for the scene's CREATURES table
KINDS = dict(comb=Comb, siphonophore=Siphonophore, smack=Smack)
