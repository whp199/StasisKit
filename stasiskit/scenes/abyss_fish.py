# SPDX-License-Identifier: AGPL-3.0-or-later
"""ABYSSAL TANK - small fish in numbers.

Shoal      a shoal of small silver fish that turns as one.  There are no boids here: one leader point
           wanders through the tank, and every fish follows the leader's own path at its own delay and
           a little to one side.  So the shoal is a ribbon that bends where the leader bent, a turn runs
           through it from the front to the back, and with it a wave of silver, because a fish flashes
           while it banks.  Fish that cross a shaft of light glitter in it.
Lanterns   lanternfish in the dark: all that is seen of each is the row of lights along its belly, so
           a loose school of them drifts through the tank like a constellation.

Both are batches of arrays, drawn as clouds of light points (see abyss_kit).
"""

import math

import numpy as np

from .abyss_kit import F, TAU, Cloud, Creature
from ..util import Drift


class Shoal(Creature):
    """A shoal of small silver fish.  R: the scene's body radius for its rank (a fish is half of it
    long, the shoal a few of them across); (x, y): where its leader is.  As a "rare" visitor it
    crosses the tank once; otherwise it roams from place to place for a while and then swims off."""

    entry = "side"
    margin = 1.5
    haunt = (0.16, 0.8)
    STEP = 0.1           # seconds between the samples kept of the leader's path
    KEEP = 256           # how many are kept (a ring: a power of two)

    def __init__(self, rng, W, H, look, kind="shoal", R=8.0, depth=0.5, x=None, y=None, role="mid", n=None,
                 tint=(0.72, 0.88, 1.0)):
        self.rng, self.W, self.H = rng, W, H
        self.kind, self.role, self.depth, self.R = kind, role, float(depth), float(R)
        self.n = n = int(n or np.clip(30 + 0.005 * W * H, 20, 150))
        self.tint = np.asarray(tint, F)
        self.speed = float(rng.uniform(0.3, 0.42)) * self.R            # a slow cruise: calm, and in ASCII each fish
        #                                                                 crosses a cell in a few frames, not one
        # where each fish swims: so far behind the leader (as a delay), so far to one side of its path,
        # and nearer or farther than the rest (which only makes it larger and brighter, or smaller and dimmer)
        wide = 0.85 * self.R * math.sqrt(n / 100.0)
        long_ = min(5.0 * wide, (self.KEEP - 12) * self.STEP * self.speed)
        d = 0.2 * self.speed + long_ * rng.beta(1.5, 2.0, n)
        self.tau = d / self.speed
        # (they change places: each slides a little forward and back, by so much, so fast, from this phase)
        self.slide = (rng.uniform(0.1, 0.45, n), rng.uniform(0.1, 0.25, n), rng.uniform(0, TAU, n))
        self.side = rng.normal(0, 1, n) * wide * np.sin(np.pi * np.clip(d / (long_ + 1e-6), 0.02, 0.98) ** 0.7) ** 0.6
        near = rng.uniform(-1, 1, n)
        self.size = 0.5 * self.R * (1.0 + 0.3 * near)             # a fish's length in pixels
        self.gleam = (0.75 + 0.35 * near) * rng.uniform(0.7, 1.1, n)
        self.wph, self.wk = rng.uniform(0, TAU, (2, n)), rng.uniform(4.5, 7.5, n)
        self.reach = long_ + 3.0 * wide
        # the leader
        if x is None:                                         # a visitor picks its own side
            x = -2.0 if rng.random() < 0.5 else W + 2.0
            y = float(rng.uniform(0.2, 0.75)) * H
        self.x, self.y = float(x), float(H * 0.5 if y is None else y)
        inside = 0.0 <= self.x <= W
        self.th = float(rng.uniform(0, TAU)) if inside else (0.0 if self.x < W / 2 else math.pi) \
            + float(rng.uniform(-0.3, 0.3))
        self.w = 0.0
        self._veer = Drift(period=float(rng.uniform(9, 16)), seed=int(rng.integers(1 << 30)))
        self.target = (self.x + math.cos(self.th) * W, self.y + math.sin(self.th) * W)
        self.cross = role == "rare"
        if self.cross:
            self.target = (W + 4.0 * self.reach if self.x < W / 2 else -4.0 * self.reach,
                           float(rng.uniform(0.2, 0.75)) * H)
        self.life = float(rng.uniform(80, 160))
        self.retarget = 0.0 if inside else float(rng.uniform(15, 25))
        # its path so far (straight behind it, to begin with), newest sample at index `hi`
        k = np.arange(self.KEEP)
        self.hx = self.x - math.cos(self.th) * self.speed * self.STEP * k
        self.hy = self.y - math.sin(self.th) * self.speed * self.STEP * k
        self.hu, self.hv = np.full(self.KEEP, math.cos(self.th)), np.full(self.KEEP, math.sin(self.th))
        self.hw = np.zeros(self.KEEP)
        self.hx, self.hy, self.hu, self.hv, self.hw = (a[::-1].copy()
                                                       for a in (self.hx, self.hy, self.hu, self.hv, self.hw))
        self.hi, self.acc = self.KEEP - 1, 0.0
        self.cost = 4 * n
        self.leaving = self.done = False
        self.env, self.t = None, 0.0

    def extent(self):
        return self.x, self.y, 0.0                          # (it threads between the others: nobody makes room)

    def leave(self):
        """Swim on and out through the nearer side."""
        self.leaving = True
        self.target = (self.W + 4.0 * self.reach if math.cos(self.th) > 0 else -4.0 * self.reach,
                       self.y + float(self.rng.uniform(-0.2, 0.2)) * self.H)

    def update(self, dt, t, env):
        self.env, self.t = env, t
        rng, W, H = self.rng, self.W, self.H
        # the leader: turn toward where it is going, never sharply, and keep swimming
        tx, ty = self.target
        want = math.atan2(ty - self.y, tx - self.x)
        d = (want - self.th + math.pi) % TAU - math.pi
        w = max(-0.1, min(0.1, 0.5 * d)) + 0.045 * self._veer.step(dt)     # (turns as wide as at full speed)
        self.w += (w - self.w) * (1.0 - math.exp(-dt / 1.4))
        self.th += self.w * dt
        self.x += math.cos(self.th) * self.speed * dt
        self.y += math.sin(self.th) * self.speed * dt
        self.acc += dt
        while self.acc >= self.STEP:                        # (at most once per frame: dt <= STEP)
            self.acc -= self.STEP
            i = self.hi = (self.hi + 1) & (self.KEEP - 1)
            self.hx[i], self.hy[i], self.hu[i], self.hv[i] = self.x, self.y, math.cos(self.th), math.sin(self.th)
            self.hw[i] = self.w
        out = self.x < -self.reach or self.x > W + self.reach or self.y < -self.reach or self.y > H + self.reach
        if self.leaving or self.cross:
            if out and (self.x - tx) * math.cos(self.th) < 3.0 * self.reach:
                x, y = self._where()[:2]                    # done once the last straggler has left the frame
                self.done = bool(((x < -3) | (x > W + 3) | (y < -3) | (y > H + 3)).all())
            return
        self.life -= dt
        self.retarget -= dt
        if self.life <= 0.0:
            self.leave()
        elif (self.retarget <= 0.0 or math.hypot(tx - self.x, ty - self.y) < 2.5 * self.R) and env is not None:
            self.target = env.spot(self, 2.0 * self.R)      # on to the next roomy place
            self.retarget = float(rng.uniform(18, 32))

    def _where(self):
        """Every fish now: its place and heading (the leader's, `tau` seconds ago, read off the ring) and
        how hard the shoal was turning there."""
        amp, rate, ph = self.slide                           # every fish drifts a little forward and back
        tau = self.tau + np.minimum(amp, 0.5 * self.tau) * np.sin(rate * self.t + ph)
        s = (tau - self.acc) / self.STEP                    # samples back from the newest (always > 0)
        k = s.astype(np.intp)
        f = s - k
        a, b = (self.hi - k) & (self.KEEP - 1), (self.hi - k - 1) & (self.KEEP - 1)
        g = 1.0 - f
        u, v = self.hu[a] * g + self.hu[b] * f, self.hv[a] * g + self.hv[b] * f
        side = self.side * (1.0 + 0.3 * np.sin(0.13 * self.t + 1.7 * ph))
        x = self.hx[a] * g + self.hx[b] * f - v * side
        y = self.hy[a] * g + self.hy[b] * f + u * side
        return x, y, u, v, np.abs(self.hw[a] * g + self.hw[b] * f)

    def draw(self, img, glow, t):
        env = self.env
        x, y, u, v, turn = self._where()
        wig = np.sin(self.wk * t + self.wph[0])
        x = x + 0.3 * self.size * np.sin(0.7 * t + self.wph[1])       # nobody holds its place exactly
        y = y + 0.3 * self.size * np.cos(0.9 * t + self.wph[0])
        # four points from snout to tail; the tail beats
        k = np.array([0.5, 0.15, -0.2, -0.5])[None, :]
        lat = (np.array([0.0, 0.0, 0.05, 0.22])[None, :] * wig[:, None]) * self.size[:, None]
        X = x[:, None] + (u[:, None] * k) * self.size[:, None] - v[:, None] * lat
        Y = y[:, None] + (v[:, None] * k) * self.size[:, None] + u[:, None] * lat
        # silver: a fish flashes while it banks through a turn, shimmers as it swims, glitters in a shaft
        sun = env.light(x, y) if env is not None else 0.0
        b = self.gleam * (0.7 + 0.12 * wig + 15.0 * np.minimum(turn, 0.1)) * (0.45 + 1.7 * sun) * min(1.0, self.R / 5.0)
        w = b[:, None] * np.array([0.5, 0.42, 0.28, 0.14])[None, :]
        tint = self.tint if env is None else env.fog(self.tint, self.depth)
        cl = Cloud()
        cl.add(X, Y, tint[:, None] * w.ravel().astype(F)[None, :], 0)
        if env is not None and env.ink is not None:
            env.stroke(X, Y, u[:, None] + 0 * X, v[:, None] + 0 * X, w * 1.5)
        cl.flush(img, glow, env, veil=(0.0,), bloom=0.35)


# =============================================================================================
class Lanterns(Creature):
    """Lanternfish: n small fish of which only the lights are seen - a row along the belly, two by the
    eye, and the glands on the tail stalk that now and then flare softly.  As a "far" layer they fill
    the distance for good, wrapping around the frame out of sight; in any other role they are one
    loose school that drifts through the tank once."""

    entry = "side"
    margin = 1.0
    haunt = (0.15, 0.85)

    def __init__(self, rng, W, H, look, kind="lanterns", R=6.0, depth=0.4, x=None, y=None, role="far", n=None,
                 tint=(0.4, 0.88, 1.0), **_):
        self.rng, self.W, self.H = rng, W, H
        self.kind, self.role, self.depth, self.R = kind, role, float(depth), float(R)
        self.far = role == "far"
        self.tint = np.asarray(tint, F)
        way = float(rng.choice((-1.0, 1.0)))
        if self.far:
            n = int(n or 12)
            self.z = np.sort(rng.uniform(0.1, 0.42, n))
            self.len = 3.0 * R * (0.35 + 0.65 * ((self.z - 0.1) / 0.32) ** 1.3)
            self.x, self.y = rng.uniform(0, W, n), rng.uniform(0.04, 0.96, n) * H
            self.s = np.where(rng.random(n) < 0.8, way, -way)        # most of them go the same way
        else:
            n = int(n or rng.integers(7, 13))
            self.z = np.full(n, min(1.0, max(0.1, self.depth)))
            self.len = 1.9 * R * rng.uniform(0.75, 1.15, n)
            if x is None:                                           # a visitor picks its own side
                x = -3.0 if way > 0 else W + 3.0
                y = float(rng.uniform(0.2, 0.75)) * H
            else:
                way = 1.0 if x < W / 2 else -1.0
            ahead = 0.0 if 0 <= x <= W else 1.0                      # the school trails behind where it enters
            self.x = float(x) - way * (ahead * (0.5 * self.len.max() + 2.0) + np.abs(rng.normal(0, 3.2 * R, n)))
            self.y = float(H * 0.5 if y is None else y) + rng.normal(0, 1.5 * R, n)
            self.s = np.full(n, way)
        self.n = n
        self.speed = 0.22 * self.len * rng.uniform(0.8, 1.2, n)      # pixels per second
        self.bob, self.bph = rng.uniform(0.15, 0.4, n), rng.uniform(0, TAU, (2, n))
        self.rise = float(rng.uniform(-0.06, 0.06))                  # the school climbs or sinks a little
        self.flare, self.spark, self.wave = np.zeros(n), np.zeros(n), float(rng.uniform(0, TAU))
        self.seen, self.age = False, 0.0
        # the lights of one fish, in fish lengths: along it (snout at +0.5) and up from its midline
        k = np.arange(6) / 5.0
        self.t_u = np.concatenate([0.3 - 0.7 * k, [0.44, 0.37], [-0.45, -0.45], np.linspace(0.4, -0.38, 5)])
        self.t_v = np.concatenate([-0.1 - 0.02 * np.sin(np.pi * k), [-0.03, 0.03], [0.045, -0.045], np.zeros(5)])
        self.part = np.concatenate([np.zeros(6), [1, 1], [2, 2], np.full(5, 3)]).astype(int)
        self.t_w = np.array([0.8, 0.9, 0.35, 0.05])[self.part] * np.concatenate([rng.uniform(0.7, 1.1, 6), np.ones(9)])
        self.cost = n * len(self.part)
        self.leaving = self.done = False
        self.target = (W / 2, H / 2)
        self.env, self.t = None, 0.0

    def extent(self):
        return 0.0, 0.0, 0.0

    def leave(self):
        self.leaving = True

    def update(self, dt, t, env):
        self.env, self.t = env, t
        rng, W, H, ln = self.rng, self.W, self.H, self.len
        self.pitch = self.bob * np.sin(0.23 * t + self.bph[0]) + self.rise
        cur = env.drift if env is not None else 0.0
        self.x += (self.s * self.speed * np.cos(self.pitch) + cur * (0.3 + self.z)) * dt
        self.y += self.speed * np.sin(self.pitch) * dt
        m = 0.6 * ln + 2.0
        if self.far:                                        # wrap, out of sight, to the side they come from
            out = (self.x < -m) & (self.s < 0) | (self.x > W + m) & (self.s > 0)
            if out.any():
                self.x[out] = np.where(self.s[out] > 0, -m[out], W + m[out])
                self.y[out] = rng.uniform(0.04, 0.96, int(out.sum())) * H
            self.y = (self.y + m) % (H + 2 * m) - m
        else:                                               # a school is done once it has come and gone
            self.age += dt
            out = bool(((self.x < -m) | (self.x > W + m) | (self.y < -m) | (self.y > H + m)).all())
            self.seen = self.seen or not out
            self.done = out and (self.seen or self.age > 120.0)
        # the glands on the tail stalk: now and then one fish flares, softly, and dies away
        self.spark *= math.exp(-dt / 1.1)
        self.spark[rng.random(self.n) < dt / 45.0] = 1.0
        self.flare += (self.spark - self.flare) * (1.0 - math.exp(-dt / 0.4))     # (it swells in: no pop)

    def flash(self):
        """Debug hook: every third fish flares its tail lights now."""
        self.spark[::3] = 1.0

    def draw(self, img, glow, t):
        env = self.env
        ln = self.len[:, None]
        cp, sn = np.cos(self.pitch)[:, None], np.sin(self.pitch)[:, None]
        s = self.s[:, None]
        u, v = self.t_u[None, :], self.t_v[None, :]
        X = self.x[:, None] + ln * (u * s * cp + v * s * sn)
        Y = self.y[:, None] + ln * (u * sn - v * cp)
        # each fish breathes light in its own time, and a slow wave of brightening crosses the school
        zn = ((self.z - 0.1) / 0.32 if self.far else np.ones(self.n))[:, None]
        breathe = 0.7 + 0.3 * np.sin(0.6 * t + self.bph[1])[:, None]
        wave = 0.75 + 0.5 * np.sin(0.016 * self.x - 0.35 * t + self.wave)[:, None] ** 2
        w = self.t_w[None, :] * (0.3 + 0.7 * zn) * breathe * wave * np.minimum(ln / 9.0, 1.0)
        w = w * np.where(self.part == 2, 0.4 + 3.0 * self.flare[:, None], 1.0)
        tint = self.tint if env is None else env.fog(self.tint, 0.45 if self.far else self.depth)
        cl = Cloud()
        if env is not None and env.ink is not None:
            lamp = self.part == 1
            env.bead(X[:, lamp][:, :1], Y[:, lamp][:, :1], w[:, lamp][:, :1] * 2.2)
            X, Y = env.crisp(X, Y)                              # (one cell per light: a dotted line, not a smear;
            lit = self.part < 3                                 # and each just bright enough for a small mark
            k = 2.0 / (env.gain * max(float(tint.max()), 1e-3))                      # of its own: . : ;)
            w = np.where(lit, k * (0.24 + 0.2 * np.minimum(w, 1.0)), w)
        cl.add(X, Y, tint[:, None] * w.ravel().astype(F)[None, :], 0)
        cl.flush(img, glow, env, veil=(0.0,), bloom=0.7)


# kind -> class, for the scene's CREATURES table
KINDS = dict(shoal=Shoal, lanterns=Lanterns)
