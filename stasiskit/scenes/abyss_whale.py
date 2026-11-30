# SPDX-License-Identifier: AGPL-3.0-or-later
"""ABYSSAL TANK - the whale.

Whale        a humpback crossing the tank (or, as a far silhouette, a sperm whale).  Unlike everything
             else in the tank it is not made of light: it is a solid body, shaded per pixel and
             composited with Env.paint, lit from above by the scene's own light shafts.

How it is drawn.  The whale is seen from the side and a little from below.  Its body is a tube along
a spine: every screen column cuts it at one station u (0 snout .. 1 tail), where a profile table gives
the back and the belly line, and the height inside the column gives the angle around the body.  So one
gather per pixel fetches the skin from a texture built once per animal (countershading, throat
pleats, the mouth line, tubercles, barnacles, scars), and the same angle gives a surface normal to
light.  The swimming beat is a wave of vertical displacement that grows toward the tail: it only
shifts the columns.  Flukes and pectoral fins are flat planforms under an affine map (each pixel is
taken back to fin coordinates and tested against the outline), the eye is drawn by itself.  All parts
are composited into one local buffer, so a far whale can be laid into the water as one ghost.

A pass.  The whale enters from one side, crosses in two minutes or so and leaves; it never stops.
Stroke and glide: a beat or two of the flukes, then a long glide.  Near, it is much larger than the
frame (first the head, then the eye, the pleated throat, a pectoral fin, the long flank, at last the
flukes); at mid distance it is seen whole, sometimes with a calf at its side; far off it is a shape.
"""

import math

import numpy as np

from .abyss_kit import F, TAU, Creature, smooth
from ..util import Drift, periodic_noise

# ---------------------------------------------------------------------------------------------
# species.  Lengths are in body lengths; angles around the body are in units of pi, measured from the
# ridge of the back (0) down the flank that faces the viewer (0.5) to the midline of the belly (1).
# ---------------------------------------------------------------------------------------------
SPECIES = {
    "humpback": dict(
        # the back and the belly line: (station, height above / depth below the axis)
        top=((0.0, 0.010), (0.02, 0.022), (0.06, 0.032), (0.11, 0.045), (0.15, 0.062), (0.18, 0.068), (0.25, 0.082),
             (0.35, 0.092), (0.50, 0.086), (0.62, 0.070), (0.72, 0.052), (0.82, 0.034), (0.92, 0.018), (0.97, 0.010),
             (1.0, 0.006)),
        bot=((0.0, 0.022), (0.015, 0.046), (0.06, 0.078), (0.12, 0.098), (0.2, 0.114), (0.30, 0.122), (0.45, 0.110),
             (0.56, 0.090), (0.66, 0.066), (0.75, 0.046), (0.85, 0.028), (0.93, 0.016), (1.0, 0.006)),
        dorsal=(0.665, 0.035, 0.013),     # dorsal fin: where it stands, its half length, its height
        knuckles=0.002,                   # bumps along the ridge of the tail stock
        shade=(0.6, 1.02),                # where dark turns to pale: on the throat .. on the tail stock
        pleats=9, pleat_from=0.61, pleat_to=0.56,    # throat grooves on one side: count, top edge, how far back
        mouth=(0.2, 0.44, 0.585),         # the mouth line: how far back it runs, its angle at the snout and there
        eye=(0.215, 0.6, 0.011),          # the eye: station, angle, radius
        knobs=True,                       # tubercles on the snout and the lower jaw
        fin=(0.29, 0.73, 0.31, 0.04),     # pectoral fins: station and angle of the root, length, half chord
        fluke=(0.955, 0.1, 0.17),         # flukes: station of the hinge, chord, half span
        dark=0.16, pale=0.62, fin_pale=0.66,
        period=(6.5, 8.5),                # seconds per beat of the flukes
    ),
    "sperm": dict(
        top=((0.0, 0.058), (0.02, 0.085), (0.12, 0.094), (0.28, 0.096), (0.42, 0.092), (0.56, 0.084), (0.66, 0.070),
             (0.76, 0.048), (0.86, 0.030), (0.94, 0.016), (1.0, 0.006)),
        bot=((0.0, 0.03), (0.02, 0.07), (0.1, 0.082), (0.24, 0.08), (0.3, 0.096), (0.45, 0.104), (0.58, 0.09),
             (0.7, 0.062), (0.8, 0.04), (0.9, 0.022), (1.0, 0.006)),
        dorsal=(0.66, 0.05, 0.014), knuckles=0.004, shade=(0.9, 1.1), pleats=0, pleat_from=1.0, pleat_to=0.0,
        mouth=(0.24, 0.9, 0.86), eye=(0.27, 0.6, 0.006), knobs=False,
        fin=(0.3, 0.74, 0.1, 0.03), fluke=(0.955, 0.1, 0.15), dark=0.15, pale=0.3, fin_pale=0.2,
        period=(7.0, 9.0),
    ),
}

N_TAB = 512          # samples in the profile tables
SOLO = 0.3           # depth below which a whale is only a silhouette


def _table(knots, soft=60):
    """A smooth profile through (station, value) knots as a table over [0, 1]."""
    xs, ys = zip(*knots)
    v = np.interp(np.linspace(0.0, 1.0, N_TAB), xs, ys)
    k = max(1, N_TAB // soft)
    c = np.cumsum(np.concatenate([[0.0], np.full(k, v[0]), v, np.full(k, v[-1])]))
    return (c[2 * k + 1:] - c[:-2 * k - 1]) / (2 * k + 1)


class Whale(Creature):
    """A whale.  kind: key of SPECIES; R: half the height of its body in pixels (it is about nine and a
    half of them long); (x, y): the middle of its body.  role "rare" (or a depth under SOLO) makes it a
    far silhouette.  It crosses the frame once and is done."""

    margin = 5.3         # half its length, in R: where the scene starts it
    entry = "side"
    haunt = (0.36, 0.58)
    FLUKE = (0.0, 1.6, 0.1)            # how the span of the flukes lies on screen: along the body, and up (see _flukes)
    TH0, TH1 = -0.8, math.pi + 1.0     # the angles around the body that the skin texture covers

    def __init__(self, rng, W, H, look, kind="humpback", R=20.0, depth=1.0, x=None, y=None, role="lead",
                 species=None, ghost=None, calf=None, mother=None):
        self.rng, self.W, self.H, self.look = rng, W, H, look
        self.kind, self.role, self.depth, self.R = kind, role, float(depth), float(R)
        sp = self.sp = SPECIES[species or (kind if kind in SPECIES else "humpback")]
        top, bot = _table(sp["top"]), _table(sp["bot"])
        u = np.linspace(0.0, 1.0, N_TAB)
        du, dl, dh = sp["dorsal"]                               # the dorsal fin: a low hook that leans back
        q = np.clip((u - (du - dl)) / (2 * dl), 0.0, 1.0)
        ridge = np.maximum(0.0, np.sin(TAU * 11 * (u - 0.7))) * smooth(0.7, 0.74, u) * smooth(0.95, 0.9, u)
        top = top + dh * np.sin(np.pi * q ** 1.7) ** 1.3 + sp["knuckles"] * ridge
        # a rounded snout, and a tail stock that runs out into the flukes
        cap = np.sqrt(1.0 - np.clip(1.0 - u / 0.02, 0.0, 1.0) ** 2) * np.clip((1.0 - u) / 0.035, 0.0, 1.0) ** 0.7
        top, bot = top * cap, bot * cap
        self.L = L = 2.0 * self.R / float((top + bot).max())
        self.pt, self.pb = (top * L).astype(F), (bot * L).astype(F)
        self.ghost = (kind == "shadow" or depth < SOLO) if ghost is None else bool(ghost)
        self.mother = mother
        # the path: one crossing, level or on a gentle slope, with a slow swell in height
        staged = x is not None and -0.05 * W <= x <= 1.05 * W
        self.dir = float(rng.choice((-1.0, 1.0))) if staged or x is None else (1.0 if x < W / 2 else -1.0)
        lo, hi = self.haunt if role != "rare" else (0.2, 0.62)
        self.x = float(x) if staged else (-0.5 * L - 3.0 if self.dir > 0 else W + 0.5 * L + 3.0)
        self.y0 = float(y) if staged and y is not None else float(rng.uniform(lo, hi)) * H
        self.x0 = self.x
        self.slope = float(rng.uniform(-0.05, 0.05))
        self.swell = (float(rng.uniform(0.012, 0.035)) * H, float(rng.uniform(0.03, 0.06)), float(rng.uniform(0, TAU)))
        self.speed = (W + L) / float(rng.uniform(105.0, 170.0))
        self.y, self.tilt = self.y0, 0.0
        self._roll = Drift(period=float(rng.uniform(20, 34)), seed=int(rng.integers(1 << 30)))
        # the beat: stroke and glide
        self.period = float(rng.uniform(*sp["period"])) * (0.7 if mother is not None else 1.0)
        self.bphase, self.rate = float(rng.uniform(0, TAU)), 1.0
        self.stroking, self.left, self.glide = True, float(rng.uniform(1.0, 2.0)), 0.0
        self.amp = 0.6
        self.sway = (L * (0.004 + 0.062 * smooth(0.42, 1.0, u) ** 1.5 - 0.006 * smooth(0.3, 0.0, u))).astype(F)
        self.lagu = (2.4 * (u - 0.3)).astype(F)
        # pectoral fins: sweep, droop and twist wander slowly
        self._fin = [Drift(period=float(rng.uniform(14, 26)), seed=int(rng.integers(1 << 30))) for _ in range(3)]
        self.fin_pose = (0.8, 0.6, 0.0)
        self.lid, self.blink_t = 0.0, float(rng.uniform(8, 30))
        self.acos = np.arccos(1.0 - 2.0 * np.linspace(0.0, 1.0, 1024))
        self.tex = None
        if not self.ghost:
            self._skin()
        self.cost = int(0.25 * min(L * 2.0 * self.R, W * H))
        self.leaving = self.done = False
        self.target = (self.x, self.y)
        self.env, self.t = None, 0.0
        self.delta = 0.25
        # a calf at its mother's side, when she passes at mid distance
        self.calf = None
        if calf is None:
            calf = role == "lead" and not staged and 0.45 < depth < 0.86 and rng.random() < 0.5
        if calf and mother is None:
            self.adopt()

    def adopt(self):
        """Give it a calf (also a debug hook: a whale staged by hand comes without one)."""
        rng = self.rng
        self.calf = Whale(rng, self.W, self.H, self.look, self.kind, R=0.45 * self.R, depth=self.depth, role="calf",
                          species=next(k for k, v in SPECIES.items() if v is self.sp), ghost=self.ghost, calf=False,
                          mother=self)
        self.calf_front = bool(rng.random() < 0.5)
        self.calf_at = (float(rng.uniform(0.0, 0.16)), float(rng.uniform(1.4, 1.75)))
        self._calf = Drift(period=float(rng.uniform(12, 20)), seed=int(rng.integers(1 << 30)))
        self.cost += self.calf.cost
        if self.env is not None:
            self.update(0.0, self.t, self.env)
        return self.calf

    # ------------------------------------------------------------------ the skin
    def _skin(self):
        """The skin as a texture over (angle around the body, station along it): how pale each patch is.
        Built once, at about one texel per pixel of the animal as it will be seen."""
        sp, rng, L, R = self.sp, self.rng, self.L, self.R
        Tu = int(np.clip(L * 1.1, 48, 1600))
        Tv = int(np.clip((self.TH1 - self.TH0) * R * 1.1, 24, 480))
        self.kv = Tv / (self.TH1 - self.TH0)
        u = ((np.arange(Tu) + 0.5) / Tu)[None, :]
        th = (self.TH0 + (np.arange(Tv) + 0.5) / Tv * (self.TH1 - self.TH0))[:, None]
        a = np.abs((th + np.pi) % TAU - np.pi) / np.pi                # angle from the ridge, either flank: 0..1
        seed = int(rng.integers(1 << 30))
        n1 = periodic_noise(Tv, Tu, beta=2.6, seed=seed)              # blotches
        n2 = periodic_noise(Tv, Tu, beta=2.0, seed=seed + 1)          # mottling
        # the mouth line runs from the snout back to under the eye
        mu, m0, m1 = sp["mouth"]
        am = m0 + (m1 - m0) * np.clip(u / mu, 0.0, 1.0) ** 1.5
        # countershading: a dark back, a pale throat and belly.  On the head the border is the mouth itself
        # (a dark upper jaw over a pale lower one); behind it wanders along the flank and sinks toward the tail
        s0, s1 = sp["shade"]
        edge = s0 + (s1 - s0) * smooth(0.46, 0.84, u) + 0.04 * np.sin(9.0 * u + 1.0) + 0.12 * (n1 - 0.5)
        edge = np.where(u < mu, am + 0.01, edge) if sp["pleats"] else edge
        pale = smooth(edge - 0.025, edge + 0.025, a)
        alb = sp["dark"] * (0.8 + 0.4 * n1) * (0.92 + 0.16 * n2) * (1.0 - pale) \
            + sp["pale"] * (0.8 + 0.2 * n1) * (0.85 + 0.3 * n2) * pale
        # throat pleats: long grooves from the chin back to the navel, the upper ones shorter
        if sp["pleats"]:
            p0 = sp["pleat_from"]
            k = (a - p0) / ((1.0 - p0) / sp["pleats"])
            ends = sp["pleat_to"] - 0.14 * np.clip(1.0 - k / sp["pleats"], 0.0, 1.0) ** 2 + 0.02 * np.sin(5.0 * k)
            inside = (k > -0.3) * smooth(0.012, 0.04, u) * smooth(ends, ends - 0.03, u)
            groove = np.clip(1.0 - np.abs((k % 1.0) - 0.5) / 0.14, 0.0, 1.0)
            alb *= 1.0 - 0.6 * groove * inside
        wa = max(1.3 / (np.pi * R), 0.006)
        on = smooth(mu + 0.012, mu, u) * (th > 0) * (th < np.pi)
        alb *= 1.0 - 0.85 * np.exp(-((a - am) / wa) ** 2) * on
        alb += 0.08 * np.exp(-((a - am - 2.6 * wa) / (1.5 * wa)) ** 2) * on
        self.tex = alb.astype(F)
        # small things, stamped: tubercles (a pale knob with a shaded foot), barnacles, scars
        self.beads = np.zeros((2, 0))
        hh = lambda uu: 0.5 * float(self.pt[int(uu * (N_TAB - 1))] + self.pb[int(uu * (N_TAB - 1))])
        spots = []                                              # station, angle (/pi), radius (lengths), light
        if sp["knobs"]:
            for row_a, n, u0, u1 in ((0.06, 7, 0.02, 0.15), (0.24, 6, 0.03, 0.14), (0.4, 5, 0.035, 0.12)):
                for uu in np.linspace(u0, u1, n) + rng.normal(0, 0.004, n):
                    spots.append((uu, row_a + rng.normal(0, 0.02), 0.0058, 0.2))
            for uu in np.linspace(0.025, 0.17, 8) + rng.normal(0, 0.004, 8):       # along the lower jaw
                spots.append((uu, m0 + (m1 - m0) * (uu / mu) ** 1.5 + 0.09 + rng.normal(0, 0.012), 0.005, 0.22))
        knobs = len(spots)
        for cu, ca, n in ((0.045, 0.84, 9), (0.07, 0.7, 6), (0.1, 0.93, 7), (0.33, 0.9, 6), (0.62, 0.88, 5)):
            if sp["pleats"]:                                     # barnacles: clusters on the chin and the belly
                for _ in range(n):
                    spots.append((cu + rng.normal(0, 0.012), ca + rng.normal(0, 0.035),
                                  rng.uniform(0.002, 0.0036), 0.5))
        for uu, aa, rr, lift in spots:
            self._stamp(uu, aa * np.pi, rr * L, hh(min(max(uu, 0.0), 1.0)), lift)
        sp_ = np.array(spots).reshape(-1, 4)
        self.beads = np.stack([sp_[:, 0], sp_[:, 1] * np.pi, np.where(np.arange(len(sp_)) < knobs, 0.6, 1.0)])
        # scars: pale scratches (some in parallel sets, the rakes of teeth) and a few round bites
        pu, pa = [], []
        for _ in range(int(np.clip(L / 12.0, 4, 34))):
            cu, ca = rng.uniform(0.18, 0.92), rng.uniform(0.08, 0.92)
            ln, ang = rng.uniform(0.012, 0.06), rng.normal(0.0, 0.5)
            for off in (np.arange(int(rng.choice((1, 1, 1, 1, 3)))) * 0.011):
                s = np.linspace(-0.5, 0.5, max(2, int(ln * L * 2)))
                pu.append(cu + s * ln * math.cos(ang) - off * math.sin(ang))
                pa.append(ca * np.pi + (s * ln * math.sin(ang) + off * math.cos(ang)) * L / max(hh(cu), 1.0))
        for _ in range(int(np.clip(L / 60.0, 1, 7))):
            cu, ca, rr = rng.uniform(0.25, 0.85), rng.uniform(0.3, 0.9), rng.uniform(0.0035, 0.006)
            s = np.linspace(0, TAU, max(6, int(TAU * rr * L * 2)))
            pu.append(cu + rr * np.cos(s))
            pa.append(ca * np.pi + rr * np.sin(s) * L / max(hh(cu), 1.0))
        pu, pa = np.concatenate(pu), np.concatenate(pa)
        j = np.clip((pu * Tu).astype(np.intp), 0, Tu - 1)
        i = np.clip(((pa - self.TH0) * self.kv).astype(np.intp), 0, Tv - 1)
        np.maximum.at(self.tex, (i, j), self.tex[i, j] + F(0.055))
        # the light that ripples over the back: a net of bright lines (two layers slide over each other)
        c = periodic_noise(256, 256, beta=3.0, seed=seed + 2)
        self.cst = (np.clip(1.0 - np.abs(c - 0.5) * 3.2, 0.0, 1.0) ** 1.5).astype(F)
        self.row = np.clip(((self.acos - self.TH0) * self.kv).astype(np.intp), 0, Tv - 1)

    def _stamp(self, cu, ca, r, hh, lift):
        """Add a small round bump to the skin texture at station cu, angle ca (radians), radius r pixels:
        paler on top, shaded underneath."""
        Tv, Tu = self.tex.shape
        j0, i0 = cu * Tu, (ca - self.TH0) * self.kv
        rj, ri = r * Tu / self.L, r / max(hh, 1.0) * self.kv
        ja, jb = max(0, int(j0 - 2 * rj) - 1), min(Tu, int(j0 + 2 * rj) + 2)
        ia, ib = max(0, int(i0 - 2 * ri) - 1), min(Tv, int(i0 + 2 * ri) + 2)
        if ja >= jb or ia >= ib:
            return
        dj = (np.arange(ja, jb) + 0.5 - j0)[None, :] / max(rj, 0.5)
        di = (np.arange(ia, ib) + 0.5 - i0)[:, None] / max(ri, 0.5)
        self.tex[ia:ib, ja:jb] += (lift * np.exp(-(dj * dj + di * di))
                                   - 0.5 * lift * np.exp(-(dj * dj + (di - 0.9) ** 2) * 1.6)).astype(F)
        np.clip(self.tex[ia:ib, ja:jb], 0.02, 1.0, out=self.tex[ia:ib, ja:jb])

    # ------------------------------------------------------------------ simulation
    def extent(self):
        return self.x, self.y, 0.0                     # (nobody is asked to make room for it)

    def song(self):
        """How much of it is in view (0..1) and where (-1 left .. 1 right): the scene has the audio
        answer a whale in view with far song.  Only humpbacks sing (a sperm whale clicks), so any other
        species is reported as silent."""
        if self.sp is not SPECIES["humpback"]:
            return 0.0, 0.0
        a, b = self.x - 0.5 * self.L, self.x + 0.5 * self.L
        seen = max(0.0, min(b, self.W) - max(a, 0.0)) / min(self.L, self.W)
        return min(1.0, seen) * (0.35 + 0.65 * self.depth), max(-1.0, min(1.0, self.x / self.W * 2.0 - 1.0))

    def update(self, dt, t, env):
        self.env, self.t = env, t
        rng, L = self.rng, self.L
        if self.mother is None:
            self.x += self.dir * self.speed * dt * (1.0 + 0.1 * self.amp * math.sin(2.0 * self.bphase))
            run = abs(self.x - self.x0)
            a, w, p = self.swell
            self.y = self.y0 + self.slope * run + a * math.sin(w * t + p)
            tilt = self.slope + a * w * math.cos(w * t + p) / max(self.speed, 0.05 * self.R)
            self.tilt = self.dir * max(-0.2, min(0.2, tilt))        # dy / dx of the spine on screen
            if (self.x - 0.66 * L > self.W + 4) if self.dir > 0 else (self.x + 0.66 * L < -4):
                self.done = self.calf is None or self.calf.gone()
        # stroke and glide: a beat or two of the flukes, then a long glide in which the tail only idles
        w = TAU / self.period
        if self.stroking:
            self.left -= self.rate * dt / self.period
            if self.left <= 0.0:
                self.stroking, self.glide = False, float(rng.uniform(4.0, 9.0))
        else:
            self.glide -= dt
            if self.glide <= 0.0:
                self.stroking, self.left = True, float(rng.uniform(1.0, 2.2))
        k = 1.0 - math.exp(-dt / 1.6)
        self.rate += ((1.0 if self.stroking else 0.3) - self.rate) * k
        self.amp += ((1.0 if self.stroking else 0.2) - self.amp) * k
        self.bphase = (self.bphase + self.rate * w * dt) % TAU
        # seen a little from below, more so the higher it passes; it rolls slowly
        self.delta = min(0.5, max(0.06, 0.2 + 0.55 * (0.5 - self.y / self.H))) + 0.07 * self._roll.step(dt)
        f = [d.step(dt) for d in self._fin]
        self.fin_pose = (0.8 + 0.3 * f[0], 0.62 + 0.3 * f[1] + 0.06 * self.amp * math.sin(self.bphase), 0.3 * f[2])
        self.blink_t -= dt
        if self.blink_t <= 0.0:
            self.blink_t = float(rng.uniform(16, 40))
        self.lid += ((1.0 if self.blink_t < 0.55 else 0.0) - self.lid) * (1.0 - math.exp(-dt / 0.22))
        c = self.calf
        if c is not None:                                   # the calf keeps to her side, a little behind her eye
            au, ah = self.calf_at
            wob = self._calf.step(dt)
            c.x = self.x + self.dir * (au + 0.04 * wob) * L
            c.y = self.y - (ah + 0.12 * math.sin(0.11 * t + 1.0)) * self.R
            c.dir, c.tilt = self.dir, self.tilt
            c.update(dt, t, env)

    def gone(self):
        return (self.x - 0.66 * self.L > self.W + 4) if self.dir > 0 else (self.x + 0.66 * self.L < -4)

    def leave(self):
        self.leaving = True                             # (it is always on its way out: nothing to hurry)

    # ------------------------------------------------------------------ geometry shared by the parts
    def _axis(self, u, x):
        """Height of the spine on screen at stations u (which sit at screen columns x)."""
        i = np.clip((u * (N_TAB - 1)).astype(np.intp), 0, N_TAB - 1)
        return self.y + self.tilt * (x - self.x) + self.sway[i] * (self.amp * np.sin(self.bphase - self.lagu[i])), i

    def _at(self, u, ang):
        """Screen position of the point of the skin at station u, angle ang (radians) around the body."""
        x = self.x + self.dir * (0.5 - u) * self.L
        ya, i = self._axis(np.asarray(u, F), np.asarray(x, F))
        top, bot = ya - self.pt[i], ya + self.pb[i]
        return x, 0.5 * (top + bot) - 0.5 * (bot - top) * np.cos(ang - self.delta)

    @staticmethod
    def _over(bufs, xa, ya, rgb, a, g):
        """Composite one part over what is already in the local buffers."""
        col, cov, gly, X0, Y0 = bufs
        sl = (slice(ya - Y0, ya - Y0 + a.shape[0]), slice(xa - X0, xa - X0 + a.shape[1]))
        k = 1.0 - a
        col[sl] *= k[..., None]
        col[sl] += rgb * a[..., None]
        cov[sl] = cov[sl] * k + a
        gly[sl] = gly[sl] * k + g * a

    @staticmethod
    def _grid(bufs, ox, oy, ax, ay, bx, by, pr, qr):
        """Pixels of the parallelogram origin + p a + q b (p in pr, q in qr) inside the local buffers, taken
        back to (p, q): returns the corner of the patch, p, q, and how many pixels one unit of each is."""
        _, cov, _, X0, Y0 = bufs
        h, w = cov.shape
        cx = [ox + p * ax + q * bx for p in pr for q in qr]
        cy = [oy + p * ay + q * by for p in pr for q in qr]
        xa, xb = max(X0, int(math.floor(min(cx))) - 1), min(X0 + w, int(math.ceil(max(cx))) + 2)
        ya, yb = max(Y0, int(math.floor(min(cy))) - 1), min(Y0 + h, int(math.ceil(max(cy))) + 2)
        det = ax * by - ay * bx
        if xa >= xb or ya >= yb or abs(det) < 1e-4:
            return None
        gx = (np.arange(xa, xb, dtype=F) + F(0.5 - ox))[None, :]
        gy = (np.arange(ya, yb, dtype=F) + F(0.5 - oy))[:, None]
        return xa, ya, (gx * by - gy * bx) / det, (gy * ax - gx * ay) / det, \
            abs(det) / math.hypot(bx, by), abs(det) / math.hypot(ax, ay)

    def _light(self):
        """Colours of the light from above and of the light the water scatters back, for this animal."""
        look = self.look
        sun = np.asarray(look["ray"], F)
        sun = sun / max(float(sun.max()), 1e-6) * (0.5 + 0.5 * min(1.5, look["rays"]))
        amb = np.asarray(look["top"], F)
        amb = 0.3 * amb / max(float(amb.max()), 1e-6) + np.array([0.36, 0.46, 0.52], F)
        return sun, amb

    # ------------------------------------------------------------------ render
    def draw(self, img, glow, t):
        if self.env is None:
            return
        c = self.calf
        if c is not None and not self.calf_front:
            c._draw(img, t)
        self._draw(img, t)
        if c is not None and self.calf_front:
            c._draw(img, t)

    def _draw(self, img, t):
        env, W, H, L, d = self.env, self.W, self.H, self.L, self.dir
        xh = self.x + d * 0.5 * L
        X0, X1 = max(0, int(min(xh, xh - d * 1.12 * L)) - 2), min(W, int(max(xh, xh - d * 1.12 * L)) + 3)
        Y0, Y1 = max(0, int(self.y - 0.3 * L)), min(H, int(self.y + 0.42 * L) + 1)
        if X0 >= X1 or Y0 >= Y1:
            return
        bufs = (np.zeros((Y1 - Y0, X1 - X0, 3), F), np.zeros((Y1 - Y0, X1 - X0), F),
                np.zeros((Y1 - Y0, X1 - X0), F), X0, Y0)
        sun, amb = self._light()
        if self.ghost:                                    # a far shape: the colour of the haze, barely shaded
            sun = amb = np.asarray(env.haze, F) * 0.42
        self._fin_part(bufs, -1.0, sun, amb)
        self._flukes(bufs, sun, amb)
        cols = self._body(bufs, sun, amb, t)
        if not self.ghost:
            self._eye(bufs, sun, amb)
        self._fin_part(bufs, 1.0, sun, amb)
        col, cov, gly = bufs[:3]
        col /= np.maximum(cov, 1e-3)[..., None]
        if self.ghost:
            cov *= 0.62
        else:                                             # distance: a solid body does not dim, it greys toward
            k = 0.75 * (1.0 - self.depth)                 # the haze and lets the water's own light veil it
            if k > 0.02:
                tint = np.asarray(env.haze, F) / max(float(env.haze.max()), 1e-6)
                col = col * (1.0 - k) + col.max(axis=-1, keepdims=True) * (tint * k)
            cov *= env.veil(self.depth)
        env.paint(img, X0, Y0, col, cov, glyph=gly)
        if env.ink is not None and not self.ghost and cols is not None:
            self._ink(cols)

    def _body(self, bufs, sun, amb, t):
        """The trunk: per column a station and the back and belly line; per pixel an angle around the body."""
        env, L, d = self.env, self.L, self.dir
        cov, X0, Y0 = bufs[1], bufs[3], bufs[4]
        h, w = cov.shape
        xh = self.x + d * 0.5 * L
        xa, xb = max(X0, int(math.floor(min(xh, xh - d * L)))), min(X0 + w, int(math.ceil(max(xh, xh - d * L))) + 1)
        if xa >= xb:
            return None
        xs = np.arange(xa, xb, dtype=F) + F(0.5)
        u = (xh - xs) * F(d / L)
        live = (u >= 0.0) & (u <= 1.0)
        ya, ui = self._axis(u, xs)
        top, bot = ya - self.pt[ui], ya + self.pb[ui]
        if not live.any():
            return None
        y_a = max(Y0, int(math.floor(float(top[live].min()))))
        y_b = min(Y0 + h, int(math.ceil(float(bot[live].max()))) + 1)
        if y_a >= y_b:
            return None
        ys = (np.arange(y_a, y_b, dtype=F) + F(0.5))[:, None]
        hgt = np.maximum(bot - top, F(1e-3))[None, :]
        T = np.clip((ys - top[None, :]) / hgt, 0.0, 1.0)
        a = np.clip(ys - top[None, :] + 0.5, 0.0, 1.0) * np.clip(bot[None, :] - ys + 0.5, 0.0, 1.0) * live[None, :]
        nup = 1.0 - 2.0 * T                               # the surface normal: its share upward ...
        nz = 2.0 * np.sqrt(T * (1.0 - T))                 # ... and toward the viewer
        lam = np.clip(0.8 * nup + 0.55 * nz - 0.05, 0.0, 1.0)
        if self.tex is None:                              # a far shape: the back a little lighter than the belly
            rgb = (0.25 + 0.9 * lam)[..., None] * sun
            self._over(bufs, xa, y_a, rgb, a, np.zeros_like(a))
            return None
        Tv, Tu = self.tex.shape
        ti = self.row[(T * 1023.0).astype(np.intp)] + int(self.delta * self.kv)
        np.clip(ti, 0, Tv - 1, out=ti)
        tj = np.clip((u * Tu).astype(np.intp), 0, Tu - 1)[None, :]
        alb = self.tex[ti, tj]
        # light from above: the scene's own shafts fall on the back, and a net of ripples slides over it
        rays = env.rays[y_a:y_b, xa:xb]
        cj = (u * (L * 0.45)).astype(np.intp)[None, :]
        ci = ti >> 1
        rip = 0.5 * (self.cst[(ci + int(t * 2.0)) & 255, (cj + int(t * 1.3)) & 255]
                     + self.cst[(ci - int(t * 1.1) + 77) & 255, (cj - int(t * 1.7) + 31) & 255])
        rim = 0.9 * np.exp(np.minimum(top[None, :] - ys, 0.0) / max(1.2, 0.02 * self.R))   # the ridge catches the light
        lit = (lam * (0.6 + 1.1 * rip) + rim) * (0.4 + 2.2 * rays)
        sky = (0.2 + 0.14 * T) * (1.0 - 0.6 * smooth(0.86, 1.0, T))        # (the underside darkens toward its edge)
        rgb = alb[..., None] * (lit[..., None] * sun + sky[..., None] * amb)
        # ASCII: broad dark skin stays calm; what is pale or catches the light writes the letters (the ripples only
        # tint the skin behind them: a net of light sliding over the back would make its letters boil)
        g = np.clip(0.1 + 0.5 * smooth(0.25, 0.55, alb) + 0.22 * (lam + rim) * (0.4 + 2.2 * rays), 0.1, 0.6)
        self._over(bufs, xa, y_a, rgb, a, g)
        return xa, xs, u, live, top, bot

    def _eye(self, bufs, sun, amb):
        """The eye: a dark ball in a shaded socket, a pale lower lid, a point of light; it blinks slowly."""
        sp = self.sp
        eu, ea, er = sp["eye"]
        re = er * self.L
        ang = ea * np.pi - self.delta
        if re < 0.6 or not 0.15 < ang < np.pi - 0.15:
            return
        ex, ey = self._at(eu, ea * np.pi)
        ex, ey = float(ex), float(ey)
        g = self._grid(bufs, ex, ey, 1.0, 0.0, 0.0, 1.0, (-3.2 * re, 3.2 * re), (-3.2 * re, 3.2 * re))
        if g is None:
            return
        xa, ya, px, py = g[:4]
        r = np.hypot(px, py)
        skin = self.sp["dark"] * (0.3 * sun + 0.2 * amb)
        ball = np.clip(re + 0.5 - r, 0.0, 1.0)
        lidy = -re + 2.0 * re * self.lid                    # the upper lid comes down
        shut = np.clip(lidy - py + 0.5, 0.0, 1.0) * ball
        rgb = np.empty(r.shape + (3,), F)
        rgb[:] = skin * 0.45                                # socket
        iris = np.array([0.02, 0.024, 0.03], F) \
            + np.array([0.04, 0.035, 0.025], F) * smooth(0.45, 0.8, r / re)[..., None]
        glint = np.exp(-(((px + 0.38 * re) ** 2 + (py + 0.42 * re) ** 2) / max(0.045 * re * re, 0.16)))
        iris = iris + (glint * 0.45)[..., None] * np.array([0.6, 0.85, 1.0], F)
        m = (ball * (1.0 - shut))[..., None]
        rgb = rgb * (1.0 - m) + iris * m
        lid = np.exp(-((r - 1.5 * re) / max(0.3 * re, 0.6)) ** 2) * smooth(-0.6 * re, 0.4 * re, py)   # pale lower lid
        rgb += (0.5 * lid)[..., None] * (self.sp["pale"] * (0.25 * sun + 0.3 * amb))
        a = np.maximum(ball, 0.75 * np.exp(-(r / (1.8 * re)) ** 2))
        self._over(bufs, xa, ya, rgb, a, np.clip(glint * 2.0 * (1.0 - shut) + 0.6 * lid, 0.0, 1.0))
        self.eye_at = (ex - 0.38 * re, ey - 0.42 * re, (1.0 - self.lid) * min(1.0, re / 2.0))

    def _flukes(self, bufs, sun, amb):
        """The flukes: one swept, notched planform, seen from below; the blade on the viewer's side reaches
        up toward us, the far one down and away.  It pitches with the beat, a quarter turn behind the tail."""
        sp, L, d = self.sp, self.L, self.dir
        hu, chord, span = sp["fluke"]
        hx = self.x + d * (0.5 - hu) * L
        hy, i = self._axis(np.asarray(hu, F), np.asarray(hx, F))
        hy = float(hy)
        pitch = 0.55 * self.amp * math.cos(self.bphase - float(self.lagu[i]) - 0.5) + d * self.tilt
        cl, S = chord * L, span * L
        ax, ay = -d * cl * math.cos(pitch), -cl * math.sin(pitch)      # (pitch > 0: the trailing edge is up)
        fx, fu, f0 = self.FLUKE
        up = fu * math.sin(self.delta) + f0
        for side, k in ((-1.0, 0.86), (1.0, 1.12)):         # far blade, near blade (a little perspective)
            bx, by = -d * fx * S * k * side, -S * k * up * side
            g = self._grid(bufs, hx, hy, ax, ay, bx, by, (-0.05, 1.05), (0.0, 1.02))
            if g is None:
                continue
            xa, ya, P, Q, sp_, sq_ = g
            Qc = np.clip(Q, 0.0, 1.0)
            lead = 0.9 * Qc ** 1.15                          # swept leading edge; trailing edge with a notch
            trail = 0.74 + 0.54 * Qc - 0.36 * Qc * Qc + 0.012 * np.sin(31.0 * Qc) * (Qc > 0.12)
            a = np.clip((P - lead) * sp_ + 0.5, 0.0, 1.0) * np.clip((trail - P) * sp_ + 0.5, 0.0, 1.0) \
                * np.clip((1.0 - Q) * sq_ + 0.5, 0.0, 1.0) * np.clip(Q * sq_ + 1.0, 0.0, 1.0)
            if self.ghost:
                rgb = np.broadcast_to(0.5 * sun, a.shape + (3,))
                self._over(bufs, xa, ya, rgb, a, np.zeros_like(a))
                continue
            # the underside: pale in the middle, dark along the edges and at the tips (every whale's own pattern)
            rim = np.maximum(smooth(0.5, 0.95, Qc), smooth(0.25, 0.0, (trail - P)) * 0.8)
            alb = sp["pale"] * 0.8 * (1.0 - rim) + sp["dark"] * 1.1 * rim
            shade = (0.2 + 0.1 * (side > 0)) + 0.2 * max(0.0, -math.sin(pitch))
            rgb = alb[..., None] * (shade * (sun * 0.6 + amb))
            self._over(bufs, xa, ya, rgb, a, np.clip(alb * 1.5, 0.2, 1.0))

    def _fin_pose(self, side):
        """A pectoral fin: where its root is, and its span and chord vectors on screen (pixels)."""
        sp, L, d, delta = self.sp, self.L, self.dir, self.delta
        fu, fa, flen, fch = sp["fin"]
        sweep, droop, twist = self.fin_pose
        rx, ry = self._at(fu, side * fa * np.pi)
        cd, sd = math.cos(delta), math.sin(delta)
        # in the body's frame (forward, up, toward the viewer): the fin points out, down and back
        v = np.array([-math.sin(sweep) * math.cos(droop), -math.sin(droop), side * math.cos(sweep) * math.cos(droop)])
        fwd = np.array([1.0, 0.0, 0.0])
        w = fwd - v * float(fwd @ v)
        w /= max(float(np.linalg.norm(w)), 1e-6)
        w = w * math.cos(twist) + np.cross(v, w) * math.sin(twist)
        n = np.cross(v, w)
        proj = lambda q: (d * q[0], -(q[1] * cd + q[2] * sd))
        ax, ay = proj(v * (flen * L))
        bx, by = proj(w * (fch * L))
        facing = -n[1] * sd + n[2] * cd                         # > 0: the face with normal n looks at the viewer
        nup = n[1] if facing > 0 else -n[1]                     # how much the face we see looks up
        return float(rx), float(ry), ax, ay, bx, by, nup

    @staticmethod
    def _fin_edges(P):
        """Outline of a pectoral fin over its span P (0 root .. 1 tip), across the chord: the trailing edge
        and the knobbed leading edge.  The blade curves back toward its tip."""
        c = (0.55 + 0.45 * smooth(0.0, 0.25, P)) * np.clip(1.0 - P ** 2.2, 0.0, 1.0) ** 0.75 * (1.0 - 0.25 * P)
        mid = -0.75 * P * P
        knob = 0.16 * np.abs(np.sin(np.pi * 6.5 * P ** 0.85)) ** 1.5 * np.clip(1.0 - P, 0.0, 1.0) ** 0.3
        return mid - c, mid + c + knob

    def _fin_part(self, bufs, side, sun, amb):
        sp = self.sp
        rx, ry, ax, ay, bx, by, nup = self._fin_pose(side)
        g = self._grid(bufs, rx, ry, ax, ay, bx, by, (-0.02, 1.02), (-1.8, 1.3))
        if g is None:
            return
        xa, ya, P, Q, sp_, sq_ = g
        Pc = np.clip(P, 0.0, 1.0)
        lo, hi = self._fin_edges(Pc)
        a = np.clip((Q - lo) * sq_ + 0.5, 0.0, 1.0) * np.clip((hi - Q) * sq_ + 0.5, 0.0, 1.0) \
            * np.clip(P * sp_ + 0.5, 0.0, 1.0) * np.clip((1.0 - P) * sp_ + 0.5, 0.0, 1.0)
        if self.ghost:
            self._over(bufs, xa, ya, np.broadcast_to((0.6 if side > 0 else 0.35) * sun, a.shape + (3,)), a,
                       np.zeros_like(a))
            return
        # pale, with a darker root, dark knobs along the leading edge, and faint streaks along the span
        rel = (Q - lo) / np.maximum(hi - lo, 1e-3)
        alb = sp["fin_pale"] * (0.9 + 0.1 * np.sin(11.0 * rel + 3.0 * Pc)) * (0.6 + 0.4 * smooth(0.0, 0.1, Pc)) \
            * (1.0 - 0.45 * smooth(0.82, 1.0, rel)) + sp["dark"] * smooth(0.08, 0.0, Pc)
        shade = 0.2 + 0.5 * max(0.0, nup) if side > 0 else 0.12 + 0.25 * max(0.0, nup)
        rays = self.env.rays[ya:ya + a.shape[0], xa:xa + a.shape[1]]
        round_ = 0.75 + 0.25 * np.sin(np.pi * np.clip(rel, 0.0, 1.0))        # (a blade is thickest along its middle)
        rgb = alb[..., None] * (((shade * (0.5 + 1.1 * rays)) * round_)[..., None] * sun
                                + (0.2 * round_)[..., None] * amb)
        self._over(bufs, xa, ya, rgb, a, np.clip(alb * 1.6, 0.2, 1.0) * (1.0 if side > 0 else 0.5))

    def _ink(self, cols):
        """ASCII line art: the back and the belly line, the throat pleats, the lower lip, the leading edge
        of the near fin, and round glyphs for tubercles, barnacles and the glint in the eye."""
        env, sp = self.env, self.sp
        xa, xs, u, live, top, bot = cols
        if int(live.sum()) < 3:
            return
        # (painted geometry has pixel k cover k .. k + 1; the ink, like the clouds, has it centred on k)
        x, u, top, bot = xs[live] - 0.5, u[live], top[live] - 0.5, bot[live] - 0.5
        one = np.ones_like(x)
        env.stroke(x, top, one, np.gradient(top), 0.5 * one)
        env.stroke(x, bot, one, np.gradient(bot), 0.35 * one)
        mid, half = 0.5 * (top + bot), 0.5 * (bot - top)
        if sp["pleats"]:                                    # every pleat is a line of constant angle
            p0 = sp["pleat_from"]
            k = np.arange(sp["pleats"] * 2)[:, None]
            ang = (p0 + (k + 0.0) * (1.0 - p0) / sp["pleats"]) * np.pi - self.delta
            ends = sp["pleat_to"] - 0.14 * np.clip(1.0 - k / sp["pleats"], 0.0, 1.0) ** 2
            y = mid[None, :] - half[None, :] * np.cos(ang)
            ok = (ang > 0.25) & (ang < np.pi - 0.08) & (u[None, :] > 0.03) & (u[None, :] < ends) & (half[None, :] > 2.0)
            xx = np.broadcast_to(x[None, :], y.shape)
            env.stroke(xx[ok], y[ok], np.ones(int(ok.sum())), np.gradient(y, axis=1)[ok], np.full(int(ok.sum()), 0.6))
        mu, m0, m1 = sp["mouth"]                            # the lip under the mouth line
        ang = (m0 + (m1 - m0) * np.clip(u / mu, 0.0, 1.0) ** 1.5 + 0.03) * np.pi - self.delta
        ok = (u < mu) & (ang > 0.2) & (ang < np.pi - 0.1)
        y = mid - half * np.cos(ang)
        env.stroke(x[ok], y[ok], one[ok], np.gradient(y)[ok], 0.5 * one[ok])
        rx, ry, ax, ay, bx, by, _ = self._fin_pose(1.0)     # the near fin's knobbed leading edge
        P = np.linspace(0.0, 1.0, max(4, int(math.hypot(ax, ay))))
        lo, hi = self._fin_edges(P)
        for e in (lo, hi):
            ex, ey = rx + P * ax + e * bx - 0.5, ry + P * ay + e * by - 0.5
            env.stroke(ex, ey, np.gradient(ex), np.gradient(ey), np.full(len(P), 0.6))
        if self.beads.shape[1]:
            bu, ba, bw = self.beads
            ok = (ba - self.delta > 0.2) & (ba - self.delta < np.pi - 0.15)
            bx_, by_ = self._at(bu[ok], ba[ok])
            env.bead(bx_ - 0.5, by_ - 0.5, bw[ok] * (0.5 if self.L < 150 else 1.0))
        e = getattr(self, "eye_at", None)
        if e is not None and e[2] > 0.3:
            env.bead(np.array([e[0] - 0.5]), np.array([e[1] - 0.5]), np.array([1.2 * e[2]]))


# kind -> class, for the scene's CREATURES table
KINDS = dict(humpback=Whale, sperm=Whale, shadow=Whale)
