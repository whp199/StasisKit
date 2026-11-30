# SPDX-License-Identifier: AGPL-3.0-or-later
"""What moves in the HYDROPONICS BAY at night.

  * birds     small flocks that cross the sky every minute or so (every few of
              them straight across the moon), an owl that glides low over the
              path every two or three minutes, and a pair of songbirds that keep
              just ahead of the walker, flitting from perch to perch and singing
              (they pick perches the last frame shows in the open, towards the
              middle of the view, and move on when the walk brings leaves
              between us and them).
              A flying bird is a handful of discs built around its velocity: a
              body and two jointed wings whose outer half lags the inner, banked
              into its turns.  They go through the same depth buffer as the
              plants, so a bird can pass behind a tree.  The flocks are
              silhouettes: drawn as a darker shade of whatever is behind them,
              they show on the night haze and are black against the moon.  The
              songbirds are painted instead, a few pixels each, from a side-on
              silhouette in their own colours (paint_songbirds).  In ASCII mode a
              bird too small to read as a shape is a little glyph figure of its
              wing beat ( v - ^ ,  \\_v_/ ,  o> on its perch): see sprites();
  * petals    and leaves shed by the trees near the camera, tumbling on the
              breeze, in flurries when a gust reaches them;
  * lights    fireflies (or the drifting spores of the luminous garden), moths
              looping round the lamps (pale, lit by the lamp, brightest as they
              swing close), and pollen motes catching the moonlight.
              These are added as soft glows after the scene is drawn, each tested
              against the depth buffer, and mirrored in the water.

When a bird that can be seen calls or takes wing nearby, the scene emits a
"bird" audio event, panned to where the bird is on screen - sparingly, for a
view to fall asleep to (about two a minute in all): a songbird's phrase every
minute or two, a call from every other flock, the owl's call as it comes, and
the sound of wings only when the owl passes close (once a minute and a half at
most).
"""

import math

import numpy as np

UP = np.array([0.0, 1.0, 0.0])
NFLY = 44            # most fireflies / spores
NPET = 200           # most petals in the air or lying fresh on the ground
NMOTE = 30
SONG_LEN = 0.30      # a songbird is painted this long, beak to tail (m): twice life size, to be seen across the garden
SONG_FEET = 0.11     # ... with its body's middle this far above the twig it sits on (m)


def _glow_stencil(sigma, R):
    oy, ox = np.mgrid[-R:R + 1, -R:R + 1]
    w = np.exp(-(ox * ox + oy * oy) / (2 * sigma * sigma))
    w[R, R] = 0.0                                   # the core is added separately (bilinear)
    keep = w > 0.03
    return ox[keep].astype(np.int32), oy[keep].astype(np.int32), w[keep].astype(np.float32)


GLOWS = [_glow_stencil(0.75, 1), _glow_stencil(1.2, 3), _glow_stencil(2.1, 5)]


def bird_discs(pos, vel, phase, amp, span, roll, pale=0.0):
    """Discs of n birds: (n * 34, 3) positions, radii and a 0..1 'underside' weight.
    pos, vel (n, 3); phase, amp, span, roll (n,)."""
    n = len(pos)
    f = vel / np.maximum(np.linalg.norm(vel, axis=1, keepdims=True), 1e-6)
    r = np.cross(np.broadcast_to(UP, f.shape), f)
    r /= np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-6)
    u = np.cross(f, r)
    cr, sr = np.cos(roll)[:, None], np.sin(roll)[:, None]
    r, u = r * cr + u * sr, u * cr - r * sr
    half = (span * 0.5)[:, None]
    # wings: the inner half leads, the outer half follows a beat behind and droops on the way up
    s = np.linspace(0.12, 1.0, 7)[None, :]
    a1 = (0.16 + amp * 0.85 * np.sin(phase))[:, None]
    a2 = a1 + (amp * 0.75 * np.sin(phase - 1.1) - 0.22)[:, None]
    inner = np.minimum(s, 0.5)
    outer = np.maximum(s - 0.5, 0.0)
    wx = (inner * np.cos(a1) + outer * np.cos(a2)) * half           # out along the wing
    wy = (inner * np.sin(a1) + outer * np.sin(a2)) * half           # up
    wz = -0.22 * s * s * half                                       # swept back
    chord = 0.30 * (1.0 - 0.6 * s * s) * half
    P, R, Uw = [], [], []
    for side in (-1.0, 1.0):
        for ck in (0.35, -0.45):
            q = (pos[:, None, :] + r[:, None, :] * (side * wx)[..., None] + u[:, None, :] * wy[..., None]
                 + f[:, None, :] * (wz + ck * chord)[..., None])
            P.append(q)
            R.append(np.broadcast_to(0.095 * half * (1.15 - 0.5 * s), wx.shape))
            Uw.append(np.broadcast_to(1.0 - 0.6 * s, wx.shape))
    b = np.array([0.34, 0.2, 0.04, -0.14, -0.3, -0.42])[None, :] * half * 0.9      # nose to tail
    P.append(pos[:, None, :] + f[:, None, :] * b[..., None] - u[:, None, :] * (0.03 * half)[..., None])
    R.append(np.array([0.085, 0.11, 0.125, 0.11, 0.07, 0.08])[None, :] * half)
    Uw.append(np.broadcast_to(np.array([0.5, 0.9, 1.0, 1.0, 0.7, 0.4])[None, :], (n, 6)))
    return (np.concatenate([p.reshape(n, -1, 3) for p in P], 1).reshape(-1, 3),
            np.concatenate([x.reshape(n, -1) for x in R], 1).ravel(),
            np.concatenate([x.reshape(n, -1) for x in Uw], 1).ravel())


class Fauna:
    def __init__(self, garden):
        self.g = g = garden
        rng = g.rng
        self.fly = np.zeros((NFLY, 3))                    # fireflies: world positions
        self.fly_ph = rng.uniform(0, 1, NFLY)
        self.fly_T = rng.uniform(2.6, 5.2, NFLY)
        self.fly_w = rng.uniform(0, 6.28, (NFLY, 6))
        self.fly_on = np.zeros(NFLY, bool)
        self.fly_a = np.zeros(NFLY)                       # ... how far each has faded in (0..1)
        self.fly_go = np.zeros(NFLY, bool)                # ... and which are fading out, to free their slot
        self._hi = 2.8                                    # ... the height they drift up to
        self.fly_hue = rng.random(NFLY)
        self.pet = np.zeros((NPET, 3))                    # petals: world positions
        self.pet_v = np.zeros((NPET, 3))
        self.pet_c = np.zeros((NPET, 3), np.float32)
        self.pet_life = np.zeros(NPET)                    # > 0 falling or lying; counts down once landed
        self.pet_ph = rng.uniform(0, 6.28, NPET)
        self.pet_r = np.full(NPET, 0.022, np.float32)
        self.mote = rng.uniform(0, 1, (NMOTE, 3))
        self.mote_ph = rng.uniform(0, 6.28, NMOTE)
        self.src = None                                   # petal sources near the camera
        self.src_t = -1.0
        self.flocks = []
        self.owl = None
        self.song = []                                    # the songbirds
        self.next_flock = rng.uniform(8.0, 20.0)
        self.next_owl = rng.uniform(50.0, 100.0)
        self.next_song = rng.uniform(12.0, 24.0)
        self.flurry = 0.0                                 # a gust is shaking extra petals loose (1 -> 0)
        self._wings_t = -99.0                             # when wings were last heard (an owl passing close)
        self._nflock = 0                                  # flocks so far (every other one calls)
        self.events = []
        self._ffcount = 0.0

    def reset(self):
        """Forget everything that lives in the old garden (variant change, jump)."""
        self.fly_on[:] = False
        self.fly_go[:] = False
        self.fly_a[:] = 0.0
        self.pet_life[:] = 0.0
        self.flocks = []
        self.owl = None
        self.song = []
        self.src = None

    # ------------------------------------------------------------------ helpers
    def _screen(self, cam, p):
        """Screen x in -1 .. 1 and depth of a world point, or None when it is not in view."""
        dx, dz = p[0] - cam.cx, p[2] - cam.cz
        zc = dx * cam.sn + dz * cam.cs
        if zc < 0.5:
            return None
        sx = (dx * cam.cs - dz * cam.sn) / zc * cam.f / (cam.W * 0.5)
        sy = cam.hor - (p[1] - cam.eye) * cam.f / zc
        if abs(sx) > 1.0 or not (0 <= sy < cam.H):
            return None
        return sx, zc

    def _emit(self, cam, kind, p, gain=1.0):
        s = self._screen(cam, p)
        if s is not None:
            self.g.emit("bird", layer="ambience", kind=kind, pan=float(np.clip(s[0], -1, 1)),
                        vel=float(np.clip(gain * (1.15 - s[1] / 45.0), 0.12, 1.0)))
            return True
        return False

    # ------------------------------------------------------------------ simulation
    def update(self, dt, cam):
        g, rng, t = self.g, self.g.rng, self.g.t
        th = g.planter.theme_now(g.cz + 8.0)
        self._fireflies(dt, cam, th)
        self._petals(dt, cam, th)
        self._birds(dt, cam, th)

    def _fireflies(self, dt, cam, th):
        g, rng, t = self.g, self.g.rng, self.g.t
        spores = th.get("spores", 0.0)
        want = th.get("fire", 8) * (1.0 + 0.8 * spores) * (1.6 if g.variant_name == "fern grotto" else 1.0)
        want = min(NFLY, want)
        self._ffcount += (want - self._ffcount) * min(1.0, dt * 0.2)
        on, a, going = self.fly_on, self.fly_a, self.fly_go
        k = int(round(self._ffcount))
        # those left behind (or too many) fade out and free their slot when dark; free slots light up ahead,
        # fading in from nothing (each is drawn times its fade a, see lights)
        going |= on & ((self.fly[:, 2] < g.cz - 1.0) | (self.fly[:, 2] > g.cz + 48.0))
        stay = np.flatnonzero(on & ~going)
        if len(stay) > k:
            going[stay[k:]] = True
        a += np.where(going, -dt / 1.6, dt / 1.6)
        np.clip(a, 0.0, 1.0, out=a)
        gone = going & (a <= 0.0)
        on[gone] = going[gone] = False
        new = np.flatnonzero(~on)[:max(0, k - len(stay))]
        if len(new):
            m = len(new)
            first = len(stay) < 3 and self._ffcount > 3        # a fresh garden: scatter them through the view
            z = g.cz + (rng.uniform(3.0, 44.0, m) if first else rng.uniform(26.0, 46.0, m))
            x = g.path_x(z) + rng.uniform(-13.0, 13.0, m)
            self.fly[new] = np.stack([x, rng.uniform(0.25, 2.4, m) ** 1.0, z], 1)
            self.fly_ph[new] = rng.uniform(0, 1, m)
            on[new], a[new] = True, 0.0
        w = self.fly_w
        v = np.stack([np.sin(t * 0.31 + w[:, 0]) + 0.6 * np.sin(t * 0.83 + w[:, 1]),
                      0.45 * np.sin(t * 0.47 + w[:, 2]) + 0.3 * np.sin(t * 1.1 + w[:, 3]),
                      np.sin(t * 0.27 + w[:, 4]) + 0.6 * np.sin(t * 0.71 + w[:, 5])], 1) * 0.22
        v[:, 1] += 0.16 * spores                                 # spores drift upward
        self.fly += v * dt
        # one that has drifted up out of the garden starts again near the ground (it has faded out up there and
        # fades in down here, see lights)
        self._hi = hi = 2.8 + 2.5 * spores
        top = self.fly[:, 1] > hi
        self.fly[top, 1] = 0.15
        self.fly[:, 1] = np.maximum(self.fly[:, 1], 0.15)
        self.fly_ph += dt / self.fly_T

    def _petals(self, dt, cam, th):
        g, rng, t = self.g, self.g.rng, self.g.t
        # which trees near the camera are shedding (refreshed twice a second)
        if t - self.src_t > 0.5 or self.src is None:
            self.src_t = t
            live = np.flatnonzero(g.ialive & g.iprim)
            src = []
            for i in live[(g.iz[live] > g.cz - 3.0) & (g.iz[live] < g.cz + 26.0)]:
                m = g.bank.models[g.imodel[i]]
                rate = m.info.get("petals", 0.0)
                if rate <= 0:
                    continue
                G = float(g.iG[i])
                if "g0" in m.info and m.info.get("kind") == "tree":         # only while it is in blossom
                    rate *= float(np.clip((G - 0.85) * 4.0, 0.0, 1.0) * np.clip((1.7 - G) * 3.0, 0.0, 1.0))
                rate *= float(g.iapp[i])                                     # (once it is there, see Garden._appear)
                if rate > 0.01:
                    cx_, cy_, cz_, cr_ = m.crown
                    sc = float(g.isc[i])
                    c, s = math.cos(g.iyaw[i]), math.sin(g.iyaw[i])
                    src.append((g.ix[i] + (cx_ * c + cz_ * s) * sc, cy_ * float(g.iscy[i]),
                                g.iz[i] + (cz_ * c - cx_ * s) * sc, cr_ * sc, rate)
                               + tuple(m.info.get("petal", (1.0, 0.8, 0.9))))
            self.src = np.array(src) if src else None
        self.flurry = max(0.0, self.flurry - dt / 9.0)
        gust = g.wind
        life = self.pet_life
        if self.src is not None:
            amount = th.get("petals", 0.0) + th.get("leaves", 0.0) * 0.35 + 0.15
            rates = self.src[:, 4] * amount * (0.9 * (0.6 + gust + 4.0 * math.sin(math.pi * self.flurry) ** 2))
            n_new = int(rng.poisson(min(12.0, rates.sum() * dt)))
            free = np.flatnonzero(life <= 0)[:n_new]
            if len(free) and rates.sum() > 0:
                m = len(free)
                s = self.src[rng.choice(len(self.src), m, p=rates / rates.sum())]
                d = rng.normal(0, 1, (m, 3))
                d /= np.linalg.norm(d, axis=1, keepdims=True)
                d[:, 1] = -np.abs(d[:, 1]) * 0.5
                self.pet[free] = s[:, :3] + d * s[:, 3:4] * rng.uniform(0.5, 1.0, (m, 1))
                self.pet_v[free] = np.stack([rng.uniform(0.05, 0.3, m), -rng.uniform(0.28, 0.55, m),
                                             rng.uniform(-0.1, 0.15, m)], 1)
                self.pet_c[free] = s[:, 5:8] * rng.uniform(0.8, 1.1, (m, 1))
                self.pet_r[free] = np.where(s[:, 5] > s[:, 6] * 1.05, 0.021, 0.034)     # petals are smaller than leaves
                life[free] = 100.0
        air = (life > 50.0)
        if air.any():
            ph = self.pet_ph[air] + t * 2.1
            wob = np.stack([np.sin(ph) * 0.35, 0.12 * np.sin(ph * 1.7), np.cos(ph * 0.8) * 0.3], 1)
            wind = np.array([0.5, 0.0, 0.2]) * (0.3 + gust + 1.6 * math.sin(math.pi * self.flurry) ** 2)
            self.pet[air] += (self.pet_v[air] + wob + wind) * dt
            land = air & (self.pet[:, 1] < 0.02)
            self.pet[land, 1] = 0.02
            life[land] = rng.uniform(5.0, 9.0, int(land.sum()))
        lying = (life > 0) & (life <= 50.0)
        life[lying] -= dt
        life[(self.pet[:, 2] < g.cz - 2.0)] = 0.0

    # ------------------------------------------------------------------ birds
    def spawn_flock(self, cam, mode=None, n=None):
        """A small flock in a loose V.  mode: "away" (over our heads towards the horizon), "toward"
        (out of the haze, over us), "cross" (slanting across the sky) or "moon" (across the moon)."""
        g, rng = self.g, self.g.rng
        mode = mode or ("away", "toward", "cross", "moon")[int(np.searchsorted([0.22, 0.4, 0.7], rng.random()))]
        mx, my, mz = g.moon.dir
        if mode == "moon" and mx * math.sin(cam.yaw) + mz * math.cos(cam.yaw) < 0.75:
            mode = "cross"                                      # (the moon is not ahead of us)
        n = int(n or (rng.integers(1, 3) if rng.random() < 0.15 else rng.integers(3, 10)))  # a bird or two, or a flock
        speed = rng.uniform(4.2, 5.4)
        fwd = np.array([math.sin(cam.yaw), 0.0, math.cos(cam.yaw)])
        right = np.array([math.cos(cam.yaw), 0.0, -math.sin(cam.yaw)])
        C = np.array([cam.cx, cam.eye, cam.cz])
        if mode == "away":
            lead = C + fwd * rng.uniform(2.0, 7.0) + right * rng.uniform(-5.0, 5.0) + UP * rng.uniform(5.5, 9.0)
            d = fwd + right * rng.uniform(-0.2, 0.2) + UP * rng.uniform(-0.02, 0.03)
            ttl = 22.0
        elif mode == "toward":
            lat = rng.uniform(-10.0, 10.0)
            lead = C + fwd * 70.0 + right * lat + UP * rng.uniform(6.0, 11.0)
            d = -fwd + right * (-lat / 80.0 + rng.uniform(-0.1, 0.1))
            ttl = 66.0 / (speed + g.speed)
        else:
            side = 1.0 if rng.random() < 0.5 else -1.0
            D = rng.uniform(15.0, 26.0)
            a = rng.uniform(0.5, 0.9) * (1.0 if rng.random() < 0.5 else -1.0)       # slanting, so the wings show
            d = -side * right * math.cos(a) + fwd * math.sin(a)
            T0 = (D * g.tanh + 5.0) / (speed * math.cos(a))
            aim = C + fwd * (g.speed * T0)                                        # where the camera will be by then
            if mode == "moon":
                aim = aim + np.array(g.moon.dir) * (D / max(0.5, mz))
            else:                                                                 # somewhere in the open sky
                aim = aim + fwd * D + right * rng.uniform(-5.0, 5.0) + UP * (D * rng.uniform(0.14, 0.36))
            lead = aim - d * speed * T0
            lead[1] -= 0.5 * (1.0 - math.cos(0.5 * T0))                           # (they rise a little on the way)
            ttl = 2 * T0 + 3.0
        d = d / np.linalg.norm(d)
        k = np.arange(n)
        row = (k + 1) // 2
        wing = np.where(k % 2 == 0, 1.0, -1.0) * (k > 0)
        off = np.stack([wing * row * rng.uniform(1.0, 1.5), rng.normal(0, 0.25, n), -row * rng.uniform(1.0, 1.6)], 1)
        off += rng.normal(0, 0.25, (n, 3)) * (k > 0)[:, None]
        self._nflock += 1
        # (every other flock calls as it comes into view - a call a minute would make the view busy - the others
        # count as having called already, see _birds)
        self.flocks.append(dict(p=lead, d=d, speed=speed, turn=rng.uniform(-0.015, 0.015), off=off, t=0.0, ttl=ttl,
                                pos=np.tile(lead, (n, 1)), vel=np.tile(d * speed, (n, 1)), ph=rng.uniform(0, 6.28, n),
                                rate=rng.uniform(1.5, 2.0, n), span=rng.uniform(1.25, 1.6, n),
                                w=rng.uniform(0, 6.28, (n, 3)), called=self._nflock % 2 == 0, fresh=True))

    def spawn_owl(self, cam):
        """An owl comes down the garden towards us, low and unhurried, and passes over one shoulder."""
        g, rng = self.g, self.g.rng
        side = 1.0 if rng.random() < 0.5 else -1.0
        fwd = np.array([math.sin(cam.yaw), 0.0, math.cos(cam.yaw)])
        right = np.array([math.cos(cam.yaw), 0.0, -math.sin(cam.yaw)])
        C = np.array([cam.cx, 0.0, cam.cz])
        speed = rng.uniform(3.2, 3.9)
        a = C + fwd * rng.uniform(40.0, 48.0) + right * side * rng.uniform(5.0, 10.0) + UP * rng.uniform(4.8, 6.5)
        T = 44.0 / speed
        b = C + fwd * (g.speed * T + 1.0) - right * side * rng.uniform(2.6, 4.2) + UP * rng.uniform(3.2, 4.0)
        d = (b - a) / np.linalg.norm(b - a)
        self.owl = dict(p=a.copy(), a=a, b=b, d=d, speed=speed, t=0.0, T=np.linalg.norm(b - a) / speed, ph=0.0,
                        called=False, close=False, dip=rng.uniform(0.5, 1.0))

    def spawn_songbird(self, cam, near=False):
        """Bring a songbird in to the nearest perch ahead (near=True: and make it sing at once)."""
        g, rng = self.g, self.g.rng
        if len(self.song) >= 2 and not near:
            return
        if near and self.song:
            b = self.song[0]
        else:
            b = dict(kind=len(self.song) % 2, state="away", t=0.0, p=np.zeros(3), a=np.zeros(3), b=np.zeros(3), dur=1.0,
                     face=1.0, sing=-10.0, stay=0.0, hop=rng.uniform(0, 6.28))
            self.song.append(b)
        if near:
            b["stay"] = 0.0
            b["want_song"] = True

    def _hidden(self, cam, p):
        """Whether something stood in front of the world point p in the last frame drawn."""
        g = self.g
        if getattr(g, "_cam0", None) is None:
            return False
        x, z = p[0] - cam.cx, p[2] - cam.cz
        zc = x * cam.sn + z * cam.cs
        if zc < 0.5:
            return False
        sx = int(cam.W * 0.5 + (x * cam.cs - z * cam.sn) / zc * cam.f)
        sy = int(cam.hor - (p[1] + 0.12 - cam.eye) / zc * cam.f)
        zb = g.zbuf
        return 0 <= sx < zb.shape[1] and 0 <= sy < zb.shape[0] and bool(zb[sy, sx] < zc - 0.35)

    def _perch_ahead(self, cam, b, lo=4.5, hi=18.0):
        g = self.g
        taken = [tuple(o["b"]) for o in self.song if o is not b]
        zb = g.zbuf if getattr(g, "_cam0", None) is not None else None
        best, bd = None, 1e9
        for p in g.perches:
            dz = p[2] - g.cz
            if lo < dz < hi and tuple(p) not in taken and 0.4 < p[1] < 5.5:
                # prefer one a little way ahead and near the path, where the bird can be seen ...
                d = abs(dz - 8.0) + 0.6 * abs(p[0] - float(g.path_x(p[2]))) + 2.0 * g.rng.random()
                if zb is not None:
                    # ... and one in the picture with nothing in front of it (by the last frame's depths), not a
                    # twig on the far side of a crown
                    x, z = p[0] - cam.cx, p[2] - cam.cz
                    zc = x * cam.sn + z * cam.cs
                    sx = int(cam.W * 0.5 + (x * cam.cs - z * cam.sn) / max(zc, 0.5) * cam.f)
                    sy = int(cam.hor - (p[1] + 0.12 - cam.eye) / max(zc, 0.5) * cam.f)
                    if not (2 <= sx < cam.W - 2 and 0 <= sy < min(cam.H, zb.shape[0])):
                        d += 12.0
                    elif zb[sy, sx] < zc - 0.35:
                        d += 8.0
                    # (towards the middle of the view: one near the edge slips out of the picture as we come on;
                    # and not so high that the top of the frame cuts it off by the time we are a few steps nearer)
                    d += 9.0 * max(0.0, abs(sx / (cam.W * 0.5) - 1.0) - 0.45)
                    hy = cam.hor - (p[1] + 0.12 - cam.eye) / max(zc - 3.0, 1.5) * cam.f
                    d += 6.0 * (min(sy, hy) < 0.12 * cam.H)
                if d < bd:
                    best, bd = p, d
        return best

    def _birds(self, dt, cam, th):
        g, rng, t = self.g, self.g.rng, self.g.t
        # ---- flocks: one every minute or so, every few of them across the moon
        self.next_flock -= dt
        if self.next_flock <= 0 and len(self.flocks) < 2:
            self.next_flock = rng.uniform(35.0, 70.0)
            self.spawn_flock(cam)
        for fl in self.flocks:
            fl["t"] += dt
            c, s = math.cos(fl["turn"] * dt), math.sin(fl["turn"] * dt)
            d = fl["d"]
            fl["d"] = d = np.array([d[0] * c - d[2] * s, d[1], d[0] * s + d[2] * c])
            fl["p"] = fl["p"] + d * fl["speed"] * dt + np.array([0.0, 0.25 * math.sin(fl["t"] * 0.5) * dt, 0.0])
            r = np.cross(UP, d)
            r /= max(1e-6, np.linalg.norm(r))
            w = fl["w"]
            bob = np.stack([np.sin(t * 0.6 + w[:, 0]), np.sin(t * 0.8 + w[:, 1]), np.sin(t * 0.5 + w[:, 2])], 1) * 0.35
            want = fl["p"] + fl["off"][:, :1] * r + fl["off"][:, 1:2] * UP + fl["off"][:, 2:] * d + bob
            if fl["fresh"]:
                fl["pos"], fl["fresh"] = want.copy(), False
            vel = (want - fl["pos"]) * 1.2 + d * fl["speed"]
            fl["vel"] += (vel - fl["vel"]) * min(1.0, dt * 2.0)
            fl["pos"] += fl["vel"] * dt
            fl["ph"] += fl["rate"] * dt * 6.283
            if not fl["called"] and fl["t"] > 2.0 and self._emit(cam, "flock", fl["pos"][0], 0.9):
                fl["called"] = True
        self.flocks = [fl for fl in self.flocks if fl["t"] < fl["ttl"]]
        # ---- the owl: every two or three minutes
        self.next_owl -= dt
        if self.next_owl <= 0 and self.owl is None:
            self.next_owl = rng.uniform(110.0, 210.0)
            self.spawn_owl(cam)
        o = self.owl
        if o is not None:
            o["t"] += dt
            u = o["t"] / o["T"]
            o["p"] = o["a"] + (o["b"] - o["a"]) * u
            o["p"][1] -= o["dip"] * math.sin(math.pi * min(1.0, u)) ** 2                  # a shallow swoop on the way
            o["ph"] += dt * 6.283 * 0.9
            s = self._screen(cam, o["p"])
            if not o["called"] and s is not None and s[1] < 30.0 and self._emit(cam, "owl", o["p"], 1.0):
                o["called"] = True
            if not o["close"] and s is not None and s[1] < 9.0:
                o["close"] = True
                if t - self._wings_t > 90.0:                 # (the only wings heard, and not too often)
                    self._wings_t = t
                    self._emit(cam, "wings", o["p"], 0.8)
            if u >= 1.25:
                self.owl = None
        # ---- songbirds: keep a pair around whenever there are perches
        if len(self.song) < 2 and len(g.perches) > 2 and rng.random() < dt * (0.05 if self.song else 0.25):
            self.spawn_songbird(cam)
        self.next_song -= dt
        for b in self.song:
            b["t"] += dt
            if b["state"] == "fly":
                if b["t"] >= b["dur"]:
                    b["state"], b["t"], b["p"] = "perch", 0.0, b["b"].copy()
                    b["stay"] = rng.uniform(14.0, 30.0)
                else:
                    u = b["t"] / b["dur"]
                    e = u * u * (3 - 2 * u)
                    L = np.linalg.norm(b["b"] - b["a"])
                    b["p"] = b["a"] + (b["b"] - b["a"]) * e
                    # an arc with the little bounds of a small bird's flight
                    b["p"][1] += (0.12 * L * math.sin(math.pi * u)
                                  + 0.10 * abs(math.sin(math.pi * 3 * u)) * min(1.0, L / 4))
            elif b["state"] == "perch":
                want = b.pop("want_song", False)
                seen = self._screen(cam, b["p"])
                if (want or self.next_song <= 0) and seen is not None and seen[1] < 20.0 and t - b["sing"] > 6.0:
                    b["sing"] = t                                   # a phrase: the tail bobs while it lasts
                    self.next_song = rng.uniform(60.0, 120.0)       # (a minute or two to the next one)
                    self._emit(cam, "songbird", b["p"], 1.0)
                # (one that the walk has brought behind leaves - seen past the side of a crown it was in front of
                # a moment ago - soon flits to a perch where it can be seen)
                b["hid"] = b.get("hid", 0.0) + dt if self._hidden(cam, b["p"]) else 0.0
                # (and one the walk brings up against the top of the frame goes before the frame cuts it in half)
                dx, dz = b["p"][0] - cam.cx, b["p"][2] - cam.cz
                zc = max(dx * cam.sn + dz * cam.cs, 0.5)
                top = cam.hor - (b["p"][1] + 0.2 - cam.eye) / zc * cam.f < 0.06 * cam.H and b["t"] > 3.0
                if b["p"][2] - g.cz < 2.4 or b["t"] > b["stay"] or b["hid"] > 1.6 or top:
                    nxt = self._perch_ahead(cam, b)
                    if nxt is not None:                             # (it flits on quietly: see the owl's wings)
                        b["a"], b["b"] = b["p"].copy(), np.array(nxt, float)
                        b["dur"] = max(1.1, np.linalg.norm(b["b"] - b["a"]) / 4.5)
                        b["face"] = 1.0 if b["b"][0] >= b["a"][0] else -1.0
                        b["state"], b["t"] = "fly", 0.0
                    elif b["p"][2] - g.cz < 0.5:
                        b["state"], b["t"] = "away", 0.0
            else:                                                   # away: come in from above when a perch turns up
                if b["t"] > 2.0:
                    nxt = self._perch_ahead(cam, b, 6.0, 20.0)
                    if nxt is not None:
                        b["b"] = np.array(nxt, float)
                        b["a"] = b["b"] + np.array([rng.uniform(-9, 9), rng.uniform(5, 8), rng.uniform(6, 14)])
                        b["dur"] = np.linalg.norm(b["b"] - b["a"]) / 4.5
                        b["face"] = 1.0 if b["b"][0] >= b["a"][0] else -1.0
                        b["state"], b["t"], b["p"] = "fly", 0.0, b["a"].copy()
                    else:
                        b["t"] = 0.0

    # ------------------------------------------------------------------ discs (depth-buffered)
    def _wings(self, fl, t):
        """How hard each bird of a flock beats its wings just now (they flap a while, glide a while)."""
        return np.clip(0.55 + 0.6 * np.sin(t * 0.7 + fl["w"][:, 0]), 0.2, 1.0)

    def discs(self, cam):
        """The flocks, the owl and the petals as discs in batch coordinates: (X, Y, Z, R, colour, kind, shade) or
        None.  `shade` < 1 marks a silhouette: the scene draws it as that fraction of whatever is behind it."""
        g, t = self.g, self.g.t
        P, R, C = [], [], []
        moon = g.moon
        amb = np.asarray(g.look["amb"], np.float32)
        key = moon.light * 0.9
        nsil = 0
        for fl in self.flocks:
            # birds against the night sky are dark shapes: on the haze, in the moon's glow, across its disc
            roll = 0.22 * np.sin(t * 0.5 + fl["w"][:, 1]) + fl["turn"] * 6.0
            p, r, uw = bird_discs(fl["pos"], fl["vel"], fl["ph"], self._wings(fl, t), fl["span"], roll)
            P.append(p)
            R.append(r)
            C.append(np.zeros((len(r), 3), np.float32))
            nsil += len(r)
        o = self.owl
        if o is not None:
            amp = np.array([float(np.clip(0.45 + 0.9 * math.sin(o["t"] * 1.3), 0.1, 1.0))])  # a few beats, a glide
            p, r, uw = bird_discs(o["p"][None, :], (o["d"] * o["speed"])[None, :], np.array([o["ph"]]), amp,
                                  np.array([1.6]), np.array([0.14 * math.sin(o["t"] * 0.8)]))
            P.append(p)
            R.append(r * 1.6)
            ghost = np.array([0.72, 0.69, 0.60], np.float32)                # a barn owl: ghost-pale beneath
            lit = amb * 1.3 + key * 0.6 * np.array([0.9, 0.97, 1.1], np.float32)
            C.append(ghost * (0.4 + 0.6 * uw[:, None]) * lit)
        nbird = sum(len(r) for r in R)                          # (the songbirds are painted, see paint_songbirds)
        live = np.flatnonzero(self.pet_life > 0)
        if len(live):
            fade = np.clip(self.pet_life[live] / 3.0, 0.0, 1.0)
            turn = 0.72 + 0.28 * np.sin(self.pet_ph[live] * 3.0 + t * 3.1) * (self.pet_life[live] > 50)    # tumbling
            P.append(self.pet[live])
            R.append(self.pet_r[live] * (0.4 + 0.6 * fade))
            C.append(self.pet_c[live] * ((amb * 1.2 + key * 0.55)[None, :] * turn[:, None] + 0.06))
        if not P:
            return None
        P = np.concatenate(P)
        X = P[:, 0].astype(np.float32)
        Z = (P[:, 2] - g._az).astype(np.float32)
        kind = np.full(len(X), 9, np.uint8)                     # (garden.K_PETAL; the birds come first: K_BIRD)
        kind[:nbird] = 8
        shade = np.ones(len(X), np.float32)
        shade[:nsil] = 0.22
        return (X, P[:, 1].astype(np.float32), Z, np.concatenate(R).astype(np.float32),
                np.concatenate(C).astype(np.float32), kind, shade)

    def paint_songbirds(self, img, cam):
        """The songbirds, painted rather than built of discs.  A few pixels across, a small bird reads by its outline
        and its colours - a robin's orange face and breast under a brown back, a blue tit's blue cap over a yellow
        breast - so each is drawn from a side-on silhouette (body, head, beak, tail, folded or beating wing, legs),
        sampled 3 x 3 times per pixel for soft edges, at its own depth (leaves in front hide it) and lit by the moon.
        It is drawn about twice life size (SONG_LEN), so that it can be seen across the garden."""
        g, t = self.g, self.g.t
        H, W, f = cam.H, cam.W, cam.f
        zbuf = g.zbuf
        light = (np.asarray(g.look["amb"], np.float32) * 1.3 + g.moon.light * 0.5 + 0.08)
        for b in self.song:
            if b["state"] == "away":
                continue
            fly = b["state"] == "fly"
            hop = 0.0 if fly else 0.012 * max(0.0, math.sin(t * 0.9 + b["hop"])) ** 8
            px, py, pz = b["p"][0], b["p"][1] + SONG_FEET + hop, b["p"][2]
            dx, dz = px - cam.cx, pz - cam.cz
            zc = dx * cam.sn + dz * cam.cs
            if zc < 0.7:
                continue
            sx = W * 0.5 + (dx * cam.cs - dz * cam.sn) / zc * f
            sy = cam.hor - (py - cam.eye) / zc * f
            L = min(SONG_LEN * f / zc, 48.0)                  # pixels per body length
            x0, x1 = max(0, int(sx - 0.68 * L)), min(W, int(sx + 0.68 * L) + 2)
            y0, y1 = max(0, int(sy - (0.75 if fly else 0.48) * L)), min(H, int(sy + (0.7 if fly else 0.45) * L) + 2)
            if x0 >= x1 or y0 >= y1:
                continue
            # 3 x 3 samples per pixel, in body lengths: u forward (the way it faces), v up
            o = (np.arange(3, dtype=np.float32) + 0.5) / 3.0
            X = (np.arange(x0, x1, dtype=np.float32)[:, None] + o[None, :]).ravel()
            Y = (np.arange(y0, y1, dtype=np.float32)[:, None] + o[None, :]).ravel()
            U = ((X - sx) / L * (1.0 if b["face"] > 0 else -1.0))[None, :]
            V = ((sy - Y) / L)[:, None]
            cov, col = self._songbird_shape(b, t, U, V, fly)
            ny, nx = y1 - y0, x1 - x0
            cov = cov.reshape(ny, 3, nx, 3).mean((1, 3))
            col = col.reshape(ny, 3, nx, 3, 3).sum((1, 3)) / np.maximum(cov * 9.0, 1e-6)[..., None]
            # (lit from above by the moon, a little; the leaves in front of it win)
            top = np.arange(ny, dtype=np.float32)[::-1, None] / max(ny - 1, 1)     # (0 at its feet, 1 at its crown)
            col = col * light * (0.85 + 0.3 * top)[..., None]
            cov = cov * (zbuf[y0:y1, x0:x1] > zc - 0.15)
            reg = img[y0:y1, x0:x1]
            reg += (col - reg) * cov[..., None]
            solid = cov > 0.5
            zbuf[y0:y1, x0:x1][solid] = zc
            if g._kb:
                g.kbuf[y0:y1, x0:x1][solid] = 8                 # (garden.K_BIRD)

    @staticmethod
    def _songbird_shape(b, t, U, V, fly):
        """Coverage (0/1) and albedo of the samples (U, V) of a songbird's silhouette, side on, facing +U:
        returns (cover (n, m), colour (n, m, 3)).  Robin (kind 0) or blue tit (1); sings with its tail bobbing
        and its beak open; in flight its wing beats in bursts and it closes for a bound between them."""
        robin = b["kind"] == 0
        sing = t - b["sing"] < 2.4
        bob = (0.5 + 0.5 * math.sin(t * 9.0)) if sing else 0.0

        def ell(cx, cy, a, bb, rot):
            c, s = math.cos(rot), math.sin(rot)
            x, y = U - cx, V - cy
            return np.square((x * c + y * s) / a) + np.square((y * c - x * s) / bb) <= 1.0

        def stroke(ax, ay, ang, ln, w0, w1):
            """A tapering bar from (ax, ay) along angle `ang`: half width w0 at the root, w1 at the tip."""
            c, s = math.cos(ang), math.sin(ang)
            x, y = U - ax, V - ay
            al, ac = x * c + y * s, y * c - x * s
            k = np.clip(al / ln, 0.0, 1.0)
            return (al >= 0.0) & (al <= ln) & (np.abs(ac) <= w0 + (w1 - w0) * k)

        lift = 0.02 * bob
        if robin:
            body, head = ell(0.0, 0.0, 0.30, 0.235, 0.35), ell(0.235, 0.215 + lift, 0.15, 0.15, 0.0)
            tail = stroke(-0.19, -0.05, math.pi + 0.45 - 0.35 * bob, 0.36, 0.045, 0.07)
            fold = ell(-0.05, 0.03, 0.21, 0.105, 0.42)
            eye = ell(0.285, 0.245 + lift, 0.034, 0.034, 0.0)
            beak = stroke(0.37, 0.225 + lift, -0.15, 0.11, 0.026, 0.006)
            gape = stroke(0.37, 0.215 + lift, -0.15 - 0.45 * bob, 0.1, 0.018, 0.004)
            front = ell(0.17, 0.10, 0.20, 0.26, 0.5) & (V < 0.30 + lift)
            pal = dict(back=(0.36, 0.28, 0.20), front=(0.98, 0.46, 0.16), belly=(0.80, 0.78, 0.72),
                       wing=(0.29, 0.22, 0.16), tail=(0.30, 0.23, 0.17), cap=(0.36, 0.28, 0.20),
                       cheek=(0.98, 0.46, 0.16))
        else:
            body, head = ell(0.0, 0.0, 0.285, 0.25, 0.25), ell(0.225, 0.215 + lift, 0.155, 0.155, 0.0)
            tail = stroke(-0.2, -0.03, math.pi + 0.3 - 0.35 * bob, 0.3, 0.04, 0.06)
            fold = ell(-0.06, 0.04, 0.21, 0.10, 0.3)
            eye = ell(0.28, 0.23 + lift, 0.03, 0.03, 0.0)
            beak = stroke(0.37, 0.215 + lift, -0.1, 0.07, 0.024, 0.006)
            gape = stroke(0.37, 0.205 + lift, -0.1 - 0.45 * bob, 0.065, 0.016, 0.004)
            front = (U > -0.12) & (V < 0.13)
            pal = dict(back=(0.45, 0.56, 0.32), front=(0.98, 0.86, 0.25), belly=(0.98, 0.86, 0.25),
                       wing=(0.25, 0.45, 0.88), tail=(0.22, 0.40, 0.80), cap=(0.22, 0.48, 0.92),
                       cheek=(0.92, 0.93, 0.95))
        legs = np.zeros_like(body)
        if fly:
            # a beating wing, above the back or under the belly; between bursts it is closed for a bound
            u = b["t"] / max(b["dur"], 1e-3)
            flap = math.sin(t * 20.0) if math.sin(math.pi * 3 * u) > -0.2 else -0.15
            wing = stroke(-0.02, 0.06, math.pi * 0.5 * (0.9 * flap) + math.pi * 0.08, 0.44, 0.09, 0.03)
            fold = fold | wing
        else:
            for lx in (0.03, 0.10):
                legs |= stroke(lx, -0.19, -math.pi / 2 - 0.05, 0.17, 0.016, 0.014)
        mouth = beak | (gape if sing else np.zeros_like(beak))
        bird = body | head | tail | fold | mouth | legs
        col = np.zeros(bird.shape + (3,), np.float32)

        def paint(mask, rgb):
            col[mask] = rgb

        paint(body | head, pal["back"])
        paint((body | head) & front, pal["front"])
        paint(body & ~front & (V < -0.1), pal["belly"])
        if not robin:
            paint(head & (V > 0.265 + lift), pal["cap"])
            paint(head & (V <= 0.265 + lift) & (U > 0.12), pal["cheek"])
            paint(head & (np.abs(V - 0.215 - lift - 0.25 * (U - 0.225)) < 0.028) & (U > 0.09), (0.06, 0.08, 0.20))
        paint(fold & ~(front & (U > 0.04)), pal["wing"])
        paint(tail & ~body, pal["tail"])
        paint(mouth | legs, (0.16, 0.13, 0.11))
        paint(eye, (0.03, 0.03, 0.04))
        return bird.astype(np.float32), col

    # ------------------------------------------------------------------ glyphs (ASCII mode)
    def sprites(self, cam):
        """The birds too small on screen to read as shapes, as little glyph figures for the ASCII renderer:
        [(cell x, cell y, depth, text, colours)].  A far bird is its wing beat: v - ^ ; a perched one (o> ."""
        g, t = self.g, self.g.t
        out = []
        f, W, H = cam.f, cam.W, cam.H
        pale = np.array([0.72, 0.78, 0.92], np.float32)

        def place(p):
            dx, dz = p[..., 0] - cam.cx, p[..., 2] - cam.cz
            zc = dx * cam.sn + dz * cam.cs
            zs = np.maximum(zc, 0.5)
            return W * 0.5 + (dx * cam.cs - dz * cam.sn) / zs * f, cam.hor - (p[..., 1] - cam.eye) / zs * f, zc

        def wingbeat(up, n, body=None):
            """A bird n cells wide: wings raised  \\__v__/ , level  ---v--- , or lowered  /--^--\\ ."""
            w = "v" if up > 0.3 else "^" if up < -0.3 else "-" if n == 1 else "v"
            if n == 1:
                return w
            body = body or w
            k = (n - len(body)) // 2 - 1
            tip, arm = (("\\", "/"), "_") if up > 0.3 else (("/", "\\"), "-") if up < -0.3 else (("-", "-"), "-")
            return tip[0] + arm * k + body + arm * k + tip[1]

        birds = [(fl["pos"], fl["span"], self._wings(fl, t) * np.sin(fl["ph"]), None, pale) for fl in self.flocks]
        o = self.owl
        if o is not None:
            amp = float(np.clip(0.45 + 0.9 * math.sin(o["t"] * 1.3), 0.1, 1.0))
            birds.append((o["p"][None, :], np.array([2.56]), np.array([amp * math.sin(o["ph"])]), "(..)",
                          np.array([0.95, 0.92, 0.80], np.float32)))
        for pos, span, up, body, col in birds:
            sx, sy, zc = place(pos)
            px = span * f / np.maximum(zc, 0.5)                   # wing span in pixels (= cells)
            for i in np.flatnonzero((zc > 1.0) & (sx > -20) & (sx < W + 20) & (sy > 0) & (sy < H - 1)):
                # (a figure of nine cells at most: a nearer bird shows as its own dark shape around it)
                n = 1 if px[i] < 2.4 else 3 if px[i] < 5.5 else int(min(px[i], 9.0)) | 1
                fade = 0.3 + 0.7 * math.exp(-(zc[i] / 55.0) ** 2)
                text = wingbeat(up[i], n, body if n >= 9 else None)
                out.append((int(sx[i]) - len(text) // 2, int(sy[i] / 2), float(zc[i]), text, [col * fade] * len(text)))
        for b in self.song:
            if b["state"] == "away":
                continue
            sx, sy, zc = place(b["p"] + np.array([0.0, SONG_FEET, 0.0]))
            if zc < 1.0 or not (1 < sx < W - 3 and 0 < sy < H - 1):
                continue
            if 0.45 * f / zc > 7.0:
                # near enough to be drawn as a shape, in its own colours: only its eye and its beak are marked
                # (the beak right next to the eye, whatever the distance: "o>" reads as a head, "o >" does not)
                fx = 1.0 if b["face"] > 0 else -1.0
                qx, qy, qz = place(b["p"] + np.array([0.285 * SONG_LEN * fx, SONG_FEET + 0.24 * SONG_LEN, 0.0]))
                eye, beak = np.array([0.95, 0.95, 0.90], np.float32), np.array([0.95, 0.85, 0.40], np.float32)
                x0 = int(qx) - (1 if fx < 0 else 0)
                out.append((x0, int(qy / 2), float(qz) - 0.3, "o>" if fx > 0 else "<o",
                            [eye, beak] if fx > 0 else [beak, eye]))
                continue
            robin = b["kind"] == 0
            back = np.array([0.62, 0.50, 0.38] if robin else [0.40, 0.62, 0.95], np.float32)
            breast = np.array([1.0, 0.50, 0.22] if robin else [1.0, 0.92, 0.38], np.float32)
            beak = np.array([0.95, 0.85, 0.40], np.float32)
            small = 0.45 * f / zc < 3.0
            if b["state"] == "fly":
                text, cols = wingbeat(math.sin(t * 9.0), 1 if small else 3), [back, breast, back]
                cols = cols[1:2] if small else cols
            else:
                tail = "_" if (t - b["sing"] < 2.4 and math.sin(t * 9.0) > 0) else ","
                right = b["face"] > 0
                if small:
                    text, cols = ("o>" if right else "<o"), ([breast, beak] if right else [beak, breast])
                else:
                    text = tail + "o>" if right else "<o" + tail
                    cols = [back, breast, beak] if right else [beak, breast, back]
            out.append((int(sx) - len(text) // 2, int(sy / 2), float(zc), text, cols[:len(text)]))
        return out

    # ------------------------------------------------------------------ glows (after the scene is drawn)
    def lights(self, img, cam, zbuf):
        g, t = self.g, self.g.t
        H, W, f = cam.H, cam.W, cam.f
        th = g.planter.theme_now(g.cz + 8.0)
        P, C, S = [], [], []
        on = np.flatnonzero(self.fly_on)
        if len(on):
            ph = self.fly_ph[on] % 1.0
            spores = th.get("spores", 0.0) > 0
            if spores:
                pulse = 0.45 + 0.4 * np.sin(ph * 6.283)
                hue = self.fly_hue[on, None]
                col = np.array([0.35, 0.95, 1.0]) * (1 - hue) + np.array([0.8, 0.55, 1.0]) * hue
            else:
                pulse = np.clip(np.sin(ph * 6.283), 0.0, 1.0) ** 2.2             # lit for a third of each cycle
                col = np.array([0.72, 1.0, 0.28]) + 0.0 * ph[:, None]
            # (each fades in when it is born and out before its slot is freed, and near the ground and the top of
            # its drift, where it starts again)
            y = self.fly[on, 1]
            pulse = (pulse * self.fly_a[on] * np.clip((self._hi - y) / 0.9, 0.0, 1.0)
                     * np.clip((y - 0.15) / 0.3, 0.0, 1.0))
            P.append(self.fly[on])
            C.append(col * pulse[:, None] * 0.95)
            S.append(np.ones(len(on)))
        # moths circle the lamps: pale wings that catch the lamplight, brightest as they swing in close to it
        # (their loops go outside the housing of a stone lantern, or it would hide them)
        for li, (lx, ly, lz, lc, lr) in enumerate(g.lights[:3]):
            if lc[0] < lc[2] * 1.2:
                continue                                                         # (only warm lamps draw them)
            k = np.arange(4) + li * 4
            a = t * (1.3 + 0.31 * (k % 4)) * np.where(k % 2, 1.0, -1.0) + k * 2.1 + 1.1 * np.sin(t * 0.37 + k)
            rad = 0.48 + 0.24 * np.sin(t * 0.61 + k * 1.3) + 0.1 * np.sin(t * 1.9 + k)
            P.append(np.stack([lx + np.cos(a) * rad, ly + 0.05 + 0.22 * np.sin(a * 1.7 + k),
                               lz + g._az + np.sin(a) * rad], 1))
            flut = 0.72 + 0.28 * np.sin(t * 3.1 + k * 1.7)                      # (wings turning to the light)
            near = 1.0 / (1.0 + np.square(rad * 1.8))
            C.append(np.array([[0.95, 0.86, 0.64]]) * (0.62 * float(lc.max())) * (flut * near)[:, None])
            S.append(np.full(4, 0.3))
        # ... and a few visit the nearest trees in blossom
        if self.src is not None:
            for j in np.argsort(np.abs(self.src[:, 2] - (g.cz + 7.0)))[:2]:
                sx_, sy_, sz_, sr_ = self.src[j, :4]
                k = np.arange(2) + 20.0 + 3.0 * (j % 5)
                a = t * (0.45 + 0.11 * k * 0.1) + k * 1.7 + 0.9 * np.sin(t * 0.29 + k)
                rad = sr_ * (0.8 + 0.2 * np.sin(t * 0.4 + k))
                P.append(np.stack([sx_ + np.cos(a) * rad, sy_ + 0.5 * sr_ * np.sin(a * 1.3 + k),
                                   sz_ + np.sin(a) * rad], 1))
                C.append(np.array([[0.32, 0.31, 0.28]]) * (0.75 + 0.25 * np.sin(t * 2.1 + k))[:, None])
                S.append(np.full(2, 0.25))
        # pollen motes near the camera, lit by the moon
        m = self.mote
        box = np.array([10.0, 2.6, 8.0])
        q = (m * box + np.array([t * 0.11, 0.05 * t, -g.cz + t * 0.03])) % box
        q[:, 1] += 0.25 * np.sin(t * 0.4 + self.mote_ph)
        cs, sn = cam.cs, cam.sn
        lx_, lz_ = q[:, 0] - box[0] / 2, q[:, 2] + 1.3
        P.append(np.stack([cam.cx + lx_ * cs + lz_ * sn, q[:, 1] + 0.25, cam.cz - lx_ * sn + lz_ * cs], 1))
        tw = 0.5 + 0.5 * np.sin(t * 0.9 + self.mote_ph * 3.0)
        edge = np.clip(np.minimum(q[:, 2], box[2] - q[:, 2]) / 1.5, 0.0, 1.0)     # fade at the ends of their box
        C.append(np.array([0.60, 0.68, 0.85])[None, :] * (0.16 * g.moon.light * tw * edge)[:, None])
        S.append(np.zeros(NMOTE))
        P, C, S = np.concatenate(P), np.concatenate(C).astype(np.float32), np.concatenate(S)
        self._splat(img, cam, zbuf, P, C, S)
        if g.wmask is not None:                                                  # ... and their reflections
            lit = S > 0.3
            if lit.any():
                Pm = P[lit].copy()
                Pm[:, 1] *= -1.0
                self._splat(img, cam, None, Pm, C[lit] * 0.5, S[lit] * 0.6, water=g.wmask)

    def _splat(self, img, cam, zbuf, P, C, S, water=None):
        """Add small lights at world points P (colour C, halo strength S), hidden behind nearer things."""
        H, W, f = cam.H, cam.W, cam.f
        dx, dz = P[:, 0] - cam.cx, P[:, 2] - cam.cz
        zc = dx * cam.sn + dz * cam.cs
        ok = zc > 0.6
        zs = np.where(ok, zc, 1.0)
        sx = W * 0.5 + (dx * cam.cs - dz * cam.sn) / zs * f - 0.5
        sy = cam.hor - (P[:, 1] - cam.eye) / zs * f - 0.5
        ok &= (sx >= 0) & (sx < W - 1) & (sy >= 0) & (sy < H - 1)
        idx = np.flatnonzero(ok)
        if not len(idx):
            return
        sx, sy, zc, C, S = sx[idx], sy[idx], zc[idx], C[idx], S[idx]
        x0, y0 = sx.astype(np.int32), sy.astype(np.int32)
        if water is not None:
            r = y0 - cam.gy0
            vis = np.where(r >= 0, water[np.clip(r, 0, water.shape[0] - 1), x0], 0.0)
        else:
            vis = (zbuf[y0, x0] > zc - 0.25) * 1.0
        C = C * (vis * np.exp(-zc * (1 / 38.0)))[:, None]
        if self.g._kb and water is None:                        # (ASCII mode: a spark of light is a kind of its own)
            m = np.flatnonzero(C.max(1) > 0.22)
            self.g.kbuf[np.rint(sy[m]).astype(np.int32), np.rint(sx[m]).astype(np.int32)] = 3
        # the core shared bilinearly among the four pixels round it, then a halo, wider for the near ones; all of it
        # gathered as (pixel, weight, light) and added in one go
        fx, fy = sx - x0, sy - y0
        pix = [(y0 * W + x0)[:, None] + np.array([0, 1, W, W + 1], np.int32)[None, :]]
        wts = [np.stack([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy], 1)]
        who = [np.repeat(np.arange(len(sx)), 4)]
        lvl = np.where(zc < 5.0 * f / 100.0, 2, np.where(zc < 16.0 * f / 100.0, 1, 0))
        xr, yr = np.rint(sx).astype(np.int32), np.rint(sy).astype(np.int32)
        for L, (ox, oy, w) in enumerate(GLOWS):
            m = np.flatnonzero((lvl == L) & (S > 0.05))
            if not len(m):
                continue
            yy = yr[m, None] + oy[None, :]
            xx = xr[m, None] + ox[None, :]
            inb = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
            pix.append((yy * W + xx)[inb][:, None])
            wts.append(((S[m] * 0.42)[:, None] * w[None, :])[inb][:, None])
            who.append(np.broadcast_to(m[:, None], inb.shape)[inb])
        pix = np.concatenate([q.ravel() for q in pix])
        wts = np.concatenate([q.ravel() for q in wts])
        who = np.concatenate(who)
        add = np.stack([np.bincount(pix, wts * C[who, c], H * W) for c in range(3)], 1)
        img += add.reshape(H, W, 3).astype(np.float32)
