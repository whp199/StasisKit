# SPDX-License-Identifier: AGPL-3.0-or-later
"""Encounters: what the Forward Viewport drifts past, and how it gets past it (see viewport.py).

An encounter owns a path past the camera, a sun direction and the bodies that ride the
path.  Space is camera space (x right, y down, z ahead) in units of the main body's
radius.  The path is  screen = m + b / z :  the body shows up near its radiant m, a
little off the ship's heading, and slides away along b as the range z closes - true
perspective for a straight pass, so it never comes dead ahead and its size and its
offset grow together.  The range closes exponentially (a few percent a second, eased
by how far out the body has slid), which keeps the approach unhurried however large
the body gets; once it has left the window the range runs on linearly, so the console
can count the body through closest approach and away astern.

A body may ride another's path (`host`): a star's planet follows it in, deeper along
the same line, and makes its own pass once the star has gone.

Building an encounter (baking its maps) is a generator, stepped one stage a frame by
the scene during the quiet gap before; `finish()` runs one to the end for debug hooks.
"""

import math

import numpy as np

from . import viewport_tex as T
from .viewport_bodies import Rock, Sphere, basis, draw_comet, draw_pebbles, draw_star, rot
from ..util import periodic_noise, smoothstep

F32 = np.float32
PI = math.pi


class Cam:
    """The frame's projection: focal length and vanishing point in layer pixels."""

    def __init__(self, f, cx, cy, W, H, bottom=None):
        self.f, self.cx, self.cy, self.W, self.H = f, cx, cy, W, H
        self.aspect = H / (2.0 * f)
        self.bottom = H if bottom is None else bottom       # the window ends where a console begins


def _unit(v):
    v = np.asarray(v, np.float64)
    return v / max(1e-12, float(np.linalg.norm(v)))


def designation(rng, family):
    """A plausible catalogue name for a contact."""
    L = "ABCDEFGHJKLMNOPQRSTUVWXY"
    pick = lambda s: s[int(rng.integers(len(s)))]
    if family == "rock":
        return f"{int(rng.integers(2190, 2390))} {pick(L)}{pick(L)}{int(rng.integers(1, 190))}"
    if family == "comet":
        if rng.random() < 0.4:
            return f"{int(rng.integers(4, 60))}I/{int(rng.integers(2190, 2390))} {pick(L)}{int(rng.integers(1, 9))}"
        return f"C/{int(rng.integers(2190, 2390))} {pick(L)}{int(rng.integers(1, 9))}"
    if family == "star":
        cat = pick(["LHS", "Wolf", "Ross", "GJ", "LP", "G"])
        if cat in ("LP", "G"):
            return f"{cat} {int(rng.integers(100, 950))}-{int(rng.integers(2, 60))}"
        return f"{cat} {int(rng.integers(120, 3900))}"
    if rng.random() < 0.4:                                   # a rogue world from an infrared survey
        return (f"{pick(['WISE', 'PSO', 'CFBD', 'SIMP'])} J{int(rng.integers(0, 24)):02d}{int(rng.integers(0, 60)):02d}"
                f"{pick('+-')}{int(rng.integers(0, 90)):02d}")
    cat = pick(["KOI-", "HD ", "GJ ", "TOI-", "LHS ", "HIP ", "K2-", "TIC "])
    top = {"KOI-": 7600, "HD ": 220000, "GJ ": 3990, "TOI-": 6800, "LHS ": 3900, "HIP ": 118000, "K2-": 420,
           "TIC ": 98000}[cat]
    return f"{cat}{int(rng.integers(top // 30, top))} {pick('bcdefgh')}"


class Encounter:
    """Base flyby: the path, the light, fading in and out, and what the console reads."""

    kind = "body"
    family = "planet"
    cls = "CONTACT"
    radius_km = 1000.0
    extent = 1.0                 # how far (in radii) anything drawn reaches from the path
    PHASE = (38.0, 112.0)        # range of mid-pass phase angles, degrees
    SUN_INWARD = True            # light it from the side of the window it is not leaving by
    k_near, k_far = 0.030, 0.065
    MAX_AGE = 480.0              # seconds before a pass is hurried out, whatever it is doing

    def __init__(self, rng, aspect=0.6, close=None):
        self.rng = rng
        self.aspect = aspect
        self.close = close
        self.age = 0.0
        self.gain = 0.0          # brightness: eases in when first seen, out if the ship goes to warp
        self.fading = False
        self.leaving = False     # the body itself has left the window (stragglers may not have)
        self.gone = False        # nothing left in the window
        self.cleared = False     # the console has let go of it
        self.astern = 0.0
        self.host = None             # the encounter whose path this body rides, if not its own
        self.depth = 0.0             # ... how much deeper along that path it sits
        self.size = 1.0              # ... and its radius in that path's units
        self.desig = designation(rng, self.family)

    # -- construction ---------------------------------------------------------
    def build(self):
        """Generator: bake maps and choose the path, yielding between heavy steps."""
        yield
        self._path(3.0)

    def finish(self):
        T.run(self.build())
        return self

    def _path(self, ratio, rho0=0.006):
        """Pick the radiant, the way out of the window, and the sun.  `ratio` is the miss
        distance in radii: the body's centre crosses the window edge 1/ratio of the screen's
        half width in radius.  Radiant and exit are kept in window units (-1..1 both ways) and
        turned into a path for the current window shape each frame, so a resize bends the
        pass instead of losing the body."""
        rng = self.rng
        self.m_n = np.array([rng.uniform(-0.26, 0.26), rng.uniform(-0.34, 0.16)])
        if rng.random() < 0.85:                              # out through a side (the grander view) ...
            self.e_n = np.array([float(rng.choice([-1.0, 1.0])), rng.uniform(-0.8, 0.45)])
        else:                                                # ... or over the top / under the bow
            self.e_n = np.array([rng.uniform(-0.8, 0.8), float(rng.choice([-1.0, -1.0, 1.0]))])
        self.ratio = ratio
        self.z = self.z0 = 1.0 / rho0
        self.vlin = 0.0
        self._shape(self.aspect)
        self._sun(*self.PHASE)

    def _sun(self, lo, hi, toward=None):
        """Put the sun so the body shows a phase between lo and hi degrees in mid-pass (0 full,
        90 half, 180 new).  The phase then drifts by itself as the view swings round the body.
        `toward` (a screen direction) asks for the light to come from that side."""
        rng = self.rng
        bd = self.b / self.ratio
        v = -_unit([self.m[0] + bd[0] * 0.45, self.m[1] + bd[1] * 0.45, 1.0])     # body -> camera, mid-pass
        e1 = _unit(np.cross(v, [0.0, 1.0, 0.0]))
        e2 = np.cross(v, e1)
        alpha = math.radians(rng.triangular(lo, 0.45 * lo + 0.55 * hi, hi))
        # by default from the side the body is NOT leaving by: then the limb that lingers in the
        # window as it slides out is the sunlit one, not a black disc
        if toward is None and self.SUN_INWARD:
            toward = -bd
        for _ in range(40):
            psi = rng.uniform(0, 2 * PI)
            L = _unit(math.cos(alpha) * v + math.sin(alpha) * (math.cos(psi) * e1 + math.sin(psi) * 0.8 * e2))
            if toward is None or L[0] * toward[0] + L[1] * toward[1] > 0.5 * math.sin(alpha):
                break
        self.L = L

    def _shape(self, aspect):
        self.aspect = aspect
        self.m = self.m_n * (1.0, aspect)
        self.b = _unit((self.e_n - self.m_n) * (1.0, aspect)) * self.ratio

    # -- motion -----------------------------------------------------------------
    def step(self, dt, vf, cam):
        self.age += dt
        if abs(cam.aspect - self.aspect) > 1e-6:
            self._shape(cam.aspect)
        target = 0.0 if self.fading else 1.0
        self.gain += (target - self.gain) * min(1.0, dt * (0.9 if self.fading else 0.22))
        lead = self.lead()
        _, miss, zz = lead._miss()
        if not self.leaving:
            # exponential closing, paced by how far the body has slid out from its radiant
            # (1 = the window edge): brisk while it is a speck near the middle, unhurried once it
            # is on its way, slower still on the outer stretch - the part worth lingering over
            out = miss / max(zz, 1e-6)
            k = self.k_far + (self.k_near - self.k_far) * float(smoothstep(0.035, 0.15, out))
            k *= 1.0 - 0.32 * float(smoothstep(0.3, 0.8, out))
            self.vlin = k * zz
            self.z = zz * math.exp(-k * vf * dt) - lead.depth
            # once the body itself is out of the window the range runs on linearly: whatever
            # trails it (a moon, the far ansa of a ring, a tail) follows it out ever faster, and
            # the console can count the contact through abeam and away astern
            self.leaving = not self.in_view(cam, core=True) or self.age > self.MAX_AGE
        else:
            self.vlin *= math.exp(min(0.035 * dt, 0.1))      # (the ship picks its pace back up)
            self.z -= self.vlin * vf * dt
            if zz < 0:
                self.astern += dt
            if self.astern > 7.0 or zz < -3.0 * miss:
                self.cleared = True
        if not self.gone:
            if self.fading and self.gain < 0.02:
                self.gone = self.cleared = True
            elif self.leaving and not self.in_view(cam):
                self.gone = True

    def at(self, cam, off=(0.0, 0.0, 0.0)):
        """Layer position, pixels per radius and camera-space position of a point `off` radii
        from the body's centre; None when it is level with the camera or behind."""
        h, k = self.host or self, self.size
        zz = h.z + self.depth
        P = np.array([h.m[0] * zz + (self.b[0] + off[0]) * k, h.m[1] * zz + (self.b[1] + off[1]) * k, zz + off[2] * k])
        if P[2] < 0.05 * k:
            return None
        return cam.cx + cam.f * P[0] / P[2], cam.cy + cam.f * P[1] / P[2], cam.f * k / P[2], P

    def discs(self):
        """What is drawn, as (offset from the centre, radius) pairs in body radii - for telling
        when the last of it has left the window."""
        return [((0.0, 0.0, 0.0), self.extent)]

    def in_view(self, cam, core=False):
        """Is anything drawn (or, with `core`, the main body itself) still in the window?"""
        for off, rad in self.discs()[:1 if core else None]:
            hit = self.at(cam, off)
            if hit is not None:
                x, y, s, _ = hit
                r = s * rad + 2.0
                if -r < x < cam.W + r and -r < y < cam.bottom + r:
                    return True
        return False

    def draw(self, lay, cam, t):
        pass

    def _z_edge(self):
        """Range (own radii) at which the body's centre crosses the window edge."""
        lim, m = (1.0, self.aspect), (self.host or self).m
        return max(abs(self.b[i]) / max(0.05 * lim[i], lim[i] - math.copysign(1.0, self.b[i]) * m[i]) for i in (0, 1))

    def seek(self, p):
        """Debug: jump along the pass, 0 = first speck .. 1 = body centred on the window edge."""
        z_edge = self._z_edge()
        self.z = z_edge * (self.z0 / z_edge) ** (1.0 - p)
        self.gain, self.gone, self.cleared, self.astern, self.leaving = 1.0, False, False, 0.0, False

    # -- console ----------------------------------------------------------------
    def lead(self):
        """The body the console should be reading (an encounter may carry more than one)."""
        return self

    def status(self):
        """A word for the console in place of the bearing, when a bearing means nothing."""
        return None

    def _miss(self):
        """Screen-x of the miss vector, its length and the range along the path, in path units."""
        bx, by = self.b[0] * self.size, self.b[1] * self.size
        return bx, math.hypot(bx, by), (self.host or self).z + self.depth

    def range_km(self):
        _, miss, zz = self._miss()
        return math.hypot(miss, zz) * self.radius_km / self.size

    def bearing(self):
        """Angle off the bow in radians (0 dead ahead, pi/2 abeam, more astern)."""
        _, miss, zz = self._miss()
        return math.atan2(miss, zz)

    def scope_x(self):
        """Where the body sits across the window, -1..1 (beyond: out of view on that side)."""
        mx, _, zz = self._miss()
        if zz <= 0.05 * self.size:
            return math.copysign(9.0, mx)
        return float((self.host or self).m[0] + mx / zz)


# =============================================================================
class Planet(Encounter):
    """A world on its own, or a giant with its rings and moons."""

    BAKERS = {"rocky": T.bake_rocky, "ice": T.bake_ice, "desert": T.bake_desert, "ocean": T.bake_ocean,
              "lava": T.bake_lava, "gas": T.bake_gas, "ringed": T.bake_gas}

    def __init__(self, rng, kind, aspect=0.6, close=None, style=None):
        self.kind = kind
        self.style = style
        super().__init__(rng, aspect, close)

    def build(self):
        rng, kind = self.rng, self.kind
        if kind in ("gas", "ringed"):
            kw = yield from T.bake_gas(rng, self.style, ringed=(kind == "ringed"))
        elif self.style:
            kw = yield from self.BAKERS[kind](rng, self.style)
        else:
            kw = yield from self.BAKERS[kind](rng)
        yield
        self.sph = Sphere(**kw)
        self.ring = kw.get("ring")
        self.cls, self.radius_km = self.sph.cls, self.sph.radius_km
        giant = kind in ("gas", "ringed")
        # how close the pass is: a few loom, most pass at a polite distance, some stay small.
        # Rings need room: the ship must pass well outside them.
        close = self.close if self.close is not None else rng.random()
        ratio = 1.9 + 1.7 * close if close < 0.3 else (2.0 + 2.4 * close if close < 0.8 else 4.0 + 20.0 * (close - 0.8))
        if self.ring is not None:
            ratio = max(ratio, self.ring.rout + 0.75)
        self._path(float(ratio))
        if self.host is not None:
            self.host.adopt(self)
        self.k_near = float(rng.uniform(0.028, 0.036))
        # spin axis: mostly upright on screen, leaning a little toward or away from the viewer -
        # which also opens the rings.  Rings must stay open to the ship, and show it their sunlit
        # face, from mid-pass to the window's edge (the view swings through 45 degrees on the way
        # out): seen edge on they are a broken line, and from behind a black bar across the globe.
        edge = self.e_n * (1.0, self.aspect)
        views = [-_unit([*(self.m + (edge - self.m) * k), 1.0]) for k in (0.45, 0.75, 1.0)]
        best, pole = -9.0, None
        for i in range(80):                                  # (later tries may lean further over)
            wide = 1.0 + max(0, i - 15) / 20.0
            lean = rng.uniform(-0.5, 0.5) * min(wide, 2.6)
            tip = rng.uniform(0.12, min(0.5 * wide, 1.2)) * rng.choice([-1, 1])
            cand = _unit([math.sin(lean), -math.cos(lean) * math.cos(tip), math.cos(lean) * math.sin(tip)])
            lit = float(cand @ self.L)
            face = math.copysign(1.0, lit)                   # the side of the ring plane the sun is on
            score = min(min(float(cand @ v) * face for v in views) - 0.2, abs(lit) - 0.16)
            if self.ring is None or score > best:
                best, pole = score, cand
            if self.ring is None or score > 0.0:
                break
        e1 = _unit(np.cross(pole, [0.0, 0.0, 1.0]))
        self.sph.E = np.array([e1, pole, np.cross(e1, pole)])
        self.spin0 = float(rng.uniform(0, 1))
        self.spin_rate = 0.0 if giant else float(rng.uniform(1 / 520.0, 1 / 260.0)) * float(rng.choice([-1, 1]))
        self.extent = 1.0 + self.sph.halo * 3
        if self.ring is not None:
            self.extent = self.ring.rout
        # moons, each on its own orbit near the equator.  One that swung between the planet and
        # the ship's path would come at the window, so an orbit is only kept if, whenever the
        # ship might be passing, the moon is somewhere else on it.
        self.moons = []
        nm = int(rng.choice([0, 1, 2, 3], p=[0.12, 0.3, 0.33, 0.25])) if giant else int(rng.random() < 0.35)
        a = (self.ring.rout + 0.1) if self.ring is not None else 1.3
        when = np.linspace(40.0, 280.0, 13)[:, None]
        for _ in range(nm):
            yield
            a += float(rng.uniform(0.3, 1.1))
            r = float(rng.uniform(0.035, 0.11)) if giant else float(rng.uniform(0.12, 0.26))
            tilt = rot(e1, float(rng.normal(0, 0.06)))
            ax, az = tilt @ self.sph.E[0], tilt @ self.sph.E[2]
            for attempt in range(18):                        # (later tries: a lazier moon, easier to place)
                ph = float(rng.uniform(0, 2 * PI))
                rate = float(rng.uniform(0.05, 0.11)) / a ** 1.5 * float(rng.choice([1, 1, -1]))
                rate *= 1.0 if attempt < 6 else 0.3
                pos = a * (np.cos(ph + rate * when) * ax + np.sin(ph + rate * when) * az)
                if np.hypot(self.b[0] + pos[:, 0], self.b[1] + pos[:, 1]).min() > 1.3 + r:
                    ms = Sphere(**T.bake_moon(rng))
                    ms.E = self.sph.E
                    self.moons.append(dict(sph=ms, a=a, r=r, ph=ph, rate=rate, ax=ax, az=az,
                                           spin=float(rng.uniform(0, 1))))
                    break

    def _moon_pos(self, mo):
        ang = mo["ph"] + mo["rate"] * self.age
        return mo["a"] * (math.cos(ang) * mo["ax"] + math.sin(ang) * mo["az"])

    def discs(self):
        # the globe first (it paces the pass); rings and moons are stragglers that follow it out
        out = [((0.0, 0.0, 0.0), 1.0 + self.sph.halo * 3)]
        if self.ring is not None:
            out.append(((0.0, 0.0, 0.0), self.ring.rout))
        return out + [(self._moon_pos(mo), mo["r"]) for mo in self.moons]

    def draw(self, lay, cam, t):
        hit = self.at(cam)
        if hit is None:
            return
        cx, cy, R, P = hit
        B = basis(P)
        L = self.L
        Lc = (B @ L).tolist()
        d = P / np.linalg.norm(P)
        back, front, casters = [], [], []
        for mo in self.moons:
            pos = self._moon_pos(mo)
            # the planet's shadow: a moon fades out as it slips behind the terminator's cylinder
            along = float(pos @ L)
            off_axis = math.sqrt(max(0.0, float(pos @ pos) - along * along))
            lit = 1.0 if along > 0 else float(np.clip((off_axis - 0.9) / 0.25, 0, 1))
            (back if float(pos @ d) > 0 else front).append((mo, pos, lit))
            casters.append(((B @ pos).tolist(), mo["r"]))
        if R < 6.0:
            casters = ()
        for mo, pos, lit in back:
            self._moon(lay, cam, mo, pos, lit, t)
        if self.ring is not None:
            self.ring.pole = B @ self.sph.E[1]
        # auto-exposure, as an eye or a camera would: a big, mostly sunlit disc is turned down
        ev = 1.0 / (1.0 + 1.1 * min(1.0, PI * R * R / (cam.W * cam.bottom)) * 0.5 * (1.0 - float(L @ d)))
        self.sph.draw(lay, cx, cy, R, B, L, spin=self.spin0 + self.spin_rate * self.age, t=self.age,
                      gain=self.gain, casters=casters, ring=self.ring, ev=ev)
        if self.ring is not None:
            self.ring.draw(lay, cx, cy, R, Lc, gain=self.gain, expo=self.sph.expo * ev)
        for mo, pos, lit in front:
            self._moon(lay, cam, mo, pos, lit, t)

    def _moon(self, lay, cam, mo, pos, lit, t):
        hit = self.at(cam, pos)
        if hit is None or lit <= 0.0:
            return
        x, y, s, P = hit
        mo["sph"].draw(lay, x, y, s * mo["r"], basis(P), self.L, spin=mo["spin"] + 0.002 * self.age,
                       gain=self.gain * lit)


# =============================================================================
class Asteroid(Encounter):
    """A single tumbling rock, passing closer and quicker than any planet would."""

    kind, family, cls = "asteroid", "rock", "ASTEROID"
    PHASE = (20.0, 70.0)         # mostly sunlit: with no air to soften it, a rock past half phase is a black lump
    k_far = 0.09

    def build(self):
        rng = self.rng
        kw = yield from T.bake_rock(rng, 128)
        self.rock = Rock(**dict(kw, expo=0.78))
        close = self.close if self.close is not None else rng.random()
        self._path(2.1 + 2.6 * close)
        self.k_near = float(rng.uniform(0.042, 0.056))
        self.radius_km = float(np.exp(rng.uniform(math.log(0.4), math.log(40.0))))
        self.extent = 1.35
        self.axis = _unit(rng.normal(size=3))
        self.wob = _unit(rng.normal(size=3))
        self.w1 = 2 * PI / float(rng.uniform(22, 50)) * float(rng.choice([-1, 1]))
        self.w2 = self.w1 * float(rng.uniform(0.15, 0.4))
        self.R0 = rot(_unit(rng.normal(size=3)), float(rng.uniform(0, 2 * PI)))

    def draw(self, lay, cam, t):
        hit = self.at(cam)
        if hit is None:
            return
        cx, cy, R, P = hit
        B = basis(P)
        turn = rot(self.wob, self.w2 * self.age) @ rot(self.axis, self.w1 * self.age) @ self.R0
        self.rock.draw(lay, cx, cy, R, (B @ turn).T, (B @ self.L).tolist(), gain=self.gain)


class Comet(Encounter):
    """A small bright head and two long tails, streaming away from the sun."""

    kind, family, cls = "comet", "comet", "COMET"
    PHASE = (58.0, 122.0)        # the sun well to one side: the tails lie across the sky
    SUN_INWARD = False           # ... and (see build) on the side it leaves by, so they trail it

    def build(self):
        rng = self.rng
        self.noise = periodic_noise(256, 256, beta=2.0, seed=int(rng.integers(1 << 30)))
        yield
        close = self.close if self.close is not None else rng.random()
        self._path(17.0 + 16.0 * close)                      # in coma radii: the head stays small
        # the sun on the side the comet is leaving by, so its tails lie back across the window
        # (or square to its path) and stay in view as the head slides out
        bd = self.b / self.ratio
        for _ in range(60):
            n = math.hypot(self.L[0], self.L[1])
            if n > 0.55 and -0.97 < -(self.L[0] * bd[0] + self.L[1] * bd[1]) / n < 0.2:
                break
            self._sun(*self.PHASE)
        self.k_near = float(rng.uniform(0.027, 0.034))
        self.length = float(rng.uniform(30, 55))
        self.bend = float(rng.uniform(0.3, 1.0)) * float(rng.choice([-1, 1]))
        self.dust, self.ion = float(rng.uniform(0.65, 1.15)), float(rng.uniform(0.65, 1.15))
        self.radius_km = float(rng.uniform(30e3, 90e3))         # the coma, not the few-km nucleus
        self.extent = 5.0
        self.thin = 1.0

    def _tail(self, B):
        """Screen direction and visible length (coma radii) of the tail, seen through basis B."""
        Lc = B @ self.L
        n = math.hypot(Lc[0], Lc[1])
        tdir = (-Lc[0] / n, -Lc[1] / n) if n > 1e-3 else (1.0, 0.0)
        vis = self.length * max(n, 0.15)
        # a tail lying back across the ship's path must end well short of it, or the ship
        # would fly down its length: keep it to the near side of the path
        back = -(tdir[0] * self.b[0] + tdir[1] * self.b[1]) / self.ratio
        if back > 0.3:
            vis = min(vis, 0.72 * self.ratio / back)
        return tdir, vis

    def discs(self):
        # the coma, then beads along the tail (it trails away from the sun, wherever that is)
        tdir, vis = self._tail(basis([self.m[0], self.m[1], 1.0]))
        return [((tdir[0] * vis * i / 5, tdir[1] * vis * i / 5, 0.0), 4.0 + 0.06 * vis * i) for i in range(6)]

    def step(self, dt, vf, cam):
        super().step(dt, vf, cam)
        if self.leaving and not self.gone:                   # the head is out: let the tail thin away
            self.thin += (0.0 - self.thin) * min(1.0, dt * 0.3)
            self.gone = self.gone or self.thin < 0.03

    def draw(self, lay, cam, t):
        hit = self.at(cam)
        if hit is None:
            return
        cx, cy, S, P = hit
        tdir, vis = self._tail(basis(P))
        Sd = max(S, 0.6)                                     # far off, the head is a faint point
        draw_comet(lay, cx, cy, Sd, tdir, vis, self.noise, self.age,
                   gain=self.gain * self.thin * min(1.0, S / Sd) ** 1.5, bend=self.bend, dust=self.dust, ion=self.ion)


class StarPass(Encounter):
    """The local star itself going by at a respectful distance - alone, as a close pair, or
    (a red dwarf) with a planet that follows it in and is lit from the side the star left by."""

    family = "star"
    k_near = 0.037

    def __init__(self, rng, kind="star", aspect=0.6, close=None, style=None):
        self.kind, self.style = kind, style
        super().__init__(rng, aspect, close)

    def build(self):
        rng = self.rng
        self.noise = periodic_noise(256, 256, beta=1.8, seed=int(rng.integers(1 << 30)))
        kw = yield from T.bake_star(rng, "red" if self.kind == "system" else self.style)
        self.stars = [dict(sph=Sphere(**kw), glow=kw["glow"], r=1.0, off=np.zeros(3), spin=float(rng.uniform(0, 1)))]
        self.cls, self.radius_km = kw["cls"], kw["radius_km"]
        close = self.close if self.close is not None else rng.random()
        self._path(7.5 + 7.5 * close, rho0=0.002)
        self.planet, self.on_planet = None, False
        self.ang = float(rng.uniform(0.1, 0.7))
        self.extent = 3.2            # the glow is all but gone this far out
        if self.kind == "binary":
            yield
            others = [k for k in T.STARS if k != kw["style"]]
            kw2 = yield from T.bake_star(rng, str(rng.choice(others)))
            r2 = float(rng.uniform(0.35, 0.75))
            self.stars.append(dict(sph=Sphere(**kw2), glow=kw2["glow"], r=r2, off=np.zeros(3),
                                   spin=float(rng.uniform(0, 1))))
            self.sep = float(rng.uniform(3.5, 7.0))
            self.orb_n = _unit([rng.normal(0, 0.5), 1.0, rng.normal(0, 0.6)])
            self.orb_rate = 2 * PI / float(rng.uniform(55, 95)) * float(rng.choice([-1, 1]))
            self.orb_ph = float(rng.uniform(0, 2 * PI))
            self.cls = "BINARY STAR"
            self.ratio = max(self.ratio, 0.65 * self.sep + 9.0)
            self._shape(self.aspect)
        elif self.kind == "system" or (self.kind == "star" and kw["style"] == "red" and rng.random() < 0.5):
            yield
            pl = Planet(rng, str(rng.choice(["gas", "gas", "ringed", "ringed", "ice", "desert", "lava", "rocky"])),
                        self.aspect, close=float(rng.uniform(0.2, 0.7)))
            pl.host = self
            yield from pl.build()
            pl.desig = self.desig + " b"
            self.planet = pl

    def adopt(self, pl):
        """Fit a planet (its own path just chosen) to this star's: the same radiant, deeper
        along the line, out through the other side of the window, and lit from the side the
        star leaves by - so it arrives gibbous, after the star has gone."""
        pl.m_n = self.m_n.copy()
        side = -math.copysign(1.0, self.e_n[0] - self.m_n[0])
        pl.e_n = np.array([side, float(self.rng.uniform(-0.8, 0.45))])
        pl._shape(self.aspect)
        pl.size = float(np.clip(pl.radius_km / self.radius_km, 0.035, 0.8))
        pl.depth = self.ratio * float(np.clip(8.0 * pl.size, 0.3, 1.4))
        pl._sun(30.0, 85.0, toward=self.b / self.ratio)

    def _shape(self, aspect):
        super()._shape(aspect)
        if getattr(self, "planet", None) is not None:
            self.planet._shape(aspect)

    def step(self, dt, vf, cam):
        pl = self.planet
        if pl is not None:
            pl.age, pl.gain = self.age + dt, self.gain
            # the planet takes over the pacing (and the console) once the star is out of the window
            if not self.on_planet and not Encounter.in_view(self, cam):
                self.on_planet = True
        super().step(dt, vf, cam)

    def _orbit(self):
        """Place a binary's two stars on their mutual orbit."""
        a = self.orb_ph + self.orb_rate * self.age
        e1 = _unit(np.cross(self.orb_n, [0.0, 0.0, 1.0]))
        arm = (math.cos(a) * e1 + math.sin(a) * np.cross(self.orb_n, e1)) * self.sep
        self.stars[0]["off"], self.stars[1]["off"] = arm * -0.35, arm * 0.65

    def discs(self):
        if len(self.stars) == 2:
            self._orbit()
        return [(st["off"], self.extent * st["r"]) for st in self.stars]

    def in_view(self, cam, core=False):
        # (a pair counts as its own core: both stars must be out before the range runs free)
        return (super().in_view(cam, core and len(self.stars) == 1)
                or (self.planet is not None and self.planet.in_view(cam, core)))

    def lead(self):
        return self.planet if self.on_planet else self

    def seek(self, p):
        """As Encounter.seek; with a planet in tow, 1..2 runs the planet's own pass."""
        super().seek(min(p, 1.0))
        pl = self.planet
        self.on_planet = pl is not None and p > 1.0
        if self.on_planet:
            ze, z0 = pl._z_edge() * pl.size, self.z + pl.depth
            self.z = ze * (z0 / ze) ** (2.0 - p) - pl.depth

    def draw(self, lay, cam, t):
        if len(self.stars) == 2:
            self._orbit()
        if self.planet is not None:                          # always the farther of the two
            self.planet.draw(lay, cam, t)
        items = []
        for st in self.stars:
            hit = self.at(cam, st["off"])
            if hit is not None:
                items.append((hit[3][2], st, hit))
        for _, st, (cx, cy, s, P) in sorted(items, key=lambda it: -it[0]):
            R = s * st["r"]
            draw_star(lay, cx, cy, R, st["glow"], self.noise, self.age, gain=self.gain, ang=self.ang)
            st["sph"].draw(lay, cx, cy, R, basis(P), self.L, spin=st["spin"] + self.age / 400.0, gain=self.gain)


class Field(Encounter):
    """An asteroid field: dozens of rocks at many depths, a few of them close and detailed.

    Unlike a single body the field is crossed at a steady speed once the ship is in it (the
    closing rate is exponential only on the way in), because rocks at different depths have to
    slide past each other for the parallax to read.  A corridor around the ship's path is
    empty, so nothing comes at the window.  The crossing is over when the window has emptied,
    not when the last rock is astern: the final stragglers fade, and the gap begins."""

    kind, family, cls = "field", "rock", "ASTEROID FIELD"
    # lit from close behind the ship: the window is 90 degrees wide, so a rock at its edge is seen
    # 45 degrees round from one at the middle, and a sun far to one side would leave half the
    # field as black silhouettes - which read as holes, not rocks
    PHASE = (10.0, 40.0)
    DEPTH = 15.0                 # half depth of the field along the path, in hero-rock radii
    UNIT_KM = 38.0

    def build(self):
        rng = self.rng
        self.shapes = []
        for _ in range(3):
            kw = yield from T.bake_rock(rng, 64)
            self.shapes.append(kw)
            yield
        self._path(1.0)
        self.z = 95.0
        D = self.DEPTH
        tint = np.array(T.ROCK_TYPES[str(rng.choice(list(T.ROCK_TYPES)))][0])
        n = int(rng.integers(100, 140))
        # pebbles: spread over a flattened disc around the path, clear of a corridor along it,
        # and small for their distance - they are drawn as simple lumps and must stay little
        rad = 1.5 + 15.0 * rng.uniform(0, 1, n) ** 0.75
        ang = rng.uniform(0, 2 * PI, n)
        self.px, self.py = rad * np.cos(ang), rad * np.sin(ang) * 0.62
        self.pz = rng.uniform(-D, D + 8.0, n)
        self.pr = np.hypot(self.px, self.py) * rng.uniform(0.008, 0.036, n)
        self.pcol = np.clip(tint[None, :] * rng.uniform(0.6, 1.15, (n, 1)) + rng.normal(0, 0.015, (n, 3)), 0.05, 1.0)
        self.pshape = np.column_stack([rng.uniform(0, 2 * PI, n), rng.normal(0, 0.12, n), rng.uniform(0.55, 1.0, n),
                                       rng.uniform(0, 2 * PI, (n, 3))])
        # dust: fine motes hugging the path, which is what streams past closest
        nd = 150
        rad = 0.35 + 4.5 * rng.uniform(0, 1, nd) ** 0.8
        ang = rng.uniform(0, 2 * PI, nd)
        self.dx, self.dy = rad * np.cos(ang), rad * np.sin(ang) * 0.7
        self.dz = rng.uniform(-D - 6, D + 6, nd)
        self.dr = rng.uniform(0.006, 0.02, nd)
        self.dcol = np.clip(tint[None, :] * rng.uniform(0.5, 1.0, (nd, 1)), 0.05, 1.0)
        self.dshape = np.column_stack([rng.uniform(0, 2 * PI, nd), np.zeros(nd), np.ones(nd),
                                       rng.uniform(0, 2 * PI, (nd, 3))])
        # The detailed ones, on alternating sides, a few of them close enough to loom.  They are
        # staggered not in depth but in where the ship is when each slides out of the window (a
        # rock far to the side leaves early for its depth, so it is set deeper): all of them are
        # in the cloud ahead on the way in, and they leave one after another, at a steady rate,
        # from the moment the ship enters to the end of the crossing.
        self.heroes = []
        nh = int(rng.integers(12, 18))
        side = float(rng.choice([-1, 1]))
        self.z_out = -0.6 * D        # where the ship is when the last of them leaves: the far end
        for i in range(nh):
            r = float(rng.uniform(0.5, 1.4))
            lat = r / float(rng.uniform(0.07, 0.30) if i % 3 == 0 else rng.uniform(0.06, 0.14))
            a = float(rng.uniform(-0.75, 0.75)) + (0.0 if side > 0 else PI)
            side = -side
            x, y = lat * math.cos(a), lat * math.sin(a) * 0.7
            # its range when its centre crosses the window's edge, and the ship's position then
            edge = max(abs(x) / (1.0 - math.copysign(1.0, x) * self.m[0]),
                       abs(y) / (self.aspect - math.copysign(1.0, y) * self.m[1]))
            leaves = 0.85 * D + (self.z_out - 0.85 * D) * (i + float(rng.uniform(0.15, 0.85))) / nh
            kw = self.shapes[i % 3]
            rock = Rock(**dict(kw, colour=np.clip(np.array(kw["colour"]) * rng.uniform(0.85, 1.1), 0, 1)))
            self.heroes.append(dict(rock=rock, r=r, x=x, y=y, z=edge - leaves,
                                    axis=_unit(rng.normal(size=3)), w=2 * PI / float(rng.uniform(25, 70)),
                                    R0=rot(_unit(rng.normal(size=3)), float(rng.uniform(0, 6.28))),
                                    # what it looks like while still a speck (see draw)
                                    speck=rock.colour * float(kw["map"].levels[0][0][:, 3].mean()) * 1.1,
                                    lump=[float(rng.uniform(0, 2 * PI)), 0.0, float(rng.uniform(0.7, 1.0)),
                                          *rng.uniform(0, 2 * PI, 3)]))
        self.radius_km = self.UNIT_KM
        self.desig = f"{n + nh} BODIES"
        self.speed = float(rng.uniform(0.24, 0.31))
        self.k_in = float(rng.uniform(0.036, 0.044))
        self.tail = 1.0              # brightness of the last stragglers, as they are let go

    def _busy(self, cam):
        """How many of the detailed rocks are in the window."""
        n = 0
        for h in self.heroes:
            zi = self.z + h["z"]
            if zi > 0.3:
                x, y, R = cam.cx + cam.f * (self.m[0] + h["x"] / zi), cam.cy + cam.f * (self.m[1] + h["y"] / zi), \
                    cam.f * h["r"] / zi
                n += R > 1.2 and -R < x < cam.W + R and -R < y < cam.bottom + R
        return n

    def step(self, dt, vf, cam):
        self.age += dt
        if abs(cam.aspect - self.aspect) > 1e-6:
            self._shape(cam.aspect)
        target = 0.0 if self.fading else 1.0
        self.gain += (target - self.gain) * min(1.0, dt * (0.9 if self.fading else 0.22))
        self.z -= (self.k_in * max(self.z - self.DEPTH, 0.0) + self.speed) * vf * dt
        if not self.gone:
            if self.fading and self.gain < 0.02:
                self.gone = True
            elif self.z < 0.4 * self.DEPTH:
                # past the thick of it: once the last detailed rock has left, let the pebbles fade
                self.tail = min(1.0, max(0.0, self.tail + (dt if self._busy(cam) else -dt) / 6.0))
                self.gone = self.tail <= 0.0
        else:
            self.astern += dt
            self.cleared = self.fading or self.astern > 10.0

    def seek(self, p):
        """0 .. 0.3: the approach; 0.3 .. 1: through the field, to where the last rock leaves."""
        D = self.DEPTH
        self.z = 95.0 + (D - 95.0) * p / 0.3 if p < 0.3 else D + (self.z_out - D) * (p - 0.3) / 0.7
        self.gain, self.tail, self.gone, self.cleared, self.astern = 1.0, 1.0, False, False, 0.0

    def range_km(self):
        """To the middle of the field: like any contact's, it counts down, then up."""
        return abs(self.z - 0.5 * (self.DEPTH + self.z_out)) * self.UNIT_KM

    def status(self):
        if self.z > self.DEPTH:
            return "FIELD AHEAD"
        if not self.gone:
            return f"IN TRANSIT {min(99, int(100 * (self.DEPTH - self.z) / (self.DEPTH - self.z_out))):02d}%"
        return "FIELD ASTERN"

    def bearing(self):
        return 0.0 if self.z > 0.5 * (self.DEPTH + self.z_out) else PI

    def scope_x(self):
        return float(self.m[0])

    def _project(self, cam, x, y, z):
        zi = self.z + z
        ok = zi > 0.25
        zs = np.where(ok, zi, 1.0)
        return cam.cx + cam.f * (self.m[0] + x / zs), cam.cy + cam.f * (self.m[1] + y / zs), cam.f / zs, ok

    def draw(self, lay, cam, t):
        L = self.L
        Lc = (L[0], L[1], -L[2])
        # entering and leaving, the cloud thins out instead of popping
        edge = float(smoothstep(-self.DEPTH - 2.0, -self.DEPTH + 4.0, self.z)) * self.tail
        sx, sy, s, ok = self._project(cam, self.px, self.py, self.pz)
        dxs, dys, ds, dok = self._project(cam, self.dx, self.dy, self.dz)
        # a detailed rock still too far to show any detail is one more lump among the pebbles: the
        # full shader costs the same for two pixels as for twenty, and far off there are a dozen
        near, far = [], []
        for h in sorted(self.heroes, key=lambda h: -h["z"]):
            zi = self.z + h["z"]
            if zi < 0.3:
                continue
            P = np.array([self.m[0] * zi + h["x"], self.m[1] * zi + h["y"], zi])
            cx, cy, R = cam.cx + cam.f * P[0] / zi, cam.cy + cam.f * P[1] / zi, cam.f * h["r"] / zi
            if not (cx < -2 * R or cx > cam.W + 2 * R or cy < -2 * R or cy > cam.bottom + 2 * R):
                (near if R >= 2.0 else far).append((h, P, cx, cy, R))
        fx, fy, fr = (np.array([it[k] for it in far], np.float64) for k in (2, 3, 4))
        draw_pebbles(lay, np.concatenate([sx[ok], dxs[dok], fx]), np.concatenate([sy[ok], dys[dok], fy]),
                     np.concatenate([(s * self.pr)[ok], (ds * self.dr)[dok], fr * 0.85]),
                     np.concatenate([self.pcol[ok], self.dcol[dok], [it[0]["speck"] for it in far] or self.pcol[:0]]),
                     np.concatenate([self.pshape[ok], self.dshape[dok],
                                     [it[0]["lump"] for it in far] or self.pshape[:0]]),
                     self.age, Lc, gain=self.gain * edge)
        for h, P, cx, cy, R in near:
            B = basis(P)
            turn = rot(h["axis"], h["w"] * self.age) @ h["R0"]
            h["rock"].draw(lay, cx, cy, R, (B @ turn).T, (B @ L).tolist(), gain=self.gain * edge)


KINDS = ("gas", "ringed", "rocky", "ice", "desert", "ocean", "lava", "asteroid", "field", "comet", "star", "binary",
         "system")


FAMILY = {k: "planet" for k in Planet.BAKERS}
FAMILY.update(asteroid="rock", field="rock", comet="light", star="light", binary="light", system="light")


def make(kind, rng, aspect=0.6, close=None, style=None):
    """An unbuilt encounter of the given kind."""
    if kind in Planet.BAKERS:
        return Planet(rng, kind, aspect, close, style)
    if kind == "asteroid":
        return Asteroid(rng, aspect, close)
    if kind == "comet":
        return Comet(rng, aspect, close)
    if kind == "field":
        return Field(rng, aspect, close)
    if kind in ("star", "binary", "system"):
        return StarPass(rng, kind, aspect, close, style)
    raise ValueError(f"unknown encounter kind {kind!r}; one of {', '.join(KINDS)}")
