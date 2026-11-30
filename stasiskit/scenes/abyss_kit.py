# SPDX-License-Identifier: AGPL-3.0-or-later
"""ABYSSAL TANK - the creature toolkit: what every animal in the tank is made of.

Nothing here knows about jellyfish.  It holds the pieces a new animal needs:

  Creature   the protocol the scene drives (see abyss.py for the contract in prose)
  Swimmer    a Creature with stage manners: drift to a target, linger, swim off, approach and retreat
  Env        what the tank tells its animals: frame size, light shafts, currents, fog, glints, line art,
             and how to composite solid bodies (paint), local lights (lamp) and glows in the water (halo)
  size_at    the tank's perspective: how big a thing looks at a given depth
  Cloud      a creature's light, as projected points, composited in depth layers
  Chains     bundles of inextensible strands (tentacles, arms) trailing in the water
  rot        the body-to-screen matrix of a tilted, pitched, spinning animal
  pulse      the swimming beat (quick squeeze, slow relaxation)
  profile    a smooth outline through a few knots
  make_lut   a cyclic colour ramp, so an animal can drift through a palette

Rendering model.  A translucent animal is drawn as a cloud of light points sampled
evenly over its surfaces and added up with bilinear weights (so slow motion is smooth
at sub-pixel level).  Where a surface turns edge-on its points bunch up, which gives
the bright silhouettes and creases of a thin glassy shell for free.  Each point also
names a depth layer (back wall / core / front wall); layers are composited far to near
and a layer may veil what lies behind it, so the far side of a bell shows through the
near side like glass while its arms still hide the wall behind them.
"""

import math

import numpy as np

F = np.float32
TAU = 2.0 * math.pi
BACK, CORE, FRONT = 0, 1, 2


def pulse(u, a=0.14):
    """Bell contraction 0..1 over one beat (u in [0, 1)): a quick squeeze that peaks at u = a and
    then relaxes slowly, so the glide is long.  Works on arrays."""
    v = u / a
    return v * v * np.exp(2.0 - 2.0 * v)


def smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def profile(knots, s, soft=0.03):
    """A smooth curve through (position, value) knots, read at s: straight between the knots, then
    rounded off over `soft` of the range.  For the outlines of bodies (a mantle, a fish's back)."""
    xs, ys = zip(*knots)
    g = np.linspace(xs[0], xs[-1], 400)
    v = np.interp(g, xs, ys)
    k = max(1, int(soft * 400))
    c = np.cumsum(np.concatenate([[0.0], np.full(k, v[0]), v, np.full(k, v[-1])]))
    return np.interp(s, g, (c[2 * k + 1:] - c[:-2 * k - 1]) / (2 * k + 1))


def size_at(depth):
    """Apparent size of a thing at `depth` relative to its size against the glass (depth 1): the tank's
    perspective.  The scene sizes its cast with it, and a Swimmer that changes depth scales itself by it."""
    return max(depth, 0.0) ** 1.5


def make_lut(stops, n=256):
    """Cyclic colour ramp of shape (3, n) from [(position 0..1, (r, g, b)), ...] (smooth between stops)."""
    stops = sorted(stops)
    pos = np.array([p for p, _ in stops] + [stops[0][0] + 1.0])
    col = np.array([c for _, c in stops] + [stops[0][1]], np.float64)
    u = (np.arange(n) / n - pos[0]) % 1.0 + pos[0]
    k = np.clip(np.searchsorted(pos, u, "right") - 1, 0, len(pos) - 2)
    f = (u - pos[k]) / np.maximum(pos[k + 1] - pos[k], 1e-9)
    f = f * f * (3 - 2 * f)
    return np.ascontiguousarray((col[k] * (1 - f)[:, None] + col[k + 1] * f[:, None]).T.astype(F))


def rot(tilt, pitch, spin):
    """Body-to-screen matrix for an animal whose axis is local +y: spin about the axis, pitch the apex
    toward the viewer (+) or away (-), then lean it `tilt` radians clockwise on screen.
    Rows give screen x (right), screen y (DOWN) and z (toward the viewer)."""
    cs, ss = math.cos(spin), math.sin(spin)
    cp, sp = math.cos(pitch), math.sin(pitch)
    ct, st = math.cos(tilt), math.sin(tilt)
    ry = np.array([[cs, 0, ss], [0, 1, 0], [-ss, 0, cs]])
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    rz = np.array([[ct, st, 0], [-st, ct, 0], [0, 0, 1]])
    m = rz @ rx @ ry
    m[1] *= -1.0
    return m.astype(F)          # float32, so that point clouds built from it stay float32


class Env:
    """What the tank tells its animals.  The scene owns one and refreshes it every frame.

    W, H        frame size in pixels            t       scene time in seconds
    rng         the scene's random generator    ascii   True while the ASCII renderer is showing
    unit        frame size / 96 px: scale for speeds and sizes given in pixels of a 48-row terminal
    drift       the tank's slow sideways current, px/s
    rays        (H, W) light-shaft intensity for this frame, 0..~1
    haze        the colour distant things sink into
    gain        exposure of animal light: 1 in blocks mode; more in ASCII mode, where the scene sets
                it before every draw() (less for distant animals, which should read as faint marks)
    ink         ASCII mode only, else None: the line-art accumulators behind stroke() and bead()
    shade       ASCII mode only, else None: (H, W) share of the water still showing through the
                animals; anything opaque multiplies it down (Cloud.flush and paint() do so themselves)
    back        ASCII mode only, else None: (H, W, 3) the backdrop the scene lays under the glyphs.
                paint() composites solid bodies into it, so a dark flank shows in its true colour
    lamps       local lights declared with lamp() since the last update: the scene lets them fall on
                the marine snow around them

    flow(x, y, z)  water velocity at points      light(x, y)   shaft intensity at points
    fog(rgb, d)    a colour seen at depth d      paint(...)    composite a solid patch
    veil(d)        how solid a body looks at d   halo(...)     a soft glow in the water
    stroke(...)    line art for ASCII mode       bead(...)     round glyphs for ASCII mode
    crisp(x, y)    positions for hair-thin lines (snapped to pixels in ASCII mode)
    shed(...)      release glints                spot(who, R)  a free place on stage
    lamp(...)      declare a local light
    """

    SOLID = 0.8        # ASCII: brightness of a painted body behind its glyphs, relative to blocks mode

    def __init__(self, rng):
        self.rng = rng
        self.W = self.H = 1
        self.t = 0.0
        self.ascii = True
        self.rays = None
        self.haze = np.zeros(3, F)
        self.drift = 0.0
        self.unit = 1.0
        self.gain = 1.0
        self.ink = None            # ASCII line art: (6, rows * cols) accumulators, see stroke() and bead()
        self.shade = None
        self.back = None
        self.lamps = []
        self._shed = self._spot = None     # the scene's glint pool and stage director

    # ---- water motion
    def flow(self, x, y, z=0.0):
        """Water velocity (vx, vy, vz) in px/s at the given points: the slow tank current plus eddies
        at three scales, so things that drift in it (strands, snow) move together but never in step,
        and a long strand is bent differently along its length."""
        t, u = self.t, self.unit
        k = 0.05 / u
        a, b, c = x * k, y * k, z * k
        vx = 0.5 * self.drift + u * (0.8 * np.sin(b * 0.9 + t * 0.11 + c) + 0.55 * np.sin((a + b) * 1.7 - t * 0.07)
                                     + 0.4 * np.sin(b * 3.9 + a * 1.3 + t * 0.13 + c * 2.0))
        vy = u * (0.45 * np.sin(a * 0.8 - t * 0.09 + 1.7) + 0.3 * np.sin((a - b) * 1.5 + t * 0.05)
                  + 0.2 * np.sin(a * 4.3 - b * 1.1 - t * 0.12))
        vz = u * (0.6 * np.sin(a * 0.7 + b * 0.4 + t * 0.08 + 0.6) + 0.35 * np.sin(b * 3.1 - a * 1.9 + t * 0.1))
        return vx, vy, vz

    # ---- light
    def light(self, x, y):
        """Light-shaft intensity (0..~1) at the given pixel positions."""
        if self.rays is None:
            return np.zeros(np.shape(x), F)
        xi = np.clip(np.asarray(x).astype(np.intp), 0, self.W - 1)
        yi = np.clip(np.asarray(y).astype(np.intp), 0, self.H - 1)
        return self.rays[yi, xi]

    def fog(self, rgb, depth, axis=-1):
        """Colour as seen through the water at `depth` (1 = against the glass, 0 = lost in the haze):
        dimmer, greyer and tinted with the haze.  `rgb` has its 3 channels along `axis`."""
        d = float(np.clip(depth, 0.0, 1.0))
        rgb = np.asarray(rgb, F)
        lum = rgb.mean(axis=axis, keepdims=True)
        sat = 0.35 + 0.65 * d
        shape = [1] * rgb.ndim
        shape[axis] = 3
        tint = (self.haze / max(1e-6, float(self.haze.max()))).reshape(shape)
        out = (lum + (rgb - lum) * sat) * (1.0 - 0.45 * (1 - d)) + tint * lum * (0.45 * (1 - d))
        return (out * (0.16 + 0.84 * d ** 1.25)).astype(F)

    def veil(self, depth):
        """How solid an opaque body looks at `depth`: 1 against the glass, and the further back it is the
        more of the water's own light lies in front of it, until it is a ghost in the haze.  Multiply a
        painted body's coverage by it (and pass its colours through fog())."""
        return 1.0 - 0.8 * (1.0 - min(1.0, max(0.0, float(depth)))) ** 1.3

    def paint(self, img, x0, y0, rgb, alpha, glyph=None):
        """Composite a solid or shaded patch "over" the frame: rgb (h, w, 3) with coverage alpha (h, w),
        its top-left corner at pixel (x0, y0); it is clipped to the frame.  Use it for bodies that hide
        what is behind them (a flank, a mantle, a silhouette, a dark eye).

        ASCII mode shows such a body twice over: its colour is composited into the backdrop that the
        scene lays under the glyphs (so a dark body is a dark shape, and a dim one keeps its true
        colour), and its light goes into img, where it picks the glyphs.  `glyph` (h, w), 0..1, says
        how much of each pixel's light may do so (default: all of it): a body can keep its broad
        surfaces calm and leave the letters to its highlights.  Ignored in blocks mode."""
        h, w = alpha.shape
        xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + w, self.W), min(y0 + h, self.H)
        if xa >= xb or ya >= yb:
            return
        cut = (slice(ya - y0, yb - y0), slice(xa - x0, xb - x0))
        a, rgb = alpha[cut], rgb[cut]
        reg = img[ya:yb, xa:xb]
        reg *= (1.0 - a)[..., None]
        if self.shade is None:
            reg += rgb * a[..., None]
            return
        reg += rgb * (a * self.gain if glyph is None else a * glyph[cut] * self.gain)[..., None]
        # the backdrop takes the body (and whatever earlier animals veiled of the water is baked in, so
        # that their veils do not dim a body that is in front of them)
        sh, bk = self.shade[ya:yb, xa:xb], self.back[ya:yb, xa:xb]
        bk *= (sh * (1.0 - a))[..., None]
        bk += rgb * (a * self.SOLID)[..., None]
        sh[:] = 1.0

    def halo(self, img, x, y, r, rgb):
        """A soft round glow of radius r pixels (its 1/e width) in the water at (x, y): the light a lamp
        scatters around itself.  In ASCII mode it goes into the backdrop, behind the glyphs."""
        r = max(float(r), 0.5)
        k = int(2.6 * r) + 1
        x0, y0 = int(round(x)) - k, int(round(y)) - k
        xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + 2 * k + 1, self.W), min(y0 + 2 * k + 1, self.H)
        if xa >= xb or ya >= yb:
            return
        gx = np.exp(-((np.arange(xa, xb, dtype=F) - F(x)) / F(r)) ** 2)
        gy = np.exp(-((np.arange(ya, yb, dtype=F) - F(y)) / F(r)) ** 2)
        dst = img if self.back is None else self.back
        dst[ya:yb, xa:xb] += (gy[:, None] * gx[None, :])[..., None] * np.asarray(rgb, F)

    def lamp(self, x, y, r, rgb):
        """Declare a local light for this frame (call it from update()): position, reach in pixels and
        colour.  The scene lets it fall on the marine snow around it."""
        if len(self.lamps) < 8:
            self.lamps.append((float(x), float(y), max(float(r), 1.0), np.asarray(rgb, F)))

    # ---- ASCII line art
    def stroke(self, x, y, tx, ty, w, fine=False):
        """Declare line-like light (a strand, a rim, a rib): points (x, y) in pixels, their tangent
        (tx, ty) and brightness w.  In ASCII mode the scene draws cells that such lines dominate with
        a stroke glyph that follows the line (| / - \\) instead of a density letter; in blocks mode
        (ink is None) this does nothing.  Directions add up as doubled angles, so opposite tangents
        agree and crossing lines cancel.  fine=True marks a hair-thin line (a tentacle): where it
        grows faint it is left to the thinnest density glyphs (! : .), so it thins out toward its end."""
        ink = self.ink
        if ink is None:
            return
        x, y, w = np.asarray(x, F).ravel(), np.asarray(y, F).ravel(), np.asarray(w, F).ravel()
        tx, ty = np.asarray(tx, F).ravel(), np.asarray(ty, F).ravel() * F(0.5)     # a cell is 1 px by 2 px
        x, y = x + F(0.5), y + F(0.5)                # the pixel that gets most of the point's light is the
        ok = (x >= 0) & (x < self.W) & (y >= 0) & (y < self.H)     # nearest one (cf. Cloud.flush)
        if not ok.all():
            x, y, w, tx, ty = x[ok], y[ok], w[ok], tx[ok], ty[ok]
        yi = y.astype(np.intp)
        cell = (yi >> 1) * self.W + x.astype(np.intp)
        w = w * F(0.5 * self.gain)
        xx, yy = tx * tx, ty * ty
        k = w / (xx + yy + F(1e-9))
        np.add.at(ink[0], cell, w)
        np.add.at(ink[1], cell, k * (xx - yy))
        np.add.at(ink[2], cell, k * (2.0 * tx * ty))
        np.add.at(ink[3], cell, w * (y - (yi & ~1).astype(F)) * F(0.5))      # height of the light in its cell
        if fine:
            np.add.at(ink[4], cell, w)

    def bead(self, x, y, w):
        """Declare point-like lights (a bead on a strand, a photophore): pixel positions and brightness.
        In ASCII mode a cell that such a light dominates shows a round glyph (o); in blocks mode this
        does nothing."""
        ink = self.ink
        if ink is None:
            return
        x, y, w = np.asarray(x, F).ravel() + F(0.5), np.asarray(y, F).ravel() + F(0.5), np.asarray(w, F).ravel()
        ok = (x >= 0) & (x < self.W) & (y >= 0) & (y < self.H)
        np.add.at(ink[5], (y[ok].astype(np.intp) >> 1) * self.W + x[ok].astype(np.intp), w[ok] * F(self.gain))

    def crisp(self, x, y):
        """Pixel positions for hair-thin lines.  In ASCII mode they are snapped to whole pixels, so a
        strand lights one column of cells and reads as a single clean line of glyphs; in blocks mode they
        are returned unchanged (sub-pixel positions keep slow motion smooth)."""
        return (np.rint(x), np.rint(y)) if self.ink is not None else (x, y)

    # ---- glints, staging
    def shed(self, x, y, vx, vy, rgb, life):
        """Release drifting, twinkling motes of light at the given points: arrays of positions,
        velocities (px/s) and lifetimes (s); rgb is (n, 3)."""
        if self._shed is not None:
            self._shed(x, y, vx, vy, rgb, life)

    def spot(self, who, R):
        """A roomy place on stage for animal `who` of radius R to drift to: (x, y) in pixels."""
        return self._spot(who, R) if self._spot is not None else (self.W * 0.5, self.H * 0.4)


class Creature:
    """Base class and protocol for everything that lives in the tank.  abyss.py has the contract in
    prose: how the scene constructs an animal of each rank, and what update() and draw() must do.
    The attributes and methods below are everything the scene reads and calls."""

    kind = ""            # key in the scene's CREATURES table
    depth = 1.0          # 1 = against the glass .. 0 = lost in the haze; the scene draws far to near
    role = "mid"         # the rank the scene gave it ("lead", "hero", "mid", "far", "rare")
    leaving = False      # on its way out of the frame
    done = False         # set True once the animal has left the frame for good
    cost = 0             # rough number of light points per frame
    target = (0.0, 0.0)  # where the scene would like it to drift
    margin = 1.3         # how many body radii outside the frame its centre must start to be out of sight
    roams = False        # True if it honours Swimmer.roam(): scales itself by self.zoom
    entry = "any"        # "side": it only ever enters from the left or the right (never rises from below)
    haunt = None         # (top, bottom) in fractions of the frame height where it likes to be; None: by size

    def update(self, dt, t, env):
        """Advance by dt seconds (0 <= dt <= 0.1).  Must leave the animal drawable."""

    def draw(self, img, glow, t):
        """Composite into img (H, W, 3) and add emissive light to glow (H, W, 3)."""

    def leave(self):
        """Ask the animal to swim out of frame (it sets `done` when it is gone)."""
        self.leaving = True

    def nudge(self, dvx, dvy):
        """The scene easing the animal away from a neighbour: a small change of velocity (px/s)."""

    def linger(self, seconds):
        """The scene asking the animal not to leave for at least that long."""

    def meet(self, other, gap):
        """The scene telling the animal that `other` is passing close: `gap` is the distance between
        the two bodies in units of the sum of their radii (below ~1.5 they nearly touch).  Called every
        frame while that lasts; an animal that wants to answer (a flare of light) keeps its own time."""

    def extent(self):
        """(x, y, radius) of the part worth keeping apart from others, in pixels."""
        return 0.0, 0.0, 0.0


class Swimmer(Creature):
    """Shared stage manners: drift toward a target the scene keeps free, linger, then swim off.

    A subclass calls _stage() from its constructor, moves itself (x, y in pixels, vx, vy in px/s,
    body radius R) toward self.target in update(), and calls _route() there with its reach (how far
    any part of it extends from x, y), which handles retargeting, the dwell time and `done`.

    Approach and retreat.  After roam(far) the animal drifts by itself between the depth it was built
    for (its closest: R0, depth0) and `far`.  _route() then keeps depth, zoom (current size relative to
    the size as built, <= 1) and R (= R0 * zoom) up to date; a subclass that wants to roam must draw
    and simulate itself at that size, i.e. scale everything it built in pixels by self.zoom.
    """

    span = None          # (far, near) depths the animal roams between; None: it keeps its depth

    def _stage(self, rng, W, H, R, depth, x, y, role):
        self.rng, self.W, self.H = rng, W, H
        self.R, self.depth, self.role = float(R), float(depth), role
        self.R0, self.depth0, self.zoom = self.R, self.depth, 1.0      # as built: its closest and largest
        self.x = W * 0.5 if x is None else float(x)
        self.y = H * 0.5 if y is None else float(y)
        self.vx = self.vy = 0.0
        self.target = (self.x, self.y)
        self.leaving = self.done = False
        self.dwell = float(rng.uniform(80, 170))       # seconds on stage before it swims off
        self.retarget = float(rng.uniform(25, 50))
        self.env = None
        self.t = 0.0

    def roam(self, far, near_for=(80.0, 160.0), far_for=(25.0, 50.0), near_first=True):
        """Approach and retreat from now on: stay at the depth the animal was built for (its closest)
        for `near_for` seconds, drift back to depth `far` for `far_for` seconds, and so on; it recedes
        as it leaves.  near_first=False starts it at `far` (a newcomer comes closer once it has arrived)."""
        self.span = (min(float(far), self.depth0), self.depth0)
        self.near_for, self.far_for = near_for, far_for
        self.goal = self.span[1 if near_first else 0]
        self.roam_t = float(self.rng.uniform(*(near_for if near_first else far_for)))
        self._ease = self.depth = self.goal
        self.zoom = size_at(self.depth) / size_at(self.depth0)
        self.R = self.R0 * self.zoom

    def _roam(self, dt):
        far, near = self.span
        self.roam_t -= dt
        if self.leaving:
            self.goal = far
        elif self.roam_t <= 0.0:
            self.goal = far if self.goal == near else near
            self.roam_t = float(self.rng.uniform(*(self.near_for if self.goal == near else self.far_for)))
        k = 1.0 - math.exp(-dt / 12.0)                 # eased twice: the drift starts and ends softly
        self._ease += (self.goal - self._ease) * k
        self.depth += (self._ease - self.depth) * k
        self.zoom = size_at(self.depth) / size_at(self.depth0)
        self.R = self.R0 * self.zoom

    def _route(self, dt, env, reach):
        """Pick new places to drift to; once leaving, report `done` when nothing is left in frame."""
        if self.span is not None:
            self._roam(dt)
        if self.leaving:
            if self._gone(reach):
                self.done = True
            return
        self.dwell -= dt
        self.retarget -= dt
        if self.dwell <= 0:
            self.leave()
        elif self.retarget <= 0 and env is not None:
            self.target = env.spot(self, self.R)
            self.retarget = float(self.rng.uniform(30, 60))

    def _gone(self, reach):
        return self.y + reach < -2 or self.x + reach < -2 or self.x - reach > self.W + 2 or self.y - reach > self.H + 2

    def leave(self):
        """Swim up and out (jellies leave the way they travel: bell first, strands trailing)."""
        self.leaving = True
        side = (self.x - self.W / 2) / self.W
        self.target = (self.x + (side + float(self.rng.uniform(-0.3, 0.3))) * self.W, -self.H * 3.0)

    def extent(self):
        return self.x, self.y, self.R

    def nudge(self, dvx, dvy):
        self.vx += dvx
        self.vy += dvy

    def linger(self, seconds):
        self.dwell = max(self.dwell, seconds)


class Cloud:
    """One creature's light for one frame: projected points gathered part by part, then splatted with
    bilinear weights into per-layer buffers over the creature's bounding box and composited.

    add(x, y, rgb, layer)   x, y: float pixel positions (any shape); rgb: (3, n) light per point,
                            already multiplied by the area or length the point stands for; layer:
                            BACK / CORE / FRONT, one int or an int array per point.
    flush(img, glow, ...)   far-to-near "over" compositing: layer k first dims what is behind it by
                            1 - exp(-veil[k] * its own brightness), then adds its light.  `veil` has
                            one entry per layer (a cloud may use fewer or more than three).
    """

    def __init__(self):
        self.xs, self.ys, self.cs, self.ls = [], [], [], []

    def add(self, x, y, rgb, layer=CORE):
        x = np.asarray(x, F).ravel()
        if not len(x):
            return
        self.xs.append(x)
        self.ys.append(np.asarray(y, F).ravel())
        self.cs.append(np.asarray(rgb, F).reshape(3, -1))
        self.ls.append(layer if isinstance(layer, np.ndarray) else np.full(len(x), layer, np.intp))

    def flush(self, img, glow, env=None, veil=(0.0, 0.0, 0.0), bloom=1.0, lit=0.0):
        """Composite into img and add `bloom` times the light to glow.  env supplies the exposure
        (env.gain), the light shafts (animals brighten by `lit` inside one) and the backdrop shade."""
        if not self.xs:
            return
        gain = 1.0 if env is None else env.gain
        light = None if env is None else env.rays
        shade = None if env is None else env.shade
        H, W = img.shape[:2]
        X, Y = np.concatenate(self.xs), np.concatenate(self.ys)
        C, L = np.concatenate(self.cs, axis=1), np.concatenate(self.ls)
        self.xs, self.ys, self.cs, self.ls = [], [], [], []
        xa, xb, ya, yb = float(X.min()), float(X.max()), float(Y.min()), float(Y.max())
        if xb < -1.0 or xa > W or yb < -1.0 or ya > H or not math.isfinite(xa + xb + ya + yb):
            return
        # points outside the frame are parked on a one-pixel apron around it, which is cropped away below
        if xa < -1.0 or xb > W:
            X, xa, xb = np.clip(X, -1.0, W), max(xa, -1.0), min(xb, float(W))
        if ya < -1.0 or yb > H:
            Y, ya, yb = np.clip(Y, -1.0, H), max(ya, -1.0), min(yb, float(H))
        # the buffer covers the cloud's bounding box plus the far cells that bilinear weights reach,
        # and one spare row and column: taking the origin off a float32 can round it up a whole cell
        bx0, by0 = int(math.floor(xa)), int(math.floor(ya))
        bw, bh = int(math.floor(xb)) + 3 - bx0, int(math.floor(yb)) + 3 - by0
        fx, fy = X - bx0, Y - by0
        ix, iy = fx.astype(np.intp), fy.astype(np.intp)
        fx -= ix
        fy -= iy
        nl = len(veil)
        base = (L * bh + iy) * bw + ix
        w11 = fx * fy
        buf = np.zeros((3, nl * bh * bw), F)
        for off, w in ((0, 1.0 - fx - fy + w11), (1, fx - w11), (bw, fy - w11), (bw + 1, w11)):
            idx = base + off
            for c in range(3):
                np.add.at(buf[c], idx, C[c] * w)
        # crop to the frame (dropping the apron), then composite
        x0, y0, x1, y1 = max(bx0, 0), max(by0, 0), min(bx0 + bw, W), min(by0 + bh, H)
        E = buf.reshape(3, nl, bh, bw)[:, :, y0 - by0:y1 - by0, x0 - bx0:x1 - bx0]
        if light is not None and lit:
            E = E * ((1.0 + lit * light[y0:y1, x0:x1]) * gain)
        elif gain != 1.0:
            E = E * gain
        reg = img[y0:y1, x0:x1]
        for k in range(nl):
            Ek = E[:, k]
            if veil[k] > 0.0:
                keep = np.exp((-veil[k] / gain) * np.maximum(np.maximum(Ek[0], Ek[1]), Ek[2]))
                reg *= keep[..., None]
                if shade is not None:
                    shade[y0:y1, x0:x1] *= keep
            reg += Ek.transpose(1, 2, 0)
        if bloom:
            glow[y0:y1, x0:x1] += E.sum(1).transpose(1, 2, 0) * bloom


class Chains:
    """S inextensible strands of n nodes each in 3-D (x right, y down, z toward the viewer).

    Every node drifts with the water it sits in (plus a little inertia, so a stroke of the bell runs
    down the strand as a whip), then each strand is pulled back to its segment length from the
    anchor outward ("follow the leader").  Positions therefore never stray further from the anchor
    than the strand is long, whatever the time step, so nothing can blow up.

    seg       (S,) segment length per strand in pixels
    P         (S, n, 3) node positions
    curve(B)  smooth render samples: B is an (m, n) matrix from Chains.basis(n, m)
    """

    def __init__(self, seg, n):
        self.seg = np.asarray(seg, np.float64).reshape(-1, 1)
        self.n = int(n)
        self.P = np.zeros((len(self.seg), self.n, 3))
        self.Q = self.P.copy()                        # positions one step ago
        self.dt = 1.0 / 24.0                          # ... and how long that step was

    def hang(self, anchors, direction=(0.0, 1.0, 0.0)):
        """Reset every strand to a straight line from its anchor."""
        k = np.arange(self.n)[None, :, None] * self.seg[:, :, None]
        d = np.asarray(direction, np.float64)
        self.P[:] = anchors[:, None, :] + k * (d[:, None, :] if d.ndim == 2 else d)
        self.Q[:] = self.P

    def drape(self, anchors, rng, sway=0.3):
        """Hang every strand from its anchor in its own gentle curve: what a while of drifting would
        give, so that a new animal does not arrive with its strands combed straight."""
        S, n = len(self.seg), self.n
        j = np.arange(n)[None, :]
        ph, k = rng.uniform(0, TAU, (2, S, 1)), rng.uniform(0.25, 0.7, (2, S, 1))
        lean = rng.normal(0, 0.4 * sway, (2, S, 1))
        d = np.stack([sway * np.sin(ph[0] + k[0] * j) + lean[0], np.ones((S, n)),
                      sway * np.sin(ph[1] + k[1] * j) + lean[1]], -1)
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        self.P[:, 0] = anchors
        self.P[:, 1:] = anchors[:, None, :] + np.cumsum(d[:, :-1] * self.seg[:, :, None], axis=1)
        self.Q[:] = self.P

    def step(self, anchors, flow, dt, keep=0.25, root=None, stiff=None):
        """Advance by dt seconds (dt = 0 only re-attaches the strands to their anchors).

        anchors  (S, 3) where each strand is attached now
        flow     (S, n, 3) or broadcastable: velocity of the water at every node, px/s
        keep     share of its own motion a node keeps per 1/24 s: the inertia that makes the whip
        root     (S, 3) unit vectors: pins the first segment's direction, so a strand leaves the body
                 at a set angle
        stiff    (S, n) in 0..1 per 1/24 s: pulls each segment toward the direction of the one before
                 it, for strands that hold an arc
        """
        P, Q, seg = self.P, self.Q, self.seg
        k = dt * 24.0
        if dt > 0.0:
            # last step's motion, rescaled to this step's length, so the frame rate does not matter
            vel = (P - Q) * (keep ** k * dt / self.dt)
            np.clip(vel, -0.9 * seg[:, :, None], 0.9 * seg[:, :, None], out=vel)
            Q[:] = P
            P += vel
            P += flow * dt
            self.dt = dt
            if stiff is not None:
                stiff = 1.0 - (1.0 - stiff) ** k
        else:
            stiff = None
        P[:, 0] = anchors
        j0 = 1
        if root is not None and self.n > 1:
            P[:, 1] = anchors + root * seg
            j0 = 2
        for j in range(j0, self.n):                   # a loop over the few nodes of a strand, not over strands
            d = P[:, j] - P[:, j - 1]
            if stiff is not None and j > 1:
                d += (P[:, j - 1] - P[:, j - 2] - d) * stiff[:, j, None]
            ln = np.sqrt(np.einsum("ij,ij->i", d, d))[:, None]
            P[:, j] = P[:, j - 1] + d * (seg / np.maximum(ln, 1e-6))

    @staticmethod
    def basis(n, m):
        """(m, n) quadratic B-spline matrix: m samples evenly spaced along a strand of n nodes,
        from the anchor to the tip, smoothing the polyline's corners."""
        a = np.linspace(0.0, n - 1.0, m)              # arc length in segments
        # n spans once the end nodes are doubled; the first and last cover half a segment each,
        # and the curve eases out of / into the doubled node quadratically
        u = np.where(a < 0.5, np.sqrt(2 * a),
                     np.where(a > n - 1.5, n - np.sqrt(np.maximum(2 * (n - 1 - a), 0)), a + 0.5))
        i = np.clip(u.astype(int), 0, n - 1)
        t = u - i
        B = np.zeros((m, n + 2))
        r = np.arange(m)
        B[r, i] = 0.5 * (1 - t) ** 2
        B[r, i + 1] = 0.5 + t - t * t
        B[r, i + 2] = 0.5 * t * t
        B[:, 1] += B[:, 0]                            # fold the doubled end nodes back in
        B[:, n] += B[:, n + 1]
        return np.ascontiguousarray(B[:, 1:n + 1])

    def curve(self, B, rows=slice(None)):
        return B @ self.P[rows]
