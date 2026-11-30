# SPDX-License-Identifier: AGPL-3.0-or-later
"""POOL ROOMS world: the endless complex as a lattice of procedurally built rooms.

Every room is a 12x12 block of cells.  A cell is a vertical prism with a floor height F and a
ceiling height C (a solid wall is a cell whose floor is above its ceiling), plus floor / wall /
ceiling materials, so pools are basins whose floor really drops below the deck, steps are cells
of decreasing height, lintels and beams are cells with a lower ceiling, and so on.  Free-standing
things (slides, ladders, floats, palms...) are lists of analytic primitives: capsules, open
"troughs" (cylinder shells cut by a plane: flumes, leaves) and boxes.

A room's content is a pure function of (seed, rx, ry): its archetype is picked by hashing the
coordinates (rare set pieces: slide halls, atria, column halls, a lazy river that runs for several
rooms), then built with a private generator and mirrored / rotated at random.  Each room owns its
north and west edge (wall, door, arch, colonnade...).  The renderer works on a window of 7x7
rooms around the camera, assembled here together with two small light maps (ambient occlusion
and the glow of nearby water).
"""

import math

import numpy as np

from ..util import hash01

P = 12                      # room size in cells
RAD = 3                     # window radius in rooms
NR = 2 * RAD + 1
NW = NR * P + 2             # window size in cells, with a solid border
LM = 4                      # ambient-occlusion texels per cell
EYE = 0.5                   # standing eye height
WL = -0.06                  # water level in every basin
BIG = 1000.0                # floor height of a solid cell (its ceiling is -BIG)
TAU = 2 * math.pi

# floor materials
F_TILE, F_COPING, F_BASIN, F_LANEX, F_LANEY, F_STILL, F_DEEP, F_RIVER, F_ACCENT, F_SOIL, F_KIDS = range(11)
F_WATER = (F_BASIN, F_LANEX, F_LANEY, F_STILL, F_DEEP, F_RIVER, F_KIDS)
# wall materials (the first four are white tile with differently coloured trim bands)
W_TILE, W_TRIM1, W_TRIM2, W_TRIM3, W_GLASS, W_ACCENT, W_FALL, W_PLANTER = range(8)
# ceiling materials
C_PANEL, C_STRIPX, C_STRIPY, C_PLAIN, C_SKY, C_DOWN = range(6)
# edge kinds
K_DOOR, K_LINTEL, K_ARCH, K_WIDE, K_COLON, K_OPEN, K_GLASS, K_PORT, K_SOLID, K_RIVER, K_LOW = range(11)
# wall decals: 1 = wall lamp, 2.. = signs (two cells wide; +64 marks the second cell);
# +32 = an underwater light on the basin face below
D_LAMP, D_UW, D_HALF = 1, 32, 64
# primitive types and shading models
T_CAPSULE, T_BOX, T_TROUGH = 0, 1, 2
S_MATTE, S_CHROME, S_FLUME, S_JET, S_LEAF, S_BALL = range(6)
# colour slots of the object palette (resolved per look by the renderer)
(O_WHITE, O_STEEL, O_YELLOW, O_CORAL, O_MINT, O_LILAC, O_RED, O_BLUE, O_TRUNK, O_LEAF, O_LEAF2, O_TERRA, O_WOOD,
 O_AQUA, O_DARK, O_ORANGE, O_CREAM, O_SKY) = range(18)
PASTELS = (O_YELLOW, O_CORAL, O_MINT, O_LILAC)
NPRIM = 21                  # columns of a primitive row (see prim())

SIGNS = ("DEEP END", "SHALLOW", "1.2 m", "1.8 m", "3.5 m", "NO DIVING", "POOL", "SLIDE >", "< SLIDE", "EXIT",
         "LANES 1-4", "SHOWERS", "QUIET", "WAVES", "LEVEL 2", "KIDS")

# archetypes: weight, sides blocked in the canonical frame, allowed transforms ("all" or "wall":
# those that keep the canonical north wall on an edge this room owns), interest for the walker
ARCHE = {
    "quad": (0.270, "", "all", 0.0),
    "lap": (0.070, "N", "wall", 0.4),
    "wading": (0.055, "", "all", 0.5),
    "corridor": (0.060, "", "all", 0.0),
    "piers": (0.045, "", "all", 0.2),
    "glass": (0.040, "", "all", 0.5),
    "kiddie": (0.040, "", "all", 1.0),
    "columns": (0.045, "", "all", 1.0),
    "atrium": (0.050, "", "all", 1.2),
    "fall": (0.045, "N", "wall", 1.2),
    "deep": (0.035, "N", "wall", 0.9),
    "helix": (0.035, "", "all", 2.4),
    "flume": (0.040, "N", "wall", 2.0),
    "racer": (0.030, "N", "wall", 2.2),
    "rotunda": (0.040, "", "all", 1.3),
}
SLIDES = ("helix", "flume", "racer", "kiddie")
ARCHE_NAMES = tuple(ARCHE)
_CUM = np.cumsum([ARCHE[k][0] for k in ARCHE_NAMES])
SIDES = "NESW"
STEP = {"N": (0, -1), "E": (1, 0), "S": (0, 1), "W": (-1, 0)}


# ----------------------------------------------------------------------------- primitives
def prim(kind, a, b, r, col, shade=S_MATTE, col2=None, freq=0.0, duty=0.5, s0=0.0, up=(0.0, 0.0, 1.0),
         cut=0.0, sign=1.0, anim=0.0, thin=0.0):
    """One primitive row.  Capsule / trough: endpoints a, b and radius r.  Box: centre a, half sizes b,
    yaw r.  A trough keeps the part of the cylinder shell where sign * (normal . up) < cut."""
    return [kind, a[0], a[1], a[2], b[0], b[1], b[2], r, shade, col, col if col2 is None else col2, freq, duty,
            s0, up[0], up[1], up[2], cut, sign, anim, thin]


def _smooth(pts, step):
    """Resample a control polyline as a Catmull-Rom curve at roughly uniform spacing."""
    p = np.asarray(pts, np.float64)
    p = np.concatenate([p[:1] * 2 - p[1:2], p, p[-1:] * 2 - p[-2:-1]])
    out = []
    for i in range(1, len(p) - 2):
        n = max(2, int(math.ceil(np.linalg.norm(p[i + 1] - p[i]) / step)))
        t = (np.arange(n) / n)[:, None]
        out.append(0.5 * ((2 * p[i]) + (-p[i - 1] + p[i + 1]) * t
                          + (2 * p[i - 1] - 5 * p[i] + 4 * p[i + 1] - p[i + 2]) * t * t
                          + (-p[i - 1] + 3 * p[i] - 3 * p[i + 1] + p[i + 2]) * t ** 3))
    out.append(p[-2:-1])
    return np.concatenate(out)


def ring_prims(c, R, r, col, col2=O_WHITE, normal=(0, 0, 1), n=10, anim=0.0, seg=2):
    """A torus as a ring of capsules, in `seg` alternating colour sections."""
    nx, ny, nz = normal
    u = np.array([1.0, 0, 0]) if abs(nz) > 0.5 else np.array([-ny, nx, 0.0])
    v = np.cross(np.array(normal, np.float64), u)
    pts = [np.asarray(c) + R * (math.cos(TAU * k / n) * u + math.sin(TAU * k / n) * v) for k in range(n + 1)]
    return [prim(T_CAPSULE, pts[k], pts[k + 1], r, col if (k * seg // n) % 2 == 0 else col2, anim=anim)
            for k in range(n)]


class Build:
    """Scratch pad for one room, in the canonical frame (x = column, y = row, interior 1..12)."""

    def __init__(self, rng, trim):
        self.rng = rng
        self.F = np.zeros((P, P), np.float32)
        self.C = np.ones((P, P), np.float32)
        self.MF = np.full((P, P), F_TILE, np.uint8)
        self.MW = np.full((P, P), trim, np.uint8)
        self.MC = np.full((P, P), C_PANEL, np.uint8)
        self.DEC = np.zeros((P, P), np.uint8)
        self.PROF = np.zeros((P, P), np.uint8)
        self.trim = trim
        self.prims = []
        self.pois = []          # x, y, z, weight
        self.shafts = []        # x, y, sigma, z top, strength
        self.splash = []        # x, y, radius, strength
        self.lamps = []         # wall lamps: cell x, y (decals), for the glow map
        self.tours = []         # for the camera: a slide's course from its top to its splash, as (x, y, z) points
        self.height = 1.0

    # ---- cells
    def ceil(self, c, mc=None, x0=1, y0=1, x1=P, y1=P):
        self.C[y0:y1, x0:x1] = c
        if mc is not None:
            self.MC[y0:y1, x0:x1] = mc

    def pool(self, x0, y0, x1, y1, depth=0.5, mat=F_BASIN):
        self.F[y0:y1, x0:x1] = -depth
        self.MF[y0:y1, x0:x1] = mat

    def block(self, x0, y0, x1, y1, h, mw=None, mf=F_TILE):
        self.F[y0:y1, x0:x1] = h
        self.MF[y0:y1, x0:x1] = mf
        if mw is not None:
            self.MW[y0:y1, x0:x1] = mw

    def solid(self, x0, y0, x1, y1, mw=None):
        self.F[y0:y1, x0:x1] = BIG
        self.C[y0:y1, x0:x1] = -BIG
        if mw is not None:
            self.MW[y0:y1, x0:x1] = mw

    def floor_at(self, x, y):
        f = float(self.F[int(min(max(y, 0), P - 1)), int(min(max(x, 0), P - 1))])
        return 0.0 if f > 100 else f

    # ---- primitives
    def cap(self, a, b, r, col, **kw):
        self.prims.append(prim(T_CAPSULE, a, b, r, col, **kw))

    def box(self, c, half, col, yaw=0.0, **kw):
        self.prims.append(prim(T_BOX, c, half, yaw, col, **kw))

    def chain(self, pts, r, col, **kw):
        s = kw.pop("s0", 0.0)
        for a, b in zip(pts[:-1], pts[1:]):
            self.cap(a, b, r, col, s0=s, **kw)
            s += math.dist(a, b)
        return s

    def tube(self, ctrl, r, col, col2=O_WHITE, open_from=None, bank=0.0, step=0.42, cut=0.34):
        """A slide along a smoothed control polyline: a closed tube, or from path index
        `open_from` on an open flume carrying a sheet of water (`cut` says how much of the shell
        is left: 0.34 a deep channel, below zero a shallow dish).  Returns the sampled path."""
        path = _smooth(ctrl, step)
        n = len(path) - 1
        seg = path[1:] - path[:-1]
        ln = np.sqrt((seg * seg).sum(1))
        s = np.concatenate([[0.0], np.cumsum(ln)]).tolist()
        k_open = n if open_from is None else min(n, int(open_from * n))
        for i in range(k_open):
            self.cap(path[i], path[i + 1], r, col, col2=col2, freq=1.25, duty=0.12, s0=s[i])
        if k_open < n:
            # the open part: bank the open side toward the inside of the bend (all segments at once)
            i = np.arange(k_open, n)
            t0 = path[np.minimum(i + 2, n)] - path[np.maximum(i - 1, 0)]
            t1 = path[np.minimum(i + 3, n)] - path[i]
            turn = t0[:, 0] * t1[:, 1] - t0[:, 1] * t1[:, 0]
            d = seg[i] / np.maximum(ln[i], 1e-6)[:, None]
            up = np.zeros((len(i), 3))
            up[:, 2] = 1.0
            tilt = np.clip(turn * bank, -0.6, 0.6)
            up[:, 0] -= d[:, 1] * tilt
            up[:, 1] += d[:, 0] * tilt
            up -= d * (up * d).sum(1)[:, None]
            up /= np.sqrt((up * up).sum(1))[:, None]
            ext = d * 0.04                          # overlap, so bends leave no cracks
            a, b = path[i] - ext, path[i + 1] + ext
            for j, k in enumerate(i.tolist()):
                self.prims.append(prim(T_TROUGH, a[j], b[j], r, col, col2=col2, freq=1.25, duty=0.12, s0=s[k],
                                       up=up[j], cut=cut, sign=1.0, shade=S_FLUME))
        return path

    def supports(self, path, every=5, r=0.035, rtube=0.3, skip=()):
        for i in range(2, len(path) - 1, every):
            x, y, z = path[i]
            if any(lo <= i / len(path) <= hi for lo, hi in skip) or z - rtube < 0.25 \
                    or abs(x - 6.5) < 0.95 or abs(y - 6.5) < 0.95:
                continue
            f = self.floor_at(x, y)
            self.cap((x, y, f), (x, y, z - rtube * 0.8), r, O_WHITE, thin=1)
            self.cap((x - 0.1, y, z - rtube * 1.04), (x + 0.1, y, z - rtube * 1.04), r * 1.1, O_WHITE, thin=1)

    def ring(self, c, R, r, col, col2=O_WHITE, **kw):
        self.prims += ring_prims(c, R, r, col, col2, **kw)

    def ladder(self, x, y, dx, dy, depth=0.4):
        """Chrome pool ladder at the deck edge (x, y), (dx, dy) pointing into the pool."""
        px, py = -dy, dx
        for s in (-0.12, 0.12):
            ox, oy = x + px * s, y + py * s
            prof = [(-0.22, 0.0), (-0.21, 0.2), (-0.14, 0.31), (-0.03, 0.33), (0.06, 0.24), (0.08, 0.0),
                    (0.08, -depth)]
            self.chain([(ox + dx * u, oy + dy * u, z) for u, z in prof], 0.02, O_STEEL, shade=S_CHROME, thin=1)
        for z in (-0.1, -0.24, -0.38):
            if z > -depth:
                self.cap((x + px * -0.12 + dx * 0.08, y + py * -0.12 + dy * 0.08, z),
                         (x + px * 0.12 + dx * 0.08, y + py * 0.12 + dy * 0.08, z), 0.018, O_STEEL,
                         shade=S_CHROME, thin=1)

    def handrail(self, x, y, dx, dy, length=1.4):
        prof = [(-0.2, 0.0), (-0.18, 0.26), (-0.05, 0.3), (length * 0.5, 0.12), (length, -0.1), (length + 0.05, -0.36)]
        self.chain([(x + dx * u, y + dy * u, z) for u, z in prof], 0.02, O_STEEL, shade=S_CHROME, thin=1)

    def float_ring(self, x, y, col, anim):
        self.ring((x, y, WL + 0.035), 0.19, 0.065, col, O_WHITE, n=10, anim=anim, seg=6)

    def ball(self, x, y, anim):
        self.cap((x, y, WL + 0.09), (x, y, WL + 0.11), 0.14, O_WHITE, shade=S_BALL, anim=anim)

    def rope(self, x0, y0, x1, y1, n=None):
        n = n or max(1, int(round(math.hypot(x1 - x0, y1 - y0))))
        pts = [(x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n, WL + 0.012) for k in range(n + 1)]
        self.chain(pts, 0.045, O_RED, col2=O_WHITE, freq=2.0, duty=0.5)

    def board(self, x, y, dx, dy):
        yaw = math.atan2(dy, dx)
        self.box((x - dx * 0.1, y - dy * 0.1, 0.13), (0.22, 0.17, 0.13), O_WHITE, yaw)
        self.box((x + dx * 0.75, y + dy * 0.75, 0.285), (0.95, 0.13, 0.022), O_SKY, yaw)
        for s in (-0.15, 0.15):
            px, py = -dy * s, dx * s
            self.chain([(x - dx * 0.3 + px, y - dy * 0.3 + py, 0.0), (x - dx * 0.3 + px, y - dy * 0.3 + py, 0.5),
                        (x - dx * 0.1 + px, y - dy * 0.1 + py, 0.56), (x + dx * 0.25 + px, y + dy * 0.25 + py, 0.5),
                        (x + dx * 0.25 + px, y + dy * 0.25 + py, 0.3)], 0.018, O_STEEL, shade=S_CHROME, thin=1)

    def start_block(self, x, y, dx, dy):
        yaw = math.atan2(dy, dx)
        self.box((x, y, 0.09), (0.17, 0.15, 0.09), O_WHITE, yaw)
        self.box((x + dx * 0.02, y + dy * 0.02, 0.195), (0.2, 0.17, 0.016), O_AQUA, yaw)

    def bench(self, x, y, yaw=0.0, col=O_WOOD):
        c, s = math.cos(yaw), math.sin(yaw)
        self.box((x, y, 0.165), (0.62, 0.15, 0.022), col, yaw)
        for u in (-0.45, 0.45):
            self.box((x + c * u, y + s * u, 0.07), (0.03, 0.13, 0.07), O_STEEL, yaw)

    def palm(self, x, y, h=0.5, pot=True, big=1.0):
        rng = self.rng
        z0 = self.floor_at(x, y)
        if pot:
            self.box((x, y, z0 + 0.1), (0.15, 0.15, 0.1), O_TERRA)
            self.box((x, y, z0 + 0.2), (0.17, 0.17, 0.02), O_TERRA)
            z0 += 0.2
        lean = rng.uniform(-0.12, 0.12, 2) * h
        trunk = [(x + lean[0] * (k / 3) ** 2, y + lean[1] * (k / 3) ** 2, z0 + h * k / 3) for k in range(4)]
        self.chain(trunk, 0.04 * big, O_TRUNK, col2=O_DARK, freq=9.0, duty=0.3)
        cx, cy, cz = (float(v) for v in trunk[-1])
        nf = int(rng.integers(8, 12))
        a0 = float(rng.uniform(0, TAU))
        for k in range(nf):
            az = a0 + TAU * k / nf + float(rng.uniform(-0.25, 0.25))
            L = (0.5 + 0.2 * float(rng.random())) * big
            rise = float(rng.uniform(0.25, 0.6))
            hx, hy = math.cos(az), math.sin(az)
            pts = [(cx + hx * L * u, cy + hy * L * u, cz + L * (rise * u - 0.95 * u * u))
                   for u in (j / 5 for j in range(6))]
            for j in range(5):
                (ax, ay, az_), (bx, by, bz) = pts[j], pts[j + 1]
                n = math.dist(pts[j], pts[j + 1])
                dx, dy, dz = (bx - ax) / n, (by - ay) / n, (bz - az_) / n
                ux, uy, uz = -dx * dz, -dy * dz, 1.0 - dz * dz           # up, square to the spine
                m = math.sqrt(ux * ux + uy * uy + uz * uz)
                ux, uy, uz = ux / m, uy / m, uz / m
                rr = 0.14 * big * (1.0 - 0.14 * j)
                o = rr * 0.78
                # the blade is the top strip of a cylinder lying under the frond's spine
                self.prims.append(prim(T_TROUGH, (ax - ux * o, ay - uy * o, az_ - uz * o),
                                       (bx - ux * o, by - uy * o, bz - uz * o), rr,
                                       O_LEAF if (k + j) % 3 else O_LEAF2, up=(ux, uy, uz), cut=-0.74, sign=-1.0,
                                       shade=S_LEAF))

    def column(self, x, y, top, r=0.19, col=O_WHITE):
        z0 = self.floor_at(x, y)
        self.cap((x, y, z0 - 0.02), (x, y, top + 0.05), r, col, col2=O_CREAM, freq=3.0, duty=0.08)
        self.box((x, y, top - 0.045), (r * 1.35, r * 1.35, 0.045), col)
        self.box((x, y, max(z0, WL) + 0.03), (r * 1.3, r * 1.3, 0.035), col)

    def chair(self, x, y, yaw=0.0):
        c, s = math.cos(yaw), math.sin(yaw)

        def w(u, v, z):
            return (x + c * u - s * v, y + s * u + c * v, z)
        for u in (-0.15, 0.15):
            for v in (-0.15, 0.15):
                self.cap(w(u * 1.25, v * 1.25, 0.0), w(u * 0.8, v * 0.8, 0.6), 0.02, O_WHITE, thin=1)
        for z in (0.16, 0.32, 0.46):
            self.cap(w(0.17, -0.14, z), w(0.17, 0.14, z), 0.016, O_WHITE, thin=1)
        self.box(w(0, 0, 0.61), (0.15, 0.15, 0.02), O_CORAL, yaw)
        self.box(w(-0.14, 0, 0.76), (0.02, 0.15, 0.13), O_CORAL, yaw)

    def jet(self, x, y, dx, dy, reach=1.3, height=0.55):
        """A fountain jet: a thin arc of water from a deck nozzle at (x, y) into the pool."""
        z0 = self.floor_at(x, y) + 0.05
        pts = [(x + dx * reach * u, y + dy * reach * u, z0 + (WL - z0) * u + 4.0 * height * u * (1.0 - u))
               for u in (k / 8 for k in range(9))]
        self.chain(pts, 0.022, O_WHITE, shade=S_JET, thin=1)
        self.cap((x, y, z0 - 0.05), (x, y, z0), 0.03, O_STEEL, shade=S_CHROME, thin=1)
        self.splash.append((pts[-1][0], pts[-1][1], 0.3, 0.3))

    def lamp(self, cx, cy):
        self.DEC[cy, cx] = (self.DEC[cy, cx] & D_UW) | D_LAMP
        self.lamps.append((cx, cy))

    def sign(self, cx, cy, text):
        """Mosaic lettering across the wall cells (cx, cy) and (cx + 1, cy)."""
        self.DEC[cy, cx:cx + 2] = (self.DEC[cy, cx:cx + 2] & D_UW) | (2 + SIGNS.index(text))


# ----------------------------------------------------------------------------- quadrant features
def _quadrant(b, qx, qy, kind, anim, moat=False):
    """Fill one 4x4 quadrant (origin qx, qy).  `anim` hands out float animation ids; with a moat
    the E-W walkway has no deck on this side, so fittings go to the N-S walkway instead."""
    rng = b.rng
    # unit vectors from the quadrant toward the room centre (the walkways are on that side)
    ix = 1 if qx == 1 else -1
    iy = 1 if qy == 1 else -1
    wx = qx + 3 if ix > 0 else qx          # column next to the N-S walkway
    wy = qy + 3 if iy > 0 else qy          # row next to the E-W walkway
    cx, cy = qx + 2.0, qy + 2.0
    ex = wx + (1 if ix > 0 else 0)         # pool edges along the two walkways
    ey = wy + (1 if iy > 0 else 0)
    if kind in ("pool", "deep", "steps", "island", "jets"):
        depth = {"pool": float(rng.choice([0.4, 0.5, 0.6])), "deep": 1.1, "steps": 0.52, "island": 0.45,
                 "jets": 0.35}[kind]
        b.pool(qx, qy, qx + 4, qy + 4, depth, F_DEEP if kind == "deep" else F_BASIN)
        for k in range(4):                  # underwater lights on the deck-side faces
            if rng.random() < 0.7:
                b.DEC[wy + iy, qx + k] |= D_UW
            if rng.random() < 0.7:
                b.DEC[qy + k, wx + ix] |= D_UW
        if kind == "steps":
            for k in range(3):              # a flight of wide steps down from the E-W walkway
                b.F[wy - iy * k, qx:qx + 4] = -0.13 * (k + 1)
            if not moat:
                b.handrail(cx, ey, 0, -iy, 1.5)
        elif kind == "island":
            b.block(qx + 1, qy + 1, qx + 3, qy + 3, 0.0)
            r = rng.random()
            if r < 0.45:
                b.palm(cx, cy, h=0.42)
            elif r < 0.75:
                b.chair(cx, cy, rng.choice([0, 1, 2, 3]) * math.pi / 2)
            else:
                b.column(cx, cy, 1.0, r=0.24)
        elif kind == "deep":
            if rng.random() < 0.8:
                b.board(ex + ix * 0.3, cy + float(rng.choice([-1.0, 0.0, 1.0])), -ix, 0)
        elif kind == "jets":
            # a row of fountain jets arcing in from the far side, where the deck is the room's wall bench
            for k in range(4):
                b.jet(qx + 0.5 + k, (qy - 0.12 if iy > 0 else qy + 4.12), 0, iy, reach=1.5 + 0.25 * (k % 2),
                      height=0.5 + 0.12 * (k % 2))
            b.pois.append((cx, cy - iy * 1.0, 0.4, 1.1))
        if kind not in ("steps", "jets") and rng.random() < 0.7:
            if moat:
                b.ladder(ex, cy - iy * 1.0, -ix, 0, depth)
            else:
                b.ladder(cx + float(rng.choice([-1.0, 1.0])), ey, 0, -iy, depth)
        if kind == "pool" and rng.random() < 0.55:        # (floats drift about 0.6 around their place)
            a = anim()
            fx, fy = cx + rng.uniform(-1, 1), cy + rng.uniform(-1, 1)
            if rng.random() < 0.6:
                b.float_ring(fx, fy, int(rng.choice(PASTELS)), a)
            else:
                b.ball(fx, fy, a)
    elif kind == "piers":
        for dx in (0, 3):
            for dy in (0, 3):
                b.solid(qx + dx, qy + dy, qx + dx + 1, qy + dy + 1)
    elif kind == "columns":
        for dx in (0.5, 3.5):
            for dy in (0.5, 3.5):
                b.column(qx + dx, qy + dy, b.height)
    elif kind == "planter":
        b.block(qx + 1, qy + 1, qx + 3, qy + 3, 0.2, W_PLANTER, F_SOIL)
        for _ in range(int(rng.integers(1, 4))):
            b.palm(cx + rng.uniform(-0.6, 0.6), cy + rng.uniform(-0.6, 0.6), h=rng.uniform(0.25, 0.42), pot=False)
    elif kind == "kiddie":
        _kiddie(b, qx, qy, ix, iy, anim)
    elif kind == "bench":
        ox = qx + (0.6 if ix > 0 else 3.4)
        b.bench(ox, cy, math.pi / 2)
        if rng.random() < 0.6:
            b.palm(ox, qy + (0.6 if iy > 0 else 3.4), h=0.4)
        if rng.random() < 0.5:
            b.bench(cx, qy + (0.6 if iy > 0 else 3.4), 0.0, O_WHITE)
    elif kind == "palms":
        for _ in range(int(rng.integers(1, 3))):
            b.palm(qx + rng.uniform(0.6, 3.4), qy + rng.uniform(0.6, 3.4), h=rng.uniform(0.3, 0.46))


def _kiddie(b, qx, qy, ix, iy, anim):
    """A paddling pool with a short straight children's slide, a ball and a ring."""
    rng = b.rng
    col = int(rng.choice(PASTELS))
    b.pool(qx, qy, qx + 4, qy + 4, 0.16, F_KIDS)
    px = qx if ix > 0 else qx + 3            # platform in the outer corner
    py = qy if iy > 0 else qy + 3
    b.block(px, py, px + 1, py + 1, 0.46, W_ACCENT, F_ACCENT)
    x0, y0 = px + 0.5 + ix * 0.4, py + 0.5 + iy * 0.25
    path = b.tube([(x0, y0, 0.62), (x0 + ix * 0.6, y0 + iy * 0.1, 0.5), (x0 + ix * 1.5, y0 + iy * 0.25, 0.22),
                   (x0 + ix * 2.0, y0 + iy * 0.3, 0.17)], 0.2, col, open_from=0.0, step=0.3)
    b.splash.append((path[-1][0] + ix * 0.25, path[-1][1], 0.7, 0.5))
    for s in (-0.16, 0.16):                  # hand rails up the back of the platform
        b.chain([(px + 0.5 - ix * 0.55, py + 0.5 + s, 0.0), (px + 0.5 - ix * 0.5, py + 0.5 + s, 0.8),
                 (px + 0.5 - ix * 0.2, py + 0.5 + s, 0.86)], 0.018, O_STEEL, shade=S_CHROME, thin=1)
    b.ball(qx + 2 + ix * 0.9, qy + 2 + iy * 1.0, anim())
    if rng.random() < 0.7:
        b.float_ring(qx + 2 - ix * 0.2, qy + 2 + iy * 0.2, int(rng.choice(PASTELS)), anim())
    b.pois.append((px + 0.5 + ix, py + 0.5 + iy * 0.3, 0.35, 1.2))
    b.tours.append([(px + 0.5, py + 0.5, 0.7)] + [tuple(q) for q in path[::2]]
                   + [(path[-1][0] + ix * 0.25, path[-1][1], 0.0)])


QUADS = ("pool", "pool", "pool", "deep", "steps", "island", "jets", "piers", "columns", "planter", "bench", "palms",
         "empty")


# ----------------------------------------------------------------------------- room archetypes
def _moat(b):
    """Narrow the E-W walkway to a causeway with water on both sides (where there is a pool)."""
    for r in (5, 7):
        for x0, x1 in ((1, 5), (8, 12)):
            rn = r - 1 if r == 5 else r + 1
            near = b.F[rn, x0:x1]
            wet = near < 0
            b.F[r, x0:x1] = np.where(wet, np.maximum(near, -0.5), b.F[r, x0:x1])
            b.MF[r, x0:x1] = np.where(wet, np.where(b.MF[rn, x0:x1] == F_DEEP, F_BASIN, b.MF[rn, x0:x1]),
                                      b.MF[r, x0:x1])


def a_quad(b, anim):
    rng = b.rng
    kinds = [str(rng.choice(QUADS)) for _ in range(4)]
    moat = rng.random() < 0.35
    if b.quads:                             # debug: World.quads forces the four corners (NW, NE, SW, SE)
        kinds, moat = list(b.quads), False
    for (qx, qy), k in zip(((1, 1), (8, 1), (1, 8), (8, 8)), kinds):
        _quadrant(b, qx, qy, k, anim, moat)
    if moat:
        _moat(b)
    if rng.random() < 0.3:
        b.ceil(1.0, int(rng.choice([C_STRIPX, C_STRIPY, C_DOWN])))


def a_lap(b, anim):
    """A lane pool across the whole north half, with ropes, starting blocks and a board."""
    rng = b.rng
    b.pool(2, 1, 11, 5, 0.62, F_LANEX)
    for y in (2.0, 3.0, 4.0):
        b.rope(2.0, y, 11.0, y)
    for k in range(4):
        b.start_block(1.6, 1.5 + k, 1, 0)
    for x in range(2, 11, 2):
        b.DEC[5, x] |= D_UW
    if rng.random() < 0.6:
        b.board(11.4, 2.5 + float(rng.integers(0, 2)), -1, 0)
    b.ladder(4.0 + 3 * float(rng.integers(0, 2)), 5.0, 0, -1, 0.5)
    b.sign(3, 0, "LANES 1-4")
    b.sign(9, 0, str(rng.choice(["1.8 m", "DEEP END", "NO DIVING"])))
    b.chair(8.6 + float(rng.uniform(0, 1.5)), 5.55, -math.pi / 2)
    b.ceil(1.25, C_STRIPX)
    b.height = 1.25
    for q in ((1, 8), (8, 8)):
        _quadrant(b, q[0], q[1], str(rng.choice(("bench", "palms", "pool", "planter", "empty"))), anim)
    b.pois.append((6.5, 2.5, 0.2, 0.5))


def a_wading(b, anim):
    """Ankle-deep still water mirroring the ceiling lights, with a few columns standing in it."""
    rng = b.rng
    for qx, qy in ((1, 1), (8, 1), (1, 8), (8, 8)):
        b.pool(qx, qy, qx + 4, qy + 4, 0.11, F_STILL)
        if rng.random() < 0.6:
            for dx, dy in ((1.0, 1.0), (3.0, 3.0)) if rng.random() < 0.5 else ((2.0, 2.0),):
                b.column(qx + dx, qy + dy, 1.3)
    _moat(b)
    b.ceil(1.3, C_DOWN)
    b.height = 1.3


def a_corridor(b, anim):
    """A low cross of corridors between solid masses, with lamps, alcoves and benches."""
    rng = b.rng
    for qx, qy in ((1, 1), (8, 1), (1, 8), (8, 8)):
        b.solid(qx, qy, qx + 4, qy + 4)
        ix = 1 if qx == 1 else -1
        iy = 1 if qy == 1 else -1
        wx = qx + 3 if ix > 0 else qx
        wy = qy + 3 if iy > 0 else qy
        if rng.random() < 0.7:                  # an alcove off the E-W corridor
            ax = qx + int(rng.integers(0, 2)) + (1 if ix < 0 else 0)
            b.F[wy, ax:ax + 2] = 0
            b.C[wy, ax:ax + 2] = 0.72
            b.MC[wy, ax:ax + 2] = C_PLAIN
            if rng.random() < 0.7:
                b.bench(ax + 1.0, wy + 0.5 - iy * 0.1, 0.0)
            else:
                b.palm(ax + 1.0, wy + 0.5, h=0.22)
        for k in (0, 2) if rng.random() < 0.8 else ():
            b.lamp(wx, qy + k + (1 if iy < 0 else 0))
        if rng.random() < 0.5:
            b.MW[qy:qy + 4, wx] = W_GLASS
    b.ceil(0.84, C_STRIPX)
    b.MC[1:, 5:8] = C_STRIPY
    b.MC[5:8, 5:8] = C_DOWN
    b.height = 0.84


def a_piers(b, anim):
    """A hypostyle of square piers under a taller ceiling."""
    rng = b.rng
    for x in (2, 4, 8, 10):
        for y in (2, 4, 8, 10):
            b.solid(x, y, x + 1, y + 1)
    if rng.random() < 0.5:
        for qx, qy in ((1, 1), (8, 1), (1, 8), (8, 8)):
            b.F[qy:qy + 4, qx:qx + 4] = np.where(b.F[qy:qy + 4, qx:qx + 4] > 1, BIG, -0.1)
            b.MF[qy:qy + 4, qx:qx + 4] = F_STILL
    b.ceil(1.45, C_DOWN)
    b.C[b.F > 100] = -BIG
    b.height = 1.45


def a_glass(b, anim):
    """Screens of glowing glass block around the pools."""
    rng = b.rng
    for qx, qy in ((1, 1), (8, 1), (1, 8), (8, 8)):
        ix = 1 if qx == 1 else -1
        iy = 1 if qy == 1 else -1
        _quadrant(b, qx, qy, str(rng.choice(("pool", "pool", "bench", "palms", "island"))), anim)
        ox = qx if ix > 0 else qx + 3
        oy = qy if iy > 0 else qy + 3
        if rng.random() < 0.8:
            b.solid(ox, qy, ox + 1, qy + 4, W_GLASS)
        if rng.random() < 0.5:
            b.solid(qx, oy, qx + 4, oy + 1, W_GLASS)
    b.ceil(1.0, C_PLAIN if rng.random() < 0.5 else C_DOWN)


def a_kiddie(b, anim):
    rng = b.rng
    quads = [(1, 1), (8, 1), (1, 8), (8, 8)]
    k = int(rng.integers(4))
    for i, (qx, qy) in enumerate(quads):
        _quadrant(b, qx, qy, "kiddie" if i == k else str(rng.choice(("pool", "bench", "palms", "planter", "empty"))),
                  anim)
    b.sign(3, 0, "KIDS")


def a_columns(b, anim):
    """A hall of round columns standing in a sheet of still water."""
    rng = b.rng
    tall = float(rng.choice([1.5, 1.8]))
    b.height = tall
    wet = rng.random() < 0.7
    for qx, qy in ((1, 1), (8, 1), (1, 8), (8, 8)):
        if wet:
            b.pool(qx, qy, qx + 4, qy + 4, 0.1, F_STILL)
        for dx in (1.0, 3.0):
            for dy in (1.0, 3.0):
                b.column(qx + dx, qy + dy, tall, r=0.21)
    b.ceil(tall, C_DOWN)
    b.pois.append((3.0, 3.0, 0.9, 0.6))


def a_atrium(b, anim):
    """A double-height court under a skylight, with palms and corner pools."""
    rng = b.rng
    tall = float(rng.choice([2.3, 2.7]))
    b.height = tall
    b.ceil(tall, C_PLAIN)
    b.C[4:9, 4:9] = tall
    b.MC[5:8, 5:8] = C_SKY
    b.shafts.append((6.5, 6.5, 1.25, tall, 1.0))
    for qx, qy in ((1, 1), (8, 1), (1, 8), (8, 8)):
        if rng.random() < 0.55:
            b.MC[qy + 1:qy + 3, qx + 1:qx + 3] = C_SKY
            b.shafts.append((qx + 2.0, qy + 2.0, 0.8, tall, 0.8))
        k = str(rng.choice(("pool", "island", "planter", "palms", "steps")))
        _quadrant(b, qx, qy, k, anim)
        if k in ("palms", "planter") or rng.random() < 0.4:
            ix = 1 if qx == 1 else -1
            iy = 1 if qy == 1 else -1
            b.palm(qx + 2 - ix * 1.4, qy + 2 - iy * 1.4, h=float(rng.uniform(0.9, 1.5)), big=1.6)
    b.pois.append((6.5, 6.5, tall * 0.8, 1.0))


def a_fall(b, anim):
    """A water curtain down the north wall into a long pool."""
    rng = b.rng
    tall = 1.5
    b.height = tall
    b.ceil(tall, C_DOWN)
    b.pool(2, 1, 11, 4, 0.5, F_BASIN)
    b.MW[0, 3:10] = W_FALL
    b.fall = (3.0, 10.0)
    b.splash.append((6.5, 1.25, 3.8, 1.0))
    b.ladder(3.0, 4.0, 0, -1, 0.4)
    for x in (2.6, 10.4):
        b.palm(x, 4.55, h=0.5)
    for q in ((1, 8), (8, 8)):
        _quadrant(b, q[0], q[1], str(rng.choice(("bench", "palms", "pool", "planter"))), anim)
    b.pois.append((6.5, 0.9, 0.7, 1.6))


def a_deep(b, anim):
    """A diving well: a deep blue basin under a two-level platform."""
    rng = b.rng
    tall = 2.2
    b.height = tall
    b.ceil(tall, C_DOWN)
    b.pool(3, 1, 11, 5, 2.6, F_DEEP)
    b.block(1, 1, 3, 3, 1.0, W_ACCENT, F_ACCENT)
    b.block(1, 3, 3, 5, 0.5, W_ACCENT, F_ACCENT)
    col = O_SKY
    b.box((3.5, 2.0, 1.03), (0.9, 0.3, 0.03), col)
    b.box((3.4, 4.0, 0.53), (0.8, 0.3, 0.03), col)
    for y in (1.2, 2.8):
        b.chain([(1.3, y, 1.0), (1.3, y, 1.32), (2.9, y, 1.32), (2.9, y, 1.0)], 0.02, O_STEEL, shade=S_CHROME,
                thin=1)
    b.ladder(7.0, 5.0, 0, -1, 0.5)
    b.sign(6, 0, "3.5 m")
    b.sign(9, 0, "DEEP END")
    for x in range(3, 11, 2):
        b.DEC[5, x] |= D_UW
    for q in ((1, 8), (8, 8)):
        _quadrant(b, q[0], q[1], str(rng.choice(("bench", "palms", "planter", "empty"))), anim)
    b.pois.append((3.2, 2.5, 0.9, 1.0))


def a_helix(b, anim):
    """The slide hall: a tower with two slides - a helix winding down around it into a ring pool,
    and a long tube that crosses over the walkway and bends down into a second pool."""
    rng = b.rng
    tall = 3.0
    b.height = tall
    b.ceil(tall, C_PLAIN)
    b.MC[2:5, 8:11] = C_SKY
    b.shafts.append((9.5, 3.5, 1.0, tall, 0.9))
    cols = list(PASTELS)
    rng.shuffle(cols)
    r = 0.28
    # the tower stands in a ring pool in the NW quadrant
    b.pool(1, 1, 5, 5, 0.3, F_BASIN)
    b.F[2:4, 2:4] = 2.05
    b.MF[2:4, 2:4] = F_ACCENT
    b.MW[2:4, 2:4] = W_ACCENT
    b.box((3.0, 3.0, 2.02), (1.12, 1.12, 0.035), O_WHITE)
    for (x0, y0), (x1, y1) in (((1.95, 1.95), (4.05, 1.95)), ((4.05, 1.95), (4.05, 4.05)), ((4.05, 4.05), (1.95, 4.05)),
                               ((1.95, 4.05), (1.95, 1.95))):
        b.cap((x0, y0, 2.38), (x1, y1, 2.38), 0.022, O_STEEL, shade=S_CHROME, thin=1)
        b.cap((x0, y0, 2.05), (x0, y0, 2.38), 0.02, O_STEEL, shade=S_CHROME, thin=1)
    for s_ in (-0.13, 0.13):                 # a ladder up the tower's west face
        b.cap((1.93, 3.0 + s_, -0.3), (1.93, 3.0 + s_, 2.4), 0.02, O_STEEL, shade=S_CHROME, thin=1)
    for k in range(11):
        b.cap((1.93, 2.87, 0.12 + 0.2 * k), (1.93, 3.13, 0.12 + 0.2 * k), 0.016, O_STEEL, shade=S_CHROME, thin=1)
    # slide 1: off the platform's south side, two turns around the tower and out along its south
    # face, so that the open last stretch and the splash lie toward the crossing, in full view
    cx, cy, R, n = 3.0, 3.0, 1.6, 28
    ctrl = []
    for k in range(n + 1):
        a = math.pi / 2 - TAU * 2.0 * k / n
        rr = R - (R - 0.8) * max(0.0, 1.0 - k / 4.0) ** 2
        z = 2.34 - 2.02 * (k / n) ** 0.92
        ctrl.append((cx + rr * math.cos(a), cy + rr * math.sin(a), z))
    ctrl += [(3.55, 4.62, 0.29), (4.05, 4.6, 0.27)]
    path = b.tube(ctrl, r, int(cols[0]), open_from=0.86, bank=1.2)
    b.splash.append((4.5, 4.55, 0.8, 0.9))
    b.supports(path, every=6, rtube=r, skip=((0.0, 0.1), (0.9, 1.0)))
    b.tours.append([(3.0, 3.0, 2.5), (3.0, 4.2, 1.7), (3.0, 4.6, 0.95), (3.5, 4.6, 0.4), (4.5, 4.55, 0.0)])
    # slide 2: straight off the east side, over the N-S walkway, then a long bend into the NE pool
    b.pool(8, 1, 12, 5, 0.42, F_BASIN)
    ctrl = [(3.9, 2.55, 2.34), (4.6, 2.5, 2.2), (5.6, 2.35, 1.72), (6.5, 2.25, 1.36), (7.6, 2.2, 1.08),
            (8.8, 2.15, 0.86), (10.0, 2.4, 0.66), (10.8, 3.2, 0.48), (10.5, 4.0, 0.36), (9.7, 4.3, 0.3),
            (9.0, 4.15, 0.27)]
    path = b.tube(ctrl, r, int(cols[1]), open_from=0.84, bank=1.5)
    b.splash.append((8.55, 4.0, 1.0, 1.0))
    b.supports(path, every=5, rtube=r, skip=((0.0, 0.08),))
    b.tours.append([(3.5, 2.6, 2.45)] + ctrl[2:] + [(8.55, 4.0, 0.0)])
    b.ladder(10.0, 5.0, 0, -1, 0.4)
    if rng.random() < 0.7:
        b.float_ring(10.4, 2.1, int(cols[2]), anim())
    for q in ((1, 8), (8, 8)):
        _quadrant(b, q[0], q[1], str(rng.choice(("bench", "palms", "pool", "planter", "steps"))), anim)
    b.sign(6, 0, "SLIDE >")
    b.pois.append((3.0, 3.0, 1.5, 3.0))
    b.pois.append((9.6, 3.2, 0.6, 2.0))


def a_flume(b, anim):
    """An open flume swings out of a hole high in the north wall and S-bends into a pool."""
    rng = b.rng
    tall = 1.7
    b.height = tall
    b.ceil(tall, C_STRIPY)
    col = int(rng.choice(PASTELS))
    b.pool(1, 2, 5, 5, 0.42, F_BASIN)
    ctrl = [(3.4, 0.2, 1.18), (3.4, 0.9, 1.16), (3.2, 1.5, 1.05), (2.2, 2.0, 0.86), (1.75, 2.8, 0.66),
            (2.3, 3.5, 0.5), (3.2, 3.7, 0.36), (3.7, 4.2, 0.27)]
    path = b.tube(ctrl, 0.27, col, open_from=0.0, bank=1.6, step=0.36)
    b.ring((3.4, 1.06, 1.17), 0.33, 0.05, O_WHITE, O_WHITE, normal=(0, 1, 0), n=12)
    b.supports(path, every=4, rtube=0.27, skip=((0.0, 0.2),))
    b.splash.append((3.9, 4.45, 0.9, 0.9))
    b.tours.append([(3.4, 0.8, 1.2)] + ctrl[2:] + [(3.9, 4.45, 0.0)])
    if rng.random() < 0.6:
        # a second, shorter flume from the same wall on the other side of the walkway
        col2 = int(rng.choice([c for c in PASTELS if c != col]))
        b.pool(8, 2, 12, 5, 0.42, F_BASIN)
        ctrl2 = [(10.2, 0.2, 0.98), (10.2, 0.9, 0.96), (10.3, 1.6, 0.8), (10.9, 2.4, 0.56), (10.6, 3.2, 0.36),
                 (9.9, 3.6, 0.25)]
        p2 = b.tube(ctrl2, 0.25, col2, open_from=0.0, bank=1.6, step=0.36)
        b.ring((10.2, 1.06, 0.97), 0.31, 0.05, O_WHITE, O_WHITE, normal=(0, 1, 0), n=12)
        b.supports(p2, every=4, rtube=0.25, skip=((0.0, 0.25),))
        b.splash.append((9.6, 3.75, 0.8, 0.8))
        b.pois.append((10.4, 2.4, 0.6, 1.6))
        b.tours.append([(10.2, 0.8, 1.0)] + ctrl2[2:] + [(9.6, 3.75, 0.0)])
    else:
        _quadrant(b, 8, 1, str(rng.choice(("pool", "palms", "bench"))), anim)
    b.ladder(2.0, 5.0, 0, -1, 0.4)
    for q in ((1, 8), (8, 8)):
        _quadrant(b, q[0], q[1], str(rng.choice(("bench", "palms", "pool", "planter", "island"))), anim)
    b.sign(6, 0, "< SLIDE")
    b.pois.append((2.5, 2.4, 0.75, 2.6))


def a_racer(b, anim):
    """Four pastel racing lanes side by side, from a platform down two humps into a long pool."""
    rng = b.rng
    tall = 2.0
    b.height = tall
    b.ceil(tall, C_STRIPX)
    b.block(1, 1, 3, 5, 1.25, W_ACCENT, F_ACCENT)
    b.pool(3, 1, 12, 5, 0.36, F_BASIN)
    cols = list(PASTELS)
    rng.shuffle(cols)
    rl = 0.56                                     # the lanes are shallow dishes, side by side like one wide sheet
    for k in range(4):
        y = 1.52 + k * 0.99
        d = 0.42 * k                              # each lane's hump a little further on
        ctrl = [(2.6, y, 1.44), (3.3, y, 1.38), (4.2 + d * 0.5, y, 1.04), (5.0 + d, y, 0.86), (5.9 + d, y, 0.86),
                (6.9 + d, y, 0.56), (8.0 + d * 0.5, y, 0.33), (9.2, y, 0.27), (9.9, y, 0.26)]
        path = b.tube([(x, y_, z + rl - 0.31) for x, y_, z in ctrl], rl, int(cols[k]), open_from=0.0, step=0.4,
                      cut=-0.62)
        if k in (0, 3):
            b.supports(path, every=4, rtube=rl)
        b.splash.append((10.3, y, 0.6, 0.55))
    b.cap((2.9, 1.1, 1.25), (2.9, 1.1, 1.58), 0.02, O_STEEL, shade=S_CHROME, thin=1)
    b.cap((2.9, 4.9, 1.25), (2.9, 4.9, 1.58), 0.02, O_STEEL, shade=S_CHROME, thin=1)
    b.cap((1.2, 1.1, 1.58), (2.9, 1.1, 1.58), 0.022, O_STEEL, shade=S_CHROME, thin=1)
    b.cap((1.2, 4.9, 1.58), (2.9, 4.9, 1.58), 0.022, O_STEEL, shade=S_CHROME, thin=1)
    b.ladder(11.0, 5.0, 0, -1, 0.34)
    b.sign(7, 0, "WAVES")
    b.tours.append([(2.0, 3.0, 1.6), (3.3, 3.0, 1.4), (5.2, 3.0, 0.9), (7.2, 3.0, 0.55), (9.2, 3.0, 0.27),
                    (10.3, 3.0, 0.0)])
    for q in ((1, 8), (8, 8)):
        _quadrant(b, q[0], q[1], str(rng.choice(("bench", "palms", "pool", "planter"))), anim)
    b.pois.append((5.5, 3.0, 0.8, 2.6))


def a_rotunda(b, anim):
    """A ring of tall columns around the crossing, under a round of skylights."""
    rng = b.rng
    tall = 2.4
    b.height = tall
    b.ceil(tall, C_PLAIN)
    b.MC[5:8, 5:8] = C_SKY
    b.shafts.append((6.5, 6.5, 1.3, tall, 1.1))
    for k in range(12):
        a = TAU * (k + 0.5) / 12
        x, y = 6.5 + 3.9 * math.cos(a), 6.5 + 3.9 * math.sin(a)
        if abs(x - 6.5) > 1.2 and abs(y - 6.5) > 1.2:
            b.column(x, y, tall, r=0.24)
    for qx, qy in ((1, 1), (8, 1), (1, 8), (8, 8)):
        b.pool(qx, qy, qx + 4, qy + 4, 0.3, F_STILL)
        ix = 1 if qx == 1 else -1
        iy = 1 if qy == 1 else -1
        b.block(qx if ix > 0 else qx + 2, qy if iy > 0 else qy + 2, (qx if ix > 0 else qx + 2) + 2,
                (qy if iy > 0 else qy + 2) + 2, 0.0)
        if rng.random() < 0.6:
            b.palm(qx + 2 - ix * 1.0, qy + 2 - iy * 1.0, h=float(rng.uniform(0.8, 1.3)), big=1.5)
    _moat(b)
    b.pois.append((6.5, 6.5, tall * 0.75, 1.0))


def a_river(b, anim):
    """A lazy river: the E-W walkway becomes a channel the camera drifts along."""
    rng = b.rng
    b.pool(0, 5, P, 8, 0.3, F_RIVER)
    tall = float(rng.choice([1.0, 1.0, 1.3]))
    b.height = tall
    b.ceil(tall, int(rng.choice([C_STRIPX, C_DOWN, C_PANEL])))
    for qx, qy in ((1, 1), (8, 1), (1, 8), (8, 8)):
        iy = 1 if qy == 1 else -1
        k = str(rng.choice(("palms", "planter", "bench", "pool", "columns", "empty", "palms")))
        _quadrant(b, qx, qy, k, anim)
        if rng.random() < 0.5:
            b.palm(qx + float(rng.uniform(0.6, 3.4)), qy + 2 + iy * 1.45, h=float(rng.uniform(0.3, 0.45)))
    b.pois.append((6.5, 6.5, 0.2, 0.2))


BUILDERS = {"quad": a_quad, "lap": a_lap, "wading": a_wading, "corridor": a_corridor, "piers": a_piers,
            "glass": a_glass, "kiddie": a_kiddie, "columns": a_columns, "atrium": a_atrium, "fall": a_fall,
            "deep": a_deep, "helix": a_helix, "flume": a_flume, "racer": a_racer, "rotunda": a_rotunda,
            "river": a_river}


class Room:
    __slots__ = ("F", "C", "MF", "MW", "MC", "DEC", "PROF", "prims", "pois", "shafts", "splash", "arche", "height",
                 "fall", "lamps", "tours")


# ----------------------------------------------------------------------------- the world
class World:
    def __init__(self, seed):
        self.seed = int(seed)
        self.cache = {}
        self.force = {}             # (rx, ry) -> archetype, set by debug hooks
        self.quads = None           # debug: the four corner features of every "quad" room built from now on
        self.origin = None          # window origin (room coordinates of its NW room)
        self.signs = _sign_atlas()
        pad = np.pad(self.signs, ((0, 0), (1, 1), (1, 1)))
        self.signs2 = sum(pad[:, 1 + j:1 + j + SIGN_H, 1 + i:1 + i + SIGN_W] * (2 - abs(i)) * (2 - abs(j))
                          for i in (-1, 0, 1) for j in (-1, 0, 1)) / 16.0

    # ---- hashed layout queries (cheap, no room is built)
    def arche(self, rx, ry):
        f = self.force.get((rx, ry))
        if f:
            return f
        if (rx, ry) == (0, 0):
            return "quad"
        if self.river(rx, ry):
            return "river"
        u = hash01(self.seed, rx, ry, 11) * _CUM[-1]
        return ARCHE_NAMES[int(np.searchsorted(_CUM, u, "right"))]

    def river(self, rx, ry):
        """Lazy rivers run east-west along some rows of rooms, in stretches of five rooms."""
        return hash01(self.seed, ry, 71) < 0.11 and hash01(self.seed, rx // 5, ry, 72) < 0.7

    def xform(self, rx, ry):
        """(flip x, flip y, transpose) applied to the room's interior."""
        a = self.arche(rx, ry)
        if a == "river":
            return (False, hash01(self.seed, rx, ry, 13) < 0.5, False)
        h = int(hash01(self.seed, rx, ry, 12) * 8)
        if ARCHE[a][2] == "wall":
            return (bool(h & 1), False, bool(h & 2))
        return (bool(h & 1), bool(h & 2), bool(h & 4))

    def blocked(self, rx, ry):
        """Sides of the room that have no way through."""
        a = self.arche(rx, ry)
        out = ""
        fx, fy, tr = self.xform(rx, ry)
        for s in ARCHE.get(a, (0, ""))[1] if a != "river" else "":
            if fx and s in "EW":
                s = "E" if s == "W" else "W"
            if fy and s in "NS":
                s = "N" if s == "S" else "S"
            if tr:
                s = {"N": "W", "W": "N", "S": "E", "E": "S"}[s]
            out += s
        return out

    def edge(self, rx, ry, side):
        """Kind of the room's north ('N') or west ('W') edge."""
        ox, oy = (rx, ry - 1) if side == "N" else (rx - 1, ry)
        a, o = self.arche(rx, ry), self.arche(ox, oy)
        if side in self.blocked(rx, ry) or ("S" if side == "N" else "E") in self.blocked(ox, oy):
            return K_SOLID
        if side == "W" and a == "river" and o == "river":
            return K_RIVER
        if "corridor" in (a, o):
            return K_LINTEL
        u = hash01(self.seed, rx, ry, 21 if side == "N" else 22)
        if a == "river" or o == "river":
            return K_ARCH if u < 0.5 else K_DOOR
        if {a, o} & {"helix", "racer", "atrium", "rotunda", "columns"} and u < 0.75:
            return K_WIDE if u < 0.45 else K_COLON
        for k, w in ((K_DOOR, 0.22), (K_LINTEL, 0.17), (K_ARCH, 0.19), (K_WIDE, 0.1), (K_COLON, 0.08), (K_OPEN, 0.06),
                     (K_GLASS, 0.04), (K_PORT, 0.07), (K_LOW, 0.07)):
            u -= w
            if u < 0:
                return k
        return K_DOOR

    def passable(self, rx, ry, side):
        if side == "N":
            return self.edge(rx, ry, "N") != K_SOLID
        if side == "W":
            return self.edge(rx, ry, "W") != K_SOLID
        if side == "S":
            return self.edge(rx, ry + 1, "N") != K_SOLID
        return self.edge(rx + 1, ry, "W") != K_SOLID

    def interest(self, rx, ry):
        a = self.arche(rx, ry)
        return 0.6 if a == "river" else ARCHE[a][3]

    def find(self, name, rx, ry, reach=40):
        """Nearest room (in rings around rx, ry) of the given archetype, or None."""
        for d in range(0, reach):
            for dx in range(-d, d + 1):
                for dy in (-(d - abs(dx)), d - abs(dx)) if abs(dx) != d else (0,):
                    if self.arche(rx + dx, ry + dy) == name:
                        return rx + dx, ry + dy
        return None

    # ---- rooms
    def room(self, rx, ry):
        key = (rx, ry)
        r = self.cache.get(key)
        if r is None:
            if len(self.cache) > 190 and self.origin is not None:
                # forget the rooms farthest from the window (they are rebuilt identically if needed)
                cx, cy = self.origin[0] + RAD, self.origin[1] + RAD
                for k in [k for k in self.cache if max(abs(k[0] - cx), abs(k[1] - cy)) > RAD + 2]:
                    del self.cache[k]
            if len(self.cache) > 400:
                self.cache.clear()
            r = self.cache[key] = self._build(rx, ry)
        return r

    def _build(self, rx, ry):
        a = self.arche(rx, ry)
        rng = np.random.default_rng((self.seed, rx & 0xFFFFFFFF, ry & 0xFFFFFFFF))
        trim = int(hash01(self.seed, rx // 2, ry // 2, 31) * 4) if hash01(self.seed, rx, ry, 32) < 0.8 else \
            int(rng.integers(4))
        b = Build(rng, trim)
        b.fall, b.quads = None, self.quads
        count = [0]

        def anim():
            count[0] += 1
            return count[0]
        BUILDERS[a](b, anim)
        fx, fy, tr = self.xform(rx, ry)
        room = Room()
        room.arche, room.height, room.fall = a, b.height, None
        cells = {}
        for name in ("F", "C", "MF", "MW", "MC", "DEC", "PROF"):
            arr = getattr(b, name)
            sub = arr[1:, 1:]
            if fx:
                sub = sub[:, ::-1]
            if fy:
                sub = sub[::-1, :]
            if tr:
                sub = sub.T
            out = arr.copy()
            out[1:, 1:] = sub
            if name in ("MW", "DEC"):
                # the canonical north wall row (stamped by a wall-bound archetype) goes with it
                line = arr[0, 1:][::-1] if fx else arr[0, 1:]
                if tr:
                    out[0, 1:] = arr[0, 0]
                    out[1:, 0] = line
                else:
                    out[0, 1:] = line
            cells[name] = out
        if tr:
            mf, mc = cells["MF"], cells["MC"]
            lx, ly = mf == F_LANEX, mf == F_LANEY
            mf[lx], mf[ly] = F_LANEY, F_LANEX
            sx, sy = mc == C_STRIPX, mc == C_STRIPY
            mc[sx], mc[sy] = C_STRIPY, C_STRIPX

        def pt(x, y):
            if fx:
                x = 13.0 - x
            if fy:
                y = 13.0 - y
            return (y, x) if tr else (x, y)

        def vec(x, y):
            if fx:
                x = -x
            if fy:
                y = -y
            return (y, x) if tr else (x, y)
        pr = np.array(b.prims, np.float32).reshape(-1, NPRIM)
        if len(pr):
            box = pr[:, 0] == T_BOX
            for c in (1, 4):
                x, y = pt(pr[:, c].copy(), pr[:, c + 1].copy())
                keep = box if c == 4 else np.zeros(len(pr), bool)
                pr[:, c] = np.where(keep, pr[:, c], x)
                pr[:, c + 1] = np.where(keep, pr[:, c + 1], y)
            ux, uy = vec(pr[:, 14].copy(), pr[:, 15].copy())
            pr[:, 14], pr[:, 15] = ux, uy
            yaw = pr[:, 7].copy()
            if fx:
                yaw = math.pi - yaw
            if fy:
                yaw = -yaw
            if tr:
                yaw = math.pi / 2 - yaw
            pr[:, 7] = np.where(box, yaw, pr[:, 7])
        room.prims = pr
        room.pois = [pt(x, y) + (z, w) for x, y, z, w in b.pois]
        room.shafts = [pt(x, y) + (s, z, k) for x, y, s, z, k in b.shafts]
        room.splash = [pt(x, y) + (r, k) for x, y, r, k in b.splash]
        room.tours = [[pt(x, y) + (z,) for x, y, z in tour] for tour in b.tours]
        room.lamps = []
        if b.fall:
            x0, x1 = (13.0 - b.fall[1], 13.0 - b.fall[0]) if fx else b.fall
            room.fall = ("W" if tr else "N", x0, x1)
        for name in cells:
            setattr(room, name, cells[name])
        room.C[room.F > 100] = -BIG
        self._edges(room, rx, ry)
        self._clear_paths(room, rx, ry)
        return room

    def _edges(self, room, rx, ry):
        """Stamp the north and west edge of a room (row 0 and column 0)."""
        seed = self.seed
        for side in "NW":
            ox, oy = (rx, ry - 1) if side == "N" else (rx - 1, ry)
            k = self.edge(rx, ry, side)
            hgt = {n: float(np.max(self._height(n))) for n in ((rx, ry), (ox, oy))}
            cmin = min(hgt.values())
            F = np.full(P, BIG, np.float32)
            C = np.full(P, -BIG, np.float32)
            prof = np.zeros(P, np.uint8)
            mf = np.full(P, F_TILE, np.uint8)
            trim = int(room.MW[0, 0]) if int(room.MW[0, 0]) < 4 else 0
            keep = room.MW[0, :].copy() if side == "N" else room.MW[:, 0].copy()
            mw = np.where(keep >= 4, keep, trim).astype(np.uint8)
            dec = (room.DEC[0, :] if side == "N" else room.DEC[:, 0]).copy()
            opn = []
            lint = cmin
            if k in (K_DOOR, K_GLASS, K_PORT):
                opn = [5, 6, 7]
            elif k == K_LINTEL:
                opn, lint = [5, 6, 7], min(cmin, 0.8)
            elif k in (K_ARCH, K_RIVER):
                opn, lint = [5, 6, 7], min(cmin, 0.97)
                prof[5:8] = 1 if side == "N" else 2
            elif k == K_WIDE:
                opn, lint = list(range(3, 10)), min(cmin, 0.86)
            elif k == K_COLON:
                opn, lint = [1, 3, 5, 6, 7, 9, 11], min(cmin, 0.86)
            elif k in (K_OPEN, K_LOW):
                opn = list(range(1, P))
            F[opn] = 0.0
            C[opn] = lint
            if k == K_LOW:                          # a parapet to look over, with the way through
                F[1:5] = F[8:] = 0.36
            if k == K_RIVER:
                F[5:8] = -0.3
                mf[5:8] = F_RIVER
            if k == K_GLASS:
                mw[1:] = np.where(mw[1:] == trim, W_GLASS, mw[1:])
            if k == K_PORT:
                for c in (2, 3, 9, 10):
                    if mw[c] == trim:
                        prof[c] = 3 if side == "N" else 4
                        F[c], C[c] = 0.0, 1.0       # the profile carves the round hole out of this cell
            if k in (K_DOOR, K_LINTEL, K_ARCH, K_PORT, K_SOLID):
                h = hash01(seed, rx, ry, 41 if side == "N" else 42)
                if h < 0.45:
                    for c in ((2, 10) if h < 0.25 else (4, 8)):
                        if dec[c] & 31 == 0 and mw[c] == trim and prof[c] == 0:
                            dec[c] |= D_LAMP
                elif h < 0.6 and k != K_SOLID and not (dec[3:5] & 31).any() and (mw[3:5] == trim).all() \
                        and not prof[3:5].any():
                    dec[3:5] |= 2 + int(hash01(seed, rx, ry, 43) * len(SIGNS))
            F[0], C[0], prof[0] = BIG, -BIG, 0
            wet = bool((room.F[1:, 1:] < WL).any())
            h = hash01(seed, rx, ry, 44 if side == "N" else 45)
            c = 2 if h < 0.5 else 10
            if wet and h % 0.5 < 0.14 and F[c] > 100 and mw[c] == trim and not dec[c] & 31 and not prof[c]:
                # a life ring hangs on this room's side of the wall
                pos, nrm = ((c + 0.5, 1.07, 0.58), (0, 1, 0)) if side == "N" else ((1.07, c + 0.5, 0.58), (1, 0, 0))
                extra = np.array(ring_prims(pos, 0.13, 0.042, O_ORANGE, O_WHITE, normal=nrm, n=12, seg=4), np.float32)
                room.prims = np.concatenate([room.prims, extra])
            if side == "N":
                room.F[0, :], room.C[0, :], room.PROF[0, :], room.MW[0, :] = F, C, prof, mw
                room.MF[0, :], room.DEC[0, :] = mf, dec
                room.MC[0, :] = C_PLAIN
            else:
                room.F[1:, 0], room.C[1:, 0], room.PROF[1:, 0], room.MW[1:, 0] = F[1:], C[1:], prof[1:], mw[1:]
                room.MF[1:, 0], room.DEC[1:, 0] = mf[1:], dec[1:]
                room.MC[1:, 0] = C_PLAIN
        room.lamps = [(int(x), int(y)) for y, x in zip(*np.nonzero((room.DEC & 31) == D_LAMP))]

    def _height(self, key):
        """Ceiling height of a room without building it (archetypes fix their own height)."""
        a = self.arche(*key)
        return {"lap": 1.25, "wading": 1.3, "corridor": 0.84, "piers": 1.45, "atrium": 2.3, "fall": 1.5, "deep": 2.2,
                "helix": 3.0, "flume": 1.7, "racer": 2.0, "rotunda": 2.4, "columns": 1.5}.get(a, 1.0)

    def _clear_paths(self, room, rx, ry):
        """The walker's lines (row 6 and column 6, out to every open side) must stay walkable."""
        blocked = "".join(s for s in SIDES if not self.passable(rx, ry, s))
        spans = {"N": (slice(0, 7), 6), "S": (slice(6, P), 6), "W": (6, slice(0, 7)), "E": (6, slice(6, P))}
        for s, (ys, xs) in spans.items():
            if s in blocked:
                continue
            f = room.F[ys, xs]
            bad = f > 0.01
            if bad.any():
                room.F[ys, xs] = np.where(bad, 0.0, f)
                room.C[ys, xs] = np.where(bad, room.height, room.C[ys, xs])
                room.MF[ys, xs] = np.where(bad, F_TILE, room.MF[ys, xs])
            room.C[ys, xs] = np.maximum(room.C[ys, xs], 0.78)
        pr = room.prims
        if len(pr):
            # nothing may stand in the walker's way: drop primitives that reach into the corridors
            cap = pr[:, 0] != T_BOX
            cap = cap[:, None]
            ext = np.abs(pr[:, 4:7]).max(1, keepdims=True)
            lo = np.where(cap, np.minimum(pr[:, 1:4], pr[:, 4:7]) - pr[:, 7:8], pr[:, 1:4] - ext)
            hi = np.where(cap, np.maximum(pr[:, 1:4], pr[:, 4:7]) + pr[:, 7:8], pr[:, 1:4] + ext)
            low = lo[:, 2] < 0.66
            inx = (lo[:, 0] < 7.2) & (hi[:, 0] > 5.8)
            iny = (lo[:, 1] < 7.2) & (hi[:, 1] > 5.8)
            bad = np.zeros(len(pr), bool)
            if "N" not in blocked:
                bad |= inx & (lo[:, 1] < 6.5)
            if "S" not in blocked:
                bad |= inx & (hi[:, 1] > 6.5)
            if "W" not in blocked:
                bad |= iny & (lo[:, 0] < 6.5)
            if "E" not in blocked:
                bad |= iny & (hi[:, 0] > 6.5)
            room.prims = pr[~(bad & low)]

    # ---- the window around the camera
    def window(self, crx, cry):
        """Assemble the 7x7-room window whose centre room is (crx, cry)."""
        ox, oy = crx - RAD, cry - RAD
        self.origin = (ox, oy)
        w = Window()
        w.ox, w.oy = ox, oy
        F = np.full((NW, NW), BIG, np.float32)
        C = np.full((NW, NW), -BIG, np.float32)
        MF = np.zeros((NW, NW), np.int64)
        MW = np.zeros((NW, NW), np.int64)
        MC = np.zeros((NW, NW), np.int64)
        DEC = np.zeros((NW, NW), np.int64)
        PROF = np.zeros((NW, NW), np.int64)
        prims, pois, shafts, splash, falls, lamps = [], [], [], [], [], []
        for j in range(NR):
            for i in range(NR):
                r = self.room(ox + i, oy + j)
                y0, x0 = 1 + j * P, 1 + i * P
                sl = (slice(y0, y0 + P), slice(x0, x0 + P))
                F[sl], C[sl], MF[sl], MW[sl], MC[sl], DEC[sl], PROF[sl] = r.F, r.C, r.MF, r.MW, r.MC, r.DEC, r.PROF
                if len(r.prims):
                    p = r.prims.copy()
                    box = p[:, 0] == T_BOX
                    p[:, 1] += x0
                    p[:, 2] += y0
                    p[:, 4] += np.where(box, 0, x0)
                    p[:, 5] += np.where(box, 0, y0)
                    # animation ids are tied to the room's place in the world, not in the window, so
                    # a drifting float does not jump when the window is re-centred
                    p[:, 19] = np.where(p[:, 19] > 0, p[:, 19] + 16 * (((ox + i) * 7 + (oy + j) * 13) % 61), 0)
                    prims.append(p)
                pois += [(x + x0, y + y0, z, wt) for x, y, z, wt in r.pois]
                shafts += [(x + x0, y + y0, s, z, k) for x, y, s, z, k in r.shafts]
                splash += [(x + x0, y + y0, rad, k) for x, y, rad, k in r.splash]
                lamps += [(x + x0, y + y0) for x, y in r.lamps]
                if r.fall:
                    side, a0, a1 = r.fall
                    falls.append((x0 + a0, y0 + 1.0, x0 + a1, y0 + 1.0) if side == "N" else
                                 (x0 + 1.0, y0 + a0, x0 + 1.0, y0 + a1))
        wet = F < WL
        dry = (F == 0) & ~wet
        near = np.zeros((NW, NW), bool)
        nbr = np.zeros((NW, NW), np.int64)          # bit 0..3: water to the N, E, S, W
        near[1:] |= wet[:-1]
        near[:-1] |= wet[1:]
        near[:, 1:] |= wet[:, :-1]
        near[:, :-1] |= wet[:, 1:]
        nbr[1:] |= wet[:-1] * 1
        nbr[:, :-1] |= wet[:, 1:] * 2
        nbr[:-1] |= wet[1:] * 4
        nbr[:, 1:] |= wet[:, :-1] * 8
        MF[dry & near & (MF == F_TILE)] = F_COPING
        sid = DEC & 31
        half = np.zeros((NW, NW), bool)
        half[:, 1:] |= (sid[:, 1:] >= 2) & (sid[:, 1:] == sid[:, :-1]) & (F[:, 1:] > 100)
        half[1:] |= (sid[1:] >= 2) & (sid[1:] == sid[:-1]) & (F[1:] > 100)
        DEC |= half * D_HALF
        # the signs once more as text, for the ASCII rendition: per wall face, where the first and
        # the last letter stand (in reading order as seen from that side), and the words
        texts = []
        for cy, cx in zip(*np.nonzero((sid >= 2) & ~half)):
            text = SIGNS[int(sid[cy, cx]) - 2]
            a, b = 0.15 + 0.85 / len(text), 1.85 - 0.85 / len(text)
            if cx + 1 < NW and half[cy, cx + 1] and sid[cy, cx + 1] == sid[cy, cx]:
                texts.append((cx + a, cy + 1.0, cx + b, cy + 1.0, 0.0, 1.0, text))       # seen from the south
                texts.append((cx + b, cy + 0.0, cx + a, cy + 0.0, 0.0, -1.0, text))
            elif cy + 1 < NW and half[cy + 1, cx] and sid[cy + 1, cx] == sid[cy, cx]:
                texts.append((cx + 0.0, cy + a, cx + 0.0, cy + b, -1.0, 0.0, text))      # seen from the west
                texts.append((cx + 1.0, cy + b, cx + 1.0, cy + a, 1.0, 0.0, text))
        w.F, w.C, w.MF, w.MW, w.MC, w.DEC, w.PROF = (a.ravel() for a in (F, C, MF, MW, MC, DEC, PROF))
        w.NBR = (nbr * dry).ravel()
        w.solid = (F > 100).ravel()
        w.F2, w.C2 = F, C
        w.signs, w.signs2 = self.signs.ravel(), self.signs2.astype(np.float32).ravel()
        w.texts = texts
        w.prims = np.concatenate(prims) if prims else np.zeros((0, NPRIM), np.float32)
        w.pois = np.array(pois, np.float64).reshape(-1, 4)
        w.shafts = np.array(shafts, np.float32).reshape(-1, 5)
        w.splash = np.array(splash, np.float32).reshape(-1, 4)
        w.falls = np.array(falls, np.float32).reshape(-1, 4)
        w.has_fall = bool((MW == W_FALL).any())
        w.has_glass = bool((MW == W_GLASS).any())
        w.has_lamp = bool(((DEC & 31) == D_LAMP).any())
        w.has_sign = bool(((DEC & 31) >= 2).any())
        w.has_uw = bool((DEC & D_UW).any())
        w.ceilings = set(np.unique(MC).tolist())
        w.has_prof = bool(PROF.any())
        # ---- light maps
        tall = np.where(F > 100, 1.0, np.clip(F / 0.6, 0.0, 1.0)).astype(np.float32)
        ao = np.repeat(np.repeat(tall, LM, 0), LM, 1)
        pr = w.prims
        ao = _blur(_blur(ao))
        if len(pr):
            # soft contact shadows under free-standing things: their footprints, sampled at three
            # points along them, weighted by footprint area (in texels) and by how near the ground
            # they are - a bench or a pot darkens the tile it stands on, a slide high up does not
            cap = pr[:, 0] != T_BOX
            c, sn = np.cos(pr[:, 7]), np.sin(pr[:, 7])
            a = np.where(cap[:, None], pr[:, 1:3], pr[:, 1:3] - np.stack([c, sn], 1) * pr[:, 4:5] * 0.6)
            b = np.where(cap[:, None], pr[:, 4:6], pr[:, 1:3] + np.stack([c, sn], 1) * pr[:, 4:5] * 0.6)
            span = np.linalg.norm(b - a, axis=1)
            area = np.where(cap, 2.0 * pr[:, 7] * (span + 1.5 * pr[:, 7]), 4.0 * pr[:, 4] * pr[:, 5]) * (LM * LM)
            zlow = np.where(cap, np.minimum(pr[:, 3], pr[:, 6]) - pr[:, 7], pr[:, 3] - pr[:, 6])
            gi = np.clip(a[:, 1].astype(np.int64), 0, NW - 1), np.clip(a[:, 0].astype(np.int64), 0, NW - 1)
            zlow = zlow - np.minimum(np.where(F[gi] > 100, 0.0, np.maximum(F[gi], WL)), 0.3)   # (above the ground)
            near = np.clip(1.0 - zlow / 0.9, 0.0, 1.0) ** 2
            # (thin uprights - supports, legs, rails - still leave a small mark where they stand)
            wgt = np.maximum(np.minimum(area / 3.0, 1.0), 0.3 * (zlow < 0.06)) * near * (pr[:, 19] == 0)
            sh = np.zeros_like(ao)
            for u in (0.0, 0.5, 1.0):
                q = a + (b - a) * u
                xi = np.clip((q[:, 0] * LM).astype(np.int64), 0, NW * LM - 1)
                yi = np.clip((q[:, 1] * LM).astype(np.int64), 0, NW * LM - 1)
                np.add.at(sh, (yi, xi), wgt.astype(np.float32))
            ao += np.clip(_blur(sh) * 1.6, 0, 0.7)
        w.ao = np.clip(ao, 0, 1).astype(np.float32).ravel()
        glow = wet.astype(np.float32)
        for _ in range(3):
            glow = _blur(glow)
        w.glow = glow.ravel()
        lamp = np.zeros((NW, NW), np.float32)
        for x, y in lamps:
            lamp[int(y), int(x)] = 1.0
        for _ in range(2):
            lamp = _blur(lamp)
        w.lamp = (lamp * 6.0).ravel()
        # how well lit each place is: rooms without ceiling lights are a little dimmer, which
        # lets skylight shafts and glowing water stand out
        lite = np.where(F > 100, 0.9, np.where(MC == C_PLAIN, 0.80, 1.0)).astype(np.float32)
        for _ in range(3):
            lite = _blur(lite)
        w.lite = lite.ravel()
        # the pools of light that the ceiling fittings throw on what lies below them (same lattice
        # as Renderer._ceiling: a fitting every third cell), at the resolution of the occlusion map
        g = 0.5 + 0.5 * np.cos(((np.arange(NW * LM) + 0.5) / LM - 2.5) * (TAU / 3.0))
        mc = np.repeat(np.repeat(MC, LM, 0), LM, 1)
        pool = ((mc == C_PANEL) * np.outer(g, g) + (mc == C_STRIPX) * (0.8 * g[:, None])
                + (mc == C_STRIPY) * (0.8 * g[None, :]) + (mc == C_DOWN) * 0.45)
        w.pool = _blur(_blur(pool.astype(np.float32))).ravel()
        return w

    def cell(self, w, x, y):
        """Floor height at window coordinates (0 outside)."""
        xi, yi = int(math.floor(x)), int(math.floor(y))
        if 0 <= xi < NW and 0 <= yi < NW:
            f = float(w.F2[yi, xi])
            return 0.0 if f > 100 else f
        return 0.0


class Window:
    pass


def _blur(a):
    """Separable [1 2 1] / 4 blur with clamped edges."""
    b = a.copy()
    b[1:-1] = (a[:-2] + 2 * a[1:-1] + a[2:]) * 0.25
    c = b.copy()
    c[:, 1:-1] = (b[:, :-2] + 2 * b[:, 1:-1] + b[:, 2:]) * 0.25
    return c


# ----------------------------------------------------------------------------- tile lettering
_FONT = {
    "A": "01110 10001 10001 11111 10001 10001 10001", "B": "11110 10001 11110 10001 10001 10001 11110",
    "C": "01111 10000 10000 10000 10000 10000 01111", "D": "11110 10001 10001 10001 10001 10001 11110",
    "E": "11111 10000 11110 10000 10000 10000 11111", "F": "11111 10000 11110 10000 10000 10000 10000",
    "G": "01111 10000 10000 10011 10001 10001 01111", "H": "10001 10001 11111 10001 10001 10001 10001",
    "I": "111 010 010 010 010 010 111", "K": "10001 10010 11100 10100 10010 10001 10001",
    "L": "10000 10000 10000 10000 10000 10000 11111", "N": "10001 11001 10101 10011 10001 10001 10001",
    "O": "01110 10001 10001 10001 10001 10001 01110", "P": "11110 10001 10001 11110 10000 10000 10000",
    "Q": "01110 10001 10001 10001 10101 10010 01101", "R": "11110 10001 10001 11110 10100 10010 10001",
    "S": "01111 10000 01110 00001 00001 00001 11110", "T": "11111 00100 00100 00100 00100 00100 00100",
    "U": "10001 10001 10001 10001 10001 10001 01110", "V": "10001 10001 10001 10001 01010 01010 00100",
    "W": "10001 10001 10001 10101 10101 11011 10001", "X": "10001 01010 00100 00100 00100 01010 10001",
    "m": "00000 00000 11010 10101 10101 10101 10101", "1": "010 110 010 010 010 010 111",
    "2": "01110 10001 00001 00110 01000 10000 11111", "3": "11110 00001 01110 00001 00001 00001 11110",
    "4": "10010 10010 11111 00010 00010 00010 00010", "5": "11111 10000 11110 00001 00001 00001 11110",
    "8": "01110 10001 01110 10001 10001 10001 01110", ".": "0 0 0 0 0 0 1", "-": "000 000 000 111 000 000 000",
    ">": "0000100 0000010 1111111 0000010 0000100 0000000 0000000",
    "<": "0010000 0100000 1111111 0100000 0010000 0000000 0000000", " ": "00 00 00 00 00 00 00",
}
SIGN_W, SIGN_H = 64, 12       # texels: a sign is 2 cells wide and 0.375 high (32 texels per unit)


def _sign_atlas():
    """Signs as mosaic lettering: one bitmap per text, (n + 2, SIGN_H, SIGN_W), 1 where a letter tile is."""
    at = np.zeros((len(SIGNS) + 2, SIGN_H, SIGN_W), np.float32)
    for n, text in enumerate(SIGNS):
        rows = [""] * 7
        for ch in text:
            g = _FONT[ch].split()
            for k in range(7):
                rows[k] += g[k] + "0"
        bm = np.array([[c == "1" for c in r] for r in rows], np.float32)[:, :SIGN_W - 2]
        x0 = (SIGN_W - bm.shape[1]) // 2
        at[n + 2, 2:9, x0:x0 + bm.shape[1]] = bm
    return at
