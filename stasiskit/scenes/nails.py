# SPDX-License-Identifier: AGPL-3.0-or-later
"""TAP TAP - an elegant hand drums long stiletto nails on a glossy table.

The hand is sculpted as a 3D signed-distance field (smoothly blended skin,
curved stiletto nails, a beaded gold bracelet, a velvet sleeve) and raymarched
within tight projected bounds.  Fingers lift and drop in rolling "gallops",
lazy single taps and the odd slow scratch; every impact fires a synchronised,
binaurally panned tap sound in the audio engine and a glint on the lacquered
surface, which mirrors the whole hand in 3D.

How the picture is made:

* Distances.  All capsules of a part are measured at once with one matrix
  product (|p-a|^2 and the axis parameter are linear in p), then blended by
  smooth minima.
* Rays.  Every pixel's ray starts on the stamped envelope of the capsules (one
  depth layer per finger, so a ray leaving one layer can jump the empty space
  to the next), is sphere traced with a sub-pixel head start per step, and
  remembers the closest surfaces it slid past.  A near miss becomes a partly
  covered sample: silhouettes and thin nail tips are anti-aliased, not
  stair-stepped.  One sample per pixel shimmers as the hand breathes unless
  the coverage is a steady function of where the ray runs, so skin and what
  is worn on it (nails, velvet, gold) are watched apart, a ray keeps the two
  closest near misses of each (the edge of one finger and of the next one
  behind it) and they are all painted back to front, and a hit that overshot
  where the two meet (or on a nail) is sampled once more where it crossed
  the surface.
* Nails.  The rays find the nail plates in the field, but the lacquer is
  painted in nail space: every sample near a nail gets (u along, v across)
  coordinates, a top-view outline (rounded cuticle, straight side walls,
  analytic coverage) and a smooth C-curve normal, so nothing depends on the
  noisy intersection of two almost coincident surfaces.  The gloss is a
  "matcap": the camera never moves, so a mirror direction is a function of the
  normal alone, and the room (a tall softbox with a hot core, a cool kicker,
  the bokeh lamps, the dark table) is baked into a small table indexed by the
  camera-space normal.  One pixel of a curved nail spans many degrees of that
  table, so it is read through a tent filter as wide as the pixel.
* Skin.  Wrapped, red-shifted diffuse light, warm occlusion measured in a
  field without the nails (so they never smudge the fingertips), light bounced
  up from the lacquer, and a little blood and translucency at the fingertips.
* Table.  The hand is mirrored through the plane, crisp where a nail touches
  its own image and soft with height, each tip drags a contact shadow that
  tightens as it lands, and the landing itself is a small bloom tinted by the
  polish - soft and brief, never a flash.

Set Nails.debug ("normal", "light", "ao", "mat", "uv", "alpha", "env") to see
a diagnostic pass; debug_gallop / debug_tap / debug_scratch / debug_pose force
the motion.
"""

import math

import numpy as np

from .base import Scene
from .abyss import _blur
from ..util import hexrgb, periodic_noise


def _rgb(h):
    return np.array(hexrgb(h), np.float32)


NAILS = {
    # base   lacquer colour ("tip" paints the white of a french manicure over it)
    # f0     mirror reflectance of the clear top coat seen face on;  gain scales the room mirrored in it
    # amb/kd ambient and key-light share of the colour coat
    # metal  tint of a full mirror (chrome) under a clear coat of strength "coat"; its hue shifts with the
    #        angle by "shift", "lamps" brightens the bokeh lamps it mirrors, and "base" is the night under it
    # pearl  strength of the interference tint: "hue" is its phase facing the viewer, and it turns by "turn"
    #        (per unit of tilt away from the eye, of tilt sideways, and along the nail)
    # sheer  shows the lunula;  glow self-lights the colour coat
    "oxblood gloss": dict(base="#760a1c", f0=0.055, amb=0.40, kd=0.74, gain=1.3),
    "midnight chrome": dict(base="#181e36", f0=0.055, amb=0.30, kd=0.50, gain=0.9, metal="#6a78a8", shift=0.2,
                            hue=0.20, coat=0.7, lamps=1.4),
    "pearl": dict(base="#f6ebe6", f0=0.06, amb=0.44, kd=0.54, gain=0.8, pearl=0.7, sheer=0.5, hue=0.88,
                  turn=(0.65, 0.20, 0.30)),
    "french tip": dict(base="#f4a69c", f0=0.05, amb=0.42, kd=0.56, gain=0.9, tip="#f6f1ea", sheer=1.0),
    "neon cyan": dict(base="#10c4d2", f0=0.05, amb=0.42, kd=0.48, gain=0.9, glow=0.16),
}
_RAINBOW = np.array([0.0, 0.33, 0.67], np.float32)
SKIN = np.array(hexrgb("#e9b49a"), np.float32)
SKIN_SSS = np.array([0.22, 0.05, 0.03], np.float32)
# how far light wraps past the terminator, per channel: on the back of the hand, and at the thin fingertips
_SKIN_WRAP = np.array([[0.18, 0.11, 0.08], [0.28, 0.22, 0.19]], np.float32)
_OCC_TINT = np.array([1.0, 1.20, 1.38], np.float32)       # occlusion exponent per channel: shadows stay warm
_FLUSH = np.array([0.02, -0.05, -0.035], np.float32)      # blood showing through at the fingertips
_BOUNCE = np.array([0.20, 0.17, 0.15], np.float32)        # key light returned by the lacquered table
SLEEVE = np.array(hexrgb("#2a1030"), np.float32)
GOLD = np.array(hexrgb("#e8b04a"), np.float32)

# Right-hand finger proportions (Index, Middle, Ring, Pinky)
_FLEN = (0.92, 1.00, 0.94, 0.80)
_R_BASE = (0.043, 0.045, 0.042, 0.036)
_NAIL_LEN = (0.168, 0.178, 0.174, 0.152)
_SPLAYS = (math.radians(9.0), math.radians(1.0), math.radians(-7.5), math.radians(-16.5))
_PIP_BENDS = (math.radians(32.0), math.radians(38.0), math.radians(33.0), math.radians(22.0))
_DIP_BENDS = (math.radians(18.0), math.radians(21.0), math.radians(18.0), math.radians(12.0))
_NAIL_BENDS = (math.radians(5.0), math.radians(5.0), math.radians(5.0), math.radians(4.0))
_MCP_BASE = (
    np.array([0.455, 0.294, 0.152], np.float32),   # index (nearest)
    np.array([0.482, 0.310, 0.048], np.float32),   # middle (longest / arch peak)
    np.array([0.458, 0.294, -0.058], np.float32),  # ring
    np.array([0.422, 0.268, -0.165], np.float32),  # pinky (farthest)
)

# The same tables as arrays (one entry per finger) for the vectorised rig
_L1, _L2, _L3 = (k * 0.465 * np.array(_FLEN) for k in (0.47, 0.31, 0.22))
_LN, _R0 = np.array(_NAIL_LEN), np.array(_R_BASE)
_BENDS = np.array([_PIP_BENDS, _DIP_BENDS, _NAIL_BENDS])
_CS, _SS = np.cos(_SPLAYS), np.sin(_SPLAYS)
_LAT = np.stack([-_SS, np.zeros(4), _CS], axis=1)          # each finger's lateral axis


def _radii(ra, rb):
    """Capsule radii as the float32 columns _cap_dist wants: radius at a, change towards b."""
    ra, rb = np.asarray(ra, np.float64).ravel(), np.asarray(rb, np.float64).ravel()
    return ra.astype(np.float32)[:, None], (rb - ra).astype(np.float32)[:, None]


# Capsule radii.  Body rows are ordered so that pairs which blend first sit in matching rows of two
# blocks (see Nails._body): arm, metacarpals 0+1, metacarpals 2+3, thenar, thumb digits; then the
# knuckle bar on its own.  The long arm and sleeve capsules start at the wrist end.
_BODY_R = ((0.053, 0.054, 0.054, 0.056, 0.044, 0.051, 0.056, 0.050, 0.059, 0.036, 0.046),
           (0.078, 0.047, 0.046, 0.048, 0.037, 0.076, 0.049, 0.041, 0.046, 0.029, 0.040))
_SLEEVE_R = ((0.094, 0.092), (0.108, 0.106))
_FIN_R = (_R0[:, None] * (1.0, 0.88, 0.76), _R0[:, None] * (0.88, 0.76, 0.64))
_NAIL_R = (np.append((0.64 * _R0)[:, None] * (0.72, 0.92), (0.020, 0.024)),
           np.append(np.stack([0.64 * 0.92 * _R0, np.full(4, 0.004)], axis=1), (0.024, 0.005)))
# the 20 capsules that move every frame (12 phalanges, 8 nail segments): padded radii for the ray
# envelope, and the depth layer (one per finger) each belongs to
_REACH = tuple(np.append(f, n[:8]) + np.repeat((0.018, 0.014), (12, 8)) for f, n in zip(_FIN_R, _NAIL_R))
_LAYER = tuple(1 + i // 3 for i in range(12)) + tuple(1 + i // 2 for i in range(8))
_PALM_AX = np.array([[math.cos(math.radians(7.5)), math.sin(math.radians(7.5)), 0.0],
                     [-math.sin(math.radians(7.5)), math.cos(math.radians(7.5)), 0.0]])

# smooth-union radii, one per row of the batched blends in Nails._field
_K_BODY = np.array([0.052, 0.054, 0.054, 0.048, 0.022], np.float32)[:, None]   # arm, 2 x metacarpals, thenar, thumb
_K_FIN1 = np.array([0.024, 0.024, 0.024, 0.022], np.float32)[:, None]
_K_FIN2 = np.array([0.020, 0.020, 0.020, 0.018], np.float32)[:, None]
_FLAT_K2, _FLAT_INV = 1.45, 0.64      # nail plates: capsules squashed along their dorsal normal
# Centre of each nail's cuticle arc (index .. pinky, thumb) as a fraction of the plate's first segment.  The
# thumb's plate lies deep in the skin for most of that segment and its lacquer starts where the plate
# surfaces, as it always did (0.36 there too would give the thumb a full nail bed, a third more nail).
_CUTICLE = np.array([0.36, 0.36, 0.36, 0.36, 0.80])
_CURVE = 0.78                         # sine of the lacquer normal's tilt at the plate's side edges (v = 1)
_BREATH = 0.0045                      # amplitude of the breathing motion (world units)
_GEMM = 300000                        # rows x points per matrix product (see _mm)


def _smin(a, b, k, out=None):
    """Polynomial smooth minimum; k is the blend radius (a scalar, or a column with one per row)."""
    h = np.subtract(a, b)
    np.abs(h, out=h)
    np.subtract(k, h, out=h)
    np.maximum(h, 0.0, out=h)
    h *= h
    h *= 0.25 / k
    out = np.minimum(a, b, out=out)
    out -= h
    return out


def _pack(a, b, radii, nrm=None, extra=None):
    """Constants that let _cap_dist measure K capsules (end points a, b (K, 3); radii from _radii)
    with one matrix product: the rows of C give p.ba/|ba|^2 and -2 p.a (then p.n for flattened
    capsules, then any `extra` directions the caller wants projected in the same pass)."""
    ba = b - a
    ba2 = np.einsum("ij,ij->i", ba, ba) + 1e-8
    bs = ba / ba2[:, None]
    rows = [bs, -2.0 * a] + [r for r in (nrm, extra) if r is not None]

    def col(u, v):
        return np.einsum("ij,ij->i", u, v).astype(np.float32)[:, None]

    pk = [np.concatenate(rows).astype(np.float32), col(a, bs), col(a, a), ba2.astype(np.float32)[:, None], *radii]
    if nrm is not None:
        pk += [col(a, nrm), col(ba, nrm)]
    return pk


def _mm(C, P):
    """C @ P for points P (3, M), in slices: past about a million multiply-adds OpenBLAS wakes its
    whole thread pool, which costs milliseconds - far more than the product itself."""
    n = P.shape[1]
    if C.shape[0] * n <= _GEMM:
        return C @ P
    G = np.empty((C.shape[0], n), np.float32)
    step = _GEMM // C.shape[0]
    for i in range(0, n, step):
        np.matmul(C, P[:, i:i + step], out=G[:, i:i + step])
    return G


def _cap_dist(P, p2, pk, flat=False):
    """Distances from the points P (3, M) to the K capsules of a pack: (K, M), in place on one
    product.  Returns the product too (its trailing rows hold the caller's extra projections)."""
    C, ch, a2, ba2, ra, dr = pk[:6]
    K = ra.shape[0]
    G = _mm(C, P)
    hr = G[:K]
    hr -= ch                              # axis parameter, unclamped
    d2 = G[K:2 * K]
    d2 += p2
    d2 += a2                              # |p - a|^2
    h = np.clip(hr, 0.0, 1.0)
    hr *= -2.0                            # |p - a - ba h|^2 = |p - a|^2 + |ba|^2 h (h - 2 hr)
    hr += h
    hr *= h
    hr *= ba2
    d2 += hr
    if flat:                              # stretch space along the plate normal: a capsule becomes a blade
        dn = G[2 * K:3 * K]
        dn -= pk[6]
        np.multiply(h, pk[7], out=hr)
        dn -= hr
        dn *= dn
        dn *= _FLAT_K2
        d2 += dn
    np.maximum(d2, 1e-10, out=d2)
    np.sqrt(d2, out=d2)
    np.multiply(h, dr, out=hr)
    hr += ra
    d2 -= hr
    if flat:
        d2 *= _FLAT_INV
    return d2, G


def _sstep(e0, e1, x):
    t = np.clip((x - e0) * (1.0 / (e1 - e0)), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _dot(a, b):
    """Row-wise dot product of two (3, n) stacks."""
    return np.einsum("ij,ij->j", a, b)


def _finger_chain(K, L1, L2, L3, Ln, splay, th1, b2, b3, bn):
    cs, ss = math.cos(splay), math.sin(splay)
    c1, s1 = math.cos(th1), math.sin(th1)
    c2, s2 = math.cos(th1 + b2), math.sin(th1 + b2)
    c3, s3 = math.cos(th1 + b2 + b3), math.sin(th1 + b2 + b3)
    cn, sn = math.cos(th1 + b2 + b3 + bn), math.sin(th1 + b2 + b3 + bn)
    d1 = np.array([c1 * cs, -s1, c1 * ss], np.float32)
    d2 = np.array([c2 * cs, -s2, c2 * ss], np.float32)
    d3 = np.array([c3 * cs, -s3, c3 * ss], np.float32)
    dn = np.array([cn * cs, -sn, cn * ss], np.float32)
    P = K + d1 * L1
    D = P + d2 * L2
    T = D + d3 * L3
    N = T + dn * Ln
    return P, D, T, N, d1, d2, d3, dn


def _solve_rest_pitch(K, L1, L2, L3, Ln, splay, b2, b3, bn, target_y=0.006):
    lo, hi = math.radians(-15.0), math.radians(58.0)
    for _ in range(16):
        mid = 0.5 * (lo + hi)
        _, _, _, N, *_ = _finger_chain(K, L1, L2, L3, Ln, splay, mid, b2, b3, bn)
        if N[1] > target_y:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


class Nails(Scene):
    key = "nails"
    title = "TAP TAP"
    subtitle = "nail-tap ASMR channel"
    kind = "pixels"
    variants = tuple(NAILS)
    ambience = "room"
    background_fps = 24        # its taps come a tenth of a second apart: a slower clock would blur the rhythm
    bgfill = 0.3
    floor = 0.1
    edges = 0.9

    AA = 0.46           # width, in pixels, of the soft edge grown from near misses
    HEAD = (0.30, 0.16, 2.0)   # per-step head start in pixels: first step, growth per step, limit
    SEAM = 3.0          # a near miss counts in full once the ray lands this many pixels behind it
    JUNCTION = 2.5      # overshooting hits this close (pixels) to skin and to something worn get a second look
    SHEEN = 0.22        # how strongly the lacquer mirrors the room's lamps
    GLINT = 0.62        # peak brightness of the bloom where a nail lands
    WIDE = (0.45, 0.85)   # share of a nail's width a pixel must span to start reading the blurred room; ramp
    FIT = (1.25, 0.625)   # pixels that wide pull their sample towards the middle of the plate: offset, slope
    # The room mirrored in the nails, placed by the camera-space normal (x, y) that reflects each light.
    # One pixel of a nail spans 5-15 degrees of normal, so only broad, soft lights survive the trip.
    SOFTBOX = ((-0.05, 0.20), 0.50, 1.05, 0.12)    # centre, half width, half height, edge softness
    BOX = (5.5, 2.5)                               # its brightness: middle, rise towards the top
    CORE = (0.10, -0.26, 0.010, 22.0)              # hot core: panel coordinates, spread, strength
    RIM = (0.82, 0.28, 15.0, 4.5)                  # cool kicker on the side that rolls away: x, y, radius, strength
    LAMPS = ((0.42, 0.14, 23, 3.4), (0.64, 0.44, 22, 3.6), (-0.56, 0.22, 22, 3.2), (0.12, 0.80, 22, 3.0),
             (-0.30, -0.52, 22, 3.0), (0.50, -0.44, 22, 3.0))      # bokeh lamps: x, y, radius (degrees), strength

    def __init__(self, app=None, seed=None):
        super().__init__(app, seed)
        self.events = []         # (time, finger, strength)
        self.next_pattern = 0.5
        self.lift = np.zeros(4)
        self.slide = np.zeros(4)
        self.glints = []         # (x, y, t0, strength)
        self.scratch = None
        self.debug = None        # diagnostic view: "normal", "light", "ao", "mat", "uv", "alpha" or "env"
        self._hold = None        # (lift, slide) pose forced by debug_pose()
        # 3D camera basis (3/4 front-radial view of a right hand reaching from the left)
        yaw = math.radians(48.0)
        pitch = math.radians(23.0)
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        self._cam_fwd = np.array([sy * cp, sp, cy * cp], np.float32)
        self._cam_right = np.array([cy, 0.0, -sy], np.float32)
        cam_up = np.cross(self._cam_fwd, self._cam_right)
        cam_up /= np.linalg.norm(cam_up)
        self._cam_up = cam_up.astype(np.float32)
        self._cam_down = -self._cam_up
        self._target = np.array([0.40, 0.16, 0.00], np.float32)
        L = (-0.20 * self._cam_right + 0.74 * self._cam_up + 0.64 * self._cam_fwd).astype(np.float32)
        self._light = L / np.linalg.norm(L)
        Hf = self._light + self._cam_fwd
        self._half = (Hf / np.linalg.norm(Hf)).astype(np.float32)
        # rows: screen right, screen up, towards the viewer -> camera-space components of a (3, n) stack
        self._cam = np.stack([self._cam_right, self._cam_up, self._cam_fwd]).astype(np.float32)
        self._view = np.stack([self._cam_right, self._cam_down, self._cam_fwd], axis=1)   # world -> right, down, depth
        self._light_cam = self._cam @ self._light
        self._half_cam = self._cam @ self._half
        self._rad_body, self._rad_sleeve = _radii(*_BODY_R), _radii(*_SLEEVE_R)
        self._rad_fin, self._rad_nail = _radii(*_FIN_R), _radii(*_NAIL_R)
        self._nail_rad = np.array([_NAIL_R[0][0::2], _NAIL_R[1][0::2], _NAIL_R[1][1::2]], np.float32)
        self._up_cam = self._cam[:, 1].copy()             # world up, in camera space
        # Pre-solve rest finger angles so every stiletto nail kisses the table plane Y=0
        self._th1_rest = np.zeros(4, np.float32)
        self._rest_tips3 = []
        for f in range(4):
            L_f = 0.465 * _FLEN[f]
            L1, L2, L3 = 0.47 * L_f, 0.31 * L_f, 0.22 * L_f
            th = _solve_rest_pitch(_MCP_BASE[f], L1, L2, L3, _NAIL_LEN[f],
                                   _SPLAYS[f], _PIP_BENDS[f], _DIP_BENDS[f], _NAIL_BENDS[f])
            self._th1_rest[f] = th
            _, _, _, N, *_ = _finger_chain(_MCP_BASE[f], L1, L2, L3, _NAIL_LEN[f],
                                           _SPLAYS[f], th, _PIP_BENDS[f], _DIP_BENDS[f], _NAIL_BENDS[f])
            self._rest_tips3.append(N)

    # -------------------------------------------------------------- geometry
    def _project(self, p3):
        rel = p3 - self._target
        sx = self._screen_origin[0] + float(np.dot(rel, self._cam_right)) * self._scale
        sy = self._screen_origin[1] + float(np.dot(rel, self._cam_down)) * self._scale
        sz = float(np.dot(rel, self._cam_fwd))
        return np.array([sx, sy, sz], np.float32)

    def resize(self, w, h):
        W, H = w, h * 2
        self.W, self.H = W, H
        u = min(H, W * 0.72)
        self.u = u
        self.table_back = int(H * 0.59)
        self._scale = 0.94 * u
        # sphere-tracing steps: finer pixels need a few more to settle the creases between fingers
        self._steps = int(np.clip(round(10 + 0.06 * self._scale), 12, 26))
        self._screen_origin = np.array([min(W * 0.51, W * 0.5 + u * 0.03), H * 0.55], np.float32)
        # Rest contact points on screen (index .. pinky; index nearest the viewer)
        self.contact = np.array([self._project(pt)[:2] for pt in self._rest_tips3], np.float32)
        # Background: dark room with drifting warm bokeh lights
        rng = np.random.default_rng(int(self.rng.integers(1 << 30)))
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        y = yy / H
        bg = np.zeros((H, W, 3), np.float32)
        bg[:] = np.array([0.03, 0.02, 0.035], np.float32)
        bg += (np.exp(-((xx / W - 0.65) ** 2 + (y - 0.2) ** 2) / 0.12)[..., None]
               * np.array([0.09, 0.05, 0.06], np.float32))
        self.bokeh = []          # (window, premultiplied disc, phase, speed): each light only touches its own box
        sheen = np.zeros((H, W, 3), np.float32)
        lamps = []               # (colour, phase, speed) of every light, for the room mirrored in the nails
        cols = [hexrgb(c) for c in ("#ffcf8a", "#ff9ec4", "#b89cff", "#ffd9a8", "#8fd6ff")]
        for _ in range(11):
            bx, by = rng.uniform(0, W), rng.uniform(0, self.table_back * 0.9)
            r = rng.uniform(0.04, 0.11) * u
            d = np.hypot(xx - bx, yy - by)
            m = np.clip((r - d) / 1.5 + 0.5, 0, 1) * (0.55 + 0.45 * np.clip(d / r, 0, 1) ** 2)
            col = np.array(cols[rng.integers(len(cols))], np.float32)
            lit, ph, sp = rng.uniform(0.08, 0.2), rng.uniform(0, 6.28), rng.uniform(0.1, 0.4)
            lamps.append((col, ph, sp))
            # each light also lies on the lacquer below the far table edge, as a tall soft smear
            sheen += (np.exp(-((xx - bx) / (1.2 * r)) ** 2 - ((yy - (2 * self.table_back - by)) / (2.6 * r)) ** 2)
                      * (self.SHEEN * lit))[..., None] * col
            x0, x1 = max(0, int(bx - r - 2)), min(W, int(bx + r + 3))
            y0, y1 = max(0, int(by - r - 2)), min(H, int(by + r + 3))
            if x0 < x1 and y0 < y1:
                win = (slice(y0, y1), slice(x0, x1))
                self.bokeh.append((win, (m[win][..., None] * col * lit).astype(np.float32), ph, sp))
        tb = self.table_back
        bg[tb:] = 0.0
        veins = periodic_noise(H, W, beta=2.4, seed=int(rng.integers(1 << 30)))
        veins = np.exp(-((veins - 0.5) / 0.018) ** 2) * 0.05
        tbl = np.zeros((H, W, 3), np.float32)
        depth = np.clip((yy - tb) / max(1, H - tb), 0, 1)
        tbl[:] = (np.array([0.035, 0.028, 0.04], np.float32) * (0.6 + 0.6 * depth[..., None])
                  + veins[..., None] * np.array([0.8, 0.75, 0.9], np.float32))
        tbl += sheen
        tbl[:tb] = 0.0
        self._back = bg + tbl
        self.yy, self.xx = yy, xx
        self._build_env(rng, lamps)
        # Per-pixel depth bounds of the rays, in layers: 0 holds everything that only breathes (arm,
        # palm, thumb, sleeve, bracelet - stamped once), 1-4 the fingers (stamped every frame).
        self._zf = np.full((5, H, W), -1e9, np.float32)
        self._zb = np.full((5, H, W), 1e9, np.float32)
        lo, hi = self._rig_static(-_BREATH), self._rig_static(_BREATH)
        self._stat0 = S = self._rig_static(0.0)
        self._stat1 = {k: (hi[k] - lo[k]) * (0.5 / _BREATH) for k in S}
        still = [(S["body_a"], S["body_b"], *_BODY_R, 0.032), (S["sleeve_a"], S["sleeve_b"], *_SLEEVE_R, 0.022),
                 (S["thumb_nail"][:2], S["thumb_nail"][1:], *(r[8:] for r in _NAIL_R), 0.014),
                 (S["bracelet"][None], S["bracelet"][None], (0.125,), (0.125,), 0.025)]
        for a, b, ra, rb, pad in still:
            ra, rb = (np.asarray(r) + (pad + _BREATH + 0.002) for r in (ra, rb))
            for i in range(len(a)):       # one by one: their extents differ too much to share a window
                self._stamp(self._zf, self._zb, (0,), a[i:i + 1], b[i:i + 1], ra[i:i + 1], rb[i:i + 1])

    # -------------------------------------------------------------- rhythm
    def _schedule(self, now):
        rng = self.rng
        r = rng.random()
        t = now + rng.uniform(0.05, 0.25)
        if r < 0.45:   # gallop: pinky -> index rolls
            reps = int(rng.integers(2, 6))
            gap = rng.uniform(0.075, 0.11)
            period = rng.uniform(0.62, 0.95)
            for k in range(reps):
                order = [3, 2, 1, 0] if rng.random() < 0.85 else [0, 1, 2, 3]
                for j, f in enumerate(order):
                    self.events.append((t + k * period + j * gap, f, rng.uniform(0.6, 1.0)))
            self.next_pattern = t + reps * period + rng.uniform(0.6, 2.0)
        elif r < 0.8:  # lazy single taps
            n = int(rng.integers(4, 10))
            for k in range(n):
                t += rng.uniform(0.28, 0.6)
                self.events.append((t, int(rng.integers(0, 4)), rng.uniform(0.45, 0.9)))
            self.next_pattern = t + rng.uniform(0.8, 2.2)
        elif r < 0.92:  # one finger, metronome
            f = int(rng.integers(0, 3))
            per = rng.uniform(0.32, 0.5)
            n = int(rng.integers(5, 12))
            for k in range(n):
                self.events.append((t + k * per, f, rng.uniform(0.55, 0.85)))
            self.next_pattern = t + n * per + rng.uniform(0.8, 2.0)
        else:           # slow scratch
            f = int(rng.integers(0, 3))
            self.scratch = (t, f, rng.uniform(0.8, 1.4))
            self.next_pattern = t + 2.2

    def update(self, dt):
        prev = self.t
        super().update(dt)
        if not self.w:
            return
        t = self.t
        if t >= self.next_pattern and not self.events:
            self._schedule(t)
        # fire impacts
        keep = []
        for ev in self.events:
            et, f, s = ev
            if prev < et <= t:
                cx, cy = self._tip_rest(f)
                pan = float(np.clip((cx / self.W) * 2 - 1, -1, 1))
                self.emit("tap", pan=pan, vel=s)
                self.glints.append([cx, cy, t, s])
            if et > t - 0.3:
                keep.append(ev)
        self.events = keep
        self.glints = [g for g in self.glints if t - g[2] < 0.5]
        # finger lift angles from upcoming/recent events
        lift = np.zeros(4)
        for et, f, s in self.events:
            d = t - et
            if -0.2 <= d <= 0.0:
                lift[f] = max(lift[f], 0.32 * s * math.sin(math.pi * (d + 0.2) / 0.2) ** 0.8)
            elif 0 < d < 0.12:
                lift[f] = max(lift[f], 0.03 * s * math.sin(math.pi * d / 0.12))
        idle = 0.012 * (0.5 + 0.5 * np.sin(t * np.array([0.9, 1.1, 0.8, 1.3]) + np.array([0, 1, 2, 3])))
        self.lift = lift + idle
        self.slide = np.zeros(4)
        if self.scratch:
            st, f, dur = self.scratch
            d = t - st
            if 0 <= d <= dur:
                if prev < st:
                    cx, _ = self._tip_rest(f)
                    self.emit("scratch", pan=float(np.clip(cx / self.W * 2 - 1, -1, 1)), vel=0.8, dur=dur)
                self.slide[f] = math.sin(math.pi * d / dur) * 0.45
                self.lift[f] = 0.0
            elif d > dur:
                self.scratch = None
        if self._hold is not None:
            self.lift, self.slide = self._hold[0].copy(), self._hold[1].copy()

    def _tip_rest(self, f):
        return self.contact[f]

    # -------------------------------------------------------------- debug hooks
    def debug_gallop(self, reps=4):
        """Start a rolling gallop now (all four fingers in motion: the busiest frames)."""
        t = self.t + 0.1
        self.scratch = None
        self.events = [(t + k * 0.7 + j * 0.09, f, 0.9) for k in range(reps) for j, f in enumerate((3, 2, 1, 0))]
        self.next_pattern = t + reps * 0.7 + 1.0

    def debug_tap(self, finger=0, strength=0.9):
        """One tap of one finger (0 index .. 3 pinky), landing a quarter of a second from now."""
        self.events.append((self.t + 0.25, int(finger) % 4, float(strength)))
        self.next_pattern = max(self.next_pattern, self.t + 1.0)

    def debug_scratch(self, finger=1, dur=1.2):
        """Start the slow scratch gesture with one finger now."""
        self.events = []
        self.scratch = (self.t + 0.05, int(finger) % 3, float(dur))
        self.next_pattern = self.t + 0.05 + 2.2

    def debug_pose(self, lift=None, slide=None):
        """Freeze the fingers: lift / slide are 4 values (index..pinky); call with no arguments to release."""
        if lift is None and slide is None:
            self._hold = None
            return
        z = np.zeros(4)
        self._hold = (z + (0.0 if lift is None else lift), z + (0.0 if slide is None else slide))
        self.lift, self.slide = self._hold[0].copy(), self._hold[1].copy()

    # -------------------------------------------------------------- 3D rig & SDF
    def _rig_static(self, breathe):
        """Arm, palm, thumb, sleeve and bracelet: everything that only rides the breath, as arrays."""
        wy = 0.258 + breathe
        # Extend forearm past the left viewport edge, sloping gently toward elbow so it enters near-level
        need_x = (self._screen_origin[0] + 0.18 * self.W) / max(self._scale * float(self._cam_right[0]), 1e-3) + 0.5
        arm_x = -max(1.1, need_x)
        arm_slope = 0.20
        arm_y = wy + arm_slope * arm_x
        cuff_x = -0.25
        cuff_y = wy + arm_slope * cuff_x

        # Oval forearm tapering smoothly into a slender wrist (radius +Z, ulna -Z)
        wr_rad, wr_uln = (0.0, wy, 0.048), (0.0, wy - 0.008, -0.048)
        fa_rad, fa_uln = (arm_x, arm_y, 0.058), (arm_x, arm_y - 0.008, -0.058)
        mcp = np.array(_MCP_BASE, np.float64) + (0.0, breathe, 0.0)
        m_orig = ((0.02, wy - 0.002, 0.068), (0.02, wy + 0.005, 0.022),
                  (0.02, wy + 0.001, -0.024), (0.02, wy - 0.008, -0.068))
        bar = mcp[[0, 3]] + (-0.015, -0.006, 0.0)

        # Solid arched palm core (keeps dorsum smooth and seamless)
        pc = np.array([0.245, 0.273 + breathe, -0.002])

        # Right thumb: slender wrist waist -> fleshy thenar eminence along lower palm ->
        # thumb emerges past mid-palm and curves gently forward under the index arch
        t_cmc = (0.145, wy - 0.016, 0.090)
        t_mcp = (0.330, 0.190 + breathe, 0.194)
        t_ip = np.array([0.468, 0.132 + breathe * 0.5, 0.232])
        t_tip = np.array([0.576, 0.102 + breathe * 0.25, 0.222])
        t_pad_a = (0.195, 0.230 + breathe, 0.112)
        t_pad_b = (0.360, 0.229 + breathe, 0.162)

        # Thumb stiletto nail (slightly shorter almond-stiletto matching relaxed thumb)
        td = t_tip - t_ip
        td /= np.linalg.norm(td)
        tn_dors = np.array([0.10, 0.86, 0.50])
        tn_dors -= td * float(np.dot(tn_dors, td))
        tn_dors /= np.linalg.norm(tn_dors)
        tn_dir = td * 0.98 - tn_dors * 0.06
        tn_dir /= np.linalg.norm(tn_dir)

        return dict(
            body_a=np.array([wr_rad, m_orig[0], m_orig[2], t_cmc, t_mcp, wr_uln, m_orig[1], m_orig[3], t_pad_a, t_ip,
                             bar[0]]),
            body_b=np.array([fa_rad, mcp[0], mcp[2], t_mcp, t_ip, fa_uln, mcp[1], mcp[3], t_pad_b, t_tip, bar[1]]),
            # Velvet sleeve ending cleanly left of wrist
            sleeve_a=np.array([(cuff_x, cuff_y, 0.048), (cuff_x, cuff_y - 0.008, -0.048)]),
            sleeve_b=np.array([(arm_x - 0.3, arm_y - 0.06, 0.048), (arm_x - 0.3, arm_y - 0.068, -0.048)]),
            thumb_nail=np.array([t_ip + td * 0.042 + tn_dors * 0.019, t_tip + tn_dors * 0.014 + tn_dir * 0.016,
                                 t_tip + tn_dir * 0.095]),
            thumb_dors=tn_dors, mcp=mcp, palm=np.append(_PALM_AX[:, :2] @ pc[:2], pc[2]),
            # Gold beaded bracelet wrapping in 3D around the slender oval wrist
            bracelet=np.array([-0.10, wy + arm_slope * -0.10 - 0.005, 0.0]))

    def _build_rig(self):
        breathe = _BREATH * math.sin(self.t * 0.7)
        # the static part is (all but) linear in the breath: slide it along its slope
        S = {k: v + breathe * self._stat1[k] for k, v in self._stat0.items()}
        self._pk_body = _pack(S["body_a"], S["body_b"], self._rad_body, extra=_PALM_AX)
        self._pk_sleeve = _pack(S["sleeve_a"], S["sleeve_b"], self._rad_sleeve)
        self._palm, self._br_c = S["palm"], S["bracelet"]

        # 4 articulated 3-phalanx fingers + curved stiletto nails, all four at once
        lf, sl = np.asarray(self.lift, np.float64), np.asarray(self.slide, np.float64)
        b2 = _BENDS[0] + lf * 0.14 + sl * 0.38
        b3 = _BENDS[1] + lf * 0.06 + sl * 0.22
        K = S["mcp"]
        # Compensate gentle breathing so resting tips stay kissed to the lacquer ...
        th1 = self._th1_rest + breathe * 1.4 - lf
        for f in np.nonzero(sl > 1e-4)[0]:
            # ... and keep a scratching tip planted smoothly on the table surface Y=0.006
            th1[f] = _solve_rest_pitch(K[f].astype(np.float32), _L1[f], _L2[f], _L3[f], _LN[f], _SPLAYS[f],
                                       b2[f], b3[f], _BENDS[2, f])
        pitch = np.cumsum([th1, b2, b3, _BENDS[2]], axis=0)        # of the three phalanges and the nail
        c = np.cos(pitch)
        d = np.stack([c * _CS, -np.sin(pitch), c * _SS], axis=-1)   # their directions: (segment, finger, 3)
        P = K + d[0] * _L1[:, None]
        D = P + d[1] * _L2[:, None]
        T = D + d[2] * _L3[:, None]
        N = T + d[3] * _LN[:, None]
        dors = np.cross(_LAT, d[2:])                               # dorsal normals of fingertip and nail
        dors /= np.linalg.norm(dors, axis=-1, keepdims=True)
        dors *= np.where(dors[..., 1:2] < 0, -1.0, 1.0)
        r0 = _R0[:, None]
        n_base = D + d[2] * (0.32 * _L3)[:, None] + dors[0] * (0.42 * r0)
        n_mid = T + dors[0] * (0.32 * r0) + d[3] * (0.14 * _LN)[:, None]
        n_tip = N + dors[0] * (0.04 * r0)

        fin_a = np.stack([K, P, D], axis=1).reshape(12, 3)
        fin_b = np.stack([P, D, T], axis=1).reshape(12, 3)
        nail_a = np.concatenate([np.stack([n_base, n_mid], axis=1).reshape(8, 3), S["thumb_nail"][:2]])
        nail_b = np.concatenate([np.stack([n_mid, n_tip], axis=1).reshape(8, 3), S["thumb_nail"][1:]])
        nail_n = np.concatenate([np.stack([dors[0], dors[1]], axis=1).reshape(8, 3), np.tile(S["thumb_dors"], (2, 1))])
        self._pk_fin = _pack(fin_a, fin_b, self._rad_fin)
        self._pk_nail = _pack(nail_a, nail_b, self._rad_nail, nrm=nail_n)
        self._tips = nail_b[1::2]
        self._moving = (np.concatenate([fin_a, nail_a[:8]]), np.concatenate([fin_b, nail_b[:8]]), *_REACH)
        self._nail_frames(nail_a[0::2], nail_a[1::2], nail_b[1::2], nail_n[0::2], nail_n[1::2])

    def _nail_frames(self, a1, a2, tip, n1, n2):
        """Nail-space frames (one column per nail) for painting the lacquer: segment origins, unit axes,
        dorsal and lateral directions, the cuticle arc and the cuticle-to-tip chord."""
        e1, e2 = a2 - a1, tip - a2
        l1, l2 = np.linalg.norm(e1, axis=1), np.linalg.norm(e2, axis=1)
        e1 /= l1[:, None]
        e2 /= l2[:, None]

        def ortho(n, e):       # dorsal direction, made square to the segment axis
            n = n - e * np.einsum("ij,ij->i", n, e)[:, None]
            return n / np.linalg.norm(n, axis=1)[:, None]

        n1, n2 = ortho(n1, e1), ortho(n2, e2)
        lat = np.cross(n1, e1)
        lat /= np.linalg.norm(lat, axis=1)[:, None]
        s0 = _CUTICLE * l1
        cb = a1 + e1 * s0[:, None]
        ch = tip - cb
        ch /= np.einsum("ij,ij->i", ch, ch)[:, None]
        f32 = np.float32
        self._nf = dict(a1=a1.T.astype(f32), a2=a2.T.astype(f32), e1=e1.T.astype(f32), e2=e2.T.astype(f32),
                        n1=n1.T.astype(f32), n2=n2.T.astype(f32), lat=lat.T.astype(f32), cb=cb.T.astype(f32),
                        ch=ch.T.astype(f32), l1=l1.astype(f32), l2=l2.astype(f32), s0=s0.astype(f32),
                        chl=np.linalg.norm(ch, axis=1).astype(f32),             # 1 / chord length
                        uj=np.einsum("ij,ij->i", a2 - cb, ch).astype(f32),      # u where the two segments join
                        r0=self._nail_rad[0], r1=self._nail_rad[1], r2=self._nail_rad[2])

    def _body(self, P, p2):
        """Arm, palm and thumb: capsule pairs blended in one batch, then the arched palm slab."""
        db, G = _cap_dist(P, p2, self._pk_body)
        pair = _smin(db[0:5], db[5:10], _K_BODY)         # arm, metacarpals 0+1, 2+3, thenar, thumb digits
        plx = G[22]
        plx -= self._palm[0]
        ply = G[23]
        ply -= self._palm[1]
        rz = P[2] - self._palm[2]
        half_z = np.clip((plx + 0.18) * 2.78, 0.0, 1.0)
        half_z *= 0.062
        half_z += 0.068
        arch = rz * 6.5
        arch *= arch
        arch *= 0.018
        ply += arch
        qx = np.abs(plx, out=plx)
        qx -= 0.175
        qy = np.abs(ply, out=ply)
        qy -= 0.020
        qz = np.abs(rz, out=rz)
        qz -= half_z
        inner = np.maximum(qy, qz, out=half_z)
        np.maximum(inner, qx, out=inner)
        np.minimum(inner, 0.0, out=inner)
        np.maximum(qx, 0.0, out=qx)
        np.maximum(qy, 0.0, out=qy)
        np.maximum(qz, 0.0, out=qz)
        qx *= qx
        qy *= qy
        qz *= qz
        qx += qy
        qx += qz
        qx += 1e-10
        d_slab = np.sqrt(qx, out=qx)
        d_slab += inner
        d_slab -= 0.039
        d_meta = _smin(pair[1], pair[2], 0.058)
        _smin(d_meta, d_slab, 0.048, out=d_meta)
        _smin(d_meta, pair[0], 0.062, out=d_meta)
        _smin(d_meta, db[10], 0.045, out=d_meta)         # ... the knuckle bar closes the palm
        d_thumb = _smin(pair[3], pair[4], 0.036)
        return _smin(d_meta, d_thumb, 0.048, out=d_meta)

    def _field(self, P, nails=True, parts=None, split=False):
        """Distance to the nearest surface at the points P (3, M).  Parts are only measured where they
        can matter (bands of world x).  With `parts` (a dict) the per-material distances are kept;
        with `split` the skin and everything worn on it (nails, velvet, gold) come back apart."""
        px = P[0]
        M = px.shape[0]
        p2 = _dot(P, P)
        # Skin.  Deep inside the sleeve the arm can never be the nearest surface: skip it there.
        mb = px < 0.72
        mb &= px > -0.33
        if mb.all():
            d = self._body(P, p2)
        else:
            d = np.full(M, 1e6, np.float32)
            if mb.any():
                d[mb] = self._body(np.compress(mb, P, axis=1), p2[mb])
        mf = px > 0.28
        if mf.any():
            every = bool(mf.all())
            df, _ = _cap_dist(P if every else np.compress(mf, P, axis=1), p2 if every else p2[mf], self._pk_fin)
            fin = _smin(df[0::3], df[1::3], _K_FIN1)
            _smin(fin, df[2::3], _K_FIN2, out=fin)
            fin = fin.min(axis=0)
            if every:
                _smin(d, fin, 0.030, out=d)
            else:
                d[mf] = _smin(d[mf], fin, 0.030)
        if parts is not None:
            parts["skin"] = d
            d = d.copy()
        skin = d
        if split:
            d = np.full(M, 1e6, np.float32)
        # Secondary materials, each in its own band of x
        if nails or parts is not None:
            mn = px > 0.38
            if mn.any():
                every = bool(mn.all())
                dn, _ = _cap_dist(P if every else np.compress(mn, P, axis=1), p2 if every else p2[mn],
                                  self._pk_nail, flat=True)
                dn = _smin(dn[0::2], dn[1::2], 0.008)
                d_nail = dn.min(axis=0)
                if parts is not None:
                    parts["nail"] = d_nail if every else np.full(M, 1e6, np.float32)
                    parts["nail_i"] = dn.argmin(axis=0) if every else np.zeros(M, np.intp)
                    if not every:
                        parts["nail"][mn] = d_nail
                        parts["nail_i"][mn] = dn.argmin(axis=0)
                if nails:
                    if every:
                        np.minimum(d, d_nail, out=d)
                    else:
                        d[mn] = np.minimum(d[mn], d_nail)
        ms = px < -0.05
        if ms.any():
            ds, _ = _cap_dist(np.compress(ms, P, axis=1), p2[ms], self._pk_sleeve)
            d_sl = _smin(ds[0], ds[1], 0.052)
            if parts is not None:
                parts["sleeve"] = np.full(M, 1e6, np.float32)
                parts["sleeve"][ms] = d_sl
            d[ms] = np.minimum(d[ms], d_sl)
        bc = self._br_c
        mg = px > bc[0] - 0.16
        mg &= px < bc[0] + 0.16
        if mg.any():
            lx = px[mg] - bc[0]
            ly = P[1, mg] - bc[1]
            lz = P[2, mg] - bc[2]
            lx_p = lx * 0.98 + ly * 0.20
            ly_p = -lx * 0.20 + ly * 0.98
            ry, rz = 0.064, 0.110
            ang = np.arctan2(ly_p, lz)
            lx_t = lx_p - 0.010 * np.cos(ang) + 0.005 * np.sin(ang * 2.0 + self.t * 0.5)
            r_ov = np.hypot(ly_p / ry, lz / rz)
            d_ring = (r_ov - 1.0) * 0.082
            bead_r = 0.0155 * (0.82 + 0.18 * np.cos(14.0 * ang))
            d_gd = np.hypot(lx_t, d_ring) - bead_r
            if parts is not None:
                parts["gold"] = np.full(M, 1e6, np.float32)
                parts["gold"][mg] = d_gd
            d[mg] = np.minimum(d[mg], d_gd)
        return (skin, d) if split else d

    # -------------------------------------------------------------- render
    def _stamp(self, zf, zb, layers, A, B, ra, rb):
        """Grow the per-pixel depth bounds (front zf, back zb) by the capsules A-B (n, 3) with padded
        radii ra, rb, each into its own layer.  All are rasterised at once, in windows of one common
        size, so call it with capsules of similar extent."""
        H, W = self.H, self.W
        scale = self._scale
        A, B = ((P - self._target) @ self._view for P in (A, B))       # screen right, down, depth
        A[:, :2] = A[:, :2] * scale + self._screen_origin
        B[:, :2] = B[:, :2] * scale + self._screen_origin
        reach = np.maximum(ra, rb) * scale + 1.5
        lo = np.floor(np.minimum(A[:, :2], B[:, :2]) - reach[:, None]).astype(np.intp)
        hi = np.floor(np.maximum(A[:, :2], B[:, :2]) + reach[:, None]).astype(np.intp) + 2
        ww, hh = min(W, int((hi[:, 0] - lo[:, 0]).max())), min(H, int((hi[:, 1] - lo[:, 1]).max()))
        x0, y0 = np.clip(lo[:, 0], 0, W - ww), np.clip(lo[:, 1], 0, H - hh)
        px = (x0[:, None, None] + (np.arange(ww) + 0.5)) - A[:, 0, None, None]
        py = (y0[:, None, None] + (np.arange(hh) + 0.5)[:, None]) - A[:, 1, None, None]
        bx, by, bz = ((B[:, k] - A[:, k])[:, None, None] for k in range(3))
        h = np.clip((px * bx + py * by) / (bx * bx + by * by + 1e-6), 0.0, 1.0)
        d2 = (px - bx * h) ** 2 + (py - by * h) ** 2
        rw = ra[:, None, None] + (rb - ra)[:, None, None] * h
        hit = d2 <= (rw * scale + 1.0) ** 2
        zc = A[:, 2, None, None] + bz * h
        hz = np.sqrt(np.maximum(rw * rw - d2 * (1.0 / (scale * scale)), 0.0)) + 0.015
        front = np.where(hit, zc + hz, -1e9).astype(np.float32)
        rear = np.where(hit, zc - hz, 1e9).astype(np.float32)
        for i, layer in enumerate(layers):
            win = (layer, slice(y0[i], y0[i] + hh), slice(x0[i], x0[i] + ww))
            np.maximum(zf[win], front[i], out=zf[win])
            np.minimum(zb[win], rear[i], out=zb[win])

    def draw_pixels(self, mode):
        H, W = self.H, self.W
        t = self.t
        img = self.image()
        img[:] = self._back
        for win, disc, ph, sp in self.bokeh:
            img[win] += disc * (0.75 + 0.25 * math.sin(t * sp + ph))

        self._build_rig()
        self._env_now(t)

        # Tight projected capsule envelopes -> per-pixel ray depth bounds, one layer per finger
        zf, zb = self._zf, self._zb
        zf[1:] = -1e9
        zb[1:] = 1e9
        self._stamp(zf, zb, _LAYER, *self._moving)
        ys, xs = np.nonzero(zf.max(axis=0) > -1e8)
        if len(xs):
            self._trace(img, ys, xs, zf[:, ys, xs], zb[:, ys, xs], t, mode)

        # Where a nail lands, its tip and the tip's mirror image meet in a small bloom on the lacquer,
        # tinted by the polish: it swells over two frames and is gone in under half a second, low and
        # soft enough to be a kiss of light in a dark room, never a flash.
        if self.glints:
            m = NAILS[self.variant_name]
            tint = _rgb(m.get("metal", m.get("tip", m["base"])))
            tint = 0.55 * np.array([1.0, 0.96, 0.90], np.float32) + (0.45 / float(tint.max())) * tint
            q = float(np.clip(self._scale / 90.0, 0.6, 2.4))
        for gx, gy, g0, s in self.glints:
            age = t - g0
            k = s * min(1.0, 0.4 + age / 0.07) * max(0.0, 1.0 - age / 0.45) ** 2
            a = (1.1 + 1.5 * k) * q
            b = 0.5 * a + 0.3                               # the table is seen at a slant
            x0, x1 = max(0, int(gx - 2.6 * a)), min(W, int(gx + 2.6 * a) + 2)
            y0, y1 = max(0, int(gy - 2.6 * b)), min(H, int(gy + 2.6 * b) + 2)
            if k < 0.01 or x0 >= x1 or y0 >= y1:
                continue
            dx = (self.xx[y0:y1, x0:x1] + (0.5 - gx)) * (1.0 / a)
            dy = (self.yy[y0:y1, x0:x1] + (0.5 - gy)) * (1.0 / b)
            img[y0:y1, x0:x1] += (self.GLINT * k * np.exp(-(dx * dx + dy * dy)))[..., None] * tint
        if self.debug == "env":          # the room baked for the nails, tone mapped, in the corner
            E = (1.0 - np.exp(-0.5 * self._env))[::-1][:H, :W]
            img[:E.shape[0], :E.shape[1]] = E
        return img

    def _trace(self, img, ys, xs, F, B, t, mode):
        """March the envelope pixels, shade what they find and composite it (with its reflection).
        F, B (layers, M) are the front and back depth bounds of every layer along each pixel's ray."""
        scale = self._scale
        pix = 1.0 / max(scale, 1e-3)                    # world size of one pixel
        M = len(xs)
        zf, zb = F.max(axis=0), B.min(axis=0)
        # Where a finger hovers in front of another or of the hand, their layers leave empty space
        # in between.  Find the back of the nearest connected stack of layers and the front of the
        # next one below it: a ray reaching the first may jump straight to the second.
        gap_a = np.full(M, 1e9, np.float32)             # both as distances marched from the start
        gap_b = np.zeros(M, np.float32)
        many = np.nonzero((F > -1e8).sum(axis=0) > 1)[0]
        if len(many):
            Fm, Bm = F[:, many], B[:, many]
            end = np.take_along_axis(Bm, Fm.argmax(axis=0)[None], axis=0)[0]
            for _ in range(3):                          # layers reaching above the stack's back join it
                end = np.minimum(end, np.where(Fm >= end, Bm, 1e9).min(axis=0))
            nxt = np.where(Fm < end, Fm, -1e9).max(axis=0)
            apart = nxt > -1e8
            gap_a[many[apart]] = (zf[many] - end)[apart]
            gap_b[many[apart]] = (zf[many] - nxt)[apart]
        scr = np.stack([(xs + (0.5 - self._screen_origin[0])) * pix,
                        (ys + (0.5 - self._screen_origin[1])) * pix, zf]).astype(np.float32)
        ro = _mm(self._view, scr)
        ro += self._target[:, None]
        back = -self._cam_fwd[:, None]                  # rays run away from the viewer (orthographic)
        t_max = np.maximum(zf - zb, 0.05)

        # Sphere tracing.  A ray "hits" within eps of a surface; every step gets a sub-pixel head start
        # (nothing that thin is visible), which stops rays crawling along silhouettes.  A distance that
        # starts growing again means the ray just slid past an edge: that closest pass is kept and, if
        # it came within a pixel, shaded as a partly covered sample (see graze).  Skin and what is worn on it are
        # watched apart: the rim of a nail (or a bead) passes right in front of the skin beneath it,
        # so the distance to the nearest of the two never grows and the pass would go unseen.
        eps = max(0.0006, 0.14 * pix)
        head = self.HEAD[0] * pix
        r_out = eps + self.AA * pix
        idx = np.arange(M)
        tc = np.zeros(M, np.float32)
        tm, ga, gb = t_max, gap_a, gap_b
        dp = tp = None
        # The two closest passes so far of either group (skin, worn; slot 0 the closer): distance and where
        # on the ray.  Two slots, because a ray in the crease between two fingers skims the edge of one and
        # then the next, often at almost the same distance: with one slot the two take turns as the hand
        # breathes and the pixel blinks between them.  Kept apart, both are painted, far one first.  A
        # pass only counts as a new edge if the ray drew well away from the group since its last one
        # (rise: the farthest it got since, per live ray); otherwise it is the same edge seen again,
        # which must not be painted twice (a ray running along a finger dips towards it more than once).
        gd = np.full((2, 2, M), 1e6, np.float32)
        gt = np.zeros((2, 2, M), np.float32)
        rise = np.full((2, M), 1e6, np.float32)
        far = 2.0 * r_out
        hit_i, hit_t, hit_d = [], [], []
        ht = np.full(M, 1e6, np.float32)                # where each ray lands, if it does
        jn_p, jn_i, jn_t = [], [], []                   # hits to look at again: place in the list, ray, where
        n_hit = 0

        def graze(k, mask, dist, where):
            gi = idx[mask]
            dv, wv = dist[mask], where[mask]
            # seen again: it belongs to the slot whose sighting lies nearest along the ray
            again = rise[k, mask] < far
            again &= np.abs(wv - gt[k, 0, gi]) <= np.abs(wv - gt[k, 1, gi])
            rise[k, mask] = 0.0
            top = dv < gd[k, 0, gi]                     # a new closest pass ...
            g = gi[top & ~again]                        # ... moves a different one down a slot
            gd[k, 1, g] = gd[k, 0, g]
            gt[k, 1, g] = gt[k, 0, g]
            g = gi[top]
            gd[k, 0, g] = dv[top]
            gt[k, 0, g] = wv[top]
            second = dv < gd[k, 1, gi]
            second &= ~top
            second &= ~again
            g = gi[second]
            gd[k, 1, g] = dv[second]
            gt[k, 1, g] = wv[second]

        for step in range(self._steps):
            P = np.take(ro, idx, axis=1) if step else ro.copy()
            P += back * tc
            dk = self._field(P, split=True)
            d = np.minimum(*dk)
            hit = d < eps
            if step:
                for k in (0, 1):
                    slid = dk[k] > dkp[k]
                    slid &= dkp[k] < r_out
                    if slid.any():
                        graze(k, slid, dkp[k], tp)
            for k in (0, 1):
                np.maximum(rise[k], dk[k], out=rise[k])
            if hit.any():
                hit_i.append(idx[hit])
                hit_t.append(tc[hit] + d[hit])          # one last step lands on the surface
                hit_d.append(d[hit])
                ht[hit_i[-1]] = hit_t[-1]
                if step and self.JUNCTION:
                    # A stride that ends inside a surface where skin and something worn on it meet has
                    # skipped the question of which of the two it met first; and on a nail every
                    # fraction of a pixel of depth is a different reflection.  Mark those for a
                    # second look at where they crossed the surface.
                    jn = hit & (d < 0.0)
                    jn &= dk[1] < self.JUNCTION * pix
                    jn &= (dk[0] < self.JUNCTION * pix) | (P[0] > 0.38)
                    jn &= tc - tp < dp + (self.HEAD[2] + 0.5) * pix     # (not after a jump across a gap)
                    if jn.any():
                        jn_p.append(n_hit + np.nonzero(jn[hit])[0])
                        jn_i.append(idx[jn])
                        jn_t.append(tp[jn] + (tc[jn] - tp[jn]) * dp[jn] / (dp[jn] - d[jn]))
                n_hit += len(hit_i[-1])
            tn = tc + d
            tn += head
            jump = tn > ga
            jump &= tn < gb
            if jump.any():
                np.copyto(tn, gb, where=jump)
            alive = tn < tm
            alive &= ~hit
            gone = ~alive
            gone &= ~hit
            gone &= d < r_out                           # left the envelope right after a close pass
            if gone.any():
                for k in (0, 1):
                    graze(k, gone & (dk[k] < r_out), dk[k], tc)
            idx = idx[alive]
            if idx.size == 0:
                break
            d_before = dp[alive] if step else t_max
            dp, tp, tc, tm, ga, gb = d[alive], tc[alive], tn[alive], tm[alive], ga[alive], gb[alive]
            dkp = (dk[0][alive], dk[1][alive])
            rise = rise[:, alive]
            head = min(head + self.HEAD[1] * pix, self.HEAD[2] * pix)    # stragglers only skim: let them stride
        else:
            # Out of steps.  What is left is sinking into a crease between two surfaces (call it a hit:
            # the bottom is right there) or still skimming an edge (a near miss like any other).
            sunk = dp < 2.5 * pix
            sunk &= dp < d_before
            if sunk.any():
                hit_i.append(idx[sunk])
                hit_t.append(tp[sunk] + dp[sunk])
                hit_d.append(np.zeros(int(sunk.sum()), np.float32))
                ht[hit_i[-1]] = hit_t[-1]
                n_hit += len(hit_i[-1])
            crawl = ~sunk
            crawl &= dp < r_out
            if crawl.any():
                for k in (0, 1):
                    graze(k, crawl & (dkp[k] < r_out), dkp[k], tp)

        hit_t, hit_d = (np.concatenate(v) if v else np.zeros(0, np.float32) for v in (hit_t, hit_d))
        if jn_i:
            # the second look: one sample where the stride crossed the surface, then the last step again
            jn_p, jn_i, jn_t = (np.concatenate(v) for v in (jn_p, jn_i, jn_t))
            P = np.take(ro, jn_i, axis=1)
            P += back * jn_t
            dj = self._field(P)
            better = np.abs(dj) < -hit_d[jn_p]
            jn_p, jn_i, dj = jn_p[better], jn_i[better], dj[better]
            hit_t[jn_p] = jn_t[better] + dj
            hit_d[jn_p] = dj
            ht[jn_i] = hit_t[jn_p]
        gk, gs, g_i = np.nonzero(gd < r_out)
        if n_hit + len(g_i) == 0:
            return
        # A ray can slide past several edges (a nail's rim in front of the finger's own outline, one
        # finger's edge in front of the next): its passes are painted far to near.  Sort them by ray and
        # by distance along it (on a tie the worn one goes on top), number them within their ray, and
        # paint in rounds of one pass per pixel: first every ray's farthest, then the next ...
        g_t = gt[gk, gs, g_i]
        order = np.lexsort((gk, -g_t, g_i))
        gk, gs, g_i, g_t = gk[order], gs[order], g_i[order], g_t[order]
        start = np.flatnonzero(np.r_[True, g_i[1:] != g_i[:-1]])
        rank = np.arange(len(g_i)) - np.repeat(start, np.diff(np.r_[start, len(g_i)]))
        order = np.argsort(rank, kind="stable")
        gk, gs, g_i, g_t, rank = gk[order], gs[order], g_i[order], g_t[order], rank[order]
        rounds = n_hit + np.searchsorted(rank, np.arange((rank[-1] + 2) if len(rank) else 1))
        s_i = np.concatenate(hit_i + [g_i])
        s_t = np.concatenate([hit_t, g_t])
        P = np.take(ro, s_i, axis=1)
        P += back * s_t
        col = self._shade(P, t, pix, np.concatenate([hit_d, np.zeros(len(g_i), np.float32)]))
        if self.debug == "alpha":
            col[:] = 1.0

        sy, sx = ys[s_i], xs[s_i]
        cov = np.ones(len(s_i), np.float32)             # a hit fills its pixel, a near miss part of it
        cov[n_hit:] = np.clip((r_out - gd[gk, gs, g_i]) * (1.0 / (r_out - eps)), 0.0, 1.0)
        # ... unless the ray lands right behind the pass: where a nail grows out of its fold, rim and
        # skin are one crease, not an edge in front of a surface.  Fade such passes in with the gap.
        cov[n_hit:] *= np.clip((ht[g_i] - s_t[n_hit:]) * (1.0 / (self.SEAM * pix)), 0.0, 1.0)
        self._contact_shadows(img)
        self._mirror(img, sy, sx, P[1], col, cov, mode)
        img[sy[:n_hit], sx[:n_hit]] = col[:n_hit]
        for a, b in zip(rounds[:-1], rounds[1:]):
            if a < b:
                # near misses: blend the edge over whatever lies behind it
                py, px = sy[a:b], sx[a:b]
                under = img[py, px]
                img[py, px] = under + (col[a:b] - under) * cov[a:b, None]

    def _contact_shadows(self, img):
        """A soft dark pool on the lacquer under every nail tip: wide and faint while the finger is
        up, tight and dark as it lands (drawn before the hand and its mirror image)."""
        H, W = self.H, self.W
        scale = self._scale
        L = self._light
        for tip in self._tips:
            h = max(float(tip[1]) - 0.006, 0.0)
            k = 0.62 * math.exp(-h / 0.07)
            if k < 0.02:
                continue
            # where the key light's shadow of the tip falls on the table
            c = self._project(np.array([tip[0] - L[0] / L[1] * h, 0.0, tip[2] - L[2] / L[1] * h], np.float32))
            a = (0.016 + 0.55 * h) * scale + 0.8
            b = a * 0.45 + 0.4                              # the table is seen at a slant
            x0, x1 = max(0, int(c[0] - 2.4 * a)), min(W, int(c[0] + 2.4 * a) + 2)
            y0, y1 = max(self.table_back, int(c[1] - 2.4 * b)), min(H, int(c[1] + 2.4 * b) + 2)
            if x0 >= x1 or y0 >= y1:
                continue
            dx = (self.xx[y0:y1, x0:x1] + (0.5 - c[0])) * (1.0 / a)
            dy = (self.yy[y0:y1, x0:x1] + (0.5 - c[1])) * (1.0 / b)
            img[y0:y1, x0:x1] *= 1.0 - k * np.exp(-(dx * dx + dy * dy))[..., None]

    def _mirror(self, img, sy, sx, wy, col, cov, mode):
        """The hand mirrored in the lacquer (3D: every sample drops by twice its height): crisp
        and bright where a nail touches its own image, softer and fainter with height, and dimming
        what the table showed there before.  cov is how much of its pixel each sample covers."""
        H, W = self.H, self.W
        up = np.maximum(wy, 0.0)
        ryf = sy - up * (2.0 * float(self._cam_down[1]) * self._scale)
        r0 = np.floor(ryf)
        ok = np.nonzero((wy > -0.01) & (r0 >= self.table_back) & (r0 < H - 1))[0]
        if not len(ok):
            return
        fr = (ryf - r0)[ok]
        r0, rx, up, cov = r0[ok].astype(np.intp), sx[ok], up[ok], cov[ok]
        rad = int(np.clip(round(self._scale / 110.0), 1, 3))
        y0, y1 = max(self.table_back, int(r0.min()) - 2 * rad - 1), min(H, int(r0.max()) + 2 * rad + 3)
        x0, x1 = max(0, int(rx.min()) - 2 * rad - 1), min(W, int(rx.max()) + 2 * rad + 2)
        h, w = y1 - y0, x1 - x0
        near = np.clip(1.0 - up * 10.0, 0.0, 1.0)           # 1 at the table, 0 from a tenth of a unit up
        near *= near
        fade = np.clip(1.0 - up * (1.0 / 0.48), 0.0, 1.0) ** 1.35
        # A sample's image falls between two rows (share it out, or a tip's reflection would hop from
        # row to row as the hand breathes), and several pixels of a foreshortened nail land in one
        # cell (average them).  Channels: colour, coverage, nearness.
        cell = (r0 - y0) * w + (rx - x0)
        cell = np.concatenate([cell, cell + w])
        wt = np.concatenate([cov * (1.0 - fr), cov * fr])
        feat = np.concatenate([col[ok] * (fade * (0.37 + 0.17 * near))[:, None], fade[:, None], near[:, None]], axis=1)
        feat = np.concatenate([feat, feat]) * wt[:, None]
        sharp = np.stack([np.bincount(cell, weights=feat[:, k], minlength=h * w) for k in range(5)], axis=-1)
        sharp /= np.maximum(np.bincount(cell, weights=wt, minlength=h * w), 1.0)[:, None]
        sharp = sharp.reshape(h, w, 5).astype(np.float32)
        near = sharp[..., 4:]
        soft = _blur(sharp[..., :4], rad)
        soft += (sharp[..., :4] - soft) * near
        win = img[y0:y1, x0:x1]
        win *= 1.0 - 0.35 * soft[..., 3:]
        if mode == "ascii":
            # Glyphs start just above this level: away from the contact points the mirror image
            # should stay a smooth tint of the background, not a patch of dots.
            room = np.maximum(0.12 - win.max(axis=-1, keepdims=True), 0.0) + 0.6 * near
            soft[..., :3] *= np.minimum(1.0, room / (soft[..., :3].max(axis=-1, keepdims=True) + 1e-6))
        win += soft[..., :3]

    # -------------------------------------------------------------- shading
    def _shade(self, P, t, pix, d_stop):
        """Colours of the surface samples P (3, n); d_stop is the distance at which each ray stopped
        one step before P (0 where unknown)."""
        n = P.shape[1]
        parts = {}
        self._field(P, parts=parts)
        skin = parts["skin"]
        # Skin, velvet and gold meet along creases: weigh the three by how near each one is, so a
        # sample on a border is a blend instead of a coin toss (rows: skin, sleeve, gold).
        solid = skin
        for key in ("sleeve", "gold"):
            if key in parts:
                solid = np.minimum(solid, parts[key])
        wm = np.zeros((3, n), np.float32)
        for i, key in enumerate(("skin", "sleeve", "gold")):
            if key in parts:
                wm[i] = np.clip(1.0 - (parts[key] - solid) * (1.0 / pix), 0.0, 1.0)
        wm /= wm.sum(axis=0)

        # Lacquer: painted in nail space on every sample close to a nail plate
        w_nail = np.zeros(n, np.float32)
        tipness = np.zeros(n, np.float32)
        cuticle = np.zeros(n, np.float32)
        nl, near = None, ()
        if "nail" in parts:
            d_nail = parts["nail"]
            tipness = np.clip(1.0 - d_nail * (1.0 / 0.10), 0.0, 1.0)
            near = np.nonzero(d_nail < 0.03)[0]
            if len(near):
                # A ray stops within a fraction of a pixel of the surface - on the steep far side of
                # a nail that is a visible step across it, different every frame.  The stop distance
                # and the distance here give the slope along the ray: slide the sample onto the
                # surface (secant step) before reading its place on the nail.
                d0, d1 = d_stop[near], np.minimum(solid, d_nail)[near]
                gap = d0 - d1
                ok = np.abs(gap) > 0.25 * np.abs(d0) + 1e-7
                slip = np.clip(np.where(ok, d1 * d0 / np.where(ok, gap, 1.0), 0.0), -pix, pix)
                Pn = np.take(P, near, axis=1) - self._cam_fwd[:, None] * slip
                nl = self._nail_space(Pn, parts["nail_i"][near], skin[near], d_nail[near], pix)
                w_nail[near] = nl["w"]
                cuticle[near] = nl["fold"]

        # Normals of everything but the nails: forward differences of the nail-less field, one batch
        fd = np.nonzero(w_nail < 0.999)[0]
        N = np.zeros((3, n), np.float32)
        ao = np.ones(n, np.float32)
        if len(fd):
            e = max(0.0025, 0.50 * pix)
            Pq = np.take(P, fd, axis=1)
            m = len(fd)
            Pe = np.tile(Pq, 3)
            Pe[0, :m] += e
            Pe[1, m:2 * m] += e
            Pe[2, 2 * m:] += e
            g = self._field(Pe, nails=False).reshape(3, m)
            g -= solid[fd]
            g /= np.sqrt(_dot(g, g) + 1e-12)
            N[:, fd] = g
            # ambient occlusion (skin and velvet): how open the field is a little way above the surface
            soft = np.nonzero(wm[2, fd] < 1.0)[0]
            if len(soft):
                occ = self._field(np.take(Pq, soft, axis=1) + np.take(g, soft, axis=1) * 0.048, nails=False)
                ao[fd[soft]] = 0.46 + 0.54 * np.clip(occ * (1.0 / 0.048), 0.0, 1.0)

        out = self._shade_solid(P, N, wm, ao, tipness, cuticle)
        if nl is not None:
            sel = nl["w"] > 0.0
            near = near[sel]
            if len(near):
                ncol = self._shade_nail(nl, sel, t, pix)
                out[near] += (ncol - out[near]) * nl["w"][sel][:, None]
        if self.debug:
            out = self._debug_view(out, N, wm, ao, nl, near)
        return np.clip(out, 0.0, 1.6, out=out)

    def _debug_view(self, out, N, wm, ao, nl, near):
        """Diagnostic colours instead of the shaded ones (set self.debug to pick a pass)."""
        view = self.debug
        Nc = self._cam @ N
        if nl is not None and len(near):
            sel = nl["w"] > 0.0
            w = nl["w"][sel]
            Nc[:, near] += (self._nail_normal(nl, sel, nl["v"][sel]) - Nc[:, near]) * w
        if view == "normal":
            return (0.5 + 0.5 * Nc).T.copy()
        if view == "light":
            ndl = self._light_cam @ Nc
            return np.where(ndl[:, None] < 0, np.float32([0.3, 0.0, 0.0]), ndl[:, None] * np.ones(3, np.float32))
        if view == "ao":
            return np.repeat(ao[:, None], 3, axis=1)
        if view in ("mat", "uv"):
            pal = np.array([[0.85, 0.66, 0.56], [0.4, 0.1, 0.5], [0.9, 0.8, 0.2]], np.float32)
            c = wm.T @ pal if view == "mat" else np.full((wm.shape[1], 3), 0.15, np.float32)
            if nl is not None and len(near):
                paint = (np.array([0.9, 0.1, 0.2], np.float32) if view == "mat" else
                         np.stack([nl["u"][sel], (nl["u"][sel] * 10.0) % 1.0, nl["v"][sel] * 0.5 + 0.5], axis=1))
                c[near] += (paint - c[near]) * w[:, None]
            return c
        return out

    def _nail_space(self, P, fi, skin, d_nail, pix):
        """Nail coordinates of the samples P (3, m) lying near nail fi: u along (cuticle 0 .. tip 1),
        v across (-1 .. 1), the frame of a smooth lacquer normal and the paint coverage w (anti-aliased
        outline)."""
        nf = self._nf
        rel = P - nf["a1"][:, fi]
        s1 = _dot(rel, nf["e1"][:, fi])
        x = _dot(rel, nf["lat"][:, fi])
        y1 = _dot(rel, nf["n1"][:, fi])
        rel = P - nf["a2"][:, fi]
        s2 = _dot(rel, nf["e2"][:, fi])
        y2 = _dot(rel, nf["n2"][:, fi])
        l1, l2, r0, r1, r2 = nf["l1"][fi], nf["l2"][fi], nf["r0"][fi], nf["r1"][fi], nf["r2"][fi]
        # top view: two tapered strokes; the first one starts at the cuticle arc
        c1 = np.clip(s1, nf["s0"][fi], l1)
        ra = r0 + (r1 - r0) * (c1 / l1)
        t1 = np.hypot(x, s1 - c1) - ra
        c2 = np.clip(s2, 0.0, l2)
        rb = r1 + (r2 - r1) * (c2 / l2)
        t2 = np.hypot(x, s2 - c2) - rb
        second = t2 < t1
        top = np.where(second, t2, t1)
        r = np.where(second, rb, ra)
        y = np.where(second, y2, y1)
        u = np.clip(_dot(P - nf["cb"][:, fi], nf["ch"][:, fi]), 0.0, 1.0)
        plate = np.clip((skin - d_nail) / pix, 0.0, 1.0)
        # v runs -1 .. 1 across the top.  At a rim a ray either stops on the top edge or slips past it
        # onto the underside, a pixel deeper - a coin toss from frame to frame, so both must read the
        # same place: a sample under an edge is that edge (v = +-1), not a fold back onto the top.
        v = np.minimum(np.abs(x) / r, 1.0)
        v += (1.0 - v) * _sstep(0.0, -0.35, y / r)
        v = np.copysign(v, x)
        # coverage: inside the outline, and on the dorsal side unless the plate itself was hit
        foot = pix * 1.2
        w = np.clip(0.7 - top / foot, 0.0, 1.0)             # (a quarter pixel generous: thin nails stay bold)
        dorsal = np.clip((y + 0.30 * r) / (0.12 * r), 0.0, 1.0)
        w *= np.maximum(dorsal, plate)
        w = np.maximum(w, plate * (top < foot))
        # C-curve normal, kept in camera space: a circular arc across the plate, a gentle arch along it
        k = _sstep(-0.22, 0.34, u - nf["uj"][fi])
        cam = self._cam
        nd = cam @ (nf["n1"][:, fi] + (nf["n2"][:, fi] - nf["n1"][:, fi]) * k)
        ax = cam @ ((nf["e1"][:, fi] + (nf["e2"][:, fi] - nf["e1"][:, fi]) * k) * (0.16 * u - 0.06))
        fold = np.exp(-(np.maximum(top, 0.0) / max(0.0045, 0.75 * pix)) ** 2) * dorsal * (1.0 - w)
        return dict(w=w, u=u, v=v, top=top, r=r, fi=fi, lat=cam @ nf["lat"][:, fi], nd=nd, ax=ax, fold=fold)

    @staticmethod
    def _nail_normal(nl, sel, v):
        """Camera-space lacquer normal (right, up, towards the viewer) at the across-coordinate v."""
        cv = _CURVE * v
        N = nl["lat"][:, sel] * cv + nl["nd"][:, sel] * np.sqrt(1.0 - cv * cv) + nl["ax"][:, sel]
        N /= np.sqrt(_dot(N, N) + 1e-12)
        np.maximum(N[2], 0.16, out=N[2])                # a plate edge curling out of sight still faces us a little
        N /= np.sqrt(_dot(N, N))
        return N

    def _shade_solid(self, P, N, wm, ao, tipness, cuticle):
        """Skin, velvet and gold, blended by the material weights wm (3, n)."""
        n = P.shape[1]
        L, Hf, F = self._light, self._half, self._cam_fwd
        nx, ny, nz = N
        ndl_raw = L[0] * nx + L[1] * ny + L[2] * nz
        ndl = np.clip(ndl_raw, 0.0, 1.0)
        ndh = np.clip(Hf[0] * nx + Hf[1] * ny + Hf[2] * nz, 0.0, 1.0)
        ndv = np.clip(F[0] * nx + F[1] * ny + F[2] * nz, 0.0, 1.0)
        rim = np.clip(1.0 - ndv, 0.0, 1.0)
        fill = np.clip(-ny * 0.35 + 0.5, 0.0, 1.0)

        out = np.zeros((n, 3), np.float32)

        # Skin.  Light wraps past the terminator, further in red than in green and blue (blood under
        # the surface) and furthest in the thin fingertips; occlusion darkens towards red-brown, not
        # grey; the lacquer bounces the key light back up at whatever hovers over it; and fingertips
        # are flushed and a little translucent.
        sk = np.nonzero(wm[0] > 0.0)[0]
        if len(sk):
            a = ao[sk]
            tip = tipness[sk]
            wrap = _SKIN_WRAP[0] + (_SKIN_WRAP[1] - _SKIN_WRAP[0]) * tip[:, None]
            dif = np.clip((ndl_raw[sk, None] + wrap) / (1.0 + wrap), 0.0, 1.0)
            occ = a[:, None] ** _OCC_TINT
            bounce = np.clip(0.30 - 0.9 * ny[sk], 0.0, 1.0) * np.exp(P[1, sk] * (-1.0 / 0.10))
            flesh = SKIN * (1.0 + (tip * tip)[:, None] * _FLUSH)
            glow = np.minimum(rim[sk], 0.72) ** 1.6 * a + 0.25 * tip * np.exp(-(ndl_raw[sk] * 3.0) ** 2)
            c = (flesh * (0.25 * occ + 0.77 * dif * (0.38 + 0.62 * occ) + 0.06 * fill[sk, None]
                          + bounce[:, None] * _BOUNCE)
                 + SKIN_SSS * glow[:, None]
                 + (0.07 * ndh[sk] ** 28 * a)[:, None])
            # the fold of skin hugging the nail: a thin, warm shadow line
            c *= 1.0 - cuticle[sk, None] * np.array([0.16, 0.30, 0.30], np.float32)
            out[sk] = c * wm[0, sk, None]

        sl = np.nonzero(wm[1] > 0.0)[0]
        if len(sl):
            a = ao[sl, None]
            c = (SLEEVE * (0.32 * a + 0.62 * ndl[sl, None])
                 + np.array([0.26, 0.12, 0.32], np.float32) * (rim[sl, None] ** 2.8) * 0.65)
            out[sl] += c * wm[1, sl, None]

        gd = np.nonzero(wm[2] > 0.0)[0]
        if len(gd):
            c = GOLD * (0.30 + 0.72 * ndl[gd, None]) + 0.95 * (ndh[gd, None] ** 36)
            out[gd] += c * wm[2, gd, None]
        return out

    def _shade_nail(self, nl, sel, t, pix):
        """Lacquer colour of the nail samples selected by `sel`."""
        m = NAILS[self.variant_name]
        nf = self._nf
        u, v, fi, r = nl["u"][sel], nl["v"][sel], nl["fi"][sel], nl["r"][sel]
        n = len(u)
        # How much of the plate's width one pixel spans (more where the plate rolls away from the
        # eye).  A pixel wider than the nail sees its whole arc at once: there the sample settles
        # on the middle of the plate, or thin tips would flicker with every sub-pixel shift.
        N = self._nail_normal(nl, sel, v)
        lat = nl["lat"][:, sel]
        slope = lat[2] / N[2]
        dv = np.hypot(lat[0] - slope * N[0], lat[1] - slope * N[1]) * (pix / r)
        v = v * np.clip(self.FIT[0] - self.FIT[1] * dv, 0.0, 1.0)
        N = self._nail_normal(nl, sel, v)
        uj = nf["uj"][fi]
        free = _sstep(-0.06, 0.10, u - uj)              # 0 on the nail bed, 1 on the free edge

        # --- the colour coat
        base = np.empty((n, 3), np.float32)
        base[:] = _rgb(m["base"])
        s_len = u / nf["chl"][fi]                       # world distance from the cuticle centre
        if "tip" in m:                                  # french manicure: a deep smile line, anti-aliased
            smile = uj + 0.07 - 0.26 * v * v
            k = np.clip(0.5 + (u - smile) / (1.3 * pix * nf["chl"][fi]), 0.0, 1.0)
            base += (_rgb(m["tip"]) - base) * k[:, None]
            free = free * (1.0 - k)
        if m.get("sheer"):                              # lunula: the pale half moon at the root
            moon = np.hypot(s_len + 0.45 * r, v * r) - 0.98 * r
            k = np.clip(0.5 - moon / (1.3 * pix), 0.0, 1.0) * (0.42 * m["sheer"])
            base += (np.array([1.0, 0.96, 0.94], np.float32) - base) * k[:, None]
        base *= (0.95 + 0.07 * u + 0.05 * free)[:, None]        # a touch lighter towards the free edge
        hue = 0.0
        if "hue" in m:      # thin-film colours: they turn with the viewing angle, and breathe a little
            kz, kx, ku = m.get("turn", (0.55, 0.18, 0.14))
            turn = kz * (1.0 - N[2]) + kx * N[0] + ku * u + (m["hue"] + 0.09 * math.sin(0.045 * t))
            hue = 0.5 + 0.5 * np.cos(6.2832 * (turn[:, None] + _RAINBOW))
        if m.get("pearl"):
            base *= 1.0 - 0.34 * m["pearl"] * (1.0 - hue)

        # --- light on it: wrapped key, sky/table ambient, the side walls and the cuticle in soft shade
        ndl = self._light_cam @ N
        wrap = np.clip((ndl + 0.35) * (1.0 / 1.35), 0.0, 1.0)
        lit = m["amb"] * (0.86 + 0.20 * (self._up_cam @ N)) + m["kd"] * wrap
        lit *= 1.0 - 0.16 * np.abs(v) ** 3
        lit *= 1.0 - 0.20 * np.exp(-(np.maximum(s_len + r, 0.0) / (0.5 * r)) ** 2)
        body = base * lit[:, None]

        # --- the room mirrored in the top coat.  It turns by many degrees across one pixel of a
        # curved nail: average a tent of normals over the pixel's own width so highlights slide
        # instead of sparkling, and fade to one look-up in a blurred copy of the room where the
        # pixel spans most of the plate.
        spread = np.minimum(dv, 1.5)
        refl = np.zeros((n, 3), np.float32)
        env = np.zeros((n, 3), np.float32)
        fbar = np.zeros(n, np.float32)
        for k, wk in ((-0.66, 1 / 9), (-0.33, 2 / 9), (0.0, 3 / 9), (0.33, 2 / 9), (0.66, 1 / 9)):
            nc = N if k == 0.0 else self._nail_normal(nl, sel, np.clip(v + k * spread, -1.0, 1.0))
            e = self._env_at(self._env, nc[0], nc[1])
            e *= wk
            fres = m["f0"] + (1.0 - m["f0"]) * (1.0 - nc[2]) ** 5
            env += e
            refl += e * fres[:, None]
            fbar += fres * wk
        wide = np.clip((dv - self.WIDE[0]) * (1.0 / self.WIDE[1]), 0.0, 1.0)[:, None]
        soft = self._env_at(self._env_soft, N[0], N[1])
        env += (soft - env) * wide
        refl += (soft * fbar[:, None] - refl) * wide
        if "metal" in m:
            # Chrome: the room in a tinted mirror, through a soft shoulder that keeps the hue of bright
            # lamps, under a clear coat that returns a little of every light in its own colour (it is
            # what turns the softbox streak white-hot on the blue metal).
            f0 = _rgb(m["metal"]) * (1.0 + m["shift"] * (hue - 0.6))
            peak = env.max(axis=1) + 1e-6
            mirror = env * ((1.12 * (1.0 - np.exp(peak * (-0.40 * m["gain"])))) / peak)[:, None]
            col = body + mirror * (f0 + (1.0 - f0) * ((1.0 - N[2]) ** 5)[:, None])
            col += refl * (m["coat"] * m["gain"])
        else:
            refl *= m["gain"]
            if m.get("pearl"):                          # the sheen takes the complementary interference colour
                refl *= 0.75 + 0.5 * m["pearl"] * hue
                body += base * (0.10 * m["pearl"] * np.clip(self._half_cam @ N, 0.0, 1.0) ** 6)[:, None] * hue
            col = body * (1.0 - 0.5 * fbar)[:, None] + refl
        if m.get("glow"):
            col += base * m["glow"]
        return col

    # -------------------------------------------------------------- the room mirrored in the lacquer
    def _build_env(self, rng, lamps):
        """Bake the room as seen in a mirror into a table indexed by the camera-space normal (x right,
        y up).  Lights are placed by the normal that reflects them, i.e. by where they show on a nail:
        a tall softbox standing on the far table edge (the key light, with a hot core), a cool kicker
        that rims the side turning away, the bokeh lamps, and below the horizon the lacquered table,
        a weak mirror of all of it."""
        S = 96
        g = ((np.arange(S) + 0.5) / S * 2.0 - 1.0).astype(np.float32)
        nx, ny = np.meshgrid(g, g)
        nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.0, 1.0))
        R = np.stack([2 * nz * nx, 2 * nz * ny, 2 * nz * nz - 1.0])       # mirror direction of the view ray
        up_w = np.array([0.0, self._cam_up[1], self._cam_fwd[1]], np.float32)   # world up, in camera space
        elev = np.tensordot(up_w, R, 1)
        below = elev < 0.0
        R = np.where(below, R - 2.0 * elev * up_w[:, None, None], R)     # the table shows the room upside down

        def mirror(n2):
            """Direction a mirror with the camera-space normal (x, y, .) reflects the view ray to."""
            n = np.array([n2[0], n2[1], math.sqrt(max(0.0, 1.0 - n2[0] ** 2 - n2[1] ** 2))], np.float32)
            return 2.0 * n[2] * n - np.array([0.0, 0.0, 1.0], np.float32)

        def panel(at, half_w, half_h, soft):
            """A flat rectangular light facing the hand: its coverage and local coordinates."""
            c = mirror(at)
            t1 = np.cross([0.0, 1.0, 0.0], c)
            t1 /= np.linalg.norm(t1)
            t2 = np.cross(c, t1)
            f = np.tensordot(c, R, 1)
            a, b = np.tensordot(t1, R, 1) / np.maximum(f, 1e-3), np.tensordot(t2, R, 1) / np.maximum(f, 1e-3)
            cov = (_sstep(half_w + soft, half_w - soft, np.abs(a)) * _sstep(half_h + soft, half_h - soft, np.abs(b))
                   * (f > 0.05))
            return cov, a, b

        # the dark room itself: a dim violet haze that brightens a little towards the ceiling
        base = (0.05 + 0.40 * np.clip(np.abs(elev), 0.0, 1.0) ** 1.5)[..., None] * np.float32([0.75, 0.70, 1.0])
        box, a, b = panel(*self.SOFTBOX)
        base += (box * (self.BOX[0] + self.BOX[1] * np.clip(b, -1, 1)))[..., None] * np.float32([1.0, 0.96, 0.90])
        core = np.exp(-((a - self.CORE[0]) ** 2 + (b - self.CORE[1]) ** 2) / self.CORE[2])
        base += (core * self.CORE[3])[..., None] * np.array([1.0, 0.97, 0.92], np.float32)

        def lamp(x, y, rad):
            """A round light with a wide soft edge."""
            rad = math.radians(rad)
            return _sstep(math.cos(rad), math.cos(rad * 0.25), np.tensordot(mirror((x, y)), R, 1))

        base += (lamp(*self.RIM[:3]) * self.RIM[3])[..., None] * np.array([0.80, 0.86, 1.0], np.float32)
        blobs = np.zeros((S, S, len(self.LAMPS)), np.float32)
        self._lamps = []
        for k, (lx, ly, rad, lit) in enumerate(self.LAMPS):
            blobs[..., k] = lamp(lx + rng.uniform(-0.04, 0.04), ly + rng.uniform(-0.04, 0.04), rad) * lit
            col, ph, sp = lamps[k % len(lamps)]
            self._lamps.append((col ** 1.6, ph, sp))        # mirrored lamps keep more of their colour
        dim = np.where(below, 0.30, 1.0).astype(np.float32)             # the lacquer is a weak mirror
        base = base * dim[..., None] + np.where(below, 0.012, 0.0)[..., None].astype(np.float32)
        blobs *= dim[..., None]
        # the table itself and a heavily blurred copy (for pixels that span a whole nail), each as
        # a fixed part plus one layer per lamp, so the lamps can breathe with the bokeh
        self._env_parts = (base, blobs, _blur(base, 9), _blur(blobs, 9))
        self._env_t = None

    def _env_now(self, t):
        """Recompose the baked room for this frame (and this polish: chrome sees brighter lamps)."""
        if self._env_t != (t, self.variant):
            self._env_t = (t, self.variant)
            k = NAILS[self.variant_name].get("lamps", 1.0)
            wcol = np.array([c * (k * (0.75 + 0.25 * math.sin(t * sp + ph))) for c, ph, sp in self._lamps], np.float32)
            base, blobs, base_soft, blobs_soft = self._env_parts
            self._env, self._env_soft = base + blobs @ wcol, base_soft + blobs_soft @ wcol

    @staticmethod
    def _env_at(E, nx, ny):
        """Bilinear look-up of a baked room table E for camera-space normals."""
        S = E.shape[0]
        fx = np.clip((nx * 0.5 + 0.5) * S - 0.5, 0.0, S - 1.001)
        fy = np.clip((ny * 0.5 + 0.5) * S - 0.5, 0.0, S - 1.001)
        ix, iy = fx.astype(np.intp), fy.astype(np.intp)
        tx, ty = (fx - ix)[:, None], (fy - iy)[:, None]
        top = E[iy, ix] * (1.0 - tx) + E[iy, ix + 1] * tx
        bot = E[iy + 1, ix] * (1.0 - tx) + E[iy + 1, ix + 1] * tx
        return top * (1.0 - ty) + bot * ty
