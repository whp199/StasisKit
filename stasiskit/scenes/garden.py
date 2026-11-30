# SPDX-License-Identifier: AGPL-3.0-or-later
"""HYDROPONICS BAY - a slow walk through the night garden under the ship's glass vault.

One world, one camera.  The camera strolls along a winding path (x = path(z)),
stopping now and then for half a minute by the water or under a singing bird
(_stroll), and everything is placed in world metres, projected with perspective
and resolved per pixel:

  * sky      closed-form per pixel (garden_sky.py): gradient, stars, moon,
             clouds, the ribs of the vault overhead.  It is drawn every third
             frame, all but a window round the moon, drawn every frame so the
             disc glides as the path turns;
  * floor    every pixel below the horizon is traced to the floor plane and
             shaded there: lawn, paving, soft tree shadows, lamp pools, and
             water that mirrors the sky by reflecting the view ray;
  * plants   point models (garden_flora.py) planted room by room
             (garden_world.py) ahead of the camera and recycled behind it.
             Planting never waits for a model to be built: a plant whose
             model is not ready waits for it, and once update() has built it,
             a slice of a frame at a time, it fades in (_grow, _appear) - so a
             new garden grows in over its first second or two instead of
             stalling the frame that shows it.
             The visible plants are flattened into one batch of lit discs: a
             prefix of each chunk of each model picked by distance (level of
             detail), masked by the plant's growth clock.  The batch is rebuilt
             in turns, one group per frame; every frame it only sways and is
             projected.  Then it is drawn in two ways.  Discs a good two pixels
             wide or more are stamped into an id buffer (nearest disc wins), so
             depth is exact and the foreground is crisp.  Smaller ones - the
             whole far garden, every thin stem - are blended by coverage, with
             sub-pixel weights, in a few layers of depth (_soft): many small
             things in a pixel average out and nothing jumps from pixel to
             pixel, so the picture holds still as the camera drifts.  From afar
             a plant is its mip blobs (see garden_flora), a pixel big each.
             Plants beside water are drawn a second time upside down, shown
             only where the floor is water: their reflection;
  * fauna    birds, fireflies, moths, petals (garden_fauna.py) share the depth
             buffer;
  * air      height mist computed from the depth buffer, moonbeams, a soft
             bloom on everything luminous, a breeze with gusts that cross the
             garden as fronts;
  * calm     a frame keeps a little of the last one (_persist), so fine detail
             close by eases from pixel to pixel instead of blinking; and a
             cell keeps the colours it shows until they really change
             (hold_cells), so the terminal is sent what moves, not the shimmer.

ASCII mode is not the picture run through a brightness ramp: every pixel also
records what it shows, and _ascii() picks glyphs by that - masses shaded with
their own short ramps, limbs and culms as strokes, calm surfaces left blank,
the far garden drawn ever more quietly, the moon a bright disc with its seas
engraved; under a glyph a cell keeps the light of its colour, so the picture is
the same as in blocks mode with the glyphs as its grain (see there).
"""

import math
import time

import numpy as np

from .base import Scene
from .abyss import _blur
from .garden_fauna import Fauna
from .garden_flora import (K_BLADE, K_FLOWER, K_LEAF, K_LIGHT, K_NODE, K_PAD, K_SPRAY, K_STONE, K_WOOD, LSTEP, MIP_CAP,
                           MIP_MIN, NLEV, S0, SPECIES, STATIC, ModelBank)
from .garden_sky import MOONCOL, Sky
from .garden_world import (DZ, NTAB, PATH_HALF, T_BOARD, T_BOTH, T_CARPET, T_GLOW, T_LAWN, T_MIST, T_STONE, T_WC, T_WW,
                           Planter)
from ..util import periodic_noise

EYE = 1.55            # eye height (m)
ZNEAR = 0.35
ZFAR = 78.0           # plants are born out here, inside the haze
ZBACK = 7.0           # ... and recycled this far behind the camera
NCAP = 3072           # most plant chunks alive at once (a big tree is drawn in several chunks, see spawn)
MAXPTS = 400_000      # most discs in one batch (the id buffer has 19 bits for them)
RMAX = 7.0            # largest disc radius drawn (px)
PAD = 21              # id-buffer margin, so discs never need clipping
IDBITS = 19
IDMASK = (1 << IDBITS) - 1
EMPTY = 0x7FFFFFFF
ZK = 4095.0 / 82.0     # depth steps per metre in the id buffer's key (12 bits reach past the haze)
NGROUP = 12           # plants are re-lit in this many turns (see Garden._refresh)
GCELL = 0.5           # shadow grid cell (m)
GNX, GNZ = 160, 184
WIND = (0.93, 0.36)   # the breeze blows mostly across the path
WAVE = 90.0           # wavelength of its gusts along the walk (m)
SLICES = np.array([5.0, 10.0, 20.0, 40.0], np.float32)     # depth layers the small discs are blended in (m)
RPMIN = 0.1           # discs drawn smaller than this (px) are too faint to be worth blending
CRISP = 0.057         # x focal length: nearer than this (m) small discs are stamped, not blended (see _stamp)
ASCII_FAR = 26.0      # ASCII mode: how fast the glyphs of things past arm's reach thin out with distance (m, 160x48)
THIN = 0.55           # ... and how much lighter thin foliage is drawn than the body of a mass (see _ascii)
STROKE_MIN = 2        # ... and the tone level (0..7) below which a limb or culm is left as colour, without a glyph
PERSIST = 0.3         # share of the last frame kept in the next (see Garden._persist)
HOLD = 4.5 / 255      # a cell keeps the colours it last showed until one moves by more than this (see hold_cells)
HOLD_FG = 9.0 / 255   # ... the colour of an ASCII glyph's ink, a few strokes in the cell, by more than this
CATCH_UP = 0.024      # most seconds a frame spends building the models that plants near by wait for (see _grow),
FRAME_AIM = 0.040     # ... and what it aims to keep update + render of such a frame within (s)
APPEAR = 1.2          # ... and how long a plant that arrives late takes to fade in (s)
DOME = 0.3            # how much darker a big near leaf or petal is at its rim than at its middle (see _plants)
SHOULDER = 0.32       # plant surfaces brighter than this (luminance) are compressed softly (see _rebuild)
SHOULDER_K = 3.5     # ... how firmly (a white crown in full moonlight stays pale, not glaring)
MASS_LOCAL = 0.6      # ASCII: how much a mass's own light and shade are drawn out against a wider patch
MASS_GAMMA = 1.3      # ... the curve its tone goes through before it picks a glyph (> 1: lighter glyphs)
HYST = 0.85           # ... how far (in levels) the tone must move before a cell's level follows
INK_BG = True         # ... background under a glyph dimmed by the glyph's ink (True) or by its level (False)
MIPCAP = np.float32(MIP_CAP)
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
KEYCOL = MOONCOL * np.array([0.90, 0.97, 1.10], np.float32)

LOOK = dict(
    zenith=(0.007, 0.012, 0.036), horizon=(0.030, 0.052, 0.105), milky=(0.016, 0.018, 0.030),
    cloud=(0.05, 0.065, 0.10), rib=(0.042, 0.054, 0.080), far=(0.008, 0.016, 0.028), mist=(0.050, 0.070, 0.110),
    haze=0.014, clouds=1.0, ribs=1.0, treeline=1.0, mistk=0.016,
    amb=(0.085, 0.115, 0.19), lawn=((0.10, 0.25, 0.13), (0.17, 0.34, 0.14)), path=(0.40, 0.41, 0.45),
    moss=(0.10, 0.22, 0.10), wood=(0.36, 0.30, 0.24), water=(0.004, 0.014, 0.024), petal=(0.90, 0.66, 0.76),
    glow=(0.10, 0.55, 0.50), mirror=(0.55, 0.64, 0.72), shafts=0.6, emit=1.15,
)
LOOKS = {
    "mixed garden": {},
    "blossom trees": dict(horizon=(0.036, 0.052, 0.108), mist=(0.058, 0.068, 0.112)),
    "fern grotto": dict(mist=(0.045, 0.085, 0.095), mistk=0.022, amb=(0.085, 0.15, 0.19), clouds=0.6, shafts=1.3,
                        lawn=((0.06, 0.17, 0.09), (0.12, 0.26, 0.11)), path=(0.34, 0.37, 0.35)),
    "lumen coral": dict(zenith=(0.010, 0.007, 0.040), horizon=(0.018, 0.050, 0.092), milky=(0.030, 0.020, 0.050),
                        mist=(0.035, 0.085, 0.115), amb=(0.06, 0.10, 0.175), cloud=(0.04, 0.07, 0.11),
                        lawn=((0.03, 0.10, 0.11), (0.05, 0.15, 0.14)), path=(0.17, 0.21, 0.27), far=(0.006, 0.02, 0.03),
                        emit=0.74, shafts=0.4),
    "lily pond": dict(haze=0.012, clouds=0.85),
    "bamboo walk": dict(mist=(0.045, 0.075, 0.095), amb=(0.085, 0.135, 0.18), shafts=1.0,
                        lawn=((0.07, 0.19, 0.10), (0.12, 0.27, 0.12))),
}


# ---- ASCII mode: what a cell shows.  The kinds of garden_flora (0..7), then the fauna's and the scene's own.
K_BIRD, K_PETAL, K_SKY, K_LAWN, K_PATH, K_WATER, K_MOON = range(8, 15)
NL = 8                # glyph levels per kind
_KINDS = {            # kind: (its glyphs from dark to lit, which wins a cell, black point x, a mass?, a surface?)
    K_LEAF: (" .:;;%%&", 3, 1.0, 1, 0), K_WOOD: ("||||||||", 5, 1.0, 0, 0), K_FLOWER: (" .·:oo*@", 7, 1.0, 1, 0),
    K_LIGHT: (" .:+*#@@", 9, 0.5, 0, 0), K_STONE: (" .:;;##%", 4, 1.0, 1, 0), K_BLADE: ("||||||||", 4, 1.0, 0, 0),
    K_PAD: (" ..,ooOO", 3, 1.0, 1, 0), K_NODE: ("++++++++", 8, 1.0, 0, 0), K_BIRD: ("        ", 7, 1.0, 0, 0),
    K_PETAL: (" .,'*o@@", 6, 0.7, 0, 0), K_SKY: (" .·++***", 0, 1.0, 0, 1), K_LAWN: (" .,'\";;;", 0, 0.55, 0, 1),
    K_PATH: (" .:;;===", 1, 0.4, 0, 1), K_WATER: (" -~≈≈**#", 1, 1.0, 0, 1), K_MOON: (" .:;oO@@", 2, 1.0, 0, 0),
}
_GLYPH = np.array([[ord(g) for g in _KINDS[k][0]] for k in range(15)], np.uint32)
_BLANK, _BAR, _SLASH, _BACK, _DASH, _PLUS, _TICK, _COMMA = (np.uint32(ord(g)) for g in " |/\\-+',")
# how much of a cell each glyph's ink covers (Hack / Noto Sans Mono, roughly), by code point
_INK = np.zeros(0x2249, np.float32)
for _g, _k in {".": 0.04, "·": 0.04, ",": 0.06, "'": 0.04, ":": 0.08, ";": 0.11, "-": 0.07, "_": 0.07, "~": 0.09,
               '"': 0.08, "|": 0.12, "/": 0.12, "\\": 0.12, "+": 0.12, "=": 0.14, "^": 0.08, "v": 0.11, "<": 0.1,
               ">": 0.1, "(": 0.1, ")": 0.1, "o": 0.18, "O": 0.24, "*": 0.17, "%": 0.25, "#": 0.3, "&": 0.3,
               "@": 0.38, "≈": 0.15}.items():
    _INK[ord(_g)] = _k
_PRI = np.array([_KINDS[k][1] for k in range(15)], np.uint8)
_KTH = np.array([_KINDS[k][2] for k in range(15)], np.float32)       # (surfaces: how readily a glint is marked)
_KSURF = _KTH
_MASS = np.array([_KINDS[k][3] for k in range(15)], bool)
_SURF = np.array([_KINDS[k][4] for k in range(15)], bool)
_PLANT = np.array([k < K_SKY for k in range(15)], bool)
_STROKE = np.array([k in (K_WOOD, K_BLADE, K_NODE) for k in range(15)], bool)
_TONE = np.array([k in (K_FLOWER, K_LIGHT, K_PETAL) for k in range(15)], np.int8)     # tone scale: greenery, or lights


def mass_wide(m):
    """Cells of mask m that have a neighbour of it to the left or the right."""
    out = np.zeros_like(m)
    out[:, 1:] |= m[:, :-1]
    out[:, :-1] |= m[:, 1:]
    return out & m


def hold_cells(held, cv, mode, tol=None, tol_fg=None):
    """Hysteresis for the colours of the cells, as _ascii already has for their glyphs.  `held` = (glyphs, fg, bg)
    the cells showed last (None: take this frame as it is); returns what they show now, and writes it to cv.
    The terminal's encoder re-sends every cell whose colour moved by a code value or two; much of the garden
    moves by that much in every frame without the eye seeing it (the breeze's sway and the camera's slow drift,
    seen through sub-pixel blending, the last frame's afterglow settling): half the screen, 24 times a second.
    So a cell keeps the colours it showed until its glyph changes or a colour has moved by more than `tol`
    (HOLD; an ASCII glyph's ink by more than `tol_fg`, HOLD_FG): an edge passing, a bird, a gust, the fade of a
    plant are shown at once, and the shimmer is not re-sent.  In blocks mode it is what each half of the cell
    shows that counts (a cell may turn from a block into a blank one when its halves are near the same colour)."""
    tol = HOLD if tol is None else tol
    tol_fg = HOLD_FG if tol_fg is None else tol_fg
    ch, fg, bg = cv.ch, cv.fg, cv.bg
    if held is None or held[0].shape != ch.shape:
        return ch.copy(), fg.copy(), bg.copy()
    hch, hfg, hbg = held
    if mode == "blocks":
        top = np.where((ch == "▀")[..., None], fg, bg)
        htop = np.where((hch == "▀")[..., None], hfg, hbg)
        new = (np.abs(top - htop).max(-1) > tol) | (np.abs(bg - hbg).max(-1) > tol)
    else:
        new = (ch != hch) | (np.abs(bg - hbg).max(-1) > tol) | ((np.abs(fg - hfg).max(-1) > tol_fg) & (ch != " "))
    hch[new], hfg[new], hbg[new] = ch[new], fg[new], bg[new]
    ch[:], fg[:], bg[:] = hch, hfg, hbg
    return held


def _soften(a):
    """3 x 3 box blur by shifted adds (edges repeat): for small jobs, far cheaper than a general blur."""
    b = a.copy()
    b[1:] += a[:-1]
    b[:-1] += a[1:]
    b[0] += a[0]
    b[-1] += a[-1]
    c = b.copy()
    c[:, 1:] += b[:, :-1]
    c[:, :-1] += b[:, 1:]
    c[:, 0] += b[:, 0]
    c[:, -1] += b[:, -1]
    c *= 1.0 / 9.0
    return c


class Moon:
    pass


class Cam:
    pass


def _stencils():
    """Disc stencils by level: (largest radius it serves, pixel offsets dx, dy)."""
    levels = [(0.56, np.zeros((1, 2), np.int32)), (1.13, np.array([(0, 0), (1, 0), (0, 1), (1, 1)], np.int32))]
    for r in (1.2, 1.55, 2.0, 2.5, 3.0, 3.5, 4.0, 4.6, 5.3, 6.0, 7.0, 8.0, 9.0):
        R = int(r + 1)
        o = [(dx, dy) for dy in range(-R, R + 1) for dx in range(-R, R + 1) if dx * dx + dy * dy <= r * r + 0.3]
        levels.append((math.sqrt(len(o) / math.pi), np.array(o, np.int32)))
    eff = np.array([e for e, _ in levels])
    return ((eff[:-1] + eff[1:]) * 0.5).astype(np.float32), [o for _, o in levels]


class Garden(Scene):
    key = "garden"
    title = "HYDROPONICS BAY"
    subtitle = "growing things, slowly"
    kind = "pixels"
    variants = ("mixed garden", "blossom trees", "fern grotto", "lumen coral", "lily pond", "bamboo walk")
    ambience = "garden"
    ramp = " .,:;+*oxO%&#@"        # dots, then rounds: rows of dashes or bars would read as scan lines
    bgfill = 0.32
    floor = 0.12
    gamma = 1.0
    edges = 1.1
    ascii_tone = (0.03, 0.16, 12.0, 94.0)   # ASCII mode: range of the adaptive black point; its and the white point's
    #                                         percentiles among the cells that show greenery

    def __init__(self, app=None, seed=None):
        super().__init__(app, seed)
        r = self.rng
        self.bank = ModelBank(r.integers(1 << 30))
        self.sky = Sky(r)
        self.noise = periodic_noise(256, 256, beta=1.4, seed=int(r.integers(1 << 30)))
        self.soft = periodic_noise(256, 256, beta=2.8, seed=int(r.integers(1 << 30)))
        self.soft2 = periodic_noise(256, 256, beta=2.2, seed=int(r.integers(1 << 30)))
        self.pph = r.uniform(0, 6.28, 2)                  # path phases
        self.cz = 0.0
        self.frozen = False
        self.speed = 0.7
        self.pace = 1.0                                    # 1 strolling .. 0 standing (see _stroll)
        self.room_pace = 1.0                               # ... and how fast the room lets us go (see update)
        self.stroll = dict(state="walk", t=0.0, len=float(r.uniform(50.0, 100.0)))
        self.moon = Moon()
        self.moon_fix = {}
        self.mph = r.uniform(0, 6.28, 4)
        self.st_thr, self.st_off = _stencils()
        self.lod_bias = 1.0
        self.look = dict(LOOK)
        # plant instances (fixed capacity, slots recycled)
        f8, f4 = np.float64, np.float32
        self.ix, self.iz = np.zeros(NCAP, f8), np.zeros(NCAP, f8)
        self.iyaw, self.isc, self.iscy = np.zeros(NCAP, f4), np.ones(NCAP, f4), np.ones(NCAP, f4)
        self.iG, self.irate = np.ones(NCAP, f4), np.zeros(NCAP, f4)
        self.itint = np.ones((NCAP, 3), f4)
        self.iph = np.zeros(NCAP, f4)
        self.imodel = np.zeros(NCAP, np.int64)
        self.ichunk = np.zeros(NCAP, np.int64)             # which chunk of the model this slot draws
        self.iprim = np.zeros(NCAP, bool)                  # the plant's first slot (it stands for the plant)
        self.irow = np.zeros(NCAP, np.int64)
        self.ialive = np.zeros(NCAP, bool)
        self.imir = np.zeros(NCAP, bool)
        self.igroup = np.arange(NCAP) % NGROUP
        # a plant planted after its row (its model was not built in time) fades in: how far (0..1), whether it is
        # still fading, whether its group has drawn the slot yet, and the plant's first slot (see _appear)
        self.iapp = np.ones(NCAP, f4)
        self.ifade = np.zeros(NCAP, bool)
        self.iseen = np.zeros(NCAP, bool)
        self.iplant = np.arange(NCAP)
        self.waiting = []                                  # plants waiting for their model (see spawn)
        self._pwait = {}                                   # ... and the perches of those fading in, by first slot
        self._due = set()                                  # ... and the groups that hold the newly planted ones
        self._fresh = False                                # a new garden that has not been drawn yet
        self._rms = 0.012                                  # how long the last render took (s; a guess till the first)
        self.fIdx = self.fSlot = np.zeros(0, np.int64)     # the batch's discs of plants fading in, and their slots
        self.row_lo = self.row_hi = 0
        self.n = 0
        self.groups = [None] * NGROUP
        self.gz, self.gt = [0.0] * NGROUP, [0.0] * NGROUP     # where and when each group was last re-lit
        self.gust = None                                   # the gust crossing the garden just now (see update)
        self.next_gust = float(r.uniform(12.0, 28.0))
        self.wind = 0.5                                    # how hard it blows where we stand
        self.mU = np.zeros(0, np.float32)
        self._wpan = None                                  # where the water is on screen: (pan, when seen)
        self._wnext = 3.0
        self.mIdx = np.zeros(0, np.int64)
        self.nodes = np.zeros(0, np.int64)                 # the batch's bamboo joints (see _plants)
        self.small = []                                    # the discs too small to stamp, per source (see _soft)
        self.rframe = 0                                    # frames drawn (update() may run more or less often)
        self._kb = False                                   # this frame is for ASCII: keep the kinds
        self._cam0 = None                                  # the camera of the frame last drawn
        self._alvl = self._aglyph = None                   # ASCII mode: last frame's levels, and (asked, shown) glyphs
        self._at = -1.0                                    # ... and when that frame was
        self.sglow = None
        self.zrow = np.zeros(1, np.float32)
        self._L0 = None                                    # ASCII mode's black and white points
        self.anymir = False
        self._skyc = None
        self._beam = None
        self._prev, self._pt = None, -1.0                  # the last frame drawn, and when (see _persist)
        self._cont = False                                 # ... and whether this frame carries on from it
        self._held, self._hmode = None, None               # what the cells showed last, in which mode (see render)
        self.shadow = None
        self.wmask = None
        self.lights = []
        self.perches = []                                  # (x, y, z) world: where a small bird may sit
        self.fauna = None
        self._az = 0.0
        self._dirty = "all"
        self.planter = Planter(self)
        self._update_moon()
        self.fauna = Fauna(self)

    # ------------------------------------------------------------------ the path
    def path_x(self, z):
        return 4.2 * np.sin(z / 27.0 + self.pph[0]) + 1.7 * np.sin(z / 11.3 + self.pph[1])

    def path_dx(self, z):
        return 4.2 / 27.0 * math.cos(z / 27.0 + self.pph[0]) + 1.7 / 11.3 * math.cos(z / 11.3 + self.pph[1])

    # ------------------------------------------------------------------ setup
    def resize(self, w, h):
        W, H = w, h * 2
        self.W, self.H = W, H
        tf = min(1.45, max(0.34, 0.78 * math.sqrt(W / H / 1.667)))     # tan(hfov / 2), ~76 deg at 5:3
        self.f = 0.5 * W / tf
        self.tanh = tf
        self.crisp = CRISP * self.f                                    # (where a leaf is about a pixel wide)
        self.afar = np.float32(1.0 / (ASCII_FAR * math.sqrt(self.f / 102.0)))     # (a wider view resolves further)
        self.budget = 1.2 * W * H + 14000                              # discs the batch is held near
        self.xr = ((np.arange(W, dtype=np.float32) + 0.5 - W / 2) / self.f)[None, :]
        self.ypix = np.arange(H, dtype=np.float32) + 0.5
        self.sky.resize(W, H, self.f)
        self.Wp, self.Hp = W + 2 * PAD, H + 2 * PAD
        self.idbuf = np.empty(self.Wp * self.Hp, np.int32)
        self.st_lin = [(o[:, 1] * self.Wp + o[:, 0]).astype(np.int32) for o in self.st_off]
        self.zbuf = np.full((H, W), 1e6, np.float32)
        self.kbuf = np.zeros((H, W), np.uint8)             # per pixel: what it shows (ASCII mode)
        self._alvl = self._aglyph = None
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        d = np.hypot((xx - W / 2) / (W / 2), (yy - H / 2) / (H / 2))
        self.vig = (1.0 - 0.24 * np.clip(d - 0.55, 0, 1) ** 1.6)[..., None].astype(np.float32)
        self.half_grid = np.mgrid[0:(H + 1) // 2, 0:(W + 1) // 2].astype(np.float32)
        self.moon.radius = max(2.2, 0.074 * self.f)
        self._dirty = "all"
        self._skyc = None
        self._fill()

    def on_variant(self):
        self.look = dict(LOOK, **LOOKS.get(self.variant_name, {}))
        self.planter.reset(self.variant_name)
        self.fauna.reset()
        self._clear()
        self.row_lo = self.row_hi = 0
        self.frozen = False
        self.pace = 1.0                                    # (a new garden starts with a stretch of walking)
        self.stroll = dict(state="walk", t=0.0, len=float(self.rng.uniform(50.0, 100.0)))
        if self.w:
            self._fill()
        self._dirty = "all"

    # ------------------------------------------------------------------ planting
    def spawn(self, species, x, z, row, scale=1.0, yaw=None, G=None, mature=False, build=False):
        """Stand one plant in the world.  Returns its slot, -1 when the garden is full, or -2 when it waits.
        (A plant takes one slot per chunk of its model; they share everything but the chunk.)
        A species with no model built yet is not built here (a room's worth takes the best part of a second)
        unless `build` (the debug hooks): the plant waits for it, its random numbers drawn now, in the same order
        as if it were planted, and update() builds the model and plants it in a later frame (see _grow)."""
        r = self.rng
        pick = int(r.integers(1 << 20))
        nq = (yaw is None) + 1 + 3 + 1                    # its yaw, height, tint (3) and sway phase ...
        if not build and not self.bank.ready(species):
            nq += 0 if species in STATIC else 2           # ... and its growth clock and rate, if it grows
            self.waiting.append((species, x, z, row, scale, yaw, G, mature, pick, r.random(nq),
                                 self.planter.in_water(x, z, 8.0)))
            return -2
        mid = self.bank.get(species, pick)
        m = self.bank.models[mid]
        if np.count_nonzero(~self.ialive) < m.c1 - m.c0:
            return -1
        q = r.random(nq + (0 if m.info.get("static") else 2))
        return self._plant(mid, x, z, row, scale, yaw, G, mature, q, self.planter.in_water(x, z, 8.0), False)

    def _plant(self, mid, x, z, row, scale, yaw, G, mature, q, wet, fade):
        """Put a plant of model `mid` into free slots, its random choices made from the uniform numbers q (drawn
        as Generator.uniform would draw them: low + (high - low) * q).  `fade`: it fades in (see _appear)."""
        m = self.bank.models[mid]
        free = np.flatnonzero(~self.ialive)
        if len(free) < m.c1 - m.c0:
            return -1
        i = free[:m.c1 - m.c0]
        info = m.info
        uni = lambda lo, hi, u: lo + (hi - lo) * u      # noqa: E731
        k = 0
        if yaw is None:
            yaw, k = uni(-0.3, 0.3, q[0]) if info.get("face") else uni(0, 6.283, q[0]), 1
        self.imodel[i] = mid
        self.ichunk[i] = np.arange(m.c0, m.c1)
        self.iprim[i] = False
        self.iprim[i[0]] = True
        self.iplant[i] = i[0]
        self.ix[i], self.iz[i], self.irow[i] = x, z, row
        self.iyaw[i] = yaw
        self.isc[i] = scale
        self.iscy[i] = scale * uni(0.92, 1.1, q[k])
        k += 1
        gmax = info.get("gmax", 1.2)
        if info.get("static"):
            self.iG[i], self.irate[i] = gmax, 0.0
        else:
            lo, hi = info.get("g0", (0.3 * gmax, 0.98 * gmax))
            u = q[k]
            self.iG[i] = (hi - (hi - lo) * (0.25 * u if mature else u ** 2.2)) if G is None else G
            self.irate[i] = uni(0.7, 1.3, q[k + 1]) / 200.0 * info.get("grow", 1.0)
            k += 2
        self.itint[i] = 1.0 + uni(-0.1, 0.1, q[k:k + 3])
        self.iph[i] = uni(0, 6.28, q[k + 3])
        self.imir[i] = wet and info.get("kind") != "water"
        self.ialive[i] = True
        self.iseen[i] = False
        self.ifade[i], self.iapp[i] = fade, 0.0 if fade else 1.0
        if fade:
            self._due.update(self.igroup[i].tolist())     # (re-lit soon, so that it can start, see _refresh)
        i = int(i[0])
        self._pwait.pop(i, None)
        if m.perches and abs(x - float(self.path_x(z))) < 7.5:
            cy, sy = math.cos(self.iyaw[i]), math.sin(self.iyaw[i])
            ps = [(x + (px * cy + pz * sy) * scale, py * self.iscy[i], z + (pz * cy - px * sy) * scale)
                  for (px, py, pz) in m.perches]
            if fade:
                self._pwait[i] = ps                        # (a bird does not settle on a plant that is not there yet)
            else:
                self.perches += ps
        return i

    def _clear(self):
        """No plants, none waiting."""
        self.ialive[:] = False
        self.ifade[:] = False
        self.iapp[:] = 1.0
        self.perches = []
        self.waiting = []
        self._pwait = {}
        self._due = set()

    def _fill(self):
        """Keep the planted window [cz - ZBACK, cz + ZFAR] populated."""
        lo, hi = int(math.floor((self.cz - ZBACK) / DZ)), int(math.ceil((self.cz + ZFAR) / DZ))
        if self.row_hi <= self.row_lo:
            self.row_lo = self.row_hi = lo
            self._fresh = True                             # (what is planted before the first frame needs no fade)
        if lo > self.row_lo:
            self.ialive &= self.irow >= lo
            self.ifade &= self.ialive
            self.row_lo = lo
            self.waiting = [p for p in self.waiting if p[3] >= lo]
            if len(self.perches) > 60:
                self.perches = [p for p in self.perches if p[2] > self.cz - 2.0]
        while self.row_hi < hi:
            self.planter.plant_row(self.row_hi)
            self.row_hi += 1

    def _grow(self):
        """Plants wait for models that are not built yet (see spawn): a new garden waits for nearly all of them,
        the walk now and then for a room ahead whose models the background builder has not finished.  Build what
        they wait for, the nearest plant's species first, in slices of a frame (while one waits within 50 m: what
        keeps update + render near FRAME_AIM, at most CATCH_UP; while all are out in the haze, a few milliseconds)
        and plant every plant whose model is ready.  What arrives once the garden has been seen fades in (see
        _appear), so nothing pops: the first frame shows what could be built in time, and the rest of the garden
        grows into it within a second or two.
        With none waiting, a sliver of each frame builds the models of the rooms ahead (ModelBank.work)."""
        if not self.waiting:
            if not self.frozen:
                self.bank.work(self.planter.next_species(), 0.0006)
            return
        near, prefer = {}, {}
        for p in self.waiting:
            sp, d = p[0], p[2] - self.cz
            d = d if d > -2.0 else 1e3 - d                 # (the few behind us last)
            if d < near.get(sp, 1e9):
                near[sp] = d
            # (the individual a plant would have got had it been built on the spot: its pick)
            prefer.setdefault(sp, p[8] % SPECIES[sp][2])
        wanted = sorted(near, key=near.get)
        # (a new garden's first frame is drawn afresh, every group of it, and every cell of it goes to the terminal:
        # that takes two or three usual frames, so it builds little or nothing)
        aim = FRAME_AIM - self._rms * (2.5 if self._fresh else 1.0)
        budget = min(CATCH_UP, max(0.004, aim)) if near[wanted[0]] < 50.0 else 0.003
        self.bank.work(wanted, budget, prefer, firsts=True)
        ready = {sp for sp in wanted if self.bank.ready(sp)}
        if ready:
            wait = []
            for p in self.waiting:
                if p[0] in ready:
                    self._place(p, not self._fresh)
                else:
                    wait.append(p)
            self.waiting = wait

    def _place(self, p, fade):
        """Plant a plant that waited for its model."""
        species, x, z, row, scale, yaw, G, mature, pick, q, wet = p
        return self._plant(self.bank.get(species, pick), x, z, row, scale, yaw, G, mature, q, wet, fade)

    def _settle(self):
        """Plant every waiting plant at once, building their models on the spot (the debug hooks)."""
        wait, self.waiting = self.waiting, []
        for p in wait:
            self._place(p, False)

    def prepare(self, timeout=20.0):
        """Finish the grow-in at once.  The app lets late plants fade in rather than stall a frame, but a one-shot
        render (--snapshot calls this after sizing the view; tools may too) must show the whole garden."""
        self._settle()
        return True

    def _appear(self, dt):
        """Fade in the plants that arrived late.  A plant only starts once every slot of it (one per chunk of its
        model, re-lit by different groups, see _refresh) is in the batch, so that a big tree comes in as one; until
        then it is drawn at nothing.  Its discs grow from nothing to their size meanwhile (see _plants); its shadow
        and its lamp come up with it (see _shadows), and its perches are offered to the birds once it is there."""
        f = np.flatnonzero(self.ifade)
        if not len(f):
            return
        p = self.iplant[f]
        unseen = np.bincount(p, ~self.iseen[f], NCAP)
        go = f[unseen[p] == 0]
        if not len(go):
            return
        a = np.minimum(self.iapp[go] + np.float32(dt / APPEAR), 1.0)
        self.iapp[go] = a
        done = go[a >= 1.0]
        if len(done):
            self.ifade[done] = False
            for i in set(self.iplant[done].tolist()):
                self.perches += self._pwait.pop(i, [])

    def _shown(self, slots):
        """How much of the plants in these slots is shown (0..1, eased): 1 but for plants fading in."""
        a = self.iapp[slots]
        return a * a * (3.0 - 2.0 * a)

    # ------------------------------------------------------------------ simulation
    def _update_moon(self):
        t, m, p = self.t, self.moon, self.mph
        az = 0.30 * math.sin(t / 150.0 + p[0]) + 0.10 * math.sin(t / 61.0 + p[1])
        el = 0.27 + 0.085 * math.sin(t / 210.0 + p[2])
        fix = self.moon_fix
        az, el = fix.get("az", az), fix.get("el", el)
        ce = math.cos(el)
        m.az, m.el = az, el
        m.dir = (math.sin(az) * ce, math.sin(el), math.cos(az) * ce)
        # phase: 0 = new, 1 = full.  It wanders between a fat crescent and full.
        ph = math.pi * fix.get("phase", 0.68 + 0.30 * math.sin(t / 260.0 + p[3]))
        m.phase = ph
        m.illum = 0.5 * (1 - math.cos(ph))
        m.light = 0.30 + 0.70 * m.illum
        m.tilt = -0.5
        # sun direction seen from the moon's disc: lit limb to the lower right, then all of it
        sx, sz = math.sin(ph), -math.cos(ph)
        m.sun = (sx * math.cos(-0.6), sx * math.sin(-0.6), sz)

    def update(self, dt):
        super().update(dt)
        if not self.w:
            return
        t = self.t
        if not self.frozen:
            self.pace = self._stroll(dt)
            # (a room may ask for a slower step - eased in, so the border of a room is never felt)
            want = self.planter.theme_now(self.cz + 3.0).get("pace", 1.0)
            self.room_pace += (want - self.room_pace) * min(1.0, dt * 0.15)
            self.speed = (0.68 + 0.14 * math.sin(t / 47.0)) * self.pace * self.room_pace
            self.cz += self.speed * dt
            self._fill()
        # build the models plants wait for (or, a little at a time, those of the next rooms) and plant them
        self._grow()
        self._appear(dt)
        self._update_moon()
        self.sky.update(dt, t)
        live = self.ialive
        near = (self.iz - self.cz) < 34.0
        self.iG[live] = np.minimum(self.iG[live] + self.irate[live] * dt * np.where(near[live], 1.0, 0.25), 3.0)
        cam = self._cam()
        self._breeze(dt, cam)
        if self.fauna is not None:
            self.fauna.update(dt, cam)
        # the sound of the rill or the pond, from where it is on screen
        self._wnext -= dt
        if self._wnext <= 0 and self._wpan is not None and t - self._wpan[1] < 0.5:
            self._wnext = 2.6
            self.emit("water", layer="ambience", pan=self._wpan[0])
        self._dirty = self._dirty or True

    def _stroll(self, dt):
        """The walker's pace: 1 strolling, 0 standing.  Every minute or two the walk eases to a stop for half a
        minute - where there is something to watch if it can (water in view, a songbird perched just ahead), else
        wherever it is - and then eases on again: moments in which only the breeze, the birds and the fireflies
        move, and the eye can settle."""
        s = self.stroll
        s["t"] += dt
        u = s["t"] / s["len"]
        if s["state"] == "walk":
            if s["t"] > s["len"]:
                cz = self.cz
                bird = any(b["state"] == "perch" and 4.0 < b["p"][2] - cz < 14.0 for b in self.fauna.song)
                water = self._wpan is not None and self.t - self._wpan[1] < 0.5
                if bird or water or s["t"] > s["len"] + 25.0:
                    s.update(state="slow", t=0.0, len=float(self.rng.uniform(5.5, 8.0)))
            return 1.0
        if s["state"] == "stand":
            if u >= 1.0:
                s.update(state="go", t=0.0, len=float(self.rng.uniform(6.0, 9.0)))
            return 0.0
        if u >= 1.0:                                       # the end of an easing
            if s["state"] == "slow":
                s.update(state="stand", t=0.0, len=float(self.rng.uniform(18.0, 34.0)))
                return 0.0
            s.update(state="walk", t=0.0, len=float(self.rng.uniform(60.0, 140.0)))
            return 1.0
        e = u * u * (3.0 - 2.0 * u)
        return 1.0 - e if s["state"] == "slow" else e

    def _breeze(self, dt, cam):
        """The air is never quite still (a slow swell); every half minute or so a gust crosses the
        garden as a front, left to right with the wind: plants lean and toss as it reaches them and
        settle behind it, blossom is shaken loose, and the gust is heard passing (the "gust" event)."""
        t = self.t
        swell = 0.5 + 0.25 * math.sin(t * 0.071) * math.sin(t * 0.031 + 1.0)
        ucam = cam.cx * WIND[0] + cam.cz * WIND[1]
        self.next_gust -= dt
        if self.gust is None and self.next_gust <= 0:
            self.blow()
        g = self.gust
        here = 0.0
        if g is not None:
            if g["c"] is None:
                g["c"] = g["c0"] = ucam - 30.0
            g["c"] += g["v"] * dt
            run = min(1.0, (g["c"] - g["c0"]) / 7.0, (g["c0"] + 64.0 - g["c"]) / 7.0)
            if run <= 0:
                self.gust = None
                self.next_gust = float(self.rng.uniform(22.0, 55.0))
            else:
                g["now"] = g["s"] * run * run * (3 - 2 * run)
                d = g["c"] - ucam
                here = g["now"] * math.exp(-(d / g["w"]) ** 2)
                if abs(d) < 24.0 and t - g["heard"] > 4.5:
                    g["heard"] = t
                    self.emit("gust", layer="ambience", pan=max(-1.0, min(1.0, d / 18.0)),
                              vel=max(0.0, min(1.0, 0.55 * g["now"])))
                if d > -3.0 and not g["shook"] and g["s"] > 0.9:
                    g["shook"] = True
                    self.fauna.flurry = 1.0
        self.wind = swell + 0.7 * here

    def blow(self, strength=None):
        """Send a gust across the garden now (strength about 0.6 .. 1.6; default: as the weather has it)."""
        r = self.rng
        s = float(r.uniform(0.6, 1.25)) if strength is None else float(strength)
        self.gust = dict(s=s, v=float(r.uniform(3.2, 4.6)), w=float(r.uniform(5.0, 8.0)), c=None, c0=0.0, now=0.0,
                         heard=-9.0, shook=False)

    def _cam(self):
        c, t = Cam(), self.t
        c.W, c.H, c.f = self.W, self.H, self.f
        c.cz = self.cz
        c.cx = float(self.path_x(self.cz)) + 0.22 * math.sin(t * 0.06)
        c.yaw = 0.9 * math.atan(self.path_dx(self.cz + 4.0)) + 0.035 * math.sin(t * 0.13) + 0.02 * math.sin(t * 0.31)
        c.cs, c.sn = math.cos(c.yaw), math.sin(c.yaw)
        step = self.pace                                   # (the bob of the walker's steps dies away as they stop)
        c.eye = EYE + 0.022 * step * math.sin(t * 1.9) + 0.03 * math.sin(t * 0.21)
        c.hor = self.H * (0.565 + 0.018 * math.sin(t * 0.083) + 0.004 * step * math.sin(t * 1.9 + 1.0))
        c.gy0 = int(min(self.H, max(1, math.floor(c.hor - 0.2) + 1)))
        return c

    # ------------------------------------------------------------------ the batch
    def _rebuild(self, cam, group):
        """Flatten one group of the visible plants into lit discs.  Positions are stored
        relative to (0, self._az) so they stay small in float32; the groups take turns."""
        bank = self.bank
        moon, look = self.moon, self.look
        self.groups[group] = None
        live = np.flatnonzero(self.ialive & (self.igroup == group))
        self.iseen[live] = True                            # (a plant fading in waits for this, see _appear)
        if not len(live):
            return
        ck = self.ichunk[live]
        G = self.iG[live]
        gs = (0.5 + 0.5 * np.clip(G / 0.85, 0.0, 1.0) ** 0.8).astype(np.float32)
        ox = self.ix[live].astype(np.float32)
        oz = (self.iz[live] - self._az).astype(np.float32)
        ccx, ccz = np.float32(cam.cx), np.float32(cam.cz - self._az)
        sc = self.isc[live] * gs
        # where this chunk of the plant is, and whether any of it can be in the picture
        yaw = self.iyaw[live]
        cy, sy = np.cos(yaw), np.sin(yaw)
        cc = bank.ccen[ck]
        dx = ox + (cc[:, 0] * cy + cc[:, 2] * sy) * sc - ccx
        dz = oz + (cc[:, 2] * cy - cc[:, 0] * sy) * sc - ccz
        dy = cc[:, 1] * (self.iscy[live] * gs) - np.float32(cam.eye)
        zc = dx * cam.sn + dz * cam.cs
        xc = dx * cam.cs - dz * cam.sn
        rad = bank.crad[ck] * sc * 1.1 + 0.6               # (a margin for sway, and for a second of walking)
        reach = np.maximum(zc, 0.0) + rad
        mm = self.imir[live]                               # (what stands by water is wanted for its reflection too)
        vis = ((zc > -rad) & (np.abs(xc) < reach * self.tanh + rad) & ((dy < reach * (cam.hor / self.f) + rad) | mm)
               & (-dy < reach * ((self.H - cam.hor) / self.f) + rad))
        live, ck, G, gs, ox, oz, zc, sc, rad, cy, sy = (a[vis] for a in (live, ck, G, gs, ox, oz, zc, sc, rad, cy, sy))
        # scale in pixels per metre at the near side of the chunk.  When the view is crowded everything
        # beyond arm's reach is drawn as if a little farther off: fewer leaves, mip blobs standing in.
        near = np.maximum(zc - 0.5 * rad, 1.2)
        s = self.f / near * sc * self.lod_bias ** np.clip((near - 2.5) * 0.2, 0.0, 1.0)
        lvl = np.clip((np.log2(np.maximum(s, 1e-3) / S0) * LSTEP).astype(np.int64), 0, NLEV - 1)
        k = bank.cnt[ck, lvl]
        tot = int(k.sum())
        most = min(MAXPTS // (2 * NGROUP), int(self.budget * 2.5 / NGROUP))    # (the last resort: all thinned alike)
        if tot > most:
            k = (k * (most / tot)).astype(np.int64)
            tot = int(k.sum())
        if not tot:
            return
        ends = np.cumsum(k)
        gi = np.repeat(bank.off[ck] - (ends - k), k) + np.arange(tot)
        ii = np.repeat(np.arange(len(live)), k)
        P = bank.P[gi]
        c, sn, scp = cy[ii], sy[ii], sc[ii]
        lx, lz = P[:, 0], P[:, 2]
        X = ox[ii] + (lx * c + lz * sn) * scp
        Z = oz[ii] + (lz * c - lx * sn) * scp
        # drop what the camera cannot see before its next turn (most of a tree we stand under)
        rx, rz = X - ccx, Z - ccz
        pz = rx * cam.sn + rz * cam.cs
        Gp = G[ii]
        B = bank.B[gi]
        Y = P[:, 1] * (self.iscy[live] * gs)[ii]
        reach = pz + 1.5                                   # (room for a second of walking and turning)
        vy = Y - np.float32(cam.eye)
        mm = self.imir[live]
        # a mip blob bows out as its plant comes near and the leaves it stood for take over: it shrinks from
        # the size it is capped at to nothing while the plant grows as much again on screen
        cap = bank.CAP[gi]
        R = bank.R[gi] * scp
        fade = np.where(cap == MIPCAP, 2.4 - R * (np.float32(self.f) / near)[ii] * np.float32(1 / 1.2 / MIPCAP), 1.0)
        keep = np.flatnonzero((pz > -0.5) & (np.abs(rx * cam.cs - rz * cam.sn) < reach * (self.tanh * 1.08) + 1.0)
                              & ((vy < reach * (cam.hor / self.f * 1.08) + 0.8) | mm[ii])
                              & (-vy < reach * ((self.H - cam.hor) / self.f * 1.08) + 0.8)
                              & (B <= Gp) & (Gp < bank.D[gi]) & (fade > 0.05))
        if not len(keep):
            return
        gi, ii = gi[keep], ii[keep]
        X, Y, Z, c, sn, scp, Gp, B = X[keep], Y[keep], Z[keep], c[keep], sn[keep], scp[keep], Gp[keep], B[keep]
        shrink = np.clip((Gp - B) * 14.0, 0.35, 1.0) * np.minimum(fade[keep], 1.0)       # (newborn, or bowing out)
        R = R[keep] * shrink
        cap = cap[keep]
        rmin = np.where(cap == MIPCAP, np.float32(MIP_MIN) * shrink, np.float32(0.0))   # (blobs: a pixel, however far)
        N = bank.N[gi]
        nx = N[:, 0] * c + N[:, 2] * sn
        nz = N[:, 2] * c - N[:, 0] * sn
        ny = N[:, 1]
        # ---- light
        Lx, Ly, Lz = moon.dir
        ndl = nx * Lx + ny * Ly + nz * Lz
        key = (moon.light * 1.15) * self._shade_at(ox, oz)[ii]
        tr = bank.TR[gi]
        lit = key * (np.clip(ndl * 0.62 + 0.38, 0.0, 1.0) + 0.6 * tr * np.clip(-ndl, 0.0, 1.0))
        amb = np.asarray(look["amb"], np.float32) * (0.55 + 0.45 * moon.illum)
        C = bank.C[gi] * self.itint[live][ii]
        light = amb * (0.62 + 0.38 * ny)[:, None] + lit[:, None] * KEYCOL
        # silver rim where a surface turns away from us but faces the moon
        vx, vy, vz = X - ccx, Y - np.float32(cam.eye), Z - ccz
        ndv = (nx * vx + ny * vy + nz * vz) / np.sqrt(vx * vx + vy * vy + vz * vz + 1e-6)
        rim = (1.0 - np.abs(ndv)) ** 3 * np.clip(ndl + 0.45, 0.0, 1.0) * key * 0.55
        col = C * light + rim[:, None] * (np.array([0.50, 0.62, 0.85], np.float32) * (0.35 + 0.65 * C))
        for (lx_, ly_, lz_, lc, lr) in self.lights:
            d2 = (X - lx_) ** 2 + (Y - ly_) ** 2 + (Z - lz_) ** 2
            col += C * ((0.7 / (1.0 + d2 * (1.0 / (lr * lr))) ** 1.5)[:, None] * lc)
        gl = bank.GL[gi]
        pulse = (1.0 + 0.16 * np.sin(self.t * 0.7 + self.iph[live]))[ii]            # luminous things breathe
        col = col * (1.0 - gl)[:, None] + C * (gl * look["emit"] * pulse)[:, None]
        # a soft shoulder on the brightest surfaces (not on lamps): a white crown in full moonlight that sweeps past
        # close by must not light up a dark room
        lum = col @ LUMA
        over = np.maximum(lum - SHOULDER, 0.0) * (gl < 0.5)
        want = lum - over * (1.0 - 1.0 / (1.0 + SHOULDER_K * over))
        col = (col * (want / np.maximum(lum, 1e-6))[:, None]).astype(np.float32)
        sw = bank.SW[gi] * scp
        # the breeze arrives as a slow wave across the garden (WAVE: its length along the walk)
        gust = self.iph[live] + ox * 0.11 + (oz + np.float32(self._az % WAVE)) * (2 * math.pi / WAVE)
        ph = bank.PH[gi] * 2.2 + gust[ii]
        # only discs whose sway would show (a fifth of a pixel or more) are animated each frame
        mv = np.flatnonzero(sw * self.f > 0.2 * np.maximum(pz[keep], 1.0))
        mir = np.zeros(len(X), np.float32)
        # the discs of plants fading in, and their slots (their size is scaled every frame, see _plants)
        fl = self.ifade[live]
        fade = None
        if fl.any():
            fd = np.flatnonzero(fl[ii])
            fade = (fd, live[ii[fd]])
        if mm.any():
            # plants beside water are stamped again upside down: their reflection
            m = np.flatnonzero(mm[ii] & (Y > 0.03))
            if len(m):
                n0 = len(X)
                X, Z, R, sw, ph, gl, cap, rmin = (np.concatenate([a, a[m]])
                                                  for a in (X, Z, R, sw, ph, gl, cap, rmin))
                Y = np.concatenate([Y, -Y[m]])
                col = np.concatenate([col, col[m]])
                mir = np.concatenate([mir, np.ones(len(m), np.float32)])
                mv = np.concatenate([mv, n0 + np.flatnonzero(np.isin(m, mv, assume_unique=True))])
                if fade is not None:                      # (a reflection fades in with its plant)
                    fm = np.flatnonzero(fl[ii[m]])
                    fade = (np.concatenate([fade[0], n0 + fm]), np.concatenate([fade[1], live[ii[m[fm]]]]))
        if fade is not None and not len(fade[0]):
            fade = None
        kind = bank.K[gi].astype(np.uint8)
        # how much of each disc comes through the air (for those too small to stamp, which are fogged one
        # by one, see _soft): through the far haze, and through that and the ground mist together
        pz = np.maximum(pz[keep], 0.0)
        tab = self.planter
        row = np.clip((pz + np.float32(cam.cz - tab.tab0 * DZ)) * (1 / DZ), 0, NTAB - 1).astype(np.int32)
        tu = np.exp(-np.square(pz * np.float32(1.0 / 50.0)))
        air = tu * np.exp((-look["mistk"] * pz) * tab.tab[:, T_MIST][row]
                          * np.exp((Y[:len(pz)] + np.float32(cam.eye)) * np.float32(-0.5 / 3.2)))
        if len(mir) > len(kind):
            kind, tu, air = (np.concatenate([a, a[m]]) for a in (kind, tu, air))
        self.groups[group] = (X, Y, Z, R, col, gl, mir, mv, sw[mv], ph[mv], np.minimum(cap, RMAX), kind, tu, air,
                              rmin, fade)

    def _refresh(self, cam, everything=False):
        """Rebuild the group whose turn it is (or all of them), then join the groups into the batch.
        To even out the load, the frames drawn go in threes: the sky is redrawn on the first, and a group
        of plants is rebuilt on each of the other two (so every plant is re-lit every 18 frames)."""
        az = 64.0 * math.floor(cam.cz / 64.0)
        if az != self._az and not everything:            # re-anchor: slide everything that is stored
            d = np.float32(az - self._az)
            for g in self.groups:
                if g is not None:
                    g[2][:] -= d
            if self.n:
                self.sZ = self.sZ - d
                self.mU = self.mU - d * np.float32(WIND[1])
            self.lights = [(x, y, z - float(d), c, r) for (x, y, z, c, r) in self.lights]
            if self.shadow is not None:
                self.gz0 -= float(d)
        self._az = az
        ph = self.rframe % 3
        turn = ((self.rframe // 3) * 2 + ph - 1) % NGROUP if ph else -1
        # (a group is also overdue when the camera has gone on a good way without it: after a jump of the
        # clock, or when frames are drawn only now and then)
        stale = [g for g in range(NGROUP) if everything or g == turn
                 or abs(cam.cz - self.gz[g]) > 2.5 or self.t - self.gt[g] > 4.0]
        # (and a few groups that hold plants just planted to fade in: they wait for that, see _appear)
        due = self._due - set(stale)
        while due and len(stale) < 4:
            stale.append(due.pop())
        self._due = due
        # (the shadows are cast afresh every 18 frames, and every third while a plant fades in: they come with it)
        shade = everything or turn == 0 or self.shadow is None or (ph == 0 and self.ifade.any())
        if not stale and not shade:
            self._dirty = False
            return
        if shade:
            self._shadows(cam)
        for g in stale:
            self._rebuild(cam, g)
            self.gz[g], self.gt[g] = cam.cz, self.t
        parts = [g for g in self.groups if g is not None]
        self.n = sum(len(g[0]) for g in parts)
        if parts:
            (self.sX, self.sY, self.sZ, self.sR, self.sC, self.sGL, self.sMIR) = (
                np.concatenate([g[i] for g in parts]) for i in range(7))
            offs = np.cumsum([0] + [len(g[0]) for g in parts])
            self.mIdx = np.concatenate([g[7] + o for g, o in zip(parts, offs)])
            self.mSW = np.concatenate([g[8] for g in parts])
            self.mPH = np.concatenate([g[9] for g in parts])
            self.sCAP = np.concatenate([g[10] for g in parts])
            k = np.concatenate([g[11] for g in parts])
            self.sLINE = (k == K_WOOD) | (k == K_BLADE) | (k == K_NODE) | (k == K_SPRAY)
            self.sSOLID = self.sLINE | (k == K_STONE)      # (what does not shrink from the lens, see _stamp)
            self.sDOME = ((k == K_LEAF) | (k == K_FLOWER) | (k == K_PAD)) & ~self.sLINE    # (see _plants)
            k[k == K_SPRAY] = K_LEAF                       # (a limb in a plume: covers like a limb, reads as foliage)
            self.sK = k
            self.nodes = np.flatnonzero(k == K_NODE)
            self.sTU = np.concatenate([g[12] for g in parts])
            self.sAIR = np.concatenate([g[13] for g in parts])
            self.sRMIN = np.concatenate([g[14] for g in parts])
            self.mU = self.sX[self.mIdx] * np.float32(WIND[0]) + self.sZ[self.mIdx] * np.float32(WIND[1])
            self.anymir = bool(self.sMIR.any())
        fl = [(g[15][0] + o, g[15][1]) for g, o in zip(parts, offs) if g[15] is not None] if parts else []
        self.fIdx = np.concatenate([a for a, _ in fl]) if fl else np.zeros(0, np.int64)
        self.fSlot = np.concatenate([b for _, b in fl]) if fl else np.zeros(0, np.int64)
        # hold the batch near its budget: thin every plant a little when the view is crowded
        self.lod_bias = float(np.clip(self.lod_bias * (self.budget / max(self.n, 1)) ** 0.25, 0.4, 1.0))
        self._dirty = False

    def _shadows(self, cam):
        """Soft shadow map on the floor: each plant's crown thrown along the moonlight.
        The map is anchored to the batch origin and covers the planted window."""
        bank, moon = self.bank, self.moon
        live = np.flatnonzero(self.ialive & self.iprim)
        self.gx0 = GCELL * math.floor((cam.cx - GNX * GCELL / 2) / GCELL)
        self.gz0 = GCELL * math.floor((cam.cz - self._az - ZBACK - 3.0) / GCELL)
        grid = np.zeros((GNZ, GNX), np.float32)
        self.lights = []
        if not len(live):
            self.shadow = np.ones((GNZ, GNX), np.float32)
            return
        mid = self.imodel[live]
        gs = 0.5 + 0.5 * np.clip(self.iG[live] / 0.85, 0.0, 1.0) ** 0.8
        dx = (self.ix[live] - self.gx0).astype(np.float32)
        dz = (self.iz[live] - self._az - self.gz0).astype(np.float32)
        Lx, Ly, Lz = moon.dir
        hl = math.hypot(Lx, Lz) + 1e-6
        ux, uz = -Lx / hl, -Lz / hl                       # shadows fall away from the moon
        cot = min(hl / max(Ly, 0.05), 1.9)
        cr = bank.crown[mid]
        yaw = self.iyaw[live]
        c, sn = np.cos(yaw), np.sin(yaw)
        sc = self.isc[live] * gs
        h = cr[:, 1] * self.iscy[live] * gs
        r = cr[:, 3] * sc
        reach = np.minimum(h * cot, 1.1 * h + 1.0)
        bx = dx + (cr[:, 0] * c + cr[:, 2] * sn) * sc + ux * reach
        bz = dz + (cr[:, 2] * c - cr[:, 0] * sn) * sc + uz * reach
        op = bank.meta["shadow"][mid] * self._shown(live)              # (a plant fading in casts a fading shadow)
        stretch = 1.0 + 0.35 * cot
        # scatter samples over each crown's ellipse (a sunflower spiral), enough to fill it
        cells = r * r * stretch * (math.pi / (GCELL * GCELL))
        m = np.clip((cells * 0.8).astype(np.int64), 4, 700)
        rep = lambda a: np.repeat(a, m)
        j = np.arange(int(m.sum())) - rep(np.cumsum(m) - m)
        rr = np.sqrt((j + 0.5) / rep(m)) * rep(r)
        th = j * 2.39996 + rep(self.iph[live])
        along = rr * np.cos(th) * stretch
        across = rr * np.sin(th)
        sx = rep(bx) + ux * along - uz * across
        sz = rep(bz) + uz * along + ux * across
        w = rep(op * cells / m)
        # the trunk's streak, from the foot of the plant out to the crown's shadow
        mt = np.clip((reach / 0.4).astype(np.int64), 1, 30)
        jt = (np.arange(int(mt.sum())) - np.repeat(np.cumsum(mt) - mt, mt) + 0.5) / np.repeat(mt, mt)
        tx = np.repeat(dx, mt) + np.repeat(ux * reach, mt) * jt
        tz = np.repeat(dz, mt) + np.repeat(uz * reach, mt) * jt
        tw = np.repeat(np.minimum(op, 0.6) * np.minimum(1.0, bank.meta["height"][mid] * 0.35), mt) * 0.7
        gx = (np.concatenate([sx, tx]) * (1 / GCELL)).astype(np.int64)
        gz = (np.concatenate([sz, tz]) * (1 / GCELL)).astype(np.int64)
        ok = (gx >= 0) & (gx < GNX) & (gz >= 0) & (gz < GNZ)
        np.add.at(grid, (gz[ok], gx[ok]), np.concatenate([w, tw])[ok])
        self.shadow = np.exp(-_blur(grid, 1)).astype(np.float32)
        # lamps: lights of the plants that carry one (batch coordinates), the ones ahead first
        lights = []
        for i in live[bank.meta["nlights"][mid] > 0]:
            cy, sy = math.cos(self.iyaw[i]), math.sin(self.iyaw[i])
            on = float(self._shown(i))                                 # (and a lamp fading in, a growing glow)
            for (lx, ly, lz, cr_, cg, cb, rad) in bank.models[self.imodel[i]].lights:
                z = float(self.iz[i] - self._az) + lz * cy - lx * sy
                if -8.0 < z - (cam.cz - self._az) < 46.0 and on > 0.0:
                    lights.append((float(self.ix[i]) + lx * cy + lz * sy, ly, z,
                                   np.array([cr_, cg, cb], np.float32) * (1.25 * on), rad))
        lights.sort(key=lambda L: abs(L[2] - (cam.cz - self._az) - 8.0))
        self.lights = lights[:5]

    def _shade_at(self, ox, oz):
        """How much moonlight reaches a plant standing at batch position (ox, oz):
        1 in the open, less under trees.  Sampled a step towards the moon, clear of its own shadow."""
        Lx, _, Lz = self.moon.dir
        hl = math.hypot(Lx, Lz) + 1e-6
        gx = np.clip(((ox + (Lx / hl * 1.2 - self.gx0)) * (1 / GCELL)).astype(np.int64), 0, GNX - 1)
        gz = np.clip(((oz + (Lz / hl * 1.2 - self.gz0)) * (1 / GCELL)).astype(np.int64), 0, GNZ - 1)
        return 0.45 + 0.55 * self.shadow[gz, gx]

    def _stamp(self, X, Y, Z, R, cap, cam, base_id, wob=None, rmin=0.0, solid=None, fade=None):
        """Project discs.  Those drawn a good two pixels wide or more go into the id buffer (nearest wins);
        the smaller ones are handed back, to be blended by coverage (see _soft).  Returns (depths, small ones).
        `fade` = (discs, factors): those are drawn that much smaller (plants fading in)."""
        W, H, f = cam.W, cam.H, cam.f
        dX = X - np.float32(cam.cx)
        dZ = Z - np.float32(cam.cz - self._az)
        zc = dX * np.float32(cam.sn) + dZ * np.float32(cam.cs)
        zs = np.maximum(zc, np.float32(ZNEAR))
        inv = np.float32(f) / zs
        sx = (dX * np.float32(cam.cs) - dZ * np.float32(cam.sn)) * inv + np.float32(W * 0.5)
        sy = np.float32(cam.hor) - (Y - np.float32(cam.eye)) * inv
        if wob is not None:                               # reflections shiver with the ripples
            sx = sx + wob * np.sin(sy * 0.9 + np.float32(self.t * 1.7)) * np.float32(0.35 + 0.004 * f)
        # (things about to brush the lens shrink away rather than fill the frame with flat plates)
        # (limbs, culms and stones are solid: shrunk, they would fall apart into a dotted pole)
        lens = np.clip(zc * 0.5 - 0.3, 0.3, 1.0)
        if solid is not None:
            lens = np.where(solid, np.float32(1.0), lens)
        rp = np.minimum(np.maximum(R * inv, rmin), cap) * lens
        if fade is not None:
            rp[fade[0]] *= fade[1]
        self._sxy, self._srp = (sx, sy), rp
        idx = np.flatnonzero((np.abs(sx - np.float32(W * 0.5)) < rp + np.float32(W * 0.5))
                             & (np.abs(sy - np.float32(H * 0.5)) < rp + np.float32(H * 0.5)) & (zc > ZNEAR)
                             & (rp > RPMIN))
        if not len(idx):
            return zc, None
        rp = rp[idx]
        # (close by, where everything sweeps past anyway, a disc is stamped from two pixels on: crisp;
        # further off only from a good two and a half: there stillness matters more than edge)
        big = rp >= np.where(zc[idx] < self.crisp, self.st_thr[0], self.st_thr[1])
        soft = None
        if not big.all():
            s = np.flatnonzero(~big)
            i = idx[s]
            soft = (i, sx[i], sy[i], rp[s], zc[i])
            big = np.flatnonzero(big)
            if not len(big):
                return zc, soft
            idx, rp = idx[big], rp[big]
        # key = depth (2 cm steps) in the high bits, the disc's number in the low ones
        key = ((np.minimum(zs[idx] * np.float32(ZK), 4095.0).astype(np.int32) << IDBITS)
               | (idx + base_id).astype(np.int32))
        lin = (sy[idx] + np.float32(PAD)).astype(np.int32) * self.Wp + (sx[idx] + np.float32(PAD)).astype(np.int32)
        buf = self.idbuf
        lv = np.searchsorted(self.st_thr, rp).astype(np.uint8)
        order = np.argsort(lv, kind="stable")
        bounds = np.searchsorted(lv[order], np.arange(len(self.st_lin) + 1))
        for L in range(1, len(self.st_lin)):
            a, b = bounds[L], bounds[L + 1]
            if a < b:
                o = order[a:b]
                offs = self.st_lin[L]
                np.minimum.at(buf, (lin[o][:, None] + offs[None, :]).ravel(), np.repeat(key[o], len(offs)))
        return zc, soft

    def _plants(self, img, cam):
        """Stamp the batch and the fauna, then paint the winners."""
        self.hy = self.hx = self.hgl = None
        self.small = []
        dyn = self.fauna.discs(cam) if self.fauna is not None else None
        n = self.n
        if not n and dyn is None:
            return
        t = self.t
        self.idbuf.fill(EMPTY)
        zc = zd = nxy = None
        if n:
            X, Z = self.sX, self.sZ
            if len(self.mIdx):
                amp = np.float32(0.5 + 0.25 * math.sin(t * 0.071) * math.sin(t * 0.031 + 1.0))
                ph = self.mPH + np.float32(t * 0.85)
                toss = 0.55 + np.sin(ph) + 0.35 * np.sin(ph * 2.3 + 1.0)
                g = self.gust
                if g is not None and g["c"] is not None:
                    # the gust's front: where it is, plants toss harder and lean with the wind
                    e = np.exp(-np.square((self.mU - np.float32(g["c"] - self._az * WIND[1])) * np.float32(1 / g["w"])))
                    e *= np.float32(g["now"])
                    disp = self.mSW * ((amp + 0.6 * e) * toss + 0.9 * e)
                else:
                    disp = self.mSW * (amp * toss)
                X, Z = X.copy(), Z.copy()
                X[self.mIdx] += disp * np.float32(WIND[0])
                Z[self.mIdx] += disp * np.float32(WIND[1])
            mir = self.sMIR if self.anymir else None
            # a plant fading in: its discs grow from nothing (as the root of how far it is in, so that the cover of
            # the small ones, blended by area, comes up evenly)
            fade = (self.fIdx, np.sqrt(self._shown(self.fSlot))) if len(self.fIdx) else None
            zc, soft = self._stamp(X, self.sY, Z, self.sR, self.sCAP, cam, 0, mir, self.sRMIN, self.sSOLID, fade)
            nxy, nrp = self._sxy, self._srp
            if soft is not None:
                self.small.append(soft + (self.sC, self.sGL, mir, self.sLINE, self.sTU, self.sAIR, self.sK))
        if dyn is not None:
            zd, soft = self._stamp(dyn[0], dyn[1], dyn[2], dyn[3], np.float32(3.0), cam, n)
            if soft is not None:
                self.small.append(soft + (dyn[4], None, None, dyn[6], None, None, dyn[5]))
        idv = self.idbuf.reshape(self.Hp, self.Wp)[PAD:PAD + cam.H, PAD:PAD + cam.W]
        hy, hx = np.nonzero(idv != EMPTY)
        if not len(hy):
            return
        pid = idv[hy, hx] & IDMASK
        if dyn is not None:                               # birds and petals: the ids past the batch
            k = np.flatnonzero(pid >= n)
            if len(k):
                c = dyn[4][pid[k] - n]
                kind = dyn[5][pid[k] - n]
                sh = dyn[6][pid[k] - n][:, None]          # (a silhouette: a fraction of what is behind it)
                img[hy[k], hx[k]] = np.where(sh < 1.0, img[hy[k], hx[k]] * sh, c)
                self.zbuf[hy[k], hx[k]] = zd[pid[k] - n]
                if self._kb:
                    self.kbuf[hy[k], hx[k]] = kind
                k = np.flatnonzero(pid < n)
                hy, hx, pid = hy[k], hx[k], pid[k]
        if n and self.anymir:
            m = self.sMIR[pid] > 0
            if m.any():
                # an upside-down disc only shows where the floor there is water, as a dim reflection
                r = np.flatnonzero(m)
                ry, rx_, rp = hy[r], hx[r], pid[r]
                if self.wmask is not None:
                    wm = self.wmask[np.maximum(ry - cam.gy0, 0), rx_] * (ry >= cam.gy0)
                    on = wm > 0.2
                    ry, rx_, rp, wm = ry[on], rx_[on], rp[on], wm[on]
                    tint = np.asarray(self.look["mirror"], np.float32)
                    img[ry, rx_] += (self.sC[rp] * tint - img[ry, rx_]) * (0.62 * wm)[:, None]
                r = np.flatnonzero(~m)
                hy, hx, pid = hy[r], hx[r], pid[r]
        if n and len(pid):
            col = self.sC[pid]
            # a near leaf or petal is a small rounded thing, not a flat coin: it darkens a little towards its rim
            # (the shade travels with the disc, so it adds form without adding flicker)
            r = nrp[pid]
            k = np.flatnonzero(self.sDOME[pid] & (r >= 1.8))
            if len(k) and DOME > 0:
                q = (np.square(hx[k] + np.float32(0.5) - nxy[0][pid[k]])
                     + np.square(hy[k] + np.float32(0.5) - nxy[1][pid[k]])) / np.square(r[k])
                col[k] *= (1.0 - np.float32(DOME) * np.minimum(q, 1.0))[:, None]
            img[hy, hx] = col
            self.zbuf[hy, hx] = zc[pid]
            self.hy, self.hx, self.hgl = hy, hx, self.sGL[pid]
            if self._kb:
                self.kbuf[hy, hx] = self.sK[pid]
                nd = self.nodes
                if len(nd):
                    # a bamboo joint lies inside its culm and seldom wins a pixel of its own: it is marked
                    # wherever its own culm is what shows
                    x, y = nxy[0][nd].astype(np.int32), nxy[1][nd].astype(np.int32)
                    ok = np.flatnonzero((x >= 0) & (x < cam.W) & (y >= 0) & (y < cam.H) & (zc[nd] > ZNEAR))
                    x, y, nd = x[ok], y[ok], nd[ok]
                    ok = np.abs(self.zbuf[y, x] - zc[nd]) < 0.1
                    self.kbuf[y[ok], x[ok]] = K_NODE

    def _soft(self, img, cam, haze):
        """Blend the discs too small to stamp.  Each adds its colour to the pixels round it, weighted by
        how much of them it covers: many small things in one pixel average out, which is what that pixel
        ought to show, and a thin stem slides across the pixels instead of jumping from one to the next.
        That is what keeps the far garden still while the camera drifts.
        The discs are fogged one by one, gathered in a few layers of depth, and the layers are laid
        over the picture from the farthest to the nearest; solid things in front hide them per pixel."""
        H, W, f, gy0 = cam.H, cam.W, cam.f, cam.gy0
        look, pl = self.look, self.planter
        HW = H * W
        zflat = self.zbuf.reshape(-1)
        parts = []
        for i, sx, sy, rp, z, C, GL, MIR, LINE, TU, AIR, KIND in self.small:
            xi = np.clip(sx.astype(np.int32), 0, W - 1)
            yi = np.clip(sy.astype(np.int32), 0, H - 1)
            p = yi * W + xi
            zt = z - np.float32(0.3)                      # the depth each is tested against the solid picture with
            # coverage: a disc's own area - or, on a limb (a string of discs a pixel apart), its width
            # (the fauna's are few and must be seen: they count double)
            w = 2.2 * math.pi * rp * rp if TU is None else np.where(LINE[i], 2.0 * rp, math.pi * rp * rp)
            mir = None
            if MIR is not None:
                mir = MIR[i]
                m = np.flatnonzero(mir > 0)
                if len(m):
                    # a reflection lies "under" the floor: it shows where the floor is water, if nothing is in front
                    ry = np.maximum(yi[m] - gy0, 0)
                    wm = self.wmask[ry, xi[m]] * (yi[m] >= gy0) if self.wmask is not None else 0.0
                    w[m] *= 0.62 * wm * (wm > 0.2)
                    zt[m] = self.zrow[np.minimum(ry, len(self.zrow) - 1)] - 0.35
            # what lies behind a solid pixel is left out here and now: in a thick garden that is every other one
            k = np.flatnonzero((zt < zflat[p]) & (w > 0.01))
            if not len(k):
                continue
            i, sx, sy, rp, z, zt, xi, yi = i[k], sx[k], sy[k], rp[k], z[k], zt[k], xi[k], yi[k]
            w = w[k].astype(np.float32)
            col = C[i]
            if TU is None:                                # (birds and petals: worked out here, they are few)
                sh = LINE[i][:, None]                     # (for the fauna this slot holds the silhouettes' shade)
                col = np.where(sh < 1.0, img[yi, xi] * sh, col)
                yw = np.abs(cam.eye + (cam.hor - sy) * z * np.float32(1.0 / f))
                row = np.clip((z + np.float32(cam.cz - pl.tab0 * DZ)) * (1 / DZ), 0, NTAB - 1).astype(np.int32)
                tu = np.exp(-np.square(z * np.float32(1.0 / 50.0)))
                air = tu * np.exp((-look["mistk"] * z) * pl.tab[:, T_MIST][row]
                                  * np.exp((yw + cam.eye) * np.float32(-0.5 / 3.2)))
            else:
                tu, air = TU[i], AIR[i]
            if mir is not None:
                mir = mir[k]
                col = np.where((mir > 0)[:, None], col * np.asarray(look["mirror"], np.float32), col)
            # the air between us and each disc (what _post does per pixel for the solid picture)
            col = col * air[:, None]
            col += (tu - air)[:, None] * self.sky.mist[xi]
            col += (1.0 - tu)[:, None] * haze[np.minimum(yi, gy0 - 1), xi]
            parts.append((sx, sy, rp, z, zt, w, col, np.zeros(len(k), np.float32) if GL is None else GL[i],
                          KIND[i], np.zeros(len(k), bool) if mir is None else mir > 0, yi * W + xi))
        self.sglow = None
        if not parts:
            return
        sx, sy, rp, z, zt, w, col, gl, kind, mirrored, pc = (
            a[0] if len(parts) == 1 else np.concatenate(a) for a in zip(*parts))
        # share each among the pixels round its centre: the four nearest for a speck, nine (with the
        # smooth weights of a quadratic spline) for one that is a pixel or two wide.  A nearer solid pixel
        # takes none.
        base = np.searchsorted(SLICES, z).astype(np.int64) * HW
        x, y = sx - np.float32(0.5), sy - np.float32(0.5)
        idx, wc, who, reach = [], [], [], None
        wide = rp > 0.62
        for sel, taps in ((np.flatnonzero(~wide), 2), (np.flatnonzero(wide), 3)):
            if not len(sel):
                continue
            xs, ys = x[sel], y[sel]
            if taps == 2:
                x0, y0 = np.floor(xs), np.floor(ys)
                fx, fy = xs - x0, ys - y0
                kx, ky = np.stack([1 - fx, fx], 1), np.stack([1 - fy, fy], 1)
            else:
                x0, y0 = np.rint(xs), np.rint(ys)
                fx, fy = xs - x0, ys - y0
                kx = np.stack([0.5 * np.square(0.5 - fx), 0.75 - fx * fx, 0.5 * np.square(0.5 + fx)], 1)
                ky = np.stack([0.5 * np.square(0.5 - fy), 0.75 - fy * fy, 0.5 * np.square(0.5 + fy)], 1)
                x0, y0 = x0 - 1, y0 - 1
            off = np.arange(taps, dtype=np.int32)
            xx = x0.astype(np.int32)[:, None] + off              # (n, taps): the columns, the rows
            yy = y0.astype(np.int32)[:, None] + off
            kx *= (xx >= 0) & (xx < W)
            ky *= ((yy >= 0) & (yy < H)) * w[sel][:, None]
            p = (np.clip(yy, 0, H - 1) * W)[:, :, None] + np.clip(xx, 0, W - 1)[:, None, :]
            wt = ky[:, :, None] * kx[:, None, :]
            wt *= zt[sel][:, None, None] < zflat[p]
            idx.append((p + base[sel][:, None, None]).ravel())
            wc.append(wt.ravel())
            who.append(np.repeat(sel, taps * taps))
            if self._kb and taps == 3:                    # (ASCII mode: which pixels each mass reaches, see below)
                reach = (p.ravel(), wt.ravel(), who[-1])
        idx, wc, who = np.concatenate(idx), np.concatenate(wc).astype(np.float64), np.concatenate(who)
        ns = len(SLICES) + 1
        nb = ns * HW
        wsum = np.bincount(idx, wc, nb)
        nz = np.flatnonzero(wsum > 1e-3)                  # the (layer, pixel) pairs that got anything
        wsum = wsum[nz]
        inv = 1.0 / np.maximum(wsum, 1.0)                 # (sum of colours x this = coverage x mean colour)
        csum = np.stack([np.bincount(idx, wc * col[who, c], nb)[nz] * inv for c in range(3)], 1)
        keep = (1.0 - np.minimum(wsum, 1.0))[:, None]
        # (and their mean depth: where a layer is all but solid, that is the depth of the pixel from now on - what
        # the fireflies, the birds and the glyphs test against)
        zmean = np.bincount(idx, wc * z[who], nb)[nz] / wsum
        pix = nz % HW
        bounds = np.searchsorted(nz, np.arange(ns + 1) * HW)
        flat = img.reshape(-1, 3)
        for k in range(ns - 1, -1, -1):
            a, b = bounds[k], bounds[k + 1]
            if a < b:
                p = pix[a:b]
                flat[p] = flat[p] * keep[a:b] + csum[a:b]
                s = np.flatnonzero(wsum[a:b] > 0.5)       # where a layer is all but solid it also counts as depth
                zflat[p[s]] = np.minimum(zflat[p[s]], zmean[a:b][s])
        if self._kb:
            # kinds for the glyphs.  Where the small things all but cover a pixel, the most telling of those
            # that reach it names it (a mass names its whole footprint; a stroke only the pixel it runs through,
            # and only if it is more than a hair: a haze of far twigs is a mass, not strokes)
            cover = np.bincount(pix, np.minimum(wsum, 1.0), HW)
            code = (_PRI[kind].astype(np.uint8) << 4) | kind          # (the greater wins: priority, then kind)
            stroke = _STROKE[kind]
            best = np.zeros(HW, np.uint8)
            if reach is not None:
                tp, tw, tn = reach
                t = np.flatnonzero((tw > 0.1) & ~(stroke | mirrored)[tn])
                np.maximum.at(best, tp[t], code[tn[t]])
            t = np.flatnonzero(~(stroke | mirrored) & (rp <= 0.62) & (w > 0.1))      # (and the specks among them)
            np.maximum.at(best, pc[t], code[t])
            best[cover < 0.4] = 0
            t = np.flatnonzero(stroke & (w > 0.36) & ~mirrored)
            np.maximum.at(best, pc[t], code[t])
            t = np.flatnonzero(best)
            self.kbuf.reshape(-1)[t] = best[t] & 15
        # what glows among them feeds the bloom: per pixel and layer, its colour times its mean glow
        tg = np.flatnonzero(gl[who] > 0)
        if len(tg) and len(nz):
            # (only the taps of what glows, mapped straight onto the pairs that got anything: nz is sorted)
            at = np.minimum(np.searchsorted(nz, idx[tg]), len(nz) - 1)
            ok = nz[at] == idx[tg]
            glow = np.bincount(at[ok], wc[tg[ok]] * gl[who[tg[ok]]], len(nz)) / wsum
            g = np.flatnonzero(glow > 0.01)
            self.sglow = (pix[g] // W, pix[g] % W, (csum[g] * (glow[g] * 0.36)[:, None]).astype(np.float32))

    # ------------------------------------------------------------------ the floor
    def _tex(self, tex, u, v):
        return tex[v.astype(np.int32) & 255, u.astype(np.int32) & 255]

    @staticmethod
    def _joints(s, w, gap):
        """Coverage of the dark joints of a paving with unit period, seen through a footprint w."""
        g = np.minimum(s, 1.0 - s)
        hw = np.maximum(w, 1e-3) * 0.5
        box = np.clip((np.minimum(g + hw, gap) - np.maximum(g - hw, -gap)) / (2 * hw), 0.0, 1.0)
        far = np.clip(w * 1.5 - 0.5, 0.0, 1.0)                           # too fine to resolve: its average
        return box + (2 * gap - box) * far

    def _ground(self, img, cam, mode, sky):
        gy0, H, W, f = cam.gy0, cam.H, cam.W, cam.f
        self.zbuf[:gy0] = 1e6
        self.wmask = None
        if gy0 >= H:
            return
        look, moon, pl, t = self.look, self.moon, self.planter, self.t
        zc = (f * cam.eye) / (self.ypix[gy0:, None] - cam.hor)          # depth of each floor row
        self.zbuf[gy0:] = zc
        self.zrow = zc[:, 0]
        xr = self.xr
        Xr = (xr * cam.cs + cam.sn) * zc                                 # floor point, relative to the camera
        Zr = (cam.cs - xr * cam.sn) * zc
        X = Xr + np.float32(cam.cx)
        Zl = Zr + np.float32(cam.cz % 512.0)                             # world z, wrapped to the texture period
        fz = zc * zc * (1.0 / (f * cam.eye))                             # metres of depth per pixel
        fx = zc * (1.0 / f)                                              # metres across per pixel
        # the path: distance from its centre line
        p0 = cam.cz / 27.0 + self.pph[0]
        p1 = cam.cz / 11.3 + self.pph[1]
        dp = X - (4.2 * np.sin(Zr * np.float32(1 / 27.0) + np.float32(p0 % 6.2831853))
                  + 1.7 * np.sin(Zr * np.float32(1 / 11.3) + np.float32(p1 % 6.2831853)))
        adp = np.abs(dp)
        mp = np.clip((PATH_HALF - adp) / (fx * 1.3 + 0.04) + 0.5, 0.0, 1.0)
        # what this stretch of garden is like (smooth along the walk, so one value per floor row)
        tz = np.float32(cam.cz - pl.tab0 * DZ - DZ * 0.5)
        rzc = np.clip((zc[:, 0] * cam.cs + tz) * (1 / DZ), 0, NTAB - 1.001)
        j = rzc.astype(np.int32)
        fr = (rzc - j)[:, None]
        rowp = pl.tab[j] * (1 - fr) + pl.tab[j + 1] * fr
        # lawn: broad patches, then finer tufting that fades before it can alias
        # (smooth textures sampled finely, so the nearest texel will do)
        nlow = self._tex(self.soft, X * 10.0 + Zl * 2.5, Zl * 10.0 - X * 2.5)
        nmid = self._tex(self.soft2, X * 48.0 - Zl * 9.0, Zl * 48.0 + X * 9.0) - 0.5
        nfin = self._tex(self.noise, X * 6.1 + 40.0, Zl * 6.1) - 0.5
        k2, k6 = np.clip(1.4 - fz * 2.3, 0.0, 1.0), np.clip(1.4 - fz * 6.1, 0.0, 1.0)
        det = nmid * k2 + nfin * k6
        la, lb = (np.asarray(c, np.float32) for c in look["lawn"])
        lawn = (la + (lb - la) * nlow[..., None]) * ((1.0 + 0.55 * det) * rowp[:, T_LAWN, None])[..., None]
        carpet = rowp[:, T_CARPET, None]
        if carpet.max() > 0.02:                                          # fallen petals: a fine pale speckle
            kp = np.clip(1.6 - fz * 9.0, 0.0, 1.0)                        # (single petals only close by)
            dens = np.minimum(carpet, 1.2) * (0.16 + 0.5 * nlow)
            speck = (self._tex(self.noise, X * 37.0, Zl * 11.0) > 1.0 - dens * 0.45) * kp + dens * 0.3 * (1 - kp)
            lawn += (np.asarray(look["petal"], np.float32) - lawn) * (speck * 0.9)[..., None]
        edge = np.clip(1.0 - np.abs(adp - PATH_HALF) / (0.10 + fx), 0.0, 1.0)
        pathc = np.asarray(look["path"], np.float32)
        path = pathc * (1.0 + 0.35 * det - 0.3 * edge)[..., None]
        stone = rowp[:, T_STONE, None]
        if stone.max() > 0.02:                                           # stepping stones with mossy joints
            jn = self._joints((Zl * (1 / 0.95) + nlow * 0.3) % 1.0, fz * (1 / 0.95), 0.08)
            jn = np.maximum(jn, np.clip((adp - 0.62) * 4.0, 0, 1) * 0.8)
            slab = pathc * (1.08 + 0.3 * det)[..., None]
            slab += (np.asarray(look["moss"], np.float32) * (1.0 + det)[..., None] - slab) * jn[..., None]
            path += (slab - path) * stone[..., None]
        board = rowp[:, T_BOARD, None]
        if board.max() > 0.02:                                           # a boardwalk over the water
            jn = self._joints((Zl * (1 / 0.24)) % 1.0, fz * (1 / 0.24), 0.07)
            wood = np.asarray(look["wood"], np.float32) * ((1.0 + 0.5 * nmid * k2) * (1.0 - 0.55 * jn)
                                                           * (1.0 - 0.5 * edge))[..., None]
            path += (wood - path) * board[..., None]
        alb = lawn + (path - lawn) * mp[..., None]
        # light: sky ambient + moonlight where no shadow falls
        gx = np.clip(((Xr + np.float32(cam.cx - self.gx0)) * (1 / GCELL)), 0, GNX - 1.01)
        gz = np.clip(((Zr + np.float32(cam.cz - self._az - self.gz0)) * (1 / GCELL)), 0, GNZ - 1.01)
        i0, j0 = gx.astype(np.int32), gz.astype(np.int32)
        fu, fv = gx - i0, gz - j0
        S = self.shadow
        sh = ((S[j0, i0] * (1 - fu) + S[j0, i0 + 1] * fu) * (1 - fv)
              + (S[j0 + 1, i0] * (1 - fu) + S[j0 + 1, i0 + 1] * fu) * fv)
        sh = 1.0 - (1.0 - sh) * (0.72 + 0.56 * nlow)                     # moonlight leaks through the crowns in patches
        amb = np.asarray(look["amb"], np.float32) * ((0.55 + 0.45 * moon.illum) * 0.72)
        key = moon.light * (0.35 + 0.65 * min(1.0, moon.dir[1] / 0.30)) * 0.62
        col = alb * (amb + (key * sh)[..., None] * KEYCOL)
        pool = 0.85
        zrow = zc[:, 0]
        for (lx, ly, lz, lc, lr) in self.lights[:4]:
            # only the floor rows a lamp can reach (rows run from far to near)
            lzc = (lx - cam.cx) * cam.sn + (lz - (cam.cz - self._az)) * cam.cs
            r1 = int(np.searchsorted(-zrow, -(lzc - 4.5 * lr) * 0.8, "right")) if lzc - 4.5 * lr > 0 else len(zrow)
            r0 = int(np.searchsorted(-zrow, -(lzc + 4.5 * lr) * 1.25, "left"))
            if r1 > r0:
                d2 = (Xr[r0:r1] + np.float32(cam.cx - lx)) ** 2 + (Zr[r0:r1] + np.float32(cam.cz - self._az - lz)) ** 2
                col[r0:r1] += alb[r0:r1] * ((pool / (1.0 + d2 * (1.0 / (lr * lr))) ** 1.5)[..., None] * lc)
        glow = rowp[:, T_GLOW, None]
        if glow.max() > 0.02:                                            # luminous moss in veins, and along the path
            vein = (1.0 - np.abs(2.0 * self._tex(self.soft, X * 22.0 + 13.0, Zl * 22.0 + 7.0) - 1.0)) ** 10
            # (a thin vein is a few texels wide: where a pixel spans more than that, its average glow takes over,
            # or the veins would crawl and sparkle as we walk)
            kv = np.clip(1.6 - np.maximum(fz, fx) * (22.0 * 1.2), 0.0, 1.0)
            vein = vein * kv + 0.09 * (1.0 - kv)
            vein = vein * (0.6 + 0.4 * np.sin(t * 0.5 + nlow * 9.0)) * (1 - mp) + edge * 0.5
            col += (vein * glow * np.exp(-zc * (1 / 30.0)))[..., None] * np.asarray(look["glow"], np.float32)
        # ---- water
        ww = pl.tab[:, T_WW]
        rz = np.clip((Zr + tz) * (1 / DZ), 0, NTAB - 1.001)
        i0 = rz.astype(np.int32)
        fr = rz - i0
        hw = ww[i0] * (1 - fr) + ww[i0 + 1] * fr
        if hw.max() > 0.12:
            wc = pl.tab[:, T_WC]
            cw = wc[i0] * (1 - fr) + wc[i0 + 1] * fr
            d = np.abs(np.where(pl.tab[:, T_BOTH][i0] > 0.5, adp - np.abs(cw), dp - cw))   # a pond each side, or one
            mw = np.clip((hw - 0.1 - d + 0.25 * nmid * k2) / (fx * 1.2 + 0.05) + 0.5, 0.0, 1.0) * (hw > 0.12)
            mw *= 1.0 - mp * board                                       # the boardwalk covers it
            wet = np.clip(1.0 - (d - hw) * 2.0, 0.0, 1.0) * (hw > 0.12) * (1 - mp)                # dark, wet banks
            col *= (1.0 - 0.4 * wet)[..., None]
            self.wmask = mw
            cols = mw.sum(0)
            if cols.sum() > 0.012 * W * H:                              # enough water in view to be heard
                self._wpan = (float((cols * self.xr[0]).sum() / cols.sum() / self.tanh), self.t)
            idx = np.flatnonzero(mw > 0.02)
            if len(idx):
                self._water(col, idx, mw, Xr, Zr, X, Zl, zc, fz, cam, sky)
        if self._kb:
            kb = self.kbuf[gy0:]
            kb[:] = K_LAWN
            kb[mp > 0.5] = K_PATH
            if self.wmask is not None:
                kb[self.wmask > 0.5] = K_WATER
        img[gy0:] = col

    def _water(self, col, idx, mw, Xr, Zr, X, Zl, zc, fz, cam, sky):
        """Shade the floor pixels `idx` (flat) as water: ripples tilt the surface, the view ray
        is reflected into the sky image, and the moon is caught as glitter."""
        W, f, t = cam.W, cam.f, np.float32(self.t)
        look, moon = self.look, self.moon
        xr, zr = Xr.ravel()[idx], Zr.ravel()[idx]
        x, z = X.ravel()[idx], Zl.ravel()[idx]
        row = idx // W
        lod = np.clip(1.5 - fz[row, 0] * 2.2, 0.15, 1.0)                 # far ripples blur together
        s1 = np.sin(x * 2.5 + z * 1.9 + t * 1.1)
        s2 = np.sin(z * 4.9 - x * 2.9 + t * 1.7)
        s3 = np.sin(x * 9.0 - z * 2.4 + t * 2.6) * lod
        sx = 0.030 * s1 - 0.018 * s2 + 0.020 * s3
        sz = (0.024 * s1 + 0.030 * s2 - 0.006 * s3) * lod
        inv = 1.0 / np.sqrt(xr * xr + cam.eye * cam.eye + zr * zr)
        vx, vy, vz = xr * inv, -cam.eye * inv, zr * inv
        vn = -sx * vx + vy - sz * vz                                      # view . normal, normal = (-sx, 1, -sz)
        rx, ry, rz = vx + 2 * vn * sx, vy - 2 * vn, vz + 2 * vn * sz
        rzc = np.maximum(rx * cam.sn + rz * cam.cs, 0.05)
        px = np.clip((W * 0.5 + f * (rx * cam.cs - rz * cam.sn) / rzc).astype(np.int32), 0, W - 1)
        py = np.clip((cam.hor - f * ry / rzc).astype(np.int32), 0, sky.shape[0] - 1)
        refl = sky[py, px]
        fres = np.clip(0.2 + 0.95 * (1.0 + vn) ** 5, 0.0, 1.0)[:, None]   # (-vn is the cosine of incidence)
        mx, my, mz = moon.dir
        cm = rx * mx + ry * my + rz * mz
        glit = np.exp((cm - 1.0) * 260.0) * (0.95 * moon.light) + np.exp((cm - 1.0) * 30.0) * (0.06 * moon.light)
        wcol = np.asarray(look["water"], np.float32) * (1 - fres) + refl * fres + glit[:, None] * MOONCOL
        flat = col.reshape(-1, 3)
        flat[idx] += (wcol - flat[idx]) * mw.ravel()[idx, None]

    # ------------------------------------------------------------------ air and light
    def _post(self, img, cam, mode, sky):
        H, W, f, gy0 = cam.H, cam.W, cam.f, cam.gy0
        look, pl = self.look, self.planter
        z = self.zbuf
        # height of each visible point above the floor, from its depth and its row
        yw = cam.eye + (cam.hor - self.ypix)[:, None] * z * (1.0 / f)
        np.clip(yw, 0.0, 40.0, out=yw)
        row = np.clip((z + np.float32(cam.cz - pl.tab0 * DZ)) * (1 / DZ), 0, NTAB - 1).astype(np.int32)
        mk = pl.tab[:, T_MIST][row]                                      # how misty that stretch of the garden is
        Tm = np.exp((-look["mistk"] * z) * mk * np.exp((yw + cam.eye) * (-0.5 / 3.2)))     # through the ground mist
        Tu = np.exp(-np.square(z * (1.0 / 50.0)))                       # far things dissolve into the sky behind them
        a = Tm * Tu
        img *= a[..., None]
        img += (Tu - a)[..., None] * self.sky.mist
        c = 1.0 - Tu
        haze = self._skyc[3]
        img[:gy0] += c[:gy0, :, None] * np.where(z[:gy0, :, None] > 1e5, sky, haze)     # (open sky stays itself)
        img[gy0:] += c[gy0:, :, None] * haze[-1]
        self.sglow = None
        if self.small:
            self._soft(img, cam, haze)
        self._shafts(img, cam, a, c)
        # bloom on everything luminous (gathered at half resolution)
        k = np.flatnonzero(self.hgl > 0) if self.hy is not None else ()
        if len(k) or self.sglow is not None:
            h2, w2 = (H + 1) // 2, (W + 1) // 2
            small = np.zeros((h2 * w2, 3), np.float32)
            if len(k):
                hy, hx = self.hy[k], self.hx[k]
                np.add.at(small, (hy >> 1) * w2 + (hx >> 1), img[hy, hx] * (self.hgl[k] * 0.36)[:, None])
            if self.sglow is not None:
                np.add.at(small, (self.sglow[0] >> 1) * w2 + (self.sglow[1] >> 1), self.sglow[2])
            small = _soften(_soften(small.reshape(h2, w2, 3)))
            img += np.repeat(np.repeat(small, 2, 0), 2, 1)[:H, :W]
        if self.fauna is not None:
            self.fauna.lights(img, cam, self.zbuf)
        img *= self.vig

    def _shafts(self, img, cam, a, c):
        """Moonbeams.  At half resolution: the open sky around the moon is the light, and every pixel
        gathers it along the line from itself to the moon, so gaps in the leaves throw rays into the
        mist and branches cut them.  The beams only show where there is air to scatter them.
        (They change slowly, so they are gathered afresh every third frame.)"""
        moon, look = self.moon, self.look
        k = look["shafts"] * moon.light
        if getattr(moon, "sx", None) is None or k <= 0.01 or min(cam.H, cam.W) < 16:
            return
        H, W = cam.H, cam.W
        b = self._beam
        if (b is None or b[0].shape != (H, W) or abs(self.rframe - b[1]) > 3
                or (self.rframe % 3 == 1 and self.rframe != b[1])):
            h2, w2 = (H + 1) // 2, (W + 1) // 2
            yy, xx = self.half_grid
            dx, dy = moon.sx * 0.5 - xx, moon.sy * 0.5 - yy
            R = 0.5 * cam.f
            d2 = dx * dx + dy * dy
            src = _soften((self.zbuf[::2, ::2] > 1e5).astype(np.float32))        # open sky, edges softened
            src *= np.exp(d2 * (-1.0 / (0.55 * R * R)))                          # ... as lit by the moon's glow
            acc = np.zeros((h2, w2), np.float32)
            for u in (0.3, 0.5, 0.68, 0.84, 0.95):
                acc += src[np.clip(yy + dy * u + 0.5, 0, h2 - 1).astype(np.int32),
                           np.clip(xx + dx * u + 0.5, 0, w2 - 1).astype(np.int32)]
            acc *= np.exp(np.sqrt(d2) * (-1.0 / (1.6 * R))) * (0.12 * k)
            self._beam = b = (np.repeat(np.repeat(_soften(acc), 2, 0), 2, 1)[:H, :W], self.rframe)
        # air between us and what we see: none in front of a near leaf, plenty before the far trees
        # (and the open sky has its own glow already)
        img += (b[0] * (1.0 - 0.8 * a) * (1.0 - 0.45 * c))[..., None] * np.array([0.62, 0.72, 0.92], np.float32)

    def _ascii(self, cv, img):
        """ASCII mode, drawn by what things are rather than by how bright each cell happens to be.
        Every pixel knows its kind (self.kbuf); a cell takes the more telling kind of its two pixels and then:
          * masses (foliage, blossom, stone, the moon) get a short ramp of that kind's own glyphs, picked by
            the light on them, which is first smoothed over the mass and then held (a level only changes when
            the light has really moved on), so a crown is a shaded form: sparse in its dark heart, dense on
            its moonlit side, and it does not seethe as the camera walks;
          * limbs, culms, stems and blades are strokes: | / \\ - by the way the stroke runs through its
            neighbours, + at a bamboo joint;
          * the calm surfaces (sky, lawn, path, water) stay blank cells whose colour is the picture; only what
            stands out of them is marked: a star, a tuft catching the moon, a glint on the water;
          * past arm's reach glyphs thin out with distance (ASCII_FAR), so a far tree is mostly the colour of its
            cells and a far culm a line of colour, and the near plants carry the detail;
          * the moon's face is a disc of bright cells with only its seas engraved in darker ink.
        A blank cell shows the true colour as its background; under a glyph the background gives up just the
        light the glyph's ink adds (_INK: how much of a cell each glyph covers), so every cell keeps the
        brightness of its colour.  The colour carries the picture - a crown is a coloured form, as in blocks
        mode - and the glyphs are its grain, not a dark wall of bright text."""
        lo, hi, pct, pct1 = self.ascii_tone
        if abs(self.t - self._at) > 0.3:                     # (not the frame after the last one: nothing to hold on to,
            self._alvl = self._aglyph = self._L0 = None      # and the eye opens on the scene as it is now)
        self._at = self.t
        top, bot = img[0::2], img[1::2]
        c = (top + bot) * 0.5
        m = c.max(-1)
        L = np.maximum(0.55 * (c @ LUMA) + 0.45 * m, 1e-5)   # the canvas's own measure of brightness
        kt, kb = self.kbuf[0::2], self.kbuf[1::2]
        ck = np.where(_PRI[kt] >= _PRI[kb], kt, kb)
        zmin = np.minimum(np.minimum(self.zbuf[0::2], self.zbuf[1::2]), 150.0)
        near = np.exp(-np.square(zmin * np.float32(0.02)))
        # the far garden is drawn quietly: past arm's reach glyphs thin out with distance, so far off a plant is
        # mostly the colour of its cells and the near ones carry the detail, as an eye resting on the path sees it
        quiet = np.exp(-np.square(np.maximum(zmin - 8.0, 0.0) * self.afar))
        moon = self.moon
        if getattr(moon, "sx", None) is not None:           # the moon's disc is a kind of its own
            R = moon.radius
            y0, y1 = max(0, int((moon.sy - R) / 2)), min(self.h, int((moon.sy + R) / 2) + 2)
            x0, x1 = max(0, int(moon.sx - R)), min(self.w, int(moon.sx + R) + 2)
            if y0 < y1 and x0 < x1:
                d2 = (np.square((np.arange(y0, y1) * 2 + 1 - moon.sy))[:, None]
                      + np.square(np.arange(x0, x1) + 0.5 - moon.sx)[None, :])
                sub = ck[y0:y1, x0:x1]
                sub[(d2 < (R - 0.4) ** 2) & (sub == K_SKY)] = K_MOON
        st = _STROKE[ck]
        if st.any():
            # A limb is a stroke where it stands clear, where it is stout, or where it runs on upright for a
            # good way (a trunk, a culm).  The odd bits of twig that show through a crown belong to the crown:
            # marked one by one they would litter it with / - \ .
            ms = np.pad(_MASS[ck], 1).view(np.int8)
            nm = (ms[:-2, :-2] + ms[:-2, 1:-1] + ms[:-2, 2:] + ms[1:-1, :-2] + ms[1:-1, 2:]
                  + ms[2:, :-2] + ms[2:, 1:-1] + ms[2:, 2:])
            keep = np.zeros_like(st)
            if st.shape[0] > 3:
                run = st[:-3] & st[1:-2] & st[2:-1] & st[3:]            # four in a column, from here down
                for d in range(4):
                    keep[d:d + len(run)] |= run
            sq = st[:-1, :-1] & st[1:, :-1] & st[:-1, 1:] & st[1:, 1:]   # stout: a 2 x 2 block of it
            keep[:-1, :-1] |= sq
            keep[1:, :-1] |= sq
            keep[:-1, 1:] |= sq
            keep[1:, 1:] |= sq
            ck[st & ~keep & (nm >= 3)] = K_LEAF
        plant = _PLANT[ck]
        # the black and the white point follow the scene, slowly, like an eye adapting
        # (greenery and what is bright of itself - blossom, lamps - each on its own scale: a bed of white
        # flowers must not turn every leaf around it into a dot)
        tone = _TONE[ck]
        if self._L0 is None or self.rframe % 2 == 0:
            Ls, ts = L[::2, ::2], np.where(plant & (near > 0.25), tone, 2)[::2, ::2]
            want = np.array([[lo, 0.5], [lo, 0.8]])
            sample = Ls[ts == 0]
            if len(sample) > 20:
                a, b = np.percentile(sample, (pct, pct1))
                want[0] = (min(max(a, lo), hi), min(max(b, 0.2), 0.9))
            sample = Ls[ts == 1]
            want[1] = (want[0, 0], min(max(np.percentile(sample, pct1), 0.4), 0.9) if len(sample) > 20 else 0.8)
            self._L0 = want if self._L0 is None else self._L0 + (want - self._L0) * 0.04
        # tone 0..1: for things, the logarithm of the light on them; for surfaces, how far a cell stands out
        lg = np.log(L)
        lg0 = np.log(self._L0[:, 0]).astype(np.float32)
        span = (1.0 / np.log(self._L0[:, 1] / self._L0[:, 0])).astype(np.float32)
        v = (lg - lg0[tone] - np.log(_KTH)[ck]) * span[tone]
        surf = _SURF[ck]
        vs = (lg - np.log(np.maximum(_soften(L), 1e-5))) * (1.0 / math.log(3.0)) * _KSURF[ck]
        vs *= L > 0.6 * self._L0[0, 0]
        sky = ck == K_SKY
        if sky.any():                                        # in the sky only a point of light counts: a star
            P = np.pad(L, 1, mode="edge")
            around = np.maximum(np.maximum(P[:-2, 1:-1], P[2:, 1:-1]), np.maximum(P[1:-1, :-2], P[1:-1, 2:]))
            vs = np.where(sky, (L / around - 1.04) * 2.0, vs)
        mass = _MASS[ck]
        if mass.any():
            # a mass is one texture: blossom or leaf, whichever most of the cells around are ...
            mf = mass.astype(np.float32)
            fl = _soften((ck == K_FLOWER).astype(np.float32))
            lf = _soften((ck == K_LEAF).astype(np.float32))
            crown = (ck == K_FLOWER) | (ck == K_LEAF)
            ck = np.where(crown, np.where(fl > 0.8 * lf, K_FLOWER, K_LEAF), ck).astype(np.uint8)
            # ... and its light is smoothed well over it, then its own light and shade are drawn out a
            # little (against the mean of a wider patch): a shaded form, not a sprinkle and not a slab
            a, b = _soften(v * mf), _soften(mf)
            sm = a / np.maximum(b, 1e-3)
            wide = _soften(_soften(a)) / np.maximum(_soften(_soften(b)), 1e-3)
            # (thin foliage - a cell with few of its kind round it: the edge of a crown, a spray of leaves against
            # the sky - is drawn lighter than the body of a mass, so sprays stay airy and do not fill up with ink)
            thin = THIN + (1.0 - THIN) * np.clip((b - 0.3) * 2.5, 0.0, 1.0)
            v = np.where(mass, (sm + MASS_LOCAL * (sm - wide)) * thin, v)
        v = np.where(surf, vs, v * (0.3 + 0.7 * near) * quiet)
        if MASS_GAMMA != 1.0:
            v = np.where(mass, np.clip(v, 0.0, 1.0) ** MASS_GAMMA, v)
        mk = ck == K_MOON
        if mk.any():
            # the moon's face is a plain bright disc of cells (its own colours); only its dark seas are marked,
            # with the lightest glyphs, so it keeps its features without turning into a ball of @
            v[mk] = 0.0
            mm = self.sky.mark
            if mm is not None:
                full = np.zeros((self.H, self.W), np.float32)
                y0, x0, mv = mm
                full[y0:y0 + mv.shape[0], x0:x0 + mv.shape[1]] = mv
                v[mk] = ((full[0::2] + full[1::2]) * np.float32(0.21))[mk]
        v = np.clip(v, 0.0, 1.0)
        x = v * (NL - 1)
        prev = self._alvl
        if prev is None or prev.shape != x.shape:
            prev = np.rint(x)
        lvl = np.where(np.abs(x - prev) > HYST, np.rint(x), prev)
        self._alvl = lvl
        li = lvl.astype(np.int32)
        glyph = _GLYPH[ck, li]                                # (code points: the canvas's cells seen as numbers)
        # strokes take their glyph from the way they run
        st = _STROKE[ck]
        st |= (ck == K_STONE) & ~mass_wide(ck == K_STONE)
        if st.any():
            P = np.pad(st, 1).view(np.int8)
            vert = P[:-2, 1:-1] + P[2:, 1:-1]
            up = P[:-2, 2:] + P[2:, :-2]                      # /  : up to the right, down to the left
            dn = P[:-2, :-2] + P[2:, 2:]                      # \\
            flat = P[1:-1, :-2] + P[1:-1, 2:]
            # upright unless it clearly runs otherwise: a slant needs both its neighbours on the slant (or to
            # be a bare end), a level run needs neighbours that are level too - a stray bit between two
            # culms is not a dash
            lev = np.pad(st & (vert == 0), 1).view(np.int8)
            level = (vert == 0) & (flat > 0) & (lev[1:-1, :-2] + lev[1:-1, 2:] == flat)
            sg = np.where((vert > 0) & (vert >= up) & (vert >= dn), _BAR,
                          np.where((up > dn) & ((up == 2) | (flat == 0)), _SLASH,
                                   np.where((dn > up) & ((dn == 2) | (flat == 0)), _BACK,
                                            np.where(level, _DASH, _BAR))))
            # a joint only where its culm runs on above and below it (a + among leaves, at the end of a culm or right
            # under another joint is noise)
            nd = ck == K_NODE
            if nd.any():
                ok = np.pad(st & ~nd, ((1, 1), (0, 0)))
                nd &= ok[:-2] & ok[2:]
            sg = np.where(nd, _PLUS, sg)
            sg = np.where((ck == K_BLADE) & (sg == _DASH), np.where(_PRI[kt] >= _PRI[kb], _TICK, _COMMA), sg)
            # (a far stem is a line of colour, not of glyphs; so is one deep in shade past arm's reach, where its
            # glyph would only add to the crowd of strokes and say nothing about the light)
            far = st & ((quiet < 0.3) | ((li < STROKE_MIN) & (zmin > 5.0)))
            st &= ~far
            glyph = np.where(st, sg, np.where(far, _BLANK, glyph))
            li = np.where(st, np.maximum(li, 2), li)
        # a cell only changes its glyph when the new one has been asked for two frames running: a glyph
        # that would flick to another and straight back simply stays
        held = self._aglyph
        if held is not None and held[0].shape == glyph.shape:
            show = np.where(glyph == held[0], glyph, held[1])
        else:
            show = glyph
        self._aglyph = (glyph, show)
        li = np.where(show == glyph, li, np.maximum(li, 1))
        cv.ch[:] = show.astype(np.uint32, copy=False).view("<U1")
        boost = np.where(m > 1e-4, np.power(np.maximum(m, 1e-4), -0.38), 0.0)[..., None]
        cv.fg[:] = np.clip(c * boost, 0.0, 1.0)
        if INK_BG:
            # under a glyph the background gives up as much light as the glyph's ink adds, so a cell of texture
            # keeps the brightness of its colour: a light glyph barely dims it, a dense one a good deal
            ink = _INK[np.minimum(show, len(_INK) - 1)]
            dim = np.clip((1.0 - ink * boost[..., 0]) / (1.0 - ink), self.bgfill, 1.0)
        else:
            dim = 1.0 - (1.0 - self.bgfill) * np.clip(li * (1.0 / 3.0), 0.0, 1.0) * (show != _BLANK)
        cv.bg[:] = np.clip(c * dim[..., None], 0.0, 1.0)
        mg = mk & (show != _BLANK)
        if mg.any():
            # (the moon's seas are engraved: darker ink on its face, which keeps its own colour)
            cv.bg[mg] = np.clip(c[mg], 0.0, 1.0)
            cv.fg[mg] = np.clip(c[mg] * 0.6, 0.0, 1.0)

    def draw_overlay(self, cv, mode):
        """ASCII mode: the birds that are only a cell or two wide, as glyphs of their own."""
        if mode != "ascii" or not self.w or (cv.w, cv.h) != (self.w, self.h) or self._cam0 is None:
            return
        zb = self.zbuf
        for x, y, z, text, cols in self.fauna.sprites(self._cam0):
            xm = min(max(x + len(text) // 2, 0), self.w - 1)
            if 0 <= y < self.h and z < zb[min(2 * y + 1, self.H - 1), xm] + 0.5:      # (not behind a tree)
                for i, ch in enumerate(text):
                    if 0 <= x + i < self.w:
                        dark = cv.bg[y, x + i] @ LUMA > 0.25          # (on the moon: a dark figure)
                        cv.put(x + i, y, ch, cols[i] * 0.12 if dark else cols[i])

    def render(self, cv, mode):
        t0 = time.perf_counter()
        img = self.draw_pixels(mode)
        if mode == "ascii" and self.w and (cv.w, cv.h) == (self.w, self.h):
            self._ascii(cv, img)
        else:
            cv.blit_pixels(img, mode, self.ramp, self.bgfill, gamma=self.gamma, floor=self.floor, edges=self.edges)
        # the cells keep their colours until they really change (see hold_cells); anything that breaks the
        # continuity of the frames (see _persist) or a change of mode or size starts afresh
        if HOLD > 0 and self.w and (cv.w, cv.h) == (self.w, self.h):
            self._held = hold_cells(self._held if self._cont and self._hmode == mode else None, cv, mode)
            self._hmode = mode
        else:
            self._held = None
        self.draw_overlay(cv, mode)
        self._rms = time.perf_counter() - t0               # (what a frame that also builds models may spend, see _grow)

    def _sky(self, img, cam, mode, force=False):
        """The sky rows of the frame.  The sky turns so slowly that it is redrawn every third frame - all but
        the moon: as the path turns, a bright disc moved in steps of three frames would judder, so a window
        round it is drawn afresh every frame and feathered into the sky kept from the last full drawing."""
        c = self._skyc
        if (force or c is None or c[0].shape[:2] != (cam.gy0, cam.W) or c[2] != mode or abs(self.rframe - c[1]) > 3
                or (self.rframe % 3 == 0 and self.rframe != c[1])):
            self.sky.draw(img, cam.gy0, cam, self.moon, self.t, self.look)
            sky = img[:cam.gy0].copy()
            # what far things fade into: the sky's own haze, never the moon or a star shining through a tree
            self._skyc = c = (sky, self.rframe, mode, np.minimum(sky, self.sky.mist * 1.25 + 0.015))
            return sky
        sky = c[0]
        m = self.moon
        if getattr(m, "sx", None) is not None:
            R = m.radius + 5.0
            y0, y1 = max(0, int(m.sy - R)), min(cam.gy0, int(m.sy + R) + 2)
            x0, x1 = max(0, int(m.sx - R)), min(cam.W, int(m.sx + R) + 2)
            if y1 - y0 > 6 and x1 - x0 > 6:
                sky = sky.copy()
                self.sky.draw(sky, cam.gy0, cam, m, self.t, self.look, win=(y0, y1, x0, x1))
        img[:cam.gy0] = sky
        return sky

    def draw_pixels(self, mode):
        img = self.image()
        if not self.w:
            return img
        cam = self._cam0 = self._cam()
        self.rframe += 1
        self._fresh = False                                # (from now on what arrives late fades in, see _grow)
        self._kb = mode == "ascii"
        if self._kb:
            self.kbuf[:cam.gy0] = K_SKY
        everything = self._dirty == "all" or self.shadow is None
        if self._dirty or everything:
            self._refresh(cam, everything)
        sky = self._sky(img, cam, mode, everything)
        self._ground(img, cam, mode, sky)
        self._plants(img, cam)
        if self.fauna is not None:
            self.fauna.paint_songbirds(img, cam)
        self._post(img, cam, mode, sky)
        self._persist(img, everything)
        return img

    def _persist(self, img, everything):
        """Keep a little of the last frame in this one (PERSIST), like the afterglow of a slow phosphor.  As the
        camera walks, fine detail close by - a rose on dark leaves, a willow's curtain - steps from pixel to pixel
        and back; blended with what was there it eases across instead of blinking, and steady things are untouched.
        Anything that breaks the continuity (a new garden, a resize, a gap in the frames) starts afresh."""
        p = self._prev
        self._cont = p is not None and p.shape == img.shape and not everything and 0.0 < self.t - self._pt < 0.25
        if self._cont:
            img *= np.float32(1.0 - PERSIST)
            p *= np.float32(PERSIST)
            img += p
            p[:] = img
        else:
            self._prev = img.copy()
        self._pt = self.t

    # ------------------------------------------------------------------ debug hooks
    def debug_show(self, names, dist=8.0, gap=3.0, G=None, scale=1.0):
        """Clear the garden, stop walking, and stand the named species in a row `dist` m ahead
        (G = growth clock, e.g. 0.3 sapling, 1.0 in flower; None = each plant's own)."""
        self.frozen = True
        self._clear()
        z = self.cz + dist
        px = float(self.path_x(z))
        for i, name in enumerate(names):
            self.spawn(name, px + (i - (len(names) - 1) / 2) * gap, z, 1 << 40, scale, yaw=0.6 + i * 1.1, G=G,
                       build=True)
        self._dirty = "all"

    def jump(self, metres=0.0, room=None):
        """Move the camera `metres` further along the path at once; the garden is replanted around it,
        starting in the given room (a key of garden_world.THEMES, e.g. "boardwalk", "pergola", "fern dell")."""
        self.cz += float(metres)
        self.planter.reset(self.variant_name, room)
        self.fauna.reset()
        self._clear()
        self.row_lo = self.row_hi = 0
        if self.w:
            self._fill()
            self._settle()                                 # (a debug hook: the room is there at once, all of it)
        self._dirty = "all"

    def spawn_bird(self, kind="flock"):
        """Bring on a bird now: "owl"; "songbird" (one flies in to the nearest perch ahead and sings);
        "flock" (any course), or a flock on a given course: "away", "toward", "cross", "moon"."""
        cam = self._cam()
        if kind == "owl":
            self.fauna.spawn_owl(cam)
        elif kind == "songbird":
            self.fauna.spawn_songbird(cam, near=True)
        else:
            self.fauna.spawn_flock(cam, mode=None if kind == "flock" else kind)

    def rest(self):
        """Ease to a stop now and stand a while, as the walk does by itself every minute or two (see _stroll)."""
        self.frozen = False
        self.stroll.update(state="slow", t=0.0, len=6.0)

    def petal_flurry(self):
        """A flurry of petals (or leaves) is shaken loose from the trees around the camera.
        (blow() sends the gust that does it by itself.)"""
        self.fauna.flurry = 1.0

    def set_moon(self, az=None, el=None, phase=None):
        """Pin the moon: azimuth and elevation in radians (az 0 = straight down the bay),
        phase 0..1 (0 new, 0.5 half, 1 full).  None releases that value to drift again."""
        for k, v in (("az", az), ("el", el), ("phase", phase)):
            if v is None:
                self.moon_fix.pop(k, None)
            else:
                self.moon_fix[k] = float(v)
        self._update_moon()
        self._dirty = "all"

    def stats(self):
        """What the current frame is made of."""
        return dict(plants=int((self.ialive & self.iprim).sum()), chunks=int(self.ialive.sum()), discs=int(self.n),
                    waiting=len(self.waiting), fading=int((self.ifade & self.iprim).sum()),
                    lod_bias=round(self.lod_bias, 3), models=len(self.bank.models), cz=round(self.cz, 1),
                    room=self.planter.zone_at(self.cz).name)
