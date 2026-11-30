# SPDX-License-Identifier: AGPL-3.0-or-later
"""ABYSSAL TANK - luminous animals drifting through a deep aquarium.

The scene owns the tank: the water gradient, the shafts of light and the dust
that shimmers in them, marine snow, the motes of light that animals shed, depth
fog, bloom, and the staging (who is on stage, where they enter, when they
leave).  The animals live in their own modules, one family each, and are built
from the toolkit in abyss_kit.py:

    abyss_jelly.py      the jellyfish (sea nettle, crystal, moon, Atolla, helmet)
    abyss_drifters.py   comb jellies, the siphonophore, the distant smack
    abyss_squid.py      squid (firefly, glass, jewel) and their far shoal
    abyss_whale.py      the humpback, its calf, and far whale shadows
    abyss_fish.py       a shoal of silver fish; lanternfish constellations
    abyss_deep.py       the anglerfish and the dumbo octopus

The first three variants are the jellyfish tank; "firefly squid", "whale song"
(open blue water that a humpback crosses every few minutes) and "midnight zone"
take the tank to the rest of the ocean, and in every variant something rare
passes now and then: a squid among the jellies, a far whale, a shoal.

A frame is built far to near.  The backdrop (water, shafts, distant snow) comes
first; then every animal, sorted by depth, composites itself; then near snow,
glints, bloom, a soft highlight shoulder and a vignette.  In blocks mode that
image is the picture.  ASCII mode is treated as a medium of its own: the image
handed to the canvas holds only the animals' light, so glyphs are chosen by them
alone, and draw_overlay() then lays the water and a soft glow under the glyphs
as cell backgrounds, steadies the letters, turns cells that a strand or an
outline dominates into stroke glyphs (| / - \\) that follow it, shows beads of
light as o, lets glints twinkle as . + *, and screens every glyph's colour over
the water behind it (a faint animal in a bright shaft is a pale mark, never a
dark one).  Species tables may hold a few ASCII-only keys (ascii_glass and the
like) where a body needs different weights to read as letters.

Staging.  One LEAD animal is the star: it is built for its closest approach
(radius Rg = min(0.26 H, 0.36 W) against the glass), opens the scene close up,
and over minutes drifts back into the water and comes forward again.  Behind it
swim one or two HEROES, a few MID animals, and a FAR layer of tiny ones; now and
then a RARE visitor crosses.  Sizes follow from depth (abyss_kit.size_at), so
every rank is smaller, dimmer, greyer and softer than the one in front of it.
STAGE below says which kinds fill which rank in which variant.

Adding an animal
----------------
1. Write a class that follows the Creature protocol (base class abyss_kit.Creature;
   abyss_kit.Swimmer adds the stage manners most animals want).  The scene does
   exactly this with it:

   construction   Cls(rng, W, H, look, kind=, R=, depth=, x=, y=, role=)
       rng     the scene's numpy Generator: the only source of randomness
       W, H    frame size in pixels (H is two pixels per text row)
       look    the variant's entry in LOOKS (water colours, haze, light)
       kind    its key in CREATURES (one class may serve several kinds)
       role    its rank: "lead", "hero", "mid", "far" or "rare"
       depth   1 = against the glass .. 0 = lost in the haze (a lead: its closest)
       R       body radius in pixels at that depth: Rg * size_at(depth), give or
               take 8 %, for the swimming ranks (times the variant's `star` for
               a lead); Rg * size for a rare visitor; 0.185 Rg, the largest
               member, for a far layer.  What "body radius" means is the
               animal's own business (a whale may be six of them long)
       x, y    where its centre starts, in pixels.  Lead, hero, mid: on stage when
               the scene opens (or it is staged by hand), otherwise `margin` body
               radii outside the frame (class attribute, 1.3 unless the class says
               more), below it or beside it - everything further from (x, y) than
               that must start out of sight by itself.  Rare: None unless staged by
               hand; it then picks its own entrance.  Far: no x, y, but n= (how
               many members the frame calls for) and the keyword arguments of its
               STAGE entry; rare visitors likewise get the "args" of theirs.
       A scene resize or a change of variant rebuilds the whole cast.
   update(dt, t, env)   advance by 0 <= dt <= 0.1 s; t is scene time and env the
                        tank's abyss_kit.Env.  Called once with dt = 0 right after
                        construction: the animal must be drawable from then on.
   draw(img, glow, t)   composite into img (H, W, 3) float32 and add emissive
                        light to glow (H, W, 3), which the scene blurs into bloom.
                        An abyss_kit.Cloud does both for translucent bodies made
                        of light points; env.paint() composites solid or shaded
                        patches (a flank, a mantle, a silhouette).  Colours are
                        the animal's own business: pass them through
                        env.fog(rgb, depth) to sink them into the haze.  Cloud and
                        paint() take care of ASCII mode, where img holds no water
                        (see above); code that writes to img by itself must scale
                        its light by env.gain and multiply env.shade (when not
                        None) by its transparency, or water shows through the body.
                        For ASCII line art declare lines with env.stroke(), beads
                        with env.bead(), and place hair-thin lines at env.crisp().
   attributes the scene reads
       depth      far-to-near drawing order (sorted every update: it may change slowly)
       kind, role as given to the constructor (a kind already on stage is picked less often)
       cost       rough number of light points drawn per frame; nobody new is sent
                  on stage while the cast's total exceeds LOAD points per pixel
       leaving    True from the moment it heads out: the director sends a successor
       done       True once all of it is out of the frame for good: it is dropped
       target     (x, y) the scene would like it to drift toward (set at spawn)
       roams      class attribute, True if it honours Swimmer.roam() (see abyss_kit):
                  only such an animal approaches and retreats when it is the lead
       entry      class attribute, "side" if it must never rise from below (a whale)
       haunt      class attribute, (top, bottom) in fractions of the frame height where
                  it likes to be, or None: the scene then places it by its size
   methods the scene calls (Creature has neutral defaults for all of them)
       leave()           head out of the frame now (animals normally decide that for
                         themselves when their time is up; the scene never insists)
       extent()          (x, y, radius) of its body, used to keep animals apart
       nudge(dvx, dvy)   a small change of velocity, easing it away from a neighbour
       linger(seconds)   do not leave for at least that long
       settle(env)       optional: get comfortable when the scene opens with it on
                         stage (e.g. let strands find their drift)
       roam(far, ...)    only if `roams`: approach and retreat from now on
       meet(other, gap)  another animal is passing close (squid answer with a flare)
       song()            optional: (level, pan) while a whale is in view; the scene then
                         emits the audio event "whale", which the ambience answers
       flash()           optional debug hook: show its rare light display now

   env gives it the water's motion (env.flow), the light shafts (env.rays,
   env.light), depth fog (env.fog, env.veil), solid compositing (env.paint), local
   light (env.lamp falls on the snow, env.halo glows in the water), a free spot to
   swim to (env.spot), glints to shed (env.shed) and ASCII line art (env.stroke,
   env.bead, env.crisp).  Everything is documented in abyss_kit.

2. Register the class in CREATURES and add its kind to the cast lists in STAGE.
   Nothing else in the scene needs to know about it.

Debug hooks: scene.stage(kind, depth, x, y) puts any kind on stage at once,
scene.visit(kind) sends in a rare visitor (any kind that some variant lists as
one), scene.clear() empties the stage, scene.pinwheel() starts every light
display on stage (the Atolla pinwheel, a squid's flare, the shoal's light show).

The staging - one large, detailed jellyfish among smaller, dimmer ones - was
inspired by the reel "ASCII Jellyfish" by dwcminh.ascii, which the owner linked
(https://www.instagram.com/p/Dfv8tyuSaig/); this is an independent
implementation that shares no code with it.
"""

import math

import numpy as np

from .base import Scene
from . import abyss_deep, abyss_drifters, abyss_fish, abyss_jelly, abyss_squid, abyss_whale
from .abyss_kit import Env, F, size_at
from ..util import periodic_noise

LOOKS = {
    # water at the top and in the deep, the colour of the light shafts and their strength, snow tint, and the
    # haze that distant animals sink into
    "bioluminescence": dict(top=(0.015, 0.075, 0.14), deep=(0.0, 0.008, 0.025), ray=(0.05, 0.11, 0.13),
                            rays=1.0, snow=(0.75, 0.9, 1.0), haze=(0.02, 0.09, 0.16)),
    "moon jellies": dict(top=(0.03, 0.10, 0.17), deep=(0.0, 0.015, 0.04), ray=(0.08, 0.12, 0.15),
                         rays=1.5, snow=(0.8, 0.9, 1.0), haze=(0.04, 0.12, 0.2)),
    "deep ember": dict(top=(0.04, 0.03, 0.08), deep=(0.006, 0.0, 0.015), ray=(0.09, 0.05, 0.09),
                       rays=0.55, snow=(1.0, 0.8, 0.75), haze=(0.06, 0.03, 0.09)),
    "firefly squid": dict(top=(0.012, 0.045, 0.125), deep=(0.0, 0.004, 0.022), ray=(0.035, 0.065, 0.13),
                          rays=0.75, snow=(0.7, 0.85, 1.0), haze=(0.02, 0.065, 0.17)),
    "whale song": dict(top=(0.03, 0.15, 0.26), deep=(0.0, 0.02, 0.06), ray=(0.09, 0.14, 0.16),
                       rays=1.7, snow=(0.8, 0.92, 1.0), haze=(0.045, 0.15, 0.25)),
    "midnight zone": dict(top=(0.004, 0.012, 0.032), deep=(0.0, 0.001, 0.007), ray=(0.02, 0.035, 0.06),
                          rays=0.0, snow=(0.75, 0.85, 1.0), haze=(0.012, 0.03, 0.07)),
}

# kind -> class following the Creature protocol
CREATURES = {**abyss_jelly.KINDS, **abyss_drifters.KINDS, **abyss_squid.KINDS, **abyss_whale.KINDS,
             **abyss_fish.KINDS, **abyss_deep.KINDS}

# Who is on stage in each variant.  The cast has five ranks:
#   lead    the star: ONE big animal, built at its closest size, that approaches and retreats over minutes
#           (if its class `roams`) and stays for several minutes; the scene opens with the first kind listed
#   hero    a second rank of fairly big animals a step back
#   mid     smaller ones further back
#           -> these three are lists of (kind, weight) to draw from; depths per rank are in DEPTHS
#   far     background layers that stay for good: (kind, keyword arguments for its constructor; "thin" scales
#           how many members the layer gets)
#   rare    visitors, one on stage at a time, each a dict: kind; every = seconds between visits (shortest,
#           longest); depth = (lowest, highest): below 0.73 to pass behind the lead, which roams between
#           0.75 and 1; optionally size (radius in units of Rg, default 0.5) and args (constructor keywords)
#   crowd   how busy the variant is (scales the number of mid and far animals)
#   star    optional: size of the lead relative to the usual (flat species may come closer; default 1)
#   depths  optional: {rank: (lowest, highest)} instead of DEPTHS, or several such ranges to choose between, each
#           with an optional third number, its weight (a whale passes near, at mid distance or far off); the scene
#           opens with the first range
#   want    optional: {rank: how many} instead of what the frame's size suggests
#   gap     optional: {rank: (shortest, longest)} seconds the rank stays empty between two animals (a whale
#           passes, then the water is left to the shoals for a while)
# A new variant needs an entry here, one in LOOKS, and its name appended to Abyss.variants (appended: saved
# state stores the variant's index).  A far "smack" also wants a style from abyss_drifters.SMACKS.
STAGE = {
    "bioluminescence": dict(
        lead=(("nettle", 4.0), ("crystal", 1.5)),
        hero=(("crystal", 2.5), ("comb", 2.5), ("nettle", 2.0)),
        mid=(("crystal", 3.0), ("comb", 3.0), ("nettle", 2.0)),
        far=(("smack", dict(style="mixed")),), crowd=1.0,
        rare=(dict(kind="siphonophore", every=(200.0, 420.0), depth=(0.62, 0.72)),
              dict(kind="firefly", every=(160.0, 340.0), depth=(0.6, 0.7), size=0.4),
              dict(kind="shadow", every=(200.0, 420.0), depth=(0.12, 0.2), size=0.22),
              dict(kind="shoal", every=(180.0, 380.0), depth=(0.4, 0.55), size=0.34))),
    "moon jellies": dict(
        lead=(("moon", 1.0),), hero=(("moon", 1.0),), mid=(("moon", 1.0),),
        far=(("smack", dict(style="moon")),), crowd=1.6, star=1.22,
        rare=(dict(kind="shadow", every=(180.0, 380.0), depth=(0.12, 0.2), size=0.24),
              dict(kind="shoal", every=(160.0, 340.0), depth=(0.4, 0.55), size=0.34),
              dict(kind="glass", every=(200.0, 420.0), depth=(0.6, 0.7), size=0.4))),
    "deep ember": dict(
        lead=(("atolla", 3.0), ("helmet", 2.0)), hero=(("atolla", 1.0), ("helmet", 1.0)),
        mid=(("atolla", 1.0), ("helmet", 1.0)),
        far=(("smack", dict(style="ember")),), crowd=0.8,
        rare=(dict(kind="jewel", every=(160.0, 340.0), depth=(0.6, 0.7), size=0.42),
              dict(kind="lanterns", every=(180.0, 380.0), depth=(0.45, 0.6), size=0.3),
              dict(kind="shadow", every=(220.0, 460.0), depth=(0.12, 0.2), size=0.22, args=dict(species="sperm")))),
    "firefly squid": dict(
        lead=(("firefly", 1.0),), hero=(("glass", 2.0), ("firefly", 1.0)), mid=(("firefly", 3.0), ("glass", 1.0)),
        far=(("squidshoal", {}),), crowd=1.0,
        rare=(dict(kind="shadow", every=(180.0, 380.0), depth=(0.12, 0.2), size=0.24, args=dict(species="sperm")),
              dict(kind="siphonophore", every=(220.0, 460.0), depth=(0.62, 0.72)),
              dict(kind="lanterns", every=(180.0, 380.0), depth=(0.45, 0.6), size=0.3))),
    "whale song": dict(
        lead=(("humpback", 1.0),), hero=(("shoal", 1.0),), mid=(("shoal", 1.0),),
        far=(), crowd=1.0, star=1.45, depths=dict(lead=((0.46, 0.6, 2.0), (0.93, 1.0, 2.0), (0.3, 0.38, 1.0))),
        want=dict(hero=1, mid=2), gap=dict(lead=(20.0, 55.0)),
        rare=(dict(kind="shadow", every=(120.0, 260.0), depth=(0.12, 0.2), size=0.22),
              dict(kind="siphonophore", every=(260.0, 520.0), depth=(0.62, 0.72)))),
    "midnight zone": dict(
        lead=(("angler", 1.0),), hero=(("dumbo", 1.0),), mid=(("lanterns", 1.0),), want=dict(mid=2),
        far=(("lanterns", dict(thin=0.55)), ("smack", dict(style="ember", thin=0.35))), crowd=1.0,
        rare=(dict(kind="jewel", every=(150.0, 320.0), depth=(0.6, 0.7), size=0.42),
              dict(kind="siphonophore", every=(200.0, 420.0), depth=(0.62, 0.72)))),
}
# depth range of each swimming rank (1 = against the glass); sizes follow from abyss_kit.size_at(depth)
DEPTHS = {"lead": (0.95, 1.0), "hero": (0.6, 0.68), "mid": (0.38, 0.52)}
RANKS = ("lead", "hero", "mid")
LUMA = np.array([0.2126, 0.7152, 0.0722], F)


def _blur(img, r):
    """Fast box blur along both axes (cumulative sums), applied twice ~ gaussian."""
    for _ in range(2):
        for ax in (0, 1):
            n = img.shape[ax]
            c = np.cumsum(img, axis=ax)
            pad = [(0, 0)] * img.ndim
            pad[ax] = (r + 1, r)
            c = np.pad(c, pad, mode="edge")
            if ax == 0:
                c[:r + 1] = 0
                img = (c[2 * r + 1:2 * r + 1 + n] - c[:n]) / (2 * r + 1)
            else:
                c[:, :r + 1] = 0
                img = (c[:, 2 * r + 1:2 * r + 1 + n] - c[:, :n]) / (2 * r + 1)
    return img


class Abyss(Scene):
    key = "abyss"
    title = "ABYSSAL TANK"
    subtitle = "bioluminescent fauna, aquarium deck"
    kind = "pixels"
    variants = ("bioluminescence", "moon jellies", "deep ember", "firefly squid", "whale song", "midnight zone")
    ambience = "deepsea"
    # ASCII conversion (see Canvas.blit_pixels; in ASCII mode it only ever sees the animals' light).
    # The ramp runs from thin upright marks, so a faint strand reads as a line, to dense letters.
    ramp = " .':;!il|I1tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@"
    gamma = 2.0                    # > 1: only the truly bright parts get the dense letters
    floor = 0.08                   # bloom stays below it: a glow behind the glyphs, not a field of dots
    bgfill = 0.26                  # (superseded: draw_overlay lays its own glow behind the glyphs, see FILL)
    edges = 0.0                    # the scene draws its own outlines (draw_overlay)

    GLINTS = 192                   # size of the glint pool
    STRIP = 4096                   # samples in a light-shaft strip (a power of two)
    LOAD = 2.3                     # light points per pixel above which no newcomers are sent on stage
    ASCII_GAIN = 2.5               # ASCII: exposure of animal light (glyphs want bright colours)
    ASCII_FAR = (0.1, 0.4)         # ASCII: depth at which that exposure is down to 1, and the range it grows over
    ASCII_WATER = 0.9              # ASCII: brightness of the water behind the glyphs
    ASCII_BLOOM = 0.4              # bloom strength in ASCII mode (0.9 in blocks mode)
    # ASCII: the share of a cell's light that glows behind its glyph: FILL[0] inside a big bright body (it
    # fades in as the brightness of the neighbourhood rises from FILL[3] to FILL[4], so small animals are
    # glyphs on water instead of lit boxes), and FILL[1] for the faintest light (halved at brightness
    # FILL[2]), which keeps the bloom as a soft halo
    FILL = (0.26, 0.26, 0.05, 0.12, 0.4)
    INK_MIN = 0.05                 # ASCII line art: least stroke light in a cell ...
    INK_SHARE = 0.5                # ... and least share of the cell's light for a stroke glyph
    INK_FLAT = 0.9                 # ... (more for level strokes, which clutter a bright body)
    INK_FG = 1.2                   # stroke glyphs are thin: lift their colour a little
    INK_BOLD = 0.3                 # ... and the brightness below which a hair-thin strand gets no stroke glyph
    INK_HOLD = (1.2, 0.65)         # ... those thresholds times this for a cell that becomes a stroke / stays one
    BEAD_MIN = 0.8                 # ASCII: least light of a bead (Env.bead) that shows as a round glyph ...
    BEAD_SHARE = 0.6               # ... and its least share of the cell's light
    # ASCII steadiness.  A cell's letter changes only once its ramp level has moved by STICK[0] steps or by STICK[1]
    # times itself, whichever is more (a share: a slow pulse or the speckle of a moving cloud must not make the dense
    # letters boil).  The faintest marks are nimbler (0.45 + 0.5 steps per level): a lone '.' can still go blank
    STICK = (2.5, 0.28)
    TURN = 0.85                    # ... how far a line must turn (1 = 45 degrees) before its stroke does
    LEVEL_HOLD = 0.1               # ... and how far a level line must move in its cell before _ - ~ change over
    STROKES = np.array(["-", "\\", "|", "/"])
    SPARKS = np.array([".", "+", "*"])

    def __init__(self, app=None, seed=None):
        super().__init__(app, seed)
        self.env = Env(self.rng)
        self.env._shed, self.env._spot = self._shed, self._spot
        self.cast = []
        self.song_t = 0.0
        # the light shafts are two looping strips, read by the angle each pixel is seen at from the
        # light source and multiplied while they slide past each other: a row of soft shafts of all
        # widths (one per slot, jittered, so that a few are always in view), and a slow swell with a
        # fine grain, which makes every shaft breathe and gives it streaks
        rng, n, k = self.rng, self.STRIP, 9
        x = np.arange(n) / n
        shafts = np.zeros(n)
        for c in (np.arange(k) + rng.uniform(0.15, 0.85, k)) / k:
            d = (x - c + 0.5) % 1.0 - 0.5
            shafts += rng.uniform(0.45, 1.0) * np.exp(-(d / rng.uniform(0.012, 0.04)) ** 2)
        swell = periodic_noise(1, n, beta=2.6, seed=int(rng.integers(1 << 30)))[0]
        grain = periodic_noise(1, n, beta=1.6, seed=int(rng.integers(1 << 30)))[0]
        self.strips = (shafts.astype(F), ((0.3 + 0.7 * swell) * (0.75 + 0.5 * grain)).astype(F))

    # ------------------------------------------------------------------ setup
    def resize(self, w, h):
        W, H = w, h * 2
        self.W, self.H = W, H
        rng, env = self.rng, self.env
        env.W, env.H, env.t = W, H, self.t
        env.unit = min(H, 0.6 * W) / 96.0                  # a narrow frame moves like a small one
        look = self.look = LOOKS[self.variant_name]
        env.haze = np.array(look["haze"], F)
        yy, xx = np.mgrid[0:H, 0:W].astype(F)
        g = (yy / max(1, H - 1)) ** 0.8
        self.water = np.array(look["top"], F) * (1 - g[..., None]) + np.array(look["deep"], F) * g[..., None]
        vx, vy = (xx - W / 2) / (W / 2), (yy - H / 2) / (H / 2)
        self.vig = (1.0 - 0.28 * np.clip(vx * vx * 0.6 + vy * vy * 0.5, 0, 1.2)).astype(F)[..., None]
        self.vig_cell = (self.vig[0::2, :, 0] + self.vig[1::2, :, 0]) * (0.125 * self.ASCII_WATER)   # per cell
        # light shafts fan out from a point above the frame: per-pixel angle -> index into the noise strips
        ang = np.arctan2(xx - W * 0.38, yy + H * 0.9)
        self.ray_i = (ang * (0.322 * self.STRIP)).astype(np.int32)
        self.ray_j = (ang * (0.508 * self.STRIP) + 1200).astype(np.int32)
        self.ray_fall = (np.clip(1.0 - yy / (H * 0.97), 0, 1) ** 1.5 * look["rays"]).astype(F)
        self.ray_rgb = np.array(look["ray"], F) * 2.2
        self.rays = env.rays = np.zeros((H, W), F)
        self.back = np.zeros((H, W, 3), F)                 # water + shafts + far snow, redrawn every frame
        self.shade = np.ones((H, W), F)                    # ASCII: how much of it shows through the animals
        self.glow = np.zeros((H, W + (W & 1), 3), F)       # light to bloom (even width: halved for the blur)
        self.ink = np.zeros((6, h * w), F)                 # ASCII line art accumulators (see Env.stroke)
        self.stick = np.full((h, w), -9.0, F)              # ASCII: ramp level each cell showed last frame,
        self.inked = np.zeros((h, w), bool)                #        whether it showed a stroke,
        self.turn = np.full((h, w), -1, np.int8)           #        which way that stroke ran,
        self.lev = np.full((h, w), -1, np.int8)            #        and where a level one sat (0 ~, 1 -, 2 _)
        # marine snow: x, y, depth, phase.  The first `nd` are dust: far, slow motes that only show where
        # a shaft of light catches them, which makes the shafts shimmer
        ns, nd = max(8, int(W * H / 150)), int(W * H / 55)
        depth = np.concatenate([rng.uniform(0.05, 0.3, nd), rng.uniform(0.15, 1.0, ns) ** 1.3])
        self.snow = np.column_stack([rng.uniform(0, W, ns + nd), rng.uniform(0, H, ns + nd), depth,
                                     rng.uniform(0, 6.28, ns + nd)])
        self.dust = np.arange(ns + nd) < nd
        self.floc = (rng.random(ns + nd) < 0.07) & ~self.dust
        # glints: x, y, vx, vy, life, life0, phase; colours apart
        self.gl = np.zeros((self.GLINTS, 7))
        self.gl_rgb = np.zeros((self.GLINTS, 3), F)
        self.gl_i = 0
        self.sparks = None
        self._populate()

    def on_variant(self):
        if self.w:
            self.resize(self.w, self.h)

    # ------------------------------------------------------------------ staging
    def _sizes(self):
        """Radius in pixels of a lead animal against the glass (the scale every other size derives from),
        and how many heroes and mid animals the frame holds beside the one lead."""
        W, H = self.W, self.H
        Rg = min(H * 0.26, W * 0.36)
        heroes = 1 if W > 5.0 * Rg and H >= 60 else 0
        heroes = min(3, max(heroes, int(W / (11.0 * Rg))))         # a very wide, low frame has room for more
        return Rg, heroes, int(np.clip(round(W * H / 6500), 1, 4))

    def _populate(self):
        """Open the scene with a full stage (nothing has to swim in first)."""
        rng, W, H = self.rng, self.W, self.H
        plan = STAGE[self.variant_name]
        self.cast = []
        Rg, nh, nm = self._sizes()
        self.want = {"lead": 1, "hero": nh, "mid": int(round(nm * min(1.5, plan["crowd"])))}
        self.want.update(plan.get("want", {}))
        self.cool = dict.fromkeys(RANKS, 0.0)
        self.pause = {role: float(rng.uniform(*gap)) for role, gap in plan.get("gap", {}).items()}
        for kind, kw in plan["far"]:
            self._far(kind, kw)
        for role in RANKS:                                  # (the scene opens with the variant's signature
            for _ in range(self.want[role]):                # animal as its star: the first kind in the list)
                self._spawn(role, kind=plan[role][0][0] if role == "lead" and role in plan else None, initial=True)
        self.rare_t = float(rng.uniform(90, 240)) if plan["rare"] else math.inf     # the first visit comes early

    def _far(self, kind, kw):
        """Add a background layer: one creature that stands for the whole distant crowd."""
        W, H = self.W, self.H
        n = int(np.clip(W * H / 1500.0 * STAGE[self.variant_name]["crowd"] * kw.get("thin", 1.0), 3, 34))
        return self._add(CREATURES[kind](self.rng, W, H, self.look, kind=kind, R=max(1.5, self._sizes()[0] * 0.185),
                                         depth=0.3, role="far", n=n, **{k: v for k, v in kw.items() if k != "thin"}))

    def _pick(self, role):
        """A kind for the rank, weighted, and less likely the more of that kind are already on stage."""
        plan = STAGE[self.variant_name]
        kinds, wts = zip(*(plan.get(role) or plan["hero"]))
        have = [getattr(c, "kind", None) for c in self.cast]
        wts = np.array([w / (1.0 + 2.5 * have.count(k)) ** 2 for k, w in zip(kinds, wts)])
        return kinds[int(self.rng.choice(len(kinds), p=wts / wts.sum()))]

    def _spot(self, who=None, R=0.0, haunt=None):
        """A roomy place on stage: the candidate point farthest from everyone else's body and goal.
        Big animals keep to the upper half, where their trains have room; small ones go anywhere - unless
        the animal's class names the heights it likes (`haunt`)."""
        W, H, rng = self.W, self.H, self.rng
        best, score = (W * 0.5, H * 0.35), -1.0
        Rg = self._sizes()[0]
        mx = min(0.5, max(0.12, 1.6 * R / W))                # keep the whole body well inside the frame
        low = 0.46 if R > 0.7 * Rg else 0.56 if R > 0.42 * Rg else 0.82
        top = min(0.5, 0.08 + 0.85 * R / H)
        top, low = haunt or getattr(who, "haunt", None) or (top, low)
        for _ in range(10):
            x, y = rng.uniform(mx, 1.0 - mx) * W, rng.uniform(top, low) * H
            s = 1e9
            for c in self.cast:
                if c is who or c.role not in RANKS:
                    continue
                cx, cy, cr = c.extent()
                tx, ty = getattr(c, "target", (cx, cy))
                d = min(math.hypot(x - cx, (y - cy) * 0.6), math.hypot(x - tx, (y - ty) * 0.6))
                s = min(s, d / (cr + R + 1.0))
            if s > score:
                best, score = (x, y), s
        return best

    def _spawn(self, role, kind=None, initial=False, x=None, y=None, depth=None, R=None, roam=True):
        """Bring a lead, hero or mid animal on: in place when the scene is being set up, else from
        off-frame.  It is built for `depth` (a lead: its closest) at the size the tank's perspective gives."""
        rng, W, H = self.rng, self.W, self.H
        plan = STAGE[self.variant_name]
        kind = kind or self._pick(role)
        cls = CREATURES[kind]
        if depth is None:
            span = plan.get("depths", {}).get(role, DEPTHS[role])
            if not np.isscalar(span[0]):                    # several ranges: the first to open the scene, later
                wts = np.array([r[2] if len(r) > 2 else 1.0 for r in span])         # one of them by weight
                span = span[0] if initial else span[int(rng.choice(len(span), p=wts / wts.sum()))]
            depth = float(rng.uniform(*span[:2]))
        star = plan.get("star", 1.0) if role == "lead" else 1.0
        R = R or self._sizes()[0] * size_at(depth) * star * rng.uniform(0.92, 1.08)
        goal = self._spot(R=R, haunt=getattr(cls, "haunt", None))
        if x is None:
            out = R * getattr(cls, "margin", 1.3)           # how far outside the frame hides it
            if initial:
                x, y = goal
            elif getattr(cls, "entry", "any") != "side" and rng.random() < 0.55:      # rise from below
                x, y = goal[0] + rng.uniform(-0.2, 0.2) * W, H + out
            else:                                           # drift in from a side
                x = -out if goal[0] < W / 2 else W + out
                y = rng.uniform(0.45, 0.9) * H
        c = cls(rng, W, H, self.look, kind=kind, R=R, depth=depth, x=x, y=y, role=role)
        if role == "lead":
            if roam and getattr(c, "roams", False):         # the star opens the scene close up; a newcomer
                c.roam(depth - rng.uniform(0.16, 0.2), near_first=initial)   # arrives small, then comes closer
            c.linger(float(rng.uniform(200, 320)))
        c.target = goal
        return self._add(c, settle=initial)

    def _add(self, c, settle=False):
        """Put an animal on the cast list, drawable at once (a render may come before the next update)."""
        c.update(0.0, self.t, self.env)
        if settle and hasattr(c, "settle"):
            c.settle(self.env)
        self.cast.append(c)
        self.cast.sort(key=self._order)
        return c

    @staticmethod
    def _order(c):
        """Far to near.  A lead on its way out stays in front of its successor although both change depth,
        so two animals never swap places in the drawing order while they overlap."""
        return c.depth + (1.0 if c.leaving and c.role == "lead" else 0.0)

    def _direct(self, dt):
        """The director.  When an animal starts to leave, its successor sets out - except that the big
        ones (lead and heroes) change over one at a time: while one of them is on its way out the others
        promise to stay, and a new hero waits until the leaver's body has cleared the frame.  A new lead
        sets out at once, though, and arrives (at its far depth) while the old one swims away: the centre
        of the frame is never left empty for long.  So the stage is never without a big animal and never
        crowded with them.  And nobody new comes on while the frame already carries more than LOAD light
        points per pixel, which keeps the worst frames inside the time budget."""
        W, H, rng = self.W, self.H, self.rng
        busy = sum(c.cost for c in self.cast) > self.LOAD * W * H
        big = [c for c in self.cast if c.role in ("lead", "hero")]
        exits = [c.extent() for c in big if c.leaving]
        changing = any(-r < x < W + r and -r < y < H + r for x, y, r in exits)
        relay = any(c.leaving and c.role == "lead" for c in big)
        for role in RANKS:
            self.cool[role] -= dt
            mine = [c for c in self.cast if c.role == role]
            staying = [c for c in mine if not c.leaving]
            if mine and role in self.pause:                 # a rank that pauses between two animals: the
                self.cool[role] = self.pause[role]          # pause begins when the last one has gone
            if role != "mid" and changing:
                for c in staying:
                    c.linger(60.0)
                if not (role == "lead" and relay) and any(not c.leaving for c in big):
                    continue
            if len(staying) < self.want[role] and len(mine) <= self.want[role] and self.cool[role] <= 0 \
                    and not (busy and staying):
                self._spawn(role)
                self.cool[role] = rng.uniform(4, 12)
                if role in self.pause:
                    self.pause[role] = float(rng.uniform(*STAGE[self.variant_name]["gap"][role]))
        self.rare_t -= dt
        if self.rare_t <= 0 and not busy:
            self.visit()

    def _spread(self, dt):
        """Animals at a similar depth that crowd each other ease apart (others may pass behind)."""
        near = [c for c in self.cast if c.role in RANKS and not c.leaving]
        for i, a in enumerate(near):
            ax, ay, ar = a.extent()
            for b in near[i + 1:]:
                if abs(a.depth - b.depth) > 0.32:
                    continue
                bx, by, br = b.extent()
                dx, dy = bx - ax, (by - ay) * 0.7
                d = math.hypot(dx, dy) + 1e-6
                room = 1.7 * (ar + br)
                if d < room:
                    f = (1.0 - d / room) * 0.3 * min(ar, br) * dt / d
                    a.nudge(-dx * f, -dy * f)
                    b.nudge(dx * f, dy * f)
        # animals that pass close to each other are told so (squid answer with a flare of light)
        folk = [(c,) + tuple(c.extent()) for c in self.cast if c.role != "far"]
        for i, (a, ax, ay, ar) in enumerate(folk):
            for b, bx, by, br in folk[i + 1:]:
                gap = math.hypot(bx - ax, by - ay) / (ar + br + 1e-6)
                if gap < 2.4 and ar > 0.0 and br > 0.0:
                    a.meet(b, gap)
                    b.meet(a, gap)

    # ---- debug hooks
    def stage(self, kind, depth=1.0, x=0.5, y=0.4, R=None):
        """Debug hook: put a `kind` on stage now, at (x, y) in fractions of the frame; returns it.  Works
        for every kind in CREATURES: a swimming animal gets the rank and size that go with `depth` (or
        radius R in pixels) and keeps that depth (it does not roam); a kind that the variants only list as
        a background layer or as a rare visitor is added as one (and one that is both a background layer
        and a swimming rank, like the lanternfish, is a layer below depth 0.35)."""
        if not self.w:
            return None
        plans = [STAGE[self.variant_name]] + list(STAGE.values())
        swims = any(k == kind for plan in plans for role in RANKS for k, _ in plan.get(role, ()))
        for plan in () if swims and depth >= 0.35 else plans:
            for k, kw in plan["far"]:
                if k == kind:
                    return self._far(kind, kw)
            if not swims and any(v["kind"] == kind for v in plan["rare"]):
                return self.visit(kind, x=x * self.W, y=y * self.H, force=True)
        role = "lead" if depth > 0.8 else "hero" if depth > 0.55 else "mid"
        c = self._spawn(role, kind=kind, initial=True, x=x * self.W, y=y * self.H, depth=depth,
                        R=R or self._sizes()[0] * size_at(depth), roam=False)
        c.target = (x * self.W, y * self.H)
        return c

    def visit(self, kind=None, x=None, y=None, force=False):
        """Debug hook (and the rare-visitor timer): send in a rare visitor now; returns it, or None when
        there is nobody to send or a visitor is already on stage (force=True sends one regardless).
        kind: one of the variant's visitors by default; x, y: where it appears (pixels) instead of
        entering from an edge."""
        rare = STAGE[self.variant_name]["rare"]
        self.rare_t = math.inf
        if rare:
            self.rare_t = float(self.rng.uniform(*rare[int(self.rng.integers(len(rare)))]["every"]))
        specs = [v for v in rare if kind in (None, v["kind"])] \
            or [v for plan in STAGE.values() for v in plan["rare"] if v["kind"] == kind]
        if not self.w or not specs or (not force and any(c.role == "rare" for c in self.cast)):
            return None
        v = specs[int(self.rng.integers(len(specs)))]
        return self._add(CREATURES[v["kind"]](self.rng, self.W, self.H, self.look, kind=v["kind"],
                                              R=self._sizes()[0] * v.get("size", 0.5),
                                              depth=float(self.rng.uniform(*v["depth"])),
                                              x=x, y=y, role="rare", **v.get("args", {})))

    def clear(self):
        """Debug hook: empty the stage and keep it empty (animals only; the water stays)."""
        self.cast = []
        self.want = dict.fromkeys(RANKS, 0)
        self.pause = {}
        self.rare_t = math.inf

    def pinwheel(self):
        """Debug hook: start the light display of everything on stage that has one (the Atolla pinwheel,
        a squid's flare, the light show of a squid shoal, the tail flares of lanternfish)."""
        for c in self.cast:
            if hasattr(c, "flash"):
                c.flash()

    # ------------------------------------------------------------------ glints
    def _shed(self, x, y, vx, vy, rgb, life):
        """Env.shed: put new glints into the pool (a ring buffer, so it can never grow)."""
        n = min(len(x), self.GLINTS)
        if not n or not self.w:
            return
        i = (self.gl_i + np.arange(n)) % self.GLINTS
        self.gl_i = int((self.gl_i + n) % self.GLINTS)
        g = self.gl
        g[i, 0], g[i, 1], g[i, 2], g[i, 3] = x[:n], y[:n], vx[:n], vy[:n]
        g[i, 4] = g[i, 5] = life[:n]
        g[i, 6] = self.rng.uniform(0, 1, n)
        self.gl_rgb[i] = rgb[:n]

    # ------------------------------------------------------------------ simulation
    def update(self, dt):
        super().update(dt)
        if not self.w:
            return
        t, env, rng = self.t, self.env, self.rng
        W, H = self.W, self.H
        env.t = t
        env.drift = env.unit * (1.2 * math.sin(t * 0.05) + 0.6 * math.sin(t * 0.13 + 1.0))
        env.lamps = []                                     # (animals declare their local lights in update())
        for c in self.cast:
            c.update(dt, t, env)
        self.cast = [c for c in self.cast if not c.done]
        self.cast.sort(key=self._order)                    # (a roaming animal changes depth)
        # a whale in view is answered by far whale song (the ambience listens: audio.sources.DeepSea)
        self.song_t -= dt
        if self.song_t <= 0.0:
            self.song_t = 0.5
            heard = max((c.song() for c in self.cast if hasattr(c, "song")), default=(0.0, 0.0))
            if heard[0] > 0.02:
                self.emit("whale", layer="ambience", level=float(heard[0]), pan=float(heard[1]))
        self._spread(dt)
        self._direct(dt)
        # marine snow sinks, nearer flakes faster, and rides the same eddies as everything else
        sn = self.snow
        fx, fy, _ = env.flow(sn[:, 0], sn[:, 1])
        sn[:, 0] += (fx * (0.4 + 0.6 * sn[:, 2]) + 0.5 * env.unit * np.sin(t * 0.7 + sn[:, 3])) * dt
        sn[:, 1] += (env.unit * (1.0 + 3.2 * sn[:, 2]) + fy * 0.5) * dt
        wrap = sn[:, 1] > H + 2
        if wrap.any():
            sn[wrap, 1] = -2.0
            sn[wrap, 0] = rng.uniform(0, W, int(wrap.sum()))
        sn[:, 0] %= W
        # glints drift off, slow down and sink a little
        g = self.gl
        live = g[:, 4] > 0
        if live.any():
            fx, fy, _ = env.flow(g[live, 0], g[live, 1])
            k = math.exp(-1.2 * dt)
            g[live, 2] *= k
            g[live, 3] = g[live, 3] * k + 0.8 * env.unit * (1 - k)
            g[live, 0] += (g[live, 2] + fx) * dt
            g[live, 1] += (g[live, 3] + fy) * dt
            g[live, 4] -= dt

    # ------------------------------------------------------------------ render
    def _points(self, img, x, y, rgb):
        """Add small lights with bilinear weights (rgb is (n, 3)); img is (H, W, 3) or wider."""
        W, H = self.W, self.H
        # test the cell indices themselves: a float just under the edge may round up onto it in float32
        x, y = np.asarray(x, F), np.asarray(y, F)
        with np.errstate(invalid="ignore"):
            ix, iy = x.astype(np.intp), y.astype(np.intp)
        ok = (x >= 0) & (y >= 0) & (ix >= 0) & (iy >= 0) & (ix < W - 1) & (iy < H - 1)
        if not ok.any():
            return
        x, y, ix, iy, rgb = x[ok], y[ok], ix[ok], iy[ok], np.asarray(rgb, F)[ok]
        fx, fy = x - ix.astype(F), y - iy.astype(F)
        base, row = (iy * img.shape[1] + ix) * 3, img.shape[1] * 3
        flat = img.reshape(-1)
        for off, w in ((0, (1 - fx) * (1 - fy)), (3, fx * (1 - fy)), (row, (1 - fx) * fy), (row + 3, fx * fy)):
            for c in range(3):                              # same dtype on both sides: ufunc.at's fast path
                np.add.at(flat, base + (off + c), rgb[:, c] * w)

    def _snow(self, img, sel, gain=1.0):
        sn, t = self.snow[sel], self.t
        z = sn[:, 2]
        ray = self.env.light(sn[:, 0], sn[:, 1])
        tw = np.sin(t * 1.3 + sn[:, 3])
        b = np.where(self.dust[sel], 0.16 * ray * np.sqrt(ray) * (0.5 + 0.5 * tw),
                     (0.03 + 0.15 * z * z) * (0.72 + 0.28 * tw) * (0.55 + 1.6 * ray)) * gain
        rgb = (b[:, None] * np.array(self.look["snow"])).astype(F)
        for lx, ly, lr, lrgb in self.env.lamps:            # flakes near a lamp catch its light
            near = np.exp(-((sn[:, 0] - lx) ** 2 + (sn[:, 1] - ly) ** 2) / (lr * lr)) * (0.25 + 0.75 * z) * gain
            rgb += near[:, None].astype(F) * lrgb
        self._points(img, sn[:, 0], sn[:, 1], rgb)
        fl = self.floc[sel] & (z > 0.5)
        if fl.any():                                       # larger flocs: a soft cross of neighbours
            for dx, dy in ((0.9, 0.0), (-0.9, 0.0), (0.0, 0.9), (0.0, -0.9)):
                self._points(img, sn[fl, 0] + dx, sn[fl, 1] + dy, rgb[fl] * 0.55)

    def draw_pixels(self, mode):
        """The frame as an image.  In blocks mode that is the whole picture.  In ASCII mode it is only
        the light of the animals and near particles on black; draw_overlay() adds the water."""
        W, H = self.W, self.H
        t, env = self.t, self.env
        ascii_ = mode == "ascii"
        env.ascii = ascii_
        env.gain = self.ASCII_GAIN if ascii_ else 1.0
        env.ink = self.ink if ascii_ else None
        env.shade = self.shade if ascii_ else None
        env.back = self.back if ascii_ else None
        self.ink[:] = 0.0
        img = self.image()
        # backdrop: light shafts, water, distant snow
        back, rays = self.back, self.rays
        a, b = self.strips
        m = self.STRIP - 1                                 # the strips slide in steps far finer than a pixel
        np.multiply(a[(self.ray_i + int(t * 14.0)) & m], b[(self.ray_j - int(t * 11.0)) & m], out=rays)
        rays *= self.ray_fall
        np.multiply(rays[..., None], self.ray_rgb, out=back)
        back += self.water
        far = self.snow[:, 2] < 0.55
        self._snow(back, far)
        if ascii_:
            img[:] = 0.0
            self.shade[:] = 1.0
        else:
            img[:] = back
        # the animals, far to near
        glow = self.glow
        glow[:] = 0.0
        gview = glow[:, :W]
        full = env.gain
        for c in self.cast:                                # (ASCII: distant animals are exposed less, so they
            env.gain = 1.0 + (full - 1.0) * min(1.0, max(0.0, (c.depth - self.ASCII_FAR[0]) / self.ASCII_FAR[1]))
            c.draw(img, gview, t)                          # read as a few faint marks, not as boxes of letters)
        env.gain = full
        self._snow(img, ~far, env.gain)
        # glints: twinkle, fade out; at the peak of a twinkle one flares into a small cross
        g = self.gl
        live = g[:, 4] > 0
        self.sparks = None
        if live.any():
            gl = g[live]
            fade = np.clip(gl[:, 4] / gl[:, 5], 0, 1)
            tw = 0.5 + 0.5 * np.sin(t * (2.2 + 2.6 * gl[:, 6]) + gl[:, 6] * 40.0)
            b = np.minimum(1.0, (1 - fade) * 6.0) * fade ** 0.7 * (0.2 + 0.8 * tw ** 3)
            rgb = self.gl_rgb[live] * (b * env.gain)[:, None].astype(F)
            x, y = gl[:, 0], gl[:, 1]
            if ascii_:                                     # one cell each: its glyph does the flaring
                x, y = np.rint(x), np.rint(y)
            self._points(img, x, y, rgb)
            self._points(glow, x, y, rgb * 0.8)
            arm = rgb * (0.4 * b * b)[:, None].astype(F)
            for dx, dy in () if ascii_ else ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)):
                self._points(img, x + dx, y + dy, arm)
            self.sparks = (x, y, b, self.gl_rgb[live])
        # bloom, blurred at half resolution
        rows = glow[0::2] + glow[1::2]
        soft = _blur((rows[:, 0::2] + rows[:, 1::2]) * 0.25, max(1, int(min(W, H) / 80)))
        img += soft.repeat(2, 0).repeat(2, 1)[:, :W] * (self.ASCII_BLOOM if ascii_ else 0.9)
        # soft shoulder: highlights keep their hue and never clip to white
        m = np.maximum(np.maximum(img[..., 0], img[..., 1]), img[..., 2])
        hot = m > 0.6
        if hot.any():
            mh = m[hot]
            img[hot] *= ((0.6 + 0.4 * (1.0 - np.exp(-(mh - 0.6) / 0.4))) / mh)[:, None]
        img *= self.vig
        return img

    def draw_overlay(self, cv, mode):
        """ASCII finish.  Lay the water under the glyphs; steady the density letters (a glyph only
        changes once the light has moved most of a ramp step or more, so a slow pulse does not make
        the letters boil); give cells that a strand, rim or outline dominates a glyph that follows
        the line; and let glints twinkle as . + *"""
        h, w = min(cv.h, self.h), min(cv.w, self.w)       # (the canvas may be mid-resize)
        if mode != "ascii" or h <= 0 or w <= 0:
            return
        ch, fg, bg = cv.ch[:h, :w], cv.fg[:h, :w], cv.bg[:h, :w]
        back, shade, img = self.back[:2 * h, :w], self.shade[:2 * h, :w], self._img[:2 * h, :w]
        cell = (img[0::2] + img[1::2]) * 0.5
        m = np.maximum(np.maximum(cell[..., 0], cell[..., 1]), cell[..., 2])
        # the glow behind the glyphs.  The canvas gives every lit cell its own light as background, which
        # turns a small distant animal into a box of lit cells; lay a softer-edged and dimmer glow instead
        # (faint light keeps the larger share of itself, so halos stay and bodies do not flood)
        f0, f1, f2, lo, hi = self.FILL
        t = np.clip((_blur(m, 3) - lo) * (1.0 / (hi - lo)), 0.0, 1.0)        # how much light there is all around
        fill = f1 / (1.0 + m * (1.0 / f2)) + f0 * (t * t * (3.0 - 2.0 * t))
        soft = cell * fill[..., None]
        for _ in range(2 if w > 2 else 0):                 # (a cell is one pixel wide and two tall)
            soft[:, 1:-1] = 0.25 * (soft[:, :-2] + soft[:, 2:]) + 0.5 * soft[:, 1:-1]
        if h > 2:
            soft[1:-1] = 0.25 * (soft[:-2] + soft[2:]) + 0.5 * soft[1:-1]
        seen = (shade[0::2] + shade[1::2]) * self.vig_cell[:h, :w]
        np.add(soft, (back[0::2] + back[1::2]) * seen[..., None], out=bg)
        np.minimum(bg, 1.0, out=bg)                        # (a glow in the water may add up with one behind a glyph)
        # the same brightness -> ramp level mapping as Canvas.blit_pixels, then a dead band around the
        # level each cell showed last frame (relative: a dense letter holds longest, the faintest marks stay nimble)
        ramp = np.array(list(self.ramp))
        raw = np.minimum(0.55 * (cell @ LUMA) + 0.45 * m, 1.0)
        f = np.clip((raw - self.floor) / (1.0 - self.floor), 0.0, 1.0) ** self.gamma * (len(ramp) - 1)
        stick = self.stick[:h, :w]
        move = np.abs(f - stick) > np.maximum(np.minimum(0.45 + 0.5 * stick, self.STICK[0]), self.STICK[1] * stick)
        stick[move] = np.rint(f[move])
        ch[:] = ramp[stick.astype(np.intp)]
        # line art: the doubled-angle sums of Env.stroke give each cell a direction and a coherence
        S, C2, S2, FY, FINE, BEAD = self.ink.reshape(6, self.h, self.w)[:, :h, :w]
        coh = np.hypot(C2, S2)
        inked = self.inked[:h, :w]
        ease = np.where(inked, self.INK_HOLD[1], self.INK_HOLD[0])    # (a stroke comes and goes with hysteresis)
        mask = (coh > self.INK_MIN * ease) & (coh > self.INK_SHARE * ease * m)
        # cells lit mostly by hair-thin strands never show a dense letter: a stroke along the strongest
        # direction while they are bright (even where strands cross), and the thinnest density glyphs
        # (; : .) once they are faint, so a strand thins out with length instead of ending as a wall of bars
        hair = FINE > 0.5 * m
        mask = np.where(hair, raw > self.INK_BOLD * ease, mask)
        inked[:] = mask
        turn, lev = self.turn[:h, :w], self.lev[:h, :w]
        if mask.any():
            a = np.arctan2(S2[mask], C2[mask]) * (2.0 / math.pi)     # 0 level, 1 \, 2 upright, 3 (= -1) /
            k = np.rint(a).astype(np.intp) & 3
            was = turn[mask]                                # a stroke keeps its direction until the line has
            k = np.where((was >= 0) & (np.abs((a - was + 2.0) % 4.0 - 2.0) < self.TURN), was, k)   # clearly turned
            turn[:] = -1
            turn[mask] = k
            g = self.STROKES[k]
            # where in the cell a level stroke sits: low _, middle -, high ~ (each kept until the line has clearly
            # moved, or a level line that bobs by a fraction of a cell would hop between the three)
            fy = FY[mask] / np.maximum(S[mask], 1e-9)
            flat = k == 0
            was, hy = lev[mask], self.LEVEL_HOLD
            hi = 0.62 + hy * np.where(was == 2, -1, np.where(was >= 0, 1, 0))
            lo = 0.3 + hy * np.where(was == 0, 1, np.where(was >= 0, -1, 0))
            lv = np.where(fy > hi, 2, np.where(fy < lo, 0, 1))
            lev[:] = -1
            lev[mask] = np.where(flat, lv, -1)
            g = np.where(flat, np.array(["~", "-", "_"])[lv], g)
            # a level stroke inside a bright body is only clutter: keep those for clear rims and outlines
            keep = ~flat | (coh[mask] > self.INK_FLAT * m[mask])
            # (strands that cross or point at the viewer have no direction to show: a neutral thin mark)
            g = np.where(hair[mask] & (coh[mask] < 0.3 * S[mask]), "!", g)
            ch[mask] = np.where(keep | hair[mask], g, ch[mask])
            fg[mask] = np.minimum(fg[mask] * self.INK_FG, 1.0)
        else:
            turn[:] = -1
            lev[:] = -1
        pearl = (BEAD > self.BEAD_MIN) & (BEAD > self.BEAD_SHARE * m)      # beads of light on a strand
        if pearl.any():
            ch[pearl] = "o"
            fg[pearl] = np.minimum(fg[pearl] * self.INK_FG, 1.0)
        if self.sparks is not None:
            x, y, b, rgb = self.sparks
            ok = (b > 0.12) & (x >= 0) & (x < w) & (y >= 0) & (y < 2 * h)
            if ok.any():
                cx, cy, b = x[ok].astype(np.intp), y[ok].astype(np.intp) >> 1, b[ok]
                ch[cy, cx] = self.SPARKS[np.minimum((b * 3.4).astype(np.intp), 2)]
                fg[cy, cx] = np.minimum(rgb[ok] * (0.55 + 0.6 * b)[:, None], 1.0)
        # a glyph is light on top of the water: screen it over the colour behind it, so that a faint animal in a
        # bright shaft is a pale mark, never a dark one (Canvas.blit_pixels colours glyphs by the animal light alone)
        fg += bg * (1.0 - fg)
