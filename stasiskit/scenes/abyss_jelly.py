# SPDX-License-Identifier: AGPL-3.0-or-later
"""ABYSSAL TANK - the jellyfish.

Medusa        one true jellyfish in 3-D (sea nettle, crystal jelly, moon jelly, Atolla, helmet
              jelly: all the same machine with different numbers).  The bell is a surface of
              revolution whose meridian is integrated from a tangent-angle curve, so a swimming
              stroke is simply extra curvature that travels from apex to margin and tucks the rim
              in and under.  Outer and inner shells, organs, lappets and rim lights are light
              points pinned to that surface; oral arms are ruffled ribbons around trailing chains;
              marginal tentacles are chains hung from the 3-D rim.  A wave of light runs from the
              apex to the tentacle tips on every beat and the animal's colours shift behind it.

Strands.  A chain settles along the streamline that leaves its anchor, so tentacles get their shape
from the water the animal makes around itself (Medusa.update): the stroke's jet streams out of the
bell and dies away behind it, the wake draws every strand in toward the axis to its own distance
(a waist, not a curtain), each stroke flicks the strands outward in a wave that travels down with
the light, and every strand curls slowly in its own time.

Everything is a cloud of light points (see abyss_kit); nothing is drawn per pixel.
"""

import math

import numpy as np

from .abyss_kit import BACK, CORE, FRONT, F, TAU, Chains, Cloud, Swimmer, make_lut, pulse, rot, smooth
from ..util import Drift

# ---------------------------------------------------------------------------------------------
# colour ramps (cyclic): an animal reads different stretches of its ramp for bell, arms and
# tentacles, and slides along it a little with every beat, so it is never one flat hue
# ---------------------------------------------------------------------------------------------
LUTS = {
    "abyssal": make_lut([(0.00, (0.20, 1.00, 0.75)), (0.12, (0.22, 0.85, 1.00)), (0.25, (0.36, 0.56, 1.00)),
                         (0.38, (0.66, 0.48, 1.00)), (0.50, (0.97, 0.40, 0.88)), (0.62, (1.00, 0.45, 0.48)),
                         (0.74, (1.00, 0.62, 0.28)), (0.86, (0.95, 0.90, 0.40)), (0.94, (0.55, 1.00, 0.50))]),
    "crystal": make_lut([(0.00, (0.55, 0.80, 1.00)), (0.22, (0.40, 1.00, 0.92)), (0.45, (0.35, 1.00, 0.50)),
                         (0.62, (0.60, 1.00, 0.80)), (0.80, (0.75, 0.88, 1.00))]),
    "moon": make_lut([(0.00, (0.72, 0.84, 1.00)), (0.22, (0.86, 0.82, 1.00)), (0.45, (1.00, 0.72, 0.90)),
                      (0.62, (1.00, 0.86, 0.84)), (0.80, (0.78, 1.00, 0.96))]),
    "ember": make_lut([(0.00, (1.00, 0.16, 0.13)), (0.20, (1.00, 0.36, 0.10)), (0.40, (1.00, 0.60, 0.20)),
                       (0.58, (1.00, 0.30, 0.42)), (0.78, (0.80, 0.14, 0.44)), (0.90, (0.95, 0.10, 0.22))]),
    "rainbow": make_lut([(0.00, (1.00, 0.20, 0.25)), (0.16, (1.00, 0.62, 0.15)), (0.32, (0.95, 1.00, 0.25)),
                         (0.48, (0.25, 1.00, 0.45)), (0.64, (0.20, 0.85, 1.00)), (0.80, (0.35, 0.40, 1.00)),
                         (0.92, (0.80, 0.35, 1.00))]),
}

# ---------------------------------------------------------------------------------------------
# medusa species: every number that tells one kind of jellyfish from another.  Lengths are in
# bell radii, brightnesses are light per pixel of surface, hues are positions on the colour ramp
# (start, change along the part).  s is the arc length along the bell's meridian: 0 apex, 1 margin.
# ---------------------------------------------------------------------------------------------
BASE = dict(
    lut="abyssal",                    # colour ramp (LUTS)
    # ---- the bell's shape and stroke
    alpha=((0.0, 0.0), (1.0, 1.6)),   # profile: (s, tangent angle of the meridian in radians below level)
    bend=0.7, bend_pow=2.0, bend_from=0.0,   # the stroke: extra tangent angle, growing from s = bend_from
    squeeze=0.07,                     # how much the whole bell narrows on a stroke
    lag=0.14,                         # beat phase by which the margin trails the apex
    thick=0.12, thick_pow=1.0,        # jelly thickness at the apex and how it thins toward the rim
    lappets=0, lap_depth=0.0, lap_pow=3.0,   # scallops of the margin: how many, how deep, how pointed
    period=(3.4, 4.6),                # seconds per beat for a full-size animal
    thrust=1.0, sink=0.12,            # strength of the stroke; how fast loose strands sink (radii/s)
    # ---- what glows on the bell
    glass=(0.028, 0.018),             # the bare outer / inner shell
    body=(0.0, 0.8),                  # the jelly is thickest at the apex: how much brighter the shells are there,
    #                                   and how far down the meridian (s) that glow reaches
    ribs=16, rib_pow=3.0, rib_from=(0.1, 0.4), rib=0.34,   # meridional ribs: count, sharpness, where they
    #                                   fade in along s, brightness on the outer shell
    crown=0.0,                        # ... and on the inner shell (radial canals)
    rings=0.07,                       # rings of muscle on the inner shell
    rim=(0.5, 0.2),                   # the margin of the outer / inner shell
    dome=0.0,                         # an opaque glow over the upper half of the bell
    pouch=0.0,                        # four stomach pouches under the apex
    clover=0.0,                       # four horseshoe gonads (the moon jelly's clover)
    rimlights=0, rimlight_hue=0.0,    # a ring of separate lights at the margin
    pinwheel=False,                   # Atolla's circling blue light
    back=0.5,                         # brightness of the far wall relative to the near one
    veil=(0.0, 1.6, 0.5),             # how strongly the back / core / front layers hide what is behind
    ascii_glass=1.0,                  # ASCII: share of the bare glass that is drawn (less: the organs, ribs and rim
    #                                   carry the letters and the glass is a glow behind them)
    clover_ink=1.0,                   # ASCII: how readily the clover's horseshoes turn into stroke glyphs ...
    clover_ascii=1.0,                 # ... and how much brighter they are drawn (they should take the densest letters)
    ascii_arms=1.0,                   # ASCII: brightness of the oral arms (seen through a clear bell they clutter it)
    # ---- tentacles and oral arms
    tent=24, tent_len=(2.2, 3.8), tent_bright=1.0,   # marginal tentacles: count, lengths, brightness
    tent_hair=True,                   # hair-thin threads (ASCII: one clean line that thins out into dots, with
    #                                   round beads) or, if False, thick cords (ASCII: bold strokes to the tip)
    tent_skew=1.0,                    # > 1: most of them short and a few long, instead of an even spread
    tent_fall=1.0,                    # how fast a tentacle's light thins out toward its tip
    wake=0.0, tube=(0.4, 0.8),        # how fast the wake draws strands in behind the bell (1/s), each toward
    #                                   its own distance from the axis (radii): a waist instead of a curtain
    jet_reach=None,                   # how far behind the bell the stroke's jet carries (radii; None: all the way)
    curl=0.0,                         # slow waves that travel down every strand (radii/s)
    whip=0.0,                         # the outward flick that runs down the strands with each stroke (radii/s)
    eddy=1.0,                         # how much the strands feel the tank's eddies
    tent_at=1.0,                      # where on the meridian they are attached (s)
    tent_root=None,                   # angle from the axis at which they leave the bell (None: along the wall)
    tent_stiff=0.0,                   # 0 = limp threads .. 1 = rods that hold their arc
    long_tent=0.0,                    # length of one extra trailing tentacle (Atolla)
    arms=4, arm_len=(2.2, 3.1), arm_width=0.34, arm_ruffle=0.55, arm_bright=1.0,   # oral arms (ribbons)
    arm_tube=(0.1, 0.24),             # how far from the axis each arm trails (radii), cf. tube
    # ---- colour
    hue_bell=(0.94, 0.26), hue_in=0.06, hue_arm=(0.58, 0.14), hue_tent=(0.26, 0.2),
    hue_any=1.0,                      # how far apart on the ramp two individuals may start
    glints=13,                        # motes of light shed per stroke by a full-size animal
    above=0.4,                        # how often an individual is seen from above rather than from below
)
SPECIES = {
    # sea nettle: striped dome, scalloped rim, long frilled arms, a mane of long tentacles
    "nettle": dict(BASE, alpha=((0.0, 0.0), (0.38, 0.5), (0.72, 1.12), (0.9, 1.5), (1.0, 1.3)), lappets=32,
                   lap_depth=0.07,
                   pouch=0.16, back=0.4, rings=0.04, rib=0.4, glass=(0.032, 0.018), body=(1.8, 0.85),
                   rim=(0.36, 0.16),
                   tent=18, tent_len=(1.0, 3.6), tent_skew=2.2, tent_fall=1.8, tent_bright=0.85,
                   wake=0.38, tube=(0.3, 0.75), jet_reach=1.6, curl=0.15, whip=0.15, eddy=1.6,
                   arm_tube=(0.2, 0.38), arm_width=0.26),
    # crystal jelly: a clear saucer-dome, many fine radial canals, green lights around the rim
    "crystal": dict(BASE, lut="crystal", alpha=((0.0, 0.0), (0.5, 0.5), (0.85, 1.15), (1.0, 1.5)), bend=0.6,
                    thick=0.17, ribs=32, rib_pow=5.0, rib_from=(0.12, 0.3), glass=(0.03, 0.016), body=(2.0, 0.85),
                    rib=0.1, rings=0.0, rim=(0.16, 0.1), crown=0.5, rimlights=28, rimlight_hue=0.45, pouch=0.1,
                    tent=26, tent_len=(0.6, 2.6), tent_skew=2.2, tent_fall=1.6, tent_bright=0.5,
                    wake=0.35, tube=(0.35, 0.8), jet_reach=1.6, curl=0.13, whip=0.15, eddy=1.6,
                    arms=4, arm_len=(0.35, 0.5), arm_width=0.3,
                    arm_ruffle=0.9, arm_bright=0.7, period=(2.8, 3.8), veil=(0.0, 1.0, 0.3),
                    hue_bell=(0.0, 0.16), hue_arm=(0.2, 0.1), hue_tent=(0.85, 0.2), hue_any=0.12, glints=7,
                    ascii_glass=0.45),                          # (ASCII: a clear dome, its canals drawn as lines)
    # moon jelly: a pale saucer, four horseshoe gonads, a fine short fringe, short frilly arms
    "moon": dict(BASE, lut="moon", alpha=((0.0, 0.0), (0.5, 0.2), (0.8, 0.62), (1.0, 1.3)), bend=1.15, bend_pow=1.6,
                 squeeze=0.1, thick=0.13, thick_pow=1.6, lappets=8, lap_depth=0.035, lap_pow=6.0,
                 ribs=48, rib_pow=6.0, rib_from=(0.5, 0.66), glass=(0.024, 0.014), rib=0.08, rings=0.0,
                 rim=(0.36, 0.15), clover=0.7, tent=84, tent_len=(0.22, 0.42), tent_bright=0.5,
                 arms=4, arm_len=(0.75, 1.1), arm_width=0.3, arm_ruffle=0.8, arm_bright=0.45,
                 period=(3.0, 4.2), veil=(0.0, 0.9, 0.25), back=0.6,
                 hue_bell=(0.0, 0.2), hue_in=0.1, hue_arm=(0.3, 0.2), hue_tent=(0.05, 0.2), hue_any=1.0, glints=6,
                 sink=0.09, above=0.5,
                 # ASCII: a clear bell (the glass a glow behind sparse marks) so that the clover and rim carry it
                 ascii_glass=0.25, clover_ascii=1.5, ascii_arms=0.55),
    # Atolla: a crimson crown jelly - low dome, deep groove, a cogwheel of lappets, one long tentacle
    "atolla": dict(BASE, lut="ember", alpha=((0.0, 0.0), (0.28, 0.5), (0.44, 1.0), (0.47, 1.95), (0.51, 1.95),
                                             (0.54, -0.35), (0.62, 0.1), (0.8, 0.8), (1.0, 1.25)),
                   bend=0.55, bend_from=0.5, bend_pow=1.3, squeeze=0.04, thick=0.16, thick_pow=0.8,
                   lappets=22, lap_depth=0.2, lap_pow=1.4, ribs=22, rib_pow=2.0, rib_from=(0.52, 0.6),
                   glass=(0.05, 0.05), rib=0.3, rings=0.0, rim=(0.5, 0.2), pouch=0.3, dome=0.1,
                   tent=20, tent_len=(1.1, 1.9), tent_bright=0.8, tent_root=1.15, tent_stiff=0.5, tent_at=0.8,
                   tent_hair=False, long_tent=6.5, arms=0, period=(3.2, 4.4), veil=(0.0, 2.2, 2.6), back=0.4,
                   hue_bell=(0.92, 0.2), hue_in=0.05, hue_tent=(0.1, 0.3), hue_any=1.0, glints=6, pinwheel=True,
                   above=0.85),
    # helmet jelly (Periphylla): a tall glass cone around a dark red core, stiff thick tentacles
    "helmet": dict(BASE, lut="ember", alpha=((0.0, 0.0), (0.05, 0.8), (0.18, 1.22), (0.52, 1.34), (0.55, 2.0),
                                             (0.59, 2.0), (0.62, 0.2), (0.75, 0.95), (1.0, 1.42)),
                   bend=0.5, bend_from=0.6, bend_pow=1.3, squeeze=0.05, thick=0.34, thick_pow=2.2,
                   lappets=16, lap_depth=0.16, lap_pow=1.5, ribs=16, rib_pow=4.0, rib_from=(0.05, 0.2),
                   glass=(0.022, 0.085), rib=0.12, rings=0.1, rim=(0.45, 0.2),
                   tent=12, tent_len=(1.5, 2.4), tent_bright=1.1, tent_root=0.95, tent_stiff=0.45, tent_at=0.7,
                   tent_hair=False, arms=0, period=(3.6, 5.0), veil=(0.0, 2.0, 0.6), back=0.45,
                   hue_bell=(0.3, 0.25), hue_in=-0.35, hue_tent=(0.0, 0.25), hue_any=1.0, glints=6, above=0.7),
}


RIB_INK = 0.7        # ASCII: how readily the ribs of a bell turn into stroke glyphs (0 = never)
ARM_INK = 4.0        # ... and the frilled edges of the oral arms (an edge is several samples deep)
SOFT = 0.8           # extra share of a distant animal's light that goes into the bloom: distance softens


def _knots(knots, s):
    xs, ys = zip(*knots)
    return np.interp(s, xs, ys)


class Medusa(Swimmer):
    """A jellyfish.  kind: key of SPECIES; R: bell radius in pixels; (x, y): bell centre in pixels.

    Everything is built once, in pixels, for the radius the animal has at its closest (R0); an animal
    that roams (Swimmer.roam) is drawn and simulated at self.zoom times that size."""

    roams = True

    def __init__(self, rng, W, H, look, kind="nettle", R=18.0, depth=1.0, x=None, y=None, role="hero"):
        self._stage(rng, W, H, R, depth, x, y, role)
        self.kind, self.sp = kind, SPECIES[kind]
        sp = self.sp
        self.tilt = float(rng.uniform(-0.15, 0.15))
        self.spin = float(rng.uniform(0, TAU))
        self.spin_rate = float(rng.choice((-1, 1)) * rng.uniform(0.02, 0.05))
        self._pitch = Drift(period=float(rng.uniform(14, 24)), seed=int(rng.integers(1 << 30)))
        self._wob = Drift(period=float(rng.uniform(6, 10)), seed=int(rng.integers(1 << 30)))
        self.side = 1.0 if rng.random() < sp["above"] else -1.0  # seen from above (+) or from below (-)
        # big animals beat slowly; small ones (far away, or a small terminal) a little faster
        self.period = float(rng.uniform(*sp["period"])) * (0.55 + 0.45 * min(1.0, self.R / (0.19 * H)))
        self.phase = float(rng.uniform(0, 1))
        # the effort at which the strokes just balance the animal's sinking: what it settles to at its target
        self.hover = 0.25 * max(1.0, self.period / 3.5) / sp["thrust"]
        self.effort = self.hover
        self.lut = LUTS[sp["lut"]]
        # light wave: start time and palette offset of the last three beats
        self.hue = float(rng.uniform(0, sp["hue_any"]))
        self.hue_step = float(rng.choice((-1, 1)) * rng.uniform(0.025, 0.05))     # (the ramp in 1.5-3 minutes)
        self.beats = [(-3.0 * self.period, self.hue), (-2.0 * self.period, self.hue), (-self.period, self.hue)]
        self.pin = 0.0                                           # Atolla pinwheel: strength 0..1
        self.pin_t = float(rng.uniform(25, 70))                  # seconds until the next one
        self.pin_a = self.pin_run = 0.0
        self.pin_dir = 1.0
        self._build_bell()
        self._build_strands()
        self._view(0.0)
        self._pose()
        self.A = self._anchors()
        self.chains.drape(self.A, rng)
        self.cost = len(self.pc) + self.nT * len(self.Bt) + self.arm_n

    # ------------------------------------------------------------------ static geometry
    def _build_bell(self):
        sp, R, rng = self.sp, self.R, self.rng
        # meridian: arc-length rings from apex (s = 0) to margin (s = 1)
        probe = (np.arange(400) + 0.5) / 400
        a0 = _knots(sp["alpha"], probe)
        self.Lm = 1.0 / max(1e-6, float(np.max(np.cumsum(np.cos(a0)) / 400)))      # arc length for radius 1
        step = 0.8 + 0.25 * min(1.0, max(0.0, (R - 18.0) / 22.0))                  # big bells can be a bit sparser
        ns = self.ns = int(np.clip(self.Lm * R / step, 7, 110))
        s = self.s = (np.arange(ns) + 0.5) / ns
        self.al0 = _knots(sp["alpha"], s)
        self.beta = sp["bend"] * np.clip((s - sp["bend_from"]) / (1 - sp["bend_from"]), 0, 1) ** sp["bend_pow"]
        self.ds = self.Lm * R / ns
        self.th = sp["thick"] * R * (1.0 - s ** sp["thick_pow"]) + 0.02 * R
        r0 = (np.cumsum(np.cos(self.al0)) - 0.5 * np.cos(self.al0)) * self.ds
        y0 = -(np.cumsum(np.sin(self.al0)) - 0.5 * np.sin(self.al0)) * self.ds
        self.pivot = -0.5 * float(y0[-1])            # the animal's centre sits half way down the bell
        # small bells cannot resolve many ribs or scallops: thin them out rather than alias
        fit = max(4, int(R * 1.15))
        nrib = min(sp["ribs"], fit) if sp["ribs"] > 20 else min(sp["ribs"], max(6, 2 * (fit // 2)))
        nlap = min(sp["lappets"], 2 * nrib) if sp["lappets"] else 0
        lapd = sp["lap_depth"]
        # light points: (sheet, ring, theta); sheet 0 = outer shell, 1 = inner shell
        sheets = (0, 1) if R >= 5.0 else (0,)
        parts = []
        for sheet in sheets:
            rs = np.maximum(r0 - sheet * self.th * np.sin(self.al0), 0.3)
            for i in range(ns):
                n = int(max(6, math.ceil(TAU * rs[i] / step)))
                th = (np.arange(n) + (0.5 if i % 2 else 0.0) + 0.37 * sheet) / n * TAU
                parts.append((np.full(n, sheet), np.full(n, i), th, np.full(n, TAU * rs[i] / n * self.ds)))
        sh, ri, th, area = (np.concatenate(p) for p in zip(*parts))
        sv = s[ri]
        edge = np.ones_like(sv)
        if nlap:
            edge = 1.0 - lapd * (0.5 + 0.5 * np.cos(nlap * th)) ** sp["lap_pow"]
            keep = sv <= edge
            sh, ri, th, area, sv, edge = (a[keep] for a in (sh, ri, th, area, sv, edge))
        out = sh == 0
        rib = (0.5 + 0.5 * np.cos(nrib * th)) ** sp["rib_pow"]
        fade = smooth(sp["rib_from"][0], sp["rib_from"][1], sv)
        speck = rng.uniform(0.8, 1.2, len(sv))
        rim = np.exp(-((edge - sv) / (1.6 / ns)) ** 2)
        rings = (0.5 + 0.5 * np.cos(TAU * sv * 7.0)) ** 2 * smooth(0.25, 0.4, sv)
        body = 1.0 + sp["body"][0] * smooth(sp["body"][1], 0.0, sv)
        b_out = (sp["glass"][0] * body + sp["rib"] * rib * fade + sp["dome"] * smooth(0.5, 0.4, sv)) * speck \
            + sp["rim"][0] * rim
        b_in = sp["glass"][1] * body + sp["rings"] * rings + sp["rim"][1] * rim + sp["crown"] * rib * fade
        h_out = sp["hue_bell"][0] + sp["hue_bell"][1] * sv + 0.05 * rib * fade
        h_in = sp["hue_bell"][0] + sp["hue_bell"][1] * sv + sp["hue_in"]
        if sp["pouch"]:                     # four stomach pouches glowing under the apex
            lobes = (0.5 + 0.5 * np.cos(4 * th)) * smooth(0.42, 0.2, sv) * smooth(0.02, 0.12, sv)
            b_in = b_in + sp["pouch"] * lobes
            h_in = h_in + 0.5 * lobes
        b = np.where(out, b_out, b_in)
        h = np.where(out, h_out, h_in)
        # the bare glass of both shells: ASCII mode keeps only a share of it (see ascii_glass)
        glass = np.where(out, sp["glass"][0] * body * speck, sp["glass"][1] * body)
        lay0 = np.zeros(len(th), np.intp)             # layer when facing away
        lay1 = np.full(len(th), FRONT - BACK, np.intp)   # added when facing the viewer
        tab = sh * ns + ri
        # where Atolla's pinwheel shows: the lappets and rim, and a thin ring in the coronal groove
        pin = np.where(out, smooth(0.7, 0.82, sv) * (0.3 + 0.7 * rib) + 0.6 * np.exp(-((sv - 0.52) / 0.03) ** 2), 0.0)
        rib = rib * fade * np.where(out, sp["rib"] > 0.2, sp["crown"] > 0.2)   # ribs and canals to draw as lines
        extra = []                                     # (ring, theta, area, brightness, hue, table row, layers)
        self.clo = None
        if sp["clover"] and len(sheets) > 1:          # four horseshoe gonads: the moon jelly's clover
            o = self._clover(ns, step)
            self.clo = (len(th), len(o[0]), len(o[0]) // 20)       # first point, points, points per line
            extra.append((o[0], o[1], o[2], sp["clover"] * o[3], np.full(len(o[0]), sp["hue_bell"][0] + 0.45),
                          ns + o[0], CORE, 0))
        nl = sp["rimlights"] and min(sp["rimlights"], 2 * fit)
        if nl:                                        # a ring of lights just inside the margin
            ring = np.full(nl, ns - 1)
            extra.append((ring, (np.arange(nl) + 0.5) / nl * TAU, np.ones(nl), np.full(nl, 1.3 * min(1.0, R / 10.0)),
                          np.full(nl, sp["rimlight_hue"]), ring, BACK, FRONT - BACK))
        for e_ri, e_th, e_area, e_b, e_h, e_tab, l0, l1 in extra:
            k = len(e_ri)
            ri, th, area = np.concatenate([ri, e_ri]), np.concatenate([th, e_th]), np.concatenate([area, e_area])
            b, h, tab = np.concatenate([b, e_b]), np.concatenate([h, e_h]), np.concatenate([tab, e_tab])
            lay0 = np.concatenate([lay0, np.full(k, l0, np.intp)])
            lay1 = np.concatenate([lay1, np.full(k, l1, np.intp)])
            pin, rib, rim, glass = (np.concatenate([a, np.zeros(k)]) for a in (pin, rib, rim, glass))
        self.pc, self.ps = np.cos(th).astype(F), np.sin(th).astype(F)
        self.pri, self.ptab = ri.astype(np.intp), tab.astype(np.intp)
        self.pb, self.ph = (b * area).astype(F), (h * 256.0).astype(F)
        self.pb_ascii = ((b - (1.0 - sp["ascii_glass"]) * glass) * area).astype(F)
        self.play0, self.play1 = lay0, lay1
        self.lam_bell = (0.30 * s).astype(F)
        self.rim_i = np.flatnonzero(rim > 0.5)
        self.rib_i = np.flatnonzero(rib > 0.5)
        self.light_i = np.arange(len(th) - nl, len(th)) if nl else None       # the rim lights were added last
        self.light_ph = rng.uniform(0, TAU, nl) if nl else None
        self.pin_i = np.flatnonzero(pin > 0.05) if sp["pinwheel"] else None
        self.pin_w = (pin * area)[self.pin_i].astype(F) if sp["pinwheel"] else None
        self.nlap = nlap

    def _clover(self, ns, step):
        """Light points of four horseshoe gonads on the inner shell: ring, theta, area, brightness."""
        sc, a = 0.36, 0.17
        n = int(max(8, a * self.Lm * self.R * 4.6 / step))
        phi = np.linspace(-2.25, 2.25, n)                    # open toward the bell centre
        ring, th, br = [], [], []
        for k in range(4):
            for w, bw in ((0.76, 0.5), (0.88, 0.9), (1.0, 1.0), (1.12, 0.9), (1.24, 0.5)):
                u = sc + a * w * np.cos(phi)
                ring.append(np.clip((u * ns).astype(int), 0, ns - 1))
                th.append(k * TAU / 4 + TAU / 8 + a * w * np.sin(phi) / np.maximum(u, 0.05))
                br.append(np.full(n, bw))
        ring, th, br = np.concatenate(ring), np.concatenate(th), np.concatenate(br)
        return ring, th, np.full(len(ring), step * step * 0.9), br

    def _build_strands(self):
        sp, R, rng = self.sp, self.R, self.rng
        nT = int(sp["tent"]) if sp["tent"] <= 30 else int(min(sp["tent"], max(12, R * 3.2)))
        nT = max(4, min(nT, int(4 + R * 1.6))) if R < 12 else nT
        nA = self.nA = int(sp["arms"]) if R >= 3.0 else 0
        lo, hi = sp["tent_len"]
        tl = (lo + (hi - lo) * rng.random(nT) ** sp["tent_skew"]) * R
        if sp["long_tent"]:
            tl = np.concatenate([tl, [sp["long_tent"] * R * rng.uniform(0.85, 1.1)]])
            nT += 1
        self.nT = nT
        al = rng.uniform(*sp["arm_len"], nA) * R
        longest = max(float(tl.max()), float(al.max()) if nA else 0.0)
        n = self.nn = int(np.clip(longest / 4.5, 5, 18))
        self.chains = Chains(np.concatenate([tl, al]) / (n - 1), n)
        self.seg0 = self.chains.seg.copy()            # segment lengths and reach as built (zoom 1)
        self.reach0 = self.reach = R + longest
        # each strand has its own slight sideways set, growing toward its tip, so a bundle fans out
        k = (np.arange(n) / (n - 1.0)) ** 1.5
        self.splay = rng.normal(0, 0.035 * R, (nT + nA, 1, 2)) * k[None, :, None]
        # ... trails at its own distance from the axis (in radii; arms stay close to it) and curls in its own
        # slow time: a wave (curl_k radians per node, curl_w rad/s) that travels down the strand
        S, j = nT + nA, np.arange(n)[None, :]
        self.node = j
        self.tube = np.concatenate([rng.uniform(*sp["tube"], nT), rng.uniform(*sp["arm_tube"], nA)])[:, None]
        # (tentacles are only ever drawn inward; arms are also eased outward to theirs, so they hang apart)
        self.tube_lo = np.concatenate([np.zeros(nT), np.full(nA, -1.5)])[:, None]
        self.curl_k, self.curl_w = rng.uniform(0.45, 1.0, (S, 1)), rng.uniform(0.12, 0.3, (S, 1))
        self.curl_p, self.curl_q = rng.uniform(0, TAU, (2, S, 1))
        psi = rng.uniform(0, TAU, (S, 1))
        self.curl_c, self.curl_s = np.cos(psi), np.sin(psi)
        self.curl_a = sp["curl"] * rng.uniform(0.6, 1.3, (S, 1)) * (j / (n - 1.0)) ** 0.7     # radii/s
        self.curl_a[nT:] *= 0.5
        # where every node sits on the path of the light wave (see _wave): the stroke's flick travels with it
        self.lam_node = np.concatenate([np.tile(0.30 + 0.70 * j / (n - 1.0), (nT, 1)),
                                        np.tile(0.12 + 0.60 * j / (n - 1.0), (nA, 1))])
        # a few tentacles sit in the clefts between lappets; a fringe of many is spread evenly
        slots = self.nlap if self.nlap >= nT else 0
        self.tth = (np.round(np.arange(nT) / nT * slots) / slots if slots else (np.arange(nT) + 0.3) / nT) * TAU
        self.tc, self.ts = np.cos(self.tth), np.sin(self.tth)
        self.ath = (np.arange(nA) + 0.5) / max(1, nA) * TAU
        self.t_ring = min(self.ns - 1, int(sp["tent_at"] * self.ns))
        mt = int(np.clip(float(tl.max()) / 0.8, 6, 420))
        self.Bt = Chains.basis(n, mt)
        self.tu = np.linspace(0, 1, mt)
        self.tw = (tl / mt * rng.uniform(0.7, 1.25, nT))[:, None]       # light each sample carries
        if sp["long_tent"]:
            self.tw[-1] *= 1.6
        self.tph = rng.uniform(0, 1, (nT, 1))
        self.tfall = (1.0 - 0.8 * self.tu) ** sp["tent_fall"]
        self.thue = sp["hue_tent"][0] + sp["hue_tent"][1] * self.tu[None, :] + rng.uniform(-0.03, 0.03, (nT, 1))
        st = sp["tent_stiff"]
        self.stiff = None
        if st:
            self.stiff = np.concatenate([np.full(nT, st), np.full(nA, 0.15)])[:, None] \
                * (1.0 - np.arange(n) / n)[None, :] ** 2
            if sp["long_tent"]:
                self.stiff[nT - 1] *= 0.15                               # the long one trails limp
        # arms: ribbons sampled every ~0.7 px along (arm_k stations) and across; a ribbon tapers, so each
        # station carries only as many samples as its width needs: ak / aqv list (station, position across)
        self.arm_n = 0
        if nA:
            self.arm_k = k = int(np.clip(float(al.max()) / 0.7, 6, 420))
            w0 = sp["arm_width"] * R
            self.Ba = Chains.basis(n, k)
            self.au = np.linspace(0, 1, k, dtype=F)
            self.awid = (w0 * (1 - self.au) ** 0.8 + 0.05 * R).astype(F)
            nq = np.clip(2 * self.awid * (1.0 + 0.6 * sp["arm_ruffle"]) / 0.7, 3, 44).astype(int) | 1
            self.ak = np.repeat(np.arange(k), nq)
            q = np.concatenate([np.linspace(-1, 1, m) for m in nq])
            self.aqv, self.agq = q.astype(F), (np.abs(q) ** 1.3).astype(F)
            # light per sample: the patch of ribbon it stands for, brighter toward the frilled edges
            self.apt = ((2.0 * self.awid / nq / k)[self.ak] * (0.075 + 0.42 * np.abs(q) ** 6)).astype(F)
            self.ahue = ((sp["hue_arm"][0] + sp["hue_arm"][1] * self.au[self.ak] + 0.05 * np.abs(q)) * 256.0).astype(F)
            self.aph = rng.uniform(0, TAU, (nA, 3)).astype(F)
            self.atw = (rng.uniform(2.0, 4.0, nA) * rng.choice((-1, 1), nA)).astype(F)
            self.alen = al.astype(F)
            self.arm_n = nA * len(q)
            hi = np.cumsum(nq) - 1                       # the two edge samples of every station: the frills
            self.aedge = np.stack([hi - nq + 1, hi])

    # ------------------------------------------------------------------ per-frame pose
    def _view(self, dt):
        """Three-quarter views: the apex stays tipped toward or away from the viewer, never edge-on for long."""
        self.pitch = self.side * (0.22 + 0.17 * (1.0 + self._pitch.step(dt)))
        self.spin += self.spin_rate * dt
        self.M = rot(self.tilt, self.pitch, self.spin)

    def _pose(self):
        """Meridian tables for the current beat phase: radius and height of every ring of both shells."""
        sp = self.sp
        c = pulse((self.phase - sp["lag"] * self.s) % 1.0) * (0.45 + 0.55 * self.effort)
        al = self.al0 + c * self.beta
        ca, sa = np.cos(al), np.sin(al)
        k, z = 1.0 - sp["squeeze"] * float(c[self.ns // 2]), self.zoom
        r = (np.cumsum(ca) - 0.5 * ca) * (self.ds * k * z)
        y = (-(np.cumsum(sa) - 0.5 * sa) * (self.ds * (2.0 - k)) + self.pivot) * z
        th = self.th * z
        self.mr = np.concatenate([r, r - th * sa]).astype(F)
        self.my = np.concatenate([y, y - th * ca]).astype(F)
        self.mnr, self.mny = sa.astype(F), ca.astype(F)
        j = self.t_ring
        self.rim_r, self.rim_y = float(r[j]), float(y[j])
        self.rim_dir = (float(ca[-1]), -float(sa[-1]))            # meridian tangent at the margin
        self.mouth_y = float(y[0] - th[0]) - 0.22 * self.R
        self.squeeze = float(c[-1])

    def _anchors(self):
        M = self.M
        ring = M[:, 0][None, :] * self.tc[:, None] + M[:, 2][None, :] * self.ts[:, None]
        self.ring_dir = ring
        ax = self.rim_r * ring + M[:, 1] * self.rim_y
        rr = 0.07 * self.R
        aa = rr * (M[:, 0][None, :] * np.cos(self.ath)[:, None] + M[:, 2][None, :] * np.sin(self.ath)[:, None]) \
            + M[:, 1] * self.mouth_y
        return np.concatenate([ax, aa]) + np.array([self.x, self.y, 0.0])

    # ------------------------------------------------------------------ simulation
    def update(self, dt, t, env):
        self.env, self.t = env, t
        sp, R = self.sp, self.R
        ph0 = self.phase
        self.phase = (self.phase + dt / (self.period * (1.25 - 0.4 * self.effort))) % 1.0
        if self.phase < ph0:                                       # a new beat: launch its light wave
            self.hue += self.hue_step
            self.beats = self.beats[1:] + [(t, self.hue)]
        if ph0 < 0.2 <= self.phase and env is not None and dt > 0:
            self._shed(env)
        th = float(pulse(self.phase))
        # thrust along the bell axis; drag; slight negative buoyancy
        M = self.M
        ax, ay = M[0, 1], M[1, 1]
        cur = env.drift if env is not None else 0.0
        acc = 0.95 * sp["thrust"] * R / max(1.0, self.period / 3.5) * th * self.effort
        self.vx += (1.6 * ax * acc - 0.9 * (self.vx - 0.35 * cur)) * dt     # leaning steers more than it tips
        self.vy += (ay * acc - 0.9 * self.vy + 0.055 * R) * dt
        self.x += self.vx * dt
        self.y += self.vy * dt
        # steering: lean toward the target, work harder when below it
        tx, ty = self.target
        want = 0.55 * math.tanh((tx - self.x) / (2.2 * R)) + 0.1 * self._wob.step(dt)
        self.tilt += (want - self.tilt) * (1 - math.exp(-dt / 4.0))
        eff = min(1.0, max(0.1, self.hover + (self.y - ty) / (2.5 * R)))
        self.effort += (eff - self.effort) * (1 - math.exp(-dt / 2.5))
        self._view(dt)
        self._pose()
        self.reach = self.reach0 * self.zoom
        self._route(dt, env, self.reach)
        if sp["pinwheel"]:
            self._pinwheel(dt)
        # strands drift with the water and sink a little.  A strand settles along the streamline that leaves
        # its anchor, so its shape is whatever the water around the animal is doing:
        A = self._anchors()
        P = self.chains.P
        fx, fy, fz = env.flow(P[..., 0], P[..., 1], P[..., 2]) if env is not None else (0.0, 0.0, 0.0)
        flow = np.empty_like(P)
        sink, e = sp["sink"] * R, sp["eddy"]
        a0, a1, a2 = float(M[0, 1]), float(M[1, 1]), float(M[2, 1])     # the bell's axis, apex first
        r0, r1, r2 = P[..., 0] - self.x, P[..., 1] - self.y, P[..., 2]
        d = -(r0 * a0 + r1 * a1 + r2 * a2)                              # how far behind the bell a node trails
        l0, l1, l2 = r0 + d * a0, r1 + d * a1, r2 + d * a2              # ... and how far off the axis
        rad = np.sqrt(l0 * l0 + l1 * l1 + l2 * l2) + 1e-6
        # the stroke's jet streams out of the bell and dies away behind it, so strands leave along the axis
        # and then hang; the wake draws them in toward the axis, each to its own distance; the stroke flicks
        # them outward again in a wave that runs down with the light; and every strand curls in its own time
        jet = 0.5 * R * th
        if sp["jet_reach"]:
            jet = jet * np.exp(-np.maximum(d, 0.0) / (sp["jet_reach"] * R))
        q = self._whip() * (sp["whip"] * R) / rad \
            - sp["wake"] * np.clip(d / R, 0.0, 1.0) * np.maximum(self.tube_lo, 1.0 - self.tube * R / rad)
        ph = self.curl_k * self.node - self.curl_w * t + self.curl_p
        cu, cv = self.curl_a * R * np.sin(ph), self.curl_a * R * np.cos(0.71 * ph + self.curl_q)
        sx, sz = self.splay[..., 0] * self.zoom, self.splay[..., 1] * self.zoom
        flow[..., 0] = e * fx + l0 * q + cu * self.curl_c - cv * self.curl_s - a0 * jet + sx
        flow[..., 1] = e * fy + l1 * q + sink - a1 * jet
        flow[..., 2] = e * fz + l2 * q + cu * self.curl_s + cv * self.curl_c - a2 * jet + sz
        # tentacles leave the rim along the bell wall (or at the species' own angle); arms hang from the mouth
        nT = self.nT
        root = np.empty((nT + self.nA, 3))
        if sp["tent_root"] is None:
            rd, ry = self.rim_dir
        else:
            a = sp["tent_root"] - 0.5 * self.squeeze
            rd, ry = math.sin(a), -math.cos(a)
        root[:nT] = rd * self.ring_dir + ry * M[:, 1]
        root[nT:] = -M[:, 1]
        if sp["long_tent"]:
            root[nT - 1] = 0.3 * self.ring_dir[nT - 1] - 0.95 * M[:, 1]
        if self.span is not None:
            self.chains.seg = self.seg0 * self.zoom               # a roaming animal's strands scale with it
        self.chains.step(A, flow, dt, root=root, stiff=self.stiff)
        self.A = A

    def _pinwheel(self, dt):
        """Atolla's alarm display, slowed to a lullaby: now and then blue light circles the crown."""
        self.pin_t -= dt
        if self.pin_t <= 0:
            self.pin_t = float(self.rng.uniform(60, 120))
            self.pin_run = float(self.rng.uniform(20, 28))
            self.pin_dir = float(self.rng.choice((-1, 1)))
        if self.pin_run > 0:                                       # a turn takes 20 s; the light swells in
            self.pin_run -= dt                                     # and dies away over several seconds
            self.pin_a += self.pin_dir * 0.32 * dt
        want = 1.0 if self.pin_run > 7.0 else 0.0
        self.pin += (want - self.pin) * (1 - math.exp(-dt / 3.0))

    def flash(self):
        """Debug hook: start the Atolla pinwheel now."""
        self.pin_t = 0.0

    def _shed(self, env):
        """On each stroke a few motes of light leave the rim and drift away."""
        n = int(self.sp["glints"] * min(1.0, self.R / (0.12 * self.H)) * (0.5 + 0.5 * self.effort))
        if n <= 0 or self.depth < 0.6:
            return
        rng = self.rng
        a = rng.uniform(0, TAU, n)
        M = self.M
        px = self.rim_r * (M[0, 0] * np.cos(a) + M[0, 2] * np.sin(a)) + M[0, 1] * self.rim_y
        py = self.rim_r * (M[1, 0] * np.cos(a) + M[1, 2] * np.sin(a)) + M[1, 1] * self.rim_y
        sp_ = rng.uniform(0.25, 0.8, n) * self.R
        hue = (self.sp["hue_bell"][0] + self.sp["hue_bell"][1] + self.hue + rng.uniform(-0.06, 0.06, n)) * 256
        rgb = self.lut[:, hue.astype(np.intp) & 255].T * 0.5 + 0.5
        env.shed(self.x + px, self.y + py, px / self.R * sp_ + self.vx, py / self.R * sp_ + 0.5 * self.R,
                 rgb * (0.5 + 0.5 * self.depth), rng.uniform(4.0, 9.0, n))

    def settle(self, env, steps=None):
        """Let the strands take their set - stiff ones spring into their arcs - before the animal is
        first seen (used when the scene opens with it already on stage).  Four seconds of rehearsal for the
        big ones; the small, distant ones need less (and the scene opens without a long stall)."""
        steps = steps or (40 if self.role in ("lead", "hero") else 18)
        x, y, ph, tm, light = self.x, self.y, self.phase, (self.dwell, self.retarget), (self.beats, self.hue)
        for _ in range(steps):
            self.update(0.1, self.t, env)
            self.x, self.y = x, y
        self.phase, self.vx, self.vy = ph, 0.0, 0.0
        self.dwell, self.retarget = tm
        self.beats, self.hue = light                  # (no light wave left over from the rehearsal)

    # ------------------------------------------------------------------ light
    def _wave(self, lam):
        """Brightness gain and palette shift at wave coordinate lam (0 apex .. 1 tentacle tips)."""
        gain = np.ones_like(lam)
        hue = np.full_like(lam, self.beats[0][1])
        T = self.period * 1.15
        for (t0, h1), (_, h0) in zip(self.beats[1:], self.beats[:-1]):
            # > 0 behind the wavefront, which starts a little above the apex so that it swells in
            d = (self.t - t0) / T - 0.1 - lam
            gain += 1.15 * np.exp(-(d / 0.09) ** 2) + 0.35 * np.exp(-np.maximum(d, 0) / 0.25) * (d > 0)
            hue += (h1 - h0) * smooth(-0.04, 0.12, d)
        return gain, hue * 256.0

    def _whip(self):
        """How strongly each strand node is being flicked by the strokes on their way down, (strands, nodes):
        the same travelling wavefronts as the light in _wave()."""
        T, w = self.period * 1.15, 0.0
        for t0, _ in self.beats[1:]:
            w = w + np.exp(-(((self.t - t0) / T - 0.1 - self.lam_node) / 0.1) ** 2)
        return w

    def _bell_strokes(self, env, X, Y, nz, b):
        """ASCII line art for the bell: the silhouette, the rim and the ribs."""
        M, c, s = self.M, self.pc, self.ps
        # silhouette: where the wall turns edge-on, the outline runs across the projected normal
        e = np.flatnonzero(np.abs(nz) < 0.3)
        ce, se, re = c[e], s[e], self.pri[e]
        nx = self.mnr[re] * (M[0, 0] * ce + M[0, 2] * se) + (self.mny * M[0, 1])[re]
        ny = self.mnr[re] * (M[1, 0] * ce + M[1, 2] * se) + (self.mny * M[1, 1])[re]
        env.stroke(X[e], Y[e], -ny, nx, b[e])
        sel = self.rim_i                                          # the rim runs around the axis
        cs, ss = c[sel], s[sel]
        env.stroke(X[sel], Y[sel], M[0, 2] * cs - M[0, 0] * ss, M[1, 2] * cs - M[1, 0] * ss, b[sel])
        if len(self.rib_i):                                       # ribs on the near wall run down the meridian
            sel = self.rib_i
            cs, ss, rs = c[sel], s[sel], self.pri[sel]
            ca, sa = self.mny[rs], self.mnr[rs]                   # whose tangent is (cos a, -sin a)
            env.stroke(X[sel], Y[sel], ca * (M[0, 0] * cs + M[0, 2] * ss) - sa * M[0, 1],
                       ca * (M[1, 0] * cs + M[1, 2] * ss) - sa * M[1, 1], b[sel] * RIB_INK * (nz[sel] > 0))

    def draw(self, img, glow, t):
        env, sp, M = self.env, self.sp, self.M
        cl = Cloud()
        lut = self.lut
        ink = env is not None and env.ink is not None
        if env is not None:
            lut = env.fog(lut, self.depth, axis=0)
        # ---- bell: shells, organs, rim
        c, s = self.pc, self.ps
        rr, yy = self.mr[self.ptab], self.my[self.ptab]
        X = rr * (M[0, 0] * c + M[0, 2] * s) + (M[0, 1] * yy + self.x)
        Y = rr * (M[1, 0] * c + M[1, 2] * s) + (M[1, 1] * yy + self.y)
        cz = M[2, 0] * c + M[2, 2] * s
        nz = self.mnr[self.pri] * cz + (self.mny * M[2, 1])[self.pri]
        front = nz > 0
        z = self.zoom                                            # light scales with the area a point stands for
        gain, hs = self._wave(self.lam_bell)
        b = (self.pb_ascii if ink else self.pb) * (gain * (z * z)).astype(F)[self.pri] * np.sqrt(np.abs(nz) + 0.06) \
            * np.where(front, F(1.0), F(sp["back"]))
        idx = (self.ph + hs.astype(F)[self.pri]).astype(np.intp) & 255
        if ink and self.clo is not None:
            b[self.clo[0]:self.clo[0] + self.clo[1]] *= F(sp["clover_ascii"])
        if self.light_i is not None:                              # rim lights breathe, each in its own time
            b[self.light_i] *= (0.62 + 0.38 * np.sin(0.9 * t + self.light_ph)).astype(F)
            idx[self.light_i] = (self.ph[self.light_i]).astype(np.intp) & 255
        col = lut[:, idx] * b
        if self.pin_i is not None and self.pin > 0.01:            # the pinwheel: three arms of blue light
            pc, ps = c[self.pin_i], s[self.pin_i]
            glowb = np.zeros(len(pc), F)
            for k in range(3):                                   # each arm: a bright head and a soft tail
                a = self.pin_a + k * TAU / 3
                b_ = a - 0.45 * self.pin_dir
                glowb += np.exp(7.0 * (pc * math.cos(a) + ps * math.sin(a) - 1.0)) \
                    + 0.3 * np.exp(5.0 * (pc * math.cos(b_) + ps * math.sin(b_) - 1.0))
            glowb *= self.pin_w * (self.pin * 0.7 * z * z) * np.where(front[self.pin_i], F(1.0), F(0.6))
            col[:, self.pin_i] += np.array([[0.14], [0.45], [1.0]], F) * glowb * (0.3 + 0.7 * self.depth)
        cl.add(X, Y, col, self.play0 + front * self.play1)
        if ink:
            self._bell_strokes(env, X, Y, nz, b)
            if self.clo is not None and sp["clover_ink"]:         # the clover's horseshoes are lines to follow
                i0, k, n = self.clo
                cx, cy = X[i0:i0 + k].reshape(-1, n), Y[i0:i0 + k].reshape(-1, n)
                env.stroke(cx, cy, np.gradient(cx, axis=1), np.gradient(cy, axis=1), b[i0:i0 + k] * sp["clover_ink"])
        # ---- tentacles
        nT = self.nT
        pts = self.chains.curve(self.Bt, slice(0, nT))
        gain, hs = self._wave(0.30 + 0.70 * self.tu)
        bead = np.maximum(0.0, np.cos(TAU * (self.tu[None, :] * 5.0 - t * 0.17 + self.tph))) ** 4
        lay = np.where(self.A[:nT, 2] > 0, FRONT, BACK)
        b = self.tw * self.tfall * (0.5 + 0.5 * bead) * gain * (z * sp["tent_bright"]) \
            * np.where(lay == FRONT, 1.0, 0.25 + 0.75 * sp["back"])[:, None]
        idx = ((self.thue * 256.0 + hs).astype(np.intp) & 255).ravel()
        hair = sp["tent_hair"]                                    # threads; else cords (see BASE)
        px, py = env.crisp(pts[..., 0], pts[..., 1]) if hair and env is not None else (pts[..., 0], pts[..., 1])
        cl.add(px, py, lut[:, idx] * b.ravel().astype(F), np.repeat(lay, len(self.Bt)))
        if ink:
            d = np.gradient(pts[..., :2], axis=1)
            env.stroke(px, py, d[..., 0], d[..., 1], b, fine=hair)
            if hair and sp["tent_len"][1] > 1.0:                  # on long threads the beads show as
                on = bead > 0.75                                  # round glyphs (a short fringe would only
                env.bead(px[on], py[on], b[on])                   # turn into a string of them)
        # ---- oral arms: ruffled ribbons around the arm chains.  Each station has a width vector that
        # twists along the arm and a ruffle vector across it that grows toward the ribbon's edges
        if self.nA:
            C = self.chains.curve(self.Ba, slice(nT, None)).astype(F)     # (arms, stations, 3)
            u, ki = self.au[None, :], self.ak
            phi = self.aph[:, :1] + self.atw[:, None] * u + F(0.25 * math.sin(t * 0.13))
            cp, sn = np.cos(phi), np.sin(phi)
            wid = self.awid * F(z)
            ruf = (np.sin(TAU * (3.0 * u - 0.16 * t) + self.aph[:, 1:2])
                   + 0.6 * np.sin(TAU * (5.3 * u - 0.23 * t) + self.aph[:, 2:3])) * (wid * F(sp["arm_ruffle"]))
            X = C[:, ki, 0] + (wid * (cp * M[0, 0] + sn * M[0, 2]))[:, ki] * self.aqv \
                + (ruf * (cp * M[0, 2] - sn * M[0, 0]))[:, ki] * self.agq
            Y = C[:, ki, 1] + (wid * (cp * M[1, 0] + sn * M[1, 2]))[:, ki] * self.aqv \
                + (ruf * (cp * M[1, 2] - sn * M[1, 0]))[:, ki] * self.agq
            gain, hs = self._wave(0.12 + 0.6 * self.au)
            # (dimmer where they hang inside the bell, so the bell stays a bell and the arms pour out of it)
            b = self.alen[:, None] * ((gain * (1.0 - 0.6 * self.au) * (0.4 + 0.6 * smooth(0.04, 0.26, self.au))
                                       * (sp["arm_bright"] * (sp["ascii_arms"] if ink else 1.0) * z * z)).astype(F)[ki]
                                      * self.apt)
            idx = (self.ahue + hs.astype(F)[ki]).astype(np.intp) & 255
            cl.add(X, Y, lut[:, np.tile(idx, self.nA)] * b.ravel(), CORE)
            if ink:                                               # the frilled edges are lines to follow
                w = ARM_INK * smooth(0.12, 0.3, self.au)          # (not inside the bell, where they only clutter)
                for e in self.aedge:
                    ex, ey = X[:, e], Y[:, e]
                    env.stroke(ex, ey, np.gradient(ex, axis=1), np.gradient(ey, axis=1), b[:, e] * w)
        cl.flush(img, glow, env, veil=sp["veil"], bloom=0.35 + SOFT * (1.0 - self.depth), lit=0.5)


# kind -> class, for the scene's CREATURES table
KINDS = {k: Medusa for k in SPECIES}
