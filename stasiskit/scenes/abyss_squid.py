# SPDX-License-Identifier: AGPL-3.0-or-later
"""ABYSSAL TANK - the squid.

Squid        one squid in 3-D (firefly squid, glass squid, jewel squid: the same machine with different
             numbers).  The mantle and head are a surface of revolution around the body axis, drawn like
             the jellyfish as a translucent shell of light points, with pigment spots that breathe and
             rows of photophores on the belly.  Two fins near the tip carry a travelling wave; the eyes
             are solid dark discs ringed with light; the funnel sits under the head.  Eight arms and
             two longer tentacles are chains hung from the crown, so they trail, lag and gather.
SquidShoal   the far background of that variant: a loose shoal of tiny squid as one batch of arrays.

Motion.  A squid swims backwards: the mantle fills slowly, then squeezes the water out through the
funnel and the animal glides tip first, arms streaming in a bundle; as it slows, the crown opens and
the fins take over.  Each squeeze also launches a wave of light that runs from the mantle tip along
the photophore rows and out to the arm tips.  The belly lights answer the light from above (counter-
illumination: brighter inside a shaft), and when two squid pass close both let their lights swell
into a soft blue flare.

Everything except the eyes is a cloud of light points (see abyss_kit); nothing is drawn per pixel.
"""

import math

import numpy as np

from .abyss_kit import BACK, CORE, FRONT, F, TAU, Chains, Cloud, Creature, Swimmer, make_lut, profile, rot, smooth
from ..util import Drift

LUTS = {
    # shell (0 .. 0.15), photophores (around 0.3), pigment (0.62 .. 0.8), organs (0.9)
    "firefly": make_lut([(0.00, (0.46, 0.66, 1.00)), (0.14, (0.30, 0.82, 1.00)), (0.30, (0.16, 0.46, 1.00)),
                         (0.46, (0.50, 0.42, 1.00)), (0.62, (1.00, 0.40, 0.42)), (0.78, (1.00, 0.62, 0.30)),
                         (0.90, (0.95, 0.88, 0.80))]),
    "glass": make_lut([(0.00, (0.62, 0.86, 1.00)), (0.14, (0.50, 1.00, 0.92)), (0.30, (0.30, 0.95, 0.80)),
                       (0.46, (0.60, 0.70, 1.00)), (0.62, (1.00, 0.72, 0.50)), (0.78, (1.00, 0.86, 0.45)),
                       (0.90, (1.00, 0.80, 0.55))]),
    "jewel": make_lut([(0.00, (1.00, 0.30, 0.32)), (0.14, (1.00, 0.42, 0.30)), (0.30, (0.45, 0.80, 1.00)),
                       (0.46, (0.90, 0.40, 0.80)), (0.62, (1.00, 0.22, 0.22)), (0.78, (1.00, 0.50, 0.24)),
                       (0.90, (1.00, 0.70, 0.60))]),
}

# ---------------------------------------------------------------------------------------------
# species: every number that tells one squid from another.  Lengths are in mantle lengths (the mantle
# is two body radii long), brightnesses are light per pixel of surface, hues are positions on the ramp.
# s runs along the body axis: 0 at the mantle tip (which leads when it swims), 1 at the collar.
# ---------------------------------------------------------------------------------------------
BASE = dict(
    lut="firefly",
    mantle=((0.0, 0.0), (0.06, 0.15), (0.2, 0.36), (0.4, 0.62), (0.6, 0.85), (0.78, 1.0), (0.92, 0.98), (1.0, 0.9)),
    head=((1.0, 0.6), (1.05, 0.74), (1.12, 0.7), (1.18, 0.46)),     # profile of neck and head, as radius / wide
    wide=0.15,                        # largest radius of the mantle
    breath=0.085,                     # how much the mantle swells and narrows with the jet cycle
    glass=0.085, back=0.4,            # the shell, and the far wall relative to the near one
    rim=0.3,                          # the edge of the mantle opening
    pigment=0.4, spots=0.6,           # chromatophores: brightness, density
    rows=5, row_gap=0.42, photo=0.6,  # photophore rows on the belly: count, spacing around the body, brightness
    gland=0.0,                        # a bright spindle inside (the glass squid's only opaque organ)
    fin_at=(0.0, 0.5), fin_wide=0.26, fin_peak=0.62, fin_lift=0.3, fin=0.05,   # fins: where along s, how wide,
    #                                   where along the fin it is widest (an arrowhead), where around the body
    eye=0.06, eye_at=1.075, eye_out=0.82,     # eyes: radius, place along s, distance off the axis / head radius
    eye_photo=5,                      # photophores on the lower rim of each eye
    arm=(0.4, 0.52), arm_thick=0.021, arm_photo=0.3,       # the eight arms
    tip_photo=1.5,                    # three big lights on the tips of the two ventral arms
    tent=(0.9, 1.15), tent_gather=0.5,                     # the two tentacles: length; how short they draw in
    splay=(0.1, 0.36),                # how far the crown opens: streamlined .. relaxed
    period=(5.5, 7.5), thrust=2.2,    # seconds per jet for a full-size animal; its strength
    veil=(0.0, 1.5, 3.5),
    hue_shell=(0.02, 0.1), hue_photo=0.3, hue_pig=(0.62, 0.16), hue_any=0.04,
    glints=4,                         # motes the jet blows out of the funnel
    ascii_glass=0.45, ascii_spots=2.0,  # ASCII: share of the shell's light drawn, and of the pigment spots' (a
    #                                   fainter shell lets spots and lights read as marks on a clear body, not a slab)
)
SPECIES = {
    # firefly squid: a small reddish squid studded with blue lights, three big ones on each ventral arm tip
    "firefly": dict(BASE),
    # glass squid (a cranchiid): a clear, rounder mantle with small paddle fins at the very tip, short arms,
    # big eyes with lights under them, and one bright organ inside
    "glass": dict(BASE, lut="glass",
                  mantle=((0.0, 0.0), (0.04, 0.16), (0.12, 0.42), (0.28, 0.78), (0.48, 0.98), (0.62, 1.0),
                          (0.82, 0.86), (1.0, 0.62)),
                  head=((1.0, 0.42), (1.05, 0.56), (1.12, 0.54), (1.17, 0.36)), wide=0.2, breath=0.06,
                  glass=0.05, back=0.6, rim=0.22, pigment=0.3, spots=0.3, rows=0, gland=0.5,
                  fin_at=(0.0, 0.2), fin_wide=0.13, fin_peak=0.5, fin=0.04, eye=0.062, eye_out=1.15, eye_photo=3,
                  arm=(0.2, 0.3), arm_thick=0.017, arm_photo=0.18, tip_photo=0.0, tent=(0.55, 0.75),
                  period=(7.0, 9.0), thrust=1.5, veil=(0.0, 0.6, 1.2), hue_shell=(0.0, 0.14), hue_photo=0.26,
                  hue_any=0.08),
    # jewel squid (a histioteuthid, the "strawberry squid"): crimson, covered all over in jewel-like lights
    "jewel": dict(BASE, lut="jewel", wide=0.17, glass=0.085, back=0.3, pigment=0.4, spots=0.5,
                  rows=9, row_gap=0.7, photo=0.6, fin_at=(0.0, 0.36), fin_wide=0.2, fin_peak=0.55, eye=0.058,
                  arm=(0.55, 0.7), arm_thick=0.026, arm_photo=0.45, tip_photo=0.0, tent=(1.0, 1.2),
                  period=(6.5, 8.5), thrust=1.8, veil=(0.0, 2.0, 5.0), hue_shell=(0.0, 0.1), hue_photo=0.3,
                  hue_any=0.03),
}

PIVOT = 0.6          # the animal's centre sits this far along the mantle
SOFT = 0.8           # extra share of a distant animal's light that goes into the bloom (as for the jellies)
JET = (0.5, 0.74)    # the part of the cycle in which the mantle squeezes


def _cycle(u):
    """The jet cycle at phase u: how full the mantle is (-1 squeezed .. 1 full) and the thrust (0..1).
    A slow intake, a squeeze, a glide."""
    if u < JET[0]:
        return -math.cos(math.pi * u / JET[0]), 0.0
    if u < JET[1]:
        v = (u - JET[0]) / (JET[1] - JET[0])
        return math.cos(math.pi * v), math.sin(math.pi * v) ** 2
    return -1.0, 0.0


class Squid(Swimmer):
    """A squid.  kind: key of SPECIES; R: body radius in pixels (the mantle is 2 R long, the arms trail
    another R or so behind the head, the tentacles twice that); (x, y): its centre, on the mantle.

    Everything is built once, in pixels, for the size the animal has at its closest; an animal that
    roams (Swimmer.roam) is drawn and simulated at self.zoom times that size."""

    roams = True
    margin = 1.6         # (a newcomer faces the way it swims, tip first: its arms trail out of sight behind it)
    haunt = (0.28, 0.64)

    def __init__(self, rng, W, H, look, kind="firefly", R=18.0, depth=1.0, x=None, y=None, role="hero"):
        visitor = x is None                                       # a rare visitor picks its own way in
        if visitor:
            x = -self.margin * R if rng.random() < 0.5 else W + self.margin * R
            y = float(rng.uniform(0.2, 0.75)) * H
        self._stage(rng, W, H, R, depth, x, y, role)
        if visitor:                                               # ... comes a good way into the tank, and soon
            self.target = (float(rng.uniform(0.3, 0.7)) * W, float(rng.uniform(0.25, 0.65)) * H)    # glides on
            self.dwell = float(rng.uniform(30, 50))
        self.kind, self.sp = kind, SPECIES[kind]
        sp = self.sp
        self.Lm = 2.0 * self.R
        self.lut = LUTS[sp["lut"]]
        self.hue = float(rng.uniform(-1, 1)) * sp["hue_any"]
        self.tilt = float(rng.uniform(0, TAU))                    # heading: 0 = tip up, clockwise positive
        self.spin = -math.sin(self.tilt) * 0.95
        self.pitch = 0.0
        self._pitch = Drift(period=float(rng.uniform(16, 26)), seed=int(rng.integers(1 << 30)))
        self._roll = Drift(period=float(rng.uniform(18, 30)), seed=int(rng.integers(1 << 30)))
        self._wob = Drift(period=float(rng.uniform(9, 15)), seed=int(rng.integers(1 << 30)))
        # big animals jet slowly; small ones (far away, or a small terminal) a little faster
        self.period = float(rng.uniform(*sp["period"])) * (0.6 + 0.4 * min(1.0, self.R / (0.2 * H)))
        self.phase = float(rng.uniform(0, 1))
        self.effort, self.open, self.turn = 0.4, 1.0, 0.0
        self.beats = [-99.0, -99.0]                               # when the last two light waves set out
        self.flare, self.flare_t, self.flare_rest = 0.0, -99.0, float(rng.uniform(60, 180))
        self.gather, self.gather_t = 1.0, float(rng.uniform(8, 25))     # tentacles: how far out, and until when
        self.reach_out = True
        self._fresh = True
        self._build_body()
        self._build_fins()
        self._build_arms()
        self._orient(0.0)
        self._pose()
        A, root = self._anchors()
        self.chains.hang(A, root)
        self.cost = len(self.pc) + len(self.fw) + self.arm_n

    # ------------------------------------------------------------------ static geometry
    def _build_body(self):
        sp, rng, Lm = self.sp, self.rng, self.Lm
        Rm = self.Rm = sp["wide"] * Lm
        step = 0.82 + 0.3 * min(1.0, max(0.0, (Lm - 40.0) / 60.0))       # big animals can be a bit sparser
        s_end = sp["head"][-1][0]
        # meridian: rings along the axis; the mantle (s <= 1) and the neck and head that slip out of it
        nm = int(np.clip(Lm / step, 6, 220))
        nh = int(np.clip((s_end - 1.0) * Lm / step, 2, 60))
        s = np.concatenate([(np.arange(nm) + 0.5) / nm, 1.0 + (np.arange(nh) + 0.5) / nh * (s_end - 1.0)])
        self.s, self.nm = s, nm
        rad = lambda q: np.where(q <= 1.0, profile(sp["mantle"], np.minimum(q, 1.0)),
                                 profile(sp["head"], np.maximum(q, 1.0), soft=0.12)) * Rm
        self.rad = rad
        r0 = rad(s)
        dr = np.concatenate([np.gradient(r0[:nm]) * (nm / Lm), np.gradient(r0[nm:]) * (nh / ((s_end - 1.0) * Lm))])
        self.r0, self.y0 = r0, Lm * (PIVOT - s)
        self.pw = np.where(s <= 1.0, smooth(0.08, 0.6, s), 0.0)         # where the mantle swells with the cycle
        nrm = np.hypot(1.0, dr)
        nr, ny = 1.0 / nrm, dr / nrm                                    # outward normal: radial and axial part
        ds = np.concatenate([np.full(nm, Lm / nm), np.full(nh, (s_end - 1.0) * Lm / nh)])
        parts = []
        for i in range(nm + nh):
            n = int(max(5, math.ceil(TAU * r0[i] / step)))
            parts.append((np.full(n, i), (np.arange(n) + (0.5 if i % 2 else 0.0)) / n * TAU,
                          np.full(n, TAU * max(r0[i], 0.3) / n * ds[i] * nrm[i])))
        ri, th, area = (np.concatenate(p) for p in zip(*parts))
        sv = s[ri]
        dors = np.sin(th)                                               # +1 on the back, -1 on the belly
        speck = rng.uniform(0.8, 1.2, len(sv))
        rim = np.exp(-((1.0 - sv) / (1.3 / nm)) ** 2) * (sv <= 1.0)
        # the back carries the pigment and is a little denser; the head is a shade dimmer than the mantle
        b = sp["glass"] * (1.0 + 0.35 * np.clip(dors, 0, 1) + 0.5 * smooth(0.25, 0.0, sv)) * speck \
            * np.where(sv > 1.0, 0.8, 1.0) + sp["rim"] * rim
        h = sp["hue_shell"][0] + sp["hue_shell"][1] * sv + 0.05 * np.clip(dors, 0, 1)
        self.n_shell = len(ri)
        self.rim_i = np.flatnonzero(rim > 0.5)
        area_all = float(area[sv <= 1.0].sum())
        b = b * area
        # chromatophores: pigment spots scattered over the mantle and head, most of them on the back
        nc = int(np.clip(area_all / 7.0 * sp["spots"], 6, 900))
        cs_ = np.clip(rng.beta(1.6, 1.3, nc) * s_end, 0.03, s_end - 0.01)
        cth = np.pi / 2 + rng.normal(0, 1.05, nc)
        cri = np.clip(np.searchsorted(s, cs_), 0, len(s) - 1)
        self.c_w, self.c_ph = rng.uniform(0.14, 0.5, nc), rng.uniform(0, TAU, nc)
        cb = sp["pigment"] * rng.uniform(0.45, 1.3, nc) * min(1.0, 0.35 + Lm / 60.0)
        ch = sp["hue_pig"][0] + sp["hue_pig"][1] * rng.random(nc)
        # photophores: rows of small lights along the belly
        nrow = sp["rows"] if Lm >= 26 else min(sp["rows"], 3) if Lm >= 12 else min(sp["rows"], 1)
        k = int(np.clip(Lm / 3.4, 4, 30)) if nrow else 0
        ps_ = np.tile(np.linspace(0.1, 0.95, k), nrow)
        row = np.repeat(np.arange(nrow) - (nrow - 1) / 2.0, k)
        pth = -np.pi / 2 + row * sp["row_gap"] + rng.normal(0, 0.03, nrow * k)
        ps_ = ps_ + (np.abs(row) % 2) * 0.5 * 0.85 / max(k, 1) + rng.normal(0, 0.004, nrow * k)
        pri = np.clip(np.searchsorted(s, ps_), 0, len(s) - 1)
        pb = sp["photo"] * rng.uniform(0.7, 1.2, nrow * k) * min(1.0, 0.4 + Lm / 50.0)
        self.p_lam = 0.5 * ps_                                          # place on the path of the light wave
        self.p_tw = rng.uniform(0, TAU, nrow * k)
        ri, th = np.concatenate([ri, cri, pri]), np.concatenate([th, cth, pth])
        self.pri = ri.astype(np.intp)
        self.pc, self.ps = np.cos(th).astype(F), np.sin(th).astype(F)
        self.pnr, self.pny = nr[ri].astype(F), ny[ri].astype(F)
        self.pb = np.concatenate([b, cb, pb]).astype(F)
        self.ph = (np.concatenate([h, ch, np.full(nrow * k, sp["hue_photo"])]) * 256.0).astype(F)
        self.n_pig = self.n_shell + nc
        self.lam_s = (0.5 * np.minimum(s, 1.0)).astype(F)
        # the gland: a spindle of light on the axis
        g = np.linspace(0.42, 0.74, max(4, int(0.32 * Lm / step)))
        self.g_y = Lm * (PIVOT - g)
        self.g_b = sp["gland"] * np.sin(np.pi * (g - 0.42) / 0.32) ** 0.6 * (0.32 * Lm / len(g)) * min(1.0, Lm / 30.0)
        # the funnel: a short nozzle under the head, pointing back along the arms
        fu = np.linspace(0.0, 1.0, 4)[:, None]
        fa = (np.arange(8) / 8.0 * TAU)[None, :]
        fr = Lm * (0.036 - 0.014 * fu)
        y_f = Lm * (PIVOT - (0.97 + 0.15 * fu))
        z_f = -(float(rad(0.99)) * 0.62 + (float(rad(1.1)) * 1.05 - float(rad(0.99)) * 0.62) * fu) - 0.012 * Lm
        self.f_loc = np.stack([(fr * np.cos(fa)).ravel(), (y_f + 0 * fa).ravel(),
                               (z_f + fr * np.sin(fa) * 0.8).ravel()])
        self.f_b = (sp["glass"] * 1.6 * (0.6 + 1.2 * fu ** 2) * (TAU * fr / 8.0) * (0.15 * Lm / 4.0) + 0 * fa).ravel()
        self.f_tip = np.array([0.0, float(y_f[-1, 0]), float(z_f[-1, 0])])
        # eyes: where they sit, and the ring and photophores drawn around each
        self.eye_r = sp["eye"] * Lm
        self.eye_loc = np.array([float(rad(sp["eye_at"])) * sp["eye_out"], Lm * (PIVOT - sp["eye_at"]), 0.0])
        ne = int(np.clip(TAU * self.eye_r / 0.9, 6, 40))
        ea = np.arange(ne) / ne * TAU
        self.eye_ring = np.stack([np.cos(ea), np.sin(ea)])
        self.reach0 = Lm * (max(PIVOT, s_end - PIVOT) + sp["tent"][1]) + 2.0

    def _build_fins(self):
        """Two fins near the tip.  Each is a patch (a along the mantle, b outward) whose points keep a
        fixed place C plus a ripple vector V times the sine of their own phase."""
        sp, Lm = self.sp, self.Lm
        f0, f1 = sp["fin_at"]
        step = 0.9
        na = int(np.clip((f1 - f0) * Lm / step, 4, 90))
        nb = int(np.clip(sp["fin_wide"] * Lm / step, 2, 40))
        a = (np.arange(na) + 0.5) / na
        b = (np.arange(nb) + 1.0) / nb
        A, B = (g.ravel() for g in np.meshgrid(a, b, indexing="ij"))
        sa = f0 + (f1 - f0) * A
        ra = self.rad(sa)
        pk = sp["fin_peak"]                                    # an arrowhead: it widens from the tip, then cuts back
        wid = sp["fin_wide"] * Lm * np.where(A < pk, (A / pk) ** 0.9,
                                             1.0 - (np.maximum(A - pk, 0.0) / (1.0 - pk)) ** 1.7)
        lift = sp["fin_lift"]
        C, V, ph = [], [], []
        for side in (1.0, -1.0):
            out = np.array([side * math.cos(0.15), 0.0, math.sin(0.15)])
            nrm = np.array([-side * math.sin(0.15), 0.0, math.cos(0.15)])
            base = np.stack([side * ra * math.cos(lift), Lm * (PIVOT - sa), ra * math.sin(lift)])
            C.append(base + out[:, None] * (B * wid))
            V.append(nrm[:, None] * (wid * B ** 1.5))
            ph.append(TAU * 1.25 * A + (0.0 if side > 0 else 0.5))
        self.fC, self.fV = np.concatenate(C, axis=1), np.concatenate(V, axis=1)
        self.fph = np.concatenate(ph)
        edge = B > 1.0 - 0.6 / nb
        w = sp["fin"] * (wid / nb) * ((f1 - f0) * Lm / na) * (1.0 + 4.0 * edge + 0.8 * (np.cos(TAU * 5 * A) > 0.6))
        self.fw = np.concatenate([w, w]).astype(F)
        self.f_edge = np.concatenate([edge, edge])
        self.fhue = float((sp["hue_shell"][0] + 0.12) * 256.0)

    def _build_arms(self):
        sp, rng, Lm = self.sp, self.rng, self.Lm
        nA = self.nA = 8
        al = rng.uniform(*sp["arm"], nA) * Lm
        ang = (np.arange(nA) + 0.5) / nA * TAU                  # around the crown; sin < 0: the ventral side
        self.vent = np.flatnonzero(np.sin(ang) < -0.8)          # the ventral pair (arms IV)
        al[self.vent] *= 1.12
        tl = rng.uniform(*sp["tent"], 2) * Lm
        ang = np.concatenate([ang, [-np.pi / 4, -3 * np.pi / 4]])
        self.ac, self.as_ = np.cos(ang), np.sin(ang)
        n = self.nn = int(np.clip(float(tl.max()) / 5.0, 6, 13))
        self.chains = Chains(np.concatenate([al, tl]) / (n - 1), n)
        self.seg0 = self.chains.seg.copy()
        S, j = nA + 2, np.arange(n)[None, :]
        self.crown_r = 0.4 * float(self.rad(sp["head"][-1][0]))
        self.crown_y = Lm * (PIVOT - sp["head"][-1][0])
        st = np.concatenate([np.full(nA, 0.55), np.full(2, 0.16)])[:, None]
        self.stiff = st * (1.0 - j / n) ** 1.3 + 0.03
        self.tube = np.concatenate([rng.uniform(0.6, 1.0, nA), rng.uniform(0.3, 0.6, 2)])[:, None]
        # every strand curls slowly in its own time (waves that run down it)
        self.curl_k, self.curl_w = rng.uniform(0.5, 1.0, (S, 1)), rng.uniform(0.15, 0.32, (S, 1))
        self.curl_p, self.curl_q = rng.uniform(0, TAU, (2, S, 1))
        self.curl_a = 0.05 * Lm * rng.uniform(0.6, 1.3, (S, 1)) * (j / (n - 1.0)) ** 1.3
        self.node = j
        # arms: samples along each, drawn as a centre line and two edges where they are thick enough
        ma = self.ma = int(np.clip(float(al.max()) / 0.8, 5, 260))
        self.Ba = Chains.basis(n, ma)
        u = self.au = np.linspace(0, 1, ma)
        w0 = sp["arm_thick"] * Lm
        self.aw = w0 * (1.0 - u) ** 0.8
        self.tubes = w0 >= 0.85
        self.ab = (al / ma)[:, None] * (0.085 * (1.0 - 0.55 * u))[None, :]
        self.lam_a = 0.56 + 0.44 * u
        gap = max(2, int(round(3.6 / 0.8)))
        self.ak = np.arange(gap, ma - 1, gap)                   # samples that carry a photophore
        self.a_tw = rng.uniform(0, TAU, (nA, len(self.ak)))
        self.tips = np.array([ma - 1, max(0, ma - 1 - gap), max(0, ma - 1 - 2 * gap)])
        mt = self.mt = int(np.clip(float(tl.max()) / 0.8, 5, 420))
        self.Bt = Chains.basis(n, mt)
        tu = self.tu = np.linspace(0, 1, mt)
        club = smooth(0.74, 0.86, tu)
        self.tb = (tl / mt)[:, None] * (0.05 * (1.0 - 0.4 * tu) + 0.1 * club * np.cos(TAU * tu * 14.0) ** 2)[None, :]
        self.arm_n = nA * ma * (3 if self.tubes else 1) + nA * len(self.ak) + 2 * mt

    # ------------------------------------------------------------------ per-frame pose
    def _orient(self, dt):
        """Heading, roll and pitch.  A squid keeps its back up: seen from the side when it travels level,
        from above when it climbs or dives, with a slow roll and a slow nod on top."""
        want = -math.sin(self.tilt) * (math.pi / 2 - 0.55) + 0.4 * self._roll.step(dt) - 0.8 * self.turn
        self.spin += (want - self.spin) * (1.0 - math.exp(-dt / 2.5))
        self.pitch = 0.42 * self._pitch.step(dt)
        self.M = rot(self.tilt, self.pitch, self.spin)

    def _pose(self):
        """Meridian tables for this moment of the jet cycle."""
        z = self.zoom
        fill, self.push = _cycle(self.phase)
        self.fill = fill = fill * (0.4 + 0.6 * self.effort)
        self.mr = (self.r0 * (1.0 + self.sp["breath"] * fill * self.pw) * z).astype(F)
        self.my = (self.y0 * np.where(self.s <= 1.0, 1.0 - 0.015 * fill, 1.0) * z).astype(F)

    def _anchors(self):
        """Where the ten strands leave the crown, and the direction each sets out in."""
        M, z = self.M, self.zoom
        ring = M[:, 0][None, :] * self.ac[:, None] + M[:, 2][None, :] * self.as_[:, None]
        A = ring * (self.crown_r * z) + M[:, 1] * (self.crown_y * z) + np.array([self.x, self.y, 0.0])
        lo, hi = self.sp["splay"]
        root = -M[:, 1][None, :] + ring * (lo + (hi - lo) * self.open)
        root[self.nA:] = -M[:, 1] + ring[self.nA:] * 0.06
        return A, root / np.linalg.norm(root, axis=1, keepdims=True)

    # ------------------------------------------------------------------ simulation
    def update(self, dt, t, env):
        self.env, self.t = env, t
        sp, R = self.sp, self.R
        if self._fresh:                                            # a newcomer faces the way it will swim
            self._fresh = False
            tx, ty = self.target
            if math.hypot(tx - self.x, ty - self.y) > R:
                self.tilt = math.atan2(tx - self.x, -(ty - self.y))
                self.spin = -math.sin(self.tilt) * 0.95
                self._orient(0.0)
                self.chains.hang(*self._anchors())
        ph0 = self.phase
        self.phase = (ph0 + dt / (self.period * (1.3 - 0.5 * self.effort))) % 1.0
        if ph0 < JET[0] <= self.phase and dt > 0:                  # the squeeze: light sets out, the funnel puffs
            self.beats = [self.beats[1], t]
            self._puff(env)
        # steering: turn the tip toward the target, slowly; near it, hover and let the heading wander
        tx, ty = self.target
        dist = math.hypot(tx - self.x, ty - self.y)
        far = min(1.0, dist / (2.2 * R))
        aim_at = math.atan2(tx - self.x, -(ty - self.y))
        want = aim_at if dist > 0.6 * R or self.leaving else self.tilt
        d = (want - self.tilt + math.pi) % TAU - math.pi
        turn = (max(-1.0, min(1.0, d * 1.2)) * 0.2 * (0.3 + 0.7 * far) + 0.05 * self._wob.step(dt))
        self.turn += (turn - self.turn) * (1.0 - math.exp(-dt / 1.5))
        self.tilt = (self.tilt + self.turn * dt + math.pi) % TAU - math.pi
        # no jetting while it faces the wrong way - judged against the target itself, also while it hovers (else a
        # hovering squid jets on along whatever way it faces and drifts off to the edge of the frame)
        aim = max(0.0, math.cos((aim_at - self.tilt + math.pi) % TAU - math.pi))
        eff = 1.0 if self.leaving else 0.12 + 0.88 * far * aim
        self.effort += (eff - self.effort) * (1.0 - math.exp(-dt / 3.0))
        self._orient(dt)
        self._pose()
        # thrust along the axis (tip first), a little from the fins; the body slips sideways much less easily
        M = self.M
        ax, ay = float(M[0, 1]), float(M[1, 1])
        acc = sp["thrust"] * R / self.period * self.push * (0.15 + 0.85 * self.effort) + 0.02 * R * self.effort
        cur = env.drift if env is not None else 0.0
        vx, vy = self.vx - 0.35 * cur, self.vy
        va = vx * ax + vy * ay
        lx, ly = vx - va * ax, vy - va * ay
        va += (acc - 0.5 * va) * dt
        k = math.exp(-1.8 * dt)
        self.vx, self.vy = va * ax + lx * k + 0.35 * cur, va * ay + ly * k
        self.x += self.vx * dt
        self.y += self.vy * dt
        glide = min(1.0, max(0.0, va / (0.14 * R + 1e-6)))
        self.open += ((1.0 - glide) - self.open) * (1.0 - math.exp(-dt / 1.8))
        self.reach = self.reach0 * self.zoom
        self._route(dt, env, self.reach)
        # the flare that answers a neighbour swells in and dies away over seconds
        self.flare_rest -= dt
        age = t - self.flare_t
        want = 1.0 if 0.0 <= age < 3.2 else 0.0
        self.flare += (want - self.flare) * (1.0 - math.exp(-dt / (2.0 if want else 3.0)))
        if self.flare < 0.004:
            self.flare = 0.0
        if self.flare > 0.05 and env is not None:
            env.lamp(self.x, self.y, 2.2 * R, np.array([0.1, 0.3, 0.75]) * (0.5 * self.flare * self.depth))
        # the tentacles reach out for a while, then gather again
        self.gather_t -= dt
        if self.gather_t <= 0.0:
            self.reach_out = not self.reach_out
            self.gather_t = float(self.rng.uniform(14, 34) if self.reach_out else self.rng.uniform(6, 14))
        self.gather += ((1.0 if self.reach_out else sp["tent_gather"]) - self.gather) * (1.0 - math.exp(-dt / 4.0))
        # arms and tentacles: chains that follow the crown.  Each trails at its own distance from the axis
        # (close in while the animal glides, opening when it slows) and curls slowly along its length
        A, root = self._anchors()
        P = self.chains.P
        fx, fy, fz = env.flow(P[..., 0], P[..., 1], P[..., 2]) if env is not None else (0.0, 0.0, 0.0)
        a0, a1, a2 = float(M[0, 1]), float(M[1, 1]), float(M[2, 1])
        r0, r1, r2 = P[..., 0] - self.x, P[..., 1] - self.y, P[..., 2]
        dd = -(r0 * a0 + r1 * a1 + r2 * a2)
        l0, l1, l2 = r0 + dd * a0, r1 + dd * a1, r2 + dd * a2
        rad = np.sqrt(l0 * l0 + l1 * l1 + l2 * l2) + 1e-6
        tube = self.tube * (0.1 + 0.3 * self.open) * R
        q = -0.5 * np.clip(1.0 - tube / rad, -1.0, 1.0)
        ph = self.curl_k * self.node - self.curl_w * t + self.curl_p
        cu = self.curl_a * self.zoom * np.sin(ph)
        cv = self.curl_a * self.zoom * np.cos(0.71 * ph + self.curl_q)
        e0, e2 = M[:, 0], M[:, 2]
        flow = np.empty_like(P)
        flow[..., 0] = fx + l0 * q + cu * e0[0] + cv * e2[0]
        flow[..., 1] = fy + l1 * q + cu * e0[1] + cv * e2[1]
        flow[..., 2] = fz + l2 * q + cu * e0[2] + cv * e2[2]
        ext = np.ones((self.nA + 2, 1))
        ext[self.nA:] = self.gather
        self.chains.seg = self.seg0 * (self.zoom * ext)
        self.chains.step(A, flow, dt, root=root, stiff=self.stiff)

    def _puff(self, env):
        """The jet: a few faint motes leave the funnel and drift off behind."""
        n = int(self.sp["glints"] * min(1.0, self.R / (0.12 * self.H)) * (0.3 + 0.7 * self.effort))
        if n <= 0 or env is None or self.depth < 0.55:
            return
        rng, M, R = self.rng, self.M, self.R
        p = M[:2] @ self.f_tip * self.zoom
        sp_ = rng.uniform(0.25, 0.7, n) * R
        ang = rng.normal(0, 0.35, (2, n))
        vx = -M[0, 1] * sp_ + ang[0] * 0.2 * R + self.vx
        vy = -M[1, 1] * sp_ + ang[1] * 0.2 * R + self.vy
        rgb = self.lut[:, (int(0.1 * 256) + rng.integers(0, 30, n)) & 255].T * 0.3 * (0.5 + 0.5 * self.depth)
        env.shed(self.x + p[0] + 0 * sp_, self.y + p[1] + 0 * sp_, vx, vy, rgb, rng.uniform(2.5, 5.0, n))

    def meet(self, other, gap):
        """Another squid is passing close: answer with a flare (not again for minutes: a display that comes every
        half minute would make the whole tank pulse)."""
        if isinstance(other, Squid) and gap < 1.1 and self.flare_rest <= 0.0 and not self.leaving:
            self.flare_rest = float(self.rng.uniform(180, 360))
            self.flare_t = self.t + (0.0 if other.flare_rest <= 0.0 else float(self.rng.uniform(0.5, 1.1)))

    def flash(self):
        """Debug hook: flare now."""
        self.flare_t, self.flare_rest = self.t, 30.0

    def leave(self):
        """Glide straight on, tip first, and out through whichever edge is ahead."""
        self.leaving = True
        far = 4.0 * (self.W + self.H)
        ax, ay = math.sin(self.tilt), -math.cos(self.tilt)
        self.target = (self.x + ax * far, self.y + ay * far)

    def settle(self, env, steps=30):
        """Let the arms take their set before the animal is first seen."""
        x, y, ph, tm = self.x, self.y, self.phase, (self.dwell, self.retarget)
        tilt, spin, beats = self.tilt, self.spin, self.beats
        for _ in range(steps):
            self.update(0.1, self.t, env)
            self.x, self.y, self.tilt = x, y, tilt
        self.phase, self.vx, self.vy, self.spin, self.beats = ph, 0.0, 0.0, spin, beats
        self.dwell, self.retarget = tm

    # ------------------------------------------------------------------ light
    def _wave(self, lam):
        """Brightness of the photophores at wave coordinate lam (0 mantle tip .. 0.5 collar .. 1 arm tips):
        a slow breathing, the travelling front of the last two squeezes, and the flare."""
        T = self.period * 1.2
        g = 0.75 + 0.25 * np.sin(0.5 * self.t - 3.0 * lam)
        for t0 in self.beats:
            d = (self.t - t0) / T - 0.08 - lam
            g = g + 1.5 * np.exp(-(d / 0.085) ** 2) + 0.4 * np.exp(-np.maximum(d, 0.0) / 0.3) * (d > 0)
        return g * (1.0 + 1.1 * self.flare)

    def draw(self, img, glow, t):
        env, sp, M, z = self.env, self.sp, self.M, self.zoom
        lut = self.lut if env is None else env.fog(self.lut, self.depth, axis=0)
        ink = env is not None and env.ink is not None
        x0, y0, z2 = self.x, self.y, z * z
        hs = self.hue * 256.0
        fl = self.flare
        cl = Cloud()
        # ---- mantle and head: shell, pigment spots, belly lights
        c, s = self.pc, self.ps
        rr, yy = self.mr[self.pri], self.my[self.pri]
        ex, ey = M[0, 0] * c + M[0, 2] * s, M[1, 0] * c + M[1, 2] * s
        X = rr * ex + (M[0, 1] * yy + x0)
        Y = rr * ey + (M[1, 1] * yy + y0)
        nz = self.pnr * (M[2, 0] * c + M[2, 2] * s) + self.pny * M[2, 1]
        front = nz > 0
        n0, n1 = self.n_shell, self.n_pig
        b = np.empty(len(c), F)
        b[:n0] = self.pb[:n0] * (z2 * (1.0 + 0.3 * fl)) * (np.abs(nz[:n0]) + 0.08) ** 0.3 \
            * np.where(front[:n0], F(1.0), F(sp["back"]))
        b[n0:n1] = self.pb[n0:n1] * (0.5 + 0.5 * np.sin(self.c_w * t + self.c_ph)) * z \
            * np.where(front[n0:n1], F(1.0), F(0.3))
        # the belly lights match the light from above: brighter inside a shaft (counter-illumination)
        sky = 0.55 + (1.4 * float(env.light(x0, y0)) if env is not None else 0.0)
        tw = 0.8 + 0.2 * np.sin(1.1 * t + self.p_tw)
        b[n1:] = self.pb[n1:] * (self._wave(self.p_lam) * tw * (sky * z)) * np.where(front[n1:], F(1.0), F(0.45))
        idx = (self.ph + F(hs)).astype(np.intp)
        idx[n1:] += int(-34.0 * min(1.0, fl))                      # a flare runs toward white-blue
        lit = b
        if ink and (sp["ascii_glass"] != 1.0 or sp["ascii_spots"] != 1.0):
            lit = b.copy()
            lit[:n0] *= F(sp["ascii_glass"])
            lit[n0:n1] *= F(sp["ascii_spots"])
        cl.add(X, Y, lut[:, idx & 255] * lit, np.where(front, FRONT, BACK))
        if ink:
            e = np.flatnonzero(np.abs(nz[:n0]) < 0.3)              # the outline runs across the projected normal
            nx = self.pnr[e] * ex[e] + self.pny[e] * M[0, 1]
            ny = self.pnr[e] * ey[e] + self.pny[e] * M[1, 1]
            env.stroke(X[e], Y[e], -ny, nx, b[e] * 1.6)
            e = self.rim_i                                         # the collar runs around the axis
            env.stroke(X[e], Y[e], M[0, 2] * c[e] - M[0, 0] * s[e], M[1, 2] * c[e] - M[1, 0] * s[e], b[e])
            e = np.arange(n1, len(c))[b[n1:] > 0.5 * sp["photo"] * z]
            env.bead(X[e], Y[e], b[e])
        # ---- organs: the gland, the funnel
        if sp["gland"]:
            gy = self.g_y * z
            cl.add(M[0, 1] * gy + x0, M[1, 1] * gy + y0,
                   lut[:, [int(0.9 * 256 + hs) & 255]] * (self.g_b * z).astype(F), CORE)
        fp = (M[:2] @ self.f_loc) * z
        cl.add(fp[0] + x0, fp[1] + y0, lut[:, [int(0.05 * 256 + hs) & 255]] * (self.f_b * z2).astype(F),
               FRONT if M[2, 2] < 0 else BACK)
        # ---- fins: a wave runs along each from the tip toward the head; they furl a little in the jet
        wv = np.sin(self.fph - (TAU * 0.55) * t)
        P = self.fC + self.fV * ((0.2 + 0.2 * self.open + 0.25 * abs(self.turn) / 0.2) * wv)
        fx, fy = (M[0] @ P) * z + x0, (M[1] @ P) * z + y0
        cl.add(fx, fy, lut[:, [int(self.fhue + hs) & 255]] * (self.fw * (z2 * (1.0 + 0.5 * fl))), CORE)
        if ink:
            e = self.f_edge
            ex_, ey_ = fx[e], fy[e]
            k = len(ex_) // 2                                      # two fins: the margin of each is a line
            for sl in (slice(0, k), slice(k, None)):
                env.stroke(ex_[sl], ey_[sl], np.gradient(ex_[sl]), np.gradient(ey_[sl]), self.fw[e][sl] * z2 * 2.0)
        # ---- arms: tapering tubes with a row of small lights; the ventral pair carries three big ones
        nA = self.nA
        C = self.chains.curve(self.Ba, slice(0, nA))
        d = np.gradient(C[..., :2], axis=1)
        ln = np.maximum(np.hypot(d[..., 0], d[..., 1]), 1e-6)
        ab = self.ab * (z * (1.0 + 0.6 * fl))
        ai = int(0.08 * 256 + hs) & 255
        if self.tubes:
            ox, oy = -d[..., 1] / ln * (self.aw * z), d[..., 0] / ln * (self.aw * z)
            cl.add(np.concatenate([C[..., 0] - ox, C[..., 0] + ox, C[..., 0]]),
                   np.concatenate([C[..., 1] - oy, C[..., 1] + oy, C[..., 1]]),
                   lut[:, [ai]] * np.concatenate([ab, ab, 0.5 * ab]).ravel().astype(F), CORE)
        else:
            cl.add(C[..., 0], C[..., 1], lut[:, [ai]] * (2.5 * ab).ravel().astype(F), CORE)
        ak = self.ak
        pb = sp["arm_photo"] * min(1.0, 0.3 + self.Lm / 60.0) * z * self._wave(self.lam_a[ak])[None, :] \
            * (0.75 + 0.25 * np.sin(0.9 * t + self.a_tw))
        cl.add(C[:, ak, 0], C[:, ak, 1], lut[:, [int(sp["hue_photo"] * 256 + hs - 30 * min(1.0, fl)) & 255]]
               * pb.ravel().astype(F), CORE)
        if ink:
            env.stroke(C[..., 0], C[..., 1], d[..., 0], d[..., 1], 3.0 * ab)
        if sp["tip_photo"]:
            tp = C[self.vent][:, self.tips]
            tb = sp["tip_photo"] * min(1.0, 0.25 + self.Lm / 50.0) * z \
                * (0.55 + 0.25 * self._wave(np.array([1.0, 0.97, 0.94])))[None, :] * np.array([1.0, 0.8, 0.65])
            tb = np.broadcast_to(tb, tp.shape[:2])
            cl.add(tp[..., 0], tp[..., 1], np.array([[0.25], [0.6], [1.0]], F) * tb.ravel().astype(F)
                   * (0.3 + 0.7 * self.depth), CORE)
            if ink:
                env.bead(tp[..., 0], tp[..., 1], tb)
        # ---- tentacles: two long threads with a club at the end
        T = self.chains.curve(self.Bt, slice(nA, None))
        tb = self.tb * (z * (0.7 + 0.3 * self._wave(0.6 + 0.4 * self.tu))[None, :])
        px, py = (T[..., 0], T[..., 1]) if env is None else env.crisp(T[..., 0], T[..., 1])
        cl.add(px, py, lut[:, [int(0.12 * 256 + hs) & 255]] * tb.ravel().astype(F), BACK)
        if ink:
            dt_ = np.gradient(T[..., :2], axis=1)
            env.stroke(px, py, dt_[..., 0], dt_[..., 1], tb, fine=True)
        eyes = self._eyes(cl, lut) if env is not None else ()
        cl.flush(img, glow, env, veil=sp["veil"], bloom=0.3 + 0.6 * SOFT * (1.0 - self.depth) + 0.5 * fl, lit=0.4)
        if fl > 0.02 and env is not None:                          # the flare lights the water around it
            env.halo(img, x0, y0, 1.1 * self.R, np.array([0.035, 0.11, 0.28], F) * (fl * (0.3 + 0.7 * self.depth)))
        # ---- the eyes themselves: solid dark discs, the one thing on a squid that light does not pass through
        re = self.eye_r * z
        lights = Cloud()
        for cx, cy, vis in eyes:
            k = int(re + 1.5)
            px0, py0 = int(round(cx)) - k, int(round(cy)) - k
            gx = np.arange(px0, px0 + 2 * k + 1, dtype=F) - F(cx)
            gy = np.arange(py0, py0 + 2 * k + 1, dtype=F) - F(cy)
            alpha = np.clip(re + 0.5 - np.hypot(gy[:, None], gx[None, :]), 0.0, 1.0) * (0.94 * vis)
            sheen = np.clip(-(gx[None, :] + gy[:, None]) / (re + 1.0) - 0.25, 0.0, 1.0) ** 2
            env.paint(img, px0, py0, self.eye_dark + self.eye_sheen * sheen[..., None], alpha)
            if sp["eye_photo"] and re > 1.6:                       # a row of photophores along its lower edge
                a = self.eye_down + np.linspace(-1.0, 1.0, sp["eye_photo"]) * 0.95
                pb = 0.38 * vis * z * self._wave(np.full(sp["eye_photo"], 0.54)) * min(1.0, re / 3.0)
                qx, qy = cx + 0.72 * re * np.cos(a), cy + 0.72 * re * np.sin(a)
                lights.add(qx, qy, lut[:, [int(sp["hue_photo"] * 256) & 255]] * pb.astype(F), FRONT)
                if ink:
                    env.bead(qx, qy, pb * 1.5)
            elif ink:
                env.bead(np.array([cx]), np.array([cy]), np.array([0.5 * vis]))
        lights.flush(img, glow, env, veil=(0.0, 0.0, 0.0), bloom=0.5)

    def _eyes(self, cl, lut):
        """Where the eyes are on screen and how much of each is seen (the one on the far side is hidden by
        the head): [(x, y, visibility)].  Their bright rims go into the cloud `cl`."""
        env, M, z = self.env, self.M, self.zoom
        re = self.eye_r * z
        if re < 0.75:
            return ()
        ex, ey, _ = self.eye_loc * z
        down = -np.array([M[0, 2], M[1, 2]])                       # the belly side, on screen
        self.eye_down = math.atan2(down[1], down[0]) if float(np.hypot(*down)) > 0.2 else math.pi / 2
        self.eye_dark = env.fog(np.array([0.0, 0.012, 0.03], F), self.depth)
        self.eye_sheen = env.fog(np.array([0.06, 0.13, 0.2], F), self.depth)
        out = []
        for side in (1.0, -1.0):
            vis = float(smooth(-0.6, 0.2, side * M[2, 0]))
            if vis < 0.03:
                continue
            cx = self.x + M[0, 0] * side * ex + M[0, 1] * ey
            cy = self.y + M[1, 0] * side * ex + M[1, 1] * ey
            ring = self.eye_ring * (re + 0.9)
            cl.add(cx + ring[0], cy + ring[1], lut[:, [int(0.02 * 256) & 255]]
                   * np.full(ring.shape[1], 0.09 * min(1.0, re / 2.0) * vis * z * (TAU * re / ring.shape[1]), F), FRONT)
            out.append((cx, cy, vis))
        return out


# =============================================================================================
class SquidShoal(Creature):
    """The far background of the squid's own water: n tiny squid simulated and drawn as one batch of
    arrays.  Each is a small torpedo with fins, a streaming crown and two blue lights on its arm tips;
    they jet in loose formation, and now and then a wave of brightening sweeps through the shoal."""

    role = "far"

    def __init__(self, rng, W, H, look, kind="squidshoal", R=4.0, depth=0.3, role="far", n=16, lut="firefly", **_):
        self.rng, self.W, self.H, self.kind, self.role = rng, W, H, kind, role
        self.depth, self.n = float(depth), int(n)
        self.lut = LUTS[lut]
        self.z = np.sort(rng.uniform(0.1, 0.42, n))                       # far to near
        self.len = 2.6 * R * (0.3 + 0.7 * ((self.z - 0.1) / 0.32) ** 1.3)  # mantle length in pixels
        self.x, self.y = np.zeros(n), np.zeros(n)
        for i in range(n):                                               # spread out: the best of a few tries
            self.y[i] = rng.uniform(0, H)
            self.x[i] = self._place(i, self.y[i], i)
        self.way = float(rng.choice((-1.0, 1.0))) * (math.pi / 2) + float(rng.uniform(-0.25, 0.25))
        self._veer = Drift(period=float(rng.uniform(35, 60)), seed=int(rng.integers(1 << 30)))
        self.off, self.wob, self.wph = rng.uniform(-0.3, 0.3, n), rng.uniform(0.05, 0.12, n), rng.uniform(0, TAU, n)
        self.phase, self.period = rng.uniform(0, 1, n), rng.uniform(2.8, 4.4, n)
        self.v = 0.2 * self.len
        self.tw = rng.uniform(0, TAU, n)
        self.show_t, self.show_at, self.show_dir = float(rng.uniform(15, 40)), -99.0, 0.0
        # the template, in mantle lengths: u along the heading (the tip leads), v across it
        k = int(np.clip(round(float(self.len.max()) / 1.1), 4, 12))
        um = np.linspace(0.5, -0.5, k)
        wm = 0.15 * profile(BASE["mantle"], np.linspace(0.0, 1.0, k))
        ua = -0.62 - 0.42 * np.linspace(0.15, 1.0, 3)
        self.t_u = np.concatenate([um, um, [0.36, 0.36, 0.2, 0.2], [-0.56], ua, ua, ua, ua[-1:], ua[-1:],
                                   [0.2, -0.05, -0.3]])
        out = 0.5 * (ua + 0.62)                                          # (the crown opens outward)
        self.t_v = np.concatenate([wm, -wm, [0.3, -0.3, 0.2, -0.2], [0.0], 0.0 * ua, out, -out, -out[-1:], out[-1:],
                                   [0.0, 0.0, 0.0]])
        part = np.concatenate([np.zeros(2 * k), np.full(4, 1), [2], np.full(9, 3), [4, 4], np.full(3, 5)]).astype(int)
        self.part = part
        self.t_w = np.array([0.32 / k, 0.09, 0.3, 0.07, 0.75, 0.22])[part]     # light of each point
        self.t_h = (np.array([0.04, 0.12, 0.02, 0.1, 0.3, 0.3])[part] * 256).astype(np.intp)
        self.swell = np.isin(part, (0,))                                 # points that breathe with the jet
        self.crown = part == 3
        self.tip = np.flatnonzero(part == 4)
        self.cost = n * len(part)
        self.done, self.leaving, self.env, self.t = False, False, None, 0.0
        self.target = (W / 2, H / 2)
        self.update(0.0, 0.0, None)

    def extent(self):
        return 0.0, 0.0, 0.0

    def _place(self, i, y, n=None):
        """An x for member i at height y with room around it (cf. abyss_drifters.Smack)."""
        n = self.n if n is None else n
        xs = self.rng.uniform(0, self.W, 6)
        if n < 1:
            return float(xs[0])
        d = np.hypot(xs[:, None] - self.x[None, :n], y - self.y[None, :n])
        if i < n:
            d[:, i] = np.inf
        return float(xs[int(np.argmax(d.min(axis=1)))])

    def update(self, dt, t, env):
        self.env, self.t = env, t
        W, H, ln = self.W, self.H, self.len
        ph = self.phase = (self.phase + dt / self.period) % 1.0
        jet = (ph >= JET[0]) & (ph < JET[1])
        v = (ph - JET[0]) / (JET[1] - JET[0])
        self.fill = np.where(ph < JET[0], -np.cos(np.pi * ph / JET[0]), np.where(jet, np.cos(np.pi * v), -1.0))
        # (they cruise at about a third of a mantle length a second: far away, so slower on screen than the big ones)
        self.v += (np.where(jet, np.sin(np.pi * v) ** 2, 0.0) * 3.5 * ln / self.period - 0.6 * self.v + 0.08 * ln) * dt
        self.th = self.way + 0.4 * self._veer.step(dt) + self.off + 0.2 * np.sin(self.wob * t + self.wph)
        cur = env.drift if env is not None else 0.0
        self.x += (self.v * np.sin(self.th) + cur * (0.3 + self.z)) * dt
        self.y -= self.v * np.cos(self.th) * dt
        m = 2.4 * ln                                                     # wrap only when fully out of view
        out = (self.x < -m) | (self.x > W + m) | (self.y < -m) | (self.y > H + m)
        for i in np.flatnonzero(out):                                    # (a rare event, one member at a time)
            if self.rng.random() < 0.75:                                 # come back in on the side they left from
                self.x[i] = -m[i] if math.sin(self.way) > 0 else W + m[i]
                self.y[i] = self.rng.uniform(0.05, 0.95) * H
            else:
                self.y[i] = H + m[i] if math.cos(self.way) > 0 else -m[i]
                self.x[i] = self._place(i, self.y[i])
        # the light show: every so often a front of brightening crosses the frame
        self.show_t -= dt
        if self.show_t <= 0.0:
            self.show_t = float(self.rng.uniform(25, 60))
            self.show_at, self.show_dir = t, float(self.rng.uniform(0, TAU))

    def flash(self):
        """Debug hook: start the light show now."""
        self.show_t = 0.0

    def draw(self, img, glow, t):
        env = self.env
        ln = self.len[:, None]
        hx, hy = np.sin(self.th)[:, None], -np.cos(self.th)[:, None]
        open_ = np.clip(1.0 - self.v / (0.5 * self.len), 0.0, 1.0)[:, None]
        u = self.t_u[None, :]
        v = self.t_v[None, :] * np.where(self.swell, 1.0 + 0.2 * self.fill[:, None], 1.0) \
            * np.where(self.crown, 0.35 + 0.65 * open_, 1.0)
        X = self.x[:, None] + ln * (u * hx - v * hy)
        Y = self.y[:, None] + ln * (u * hy + v * hx)
        zn = ((self.z - 0.1) / 0.32)[:, None]
        # the front of the light show: a soft band that takes some ten seconds to cross
        d = (self.x * math.cos(self.show_dir) + self.y * math.sin(self.show_dir)) / (self.W + self.H) + 0.6 \
            - (t - self.show_at) * 0.12
        show = np.exp(-(d / 0.14) ** 2)[:, None]
        lit = (0.3 + 0.7 * zn) * np.minimum(ln, 6.0) * 0.5
        glow_ = (0.7 + 0.3 * np.sin(1.3 * t + self.tw)[:, None]) * (1.0 + 2.5 * show)
        w = self.t_w[None, :] * lit * np.where(np.isin(self.part, (4, 5)), glow_, 1.0)
        lut = self.lut if env is None else env.fog(self.lut, 0.45, axis=0)
        idx = np.broadcast_to(self.t_h[None, :], X.shape)
        cl = Cloud()
        cl.add(X, Y, lut[:, idx.ravel()] * w.ravel().astype(F), 0)
        if env is not None and env.ink is not None:
            body = self.part == 0
            env.stroke(X[:, body], Y[:, body], hx + 0 * X[:, body], hy + 0 * X[:, body], w[:, body] * 3.0)
            env.bead(X[:, self.tip], Y[:, self.tip], w[:, self.tip] * 1.2)
        cl.flush(img, glow, env, veil=(0.0,), bloom=0.5, lit=0.5)


# kind -> class, for the scene's CREATURES table
KINDS = dict({k: Squid for k in SPECIES}, squidshoal=SquidShoal)
