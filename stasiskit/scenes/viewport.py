# SPDX-License-Identifier: AGPL-3.0-or-later
"""FORWARD VIEWPORT - the view out the front of the ship.

3D starfield streaming toward the viewer over a slowly drifting painted
nebula, framed by a dim cockpit console (stasis vitals, course, ETA).

Most of the time it is just stars.  Every minute or three the ship drifts
past something: a banded giant with rings and moons, a cratered moon, an
ocean world under cloud, an ice or desert or lava world, a tumbling asteroid
or a field of them, a comet, a dim star.  Each encounter (viewport_enc.py) is
a slow true-perspective flyby - a point of light that resolves into a disc,
grows, slides off to one side and slips past the window edge - lit from one
side by its sun, so most bodies show as crescents and halves, and their dark
sides blot out the stars behind.

The stars and the nebula are character cells; the bodies are shaded pixels
(viewport_bodies.py, two per cell) composited into the cells: as half blocks
in "blocks" mode, as stippled luminance glyphs over the body's own colour in
"ascii" - where light that covers nothing (a glow, a tail) stays smooth cell
colour like the nebula, and only its bright heart earns glyphs.
Far stars are hidden behind a body, the nearest streaking ones pass in front,
and the cockpit - whose console logs the contact - stays on top of it all.

Debug hooks: spawn(kind) forces an encounter now (KINDS lists the catalogue),
seek(p) moves it along its pass (0 first speck .. 1 leaving the window),
spawn_sky(kind) puts a far galaxy or planetary nebula in the window, and
spawn_blur() starts warp dream's streaked blur.
"""

import math
from collections import deque

import numpy as np

from .base import Scene
from . import viewport_enc as enc_mod
from . import viewport_sky as sky_mod
from .viewport_bodies import Layer, draw_streak
from .viewport_enc import Cam
from ..util import Drift, hexrgb, periodic_noise, smoothstep

STAR_COLORS = np.array([hexrgb(c) for c in (
    "#9bb0ff", "#aabfff", "#cad7ff", "#f8f7ff", "#fff4ea", "#ffe2b8", "#ffcc6f", "#ff9a6a",
)], np.float32)
STAR_WEIGHTS = np.array([0.07, 0.12, 0.18, 0.24, 0.18, 0.11, 0.07, 0.03])
STAR_WEIGHTS /= STAR_WEIGHTS.sum()

HEAD_GLYPHS = np.array(list(" .·:+*✦"), dtype="<U1")
HEAD_LEVELS = np.array([0.0, 0.07, 0.17, 0.3, 0.45, 0.62, 0.86])
TRAIL_GLYPHS = np.array(list("-\\|/"), dtype="<U1")

DESTINATIONS = ("TRAPPIST-1e", "KEPLER-442b", "TAU CETI f", "ROSS 128b", "LHS 1140b", "GLIESE 667Cc")

NEBULA_PALETTES = {
    "cockpit": ["#160a33", "#5a1450", "#0b4a5c", "#1a2a6e", "#6e3a18"],
    "open space": ["#0a1838", "#2b1a5e", "#0e5560", "#3d1240", "#14304a"],
    "warp dream": ["#2a0a44", "#7a1a6a", "#0a5a7a", "#3a1a8a", "#8a4a1a"],
}

V_CRUISE = 0.055            # star-stream speed the encounters are timed for
NEAR_Z = 0.13               # moving stars nearer than this pass in front of a body
BLUR_SECS = 11.0            # how long warp dream's streaked blur lasts
FIRST_GAP = (26.0, 46.0)    # seconds from entering the view to the first speck (a disc some 20 s later)
BLUR_TINTS = ((0.55, 0.75, 1.0), (1.0, 0.72, 0.45), (0.5, 0.95, 0.85), (0.95, 0.9, 0.75), (0.8, 0.6, 1.0))
# ascii glyphs for body light: stipple, not strokes - runs of '-' and '=' (the house ramp's mid-tones)
# join into lines, and every rock and world came out striped like ruled paper
BODY_RAMP = np.array(list(" .,:;+*#%@"), dtype="<U1")
# ascii look of a body: most of its colour stays in the cell, so a disc is solid and its limb clean;
# the glyphs on top shade it, and the densest two are kept for what really glares (a coma, a star)
BODY_FLOOR, BODY_GAMMA, BODY_BGFILL, BODY_GAIN, BODY_INK = 0.07, 0.85, 0.68, 1.2, 1.35
# light that covers nothing (a star's glow, a comet's tails, an air halo) earns glyphs only this much
# brighter than a solid body would; below that it stays smooth cell colour like the nebula, and the
# glyphs fade in over GLOW_FADE (a field of dots spread over the whole glow read as a box of text)
GLOW_CUT, GLOW_FADE = 0.3, 0.15
_LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
KINDS = enc_mod.KINDS
DECK = ("gas", "gas", "ringed", "ringed", "rocky", "ice", "desert", "ocean", "ocean", "lava", "asteroid", "asteroid",
        "field", "comet", "comet", "star", "binary")


def _blur5(v):
    """Weights 1 2 3 2 1 along each row (not normalised; nothing beyond the ends)."""
    out = v * 3.0
    out[:, 1:] += v[:, :-1] * 2.0
    out[:, :-1] += v[:, 1:] * 2.0
    out[:, 2:] += v[:, :-2]
    out[:, :-2] += v[:, 2:]
    return out


class Viewport(Scene):
    key = "viewport"
    title = "FORWARD VIEWPORT"
    subtitle = "cruising the long dark between stars"
    kind = "chars"
    variants = ("cockpit", "open space", "warp dream")
    ambience = "shiphum"

    def __init__(self, app=None, seed=None):
        super().__init__(app, seed)
        self.dx = Drift(26.0, self.rng.integers(1 << 30))
        self.dy = Drift(34.0, self.rng.integers(1 << 30))
        self.sd = Drift(45.0, self.rng.integers(1 << 30))
        self.surge = 0.0
        self.surge_t = None
        self.next_surge = self.rng.uniform(70, 140)
        self.v = 0.06
        self.c_frac = 0.21 + self.v * 0.55     # telemetry; render may run before update()
        self.dist_ly = 4.2207 + self.rng.uniform(0, 3)
        self.dest = DESTINATIONS[self.rng.integers(len(DESTINATIONS))]
        self.eta_s = self.rng.uniform(30, 60) * 365.25 * 86400
        self.heart = 0.0
        self.ecg = deque([0.0] * 64, maxlen=64)
        self.ecg_acc = 0.0
        self._neb_variant = None
        # encounters draw from their own stream, so the schedule depends on the seed alone
        self.erng = np.random.default_rng(int(self.rng.integers(1 << 62)))
        self.enc = None              # the body in view (or still on the console after it left)
        self.pending = None          # the next one ...
        self._build = None           # ... and its maps being baked, a stage a frame
        self.gap = float(self.erng.uniform(*FIRST_GAP))
        self.deck = []
        self.last_kind = None
        self.layer = None
        self.contact = None          # what the console last read off the encounter, for its fade-out
        self.contact_a = 0.0
        self.blur = None             # warp dream: (age, angle, colour) of a far body smeared past
        self.blur_gap = float(self.erng.uniform(30, 90))
        # deep sky: now and then a far galaxy or planetary nebula rides the nebula's drift
        self.sky = None
        self.sky_gap = float(self.erng.uniform(6, 30)) * 60.0
        if self.erng.random() < 0.3:
            self.sky = sky_mod.DeepSky(self.erng)
            self.sky.u = float(self.erng.uniform(0.12, 0.42))

    # ------------------------------------------------------------------
    def resize(self, w, h):
        rng = self.rng
        n = int(w * h / 6.5)
        self.n = n
        self.aspect = (2.0 * h) / w
        self.X = rng.uniform(-1.5, 1.5, n)
        self.Y = rng.uniform(-1.5, 1.5, n) * self.aspect
        self.Z = rng.uniform(0.03, 1.0, n)
        self.col = STAR_COLORS[rng.choice(len(STAR_COLORS), n, p=STAR_WEIGHTS)]
        self.mag = rng.uniform(0.25, 1.0, n) ** 1.6
        self.tw_ph = rng.uniform(0, 2 * math.pi, n)
        self.tw_f = rng.uniform(0.6, 3.2, n)
        self.layer = Layer(w, 2 * h)
        self._build_nebula()

    def on_variant(self):
        if self.w:
            self._build_nebula()

    def on_enter(self):
        # coming (back) to the window: something should drift by within the first minute or so
        if self.enc is None:
            self.gap = min(self.gap, float(self.erng.uniform(*FIRST_GAP)))

    def _build_nebula(self):
        w, h = self.w, self.h
        H2, W2 = h * 2, w * 2
        seed = int(self.rng.integers(1 << 30))
        n1 = periodic_noise(H2, W2, beta=3.2, seed=seed)
        n2 = periodic_noise(H2, W2, beta=2.1, seed=seed + 1)
        n3 = periodic_noise(H2, W2, beta=3.6, seed=seed + 2)
        n4 = periodic_noise(H2, W2, beta=2.6, seed=seed + 3)
        dens = smoothstep(0.30, 0.95, n1) ** 1.35 * (0.35 + 0.65 * n2 ** 1.3)
        dens *= 1.0 - 0.65 * smoothstep(0.62, 0.88, n4)
        pal = np.array([hexrgb(c) for c in NEBULA_PALETTES[self.variant_name]], np.float32)
        hpos = np.clip(n3 * (len(pal) - 1.001), 0, len(pal) - 1.001)
        i0 = hpos.astype(np.int32)
        fr = (hpos - i0)[..., None]
        col = pal[i0] * (1 - fr) + pal[i0 + 1] * fr
        strength = 1.55 if self.variant_name != "warp dream" else 1.8
        tex = col * dens[..., None] * strength + np.array([0.004, 0.006, 0.016], np.float32)
        self.nebula = (tex[0::2] + tex[1::2]) * 0.5     # (h, 2w, 3)
        # glass glare: a faint diagonal sheen (screen space, not scrolled)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        band = (xx / w - yy / h * 0.55 - 0.18)
        glare = (np.exp(-(band / 0.05) ** 2) * 0.018 + np.exp(-((band - 0.11) / 0.02) ** 2) * 0.01)
        self.glare = glare[..., None] * np.array([0.7, 0.85, 1.0], np.float32)
        # static far stars embedded in the nebula
        k = int(w * h / 14)
        self.fx = self.rng.uniform(0, W2 / 2 * 2, k) % (2 * w)
        self.fy = self.rng.integers(0, h, k)
        self.fb = self.rng.uniform(0.15, 0.55, k) ** 1.4
        self.fc = STAR_COLORS[self.rng.choice(len(STAR_COLORS), k, p=STAR_WEIGHTS)]
        self._neb_variant = self.variant_name

    # ------------------------------------------------------------------
    def _target_speed(self):
        if self.variant_name == "warp dream":
            return 0.34 + 0.12 * self.sd.value() + 0.35 * self.surge
        return 0.055 + 0.018 * self.sd.value() + 0.24 * self.surge

    def update(self, dt):
        super().update(dt)
        self.dx.step(dt)
        self.dy.step(dt)
        self.sd.step(dt)
        # occasional gentle surge (a slow thrust burn) - never with a body in the window, and
        # never so late in a gap that the next encounter would begin under thrust
        self.next_surge -= dt
        if self.next_surge <= 0:
            if (self.enc is None or self.enc.gone) and (self.gap > 24.0 or self.variant_name == "warp dream"):
                self.next_surge = self.rng.uniform(80, 160)
                self.surge_t = 0.0
            else:
                # held back: try again a while later (retrying every few seconds fired every held
                # surge the moment a body left the window - the same beat after every encounter)
                self.next_surge = self.rng.uniform(20, 70)
        if self.surge_t is not None:
            self.surge_t += dt
            st = self.surge_t
            dur = 16.0
            self.surge = math.sin(math.pi * min(1.0, st / dur)) ** 2 if st < dur else 0.0
            if st >= dur:
                self.surge_t = None
        self.v += (self._target_speed() - self.v) * min(1.0, dt * 0.6)
        if not self.w:
            return
        self.Z -= self.v * dt
        f = self.w * 0.5
        px = self.X / self.Z * f
        py = self.Y / self.Z * f * 0.5
        dead = (self.Z < 0.018) | (np.abs(px) > self.w * 0.62 + 2) | (np.abs(py) > self.h * 0.62 + 2)
        k = int(dead.sum())
        if k:
            rng = self.rng
            self.X[dead] = rng.uniform(-1.5, 1.5, k)
            self.Y[dead] = rng.uniform(-1.5, 1.5, k) * self.aspect
            self.Z[dead] = rng.uniform(0.82, 1.0, k)
            self.col[dead] = STAR_COLORS[rng.choice(len(STAR_COLORS), k, p=STAR_WEIGHTS)]
            self.mag[dead] = rng.uniform(0.25, 1.0, k) ** 1.6
        # ship telemetry
        c_frac = 0.21 + self.v * 0.55
        self.c_frac = c_frac
        self.dist_ly += c_frac * dt / (365.25 * 86400) * 3.0e4  # time-compressed for show
        self.eta_s = max(0.0, self.eta_s - dt * 3.0e4)
        # slow sleeping heartbeat ~48 bpm
        self.heart += dt * 48 / 60.0
        self.ecg_acc += dt
        while self.ecg_acc > 0.08:
            self.ecg_acc -= 0.08
            ph = self.heart % 1.0
            v = 0.12
            v += 0.9 * math.exp(-((ph - 0.20) / 0.018) ** 2)
            v -= 0.25 * math.exp(-((ph - 0.24) / 0.02) ** 2)
            v += 0.22 * math.exp(-((ph - 0.48) / 0.06) ** 2)
            v += 0.06 * math.exp(-((ph - 0.08) / 0.03) ** 2)
            self.ecg.append(v)
        self._encounters(dt)

    # ------------------------------------------------------------------ encounters
    def _neb_off(self):
        """How far the painted nebula has scrolled, in cells (it wraps every 2w)."""
        return (self.t * 0.22 + self.dx.value() * self.w * 0.03) % (2 * self.w)

    def _cam(self):
        w, h = self.w, self.h
        bottom = 2 * (h - max(4, min(6, h // 7))) if self.variant_name == "cockpit" else 2 * h
        return Cam(w * 0.5, w * 0.5 + self.dx.value() * w * 0.05 + 0.5,
                   2.0 * (h * 0.5 + self.dy.value() * h * 0.07) + 1.0, w, 2 * h, bottom)

    def _deal(self):
        """The next encounter: dealt from a shuffled deck, so a session sees the catalogue's
        variety before any repeat - and never the same kind twice running, nor two rocks or
        two lights in a row."""
        fam = enc_mod.FAMILY
        last = fam.get(self.last_kind, "planet")
        ok = lambda k: k != self.last_kind and (fam[k] == "planet" or fam[k] != last)
        if not any(ok(k) for k in self.deck):     # nothing left that may follow: shuffle a new deck under it
            self.deck = [str(k) for k in self.erng.permutation(DECK)] + self.deck
        pick = next(i for i in range(len(self.deck) - 1, -1, -1) if ok(self.deck[i]))
        self.last_kind = self.deck.pop(pick)
        return enc_mod.make(self.last_kind, self.erng, self.aspect if self.w else 0.6)

    def _encounters(self, dt):
        """Run the encounter in the window, bake and schedule the next, feed the console."""
        warp = self.variant_name == "warp dream"
        self._deep_sky(dt)
        e = self.enc
        if e is not None:
            if warp and not e.gone:
                e.fading = True                   # the jump to warp leaves it behind
            was_gone = e.gone
            e.step(dt, min(8.0, self.v / V_CRUISE), self._cam())
            if e.gone and not was_gone:           # the quiet stretch starts as the window empties:
                self.gap = 40.0 + 100.0 * float(self.erng.random()) ** 1.3     # long, irregular, mostly short
            if e.cleared:
                self.enc = e = None
        live = e is not None and not e.fading
        if live:                                  # what the console reads off it
            b = e.lead()
            brg = b.bearing()
            self.contact = dict(cls=b.cls, desig=b.desig, range=b.range_km(), x=b.scope_x(),
                                rate=-self.c_frac * math.cos(brg), brg=brg, status=b.status())
        self.contact_a += ((1.0 if live else 0.0) - self.contact_a) * min(1.0, dt * 0.6)
        quiet = e is None or e.gone
        if self._build is not None:
            # bake the next body's maps, one stage a frame - in the quiet between encounters,
            # when the frame has time to spare
            if quiet:
                try:
                    next(self._build)
                except StopIteration:
                    self._build = None
        elif self.pending is None:
            self.pending = self._deal()
            self._build = self.pending.build()
        if warp:
            self.gap = max(self.gap, 25.0)        # dropping out of warp: let the stars settle first
            self._warp_blur(dt)
            return
        self.blur = None
        if quiet and self.pending is not None:
            self.gap -= dt
            if self.gap <= 0 and self._build is None and self.surge_t is None:
                self.enc, self.pending = self.pending, None      # (the console lets go of the last one)

    def _deep_sky(self, dt):
        """Now and then a far galaxy or planetary nebula enters on the right and rides the
        painted nebula's drift across the window."""
        w = self.w
        if self.sky is None:
            self.sky_gap -= dt
            if self.sky_gap <= 0:                 # the next one starts just beyond the right edge
                self.sky = sky_mod.DeepSky(self.erng)
                self.sky.paint(w, 2 * self.h)
                self.sky.u = ((self._neb_off() + w + self.sky.half_width() + 2) / (2 * w)) % 1.0
        elif self.sky.img is not None and self.sky.size == (w, 2 * self.h) \
                and -0.5 * w <= self.sky.screen_x(self._neb_off(), w) < -self.sky.half_width() - 2:
            self.sky = None                       # drifted out on the left
            self.sky_gap = float(self.erng.uniform(12, 40)) * 60.0

    def _warp_blur(self, dt):
        """At warp nothing can be met, only passed: now and then something far off smears by."""
        if self.blur is not None:
            self.blur[0] += dt
            if self.blur[0] > BLUR_SECS:
                self.blur = None
        else:
            self.blur_gap -= dt
            if self.blur_gap <= 0:
                self.blur_gap = float(self.erng.uniform(70, 200))
                self.blur = [0.0, float(self.erng.uniform(0, 2 * math.pi)), float(self.erng.uniform(0.07, 0.2)),
                             BLUR_TINTS[int(self.erng.integers(len(BLUR_TINTS)))]]

    def spawn(self, kind=None, seed=None, close=None, style=None):
        """Debug hook: start an encounter of `kind` (see KINDS; None = next in the deck) now.
        `close` 0..1 picks the pass (0 looming .. 1 distant), `seed` fixes the body."""
        rng = self.erng if seed is None else np.random.default_rng(seed)
        asp = self.aspect if self.w else 0.6
        if kind is None:
            e = self._deal()
        else:
            e = enc_mod.make(kind, rng, asp, close, style)
        self.enc = e.finish()
        self.surge_t, self.surge = None, 0.0
        return e

    def spawn_sky(self, kind=None, at=0.6, seed=None):
        """Debug hook: put a deep-sky object ("galaxy" / "nebula") in the window, `at` 0..1 across."""
        rng = self.erng if seed is None else np.random.default_rng(seed)
        self.sky = sky_mod.DeepSky(rng, kind)
        if self.w:
            self.sky.u = ((self._neb_off() + at * self.w) / (2 * self.w)) % 1.0
        return self.sky

    def spawn_blur(self):
        """Debug hook: start warp dream's streaked blur now (only drawn in that variant)."""
        self.blur_gap = 0.0

    def seek(self, p):
        """Debug hook: move the current encounter along its pass: 0 = first speck .. 1 = the body
        centred on the window edge, its closest full view (a field: 0.3 = entering, 1 = leaving)."""
        if self.enc is not None:
            self.enc.seek(p)

    # ------------------------------------------------------------------
    def draw_chars(self, cv, mode):
        w, h = self.w, self.h
        if self._neb_variant != self.variant_name:
            self._build_nebula()
        t = self.t
        cx = w * 0.5 + self.dx.value() * w * 0.05
        cy = h * 0.5 + self.dy.value() * h * 0.07
        # --- nebula background (slow drift tied to the wandering heading) ---
        off = self._neb_off()
        i0 = int(off)
        fr = off - i0
        cols = (np.arange(w) + i0) % (2 * w)
        cols1 = (cols + 1) % (2 * w)
        neb = self.nebula[:, cols] * (1 - fr) + self.nebula[:, cols1] * fr
        if self.variant_name == "warp dream":
            neb = neb * (0.85 + 0.15 * math.sin(t * 0.4))
        cv.ch[:] = " "
        cv.bg[:] = neb
        cv.fg[:] = 0
        # --- far static stars ---
        fx = ((self.fx - off) % (2 * w)).astype(np.int32)
        vis = fx < w
        if vis.any():
            fxv, fyv = fx[vis], self.fy[vis]
            tw = 0.75 + 0.25 * np.sin(t * 0.7 + fxv * 1.3 + fyv * 2.1)
            b = self.fb[vis] * tw
            cv.ch[fyv, fxv] = np.where(b > 0.42, "·", ".")
            cv.fg[fyv, fxv] = self.fc[vis] * (0.25 + 0.75 * b)[:, None]
        # --- bodies, between the far stars and the nearest streaking ones ---
        lay = self.layer
        lay.clear()
        sky = self.sky.light(off, w, 2 * h) if self.sky is not None else None
        if sky is not None:
            (x0, x1, y0, y1), light = sky
            if mode == "blocks":
                lay.add(lay.window(x0, x1 - 1, y0, y1 - 1), light)
            else:
                # in ascii the far sky is cell colour, like the nebula it belongs to
                r0, r1 = y0 // 2, (y1 + 1) // 2
                pair = np.zeros((2 * (r1 - r0), x1 - x0, 3), np.float32)
                pair[y0 - 2 * r0:y1 - 2 * r0] = light
                cv.bg[r0:r1, x0:x1] += (pair[0::2] + pair[1::2]) * 0.5
        if self.enc is not None and not self.enc.gone:
            self.enc.draw(lay, self._cam(), t)
        if self.blur is not None:
            self._draw_blur(lay)
        if lay.box is None:
            self._stars(cv, cx, cy, None)
        else:
            near = self.Z < NEAR_Z
            self._stars(cv, cx, cy, ~near)
            self._composite(cv, mode)
            self._stars(cv, cx, cy, near)
            blocks = cv.ch == "▀"
            cv.fg[blocks] += self.glare[blocks]
        cv.bg += self.glare
        if self.variant_name == "cockpit":
            self._draw_cockpit(cv)

    def _draw_blur(self, lay):
        """Warp dream's only encounter: a far body stretched into a streak, easing in near the
        heading, sliding outward as it lengthens, easing out before the edge."""
        age, ang, r0, tint = self.blur
        cam = self._cam()
        p = age / BLUR_SECS
        r = cam.f * r0 * math.exp(2.3 * p)                   # head: accelerating outward, like the stars
        tail = r * (1.0 - 0.45 * math.sin(math.pi * min(1.0, p * 1.2)) ** 0.7)
        ux, uy = math.cos(ang), math.sin(ang) * 0.8
        gain = math.sin(math.pi * p) ** 2 * 0.42
        draw_streak(lay, cam.cx + ux * tail, cam.cy + uy * tail, cam.cx + ux * r, cam.cy + uy * r,
                    max(0.9, cam.f * 0.012 * (0.6 + p)), [c * gain for c in tint])

    def _stars(self, cv, cx, cy, sel):
        """The moving stars (all, or the subset `sel`): trails first, then heads."""
        w, h = self.w, self.h
        t = self.t
        f = w * 0.5
        Z = self.Z
        px = cx + self.X / Z * f
        py = cy + self.Y / Z * f * 0.5
        tw = 0.82 + 0.18 * np.sin(t * self.tw_f + self.tw_ph)
        b = self.mag * np.clip((1.05 - Z) ** 1.35, 0, 1) * tw * 1.55
        if sel is not None:
            b = b * sel
        # trails
        trail_t = 0.02 + self.v * 2.2
        Zp = Z + self.v * trail_t
        ppx = cx + self.X / Zp * f
        ppy = cy + self.Y / Zp * f * 0.5
        ddx = px - ppx
        ddy = (py - ppy) * 2.0
        tlen = np.hypot(ddx, ddy)
        tm = (tlen > 2.2) & (b > 0.14)
        if tm.any():
            K = 10
            idx = np.flatnonzero(tm)
            ang = np.arctan2(ddy[idx], ddx[idx])
            octant = (np.round(ang / (math.pi / 4)).astype(np.int32)) % 4
            glyph = TRAIL_GLYPHS[np.array([0, 1, 2, 3])[octant]]
            ts = np.linspace(0.12, 1.0, K)[None, :]
            tx = (px[idx, None] - (px[idx, None] - ppx[idx, None]) * ts)
            ty = (py[idx, None] - (py[idx, None] - ppy[idx, None]) * ts)
            tb = b[idx, None] * (1 - ts) ** 1.4 * 0.85
            txi = np.round(tx).astype(np.int32).ravel()
            tyi = np.round(ty).astype(np.int32).ravel()
            tbf = tb.ravel()
            gl = np.repeat(glyph, K)
            colr = np.repeat(self.col[idx], K, axis=0)
            ok = (txi >= 0) & (txi < w) & (tyi >= 0) & (tyi < h) & (tbf > 0.05)
            order = np.argsort(tbf[ok])
            txi, tyi, tbf, gl, colr = txi[ok][order], tyi[ok][order], tbf[ok][order], gl[ok][order], colr[ok][order]
            cv.ch[tyi, txi] = gl
            cv.fg[tyi, txi] = colr * (0.3 + 0.7 * tbf)[:, None]
        # heads
        pxi = np.round(px).astype(np.int32)
        pyi = np.round(py).astype(np.int32)
        ok = (pxi >= 0) & (pxi < w) & (pyi >= 0) & (pyi < h) & (b > HEAD_LEVELS[1])
        if ok.any():
            bo = b[ok]
            order = np.argsort(bo)
            xs, ys, bo, co = pxi[ok][order], pyi[ok][order], bo[order], self.col[ok][order]
            gi = np.searchsorted(HEAD_LEVELS, bo, side="right") - 1
            cv.ch[ys, xs] = HEAD_GLYPHS[gi]
            cv.fg[ys, xs] = np.clip(co * (0.35 + 0.75 * bo)[:, None], 0, 1)
            glow = bo > 0.55
            if glow.any():
                cv.bg[ys[glow], xs[glow]] += co[glow] * (0.12 * bo[glow])[:, None]

    def _composite(self, cv, mode):
        """Lay the body pixels over the cells they touch (see the module docstring)."""
        x0, x1, y0, y1 = self.layer.box
        r0, r1 = y0 // 2, (y1 + 1) // 2
        rgb = self.layer.rgb[2 * r0:2 * r1, x0:x1]
        al = self.layer.a[2 * r0:2 * r1, x0:x1]
        top, bot, at, ab = rgb[0::2], rgb[1::2], al[0::2], al[1::2]
        ch, fg, bg = cv.ch[r0:r1, x0:x1], cv.fg[r0:r1, x0:x1], cv.bg[r0:r1, x0:x1]
        a = (at + ab) * 0.5
        thin = (1.0 - a)[..., None]                  # what a star behind keeps of its light
        if mode == "blocks":
            ct = np.minimum(bg * (1.0 - at)[..., None] + top, 1.0)
            cb = np.minimum(bg * (1.0 - ab)[..., None] + bot, 1.0)
            d = np.abs(ct - cb)                      # (a max over the three channels, written out:
            split = np.maximum(np.maximum(d[..., 0], d[..., 1]), d[..., 2]) > 0.012    # .max(-1) is 25x slower)
            # a star in a cell of pure light (a glow, a tail, a far galaxy: no coverage at all) keeps
            # its glyph over the light, which goes to the cell's background: as a half block it would
            # vanish, or leave its own glow behind as a grey smudge, and blink as the light drifts past
            split &= (ch == " ") | (np.maximum(at, ab) > 0.02)
            ch[:] = np.where(split, "▀", np.where(a > 0.6, " ", ch))
            fg[:] = np.where(split[..., None], ct, fg * thin)
            bg[:] = np.where(split[..., None], cb, (ct + cb) * 0.5)
            return
        c = (top + bot) * 0.5
        m = np.maximum(np.maximum(c[..., 0], c[..., 1]), c[..., 2])
        raw = np.clip((0.55 * (c @ _LUMA) + 0.45 * m) * BODY_GAIN, 0.0, 1.0)
        v = np.clip((raw - BODY_FLOOR) / (1.0 - BODY_FLOOR), 0.0, 1.0) ** BODY_GAMMA
        # light over little coverage must be brighter to earn a glyph (see GLOW_CUT)
        solid = np.minimum(a * 1.25, 1.0)
        cut = GLOW_CUT * (1.0 - solid)
        vg = np.clip((v - cut) / (1.0 - cut), 0.0, 1.0)
        # The glyph is chosen from the light smoothed along the row (over lit cells only), the
        # colour from the cell itself: glyphs then follow the broad shading - terminator, bands,
        # maria - in runs, instead of jumbling with every texel into letter soup.
        has = vg > 0.0
        vs = _blur5(vg) / np.maximum(_blur5(has.astype(np.float32)), 1e-6)
        n = len(BODY_RAMP)
        idx = np.minimum((vs * (n - 1) + 0.5).astype(np.int32), n - 1)
        lit = (idx > 0) & has
        # over a glow the glyphs fade in and take their share of its light gradually: no hard edge
        fade = np.clip((v - cut) * (1.0 / GLOW_FADE), 0.0, 1.0)
        fade += (1.0 - fade) * solid
        # glyphs carry the light: push their colour up (keeping its hue) so a lit limb reads
        # as bright as it does in pixels, and leave a share of it in the cell behind
        boost = np.minimum(np.maximum(m, 1e-4) ** -0.45 * BODY_INK, 1.0 / np.maximum(m, 1e-4))
        ch[:] = np.where(lit, BODY_RAMP[idx], np.where(a > 0.6, " ", ch))
        fg[:] = np.where(lit[..., None], c * (boost * fade)[..., None], fg * thin)
        # faint light stays whole in the cell colour (smooth glows, no speckle of dots); where
        # glyphs take over, the cell keeps only a share of it
        keep = 1.0 - np.clip((raw - BODY_FLOOR * 0.6) / (BODY_FLOOR * 1.6), 0.0, 1.0)
        share = 1.0 - (1.0 - BODY_BGFILL) * (1.0 - keep) * fade
        bg *= thin
        bg += c * share[..., None]
        np.minimum(bg, 1.0, out=bg)

    # ------------------------------------------------------------------
    def _draw_cockpit(self, cv):
        w, h = self.w, self.h
        t = self.t
        frame = (0.10, 0.11, 0.135)
        frame_hi = (0.17, 0.18, 0.21)
        dim = (0.36, 0.42, 0.48)
        cyan = (0.35, 0.85, 0.95)
        amber = (1.0, 0.72, 0.3)
        green = (0.4, 1.0, 0.6)
        # window bezel
        cv.text(0, 0, "▀" * w, frame)
        for y in range(1, h):
            cv.put(0, y, "▌", frame)
            cv.put(w - 1, y, "▐", frame)
        cv.put(1, 1, "◤", frame)
        cv.put(w - 2, 1, "◥", frame)
        # console
        ch_h = max(4, min(6, h // 7))
        y0 = h - ch_h
        cv.text(0, y0, "▄" * w, frame)
        cv.put(1, y0 - 1, "◣", frame)
        cv.put(w - 2, y0 - 1, "◢", frame)
        grad = np.linspace(0.9, 0.55, ch_h - 1)[:, None, None]
        cv.ch[y0 + 1:h] = " "
        cv.bg[y0 + 1:h] = np.array(frame, np.float32) * grad
        cv.text(2, y0 + 1, "─" * (w - 4), frame_hi)
        if w < 60:
            return
        # tiny blinking indicator lights along the top rail
        for i, x in enumerate(range(4, w - 4, 9)):
            on = (math.sin(t * (0.3 + 0.07 * (i % 5)) + i * 1.7) > 0.6)
            c = (0.25, 0.6, 1.0) if i % 3 else (1.0, 0.5, 0.25)
            cv.put(x, y0 + 1, "•", c if on else tuple(v * 0.25 for v in c))
        r1, r2 = y0 + 2, y0 + 3
        # left telemetry
        vel, dist = f"{self.c_frac:0.4f} c", f"{self.dist_ly:0.5f} ly"
        cv.text(3, r1, "VELOCITY", dim)
        cv.text(13, r1, vel, cyan)
        cv.text(3, r2, "DISTANCE", dim)
        cv.text(13, r2, dist, cyan)
        # right: course & eta
        days = self.eta_s / 86400
        years = int(days // 365.25)
        d = int(days - years * 365.25)
        rx = w - 30
        lo = 15 + max(len(vel), len(dist))      # first free column after the left block
        if rx >= lo:
            cv.text(rx, r1, "COURSE", dim)
            cv.text(rx + 8, r1, self.dest[:20], amber)
            cv.text(rx, r2, "ETA", dim)
            cv.text(rx + 8, r2, f"{years}y {d:03d}d", amber)
        # center: stasis vitals with ECG sparkline, fitted between the side blocks
        hi = rx - 2
        span = min(40, w // 3, hi - lo)
        cx0 = min(max(lo, w // 2 - span // 2), hi - span)
        if span >= 18:
            bars = " ▁▂▃▄▅▆▇█"
            vals = list(self.ecg)[-span:]
            line = "".join(bars[max(0, min(8, int(v * 8.5 + 0.5)))] for v in vals)
            cv.text(cx0, r1, line, (0.35, 0.95, 0.55))
            beat = (self.heart % 1.0)
            heart_col = (1.0, 0.35, 0.45) if 0.17 < beat < 0.34 else (0.55, 0.2, 0.25)
            cv.text(cx0, r2, "♥", heart_col)
            cv.text(cx0 + 2, r2, "48 BPM", dim)
            if span >= 33:
                cv.text(cx0 + 10, r2, "CRYO -196.2°C", dim)
            led = green if (t % 2.4) < 1.9 else (0.1, 0.25, 0.15)
            cv.text(cx0 + span - 9, r2, "●", led)
            cv.text(cx0 + span - 7, r2, "STASIS", (0.6, 0.9, 0.7))
        self._draw_contact(cv, y0, ch_h, rx, lo, cx0, span, dim, cyan, amber)

    @staticmethod
    def _fmt_range(km):
        if km >= 1.4e7:
            return f"{km / 1.495978707e8:0.3f} AU"
        if km >= 1e6:
            return f"{km / 1e6:0.3f} Mkm"
        if km >= 1e4:
            return f"{km:,.0f} km".replace(",", " ")
        return f"{km:0.1f} km"

    def _draw_contact(self, cv, y0, ch_h, rx, lo, cx0, span, dim, cyan, amber):
        """The contact log: what is outside, how far, closing or opening, and a bearing strip
        that mirrors where it sits across the window.  It takes the console's spare rows; a
        four-row console has none, so there it borrows a stretch of the top rail instead."""
        w = self.w
        c, a = self.contact, self.contact_a
        live = c is not None and a > 0.02
        if ch_h < 5:
            if live:
                msg = f" CONTACT  {c['cls']}  {self._fmt_range(c['range'])} "
                if len(msg) + 10 <= w:
                    x = (w - len(msg)) // 2
                    cv.text(x - 1, y0 + 1, "┤" + " " * len(msg) + "├", (0.17, 0.18, 0.21))
                    cv.text(x, y0 + 1, msg, amber, alpha=a * 0.85)
            return
        r3 = y0 + 4
        r4 = y0 + 5 if ch_h >= 6 else None
        faint = (0.2, 0.235, 0.27)
        cv.text(3, r3, "CONTACT", dim)
        if r4 is not None:
            cv.text(3, r4, "DESIG", dim)
        if not live:
            cv.text(13, r3, "none", faint)
            if r4 is not None:
                cv.text(13, r4, "-", faint)
        else:
            cv.text(13, r3, c["cls"][:rx - 15 if rx >= lo else w - 16], cyan, alpha=a)
            if r4 is not None:
                cv.text(13, r4, c["desig"][:rx - 15 if rx >= lo else w - 16], cyan, alpha=a * 0.8)
        if rx >= max(lo, 29):
            cv.text(rx, r3, "RANGE", dim)
            if live:
                cv.text(rx + 8, r3, self._fmt_range(c["range"]), amber, alpha=a)
            else:
                cv.text(rx + 8, r3, "-", faint)
            if r4 is not None:
                closing = not live or c["rate"] <= 0
                cv.text(rx, r4, "CLOSING" if closing else "OPENING", dim)
                if live:
                    cv.text(rx + 8, r4, f"{abs(c['rate']):0.4f} c", amber, alpha=a)
                else:
                    cv.text(rx + 8, r4, "-", faint)
        # bearing strip under the vitals: ticks across the window's width, a marker on the contact
        lo3 = max(lo, 29)
        if span >= 18 and cx0 >= lo3:
            mid = cx0 + span // 2
            for x in range(cx0 + (span // 2) % 2, cx0 + span, 2):
                cv.put(x, r3, "·", faint)
            cv.put(mid, r3, "│", faint)
            if live:
                sx = c["x"]
                if abs(sx) <= 1.0:
                    cv.text(int(round(cx0 + (sx * 0.5 + 0.5) * (span - 1))), r3, "◆", amber, alpha=a)
                else:                               # out of the window: which side it went
                    cv.text(cx0 if sx < 0 else cx0 + span - 1, r3, "◂" if sx < 0 else "▸", amber, alpha=a * 0.8)
                if r4 is not None:
                    deg = math.degrees(c["brg"])
                    side = "PORT" if sx < 0 else "STBD"
                    msg = c["status"] or (f"BRG {deg:03.0f}° {side}" if deg < 177 else "BRG 180° ASTERN")
                    cv.text(mid - len(msg) // 2, r4, msg, dim, alpha=a)
