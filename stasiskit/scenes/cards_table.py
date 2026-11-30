# SPDX-License-Identifier: AGPL-3.0-or-later
"""Props for the Arcane Archive's table: everything on screen that is not a card face.

All of it is procedural.  Pictures are in pixels, two per character cell, as `blit_pixels` wants:

  table_top()   the table under the lamp - dark wood, a pool of warm light, falling off to night
  shade()       a soft shadow under a rectangle: what makes things lie ON the table
  shade_all()   one shadow under several overlapping rectangles;  light(): a pool of light round one
  Back          StasisKit's own card back: a night-blue field, a woven lattice, a keyline and a
                four-pointed star in a ring.  (Deliberately nothing like the back of a Magic
                card.)  Blocks mode paints it; ASCII mode draws the same design with line glyphs.
  Wrapper       what a pack comes in, in three plain designs of our own: a foil pouch with crimped
                ends (boosters), an archival box (the vault) and a paper band round the bare
                stack (the crew's cards).  A pouch is a height field lit by a slowly wandering
                lamp, so its highlights travel; `seam` opens a wrapper along its top and `lift`
                takes the top away.  No logo, no set symbol, no artwork: a label in plain text.

The two render modes are treated differently on purpose.  Blocks mode has two real pixels per
cell, so things are painted.  ASCII mode has one glyph per cell: there a prop is colour in the
cell backgrounds plus line art in box-drawing glyphs - its outline, its seams, its frame - and
nothing else: a pouch's highlights travel over it as colour.  (A luminance ramp over a painted
prop gives rows of dashes, and glyphs that flicker as the light moves; line art gives a drawing.)
The card back's star is the one place where ramp glyphs are drawn, and it does not move.

Nothing here knows about cards, decks or time lines: stasiskit/scenes/cards.py composes these.
"""

import math

import numpy as np

from ..canvas import Canvas
from ..util import hash01, periodic_noise, smoothstep

WOOD = np.array([0.270, 0.165, 0.092], np.float32)          # the table's own colour, fully lit
LAMP = np.array([1.00, 0.86, 0.66], np.float32)             # the lamp's warm white
RAMP = np.array(list(" .:-=+*#%@"))


def table_top(w, h, seed=0):
    """The table as the lamp shows it, (2h, w, 3): long soft wood grain, brightest under the
    lamp (a little above the middle, where the card is held) and all but black in the corners."""
    H, W = 2 * h, w
    y, x = np.mgrid[0:H, 0:W].astype(np.float32) + 0.5
    # grain: streaks along the table (noise that varies fast across the boards, slowly along
    # them), on top of broad lighter and darker boards
    fine = periodic_noise(H, W, beta=2.2, seed=seed, aspect=0.09)
    broad = periodic_noise(H, W, beta=3.2, seed=seed + 1, aspect=0.3)
    grain = 0.78 + 0.30 * fine + 0.26 * (broad - 0.5)
    r = np.hypot((x - W * 0.5) / (W * 0.46), (y - H * 0.46) / (H * 0.62))
    light = 0.06 + 0.94 / (1.0 + (r / 0.95) ** 2) ** 1.5
    return (WOOD * LAMP * (grain * light)[..., None]).astype(np.float32)


def shade(S, x0, y0, x1, y1, r, k):
    """Darken the picture S in place under the rectangle [x0, x1) x [y0, y1) (pixels), with a
    penumbra r pixels wide and at most k of the light taken away.  The profile is separable,
    so a shadow costs two short ramps and one outer product over its own bounding box."""
    H, W = S.shape[:2]
    r = max(0.5, float(r))
    a0, a1 = max(0, int(math.floor(x0 - r))), min(W, int(math.ceil(x1 + r)))
    b0, b1 = max(0, int(math.floor(y0 - r))), min(H, int(math.ceil(y1 + r)))
    if a0 >= a1 or b0 >= b1 or k <= 0:
        return
    xs, ys = np.arange(a0, a1, dtype=np.float32) + 0.5, np.arange(b0, b1, dtype=np.float32) + 0.5
    px = smoothstep(x0 - r, x0 + r, xs) * (1.0 - smoothstep(x1 - r, x1 + r, xs))
    py = smoothstep(y0 - r, y0 + r, ys) * (1.0 - smoothstep(y1 - r, y1 + r, ys))
    S[b0:b1, a0:a1] *= (1.0 - k * py[:, None] * px[None, :])[..., None]


def shade_all(S, rects, r, k):
    """One shadow under several rectangles (x0, y0, x1, y1) that may overlap: where they do, it
    is no darker than under one of them.  (shade() on each would darken it again and again.)"""
    if not rects or k <= 0:
        return
    H, W = S.shape[:2]
    a0, b0 = max(0, int(min(q[0] for q in rects) - r)), max(0, int(min(q[1] for q in rects) - r))
    a1, b1 = min(W, int(max(q[2] for q in rects) + r) + 1), min(H, int(max(q[3] for q in rects) + r) + 1)
    if a0 >= a1 or b0 >= b1:
        return
    xs, ys = np.arange(a0, a1, dtype=np.float32) + 0.5, np.arange(b0, b1, dtype=np.float32) + 0.5
    acc = np.zeros((b1 - b0, a1 - a0), np.float32)
    for x0, y0, x1, y1 in rects:
        px = smoothstep(x0 - r, x0 + r, xs) * (1.0 - smoothstep(x1 - r, x1 + r, xs))
        py = smoothstep(y0 - r, y0 + r, ys) * (1.0 - smoothstep(y1 - r, y1 + r, ys))
        np.maximum(acc, py[:, None] * px[None, :], out=acc)
    S[b0:b1, a0:a1] *= (1.0 - k * acc)[..., None]


def light(S, x0, y0, x1, y1, r, col):
    """Add a pool of light of colour `col` round the rectangle [x0, x1) x [y0, y1) (pixels),
    fading over r pixels: the opposite of shade()."""
    H, W = S.shape[:2]
    a0, a1 = max(0, int(x0 - 3 * r)), min(W, int(x1 + 3 * r) + 1)
    b0, b1 = max(0, int(y0 - 3 * r)), min(H, int(y1 + 3 * r) + 1)
    if a0 >= a1 or b0 >= b1:
        return
    xs, ys = np.arange(a0, a1, dtype=np.float32) + 0.5, np.arange(b0, b1, dtype=np.float32) + 0.5
    px = np.exp(-np.maximum(np.maximum(x0 - xs, xs - x1), 0) / r)
    py = np.exp(-np.maximum(np.maximum(y0 - ys, ys - y1), 0) / r)
    S[b0:b1, a0:a1] += (py[:, None] * px[None, :])[..., None] * col


# =============================================================================
# the card back
# =============================================================================
INK = np.array([0.034, 0.048, 0.110], np.float32)           # the back's night blue
LINE = np.array([0.30, 0.39, 0.60], np.float32)             # its line work
GOLD = np.array([0.95, 0.74, 0.40], np.float32)             # the star
EDGE = (0.36, 0.44, 0.64)                                   # the border of a card lying face down


def _star(u, v, R, px, fine):
    """The star's coverage, 0..1: an astroid (four slender points), and for a card large enough
    to show it a smaller one turned 45 degrees between them."""
    p = 0.56
    sa = (np.abs(u) ** p + np.abs(v) ** p) ** (1 / p)
    star = np.clip((R * 0.86 - sa) / (1.6 * px), 0, 1) * (1.0 - 0.45 * sa / (R * 0.86))
    if fine:
        ud, vd = (u + v) * 0.7071, (u - v) * 0.7071
        sb = (np.abs(ud) ** p + np.abs(vd) ** p) ** (1 / p)
        star = np.maximum(star, 0.75 * np.clip((R * 0.46 - sb) / (1.6 * px), 0, 1))
    return star


class Back:
    """The card back at one size (cw x ch cells, border included) for one render mode.
    canvas(t) returns the whole card as a Canvas that is reused from call to call."""

    def __init__(self, cw, ch, mode):
        self.cv = cv = Canvas(cw, ch)
        cv.clear(tuple(INK * 0.8))
        cv.box(0, 0, cw, ch, EDGE, style="round")
        self.iw, self.ih, self.mode = cw - 2, ch - 2, mode
        iw, ih = self.iw, self.ih
        if iw < 4 or ih < 2:                                # too small for anything but its outline
            self.mode = None
            return
        H = ih * 2
        y, x = np.mgrid[0:H, 0:iw].astype(np.float32) + 0.5
        s = iw / 2.0                                        # the unit: half the width
        u, v, A, px = (x - iw / 2) / s, (y - H / 2) / s, H / iw, 1.0 / s
        r, R, fine = np.hypot(u, v), min(0.60, A * 0.46), iw >= 28
        star = _star(u, v, R, px, fine)
        disc = np.clip((R - r) / px, 0, 1)
        ground = INK * ((1.0 - 0.38 * (y / H)) * (1.0 - 0.45 * disc))[..., None]
        diag = u * 0.8 + v * 0.6                            # the axis the sheen travels along
        if mode == "blocks":
            self.diag = diag.astype(np.float32)
            # the keyline: a rounded rectangle a little inside the edge
            inset, rad = max(2.0 * px, 0.10), 0.16
            qx, qy = np.abs(u) - (1 - inset - rad), np.abs(v) - (A - inset - rad)
            d = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - rad
            line = np.clip(1.0 - np.abs(d) / (0.75 * px), 0, 1)
            # the medallion: a ring, a finer one outside it with four studs, the star within
            line = np.maximum(line, np.clip(1.0 - np.abs(r - R) / (0.8 * px), 0, 1))
            if fine:
                line = np.maximum(line, 0.6 * np.clip(1.0 - np.abs(r - R * 1.16) / (0.6 * px), 0, 1))
                for cx, cy in ((R * 1.16, 0), (-R * 1.16, 0), (0, R * 1.16), (0, -R * 1.16)):
                    line = np.maximum(line, np.clip((0.062 - np.abs(u - cx) - np.abs(v - cy)) / px + 0.5, 0, 1))
                # the lattice: two families of diagonals woven over the field around the medallion
                c = float(np.clip(iw / 8.5, 5.0, 9.0))
                la = np.abs(((x + y) / c + 0.5) % 1.0 - 0.5) * c
                lb = np.abs(((x - y) / c + 0.5) % 1.0 - 0.5) * c
                lat = np.clip(1.0 - np.minimum(la, lb) / 0.75, 0, 1) * (d < -1.5 * px) * (r > R * 1.16 + 2 * px)
                line = np.maximum(line, 0.30 * lat)
            self.ground = ground.astype(np.float32)
            self.line = (line * (1.0 - star))[..., None].astype(np.float32) * LINE
            self.star = ((star + np.exp(-r / (R * 0.55)) * 0.05)[..., None] * GOLD).astype(np.float32)
            return
        # ASCII: the same design as line art.  Diagonals that climb one cell per column join up
        # (a cell is twice as tall as wide), so the ring becomes an octagon and the lattice is
        # steeper than the painted one.
        cell = lambda a: (a[0::2] + a[1::2]) * 0.5          # noqa: E731  (pixel pairs -> cells)
        self.diag, self.ground = cell(diag).astype(np.float32), cell(ground).astype(np.float32)
        gl = np.full((ih, iw), " ", "<U1")
        ink = np.zeros((ih, iw), np.float32)                # how strongly each cell's glyph is drawn
        gold = np.zeros((ih, iw), np.float32)               # ...and how golden it is
        cy, cx = np.mgrid[0:ih, 0:iw]
        ix = max(1, int(round(max(2.0, 0.10 * s))) - 1)     # the keyline's inset, in cells
        iy = max(1, ix // 2)
        wo = int(round(2 * R * s)) | 1 if iw % 2 else int(round(R * s)) * 2      # the octagon: same parity as
        ho = int(round(R * s)) | 1 if ih % 2 else int(round(R * s / 2)) * 2      # the card, so it sits centred
        wo, ho = min(wo, iw - 2 * ix - 4), min(ho, ih - 2 * iy - 2)
        xl, yt = (iw - wo) // 2, (ih - ho) // 2
        xr, yb, k = iw - 1 - xl, ih - 1 - yt, max(1, int(round(ho * 0.24)))
        if fine:                                            # the lattice, clear of the medallion
            P = 6 if iw >= 44 else 4
            kx, ky = cx - iw // 2, cy - ih // 2
            a, b = (kx - ky) % P == 0, (kx + ky) % P == 0
            lat = ((a | b) & (cx > ix) & (cx < iw - 1 - ix) & (cy > iy) & (cy < ih - 1 - iy)
                   & ((cx < xl - 3) | (cx > xr + 3) | (cy < yt - 2) | (cy > yb + 2)))
            gl[lat] = np.where(a & b, "╳", np.where(a, "╲", "╱"))[lat]
            ink[lat] = 0.6
        if iw - 2 * ix >= 6 and ih - 2 * iy >= 4:           # the keyline
            x0, x1, y0, y1 = ix, iw - 1 - ix, iy, ih - 1 - iy
            gl[y0, x0:x1 + 1] = gl[y1, x0:x1 + 1] = "─"
            gl[y0:y1 + 1, x0] = gl[y0:y1 + 1, x1] = "│"
            gl[y0, x0], gl[y0, x1], gl[y1, x0], gl[y1, x1] = "╭", "╮", "╰", "╯"
            ink[y0, x0:x1 + 1] = ink[y1, x0:x1 + 1] = ink[y0:y1 + 1, x0] = ink[y0:y1 + 1, x1] = 0.9
        if wo >= 7 and ho >= 5 and 2 * k < ho:              # the octagon
            gl[yt, xl + k:xr - k + 1] = gl[yb, xl + k:xr - k + 1] = "─"
            gl[yt + k + 1:yb - k, xl] = gl[yt + k + 1:yb - k, xr] = "│"
            for j in range(1, k + 1):
                gl[yt + j, xl + k - j], gl[yt + j, xr - k + j] = "╱", "╲"
                gl[yb - j, xl + k - j], gl[yb - j, xr - k + j] = "╲", "╱"
            on = np.zeros((ih, iw), bool)
            on[yt, xl + k:xr - k + 1] = on[yb, xl + k:xr - k + 1] = True
            on[yt + 1:yb, xl:xl + k + 1] = on[yt + 1:yb, xr - k:xr + 1] = True
            ink[on & (gl != " ") & (ink < 0.5)] = 1.0
            if fine:                                        # four studs outside it, centred with half blocks
                for yy, xx in ((yt - 2, None), (yb + 2, None), (None, xl - 3), (None, xr + 3)):
                    ys = (ih // 2,) if ih % 2 else (ih // 2 - 1, ih // 2)
                    xs = (iw // 2,) if iw % 2 else (iw // 2 - 1, iw // 2)
                    if yy is not None and 0 <= yy < ih:
                        gl[yy, list(xs)] = ("◆",) if len(xs) == 1 else ("▐", "▌")
                        ink[yy, list(xs)] = 1.0
                    elif xx is not None and 0 <= xx < iw:
                        gl[list(ys), xx] = ("◆",) if len(ys) == 1 else ("▄", "▀")
                        ink[list(ys), xx] = 1.0
        if fine:                                            # the star, in the ramp's glyphs
            sv = cell(star)
            on = sv > 0.07
            gl[on] = RAMP[np.minimum((sv[on] ** 0.8 * 9 + 0.5).astype(int), 9)]
            ink[on], gold[on] = 0.0, sv[on]
        else:                                               # a miniature: a stud with four short rays
            my, mx = (ih - 1) // 2, (iw - 1) // 2
            gl[my, mx], gold[my, mx] = "◆", 1.0
            gl[my, max(0, mx - 2):mx], gl[my, mx + 1:mx + 3] = "─", "─"
            gold[my, max(0, mx - 2):mx], gold[my, mx + 1:mx + 3] = 0.6, 0.6
            if my >= 1 and my + 1 < ih:
                gl[my - 1, mx] = gl[my + 1, mx] = "│"
                gold[my - 1, mx] = gold[my + 1, mx] = 0.6
            ink[gold > 0] = 0.0
        self.gl, self.ink, self.gold = gl, ink[..., None] * LINE, gold[..., None]
        self.goldbg = self.gold * GOLD * (0.32 if fine else 0.0)

    def canvas(self, t):
        """The back at time t: a soft band of light crosses it every dozen seconds."""
        cv = self.cv
        if self.mode is None:
            return cv
        c = ((t * 0.09) % 1.0) * 5.0 - 2.5
        sheen = np.exp(-((self.diag - c) / 0.42) ** 2)[..., None]
        if self.mode == "blocks":
            img = self.ground * (1.0 + 0.9 * sheen) + self.line * (0.75 + 0.85 * sheen) \
                + self.star * (0.86 + 0.14 * sheen)
            cv.blit_pixels(img, "blocks", x=1, y=1)
            return cv
        ih, iw = self.ih, self.iw
        cv.ch[1:1 + ih, 1:1 + iw] = self.gl
        cv.fg[1:1 + ih, 1:1 + iw] = self.ink * (0.85 + 0.9 * sheen) + self.gold * GOLD * (0.9 + 0.1 * sheen)
        cv.bg[1:1 + ih, 1:1 + iw] = self.ground * (1.0 + 0.9 * sheen) + self.goldbg
        return cv


# =============================================================================
# wrappers
# =============================================================================
FOILS = ((0.55, 0.68, 0.92), (0.44, 0.80, 0.78), (0.50, 0.82, 0.60), (0.92, 0.70, 0.44), (0.92, 0.58, 0.52),
         (0.72, 0.62, 0.94), (0.76, 0.79, 0.84), (0.88, 0.52, 0.64), (0.92, 0.80, 0.50))    # metallic tints
BRASS = np.array([0.62, 0.45, 0.19], np.float32)
WARM = np.array([0.92, 0.88, 0.76], np.float32)             # the light in an opening seam
PAD = 8             # pixel rows above a wrapper that its torn-off top may rise into


def foil_tint(code):
    """A pouch's colour: one of a few metallic tints, always the same one for a set.  (By a hash
    of its code - on purpose not the colours of the set's real packaging.)"""
    return FOILS[int(hash01(*map(ord, str(code)[:8])) * len(FOILS)) % len(FOILS)]


def _panel(x, y, W, top, rows, margin):
    """Signed distance (pixels, positive inside) to a label panel `rows` cells high."""
    return np.minimum(np.minimum(x - margin, W - margin - x), np.minimum(y - 2 * top, 2 * (top + rows) - y))


class Wrapper:
    """A sealed pack `cols` x `rows` cells of one `kind`, for one render mode:

      "foil"   a foil pouch with crimped, pinked ends (boosters).  The foil is a height field -
               a pillow over the cards, pleats gathered at the crimps, creases - lit by a lamp
               that wanders slowly, so its highlights travel.
      "box"    an archival box in dark cloth with brass corners and a paper label (the vault)
      "band"   a paper band round the bare stack (the crew's own cards): only the band is drawn,
               whatever lies under it shows above and below

    draw(cv, x, y, t, seam, relax, lift, fade) puts it on a canvas with its top left cell at
    (x, y).  `seam` 0..1 runs the opening along the top from left to right (the crimp parting,
    the lid coming unsealed, the band's glue giving way), `relax` 0..1 lets it settle once it is
    open, `lift` 0..1 takes the part above the seam up and away, `fade` < 1 thins all of it.
    `lines` are written on its label: plain text, the first one a little brighter."""

    def __init__(self, kind, cols, rows, mode, lines=(), seed=0, tint=FOILS[0]):
        self.kind, self.W, self.rows, self.H, self.mode = kind, cols, rows, rows * 2, mode
        self.lines = [str(s) for s in lines]
        self.tint = np.array(tint, np.float32)
        W, H = self.W, self.H
        y, x = np.mgrid[0:H, 0:W].astype(np.float32) + 0.5
        self.x, self.y = x, y
        self.gl = np.full((rows, W), " ", "<U1")            # ASCII line art: glyphs and their colours
        self.gfg = np.zeros((rows, W, 3), np.float32)
        self.shape = np.ones((H, W), np.float32)
        getattr(self, "_" + kind)(x, y, W, H, rows, seed)
        self.rgb = np.zeros((PAD + H, W, 3), np.float32)
        self.alpha = np.zeros((PAD + H, W), np.float32)

    def _line(self, row, x0, x1, glyph, col):
        if 0 <= row < self.rows:
            self.gl[row, x0:x1], self.gfg[row, x0:x1] = glyph, col

    def _frame(self, top, rows, margin, col):
        """Line art: a rounded frame round the label panel."""
        x0, x1, y0, y1 = int(margin), self.W - 1 - int(margin), top, top + rows - 1
        if x1 - x0 < 4 or rows < 3 or y1 >= self.rows:
            return
        self._line(y0, x0, x1 + 1, "─", col)
        self._line(y1, x0, x1 + 1, "─", col)
        self.gl[y0:y1 + 1, [x0, x1]], self.gfg[y0:y1 + 1, [x0, x1]] = "│", col
        self.gl[y0, x0], self.gl[y0, x1], self.gl[y1, x0], self.gl[y1, x1] = "╭", "╮", "╰", "╯"

    # ---------------------------------------------------------------- the foil pouch
    def _foil(self, x, y, W, H, rows, seed):
        cr = max(1, int(round(rows * 0.07)))                # crimp height in cells
        c = self.c = 2 * cr
        self.seam_y = 2 * (cr // 2) if cr > 1 else 0         # the top of the crimp tears off, in whole cells
        et, eb, ex, Hb = y - c, (H - c) - y, np.minimum(x, W - x), H - 2 * c
        self.body = (et > 0) & (eb > 0)
        rng = np.random.default_rng(seed)

        # The relief is kept broad on purpose: pleats gathered close to the crimps, a few long soft
        # folds and dents.  (Finer and longer pleats read as streaks, or as flames, and in ASCII as
        # noise; this way the light moves over a few large shapes.)
        def pleats(dist):                                   # ridges running away from a crimp, fading out
            z = np.zeros_like(x)
            for lam in (8.3, 12.1, 17.9, 27.0):
                lean = rng.uniform(-0.3, 0.3)
                z += rng.uniform(0.5, 1.0) * (lam / 15.0) * np.sin((x + lean * dist) * (6.2832 / lam)
                                                                   + rng.uniform(0, 6.28))
            return z * np.exp(-np.maximum(dist, 0) / (0.16 * Hb))

        def creases(n):                                     # a few long soft folds across the pouch
            z = np.zeros_like(x)
            for _ in range(n):
                th = rng.uniform(0.35, 1.25) * rng.choice((-1.0, 1.0))
                d = (x - W / 2) * math.cos(th) + (y - H / 2) * math.sin(th) - rng.uniform(-0.35, 0.35) * W
                z += rng.uniform(1.0, 2.0) * rng.choice((-1.0, 1.0)) / (1.0 + (d / rng.uniform(4.0, 9.0)) ** 2)
            return z

        def dents(n):
            z = np.zeros_like(x)
            for _ in range(n):
                cx, cy, sg = rng.uniform(0.15, 0.85) * W, rng.uniform(0.15, 0.85) * H, rng.uniform(0.25, 0.4) * W
                z += rng.uniform(-2.5, 2.5) * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sg * sg))
            return z

        rise = max(12.0, 0.2 * Hb)                          # how far from a crimp the foil climbs onto the cards
        pillow = (smoothstep(0, 7, ex) * smoothstep(0, rise, et) * smoothstep(0, rise, eb)
                  + 0.4 * smoothstep(3, 6, ex) * smoothstep(0.5 * rise, rise, np.minimum(et, eb)))
        pl, c1, c2 = pleats(et) + pleats(eb), creases(3), creases(3)
        self.normals = []                                   # taut (sealed) and slack (opened): draw() blends
        taut = 3.2 * pillow + 0.8 * pl + 0.8 * c1 + dents(2)
        for z in (taut, 2.6 * pillow + 0.45 * pl + 0.4 * c1 + 0.7 * c2 + dents(2)):
            gy, gx = np.gradient(z.astype(np.float32))
            n = 1.0 / np.sqrt(gx * gx + gy * gy + 1.0)
            self.normals.append((-gx * n, -gy * n, n))
        # the print: a matte panel for the label with a keyline, and two pinstripes
        n = max(3, min(len(self.lines) + 4, int(round(Hb * 0.30 / 2))))
        top, m = cr + int(round(Hb * 0.36 / 2)), int(max(3, round(W * 0.07)))
        ins = _panel(x, y, W, top, n, m)
        s0, s1 = cr + max(1, int(round(Hb * 0.045))), rows - cr - 1 - max(1, int(round(Hb * 0.045)))
        stripes = ((np.abs(y - (2 * s0 + 1.5)) < 0.6) | (np.abs(y - (2 * s1 + 0.5)) < 0.6)) & (ex > m)
        self.panel = np.clip(ins, 0, 1)
        self.keyline = (np.clip(1.0 - np.abs(ins + 1.5), 0, 1) + 0.6 * stripes)[..., None]
        self.label, self.ink, self.dim = (top, n), (0.93, 0.91, 0.86), tuple(0.42 + 0.42 * self.tint)
        # crimps: fine ribs, a pressed line where they meet the body, pinked outer edges
        col = x.astype(int) % 2 == 0
        self.rib = np.where(col, 1.0, 0.58) * np.where((np.abs(et) < 1) | (np.abs(eb) < 1), 0.55, 1.0)
        self.shape = (~(((y < 1) | (y > H - 1)) & ~col)).astype(np.float32)
        if self.mode != "blocks":
            # ASCII: the foil is colour only, its line art the crimps, stripes and label frame.  (Ramp
            # glyphs on the highlights read as static, and crawled as the lamp moved.)
            self.keyline = self.keyline * 0.0
            line = self.tint * 0.50 + 0.14
            for r in range(cr):                             # ribs; the outermost row is the pinked edge
                self._line(r, 0, W, "│", line)
                self._line(rows - 1 - r, 0, W, "│", line)
            zig = np.array(list("╱╲" * W))[:W]
            self.gl[0], self.gl[rows - 1] = zig, np.roll(zig, 1)
            self._line(s0, m, W - m, "─", line * 0.8)
            self._line(s1, m, W - m, "─", line * 0.8)
            self._frame(top, n, m, line)

    def _foil_rgb(self, t, relax):
        tint = self.tint
        # the lamp wanders about the upper left, never quite still: that is what moves the highlights
        az = -2.2 + 0.5 * math.sin(t * 0.23) + 0.26 * math.sin(t * 0.61 + 1.0) + 0.1 * math.sin(t * 1.37 + 2.0)
        el = 0.95
        L = (math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el))
        hn = math.sqrt(L[0] ** 2 + L[1] ** 2 + (L[2] + 1) ** 2)
        Hv = (L[0] / hn, L[1] / hn, (L[2] + 1) / hn)
        (ax, ay, az_), (bx, by, bz) = self.normals
        nx, ny, nz = ax + (bx - ax) * relax, ay + (by - ay) * relax, az_ + (bz - az_) * relax
        ndl = nx * L[0] + ny * L[1] + nz * L[2]
        ndh = np.clip(nx * Hv[0] + ny * Hv[1] + nz * Hv[2], 0, 1)
        # foil mirrors the room: broad soft-edged bands of lamp light, dimmer ones of the light
        # the table throws back from the other side, and a soft glint on the crests
        band = smoothstep(0.74, 0.98, ndl)
        back = smoothstep(0.25, 0.60, -(nx * L[0] + ny * L[1]) + 0.25 * nz)
        matte = 1.0 - 0.80 * self.panel
        lit = 0.085 + 0.30 * band + 0.12 * back + 0.10 * np.clip(ndl, 0, 1)
        body = tint * (lit * matte)[..., None] + ((tint * 0.4 + 0.5) * 0.3) * (ndh ** 40 * matte)[..., None]
        body = body + self.keyline * (tint * 0.26 + 0.05) * (0.6 + 0.4 * band[..., None])
        # the crimps catch the light in one broad travelling zone
        zone = 0.30 + 0.70 * np.exp(-((self.x / self.W - (0.5 - 0.42 * L[0] / math.cos(el))) / 0.24) ** 2)
        crimp = (tint * 0.50 + 0.08) * (zone * self.rib)[..., None]
        return np.where(self.body[..., None], body, crimp)

    # ---------------------------------------------------------------- the archival box
    def _box(self, x, y, W, H, rows, seed):
        lr = max(2, int(round(rows * 0.2)))                 # the lid, in cells
        self.c = self.seam_y = lid = 2 * lr
        cloth = np.array([0.072, 0.088, 0.124], np.float32)
        weave = 1.0 + 0.10 * (((x.astype(int) + y.astype(int)) % 2) - 0.5) \
            + 0.5 * (periodic_noise(H, W, beta=2.6, seed=seed + 3) - 0.5)
        ex, ey = np.minimum(x, W - x), np.minimum(y, H - y)
        blocks = self.mode == "blocks"
        bevel = np.where((x < 1) | (y < 1), 1.7, np.where((x > W - 1) | (y > H - 1), 0.5, 1.0)) if blocks else 1.0
        bevel = bevel * np.where(np.abs(y - lid + 0.5) < 0.6, 1.5, np.where(np.abs(y - lid - 0.5) < 0.6, 0.45, 1.0))
        img = cloth * (weave * bevel * np.where(y < lid, 1.12, 1.0))[..., None]
        sx, sr = int(max(2, round(W * 0.04))), max(1, int(round(W * 0.02)))     # a line of stitching inside the edge
        if blocks:
            seam = (((np.abs(ex - sx - 0.5) < 0.6) & (ey > 2 * sr)) | ((np.abs(ey - 2 * sr - 0.5) < 0.6) & (ex > sx))) \
                & ((x.astype(int) + y.astype(int)) % 2 == 0)
            img = np.where(seam[..., None], cloth * 2.3, img)
        k, kc = max(3.0, W * 0.085), max(2, int(round(W * 0.045)))      # brass corner pieces and a clasp
        clasp = (np.abs(x - W / 2) < kc) & (np.abs(y - lid) < 2.5)
        self.metal = (clasp | (ex + ey < k)) if blocks else clasp
        n, m = max(3, min(len(self.lines) + 4, (rows - lr) // 2)), int(max(3, round(W * 0.13)))
        top = lr + max(1, int(round((rows - lr - n) * 0.42)))
        ins = _panel(x, y, W, top, n, m)
        plate = np.array([0.43, 0.37, 0.265], np.float32)
        img = np.where((ins > 0)[..., None], plate * (0.92 + 0.16 * (weave - 1.0))[..., None], img)
        if blocks:
            img = np.where((np.abs(ins + 1.0) < 0.6)[..., None], BRASS * 0.55, img)
        self.base = img.astype(np.float32)
        self.label, self.ink, self.dim = (top, n), (0.035, 0.025, 0.015), (0.125, 0.095, 0.06)
        if not blocks:
            edge, kk = cloth * 3.2, max(2, int(round(k * 0.6)))
            self._line(0, 0, W, "─", edge)
            self._line(rows - 1, 0, W, "─", edge)
            self.gl[:, [0, W - 1]], self.gfg[:, [0, W - 1]] = "│", edge
            self._line(sr, sx, W - sx, "╌", cloth * 2.2)
            self._line(rows - 1 - sr, sx, W - sx, "╌", cloth * 2.2)
            side = (slice(sr + 1, rows - 1 - sr), [sx, W - 1 - sx])
            self.gl[side], self.gfg[side] = "╎", cloth * 2.2
            self._line(lr - 1, 1, W - 1, "▁", edge)
            for r, cc, g in ((0, 0, "┏"), (0, W - 1, "┓"), (rows - 1, 0, "┗"), (rows - 1, W - 1, "┛")):
                d = 1 if cc == 0 else -1                    # brass corner pieces, in heavy lines
                e = 1 if r == 0 else -1
                self.gl[r, cc], self.gfg[r, cc] = g, BRASS * 1.25
                xs = slice(cc + d, cc + d * (kk + 1), d)
                self.gl[r, xs], self.gfg[r, xs] = "━", BRASS * 1.25
                ys = slice(r + e, r + e * (kk // 2 + 1), e)
                self.gl[ys, cc], self.gfg[ys, cc] = "┃", BRASS * 1.25
            self._frame(top, n, m, BRASS * 0.5)

    def _box_rgb(self, t, relax):
        zone = 0.45 + 0.55 * np.exp(-((self.x / self.W - (0.5 + 0.4 * math.sin(t * 0.23))) / 0.3) ** 2)
        return np.where(self.metal[..., None], BRASS * zone[..., None], self.base)

    # ---------------------------------------------------------------- the paper band
    def _band(self, x, y, W, H, rows, seed):
        n = max(3, min(len(self.lines) + 2, rows // 3))
        top = (rows - n) // 2
        self.c = self.seam_y = 2 * top
        paper = np.array([0.40, 0.30, 0.185], np.float32)
        fibre = 0.86 + 0.26 * periodic_noise(H, W, beta=1.8, seed=seed + 5, aspect=0.2) \
            + 0.12 * (periodic_noise(H, W, beta=0.6, seed=seed + 6) - 0.5)
        on = (y > 2 * top) & (y < 2 * (top + n))
        lip = np.where(np.abs(y - 2 * top - 0.5) < 0.6, 1.3, np.where(np.abs(y - 2 * (top + n) + 0.5) < 0.6, 0.62, 1.0))
        self.base = (paper * (fibre * (lip if self.mode == "blocks" else 1.0))[..., None]).astype(np.float32)
        self.shape = on.astype(np.float32)
        self.label, self.ink, self.dim = (top, n), (0.04, 0.027, 0.015), (0.115, 0.08, 0.045)
        if self.mode != "blocks":
            self._line(top, 0, W, "▔", paper * 1.5)
            self._line(top + n - 1, 0, W, "▁", paper * 0.45)

    def _band_rgb(self, t, relax):
        return self.base.copy()

    # ---------------------------------------------------------------- opening and drawing
    def render(self, t, seam=0.0, relax=0.0, lift=0.0):
        """(rgb, alpha) of shape (PAD + H, W[, 3]) in pixels; the wrapper itself starts PAD rows down."""
        W, H, sy = self.W, self.H, self.seam_y
        img = getattr(self, f"_{self.kind}_rgb")(t, relax)
        rgb, alpha = self.rgb, self.alpha
        rgb[:], alpha[:] = 0.0, 0.0
        if seam > 0 and sy < H:                             # the seam: a thin line of light, brightest at its head
            xh, xs = self._head(seam), self.x[0]
            glow = np.where(xs < xh, 0.40 + 0.50 * np.exp(-(xh - xs) / (W * 0.16)), 0.0) * (1.0 - 0.6 * relax)
            img[sy] = img[sy] * (1 - glow[:, None]) + WARM * glow[:, None]
            if self.kind == "foil" and sy + 1 < H:          # ...and the dark of the opening under it
                img[sy + 1] *= np.where(xs < xh - 2, 0.25, 1.0)[:, None]
            a, b = max(0, sy - 2), min(H, sy + 3)
            head = np.exp(-(((self.x[a:b] - xh) / 2.2) ** 2 + ((self.y[a:b] - sy - 0.5) / 1.6) ** 2))
            img[a:b] += (head * (0.5 if seam < 1.0 else 0.0))[..., None] * WARM
        np.clip(img, 0.0, 0.92, out=img)
        # below the seam the wrapper stays; above it, the torn-off top (the lid) rises, solid, and
        # only then fades: a lid that thinned as it rose showed the cards through it, like glass
        rgb[PAD + sy:], alpha[PAD + sy:] = img[sy:], self.shape[sy:]
        up, a = self._up(lift), self._solid(lift)
        if a > 0.004 and sy > 0:
            rgb[PAD - up:PAD - up + sy] = img[:sy]
            alpha[PAD - up:PAD - up + sy] = self.shape[:sy] * a
        return rgb, alpha

    def _head(self, seam):
        return -3.0 + seam * (self.W + 6.0)

    @staticmethod
    def _solid(lift):
        """How solid the torn-off top is as it is taken away (`lift` 0..1)."""
        return 1.0 - float(smoothstep(0.55, 1.0, lift))

    @staticmethod
    def _up(lift):
        return 2 * int(round(lift * PAD / 2))               # whole cells, so line art moves with the picture

    def draw(self, cv, x, y, t, seam=0.0, relax=0.0, lift=0.0, fade=1.0):
        rgb, alpha = self.render(t, seam, relax, lift)
        if fade < 1.0:
            alpha = alpha * max(0.0, fade)
        mode, W, rows, pad = self.mode, self.W, self.rows, PAD // 2
        x, y = int(x), int(y) - pad
        sx0, sy0, dx0, dy0 = max(0, -x), max(0, -y), max(0, x), max(0, y)
        w, h = min(W - sx0, cv.w - dx0), min(rows + pad - sy0, cv.h - dy0)
        if w <= 0 or h <= 0:
            return
        src = (slice(2 * sy0, 2 * (sy0 + h)), slice(sx0, sx0 + w))
        sub, a = rgb[src], alpha[src]
        ch, fg, bg = (arr[dy0:dy0 + h, dx0:dx0 + w] for arr in (cv.ch, cv.fg, cv.bg))
        at, ab = a[0::2, :, None], a[1::2, :, None]
        if mode == "blocks":
            top = np.where((ch == "▀")[..., None], fg, bg) * (1 - at) + sub[0::2] * at
            bot = bg * (1 - ab) + sub[1::2] * ab
            hit = (a[0::2] + a[1::2]) > 0.02
            ch[hit] = np.where(np.abs(top - bot).max(-1) < 0.012, " ", "▀")[hit]
            fg[hit], bg[hit] = top[hit], bot[hit]
        else:
            # ASCII: the picture becomes the cells' background, the glyphs are the line art alone
            # (so the highlights travel as colour, and no glyph flickers as they do)
            ac = (at + ab) * 0.5
            col = (sub[0::2] * at + sub[1::2] * ab) / np.maximum(at + ab, 1e-4)
            g, gf = self._glyphs(seam, lift)
            g, gf = g[sy0:sy0 + h, sx0:sx0 + w], gf[sy0:sy0 + h, sx0:sx0 + w]
            solid = ac[..., 0] > 0.5
            ch[solid] = g[solid]
            new = bg * (1 - ac) + col * ac
            fg[solid] = (gf * ac + new * (1 - ac))[solid]
            bg[:] = new
        # the label, written over the panel
        top, n = self.label
        yy = y + pad + top + max(0, (n - len(self.lines)) // 2)
        for i, s in enumerate(self.lines[:n] if fade > 0.02 else ()):
            s = s if len(s) <= W - 8 else s[:max(0, W - 9)] + "…"
            cv.text(x + (W - len(s)) // 2, yy + i, s, self.ink if i == 0 else self.dim, None, alpha=fade)

    def _glyphs(self, seam, lift):
        """The line art with the opening applied: (glyphs, colours) of (PAD / 2 + rows, W) cells."""
        W, rows, pad, sr = self.W, self.rows, PAD // 2, self.seam_y // 2
        g = np.full((pad + rows, W), " ", "<U1")
        gf = np.zeros((pad + rows, W, 3), np.float32)
        up = self._up(lift) // 2
        g[pad + sr:], gf[pad + sr:] = self.gl[sr:], self.gfg[sr:]
        if lift < 1.0 and sr > 0:
            g[pad - up:pad - up + sr], gf[pad - up:pad - up + sr] = self.gl[:sr], self.gfg[:sr] * self._solid(lift)
        if seam > 0:
            r = pad + (sr if self.kind == "foil" else max(0, sr - 1 if self.kind == "box" else sr))
            xh = int(self._head(seam))
            if 0 <= r < pad + rows and xh > 0:
                if self.kind == "foil":
                    g[r, :xh] = "─"
                gf[r, :xh] = WARM * (0.5 + 0.4 * np.exp(-(xh - np.arange(min(xh, W))) / (W * 0.16)))[:, None]
        return g, gf
