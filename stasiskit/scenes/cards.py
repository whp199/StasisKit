# SPDX-License-Identifier: AGPL-3.0-or-later
"""ARCANE ARCHIVE - packs of trading cards, opened slowly at a quiet table at night.

The cards are real Magic: The Gathering cards from Scryfall (see
stasiskit/scryfall.py): booster packs from notable sets, dealt with the
composition of their era, alternating with "vault" hands of famous cards.
Each card is drawn as text - name, mana cost as coloured pips, type line,
rules and flavour text, collector line - around its real art, which is shown
untinted and unstretched, with the artist and Wizards' copyright line on the
card.  The crew's own original cards (procedural art; add yours in
~/.config/stasiskit/cards/) are a source of their own, and what is opened while
no Magic pack is to be had: offline with an empty cache, or still downloading.

Opening a pack is a ceremony, and the ceremony is the view.  A sealed pack
slides in under the lamp - a foil pouch of our own plain design for a booster,
an archival box for a vault hand, a paper band round the crew's cards.  Its
seam parts from one side to the other, the wrapper slides off a face-down
stack, and the stack is set down at the side of the table.  Then, card by
card: the top card comes up to the eye, turns over (its art box empty and its
words hidden while it turns: neither is ever squeezed), its words come up and
its art arrives, the card rests - twenty seconds for a common, longer for the
rare the pack ends on, which comes after a pause and in warmer light - and
glides aside onto a spread of miniatures (card shapes with names, the top one
with its type line and its words: text only, never art nor a box for it).
When the stack is gone the spread becomes a list, titled with the set and
year, its rare picked out; then the cards are pushed together and slide away,
and the next pack arrives.

How it fits together, for whoever builds on it:

  sources   `variants` are the sources of cards; set_variant() picks one.
            v / V (next_variant) go on to the next / back to the previous card.
  decks     a _Deck is one pack: a scryfall.Pack, or some of the originals.
            The last three are remembered, so V can cross a pack boundary.
  script    cards_script.Script writes a pack's ceremony down as steps on a
            time axis.  The scene's whole state is its place on that axis,
            `pos`: update() adds dt to it, a key press makes it hurry (or run
            backwards) to the card asked for, and draw_chars() draws what the
            script says is happening at `pos`.  So nothing can jump, and any
            moment of the ceremony can be visited (see goto()).
  table     cards_table has the props: table top, shadows, the card back, the
            wrappers.  draw_chars() lists what is on the table, bottom first,
            casts each thing's shadow into the lamp-lit picture of the table,
            turns that into cells, and lets each thing paint itself on top.
  faces     _plan() lays a card out (three layouts: portrait, art-at-the-side
            for sagas, landscape for short screens), _build() draws it once
            into a small Canvas (and once more without its art and words: what
            comes round as it turns), and _face() copies that every frame and
            adds what moves: procedural art, the foil shimmer (never on real
            art), how far its words have come up and how much of the art has
            arrived.  ASCII real art: see _blit_art().
  layout    _layout(): the card keeps the middle at the size phase 1 gave it.
            A wide screen has the stack on its left and the spread on its
            right; a tall one has them above and below; a small one has only
            the card, turning in place, its back naming each new pack.
  sound     every thing that is seen to happen is told to the audio engine
            (emit("card", layer="ambience", kind=...): tear, crinkle, slide,
            flip, place, riffle, shimmer), once, at the moment it happens.
  network   only scryfall.Library's worker thread uses the network, and only
            while this view is on screen with a source of Magic cards: on_exit()
            pauses it (a pack half made is dropped), on_enter() resumes it, and
            the crew's originals give it no kinds to fetch.  This file asks it
            for a ready pack (next_pack(), never blocking) and reads decoded art
            (load_art(), warmed in the background beforehand).  Whatever it says
            (its status) is cleaned again before it is drawn.
  overlays  keep_clear() names the card face whose real art is on screen, so
            that the app's overlays (the companion) leave its artist and
            copyright line visible; such a face never uses the first or last
            row, where the HUD's bars are drawn.

Hooks for reviewers (the sheet tool's --hook; `sc` is the scene):
  sc.goto("tear")       jump to a step of the ceremony: sealed, tear, unwrap,
                        stack, lift, flip, reveal, card, rare, aside, summary,
                        gather ... (see goto(); card=7 picks the card, frac=0.3
                        how far into the step)
  sc.show("saga")       put one cached card on show: part of a name, or a kind
                        (saga, planeswalker, transform, split, adventure, land,
                        hybrid, phyrexian, snow, foil)
  sc.next_variant(1)    the v key (-1: V); several in a row deal past cards
  sc.set_variant(3)     the source: 0 boosters + vault, 1 boosters, 2 vault,
                        3 the crew's originals
  sc.prepare(20)        wait for a pack of real cards before the first frame

Magic: The Gathering and its card art are (c) Wizards of the Coast; this view is
unofficial fan content and never mixes the originals into a Magic pack.  The
wrappers and the card back are StasisKit's own designs and imitate nothing.
"""

import math
import os
import re
import tomllib
import types
import weakref

import numpy as np

from . import cards_table as T
from .base import Scene
from .cards_script import QUIET, Script
from .. import scryfall
from ..canvas import Canvas
from ..scryfall import clean as _clean
from ..util import hexrgb, periodic_noise, hash01, smoothstep

DATA = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "cards.toml")

FRAMES = {   # border colour, body tint
    "W": ("#e8dcb0", (0.10, 0.09, 0.065)),
    "U": ("#5fa8ff", (0.03, 0.06, 0.12)),
    "B": ("#b48cff", (0.07, 0.04, 0.09)),
    "R": ("#ff7a52", (0.12, 0.045, 0.03)),
    "G": ("#6fdc7a", (0.03, 0.09, 0.045)),
    "M": ("#ffd36e", (0.11, 0.09, 0.03)),
    "A": ("#b8c4d0", (0.07, 0.08, 0.09)),
    "L": ("#c8a070", (0.09, 0.07, 0.04)),
}
MANA = {"W": (1.0, 0.95, 0.78), "U": (0.35, 0.65, 1.0), "B": (0.62, 0.48, 0.78), "R": (1.0, 0.42, 0.3),
        "G": (0.4, 0.86, 0.45), "C": (0.75, 0.75, 0.8), "S": (0.8, 0.93, 1.0)}
RARITY = {"common": ((0.55, 0.55, 0.58), 0.12), "uncommon": ((0.78, 0.86, 0.95), 0.2),      # set-marker colour,
          "rare": ((1.0, 0.82, 0.4), 0.32), "mythic": ((1.0, 0.5, 0.22), 0.5),              # foil sheen
          "special": ((0.78, 0.58, 1.0), 0.4), "bonus": ((1.0, 0.62, 0.85), 0.5)}
TEXT = (0.92, 0.9, 0.86)
WARM = np.array([1.0, 0.71, 0.36], np.float32)      # the light round the pack's prize: lamp gold
_LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
# ASCII real art (see Cards._blit_art): glyphs by the amount of detail, the share of a cell each one
# inks (measured in Hack; Noto Sans Mono is a little lighter), and how much lighter the ink is
ART_RAMP = np.array(list(" .:-=+*"))
ART_INK = np.array([0.0, 0.03, 0.058, 0.041, 0.106, 0.102, 0.10], np.float32)
ART_FG = 1.4
PLATE = (0.22, 0.22, 0.25)          # the grey disc behind generic mana numbers
# the sources of cards, in the order of `Cards.variants`: the Magic pack kinds each one deals
SOURCES = (("booster", "vault"), ("booster",), ("vault",), ())


def _card(c):
    """Normalise one card table: every displayed field becomes a clean str."""
    out = {k: _clean(str(c[k])) for k in ("name", "type", "cost", "pt", "color", "rarity", "art") if k in c}
    for k in ("text", "flavor"):
        if k in c:
            v = c[k]
            out[k] = _clean("\n".join(map(str, v)) if isinstance(v, list) else str(v), keep_nl=True)
    return out


def load_cards():
    cards = []
    paths = [DATA]
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    ud = os.path.join(base, "stasiskit", "cards")
    if os.path.isdir(ud):
        paths += [os.path.join(ud, f) for f in sorted(os.listdir(ud)) if f.endswith(".toml")]
    for p in paths:
        try:
            with open(p, "rb") as f:
                data = tomllib.load(f).get("card", [])
        except (OSError, ValueError, RecursionError):   # unreadable, not UTF-8, not valid TOML, nested too deep
            continue
        if isinstance(data, dict):          # a single [card] table instead of [[card]]
            data = [data]
        if isinstance(data, list):
            cards += [_card(c) for c in data if isinstance(c, dict)]
    return cards or [{"name": "Blank Card", "type": "Artifact", "color": "A", "art": "space"}]


# =============================================================================
# procedural card art: f(H, W, t, cache, rng) -> (H, W, 3)
# =============================================================================
def _grid(H, W, c):
    if c.get("_g") is None:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        c["_g"] = (yy / max(1, H - 1), xx / max(1, W - 1))
    return c["_g"]


def _grad(y, top, bot):
    top, bot = np.array(top, np.float32), np.array(bot, np.float32)
    return top * (1 - y[..., None]) + bot * y[..., None]


def _stars(img, c, rng, t, n, ymax=1.0, key="_s"):
    H, W = img.shape[:2]
    if key not in c:
        c[key] = (rng.integers(0, W, n), rng.integers(0, max(1, int(H * ymax)), n), rng.uniform(0, 6.28, n),
                  rng.uniform(0.3, 1.0, n))
    sx, sy, ph, b = c[key]
    img[sy, sx] += ((0.5 + 0.5 * np.sin(t * 1.3 + ph)) * b * 0.8)[:, None]


def _disc(y, x, cy, cx, r, aspect=1.0):
    return np.hypot((x - cx) * aspect, y - cy) < r


def art_pod(H, W, t, c, rng):
    y, x = _grid(H, W, c)
    asp = W / H
    img = _grad(y, (0.03, 0.05, 0.08), (0.01, 0.015, 0.03))
    d = np.hypot((x - 0.5) / 0.42, (y - 0.55) / 0.3)
    glass = d < 1.0
    glow = np.clip(1 - d, 0, 1) ** 0.7
    img = np.where(glass[..., None], np.array([0.08, 0.35, 0.42]) * glow[..., None] + 0.05, img)
    body = (np.hypot((x - 0.55) / 0.26, (y - 0.6) / 0.08) < 1) | (np.hypot((x - 0.27) / 0.06, (y - 0.56) / 0.12) < 1)
    img = np.where((body & glass)[..., None], img * 0.35 + np.array([0.02, 0.06, 0.08]), img)
    ring = np.abs(d - 1.0) < 0.07
    img = np.where(ring[..., None], np.array([0.35, 0.38, 0.42]) * (0.7 + 0.3 * (1 - y[..., None])), img)
    mist = (0.5 + 0.5 * np.sin(x * 9 + t * 0.6 + np.sin(y * 7 + t * 0.3))) * glass * 0.08
    img = img + mist[..., None] * np.array([0.6, 0.9, 1.0])
    for i, lx in enumerate((0.38, 0.46, 0.54, 0.62)):
        on = float(smoothstep(-0.4, 0.4, math.sin(t * 1.5 + i * 1.3)))     # status lights: eased, never a blink
        yy, xx = int(0.9 * H), int(lx * W)
        if yy < H:
            img[yy, xx] = np.array((0.1, 0.25, 0.15)) + np.array((0.2, 0.75, 0.35)) * on
    return img


def art_jelly(H, W, t, c, rng):
    y, x = _grid(H, W, c)
    img = _grad(y, (0.02, 0.1, 0.18), (0.0, 0.01, 0.04))
    for i, (cx, cy, s, col) in enumerate(((0.38, 0.38, 0.2, (0.3, 0.9, 1.0)), (0.72, 0.6, 0.12, (1.0, 0.45, 0.85)))):
        p = math.sin(t * 2.0 + i * 2) * 0.5 + 0.5
        cy = (cy - 0.05 * math.sin(t * 0.3 + i)) % 1.2
        a, b = s * (1 - 0.12 * p), s * 0.9
        u, v = (x - cx) * (W / H) / a, (y - cy) / b
        r = np.sqrt(u * u + v * v)
        bell = (r < 1) & (v < 0.15)
        inten = np.where(bell, 0.25 + 0.75 * np.exp(-((1 - r) / 0.18) ** 2), 0)
        img = img + inten[..., None] * np.array(col) * 0.8
        for k in range(6):
            tx = cx + (k / 5 - 0.5) * a * 1.6 * H / W
            ty = np.linspace(cy + b * 0.15, cy + b * 2.6, 40)
            txs = tx + np.sin(ty * 18 - t * 2 + k) * 0.015
            yi, xi = (ty * (H - 1)).astype(int), (txs * (W - 1)).astype(int)
            ok = (yi >= 0) & (yi < H) & (xi >= 0) & (xi < W)
            img[yi[ok], xi[ok]] += np.array(col) * 0.35 * np.linspace(1, 0.1, 40)[ok, None]
    return img


def art_space(H, W, t, c, rng):
    y, x = _grid(H, W, c)
    if "neb" not in c:
        c["neb"] = periodic_noise(H, W * 2, beta=3.0, seed=int(rng.integers(1 << 30)))
    f = t * 0.8                                     # the nebula drifts: between whole pixels, blended
    off, k = int(f) % (W * 2), f - int(f)
    n = np.roll(c["neb"], -off, axis=1)[:, :W] * (1 - k) + np.roll(c["neb"], -off - 1, axis=1)[:, :W] * k
    img = (_grad(y, (0.0, 0.0, 0.02), (0.02, 0.01, 0.06))
           + (np.clip(n - 0.45, 0, 1) ** 1.5)[..., None] * np.array([0.7, 0.25, 0.8]))
    _stars(img, c, rng, t, W * H // 40)
    asp = W / H
    cx, cy, R = 0.62, 0.55, 0.28
    dx, dy = (x - cx) * asp, y - cy
    r = np.hypot(dx, dy)
    planet = r < R
    nz = np.sqrt(np.clip(R * R - r * r, 0, None)) / R
    lit = np.clip((-dx * 0.7 - dy * 0.5) / R + nz * 0.6, 0, 1)
    bands = 0.8 + 0.2 * np.sin(dy / R * 14 + np.sin(dx / R * 3 + t * 0.2))
    pc = np.array([0.95, 0.75, 0.5]) * (lit * bands)[..., None]
    ring = np.abs(np.hypot(dx / 1.9, dy / 0.45) - R * 0.95) < 0.03
    front = ring & (dy > 0)
    img = np.where((ring & ~planet)[..., None], np.array([0.8, 0.7, 0.55]) * 0.8, img)
    img = np.where(planet[..., None], pc, img)
    img = np.where(front[..., None], np.array([0.85, 0.75, 0.6]), img)
    return img


def art_forest(H, W, t, c, rng):
    y, x = _grid(H, W, c)
    img = _grad(y, (0.02, 0.03, 0.1), (0.05, 0.18, 0.22))
    _stars(img, c, rng, t, W * H // 60, 0.5)
    m = _disc(y, x, 0.22, 0.75, 0.1, W / H)
    img = img + np.exp(-np.hypot((x - 0.75) * W / H, y - 0.22) / 0.12)[..., None] * np.array([0.25, 0.25, 0.2])
    img = np.where(m[..., None], np.array([0.95, 0.95, 0.85]), img)
    hill = 0.62 + 0.06 * np.sin(x * 7 + 1)
    img = np.where((y > hill)[..., None], np.array([0.03, 0.08, 0.1]), img)
    saw = 0.72 - 0.14 * np.abs(((x * 9) % 1.0) - 0.5) * 2 + 0.05 * np.sin(x * 23)
    img = np.where((y > saw)[..., None], np.array([0.01, 0.03, 0.02]), img)
    if "ff" not in c:
        c["ff"] = rng.uniform(0, 1, (18, 2)) * np.array([1, 0.4]) + np.array([0, 0.55]), rng.uniform(0, 6.28, 18)
    pos, ph = c["ff"]
    for (fx, fy), p in zip(pos, ph):
        b = max(0.0, math.sin(t * 1.7 + p))
        xi = int(((fx + 0.02 * math.sin(t * 0.4 + p)) % 1) * (W - 1))
        yi = int((fy + 0.03 * math.sin(t * 0.3 + p * 2)) * (H - 1))
        if 0 <= yi < H:
            img[yi, xi] += np.array([0.8, 1.0, 0.3]) * b
    return img


def art_fire(H, W, t, c, rng):
    y, x = _grid(H, W, c)
    if "n" not in c:
        c["n"] = periodic_noise(H * 2, W, beta=2.2, seed=int(rng.integers(1 << 30)))
    n = c["n"]
    f = t * 22                                      # the flames rise: between whole pixels, blended
    off, k = int(f) % (H * 2), f - int(f)
    nn = np.roll(n, off, axis=0)[:H] * (1 - k) + np.roll(n, off + 1, axis=0)[:H] * k
    shape = np.clip(y * 1.25 - 0.1, 0, 1) * np.clip(1 - np.abs(x - 0.5) * 2.1 + (y - 0.5) * 0.9, 0, 1)
    v = np.clip(nn * 1.7 * shape - 0.22 + shape * 0.35, 0, 1)
    pal = np.array([[0, 0, 0], [0.4, 0.02, 0.02], [0.9, 0.25, 0.02], [1.0, 0.6, 0.1], [1.0, 0.95, 0.6], [1, 1, 1]],
                   np.float32)
    k = v * (len(pal) - 1.001)
    i0 = k.astype(int)
    f = (k - i0)[..., None]
    return pal[i0] * (1 - f) + pal[np.minimum(i0 + 1, len(pal) - 1)] * f + np.array([0.03, 0.01, 0.01])


def art_tower(H, W, t, c, rng):
    y, x = _grid(H, W, c)
    img = _grad(y, (0.12, 0.05, 0.22), (0.85, 0.45, 0.3))
    _stars(img, c, rng, t, W * H // 70, 0.35)
    moon = np.hypot((x - 0.5) * W / H, y - 0.42)
    img = img + np.exp(-moon / 0.2)[..., None] * np.array([0.25, 0.2, 0.25])
    img = np.where((moon < 0.24)[..., None], np.array([0.98, 0.9, 0.85]) - (y[..., None] - 0.3) * 0.2, img)
    body = (np.abs(x - 0.5) < 0.07 + y * 0.03) & (y > 0.3)
    roof = (y > 0.12) & (y <= 0.3) & (np.abs(x - 0.5) < (y - 0.12) * 0.55)
    ground = y > 0.85 + 0.03 * np.sin(x * 9)
    sil = body | roof | ground
    img = np.where(sil[..., None], np.array([0.04, 0.02, 0.06]), img)
    win = (np.abs(x - 0.5) < 0.018) & (np.abs(y - 0.42) < 0.035)
    flick = 0.8 + 0.2 * math.sin(t * 7) * math.sin(t * 2.3)
    img = np.where(win[..., None], np.array([1.0, 0.8, 0.35]) * flick, img)
    return img


def art_vortex(H, W, t, c, rng):
    y, x = _grid(H, W, c)
    dx, dy = (x - 0.5) * W / H, y - 0.5
    r = np.hypot(dx, dy) + 1e-3
    a = np.arctan2(dy, dx)
    sw = np.sin(a * 3 + np.log(r) * 7 - t * 1.2)
    v = (0.5 + 0.5 * sw) * np.clip(r * 2.2, 0, 1) * np.exp(-r * 1.2)
    img = v[..., None] * np.array([0.55, 0.2, 0.75]) + (v ** 3)[..., None] * np.array([0.6, 0.5, 0.9])
    ringv = np.exp(-((r - 0.12) / 0.02) ** 2)
    img = img + ringv[..., None] * np.array([1.0, 0.75, 0.9]) * (0.8 + 0.2 * np.sin(a * 2 + t * 3))[..., None]
    img = np.where((r < 0.1)[..., None], 0.0, img)
    return img


def art_island(H, W, t, c, rng):
    y, x = _grid(H, W, c)
    hz = 0.58
    img = _grad(np.clip(y / hz, 0, 1), (0.25, 0.12, 0.35), (1.0, 0.6, 0.35))
    sun = np.hypot((x - 0.5) * W / H, y - hz + 0.02)
    img = img + np.exp(-sun / 0.12)[..., None] * np.array([0.4, 0.25, 0.1])
    img = np.where(((sun < 0.13) & (y < hz))[..., None], np.array([1.0, 0.9, 0.6]), img)
    sea = y >= hz
    depth = (y - hz) / (1 - hz)
    shim = 0.5 + 0.5 * np.sin(depth * 60 / (depth + 0.15) - t * 2 + np.sin(x * 20) * 0.5)
    col = _grad(np.clip(depth, 0, 1), (0.5, 0.3, 0.35), (0.05, 0.08, 0.2))
    path = np.exp(-((x - 0.5) / (0.05 + depth * 0.12)) ** 2) * shim
    col = col + path[..., None] * np.array([1.0, 0.75, 0.4]) * 0.7
    img = np.where(sea[..., None], col, img)
    isl = (y > hz - 0.1 * np.exp(-((x - 0.18) / 0.08) ** 2)) & (y < hz + 0.01) & (x < 0.35)
    img = np.where(isl[..., None], np.array([0.08, 0.04, 0.08]), img)
    return img


def art_crystal(H, W, t, c, rng):
    y, x = _grid(H, W, c)
    img = _grad(y, (0.04, 0.02, 0.08), (0.08, 0.03, 0.12))
    if "cr" not in c:
        c["cr"] = [(rng.uniform(0.15, 0.85), rng.uniform(0.3, 0.75), rng.uniform(0.05, 0.11), rng.uniform(-0.35, 0.35))
                   for _ in range(6)]
    for cx, top, wd, tilt in sorted(c["cr"], key=lambda q: -q[1]):
        u = (x - cx) - (y - 1.0) * tilt * 0.3
        half = wd * np.clip((y - top) / 0.12, 0, 1)
        inside = (np.abs(u) < half) & (y > top)
        facet = np.where(u < 0, 0.55, 1.0) * (0.6 + 0.4 * (1 - (y - top)))
        glow = 0.85 + 0.15 * math.sin(t * 1.2 + cx * 10)
        col = np.array([0.45, 0.75, 1.0]) * facet[..., None] * glow
        img = np.where(inside[..., None], col, img)
        img = img + np.exp(-np.abs(u) / 0.05)[..., None] * (y > top)[..., None] * np.array([0.05, 0.08, 0.15])
    _stars(img, c, rng, t * 3, 25)
    return img


def art_pool(H, W, t, c, rng):
    y, x = _grid(H, W, c)
    dx, dy = x - 0.5, y - 0.45
    side = np.abs(dx) > np.abs(dy) * 1.3
    z = np.where(side, 0.25 / (np.abs(dx) + 1e-3), 0.18 / (np.abs(dy) + 1e-3))
    u = np.where(side, dy * z, dx * z)
    gl = (np.abs((z * 2) % 1 - 0.5) > 0.44) | (np.abs((u * 3) % 1 - 0.5) > 0.44)
    tile = np.where(gl[..., None], np.array([0.62, 0.72, 0.74]), np.array([0.86, 0.94, 0.95]))
    floor = (~side) & (dy > 0)
    water = floor & (np.abs(u) < 0.9)
    a = np.sin(u * 6 + t) + np.sin(z * 5 - t * 0.8) + np.sin((u + z) * 4 + t * 0.6)
    caus = (1 - np.abs(np.sin(a))) ** 6
    wcol = np.array([0.25, 0.72, 0.8]) + caus[..., None] * 0.35
    img = np.where(water[..., None], wcol, tile)
    ceil = (~side) & (dy < 0)
    lamp = ceil & ((np.floor(z * 1.5) % 2) == 0) & (np.abs(u) < 0.25)
    img = np.where(lamp[..., None], np.array([1.0, 1.0, 0.95]), img)
    fog = np.clip(1 - np.exp(-z * 0.25), 0, 1)
    return img * (1 - fog[..., None]) + np.array([0.85, 0.92, 0.93]) * fog[..., None]


def art_bloom(H, W, t, c, rng):
    y, x = _grid(H, W, c)
    img = _grad(y, (0.04, 0.03, 0.06), (0.02, 0.05, 0.03))
    img = img + np.exp(-np.hypot((x - 0.5) * W / H, y - 0.3) / 0.35)[..., None] * np.array([0.12, 0.05, 0.1])
    trunk = (np.abs(x - 0.5 - 0.03 * np.sin(y * 6)) < 0.02 + (y - 0.4) * 0.03) & (y > 0.4)
    img = np.where(trunk[..., None], np.array([0.25, 0.15, 0.1]), img)
    if "pts" not in c:
        r = np.sqrt(rng.uniform(0, 1, 260)) * 0.32
        a = rng.uniform(0, 6.28, 260)
        c["pts"] = (0.5 + np.cos(a) * r * H / W * 1.4, 0.38 + np.sin(a) * r * 0.75, rng.uniform(0.7, 1.0, 260))
    px, py, b = c["pts"]
    sway = 0.01 * math.sin(t * 0.8)
    xi = np.clip(((px + sway * (0.6 - py)) * (W - 1)).astype(int), 0, W - 1)
    yi = np.clip((py * (H - 1)).astype(int), 0, H - 1)
    img[yi, xi] = np.array([1.0, 0.7, 0.85]) * b[:, None]
    for k in range(5):
        fy = ((t * 0.05 + k * 0.21) % 1.0)
        fx = 0.3 + 0.4 * ((k * 0.37 + math.sin(t * 0.5 + k)) % 1.0)
        img[min(H - 1, int(fy * H)), int(fx * (W - 1))] = (1.0, 0.75, 0.9)
    ground = y > 0.92
    return np.where(ground[..., None], np.array([0.05, 0.08, 0.04]), img)


def art_comet(H, W, t, c, rng):
    y, x = _grid(H, W, c)
    img = _grad(y, (0.01, 0.01, 0.05), (0.06, 0.04, 0.14))
    _stars(img, c, rng, t, W * H // 45, 0.8)
    ph = (t * 0.03) % 1.0
    cx, cy = 0.15 + 0.7 * ph, 0.2 + 0.25 * ph
    dx, dy = (x - cx) * W / H, y - cy
    along = -(dx * 0.94 + dy * 0.34)
    perp = -dx * 0.34 + dy * 0.94
    tail = np.exp(-(perp / (0.01 + along * 0.08)) ** 2) * np.exp(-along / 0.5) * (along > 0)
    img = img + tail[..., None] * np.array([0.5, 0.8, 1.0]) * 0.9
    head = np.exp(-np.hypot(dx, dy) / 0.025)
    img = img + head[..., None] * np.array([1.0, 1.0, 0.9])
    mtn = y > 0.78 + 0.1 * np.abs(np.sin(x * 5.5 + 0.7)) * np.cos(x * 2)
    return np.where(mtn[..., None], np.array([0.02, 0.02, 0.04]), img)


def art_engine(H, W, t, c, rng):
    y, x = _grid(H, W, c)
    dx, dy = (x - 0.5) * W / H, y - 0.5
    r = np.hypot(dx, dy)
    img = np.zeros((H, W, 3), np.float32) + np.array([0.04, 0.04, 0.05])
    grid = (np.abs((x * 12) % 1 - 0.5) > 0.47) | (np.abs((y * 8) % 1 - 0.5) > 0.46)
    img = np.where(grid[..., None], np.array([0.08, 0.09, 0.11]), img)
    for k in range(4):
        rr = ((t * 0.12 + k / 4) % 1.0) * 0.7
        img = img + np.exp(-((r - rr) / 0.02) ** 2)[..., None] * np.array([1.0, 0.55, 0.2]) * (1 - rr / 0.7)
    core = np.exp(-r / (0.08 + 0.01 * math.sin(t * 6.0)))
    img = img + core[..., None] * np.array([1.0, 0.8, 0.5]) * 1.3
    return img


def art_aurora(H, W, t, c, rng):
    y, x = _grid(H, W, c)
    img = _grad(y, (0.0, 0.02, 0.06), (0.02, 0.06, 0.12))
    _stars(img, c, rng, t, W * H // 55, 0.6)
    for k, col in enumerate(((0.2, 1.0, 0.6), (0.3, 0.8, 1.0), (0.7, 0.4, 1.0))):
        yc = 0.3 + 0.06 * k + 0.07 * np.sin(x * (5 + k) + t * (0.3 + 0.1 * k) + k)
        streak = 0.6 + 0.4 * np.sin(x * 70 + np.sin(x * 9 + t) * 3)
        band = np.exp(-((y - yc) / 0.09) ** 2) * (y < yc + 0.08) + np.exp(-((y - yc) / 0.25) ** 2) * 0.3 * (y < yc)
        img = img + (band * streak)[..., None] * np.array(col) * 0.45
    mtn = y > 0.7 + 0.12 * np.abs(np.sin(x * 4.0 + 0.3))
    snow = np.clip(1 - (y - 0.7) * 4, 0, 1)
    img = np.where(mtn[..., None], np.array([0.6, 0.7, 0.85]) * snow[..., None] * 0.5 + 0.03, img)
    return img


ARTS = {"pod": art_pod, "jelly": art_jelly, "space": art_space, "forest": art_forest, "fire": art_fire,
        "tower": art_tower, "vortex": art_vortex, "island": art_island, "crystal": art_crystal, "pool": art_pool,
        "bloom": art_bloom, "comet": art_comet, "engine": art_engine, "aurora": art_aurora}


# =============================================================================
# card text as coloured cells: [(char, fg or None, bg or None), ...]
# =============================================================================
_SYM = re.compile(r"\{([^{} ]{1,5})\}")
_LOYAL = re.compile(r"[+−-]?(?:\d+|X):")                # a planeswalker ability's loyalty cost
_CHAPTER = re.compile(r"(?:[IVX]+(?:, )?)+ —")          # a saga chapter
DIM = (0.56, 0.55, 0.54)
FLAVOR = (0.62, 0.6, 0.58)
RULE = [("─", (0.34, 0.33, 0.32), None)] * 9            # the bar between rules and flavour text


def _pip(sym):
    """One cost symbol as cells: a coloured disc for coloured mana, a number on a grey plate
    for generic, a split block for hybrid, phi for Phyrexian, an asterisk for snow."""
    parts = sym.split("/")
    cols = [MANA[p] for p in parts if p in MANA and p not in ("C", "S")]
    if sym == "//":
        return [("/", DIM, None)] * 2
    if "P" in parts and cols:                               # Phyrexian: payable with life
        return [("φ", cols[0], tuple(v * 0.4 for v in cols[1]) if len(cols) > 1 else None)]
    if len(parts) == 2 and len(cols) == 2:                  # hybrid: either colour
        return [("▌", cols[0], cols[1])]
    if len(parts) == 2 and len(cols) == 1:                  # {2/W}: two generic or one coloured
        return [(parts[0][:1], (0.06, 0.06, 0.07), cols[0])]
    if sym in ("W", "U", "B", "R", "G"):
        return [("●", MANA[sym], None)]
    if sym in ("C", "S"):
        return [("◆" if sym == "C" else "*", MANA[sym], None)]
    # generic numbers in full, anything else by its initial: X, T (tap), Q (untap), E (energy)...
    return [(c, (0.88, 0.88, 0.9), PLATE) for c in (sym[:4] if sym.isdigit() else sym[:1])]


def _cells(text, fg=TEXT):
    """A paragraph of rules text as cells: {symbols} become pips, (reminder text) is dimmer."""
    out, depth, pos = [], 0, 0
    for m in list(_SYM.finditer(text)) + [None]:
        for c in text[pos:m.start() if m else len(text)]:
            depth += c == "("
            out.append((c, DIM if depth > 0 else fg, None))
            depth -= c == ")" and depth > 0
        if m:
            k = 0.7 if depth > 0 else 1.0
            out += [(g, tuple(v * k for v in f), b) for g, f, b in _pip(m[1].upper())]
            pos = m.end()
    return out


def _wrap(cells, width):
    """Greedy word wrap of a cell list into lines at most `width` cells long."""
    width = max(1, int(width))
    lines, line, word = [], [], []
    for c in cells + [(" ", None, None)]:
        if c[0] != " ":
            word.append(c)
            continue
        if line and len(line) + 1 + len(word) > width:
            lines.append(line)
            line = []
        if line and word:
            line.append((" ", None, None))
        line += word
        word = []
        while len(line) > width:                            # a word longer than the line
            lines.append(line[:width])
            line = line[width:]
    return lines + [line] if line or not lines else lines


def _rules(card, width, accent):
    """The rules text of a card (every half that shares its face, and a one-line hint of what
    is printed on its back) as paragraphs, each a list of wrapped lines."""
    paras = []

    def add(text):
        for p in (p.strip() for p in text.split("\n")):
            if p:
                cells = _cells(p)
                m = _LOYAL.match(p) or _CHAPTER.match(p)
                if m:                                       # a cost or chapter number: pick it out
                    cells[:m.end()] = [(c, accent, b) for c, _, b in cells[:m.end()]]
                paras.append(_wrap(cells, width))

    add(card.get("text", ""))
    for f in card.get("faces", ()):
        if f["side"] == "half":                             # split card, adventure, flip half
            head = ([(c, accent, None) for c in f["name"] + " "] + [x for s in f["cost"] for x in _pip(s)]
                    + [(c, DIM, None) for c in "  " + " · ".join(x for x in (f["type"], f["pt"]) if x)])
            paras.append(_wrap(head, width))
            add(f["text"])
        else:                                               # the other side of a double-faced card
            back = " · ".join(x for x in (f["name"], f["type"], f["pt"] or f["loyalty"]) if x)
            paras.append(_wrap([(c, DIM, None) for c in "// " + back], width))
    return paras


def _compose(paras, flavor, level):
    """All text lines at a spacing level: 3 = two blank lines between paragraphs and a bar with
    air around it above the flavour text (for a box with room to spare), 2 = one blank line
    and the bar, 1 = only a blank line above the flavour text, 0 = rules alone, tight."""
    lines = []
    for i, p in enumerate(paras):
        lines += ([[]] * (level - 1) if i and level >= 2 else []) + p
    if flavor and level:
        lines += ([[]] * (level == 3) + [RULE if level >= 2 else []] + [[]] * (level == 3) if lines else []) + flavor
    return lines


def _put(cv, x, y, cells, fg=TEXT):
    """Draw a list of cells at (x, y), clipped to the canvas."""
    if not (0 <= y < cv.h):
        return
    for i, (c, f, b) in enumerate(cells):
        if 0 <= x + i < cv.w:
            cv.ch[y, x + i] = c
            cv.fg[y, x + i] = fg if f is None else f
            if b is not None:
                cv.bg[y, x + i] = b


def _fit(s, n):
    """`s` cut to n cells, ending in an ellipsis if anything was lost."""
    return s if len(s) <= n else (s[:max(0, n - 1)] + "…")[:max(0, n)]


class _Deck:
    """A run of cards opened as one pack: a Magic pack (`pack` is the scryfall.Pack) or some of
    the crew's originals (`pack` None; `stopgap` when they only fill in for Magic cards)."""

    def __init__(self, cards, pack=None, stopgap=False):
        self.cards, self.pack, self.stopgap = cards, pack, stopgap
        self.seen = 0               # how far into the deck the viewer has been
        self.pinned = False         # put up by show(): stays whatever the source is
        self.deal = frozenset()     # cards being passed over: dealt straight onto the spread
        self.serial = 0             # given by the scene: tells this deck's cached pictures apart
        self.look = 0               # ...and the seed of its wrapper's look
        self.shimmered = False      # the prize's sound has been sent (once per pack)

    @property
    def wrap(self):
        """What the pack comes in: see cards_table.Wrapper."""
        return "band" if self.pack is None else "box" if self.pack.kind == "vault" else "foil"

    @property
    def prize(self):
        """The index of the card to make much of - the last one, if it is a rare or better or the
        showpiece a vault hand ends on - or -1."""
        last = self.cards[-1]
        good = last.get("rarity") in ("rare", "mythic", "special", "bonus")
        vault = self.pack is not None and self.pack.kind == "vault"
        return len(self.cards) - 1 if len(self.cards) > 1 and (good or vault) else -1

    def label(self, width):
        """What the wrapper says, in plain text: what phase 1 printed on the card back."""
        n = len(self.cards)
        count = f"{n} card{'s' * (n != 1)}"
        if self.pack is None:
            return ["S T A S I S", "the crew's own cards", count]
        if self.pack.kind == "vault":
            return ["T H E   V A U L T", self.pack.set_name, count]
        name = _clean(self.pack.set_name.upper())      # (upper() can make combining marks: "ǰ" -> "J̌")
        spaced = " ".join(name) if len(name) * 2 <= width else name
        return [spaced, str(self.pack.year or ""), f"booster pack · {count}"]

    def title(self):
        """(heading, line under it) for the summary."""
        n = len(self.cards)
        count = f"{n} card{'s' * (n != 1)}"
        if self.pack is None:
            return "S T A S I S", f"the crew's own cards · {count}"
        name = _clean(self.pack.set_name.upper())      # (see label())
        if self.pack.kind == "vault":
            return name, f"the vault · {count}"
        year = [str(self.pack.year)] if self.pack.year else []
        return name, " · ".join(year + [f"booster pack · {count}"])


    def tally(self):
        """The pack by rarity, for under the summary: [(text, colour), ...] in one line."""
        out = []
        for r in ("common", "uncommon", "rare", "mythic", "special", "bonus"):
            k = sum(c.get("rarity", "common") == r for c in self.cards)
            if k:
                out += [(" · ", (0.3, 0.3, 0.32))] * bool(out) + [(f"{k} {r}", tuple(v * 0.8 for v in RARITY[r][0]))]
        return out


class _Face:
    """A laid-out card: the still parts, where the moving ones go, and the light it casts."""
    __slots__ = ("cv", "blank", "art", "live", "keep", "shine", "glow", "img", "order", "cells", "recess")


def _ease(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3.0 - 2.0 * u)


def _in(u):
    """Ease in: starts from rest."""
    u = min(1.0, max(0.0, u))
    return u * u * u


def _mix(a, b, u):
    """A rectangle (x, y, w, h) part of the way from a to b: centre and size are interpolated, so
    a card growing on its way across the table keeps its middle on the path."""
    w, h = a[2] + (b[2] - a[2]) * u, a[3] + (b[3] - a[3]) * u
    cx = a[0] + a[2] / 2 + (b[0] + b[2] / 2 - a[0] - a[2] / 2) * u
    cy = a[1] + a[3] / 2 + (b[1] + b[3] / 2 - a[1] - a[3] / 2) * u
    w, h = max(3, int(round(w))), max(2, int(round(h)))
    return int(round(cx - w / 2)), int(round(cy - h / 2)), w, h


def _frame(card):
    """A card's frame: (edge colour, body tint, old-style frame, colour of its outer line)."""
    magic = "id" in card
    color = card.get("color", "A")
    edge, tint = FRAMES.get(color, FRAMES["A"])
    edge, tint = np.array(hexrgb(edge), np.float32), np.array(tint, np.float32)
    if color == "L" and len(card.get("identity", ())) == 1:     # a land of one colour leans towards it
        e2, t2 = FRAMES[card["identity"][0]]
        edge, tint = (edge + np.array(hexrgb(e2), np.float32)) / 2, (tint + np.array(t2, np.float32)) / 2
    old = magic and card["frame"] in ("1993", "1997")
    line = np.array((0.93, 0.93, 0.9), np.float32) if magic and card.get("border") == "white" else edge
    return edge, tint, old, line


# =============================================================================
class Cards(Scene):
    key = "cards"
    title = "ARCANE ARCHIVE"
    subtitle = "packs of cards, opened slowly"
    kind = "chars"
    ambience = "cardtable"
    variants = ("boosters + vault", "boosters", "vault", "crew originals")      # see SOURCES
    HOLD = 22.0             # seconds a card rests...
    LINGER = {"common": 20.0, "uncommon": 23.0, "rare": 30.0, "mythic": 34.0}   # ...by its rarity
    FAST = 6.0              # how many times real time a key press may hurry the ceremony
    VEIL = 1.2              # seconds the table takes to clear when the source of cards changes
    PACK = 14               # the most cards in a pack of the crew's originals
    PATIENCE = 12.0         # seconds an empty table waits for the first Magic pack while it is being fetched

    def __init__(self, app=None, seed=None):
        super().__init__(app, seed)
        self.originals = load_cards()
        for i, c in enumerate(self.originals):
            c["_n"] = i
        self.lib = None             # scryfall.Library, made on first need (never for the originals alone)
        self.decks = []             # the last three packs, oldest first
        self.deck = None            # the pack on the table
        self.script = None          # its ceremony (cards_script.Script) for this screen
        self.pos = 0.0              # where in the script we are, seconds
        self.rate = 1.0             # how fast the script is being played (1 = as written, < 0 = backwards)
        self.cur = self.want = None     # (deck, index): the card the script is busy with / the one asked for
        self.chase = False          # the viewer asked for a card: hurry there
        self.swap = None            # a deck waiting for the table to clear (the source of cards changed)
        self.veil = 0.0             # 0..1: how far the table has cleared for it
        self.started = False
        self._picked = False        # a variant was set explicitly (a snapshot's --variant beats config.toml)
        self.caches = {}            # procedural-art state per original card
        self._bag = []              # the originals not yet dealt: nothing repeats until all were seen
        self._faces, self._backs, self._wraps, self._blurbs = {}, {}, {}, {}
        self._slot_c = self._spread_c = None
        self._serial = self._made = 0
        self._lay = self._table = None
        self._heard = -9.0          # when the last sound was sent
        self._grace = 0.0           # seconds the table stays empty at the start, in case a Magic pack is a moment away
        self._waited = 0.0          # ...and how long it has
        self._warm = None           # the card whose art was last sent to be decoded
        self._shown = True          # on screen (on_exit / on_enter): the library may use the network
        self._kept = []             # what keep_clear() reports: the face showing real art in the last frame
        m = np.arange(44)           # dust: five random numbers per mote (float64: the clock runs for days)
        self._motes = np.array([[hash01(i, k) for i in m] for k in (1, 2, 3, 4, 5)], np.float64)

    # ---------------------------------------------------------------- sources and decks
    def _kinds(self):
        return SOURCES[self.variant % len(SOURCES)]

    def _config(self):
        cfg = getattr(self.app, "cfg", None)
        if not isinstance(cfg, dict):                   # a snapshot has no app: honour the config all the same
            from ..config import load_config
            cfg = load_config()
        return cfg

    def _library(self):
        """The card library; its worker thread starts on first need, and stops with the scene."""
        if self.lib is None:
            cfg = self._config()
            self.lib = scryfall.Library(online=cfg.get("cards_online", True), rng=self.rng, kinds=self._kinds(),
                                        user_agent=cfg.get("cards_user_agent") or scryfall.DEFAULT_UA)
            if not self._shown:
                self.lib.pause()
            weakref.finalize(self, self.lib.stop, 0.0)
        self.lib.start()
        return self.lib

    def on_enter(self):
        """The view is on screen: the library may use the network again (the app calls this)."""
        self._shown = True
        if self.lib is not None:
            self.lib.resume()

    def on_exit(self):
        """The view is left (the app keeps the scene for the whole session): the library leaves the
        network alone until the view is back - no request, no download, no retry - and drops a pack
        it was making.  The README promises the network only while this view is open."""
        self._shown = False
        if self.lib is not None:
            self.lib.pause()

    def keep_clear(self):
        """Cell rectangles (x, y, w, h) that the app's overlays are asked to leave alone: the card face
        whose real art is on screen - all of it, title to copyright line - or none.  Art is shown only
        with its artist and Wizards' line, so nothing may cover them while it is.  (Noted while the
        frame was drawn: the app asks once a frame, after render().)"""
        return list(self._kept)

    def prepare(self, timeout=20.0):
        """Wait until a pack of real cards is ready, so that the first pack opened is one (snapshots
        and tests).  Returns at once when the source is the originals, or nothing is to be had."""
        return bool(self._kinds()) and self._library().prepare(timeout)

    def _originals(self, stopgap=False):
        """A pack of the crew's own cards: up to PACK of them from a shuffled bag, the rarest last
        (so that the ceremony has its prize)."""
        if not self._bag:
            self._bag = [int(i) for i in self.rng.permutation(len(self.originals))]
        take = [self.originals[self._bag.pop()] for _ in range(min(self.PACK, len(self._bag)))]
        rank = {"common": 0, "uncommon": 1, "rare": 2, "mythic": 3}
        return _Deck(sorted(take, key=lambda c: rank.get(c.get("rarity"), 0)), None, stopgap)

    def _deal(self):
        """The next deck for the current source: a ready Magic pack, or else the originals."""
        kinds = self._kinds()
        pack = self._library().next_pack() if kinds else None
        return _Deck(pack.cards, pack) if pack is not None else self._originals(bool(kinds))

    def _push(self, deck):
        self._made += 1
        deck.serial = self._made
        deck.look = int(self.rng.integers(1 << 30))     # its wrapper's creases: not the same every session
        self.decks = self.decks[-2:] + [deck]
        return deck

    def _order(self, deck):
        """Where a deck is in the remembered history (-1: forgotten)."""
        return next((i for i, d in enumerate(self.decks) if d is deck), -1)

    def _begin(self):
        """First frame: take a pack if one is ready, else start with the originals."""
        self.started = True
        source = self._config().get("cards_source", "")
        if source in self.variants and (self.app is not None or not self._picked):
            self.variant = self.variants.index(source)  # config.toml names the source to start with
            if self.lib is not None:
                self.lib.set_kinds(self._kinds())       # (a library made before this frame fetches for it too)
        if self.app is None and self._kinds():
            # no app, so no frame loop to hold up (a snapshot, a tool, a test): give the library a
            # moment, so that packs already in the cache are what is opened first
            self._library().prepare(2.0)
        deck = self._push(self._deal())
        self._enter(deck)
        if deck.stopgap and self.app is not None and self.script.pouch:
            self._grace = 1.5                           # the library has only just been asked: give it a moment

    def _script(self, deck):
        """The ceremony for a deck on this screen."""
        L = self._lay
        rest = [self.LINGER.get(c.get("rarity"), self.HOLD) for c in deck.cards]
        return Script(rest, deck.prize, L.table and len(deck.cards) <= L.most, L.pouch, deck.wrap, deck.deal)

    def _enter(self, deck, pos=0.0):
        """Put a deck on the table, at a position in its ceremony (seconds; None: its end)."""
        self.deck, deck.deal = deck, frozenset()
        self.script = self._script(deck)
        self.pos = self.script.end if pos is None else pos
        self.cur = (deck, self.script.shown(self.pos))
        if not self.chase:
            self.want, self.rate = self.cur, 1.0

    def _rescript(self):
        """The script again (another screen, other cards passed over), at the same place in it."""
        at = self.script.anchor(self.pos)
        self.script = self._script(self.deck)
        self.pos = self.script.locate(at)

    def _neighbour(self, deck, i, d):
        """The card one on or back from (deck, i), across deck boundaries; None if there is none."""
        j = self._order(deck)
        i += d
        if i >= len(deck.cards):
            if deck is not self.deck:                   # one new deck at a time: let the show catch up first
                return None
            return (self.decks[j + 1] if 0 <= j < len(self.decks) - 1 else self._push(self._deal())), 0
        if i < 0:
            if j <= 0:
                return None                             # nothing earlier is remembered
            deck = self.decks[j - 1]
            i = len(deck.cards) - 1
        return deck, i

    def _poll(self):
        """Keep the deck in step with the source: swap the stopgap originals for a Magic pack as
        soon as one is ready, and leave a deck the chosen source does not deal."""
        kinds, deck = self._kinds(), self.swap or self.deck
        fits = (deck.pack.kind in kinds) if deck.pack else (not kinds and not deck.stopgap)
        if fits or deck.pinned:
            return
        pack = self._library().next_pack() if kinds else None
        if pack is not None or (deck.pack is not None and not kinds):
            new = self._push(_Deck(pack.cards, pack) if pack is not None else self._originals())
            if self.pos <= 0.0 and self.swap is None and self.veil <= 0.0 and self.script.pouch:
                self.chase = False                      # nothing is on the table yet: no need to clear it
                self._enter(new)
            else:
                self.swap = new
        elif deck.pack is None:                         # originals either way: only the label changes
            deck.stopgap = bool(kinds)
        # (else a Magic deck of another kind stays up until the right one is ready)

    # ---------------------------------------------------------------- variants, keys and hooks
    def on_variant(self):
        self._picked = True
        if self.lib is not None:                        # (the crew's originals: no kinds, so no network at all)
            self.lib.set_kinds(self._kinds())

    def cycle_source(self, step=1):
        """The next source of cards (for a key of its own; v / V are taken by the cards)."""
        self.set_variant(self.variant + step)

    def next_variant(self, step=1):
        """v / V: on to the next card / back to the previous one.  The ceremony hurries there -
        fast forward or rewind, never a jump - and a second press while it does so asks for one
        card more.  (The variant - the source of cards - is changed with set_variant(), which is
        also what restores it from the saved state.)"""
        if not self.started or self.script is None or self.swap is not None:
            return
        if not self.chase:
            self._routes()                              # (a hurry just over: every card is shown again)
        d, sc = (1 if step > 0 else -1), self.script
        if self.chase:
            aim = self._neighbour(*self.want, d)
        else:
            i = sc.shown(self.pos)
            if d > 0:                                   # a card on its way up is the next one already
                aim = (self.deck, i) if self.pos < sc.start("glow", i) else self._neighbour(self.deck, i, 1)
            else:                                       # ...and one on its way out is the previous one
                aim = (self.deck, i) if self.pos > sc.stop("rest", i) else self._neighbour(self.deck, i, -1)
        if aim is not None:
            self.want, self.chase = aim, True

    def show(self, what):
        """Debug hook: put one cached Magic card on show at once.  `what` is part of a name or a
        word such as "saga", "planeswalker", "transform", "split", "adventure", "foil", "land",
        "hybrid" or "phyrexian".  Reads the cache from the calling thread; returns the card or None."""
        card = self._library().find(what)
        if card is not None and self._lay is not None:
            if not self.started:
                self._begin()
            deck = self._push(_Deck([card], scryfall.Pack("vault", "", "Debug", 0, [card])))
            deck.pinned, self.chase, self.swap, self.veil = True, False, None, 0.0
            self._enter(deck)
            self.goto("card")
        return card

    STEPS = {"pack": ("sealed", 0.5), "sealed": ("sealed", 0.5), "tear": ("tear", 0.5), "relax": ("relax", 0.5),
             "unwrap": ("unwrap", 0.45), "settle": ("settle", 0.5), "stack": ("wait", 0.0), "lift": ("lift", 0.5),
             "flip": ("turn", 0.3), "turn": ("turn", 0.3), "reveal": ("reveal", 0.5), "glow": ("glow", 0.9),
             "card": ("rest", 0.0), "rest": ("rest", 0.0), "leave": ("leave", 0.5), "aside": ("aside", 0.5),
             "spread": ("spread", 0.5), "tidy": ("tidy", 0.5), "summary": ("summary", 0.3),
             "gather": ("gather", 0.5), "away": ("away", 0.4)}

    def goto(self, step, card=None, frac=None):
        """Debug hook: jump to a step of the ceremony (this one may snap; nothing else does).

          sc.goto("sealed")     the sealed pack           sc.goto("tear")       the seam half way
          sc.goto("unwrap")     the wrapper sliding off   sc.goto("stack")      the face-down stack
          sc.goto("lift")       a card leaving the stack  sc.goto("flip")       ...turning over
          sc.goto("reveal")     its art arriving          sc.goto("card")       at rest
          sc.goto("rare")       the pack's prize, the light warmed and motes rising
          sc.goto("aside")      a card gliding to the spread
          sc.goto("summary")    the end of the pack       sc.goto("gather")     ...being cleared away

        `card` picks the card by its number in the pack (0 is the first; default: the one in
        hand), `frac` 0..1 how far into the step.  Returns the name of the step it landed in."""
        if not self.started:
            if self._lay is None:
                return None
            self._begin()
        deck, key = self.deck, str(step).lower()
        self.chase, self.swap, self.veil, self.rate = False, None, 0.0, 1.0
        if deck.deal:
            deck.deal = frozenset()
            self._rescript()
        sc = self.script
        if key in ("rare", "prize"):
            name, f, card = "glow", 0.9, (deck.prize if deck.prize >= 0 else len(deck.cards) - 1)
        else:
            name, f = self.STEPS.get(key, (key, 0.0))
        f = f if frac is None else min(1.0, max(0.0, float(frac)))
        i = -1
        if any(nm == name and c >= 0 for nm, c in zip(sc.name, sc.card)) or name in ("lift", "aside", "unturn", "deal"):
            i = min(len(deck.cards) - 1, max(0, sc.shown(self.pos) if card is None else int(card)))
        if key == "stack" and card is None:
            i = 0
        self.pos = min(sc.end - 1e-3, sc.locate((name, i, f)))
        self.cur = self.want = (deck, sc.shown(self.pos))
        deck.seen = max(deck.seen, self.cur[1])
        return sc.anchor(self.pos)[0]

    # ---------------------------------------------------------------- the controller
    def update(self, dt):
        super().update(dt)
        if self._lay is None:                           # no screen yet
            return
        if not self.started:
            self._begin()
        self._poll()
        if self.swap is not None:                       # the source changed: the table clears, then the new pack
            self.veil = min(1.0, self.veil + dt / self.VEIL)
            if self.veil >= 1.0:
                deck, self.swap, self.chase = self.swap, None, False
                self._enter(deck)
        elif self.veil > 0.0:
            self.veil = max(0.0, self.veil - dt / (0.6 * self.VEIL))
        self._routes()
        sc, deck = self.script, self.deck
        goal = self._goal()
        if self.chase and goal is None:                 # arrived
            i = self.want[1]
            if self.rate < 0 and sc.has("rest", i) and self.pos > sc.start("rest", i):
                self.pos, self.rate = sc.start("rest", i), 0.0      # (the rest is quiet: nothing is seen to move)
            self.chase = False
        if goal is None:
            aim = 1.0
        else:                                           # hurry: the further off, the faster, easing in on arrival
            far = sc.busy(self.pos, goal[0]) + (0.0 if self.want[0] is deck else 5.0)
            aim = goal[1] * min(self.FAST, max(1.6, far / 1.1))
        self.rate += (aim - self.rate) * min(1.0, dt / 0.16)
        p0 = self.pos
        if goal is not None:                            # a quiet step in the way: across it at once
            k, _ = sc.at(p0)
            a, b = sc.t0[k], sc.t0[k] + sc.dur[k]
            if sc.name[k] in QUIET and a <= p0 <= b:
                if goal[1] > 0 and goal[0] >= b:
                    p0 = b
                elif goal[1] < 0 and goal[0] <= a:
                    p0 = a
        p1 = p0 + self.rate * dt
        if goal is not None and (p1 - goal[0]) * goal[1] > 0 and (self.rate * goal[1]) > 0:
            p1 = goal[0]                                # never past where we are going
        if self._grace > 0.0:
            # The originals wait a moment before they fill in for Magic cards, and longer while a
            # pack is being fetched: better a bare table for a few seconds than a pack begun and
            # swept away.  (The network sets the pace here, but nothing waits for it: frames go on.)
            self._waited += dt
            self._grace = self._grace - dt if deck.stopgap and p0 <= 0.0 and goal is None else 0.0
            if 0.0 < self._grace <= dt and self._waited < self.PATIENCE and self._fetching():
                self._grace += 0.25
            p1 = p0 if self._grace > 0.0 else p1
        self._sound(p0, p1)
        self.pos = p1
        if p1 >= sc.end and self.rate > 0:              # the pack is done: the next one
            j = self._order(deck)
            if 0 <= j < len(self.decks) - 1:
                self._enter(self.decks[j + 1])
            elif self.chase and self.want[0] is not deck and self._order(self.want[0]) >= 0:
                self._enter(self.want[0])               # (this pack has been forgotten: straight to the one asked for)
            else:
                self._enter(self._push(self._deal()))
        elif p1 <= 0.0 and self.rate < 0:               # rewound off its start: the pack before it, from its end
            j = self._order(deck)
            if self.chase and j > 0:
                self._enter(self.decks[j - 1], None)
            else:
                self.pos, self.chase = 0.0, False
        deck, sc = self.deck, self.script
        self.pos = min(sc.end, max(0.0, self.pos))
        self.cur = (deck, sc.shown(self.pos))
        deck.seen = max(deck.seen, self.cur[1])
        if not self.chase:
            self.want = self.cur
        self._warm_art()

    def _goal(self):
        """Where the viewer asked to be: (position in this deck's script, direction), or None when
        there is nowhere to hurry to."""
        if not self.chase:
            return None
        sc, (deck, i) = self.script, self.want
        if deck is not self.deck:                       # another pack: off this one's end, or back off its start
            return (sc.end, 1) if self._order(deck) > self._order(self.deck) else (0.0, -1)
        if not sc.has("glow", i):                       # it is being dealt past this very moment: let it land
            return (sc.stop("deal", i), 1) if sc.has("deal", i) else None
        if self.pos < sc.start("glow", i):
            return sc.start("glow", i), 1
        if self.pos > sc.stop("rest", i):
            return sc.stop("rest", i), -1
        return None

    def _routes(self):
        """Cards lying between the one in hand and the one asked for are dealt straight from the
        stack to the spread (or back) instead of being shown; all others are shown.  The card in
        hand keeps its route: a route changes only while the script is busy elsewhere."""
        sc, deck = self.script, self.deck
        here = sc.card[sc.at(self.pos)[0]]
        skip = set()
        if self.chase:
            i, (wdeck, wi) = sc.shown(self.pos), self.want
            if wdeck is deck:
                skip = set(range(min(i, wi) + 1, max(i, wi)))
            elif self._order(wdeck) > self._order(deck):
                skip = set(range(i + 1, len(deck.cards)))
            else:
                skip = set(range(i))
        new = frozenset((skip - {here}) | (deck.deal & {here}))
        if new != deck.deal:
            deck.deal = new
            self._rescript()

    def _sound(self, p0, p1):
        """Tell the audio engine what happened between two positions of the script: one event per
        thing seen, never a volley (a key press may run through many steps in a moment)."""
        ev = self.script.events
        if p1 >= p0:
            hits = [(e[1], e[2], e[3]) for e in ev if p0 <= e[0] < p1]
        else:
            hits = [(e[4], e[5], e[3]) for e in ev if p1 < e[0] <= p0]
        L, fast = self._lay, abs(self.rate) > 2.0
        for kind, vel, where in hits:
            if kind is None or self.t - self._heard < (0.34 if fast else 0.2):
                continue
            if kind == "shimmer":
                if self.deck.shimmered:
                    continue
                self.deck.shimmered = True
            x = self.w / 2 if where == "centre" or not self.script.table else \
                L.sx + L.mw / 2 if where == "stack" else L.rx + L.sw / 2
            self._heard = self.t
            self.emit("card", layer="ambience", kind=kind, pan=float(np.clip(x / max(1, self.w) * 2 - 1, -1, 1)),
                      vel=float(vel * (0.75 if fast else 1.0)))

    def _status(self):
        """The library's status line, cleaned here too: it goes on screen, and what it is made of (the
        library's choice) is not this view's to trust."""
        return _clean(self.lib.status()) if self.lib is not None else ""

    def _fetching(self):
        """The library's words for it, while it is getting the first pack; else ""."""
        status = self._status()
        return status if status.startswith(("fetching", "starting")) else ""

    def _warm_art(self):
        """Have the art of the card in hand, and of the one after it, decoded before it is needed."""
        deck, i = self.cur
        if self.lib is None or self._warm == (deck, i):
            return
        self._warm = (deck, i)
        for card in deck.cards[i:i + 2]:
            if card.get("art"):
                _, (ax, ay, aw, ah), _, _ = self._plan(card, self._lay.cw, self._lay.ch)
                self.lib.warm(card, aw, ah * 2)

    # ---------------------------------------------------------------- layout
    def resize(self, w, h):
        self._lay = L = self._layout(w, h)
        self._table = T.table_top(w, h, 11)
        self._stage = np.empty_like(self._table)
        self._light = self._table.max(-1) / max(1e-6, float(self._table.max()))    # 0..1: how lit each pixel is
        # how near each pixel of the table is to the card in the middle: what its light falls off by
        yy, xx = np.mgrid[0:2 * h, 0:w].astype(np.float32)
        dx = np.maximum(np.maximum(L.x0 - xx, xx - (L.x0 + L.cw - 1)), 0)
        dy = np.maximum(np.maximum(2 * L.y0 - yy, yy - (2 * (L.y0 + L.ch) - 1)), 0)
        self._near = np.exp(-np.hypot(dx, dy) / max(12.0, 0.11 * w)).astype(np.float32)[..., None]
        self._faces.clear()
        self._backs.clear()
        self._wraps.clear()
        self._blurbs.clear()
        self._slot_c = self._spread_c = self._warm = None
        if self.deck is not None:
            self._rescript()

    def _dims(self, card=None):
        """Card size in cells for this screen: as tall as fits (a real card's proportions), or a
        landscape strip when the screen is too short for an upright card.  Centred, it never takes the
        first or the last row (from 10 rows up): the HUD's bars are drawn there, over a face's top edge
        and its copyright line.  (tests/scryfall_check.py checks it at every size and step.)"""
        w, h = self.w, self.h
        if h < 22:                                      # _plan() lays a card this squat out sideways
            return max(20, min(w - 4, 58)), max(8, h - 2)
        ch = min(h - 4, 62)
        cw = int(round(ch / 0.698))
        if cw > w - 6:
            cw = max(20, w - 6)
            ch = max(8, int(cw * 0.698))
        return cw, ch

    def _layout(self, w, h):
        """Where everything goes.  The card keeps the middle, as large as phase 1 made it.  With
        room beside it (a wide screen) the stack lies to its left and the spread to its right;
        with room above and below (a tall one) the stack lies above and the spread below; with
        neither there is only the card.  The pack is opened in the middle wherever an upright
        card fits."""
        cw, ch = self._dims()
        L = types.SimpleNamespace(w=w, h=h, cw=cw, ch=ch, x0=(w - cw) // 2, y0=(h - ch) // 2)
        L.pouch = h >= 22 and cw >= 28 and ch >= 16
        L.pw, L.ph = min(w - 2, cw + 4), min(h, ch + 2)
        L.px, L.py = (w - L.pw) // 2, (h - L.ph) // 2
        side, above = L.x0 - 2, L.y0 - 1
        below = h - L.y0 - ch - 2
        L.table, L.most, L.tall = False, 0, False
        if L.pouch and side >= 16:
            L.table = True
            L.sw = int(np.clip(side - 2, 14, max(24, round(cw * 0.42))))       # a miniature on the spread...
            L.mw = min(L.sw, int(np.clip(round(cw * 0.42), 9, side - 2)))      # ...and the stack: the same cards
            L.mh = max(5, int(round(L.mw * 0.698)))
            L.sx, L.sy = (L.x0 - L.mw) // 2, (h - L.mh) // 2 - 1
            L.rx = L.x0 + cw + (w - L.x0 - cw - L.sw + 1) // 2
            L.ry0, L.ry1 = 1, h - 1
        elif L.pouch and min(above, below) >= 12 and w >= 30:
            L.table = L.tall = True
            L.mh = int(np.clip(round(ch * 0.36), 5, above - 4))
            L.mw = max(9, int(round(L.mh / 0.698)))
            L.sx, L.sy = (w - L.mw) // 2, (L.y0 - L.mh) // 2 - 1
            L.sw = int(np.clip(w - 6, 14, max(24, cw)))
            L.rx = (w - L.sw) // 2
            L.ry0, L.ry1 = L.y0 + ch + 2, h
        if L.table:
            L.most = max(1, L.ry1 - L.ry0 - 2)          # cards the spread can take, a row each at the least
        return L

    def _slots(self, deck):
        """Where a deck's cards lie once revealed: on the spread (a cascade, each card overlapping
        the one before; laid by hand, so not quite straight) and in the summary's list."""
        L, n = self._lay, len(deck.cards)
        key = (deck.serial, n)
        if self._slot_c is not None and self._slot_c[0] == key:
            return self._slot_c[1]
        room = L.ry1 - L.ry0
        full = max(3, int(round(L.sw * 0.698)))
        step, sh = 1, max(2, min(full, room - (n - 1)))
        for least in (min(full, 12), 6):                # as much of each card as the room allows, and first
            hit = [(s, min(full, room - (n - 1) * s)) for s in (3, 2)]   # a top card tall enough for its shape
            hit = [x for x in hit if x[1] >= least]
            if hit:
                step, sh = hit[0]
                break
        top = L.ry0 + max(0, (room - (n - 1) * step - sh) // 2)
        S = types.SimpleNamespace(step=step, sh=sh, sw=L.sw, compact=step == 1)
        S.pos = [(L.rx + int(hash01(deck.serial, i, 7) * 3) - 1, top + i * step) for i in range(n)]
        # the summary: a straight list in the middle, wide enough for the names, under two lines of title
        longest = max(len(c.get("name", "")) + min(26, len(c.get("type", ""))) for c in deck.cards)
        S.lw = int(np.clip(longest + 12, L.sw, min(L.w - 6, 76)))
        S.lstep = 3 if n * 3 + 20 <= L.h else 2 if n * 2 + 6 <= L.h else 1      # rows per card: airy on a big screen
        S.lh = S.lstep + 1
        ltop = max(3, (L.h - (n * S.lstep + 1) - 3) // 2 + 3)
        S.lx, S.ty = (L.w - S.lw) // 2, ltop - 3
        S.list = [(S.lx, ltop + i * S.lstep) for i in range(n)]
        S.by = ltop + n * S.lstep + 2                   # where the count by rarity goes
        S.pile = (S.lx, ltop + ((n - 1) * S.lstep) // 2)
        # The title and the count are written under the cards: they come up only once the cards
        # flying into the list ("tidy", see draw_chars) have left their rows, so that no piece of
        # them is seen between the moving cards.  S.clear: how far into that step that is.
        S.clear = 0.0
        for k in range(40, 0, -1):
            v = [_ease(k / 40 * 1.4 - 0.4 * i / max(1, n - 1)) for i in range(n)]
            rects = [_mix((*S.pos[i], S.sw, S.sh), (*S.list[i], S.lw, S.lh), v[i]) for i in range(n)]
            if any(y <= S.ty + 1 and y + rh > S.ty or y <= S.by < y + rh for _, y, _, rh in rects):
                S.clear = min(0.85, k / 40)
                break
        self._slot_c = (key, S)
        return S

    def _plan(self, card, cw, ch):
        """Lay a card out: (layout, art box (x, y, w, h) in cells, text lines, text width).

        The layout is "wide" (short screens: art left, text right), "side" (tall art such as a
        saga's: art right, text left) or "portrait".  The art box follows the art's own
        proportions.  When the text needs the room, first its blank lines go, then the box
        shrinks (the art is then cropped evenly, never stretched), and only then is the text
        cut short, with an ellipsis."""
        magic = "id" in card
        size = card.get("art_size") or (626, 457)
        aspect = min(3.0, max(0.25, size[0] / max(1, size[1]))) if magic else 1.4
        accent = tuple(0.45 + 0.55 * v for v in hexrgb(FRAMES.get(card.get("color"), FRAMES["A"])[0]))

        def text(width, room):
            """The text for a box `width` cells wide; room(n, level) is how many rows the box
            has for a text of n rows at spacing `level` (see _compose)."""
            paras = _rules(card, width, accent)
            flavor = [ln for p in card.get("flavor", "").split("\n") if p.strip()
                      for ln in _wrap([(c, FLAVOR, None) for c in p.strip()], width)]
            for level in (3, 2, 1, 0):
                lines = _compose(paras, flavor, level)
                need = len(lines) + 2 * (level >= 2) + 2 * (level == 3)     # generous spacing wants margins too
                rows = room(need, level)
                if need <= rows:
                    break
            if len(lines) > rows:                           # still too long: cut it short, visibly
                lines = lines[:max(0, rows)]
                if lines:
                    lines[-1] = lines[-1][:max(0, width - 1)] + [("…", DIM, None)]
            return lines

        if ch < 18 or cw >= 2 * ch:
            ah = ch - 4
            aw = int(np.clip(round(2 * ah * aspect), 6, cw * 0.45))
            tw = cw - aw - 6
            return "wide", (2, 2, aw, ah), text(tw, lambda n, level: (ah - 1) * (level < 3)), tw
        if magic and aspect < 0.62 and cw >= 44:
            ah = ch - 7
            aw = int(np.clip(round(2 * ah * aspect), 8, cw // 2))
            tw = cw - aw - 9
            return "side", (cw - 2 - aw, 4, aw, ah), text(tw, lambda n, level: ah * (level < 3)), tw
        aw, share = cw - 4, ch - 7                          # rows the art and the text box share
        if magic:
            best, least = int(np.clip(round(aw / (2 * aspect)), 3, ch * 0.74)), max(3, int(ch * 0.3))
        else:
            best, least = int(ch * 0.6), int(ch * 0.4)
        got = {}

        def room(n, level):
            # airy text must not cost the art anything, a blank line between paragraphs may cost it
            # a fifth of its height, bare text much more
            floor = best if level == 3 else least if level == 0 else int(best * 0.8)
            got["ah"] = int(np.clip(share - n, min(best, floor), best))
            return share - got["ah"] if level < 3 or ch >= 40 else 0

        tw = min(cw - 8, 58)
        lines = text(tw, room)
        rows = share - got["ah"]
        if ch >= 40 and 2 * len(lines) + 4 <= rows * self.SPARSE:
            # a few words in a large box look lost: set them in a narrower column with a blank row
            # between the lines, as a short text is set on a printed card - larger, in effect
            tw = max(34, int(tw * 0.72))
            lines = [x for ln in text(tw, room) for x in (ln, [])][:-1]
            lines = [ln for i, ln in enumerate(lines) if ln or not (i and not lines[i - 1])]
        return "portrait", (2, 3, aw, got["ah"]), lines, tw

    SPARSE = 1.0            # (how full such a box may get before the text is set normally)

    def _blit_art(self, cv, img, mode, x, y):
        """Real art into cells.  Blocks mode shows the picture's pixels as they are.

        ASCII mode keeps every cell the picture's own colour: its background is the average of
        its two pixels, and a glyph is drawn only where the picture has detail - an edge, a
        texture, a change between the two pixels - the more detail the denser the glyph (by the
        picture's own range of detail, so a soft painting gets glyphs too; a smooth gradient gets
        none).  The glyph is the same colour ART_FG times lighter, and the background under it is
        darkened by just as much as its ink (ART_INK: the share of the cell it covers) adds, so the
        cell still averages to the picture's colour.  A luminance ramp instead turned flat skies
        into fields of '@' and smooth gradients into rows of '=' - a loud texture over every
        picture."""
        if mode == "blocks":
            cv.blit_pixels(img, "blocks", x=x, y=y)
            return
        top, bot = img[0::2], img[1::2]
        h, w = min(top.shape[0], cv.h - y), min(top.shape[1], cv.w - x)
        if h <= 0 or w <= 0:
            return
        top, bot = top[:h, :w], bot[:h, :w]
        c = (top + bot) * 0.5
        lum = c @ _LUMA
        p = np.pad(lum, 1, mode="edge")
        avg = sum(p[i:i + h, j:j + w] for i in range(3) for j in range(3)) / 9.0
        d = np.abs(lum - avg) + 0.5 * np.abs((top - bot) @ _LUMA)          # across cells, and within one
        # under 1 % of light is a smooth gradient, not detail; and a picture whose detail stays faint
        # (an upscaled one, a soft wash) is not given dense glyphs just because that is all it has
        v = np.clip((d - 0.01) / max(float(np.percentile(d, 95)) - 0.01, 0.08), 0.0, 1.0) ** 0.8
        k = np.minimum((v * (len(ART_RAMP) - 1) + 0.5).astype(int), len(ART_RAMP) - 1)
        ink = ART_INK[k][..., None]
        cv.ch[y:y + h, x:x + w] = ART_RAMP[k]
        cv.fg[y:y + h, x:x + w] = np.clip(c * ART_FG, 0.0, 1.0)
        cv.bg[y:y + h, x:x + w] = c * ((1.0 - ink * ART_FG) / (1.0 - ink))

    def _build(self, card, mode, cw, ch):
        """Draw everything on a card face that does not move into a canvas of its own (f.cv), and
        the same face without its art and its words (f.blank): its frame, bars and boxes, which
        is what comes round while the card turns, and what its words come up out of."""
        magic = "id" in card
        layout, (ax, ay, aw, ah), lines, tw = self._plan(card, cw, ch)
        f = _Face()
        f.cv, f.blank = cv, sk = Canvas(cw, ch), Canvas(cw, ch)
        f.art, f.live, f.glow, f.img = (ax, ay, aw, ah), None, None, None
        edge, tint, old, line = _frame(card)
        rar_col, shine = RARITY.get(card.get("rarity", "common"), RARITY["common"])
        f.shine = 0.85 if card.get("foil") else shine
        f.recess = tint * 0.5                           # the art box while the art is not there
        dim = tuple(min(1.0, v * 0.9 + 0.08) for v in edge * 0.75)
        bar = tint * 2.6

        def both(op, *a, **k):                          # what the face and its blank share
            getattr(cv, op)(*a, **k)
            getattr(sk, op)(*a, **k)

        both("clear", tuple(tint * 1.4))
        both("box", 0, 0, cw, ch, line, style="double" if old else "round")   # the first frames were heavier
        # name bar, the mana cost at its right end
        pips = [x for s in card.get("cost", "") for x in _pip(s) + [(" ", None, None)]][:-1]
        if len(pips) > cw - 14:
            pips = [x for x in pips if x[0] != " "][:max(0, cw - 8)]
        px = cw - 2 - len(pips) - bool(pips)
        both("fill", 1, 1, cw - 2, 1, " ", None, bar)
        cv.text(2, 1, _fit(card.get("name", "Untitled"), px - 3), TEXT)
        _put(cv, px, 1, pips)
        # art
        if layout != "wide":
            both("box", ax - 1, ay - 1, aw + 2, ah + 2, edge * 0.6, style="square")
        sk.fill(ax, ay, aw, ah, " ", None, f.recess)
        if magic:
            img = scryfall.load_art(card, aw, ah * 2)
            if img is None:                             # the file has gone: say so rather than invent a picture
                cv.fill(ax, ay, aw, ah, " ", None, f.recess)
                cv.text(ax + max(0, (aw - 15) // 2), ay + ah // 2, "art not on file"[:aw], dim)
            else:
                self._blit_art(cv, img, mode, ax, ay)
                f.img, f.glow = img, self._ambient(img, cw, ch, f.art)
            f.keep = np.ones((ch, cw, 1), np.float32)   # the foil shimmer stays off the art
            f.keep[ay:ay + ah, ax:ax + aw] = 0.0
            # the artist is always named: in full if at all possible, on the art box or (sideways) below it
            who = card.get("artist") or "unknown"
            fits = cw - 12 if layout == "wide" else aw - 4
            credit = next((s for s in (f"Illus. {who}", who) if len(s) <= fits), _fit(who, max(1, fits)))
        else:
            n = card.get("_n", 0)
            cache = self.caches.setdefault(n, {})
            if cache.get("_shape") != (ah, aw):
                cache.clear()
                cache.update(rng=np.random.default_rng(n * 7919 + 13), _shape=(ah, aw))
            f.live = (ARTS.get(card.get("art", "space"), art_space), cache)
            f.keep = None
        # the order in which the art's pixels arrive: from the middle outwards, raggedly
        yy, xx = np.mgrid[0:2 * ah, 0:aw].astype(np.float32) + 0.5
        r = np.hypot((xx - aw / 2) / max(1.0, aw / 2), (yy - ah) / max(1.0, ah)) / 1.4142
        order = 0.76 * r + 0.24 * periodic_noise(2 * ah, aw, beta=2.6, seed=card["_k"])
        rank = np.empty(order.size, np.float32)         # ...ranked, so that the area shown grows evenly
        rank[np.argsort(order, axis=None)] = np.linspace(0.0, 1.0, order.size, dtype=np.float32)
        f.order = rank.reshape(order.shape)
        f.cells = np.maximum(f.order[0::2], f.order[1::2])
        # type line, with the set marker in the rarity's colour
        mark = f"{card['set']} ◆" if magic and cw >= 34 else "◆"
        typ = card.get("type", "")
        if layout == "wide":
            bx, by, bw, bh = ax + aw + 2, 2, cw - ax - aw - 4, ah
            cv.text(bx, by, _fit(typ, bw - 2), tuple(0.5 + 0.5 * v for v in edge))
            cv.text(bx + bw - 1, by, "◆", rar_col)
            ty0, x0 = by + 1, bx
            bh -= 1
        else:
            ty = 2 if layout == "side" else ay + ah + 1
            both("fill", 1, ty, cw - 2, 1, " ", None, bar)
            cv.text(2, ty, _fit(typ, cw - 5 - len(mark)), TEXT)
            cv.text(cw - 2 - len(mark), ty, mark, rar_col)
            bx, by = 2, (3 if layout == "side" else ty + 1)
            bw, bh = (ax - 4 if layout == "side" else cw - 4), ch - 2 - by
            both("fill", bx, by, bw, bh, " ", None, tint * 0.6 + (np.array([0.05, 0.04, 0.025]) if old else 0.03))
            # the text is a block centred in its box: as wide as its longest line (so that a line or
            # two of a short text sit in the middle, not at the left of an empty column)
            tw = max([len(ln) for ln in lines if ln is not RULE] + [len(RULE)])
            x0 = bx + max(1, (bw - tw) // 2)
            ty0 = by
            if magic:                                   # the artist's credit sits in the art box's lower edge
                cx = ax + (aw - len(credit) - 2) // 2 if old else ax + aw - len(credit) - 3
                cv.text(cx, ay + ah, f" {credit} ", tuple(0.35 + 0.5 * v for v in edge))
        # rules and flavour text, centred in the box when it is short
        ty0 += max(0, (bh - len(lines)) // 2)
        if magic and card["basic"] and len(lines) <= 1 and bh >= 9 and layout == "portrait":
            # a basic land says it with one big mana symbol, as the printed ones do
            r = min(bh - 5, 7)
            col = np.array(MANA.get((card["identity"] or ["C"])[0], MANA["C"]), np.float32) * 0.6
            yy, xx = np.mgrid[0:2 * r, 0:2 * r].astype(np.float32) + 0.5 - r
            disc = np.clip(r - 0.35 - np.hypot(xx, yy), 0, 1)[..., None]
            spot, sym = (slice(by + 1, by + 1 + r), slice(cw // 2 - r, cw // 2 + r)), Canvas(2 * r, r)
            sym.blit_pixels(cv.bg[spot].repeat(2, 0) * (1 - disc) + col * disc, mode, **self.ART)
            on = disc[..., 0].reshape(r, 2, 2 * r).max(1) > 0.05        # only the cells the disc touches
            cv.ch[spot], cv.fg[spot] = np.where(on, sym.ch, cv.ch[spot]), np.where(on[..., None], sym.fg, cv.fg[spot])
            cv.bg[spot] = np.where(on[..., None], sym.bg, cv.bg[spot])
            ty0, x0 = by + r + 2 + (bh - r - 3) // 2, (cw - sum(len(ln) for ln in lines)) // 2
        for i, ln in enumerate(lines[:max(0, bh)]):
            _put(cv, x0 + (tw - len(ln)) // 2 if ln is RULE else x0, ty0 + i, ln)
        # footer: collector line and power / toughness (or loyalty); for real cards the artist
        # (if not on the art box already) and Wizards' copyright line in the lower edge
        fy = ch - 2
        box = card.get("pt") or (f"‹{card['loyalty']}›" if card.get("loyalty") else "")
        room = cw - 4 - (len(box) + 3 if box else 0)
        if box:
            cv.text(cw - len(box) - 4, fy, f" {box} ", TEXT, tint * 3.0 + 0.05)
        if magic:
            total = f"/{card['set_total']}" if card.get("set_total") else ""
            foil = " · foil" if card.get("foil") else ""
            info = next((s for s in (f"{card['set']} · {card['number']}{total} · ", f"{card['set']} {card['number']} ")
                         if len(s) + 1 + len(foil) <= room), "")
            x = 2
            if layout == "wide":                        # no art box edge to carry the credit: it leads the footer
                cv.text(2, fy, credit, tuple(0.35 + 0.5 * v for v in edge))
                x += len(credit) + 2
                info = info if x + len(info) + 1 + len(foil) <= room + 2 else ""
            if info or x == 2:
                cv.text(x, fy, info, dim)
                cv.text(x + len(info), fy, card["rarity"][:1].upper(), rar_col)
                cv.text(x + len(info) + 1, fy, foil, (0.85, 0.9, 1.0))
            legal = next(s for s in ("™ & © Wizards of the Coast", "™ & © Wizards", "© WotC")
                         if len(s) <= max(6, cw - 6))
            cv.text((cw - len(legal) - 2) // 2 if old else 2, ch - 1, f" {legal} ", dim)
        else:
            cv.text(2, fy, _fit(f"SKT · {card.get('_n', 0) + 1:03d}/{len(self.originals):03d} · StasisKit original",
                                room), dim)
        return f

    def _ambient(self, img, cw, ch, art):
        """The light a card's art casts on the table around it, in pixels.  Every cell of the
        screen takes the colour of the nearest part of the picture - of a 4 x 3 average of it, so
        that only its broad masses count and the light is soft - blending into the picture's
        overall colour and fading with distance from the card.  The art itself is left alone."""
        w, h = self.w, self.h
        ax, ay, aw, ah = art
        x0, y0 = (w - cw) // 2, (h - ch) // 2
        H, W = img.shape[0] // 3, img.shape[1] // 4
        if H < 1 or W < 1:
            return None
        thumb = img[:H * 3, :W * 4].reshape(3, H, 4, W, 3).mean((1, 3))
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        u = np.clip((xx - x0 - ax) / max(1, aw - 1), 0, 1) * 3
        v = np.clip((yy - y0 - ay) / max(1, ah - 1), 0, 1) * 2
        u0, v0 = np.minimum(u.astype(int), 2), np.minimum(v.astype(int), 1)
        fu, fv = smoothstep(0, 1, u - u0)[..., None], smoothstep(0, 1, v - v0)[..., None]
        col = ((thumb[v0, u0] * (1 - fu) + thumb[v0, u0 + 1] * fu) * (1 - fv)
               + (thumb[v0 + 1, u0] * (1 - fu) + thumb[v0 + 1, u0 + 1] * fu) * fv)
        near = self._near[0::2]
        col = col + (thumb.mean((0, 1)) - col) * (1.0 - near ** 0.7)        # further out the colours mingle
        return (np.repeat(col, 2, axis=0) * self._near * self.AMBIENT).astype(np.float32)

    AMBIENT = 0.22          # how bright that light is next to the card (of the art's own brightness)

    # how the big mana symbol of a basic land becomes ASCII
    ART = dict(bgfill=0.6, floor=0.03, gamma=0.75)
    # the originals' procedural art runs at this fraction of real time: written for a lively
    # card, at full pace its fire, engine and vortex churned hundreds of cells a frame
    ART_PACE = 0.3

    def _face(self, card, mode, cw, ch, art=1.0, words=1.0):
        """The card face for this frame, and its _Face: the cached still layer plus what moves.
        `art` is how much of the picture has arrived: 0 none (the box is empty), 1 all of it;
        in between its pixels are there or not, in the order f.order - never blended.  `words`
        0..1: how far its words have come up out of the blank face (see _cross; the art is
        always gone before they go)."""
        if "_k" not in card:
            self._serial += 1
            card["_k"] = self._serial
        key = (card["_k"], mode, cw, ch)
        f = self._faces.get(key)
        if f is None:
            while len(self._faces) >= 6:
                self._faces.pop(next(iter(self._faces)))
            f = self._faces[key] = self._build(card, mode, cw, ch)
        src = f.cv if words >= 1.0 else self._cross(f.blank, f.cv, max(0.0, words))
        cv = Canvas(cw, ch)
        cv.ch[:], cv.fg[:], cv.bg[:] = src.ch, src.fg, src.bg
        ax, ay, aw, ah = f.art
        q, part = art * 1.03, 0.0 < art < 1.0
        if f.live and art > 0:
            fn, cache = f.live
            img = np.clip(fn(ah * 2, aw, self.t * self.ART_PACE, cache, cache["rng"]), 0, 1.5).astype(np.float32)
            if part and mode == "blocks":
                img = np.where((f.order < q)[..., None], img, f.recess)
            cv.blit_pixels(img, mode, x=ax, y=ay, bgfill=0.3, floor=0.04, gamma=0.8)
        elif f.img is not None and part and mode == "blocks":
            cv.blit_pixels(np.where((f.order < q)[..., None], f.img, f.recess), "blocks", x=ax, y=ay)
        if art <= 0 or (part and mode != "blocks"):
            gone = np.ones((ah, aw), bool) if art <= 0 else f.cells >= q
            box = (slice(ay, ay + ah), slice(ax, ax + aw))
            cv.ch[box] = np.where(gone, " ", cv.ch[box])
            cv.fg[box], cv.bg[box] = (np.where(gone[..., None], f.recess, a) for a in (cv.fg[box], cv.bg[box]))
        self._foil(cv, f.shine, f.keep, bool(card.get("foil")))
        return cv, f

    def _foil(self, cv, strength, keep=None, foil=False):
        """A slow rainbow band across the card; a foil card also keeps a faint iridescence all
        over.  `keep` (0 over real art) says where the colours may fall: never on the art.

        The band runs along x + 2 (h - y), which spans [2, w + 2h) on the card.  It starts and
        ends 3.5 band-widths beyond that range, so it enters and leaves the card softly and the
        wrap of the period happens off the card; it moves SHEEN units a second (under a cell a
        frame), then rests off the card for SHEEN_REST seconds."""
        h, w = cv.h, cv.w
        t = self.t
        sig = 11.0 if foil else 7.0
        lo, hi = 2.0 - 3.5 * sig, w + 2.0 * h + 3.5 * sig
        cross = (hi - lo) / self.SHEEN
        s = lo + (hi - lo) * min(1.0, (t % (cross + self.SHEEN_REST)) / cross)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        d = (xx + (h - yy) * 2.0) - s
        band = ((np.exp(-(d / sig) ** 2) + 0.22 * foil) * strength)[..., None]
        if keep is not None:
            band = band * keep
        hue = (xx * 0.015 + yy * 0.03 + t * 0.05) % 1.0
        rb = 0.5 + 0.5 * np.cos(6.283 * (hue[..., None] + np.array([0.0, 0.33, 0.67], np.float32)))
        cv.fg[:] = cv.fg * (1 - band * 0.5) + rb * band * 0.9
        cv.bg[:] = cv.bg + rb * band * 0.12

    SHEEN = 18.0            # how fast the foil band crosses a card (units of x + 2 (h - y) a second)
    SHEEN_REST = 5.0        # ...and the seconds it then stays off the card

    def _blurb(self, card, width, rows):
        """A card's words for its miniature, as at most `rows` lines `width` cells wide: its rules text
        (every half of it, as on its face) and, after a blank line, its flavour text if all of it fits;
        else the rules alone, cut short with an ellipsis if even they do not.  Each line is ready to be
        put down whole: (glyphs, colours a little dimmer than the face's - the card lies on the table -,
        the cells that bring a background of their own (a generic mana plate), those backgrounds).  Cached
        per card and size: a miniature on the move is drawn afresh every frame."""
        if "_k" not in card:
            self._serial += 1
            card["_k"] = self._serial
        key = (card["_k"], width, rows)
        got = self._blurbs.get(key)
        if got is None:
            if len(self._blurbs) >= 64:
                self._blurbs.clear()
            accent = tuple(0.45 + 0.55 * v for v in hexrgb(FRAMES.get(card.get("color"), FRAMES["A"])[0]))
            paras = _rules(card, width, accent)
            flavor = [ln for p in card.get("flavor", "").split("\n") if p.strip()
                      for ln in _wrap([(c, FLAVOR, None) for c in p.strip()], width)]
            lines = _compose(paras, flavor, 1)
            if len(lines) > rows:                   # no room for the flavour as well: the rules alone,
                rules = _compose(paras, flavor, 0)  # cut short (visibly) if even they do not fit
                lines = rules[:max(0, rows)]
                if 0 < len(lines) < len(rules):
                    lines[-1] = lines[-1][:max(0, width - 1)] + [("…", DIM, None)]
            got = self._blurbs[key] = [
                (np.array([c for c, _, _ in ln], "<U1"),
                 np.array([f or TEXT for _, f, _ in ln], np.float32).reshape(-1, 3) * 0.85,
                 np.array([b is not None for _, _, b in ln], bool),
                 np.array([b or (0.0, 0.0, 0.0) for _, _, b in ln], np.float32).reshape(-1, 3)) for ln in lines]
        return got

    def _mini(self, card, w, h, compact=False, hot=0.0, typed=0.0, bare=False, rest=None):
        """A card as a miniature: a card shape in its frame's colour with its name and a dot in
        its rarity's colour - and, given the rows, its type line and its words: text only, never
        art.  `compact` puts the name in the top edge (for a card of which only one row shows);
        `hot` 0..1 picks it out (the pack's prize); `typed` 0..1 writes its type beside the name
        (the summary's list), that strongly; `bare` leaves out all below the name (a card sliding
        out from under another, whose words would show in pieces); `rest` (w, h) is the size it
        lies at on the spread, which its words are laid out for while it travels to or from there.
        A card lying under another on the spread is drawn whole all the same: so nothing of it
        changes, at its edges, when the next card lands on it."""
        cv = Canvas(w, h)
        edge, tint, old, line = _frame(card)
        rar = np.array(RARITY.get(card.get("rarity", "common"), RARITY["common"])[0], np.float32)
        name, ink = card.get("name", "Untitled"), np.array(TEXT, np.float32)
        if hot > 0:
            line, ink = line + (rar - line) * 0.8 * hot, ink + (rar - ink) * 0.75 * hot
            tint = tint + rar * 0.045 * hot
        cv.ch[:] = " "
        cv.bg[:] = tint * 1.4
        bar = tint * 2.6
        kind = card.get("type", "") if typed > 0.02 else ""
        row = 0 if h < 3 or compact else 1              # the row the name is written in
        if row == 0:                                    # ...the top edge:  ╭ Name ──── ● ╮
            cv.box(0, 0, w, max(2, h), line, style="round")
            if h < 2:
                cv.ch[0, [0, w - 1]] = "│"
            cv.bg[0] = bar
            if w >= 10:
                cv.text(1, 0, " " + _fit(name, w - 7) + " ", ink)
                cv.text(w - 4, 0, " ● ", rar)
            else:
                cv.text(1, 0, _fit(name, w - 2), ink)
            pad, right = 2, w - 5
        else:
            cv.box(0, 0, w, h, line, style="double" if old and w >= 30 else "round")
            cv.fill(1, 1, w - 2, 1, " ", None, bar)
            pad = 2 if w >= 20 else 1
            cv.text(pad, 1, _fit(name, w - 2 * pad - 2), ink)
            cv.text(w - pad - 1, 1, "●", rar)
            right = w - pad - 2
        room = right - pad - len(name) - 3              # what is left of the row for the type
        if kind and room >= 8:
            kind = _fit(kind, room)
            cv.text(right - len(kind), row, (" " if row == 0 else "") + kind,
                    tuple(0.40 + 0.35 * v for v in edge), alpha=typed)
        if bare or h < 8:
            return cv
        # The body has no picture of any kind - not even an empty frame for one, which read as a
        # picture gone missing.  It is the card's words, set as a printed card sets them: the type
        # line in its bar with the cost at its end, then the text box with the rules (and the
        # flavour, if there is room), and the power / toughness under it.  The row under the name
        # stays quiet: on the spread it is all a card shows of itself below the next one.  The
        # words are laid out for the size the card lies at on the spread, left-aligned, so a card
        # shrinking onto the spread (or growing off it) keeps them where they are, and has room for
        # all of them when it is there.
        ty, foot = row + 2, h - 2 if h >= 10 else h - 1     # the type bar; the footer row (or the frame)
        pips = [x for sym in card.get("cost", "") for x in _pip(sym)]
        pips = pips if 0 < len(pips) <= w // 3 else []
        cv.fill(1, ty, w - 2, 1, " ", None, bar)
        cv.text(pad, ty, _fit(card.get("type", ""), w - 2 * pad - len(pips) - bool(pips)),
                tuple(0.45 + 0.4 * v for v in edge))
        _put(cv, w - pad - len(pips), ty, [(g, tuple(0.8 * v for v in f), b) for g, f, b in pips])
        cv.fill(2, ty + 1, w - 4, foot - ty - 1, " ", None,
                tint * 0.6 + (np.array([0.05, 0.04, 0.025], np.float32) if old else 0.03))
        rw, rh = rest or (w, h)
        words = self._blurb(card, max(4, min(w, rw) - 6), (rh - 2 if rh >= 10 else rh - 1) - ty - 3)
        for i, (glyphs, ink, plate, under) in enumerate(words[:max(0, foot - ty - 3)]):
            n, y = min(len(glyphs), max(0, w - 4)), ty + 2 + i
            cv.ch[y, 3:3 + n], cv.fg[y, 3:3 + n] = glyphs[:n], ink[:n]
            cv.bg[y, 3:3 + n][plate[:n]] = under[:n][plate[:n]]
        box = card.get("pt") or (f"‹{card['loyalty']}›" if card.get("loyalty") else "")
        if h >= 10 and box and len(box) + 5 <= w:
            cv.text(w - len(box) - 4, h - 2, f" {box} ", TEXT, tint * 3.0 + 0.05)
        return cv

    WORDS = 0.3             # the share of a card's reveal in which its words come up, before its art

    @staticmethod
    def _words(cv, a):
        """A card face (a fresh canvas) with its words - every glyph but its line art - shown only
        `a` (0..1) strongly: sunk into their background, and gone below 0.02."""
        if a >= 1.0:
            return cv
        code = cv.ch.view(np.uint32)
        words = (cv.ch != " ") & ((code < 0x2500) | (code > 0x259F))     # not box drawing, not blocks
        if a <= 0.02:
            cv.ch[words] = " "
        else:
            cv.fg[words] = cv.bg[words] + (cv.fg[words] - cv.bg[words]) * a
        return cv

    @staticmethod
    def _cross(a, b, x):
        """Canvas a turning into canvas b of the same size: a's glyphs sink into their background,
        which becomes b's, and b's rise out of it.  No glyph is ever swapped while it can be seen,
        and what the two have in common (the frame, the name) stays as it is throughout."""
        cv = Canvas(a.w, a.h)
        cv.bg[:] = a.bg + (b.bg - a.bg) * x
        if x < 0.5:
            cv.ch[:], cv.fg[:] = a.ch, a.fg + (cv.bg - a.fg) * (2 * x)
        else:
            cv.ch[:], cv.fg[:] = b.ch, cv.bg + (b.fg - cv.bg) * (2 * x - 1)
        same = a.ch == b.ch
        cv.fg[same] = (a.fg + (b.fg - a.fg) * x)[same]
        return cv

    def _back(self, mode, w, h):
        """The card back at a size (cached: cards_table.Back)."""
        key = (w, h, mode)
        b = self._backs.get(key)
        if b is None:
            while len(self._backs) >= 10:
                self._backs.pop(next(iter(self._backs)))
            b = self._backs[key] = T.Back(w, h, mode)
        return b

    def _wrapper(self, deck, mode):
        """The pack's wrapper for this screen and mode (cached: cards_table.Wrapper)."""
        L = self._lay
        key = (deck.serial, mode, L.pw, L.ph)
        wr = self._wraps.get(key)
        if wr is None:
            while len(self._wraps) >= 2:
                self._wraps.pop(next(iter(self._wraps)))
            code = deck.pack.set_code if deck.pack else "skt"
            wr = self._wraps[key] = T.Wrapper(deck.wrap, L.pw, L.ph, mode, deck.label(L.pw - 12),
                                              seed=deck.look, tint=T.foil_tint(code))
        return wr

    @staticmethod
    def _slab(n):
        """Rows of card edges showing under a pile of n cards: its thickness.  Not a whole number:
        the lowest row is drawn that faintly, so a stack thins card by card."""
        return min(3.0, max(0.0, (n - 1) / 4.5))

    def _stack(self, cv, mode, x, y, w, h, n, fade=1.0, edges=1.0):
        """A face-down stack of n cards: the top card's back, and under its lower edge the edges
        of the cards beneath it (`edges` < 1 thins those: a stack coming out of its wrapper)."""
        self._paste(cv, self._back(mode, w, h).canvas(self.t), x, y, fade=fade)
        thick = self._slab(n)
        for j in range(int(math.ceil(thick))):
            a = fade * edges * min(1.0, thick - j)
            if a > 0.02:
                edge = Canvas(w, 1)
                edge.clear(tuple(T.INK * 0.55))
                edge.text(0, 0, "╰" + "─" * (w - 2) + "╯", tuple(v * (0.66 - 0.17 * j) for v in T.EDGE))
                self._paste(cv, edge, x, y + h + j, fade=a)

    def _edges(self, cv, cards, x, y, w, fade):
        """The edges of the cards under a pile, a row each below (x, y), in their frames' colours."""
        for j, card in enumerate(reversed(cards)):
            a = fade * (1.0 - 0.4 * j)
            if a > 0.02:
                edge = Canvas(w, 1)
                edge.clear(tuple(_frame(card)[1] * 1.4))
                edge.text(0, 0, "╰" + "─" * (w - 2) + "╯", tuple(_frame(card)[3] * (0.8 - 0.25 * j)))
                self._paste(cv, edge, x, y + j, fade=a)

    def _spread(self, deck, count):
        """The cards lying revealed, as one picture: (canvas, mask of the cells it covers, x, y)."""
        S, key = self._slots(deck), (deck.serial, count)
        if self._spread_c is None or self._spread_c[0] != key:
            xs = [p[0] for p in S.pos[:count]]
            x0, y0 = min(xs), S.pos[0][1]
            lay = Canvas(max(xs) + S.sw - x0, S.pos[count - 1][1] + S.sh - y0)
            mask = np.zeros((lay.h, lay.w), bool)
            for i in range(count):
                x, y = S.pos[i][0] - x0, S.pos[i][1] - y0
                lay.blit_canvas(self._mini(deck.cards[i], S.sw, S.sh, S.compact), x, y)
                mask[y:y + S.sh, x:x + S.sw] = True
            self._spread_c = (key, lay, mask, x0, y0)
        return self._spread_c[1:]

    @staticmethod
    def _paste(cv, src, x, y, mask=None, fade=1.0):
        """Put a canvas on the screen at (x, y), clipped; where `mask` allows; `fade` < 1 thins it
        towards what is underneath."""
        x, y = int(x), int(y)
        sx, sy, dx, dy = max(0, -x), max(0, -y), max(0, x), max(0, y)
        w, h = min(src.w - sx, cv.w - dx), min(src.h - sy, cv.h - dy)
        if w <= 0 or h <= 0 or fade <= 0.0:
            return
        s, d = (slice(sy, sy + h), slice(sx, sx + w)), (slice(dy, dy + h), slice(dx, dx + w))
        if mask is None and fade >= 1.0:
            cv.ch[d], cv.fg[d], cv.bg[d] = src.ch[s], src.fg[s], src.bg[s]
            return
        m = np.ones((h, w), bool) if mask is None else mask[s]
        ch, fg, bg = cv.ch[d], cv.fg[d], cv.bg[d]
        if fade >= 1.0:
            ch[m], fg[m], bg[m] = src.ch[s][m], src.fg[s][m], src.bg[s][m]
            return
        half = (ch == "▀")[..., None]                   # the table shows two pixels in such a cell: keep both
        top = np.where(half, fg, bg)
        blank = (src.ch[s] == " ")[..., None]
        nfg = np.where(blank, src.bg[s], src.fg[s]) * fade + top * (1 - fade)
        nbg = src.bg[s] * fade + bg * (1 - fade)
        ch[m] = np.where(blank[..., 0] & half[..., 0], "▀", src.ch[s])[m]
        fg[m], bg[m] = nfg[m], nbg[m]

    @staticmethod
    def _turned(cv, show, x0, y0, k):
        """Draw a card turned so that only k (0..1] of its width faces us, centred on its place,
        a little darker the further round it is."""
        cw, ch = show.w, show.h
        dw = max(1, int(round(cw * k)))
        if dw >= cw:
            Cards._paste(cv, show, x0, y0)
            return
        xs = x0 + (cw - dw) // 2
        a, b = max(0, xs), min(cv.w, xs + dw)
        ys0, ys1 = max(0, y0), min(cv.h, y0 + ch)
        if a >= b or ys0 >= ys1:
            return
        cols = np.minimum(((np.arange(a - xs, b - xs) + 0.5) / dw * cw).astype(int), cw - 1)
        light = 0.55 + 0.45 * k
        rows = slice(ys0 - y0, ys1 - y0)
        cv.ch[ys0:ys1, a:b] = show.ch[rows][:, cols]
        cv.fg[ys0:ys1, a:b] = show.fg[rows][:, cols] * light
        cv.bg[ys0:ys1, a:b] = show.bg[rows][:, cols] * light

    def _titled(self, mode, deck, a=1.0):
        """The card back naming the pack about to be opened (`a` 0..1: how clearly): for screens
        too small for a wrapper."""
        L = self._lay
        cv = self._back(mode, L.cw, L.ch).canvas(self.t)    # (repainted on every call: writing on it is safe)
        lines = [s for s in deck.label(L.cw - 8) if s]
        y = (L.ch - len(lines)) // 2
        for i, s in enumerate(lines if a > 0.02 else ()):
            s = _fit(s, L.cw - 4)
            x0 = max(1, (L.cw - len(s)) // 2 - 1)
            x1 = min(L.cw - 1, x0 + len(s) + 2)
            if 0 < y + i < L.ch - 1:                    # a dark plate keeps the words clear of the pattern
                cv.ch[y + i, x0:x1] = " "
                cv.bg[y + i, x0:x1] += (np.array((0.02, 0.025, 0.05), np.float32) - cv.bg[y + i, x0:x1]) * a
                cv.text(x0 + 1, y + i, s, (0.95, 0.80, 0.52) if i == 0 else (0.62, 0.56, 0.44), alpha=a)
        return cv

    def _cast(self, x, y, w, h, z, k=1.0):
        """The shadow of a thing w x h cells at (x, y) that is lifted z above the table: 0 lies on
        it (a tight dark edge), 1 is held up to the eye (a wide soft one, further off)."""
        T.shade(self._stage, x + 1 + 2.5 * z, 2 * y + 2 + 4 * z, x + w + 1 + 2.5 * z, 2 * (y + h) + 2 + 4 * z,
                2.2 + 5.5 * z, (0.62 - 0.2 * z) * k)

    def _specks(self, cv, mode, x, y, col):
        """Points of light at cell columns x and pixel rows y (arrays), each adding colour `col`."""
        xi, yi = x.astype(int), y.astype(int)
        ok = (xi >= 0) & (xi < cv.w) & (yi >= 0) & (yi < 2 * cv.h) & (col.max(-1) > 0.004)
        xi, yi, col = xi[ok], yi[ok], col[ok]
        r, top = yi // 2, (yi % 2 == 0)[:, None]
        if mode == "blocks":                            # one pixel of the cell's two
            fg = np.where((cv.ch[r, xi] == "▀")[:, None], cv.fg[r, xi], cv.bg[r, xi]) + col * top
            cv.bg[r, xi] = cv.bg[r, xi] + col * ~top
            cv.fg[r, xi], cv.ch[r, xi] = fg, "▀"
        else:                                           # a dot; a rounder one for the brightest
            cv.fg[r, xi] = np.clip(cv.bg[r, xi] + col * 2.4, 0, 1)
            cv.ch[r, xi] = np.where(col.max(-1) > 0.3, "•", "·")

    def _dust(self, cv, mode, warm):
        """Dust in the lamp light: motes drifting slowly, seen only where the light is.  And around
        the pack's prize a few warm ones rising (`warm` 0..1)."""
        w, H, t, m = self.w, 2 * self.h, self.t, self._motes
        a, b = m[:, :28], m[:, 28:]
        x = (a[0] * w + t * (0.2 + 0.45 * a[1]) + 3.0 * np.sin(t * 0.11 + 6.28 * a[2])) % w
        y = (a[2] * H - t * (0.10 + 0.28 * a[3]) + 2.0 * np.sin(t * 0.07 + 6.28 * a[4])) % H
        lit = self._light[y.astype(int) % H, x.astype(int) % w]
        glint = (np.clip(0.10 + 0.13 * np.sin(t * 0.6 + 6.28 * a[4]), 0, 1) * lit * lit).astype(np.float32)
        self._specks(cv, mode, x, y, glint[:, None] * T.LAMP)
        if warm > 0.01:
            L = self._lay
            life = (t * (0.065 + 0.05 * b[1]) + b[0]) % 1.0
            x = np.where(b[2] < 0.5, L.x0 - 3 - 7 * b[3], L.x0 + L.cw + 2 + 7 * b[3]) \
                + 1.6 * np.sin(6.28 * (life * 1.5 + b[4]))
            y = 2 * (L.y0 + L.ch) - 4 - life * (1.8 * L.ch)
            glint = (np.sin(np.pi * life) ** 2 * (0.45 * warm)).astype(np.float32)
            self._specks(cv, mode, x, y, glint[:, None] * (WARM + np.array([0.0, 0.05, 0.04], np.float32)))

    def _caption(self, deck, pos, width, dots=True):
        """What is being opened, as cells: where the cards are from, how far in we are, and (when
        the stack and the spread do not show it) a row of dots for the pack.  A vault hand gathers
        cards from many sets, so there the card's own set and year are named too."""
        n, card = len(deck.cards), deck.cards[pos]
        count, origin, row = f"card {pos + 1} of {n}", "", []
        if deck.pack is None:
            what = "StasisKit originals"
            if deck.stopgap and self.lib is not None:   # filling in for Magic cards: say why, or that they are coming
                status = self._status()
                what += " · " + ("a pack of Magic cards is on its way" if status == "ready" else status)
        elif deck.pack.kind == "vault":
            what = f"The Vault · {deck.pack.set_name}"
            origin = card.get("set_name", "") + (f", {card['year']}" if card.get("year") else "")
        else:
            what = deck.pack.set_name + (f" · {deck.pack.year}" if deck.pack.year else "")
        what, origin = _clean(what), _clean(origin)     # (each cell gets one character: nothing a terminal acts on)
        if dots and n <= 20:
            row = [(" ", None, None)] * 2
            for i, c in enumerate(deck.cards):
                col = RARITY.get(c.get("rarity"), RARITY["common"])[0]
                row.append(("●" if i == pos else "•" if i <= deck.seen else "·",
                            col if i == pos else tuple(v * 0.6 for v in col) if i <= deck.seen else (0.3, 0.3, 0.32),
                            None))
        for parts in ((what, count, origin), (what, count), (count,), (f"{pos + 1}/{n}",)):   # what the width allows
            text = " · ".join(p for p in parts if p)
            if len(text) + len(row) <= width:
                break
        else:
            row = []
        return [(c, None, None) for c in text] + row

    def draw_chars(self, cv, mode):
        w, h, L = self.w, self.h, self._lay
        self._kept = []                                 # (keep_clear(): set below while real art is drawn)
        if not w or L is None or cv.ch.shape != (h, w):
            cv.clear()
            return
        if not self.started:
            self._begin()
        t, deck, sc = self.t, self.deck, self.script
        k, u = sc.at(self.pos)
        name, ci = sc.name[k], sc.card[k]
        n, table = len(deck.cards), sc.table
        card = deck.cards[ci] if ci >= 0 else None
        prize = ci >= 0 and ci == sc.prize
        C = (L.x0, L.y0, L.cw, L.ch)
        held = 1.0 if table else 0.6                    # how far above the table the card in the middle is
        arc = 0.0 if L.tall else min(3.0, h * 0.05)     # rows a card rises on its way across the table
        # Everything on the table, bottom first: (lift or None, x, y, w, h, shadow strength, painter, its
        # arguments).  `lift` gives the thing its shadow; the painters run once the table is drawn.
        things = []
        glow = tone = None                              # the light of the card on show: its art's, or its frame's
        art = warm = hush = 0.0                         # art arrived, the prize's warmth, the hush before it
        ending, lit = (), None                          # the ending's miniatures, and the one to light up
        if name in ("arrive", "sealed", "tear", "relax", "unwrap"):
            wr = self._wrapper(deck, mode)
            seam = relax = lift = 0.0
            fade, come, dy, z, out = 1.0, 1.0, 0, (0.7 if table else held), 0.0
            if name == "arrive":                        # in from beyond the top edge: unhurried, appearing as it comes
                dy, z = -int(round((1.0 - _ease(u)) * (L.py + L.ph + 4))), z + 0.5 * (1.0 - _ease(u))
                come = float(smoothstep(0.0, 0.5, u))
            elif name == "tear":
                seam = _ease(u)
            elif name == "relax":
                seam, relax, lift = 1.0, _ease(u), _ease(u)
            elif name == "unwrap":                      # down and off the cards, thinning as it leaves
                seam = relax = lift = 1.0
                dy, fade = int(round(_in(u) * (h - L.py + 2))), 1.0 - float(smoothstep(0.55, 1.0, u))
                out = float(smoothstep(0.0, 0.4, u))    # how far the stack has come out from under it
            # the stack itself: under the wrapper once that is open (it shows where the top has come
            # away), and all along under a band, which leaves it bare
            band = wr.kind == "band"
            if band or name in ("relax", "unwrap"):
                y, thick = L.y0 + (dy if name == "arrive" else 0), (n if table else 1)
                things.append((z, L.x0, y, L.cw, L.ch + round(self._slab(thick)), come if band else out, self._stack,
                               (cv, mode, L.x0, y, L.cw, L.ch, thick, come, 1.0 if band else out)))
            things.append((None if band else z, L.px, L.py + dy, L.pw, L.ph, fade * come * (1.0 - out), wr.draw,
                           (cv, L.px, L.py + dy, t, seam, relax, lift, fade * come)))
        elif name == "title":                           # (the words come and go gently)
            a = float(smoothstep(0.0, 0.2, u) * (1.0 - smoothstep(0.85, 1.0, u)))
            things.append((held, *C, 1.0, self._paste, (cv, self._titled(mode, deck, a), L.x0, L.y0)))
        elif name == "settle":                          # the stack is set down in its place
            e = _ease(u)
            x, y, bw, bh = _mix(C, (L.sx, L.sy, L.mw, L.mh), e)
            things.append((0.7 * (1.0 - e), x, y, bw, bh + round(self._slab(n)), 1.0, self._stack,
                           (cv, mode, x, y, bw, bh, n)))
        elif table and name in ("tidy", "summary", "gather", "away"):
            S, rects = self._slots(deck), []
            if name in ("gather", "away"):              # the gathered pile has a thickness: card edges under it
                k = float(smoothstep(0.55, 1.0, u)) if name == "gather" else 1.0 - float(smoothstep(0.5, 1.0, u))
                x = S.pile[0] + (int(round(_in(u) * (w - S.pile[0] + 2))) if name == "away" else 0)
                things.append((None, x, S.pile[1] + S.lh, S.lw, 2, k, self._edges,
                               (cv, deck.cards[-3:-1], x, S.pile[1] + S.lh, S.lw, k)))
            for i in range(n):
                a, b = (*S.pos[i], S.sw, S.sh), (*S.list[i], S.lw, S.lh)
                fade, hot, compact, bare = 1.0, 1.0, S.lh < 3, False
                if name == "tidy":                      # one after another, the first card leading
                    v = _ease(u * 1.4 - 0.4 * i / max(1, n - 1))
                    r, hot, compact = _mix(a, b, v), v, (S.compact if v < 0.5 else S.lh < 3)
                    bare = 0.0 < v and i < n - 1        # (coming out from under the next: no words in pieces)
                elif name == "summary":
                    r = b
                elif name == "gather":
                    r, hot = _mix(b, (*S.pile, S.lw, S.lh), _ease(u)), 1.0 - _ease(u)
                else:                                   # away: the pile slides off to the right
                    if i < n - 2:
                        continue
                    r = (S.pile[0] + int(round(_in(u) * (w - S.pile[0] + 2))), S.pile[1], S.lw, S.lh)
                    fade, hot = 1.0 - float(smoothstep(0.5, 1.0, u)), 0.0
                rects.append(r)
                typed = hot if name != "away" else 0.0  # (the list's rows also say what each card is)
                if i == sc.prize and hot > 0:           # the prize: picked out, in a pool of warm light
                    lit = (r, hot * (0.85 + 0.15 * math.sin(t * 0.9)))
                mini = self._mini(deck.cards[i], r[2], r[3], compact, hot if i == sc.prize else 0.0, typed, bare,
                                  (S.sw, S.sh))
                things.append((None, *r, fade, self._paste, (cv, mini, r[0], r[1], None, fade)))
            ending = (rects, 1.0 if name != "away" else 1.0 - float(smoothstep(0.5, 1.0, u)))
        else:                                           # a card's own steps
            if table:
                left, done = sc.on_stack(self.pos), sc.on_spread(self.pos)
                if left > 0:                            # (it thins as a card comes away, not at a stroke)
                    thick = left + (1.0 - _ease(u) if name in ("lift", "deal") else 0.0)
                    things.append((0.0, L.sx, L.sy, L.mw, L.mh + round(self._slab(thick)), 1.0, self._stack,
                                   (cv, mode, L.sx, L.sy, L.mw, L.mh, thick)))
                if done > 0:
                    lay, mask, sx, sy = self._spread(deck, done)
                    things.append((0.0, sx, sy, lay.w, lay.h, 1.0, self._paste, (cv, lay, sx, sy, mask)))
            elif name in ("wait", "turn", "unturn", "away") and (ci < n - 1 or name in ("wait", "away")):
                dy = int(round(_in(u) * (h - L.y0 + 2))) if name == "away" else 0      # the cards still to come
                fade = 1.0 - float(smoothstep(0.5, 1.0, u)) if name == "away" else 1.0
                things.append((held, L.x0, L.y0 + dy, L.cw, L.ch, fade, self._paste,
                               (cv, self._back(mode, L.cw, L.ch).canvas(t), L.x0, L.y0 + dy, None, fade)))
            if name == "wait":
                hush = _ease(u) if prize else 0.0
            elif name == "lift":                        # off the stack, up to the eye, in a shallow arc
                e = _ease(u)
                x, y, bw, bh = _mix((L.sx, L.sy, L.mw, L.mh), C, e)
                y -= int(round(arc * math.sin(math.pi * e)))
                things.append((e, x, y, bw, bh, 1.0, self._paste, (cv, self._back(mode, bw, bh).canvas(t), x, y)))
                hush = float(prize)
            elif name in ("turn", "unturn"):            # over: its back until it is edge-on, then its face
                e = _ease(u) if name == "turn" else 1.0 - _ease(u)
                kk = max(abs(math.cos(math.pi * e)), 1.0 / L.cw)
                # (the face comes round without its words: dropping columns would break them up)
                show = self._back(mode, L.cw, L.ch).canvas(t) if e < 0.5 else \
                    self._face(card, mode, L.cw, L.ch, 0.0, 0.0)[0]
                dw = max(1, int(round(L.cw * kk)))
                things.append((held, L.x0 + (L.cw - dw) // 2, L.y0, dw, L.ch, 1.0, self._turned,
                               (cv, show, L.x0, L.y0, kk)))
                hush = float(prize and name == "turn")
            elif name in ("reveal", "glow", "rest", "leave"):
                # Lying flat, first its words come up, then its art arrives.  Leaving, first the art
                # goes; only then does the face simplify to its miniature (where there is a spread to
                # go to) or its words fade (where it turns face down in place).  So the art is never
                # seen without its credits, and no word is seen broken.
                words, w0 = 1.0, self.WORDS
                if name == "reveal":
                    words, art = float(smoothstep(0.0, w0, u)), _ease((u - w0) / (1.0 - w0))
                elif name == "leave":
                    art = 1.0 - _ease(u / (0.5 if table else 0.7))
                    words = 1.0 if table else 1.0 - float(smoothstep(0.7, 1.0, u))
                else:
                    art = 1.0
                art *= 1.0 - float(smoothstep(0.0, 0.45, self.veil))    # (a clearing table: the art goes first)
                face, f = self._face(card, mode, L.cw, L.ch, art, words)
                if art > 0.0 and f.img is not None:     # real art on screen: overlays must leave the whole face be
                    self._kept = [C]
                if name == "leave" and table and u > 0.5:
                    S = self._slots(deck)
                    face = self._cross(face, self._mini(card, L.cw, L.ch, rest=(S.sw, S.sh)), _ease((u - 0.5) / 0.5))
                # lying flat it is a little nearer the table than while it turned: its shadow tightens
                lie = held - 0.22 * (_ease(u) if name == "reveal" else 1.0)
                things.append((lie, *C, 1.0, self._paste, (cv, face, L.x0, L.y0)))
                glow, tone = f.glow, _frame(card)[0]
                if prize:
                    hush = 1.0 - _ease(u) if name == "reveal" else 0.0
                    warm = _ease(u) if name == "glow" else 1.0 if name == "rest" else \
                        1.0 - _ease(u) if name == "leave" else 0.0
            elif name == "aside":                       # down onto the spread, shrinking to its miniature
                S, e = self._slots(deck), _ease(u)
                x, y, bw, bh = _mix(C, (*S.pos[ci], S.sw, S.sh), e)
                y -= int(round(arc * math.sin(math.pi * e)))
                things.append((0.78 * (1.0 - e), x, y, bw, bh, 1.0, self._paste,
                               (cv, self._mini(card, bw, bh, S.compact and e > 0.8, rest=(S.sw, S.sh)), x, y)))
            elif name == "deal":                        # passed over: straight across, turning on the way
                S, e = self._slots(deck), _ease(u)
                x, y, bw, bh = _mix((L.sx, L.sy, L.mw, L.mh), (*S.pos[ci], S.sw, S.sh), e)
                y -= int(round(2.0 * math.sin(math.pi * u)))
                kk = max(abs(math.cos(math.pi * e)), 1.0 / bw)
                show = self._back(mode, bw, bh).canvas(t) if e < 0.5 else \
                    self._words(self._mini(card, bw, bh, S.compact, rest=(S.sw, S.sh)), float(smoothstep(0.9, 1.0, kk)))
                dw = max(1, int(round(bw * kk)))
                things.append((0.5 * math.sin(math.pi * u), x + (bw - dw) // 2, y, dw, bh, 1.0, self._turned,
                               (cv, show, x, y, kk)))
        # the table: lamp light (breathing slowly; a little lower before the prize), the light of
        # the card on show, the prize's warmth; then every shadow
        breath = 1.0 + 0.03 * math.sin(t * 0.52) + 0.012 * math.sin(t * 0.83 + 1.3)
        S = self._stage
        np.multiply(self._table, breath * (1.0 - 0.16 * hush), out=S)
        if art > 0 and glow is not None:                # real art throws its own colours on the table
            S += glow * (art * (0.94 + 0.06 * math.sin(t * 0.41)))
        elif art > 0 and tone is not None:              # the originals a glow in their frame's colour
            S += self._near * (tone * (0.05 * art))
        if warm > 0:
            S += self._near * (WARM * (0.11 * warm * (0.93 + 0.07 * math.sin(t * 0.9))))
        for z, x, y, bw, bh, ks, _, _ in things:
            if z is not None:
                self._cast(x, y, bw, bh, z, ks)
        if ending:
            T.shade_all(S, [(x + 1, 2 * y + 2, x + bw + 1, 2 * (y + bh) + 2) for x, y, bw, bh in ending[0]],
                        2.2, 0.62 * ending[1])
        if lit is not None:
            (x, y, bw, bh), amount = lit
            T.light(S, x, 2 * y, x + bw, 2 * (y + bh), 9.0, WARM * (0.16 * amount))
        if mode == "blocks":
            cv.blit_pixels(S, "blocks")
        else:                                           # ASCII: the table is colour only, glyphs are for things
            cv.ch[:] = " "
            cv.fg[:] = 0.0
            np.multiply(S[0::2] + S[1::2], 0.5, out=cv.bg)
        self._dust(cv, mode, warm)
        if table and name in ("tidy", "summary", "gather"):     # the summary's title, under the cards
            clear = self._slots(deck).clear                     # (once the cards are out of its way)
            a = float(smoothstep(clear, 1.0, u)) if name == "tidy" else 1.0 if name == "summary" \
                else 1.0 - _ease(u * 1.6)
            head, sub = deck.title()
            head, ty = (" ".join(head) if len(head) * 2 <= w - 8 else head), self._slots(deck).ty
            if a > 0.02:                                # (words too faint to see are not written at all)
                cv.text((w - min(len(head), w - 4)) // 2, ty, _fit(head, w - 4), (0.93, 0.84, 0.66), alpha=a)
                cv.text((w - min(len(sub), w - 4)) // 2, ty + 1, _fit(sub, w - 4), (0.52, 0.50, 0.47), alpha=a)
            tally, by = deck.tally(), self._slots(deck).by
            x = (w - sum(len(s) for s, _ in tally)) // 2
            for s, col in tally if by < h and x >= 0 and a > 0.02 else ():
                cv.text(x, by, s, col, alpha=a)
                x += len(s)
        for _, _, _, _, _, _, paint, args in things:
            paint(*args)
        if self._grace > 0.0 and self._waited > 1.05 and self._fetching().startswith("fetching"):
            words = self._fetching()                    # the table is waiting for the first pack: say so, quietly
            cv.text((w - len(words)) // 2, min(h - 1, L.y0 + L.ch), words[:w], (0.42, 0.40, 0.37),
                    alpha=min(1.0, self._waited - 1.0))
        # the caption under a card that is face up
        if art > 0.02:
            cy = L.y0 + L.ch + (1 if L.y0 + L.ch + 2 < h else 0)
            cy = cy if cy < h else L.y0 - 1
            if 0 <= cy < h:
                cells = self._caption(deck, ci, w - 2, dots=not table)[:max(0, w - 2)]
                x = (w - len(cells)) // 2
                for i, (c, col, _) in enumerate(cells):
                    if c != " " and 0 <= x + i < w:
                        cv.ch[cy, x + i] = c
                        cv.fg[cy, x + i] = cv.bg[cy, x + i] + (np.array(col or (0.42, 0.44, 0.47), np.float32)
                                                               - cv.bg[cy, x + i]) * art
        if self.veil > 0.45:                            # the table clearing for another source of cards:
            v = _ease((self.veil - 0.45) / 0.55)        # everything on it thins away (art has gone before)
            top, bot = self._table[0::2] * breath, self._table[1::2] * breath
            if mode != "blocks":
                top = bot = (top + bot) * 0.5
            cv.fg += (top - cv.fg) * v
            cv.bg += (bot - cv.bg) * v
