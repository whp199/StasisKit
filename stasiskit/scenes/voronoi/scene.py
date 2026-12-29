# SPDX-License-Identifier: AGPL-3.0-or-later
"""VORONOI VINES — Sitting in the garden outside the StasisArk chapel, watching
procedural non-overlapping Voronoi vines creep over morphing stained glass.

Composites:
- Baked exterior StasisArk chapel facade, Gothic lancets & rose oculus, weathered
  mossy ashlar stone, sky, moon, and grounded foreground garden (`chapel.py`).
- Continuously morphing jewel-toned Voronoi stained glass & real-time colored
  light spill onto stone bevels, sill, and grass (`glass.py`).
- 5-stage procedural non-overlapping Voronoi vine forest with curled tendrils,
  petioles, backlit translucent veined leaves, layered blossoms, berry buds, and
  drifting vesper petals (`vines.py`).
- Drifting garden fireflies / sunbeam motes, half-res atmospheric bloom, highlight
  shoulder tone-mapping, flagship dual-mode blocks/ASCII polish, and reactive
  `chapel_garden` audio (`bloom`, `gust`, `morph`).
"""

from collections import OrderedDict
import math

import numpy as np

from ..base import Scene
from . import chapel
from .glass import StainedGlass
from .palettes import (
    F32,
    VARIANTS,
    blur_rgb,
    get_palette,
    half_downsample,
    shoulder,
)
from .vines import VineSimulation

TAU = 2.0 * math.pi
CACHE_MAX = 8
CACHE_BYTES = 32 << 20    # 32 MB LRU budget for baked chapel layouts
SETTLE = 0.30             # seconds to stretch last frame during active window drag


def _layout_bytes(layout):
    return sum(
        a.nbytes for a in vars(layout).values() if isinstance(a, np.ndarray)
    )


class VoronoiVines(Scene):
    key = "voronoi"
    title = "VORONOI VINES"
    subtitle = "chapel garden & morphing stained glass"
    kind = "pixels"
    variants = VARIANTS
    ambience = "chapel_garden"
    # Flagship tonal ramp (matching Cathedral's calm gradation: dark night sky & deep
    # shadowed stone stay quiet colored blanks; glyphs sculpt light, glass, vines & blooms)
    ramp = " .,:;-=+*oO#%@"
    bgfill = 0.34
    gamma = 0.86
    floor = 0.12
    edges = 0.0

    def __init__(self, app=None, seed=None):
        super().__init__(app=app, seed=seed)
        self._seed = int(self.rng.integers(1 << 30))
        self._layout_cache = OrderedDict()
        self._layout = None
        self._glass = None
        self._vines = None
        self._sim_shape = None      # (H, W) of active _glass / _vines
        self._vig_shape = None
        self._vignette = None
        self._vig_variant = None
        self._last = None           # last rendered RGB frame (for resize settle stretch)
        self._resized_t = -1e9
        self._prepared = False

        # Live atmospheric state
        self._wind = 0.0
        self._morph_pulse = 0.0
        self._morph_cd = 2.0
        self._gust_pan_phase = float(self.rng.uniform(0.0, TAU))
        self._pending_morph_emit = False
        self._last_vines_delta = None   # cached per-frame vine/floral delta mask for ASCII separation
        self._last_spill_rgb = None     # cached spill for ASCII grass tip hints

        # Drifting garden fireflies / morning pollen motes (normalized coords 0..1)
        self._n_flies = 20
        self._init_fireflies()

    def _init_fireflies(self):
        r = np.random.default_rng(self._seed ^ 0x51A7F)
        n = self._n_flies
        self._fx = r.uniform(0.06, 0.94, n).astype(np.float64)
        self._fy = r.uniform(0.24, 0.93, n).astype(np.float64)
        self._fvx = r.uniform(-0.012, 0.012, n).astype(np.float64)
        self._fvy = r.uniform(-0.008, 0.006, n).astype(np.float64)
        self._fph = r.uniform(0.0, TAU, n).astype(np.float64)
        self._fblink = r.uniform(0.55, 1.35, n).astype(np.float64)
        self._fsize = r.uniform(0.75, 1.25, n).astype(F32)
        self._fly_screen = []   # [(x, y, intensity)] cached for ASCII overlay

    # ------------------------------------------------------------------ lifecycle
    def resize(self, w, h):
        self._layout = None
        self._resized_t = self.t
        self._prepared = False

    def on_variant(self):
        self._layout = None
        self._vig_variant = None
        self._last = None
        if self._vines is not None:
            self._vines.set_palette(get_palette(self.variant_name))

    def on_enter(self):
        self._morph_cd = min(self._morph_cd, 2.0)

    def on_exit(self):
        # Keep only the active layout cached when leaving the view
        keep = (self.variant_name, self.h * 2, self.w)
        for k in [k for k in self._layout_cache if k != keep]:
            del self._layout_cache[k]

    def prepare(self, timeout=20.0):
        """Synchronously bake layout, glass, and vines (used by --snapshot and previews)."""
        if self.w > 0 and self.h > 0:
            self._ensure_world()
            self._prepared = True
        return True

    def _get_layout(self, H, W, variant_name):
        key = (variant_name, H, W)
        lay = self._layout_cache.get(key)
        if lay is not None:
            self._layout_cache.move_to_end(key)
            return lay
        # Deterministic per-(seed, H, W) RNG so switching variants preserves star/grass placement
        lay_rng = np.random.default_rng((self._seed ^ (H * 73856093) ^ (W * 19349663)) & 0x7FFFFFFF)
        lay = chapel.build_chapel(H, W, variant_name, lay_rng)
        self._layout_cache[key] = lay
        while len(self._layout_cache) > 1 and (
            len(self._layout_cache) > CACHE_MAX
            or sum(_layout_bytes(v) for v in self._layout_cache.values()) > CACHE_BYTES
        ):
            self._layout_cache.popitem(last=False)
        return lay

    def _ensure_world(self):
        H, W = self.h * 2, self.w
        if H <= 0 or W <= 0:
            return None
        pal = get_palette(self.variant_name)
        if self._layout is None or self._layout.H != H or self._layout.W != W or self._layout.variant != pal.name:
            self._layout = self._get_layout(H, W, pal.name)
        if self._sim_shape != (H, W) or self._glass is None or self._vines is None:
            self._sim_shape = (H, W)
            grng = np.random.default_rng((self._seed ^ 0x1A2B3C) & 0x7FFFFFFF)
            vrng = np.random.default_rng((self._seed ^ 0x4D5E6F) & 0x7FFFFFFF)
            self._glass = StainedGlass(H, W, self._layout, pal, grng)
            self._vines = VineSimulation(H, W, self._layout, pal, vrng)
            # Catch up glass/vines gently if resizing after scene has already been running
            if self.t > 0.0:
                self._glass.update(min(self.t, 0.1))
        else:
            self._vines.set_palette(pal)
            self._vines.layout = self._layout
        return self._layout

    def _get_vignette(self, H, W, pal):
        if self._vig_shape != (H, W) or self._vig_variant != pal.name or self._vignette is None:
            self._vig_shape = (H, W)
            self._vig_variant = pal.name
            ys, xs = np.mgrid[0:H, 0:W].astype(F32)
            nx = ((xs + F32(0.5)) / F32(max(1, W)) - F32(0.5)) * F32(2.0)
            ny = ((ys + F32(0.5)) / F32(max(1, H)) - F32(0.5)) * F32(2.0)
            r = np.hypot(nx * F32(0.92), ny * F32(1.02)) * F32(0.70710678)
            v = F32(1.0) - F32(pal.vignette_strength) * np.clip((r - F32(0.38)) * F32(1.0 / 0.62), F32(0.0), F32(1.0)) ** F32(1.6)
            self._vignette = v[..., None].astype(F32)
        return self._vignette

    # ------------------------------------------------------------------ update
    def update(self, dt):
        dt = float(dt)
        if not math.isfinite(dt) or dt < 0.0:
            dt = 0.0
        dt = min(dt, 0.25)
        super().update(dt)
        if self.w <= 0 or self.h <= 0:
            return

        # Defer heavy rebuild during rapid live window dragging until SETTLE elapses
        H, W = self.h * 2, self.w
        key = (self.variant_name, H, W)
        settling = (
            self._layout is None
            and not self._prepared
            and self._last is not None
            and (self.t - self._resized_t) < SETTLE
            and key not in self._layout_cache
        )
        if not settling:
            self._ensure_world()

        if self._glass is not None:
            self._glass.update(dt)

        if self._vines is not None:
            events = self._vines.update(dt)
            w = float(getattr(self._vines, "wind", 0.0))
            self._wind = max(-2.0, min(2.0, w)) if math.isfinite(w) else 0.0
            self._emit_vine_events(events)

        # Rate-limited morph audio shimmer when stained glass glides into a new plate
        self._morph_cd = max(0.0, self._morph_cd - dt)
        if self._pending_morph_emit and self._morph_cd <= 0.0:
            s = max(0.0, min(1.0, float(self._morph_pulse)))
            if math.isfinite(s) and s > 0.25:
                self.emit("morph", layer="ambience", strength=round(s, 3))
                self._morph_cd = 6.5
            self._pending_morph_emit = False

        # Drift garden fireflies / sunbeam motes gently with the breeze
        self._gust_pan_phase = (self._gust_pan_phase + dt * 0.19) % TAU
        tw = float(self.t) % 62831.85307179586
        w_push = self._wind * 0.016
        self._fx = (self._fx + (self._fvx + w_push + 0.008 * np.sin(tw * 0.55 + self._fph)) * dt) % 1.0
        self._fy = self._fy + (self._fvy + 0.006 * np.cos(tw * 0.42 + self._fph * 1.3)) * dt
        # Keep fireflies floating peacefully within the chapel garden air (0.14..0.95)
        low_b = self._fy < 0.14
        hi_b = self._fy > 0.95
        if low_b.any():
            self._fy[low_b] = 0.14
            self._fvy[low_b] = np.abs(self._fvy[low_b])
        if hi_b.any():
            self._fy[hi_b] = 0.95
            self._fvy[hi_b] = -np.abs(self._fvy[hi_b])

    def _emit_vine_events(self, events):
        if not events:
            return
        highlights = getattr(self._vines, "highlights", None) or ()
        W = max(1.0, float(self.w))
        H = max(1.0, float(self.h * 2))
        for item in events:
            if not isinstance(item, (tuple, list)) or len(item) < 2:
                continue
            name, strength = item[0], item[1]
            try:
                s = float(strength)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(s) or s <= 0.01:
                continue
            s = max(0.0, min(1.0, s))
            if name == "bloom":
                kw = {"layer": "ambience", "strength": round(s, 3)}
                if highlights:
                    # Pick an active highlight position for organic stereo pan & height-based pitch
                    hx, hy = highlights[0][0], highlights[0][1]
                    if math.isfinite(hx) and math.isfinite(hy):
                        kw["pan"] = round(max(-0.85, min(0.85, (hx / W) * 2.0 - 1.0)), 3)
                        kw["pitch"] = round(max(0.0, min(1.0, 1.0 - hy / H)), 3)
                self.emit("bloom", **kw)
            elif name == "gust":
                pan = round(0.55 * math.sin(self._gust_pan_phase), 3)
                self.emit("gust", layer="ambience", strength=round(s, 3), pan=pan)

    # ------------------------------------------------------------------ rendering helpers
    def _draw_stars(self, buf, layout, pal, tw):
        stars = layout.stars
        if stars is None or stars.shape[0] == 0:
            return
        H, W = buf.shape[:2]
        sx = np.clip(np.floor(stars[:, 0]).astype(np.int32), 0, W - 1)
        sy = np.clip(np.floor(stars[:, 1]).astype(np.int32), 0, H - 1)
        base_b = stars[:, 2]
        ph = stars[:, 3].astype(np.float64)
        twinkle = (0.35 + 0.65 * (0.5 + 0.5 * np.sin((tw * 1.45 + ph) % TAU))).astype(F32)
        amp = base_b * twinkle * F32(0.82)
        np.add.at(buf, (sy, sx), pal.star_col[None, :] * amp[:, None])

    def _draw_fireflies(self, buf, layout, pal, tw, mode):
        H, W = buf.shape[:2]
        self._fly_screen = []
        if H < 12 or W < 20:
            return
        n = min(self._n_flies, max(6, int(round(math.sqrt(H * W) * 0.16))))
        is_day = not pal.has_moon
        # In sunlit morning cloister (verriere), fireflies become gentle drifting sunbeam pollen
        rad_base = max(1.1, min(2.4, min(H, W) * 0.017))
        col = pal.firefly_col
        lpos = layout.lantern_pos

        for k in range(n):
            px = float(self._fx[k]) * W
            py = float(self._fy[k]) * H
            # Gently pull a couple of fireflies to drift in a wide lazy orbit around the garden lantern
            if lpos is not None and k < 2:
                ang = (tw * (0.42 + 0.19 * k) + float(self._fph[k])) % TAU
                orbit_r = max(6.0, min(H, W) * (0.085 + 0.04 * k))
                px = lpos[0] + math.cos(ang) * orbit_r
                py = lpos[1] - 3.5 + math.sin(ang * 1.25) * orbit_r * 0.55

            if not (0.0 <= px < W and 0.0 <= py < H):
                continue

            blink_s = math.sin((tw * float(self._fblink[k]) + float(self._fph[k])) % TAU)
            if is_day:
                inten = 0.25 + 0.35 * (0.5 + 0.5 * blink_s)
            else:
                # Bioluminescent slow pulse (off -> warm glow -> off)
                pulse = max(0.0, blink_s)
                inten = (pulse ** 1.7) * 0.92 + 0.06

            if inten < 0.08:
                continue

            if inten > 0.36:
                self._fly_screen.append((px, py, inten))

            r = rad_base * float(self._fsize[k])
            R = int(math.ceil(r * 2.2))
            x0 = max(0, int(math.floor(px)) - R)
            x1 = min(W, int(math.ceil(px)) + R + 1)
            y0 = max(0, int(math.floor(py)) - R)
            y1 = min(H, int(math.ceil(py)) + R + 1)
            if x0 >= x1 or y0 >= y1:
                continue
            ys, xs = np.mgrid[y0:y1, x0:x1].astype(F32)
            dx = xs + F32(0.5) - F32(px)
            dy = ys + F32(0.5) - F32(py)
            d2 = dx * dx + dy * dy
            core = np.exp(-d2 * F32(1.0 / max(0.32, (r * 0.48) ** 2)))
            halo = np.exp(-d2 * F32(1.0 / max(1.0, (r * 1.35) ** 2))) * F32(0.30 if mode == "blocks" else 0.18)
            g = (core + halo) * F32(inten * (0.78 if is_day else 1.05))
            buf[y0:y1, x0:x1] += col[None, None, :] * g[..., None]

    # ------------------------------------------------------------------ render
    def draw_pixels(self, mode="blocks"):
        img = self.image()
        H, W = img.shape[:2]
        if H <= 0 or W <= 0:
            return img

        key = (self.variant_name, H, W)
        if (
            self._layout is None
            and not self._prepared
            and self._last is not None
            and (self.t - self._resized_t) < SETTLE
            and key not in self._layout_cache
        ):
            src = self._last
            img[:] = src[(np.arange(H) * src.shape[0]) // H][:, (np.arange(W) * src.shape[1]) // W]
            return img

        layout = self._ensure_world()
        if layout is None:
            img[:] = F32(0.0)
            return img

        pal = get_palette(self.variant_name)
        tf = float(self.t) if math.isfinite(float(self.t)) else 0.0
        tw = tf % 62831.85307179586
        blocks = (mode == "blocks")

        # 1. Static chapel facade, mossy ashlar stone, sky, moon & distant cypresses
        img[:] = layout.static_rgb

        # 2. Twinkling stars in open sky
        self._draw_stars(img, layout, pal, tw)

        # 3. Continuously morphing Voronoi stained glass + real-time colored light spill
        glass_rgb, spill_rgb, morph_pulse = self._glass.render(tf, layout, pal)
        self._morph_pulse = morph_pulse
        self._last_spill_rgb = spill_rgb
        if morph_pulse > 0.36 and self._morph_cd <= 0.0:
            self._pending_morph_emit = True

        if blocks:
            img += glass_rgb
            img += spill_rgb
        else:
            # In ASCII mode, keep stone masonry quieter than stained glass & vines so the
            # three Gothic pointed arches and creeping foliage read with crisp separation
            # (especially in sunlit daytime `verriere`, where raw stone rivals glass brightness).
            stone_scale = F32(0.58 if not pal.has_moon else 0.78)
            fac = layout.facade_mask[..., None]
            img *= (F32(1.0) - fac * (F32(1.0) - stone_scale))
            img += glass_rgb * F32(1.08)
            img += spill_rgb * F32(0.62)

        # 4. Creeping non-overlapping Voronoi vines, backlit leaves, blossoms, buds & petals
        before_vines = None if blocks else img.copy()
        self._vines.render(img, glass_rgb, layout, tf, mode=mode)
        if not blocks:
            # Track where vines/blossoms actually painted so ASCII overlay never overwrites them
            self._last_vines_delta = np.abs(img - before_vines).max(axis=-1)
        else:
            self._last_vines_delta = None

        # 5. Grounded foreground garden border, swaying grass & wrought-iron garden lantern
        chapel.draw_foreground(img, spill_rgb, tf, layout, pal, wind=self._wind)

        # 6. Drifting garden fireflies / morning pollen motes
        self._draw_fireflies(img, layout, pal, tw, mode)

        # 7. Half-resolution atmospheric bloom on stained glass, lantern, fireflies & bright blooms
        if pal.bloom_gain > 0.01 and H >= 12 and W >= 16:
            size_scale = min(1.0, 0.35 + min(H, W) / 110.0)
            b_gain = pal.bloom_gain * (0.62 if blocks else 0.22) * size_scale
            # Extract soft emissive highlights + stained glass transmission halo
            thresh = F32(0.62 if pal.glow_mode else 0.74)
            em = np.maximum(img - thresh, F32(0.0)) + glass_rgb * F32(0.20)
            em_half = half_downsample(em)
            r_blur = max(1, min(6, int(round(min(H, W) / 28.0))))
            bl = blur_rgb(em_half, r_blur, passes=2) * F32(b_gain)
            bl_up = np.repeat(np.repeat(bl, 2, axis=0), 2, axis=1)[:H, :W]
            img += bl_up

        # 8. Gentle atmospheric vignette + chroma-preserving asymptotic highlight shoulder
        img *= self._get_vignette(H, W, pal)
        shoulder(img, knee=0.68)

        if not np.isfinite(img).all():
            np.nan_to_num(img, copy=False, nan=0.0, posinf=0.99, neginf=0.0)
            np.clip(img, F32(0.0), F32(0.996), out=img)

        self._last = img
        return img

    def draw_overlay(self, cv, mode="blocks"):
        """Handcrafted ASCII-mode polish:
        - Calm truecolor sky, distant trees/wall, and shadowed foreground garden border
          (eliminating noisy bottom-corner & daytime-sky dot banding).
        - Softly rounded ASCII lunar disc (no boxy halo rectangle).
        - Crisp Gothic roofline & pointed-arch stone framing so the 3 lancets + rose
          read unmistakably across all 4 variants (including sunlit `verriere`).
        - Twinkling sky stars, floral stamen glints, fireflies, and lantern spark.

        Blocks mode renders pure pixel-crisp half-blocks with zero overlay noise.
        """
        if mode != "ascii" or self._layout is None or cv.h < 10 or cv.w < 20:
            return

        layout = self._layout
        pal = get_palette(self.variant_name)
        tf = float(self.t) if math.isfinite(float(self.t)) else 0.0
        tw = tf % 62831.85307179586
        H, W = layout.H, layout.W

        if self._last is not None and self._last.shape == (H, W, 3) and H == cv.h * 2 and W == cv.w:
            ch_h, ch_w = cv.h, cv.w
            cell_sky = (layout.sky_mask[0::2] + layout.sky_mask[1::2]) * F32(0.5)
            cell_fac = (layout.facade_mask[0::2] + layout.facade_mask[1::2]) * F32(0.5)
            cell_win = (layout.window_mask[0::2] + layout.window_mask[1::2]) * F32(0.5)
            cell_fg = (layout.fg_mask[0::2] + layout.fg_mask[1::2]) * F32(0.5)
            cell_rgb = (self._last[0::2] + self._last[1::2]) * F32(0.5)
            cell_lum = (
                cell_rgb[..., 0] * F32(0.2126)
                + cell_rgb[..., 1] * F32(0.7152)
                + cell_rgb[..., 2] * F32(0.0722)
            )
            if self._last_vines_delta is not None and self._last_vines_delta.shape == (H, W):
                cell_vine = np.maximum(self._last_vines_delta[0::2], self._last_vines_delta[1::2])
            else:
                cell_vine = np.zeros((ch_h, ch_w), dtype=F32)

            # 0a. Calm open-sky cells & soft halos -> smooth truecolor blanks
            calm_sky = cell_sky > F32(0.65)
            if calm_sky.any():
                cv.ch[calm_sky] = " "
                cv.bg[calm_sky] = cell_rgb[calm_sky]
                cv.fg[calm_sky] = F32(0.0)

            # 0b. Softly rounded ASCII moon disc (tapered rim glyphs, bg blended seamlessly into halo)
            if pal.has_moon:
                moon_cells = calm_sky & (cell_lum > F32(0.50))
                if moon_cells.any():
                    ml = cell_lum[moon_cells]
                    mg = np.where(ml > F32(0.80), "@",
                         np.where(ml > F32(0.70), "O",
                         np.where(ml > F32(0.60), "o", "·")))
                    cv.ch[moon_cells] = mg
                    cv.bg[moon_cells] = cell_rgb[moon_cells] * F32(0.88)
                    cv.fg[moon_cells] = np.clip(pal.moon_col[None, :] * F32(1.06), F32(0.0), F32(1.0))

            # 0c. Calm distant cypresses / low outer garden walls flanking the chapel
            #     (not chapel facade, not stained glass, not vines, not foreground lantern)
            distant_bg = (
                (cell_sky <= F32(0.65))
                & (cell_fac < F32(0.18))
                & (cell_win < F32(0.10))
                & (cell_fg < F32(0.22))
                & (cell_vine < F32(0.08))
            )
            if distant_bg.any():
                cv.ch[distant_bg] = " "
                cv.bg[distant_bg] = cell_rgb[distant_bg]
                cv.fg[distant_bg] = F32(0.0)

            # 0d. Calm foreground garden hedge/grass corners -> eliminate noisy ;;;:::,,, banding,
            #     keeping only crisp delicate grass tips where lantern/stained-glass spill hits
            lantern_keep = np.zeros((ch_h, ch_w), dtype=bool)
            if layout.lantern_pos is not None:
                lx, ly = layout.lantern_pos
                cy_g, cx_g = np.mgrid[0:ch_h, 0:ch_w].astype(F32)
                ld = np.hypot(cx_g + F32(0.5) - F32(lx), (cy_g + F32(0.5) - F32(ly * 0.5)) * F32(2.0))
                lantern_keep = ld < F32(3.2)

            y_rows = np.arange(ch_h, dtype=F32)[:, None]
            below_sill = y_rows > F32(layout.sill_y * 0.5 + 0.35)
            fg_zone = ((cell_fg > F32(0.16)) | below_sill) & (cell_vine < F32(0.10)) & (cell_win < F32(0.10)) & (~lantern_keep)
            if fg_zone.any():
                # Sparse delicate grass tips only where glass spill / lantern light grazes blades
                if self._last_spill_rgb is not None and self._last_spill_rgb.shape == (H, W, 3):
                    sp_c = (self._last_spill_rgb[0::2] + self._last_spill_rgb[1::2]).max(axis=-1) * F32(0.5)
                else:
                    sp_c = np.zeros((ch_h, ch_w), dtype=F32)
                bright_tip = fg_zone & (sp_c > F32(0.18)) & (cell_lum > F32(0.20))
                calm_fg = fg_zone & (~bright_tip)
                cv.ch[calm_fg] = " "
                cv.bg[calm_fg] = cell_rgb[calm_fg]
                cv.fg[calm_fg] = F32(0.0)
                if bright_tip.any():
                    # Keep gentle blade texture on lit grass tips instead of dense #/O/0
                    cv.ch[bright_tip] = np.where(cell_lum[bright_tip] > F32(0.32), "'", ",")
                    cv.bg[bright_tip] = cell_rgb[bright_tip] * F32(0.76)

            # 0e. Crisp Gothic architectural accents (gable slope & pointed-arch stone archivolts)
            #     Only on stone border cells not covered by vines or blossoms -> instant Gothic read!
            if ch_h >= 16 and ch_w >= 48:
                self._draw_ascii_gothic_accents(cv, layout, pal, cell_fac, cell_win, cell_sky, cell_vine, cell_rgb)

        # 1. Crisp twinkling sky stars (strictly inside open sky)
        stars = layout.stars
        if stars is not None and stars.shape[0] > 0:
            s_col = tuple(float(v) for v in np.clip(pal.star_col * F32(1.05), 0.0, 1.0))
            s_dim = tuple(float(v) for v in np.clip(pal.star_col * F32(0.68), 0.0, 1.0))
            for k in range(stars.shape[0]):
                sx = int(stars[k, 0])
                sy = int(stars[k, 1])
                cy = sy // 2
                if not (0 <= sx < cv.w and 0 <= cy < cv.h):
                    continue
                if layout.sky_mask[min(sy, H - 1), min(sx, W - 1)] < 0.7:
                    continue
                twk = 0.5 + 0.5 * math.sin((tw * 1.45 + float(stars[k, 3])) % TAU)
                b = float(stars[k, 2]) * (0.35 + 0.65 * twk)
                if b > 0.50:
                    cv.put(sx, cy, "*", s_col)
                elif b > 0.25:
                    cv.put(sx, cy, "·", s_dim)

        # 2. Delicate floral stamen / tendril glints on the brightest active blooms
        highlights = getattr(self._vines, "highlights", None) or ()
        for hx, hy, inten, hcol in highlights[:12]:
            if inten < 0.55:
                continue
            cx = int(hx)
            cy = int(hy) // 2
            if not (0 <= cx < cv.w and 0 <= cy < cv.h):
                continue
            col = tuple(float(v) for v in np.clip(np.asarray(hcol, dtype=F32) * F32(1.12), 0.0, 1.0))
            glyph = "*" if inten > 0.78 else "·"
            cv.put(cx, cy, glyph, col)

        # 3. Drifting garden fireflies
        f_hi = tuple(float(v) for v in np.clip(pal.firefly_col * F32(1.12), 0.0, 1.0))
        f_lo = tuple(float(v) for v in np.clip(pal.firefly_col * F32(0.78), 0.0, 1.0))
        for fx, fy, inten in self._fly_screen:
            cx = int(fx)
            cy = int(fy) // 2
            if not (0 <= cx < cv.w and 0 <= cy < cv.h):
                continue
            if inten > 0.72:
                cv.put(cx, cy, "*", f_hi)
            elif inten > 0.42:
                cv.put(cx, cy, "·", f_lo)

        # 4. Warm wrought-iron lantern flame spark
        if layout.lantern_pos is not None:
            lx = int(round(layout.lantern_pos[0]))
            ly = int(round(layout.lantern_pos[1])) // 2
            if 0 <= lx < cv.w and 0 <= ly < cv.h:
                lcol = tuple(float(v) for v in np.clip(pal.lantern_core, 0.0, 1.0))
                cv.put(lx, ly, "*", lcol)

    def _draw_ascii_gothic_accents(self, cv, layout, pal, cell_fac, cell_win, cell_sky, cell_vine, cell_rgb):
        """Subtle architectural strokes along Gothic archivolts, sill, and gable roofline in ASCII."""
        ch_h, ch_w = cv.h, cv.w
        trim_col = np.clip(pal.arch_trim * F32(1.18 if pal.has_moon else 0.92), F32(0.0), F32(1.0))
        trim_t = tuple(float(v) for v in trim_col)
        sill_t = tuple(float(v) for v in np.clip(pal.sill_col * F32(1.15 if pal.has_moon else 0.90), F32(0.0), F32(1.0)))

        # Calm flat stone masonry slightly in daytime `verriere` so archivolts, glass & vines pop
        if not pal.has_moon:
            above_sill = np.arange(ch_h, dtype=F32)[:, None] <= F32(layout.sill_y * 0.5 + 0.35)
            quiet_stone = above_sill & (cell_fac > F32(0.60)) & (cell_win < F32(0.08)) & (cell_vine < F32(0.10)) & (cell_sky < F32(0.10))
            if quiet_stone.any():
                # Keep subtle masonry texture ('.', ':', ' ') instead of noisy =+*o
                sl = (
                    cell_rgb[quiet_stone, 0] * F32(0.2126)
                    + cell_rgb[quiet_stone, 1] * F32(0.7152)
                    + cell_rgb[quiet_stone, 2] * F32(0.0722)
                )
                cv.ch[quiet_stone] = np.where(sl > F32(0.32), ":", np.where(sl > F32(0.22), ".", " "))
                cv.bg[quiet_stone] = cell_rgb[quiet_stone] * F32(0.72)

        # Trace crisp pointed-arch stone archivolts around each Gothic lancet & rose oculus
        for ap in layout.apertures:
            if ap.kind == "lancet":
                # Straight vertical stone jambs from spring_y down to base_y
                r0 = max(1, int(math.floor(ap.spring_y * 0.5)))
                r1 = min(ch_h - 2, int(math.ceil(ap.base_y * 0.5)))
                for side in (-1.0, 1.0):
                    cx_j = int(round(ap.cx + side * (ap.half_w + 1.0)))
                    if 0 <= cx_j < ch_w:
                        for ry in range(r0, r1 + 1):
                            if cell_vine[ry, cx_j] < 0.14 and cell_win[ry, cx_j] < 0.35:
                                cv.put(cx_j, ry, "|", trim_t)
                # Pointed arch curve from spring_y up to apex
                k = max(0.5, float(ap.arch_k))
                rad = 2.0 * ap.half_w * k
                off = rad - ap.half_w
                ry_top = max(1, int(math.floor((ap.top_y - 1.0) * 0.5)))
                for ry in range(ry_top, r0 + 1):
                    py = ry * 2.0 + 1.0
                    dy = py - ap.spring_y
                    if dy > 0.5:
                        continue
                    inside_sq = (rad + 1.0) ** 2 - dy * dy
                    if inside_sq <= 0.0:
                        continue
                    span_x = math.sqrt(inside_sq) - off
                    if span_x < 0.4:
                        # Pointed apex keystone
                        cx_a = int(round(ap.cx))
                        if 0 <= cx_a < ch_w and cell_vine[ry, cx_a] < 0.14 and cell_win[ry, cx_a] < 0.35:
                            cv.put(cx_a, ry, "^", trim_t)
                        continue
                    for side, g in ((-1.0, "/"), (1.0, "\\")):
                        cx_a = int(round(ap.cx + side * span_x))
                        if 0 <= cx_a < ch_w and cell_vine[ry, cx_a] < 0.14 and cell_win[ry, cx_a] < 0.35:
                            cv.put(cx_a, ry, g, trim_t)
            elif ap.kind == "rose" and ap.radius >= 4.0:
                # Subtle circular stone ring around the rose oculus
                n_pts = max(12, int(round(ap.radius * 3.0)))
                rr = ap.radius + 0.9
                for i in range(n_pts):
                    th = (i / n_pts) * TAU
                    px = ap.cx + math.cos(th) * rr
                    py = ap.cy + math.sin(th) * rr
                    cx_r, cy_r = int(round(px)), int(py * 0.5)
                    if not (0 <= cx_r < ch_w and 0 <= cy_r < ch_h):
                        continue
                    if cell_vine[cy_r, cx_r] >= 0.14 or cell_win[cy_r, cx_r] >= 0.38:
                        continue
                    ca, sa = abs(math.cos(th)), abs(math.sin(th))
                    if sa > ca * 1.6:
                        g = "-"
                    elif ca > sa * 1.6:
                        g = "|"
                    else:
                        # Y grows down: top-left (cos<0,sin<0) -> '/', top-right (cos>0,sin<0) -> '\'
                        g = "/" if (math.cos(th) * math.sin(th) > 0) else "\\"
                    cv.put(cx_r, cy_r, g, trim_t)

        # Crisp stone windowsill line below the lancets (where vines aren't covering it)
        sill_row = int(round(layout.sill_y * 0.5))
        if 1 <= sill_row < ch_h - 1:
            for cx_s in range(ch_w):
                if cell_fac[sill_row, cx_s] > 0.55 and cell_vine[sill_row, cx_s] < 0.14 and cell_win[sill_row, cx_s] < 0.10:
                    cv.put(cx_s, sill_row, "=", sill_t)
