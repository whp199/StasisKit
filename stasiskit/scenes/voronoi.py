# SPDX-License-Identifier: AGPL-3.0-or-later
"""VORONOI VINES — Fractal stained-glass garden window with non-overlapping blooms.

Pure NumPy vectorized Voronoi-of-Voronoi botanicals:
- Primary Voronoi ridges (`d2 - d1 ≈ 0`) form dark lead came and winding vines,
  with glowing brass/glass jewel nodes at triple junctions (`d3 - d1 ≈ 0`).
- Each cell is a hand-blown stained-glass pane with subtle per-pane tinting,
  translucent glaze pooling toward the edges, and a slow light sweep.
- Inside each pane, a non-overlapping botanical (multi-petal blossom, veined
  leaf cluster, or faceted fractal star-bud) grows strictly within its cell
  boundary without ever crossing into a neighbor.
- Every ~32 seconds (or on Space / 'r'), a fresh generative plate blooms smoothly
  out of the vine scaffold.
"""

import math
import numpy as np

from .base import Scene


LOOKS = {
    "crepuscule": {
        "bg_top": (0.045, 0.095, 0.125),
        "bg_bot": (0.022, 0.050, 0.075),
        "pane_a": (0.075, 0.185, 0.210),    # deep teal cathedral glass
        "pane_b": (0.115, 0.215, 0.185),    # conservatory sage glass
        "pane_c": (0.145, 0.115, 0.175),    # twilight amethyst glass
        "lead": (0.025, 0.032, 0.038),      # dark lead came
        "vine": (0.86, 0.72, 0.40),         # antique brass vine
        "vine_hi": (1.00, 0.92, 0.66),      # triple-junction glint
        "leaf_a": (0.18, 0.48, 0.36),       # sage-verdigris
        "leaf_b": (0.30, 0.62, 0.46),
        "vein_hi": (0.76, 0.90, 0.78),      # raised pale leaf midrib
        "blossom_a": (0.95, 0.87, 0.73),    # warm ivory
        "blossom_b": (0.92, 0.54, 0.42),    # terracotta-rose
        "blossom_c": (0.98, 0.78, 0.36),    # lantern amber
        "center": (1.00, 0.90, 0.50),
        "beam": (1.00, 0.88, 0.62),
        "pollen": (1.00, 0.92, 0.62),
        "beam_strength": 0.28,
    },
    "verriere": {
        "bg_top": (0.18, 0.24, 0.26),
        "bg_bot": (0.11, 0.15, 0.16),
        "pane_a": (0.28, 0.42, 0.38),       # sunlit sage glass
        "pane_b": (0.44, 0.36, 0.24),       # honey amber glass
        "pane_c": (0.24, 0.34, 0.48),       # clear sky cobalt glass
        "lead": (0.08, 0.06, 0.05),         # warm iron came
        "vine": (0.84, 0.66, 0.32),         # sunlit gilded stem
        "vine_hi": (1.00, 0.94, 0.72),
        "leaf_a": (0.20, 0.52, 0.34),       # lush botanical green
        "leaf_b": (0.36, 0.68, 0.40),
        "vein_hi": (0.88, 0.95, 0.78),
        "blossom_a": (0.96, 0.44, 0.38),    # rose madder
        "blossom_b": (0.98, 0.76, 0.30),    # saffron gold
        "blossom_c": (0.98, 0.94, 0.84),    # cream magnolia
        "center": (1.00, 0.86, 0.34),
        "beam": (1.00, 0.95, 0.76),
        "pollen": (1.00, 0.96, 0.74),
        "beam_strength": 0.42,
    },
    "tenseiji": {
        # Inspired by Seifu Yohei III's heavenly-blue porcelain glaze (1893-1914):
        # glaze pools deeper cerulean-jade in the valleys and thins to white on raised veins.
        "bg_top": (0.12, 0.26, 0.34),
        "bg_bot": (0.07, 0.17, 0.25),
        "pane_a": (0.22, 0.46, 0.56),       # pooled heavenly blue
        "pane_b": (0.28, 0.54, 0.56),       # celadon jade
        "pane_c": (0.18, 0.38, 0.52),       # deep kiln azure
        "lead": (0.06, 0.12, 0.18),         # kiln-shadow rim
        "vine": (0.88, 0.95, 0.97),         # thinned porcelain-white ridge
        "vine_hi": (1.00, 1.00, 1.00),      # pure glaze highlight
        "leaf_a": (0.18, 0.44, 0.50),       # pooled celadon leaf
        "leaf_b": (0.34, 0.62, 0.66),
        "vein_hi": (0.95, 0.98, 1.00),      # white raised porcelain vein
        "blossom_a": (0.94, 0.97, 0.99),    # translucent white porcelain
        "blossom_b": (0.64, 0.86, 0.94),    # pale sky celadon
        "blossom_c": (0.96, 0.84, 0.58),    # kintsugi gold accent
        "center": (0.98, 0.86, 0.48),
        "beam": (0.84, 0.96, 1.00),
        "pollen": (0.92, 0.98, 1.00),
        "beam_strength": 0.32,
    },
    "serre de nuit": {
        "bg_top": (0.022, 0.028, 0.072),
        "bg_bot": (0.012, 0.018, 0.044),
        "pane_a": (0.042, 0.088, 0.155),    # midnight indigo glass
        "pane_b": (0.048, 0.125, 0.145),    # rain-wet teal glass
        "pane_c": (0.105, 0.048, 0.140),    # plum-violet glass
        "lead": (0.012, 0.015, 0.032),
        "vine": (0.22, 0.88, 0.80),         # wet-jade cyan neon vine
        "vine_hi": (0.66, 1.00, 0.96),
        "leaf_a": (0.09, 0.42, 0.48),       # deep neon teal
        "leaf_b": (0.18, 0.66, 0.60),
        "vein_hi": (0.62, 0.98, 0.94),
        "blossom_a": (0.98, 0.36, 0.76),    # neon magenta orchid
        "blossom_b": (0.30, 0.90, 1.00),    # cyan glass bloom
        "blossom_c": (1.00, 0.76, 0.32),    # warm lantern gold
        "center": (1.00, 0.94, 0.68),
        "beam": (0.42, 0.86, 1.00),
        "pollen": (0.56, 0.98, 0.94),
        "beam_strength": 0.30,
    },
}


class VoronoiVines(Scene):
    key = "voronoi"
    title = "VORONOI VINES"
    subtitle = "stained-glass garden & non-overlapping blooms"
    variants = ("crepuscule", "verriere", "tenseiji", "serre de nuit")
    ambience = "garden"
    gamma = 0.88
    floor = 0.03

    PLATE_PERIOD = 34.0  # seconds before a fresh generative plate blooms

    def __init__(self, app=None, seed=1898):
        super().__init__(app=app, seed=seed)
        self._n_seeds = 18
        self._plate_age = 0.0
        self._plate_index = 0
        self._beam_on = True
        self._grid_shape = None
        self._gx = None
        self._gy = None
        self._init_plate()

    def _init_plate(self):
        """Generate a fresh golden-angle Voronoi-of-Voronoi garden plate."""
        n = self._n_seeds
        idx = np.arange(n, dtype=np.float32)
        ga = math.pi * (3.0 - math.sqrt(5.0))
        r = 0.45 * np.sqrt((idx + 0.5) / n)
        th = idx * ga + float(self.rng.uniform(0.0, 2.0 * math.pi))
        sx = 0.50 + r * np.cos(th) * 1.08 + self.rng.uniform(-0.045, 0.045, n)
        sy = 0.50 + r * np.sin(th) * 0.92 + self.rng.uniform(-0.045, 0.045, n)
        self.base_sx = np.clip(sx, 0.07, 0.93).astype(np.float32)
        self.base_sy = np.clip(sy, 0.08, 0.92).astype(np.float32)

        # Gentle conservatory sway frequencies & phases
        self.drift_ax = self.rng.uniform(0.009, 0.020, n).astype(np.float32)
        self.drift_ay = self.rng.uniform(0.009, 0.020, n).astype(np.float32)
        self.drift_fx = self.rng.uniform(0.10, 0.22, n).astype(np.float32)
        self.drift_fy = self.rng.uniform(0.10, 0.22, n).astype(np.float32)
        self.drift_px = self.rng.uniform(0.0, 2.0 * math.pi, n).astype(np.float32)
        self.drift_py = self.rng.uniform(0.0, 2.0 * math.pi, n).astype(np.float32)

        # Per-pane glass tint slot & subtle brightness variation
        self.pane_slot = self.rng.integers(0, 3, size=n)
        self.pane_luma = self.rng.uniform(0.84, 1.18, n).astype(np.float32)

        # Per-cell botanical species:
        # 0 = multi-petal stained-glass blossom
        # 1 = veined botanical leaf cluster
        # 2 = fractal faceted star-bud / rosette
        kinds = np.array([0 if i % 3 == 0 else (1 if i % 3 == 1 else 2) for i in range(n)], dtype=np.int32)
        self.rng.shuffle(kinds)
        self.kind_id = kinds
        self.petals = self.rng.choice([5, 6, 7, 8], size=n).astype(np.float32)
        self.rot0 = self.rng.uniform(0.0, 2.0 * math.pi, n).astype(np.float32)
        self.rot_speed = self.rng.uniform(-0.07, 0.07, n).astype(np.float32)
        self.color_slot = self.rng.integers(0, 3, size=n)
        self.bloom_delay = np.linspace(0.0, 0.35, n).astype(np.float32)
        self.rng.shuffle(self.bloom_delay)

        # Drifting pollen motes
        m = 26
        self.px = self.rng.uniform(0.05, 0.95, m).astype(np.float32)
        self.py = self.rng.uniform(0.05, 0.95, m).astype(np.float32)
        self.pphase = self.rng.uniform(0.0, 2.0 * math.pi, m).astype(np.float32)
        self.pspeed = self.rng.uniform(0.007, 0.018, m).astype(np.float32)

        self._plate_age = 0.0
        self._plate_index += 1

    def on_key(self, key):
        if key in (" ", "r", "R"):
            self._init_plate()
            return True
        if key in ("b", "B"):
            self._beam_on = not self._beam_on
            return True
        return False

    def update(self, dt):
        super().update(dt)
        self._plate_age += dt
        if self._plate_age >= self.PLATE_PERIOD:
            self._init_plate()

    def _ensure_grid(self, h, w):
        if self._grid_shape != (h, w):
            self._grid_shape = (h, w)
            self._gx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
            self._gy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]

    def draw_pixels(self, mode="half"):
        h, w = self.h * 2, self.w
        if h <= 0 or w <= 0:
            return self.image()
        self._ensure_grid(h, w)
        pal = LOOKS[self.variant_name]
        t = float(self.t)

        # Aspect ratio so petals and glass cells stay round on wide terminals
        aspect = float(w) / max(1.0, float(h))
        ax_scale = np.float32(aspect)

        # Animated Voronoi seeds
        sx = self.base_sx + self.drift_ax * np.sin(t * self.drift_fx + self.drift_px)
        sy = self.base_sy + self.drift_ay * np.cos(t * self.drift_fy + self.drift_py)

        dx = (self._gx - sx[None, None, :]) * ax_scale
        dy = self._gy - sy[None, None, :]
        dist = np.sqrt(dx * dx + dy * dy + 1e-7)  # (h, w, n)

        # Nearest 3 Voronoi distances for cell ID, lead-came ridge, and triple junctions
        part_idx = np.argpartition(dist, 3, axis=2)
        i1 = part_idx[:, :, 0]
        i2 = part_idx[:, :, 1]
        i3 = part_idx[:, :, 2]

        d1 = np.take_along_axis(dist, i1[:, :, None], axis=2)[:, :, 0]
        d2 = np.take_along_axis(dist, i2[:, :, None], axis=2)[:, :, 0]
        d3 = np.take_along_axis(dist, i3[:, :, None], axis=2)[:, :, 0]

        # Sort the top 3 in case argpartition returned them unordered
        swap12 = d2 < d1
        d1, d2 = np.where(swap12, d2, d1), np.where(swap12, d1, d2)
        i1, i2 = np.where(swap12, i2, i1), np.where(swap12, i1, i2)
        swap23 = d3 < d2
        d2, d3 = np.where(swap23, d3, d2), np.where(swap23, d2, d3)
        i2, i3 = np.where(swap23, i3, i2), np.where(swap23, i2, i3)
        swap12 = d2 < d1
        d1, d2 = np.where(swap12, d2, d1), np.where(swap12, d1, d2)
        i1, i2 = np.where(swap12, i2, i1), np.where(swap12, i1, i2)

        edge = d2 - d1  # 0 along primary Voronoi ridge
        junction = (d2 - d1) + (d3 - d1)  # 0 at 3-way vine/came intersections

        # Smooth bloom envelope for the current plate (opens gracefully, softens before turnover)
        age = self._plate_age
        open_env = min(1.0, age / 2.8)
        close_env = min(1.0, max(0.0, (self.PLATE_PERIOD - age) / 2.4))
        plate_env = open_env * open_env * (3.0 - 2.0 * open_env) * close_env

        # 1. Stained-glass pane base with per-pane tint & glaze pooling
        pane_palette = np.array([pal["pane_a"], pal["pane_b"], pal["pane_c"]], dtype=np.float32)
        pane_col = pane_palette[self.pane_slot[i1]] * self.pane_luma[i1][:, :, None]

        # Subtle vertical glasshouse gradient
        gy2 = self._gy[:, :, 0]
        bg_top = np.array(pal["bg_top"], dtype=np.float32)
        bg_bot = np.array(pal["bg_bot"], dtype=np.float32)
        bg = bg_top * (1.0 - gy2[:, :, None]) + bg_bot * gy2[:, :, None]

        # Glaze pooling: deeper near the lead-came border, glowing softly toward cell center
        pane_glow = np.clip(edge / 0.14, 0.0, 1.0)
        rgb = bg * 0.45 + pane_col * (0.65 + 0.55 * pane_glow[:, :, None])

        # Slow diagonal cathedral sunbeam / moonbeam across the stained glass
        beam_mask = None
        if self._beam_on:
            gx2 = self._gx[:, :, 0]
            beam_pos = 0.5 + 0.42 * math.sin(t * 0.14)
            beam_coord = (gx2 * 0.72 + gy2 * 0.42) - beam_pos
            beam_mask = np.exp(-(beam_coord * beam_coord) / 0.032) * (0.75 + 0.25 * np.sin(t * 0.35))
            beam_col = np.array(pal["beam"], dtype=np.float32)
            rgb = rgb + beam_col * (beam_mask[:, :, None] * pal["beam_strength"])

        # 2. Inner non-overlapping botanical per cell (Voronoi-of-Voronoi clipped by `edge`)
        cx = np.take_along_axis(dx, i1[:, :, None], axis=2)[:, :, 0]
        cy = np.take_along_axis(dy, i1[:, :, None], axis=2)[:, :, 0]
        ang = np.arctan2(cy, cx)

        cell_kind = self.kind_id[i1]
        cell_petals = self.petals[i1]
        cell_rot = self.rot0[i1] + t * self.rot_speed[i1]
        cell_cslot = self.color_slot[i1]
        cell_delay = self.bloom_delay[i1]

        # Breathing bloom scale per cell
        breath = 0.88 + 0.12 * np.sin(t * 0.55 + cell_delay * 12.0)
        bloom = np.clip((plate_env - cell_delay * 0.35) / 0.65, 0.0, 1.0) * breath

        # Normalized radial coordinate strictly inside the cell (0 at center, 1 at ridge)
        cell_r = d1 / (d1 + edge * 0.92 + 1e-5)

        # Species 0: Multi-petal stained-glass blossom
        theta0 = ang + cell_rot
        petal_wave = 0.5 + 0.5 * np.cos(cell_petals * theta0)
        petal_reach = (0.36 + 0.42 * (petal_wave ** 0.75)) * bloom
        is_blossom = (cell_kind == 0) & (cell_r < petal_reach) & (edge > 0.014)

        # Species 1: Veined botanical leaf cluster (3-5 lobes with raised midribs)
        theta1 = ang + cell_rot * 0.7
        leaf_wave = np.abs(np.sin(2.0 * theta1))
        leaf_reach = (0.28 + 0.50 * (leaf_wave ** 0.65)) * bloom
        is_leaf = (cell_kind == 1) & (cell_r < leaf_reach) & (edge > 0.014)
        # Raised midrib along the center of each leaf lobe
        midrib = np.exp(-((np.cos(2.0 * theta1)) ** 2) / 0.018) * np.clip(1.0 - cell_r * 1.15, 0.0, 1.0)

        # Species 2: Fractal faceted star-bud / inner rosette
        theta2 = ang - cell_rot * 1.15
        star_outer = (0.32 + 0.38 * (0.5 + 0.5 * np.cos(cell_petals * theta2)) ** 1.4) * bloom
        star_inner = (0.18 + 0.22 * (0.5 + 0.5 * np.cos(cell_petals * (theta2 + 0.5))) ** 1.1) * bloom
        is_star = (cell_kind == 2) & (cell_r < star_outer) & (edge > 0.014)
        is_star_core = is_star & (cell_r < star_inner)

        # Paint blossoms with radial translucent glass shading
        blossom_palette = np.array([pal["blossom_a"], pal["blossom_b"], pal["blossom_c"]], dtype=np.float32)
        b_col = blossom_palette[cell_cslot]
        petal_shade = 0.68 + 0.38 * petal_wave[:, :, None] - 0.22 * cell_r[:, :, None]
        rgb = np.where(is_blossom[:, :, None], np.clip(b_col * petal_shade, 0.0, 1.0), rgb)

        # Paint veined leaves with glaze pooling + pale raised midribs
        leaf_a = np.array(pal["leaf_a"], dtype=np.float32)
        leaf_b = np.array(pal["leaf_b"], dtype=np.float32)
        vein_hi = np.array(pal["vein_hi"], dtype=np.float32)
        l_mix = np.clip(cell_r * 1.1, 0.0, 1.0)[:, :, None]
        l_col = leaf_a * (1.0 - l_mix) + leaf_b * l_mix
        l_col = l_col * (1.0 - 0.55 * midrib[:, :, None]) + vein_hi * (0.55 * midrib[:, :, None])
        rgb = np.where(is_leaf[:, :, None], l_col, rgb)

        # Paint fractal star-buds
        s_col = b_col * (0.72 + 0.32 * (1.0 - cell_r[:, :, None]))
        s_core = np.array(pal["center"], dtype=np.float32)
        rgb = np.where(is_star[:, :, None], s_col, rgb)
        rgb = np.where(is_star_core[:, :, None], s_col * 0.55 + s_core * 0.45, rgb)

        # Warm glowing pollen stamen center on blossoms & star-buds
        is_center = ((cell_kind == 0) | (cell_kind == 2)) & (cell_r < 0.14 * bloom)
        center_col = np.array(pal["center"], dtype=np.float32)
        rgb = np.where(is_center[:, :, None], center_col, rgb)

        # 3. Primary Voronoi lead came + winding vine ridge + triple-junction glints
        lead_col = np.array(pal["lead"], dtype=np.float32)
        vine_col = np.array(pal["vine"], dtype=np.float32)
        vine_hi = np.array(pal["vine_hi"], dtype=np.float32)

        # Dark lead-came border around each stained-glass pane
        came_mask = np.exp(-(edge * edge) / 0.00018)
        rgb = rgb * (1.0 - 0.85 * came_mask[:, :, None]) + lead_col * (0.85 * came_mask[:, :, None])

        # Winding brass / porcelain / cyan vine filament tracing the ridge
        vine_mask = np.exp(-(edge * edge) / 0.000045)
        rgb = rgb * (1.0 - 0.90 * vine_mask[:, :, None]) + vine_col * (0.90 * vine_mask[:, :, None])

        # Glowing jewel nodes where three Voronoi panes meet
        node_mask = np.exp(-(junction * junction) / 0.00095)
        rgb = np.clip(rgb + vine_hi * (0.75 * node_mask[:, :, None]), 0.0, 1.0)

        # Subtle sky-blue prism glint when the light beam crosses a triple-junction vertex
        if beam_mask is not None:
            prism_col = np.array((0.52, 0.88, 1.00), dtype=np.float32)
            prism_flare = node_mask * beam_mask
            rgb = np.clip(rgb + prism_col * (0.65 * prism_flare[:, :, None]), 0.0, 1.0)

        # 4. Drifting luminous pollen motes
        pollen_col = np.array(pal["pollen"], dtype=np.float32)
        gx_flat = self._gx[:, :, 0]
        gy_flat = self._gy[:, :, 0]
        for k in range(len(self.px)):
            mx = (self.px[k] + 0.025 * math.sin(t * 0.4 + self.pphase[k])) % 1.0
            my = (self.py[k] - t * self.pspeed[k]) % 1.0
            twinkle = 0.5 + 0.5 * math.sin(t * 1.9 + self.pphase[k] * 2.0)
            pdx = (gx_flat - mx) * aspect
            pdy = gy_flat - my
            pmask = np.exp(-(pdx * pdx + pdy * pdy) / 0.00014) * (0.45 + 0.55 * twinkle)
            rgb = np.clip(rgb + pollen_col * pmask[:, :, None], 0.0, 1.0)

        return np.clip(rgb, 0.0, 1.0)
