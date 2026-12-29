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
- Every ~34 seconds, the blooms softly fold back, the stained-glass scaffold
  glides into a fresh Voronoi plate, and new botanicals unfurl inside each pane.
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

_LOOK_ARRAYS = {
    name: {
        **{k: np.array(v, dtype=np.float32) for k, v in pal.items() if k != "beam_strength"},
        "pane_palette": np.array([pal["pane_a"], pal["pane_b"], pal["pane_c"]], dtype=np.float32),
        "blossom_palette": np.array([pal["blossom_a"], pal["blossom_b"], pal["blossom_c"]], dtype=np.float32),
        "beam_strength": np.float32(pal["beam_strength"]),
    }
    for name, pal in LOOKS.items()
}
_PRISM_COL = np.array((0.52, 0.88, 1.00), dtype=np.float32)


class VoronoiVines(Scene):
    key = "voronoi"
    title = "VORONOI VINES"
    subtitle = "stained-glass garden & non-overlapping blooms"
    variants = ("crepuscule", "verriere", "tenseiji", "serre de nuit")
    ambience = "garden"
    gamma = 0.92
    floor = 0.06

    PLATE_PERIOD = 34.0  # seconds before a fresh generative plate blooms
    MORPH_TIME = 2.8     # seconds for Voronoi panes to glide into the next plate

    def __init__(self, app=None, seed=None):
        super().__init__(app=app, seed=seed)
        self._n_seeds = 18
        self._plate_age = 0.0
        self._grid_shape = None
        self._gx1 = None
        self._gy1 = None
        self._gx2 = None
        self._gy2 = None
        self._gx3 = None
        self._gy3 = None
        self._prev_sx = None
        self._prev_sy = None
        self._prev_pane_slot = None
        self._prev_pane_luma = None
        self.base_sx = None
        self.base_sy = None
        self.pane_slot = None
        self.pane_luma = None

        n = self._n_seeds
        # Continuous conservatory sway frequencies & phases (never reset on plate turnover)
        self.drift_ax = self.rng.uniform(0.009, 0.020, n).astype(np.float32)
        self.drift_ay = self.rng.uniform(0.009, 0.020, n).astype(np.float32)
        self.drift_fx = self.rng.uniform(0.10, 0.22, n).astype(np.float32)
        self.drift_fy = self.rng.uniform(0.10, 0.22, n).astype(np.float32)
        self.drift_px = self.rng.uniform(0.0, 2.0 * math.pi, n).astype(np.float32)
        self.drift_py = self.rng.uniform(0.0, 2.0 * math.pi, n).astype(np.float32)

        # Continuous drifting pollen motes
        m = 26
        self.px = self.rng.uniform(0.05, 0.95, m).astype(np.float32)
        self.py = self.rng.uniform(0.05, 0.95, m).astype(np.float32)
        self.pphase = self.rng.uniform(0.0, 2.0 * math.pi, m).astype(np.float32)
        self.pspeed = self.rng.uniform(0.007, 0.018, m).astype(np.float32)

        self._init_plate()

    def _init_plate(self):
        """Generate a fresh golden-angle Voronoi-of-Voronoi garden plate."""
        if self.base_sx is not None:
            self._prev_sx = self.base_sx.copy()
            self._prev_sy = self.base_sy.copy()
            self._prev_pane_slot = self.pane_slot.copy()
            self._prev_pane_luma = self.pane_luma.copy()

        n = self._n_seeds
        idx = np.arange(n, dtype=np.float32)
        ga = math.pi * (3.0 - math.sqrt(5.0))
        r = 0.45 * np.sqrt((idx + 0.5) / n)
        th = idx * ga + float(self.rng.uniform(0.0, 2.0 * math.pi))
        sx = 0.50 + r * np.cos(th) * 1.08 + self.rng.uniform(-0.045, 0.045, n)
        sy = 0.50 + r * np.sin(th) * 0.92 + self.rng.uniform(-0.045, 0.045, n)
        new_sx = np.clip(sx, 0.07, 0.93).astype(np.float32)
        new_sy = np.clip(sy, 0.08, 0.92).astype(np.float32)

        # Match each previous seed to its nearest new seed so panes glide smoothly instead of jumping
        if self._prev_sx is not None:
            order = np.empty(n, dtype=np.intp)
            used = np.zeros(n, dtype=bool)
            for j in range(n):
                d2 = (new_sx - self._prev_sx[j]) ** 2 + (new_sy - self._prev_sy[j]) ** 2
                d2[used] = np.inf
                best = int(np.argmin(d2))
                used[best] = True
                order[j] = best
            new_sx = new_sx[order]
            new_sy = new_sy[order]

        self.base_sx = new_sx
        self.base_sy = new_sy

        # Per-pane glass tint slot & subtle brightness variation
        self.pane_slot = self.rng.integers(0, 3, size=n)
        self.pane_luma = self.rng.uniform(0.84, 1.18, n).astype(np.float32)

        # Per-cell botanical species:
        # 0 = multi-petal stained-glass blossom
        # 1 = veined 4-lobed botanical leaf cluster
        # 2 = fractal faceted star-bud / rosette
        kinds = np.array([i % 3 for i in range(n)], dtype=np.int32)
        self.rng.shuffle(kinds)
        self.kind_id = kinds
        self.petals = self.rng.choice([5, 6, 7, 8], size=n).astype(np.float32)
        self.rot0 = self.rng.uniform(0.0, 2.0 * math.pi, n).astype(np.float32)
        self.rot_speed = self.rng.uniform(-0.07, 0.07, n).astype(np.float32)
        self.color_slot = self.rng.integers(0, 3, size=n)
        self.bloom_delay = np.linspace(0.0, 0.35, n).astype(np.float32)
        self.rng.shuffle(self.bloom_delay)

        self._plate_age = 0.0

    def update(self, dt):
        super().update(dt)
        self._plate_age += dt
        if self._plate_age >= self.PLATE_PERIOD:
            rem = self._plate_age % self.PLATE_PERIOD
            self._init_plate()
            self._plate_age = rem

    def _ensure_grid(self, h, w):
        if self._grid_shape != (h, w):
            self._grid_shape = (h, w)
            self._gx1 = np.linspace(0.0, 1.0, w, dtype=np.float32)
            self._gy1 = np.linspace(0.0, 1.0, h, dtype=np.float32)
            self._gx2 = self._gx1[None, :]
            self._gy2 = self._gy1[:, None]
            self._gx3 = self._gx1[None, :, None]
            self._gy3 = self._gy1[:, None, None]

    def draw_pixels(self, mode="ascii"):
        h, w = self.h * 2, self.w
        if h <= 0 or w <= 0:
            return self.image()
        self._ensure_grid(h, w)
        pal = _LOOK_ARRAYS[self.variant_name]
        t = float(self.t)
        t32 = np.float32(t)

        # Aspect ratio so petals and glass cells stay round on wide terminals
        aspect = float(w) / max(1.0, float(h))
        ax_scale = np.float32(aspect)

        # Smooth morph between previous plate and current plate
        age = self._plate_age
        pane_palette = pal["pane_palette"]
        if self._prev_sx is not None and age < self.MORPH_TIME:
            u = min(1.0, max(0.0, age / self.MORPH_TIME))
            m = np.float32(u * u * (3.0 - 2.0 * u))
            inv_m = np.float32(1.0) - m
            base_sx = self._prev_sx * inv_m + self.base_sx * m
            base_sy = self._prev_sy * inv_m + self.base_sy * m
            prev_pane = pane_palette[self._prev_pane_slot] * self._prev_pane_luma[:, None]
            next_pane = pane_palette[self.pane_slot] * self.pane_luma[:, None]
            pane_per_seed = prev_pane * inv_m + next_pane * m
        else:
            base_sx = self.base_sx
            base_sy = self.base_sy
            pane_per_seed = pane_palette[self.pane_slot] * self.pane_luma[:, None]

        # Animated Voronoi seeds
        sx = base_sx + self.drift_ax * np.sin(t32 * self.drift_fx + self.drift_px)
        sy = base_sy + self.drift_ay * np.cos(t32 * self.drift_fy + self.drift_py)

        dx = (self._gx3 - sx[None, None, :]) * ax_scale
        dy = self._gy3 - sy[None, None, :]
        dist2 = dx * dx + dy * dy + np.float32(1e-7)  # (h, w, n)

        # Nearest 3 Voronoi distances (argpartition at kth=2 guarantees d3_sq >= d1_sq, d2_sq)
        part_idx = np.argpartition(dist2, 2, axis=2)
        i1 = part_idx[:, :, 0]
        i2 = part_idx[:, :, 1]
        i3 = part_idx[:, :, 2]

        d1_sq = np.take_along_axis(dist2, i1[:, :, None], axis=2)[:, :, 0]
        d2_sq = np.take_along_axis(dist2, i2[:, :, None], axis=2)[:, :, 0]
        d3_sq = np.take_along_axis(dist2, i3[:, :, None], axis=2)[:, :, 0]

        swap12 = d2_sq < d1_sq
        d1 = np.sqrt(np.where(swap12, d2_sq, d1_sq))
        d2 = np.sqrt(np.where(swap12, d1_sq, d2_sq))
        d3 = np.sqrt(d3_sq)
        i1 = np.where(swap12, i2, i1)

        edge = d2 - d1                    # 0 along primary Voronoi ridge
        junction = edge + (d3 - d1)       # 0 at 3-way vine/came intersections

        # Smooth bloom envelope for the current plate (opens gracefully, softens before turnover)
        open_u = min(1.0, max(0.0, age / 2.8))
        close_u = min(1.0, max(0.0, (self.PLATE_PERIOD - age) / 2.4))
        open_env = open_u * open_u * (3.0 - 2.0 * open_u)
        close_env = close_u * close_u * (3.0 - 2.0 * close_u)
        plate_env = np.float32(open_env * close_env)

        # 1. Stained-glass pane base with per-pane tint & glaze pooling
        pane_col = pane_per_seed[i1]

        # Subtle vertical glasshouse gradient
        gy2 = self._gy2
        bg = pal["bg_top"] * (np.float32(1.0) - gy2[:, :, None]) + pal["bg_bot"] * gy2[:, :, None]

        # Glaze pooling: deeper near the lead-came border, glowing softly toward cell center
        pane_glow = np.clip(edge * np.float32(1.0 / 0.14), np.float32(0.0), np.float32(1.0))
        rgb = bg * np.float32(0.45) + pane_col * (np.float32(0.65) + np.float32(0.55) * pane_glow[:, :, None])

        # Slow diagonal cathedral sunbeam / moonbeam across the stained glass
        gx2 = self._gx2
        beam_pos = np.float32(0.5 + 0.42 * math.sin(t * 0.14))
        beam_pulse = np.float32(0.75 + 0.25 * math.sin(t * 0.35))
        beam_coord = (gx2 * np.float32(0.72) + gy2 * np.float32(0.42)) - beam_pos
        beam_mask = np.exp((beam_coord * beam_coord) * np.float32(-1.0 / 0.032)) * beam_pulse
        rgb += pal["beam"] * (beam_mask[:, :, None] * pal["beam_strength"])

        # In ASCII mode, keep the glass panes quieter so blossoms and brass/porcelain vines read crisply
        if mode == "ascii":
            rgb *= np.float32(0.52)

        # 2. Inner non-overlapping botanical per cell (Voronoi-of-Voronoi clipped by `edge`)
        if plate_env > np.float32(1e-4):
            cx = (gx2 - sx[i1]) * ax_scale
            cy = gy2 - sy[i1]
            ang = np.arctan2(cy, cx)

            cell_kind = self.kind_id[i1]
            cell_petals = self.petals[i1]
            cell_rot = self.rot0[i1] + t32 * self.rot_speed[i1]
            cell_cslot = self.color_slot[i1]
            cell_delay = self.bloom_delay[i1]

            # Breathing bloom scale per cell
            breath = np.float32(0.88) + np.float32(0.12) * np.sin(
                t32 * np.float32(0.55) + cell_delay * np.float32(12.0)
            )
            bloom = np.clip(
                (plate_env - cell_delay * np.float32(0.35)) * np.float32(1.0 / 0.65),
                np.float32(0.0), np.float32(1.0),
            ) * breath

            # Normalized radial coordinate strictly inside the cell (0 at center, 1 at ridge)
            cell_r = d1 / (d1 + edge * np.float32(0.92) + np.float32(1e-5))
            inside = (edge > np.float32(0.014)) & (bloom > np.float32(0.01))

            # Species 0: Multi-petal stained-glass blossom
            theta0 = ang + cell_rot
            petal_wave = np.float32(0.5) + np.float32(0.5) * np.cos(cell_petals * theta0)
            petal_reach = (np.float32(0.36) + np.float32(0.42) * (petal_wave ** np.float32(0.75))) * bloom
            is_blossom = (cell_kind == 0) & (cell_r < petal_reach) & inside

            # Species 1: Veined 4-lobed botanical leaf cluster with raised midribs
            theta1 = ang + cell_rot * np.float32(0.7)
            leaf_wave = np.abs(np.sin(np.float32(2.0) * theta1))
            leaf_reach = (np.float32(0.28) + np.float32(0.50) * (leaf_wave ** np.float32(0.65))) * bloom
            is_leaf = (cell_kind == 1) & (cell_r < leaf_reach) & inside
            # Raised midrib along the center of each leaf lobe
            cos2t = np.cos(np.float32(2.0) * theta1)
            midrib = np.exp((cos2t * cos2t) * np.float32(-1.0 / 0.018)) * np.clip(
                np.float32(1.0) - cell_r * np.float32(1.15), np.float32(0.0), np.float32(1.0)
            )

            # Species 2: Fractal faceted star-bud / inner rosette
            theta2 = ang - cell_rot * np.float32(1.15)
            star_outer = (
                np.float32(0.32)
                + np.float32(0.38) * ((np.float32(0.5) + np.float32(0.5) * np.cos(cell_petals * theta2)) ** np.float32(1.4))
            ) * bloom
            star_inner = (
                np.float32(0.18)
                + np.float32(0.22) * (
                    (np.float32(0.5) + np.float32(0.5) * np.cos(cell_petals * (theta2 + np.float32(0.5)))) ** np.float32(1.1)
                )
            ) * bloom
            is_star = (cell_kind == 2) & (cell_r < star_outer) & inside
            is_star_core = is_star & (cell_r < star_inner)

            # Warm glowing pollen stamen center on blossoms & star-buds
            is_center = ((cell_kind == 0) | (cell_kind == 2)) & (cell_r < np.float32(0.14) * bloom) & inside

            # Paint botanical layer and softly blend in/out near bloom == 0 so no 1-px stamen pops
            bot = rgb.copy()
            b_col = pal["blossom_palette"][cell_cslot]
            petal_shade = (
                np.float32(0.68)
                + np.float32(0.38) * petal_wave[:, :, None]
                - np.float32(0.22) * cell_r[:, :, None]
            )
            bot = np.where(is_blossom[:, :, None], np.clip(b_col * petal_shade, np.float32(0.0), np.float32(1.0)), bot)

            l_mix = np.clip(cell_r * np.float32(1.1), np.float32(0.0), np.float32(1.0))[:, :, None]
            l_col = pal["leaf_a"] * (np.float32(1.0) - l_mix) + pal["leaf_b"] * l_mix
            m_w = np.float32(0.55) * midrib[:, :, None]
            l_col = l_col * (np.float32(1.0) - m_w) + pal["vein_hi"] * m_w
            bot = np.where(is_leaf[:, :, None], l_col, bot)

            s_col = b_col * (np.float32(0.72) + np.float32(0.32) * (np.float32(1.0) - cell_r[:, :, None]))
            s_core = pal["center"]
            bot = np.where(is_star[:, :, None], s_col, bot)
            bot = np.where(is_star_core[:, :, None], s_col * np.float32(0.55) + s_core * np.float32(0.45), bot)
            bot = np.where(is_center[:, :, None], s_core, bot)

            if plate_env < np.float32(0.5):
                alpha = np.clip(bloom * np.float32(5.0), np.float32(0.0), np.float32(1.0))[:, :, None]
                rgb = rgb * (np.float32(1.0) - alpha) + bot * alpha
            else:
                rgb = bot

        # 3. Primary Voronoi lead came + winding vine ridge + triple-junction glints
        edge2 = edge * edge

        # Dark lead-came border around each stained-glass pane
        came_w = np.float32(0.85) * np.exp(edge2 * np.float32(-1.0 / 0.00018))[:, :, None]
        rgb = rgb * (np.float32(1.0) - came_w) + pal["lead"] * came_w

        # Winding brass / porcelain / cyan vine filament tracing the ridge
        vine_w = np.float32(0.90) * np.exp(edge2 * np.float32(-1.0 / 0.000045))[:, :, None]
        rgb = rgb * (np.float32(1.0) - vine_w) + pal["vine"] * vine_w

        # Glowing jewel nodes where three Voronoi panes meet
        node_mask = np.exp((junction * junction) * np.float32(-1.0 / 0.00095))
        rgb += pal["vine_hi"] * (np.float32(0.75) * node_mask[:, :, None])

        # Subtle sky-blue prism glint when the light beam crosses a triple-junction vertex
        prism_flare = node_mask * beam_mask
        rgb += _PRISM_COL * (np.float32(0.65) * prism_flare[:, :, None])
        np.clip(rgb, np.float32(0.0), np.float32(1.0), out=rgb)

        # 4. Drifting luminous pollen motes (bounding-boxed for speed)
        pollen_acc = np.zeros((h, w), dtype=np.float32)
        inv_pvar = np.float32(-1.0 / 0.00014)
        rad_y = 0.048
        rad_x = rad_y / max(0.05, aspect)
        x_scale = float(w - 1) if w > 1 else 1.0
        y_scale = float(h - 1) if h > 1 else 1.0
        for k in range(len(self.px)):
            phase = float(self.pphase[k])
            mx = (float(self.px[k]) + 0.025 * math.sin(t * 0.4 + phase)) % 1.0
            my = (float(self.py[k]) - t * float(self.pspeed[k])) % 1.0
            x0 = max(0, int(math.floor((mx - rad_x) * x_scale)))
            x1 = min(w, int(math.ceil((mx + rad_x) * x_scale)) + 1)
            y0 = max(0, int(math.floor((my - rad_y) * y_scale)))
            y1 = min(h, int(math.ceil((my + rad_y) * y_scale)) + 1)
            if x0 >= x1 or y0 >= y1:
                continue
            twinkle = np.float32(0.45 + 0.55 * (0.5 + 0.5 * math.sin(t * 1.9 + phase * 2.0)))
            pdx = (self._gx1[x0:x1][None, :] - np.float32(mx)) * ax_scale
            pdy = self._gy1[y0:y1][:, None] - np.float32(my)
            pollen_acc[y0:y1, x0:x1] += np.exp((pdx * pdx + pdy * pdy) * inv_pvar) * twinkle
        rgb += pal["pollen"] * pollen_acc[:, :, None]

        np.clip(rgb, np.float32(0.0), np.float32(1.0), out=rgb)
        return rgb
