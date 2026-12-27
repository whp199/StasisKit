# SPDX-License-Identifier: AGPL-3.0-or-later
"""RAIN WINDOW - late-night neon signs seen through wet, misted glass.

A soft, out-of-focus street lies behind a pane of cool glass: building
silhouettes, glowing neon signs with wet-asphalt reflections, and slow
drifting traffic bokeh.  Condensation gathers on the glass and blurs the
view; raindrops condense, grow until gravity overcomes surface tension,
coalesce with smaller beads in their path, and slide down the pane,
leaving wet cleared trails that slowly fog over again.

Inside each droplet, the sharper street behind the glass is sampled with
an inverted spherical lens offset and a soft rim specular, so every bead
catches and flips the neon behind it.
"""

import math

import numpy as np

from .base import Scene

# Variant palettes:
#   sky_top, sky_hor, bldg, mist_tint, signs[(x, y, w, h, rgb, flicker_rate)],
#   headlight_rgb, taillight_rgb, beacon_rgb (or None)
LOOKS = {
    "midnight neon": {
        "sky_top": (0.018, 0.022, 0.055),
        "sky_hor": (0.055, 0.048, 0.115),
        "bldg": (0.015, 0.016, 0.032),
        "mist_tint": (0.04, 0.055, 0.095),
        "signs": [
            (0.16, 0.34, 0.055, 0.19, (0.18, 0.92, 1.00), 0.0),    # vertical cyan
            (0.32, 0.44, 0.130, 0.048, (1.00, 0.28, 0.80), 0.09),  # horizontal magenta (soft buzz)
            (0.55, 0.30, 0.048, 0.21, (1.00, 0.64, 0.22), 0.0),    # warm sodium amber
            (0.74, 0.40, 0.125, 0.050, (0.20, 0.88, 1.00), 0.0),   # cyan bar
            (0.86, 0.33, 0.045, 0.17, (0.62, 0.42, 1.00), 0.0),    # soft violet
            (0.45, 0.50, 0.075, 0.038, (1.00, 0.34, 0.62), 0.0),   # low rose sign
        ],
        "head": (1.00, 0.93, 0.78),
        "tail": (1.00, 0.18, 0.22),
        "beacon": None,
    },
    "amber cafe": {
        "sky_top": (0.022, 0.018, 0.032),
        "sky_hor": (0.085, 0.052, 0.038),
        "bldg": (0.020, 0.015, 0.016),
        "mist_tint": (0.075, 0.055, 0.042),
        "signs": [
            (0.20, 0.40, 0.150, 0.055, (1.00, 0.66, 0.24), 0.0),   # warm cafe sign
            (0.46, 0.33, 0.052, 0.20, (0.28, 0.90, 0.72), 0.0),    # jade tea sign
            (0.66, 0.45, 0.140, 0.052, (1.00, 0.48, 0.26), 0.07),  # amber-peach awning
            (0.84, 0.36, 0.046, 0.16, (1.00, 0.82, 0.45), 0.0),    # warm lantern glow
            (0.10, 0.49, 0.065, 0.040, (0.98, 0.74, 0.36), 0.0),   # streetlamp
        ],
        "head": (1.00, 0.90, 0.70),
        "tail": (1.00, 0.24, 0.18),
        "beacon": None,
    },
    "harbour fog": {
        "sky_top": (0.014, 0.028, 0.042),
        "sky_hor": (0.045, 0.088, 0.105),
        "bldg": (0.012, 0.024, 0.032),
        "mist_tint": (0.045, 0.085, 0.095),
        "signs": [
            (0.18, 0.45, 0.090, 0.040, (0.22, 0.94, 0.82), 0.0),   # jade pier light
            (0.41, 0.50, 0.055, 0.034, (1.00, 0.72, 0.32), 0.0),   # sodium harbour lamp
            (0.62, 0.44, 0.070, 0.038, (0.30, 0.86, 1.00), 0.0),   # pale cyan dock
            (0.82, 0.48, 0.050, 0.035, (1.00, 0.40, 0.32), 0.06),  # port red marker
        ],
        "head": (0.88, 0.98, 0.96),
        "tail": (1.00, 0.34, 0.28),
        "beacon": (0.45, 0.96, 0.92),
    },
}

HORIZON = 0.64
MAX_DROPS = 88


def _box_blur_1d(arr, radius, axis):
    """Fast edge-padded 1D box blur along `axis` for (H, W, C) float32 arrays."""
    if radius <= 0 or arr.shape[axis] <= 1:
        return arr
    r = min(radius, arr.shape[axis] - 1)
    pad = [(0, 0)] * arr.ndim
    pad[axis] = (r, r)
    p = np.pad(arr, pad, mode="edge")
    cs = np.cumsum(p, axis=axis, dtype=np.float32)
    zshape = list(p.shape)
    zshape[axis] = 1
    cs = np.concatenate([np.zeros(zshape, dtype=np.float32), cs], axis=axis)
    n = arr.shape[axis]
    sl_hi = [slice(None)] * arr.ndim
    sl_lo = [slice(None)] * arr.ndim
    sl_hi[axis] = slice(2 * r + 1, 2 * r + 1 + n)
    sl_lo[axis] = slice(0, n)
    return (cs[tuple(sl_hi)] - cs[tuple(sl_lo)]) * (1.0 / (2 * r + 1))


def _blur2d(img, rx, ry, passes=2):
    out = img
    for _ in range(passes):
        out = _box_blur_1d(out, rx, axis=1)
        out = _box_blur_1d(out, ry, axis=0)
    return out


class _Drop:
    __slots__ = ("x", "y", "r", "vy", "vx", "thresh", "phase", "moving", "trail_cd")

    def __init__(self, x, y, r, thresh, phase):
        self.x = x
        self.y = y
        self.r = r
        self.vy = 0.0
        self.vx = 0.0
        self.thresh = thresh
        self.phase = phase
        self.moving = False
        self.trail_cd = 0.0


class _Car:
    __slots__ = ("x", "y", "vx", "kind", "size")

    def __init__(self, x, y, vx, kind, size):
        self.x = x
        self.y = y
        self.vx = vx
        self.kind = kind   # "head" or "tail"
        self.size = size


class RainWindow(Scene):
    key = "rainwindow"
    title = "RAIN WINDOW"
    subtitle = "neon signs through wet glass"
    kind = "pixels"
    variants = ("midnight neon", "amber cafe", "harbour fog")
    ambience = "rainwindow"
    ramp = " .,:;+=ixtzjnaeuo0O8%B$#"
    bgfill = 0.28
    gamma = 0.85
    floor = 0.08
    edges = 0.0

    def __init__(self, app=None, seed=None):
        super().__init__(app, seed)
        self.drops = []
        self.cars = []
        self.mist = None
        self.mist_target = None
        self._cache_key = None
        self._sharp_static = None
        self._blur_static = None
        self._refl_static = None
        self._blur_refl = None
        self._flick = []
        self._ys = None
        self._sill = None
        self._spawn_acc = 0.0
        self._init_world()

    def _init_world(self):
        rng = self.rng
        self.drops = []
        # Seed beads across the glass, with a few already sliding so the view opens alive
        for _ in range(54):
            r = float(rng.uniform(0.010, 0.028))
            thresh = float(rng.uniform(0.026, 0.036))
            d = _Drop(float(rng.uniform(0.03, 0.97)),
                      float(rng.uniform(0.04, 0.94)),
                      r, thresh, float(rng.uniform(0.0, math.tau)))
            if r > thresh * 0.92:
                d.moving = True
                d.vy = float(rng.uniform(0.05, 0.14))
            self.drops.append(d)

        self.cars = []
        for i in range(5):
            right = (i % 2 == 0)
            y = float(rng.uniform(HORIZON + 0.04, HORIZON + 0.14))
            vx = float(rng.uniform(0.045, 0.095)) * (1.0 if right else -1.0)
            self.cars.append(_Car(float(rng.uniform(0.0, 1.0)), y, vx,
                                  "head" if right else "tail",
                                  float(rng.uniform(0.022, 0.036))))

    def on_variant(self):
        self._cache_key = None

    def resize(self, w, h):
        H, W = h * 2, w
        self._cache_key = None
        if H <= 0 or W <= 0:
            self.mist = None
            self.mist_target = None
            self._ys = None
            self._sill = None
            return
        ys = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
        xs = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]
        self._ys = ys
        self._sill = (1.0 - 0.25 * np.clip((ys - 0.90) / 0.10, 0.0, 1.0) ** 2)[..., None].astype(np.float32)
        # Slightly heavier mist near the cool edges of the pane
        edge = np.maximum(np.abs(xs - 0.5) * 2.0, np.abs(ys - 0.5) * 2.0)
        self.mist_target = np.clip(0.76 + 0.18 * (edge ** 1.6), 0.0, 0.96).astype(np.float32)
        self.mist = self.mist_target.copy()

    def _build_cache(self, H, W):
        """Precompute static skyline, neon signs, reflections, and their blurred counterparts."""
        look = LOOKS[self.variant_name]
        ys = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
        xs = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]
        wet_mask = (ys >= HORIZON).astype(np.float32)

        # Sky gradient
        sky_t = np.clip(ys / HORIZON, 0.0, 1.0)[..., None]
        top = np.array(look["sky_top"], dtype=np.float32)
        hor = np.array(look["sky_hor"], dtype=np.float32)
        sharp = top * (1.0 - sky_t) + hor * sky_t

        # Wet street base below horizon
        street_t = np.clip((ys - HORIZON) / (1.0 - HORIZON), 0.0, 1.0)[..., None]
        street_col = hor * (0.48 - 0.28 * street_t)
        sharp = np.where(ys[..., None] >= HORIZON, street_col, sharp)

        # Building silhouettes (deterministic per variant)
        brng = np.random.default_rng(101 + self.variant * 37)
        bldg_col = np.array(look["bldg"], dtype=np.float32)
        n_bldg = 9
        edges = np.linspace(0.0, 1.0, n_bldg + 1)
        for i in range(n_bldg):
            x0, x1 = float(edges[i]), float(edges[i + 1])
            roof = float(brng.uniform(0.16, 0.48))
            mask = (xs >= x0) & (xs < x1) & (ys >= roof) & (ys < HORIZON)
            sharp = np.where(mask[..., None], bldg_col, sharp)
            for _ in range(int(brng.integers(3, 8))):
                wx = float(brng.uniform(x0 + 0.015, max(x0 + 0.016, x1 - 0.015)))
                wy = float(brng.uniform(roof + 0.03, HORIZON - 0.04))
                dx = (xs - wx) / 0.012
                dy = (ys - wy) / 0.014
                glow = np.exp(-(dx * dx + dy * dy)) * float(brng.uniform(0.18, 0.42))
                sharp += glow[..., None] * np.array((1.0, 0.82, 0.52), dtype=np.float32)

        rx = max(1, min(6, W // 28))
        ry = max(1, min(6, H // 20))
        refl_static = np.zeros_like(sharp)
        flick_layers = []

        for idx, (sx, sy, sw, sh, rgb, flick) in enumerate(look["signs"]):
            col = np.array(rgb, dtype=np.float32)
            dx = np.maximum(0.0, np.abs(xs - sx) - sw * 0.45)
            dy = np.maximum(0.0, np.abs(ys - sy) - sh * 0.45)
            d2 = (dx / max(0.018, sw * 0.35)) ** 2 + (dy / max(0.018, sh * 0.35)) ** 2
            core = np.exp(-d2 * 2.4)
            halo = np.exp(-((xs - sx) / (sw * 1.4 + 0.06)) ** 2
                          - ((ys - sy) / (sh * 1.4 + 0.06)) ** 2) * 0.34
            sign_img = (core * 0.92 + halo)[..., None] * col

            rrx = (xs - sx) / (sw * 0.95 + 0.035)
            ref_y = HORIZON + (HORIZON - sy) * 0.72
            rry = (ys - ref_y) / 0.16
            refl_img = (np.exp(-(rrx * rrx + rry * rry)) * wet_mask * 0.38)[..., None] * col

            if flick > 0.0:
                flick_layers.append((idx, flick, sign_img.astype(np.float32),
                                     _blur2d(sign_img, rx, ry, passes=2).astype(np.float32),
                                     refl_img.astype(np.float32),
                                     _blur2d(refl_img, rx, ry, passes=2).astype(np.float32)))
            else:
                sharp += sign_img
                refl_static += refl_img

        self._sharp_static = sharp.astype(np.float32)
        self._blur_static = _blur2d(sharp, rx, ry, passes=2).astype(np.float32)
        self._refl_static = refl_static.astype(np.float32)
        self._blur_refl = _blur2d(refl_static, rx, ry, passes=2).astype(np.float32)
        self._flick = flick_layers
        self._cache_key = (H, W, self.variant)

    def _clear_mist(self, x, y, r):
        if self.mist is None:
            return
        H, W = self.mist.shape
        cx, cy = x * W, y * H
        scale = min(W, H)
        rx = max(1.0, r * scale * 0.95)
        ry = max(1.0, r * scale * 1.15)
        x0 = max(0, int(cx - rx - 1))
        x1 = min(W, int(cx + rx + 2))
        y0 = max(0, int(cy - ry - 1))
        y1 = min(H, int(cy + ry + 2))
        if x0 >= x1 or y0 >= y1:
            return
        yy = (np.arange(y0, y1, dtype=np.float32)[:, None] - cy) / ry
        xx = (np.arange(x0, x1, dtype=np.float32)[None, :] - cx) / rx
        d2 = xx * xx + yy * yy
        m = d2 < 1.0
        if np.any(m):
            patch = self.mist[y0:y1, x0:x1]
            clear = np.clip(1.0 - d2, 0.0, 1.0) * 0.72
            patch[:] = np.minimum(patch, 1.0 - clear)

    def update(self, dt):
        dt = float(min(max(dt, 0.0), 0.25))
        super().update(dt)
        rng = self.rng

        # Gently re-fog cleared trails over ~15 s
        if self.mist is not None and self.mist_target is not None:
            self.mist += (self.mist_target - self.mist) * min(1.0, dt / 15.0)

        # Drift distant traffic across the wet street
        for c in self.cars:
            c.x += c.vx * dt
            if c.vx > 0 and c.x > 1.15:
                c.x = -0.15
                c.y = float(rng.uniform(HORIZON + 0.04, HORIZON + 0.14))
            elif c.vx < 0 and c.x < -0.15:
                c.x = 1.15
                c.y = float(rng.uniform(HORIZON + 0.04, HORIZON + 0.14))

        # Spawn fresh tiny droplets landing on the pane
        self._spawn_acc = min(self._spawn_acc + dt * 4.2, 4.0)
        while self._spawn_acc >= 1.0 and len(self.drops) < MAX_DROPS:
            self._spawn_acc -= 1.0
            r = float(rng.uniform(0.008, 0.017))
            thresh = float(rng.uniform(0.024, 0.036))
            self.drops.append(_Drop(float(rng.uniform(0.02, 0.98)),
                                    float(rng.uniform(0.02, 0.88)),
                                    r, thresh, float(rng.uniform(0.0, math.tau))))

        # Advance drops, coalesce collisions, and clear mist along trails
        alive = []
        new_beads = []
        for d in self.drops:
            if not d.moving:
                d.r += dt * 0.0014
                if d.r >= d.thresh:
                    d.moving = True
                    d.vy = float(rng.uniform(0.04, 0.09))
                    self.emit("drop", layer="ambience", pan=d.x * 2.0 - 1.0, vel=min(1.0, d.r * 22.0))
            else:
                target_vy = 0.08 + (d.r * 7.5) ** 1.4
                d.vy += (target_vy - d.vy) * min(1.0, dt * 3.0)
                d.vx = math.sin(self.t * 2.3 + d.phase + d.y * 14.0) * 0.016
                d.y += d.vy * dt
                d.x = float(np.clip(d.x + d.vx * dt, 0.01, 0.99))
                self._clear_mist(d.x, d.y, d.r)

                d.trail_cd -= dt
                if d.trail_cd <= 0.0 and d.r > 0.018 and len(self.drops) + len(new_beads) < MAX_DROPS:
                    d.trail_cd = float(rng.uniform(0.18, 0.42))
                    br = float(rng.uniform(0.007, 0.011))
                    new_r3 = max(0.012 ** 3, d.r ** 3 - br ** 3)
                    d.r = new_r3 ** (1.0 / 3.0)
                    new_beads.append(_Drop(d.x + float(rng.uniform(-0.004, 0.004)),
                                           max(0.01, d.y - d.r * 1.1),
                                           br, float(rng.uniform(0.025, 0.036)),
                                           float(rng.uniform(0.0, math.tau))))

            if d.y <= 1.06:
                alive.append(d)
            elif d.moving and d.r > 0.022:
                self.emit("drop", layer="ambience", pan=d.x * 2.0 - 1.0, vel=min(0.85, d.r * 18.0))

        # Coalesce overlapping drops (volume-conserving)
        n = len(alive)
        merged = [False] * n
        for i in range(n):
            if merged[i]:
                continue
            a = alive[i]
            if not a.moving:
                continue
            for j in range(n):
                if i == j or merged[j]:
                    continue
                b = alive[j]
                dx = a.x - b.x
                dy = a.y - b.y
                reach = (a.r + b.r) * 1.05
                if dx * dx + dy * dy <= reach * reach:
                    a.r = min(0.052, (a.r ** 3 + b.r ** 3) ** (1.0 / 3.0))
                    a.vy = min(0.55, a.vy + 0.035)
                    merged[j] = True

        self.drops = [d for d, m in zip(alive, merged) if not m]
        if new_beads:
            room = max(0, MAX_DROPS - len(self.drops))
            self.drops.extend(new_beads[:room])

    @staticmethod
    def _stamp_glow(buf, cx, cy, sx, sy, col, amp):
        """Add an elliptical Gaussian glow into `buf` only over its local bounding box."""
        H, W, _ = buf.shape
        rad_x = max(1, int(math.ceil(sx * 2.6)))
        rad_y = max(1, int(math.ceil(sy * 2.6)))
        x0 = max(0, int(cx) - rad_x)
        x1 = min(W, int(cx) + rad_x + 1)
        y0 = max(0, int(cy) - rad_y)
        y1 = min(H, int(cy) + rad_y + 1)
        if x0 >= x1 or y0 >= y1:
            return
        dx = (np.arange(x0, x1, dtype=np.float32)[None, :] - cx) / max(0.5, sx)
        dy = (np.arange(y0, y1, dtype=np.float32)[:, None] - cy) / max(0.5, sy)
        g = np.exp(-(dx * dx + dy * dy)) * amp
        buf[y0:y1, x0:x1] += g[..., None] * col

    def draw_pixels(self, mode):
        H, W = self.h * 2, self.w
        img = self.image()
        if H <= 0 or W <= 0:
            return img
        if self.mist is None or self.mist.shape != (H, W):
            self.resize(self.w, self.h)
        if self._cache_key != (H, W, self.variant):
            self._build_cache(H, W)

        look = LOOKS[self.variant_name]
        shimmer = (0.78 + 0.22 * np.sin(self._ys * 85.0 - self.t * 2.2))[..., None]
        sharp = self._sharp_static + self._refl_static * shimmer
        blurred = self._blur_static + self._blur_refl * shimmer

        # Soft fluorescent hum/dip on flickering sign(s)
        for idx, flick, s_img, b_img, sr_img, br_img in self._flick:
            pulse = 0.94 + 0.06 * math.sin(self.t * (0.7 + idx * 0.23) + idx * 1.7)
            cyc = (self.t * flick + idx * 0.37) % 1.0
            if 0.91 < cyc < 0.95:
                pulse *= 0.55 + 0.45 * math.sin(self.t * 38.0) ** 2
            sharp += s_img * pulse + sr_img * (shimmer * pulse)
            blurred += b_img * pulse + br_img * (shimmer * pulse)

        # Drifting headlights & taillights (sharp lamps + soft bokeh halos)
        for c in self.cars:
            col = np.array(look[c.kind], dtype=np.float32)
            for off in (-0.014, 0.014):
                cx = (c.x + off) * W
                cy = c.y * H
                sx = max(0.8, c.size * 0.75 * W)
                sy = max(0.8, c.size * 0.65 * H)
                self._stamp_glow(sharp, cx, cy, sx, sy, col, 0.72)
                self._stamp_glow(blurred, cx, cy, sx * 2.1, sy * 2.1, col, 0.42)
                # Wet reflection streak below each lamp
                self._stamp_glow(sharp, cx, (c.y + 0.07) * H, sx * 1.1, max(1.0, 0.08 * H), col, 0.22)
                self._stamp_glow(blurred, cx, (c.y + 0.07) * H, sx * 2.0, max(1.5, 0.11 * H), col, 0.16)

        # Harbour fog slow sweeping beacon
        if look["beacon"] is not None:
            bcol = np.array(look["beacon"], dtype=np.float32)
            bx = (0.5 + 0.48 * math.sin(self.t * 0.42)) * W
            by = 0.32 * H
            amp = 0.24 + 0.10 * math.cos(self.t * 0.42)
            self._stamp_glow(sharp, bx, by, max(2.0, 0.16 * W), max(2.0, 0.24 * H), bcol, amp)
            self._stamp_glow(blurred, bx, by, max(3.0, 0.22 * W), max(3.0, 0.30 * H), bcol, amp * 0.85)

        np.clip(sharp, 0.0, 1.35, out=sharp)
        np.clip(blurred, 0.0, 1.25, out=blurred)

        mist = self.mist
        clear = np.clip((1.0 - mist) * 0.62, 0.0, 0.72)[..., None]
        veil = (mist * 0.20)[..., None] * np.array(look["mist_tint"], dtype=np.float32)
        base = blurred * (1.0 - clear) + sharp * clear + veil

        # Composite refractive raindrops onto the pane
        scale = float(min(W, H))
        for d in self.drops:
            cx = d.x * W
            cy = d.y * H
            rad_x = max(1.15, min(scale * 0.11, d.r * scale))
            elong = 1.0 + min(0.45, d.vy * 1.3) if d.moving else 1.05
            rad_y = max(1.15, rad_x * elong)

            x0 = max(0, int(math.floor(cx - rad_x)))
            x1 = min(W, int(math.ceil(cx + rad_x)) + 1)
            y0 = max(0, int(math.floor(cy - rad_y)))
            y1 = min(H, int(math.ceil(cy + rad_y)) + 1)
            if x0 >= x1 or y0 >= y1:
                continue

            dx = (np.arange(x0, x1, dtype=np.float32)[None, :] - cx) / rad_x
            dy = (np.arange(y0, y1, dtype=np.float32)[:, None] - cy) / rad_y
            r2 = dx * dx + dy * dy
            mask = r2 <= 1.0
            if not np.any(mask):
                continue

            # Inverted spherical lens sampling from the sharp street behind the glass
            sx = np.clip(np.rint(cx - dx * rad_x * 1.9).astype(np.intp), 0, W - 1)
            sy = np.clip(np.rint(cy - dy * rad_y * 1.9).astype(np.intp), 0, H - 1)
            refr = sharp[sy, sx] * 1.20

            # Subtle dark top-left inner rim + warm/bright lower-right specular crescent
            rim_dark = 1.0 - 0.30 * np.clip(-dx * 0.55 - dy * 0.70, 0.0, 1.0)
            spec_lo = np.exp(-((dx - 0.30) ** 2 + (dy - 0.36) ** 2) / 0.14) * 0.44
            spec_hi = np.exp(-((dx + 0.34) ** 2 + (dy + 0.34) ** 2) / 0.09) * 0.24
            drop_col = refr * rim_dark[..., None] + (spec_lo + spec_hi)[..., None]

            alpha = np.clip((1.0 - r2) * 3.2, 0.0, 1.0) * mask
            patch = base[y0:y1, x0:x1]
            patch[:] = patch * (1.0 - alpha[..., None]) + drop_col * alpha[..., None]

        np.clip(base * self._sill, 0.0, 1.0, out=img)
        return img
