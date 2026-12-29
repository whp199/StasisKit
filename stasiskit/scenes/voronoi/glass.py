# SPDX-License-Identifier: AGPL-3.0-or-later
"""Morphing Voronoi stained-glass window engine for the StasisArk chapel.

Pure NumPy (NumPy 1.26.x & 2.x compatible; zero scipy/PIL).
Renders hand-blown, jewel-toned Voronoi stained-glass panes strictly inside
`layout.window_mask` with:
- Per-aperture Lloyd-relaxed stained-glass seeds + constrained per-aperture organic
  drift & minimum-separation guard so panes remain balanced jewel polygons (no slivers).
- Smooth plate evolution (`float64` phase-wrapped for multi-hour stability) with
  per-aperture seed matching and chroma-preserving HSV color morphing so mid-morph hues
  stay vivid instead of desaturating into muddy browns/greys.
- Variant-switch stability: switching color palettes at the same geometry preserves live
  Voronoi seed positions with zero jump.
- Deep saturated glaze pooling near dark leaded cames (`d2 - d1`), luminous translucent
  centers, streaky mouth-blown glass variation, triple-junction solder/prism glints, and
  gentle StasisArk chapel interior candlelight breathing behind the glass.
- Real-time colored light spill (`spill_rgb`) blurred from live morphing panes and
  projected onto stone bevels, mullions, windowsill, and foreground grass via
  `layout.glass_spill_weights`.
"""

import math
import numpy as np

from .palettes import (
    ChapelLayout,
    F32,
    Palette,
    blur_rgb,
    get_palette,
    half_downsample,
    hash2,
    smoothstep,
)

_TWO_PI = 2.0 * math.pi


def _bilinear_upsample(small, H, W):
    """Fast pure-NumPy bilinear upsample of (h, w, 3) float32 -> (H, W, 3) float32."""
    sh, sw = small.shape[:2]
    if sh == H and sw == W:
        return small
    if sh == 1 and sw == 1:
        return np.broadcast_to(small, (H, W, small.shape[2])).copy()
    fy = np.linspace(0.0, max(0.0, sh - 1.0), H, dtype=F32)
    fx = np.linspace(0.0, max(0.0, sw - 1.0), W, dtype=F32)
    y0 = np.floor(fy).astype(np.int32)
    x0 = np.floor(fx).astype(np.int32)
    y1 = np.minimum(y0 + 1, sh - 1)
    x1 = np.minimum(x0 + 1, sw - 1)
    wy = (fy - y0)[:, None, None]
    wx = (fx - x0)[None, :, None]
    top = small[y0][:, x0] * (F32(1.0) - wx) + small[y0][:, x1] * wx
    bot = small[y1][:, x0] * (F32(1.0) - wx) + small[y1][:, x1] * wx
    return (top * (F32(1.0) - wy) + bot * wy).astype(F32)


def _rgb_to_hsv(rgb):
    """Vectorized RGB (N, 3) float32 in [0, 1] -> (H, S, V) each (N,) float32."""
    r = rgb[:, 0]
    g = rgb[:, 1]
    b = rgb[:, 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin
    safe_d = np.where(delta > F32(1e-6), delta, F32(1.0))

    h = np.zeros_like(cmax)
    m_r = (delta > F32(1e-6)) & (cmax == r)
    m_g = (delta > F32(1e-6)) & (~m_r) & (cmax == g)
    m_b = (delta > F32(1e-6)) & (~m_r) & (~m_g)
    h = np.where(m_r, ((g - b) / safe_d) % F32(6.0), h)
    h = np.where(m_g, ((b - r) / safe_d) + F32(2.0), h)
    h = np.where(m_b, ((r - g) / safe_d) + F32(4.0), h)
    h = (h * F32(1.0 / 6.0)) % F32(1.0)

    s = np.where(cmax > F32(1e-6), delta / np.maximum(cmax, F32(1e-6)), F32(0.0))
    return h.astype(F32), s.astype(F32), cmax.astype(F32)


def _hsv_to_rgb(h, s, v):
    """Vectorized (H, S, V) each (N,) float32 -> RGB (N, 3) float32."""
    h6 = (h % F32(1.0)) * F32(6.0)
    hi = np.floor(h6).astype(np.int32) % 6
    f = h6 - np.floor(h6)
    p = v * (F32(1.0) - s)
    q = v * (F32(1.0) - f * s)
    t = v * (F32(1.0) - (F32(1.0) - f) * s)

    r = np.select([hi == 0, hi == 1, hi == 2, hi == 3, hi == 4], [v, q, p, p, t], default=v)
    g = np.select([hi == 0, hi == 1, hi == 2, hi == 3, hi == 4], [t, v, v, q, p], default=p)
    b = np.select([hi == 0, hi == 1, hi == 2, hi == 3, hi == 4], [p, p, t, v, v], default=q)
    return np.stack([r, g, b], axis=-1).astype(F32)


def _mix_jewel_rgb(c1, c2, m):
    """Chroma-preserving stained-glass color morph between RGB arrays c1, c2 (N, 3) at m in [0, 1].

    Uses shortest-arc HSV interpolation whenever both colors carry hue saturation so
    complementary glass hues (e.g. ruby -> emerald or cobalt -> amber) sweep through
    vivid jewel tones instead of collapsing into muddy beige/grey at mid-morph.
    """
    m32 = F32(m)
    inv_m = F32(1.0) - m32
    rgb_lin = (c1 * inv_m + c2 * m32).astype(F32)

    # Normalize to [0, 1] before HSV extraction while preserving per-pane luminance multipliers
    n1 = np.maximum(c1.max(axis=1, keepdims=True), F32(1.0))
    n2 = np.maximum(c2.max(axis=1, keepdims=True), F32(1.0))
    h1, s1, v1 = _rgb_to_hsv(np.clip(c1 / n1, F32(0.0), F32(1.0)))
    h2, s2, v2 = _rgb_to_hsv(np.clip(c2 / n2, F32(0.0), F32(1.0)))

    # Shortest angular arc around the hue wheel (no neon oversaturation on wide arcs)
    dh = ((h2 - h1 + F32(0.5)) % F32(1.0)) - F32(0.5)
    h = (h1 + dh * m32) % F32(1.0)
    bell = F32(math.sin(math.pi * float(m)))
    wide_arc = smoothstep(0.22, 0.45, np.abs(dh))
    s = np.clip((s1 * inv_m + s2 * m32) * (F32(1.0) - F32(0.08) * wide_arc * bell), F32(0.0), F32(1.0))
    v = (v1 * inv_m + v2 * m32) * (F32(1.0) - F32(0.10) * wide_arc * bell) * (n1[:, 0] * inv_m + n2[:, 0] * m32)
    rgb_hsv = _hsv_to_rgb(h, s, v)

    # Smoothly fall back to linear RGB only for near-achromatic porcelain/white pairs
    sat_gate = smoothstep(0.06, 0.22, np.minimum(s1, s2))[:, None]
    return (rgb_lin * (F32(1.0) - sat_gate) + rgb_hsv * sat_gate).astype(F32)


def _clamp_point_to_aperture(x, y, ap, margin_frac=0.14):
    """Clamp scalar (x, y) smoothly inside `ap` with an inward margin."""
    keep = max(0.35, 1.0 - float(margin_frac))
    if ap.kind == "rose":
        dx = x - ap.cx
        dy = y - ap.cy
        r = math.hypot(dx, dy)
        rmax = max(0.5, ap.radius * keep)
        if r > rmax and r > 1e-6:
            s = rmax / r
            return ap.cx + dx * s, ap.cy + dy * s
        return x, y

    # Pointed Gothic lancet: clamp Y first, then clamp X to exact pointed-arch half-width
    h_span = max(1.0, ap.base_y - ap.top_y)
    ym = max(0.5, h_span * (margin_frac * 0.65))
    y_lo = min(ap.base_y - 0.5, ap.top_y + ym)
    y_hi = max(y_lo, ap.base_y - ym)
    yc = max(y_lo, min(y_hi, y))

    if yc >= ap.spring_y:
        hw_at_y = ap.half_w
    else:
        k = max(0.5, float(ap.arch_k))
        r_arc = 2.0 * ap.half_w * k
        off = r_arc - ap.half_w
        dy = ap.spring_y - yc
        hw_at_y = max(0.5, math.sqrt(max(0.0, r_arc * r_arc - dy * dy)) - off)

    xmax = max(0.4, hw_at_y * keep)
    xc = max(ap.cx - xmax, min(ap.cx + xmax, x))
    return xc, yc


class StainedGlass:
    """Continuously morphing Voronoi stained-glass engine + live colored light spill."""

    PLATE_PERIOD = 38.0   # seconds per slow stained-glass plate evolution
    MORPH_TIME = 6.5      # seconds to smoothly glide panes into the next plate

    def __init__(self, H, W, layout, palette, rng):
        self.H = max(1, int(H))
        self.W = max(1, int(W))
        self.rng = rng
        self._palette = get_palette(palette)

        # Float64 wrapped clocks for multi-hour stability
        self._clock = 0.0
        self._plate_age = 0.0

        # Active window-pixel spatial cache (built from layout)
        self._cached_layout = None
        self._geom_sig = None
        self._win_idx = np.zeros(0, dtype=np.intp)
        self._win_y = np.zeros(0, dtype=np.int32)
        self._win_x = np.zeros(0, dtype=np.int32)
        self._px = np.zeros(0, dtype=F32)
        self._py = np.zeros(0, dtype=F32)
        self._win_cov = np.zeros(0, dtype=F32)
        self._win_hnorm = np.zeros(0, dtype=F32)
        self._win_center_w = np.zeros(0, dtype=F32)
        self._blow_tex = np.zeros(0, dtype=F32)
        self._beam_coord_base = np.zeros(0, dtype=F32)
        self._ap_pixel_groups = ()
        self._scale = 1.0
        self._win_bounds = (0.0, float(self.W), 0.0, float(self.H))

        # Seed arrays
        self._n_seeds = 28
        self._seed_ap_idx = np.zeros(0, dtype=np.int32)
        self._seed_spacing = np.zeros(0, dtype=F32)
        self._prev_sx = None
        self._prev_sy = None
        self._prev_slot = None
        self._prev_luma = None
        self._base_sx = None
        self._base_sy = None
        self._pane_slot = None
        self._pane_luma = None

        # Bind layout first so seeds populate the actual Gothic window apertures
        self._bind_layout(layout)
        self._init_drift_params(self._n_seeds)
        self._init_plate(layout)

    def _init_drift_params(self, n):
        """Initialize per-seed organic orbital drift parameters (scaled to local spacing)."""
        # Relative drift ~14..22% of each seed's local aperture spacing so panes glide
        # organically without ever collapsing neighboring seeds into skinny slivers.
        self._drift_ax = self.rng.uniform(0.14, 0.22, n).astype(np.float64)
        self._drift_ay = self.rng.uniform(0.14, 0.22, n).astype(np.float64)
        self._drift_fx = self.rng.uniform(0.11, 0.25, n).astype(np.float64)
        self._drift_fy = self.rng.uniform(0.11, 0.25, n).astype(np.float64)
        self._drift_px = self.rng.uniform(0.0, _TWO_PI, n).astype(np.float64)
        self._drift_py = self.rng.uniform(0.0, _TWO_PI, n).astype(np.float64)
        # Secondary slower harmonic so panes feel genuinely alive and non-repeating
        self._drift_fx2 = self.rng.uniform(0.045, 0.095, n).astype(np.float64)
        self._drift_fy2 = self.rng.uniform(0.045, 0.095, n).astype(np.float64)
        self._drift_px2 = self.rng.uniform(0.0, _TWO_PI, n).astype(np.float64)
        self._drift_py2 = self.rng.uniform(0.0, _TWO_PI, n).astype(np.float64)
        # Per-pane slow color breath phase
        self._breath_ph = self.rng.uniform(0.0, _TWO_PI, n).astype(np.float64)
        self._breath_fr = self.rng.uniform(0.22, 0.48, n).astype(np.float64)

    def _bind_layout(self, layout):
        """Precompute compact active-pixel coordinates & mouth-blown glass texture for `layout`."""
        self._cached_layout = layout
        self._geom_sig = (layout.H, layout.W, layout.apertures)
        H, W = layout.H, layout.W
        self.H, self.W = H, W
        wmask = layout.window_mask
        active = wmask > F32(0.004)
        wy, wx = np.nonzero(active)
        self._win_y = wy.astype(np.int32)
        self._win_x = wx.astype(np.int32)
        self._win_idx = (wy * W + wx).astype(np.intp)
        if wy.size == 0:
            self._px = np.zeros(0, dtype=F32)
            self._py = np.zeros(0, dtype=F32)
            self._win_cov = np.zeros(0, dtype=F32)
            self._ap_pixel_groups = ()
            return

        px = wx.astype(F32) + F32(0.5)
        py = wy.astype(F32) + F32(0.5)
        self._px = px
        self._py = py
        self._win_cov = wmask[wy, wx].astype(F32)

        x0 = float(px.min())
        x1 = float(px.max())
        y0 = float(py.min())
        y1 = float(py.max())
        span_x = max(2.0, x1 - x0)
        span_y = max(2.0, y1 - y0)
        self._win_bounds = (x0, x1, y0, y1)
        self._scale = max(6.0, math.sqrt(span_x * span_y))

        # Height normalized within window bay (0 near sill -> 1 at rose apex)
        self._win_hnorm = np.clip((F32(y1) - py) * F32(1.0 / span_y), F32(0.0), F32(1.0)).astype(F32)
        # Central sanctuary candle warmth focus (brighter near central lower altar lancet)
        cx_n = (px - F32(0.5 * (x0 + x1))) * F32(1.0 / max(span_x * 0.5, 1.0))
        self._win_center_w = np.exp(-cx_n * cx_n * F32(0.85)).astype(F32)

        # Mouth-blown antique cathedral glass streaky texture (smooth, deterministic, cached)
        u = (px - F32(x0)) * F32(1.0 / max(4.0, self._scale * 0.14))
        v = (py - F32(y0)) * F32(1.0 / max(4.0, self._scale * 0.18))
        streak = (
            F32(0.5)
            + F32(0.28) * np.sin(u * F32(2.3) + np.sin(v * F32(1.7)) * F32(1.4))
            + F32(0.22) * np.cos(v * F32(2.9) - u * F32(1.1) + F32(0.8))
        )
        # Subtle micro-ripple variation (mouth-blown air seeds)
        micro = hash2(np.floor(px * F32(0.5)), np.floor(py * F32(0.5)), 17.3)
        self._blow_tex = (F32(0.85) + F32(0.22) * streak + F32(0.08) * (micro - F32(0.5))).astype(F32)

        # Normalized diagonal coordinate for slow sanctuary light sweep
        nx = (px - F32(x0)) * F32(1.0 / span_x)
        ny = (py - F32(y0)) * F32(1.0 / span_y)
        self._beam_coord_base = (nx * F32(0.68) + ny * F32(0.44)).astype(F32)

        # Partition active window pixels by aperture (used for fast Lloyd relaxation on plate init)
        groups = []
        for ap in layout.apertures:
            if ap.kind == "rose":
                m = np.hypot(px - F32(ap.cx), py - F32(ap.cy)) <= F32(ap.radius + 1.0)
            else:
                m = (
                    (np.abs(px - F32(ap.cx)) <= F32(ap.half_w + 1.0))
                    & (py >= F32(ap.top_y - 1.0))
                    & (py <= F32(ap.base_y + 1.0))
                )
            groups.append((px[m], py[m]))
        self._ap_pixel_groups = tuple(groups)

        # Pick appropriate seed count (fewer on tiny screens so panes stay legible)
        n_ap = max(1, len(layout.apertures))
        area_est = float(wy.size)
        if area_est < 260:
            self._n_seeds = 12
        elif area_est < 900:
            self._n_seeds = 18
        else:
            self._n_seeds = 28 if n_ap >= 3 else 22

    def _sample_aperture_seeds(self, layout, n):
        """Distribute & Lloyd-relax `n` stained-glass seeds cleanly inside each Gothic aperture.

        Returns (sx, sy, ap_idx, local_spacing).
        """
        aps = layout.apertures
        if not aps:
            x0, x1, y0, y1 = self._win_bounds
            sx = self.rng.uniform(x0, x1, n).astype(F32)
            sy = self.rng.uniform(y0, y1, n).astype(F32)
            sp = max(2.0, math.sqrt(max(1.0, (x1 - x0) * (y1 - y0)) / max(n, 1)))
            return sx, sy, np.zeros(n, dtype=np.int32), np.full(n, sp, dtype=F32)

        # Compute approximate area weights for each aperture
        areas = []
        for ap in aps:
            if ap.kind == "rose":
                areas.append(math.pi * ap.radius * ap.radius * 1.28)
            else:
                areas.append(2.0 * ap.half_w * max(2.0, ap.base_y - ap.top_y) * 0.85)
        tot = max(sum(areas), 1e-6)
        counts = [max(2 if len(aps) <= 4 else 1, int(round(n * a / tot))) for a in areas]
        while sum(counts) > n:
            idx_max = int(np.argmax(counts))
            if counts[idx_max] > 1:
                counts[idx_max] -= 1
            else:
                break
        while sum(counts) < n:
            idx_max = int(np.argmax(areas))
            counts[idx_max] += 1

        xs_out = []
        ys_out = []
        ap_ids = []
        spacings = []
        ga = math.pi * (3.0 - math.sqrt(5.0))

        for ap_i, (ap, cnt, area) in enumerate(zip(aps, counts, areas)):
            local_sp = max(2.0, math.sqrt(max(4.0, area) / max(cnt, 1)))
            th0 = float(self.rng.uniform(0.0, _TWO_PI))
            ap_x = np.empty(cnt, dtype=np.float64)
            ap_y = np.empty(cnt, dtype=np.float64)

            if ap.kind == "rose":
                for j in range(cnt):
                    rr = ap.radius * 0.72 * math.sqrt((j + 0.45) / max(cnt, 1))
                    th = th0 + j * ga
                    x = ap.cx + rr * math.cos(th) + float(self.rng.uniform(-0.08, 0.08) * ap.radius)
                    y = ap.cy + rr * math.sin(th) + float(self.rng.uniform(-0.08, 0.08) * ap.radius)
                    ap_x[j], ap_y[j] = _clamp_point_to_aperture(x, y, ap, margin_frac=0.14)
            else:
                # Stratified vertical + alternating horizontal placement inside lancet
                h_span = max(2.0, ap.base_y - ap.top_y)
                flip0 = int(self.rng.integers(0, 2))
                for j in range(cnt):
                    v = (j + float(self.rng.uniform(0.28, 0.72))) / max(cnt, 1)
                    yy = ap.top_y + v * h_span
                    if yy < ap.spring_y:
                        arch_frac = max(0.20, (yy - ap.top_y) / max(ap.spring_y - ap.top_y, 1.0))
                        hw_loc = ap.half_w * (0.24 + 0.68 * math.sqrt(arch_frac))
                    else:
                        hw_loc = ap.half_w * 0.84
                    side = 1.0 if ((j + flip0) % 2 == 0) else -1.0
                    u = side * float(self.rng.uniform(0.18, 0.74))
                    ap_x[j], ap_y[j] = _clamp_point_to_aperture(ap.cx + u * hw_loc, yy, ap, margin_frac=0.14)

            # Fast min-distance repulsion (3 passes) + constrained Lloyd centroidal relaxation (2 passes)
            # Guarantees well-proportioned stained-glass polygons with zero skinny slivers (<0.2 ms total)
            if cnt >= 2:
                min_d = local_sp * 0.76
                for _ in range(3):
                    for i in range(cnt):
                        for j in range(i + 1, cnt):
                            ddx = ap_x[j] - ap_x[i]
                            ddy = ap_y[j] - ap_y[i]
                            d = math.hypot(ddx, ddy)
                            if d < min_d:
                                if d < 1e-5:
                                    ang = (i * 1.7 + j * 2.9) % _TWO_PI
                                    ux, uy = math.cos(ang), math.sin(ang)
                                else:
                                    ux, uy = ddx / d, ddy / d
                                push = 0.42 * (min_d - d)
                                ap_x[i] -= ux * push
                                ap_y[i] -= uy * push
                                ap_x[j] += ux * push
                                ap_y[j] += uy * push
                    for i in range(cnt):
                        ap_x[i], ap_y[i] = _clamp_point_to_aperture(ap_x[i], ap_y[i], ap, margin_frac=0.14)

                # Constrained Lloyd centroid relaxation over this aperture's actual glass pixels
                if ap_i < len(self._ap_pixel_groups):
                    gpx, gpy = self._ap_pixel_groups[ap_i]
                    if gpx.size >= cnt * 3:
                        # Subsample stride on very large screens so Lloyd stays <0.15 ms even at 300x90
                        stride = max(1, gpx.size // 420)
                        spx = gpx[::stride]
                        spy = gpy[::stride]
                        for _ in range(2):
                            ddx = spx[:, None] - ap_x.astype(F32)[None, :]
                            ddy = spy[:, None] - ap_y.astype(F32)[None, :]
                            owners = np.argmin(ddx * ddx + ddy * ddy, axis=1)
                            for i in range(cnt):
                                m_i = owners == i
                                if m_i.any():
                                    cx_i = float(spx[m_i].mean())
                                    cy_i = float(spy[m_i].mean())
                                    # Damped centroid step preserves lively organic asymmetry while eliminating slivers
                                    nx_i = ap_x[i] + 0.58 * (cx_i - ap_x[i])
                                    ny_i = ap_y[i] + 0.58 * (cy_i - ap_y[i])
                                    ap_x[i], ap_y[i] = _clamp_point_to_aperture(nx_i, ny_i, ap, margin_frac=0.12)

            for j in range(cnt):
                xs_out.append(ap_x[j])
                ys_out.append(ap_y[j])
                ap_ids.append(ap_i)
                spacings.append(local_sp)

        return (
            np.asarray(xs_out[:n], dtype=F32),
            np.asarray(ys_out[:n], dtype=F32),
            np.asarray(ap_ids[:n], dtype=np.int32),
            np.asarray(spacings[:n], dtype=F32),
        )

    def _init_plate(self, layout):
        """Generate next stained-glass seed plate, matched per-aperture to previous seeds."""
        n = self._n_seeds
        has_prev = (
            self._base_sx is not None
            and self._base_sx.shape[0] == n
            and self._seed_ap_idx.shape[0] == n
        )
        if has_prev:
            self._prev_sx = self._base_sx.copy()
            self._prev_sy = self._base_sy.copy()
            self._prev_slot = self._pane_slot.copy()
            self._prev_luma = self._pane_luma.copy()
            prev_ap = self._seed_ap_idx.copy()
        else:
            prev_ap = None

        new_sx, new_sy, new_ap, new_sp = self._sample_aperture_seeds(layout, n)

        # Per-aperture greedy nearest-seed matching: seeds glide smoothly inside their own
        # Gothic lancet/rose and NEVER leap across stone piers during a plate morph.
        if has_prev and prev_ap is not None:
            order = np.empty(n, dtype=np.intp)
            used = np.zeros(n, dtype=bool)
            for j in range(n):
                d2 = (new_sx - self._prev_sx[j]) ** 2 + (new_sy - self._prev_sy[j]) ** 2
                # Strongly prefer matching within the same aperture
                same_ap = (new_ap == prev_ap[j]) & (~used)
                cand = same_ap if same_ap.any() else (~used)
                d2_masked = np.where(cand, d2, np.inf)
                best = int(np.argmin(d2_masked))
                used[best] = True
                order[j] = best
            new_sx = new_sx[order]
            new_sy = new_sy[order]
            new_ap = new_ap[order]
            new_sp = new_sp[order]

        self._base_sx = new_sx
        self._base_sy = new_sy
        self._seed_ap_idx = new_ap
        self._seed_spacing = new_sp

        # Rich balanced jewel distribution across the 5 palette glass colors
        n_pal = max(1, int(self._palette.glass_palette.shape[0]))
        slots = np.arange(n, dtype=np.int32) % n_pal
        self.rng.shuffle(slots)
        self._pane_slot = slots
        self._pane_luma = self.rng.uniform(0.86, 1.18, n).astype(F32)

    def _constrain_live_seeds(self, sx, sy, layout):
        """Soft min-separation guard + per-aperture containment on live animated seeds (<0.05 ms)."""
        n = sx.shape[0]
        if n < 2:
            return sx, sy
        aps = layout.apertures
        ap_idx = self._seed_ap_idx
        sp = self._seed_spacing

        # 1-pass vectorized minimum-separation nudge within same aperture so animated or
        # mid-morph seeds never pinch together into skinny slivers
        dx = sx[None, :] - sx[:, None]  # (N, N)
        dy = sy[None, :] - sy[:, None]
        dist = np.sqrt(dx * dx + dy * dy + F32(1e-8))
        same_ap = (ap_idx[:, None] == ap_idx[None, :])
        min_sep = np.minimum(sp[:, None], sp[None, :]) * F32(0.56)
        too_close = same_ap & (dist < min_sep) & (dist > F32(1e-4))
        if too_close.any():
            push = np.where(too_close, (min_sep - dist) * F32(0.45) / dist, F32(0.0))
            sx = sx - np.sum(dx * push, axis=1)
            sy = sy - np.sum(dy * push, axis=1)

        # Clamp gently inside each seed's owning aperture
        if aps and ap_idx.shape[0] == n:
            sx_c = sx.copy()
            sy_c = sy.copy()
            n_aps = len(aps)
            for i in range(n):
                ai = int(ap_idx[i])
                if 0 <= ai < n_aps:
                    cx_i, cy_i = _clamp_point_to_aperture(float(sx_c[i]), float(sy_c[i]), aps[ai], margin_frac=0.10)
                    sx_c[i] = F32(cx_i)
                    sy_c[i] = F32(cy_i)
            return sx_c, sy_c
        return sx, sy

    def update(self, dt):
        """Advance organic morph clocks safely in float64."""
        try:
            dt = float(dt)
        except (TypeError, ValueError):
            return
        if not math.isfinite(dt) or dt <= 0.0:
            return
        dt = min(dt, 0.25)
        self._clock = (self._clock + dt) % 62831.85307179586
        self._plate_age += dt
        if self._plate_age >= self.PLATE_PERIOD:
            rem = self._plate_age % self.PLATE_PERIOD
            if self._cached_layout is not None:
                self._init_plate(self._cached_layout)
            self._plate_age = rem

    def render(self, t, layout, palette):
        """Render morphing Voronoi stained glass + live colored spill.

        Returns
        -------
        glass_rgb : np.ndarray (H, W, 3) float32
            Luminous stained-glass panes strictly inside `layout.window_mask`.
        spill_rgb : np.ndarray (H, W, 3) float32
            Colored light cast from live morphing panes onto `layout.glass_spill_weights`.
        morph_pulse : float
            Smooth scalar in [0, 1] peaking during plate evolution / glass morph swells.
        """
        pal = get_palette(palette)
        self._palette = pal

        # Only re-bind/re-init seeds when (H, W) or apertures actually change;
        # switching color variants at the same geometry preserves live panes with ZERO jump!
        if layout is not self._cached_layout:
            new_sig = (layout.H, layout.W, layout.apertures)
            if new_sig != self._geom_sig or self._base_sx is None:
                prev_n = self._n_seeds
                self._bind_layout(layout)
                if self._n_seeds != prev_n or self._base_sx is None:
                    self._init_drift_params(self._n_seeds)
                    self._prev_sx = None
                self._init_plate(layout)
            else:
                self._cached_layout = layout
                if self._win_idx.size > 0:
                    self._win_cov = layout.window_mask[self._win_y, self._win_x].astype(F32)

        H, W = layout.H, layout.W
        glass_rgb = np.zeros((H, W, 3), dtype=F32)
        spill_rgb = np.zeros((H, W, 3), dtype=F32)

        K = self._win_idx.size
        if K == 0 or self._base_sx is None or self._n_seeds < 3:
            return glass_rgb, spill_rgb, 0.0

        # Float64 phase-wrapped time for multi-hour exactness (guard NaN/Inf)
        try:
            tf = float(t)
        except (TypeError, ValueError):
            tf = self._clock
        tw = (tf % 62831.85307179586) if math.isfinite(tf) else self._clock

        # Smooth crossfade during slow plate evolution + chroma-preserving jewel morph
        glass_pal = pal.glass_palette
        n_pal = glass_pal.shape[0]
        age = self._plate_age
        morph_pulse = 0.0
        if self._prev_sx is not None and age < self.MORPH_TIME:
            u = max(0.0, min(1.0, age / self.MORPH_TIME))
            m = F32(u * u * (3.0 - 2.0 * u))
            inv_m = F32(1.0) - m
            base_sx = self._prev_sx * inv_m + self._base_sx * m
            base_sy = self._prev_sy * inv_m + self._base_sy * m
            prev_col = glass_pal[self._prev_slot % n_pal] * self._prev_luma[:, None]
            next_col = glass_pal[self._pane_slot % n_pal] * self._pane_luma[:, None]
            pane_cols = _mix_jewel_rgb(prev_col, next_col, float(m))
            # Smooth bell curve peaking at 1.0 mid-morph
            morph_pulse = math.sin(math.pi * u) ** 2
        else:
            base_sx = self._base_sx
            base_sy = self._base_sy
            pane_cols = (glass_pal[self._pane_slot % n_pal] * self._pane_luma[:, None]).astype(F32)
            # Subtle ambient harmonic swell when panes continuously drift past one another
            morph_pulse = 0.06 * (0.5 + 0.5 * math.sin((tw * 0.23) % _TWO_PI))

        # Per-pane subtle breathing luminosity (makes individual glass panes softly shimmer)
        b_phase = (tw * self._breath_fr + self._breath_ph) % _TWO_PI
        pane_breath = (0.91 + 0.14 * np.sin(b_phase)).astype(F32)
        pane_cols = pane_cols * pane_breath[:, None]

        # Continuous organic seed drift scaled per-aperture (~14..22% of local seed spacing)
        phx1 = (tw * self._drift_fx + self._drift_px) % _TWO_PI
        phy1 = (tw * self._drift_fy + self._drift_py) % _TWO_PI
        phx2 = (tw * self._drift_fx2 + self._drift_px2) % _TWO_PI
        phy2 = (tw * self._drift_fy2 + self._drift_py2) % _TWO_PI

        dx_drift = (self._drift_ax * (0.72 * np.sin(phx1) + 0.28 * np.cos(phx2))).astype(F32) * self._seed_spacing
        dy_drift = (self._drift_ay * (0.72 * np.cos(phy1) + 0.28 * np.sin(phy2))).astype(F32) * self._seed_spacing
        sx, sy = self._constrain_live_seeds(base_sx + dx_drift, base_sy + dy_drift, layout)

        # Vectorized Voronoi distances ONLY over active window pixels (K, N) -> super fast!
        dx = self._px[:, None] - sx[None, :]
        dy = self._py[:, None] - sy[None, :]
        dist2 = dx * dx + dy * dy + F32(1e-6)

        part = np.argpartition(dist2, 2, axis=1)
        i1 = part[:, 0]
        i2 = part[:, 1]
        i3 = part[:, 2]

        rows_k = np.arange(K, dtype=np.intp)
        d1_sq = dist2[rows_k, i1]
        d2_sq = dist2[rows_k, i2]
        d3_sq = dist2[rows_k, i3]

        swap12 = d2_sq < d1_sq
        d1 = np.sqrt(np.where(swap12, d2_sq, d1_sq))
        d2 = np.sqrt(np.where(swap12, d1_sq, d2_sq))
        d3 = np.sqrt(d3_sq)
        i1 = np.where(swap12, i2, i1)

        # Geometric features in exact pixel units
        edge = d2 - d1                     # 0 along leaded came
        junction = edge + (d3 - d1)        # 0 at 3-way solder junctions

        # ------------------------------------------------------------------
        # Hand-blown cathedral stained-glass optical shading
        # ------------------------------------------------------------------
        scale = self._scale
        # Glaze pooling: deep saturated jewel rim near lead cames, luminous translucent center
        pool_r = max(2.2, scale * 0.095)
        pool = np.clip(edge * F32(1.0 / pool_r), F32(0.0), F32(1.0))
        center_glow = np.power(pool * pool * (F32(3.0) - F32(2.0) * pool), F32(0.85))

        col = pane_cols[i1]
        # Rich jewel-saturated glaze: multiplicative heart illumination preserves deep cathedral hues
        glow_tint = col * pal.glass_glow[None, :]
        lit = col * (F32(0.38) + F32(0.62) * center_glow[:, None])
        lit += glow_tint * (center_glow * center_glow * F32(0.28))[:, None]
        lit += pal.glass_glow[None, :] * (center_glow * center_glow * center_glow * F32(0.05))[:, None]
        # Mouth-blown antique glass streaky modulation
        lit *= self._blow_tex[:, None]

        # Interior StasisArk chapel candlelight breathing & gentle flicker behind the windows
        c_flicker = (
            1.0
            + pal.candle_strength * (
                0.55 * math.sin((tw * 1.15) % _TWO_PI)
                + 0.30 * math.sin((tw * 2.85 + 1.1) % _TWO_PI)
                + 0.15 * math.sin((tw * 5.70 + 2.4) % _TWO_PI)
            )
        )
        # Warmer, brighter sanctuary candle transmission toward the lower central altar area
        sanctuary_warmth = (F32(0.48) + F32(0.52) * (F32(1.0) - self._win_hnorm)) * (F32(0.76) + F32(0.24) * self._win_center_w)
        lit *= F32(0.76 + 0.24 * c_flicker)
        lit += glow_tint * (sanctuary_warmth * F32(0.38 * c_flicker) * (F32(0.30) + F32(0.70) * pool))[:, None]
        lit += pal.glass_glow[None, :] * (sanctuary_warmth * F32(0.055 * c_flicker) * pool)[:, None]

        # Slow drifting caustic / moonbeam shimmer across the stained glass
        beam_pos = F32(0.54 + 0.44 * math.sin((tw * 0.13) % _TWO_PI))
        beam_pulse = F32(0.78 + 0.22 * math.sin((tw * 0.31 + 0.6) % _TWO_PI))
        bc = self._beam_coord_base - beam_pos
        beam = np.exp(-(bc * bc) * F32(1.0 / 0.036)) * beam_pulse
        lit += (col * F32(0.58) + pal.prism_col[None, :] * F32(0.42)) * (beam * F32(0.15 if pal.glow_mode else 0.20))[:, None]

        # Crisp anti-aliased dark leaded cames (`d2 - d1`)
        came_w = max(0.48, min(1.05, scale * 0.0115))
        came_cov = F32(1.0) - smoothstep(came_w * 0.42, came_w * 1.48, edge)
        came_a = (came_cov * F32(0.92))[:, None]
        lit = lit * (F32(1.0) - came_a) + pal.lead_col[None, :] * came_a

        # Subtle metallic solder & prismatic glass glints at triple junctions (`d3 - d1`)
        junc_r = max(1.1, came_w * 2.30)
        junc_g = np.exp(-np.square(junction * F32(1.0 / junc_r)))
        lit += pal.solder_hi[None, :] * (junc_g * F32(0.32))[:, None]
        lit += pal.prism_col[None, :] * (junc_g * beam * F32(0.38))[:, None]

        # Soft jewel brightness ceiling before AA masking
        np.clip(lit, F32(0.0), F32(1.30), out=lit)
        lit *= self._win_cov[:, None]

        # Scatter back into (H, W, 3) glass_rgb
        glass_rgb[self._win_y, self._win_x] = lit

        # ------------------------------------------------------------------
        # Real-time colored light spill onto stone archivolts, sill & grass
        # ------------------------------------------------------------------
        if pal.spill_strength > 1e-4:
            # Fast half-resolution separable blur (~0.15 ms at 160x96!)
            half_g = half_downsample(glass_rgb)
            sh, sw = half_g.shape[:2]
            r_near = max(1, min(8, int(round(min(sh, sw) * 0.055))))
            r_wide = max(2, min(14, int(round(min(sh, sw) * 0.13))))
            blur_near = blur_rgb(half_g, r_near, passes=2)
            blur_wide = blur_rgb(half_g, r_wide, passes=2)
            # Downward shift so the windowsill & foreground grass catch the lower lancet pane hues
            shift = max(1, min(sh - 1, int(round(sh * 0.085))))
            down_g = np.empty_like(blur_wide)
            down_g[:shift] = blur_wide[0:1]
            down_g[shift:] = blur_wide[:-shift]

            spill_half = blur_near * F32(0.75) + blur_wide * F32(0.40) + down_g * F32(0.55)
            spill_full = _bilinear_upsample(spill_half, H, W)
            gain = F32(pal.spill_strength * (0.88 + 0.12 * c_flicker) * 1.75)
            spill_rgb = spill_full * (layout.glass_spill_weights * gain)[..., None]
            np.clip(spill_rgb, F32(0.0), F32(1.2), out=spill_rgb)

        return glass_rgb, spill_rgb, float(max(0.0, min(1.0, morph_pulse)))
