# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shared palettes, pure-NumPy 2D helpers, and frozen module contracts for VORONOI VINES.

Pure Python + NumPy only (compatible with NumPy 1.26.x and 2.x; no scipy, no PIL).
Coordinate convention across all voronoi modules (matching cathedral/kit.py):
- Pixel grids have shape (H, W) where H = 2 * cell_rows, W = cell_cols (roughly square pixels).
- x increases to the right (0..W), y increases DOWN (0..H); pixel centres at index + 0.5.
- Colours are linear-ish float32 RGB in 0..1 (bloom/glints may momentarily exceed 1 before shoulder()).
- 2D SDF helpers return signed distances in pixels (negative inside).
"""

from dataclasses import dataclass
import math
from typing import Optional

import numpy as np

F32 = np.float32
VARIANTS = ("crepuscule", "verriere", "tenseiji", "serre de nuit")


def hexrgb(s):
    """'#rrggbb' / '#rgb' / (r, g, b) -> float32 ndarray (3,)."""
    if isinstance(s, str):
        s = s.strip().lstrip("#")
        if len(s) == 3:
            s = "".join(c * 2 for c in s)
        return np.array([int(s[i:i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=F32)
    return np.asarray(s, dtype=F32)


def clamp01(x):
    """Clip scalar or ndarray to [0, 1] float32."""
    if np.ndim(x) == 0:
        v = float(x)
        return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)
    return np.clip(x, F32(0.0), F32(1.0)).astype(F32, copy=False)


def smoothstep(e0, e1, x):
    """Hermite smoothstep in float32; safe when e0 == e1."""
    span = float(e1) - float(e0)
    if abs(span) < 1e-9:
        return (np.asarray(x, dtype=F32) >= F32(e0)).astype(F32)
    t = np.clip((np.asarray(x, dtype=F32) - F32(e0)) * F32(1.0 / span), F32(0.0), F32(1.0))
    return (t * t * (F32(3.0) - F32(2.0) * t)).astype(F32)


def mix(a, b, t):
    """Linear blend a*(1-t) + b*t in float32."""
    t32 = np.asarray(t, dtype=F32)
    return (np.asarray(a, dtype=F32) * (F32(1.0) - t32) + np.asarray(b, dtype=F32) * t32).astype(F32)


def grid(H, W):
    """Pixel-centre coordinate grids (ys, xs), each (H, W) float32."""
    ys, xs = np.mgrid[0:H, 0:W].astype(F32)
    return ys + F32(0.5), xs + F32(0.5)


def hash2(ix, iy, seed=0.0):
    """Deterministic float32 pseudo-random hash in [0, 1) from integer/float grids."""
    h = np.sin(np.asarray(ix, dtype=F32) * F32(127.1)
               + np.asarray(iy, dtype=F32) * F32(311.7)
               + F32(seed * 74.7)) * F32(43758.5453)
    return (h - np.floor(h)).astype(F32)


def _box_blur_1d(arr, r, axis):
    n = arr.shape[axis]
    if r <= 0 or n <= 1:
        return arr
    r = min(int(r), n - 1)
    pad = [(0, 0)] * arr.ndim
    pad[axis] = (r, r)
    p = np.pad(arr, pad, mode="edge")
    cs = np.cumsum(p, axis=axis, dtype=F32)
    zshape = list(p.shape)
    zshape[axis] = 1
    cs = np.concatenate([np.zeros(zshape, dtype=F32), cs], axis=axis)
    hi = [slice(None)] * arr.ndim
    lo = [slice(None)] * arr.ndim
    hi[axis] = slice(2 * r + 1, 2 * r + 1 + n)
    lo[axis] = slice(0, n)
    return (cs[tuple(hi)] - cs[tuple(lo)]) * F32(1.0 / (2 * r + 1))


def blur_rgb(img, r, passes=2):
    """Fast edge-padded separable box blur (~Gaussian for passes=2) on (H, W) or (H, W, C) float32."""
    r = int(r)
    if r < 1 or img.size == 0:
        return img.astype(F32, copy=False)
    out = img.astype(F32, copy=False)
    for _ in range(max(1, int(passes))):
        out = _box_blur_1d(out, r, axis=0)
        out = _box_blur_1d(out, r, axis=1)
    return out


def half_downsample(img):
    """2x2 box downsample for fast half-res bloom (handles odd H/W safely)."""
    H, W = img.shape[:2]
    if H < 2 or W < 2:
        return img.astype(F32, copy=True)
    p = np.pad(img, ((0, H % 2), (0, W % 2), (0, 0)) if img.ndim == 3 else ((0, H % 2), (0, W % 2)), mode="edge")
    return ((p[0::2, 0::2] + p[1::2, 0::2] + p[0::2, 1::2] + p[1::2, 1::2]) * F32(0.25)).astype(F32)


def shoulder(img, knee=0.70):
    """In-place C1-smooth asymptotic highlight shoulder strictly < 1.0.

    Compresses peak channel above `knee` via `knee + head * over / (over + head)`
    (exact slope 1 at `knee`, strict asymptote 1.0, never hard-clips) while
    preserving jewel chroma on stained glass and only gently warming extreme cores.
    """
    np.clip(img, F32(0.0), F32(8.0), out=img)
    k = F32(max(0.1, min(0.92, float(knee))))
    head = F32(1.0) - k
    peak = img.max(axis=-1, keepdims=True)
    over = np.maximum(peak - k, F32(0.0))
    # True asymptotic peak strictly in [0, 1)
    mapped = np.where(peak > k, k + head * (over / (over + head)), peak)
    scale = mapped / np.maximum(peak, F32(1e-6))
    img *= scale
    # Subtle warm highlight desaturation ONLY for very intense cores (lantern/candle)
    desat = np.clip((peak - F32(1.35)) * F32(0.22), F32(0.0), F32(0.28))
    if float(desat.max()) > 1e-4:
        img += (mapped - img) * desat
    np.clip(img, F32(0.0), F32(0.996), out=img)
    return img


# =============================================================================
# 2D signed distance functions (pixel units, negative inside)
# =============================================================================
def sd_circle(x, y, cx, cy, r):
    return (np.hypot(x - F32(cx), y - F32(cy)) - F32(r)).astype(F32)


def sd_ellipse(x, y, cx, cy, rx, ry):
    rx, ry = max(float(rx), 1e-3), max(float(ry), 1e-3)
    px, py = x - F32(cx), y - F32(cy)
    k0 = np.hypot(px * F32(1.0 / rx), py * F32(1.0 / ry))
    k1 = np.hypot(px * F32(1.0 / (rx * rx)), py * F32(1.0 / (ry * ry)))
    return (k0 * (k0 - F32(1.0)) / np.maximum(k1, F32(1e-6))).astype(F32)


def sd_box(x, y, cx, cy, hw, hh, r=0.0):
    qx = np.abs(x - F32(cx)) - F32(hw - r)
    qy = np.abs(y - F32(cy)) - F32(hh - r)
    return (np.hypot(np.maximum(qx, F32(0.0)), np.maximum(qy, F32(0.0)))
            + np.minimum(np.maximum(qx, qy), F32(0.0)) - F32(r)).astype(F32)


def sd_segment(x, y, ax, ay, bx, by):
    """Distance to segment AB, and parameter h in [0, 1] of closest point."""
    pax, pay = x - F32(ax), y - F32(ay)
    bax, bay = F32(bx - ax), F32(by - ay)
    denom = max(float(bax * bax + bay * bay), 1e-9)
    h = np.clip((pax * bax + pay * bay) * F32(1.0 / denom), F32(0.0), F32(1.0))
    return np.hypot(pax - bax * h, pay - bay * h).astype(F32), h.astype(F32)


def sd_capsule(x, y, ax, ay, bx, by, ra, rb=None):
    rb = ra if rb is None else rb
    d, h = sd_segment(x, y, ax, ay, bx, by)
    return (d - (F32(ra) + F32(rb - ra) * h)).astype(F32)


def sd_arch(x, y, cx, spring_y, half_w, k=1.0, base_y=None):
    """Pointed Gothic arch opening (y grows down; opens downward from apex to base_y).

    half_w: half width; spring_y: row where curve begins; k: 0.5 round, 1.0 equilateral, >1 lancet.
    """
    half_w = max(float(half_w), 0.5)
    k = max(0.5, float(k))
    r = 2.0 * half_w * k
    off = r - half_w
    dx = x - F32(cx)
    dy = y - F32(spring_y)
    top = np.maximum(np.hypot(dx - F32(off), dy) - F32(r),
                     np.hypot(dx + F32(off), dy) - F32(r))
    sides = np.abs(dx) - F32(half_w)
    if base_y is not None:
        sides = np.maximum(sides, y - F32(base_y))
    return np.where(y > F32(spring_y), sides, top).astype(F32)


def cover(d, aa=1.0):
    """Anti-aliased coverage (0..1) from a signed distance in pixel units."""
    return np.clip(F32(0.5) - np.asarray(d, dtype=F32) * F32(1.0 / max(float(aa), 1e-3)),
                   F32(0.0), F32(1.0)).astype(F32)


def arch_apex_y(spring_y, half_w, k=1.0):
    """Exact pixel Y of the pointed apex of sd_arch(cx, spring_y, half_w, k)."""
    k = max(0.5, float(k))
    r = 2.0 * half_w * k
    off = r - half_w
    return float(spring_y) - math.sqrt(max(0.0, r * r - off * off))


# =============================================================================
# Frozen Variant Palettes (4 looks uniting StasisArk chapel + Neon keepsake)
# =============================================================================
@dataclass(frozen=True)
class Palette:
    name: str
    # Sky & exterior night/dawn atmosphere
    sky_top: np.ndarray          # (3,)
    sky_hor: np.ndarray          # (3,)
    star_col: np.ndarray         # (3,)
    moon_col: np.ndarray         # (3,)
    cloud_col: np.ndarray        # (3,)
    star_density: float          # 0..1 (lower for sunlit morning cloister)
    has_moon: bool
    # Weathered mossy chapel stone masonry
    stone_dark: np.ndarray       # (3,)
    stone_mid: np.ndarray        # (3,)
    stone_hi: np.ndarray         # (3,)
    mortar_col: np.ndarray       # (3,)
    moss_col: np.ndarray         # (3,)
    arch_trim: np.ndarray        # (3,)
    sill_col: np.ndarray         # (3,)
    # Morphing stained glass & interior candlelight
    glass_palette: np.ndarray    # (5, 3) jewel pane hues
    glass_glow: np.ndarray       # (3,) warm interior candle / chapel ambient glow
    lead_col: np.ndarray         # (3,) dark leaded came
    solder_hi: np.ndarray        # (3,) triple-junction solder / glass glint
    prism_col: np.ndarray        # (3,) subtle prism shimmer on morphing came
    candle_strength: float       # interior candle flicker modulation amplitude
    spill_strength: float        # colored glass-light spill onto stone & grass
    # Procedural Voronoi vines & non-overlapping botanicals
    vine_rim: np.ndarray         # (3,) dark outer silhouette edge over bright glass
    vine_body: np.ndarray        # (3,) primary living vine stem color
    vine_spec: np.ndarray        # (3,) thin luminous specular centerline
    vine_wood: np.ndarray        # (3,) shadowed receding woody tendril color
    tendril_col: np.ndarray      # (3,) curling shoot tip accent
    leaf_fill: np.ndarray        # (3,) translucent leaf body
    leaf_edge: np.ndarray        # (3,) crisp leaf margin
    leaf_vein: np.ndarray        # (3,) raised pale midrib & pinnate veins
    leaf_trans: float            # 0..1 how strongly backlit glass tints leaves
    blossom_outer: np.ndarray    # (4, 3) 4 outer-petal sub-palettes
    blossom_inner: np.ndarray    # (4, 3) 4 inner-petal sub-palettes
    blossom_center: np.ndarray   # (4, 3) 4 glowing stamen/pollen colors
    bud_col: np.ndarray          # (3,) small-cell berry/bud fill
    bud_glow: np.ndarray         # (3,) berry highlight
    petal_col: np.ndarray        # (3,) detached drifting petals tint
    # Foreground garden framing, lantern & post-processing
    fg_dark: np.ndarray          # (3,) foreground grass/hedge silhouette base
    fg_mid: np.ndarray           # (3,) foreground foliage midtone
    fg_tip: np.ndarray           # (3,) moonlit/sunlit foliage tips
    lantern_core: np.ndarray     # (3,) wrought-iron garden lantern flame core
    lantern_halo: np.ndarray     # (3,) warm lantern spill halo
    firefly_col: np.ndarray      # (3,) drifting firefly / pollen mote glow
    mist_col: np.ndarray         # (3,) low garden night mist
    mist_strength: float
    bloom_gain: float
    vignette_strength: float
    glow_mode: bool              # True for luminous/nocturnal looks (stronger glow)


def _pal(name, **kw):
    """Build a frozen Palette converting hex strings / RGB tuples to float32 arrays."""
    def a(k):
        return hexrgb(kw[k])

    def mat(k):
        return np.stack([hexrgb(c) for c in kw[k]], axis=0).astype(F32)

    return Palette(
        name=name,
        sky_top=a("sky_top"),
        sky_hor=a("sky_hor"),
        star_col=a("star_col"),
        moon_col=a("moon_col"),
        cloud_col=a("cloud_col"),
        star_density=float(kw["star_density"]),
        has_moon=bool(kw["has_moon"]),
        stone_dark=a("stone_dark"),
        stone_mid=a("stone_mid"),
        stone_hi=a("stone_hi"),
        mortar_col=a("mortar_col"),
        moss_col=a("moss_col"),
        arch_trim=a("arch_trim"),
        sill_col=a("sill_col"),
        glass_palette=mat("glass_palette"),
        glass_glow=a("glass_glow"),
        lead_col=a("lead_col"),
        solder_hi=a("solder_hi"),
        prism_col=a("prism_col"),
        candle_strength=float(kw["candle_strength"]),
        spill_strength=float(kw["spill_strength"]),
        vine_rim=a("vine_rim"),
        vine_body=a("vine_body"),
        vine_spec=a("vine_spec"),
        vine_wood=a("vine_wood"),
        tendril_col=a("tendril_col"),
        leaf_fill=a("leaf_fill"),
        leaf_edge=a("leaf_edge"),
        leaf_vein=a("leaf_vein"),
        leaf_trans=float(kw["leaf_trans"]),
        blossom_outer=mat("blossom_outer"),
        blossom_inner=mat("blossom_inner"),
        blossom_center=mat("blossom_center"),
        bud_col=a("bud_col"),
        bud_glow=a("bud_glow"),
        petal_col=a("petal_col"),
        fg_dark=a("fg_dark"),
        fg_mid=a("fg_mid"),
        fg_tip=a("fg_tip"),
        lantern_core=a("lantern_core"),
        lantern_halo=a("lantern_halo"),
        firefly_col=a("firefly_col"),
        mist_col=a("mist_col"),
        mist_strength=float(kw["mist_strength"]),
        bloom_gain=float(kw["bloom_gain"]),
        vignette_strength=float(kw["vignette_strength"]),
        glow_mode=bool(kw["glow_mode"]),
    )


PALETTES = {
    # 0. Candlelit twilight chapel garden (default)
    "crepuscule": _pal(
        "crepuscule",
        sky_top="#070c1c", sky_hor="#18223d", star_col="#dce8ff", moon_col="#e8e4d4",
        cloud_col="#232c4a", star_density=0.85, has_moon=True,
        stone_dark="#121622", stone_mid="#222736", stone_hi="#383e52",
        mortar_col="#0b0d14", moss_col="#1b3a2e", arch_trim="#3f4354", sill_col="#2b303f",
        glass_palette=("#c82e4c", "#e69a2e", "#2458b8", "#1e8878", "#7e3ca8"),
        glass_glow="#ffbe68", lead_col="#0b0d12", solder_hi="#f5dfa6", prism_col="#9be2ff",
        candle_strength=0.22, spill_strength=0.58,
        vine_rim="#07120e", vine_body="#2f8d68", vine_spec="#9cf0c8",
        vine_wood="#1e2421", tendril_col="#7de6b8",
        leaf_fill="#1d5f47", leaf_edge="#42a87e", leaf_vein="#a8e8c8", leaf_trans=0.42,
        blossom_outer=("#f06658", "#f6b848", "#c286f0", "#f4e6cc"),
        blossom_inner=("#ffaba0", "#ffe08c", "#e4c4ff", "#fff6e6"),
        blossom_center=("#ffe67a", "#fff2a6", "#ffdc78", "#ffd462"),
        bud_col="#f0c868", bud_glow="#fff0b0", petal_col="#f6a89c",
        fg_dark="#070e10", fg_mid="#122620", fg_tip="#2a5240",
        lantern_core="#fff0b8", lantern_halo="#ff9e42", firefly_col="#ffe886",
        mist_col="#1a263e", mist_strength=0.22, bloom_gain=0.55, vignette_strength=0.34,
        glow_mode=True,
    ),
    # 1. Sunlit morning cloister — homage to Neon's Parchment & Verriere
    "verriere": _pal(
        "verriere",
        sky_top="#294c78", sky_hor="#94adc2", star_col="#fff8e8", moon_col="#fff2cc",
        cloud_col="#c9d4dc", star_density=0.0, has_moon=False,
        stone_dark="#3c3730", stone_mid="#686054", stone_hi="#928878",
        mortar_col="#28241f", moss_col="#3a5e3c", arch_trim="#a49986", sill_col="#7a7060",
        glass_palette=("#d44c3c", "#e8a838", "#3468a6", "#2c8a6c", "#984a74"),
        glass_glow="#fff0c4", lead_col="#1a1612", solder_hi="#ffe8a8", prism_col="#c2ecff",
        candle_strength=0.10, spill_strength=0.52,
        vine_rim="#132218", vine_body="#2f664a", vine_spec="#88c89c",
        vine_wood="#36322b", tendril_col="#62ab78",
        leaf_fill="#2c6a4a", leaf_edge="#4d9468", leaf_vein="#b6e2b4", leaf_trans=0.46,
        blossom_outer=("#d64b3a", "#e69a36", "#a84c76", "#426ba6"),
        blossom_inner=("#f28b78", "#f7c874", "#d684aa", "#82a8dc"),
        blossom_center=("#ffe276", "#fff2b0", "#ffd97a", "#ffe896"),
        bud_col="#e0a43c", bud_glow="#ffe69c", petal_col="#f08a7c",
        fg_dark="#142218", fg_mid="#24442c", fg_tip="#4a7c4e",
        lantern_core="#ffe8a4", lantern_halo="#e89a44", firefly_col="#fff4b8",
        mist_col="#8ea2a8", mist_strength=0.14, bloom_gain=0.38, vignette_strength=0.22,
        glow_mode=False,
    ),
    # 2. Moonlit alabaster sanctuary — homage to Seifu Yohei III Tenseiji & Neon's Porcelain
    "tenseiji": _pal(
        "tenseiji",
        sky_top="#0a1628", sky_hor="#1e3a54", star_col="#eef8ff", moon_col="#e6f4ff",
        cloud_col="#2e526e", star_density=0.75, has_moon=True,
        stone_dark="#1a2836", stone_mid="#32485c", stone_hi="#567288",
        mortar_col="#101a24", moss_col="#245258", arch_trim="#6e8ca0", sill_col="#446074",
        glass_palette=("#2660a8", "#3c94ad", "#64b8cc", "#224688", "#9cd8e8"),
        glass_glow="#a6dcf5", lead_col="#0c1824", solder_hi="#f0faff", prism_col="#c8f2ff",
        candle_strength=0.14, spill_strength=0.50,
        vine_rim="#091624", vine_body="#3276b8", vine_spec="#d2f4ff",
        vine_wood="#1e2f40", tendril_col="#88d4f2",
        leaf_fill="#225e78", leaf_edge="#52a4c4", leaf_vein="#e4f8ff", leaf_trans=0.48,
        blossom_outer=("#f0f6fc", "#4a8cd6", "#7cb8e8", "#e8d69a"),
        blossom_inner=("#ffffff", "#9ac8f4", "#c4e6fa", "#fff2c6"),
        blossom_center=("#f8dc78", "#ffe894", "#fff4b8", "#ffe47a"),
        bud_col="#e8d488", bud_glow="#fff6cc", petal_col="#d8eefc",
        fg_dark="#091620", fg_mid="#163242", fg_tip="#3c6e80",
        lantern_core="#e4f4ff", lantern_halo="#66b6e0", firefly_col="#ccf4ff",
        mist_col="#264860", mist_strength=0.24, bloom_gain=0.40, vignette_strength=0.30,
        glow_mode=True,
    ),
    # 3. Midnight Neon conservatory — direct homage to Neon's keepsake default (#080c15, #4be3c1, #ff5eb8)
    "serre de nuit": _pal(
        "serre de nuit",
        sky_top="#050812", sky_hor="#0e182e", star_col="#a8f6ff", moon_col="#c6e8ff",
        cloud_col="#16223e", star_density=1.0, has_moon=True,
        stone_dark="#0b101d", stone_mid="#161f33", stone_hi="#263452",
        mortar_col="#06080f", moss_col="#123d3c", arch_trim="#2e4260", sill_col="#1c2940",
        glass_palette=("#2294d4", "#d93c9c", "#6c48d8", "#18a89a", "#e4963c"),
        glass_glow="#5cd4ec", lead_col="#060912", solder_hi="#b8fff4", prism_col="#76f4ff",
        candle_strength=0.18, spill_strength=0.56,
        vine_rim="#050c14", vine_body="#38d4b2", vine_spec="#a3fff0",
        vine_wood="#142228", tendril_col="#66ffe6",
        leaf_fill="#18787a", leaf_edge="#4be3c1", leaf_vein="#a3fff0", leaf_trans=0.52,
        blossom_outer=("#ff5eb8", "#4ed8ff", "#b88aff", "#ffb85c"),
        blossom_inner=("#ffa6da", "#a6ecff", "#dcc4ff", "#ffe0a8"),
        blossom_center=("#ffd479", "#c9f6ff", "#ffd479", "#fff1b8"),
        bud_col="#ffd479", bud_glow="#fff6cc", petal_col="#ff8cd0",
        fg_dark="#050b12", fg_mid="#0e262c", fg_tip="#246468",
        lantern_core="#ffe4ae", lantern_halo="#d8549c", firefly_col="#6efae8",
        mist_col="#12243a", mist_strength=0.26, bloom_gain=0.46, vignette_strength=0.36,
        glow_mode=True,
    ),
}


def get_palette(variant):
    """Resolve variant index (int), name (str), or Palette -> Palette."""
    if isinstance(variant, Palette):
        return variant
    if isinstance(variant, int):
        return PALETTES[VARIANTS[variant % len(VARIANTS)]]
    name = str(variant).strip().lower()
    return PALETTES.get(name, PALETTES[VARIANTS[0]])


# =============================================================================
# Frozen Inter-Module Contracts (chapel.py, glass.py, vines.py, scene.py)
# =============================================================================
@dataclass(frozen=True)
class WindowAperture:
    """Geometry of one Gothic stained-glass opening in pixel coordinates."""
    kind: str                    # "lancet" or "rose"
    cx: float
    cy: float
    half_w: float
    spring_y: float              # for "rose", equals cy
    base_y: float                # sill/bottom Y (for "rose", cy + radius)
    top_y: float                 # apex Y (for "rose", cy - radius)
    radius: float                # for "rose", circle radius; for "lancet", half_w
    arch_k: float = 1.0          # sd_arch pointedness factor


@dataclass
class ChapelLayout:
    """Baked static exterior chapel & garden geometry for one (H, W, variant).

    Produced by `chapel.build_chapel(H, W, variant, rng)`.
    All spatial arrays have shape (H, W) or (H, W, 3) and dtype float32 (except
    `vine_domain_mask` which is bool).
    """
    H: int
    W: int
    variant: str
    static_rgb: np.ndarray           # (H, W, 3) float32 sky + chapel masonry + archivolts + sill
    window_mask: np.ndarray          # (H, W) float32 0..1 AA stained-glass aperture interiors (minus tracery)
    tracery_mask: np.ndarray         # (H, W) float32 0..1 AA stone mullions & rose tracery bars
    facade_mask: np.ndarray          # (H, W) float32 0..1 AA chapel wall/gable/buttress/sill stone
    vine_domain_mask: np.ndarray     # (H, W) bool domain where Voronoi vines creep (stone + mullions + glass)
    sill_y: float                    # pixel Y of windowsill / vine root line near garden border
    glass_spill_weights: np.ndarray  # (H, W) float32 0..1 where stone bevels/sill/grass catch glass light
    fg_mask: np.ndarray              # (H, W) float32 0..1 AA static foreground border/lantern post
    fg_rgb: np.ndarray               # (H, W, 3) float32 foreground border base color
    sky_mask: np.ndarray             # (H, W) float32 0..1 AA open sky mask
    lantern_pos: Optional[tuple]     # (x, y) pixel coords of garden lantern flame, or None on tiny sizes
    apertures: tuple                 # tuple[WindowAperture, ...]
    stars: np.ndarray                # (K, 4) float32 (x, y, brightness, phase) stars in sky
    grass_blades: np.ndarray         # (M, 5) float32 (x0, y0, height, lean, phase) foreground swaying grass
