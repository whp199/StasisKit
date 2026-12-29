# SPDX-License-Identifier: AGPL-3.0-or-later
"""Procedural non-overlapping Voronoi Vine engine for the StasisArk chapel scene.

Faithfully translates Neon's 5-stage Voronoi Vine keepsake into a fast,
pure-Python + NumPy real-time pixel simulation (NumPy 1.26.x & 2.x compatible,
zero scipy / PIL dependencies):

1. Bridson Poisson disk sampling inside `layout.vine_domain_mask` (adaptive cell
   spacing so blossoms, veined leaves, and buds remain crisply legible from
   40x12 terminals up to 300x90 desktops and portrait mobile screens).
2. Exterior guard sites along outward domain normals + Bowyer-Watson Delaunay
   triangulation -> clipped Voronoi dual cells and corner adjacency graph.
3. Topology-preserving corner relaxation (damped Laplacian + short-edge spring
   repulsion with signed cross-product non-inversion rollback) so vine paths
   flow like organic curves instead of jagged polygons.
4. Multi-root synchronized bottom-up least-abrupt-turn spanning-forest vines
   anchored along the garden windowsill (`layout.sill_y`), with swirl bias,
   chronological side-branching, hierarchy tapering, and cumulative arc-length
   growth timing (`node_time`).
5. Pole-of-inaccessibility cell analysis computing maximum inscribed `inradius`,
   nearest vine attachment point (`attach_pt`), and size-tiered non-overlapping
   botanicals (plump two-tier blossoms with glowing stamens, backlit translucent
   veined leaves, and luminous single/twin berry buds) each tethered by a petiole
   stem and unfurling strictly in the passing vine's wake.
"""

from dataclasses import dataclass
import heapq
import math
from typing import List, Optional, Tuple

import numpy as np

from .palettes import (
    ChapelLayout,
    F32,
    Palette,
    cover,
    get_palette,
    sd_capsule,
    sd_segment,
    smoothstep,
)

TAU = 2.0 * math.pi
_SQRT1_2 = math.sqrt(0.5)
_DIRS8 = (
    (1.0, 0.0),
    (_SQRT1_2, _SQRT1_2),
    (0.0, 1.0),
    (-_SQRT1_2, _SQRT1_2),
    (-1.0, 0.0),
    (-_SQRT1_2, -_SQRT1_2),
    (0.0, -1.0),
    (_SQRT1_2, -_SQRT1_2),
)
_DIRS6 = tuple((math.cos(k * TAU / 6.0), math.sin(k * TAU / 6.0)) for k in range(6))


# =============================================================================
# Internal Cycle Data Structures
# =============================================================================
@dataclass
class _VineTip:
    """Terminal shoot tip that unfurls into a curled spiral tendril."""
    x: float
    y: float
    ang: float
    curl_dir: float
    curl_r: float
    base_rad: float
    end_norm: float
    depth: int


@dataclass
class _FloralItem:
    """One strictly non-overlapping cell botanical tethered to its nearest vine."""
    kind: str            # "flower" | "leaf" | "bud"
    cx: float
    cy: float
    inradius: float
    attach_x: float
    attach_y: float
    arrive_norm: float
    ang: float           # blossom base rotation or outward leaf orientation
    petals: int          # 5..7 for flowers
    pal_idx: int         # 0..3 blossom sub-palette index
    phase: float         # gentle per-floral breathing / sway phase
    x0: int
    x1: int
    y0: int
    y1: int
    # Pivot point for scaling (blossom/bud center, or leaf base)
    pivot_x: float = 0.0
    pivot_y: float = 0.0
    # Pre-baked local stamp bounds (1-px horizontal pad for smooth subpixel sway)
    stamp_x0: int = 0
    stamp_x1: int = 0
    stamp_y0: int = 0
    stamp_y1: int = 0
    # Leaves: full (h, w, 6) [pet_rim, pet_cov, leaf_rim, leaf_cov, leaf_edge, leaf_vein]
    leaf_pack: Optional[np.ndarray] = None
    # Flowers & buds: raw geo masks so palette/mode switching re-colorizes instantaneously
    geo_pack: Optional[np.ndarray] = None
    # Cached premultiplied RGBA stamps keyed by (palette.name, ascii_mode):
    # - rgba_full includes petiole + body (single-pass blit when fully open)
    # - rgba_body excludes petiole (bilinearly downscaled smoothly during unfurl/shed)
    rgba_full: Optional[np.ndarray] = None
    rgba_body: Optional[np.ndarray] = None
    rgba_key: Tuple[str, bool] = ("", False)
    triggered: bool = False


@dataclass
class _VineCycle:
    """One complete precomputed Voronoi vine generation."""
    H: int
    W: int
    spacing: float
    max_dist: float
    vine_d_center: np.ndarray   # (H, W) float32 distance to nearest vine centerline
    vine_rad: np.ndarray        # (H, W) float32 radius of nearest vine
    vine_arrive: np.ndarray     # (H, W) float32 normalized arrival time in [0, 1]
    vine_depth: np.ndarray      # (H, W) float32 branch depth weight (0=trunk, 1=twig)
    tips: List[_VineTip]
    florals: List[_FloralItem]


# =============================================================================
# Stage 1–5 Pure-Python / NumPy Voronoi Vine Builder
# =============================================================================
def _pick_spacing(H: int, W: int, domain_mask: np.ndarray) -> Tuple[float, int]:
    """Choose adaptive Poisson spacing & site cap for any canvas size/aspect."""
    dom_area = float(np.count_nonzero(domain_mask))
    if dom_area < 24.0:
        return 6.0, 0
    target_n = max(12.0, min(56.0, math.sqrt(dom_area) * 0.52))
    spacing = math.sqrt(dom_area / (target_n * 1.15))
    min_dim = float(min(H, W))
    spacing = max(5.0, min(spacing, max(7.0, min_dim * 0.20)))
    max_sites = 58
    spacing = max(spacing, math.sqrt(dom_area / (max_sites * 1.15)))
    return float(spacing), max_sites


def _is_well_inside(domain_mask: np.ndarray, H: int, W: int, x: float, y: float, margin: float) -> bool:
    ix = int(x)
    iy = int(y)
    if ix < 0 or iy < 0 or ix >= W or iy >= H or not domain_mask[iy, ix]:
        return False
    if margin <= 0.5:
        return True
    for dx, dy in _DIRS8:
        px = int(x + dx * margin)
        py = int(y + dy * margin)
        if px < 0 or py < 0 or px >= W or py >= H or not domain_mask[py, px]:
            return False
    return True


def _poisson_sample(
    domain_mask: np.ndarray,
    H: int,
    W: int,
    sill_y: float,
    spacing: float,
    max_sites: int,
    rng: np.random.Generator,
) -> List[Tuple[float, float]]:
    """Stage 1: Bridson Poisson disk sampling inside `domain_mask`."""
    if max_sites <= 0:
        return []
    ys_true, xs_true = np.nonzero(domain_mask)
    n_true = len(xs_true)
    if n_true < 8:
        return []

    cell_size = spacing / math.sqrt(2.0)
    inv_cell = 1.0 / cell_size
    gw = max(1, int(math.ceil(W * inv_cell)))
    gh = max(1, int(math.ceil(H * inv_cell)))

    def run_pass(margin: float) -> List[Tuple[float, float]]:
        grid = [-1] * (gw * gh)
        pts: List[Tuple[float, float]] = []
        active: List[int] = []
        min_d2 = spacing * spacing
        pad_edge = min(2.0, min(H, W) * 0.08)

        def fits(x: float, y: float) -> bool:
            if x < pad_edge or y < pad_edge or x > W - pad_edge or y > H - pad_edge:
                return False
            if not _is_well_inside(domain_mask, H, W, x, y, margin):
                return False
            gx = int(x * inv_cell)
            gy = int(y * inv_cell)
            y0 = 0 if gy < 2 else gy - 2
            y1 = gh - 1 if gy + 2 >= gh else gy + 2
            x0 = 0 if gx < 2 else gx - 2
            x1 = gw - 1 if gx + 2 >= gw else gx + 2
            for ny in range(y0, y1 + 1):
                row_off = ny * gw
                for nx in range(x0, x1 + 1):
                    idx = grid[row_off + nx]
                    if idx != -1:
                        px, py = pts[idx]
                        dx = px - x
                        dy = py - y
                        if dx * dx + dy * dy < min_d2:
                            return False
            return True

        def add_pt(x: float, y: float) -> None:
            idx = len(pts)
            pts.append((x, y))
            gx = min(gw - 1, max(0, int(x * inv_cell)))
            gy = min(gh - 1, max(0, int(y * inv_cell)))
            grid[gy * gw + gx] = idx
            active.append(idx)

        def expand_active() -> None:
            while active and len(pts) < max_sites:
                r_idx = int(rng.integers(0, len(active)))
                px, py = pts[active[r_idx]]
                found = False
                for _ in range(16):
                    ang = float(rng.random()) * TAU
                    rad = spacing * (1.0 + float(rng.random()))
                    nx = px + math.cos(ang) * rad
                    ny = py + math.sin(ang) * rad
                    if fits(nx, ny):
                        add_pt(nx, ny)
                        found = True
                        break
                if not found:
                    active[r_idx] = active[-1]
                    active.pop()

        # Seed first along the garden sill band so vines always root along the sill
        sill_cut = max(0, int(sill_y - spacing * 1.4))
        sill_idx = np.nonzero(ys_true >= sill_cut)[0]
        if len(sill_idx) > 0:
            picks_s = sill_idx[rng.integers(0, len(sill_idx), size=min(32, len(sill_idx)))]
            for k in picks_s:
                if len(pts) >= max_sites:
                    break
                sx = float(xs_true[k]) + 0.5 + (float(rng.random()) - 0.5) * 0.5
                sy = float(ys_true[k]) + 0.5 + (float(rng.random()) - 0.5) * 0.5
                if fits(sx, sy):
                    add_pt(sx, sy)
                    expand_active()

        # Multi-component attempts across entire True mask
        attempts = min(240, max(80, n_true // 14))
        picks = rng.integers(0, n_true, size=attempts)
        for k in picks:
            if len(pts) >= max_sites:
                break
            sx = float(xs_true[k]) + 0.5 + (float(rng.random()) - 0.5) * 0.6
            sy = float(ys_true[k]) + 0.5 + (float(rng.random()) - 0.5) * 0.6
            if fits(sx, sy):
                add_pt(sx, sy)
                expand_active()

        return pts

    margin = max(1.0, spacing * 0.24)
    pts = run_pass(margin)
    if len(pts) < 6:
        pts = run_pass(0.0)
    return pts


def _build_guard_sites(
    domain_mask: np.ndarray,
    H: int,
    W: int,
    interior_pts: List[Tuple[float, float]],
    spacing: float,
    rng: np.random.Generator,
) -> List[Tuple[float, float]]:
    """Stage 2a: Uniformly distributed exterior guard sites + outer frame."""
    guards: List[Tuple[float, float]] = []
    guard_dist = spacing * 0.42
    min_guard_d2 = (spacing * 0.50) ** 2
    min_int_d2 = (spacing * 0.34) ** 2
    max_guards = 92

    m = domain_mask.astype(F32)
    mp = np.pad(m, 1, mode="constant", constant_values=0.0)
    nbr_sum = (
        mp[:-2, :-2] + mp[:-2, 1:-1] + mp[:-2, 2:]
        + mp[1:-1, :-2] + mp[1:-1, 2:]
        + mp[2:, :-2] + mp[2:, 1:-1] + mp[2:, 2:]
    )
    ext_border = (~domain_mask) & (nbr_sum > 0.0)
    by, bx = np.nonzero(ext_border)

    if len(bx) > 0:
        gx_arr = -(
            (mp[:-2, 2:] + F32(2.0) * mp[1:-1, 2:] + mp[2:, 2:])
            - (mp[:-2, :-2] + F32(2.0) * mp[1:-1, :-2] + mp[2:, :-2])
        )
        gy_arr = -(
            (mp[2:, :-2] + F32(2.0) * mp[2:, 1:-1] + mp[2:, 2:])
            - (mp[:-2, :-2] + F32(2.0) * mp[:-2, 1:-1] + mp[:-2, 2:])
        )
        n_b = len(bx)
        order = np.arange(0, n_b, max(1, n_b // 220))
        rng.shuffle(order)
        for idx in order:
            if len(guards) >= max_guards:
                break
            mx = int(bx[idx])
            my = int(by[idx])
            nx = float(gx_arr[my, mx])
            ny = float(gy_arr[my, mx])
            nlen = math.hypot(nx, ny)
            if nlen < 1e-4:
                continue
            gx = (mx + 0.5) + (nx / nlen) * guard_dist
            gy = (my + 0.5) + (ny / nlen) * guard_dist
            igx, igy = int(gx), int(gy)
            if 0 <= igx < W and 0 <= igy < H and domain_mask[igy, igx]:
                continue
            ok = True
            for ox, oy in guards:
                dx = ox - gx
                dy = oy - gy
                if dx * dx + dy * dy < min_guard_d2:
                    ok = False
                    break
            if not ok:
                continue
            for ix, iy in interior_pts:
                dx = ix - gx
                dy = iy - gy
                if dx * dx + dy * dy < min_int_d2:
                    ok = False
                    break
            if ok:
                guards.append((
                    gx + (float(rng.random()) - 0.5) * 1e-3,
                    gy + (float(rng.random()) - 0.5) * 1e-3,
                ))

    pad = max(16.0, spacing * 2.0)
    step = max(20.0, spacing * 2.8)
    nx_steps = max(3, min(10, int(math.ceil((W + 2.0 * pad) / step))))
    ny_steps = max(3, min(10, int(math.ceil((H + 2.0 * pad) / step))))
    xs_f = np.linspace(-pad, W + pad, nx_steps)
    ys_f = np.linspace(-pad, H + pad, ny_steps)
    for x in xs_f:
        guards.append((float(x) + (float(rng.random()) - 0.5) * 1e-2, -pad))
        guards.append((float(x) + (float(rng.random()) - 0.5) * 1e-2, H + pad))
    for y in ys_f[1:-1]:
        guards.append((-pad, float(y) + (float(rng.random()) - 0.5) * 1e-2))
        guards.append((W + pad, float(y) + (float(rng.random()) - 0.5) * 1e-2))

    return guards


def _circumcircle(
    ax: float, ay: float, bx: float, by: float, cx: float, cy: float
) -> Optional[Tuple[float, float, float]]:
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-8:
        return None
    a2 = ax * ax + ay * ay
    b2 = bx * bx + by * by
    c2 = cx * cx + cy * cy
    ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
    uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    dx = ux - ax
    dy = uy - ay
    return ux, uy, dx * dx + dy * dy


def _delaunay(
    all_pts: List[Tuple[float, float]], H: int, W: int
) -> List[Tuple[int, int, int, float, float]]:
    """Stage 2b: Bowyer-Watson Delaunay triangulation -> [(a, b, c, ux, uy), ...]."""
    n = len(all_pts)
    if n < 3:
        return []
    pts = list(all_pts)
    span = float(max(H, W, 64)) * 18.0
    pts.append((-span, -span))
    pts.append((2.6 * span, -span))
    pts.append((0.5 * span, 2.6 * span))
    s0, s1, s2 = n, n + 1, n + 2
    cc0 = _circumcircle(pts[s0][0], pts[s0][1], pts[s1][0], pts[s1][1], pts[s2][0], pts[s2][1])
    if cc0 is None:
        return []
    triangles = [(s0, s1, s2, cc0[0], cc0[1], cc0[2])]

    for i in range(n):
        px, py = pts[i]
        bad = []
        good = []
        for tri in triangles:
            dx = px - tri[3]
            dy = py - tri[4]
            r2 = tri[5]
            if dx * dx + dy * dy <= r2 + 1e-6 * max(1.0, r2):
                bad.append(tri)
            else:
                good.append(tri)

        edge_count = {}
        for tri in bad:
            a, b, c = tri[0], tri[1], tri[2]
            k1 = (a, b) if a < b else (b, a)
            k2 = (b, c) if b < c else (c, b)
            k3 = (c, a) if c < a else (a, c)
            edge_count[k1] = edge_count.get(k1, 0) + 1
            edge_count[k2] = edge_count.get(k2, 0) + 1
            edge_count[k3] = edge_count.get(k3, 0) + 1

        for (u, v), cnt in edge_count.items():
            if cnt == 1:
                cc = _circumcircle(pts[u][0], pts[u][1], pts[v][0], pts[v][1], px, py)
                if cc is not None:
                    good.append((u, v, i, cc[0], cc[1], cc[2]))
        triangles = good

    return [
        (t[0], t[1], t[2], t[3], t[4])
        for t in triangles
        if t[0] < n and t[1] < n and t[2] < n
    ]


def _build_voronoi(
    interior_pts: List[Tuple[float, float]],
    guard_pts: List[Tuple[float, float]],
    H: int,
    W: int,
    spacing: float,
):
    """Stage 2c: Build clipped Voronoi dual cells and corner adjacency graph."""
    n_int = len(interior_pts)
    all_pts = interior_pts + guard_pts
    tris = _delaunay(all_pts, H, W)
    if not tris:
        return [], []

    site_tris: List[List[int]] = [[] for _ in range(n_int)]
    corners: List[dict] = []
    merge_tol2 = max(0.65, spacing * 0.065) ** 2
    bound_pad = spacing * 1.4

    for a, b, c, cx, cy in tris:
        a_in = a < n_int
        b_in = b < n_int
        c_in = c < n_int
        if not (a_in or b_in or c_in):
            continue
        if (cx < -bound_pad or cx > W + bound_pad or cy < -bound_pad or cy > H + bound_pad
                or not (math.isfinite(cx) and math.isfinite(cy))):
            continue

        cid = -1
        for j, existing in enumerate(corners):
            dx = existing["x"] - cx
            dy = existing["y"] - cy
            if dx * dx + dy * dy < merge_tol2:
                cid = j
                break
        if cid == -1:
            cid = len(corners)
            corners.append({
                "id": cid,
                "x": cx,
                "y": cy,
                "neighbors": set(),
                "on_boundary": not (a_in and b_in and c_in),
            })

        if a_in:
            site_tris[a].append(cid)
        if b_in:
            site_tris[b].append(cid)
        if c_in:
            site_tris[c].append(cid)

    cells = []
    for si in range(n_int):
        sx, sy = interior_pts[si]
        uniq = list(set(site_tris[si]))
        if len(uniq) < 3:
            continue
        uniq.sort(key=lambda cid: math.atan2(corners[cid]["y"] - sy, corners[cid]["x"] - sx))
        cells.append({"site": (sx, sy), "corners": uniq})
        m = len(uniq)
        for k in range(m):
            u = uniq[k]
            v = uniq[(k + 1) % m]
            if u != v:
                corners[u]["neighbors"].add(v)
                corners[v]["neighbors"].add(u)

    return corners, cells


def _relax_corners(
    corners: List[dict],
    cells: List[dict],
    passes: int,
    spacing: float,
    domain_mask: np.ndarray,
    H: int,
    W: int,
) -> None:
    """Stage 3: Topology-preserving corner relaxation (Neon's Voronoi-of-Voronoi smoothing)."""
    n_corners = len(corners)
    if n_corners == 0 or passes <= 0:
        return

    ideal_len = spacing * 0.58
    min_edge = ideal_len * 0.72
    min_cross = max(0.8, (spacing * 0.115) ** 2)

    corner_cells: List[List[int]] = [[] for _ in range(n_corners)]
    for ci, cell in enumerate(cells):
        for cid in cell["corners"]:
            corner_cells[cid].append(ci)

    def cell_is_valid(cell: dict) -> bool:
        sx, sy = cell["site"]
        cs = cell["corners"]
        m = len(cs)
        for k in range(m):
            a = corners[cs[k]]
            b = corners[cs[(k + 1) % m]]
            cross = (a["x"] - sx) * (b["y"] - sy) - (a["y"] - sy) * (b["x"] - sx)
            if cross <= min_cross:
                return False
        return True

    for _ in range(passes):
        next_x = [c["x"] for c in corners]
        next_y = [c["y"] for c in corners]

        for i, c in enumerate(corners):
            nbrs = c["neighbors"]
            deg = len(nbrs)
            if deg < 2:
                continue
            cx = c["x"]
            cy = c["y"]
            ax = 0.0
            ay = 0.0
            for nid in nbrs:
                ax += corners[nid]["x"]
                ay += corners[nid]["y"]
            ax /= deg
            ay /= deg

            fx = (ax - cx) * 0.42
            fy = (ay - cy) * 0.42

            for nid in nbrs:
                n = corners[nid]
                dx = cx - n["x"]
                dy = cy - n["y"]
                d = math.hypot(dx, dy)
                if d < min_edge:
                    inv_d = 1.0 / max(d, 1e-4)
                    push = (min_edge - d) * 0.25
                    fx += dx * inv_d * push
                    fy += dy * inv_d * push

            w = 0.35 if c["on_boundary"] else 0.75
            nx = cx + fx * w
            ny = cy + fy * w
            if c["on_boundary"]:
                icx, icy = int(cx), int(cy)
                inx, iny = int(nx), int(ny)
                if (0 <= icx < W and 0 <= icy < H and domain_mask[icy, icx]
                        and not (0 <= inx < W and 0 <= iny < H and domain_mask[iny, inx])):
                    nx = cx + (ax - cx) * 0.25
                    ny = cy + (ay - cy) * 0.25
            next_x[i] = nx
            next_y[i] = ny

        for i, c in enumerate(corners):
            ox, oy = c["x"], c["y"]
            c["x"] = next_x[i]
            c["y"] = next_y[i]
            ok = True
            for ci in corner_cells[i]:
                if not cell_is_valid(cells[ci]):
                    ok = False
                    break
            if not ok:
                c["x"] = ox
                c["y"] = oy


def _build_vine_forest(
    corners: List[dict],
    H: int,
    W: int,
    sill_y: float,
    spacing: float,
    rng: np.random.Generator,
    max_turn_deg: float = 86.0,
    swirl_mag: float = 0.22,
):
    """Stage 4: Synchronized multi-root bottom-up least-abrupt-turn spanning-forest vines.

    Pre-reserves 3-5 horizontally spread sill roots and advances their primary trunks
    in arc-length lockstep (so no root swallows its neighbors along the sill!), then
    spawns side-branches chronologically by arrival time across the whole facade.
    """
    n = len(corners)
    if n < 2:
        return [], [0.0] * n, 1.0, []

    max_turn_rad = math.radians(max_turn_deg)
    visited = bytearray(n)
    node_time = [0.0] * n
    vines = []

    def pick_best_next(prev_id: int, u_id: int, swirl_bias: float, prefer_up: bool = False) -> int:
        u = corners[u_id]
        cands = [wid for wid in u["neighbors"] if not visited[wid]]
        if not cands:
            return -1
        if prev_id == -1:
            # First step off a sill root strongly climbs upward into the facade/glass
            best_id = cands[0]
            best_score = 1e9
            for wid in cands:
                w = corners[wid]
                ang = math.atan2(w["y"] - u["y"], w["x"] - u["x"])
                up_diff = abs(math.atan2(math.sin(ang + math.pi * 0.5), math.cos(ang + math.pi * 0.5)))
                sc = up_diff + float(rng.random()) * 0.22
                if sc < best_score:
                    best_score = sc
                    best_id = wid
            return best_id

        prev = corners[prev_id]
        in_ang = math.atan2(u["y"] - prev["y"], u["x"] - prev["x"])
        desired_turn = swirl_bias * 0.72
        best_id = -1
        best_score = 1e9
        for wid in cands:
            w = corners[wid]
            out_ang = math.atan2(w["y"] - u["y"], w["x"] - u["x"])
            diff = out_ang - in_ang
            while diff > math.pi:
                diff -= TAU
            while diff < -math.pi:
                diff += TAU
            if abs(diff) > max_turn_rad:
                continue
            b_pen = 0.0
            if u["on_boundary"] and w["on_boundary"] and min(u["y"], w["y"]) < sill_y - spacing * 0.9:
                b_pen = 0.95
            # Slight upward encouragement on early trunk steps so roots rise cleanly off sill
            up_pen = 0.0
            if prefer_up and w["y"] > u["y"] + spacing * 0.15:
                up_pen = 0.55
            score = abs(diff - desired_turn) + b_pen + up_pen + (float(rng.random()) - 0.5) * 0.08
            if score < best_score:
                best_score = score
                best_id = wid
        return best_id

    # Select 3-5 well-spaced garden roots across the full bottom sill width
    bottom_cands = [
        i for i in range(n)
        if len(corners[i]["neighbors"]) > 0 and corners[i]["y"] >= sill_y - spacing * 1.65
    ]
    bottom_cands.sort(key=lambda i: -corners[i]["y"])
    if not bottom_cands:
        bottom_cands = sorted(
            [i for i in range(n) if len(corners[i]["neighbors"]) > 0],
            key=lambda i: -corners[i]["y"],
        )

    xs_active = [corners[i]["x"] for i in bottom_cands] if bottom_cands else [0.0, float(W)]
    span_x = max(spacing * 2.0, (max(xs_active) - min(xs_active)) if xs_active else float(W))
    n_roots = max(2, min(5, int(round(span_x / max(spacing * 2.6, 22.0)))))
    min_root_dx = max(spacing * 1.25, span_x / (n_roots + 0.8))

    roots: List[int] = []
    for cid in bottom_cands:
        if len(roots) >= n_roots:
            break
        cx = corners[cid]["x"]
        if all(abs(cx - corners[r]["x"]) >= min_root_dx for r in roots):
            roots.append(cid)
    if not roots and bottom_cands:
        roots.append(bottom_cands[0])

    # Pre-mark ALL chosen sill roots as visited so no trunk can swallow another root!
    cx_mid = W * 0.5
    trunks = []
    # Chronological priority queue of visited nodes: (node_time, tie_seq, node_id, depth, swirl)
    pq: List[Tuple[float, int, int, int, float]] = []
    seq = 0

    for ri, root_id in enumerate(roots):
        visited[root_id] = 1
        side_sign = 1.0 if corners[root_id]["x"] < cx_mid else -1.0
        if ri % 2 == 1 and abs(corners[root_id]["x"] - cx_mid) < W * 0.16:
            side_sign = -side_sign
        stagger = float(rng.random()) * spacing * 0.45
        swirl_b = swirl_mag * side_sign
        node_time[root_id] = stagger
        trunks.append({
            "nodes": [root_id],
            "prev": -1,
            "curr": root_id,
            "swirl": swirl_b,
            "stagger": stagger,
            "dist": stagger,
            "alive": True,
        })
        heapq.heappush(pq, (stagger, seq, root_id, 0, swirl_b))
        seq += 1

    # Advance all primary sill trunks concurrently (always stepping the shortest-distance
    # active trunk so left, center, and right vines climb upward together in lockstep!)
    while True:
        best_tr = None
        best_d = 1e18
        for tr in trunks:
            if tr["alive"] and tr["dist"] < best_d:
                best_d = tr["dist"]
                best_tr = tr
        if best_tr is None:
            break
        nxt = pick_best_next(
            best_tr["prev"],
            best_tr["curr"],
            best_tr["swirl"],
            prefer_up=(len(best_tr["nodes"]) <= 2),
        )
        if nxt == -1:
            best_tr["alive"] = False
            continue
        u_id = best_tr["curr"]
        seg_len = math.hypot(corners[nxt]["x"] - corners[u_id]["x"], corners[nxt]["y"] - corners[u_id]["y"])
        best_tr["dist"] += seg_len
        visited[nxt] = 1
        node_time[nxt] = best_tr["dist"]
        best_tr["nodes"].append(nxt)
        best_tr["prev"] = u_id
        best_tr["curr"] = nxt
        heapq.heappush(pq, (best_tr["dist"], seq, nxt, 0, best_tr["swirl"]))
        seq += 1

    for tr in trunks:
        if len(tr["nodes"]) >= 2:
            vines.append({
                "nodes": tr["nodes"],
                "depth": 0,
                "has_parent": False,
                "swirl": tr["swirl"],
                "stagger": tr["stagger"],
            })

    def grow_side_branch(start_id: int, parent_id: int, depth: int, swirl_bias: float, start_t: float) -> None:
        nonlocal seq
        path = []
        if parent_id != -1:
            path.append(parent_id)
            seg0 = math.hypot(
                corners[start_id]["x"] - corners[parent_id]["x"],
                corners[start_id]["y"] - corners[parent_id]["y"],
            )
            t_cur = start_t + seg0
        else:
            t_cur = start_t
        prev = parent_id
        curr = start_id
        visited[curr] = 1
        node_time[curr] = t_cur
        path.append(curr)
        heapq.heappush(pq, (t_cur, seq, curr, depth, swirl_bias))
        seq += 1
        while True:
            nxt = pick_best_next(prev, curr, swirl_bias)
            if nxt == -1:
                break
            seg_len = math.hypot(corners[nxt]["x"] - corners[curr]["x"], corners[nxt]["y"] - corners[curr]["y"])
            t_cur += seg_len
            visited[nxt] = 1
            node_time[nxt] = t_cur
            path.append(nxt)
            heapq.heappush(pq, (t_cur, seq, nxt, depth, swirl_bias))
            seq += 1
            prev = curr
            curr = nxt
        if len(path) >= 2:
            vines.append({
                "nodes": path,
                "depth": depth,
                "has_parent": parent_id != -1,
                "swirl": swirl_bias,
                "stagger": start_t if parent_id == -1 else 0.0,
            })

    def drain_pq() -> None:
        while pq:
            t_u, _, u_id, depth, swirl_bias = heapq.heappop(pq)
            nbrs = list(corners[u_id]["neighbors"])
            if len(nbrs) > 1:
                rng.shuffle(nbrs)
            u_bnd = corners[u_id]["on_boundary"]
            u_y = corners[u_id]["y"]
            for nbr in nbrs:
                if not visited[nbr]:
                    if u_bnd and corners[nbr]["on_boundary"] and min(u_y, corners[nbr]["y"]) < sill_y - spacing * 1.1:
                        if any((not corners[k]["on_boundary"]) and visited[k] for k in corners[nbr]["neighbors"]):
                            continue
                    child_swirl = -swirl_bias if (depth % 2 == 1) else swirl_bias
                    grow_side_branch(nbr, u_id, depth + 1, child_swirl, t_u)

    # Expand side-branches chronologically across all climbing trunks
    drain_pq()

    # Sweep any remaining disconnected corner components bottom-to-top
    order = sorted(range(n), key=lambda i: -corners[i]["y"])
    for cid in order:
        if visited[cid] or len(corners[cid]["neighbors"]) == 0:
            continue
        side_sign = 1.0 if corners[cid]["x"] < cx_mid else -1.0
        grow_side_branch(cid, -1, 0, swirl_mag * side_sign, spacing * 0.45)
        drain_pq()

    # Finalize exact vine edge arrival intervals & normalize by max_dist
    max_dist = 1.0
    vine_edges: List[Tuple[int, int, float, float]] = []
    for v in vines:
        nodes = v["nodes"]
        t_cur = node_time[nodes[0]] if v["has_parent"] else v["stagger"]
        v["start_time"] = t_cur
        if not v["has_parent"]:
            node_time[nodes[0]] = t_cur
        for i in range(1, len(nodes)):
            u_id = nodes[i - 1]
            w_id = nodes[i]
            a = corners[u_id]
            b = corners[w_id]
            seg_len = math.hypot(b["x"] - a["x"], b["y"] - a["y"])
            t_next = t_cur + seg_len
            node_time[w_id] = t_next
            vine_edges.append((u_id, w_id, t_cur, t_next))
            t_cur = t_next
        v["end_time"] = t_cur
        if t_cur > max_dist:
            max_dist = t_cur

    for v in vines:
        v["start_norm"] = v["start_time"] / max_dist
        v["end_norm"] = v["end_time"] / max_dist

    return vines, node_time, max_dist, vine_edges


def _bake_vine_field(
    H: int,
    W: int,
    corners: List[dict],
    vines: List[dict],
    max_dist: float,
    spacing: float,
    xs_1d: np.ndarray,
    ys_1d: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[_VineTip]]:
    """Pre-bake Catmull-Rom dual-tapered vine SDF + arrival field & tendril tips."""
    d_center = np.full((H, W), F32(10.0), dtype=F32)
    rad_map = np.full((H, W), F32(0.75), dtype=F32)
    arrive_map = np.full((H, W), F32(2.0), dtype=F32)
    depth_map = np.zeros((H, W), dtype=F32)
    best_sd = np.full((H, W), F32(10.0), dtype=F32)
    tips: List[_VineTip] = []

    if not vines:
        return d_center, rad_map, arrive_map, depth_map, tips

    base_scale = max(0.50, min(1.45, spacing * 0.064))
    rim_pad = max(2.1, base_scale * 2.1)
    inv_max = 1.0 / max(max_dist, 1e-5)

    for v in vines:
        nodes = v["nodes"]
        m = len(nodes)
        if m < 2:
            continue
        pts = [(corners[nid]["x"], corners[nid]["y"]) for nid in nodes]
        depth = v["depth"]
        base_rad = max(0.44, base_scale * (0.85 ** min(depth, 4)))
        depth_w = F32(min(1.0, depth / 4.0))

        dense_x = []
        dense_y = []
        dense_t = []
        t_acc = v["start_time"]

        for i in range(m - 1):
            p0x, p0y = pts[max(0, i - 1)]
            p1x, p1y = pts[i]
            p2x, p2y = pts[i + 1]
            p3x, p3y = pts[min(m - 1, i + 2)]
            edge_len = math.hypot(p2x - p1x, p2y - p1y)
            sub = 2 if edge_len < 10.5 else 3
            for s in range(sub):
                u = s / sub
                u2 = u * u
                u3 = u2 * u
                x = 0.5 * (
                    2.0 * p1x
                    + (-p0x + p2x) * u
                    + (2.0 * p0x - 5.0 * p1x + 4.0 * p2x - p3x) * u2
                    + (-p0x + 3.0 * p1x - 3.0 * p2x + p3x) * u3
                )
                y = 0.5 * (
                    2.0 * p1y
                    + (-p0y + p2y) * u
                    + (2.0 * p0y - 5.0 * p1y + 4.0 * p2y - p3y) * u2
                    + (-p0y + 3.0 * p1y - 3.0 * p2y + p3y) * u3
                )
                dense_x.append(x)
                dense_y.append(y)
                dense_t.append((t_acc + edge_len * u) * inv_max)
            t_acc += edge_len
        dense_x.append(pts[-1][0])
        dense_y.append(pts[-1][1])
        dense_t.append(t_acc * inv_max)

        n_seg = len(dense_x) - 1
        inv_n = 1.0 / max(1, n_seg)
        for i in range(n_seg):
            ax, ay = dense_x[i], dense_y[i]
            bx, by = dense_x[i + 1], dense_y[i + 1]
            ta, tb = dense_t[i], dense_t[i + 1]
            ra = max(0.38, base_rad * (1.0 - 0.44 * (i * inv_n)))
            rb = max(0.38, base_rad * (1.0 - 0.44 * ((i + 1) * inv_n)))
            pad = max(ra, rb) + rim_pad

            x0 = max(0, int(math.floor(min(ax, bx) - pad)))
            x1 = min(W, int(math.ceil(max(ax, bx) + pad)) + 1)
            y0 = max(0, int(math.floor(min(ay, by) - pad)))
            y1 = min(H, int(math.ceil(max(ay, by) + pad)) + 1)
            if x0 >= x1 or y0 >= y1:
                continue

            pax = xs_1d[None, x0:x1] - F32(ax)
            pay = ys_1d[y0:y1, None] - F32(ay)
            bax = F32(bx - ax)
            bay = F32(by - ay)
            inv_d2 = F32(1.0 / max(float(bax * bax + bay * bay), 1e-9))
            h = np.clip((pax * bax + pay * bay) * inv_d2, F32(0.0), F32(1.0))
            d = np.hypot(pax - bax * h, pay - bay * h)
            rad = F32(ra) + F32(rb - ra) * h
            sd = d - rad
            seg_t = F32(ta) + F32(tb - ta) * h

            cur_sd = best_sd[y0:y1, x0:x1]
            cur_t = arrive_map[y0:y1, x0:x1]
            better = (sd < cur_sd - F32(0.16)) | ((sd < cur_sd + F32(0.16)) & (seg_t < cur_t))
            if np.any(better):
                cur_sd[better] = sd[better]
                d_center[y0:y1, x0:x1][better] = d[better]
                rad_map[y0:y1, x0:x1][better] = rad[better]
                arrive_map[y0:y1, x0:x1][better] = seg_t[better]
                depth_map[y0:y1, x0:x1][better] = depth_w

        if len(dense_x) >= 3:
            tx, ty = dense_x[-1], dense_y[-1]
            px, py = dense_x[-2], dense_y[-2]
            if 1.0 <= tx <= W - 1.0 and 1.0 <= ty <= H - 1.0:
                ang = math.atan2(ty - py, tx - px)
                curl_dir = 1.0 if v["swirl"] >= 0.0 else -1.0
                curl_r = max(1.5, min(3.4, spacing * 0.165))
                tips.append(_VineTip(
                    x=tx,
                    y=ty,
                    ang=ang,
                    curl_dir=curl_dir,
                    curl_r=curl_r,
                    base_rad=max(0.38, base_rad * 0.56),
                    end_norm=v["end_norm"],
                    depth=depth,
                ))

    return d_center, rad_map, arrive_map, depth_map, tips


# =============================================================================
# Botanical Geometry Bakers & Separable Stamp Resamplers
# =============================================================================
def _eval_petal_sdf(dist: np.ndarray, theta: np.ndarray, n_pet: float, r: float):
    """Plump obovate botanical petal SDF matching Neon's cubic-Bezier petal silhouette."""
    a = np.abs(np.arctan2(np.sin(F32(n_pet) * theta), np.cos(F32(n_pet) * theta))) * F32(1.0 / n_pet)
    u = dist * np.cos(a)
    v = dist * np.sin(a)
    inv_r = F32(1.0 / max(r, 1e-3))
    s = np.clip(u * inv_r, F32(0.0), F32(1.0))
    om = np.maximum(F32(1.0) - s, F32(1e-6))
    sq_om = np.sqrt(om)
    taper = np.sqrt(sq_om * np.sqrt(sq_om))
    hw = F32(r * 0.66) * np.sqrt(s) * taper
    sd = np.where(u > F32(r), np.hypot(u - F32(r), v), v - hw)
    return sd, u, v, s


def _eval_leaf_masks(xs: np.ndarray, ys: np.ndarray, cx: float, cy: float, ang: float, r: float):
    """Evaluate pointed veined leaf SDF masks in local coordinates."""
    length = r * 1.54
    max_wid = r * 0.45
    dir_x = math.cos(ang)
    dir_y = math.sin(ang)
    bx = cx - dir_x * (length * 0.40)
    by = cy - dir_y * (length * 0.40)
    dx = xs - F32(bx)
    dy = ys - F32(by)
    u = dx * F32(dir_x) + dy * F32(dir_y)
    v = -dx * F32(dir_y) + dy * F32(dir_x)
    av = np.abs(v)

    s = np.clip(u * F32(1.0 / max(length, 1e-3)), F32(0.0), F32(1.0))
    s075 = np.sqrt(s * np.sqrt(s))
    half_w = F32(max_wid) * np.sin(F32(math.pi) * s075)
    sd_leaf = np.where(
        u < F32(0.0),
        np.hypot(u, v),
        np.where(u > F32(length), np.hypot(u - F32(length), v), av - half_w),
    )

    rim = cover(sd_leaf - F32(0.38), aa=0.8) * F32(0.48)
    cov = cover(sd_leaf, aa=0.82)
    edge = np.clip(F32(1.0) - np.abs(sd_leaf + F32(0.32)) * F32(1.15), F32(0.0), F32(1.0))

    d_mid, _ = sd_segment(u, av, F32(0.04 * length), F32(0.0), F32(0.88 * length), F32(0.0))
    d_v1, _ = sd_segment(u, av, F32(0.28 * length), F32(0.0), F32(0.55 * length), F32(0.52 * max_wid))
    d_v2, _ = sd_segment(u, av, F32(0.54 * length), F32(0.0), F32(0.76 * length), F32(0.34 * max_wid))
    d_vein = np.minimum(d_mid, np.minimum(d_v1, d_v2))
    vein = cover(d_vein - F32(0.26), aa=0.62) * F32(0.70 if r >= 2.5 else 0.44)
    return rim, cov, edge, vein, bx, by


def _eval_bud_masks(dx: np.ndarray, dy: np.ndarray, inradius: float, r: float, ang: float):
    """Unified single / twin-berry bud SDF masks (identical across full & scaled states)."""
    if inradius >= 3.4:
        ca, sa = math.cos(ang), math.sin(ang)
        off = r * 0.58
        r1, r2 = r * 0.86, r * 0.68
        d1 = np.hypot(dx - F32(ca * off * 0.5), dy - F32(sa * off * 0.5)) - F32(r1)
        d2 = np.hypot(dx + F32(ca * off * 0.65), dy + F32(sa * off * 0.65)) - F32(r2)
        sd_b = np.minimum(d1, d2)
        drop_cov = cover(sd_b - F32(0.40), aa=0.78) * F32(0.46)
        out_cov = cover(sd_b, aa=0.75) * F32(0.95)
        hi1 = np.hypot(dx - F32(ca * off * 0.5 - r1 * 0.25), dy - F32(sa * off * 0.5 - r1 * 0.25))
        ctr_cov = cover(hi1 - F32(max(0.34, r1 * 0.36)), aa=0.58) * F32(0.80)
        return drop_cov, out_cov, ctr_cov

    dist = np.hypot(dx, dy)
    drop_cov = cover(dist - F32(r + 0.40), aa=0.78) * F32(0.46)
    out_cov = cover(dist - F32(r), aa=0.75) * F32(0.95)
    hi_d = np.hypot(dx + F32(r * 0.28), dy + F32(r * 0.28))
    ctr_cov = cover(hi_d - F32(max(0.32, r * 0.36)), aa=0.58) * F32(0.80)
    return drop_cov, out_cov, ctr_cov


def _colorize_floral_rgba(fl: _FloralItem, pal: Palette, ascii_mode: bool) -> Tuple[np.ndarray, np.ndarray]:
    """Return cached premultiplied (rgba_full, rgba_body) stamps for a flower or bud."""
    key = (pal.name, ascii_mode)
    if fl.rgba_full is not None and fl.rgba_body is not None and fl.rgba_key == key:
        return fl.rgba_full, fl.rgba_body

    gp = fl.geo_pack
    h, w = gp.shape[:2]

    def build_layer(include_petiole: bool) -> np.ndarray:
        rgb = np.zeros((h, w, 3), dtype=F32)
        alpha = np.zeros((h, w), dtype=F32)

        def over(a_mask: np.ndarray, col: np.ndarray) -> None:
            nonlocal rgb, alpha
            inv_a = F32(1.0) - a_mask
            rgb = rgb * inv_a[:, :, None] + col * a_mask[:, :, None]
            alpha = a_mask + alpha * inv_a

        if include_petiole:
            over(gp[:, :, 0], pal.vine_rim)
            over(gp[:, :, 1], pal.vine_body)

        if fl.kind == "flower":
            pidx = fl.pal_idx % len(pal.blossom_outer)
            lift = F32(1.12 if ascii_mode else 1.0)
            col_out = pal.blossom_outer[pidx] * lift
            col_in = pal.blossom_inner[pidx] * lift
            col_ctr = pal.blossom_center[pidx]
            col_throat = col_out * F32(0.45)

            over(gp[:, :, 2], pal.vine_rim)
            oa = gp[:, :, 3] * F32(0.90 if pal.glow_mode else 0.95)
            sh = gp[:, :, 4][:, :, None]
            vn = gp[:, :, 5][:, :, None]
            p_out = np.clip(
                col_out[None, None, :] * sh * (F32(1.0) - vn) + col_in[None, None, :] * vn,
                F32(0.0), F32(1.25),
            )
            over(oa, p_out)
            over(gp[:, :, 6], np.clip(col_in, F32(0.0), F32(1.25)))
            over(gp[:, :, 7], col_throat)
            over(gp[:, :, 8], col_ctr)
        else:
            over(gp[:, :, 2], pal.vine_rim)
            over(gp[:, :, 3], pal.bud_col)
            over(gp[:, :, 4], pal.bud_glow)

        out = np.empty((h, w, 4), dtype=F32)
        out[:, :, :3] = rgb
        out[:, :, 3] = alpha
        return out

    # Build body first, then composite over petiole for full stamp!
    body = build_layer(False)
    full = np.empty((h, w, 4), dtype=F32)
    rgb = np.zeros((h, w, 3), dtype=F32)
    alpha = np.zeros((h, w), dtype=F32)
    for a_mask, col in ((gp[:, :, 0], pal.vine_rim), (gp[:, :, 1], pal.vine_body)):
        inv_a = F32(1.0) - a_mask
        rgb = rgb * inv_a[:, :, None] + col * a_mask[:, :, None]
        alpha = a_mask + alpha * inv_a
    # Porter-Duff premultiplied body over petiole
    inv_ba = F32(1.0) - body[:, :, 3]
    full[:, :, :3] = body[:, :, :3] + rgb * inv_ba[:, :, None]
    full[:, :, 3] = body[:, :, 3] + alpha * inv_ba

    fl.rgba_full = full
    fl.rgba_body = body
    fl.rgba_key = key
    return full, body


def _prebake_floral_stamps(
    florals: List[_FloralItem],
    H: int,
    W: int,
    xs_1d: np.ndarray,
    ys_1d: np.ndarray,
) -> None:
    """Pre-bake full-open local geometric masks per botanical for blazing-fast rendering."""
    for fl in florals:
        sx0 = max(0, fl.x0 - 1)
        sx1 = min(W, fl.x1 + 1)
        sy0 = fl.y0
        sy1 = fl.y1
        fl.stamp_x0, fl.stamp_x1, fl.stamp_y0, fl.stamp_y1 = sx0, sx1, sy0, sy1
        if sx0 >= sx1 or sy0 >= sy1:
            continue

        xs = xs_1d[None, sx0:sx1]
        ys = ys_1d[sy0:sy1, None]
        pet_rad = max(0.32, min(0.64, fl.inradius * 0.09))

        if fl.kind == "leaf":
            r = max(1.0, fl.inradius - 0.85)
            rim, cov, edge, vein, bx, by = _eval_leaf_masks(xs, ys, fl.cx, fl.cy, fl.ang, r)
            fl.pivot_x, fl.pivot_y = bx, by
            d_pet = sd_capsule(xs, ys, fl.attach_x, fl.attach_y, bx, by, pet_rad, pet_rad * 0.78)
            pet_rim = cover(d_pet - F32(0.34), aa=0.76) * F32(0.48)
            pet_cov = cover(d_pet, aa=0.72) * F32(0.84)
            fl.leaf_pack = np.stack(
                (pet_rim, pet_cov, rim, cov * F32(0.86), edge * F32(0.55), vein),
                axis=-1,
            ).astype(F32)

        elif fl.kind == "flower":
            fl.pivot_x, fl.pivot_y = fl.cx, fl.cy
            r = max(1.4, fl.inradius - 0.85)
            d_pet = sd_capsule(xs, ys, fl.attach_x, fl.attach_y, fl.cx, fl.cy, pet_rad, pet_rad * 0.78)
            pet_rim = cover(d_pet - F32(0.34), aa=0.76) * F32(0.48)
            pet_cov = cover(d_pet, aa=0.72) * F32(0.84)

            dx = xs - F32(fl.cx)
            dy = ys - F32(fl.cy)
            dist = np.hypot(dx, dy)
            theta = np.arctan2(dy, dx) - F32(fl.ang)
            n_pet = float(fl.petals)

            sd_out, u_o, v_o, s_o = _eval_petal_sdf(dist, theta, n_pet, r)
            sd_in, _, _, _ = _eval_petal_sdf(dist, theta + F32(math.pi / n_pet), n_pet, r * 0.60)

            drop_cov = cover(sd_out - F32(0.52), aa=0.95) * F32(0.48)
            out_cov = cover(sd_out, aa=0.82)
            out_shade = F32(0.80) + F32(0.28) * s_o - F32(0.16) * (s_o * s_o)
            out_vein = (
                cover(v_o - F32(0.26), aa=0.58)
                * smoothstep(0.16, 0.30, s_o)
                * smoothstep(0.85, 0.65, s_o)
                * F32(0.42)
            )
            in_cov = cover(sd_in, aa=0.78) * F32(0.84)
            throat_cov = cover(dist - F32(max(1.15, r * 0.36)), aa=0.85) * F32(0.42)
            ctr = cover(dist - F32(max(0.72, r * 0.21)), aa=0.70)
            if r >= 4.0:
                dot_d = np.hypot(u_o - F32(r * 0.36), v_o)
                ctr = np.maximum(ctr, cover(dot_d - F32(max(0.35, r * 0.058)), aa=0.55) * F32(0.85))
            fl.geo_pack = np.stack(
                (pet_rim, pet_cov, drop_cov, out_cov, out_shade, out_vein, in_cov, throat_cov, ctr),
                axis=-1,
            ).astype(F32)

        else:
            fl.pivot_x, fl.pivot_y = fl.cx, fl.cy
            r = max(0.85, (fl.inradius - 0.7) * 0.62)
            d_pet = sd_capsule(xs, ys, fl.attach_x, fl.attach_y, fl.cx, fl.cy, pet_rad * 0.85, pet_rad * 0.72)
            pet_rim = cover(d_pet - F32(0.32), aa=0.75) * F32(0.45)
            pet_cov = cover(d_pet, aa=0.72) * F32(0.82)

            dx = xs - F32(fl.cx)
            dy = ys - F32(fl.cy)
            drop_cov, out_cov, ctr_cov = _eval_bud_masks(dx, dy, fl.inradius, r, fl.ang)
            fl.geo_pack = np.stack((pet_rim, pet_cov, drop_cov, out_cov, ctr_cov), axis=-1).astype(F32)


def _analyze_cells(
    H: int,
    W: int,
    corners: List[dict],
    cells: List[dict],
    node_time: List[float],
    max_dist: float,
    vine_edges: List[Tuple[int, int, float, float]],
    spacing: float,
    rng: np.random.Generator,
    xs_1d: np.ndarray,
    ys_1d: np.ndarray,
    domain_mask: np.ndarray,
    window_mask: Optional[np.ndarray] = None,
    bloom_ratio: float = 0.40,
) -> List[_FloralItem]:
    """Stage 5: Pole-of-inaccessibility cell sizing + non-overlapping botanical assignment."""
    if not cells or not corners:
        return []

    inv_max = 1.0 / max(max_dist, 1e-5)
    corner_vines: List[List[Tuple[int, int, float, float]]] = [[] for _ in range(len(corners))]
    for e in vine_edges:
        corner_vines[e[0]].append(e)
        corner_vines[e[1]].append(e)

    raw_items = []
    for cell in cells:
        cids = cell["corners"]
        pts = [(corners[cid]["x"], corners[cid]["y"]) for cid in cids]
        m = len(pts)
        if m < 3:
            continue

        area2 = 0.0
        cx = 0.0
        cy = 0.0
        for i in range(m):
            px, py = pts[i]
            qx, qy = pts[(i + 1) % m]
            cr = px * qy - qx * py
            area2 += cr
            cx += (px + qx) * cr
            cy += (py + qy) * cr
        if abs(area2) < 1e-2:
            continue
        cx /= 3.0 * area2
        cy /= 3.0 * area2
        icx, icy = int(cx), int(cy)
        if not (0 <= icx < W and 0 <= icy < H and domain_mask[icy, icx]):
            continue

        def dist_to_edges(x: float, y: float) -> Tuple[float, float, float]:
            best_d = 1e9
            best_px, best_py = pts[0]
            for i in range(m):
                ax, ay = pts[i]
                bx, by = pts[(i + 1) % m]
                abx = bx - ax
                aby = by - ay
                len2 = abx * abx + aby * aby
                t_seg = 0.0 if len2 < 1e-9 else max(0.0, min(1.0, ((x - ax) * abx + (y - ay) * aby) / len2))
                qx = ax + abx * t_seg
                qy = ay + aby * t_seg
                d = math.hypot(x - qx, y - qy)
                if d < best_d:
                    best_d = d
                    best_px, best_py = qx, qy
            return best_d, best_px, best_py

        cur_d, best_px, best_py = dist_to_edges(cx, cy)
        step = cur_d * 0.25
        for _ in range(3):
            improved = False
            for ddx, ddy in _DIRS6:
                nx = cx + ddx * step
                ny = cy + ddy * step
                inx, iny = int(nx), int(ny)
                if not (0 <= inx < W and 0 <= iny < H and domain_mask[iny, inx]):
                    continue
                pd, qx, qy = dist_to_edges(nx, ny)
                if pd > cur_d:
                    cx, cy = nx, ny
                    cur_d, best_px, best_py = pd, qx, qy
                    improved = True
            if not improved:
                step *= 0.5

        if cur_d < 1.35:
            continue

        cid_set = set(cids)
        best_vd = 1e9
        attach_x, attach_y = best_px, best_py
        arrive_norm = min(node_time[cid] for cid in cids) * inv_max
        seen_edges = set()
        for cid in cids:
            for u, v, tu, tv in corner_vines[cid]:
                ek = (u, v) if u < v else (v, u)
                if ek in seen_edges:
                    continue
                seen_edges.add(ek)
                bonus = 1.0 if (u in cid_set and v in cid_set) else 1.18
                ax, ay = corners[u]["x"], corners[u]["y"]
                bx, by = corners[v]["x"], corners[v]["y"]
                abx = bx - ax
                aby = by - ay
                len2 = abx * abx + aby * aby
                t_seg = 0.0 if len2 < 1e-9 else max(0.0, min(1.0, ((cx - ax) * abx + (cy - ay) * aby) / len2))
                qx = ax + abx * t_seg
                qy = ay + aby * t_seg
                d = math.hypot(cx - qx, cy - qy) * bonus
                if d < best_vd:
                    best_vd = d
                    attach_x, attach_y = qx, qy
                    arrive_norm = (tu + (tv - tu) * t_seg) * inv_max

        on_glass = 0.0
        if window_mask is not None and window_mask.shape == (H, W):
            on_glass = float(window_mask[min(H - 1, max(0, int(cy))), min(W - 1, max(0, int(cx)))])

        raw_items.append({
            "cx": cx,
            "cy": cy,
            "inradius": min(cur_d, spacing * 0.62),
            "on_glass": on_glass,
            "attach_x": attach_x,
            "attach_y": attach_y,
            "arrive_norm": max(0.0, min(1.0, arrive_norm)),
            "petals": int(rng.integers(5, 8)),
            "rot": float(rng.random()) * TAU,
            "phase": float(rng.random()) * TAU,
        })

    if not raw_items:
        return []

    n_items = len(raw_items)
    bud_thresh = max(1.8, spacing * 0.30)
    flower_min = max(2.6, spacing * 0.33)
    raw_items.sort(key=lambda it: -(it["inradius"] * (1.0 - 0.24 * it["on_glass"])))
    blossom_cut = max(1, int(n_items * bloom_ratio))
    by_size = sorted(range(n_items), key=lambda k: raw_items[k]["inradius"])
    n_buds = max(1, int(round(n_items * 0.16))) if n_items >= 7 else 0
    bud_indices = set(by_size[:n_buds])

    kinds: List[str] = []
    flower_indices: List[int] = []
    for idx, it in enumerate(raw_items):
        inr = it["inradius"]
        if inr < bud_thresh or idx in bud_indices:
            kinds.append("bud")
        elif idx < blossom_cut and inr >= flower_min:
            kinds.append("flower")
            flower_indices.append(idx)
        else:
            kinds.append("leaf")

    flower_pals = [i % 4 for i in range(len(flower_indices))]
    rng.shuffle(flower_pals)
    pal_map = {fidx: flower_pals[k] for k, fidx in enumerate(flower_indices)}

    florals: List[_FloralItem] = []
    for idx, it in enumerate(raw_items):
        kind = kinds[idx]
        inr = it["inradius"]
        if kind == "flower" and it["on_glass"] > 0.45:
            inr = max(flower_min * 0.84, inr * 0.78)
        elif kind == "flower":
            inr = inr * 0.88

        cx, cy = it["cx"], it["cy"]
        ax, ay = it["attach_x"], it["attach_y"]
        ang = math.atan2(cy - ay, cx - ax) if kind == "leaf" else it["rot"]

        pad = inr + 2.2
        x0 = max(0, int(math.floor(min(cx - pad, ax - 2.0))))
        x1 = min(W, int(math.ceil(max(cx + pad, ax + 2.0))) + 1)
        y0 = max(0, int(math.floor(min(cy - pad, ay - 2.0))))
        y1 = min(H, int(math.ceil(max(cy + pad, ay + 2.0))) + 1)
        if x0 >= x1 or y0 >= y1:
            continue

        florals.append(_FloralItem(
            kind=kind,
            cx=cx,
            cy=cy,
            inradius=inr,
            attach_x=ax,
            attach_y=ay,
            arrive_norm=it["arrive_norm"],
            ang=ang,
            petals=it["petals"],
            pal_idx=pal_map.get(idx, idx % 4),
            phase=it["phase"],
            x0=x0,
            x1=x1,
            y0=y0,
            y1=y1,
        ))

    kind_order = {"leaf": 0, "bud": 1, "flower": 2}
    florals.sort(key=lambda f: kind_order[f.kind])
    _prebake_floral_stamps(florals, H, W, xs_1d, ys_1d)
    return florals


def _build_cycle(
    H: int,
    W: int,
    layout: ChapelLayout,
    rng: np.random.Generator,
    xs_1d: np.ndarray,
    ys_1d: np.ndarray,
) -> _VineCycle:
    """Run all 5 Neon Voronoi Vine stages once for a fresh deterministic generation."""
    domain = layout.vine_domain_mask
    if H < 6 or W < 6 or domain is None or domain.shape != (H, W):
        return _VineCycle(
            H=H, W=W, spacing=8.0, max_dist=1.0,
            vine_d_center=np.full((H, W), F32(10.0), dtype=F32),
            vine_rad=np.full((H, W), F32(0.75), dtype=F32),
            vine_arrive=np.full((H, W), F32(2.0), dtype=F32),
            vine_depth=np.zeros((H, W), dtype=F32),
            tips=[], florals=[],
        )

    spacing, max_sites = _pick_spacing(H, W, domain)
    interior = _poisson_sample(domain, H, W, layout.sill_y, spacing, max_sites, rng)
    if len(interior) < 3:
        return _VineCycle(
            H=H, W=W, spacing=spacing, max_dist=1.0,
            vine_d_center=np.full((H, W), F32(10.0), dtype=F32),
            vine_rad=np.full((H, W), F32(0.75), dtype=F32),
            vine_arrive=np.full((H, W), F32(2.0), dtype=F32),
            vine_depth=np.zeros((H, W), dtype=F32),
            tips=[], florals=[],
        )

    guards = _build_guard_sites(domain, H, W, interior, spacing, rng)
    corners, cells = _build_voronoi(interior, guards, H, W, spacing)
    if len(corners) < 2 or not cells:
        return _VineCycle(
            H=H, W=W, spacing=spacing, max_dist=1.0,
            vine_d_center=np.full((H, W), F32(10.0), dtype=F32),
            vine_rad=np.full((H, W), F32(0.75), dtype=F32),
            vine_arrive=np.full((H, W), F32(2.0), dtype=F32),
            vine_depth=np.zeros((H, W), dtype=F32),
            tips=[], florals=[],
        )

    _relax_corners(corners, cells, passes=4, spacing=spacing, domain_mask=domain, H=H, W=W)
    vines, node_time, max_dist, vine_edges = _build_vine_forest(
        corners, H, W, layout.sill_y, spacing, rng, max_turn_deg=86.0, swirl_mag=0.22
    )
    d_center, rad_map, arrive_map, depth_map, tips = _bake_vine_field(
        H, W, corners, vines, max_dist, spacing, xs_1d, ys_1d
    )
    florals = _analyze_cells(
        H, W, corners, cells, node_time, max_dist, vine_edges, spacing, rng,
        xs_1d, ys_1d, domain_mask=domain, window_mask=layout.window_mask, bloom_ratio=0.40,
    )

    return _VineCycle(
        H=H,
        W=W,
        spacing=spacing,
        max_dist=max_dist,
        vine_d_center=d_center,
        vine_rad=rad_map,
        vine_arrive=arrive_map,
        vine_depth=depth_map,
        tips=tips,
        florals=florals,
    )


def _shift_pack_x(pack: np.ndarray, shift_x: float) -> np.ndarray:
    """Single vectorized 1D subpixel horizontal shift on a packed (h, w, C) stamp."""
    if abs(shift_x) < 0.02 or pack.shape[1] < 2:
        return pack
    w = pack.shape[1]
    ix = int(math.floor(shift_x))
    fx = F32(shift_x - ix)
    idx0 = np.clip(np.arange(w, dtype=np.intp) - ix, 0, w - 1)
    idx1 = np.clip(idx0 - 1, 0, w - 1)
    return pack[:, idx0, :] * (F32(1.0) - fx) + pack[:, idx1, :] * fx


def _sample_scaled_stamp(
    pack: np.ndarray,
    sx0: int,
    sy0: int,
    piv_x: float,
    piv_y: float,
    sway_x: float,
    scale: float,
    xs_dst: np.ndarray,
    ys_dst: np.ndarray,
) -> np.ndarray:
    """Separable 2D bilinear downscale of a pre-baked (h, w, C) stamp around (piv_x, piv_y).

    Matches `_shift_pack_x` continuously at `scale -> 1.0` with zero pop, while running
    ~8x faster than per-frame analytical SDFs during unfurling and vesper shedding!
    """
    sh, sw, _ = pack.shape
    inv_s = 1.0 / max(scale, 0.14)
    # Pivot in source-stamp index coordinates (pixel center k is at sx0 + k + 0.5)
    spiv_x = piv_x - float(sx0) - 0.5
    spiv_y = piv_y - float(sy0) - 0.5
    # Map destination pixel centers back into source stamp index space
    u = (xs_dst - F32(piv_x + sway_x)) * F32(inv_s) + F32(spiv_x)
    v = (ys_dst - F32(piv_y)) * F32(inv_s) + F32(spiv_y)

    valid_u = ((u >= F32(-0.5)) & (u <= F32(sw - 0.5))).astype(F32)
    valid_v = ((v >= F32(-0.5)) & (v <= F32(sh - 0.5))).astype(F32)

    uc = np.clip(u, F32(0.0), F32(max(0, sw - 1) - 1e-4))
    vc = np.clip(v, F32(0.0), F32(max(0, sh - 1) - 1e-4))
    u0 = uc.astype(np.intp)
    v0 = vc.astype(np.intp)
    u1 = np.minimum(u0 + 1, sw - 1)
    v1 = np.minimum(v0 + 1, sh - 1)
    fu = (uc - u0.astype(F32))[None, :, None]
    fv = (vc - v0.astype(F32))[:, None, None]

    # Separable vertical then horizontal lerp (minimal temporaries on tiny 10x10 slices)
    vert = pack[v0, :, :] * (F32(1.0) - fv) + pack[v1, :, :] * fv
    out = vert[:, u0, :] * (F32(1.0) - fu) + vert[:, u1, :] * fu
    mask = (valid_v[:, None] * valid_u[None, :])[:, :, None]
    return out * mask


# =============================================================================
# Public VineSimulation Class
# =============================================================================
class VineSimulation:
    """Real-time procedural non-overlapping Voronoi vine simulation & renderer."""

    CLIMB_END = 18.5        # seconds for vines to finish climbing from sill to arch apex
    BLOOM_TAIL = 3.8        # extra seconds after CLIMB_END for final apical blossoms to open
    SHED_START = 37.5       # seconds when staggered vesper petal drift & gentle fold begins
    SHED_STAGGER = 2.4      # upward wave stagger across florals (lower folds first, apex last)
    SHED_SPAN = 5.0         # individual floral fold duration (37.5 + 2.4 + 5.0 = 44.9 < 46.0)
    SHED_END = 45.2         # all florals cleanly folded BEFORE renewal handoff at 46.0s
    RENEW_PERIOD = 46.0     # seconds when old vine enters fade & fresh vines climb from sill
    FADE_END = 58.0         # seconds when shadowed previous generation completes fade-out
    INITIAL_AGE = 3.5       # gentle starting creep so t=0 opens alive & t=12s shows ~82% climb + bloom

    def __init__(
        self,
        H: int,
        W: int,
        layout: ChapelLayout,
        palette: Palette | str | int,
        rng: np.random.Generator,
    ):
        self.H = max(0, int(H))
        self.W = max(0, int(W))
        self.layout = layout
        self.palette = get_palette(palette)
        self.rng = rng

        self.wind: float = 0.0
        self.highlights: List[Tuple[float, float, float, np.ndarray]] = []

        self._breeze_p1: float = float(rng.random()) * TAU
        self._breeze_p2: float = float(rng.random()) * TAU
        self._breeze_p3: float = float(rng.random()) * TAU
        self._gust_timer: float = float(rng.uniform(4.5, 9.0))
        self._gust_age: float = -1.0
        self._gust_dur: float = 4.6
        self._gust_amp: float = 0.0
        self._gust_dir: float = 1.0

        self._bloom_cd: float = 0.0
        self._ambient_bloom_cd: float = float(rng.uniform(4.0, 7.0))

        self._petals: List[List[float]] = []
        self._petal_spawn_acc: float = 0.0

        if self.H > 0 and self.W > 0:
            self._xs_idx = np.arange(self.W, dtype=F32)[None, :]
            self._xs_1d = np.arange(self.W, dtype=F32) + F32(0.5)
            self._ys_1d = np.arange(self.H, dtype=F32) + F32(0.5)
            self._ys_row = np.arange(self.H, dtype=np.intp)[:, None]
            denom = max(float(layout.sill_y), float(self.H) * 0.4, 1.0)
            hfrac = np.clip((F32(layout.sill_y) - self._ys_1d) * F32(1.0 / denom), F32(0.0), F32(1.0))
            self._sway_profile = (hfrac ** F32(1.35)).astype(F32)
            self._sway_wave_y = (self._ys_1d * F32(0.055)).astype(F32)
        else:
            self._xs_idx = np.zeros((1, 0), dtype=F32)
            self._xs_1d = np.zeros((0,), dtype=F32)
            self._ys_1d = np.zeros((0,), dtype=F32)
            self._ys_row = np.zeros((0, 1), dtype=np.intp)
            self._sway_profile = np.zeros((0,), dtype=F32)
            self._sway_wave_y = np.zeros((0,), dtype=F32)

        self._curr_cycle: _VineCycle = _build_cycle(self.H, self.W, layout, rng, self._xs_1d, self._ys_1d)
        self._curr_age: float = self.INITIAL_AGE
        self._prev_cycle: Optional[_VineCycle] = None
        self._prev_age: float = 0.0

        init_clock = self._growth_clock(self._curr_age)
        for fl in self._curr_cycle.florals:
            if fl.kind == "flower" and init_clock >= fl.arrive_norm + 0.05:
                fl.triggered = True

    def set_palette(self, palette: Palette | str | int) -> None:
        self.palette = get_palette(palette)

    @classmethod
    def _growth_clock(cls, age: float) -> float:
        """Monotonic growth clock: 0..1 climbs vines, 1..1.22 lets final apical florals open."""
        if age <= 0.0:
            return 0.0
        if age <= cls.CLIMB_END:
            u = age / cls.CLIMB_END
            return u * (1.14 - 0.14 * u * u)
        extra = min(1.0, (age - cls.CLIMB_END) / cls.BLOOM_TAIL)
        return 1.0 + 0.22 * extra

    @classmethod
    def _floral_envelope(cls, age: float, arrive_norm: float, growth_clock: float) -> Tuple[float, float]:
        """Return (petiole_p, floral_scale) in [0, 1]; strictly waits for vine arrival."""
        open_raw = (growth_clock - (arrive_norm + 0.012)) / 0.19
        if open_raw <= 0.0:
            return 0.0, 0.0
        open_u = 1.0 if open_raw >= 1.0 else open_raw
        petiole_p = min(1.0, open_u / 0.38)
        f_u = max(0.0, min(1.0, (open_u - 0.16) / 0.84))
        unfurl = 1.0 - (1.0 - f_u) ** 3

        # Staggered organic upward vesper shedding wave (completes cleanly by SHED_END)
        shed_t0 = cls.SHED_START + arrive_norm * cls.SHED_STAGGER
        if age > shed_t0:
            close_u = max(0.0, min(1.0, (age - shed_t0) / cls.SHED_SPAN))
            close_env = 1.0 - close_u * close_u * (3.0 - 2.0 * close_u)
            unfurl *= close_env
            petiole_p *= close_env
        return petiole_p, unfurl

    def _spawn_petal(self, x: float, y: float, col: np.ndarray) -> None:
        if len(self._petals) >= 26 or self.H <= 0 or self.W <= 0:
            return
        vx = self.wind * 3.8 + float(self.rng.uniform(-1.6, 1.8))
        vy = float(self.rng.uniform(2.2, 4.6))
        self._petals.append([
            float(x), float(y), vx, vy,
            float(self.rng.random()) * TAU,
            float(self.rng.uniform(1.4, 3.2)),
            0.0,
            float(self.rng.uniform(4.0, 7.5)),
            float(col[0]), float(col[1]), float(col[2]),
        ])

    def update(self, dt: float) -> List[Tuple[str, float]]:
        """Advance vine climb, blossom unfurling, breeze gusts, petals, and renewal."""
        if not math.isfinite(dt) or dt <= 0.0:
            return []
        step_dt = min(float(dt), 4.0)
        events: List[Tuple[str, float]] = []

        self._breeze_p1 = (self._breeze_p1 + step_dt * 0.58) % TAU
        self._breeze_p2 = (self._breeze_p2 + step_dt * 1.13) % TAU
        self._breeze_p3 = (self._breeze_p3 + step_dt * 0.27) % TAU
        base_wind = (
            0.26 * math.sin(self._breeze_p1)
            + 0.14 * math.sin(self._breeze_p2)
            + 0.10 * math.sin(self._breeze_p3)
        )

        gust_val = 0.0
        if self._gust_age >= 0.0:
            self._gust_age += step_dt
            if self._gust_age >= self._gust_dur:
                self._gust_age = -1.0
                self._gust_timer = float(self.rng.uniform(10.0, 17.5))
            else:
                u = self._gust_age / self._gust_dur
                if u < 0.28:
                    g = math.sin((u / 0.28) * (math.pi * 0.5))
                else:
                    r = (u - 0.28) / 0.72
                    g = (1.0 - r) * (1.0 - r)
                gust_val = self._gust_dir * self._gust_amp * g
        else:
            self._gust_timer -= step_dt
            if self._gust_timer <= 0.0:
                self._gust_age = 0.0
                self._gust_dur = float(self.rng.uniform(3.8, 5.8))
                self._gust_amp = float(self.rng.uniform(0.35, 0.62))
                self._gust_dir = 1.0 if self.rng.random() > 0.35 else -1.0
                events.append(("gust", min(1.0, max(0.15, self._gust_amp * 1.15))))

        self.wind = max(-1.0, min(1.0, base_wind + gust_val))

        self._curr_age += step_dt
        if self._prev_cycle is not None:
            self._prev_age += step_dt
            if self._prev_age >= self.FADE_END:
                self._prev_cycle = None
                self._prev_age = 0.0

        if self._curr_age >= self.RENEW_PERIOD:
            excess = self._curr_age - self.RENEW_PERIOD
            self._prev_cycle = self._curr_cycle
            self._prev_age = self.RENEW_PERIOD + min(excess, self.FADE_END - self.RENEW_PERIOD)
            self._curr_cycle = _build_cycle(self.H, self.W, self.layout, self.rng, self._xs_1d, self._ys_1d)
            self._curr_age = min(excess, self.RENEW_PERIOD * 0.5)

        self._bloom_cd = max(0.0, self._bloom_cd - step_dt)
        self._ambient_bloom_cd = max(0.0, self._ambient_bloom_cd - step_dt)
        g_clock = self._growth_clock(self._curr_age)

        if self._curr_cycle.florals:
            best_strength = 0.0
            for fl in self._curr_cycle.florals:
                if fl.kind == "flower" and not fl.triggered:
                    if g_clock >= fl.arrive_norm + 0.055:
                        fl.triggered = True
                        st = min(0.88, max(0.28, fl.inradius / max(self._curr_cycle.spacing * 0.62, 1.0)))
                        if st > best_strength:
                            best_strength = st
            if best_strength > 0.0 and self._bloom_cd <= 0.0:
                events.append(("bloom", float(best_strength)))
                self._bloom_cd = 0.78
            elif self._ambient_bloom_cd <= 0.0 and 18.0 < self._curr_age < self.SHED_START:
                events.append(("bloom", float(self.rng.uniform(0.22, 0.38))))
                self._ambient_bloom_cd = float(self.rng.uniform(6.0, 10.0))

        if self._curr_cycle.florals:
            in_shed = self.SHED_START <= self._curr_age <= self.SHED_END
            spawn_rate = 3.4 if in_shed else (0.50 if abs(self.wind) > 0.42 else 0.16)
            self._petal_spawn_acc += step_dt * spawn_rate
            if self._petal_spawn_acc >= 1.0:
                n_sp = min(3, int(self._petal_spawn_acc))
                self._petal_spawn_acc -= n_sp
                open_flowers = [
                    fl for fl in self._curr_cycle.florals
                    if fl.kind == "flower" and self._floral_envelope(self._curr_age, fl.arrive_norm, g_clock)[1] > 0.20
                ]
                if open_flowers:
                    for _ in range(n_sp):
                        fl = open_flowers[int(self.rng.integers(0, len(open_flowers)))]
                        col = self.palette.blossom_outer[fl.pal_idx % len(self.palette.blossom_outer)]
                        col = col * F32(0.75) + self.palette.petal_col * F32(0.25)
                        self._spawn_petal(
                            fl.cx + float(self.rng.uniform(-fl.inradius * 0.4, fl.inradius * 0.4)),
                            fl.cy + float(self.rng.uniform(-fl.inradius * 0.4, fl.inradius * 0.4)),
                            col,
                        )

        alive_petals = []
        for p in self._petals:
            p[6] += step_dt
            if p[6] >= p[7]:
                continue
            p[4] = (p[4] + step_dt * p[5]) % TAU
            p[0] += (p[2] + self.wind * 4.5 + math.sin(p[4]) * 2.2) * step_dt
            p[1] += (p[3] + math.cos(p[4] * 0.7) * 0.8) * step_dt
            if -4.0 <= p[0] <= self.W + 4.0 and -4.0 <= p[1] <= self.H + 4.0:
                alive_petals.append(p)
        self._petals = alive_petals

        return events

    def _compute_sway_row(self, tf: float) -> np.ndarray:
        """Per-row gentle horizontal sway offset (0 at sill, subtle ripple higher up)."""
        amp = max(0.30, min(1.35, self.W * 0.0075))
        t_wrap = tf % 628.3185307179586
        w_val = self.wind if math.isfinite(self.wind) else 0.0
        ripple = np.sin(self._sway_wave_y - F32(t_wrap * 0.85)) * F32(0.20)
        return (self._sway_profile * F32(amp) * (F32(w_val) + ripple)).astype(F32)

    def _render_vine_layer(
        self,
        buf: np.ndarray,
        cycle: _VineCycle,
        age: float,
        alpha_scale: float,
        sway_row: np.ndarray,
        window_mask: np.ndarray,
        pal: Palette,
        ascii_mode: bool,
    ) -> None:
        """Composite pre-baked Catmull-Rom vine network with subpixel growing tips & sway."""
        if alpha_scale <= 0.004 or cycle.max_dist <= 0.0:
            return
        grow_t = min(1.0, self._growth_clock(age))
        root_env = min(1.0, grow_t / 0.025) if grow_t < 0.025 else 1.0
        eff_alpha = alpha_scale * root_env
        if eff_alpha <= 0.004:
            return

        sx = np.clip(self._xs_idx - sway_row[:, None], F32(0.0), F32(max(0, self.W - 1) - 1e-4))
        x0 = sx.astype(np.intp)
        x1 = np.minimum(x0 + 1, self.W - 1)
        fx = sx - x0.astype(F32)
        yr = self._ys_row

        d0 = cycle.vine_d_center[yr, x0]
        d1 = cycle.vine_d_center[yr, x1]
        d_c = d0 * (F32(1.0) - fx) + d1 * fx

        use0 = d0 <= d1
        rad = np.where(use0, cycle.vine_rad[yr, x0], cycle.vine_rad[yr, x1])
        dep = np.where(use0, cycle.vine_depth[yr, x0], cycle.vine_depth[yr, x1])

        if grow_t < 0.999:
            arr = np.where(use0, cycle.vine_arrive[yr, x0], cycle.vine_arrive[yr, x1])
            tip_dx = np.maximum(F32(0.0), (arr - F32(grow_t)) * F32(cycle.max_dist))
            sd_live = np.where(tip_dx > F32(0.0), np.hypot(d_c, tip_dx) - rad, d_c - rad)
        else:
            sd_live = d_c - rad

        rim_w = F32(0.42) + F32(0.36) * window_mask
        rim_cov = cover(sd_live - rim_w, aa=0.90) * F32(eff_alpha)
        active = rim_cov > F32(0.004)
        if not np.any(active):
            return

        sd_a = sd_live[active]
        rad_a = rad[active]
        win_a = window_mask[active]
        ra = (rim_cov[active] * (F32(0.60) + F32(0.34) * win_a))[:, None]
        ba = (cover(sd_a, aa=0.82) * F32(eff_alpha))[:, None]
        sa_raw = cover(sd_a + rad_a * F32(0.54), aa=0.70) * F32(eff_alpha)

        wood_mix = 0.0 if age <= self.SHED_START else min(1.0, (age - self.SHED_START) / (self.RENEW_PERIOD - self.SHED_START))
        body_col = pal.vine_body * F32(1.0 - 0.85 * wood_mix) + pal.vine_wood * F32(0.85 * wood_mix)
        spec_strength = (0.62 if (pal.glow_mode or ascii_mode) else 0.38) * (1.0 - 0.85 * wood_mix)
        twig_col = body_col * F32(0.86) + pal.tendril_col * F32(0.14)
        dp = (dep[active] * F32(0.45))[:, None]

        dst = buf[active]
        dst = dst * (F32(1.0) - ra) + pal.vine_rim * ra
        v_col = body_col * (F32(1.0) - dp) + twig_col * dp
        dst = dst * (F32(1.0) - ba) + v_col * ba
        if spec_strength > 0.02:
            sa = (sa_raw * F32(spec_strength))[:, None]
            dst = dst * (F32(1.0) - sa) + pal.vine_spec * sa
        buf[active] = dst

    def _render_curled_tips(
        self,
        buf: np.ndarray,
        cycle: _VineCycle,
        age: float,
        alpha_scale: float,
        sway_row: np.ndarray,
        pal: Palette,
        highlights: List[Tuple[float, float, float, np.ndarray]],
    ) -> None:
        """Unfurl delicate spiral curled tendril tips once each vine shoot finishes."""
        if alpha_scale <= 0.02 or not cycle.tips:
            return
        g_clock = self._growth_clock(age)
        wood_mix = 0.0 if age <= self.SHED_START else min(1.0, (age - self.SHED_START) / (self.RENEW_PERIOD - self.SHED_START))
        tip_col = pal.tendril_col * F32(1.0 - 0.82 * wood_mix) + pal.vine_wood * F32(0.82 * wood_mix)
        H, W = self.H, self.W

        for tip in cycle.tips:
            if g_clock < tip.end_norm:
                continue
            curl_p = min(1.0, max(0.0, (g_clock - tip.end_norm) / 0.10))
            if curl_p <= 0.05:
                continue
            iy = min(H - 1, max(0, int(tip.y)))
            tx = tip.x + float(sway_row[iy])
            ty = tip.y

            perp = tip.ang + tip.curl_dir * (math.pi * 0.5)
            rc = tip.curl_r
            cx = tx + math.cos(perp) * rc
            cy = ty + math.sin(perp) * rc
            start_a = perp + math.pi
            sweep = tip.curl_dir * (1.35 * math.pi * curl_p)

            n_steps = 4
            pts_x = []
            pts_y = []
            for k in range(n_steps + 1):
                u = k / n_steps
                a = start_a + sweep * u
                r_k = rc * (1.0 - 0.36 * u)
                pts_x.append(cx + math.cos(a) * r_k)
                pts_y.append(cy + math.sin(a) * r_k)

            pad = tip.base_rad + 1.5
            x0 = max(0, int(math.floor(min(pts_x) - pad)))
            x1 = min(W, int(math.ceil(max(pts_x) + pad)) + 1)
            y0 = max(0, int(math.floor(min(pts_y) - pad)))
            y1 = min(H, int(math.ceil(max(pts_y) + pad)) + 1)
            if x0 >= x1 or y0 >= y1:
                continue

            xs_loc = self._xs_1d[None, x0:x1]
            ys_loc = self._ys_1d[y0:y1, None]
            d_min = np.full((y1 - y0, x1 - x0), F32(9.0), dtype=F32)
            for k in range(n_steps):
                rk0 = tip.base_rad * (1.0 - 0.38 * (k / n_steps))
                rk1 = tip.base_rad * (1.0 - 0.38 * ((k + 1) / n_steps))
                dk = sd_capsule(xs_loc, ys_loc, pts_x[k], pts_y[k], pts_x[k + 1], pts_y[k + 1], rk0, rk1)
                np.minimum(d_min, dk, out=d_min)

            rim_a = (cover(d_min - F32(0.40), aa=0.82) * F32(0.56 * alpha_scale))[:, :, None]
            bod_a = (cover(d_min, aa=0.78) * F32(0.88 * alpha_scale))[:, :, None]
            sl = buf[y0:y1, x0:x1]
            sl[:] = sl * (F32(1.0) - rim_a) + pal.vine_rim * rim_a
            sl[:] = sl * (F32(1.0) - bod_a) + tip_col * bod_a

            if curl_p < 0.95 and wood_mix < 0.2:
                glint_x, glint_y = pts_x[-1], pts_y[-1]
                if 0.0 <= glint_x < W and 0.0 <= glint_y < H:
                    highlights.append((glint_x, glint_y, float(0.45 * alpha_scale), pal.vine_spec))

    def _render_florals(
        self,
        buf: np.ndarray,
        glass_rgb: np.ndarray,
        cycle: _VineCycle,
        age: float,
        alpha_scale: float,
        sway_row: np.ndarray,
        tf: float,
        pal: Palette,
        ascii_mode: bool,
        highlights: List[Tuple[float, float, float, np.ndarray]],
    ) -> None:
        """Render non-overlapping blossoms, backlit veined leaves, and buds with petioles.

        Uses pre-baked stamps for BOTH steady-state (`scale >= 0.975`, 1D shift) AND
        unfurl/vesper-shedding (`scale < 0.975`, fast separable 2D bilinear downscale)
        so geometry is 100% continuous across `scale=0.975` (zero twin-berry pop!) and
        shedding stays blazingly fast (`<= 3.5 ms` total vines render at `160x48`).
        """
        if alpha_scale <= 0.01 or not cycle.florals or age >= self.SHED_END:
            return
        g_clock = self._growth_clock(age)
        H, W = self.H, self.W
        t_wrap = tf % 628.3185307179586
        n_bpal = len(pal.blossom_outer)
        trans = F32(pal.leaf_trans)

        for fl in cycle.florals:
            petiole_p, scale = self._floral_envelope(age, fl.arrive_norm, g_clock)
            if petiole_p <= 0.02 or fl.stamp_x1 <= fl.stamp_x0:
                continue

            iy_c = min(H - 1, max(0, int(fl.cy)))
            sway_c = float(sway_row[iy_c])
            cx = fl.cx + sway_c
            cy = fl.cy
            sx0, sx1, sy0, sy1 = fl.stamp_x0, fl.stamp_x1, fl.stamp_y0, fl.stamp_y1
            breath_l = F32(0.95 + 0.05 * math.sin(t_wrap * 1.05 + fl.phase))
            ea = F32(alpha_scale)

            # Fast 1D-shifted full-open stamp path
            if scale >= 0.975 and petiole_p >= 0.99:
                sl = buf[sy0:sy1, sx0:sx1]
                if fl.kind == "leaf" and fl.leaf_pack is not None:
                    lp = _shift_pack_x(fl.leaf_pack, sway_c)
                    pr = (lp[:, :, 0] * ea)[:, :, None]
                    pc = (lp[:, :, 1] * ea)[:, :, None]
                    lr = (lp[:, :, 2] * ea)[:, :, None]
                    lc = (lp[:, :, 3] * ea)[:, :, None]
                    le = lp[:, :, 4][:, :, None]
                    lv = lp[:, :, 5][:, :, None]

                    g_sl = glass_rgb[sy0:sy1, sx0:sx1]
                    l_col = (
                        pal.leaf_fill[None, None, :] * (F32(1.0) - trans * F32(0.45))
                        + g_sl * (trans * F32(0.75))
                    ) * breath_l
                    l_col = l_col * (F32(1.0) - le) + pal.leaf_edge * le
                    l_col = l_col * (F32(1.0) - lv) + pal.leaf_vein * lv
                    if ascii_mode:
                        l_col = l_col * F32(1.08)

                    sl[:] = sl * (F32(1.0) - pr) + pal.vine_rim * pr
                    sl[:] = sl * (F32(1.0) - pc) + pal.vine_body * pc
                    sl[:] = sl * (F32(1.0) - lr) + pal.vine_rim * lr
                    sl[:] = sl * (F32(1.0) - lc) + np.clip(l_col, F32(0.0), F32(1.0)) * lc
                    continue

                if fl.geo_pack is not None:
                    full_rgba, _ = _colorize_floral_rgba(fl, pal, ascii_mode)
                    st = _shift_pack_x(full_rgba, sway_c)
                    a = (st[:, :, 3] * ea)[:, :, None]
                    sl[:] = sl * (F32(1.0) - a) + st[:, :, :3] * (ea * breath_l)
                    if 0.0 <= cx < W and 0.0 <= cy < H:
                        if fl.kind == "flower":
                            highlights.append((cx, cy, float(alpha_scale), pal.blossom_center[fl.pal_idx % n_bpal]))
                        else:
                            highlights.append((cx, cy, float(0.45 * alpha_scale), pal.bud_glow))
                    continue

            # Unfurling / vesper-shedding path: smooth petiole + fast separable bilinear stamp downscale!
            # 1. Petiole (extends smoothly from attach_pt -> pivot, or fades on shed)
            if petiole_p >= 0.99:
                # Reuse pre-baked petiole masks with 1D shift (0 capsule math!)
                sl_full = buf[sy0:sy1, sx0:sx1]
                p_src = fl.leaf_pack[:, :, :2] if fl.kind == "leaf" else fl.geo_pack[:, :, :2]
                if p_src is not None:
                    ps = _shift_pack_x(p_src, sway_c)
                    pr = (ps[:, :, 0] * ea)[:, :, None]
                    pc = (ps[:, :, 1] * ea)[:, :, None]
                    sl_full[:] = sl_full * (F32(1.0) - pr) + pal.vine_rim * pr
                    sl_full[:] = sl_full * (F32(1.0) - pc) + pal.vine_body * pc
            else:
                iy_a = min(H - 1, max(0, int(fl.attach_y)))
                ax = fl.attach_x + float(sway_row[iy_a])
                ay = fl.attach_y
                tx = fl.pivot_x + sway_c
                ty = fl.pivot_y
                px_end = ax + (tx - ax) * petiole_p
                py_end = ay + (ty - ay) * petiole_p
                pet_rad = max(0.32, min(0.64, fl.inradius * 0.09))
                ppad = pet_rad + 1.4
                px0 = max(0, int(math.floor(min(ax, px_end) - ppad)))
                px1 = min(W, int(math.ceil(max(ax, px_end) + ppad)) + 1)
                py0 = max(0, int(math.floor(min(ay, py_end) - ppad)))
                py1 = min(H, int(math.ceil(max(ay, py_end) + ppad)) + 1)
                if px0 < px1 and py0 < py1:
                    d_pet = sd_capsule(
                        self._xs_1d[None, px0:px1],
                        self._ys_1d[py0:py1, None],
                        ax, ay, px_end, py_end, pet_rad, pet_rad * 0.78,
                    )
                    pr = (cover(d_pet - F32(0.34), aa=0.76) * F32(0.48 * alpha_scale))[:, :, None]
                    pc = (cover(d_pet, aa=0.72) * F32(0.84 * alpha_scale))[:, :, None]
                    sl_p = buf[py0:py1, px0:px1]
                    sl_p[:] = sl_p * (F32(1.0) - pr) + pal.vine_rim * pr
                    sl_p[:] = sl_p * (F32(1.0) - pc) + pal.vine_body * pc

            if scale <= 0.03:
                continue

            # Smooth velvet alpha dissolve at tiny scales (< 0.22) so vanishing tips never alias
            fade_small = min(1.0, scale / 0.22)
            eff_a = F32(alpha_scale * fade_small)
            eff_s = max(0.18, scale)

            # Tight scaled destination bbox around pivot (keeps shedding & unfurling super tiny!)
            if fl.kind == "leaf":
                # Leaf spans forward from pivot along fl.ang up to ~1.54*r
                rad_b = fl.inradius * 1.56 * eff_s + 2.0
                piv_x_s = fl.pivot_x + sway_c
                tip_x_s = piv_x_s + math.cos(fl.ang) * (fl.inradius * 1.54 * eff_s)
                tip_y_s = fl.pivot_y + math.sin(fl.ang) * (fl.inradius * 1.54 * eff_s)
                wpad = fl.inradius * 0.55 * eff_s + 1.8
                dx0 = max(0, int(math.floor(min(piv_x_s, tip_x_s) - wpad)))
                dx1 = min(W, int(math.ceil(max(piv_x_s, tip_x_s) + wpad)) + 1)
                dy0 = max(0, int(math.floor(min(fl.pivot_y, tip_y_s) - wpad)))
                dy1 = min(H, int(math.ceil(max(fl.pivot_y, tip_y_s) + wpad)) + 1)
            else:
                rad_b = fl.inradius * eff_s + 2.0
                dx0 = max(0, int(math.floor(cx - rad_b)))
                dx1 = min(W, int(math.ceil(cx + rad_b)) + 1)
                dy0 = max(0, int(math.floor(cy - rad_b)))
                dy1 = min(H, int(math.ceil(cy + rad_b)) + 1)

            if dx0 >= dx1 or dy0 >= dy1:
                continue

            xs_d = self._xs_1d[dx0:dx1]
            ys_d = self._ys_1d[dy0:dy1]
            sl = buf[dy0:dy1, dx0:dx1]

            if fl.kind == "leaf" and fl.leaf_pack is not None:
                # Channels 2..5 are [leaf_rim, leaf_cov, leaf_edge, leaf_vein]
                lp = _sample_scaled_stamp(
                    fl.leaf_pack[:, :, 2:], sx0, sy0, fl.pivot_x, fl.pivot_y, sway_c, eff_s, xs_d, ys_d,
                )
                lr = (lp[:, :, 0] * eff_a)[:, :, None]
                lc = (lp[:, :, 1] * eff_a)[:, :, None]
                le = lp[:, :, 2][:, :, None]
                lv = lp[:, :, 3][:, :, None]

                g_sl = glass_rgb[dy0:dy1, dx0:dx1]
                l_col = (
                    pal.leaf_fill[None, None, :] * (F32(1.0) - trans * F32(0.45))
                    + g_sl * (trans * F32(0.75))
                ) * breath_l
                l_col = l_col * (F32(1.0) - le) + pal.leaf_edge * le
                l_col = l_col * (F32(1.0) - lv) + pal.leaf_vein * lv
                if ascii_mode:
                    l_col = l_col * F32(1.08)

                sl[:] = sl * (F32(1.0) - lr) + pal.vine_rim * lr
                sl[:] = sl * (F32(1.0) - lc) + np.clip(l_col, F32(0.0), F32(1.0)) * lc

            elif fl.geo_pack is not None:
                _, body_rgba = _colorize_floral_rgba(fl, pal, ascii_mode)
                st = _sample_scaled_stamp(
                    body_rgba, sx0, sy0, fl.pivot_x, fl.pivot_y, sway_c, eff_s, xs_d, ys_d,
                )
                a = (st[:, :, 3] * eff_a)[:, :, None]
                sl[:] = sl * (F32(1.0) - a) + st[:, :, :3] * (eff_a * breath_l)

                if scale > 0.45 and 0.0 <= cx < W and 0.0 <= cy < H:
                    if fl.kind == "flower":
                        highlights.append((
                            cx, cy,
                            float(min(1.0, 0.55 + 0.45 * scale) * alpha_scale),
                            pal.blossom_center[fl.pal_idx % n_bpal],
                        ))
                    else:
                        highlights.append((cx, cy, float(0.42 * scale * alpha_scale), pal.bud_glow))

    def _render_petals(self, buf: np.ndarray) -> None:
        """Render detached glowing vesper petals drifting in the garden air."""
        if not self._petals:
            return
        H, W = self.H, self.W
        for p in self._petals:
            px, py = p[0], p[1]
            age_frac = p[6] / max(p[7], 1e-4)
            fade = min(1.0, p[6] / 0.45) * (1.0 - age_frac * age_frac)
            if fade <= 0.02:
                continue
            ang = p[4]
            rx = max(0.75, min(1.35, W * 0.008))
            ry = rx * (0.45 + 0.30 * abs(math.cos(ang)))
            pad = rx + 1.2
            x0 = max(0, int(math.floor(px - pad)))
            x1 = min(W, int(math.ceil(px + pad)) + 1)
            y0 = max(0, int(math.floor(py - pad)))
            y1 = min(H, int(math.ceil(py + pad)) + 1)
            if x0 >= x1 or y0 >= y1:
                continue

            xs = self._xs_1d[None, x0:x1] - F32(px)
            ys = self._ys_1d[y0:y1, None] - F32(py)
            ca, sa = F32(math.cos(ang)), F32(math.sin(ang))
            lx = xs * ca + ys * sa
            ly = -xs * sa + ys * ca
            d = (np.hypot(lx * F32(1.0 / rx), ly * F32(1.0 / max(ry, 0.35))) - F32(1.0)) * F32(ry)
            cov = (cover(d, aa=0.8) * F32(0.86 * fade))[:, :, None]
            col = np.array([p[8], p[9], p[10]], dtype=F32)
            sl = buf[y0:y1, x0:x1]
            sl[:] = sl * (F32(1.0) - cov) + col * cov

    def render(
        self,
        buf: np.ndarray,
        glass_rgb: np.ndarray,
        layout: ChapelLayout,
        t: float,
        mode: str = "blocks",
    ) -> None:
        """Composite creeping Voronoi vines, backlit leaves, blossoms, buds & petals in-place."""
        if self.H <= 0 or self.W <= 0 or buf.shape[:2] != (self.H, self.W):
            return

        try:
            tf = float(t)
        except (TypeError, ValueError):
            tf = 0.0
        if not math.isfinite(tf):
            tf = 0.0

        pal = self.palette
        ascii_mode = (mode == "ascii")
        sway_row = self._compute_sway_row(tf)
        window_mask = layout.window_mask if layout.window_mask.shape == (self.H, self.W) else np.zeros((self.H, self.W), dtype=F32)
        g_rgb = glass_rgb if (glass_rgb is not None and glass_rgb.shape == (self.H, self.W, 3)) else np.zeros((self.H, self.W, 3), dtype=F32)

        highlights: List[Tuple[float, float, float, np.ndarray]] = []

        # 1. Previous generation fading seamlessly from 1.0 -> 0.0 during renewal
        if self._prev_cycle is not None:
            u = max(0.0, min(1.0, (self.FADE_END - self._prev_age) / max(self.FADE_END - self.RENEW_PERIOD, 1.0)))
            prev_alpha = u * u * (3.0 - 2.0 * u)
            if prev_alpha > 0.01:
                self._render_vine_layer(
                    buf, self._prev_cycle, self._prev_age, prev_alpha,
                    sway_row, window_mask, pal, ascii_mode,
                )
                self._render_curled_tips(
                    buf, self._prev_cycle, self._prev_age, prev_alpha,
                    sway_row, pal, highlights,
                )

        # 2. Active creeping Voronoi vine forest, curled tendril tips, and cell botanicals
        self._render_vine_layer(
            buf, self._curr_cycle, self._curr_age, 1.0,
            sway_row, window_mask, pal, ascii_mode,
        )
        self._render_curled_tips(
            buf, self._curr_cycle, self._curr_age, 1.0,
            sway_row, pal, highlights,
        )
        self._render_florals(
            buf, g_rgb, self._curr_cycle, self._curr_age, 1.0,
            sway_row, tf, pal, ascii_mode, highlights,
        )

        # 3. Drifting vesper petals floating across the garden night air
        self._render_petals(buf)

        if len(highlights) > 28:
            highlights.sort(key=lambda h: -h[2])
            highlights = highlights[:28]
        self.highlights = highlights
