# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exterior StasisArk chapel facade, night/morning sky, and foreground garden framing.

Baked once per (H, W, variant) into a `ChapelLayout` in pure NumPy (NumPy 1.26 & 2.x
compatible; zero scipy/PIL), plus per-frame `draw_foreground()` for swaying garden grass
blades and the flickering wrought-iron garden lantern.

Viewpoint: seated in the garden outside the StasisArk chapel, looking up at its weathered
mossy ashlar Gothic facade framed by open sky, distant garden cypresses, and a low garden
border.
"""

import math
import numpy as np

from .palettes import (
    ChapelLayout,
    F32,
    Palette,
    WindowAperture,
    arch_apex_y,
    blur_rgb,
    clamp01,
    cover,
    get_palette,
    grid,
    hash2,
    mix,
    sd_arch,
    sd_box,
    sd_capsule,
    sd_circle,
    sd_segment,
    smoothstep,
)


def _value_noise(xs, ys, scale, seed=0.0):
    """Fast smooth bilinear value noise on float32 grids (xs, ys), returning 0..1 float32."""
    inv = F32(1.0 / max(float(scale), 1e-3))
    u = xs * inv
    v = ys * inv
    ix = np.floor(u)
    iy = np.floor(v)
    fx = u - ix
    fy = v - iy
    # Quintic-like cubic fade
    sx = fx * fx * (F32(3.0) - F32(2.0) * fx)
    sy = fy * fy * (F32(3.0) - F32(2.0) * fy)
    n00 = hash2(ix, iy, seed)
    n10 = hash2(ix + F32(1.0), iy, seed)
    n01 = hash2(ix, iy + F32(1.0), seed)
    n11 = hash2(ix + F32(1.0), iy + F32(1.0), seed)
    nx0 = n00 + (n10 - n00) * sx
    nx1 = n01 + (n11 - n01) * sx
    return (nx0 + (nx1 - nx0) * sy).astype(F32)


def _fbm2(xs, ys, scale, seed=0.0):
    """2-octave smooth value noise in 0..1 float32."""
    n1 = _value_noise(xs, ys, scale, seed)
    n2 = _value_noise(xs, ys, scale * 0.48, seed + 19.3)
    return (n1 * F32(0.65) + n2 * F32(0.35)).astype(F32)


def _compute_normals(hgt, strength=1.0):
    """View-space unit normals (H, W, 3) from a pixel height field (+z toward viewer, +y up)."""
    H, W = hgt.shape
    if H < 2 or W < 2:
        nrm = np.zeros((H, W, 3), dtype=F32)
        nrm[..., 2] = F32(1.0)
        return nrm
    gy, gx = np.gradient(hgt.astype(F32) * F32(strength))
    nz = np.ones_like(gx)
    inv = F32(1.0) / np.sqrt(gx * gx + gy * gy + nz * nz + F32(1e-8))
    return np.stack([-gx * inv, gy * inv, nz * inv], axis=-1).astype(F32)


def _plan_geometry(H, W):
    """Compute responsive chapel facade & Gothic window layout for any (H, W)."""
    Hf, Wf = float(max(1, H)), float(max(1, W))
    cx = Wf * 0.5
    aspect = Wf / Hf

    # Vertical anchors: open sky at top (room for finial cross), sill at ~81%, foreground garden below
    gable_peak_y = max(2.0, Hf * (0.092 if H >= 44 else (0.075 if H >= 32 else 0.055)))
    sill_y = Hf * (0.815 if H >= 32 else 0.79)
    chapel_h = max(4.0, sill_y - gable_peak_y)

    # Keep natural Gothic chapel proportions instead of pancaking on ultra-wide strips
    if aspect < 1.15:
        # Portrait / narrow terminal (e.g. 72x152, 40x200)
        fac_hw = min(Wf * 0.445, chapel_h * 0.62)
    else:
        # Standard / wide (160x96, 300x180) or ultra-wide strip (400x24)
        fac_hw = min(Wf * 0.405, chapel_h * 0.92)
    fac_hw = max(3.5, fac_hw)

    # Steep pitched Gothic gable roof
    gable_rise = min(chapel_h * 0.415, fac_hw * 0.475)
    gable_rise = max(2.0, gable_rise)
    eave_y = gable_peak_y + gable_rise

    win_base_y = sill_y - max(1.0, chapel_h * 0.025)
    # Decide tripartite vs single lancet based on available facade pixels
    tripartite = (fac_hw >= 32.0) and (chapel_h >= 36.0) and (aspect >= 1.12)
    has_rose = (chapel_h >= 34.0) and (fac_hw >= 12.5)

    apertures = []
    if tripartite:
        # Majestic Gothic tripartite composition: tall central lancet + 2 side lancets + rose oculus
        rose_r = min(chapel_h * 0.124, fac_hw * 0.146)
        # Nest cleanly inside the gable tympanum below the sloped roof coping
        rose_cy = gable_peak_y + max(3.6, chapel_h * 0.105) + rose_r
        apertures.append(
            WindowAperture(
                kind="rose",
                cx=cx,
                cy=rose_cy,
                half_w=rose_r,
                spring_y=rose_cy,
                base_y=rose_cy + rose_r,
                top_y=rose_cy - rose_r,
                radius=rose_r,
                arch_k=0.5,
            )
        )

        # Central tall lancet
        hw_c = fac_hw * 0.232
        k_c = 0.84
        # Apex sits neatly below the rose with a carved stone spandrel gap
        spandrel = max(2.2, chapel_h * 0.050)
        top_c = min(win_base_y - 6.0, rose_cy + rose_r + spandrel)
        # Solve spring_y from desired apex_y: head_h = sqrt(r^2 - off^2)
        r_c = 2.0 * hw_c * k_c
        off_c = r_c - hw_c
        head_c = math.sqrt(max(0.0, r_c * r_c - off_c * off_c))
        spring_c = min(win_base_y - max(2.0, chapel_h * 0.14), top_c + head_c)
        top_c_actual = arch_apex_y(spring_c, hw_c, k_c)
        apertures.append(
            WindowAperture(
                kind="lancet",
                cx=cx,
                cy=0.5 * (top_c_actual + win_base_y),
                half_w=hw_c,
                spring_y=spring_c,
                base_y=win_base_y,
                top_y=top_c_actual,
                radius=hw_c,
                arch_k=k_c,
            )
        )

        # Flanking pointed-arch side lancets stepping gracefully under the gable slope
        mullion_gap = max(3.5, fac_hw * 0.105)
        hw_s = fac_hw * 0.180
        dx_s = hw_c + mullion_gap + hw_s
        k_s = 0.86
        r_s = 2.0 * hw_s * k_s
        off_s = r_s - hw_s
        head_s = math.sqrt(max(0.0, r_s * r_s - off_s * off_s))
        # Ensure generous roof clearance above side lancet shoulders
        roof_y_outer = gable_peak_y + gable_rise * min(1.0, (dx_s + hw_s * 0.7) / max(fac_hw, 1.0))
        top_s = max(top_c_actual + chapel_h * 0.095, roof_y_outer + max(2.5, chapel_h * 0.075))
        top_s = min(win_base_y - 5.0, top_s)
        spring_s = min(win_base_y - max(2.0, chapel_h * 0.11), top_s + head_s)
        top_s_actual = arch_apex_y(spring_s, hw_s, k_s)
        for sign in (-1.0, 1.0):
            apertures.append(
                WindowAperture(
                    kind="lancet",
                    cx=cx + sign * dx_s,
                    cy=0.5 * (top_s_actual + win_base_y),
                    half_w=hw_s,
                    spring_y=spring_s,
                    base_y=win_base_y,
                    top_y=top_s_actual,
                    radius=hw_s,
                    arch_k=k_s,
                )
            )
    else:
        # Single grand Gothic pointed-arch lancet (+ rose oculus when height/width allow)
        top_start = gable_peak_y + max(1.8, chapel_h * 0.12)
        if has_rose:
            rose_r = min(fac_hw * 0.28, chapel_h * 0.105)
            rose_r = max(2.4, rose_r)
            rose_cy = gable_peak_y + max(3.6, gable_rise * 0.56) + rose_r * 0.42
            # Verify rose fits inside gable slope with clean coping clearance
            roof_half_at_rose = fac_hw * max(0.15, (rose_cy - gable_peak_y) / max(gable_rise, 1.0))
            rose_r = min(rose_r, max(2.0, roof_half_at_rose * 0.58))
            apertures.append(
                WindowAperture(
                    kind="rose",
                    cx=cx,
                    cy=rose_cy,
                    half_w=rose_r,
                    spring_y=rose_cy,
                    base_y=rose_cy + rose_r,
                    top_y=rose_cy - rose_r,
                    radius=rose_r,
                    arch_k=0.5,
                )
            )
            top_start = rose_cy + rose_r + max(2.2, chapel_h * 0.055)

        hw_c = min(fac_hw * 0.56, max(2.2, (win_base_y - top_start) * 0.46))
        hw_c = max(1.6, hw_c)
        k_c = 0.85 if aspect >= 0.7 else 0.96
        r_c = 2.0 * hw_c * k_c
        off_c = r_c - hw_c
        head_c = math.sqrt(max(0.0, r_c * r_c - off_c * off_c))
        avail_h = max(3.0, win_base_y - top_start)
        spring_c = top_start + min(head_c, avail_h * 0.62)
        top_c_actual = arch_apex_y(spring_c, hw_c, k_c)
        apertures.append(
            WindowAperture(
                kind="lancet",
                cx=cx,
                cy=0.5 * (top_c_actual + win_base_y),
                half_w=hw_c,
                spring_y=spring_c,
                base_y=win_base_y,
                top_y=top_c_actual,
                radius=hw_c,
                arch_k=k_c,
            )
        )

    return dict(
        cx=cx,
        fac_hw=fac_hw,
        gable_peak_y=gable_peak_y,
        gable_rise=gable_rise,
        eave_y=eave_y,
        sill_y=sill_y,
        chapel_h=chapel_h,
        win_base_y=win_base_y,
        tripartite=tripartite,
        apertures=tuple(apertures),
    )


def _sd_gable_facade(xs, ys, cx, fac_hw, peak_y, eave_y, bottom_y):
    """Exact-ish 2D SDF of the pointed-gable chapel facade silhouette (negative inside)."""
    dx = np.abs(xs - F32(cx))
    rise = max(float(eave_y - peak_y), 1.0)
    run = max(float(fac_hw), 1.0)
    # Unit outward normal of the right roof slope (dy/dx = rise/run)
    inv_len = 1.0 / math.hypot(rise, run)
    nx = rise * inv_len
    ny = -run * inv_len
    d_roof = (dx * F32(nx) + (ys - F32(peak_y)) * F32(ny)).astype(F32)
    d_side = (dx - F32(fac_hw)).astype(F32)
    d_bot = (ys - F32(bottom_y)).astype(F32)
    return np.maximum(np.maximum(d_roof, d_side), d_bot).astype(F32)


def _build_sky(H, W, xs, ys, geom, pal, rng):
    """Render atmospheric twilight/night/morning sky, moon/sun glow, clouds, distant trees & stars."""
    Hf, Wf = float(max(1, H)), float(max(1, W))
    cx = geom["cx"]
    fac_hw = geom["fac_hw"]
    sill_y = geom["sill_y"]
    eave_y = geom["eave_y"]
    gable_peak_y = geom["gable_peak_y"]

    # Vertical horizon parameter (0 at zenith, 1 at sill/horizon)
    v = np.clip(ys / F32(max(sill_y, 1.0)), F32(0.0), F32(1.0))
    # Slightly curved horizon glow for richer twilight dusk / morning sky
    v_curve = np.power(v, F32(1.35))
    sky = pal.sky_top[None, None, :] * (F32(1.0) - v_curve[..., None]) + pal.sky_hor[None, None, :] * v_curve[..., None]

    # Subtle dusk/dawn warm band along the horizon
    hor_band = np.exp(-np.square((v - F32(0.88)) * F32(3.2)))
    if not pal.has_moon:
        # Sunlit morning cloister golden horizon warmth
        sky += pal.moon_col[None, None, :] * (hor_band[..., None] * F32(0.24))
    else:
        sky += pal.mist_col[None, None, :] * (hor_band[..., None] * F32(0.18))

    # Moon / sun position tucked gracefully in the upper-right open sky beside the gable
    moon_x = min(Wf - max(4.5, Wf * 0.085), cx + fac_hw * 0.78 + max(4.0, Wf * 0.045))
    moon_y = max(3.5, min(eave_y * 0.56, Hf * 0.165))
    # On narrow portrait screens, ensure the moon peeks cleanly above the right gable slope
    if Wf / Hf < 1.15:
        moon_x = Wf * 0.80
        moon_y = max(3.5, gable_peak_y + (eave_y - gable_peak_y) * 0.25)

    md = np.hypot(xs - F32(moon_x), ys - F32(moon_y))
    sky_scale = max(12.0, min(Hf, Wf))
    halo_r1 = max(6.0, sky_scale * 0.34)
    halo_r2 = max(3.0, sky_scale * 0.12)
    g1 = np.exp(-md * F32(1.0 / halo_r1))
    g2 = np.exp(-np.square(md * F32(1.0 / halo_r2)))

    if pal.has_moon:
        # Soft luminous lunar halo
        sky += pal.moon_col[None, None, :] * ((g1 * F32(0.14) + g2 * F32(0.26))[..., None])
        # Shaded lunar disc (gibbous/crescent with subtle maria variation)
        moon_r = max(1.6, min(5.4, sky_scale * 0.044))
        disc_cov = cover(md - F32(moon_r), aa=0.95)
        if float(disc_cov.max()) > 0.01:
            ux = (xs - F32(moon_x)) / F32(moon_r)
            uy = (F32(moon_y) - ys) / F32(moon_r)
            r2 = ux * ux + uy * uy
            wz = np.sqrt(np.clip(F32(1.0) - r2, F32(0.0), F32(1.0)))
            # Subtle lunar seas (maria)
            maria = _value_noise(ux * F32(3.5) + F32(7.0), uy * F32(3.5) + F32(3.0), 1.4, seed=41.0)
            alb = F32(0.84) + F32(0.22) * maria
            # Soft gibbous phase illumination (sun upper-left of moon), dark limb blends into sky halo
            lit = clamp01((ux * F32(-0.48) + uy * F32(0.32) + wz * F32(0.82)) * F32(2.4) + F32(0.48))
            lit_disc = pal.moon_col[None, None, :] * (alb * (F32(0.24) + F32(0.76) * lit))[..., None]
            # Keep earthshine at least as bright as the sky halo behind it (never a dark ring)
            disc_col = np.maximum(lit_disc, sky * F32(0.95))
            sky = sky * (F32(1.0) - disc_cov[..., None]) + disc_col * disc_cov[..., None]
    else:
        # Morning sun glow diffusing softly through upper-right clouds
        sky += pal.moon_col[None, None, :] * ((g1 * F32(0.32) + g2 * F32(0.38))[..., None])

    # Soft layered clouds drifting high across the sky
    c_scale_x = max(14.0, Wf * 0.20)
    c_scale_y = max(7.0, Hf * 0.14)
    cn1 = _value_noise(xs * F32(1.0 / c_scale_x) * F32(4.0), ys * F32(1.0 / c_scale_y) * F32(4.0), 1.5, seed=11.0)
    cn2 = _value_noise(xs * F32(1.0 / c_scale_x) * F32(8.5) + F32(5.2),
                       ys * F32(1.0 / c_scale_y) * F32(8.5) + F32(2.1), 1.4, seed=23.0)
    cloud = clamp01((cn1 * F32(0.65) + cn2 * F32(0.35) - F32(0.47)) * F32(2.7))
    cloud *= smoothstep(0.02, 0.25, v) * (F32(1.0) - smoothstep(0.58, 0.92, v))
    cloud_tint = pal.cloud_col[None, None, :] + pal.moon_col[None, None, :] * (g1[..., None] * F32(0.28))
    cloud_alpha = cloud * F32(0.42 if pal.has_moon else 0.50)
    sky = sky * (F32(1.0) - cloud_alpha[..., None]) + cloud_tint * cloud_alpha[..., None]

    # Distant garden backdrop flanking the chapel: dark cypress/yew treeline + low mossy garden wall
    # Built as a soft exterior landscape sitting behind the chapel facade
    dist_col = mix(pal.fg_dark, pal.sky_hor, 0.28)
    # Smooth organic treeline heights using low-freq harmonics + hash ridges
    x_norm = xs * F32(1.0 / max(18.0, sky_scale * 0.22))
    # Pointed cypress-like spires mixed with soft rounded garden shrubs
    cypress_wave = np.power(F32(0.5) + F32(0.5) * np.sin(x_norm * F32(2.7) + F32(0.9)), F32(2.2))
    shrub_wave = F32(0.5) + F32(0.5) * np.cos(x_norm * F32(1.45) - F32(0.5))
    tree_top = F32(sill_y) - F32(max(4.0, geom["chapel_h"] * 0.14)) \
        - F32(max(3.0, geom["chapel_h"] * 0.26)) * cypress_wave \
        - F32(max(2.0, geom["chapel_h"] * 0.12)) * shrub_wave
    tree_cov = cover(tree_top - ys, aa=1.5)
    # Soft rim light on distant trees near the moon glow
    tree_rim = cover(np.abs(ys - tree_top) - F32(0.9), aa=1.2) * (F32(0.15) + F32(0.35) * g1)
    tree_rgb = dist_col[None, None, :] + pal.moon_col[None, None, :] * (tree_rim[..., None] * F32(0.18))
    sky = sky * (F32(1.0) - tree_cov[..., None]) + tree_rgb * tree_cov[..., None]

    # Low mossy stone garden wall running horizontally outward from the chapel flanks
    wall_top = sill_y - max(2.0, geom["chapel_h"] * 0.085)
    wall_cov = cover(F32(wall_top) - ys, aa=1.0)
    # Subtle stone coping highlight on the low garden wall
    wall_lip = cover(np.abs(ys - F32(wall_top + 0.8)) - F32(0.8), aa=0.8)
    wall_noise = _value_noise(xs, ys, max(3.0, geom["chapel_h"] * 0.07), seed=63.0)
    wall_rgb = (
        pal.stone_dark[None, None, :] * (F32(0.75) + F32(0.35) * wall_noise[..., None])
        + pal.stone_mid[None, None, :] * (wall_lip[..., None] * F32(0.38))
        + pal.moss_col[None, None, :] * (wall_lip[..., None] * F32(0.22) * wall_noise[..., None])
    )
    sky = sky * (F32(1.0) - wall_cov[..., None]) + wall_rgb * wall_cov[..., None]

    # Soft garden horizon mist settling around the distant trees and garden wall
    mist_band = smoothstep(eave_y * 0.75, sill_y + 4.0, ys) * F32(pal.mist_strength * 0.85)
    sky = sky * (F32(1.0) - mist_band[..., None]) + pal.mist_col[None, None, :] * mist_band[..., None]

    return sky.astype(F32), (moon_x, moon_y), tree_cov


def _build_tracery(xs, ys, apertures, chapel_h):
    """Build crisp Gothic stone tracery (rose wheel spokes/boss + delicate central Y-tracery)."""
    H, W = xs.shape
    d_trac = np.full((H, W), 1e6, dtype=F32)

    for ap in apertures:
        if ap.kind == "rose" and ap.radius >= 4.2:
            r = ap.radius
            dx = xs - F32(ap.cx)
            dy = ys - F32(ap.cy)
            rad = np.hypot(dx, dy)
            ang = np.arctan2(dy, dx)
            bar_hw = max(0.45, min(1.05, r * 0.068))

            # Central circular stone ring / boss
            r_boss = r * 0.28
            d_boss = np.abs(rad - F32(r_boss)) - F32(bar_hw)

            # Radial spokes (8 crisp petals for standard/large rose, 6 for compact rose)
            n_spokes = 8 if r >= 7.0 else 6
            step = (2.0 * math.pi) / n_spokes
            # Offset by half-step for 8-spoke rose so spokes stay crisp across pixel grids
            ang_off = (0.5 * step) if n_spokes == 8 else 0.0
            ang_fold = np.abs(((ang + F32(ang_off + 0.5 * step)) % F32(step)) - F32(0.5 * step))
            d_spoke = rad * np.sin(ang_fold) - F32(max(0.56, bar_hw * 0.94))
            # Clip spokes cleanly between inner boss and outer rim
            d_spoke = np.maximum(d_spoke, np.maximum(F32(r_boss) - rad, rad - F32(r + 0.6)))

            # Delicate outer trefoil cusp scallops on high-resolution rose windows
            if r >= 13.0:
                ang_cell = ((ang % F32(step)) - F32(0.5 * step))
                r_cusp = r * 0.86
                cusp_arc_r = r * math.sin(0.5 * step) * 0.78
                d_cusp = np.abs(np.hypot(rad - F32(r_cusp), rad * ang_cell) - F32(cusp_arc_r)) - F32(bar_hw * 0.72)
                d_cusp = np.maximum(d_cusp, np.maximum(F32(r * 0.62) - rad, rad - F32(r + 0.5)))
                d_rose_t = np.minimum(np.minimum(d_boss, d_spoke), d_cusp)
            else:
                d_rose_t = np.minimum(d_boss, d_spoke)

            # Restrict strictly inside rose aperture
            d_rose_t = np.maximum(d_rose_t, rad - F32(r + 0.5))
            d_trac = np.minimum(d_trac, d_rose_t)

        elif ap.kind == "lancet" and ap.half_w >= 11.0 and (ap.base_y - ap.top_y) >= 28.0:
            # Slender Gothic central mullion + graceful Y-tracery bifurcation into twin pointed sub-arches
            # Only on the wide central lancet (side lancets stay open so glass panes shine generously)
            is_central = abs(ap.cx - W * 0.5) < 1.5
            if not is_central:
                continue
            bar_hw = max(0.50, min(1.05, ap.half_w * 0.048))
            d_ap = sd_arch(xs, ys, ap.cx, ap.spring_y, ap.half_w, ap.arch_k, ap.base_y)

            # Central vertical mullion from sill up to sub-arch springing
            sub_hw = ap.half_w * 0.5
            sub_spring = ap.spring_y + max(1.5, ap.half_w * 0.22)
            d_mull = sd_capsule(xs, ys, ap.cx, sub_spring, ap.cx, ap.base_y + 0.5, bar_hw)

            # Twin pointed sub-arch ribs springing from central mullion to outer jambs (Gothic Y-tracery)
            sub_k = max(0.78, ap.arch_k * 0.95)
            d_sub_l = np.abs(sd_arch(xs, ys, ap.cx - sub_hw, sub_spring, sub_hw, sub_k)) - F32(bar_hw * 0.88)
            d_sub_r = np.abs(sd_arch(xs, ys, ap.cx + sub_hw, sub_spring, sub_hw, sub_k)) - F32(bar_hw * 0.88)
            # Only keep the curved upper arch branches above sub_spring
            d_sub_l = np.maximum(d_sub_l, ys - F32(sub_spring + 0.8))
            d_sub_r = np.maximum(d_sub_r, ys - F32(sub_spring + 0.8))

            # Optional tiny oculus quatrefoil ring nestled in the upper head of the Y-tracery
            eye_y = 0.5 * (ap.top_y + arch_apex_y(sub_spring, sub_hw, sub_k))
            eye_r = max(1.5, min(ap.half_w * 0.22, (arch_apex_y(sub_spring, sub_hw, sub_k) - ap.top_y) * 0.34))
            d_lan_t = np.minimum(d_mull, np.minimum(d_sub_l, d_sub_r))
            if eye_r >= 2.2:
                d_eye = np.abs(sd_circle(xs, ys, ap.cx, eye_y, eye_r)) - F32(bar_hw * 0.82)
                d_lan_t = np.minimum(d_lan_t, d_eye)

            # Clip tracery cleanly to interior of this lancet
            d_lan_t = np.maximum(d_lan_t, d_ap - F32(0.6))
            d_trac = np.minimum(d_trac, d_lan_t)

    tracery_mask = cover(d_trac, aa=0.95)
    return tracery_mask, d_trac


def build_chapel(H, W, variant, rng):
    """Bake the exterior StasisArk chapel facade, sky, masks, and garden framing.

    Parameters
    ----------
    H, W : int
        Pixel height (`2 * rows`) and width (`cols`).
    variant : int | str | Palette
        Variant index, name, or Palette instance.
    rng : np.random.Generator
        Deterministic RNG for stone weathering, moss, stars, and grass blades.
    """
    H = max(1, int(H))
    W = max(1, int(W))
    pal = get_palette(variant)
    ys, xs = grid(H, W)
    geom = _plan_geometry(H, W)

    cx = geom["cx"]
    fac_hw = geom["fac_hw"]
    peak_y = geom["gable_peak_y"]
    eave_y = geom["eave_y"]
    sill_y = geom["sill_y"]
    chapel_h = geom["chapel_h"]
    apertures = geom["apertures"]

    # ------------------------------------------------------------------
    # 1. Sky, moon/sun glow, clouds, distant cypresses & low garden wall
    # ------------------------------------------------------------------
    sky_rgb, moon_pos, tree_cov = _build_sky(H, W, xs, ys, geom, pal, rng)

    # ------------------------------------------------------------------
    # 2. Chapel facade silhouette: gable wall, eaves coping, finial cross,
    #    corner buttresses, and protruding stone windowsill
    # ------------------------------------------------------------------
    d_wall = _sd_gable_facade(xs, ys, cx, fac_hw, peak_y, eave_y, H + 4.0)

    # Projecting stepped Gothic corner buttresses flanking left & right walls
    butt_w = max(1.8, fac_hw * 0.115)
    butt_over = max(1.0, fac_hw * 0.045)
    butt_top = eave_y + max(1.2, chapel_h * 0.05)
    dx_abs = np.abs(xs - F32(cx))
    d_butt_upper = sd_box(dx_abs, ys, fac_hw + butt_over * 0.25, 0.5 * (butt_top + H + 4.0),
                          butt_w * 0.55, 0.5 * (H + 4.0 - butt_top), r=0.4)
    mid_setoff = 0.5 * (butt_top + sill_y)
    d_butt_lower = sd_box(dx_abs, ys, fac_hw + butt_over * 0.65, 0.5 * (mid_setoff + H + 4.0),
                          butt_w * 0.65, 0.5 * (H + 4.0 - mid_setoff), r=0.4)
    d_butt = np.minimum(d_butt_upper, d_butt_lower)

    # Sloped roof coping / projecting eave overhang along both gable slopes
    coping_w = max(1.1, min(3.2, chapel_h * 0.036))
    overhang_x = fac_hw + max(1.2, coping_w * 0.9)
    overhang_y = eave_y + (eave_y - peak_y) * ((overhang_x - fac_hw) / max(fac_hw, 1.0))
    d_cop_l = sd_capsule(xs, ys, cx, peak_y, cx - overhang_x, overhang_y, coping_w * 0.65)
    d_cop_r = sd_capsule(xs, ys, cx, peak_y, cx + overhang_x, overhang_y, coping_w * 0.65)
    d_coping = np.minimum(d_cop_l, d_cop_r)

    # Carved Gothic stone finial cross crowning the gable apex
    d_finial = np.full((H, W), 1e6, dtype=F32)
    if chapel_h >= 24.0 and peak_y >= 3.0:
        fin_h = min(peak_y - 0.8, max(2.2, chapel_h * 0.075))
        fin_r = max(0.45, min(0.95, chapel_h * 0.011))
        cross_y = peak_y - fin_h * 0.62
        cross_hw = fin_h * 0.42
        d_fv = sd_capsule(xs, ys, cx, peak_y + 0.6, cx, peak_y - fin_h, fin_r)
        d_fh = sd_capsule(xs, ys, cx - cross_hw, cross_y, cx + cross_hw, cross_y, fin_r * 0.85)
        d_finial = np.minimum(d_fv, d_fh)

    # Protruding weathered stone windowsill ledge spanning the window bay
    sill_hw = min(fac_hw + butt_over * 0.4, fac_hw * 0.94)
    sill_h = max(1.6, min(4.2, chapel_h * 0.048))
    d_sill = sd_box(xs, ys, cx, sill_y + sill_h * 0.35, sill_hw, sill_h * 0.65, r=0.5)

    # Combined solid stone facade silhouette
    d_facade_solid = np.minimum(
        np.minimum(d_wall, d_butt),
        np.minimum(np.minimum(d_coping, d_finial), d_sill),
    )
    solid_cov = cover(d_facade_solid, aa=0.95)

    # ------------------------------------------------------------------
    # 3. Gothic Window Apertures & Tracery
    # ------------------------------------------------------------------
    d_ap_all = np.full((H, W), 1e6, dtype=F32)
    for ap in apertures:
        if ap.kind == "rose":
            d_ap = sd_circle(xs, ys, ap.cx, ap.cy, ap.radius)
        else:
            d_ap = sd_arch(xs, ys, ap.cx, ap.spring_y, ap.half_w, ap.arch_k, ap.base_y)
        d_ap_all = np.minimum(d_ap_all, d_ap)

    raw_window_cov = cover(d_ap_all, aa=0.90) * solid_cov
    tracery_mask, d_trac = _build_tracery(xs, ys, apertures, chapel_h)
    tracery_mask = (tracery_mask * raw_window_cov).astype(F32)
    window_mask = clamp01(raw_window_cov * (F32(1.0) - tracery_mask))

    # Facade stone mask excludes pure glass (includes walls, archivolts, sill, mullions, tracery)
    facade_mask = clamp01(solid_cov * (F32(1.0) - window_mask))

    # Open sky mask: sky above distant trees and outside the chapel silhouette
    sky_mask = clamp01((F32(1.0) - solid_cov) * (F32(1.0) - tree_cov) * cover(ys - F32(sill_y), aa=2.0))

    # ------------------------------------------------------------------
    # 4. Weathered Mossy Ashlar Masonry + Relief Normal Shading
    # ------------------------------------------------------------------
    seed_f = float(rng.integers(0, 10000)) * 0.013
    course_h = max(3.0, min(8.5, chapel_h * 0.082))
    block_w = course_h * 2.15

    # Staggered running-bond ashlar courses
    row_f = (ys - F32(peak_y)) / F32(course_h)
    row_i = np.floor(row_f)
    row_stagger = (row_i % F32(2.0)) * F32(0.5) + (hash2(row_i, F32(3.7), seed_f) - F32(0.5)) * F32(0.18)
    col_f = (xs - F32(cx)) / F32(block_w) + row_stagger
    col_i = np.floor(col_f)

    # Distance to nearest horizontal / vertical mortar joint (in pixels)
    fy = row_f - row_i
    fx = col_f - col_i
    dist_h_joint = np.minimum(fy, F32(1.0) - fy) * F32(course_h)
    dist_v_joint = np.minimum(fx, F32(1.0) - fx) * F32(block_w)
    dist_joint = np.minimum(dist_h_joint, dist_v_joint)
    mortar_w = max(0.45, min(0.95, course_h * 0.12))
    mortar = (F32(1.0) - smoothstep(mortar_w * 0.35, mortar_w * 1.45, dist_joint)).astype(F32)

    # Per-block stone hue/value variation + multi-scale weathered grain
    blk_var = hash2(col_i, row_i, seed_f + 7.1)
    blk_warm = hash2(col_i + F32(17.0), row_i - F32(9.0), seed_f + 2.3)
    grain = _fbm2(xs, ys, max(3.5, course_h * 0.9), seed=seed_f + 31.0)
    fine_grain = _value_noise(xs, ys, max(1.8, course_h * 0.35), seed=seed_f + 53.0)

    # Beveled stone archivolts & projecting hood-mouldings around every window aperture
    bevel_w = max(1.6, min(4.2, chapel_h * 0.044))
    hood_w = max(1.0, bevel_w * 0.55)
    # Inward-sloping reveal (0 at glass edge -> 1 at outer face of bevel)
    bevel_ramp = smoothstep(0.0, bevel_w, d_ap_all)
    # Raised arched hood moulding framing the bevel (cleanly clipped inside roof coping)
    hood_ring = np.exp(-np.square((d_ap_all - F32(bevel_w + hood_w * 0.55)) * F32(1.0 / max(hood_w * 0.65, 0.5))))
    hood_ring *= (F32(1.0) - cover(d_coping - F32(0.4), aa=0.8))
    # Suppress mortar lines cleanly across carved stone archivolts, coping, sill, and tracery
    carved_trim = clamp01(
        (F32(1.0) - smoothstep(bevel_w * 0.8, bevel_w + hood_w * 1.3, d_ap_all))
        + cover(d_coping - F32(0.8), aa=1.0)
        + cover(d_sill - F32(0.8), aa=1.0)
        + tracery_mask
    )
    mortar_eff = mortar * (F32(1.0) - carved_trim * F32(0.85))

    # Build continuous 2D stone relief height field for realistic lighting
    hgt = (
        F32(2.2)
        - mortar_eff * F32(0.55)
        + (blk_var - F32(0.5)) * F32(0.28) * (F32(1.0) - carved_trim)
        + (grain - F32(0.5)) * F32(0.32)
        + (fine_grain - F32(0.5)) * F32(0.14)
        # Bevel slopes deep inward toward the window glass
        - (F32(1.0) - bevel_ramp) * F32(1.65)
        # Projecting hood moulding around each arch/rose
        + hood_ring * F32(0.58)
        # Projecting corner buttresses with stepped set-offs
        + cover(d_butt, aa=1.2) * F32(0.75)
        + cover(d_butt_lower, aa=1.2) * F32(0.45)
        # Projecting sloped roof coping & finial cross
        + cover(d_coping, aa=1.0) * F32(0.85)
        + cover(d_finial, aa=0.9) * F32(0.90)
        # Projecting weathered windowsill shelf
        + cover(d_sill, aa=0.9) * (F32(1.15) - smoothstep(sill_y - 0.5, sill_y + sill_h, ys) * F32(0.45))
        # Rounded stone tracery bars
        + tracery_mask * F32(0.55)
    ).astype(F32)

    nrm = _compute_normals(hgt, strength=1.15)

    # Organic weathered moss clinging to damp crevices, sill, eaves, lower foundation & mortar
    moss_noise = _fbm2(xs, ys, max(4.5, chapel_h * 0.13), seed=seed_f + 77.0)
    near_sill = np.exp(-np.square((ys - F32(sill_y + 1.0)) * F32(1.0 / max(3.5, chapel_h * 0.10))))
    lower_damp = smoothstep(sill_y - chapel_h * 0.18, H, ys)
    under_eave = np.exp(-np.square(d_coping * F32(1.0 / max(3.0, chapel_h * 0.08)))) * (d_wall < F32(0.0))
    spandrel_damp = smoothstep(bevel_w * 0.7, bevel_w * 2.5, d_ap_all) * (F32(1.0) - smoothstep(bevel_w * 2.5, bevel_w * 5.5, d_ap_all))
    moss_bias = F32(0.20) + near_sill * F32(0.42) + lower_damp * F32(0.32) + under_eave * F32(0.24) + mortar_eff * F32(0.28) + spandrel_damp * F32(0.14)
    moss_amt = smoothstep(0.48, 0.82, moss_noise * F32(0.75) + moss_bias * F32(0.65))
    moss_amt = clamp01(moss_amt * (F32(1.0) - tracery_mask * F32(0.75)))

    # Stone base albedo
    block_t = clamp01(F32(0.32) + blk_var * F32(0.42) + (grain - F32(0.5)) * F32(0.28))
    stone_alb = (
        pal.stone_dark[None, None, :] * (F32(1.0) - block_t[..., None])
        + pal.stone_mid[None, None, :] * block_t[..., None]
    )
    # Slight warm/cool stone block nuance
    stone_alb = stone_alb * (F32(0.92) + F32(0.16) * blk_warm[..., None])
    # Lighter dressed stone on carved archivolts, coping, sill, and tracery
    stone_alb = mix(stone_alb, pal.arch_trim[None, None, :], carved_trim[..., None] * F32(0.55))
    stone_alb = mix(stone_alb, pal.sill_col[None, None, :], cover(d_sill, aa=1.0)[..., None] * F32(0.62))
    # Darken recessed mortar grooves
    stone_alb = mix(stone_alb, pal.mortar_col[None, None, :], mortar_eff[..., None] * F32(0.78))
    # Blend lush weathered moss
    stone_alb = mix(stone_alb, pal.moss_col[None, None, :], moss_amt[..., None] * F32(0.76))

    # Lighting on stone masonry: normalized directional moon/sun key + sky dome fill + AO
    # (palettes' stone_* colors are already mood-graded for night/dawn, so modulate cleanly
    # around ~0.55..1.30 rather than squaring dark albedos against dark light colors!)
    lx, ly, lz = 0.48, 0.58, 0.66
    inv_l = 1.0 / math.sqrt(lx * lx + ly * ly + lz * lz)
    L_key = np.array([lx * inv_l, ly * inv_l, lz * inv_l], dtype=F32)
    ndl = np.clip(nrm[..., 0] * L_key[0] + nrm[..., 1] * L_key[1] + nrm[..., 2] * L_key[2], F32(0.0), F32(1.0))
    # Wrap diffuse so shadowed stone faces stay sculpted and readable
    diff_key = np.clip((ndl + F32(0.28)) * F32(1.0 / 1.28), F32(0.0), F32(1.0))
    sky_up = np.clip(F32(0.56) + F32(0.44) * nrm[..., 1], F32(0.24), F32(1.0))

    # Ambient occlusion: darken mortar grooves, deep window bevel recesses, and overhang below sill
    under_sill_shadow = np.exp(-np.square((ys - F32(sill_y + sill_h + 1.0)) * F32(1.0 / max(1.5, sill_h * 0.95))))
    under_sill_shadow *= cover(dx_abs - F32(sill_hw), aa=1.5) * (ys > F32(sill_y + sill_h * 0.4))
    ao = clamp01(
        F32(1.0)
        - mortar_eff * F32(0.46)
        - (F32(1.0) - bevel_ramp) * F32(0.26) * (d_ap_all >= F32(0.0))
        - under_sill_shadow * F32(0.55)
        - smoothstep(sill_y + sill_h, H, ys) * F32(0.32)
    )

    # Normalize key/ambient tint around unit brightness so nocturnal stone stays legible & atmospheric
    moon_norm = pal.moon_col / F32(max(float(pal.moon_col.max()), 0.25))
    sky_norm = pal.sky_hor / F32(max(float(pal.sky_hor.max()), 0.20))
    key_tint = mix(np.ones(3, dtype=F32), moon_norm, 0.45)
    amb_tint = mix(np.ones(3, dtype=F32), sky_norm, 0.35)

    # Lit masonry color (slightly richer lift in nocturnal looks so ashlar & moss clearly read)
    amb_gain = F32(0.52 if not pal.has_moon else 0.56)
    key_gain = F32(0.58 if not pal.has_moon else 0.72)
    stone_rgb = (
        stone_alb
        * (amb_tint[None, None, :] * amb_gain + key_tint[None, None, :] * (diff_key[..., None] * key_gain))
        * (F32(0.55) + F32(0.45) * sky_up[..., None])
        * (F32(0.32) + F32(0.68) * ao[..., None])
    )
    # Crisp moonlit/sunlit rim highlights on roof coping, finial cross, sill lip & archivolt hoods
    sill_top_lip = np.exp(-np.square((ys - F32(sill_y - sill_h * 0.16)) * F32(1.0 / max(0.8, sill_h * 0.34))))
    sill_top_lip *= cover(dx_abs - F32(sill_hw), aa=1.0)
    coping_edge = cover(d_coping, aa=0.95) * np.clip(nrm[..., 1] * F32(0.75) + F32(0.42), F32(0.0), F32(1.0))
    finial_rim = cover(d_finial, aa=0.95) * (F32(0.42) + F32(0.58) * diff_key)
    rim_col = mix(pal.stone_hi, pal.moon_col, 0.32)
    stone_rgb += rim_col[None, None, :] * (
        (sill_top_lip * F32(0.26) + coping_edge * F32(0.28) + finial_rim * F32(0.42) + hood_ring * diff_key * F32(0.24))[..., None]
    )
    # Keep dark recessed interior background behind glass apertures (before glass_rgb is composited)
    stone_rgb *= (F32(1.0) - window_mask[..., None])

    # Composite sky + facade into static_rgb
    static_rgb = sky_rgb * (F32(1.0) - solid_cov[..., None]) + stone_rgb * solid_cov[..., None]
    # Dark interior backing inside apertures (just in case window_mask has soft AA rim)
    static_rgb = static_rgb * (F32(1.0) - window_mask[..., None]) + (pal.lead_col[None, None, :] * F32(0.5)) * window_mask[..., None]

    # ------------------------------------------------------------------
    # 5. Stars in open sky (twinkle metadata + subtle baked baseline)
    # ------------------------------------------------------------------
    stars = _generate_stars(H, W, sky_mask, moon_pos, pal, rng)
    if stars.shape[0] > 0:
        sx_i = np.clip(np.floor(stars[:, 0]).astype(np.int32), 0, W - 1)
        sy_i = np.clip(np.floor(stars[:, 1]).astype(np.int32), 0, H - 1)
        # Bake a delicate steady baseline (~18%) into static_rgb; scene.py twinkles on top
        np.add.at(static_rgb, (sy_i, sx_i), pal.star_col[None, :] * (stars[:, 2:3] * F32(0.18)))

    np.clip(static_rgb, F32(0.0), F32(1.0), out=static_rgb)

    # ------------------------------------------------------------------
    # 6. Vine domain mask (stone surround + mullions + sill + apertures)
    # ------------------------------------------------------------------
    # Exclude thin spire finial and outer sky; keep a clean, connected domain anchored at sill_y
    inner_gable = _sd_gable_facade(xs, ys, cx, max(2.0, fac_hw - 0.8), peak_y + max(0.8, coping_w * 0.5),
                                   eave_y + 0.5, sill_y + max(2.0, H * 0.035))
    vine_domain_mask = ((inner_gable <= F32(0.5)) | (window_mask > F32(0.05)) | (tracery_mask > F32(0.05)))
    vine_domain_mask &= (ys <= F32(min(H - 1.0, sill_y + max(2.2, H * 0.035))))
    # Safety fallback on degenerate tiny sizes
    if not vine_domain_mask.any():
        y0 = max(0, int(H * 0.2))
        y1 = max(y0 + 1, min(H, int(H * 0.85)))
        x0 = max(0, int(W * 0.2))
        x1 = max(x0 + 1, min(W, int(W * 0.8)))
        vine_domain_mask[y0:y1, x0:x1] = True

    # ------------------------------------------------------------------
    # 7. Glass Spill Weights (stone bevels, mullions, sill top, grass tips)
    # ------------------------------------------------------------------
    # Strong on inward-facing stone bevels & archivolts immediately surrounding apertures
    spill_bevel = np.exp(-np.maximum(d_ap_all, F32(0.0)) * F32(1.0 / max(1.8, bevel_w * 1.55))) * solid_cov
    # Subtle warm edge glow on stone mullions / rose tracery bars (keeps tracery darker than glass)
    spill_trac = tracery_mask * F32(0.42)
    # Broad gentle light halo across the stone piers between windows
    spill_wall = np.exp(-np.maximum(d_ap_all, F32(0.0)) * F32(1.0 / max(4.5, chapel_h * 0.16))) * solid_cov * F32(0.34)
    # Warm colored light grazing the top sloped surface of the stone windowsill below the lancets
    win_x_span = np.zeros((H, W), dtype=F32)
    for ap in apertures:
        if ap.kind == "lancet":
            dx_a = np.abs(xs - F32(ap.cx))
            win_x_span = np.maximum(win_x_span, F32(1.0) - smoothstep(ap.half_w * 0.65, ap.half_w * 1.55, dx_a))
    sill_pool = np.exp(-np.square((ys - F32(sill_y + sill_h * 0.05)) * F32(1.0 / max(1.5, sill_h * 1.2)))) * win_x_span
    # Subtle spill onto the upper foreground garden zone right below the windows
    garden_spill = smoothstep(sill_y + 1.0, H - 1.0, ys) * (F32(1.0) - smoothstep(H * 0.96, H + 1.0, ys)) * win_x_span * F32(0.38)

    glass_spill_weights = np.maximum(
        np.maximum(spill_bevel * F32(0.95), spill_trac),
        np.maximum(spill_wall, np.maximum(sill_pool * F32(0.92), garden_spill)),
    )
    # Zero inside glass interior so adding spill_rgb never washes out crisp leaded stained glass
    glass_spill_weights = clamp01(glass_spill_weights * (F32(1.0) - window_mask))

    # ------------------------------------------------------------------
    # 8. Grounded Foreground Garden Framing, Wrought-Iron Lantern & Grass
    # ------------------------------------------------------------------
    fg_mask, fg_rgb, lantern_pos = _build_foreground(H, W, xs, ys, geom, pal, seed_f)
    grass_blades = _generate_grass_blades(H, W, geom, rng)

    return ChapelLayout(
        H=H,
        W=W,
        variant=pal.name,
        static_rgb=static_rgb.astype(F32),
        window_mask=window_mask.astype(F32),
        tracery_mask=tracery_mask.astype(F32),
        facade_mask=facade_mask.astype(F32),
        vine_domain_mask=vine_domain_mask.astype(bool),
        sill_y=float(sill_y),
        glass_spill_weights=glass_spill_weights.astype(F32),
        fg_mask=fg_mask.astype(F32),
        fg_rgb=fg_rgb.astype(F32),
        sky_mask=sky_mask.astype(F32),
        lantern_pos=lantern_pos,
        apertures=apertures,
        stars=stars,
        grass_blades=grass_blades,
    )


def _generate_stars(H, W, sky_mask, moon_pos, pal, rng):
    """Generate deterministic stars (K, 4) float32 [x, y, brightness, phase] strictly in sky_mask."""
    if pal.star_density <= 0.01 or H < 6 or W < 10:
        return np.zeros((0, 4), dtype=F32)
    sky_pts = np.argwhere(sky_mask > F32(0.86))
    if sky_pts.shape[0] == 0:
        return np.zeros((0, 4), dtype=F32)
    # Roughly 1 star per ~42 open sky pixels, scaled by star_density
    target_k = int(round((sky_pts.shape[0] / 42.0) * pal.star_density))
    target_k = max(4, min(target_k, min(140, sky_pts.shape[0] // 2)))
    if target_k <= 0:
        return np.zeros((0, 4), dtype=F32)
    idx = rng.choice(sky_pts.shape[0], size=target_k, replace=False)
    pts = sky_pts[idx]
    sy = pts[:, 0].astype(F32) + F32(0.5)
    sx = pts[:, 1].astype(F32) + F32(0.5)
    # Exclude stars directly on top of the lunar disc
    mx, my = moon_pos
    md = np.hypot(sx - F32(mx), sy - F32(my))
    keep = md > F32(max(3.5, min(H, W) * 0.075))
    sx, sy = sx[keep], sy[keep]
    k = sx.shape[0]
    if k == 0:
        return np.zeros((0, 4), dtype=F32)
    # Power-law magnitude distribution (mostly delicate faint pinpricks, a few brighter stars)
    bright = (np.power(rng.uniform(0.0, 1.0, k), 2.8) * 0.66 + 0.14).astype(F32)
    phase = rng.uniform(0.0, 2.0 * math.pi, k).astype(F32)
    return np.stack([sx, sy, bright, phase], axis=1).astype(F32)


def _build_foreground(H, W, xs, ys, geom, pal, seed_f):
    """Build static foreground garden edge silhouettes + wrought-iron garden lantern post."""
    Hf, Wf = float(H), float(W)
    cx = geom["cx"]
    fac_hw = geom["fac_hw"]
    sill_y = geom["sill_y"]
    chapel_h = geom["chapel_h"]

    # Low garden foreground bank: dips low in center (leaving sill & vine roots clear),
    # rises softly into fern/hedge mounds framing bottom-left and bottom-right corners
    xn = (xs - F32(cx)) / F32(max(Wf * 0.5, 1.0))  # -1..1
    corner_lift = np.power(np.abs(xn), F32(2.2))
    bank_noise = _value_noise(xs, ys * F32(0.5), max(5.0, Wf * 0.08), seed=seed_f + 91.0)
    fine_fol = _value_noise(xs * F32(1.4), ys * F32(0.8), max(2.5, Hf * 0.045), seed=seed_f + 109.0)

    border_base_y = Hf - max(1.8, (Hf - sill_y) * 0.38)
    corner_rise = min(chapel_h * 0.22, (Hf - sill_y) * 0.95)
    bank_top = (
        F32(border_base_y)
        - corner_lift * F32(corner_rise)
        - bank_noise * F32(max(1.5, (Hf - sill_y) * 0.24))
        - fine_fol * F32(max(0.8, (Hf - sill_y) * 0.12))
    )
    # Never obscure the window sill in the central window span
    min_center_y = sill_y + max(1.5, (Hf - sill_y) * 0.25)
    center_guard = F32(1.0) - smoothstep(0.45, 0.95, np.abs(xn))
    bank_top = np.maximum(bank_top, F32(min_center_y) * center_guard + F32(sill_y - chapel_h * 0.10) * (F32(1.0) - center_guard))

    fg_bank = cover(bank_top - ys, aa=1.15)
    # Rim depth shading on foreground garden hedge/moss border
    depth_in = clamp01((ys - bank_top) * F32(1.0 / max(3.5, (Hf - sill_y) * 0.45)))
    fg_rgb = (
        pal.fg_tip[None, None, :] * (F32(1.0) - depth_in[..., None]) * (F32(0.45) + F32(0.55) * fine_fol[..., None])
        + pal.fg_mid[None, None, :] * (depth_in[..., None] * (F32(1.0) - depth_in[..., None]) * F32(1.4))
        + pal.fg_dark[None, None, :] * (depth_in[..., None] * F32(0.85))
    )

    # Subtle layered foreground fern fronds peeking up from bottom-left and bottom-right corners
    fern_cov = np.zeros((H, W), dtype=F32)
    if H >= 36 and W >= 56:
        for side in (-1.0, 1.0):
            for k in range(3):
                base_x = (0.04 + k * 0.045) * Wf if side < 0 else Wf - (0.04 + k * 0.045) * Wf
                base_y = Hf + 1.0
                flen = max(6.0, (Hf - sill_y) * (1.25 - 0.18 * k))
                ang = (-0.55 - 0.22 * k) if side < 0 else (math.pi + 0.55 + 0.22 * k)
                tip_x = base_x + math.cos(ang) * flen * 0.85
                tip_y = base_y - abs(math.sin(ang)) * flen
                # Frond stem + gentle tapered leaflet silhouette
                d_fr, h_fr = sd_segment(xs, ys, base_x, base_y, tip_x, tip_y)
                leaf_w = max(0.8, flen * 0.16) * np.sin(h_fr * F32(math.pi)) * (F32(0.65) + F32(0.35) * np.abs(np.sin(h_fr * F32(15.0))))
                fc = cover(d_fr - leaf_w, aa=0.85)
                fern_cov = np.maximum(fern_cov, fc)

    fg_mask = np.maximum(fg_bank, fern_cov * F32(0.92))
    fg_rgb = mix(fg_rgb, mix(pal.fg_mid, pal.fg_tip, 0.45)[None, None, :], (fern_cov * (F32(1.0) - fg_bank))[..., None])

    # Tiny wrought-iron garden lantern tucked gracefully on the left foreground edge
    lantern_pos = None
    if H >= 34 and W >= 52:
        # Place to the left of the chapel window bay so it balances the upper-right moon
        # and sits cleanly beside the left buttress / garden path
        left_margin = cx - fac_hw
        if left_margin >= 10.0:
            lx = max(6.0, left_margin * 0.62)
        else:
            lx = max(6.0, min(Wf * 0.105, cx - fac_hw * 0.84))
        ly = min(Hf - 6.0, max(sill_y - chapel_h * 0.06, sill_y - 3.5))
        # Ensure lantern stays well clear of any window aperture
        clear_of_win = True
        for ap in geom["apertures"]:
            if abs(lx - ap.cx) < ap.half_w + 3.0 and ly >= ap.top_y - 2.0 and ly <= ap.base_y + 2.0:
                clear_of_win = False
                break
        if not clear_of_win:
            lx = max(4.0, Wf * 0.06)

        lantern_pos = (float(lx), float(ly))
        iron_r = max(0.42, min(0.75, Hf * 0.006))
        # Slender wrought-iron post rising from garden ground slightly left of the hanging lantern
        post_x = max(2.0, lx - max(2.0, Hf * 0.028))
        hook_top_y = ly - max(2.8, Hf * 0.042)
        d_post = sd_capsule(xs, ys, post_x, Hf + 1.0, post_x, hook_top_y + 1.0, iron_r)
        # Curved shepherd's hook arm arching over to hold the lantern
        d_arm1 = sd_capsule(xs, ys, post_x, hook_top_y + 1.0, 0.5 * (post_x + lx), hook_top_y - 0.5, iron_r * 0.85)
        d_arm2 = sd_capsule(xs, ys, 0.5 * (post_x + lx), hook_top_y - 0.5, lx, hook_top_y + 0.8, iron_r * 0.85)
        # Lantern cap (tiny Gothic roof) and base pedestal
        cap_w = max(1.4, Hf * 0.020)
        cage_h = max(1.6, Hf * 0.022)
        d_cap = sd_capsule(xs, ys, lx - cap_w, ly - cage_h * 0.65, lx + cap_w, ly - cage_h * 0.65, iron_r * 0.95)
        d_fin = sd_capsule(xs, ys, lx, ly - cage_h * 0.65, lx, hook_top_y + 0.6, iron_r * 0.65)
        d_base = sd_capsule(xs, ys, lx - cap_w * 0.85, ly + cage_h * 0.72, lx + cap_w * 0.85, ly + cage_h * 0.72, iron_r * 0.85)
        # Thin iron side bars framing the glowing glass pane
        d_bar_l = sd_capsule(xs, ys, lx - cap_w * 0.75, ly - cage_h * 0.6, lx - cap_w * 0.7, ly + cage_h * 0.68, iron_r * 0.55)
        d_bar_r = sd_capsule(xs, ys, lx + cap_w * 0.75, ly - cage_h * 0.6, lx + cap_w * 0.7, ly + cage_h * 0.68, iron_r * 0.55)

        d_iron = np.minimum(
            np.minimum(np.minimum(d_post, d_arm1), np.minimum(d_arm2, d_fin)),
            np.minimum(np.minimum(d_cap, d_base), np.minimum(d_bar_l, d_bar_r)),
        )
        iron_cov = cover(d_iron, aa=0.85)
        iron_col = mix(pal.lead_col, pal.stone_dark, 0.35)
        fg_rgb = fg_rgb * (F32(1.0) - iron_cov[..., None]) + iron_col[None, None, :] * iron_cov[..., None]
        fg_mask = np.maximum(fg_mask, iron_cov)

    np.clip(fg_rgb, F32(0.0), F32(1.0), out=fg_rgb)
    return clamp01(fg_mask), fg_rgb.astype(F32), lantern_pos


def _generate_grass_blades(H, W, geom, rng):
    """Generate (M, 5) float32 foreground swaying grass blades: [x0, y0, height, lean, phase]."""
    if H < 10 or W < 16:
        return np.zeros((0, 5), dtype=F32)
    Hf, Wf = float(H), float(W)
    sill_y = geom["sill_y"]
    cx = geom["cx"]
    m = int(max(14, min(140, round(Wf * 0.58))))
    # Distribute across bottom edge with slight extra clustering near garden corners
    u = (np.arange(m, dtype=F32) + rng.uniform(0.1, 0.9, m).astype(F32)) / F32(m)
    x0 = u * F32(Wf)
    edge_dist = np.abs((x0 - F32(cx)) / F32(max(Wf * 0.5, 1.0)))  # 0 at center, 1 at sides
    edge_boost = np.power(edge_dist, F32(1.7))

    y0 = F32(Hf) - rng.uniform(0.0, max(1.0, (Hf - sill_y) * 0.25), m).astype(F32)
    base_h = max(2.2, (Hf - sill_y) * 0.34)
    extra_h = max(1.5, (Hf - sill_y) * 0.58) * edge_boost
    height = (base_h + extra_h) * rng.uniform(0.65, 1.28, m).astype(F32)
    # Keep central blades below sill so they frame the garden without hiding the vine roots
    center_cap = F32(max(2.0, (Hf - sill_y) * 0.62))
    side_cap = F32(max(3.5, (Hf - sill_y) * 1.15))
    max_h = center_cap + (side_cap - center_cap) * edge_boost
    height = np.minimum(height, max_h)

    # Gentle natural lean slightly outward toward corners + random variation
    lean = (x0 - F32(cx)) / F32(max(Wf * 0.5, 1.0)) * F32(0.28) + rng.uniform(-0.36, 0.36, m).astype(F32)
    phase = rng.uniform(0.0, 2.0 * math.pi, m).astype(F32)
    return np.stack([x0, y0, height, lean, phase], axis=1).astype(F32)


def draw_foreground(buf, spill_rgb, t, layout, palette, wind=0.0):
    """Composite foreground garden border, swaying grass blades, and lantern glow in-place.

    Parameters
    ----------
    buf : np.ndarray (H, W, 3) float32
        Scene frame buffer modified in-place.
    spill_rgb : np.ndarray (H, W, 3) float32
        Live colored light spill from stained glass (sampled by swaying grass tips & foreground).
    t : float
        Elapsed scene time in seconds.
    layout : ChapelLayout
        Baked chapel layout.
    palette : Palette
        Active variant palette.
    wind : float
        Current garden breeze sway in [-1, 1].
    """
    H, W = buf.shape[:2]
    if H <= 0 or W <= 0:
        return
    pal = get_palette(palette)
    # Wrap time in float64 for multi-hour numerical stability (guard non-finite inputs)
    try:
        tf = float(t)
    except (TypeError, ValueError):
        tf = 0.0
    tw = (tf % 6283.185307179586) if math.isfinite(tf) else 0.0
    try:
        wf = float(wind)
    except (TypeError, ValueError):
        wf = 0.0
    wind_f = max(-2.0, min(2.0, wf)) if math.isfinite(wf) else 0.0

    # 1. Static foreground garden border, corner ferns & wrought-iron lantern frame
    fg_m = layout.fg_mask
    if fg_m.shape == (H, W):
        a = fg_m[..., None]
        # Foreground foliage catches subtle colored light from spill_rgb along its silhouette
        fg_lit = layout.fg_rgb
        if spill_rgb is not None and spill_rgb.shape == buf.shape:
            fg_lit = fg_lit + spill_rgb * F32(0.45)
        buf *= (F32(1.0) - a)
        buf += fg_lit * a

    # 2. Vectorized swaying foreground grass blades (sub-pixel AA, < 0.2 ms)
    blades = layout.grass_blades
    if blades is not None and blades.shape[0] > 0:
        x0 = blades[:, 0]         # (M,)
        y0 = blades[:, 1]
        bh = blades[:, 2]
        lean = blades[:, 3]
        ph = blades[:, 4]

        # Organic breeze sway (global gust + individual gentle blade flutter)
        sway = (
            F32(wind_f * 0.42)
            + F32(0.16) * np.sin(F32(tw * 1.35) + ph)
            + F32(0.08) * np.sin(F32(tw * 2.75) + ph * F32(1.63))
        )
        # Sample along each quadratic curved blade (base s=0 -> tip s=1)
        n_steps = max(4, min(14, int(math.ceil(float(bh.max()) * 1.15))))
        s = np.linspace(0.0, 1.0, n_steps, dtype=F32)[None, :]  # (1, S)
        s2 = s * s
        bx = x0[:, None] + (lean[:, None] * s + sway[:, None] * s2) * bh[:, None]
        by = y0[:, None] - s * bh[:, None]

        # Taper opacity softly at blade tip
        alpha = (F32(0.86) - F32(0.40) * s2)  # (1, S)
        # Blade gradient from fg_dark at root -> fg_mid -> fg_tip at sunlit/moonlit tip
        c_base = pal.fg_dark[None, None, :] * (F32(1.0) - s[..., None]) + pal.fg_mid[None, None, :] * s[..., None]
        c_blade = c_base * (F32(1.0) - s2[..., None]) + pal.fg_tip[None, None, :] * s2[..., None]  # (1, S, 3)

        # Horizontal bilinear anti-aliasing across neighboring columns
        xf = np.floor(bx - F32(0.5))
        fx = np.clip((bx - F32(0.5)) - xf, F32(0.0), F32(1.0))
        xi0 = xf.astype(np.int32)
        xi1 = xi0 + 1
        yi = np.floor(by).astype(np.int32)

        valid_y = (yi >= 0) & (yi < H)
        has_spill = (spill_rgb is not None and spill_rgb.shape == buf.shape)

        # Lantern proximity boost for blades near the garden lantern
        lpos = layout.lantern_pos
        lx = F32(lpos[0]) if lpos is not None else F32(-1e5)
        ly = F32(lpos[1]) if lpos is not None else F32(-1e5)
        l_rad_inv = F32(1.0 / max(10.0, min(H, W) * 0.24))

        for xi, w_x in ((xi0, F32(1.0) - fx), (xi1, fx)):
            ok = valid_y & (xi >= 0) & (xi < W) & (w_x > F32(0.05))
            if not ok.any():
                continue
            ii, jj = np.nonzero(ok)
            py = yi[ii, jj]
            px = xi[ii, jj]
            w = (w_x[ii, jj] * alpha[0, jj])[:, None]
            col = c_blade[0, jj].copy()
            if has_spill:
                # Upper half of each blade catches live colored stained-glass spill
                col += spill_rgb[py, px] * (F32(0.30) + F32(0.85) * s2[0, jj])[:, None]
            if lpos is not None:
                ld = np.hypot(px.astype(F32) - lx, py.astype(F32) - ly)
                lg = np.exp(-ld * l_rad_inv) * (F32(0.35) + F32(0.65) * s[0, jj])
                col += pal.lantern_halo[None, :] * (lg[:, None] * F32(0.45))
            buf[py, px] = buf[py, px] * (F32(1.0) - w) + col * w

    # 3. Flickering wrought-iron garden lantern flame + warm amber halo
    if layout.lantern_pos is not None:
        lx, ly = layout.lantern_pos
        # Gentle organic multi-frequency flame flicker (wrapped float64)
        flicker = (
            1.0
            + 0.08 * math.sin(tw * 5.3 + 0.4)
            + 0.05 * math.sin(tw * 11.7 + 1.9)
            + 0.04 * math.sin(tw * 2.1 - 0.7)
        )
        # Subtle sway of the hanging flame in the breeze
        fx_pos = lx + wind_f * 0.35
        fy_pos = ly

        halo_r = max(8.0, min(H, W) * 0.22)
        rad_box = int(math.ceil(halo_r * 1.45))
        x0 = max(0, int(math.floor(fx_pos)) - rad_box)
        x1 = min(W, int(math.ceil(fx_pos)) + rad_box + 1)
        y0 = max(0, int(math.floor(fy_pos)) - rad_box)
        y1 = min(H, int(math.ceil(fy_pos)) + rad_box + 1)
        if x0 < x1 and y0 < y1:
            ly_g, lx_g = np.mgrid[y0:y1, x0:x1].astype(F32)
            dx = lx_g + F32(0.5) - F32(fx_pos)
            dy = ly_g + F32(0.5) - F32(fy_pos)
            d2 = dx * dx + dy * dy
            d = np.sqrt(d2 + F32(1e-6))

            # Warm outer pool on nearby stone, grass & air
            outer = np.exp(-d * F32(1.0 / (halo_r * 0.55))) * F32(0.28 * flicker)
            inner_r = max(1.4, min(H, W) * 0.030)
            inner = np.exp(-d2 * F32(1.0 / (inner_r * inner_r))) * F32(0.68 * flicker)
            # Crisp glowing flame core tucked inside the lantern cage
            core_r = max(0.80, min(H, W) * 0.012)
            core = np.exp(-d2 * F32(1.0 / (core_r * core_r))) * F32(0.95 * flicker)

            patch = buf[y0:y1, x0:x1]
            patch += pal.lantern_halo[None, None, :] * (outer + inner * F32(0.55))[..., None]
            patch += pal.lantern_core[None, None, :] * core[..., None]
            np.clip(patch, F32(0.0), F32(1.65), out=patch)
