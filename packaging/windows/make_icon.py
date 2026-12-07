# SPDX-License-Identifier: AGPL-3.0-or-later
"""Generate StasisKit's multi-resolution Windows .ico badge using numpy + Pillow."""

import math
import os
import sys

import numpy as np
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_OUT = os.path.join(REPO, "packaging", "windows", "build", "StasisKit.ico")


def render_icon(size=512):
    """Render a crisp RGBA icon: midnight viewport badge with StasisKit's luminous star."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = (xx + 0.5) / size * 2.0 - 1.0
    v = (yy + 0.5) / size * 2.0 - 1.0

    # Rounded square SDF (radius 0.30, half-size 0.88)
    rad = 0.30
    bx, by = np.maximum(np.abs(u) - (0.88 - rad), 0.0), np.maximum(np.abs(v) - (0.88 - rad), 0.0)
    sd_box = np.hypot(bx, by) + np.minimum(np.maximum(np.abs(u) - (0.88 - rad), np.abs(v) - (0.88 - rad)), 0.0) - rad
    aa = 2.2 / size
    alpha = np.clip(0.5 - sd_box / aa, 0.0, 1.0)

    r = np.hypot(u, v)
    # Deep hypersleep midnight gradient + soft nebula glow
    bg_dark = np.array([0.025, 0.04, 0.09], np.float32)
    bg_mid = np.array([0.06, 0.11, 0.22], np.float32)
    c1 = np.array([0.54, 0.71, 1.0], np.float32)     # Gemma blue accent
    c2 = np.array([1.0, 0.62, 0.84], np.float32)     # pink accent
    warm = np.array([0.96, 0.98, 1.0], np.float32)

    t_rad = np.clip(1.0 - r * 0.85, 0.0, 1.0) ** 1.4
    col = bg_dark + (bg_mid - bg_dark) * t_rad[..., None]

    # Subtle diagonal aurora wash inside the viewport
    diag = np.clip(0.5 + 0.5 * (u * 0.7 - v * 0.7), 0.0, 1.0)
    wash = np.exp(-((u + 0.15) ** 2 + (v + 0.1) ** 2) * 3.2) * 0.28
    col += (c1 * (1.0 - diag[..., None]) + c2 * diag[..., None]) * wash[..., None]

    # Glowing orbital ring
    ring_d = np.abs(r - 0.54)
    ring_core = np.exp(-(ring_d / 0.018) ** 2) * 0.55
    ring_halo = np.exp(-(ring_d / 0.06) ** 2) * 0.20
    ang = np.arctan2(v, u)
    ring_tint = 0.5 + 0.5 * np.cos(ang - 0.6)
    ring_col = c1 * ring_tint[..., None] + c2 * (1.0 - ring_tint[..., None])
    col += ring_col * (ring_core + ring_halo)[..., None]

    # Central 4-point diamond star (StasisKit ◆ / ✦ emblem)
    star_d = (np.abs(u) ** 0.68 + np.abs(v) ** 0.68) ** (1.0 / 0.68)
    star_fill = np.clip(0.5 - (star_d - 0.42) / (aa * 1.4), 0.0, 1.0)
    star_glow = np.exp(-(star_d / 0.36) ** 1.6) * 0.65
    core = np.exp(-(r / 0.13) ** 2)
    col += c1 * star_glow[..., None]
    star_col = c1 * 0.55 + warm * 0.45 + c2 * (0.25 * diag[..., None])
    col = col * (1.0 - star_fill[..., None]) + np.clip(star_col, 0, 1) * star_fill[..., None]
    col += warm * (core * 0.55)[..., None]

    # Four subtle corner starlight glints
    for sx, sy, sr, sc in [(-0.56, -0.52, 0.055, c1), (0.58, -0.46, 0.042, c2),
                           (0.52, 0.56, 0.048, c1), (-0.48, 0.54, 0.036, c2)]:
        d = np.hypot(u - sx, v - sy)
        col += sc * np.exp(-(d / sr) ** 2)[..., None] * 0.85

    # Crisp luminous inner rim around the rounded square
    rim = np.exp(-((sd_box + 0.045) / 0.022) ** 2) * 0.85
    rim_col = c1 * (1.0 - diag[..., None]) + c2 * diag[..., None]
    col += rim_col * rim[..., None]

    rgba = np.zeros((size, size, 4), np.uint8)
    rgba[..., :3] = np.clip(col * 255.0 + 0.5, 0, 255).astype(np.uint8)
    rgba[..., 3] = np.clip(alpha * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return Image.fromarray(rgba, "RGBA")


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_OUT
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    master = render_icon(512)
    if out.lower().endswith(".png"):
        master.save(out)
    else:
        sizes = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
        master.save(out, format="ICO", sizes=sizes)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
