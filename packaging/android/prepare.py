# SPDX-License-Identifier: AGPL-3.0-or-later
"""Prepare the files the Android build needs but the repository does not keep: the font and the launcher icon."""

import os
import shutil
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [REPO, os.path.join(REPO, "packaging", "windows")]
FONT = os.path.join(HERE, "build", "fonts", "Hack-Regular.ttf")
ICON = os.path.join(HERE, "app", "src", "main", "res", "drawable-nodpi", "ic_launcher_foreground.png")
SYSTEM_FONTS = ("/usr/share/fonts/hack/Hack-Regular.ttf", "/usr/share/fonts/TTF/Hack-Regular.ttf",
                "/usr/share/fonts/truetype/hack/Hack-Regular.ttf")


def font():
    import fetch_font
    os.makedirs(os.path.dirname(FONT), exist_ok=True)
    if not os.path.isfile(FONT):
        src = next((p for p in (fetch_font.FONT_PATH, *SYSTEM_FONTS) if os.path.isfile(p)), None)
        if src is None:                       # not installed here: fetch it as the Windows build does
            fetch_font.main()
            src = fetch_font.FONT_PATH
        shutil.copyfile(src, FONT)
    fetch_font._verify_font(FONT)
    print(f"font: {FONT}")


def icon(size=432):
    """The Windows badge's star and ring, without its frame: Android cuts the icon to the launcher's own shape."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u, v = (xx + 0.5) / size * 2 - 1, (yy + 0.5) / size * 2 - 1
    r = np.hypot(u, v)
    c1, c2 = np.array([0.54, 0.71, 1.0]), np.array([1.0, 0.62, 0.84])
    dark, mid = np.array([0.027, 0.047, 0.094]), np.array([0.06, 0.11, 0.22])
    diag = np.clip(0.5 + 0.7 * (u - v) * 0.8, 0, 1)[..., None]
    tint = c1 * (1 - diag) + c2 * diag
    col = dark + (mid - dark) * (np.clip(1 - r * 1.1, 0, 1) ** 1.4)[..., None]
    col = col + tint * (np.exp(-(((u + 0.1) ** 2 + (v + 0.07) ** 2) * 6)) * 0.28)[..., None]
    ring = np.abs(r - 0.47)
    col += tint * (np.exp(-(ring / 0.016) ** 2) * 0.6 + np.exp(-(ring / 0.055) ** 2) * 0.22)[..., None]
    star = (np.abs(u) ** 0.68 + np.abs(v) ** 0.68) ** (1 / 0.68)
    fill = np.clip(0.5 - (star - 0.38) * size / 4, 0, 1)[..., None]
    col += c1 * (np.exp(-(star / 0.32) ** 1.6) * 0.65)[..., None]
    col = col * (1 - fill) + np.clip(c1 * 0.55 + 0.44 + c2 * 0.25 * diag, 0, 1) * fill
    col += (np.exp(-(r / 0.11) ** 2) * 0.55)[..., None]
    for x, y, s, c in ((-0.40, -0.36, 0.045, c1), (0.42, -0.33, 0.035, c2), (0.36, 0.41, 0.04, c1), (-0.34, 0.39, 0.03, c2)):
        col += c * (np.exp(-(np.hypot(u - x, v - y) / s) ** 2) * 0.85)[..., None]
    os.makedirs(os.path.dirname(ICON), exist_ok=True)
    Image.fromarray((np.clip(col, 0, 1) * 255 + 0.5).astype(np.uint8), "RGB").save(ICON, optimize=True)
    print(f"icon: {ICON}")


if __name__ == "__main__":
    font()
    icon()
