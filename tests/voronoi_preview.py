# SPDX-License-Identifier: AGPL-3.0-or-later
"""Development previews for the VORONOI VINES view (no audio, never touches your config).

  python3 -I tests/voronoi_preview.py scene [--variants all|name,name] [--size 160x48]
                                            [--at 12] [--times 4,12,26]
                                            [--modes blocks,ascii] [--seed 7] [--sheet] [--out DIR]

Renders VoronoiVines at deterministic timestamps and variants through the real Canvas
and `save_png(..., font_size=16, gain=1.0)`, reporting first-frame bake time and steady-state
update + render frame times (ms/frame) over the final simulated second.
"""

import argparse
import os
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault("XDG_CONFIG_HOME", tempfile.mkdtemp(prefix="stasiskit-voronoi-preview-"))


def _render_at(sc, cv, target_t, dt=1.0 / 24.0):
    """Advance scene smoothly from its current `sc.t` to `target_t` and time the last second."""
    steps = max(1, int(round(max(0.0, target_t - sc.t) / dt)))
    n_timed = 0
    spent = 0.0
    for i in range(steps):
        t0 = time.perf_counter()
        sc.update(dt)
        if i >= steps - 24:
            sc.render(cv, "blocks" if i % 2 == 0 else "ascii")
            spent += time.perf_counter() - t0
            n_timed += 1
    return spent / max(1, n_timed)


def cmd_scene(a):
    import numpy as np
    from stasiskit.canvas import Canvas, save_png
    from stasiskit.scenes.voronoi import VoronoiVines

    os.makedirs(a.out, exist_ok=True)
    w, h = (int(v) for v in a.size.lower().split("x"))
    names = list(VoronoiVines.variants) if a.variants == "all" else [v.strip() for v in a.variants.split(",")]
    modes = [m.strip() for m in a.modes.split(",") if m.strip()]
    times = [float(x) for x in a.times.split(",")] if a.times else [float(a.at)]
    times = sorted(times)
    written = []

    for name in names:
        sc = VoronoiVines(None, seed=a.seed)
        sc.set_variant(name)
        cv = Canvas(w, h)
        t0 = time.perf_counter()
        sc.ensure_size(w, h)
        if hasattr(sc, "prepare"):
            sc.prepare()
        sc.update(1.0 / 24.0)
        sc.render(cv, modes[0])
        first_ms = (time.perf_counter() - t0) * 1000.0

        for target_t in times:
            per_s = _render_at(sc, cv, target_t)
            for mode in modes:
                sc.render(cv, mode)
                assert np.isfinite(cv.fg).all() and np.isfinite(cv.bg).all(), (
                    f"non-finite colours in {name} {mode} at t={target_t}"
                )
                tag = name.replace(" ", "-")
                ts = f"_t{int(round(target_t))}s" if len(times) > 1 else ""
                p = os.path.join(a.out, f"voronoi_{tag}_{mode}_{w}x{h}{ts}.png")
                save_png(cv, p, font_size=16, gain=1.0)
                written.append((f"{name}{ts}", mode, p))
                print(
                    f"{name:>14} t={target_t:4.1f}s {mode:6s} {w}x{h}: "
                    f"first {first_ms:6.1f} ms, steady {per_s * 1000:5.2f} ms/frame   {p}"
                )

    if a.sheet and written:
        from PIL import Image
        rows = {}
        for row_key, mode, p in written:
            rows.setdefault(row_key, []).append(Image.open(p).convert("RGB"))
        tw = max(sum(im.width for im in r) + 8 * (len(r) - 1) for r in rows.values())
        th = sum(max(im.height for im in r) for r in rows.values()) + 8 * (len(rows) - 1)
        sheet = Image.new("RGB", (tw, th), (40, 44, 54))
        y = 0
        for r in rows.values():
            x = 0
            for im in r:
                sheet.paste(im, (x, y))
                x += im.width + 8
            y += max(im.height for im in r) + 8
        k = min(1.0, 2200.0 / max(1, sheet.width))
        if k < 1.0:
            sheet = sheet.resize((int(sheet.width * k), int(sheet.height * k)), Image.LANCZOS)
        p = os.path.join(a.out, f"voronoi_sheet_{w}x{h}.png")
        sheet.save(p)
        print(f"sheet: {p}")


def main():
    p = argparse.ArgumentParser(description="Render deterministic previews of VoronoiVines.")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("scene")
    c.add_argument("--variants", default="all", help="all or comma-separated variant names")
    c.add_argument("--size", default="160x48", help="canvas size in cells (e.g. 160x48, 72x76)")
    c.add_argument("--at", type=float, default=12.0, help="snapshot time in seconds")
    c.add_argument("--times", default="", help="comma-separated growth timestamps, e.g. 4,12,26")
    c.add_argument("--modes", default="blocks,ascii", help="comma-separated modes")
    c.add_argument("--seed", type=int, default=7)
    c.add_argument("--sheet", action="store_true", help="also write a contact sheet PNG")
    c.add_argument("--out", default=os.path.join(tempfile.gettempdir(), "voronoi-preview"))
    a = p.parse_args()
    cmd_scene(a)


if __name__ == "__main__":
    main()
