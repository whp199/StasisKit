# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline check of built-in companions (including Miku) and Advent Santa hats.

  python3 -I tests/companion_check.py
"""
import datetime
import os
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TMP = tempfile.mkdtemp(prefix="stasiskit-companion-")
os.environ["XDG_CONFIG_HOME"] = _TMP        # never touch real config/state
os.environ["XDG_CACHE_HOME"] = _TMP
sys.path.insert(0, REPO)

import numpy as np  # noqa: E402

from stasiskit.canvas import Canvas  # noqa: E402
from stasiskit.companion import Companion, Portrait, draw_portrait, errors, load_all  # noqa: E402
from stasiskit.scenes import SCENES  # noqa: E402
from stasiskit.scenes.cathedral.rosary import mysteries_on  # noqa: E402
from stasiskit.util import advent_bounds, is_advent  # noqa: E402

FAILS = []


def check(ok, what):
    print(f"   {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        FAILS.append(what)


def test_advent_calendar():
    print("== advent calendar")
    # Verified First Sundays of Advent across all 7 weekdays of Christmas Day (2022..2029)
    expected_starts = {
        2022: datetime.date(2022, 11, 27),  # Dec 25 Sun
        2023: datetime.date(2023, 12, 3),   # Dec 25 Mon
        2024: datetime.date(2024, 12, 1),   # Dec 25 Wed
        2025: datetime.date(2025, 11, 30),  # Dec 25 Thu
        2026: datetime.date(2026, 11, 29),  # Dec 25 Fri
        2027: datetime.date(2027, 11, 28),  # Dec 25 Sat
        2028: datetime.date(2028, 12, 3),   # Dec 25 Mon
        2029: datetime.date(2029, 12, 2),   # Dec 25 Tue
    }
    for year, want_start in expected_starts.items():
        start, end = advent_bounds(year)
        check(start == want_start and end == datetime.date(year, 12, 24),
              f"{year} Advent bounds {start}..{end} (want {want_start}..{year}-12-24)")
        check(start.weekday() == 6, f"{year} Advent start is Sunday")
        check(not is_advent(start - datetime.timedelta(days=1)), f"{year} day before Advent is False")
        check(is_advent(start), f"{year} First Sunday of Advent is True")
        check(is_advent(datetime.date(year, 12, 12)), f"{year}-12-12 (Guadalupe) is in Advent")
        check(is_advent(end), f"{year} Christmas Eve is True")
        check(not is_advent(datetime.date(year, 12, 25)), f"{year} Christmas Day is not Advent")
        check(not is_advent(datetime.date(year, 7, 4)), f"{year} midsummer is not Advent")
        # Rosary Sundays of Advent agree with is_advent()
        check(mysteries_on(start) == "Joyful", f"{year} First Sunday of Advent rosary -> Joyful")


def _has_santa_red(rgba):
    """Count opaque festive crimson pixels in the upper hat region of an RGBA portrait."""
    top = rgba[:8]
    return int(np.sum((top[..., 3] > 0.5) & (top[..., 0] > 0.70) & (top[..., 1] < 0.35) & (top[..., 2] < 0.35)))


def test_builtin_companions():
    print("== built-in companions & Advent Santa hats")
    found = load_all()
    check(not errors, f"no load errors ({errors})")
    for cid in ("gemma", "neon", "miku", "claude"):
        check(cid in found, f"built-in companion {cid!r} loaded")

    scene_keys = [sc.key for sc in SCENES]
    core_cats = ("greeting", "boot", "idle", "talk", "timer_set", "timer_off",
                 "timer_warn", "goodnight", "wake", "quit", "mixer", "breathe_start", "breathe_end")

    for cid in ("gemma", "neon", "miku", "claude"):
        comp = Companion(found[cid])
        missing_core = [k for k in core_cats if not comp.has(k)]
        missing_scenes = [k for k in scene_keys if not comp.has(f"scene.{k}")]
        check(not missing_core, f"{cid}: all core dialogue categories present (missing {missing_core})")
        check(not missing_scenes, f"{cid}: all {len(scene_keys)} scene dialogue lists present (missing {missing_scenes})")
        for adv in (False, True):
            w, h = comp.portrait.dimensions(advent=adv)
            check(w > 0 and h > 0 and h % 2 == 0, f"{cid} (advent={adv}): even valid dimensions {w}x{h}")
            for st in ("idle", "blink", "talk", "happy"):
                px = comp.portrait.pixels(st, 0.5, advent=adv)
                check(px.shape == (h, w, 4) and bool(np.isfinite(px).all()),
                      f"{cid} (advent={adv}, {st}): shape {px.shape} finite")
        # Verify Santa hat appears in Advent and is absent outside Advent
        idle_off = comp.portrait.pixels("idle", 0.5, advent=False)
        idle_on = comp.portrait.pixels("idle", 0.5, advent=True)
        red_off = _has_santa_red(idle_off)
        red_on = _has_santa_red(idle_on)
        check(red_on >= 15, f"{cid}: wears crimson Santa hat in Advent ({red_on} hat-red px)")
        check(red_off < 8, f"{cid}: does not wear Santa hat outside Advent ({red_off} top-red px)")

        # Exercise canvas rendering in both modes
        cv = Canvas(80, 24)
        cv.clear((0.05, 0.05, 0.08))
        draw_portrait(cv, comp.portrait, 2, 2, "idle", 0.5, (0.05, 0.05, 0.08))
        check(bool(np.any(cv.ch != " ")), f"{cid}: draw_portrait paints cells onto Canvas")


def test_custom_companion_hat_fallback_and_optout():
    print("== custom companion fallback hat & opt-out")
    base = {
        "kind": "sprite",
        "palette": {"#": "#66aaff"},
        "frames": {"idle": "\n".join(["....########...."] * 14)},
    }
    p_def = Portrait(base)
    px_off = p_def.pixels("idle", 0.0, advent=False)
    px_on = p_def.pixels("idle", 0.0, advent=True)
    check(_has_santa_red(px_off) == 0 and _has_santa_red(px_on) >= 15,
          "custom sprite without advent_frames gets automatic Advent Santa hat")
    check(px_on.shape[:2] == p_def.dimensions(advent=True)[::-1],
          "fallback hat shape matches dimensions(advent=True)")

    p_no = Portrait({**base, "advent_hat": False})
    px_no_on = p_no.pixels("idle", 0.0, advent=True)
    check(px_no_on.shape == px_off.shape and np.array_equal(px_no_on, px_off),
          "advent_hat = false opts out cleanly")

    sp_no = Portrait({"kind": "spark", "size": 20, "advent_hat": False})
    check(sp_no.dimensions(advent=True) == sp_no.dimensions(advent=False),
          "spark portrait respects advent_hat = false")


def main():
    t0 = time.time()
    test_advent_calendar()
    test_builtin_companions()
    test_custom_companion_hat_fallback_and_optout()
    print(f"\ncompanion check: {'all ok' if not FAILS else f'{len(FAILS)} failed'} ({time.time() - t0:.1f}s wall)")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
