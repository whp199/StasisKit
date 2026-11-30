# SPDX-License-Identifier: AGPL-3.0-or-later
"""StasisKit encoder check: no control character in a cell ever reaches the terminal.

  python3 -I tests/encoder_check.py

Text in the cells can come from outside (card text and status lines from the network, user TOML files).  If
an ESC, BEL, CR or C1 code slipped into a cell, the terminal would obey it instead of drawing it: clear the
screen, ring the bell, reset.  The encoder sends such cells as blanks; this checks it for every control code,
in the first frame and in the diffed frames after it, and that ordinary glyphs still go out unchanged.
"""
import os
import re
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TMP = tempfile.mkdtemp(prefix="stasiskit-encoder-")
os.environ["XDG_CONFIG_HOME"] = _TMP        # never touch the real config/state
os.environ["XDG_CACHE_HOME"] = _TMP
sys.path.insert(0, REPO)

from stasiskit.canvas import AnsiEncoder, Canvas  # noqa: E402

OWN = re.compile(r"\x1b\[[0-9;?]*[mHhlJ]")        # the sequences the encoder itself writes
CONTROLS = [chr(c) for c in list(range(0, 32)) + list(range(0x7F, 0xA0))]


def stray(out):
    """Control characters left in the output once the encoder's own sequences are removed."""
    return [hex(ord(c)) for c in OWN.sub("", out) if ord(c) < 32 or 0x7F <= ord(c) <= 0x9F]


def main():
    fails = []
    enc, cv = AnsiEncoder(), Canvas(80, 24)
    for i, c in enumerate(CONTROLS):              # first frame: every control code somewhere on screen
        cv.ch[1 + i // 60, 2 + i % 60] = c
    cv.ch[5, 2:12] = list("ok █▀▄·•─│")
    out = enc.encode(cv)
    if stray(out):
        fails.append(f"first frame sent control characters: {stray(out)[:8]}")
    if "ok █▀▄·•─│" not in OWN.sub("", out):
        fails.append("ordinary glyphs did not go out unchanged")
    for k in range(40):                           # later frames: control codes appear in diffed cells
        cv.ch[10, :] = " "
        cv.ch[10, k] = CONTROLS[k % len(CONTROLS)]
        cv.fg[10, k] = (0.2 + 0.01 * k, 0.5, 0.5)
        out = enc.encode(cv)
        if stray(out):
            fails.append(f"frame {k + 1} sent control characters: {stray(out)[:8]}")
            break
    for f in fails:
        print("FAIL", f)
    print(f"\nencoder check: {'all ok' if not fails else f'{len(fails)} failed'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
