# SPDX-License-Identifier: AGPL-3.0-or-later
"""Native Windows GUI window + pixel-crisp Canvas cell renderer.

`GlyphAtlas` and `CellRenderer` are pure numpy + Pillow (cross-platform and
testable offline on Linux/macOS/Windows). `Win32Window` wraps a Win32 GDI
window via ctypes so double-clicking StasisKit.exe opens straight into a
resizable, dark-mode, DPI-aware window with zero console flicker, bundled
monospace font coverage, F11 fullscreen, and Ctrl+/- zoom.
"""

import ctypes
import math
import os
import struct
import sys
import time

import numpy as np

from .term import win_vk_to_key

MIN_CELL_W = 6
MAX_CELL_W = 20
DEFAULT_CELL_W = 9


# =============================================================================
# Font discovery & cmap inspection
# =============================================================================
def ttf_codepoints(path):
    """Set of Unicode code points present in a TrueType/OpenType font's cmap."""
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return set()
    if len(data) < 12:
        return set()
    # TrueType Collection (ttcf): inspect the first face
    offset = 0
    if data[:4] == b"ttcf":
        if len(data) < 16:
            return set()
        offset = struct.unpack(">I", data[12:16])[0]
        if offset + 12 > len(data):
            return set()
    ntables = struct.unpack(">H", data[offset + 4:offset + 6])[0]
    cmap_off = None
    for i in range(ntables):
        rec = offset + 12 + i * 16
        if rec + 16 > len(data):
            break
        if data[rec:rec + 4] == b"cmap":
            cmap_off = struct.unpack(">I", data[rec + 8:rec + 12])[0]
            break
    if cmap_off is None or cmap_off + 4 > len(data):
        return set()
    nsub = struct.unpack(">H", data[cmap_off + 2:cmap_off + 4])[0]
    cps = set()
    for i in range(nsub):
        rec = cmap_off + 4 + i * 8
        if rec + 8 > len(data):
            break
        _, _, sub_off = struct.unpack(">HHI", data[rec:rec + 8])
        st = cmap_off + sub_off
        if st + 2 > len(data):
            continue
        fmt = struct.unpack(">H", data[st:st + 2])[0]
        if fmt == 4 and st + 14 <= len(data):
            seg2 = struct.unpack(">H", data[st + 6:st + 8])[0]
            seg = seg2 // 2
            end_pos = st + 14
            start_pos = end_pos + seg2 + 2
            if start_pos + seg2 <= len(data):
                ends = struct.unpack(f">{seg}H", data[end_pos:end_pos + seg2])
                starts = struct.unpack(f">{seg}H", data[start_pos:start_pos + seg2])
                for a, b in zip(starts, ends):
                    if a != 0xFFFF and a <= b:
                        cps.update(range(a, b + 1))
        elif fmt == 12 and st + 16 <= len(data):
            ng = struct.unpack(">I", data[st + 12:st + 16])[0]
            pos = st + 16
            for _ in range(min(ng, (len(data) - pos) // 12)):
                a, b, _ = struct.unpack(">III", data[pos:pos + 12])
                if a <= b <= 0x10FFFF:
                    cps.update(range(a, b + 1))
                pos += 12
    return cps


def find_font_paths():
    """Return (primary_paths, fallback_paths) of existing monospace and symbol fonts."""
    pkg_fonts = os.path.join(os.path.dirname(__file__), "fonts")
    win_fonts = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    user_win_fonts = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "Windows", "Fonts")

    primary_candidates = [
        os.path.join(pkg_fonts, "Hack-Regular.ttf"),
        os.path.join(pkg_fonts, "NotoSansMono-Regular.ttf"),
        os.path.join(pkg_fonts, "DejaVuSansMono.ttf"),
        os.path.join(user_win_fonts, "CascadiaMono.ttf"),
        os.path.join(win_fonts, "CascadiaMono.ttf"),
        os.path.join(win_fonts, "consola.ttf"),
        os.path.join(win_fonts, "DejaVuSansMono.ttf"),
        os.path.join(win_fonts, "lucon.ttf"),
        "/usr/share/fonts/hack/Hack-Regular.ttf",
        "/usr/share/fonts/noto/NotoSansMono-Regular.ttf",
        "/usr/share/fonts/TTF/Hack-Regular.ttf",
        "/usr/share/fonts/truetype/hack/Hack-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/dejavu/DejaVuSansMono.ttf",
    ]
    fallback_candidates = [
        os.path.join(pkg_fonts, "NotoSansSymbols2-Regular.ttf"),
        os.path.join(pkg_fonts, "NotoSansSymbols-Regular.ttf"),
        os.path.join(win_fonts, "seguisym.ttf"),
        "/usr/share/fonts/noto/NotoSansSymbols2-Regular.ttf",
        "/usr/share/fonts/noto/NotoSansSymbols-Regular.ttf",
    ]
    primary = [p for p in primary_candidates if p and os.path.isfile(p)]
    fallback = [p for p in fallback_candidates if p and os.path.isfile(p)]
    return primary, fallback


# =============================================================================
# Procedural pixel-exact masks (blocks, box drawing, diagonals, UI symbols)
# =============================================================================
def _supersample(cw, ch, fn, ss=4):
    """Evaluate coverage function fn(nx, ny) on normalized cell coords [0, 1] x [0, 1] with ss x ss AA."""
    H, W = ch * ss, cw * ss
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx = (xx + 0.5) / W
    ny = (yy + 0.5) / H
    cov = np.clip(fn(nx, ny), 0.0, 1.0)
    mean = cov.reshape(ch, ss, cw, ss).mean(axis=(1, 3))
    return np.clip(mean * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _block_mask(c, cw, ch):
    """Exact pixel mask for Unicode Block Elements and diagonal corner triangles, or None."""
    if c == " ":
        return np.zeros((ch, cw), np.uint8)
    if c == "█":
        return np.full((ch, cw), 255, np.uint8)
    if c == "▀":
        m = np.zeros((ch, cw), np.uint8)
        m[:ch // 2, :] = 255
        return m
    if c == "▄":
        m = np.zeros((ch, cw), np.uint8)
        m[ch // 2:, :] = 255
        return m
    if c == "▐":
        m = np.zeros((ch, cw), np.uint8)
        m[:, cw // 2:] = 255
        return m
    if c == "▔":
        m = np.zeros((ch, cw), np.uint8)
        m[:max(1, round(ch / 8)), :] = 255
        return m
    o = ord(c)
    if 0x2581 <= o <= 0x2587:            # ▁..▇ lower 1/8..7/8
        k = o - 0x2580
        m = np.zeros((ch, cw), np.uint8)
        rows = max(1, round(ch * k / 8))
        m[ch - rows:, :] = 255
        return m
    if 0x2589 <= o <= 0x258F:            # ▉..▏ left 7/8..1/8
        k = 0x2590 - o
        m = np.zeros((ch, cw), np.uint8)
        cols = max(1, round(cw * k / 8))
        m[:, :cols] = 255
        return m
    if c == "◢":
        return _supersample(cw, ch, lambda x, y: (x + y >= 1.0).astype(np.float32))
    if c == "◣":
        return _supersample(cw, ch, lambda x, y: (y >= x).astype(np.float32))
    if c == "◤":
        return _supersample(cw, ch, lambda x, y: (x + y <= 1.0).astype(np.float32))
    if c == "◥":
        return _supersample(cw, ch, lambda x, y: (x >= y).astype(np.float32))
    return None


# Box-drawing arm weights: (left, right, up, down) where 0=none, 1=light, 2=heavy
_BOX_ARMS = {
    "─": (1, 1, 0, 0), "━": (2, 2, 0, 0),
    "│": (0, 0, 1, 1), "┃": (0, 0, 2, 2),
    "┌": (0, 1, 0, 1), "┐": (1, 0, 0, 1),
    "└": (0, 1, 1, 0), "┘": (1, 0, 1, 0),
    "┏": (0, 2, 0, 2), "┓": (2, 0, 0, 2),
    "┗": (0, 2, 2, 0), "┛": (2, 0, 2, 0),
    "├": (0, 1, 1, 1), "┤": (1, 0, 1, 1),
    "┬": (1, 1, 0, 1), "┴": (1, 1, 1, 0),
    "┼": (1, 1, 1, 1),
}


def _box_mask(c, cw, ch):
    """Seamless edge-to-edge box-drawing masks so rounded/square panels never show cell gaps."""
    t1 = max(1, round(cw / 9.0))
    t2 = max(t1 + 1, round(cw / 4.5))
    cx = (cw - t1) // 2
    cy = (ch - t1) // 2

    if c in _BOX_ARMS:
        l, r, u, d = _BOX_ARMS[c]
        m = np.zeros((ch, cw), np.uint8)
        ht = t2 if max(l, r) == 2 else t1
        vt = t2 if max(u, d) == 2 else t1
        hx = (cw - vt) // 2
        hy = (ch - ht) // 2
        if l:
            m[hy:hy + ht, :hx + vt] = 255
        if r:
            m[hy:hy + ht, hx:] = 255
        if u:
            m[:hy + ht, hx:hx + vt] = 255
        if d:
            m[hy:, hx:hx + vt] = 255
        return m

    if c == "╌":
        m = np.zeros((ch, cw), np.uint8)
        m[cy:cy + t1, :max(1, cw // 3)] = 255
        m[cy:cy + t1, cw // 2:cw // 2 + max(1, cw // 3)] = 255
        return m
    if c == "╎":
        m = np.zeros((ch, cw), np.uint8)
        m[:max(1, ch // 3), cx:cx + t1] = 255
        m[ch // 2:ch // 2 + max(1, ch // 3), cx:cx + t1] = 255
        return m

    if c in ("═", "║", "╔", "╗", "╚", "╝"):
        m = np.zeros((ch, cw), np.uint8)
        gap = max(1, t1)
        x1, x2 = max(0, cx - gap), min(cw - t1, cx + gap)
        y1, y2 = max(0, cy - gap), min(ch - t1, cy + gap)
        if c == "═":
            m[y1:y1 + t1, :] = 255
            m[y2:y2 + t1, :] = 255
        elif c == "║":
            m[:, x1:x1 + t1] = 255
            m[:, x2:x2 + t1] = 255
        elif c == "╔":
            m[y1:y1 + t1, x1:] = 255
            m[y1:, x1:x1 + t1] = 255
            m[y2:y2 + t1, x2:] = 255
            m[y2:, x2:x2 + t1] = 255
        elif c == "╗":
            m[y1:y1 + t1, :x2 + t1] = 255
            m[y1:, x2:x2 + t1] = 255
            m[y2:y2 + t1, :x1 + t1] = 255
            m[y2:, x1:x1 + t1] = 255
        elif c == "╚":
            m[y2:y2 + t1, x1:] = 255
            m[:y2 + t1, x1:x1 + t1] = 255
            m[y1:y1 + t1, x2:] = 255
            m[:y1 + t1, x2:x2 + t1] = 255
        elif c == "╝":
            m[y2:y2 + t1, :x2 + t1] = 255
            m[:y2 + t1, x2:x2 + t1] = 255
            m[y1:y1 + t1, :x1 + t1] = 255
            m[:y1 + t1, x1:x1 + t1] = 255
        return m

    if c in ("╭", "╮", "╯", "╰"):
        # Smooth quarter-circle corner connecting cleanly to adjacent ─ and │ strokes
        xmid = (cx + t1 * 0.5) / cw
        ymid = (cy + t1 * 0.5) / ch
        half_w = max(0.55, t1 * 0.55) / cw
        rad_x = 0.5
        rad_y = rad_x * (cw / ch)

        def corner(nx, ny):
            if c == "╭":
                arc_x, arc_y = xmid + rad_x, ymid + rad_y
                in_q = (nx <= arc_x) & (ny <= arc_y)
                arm_h = (nx >= arc_x) & (np.abs(ny - ymid) <= half_w * (cw / ch))
                arm_v = (ny >= arc_y) & (np.abs(nx - xmid) <= half_w)
            elif c == "╮":
                arc_x, arc_y = xmid - rad_x, ymid + rad_y
                in_q = (nx >= arc_x) & (ny <= arc_y)
                arm_h = (nx <= arc_x) & (np.abs(ny - ymid) <= half_w * (cw / ch))
                arm_v = (ny >= arc_y) & (np.abs(nx - xmid) <= half_w)
            elif c == "╰":
                arc_x, arc_y = xmid + rad_x, ymid - rad_y
                in_q = (nx <= arc_x) & (ny >= arc_y)
                arm_h = (nx >= arc_x) & (np.abs(ny - ymid) <= half_w * (cw / ch))
                arm_v = (ny <= arc_y) & (np.abs(nx - xmid) <= half_w)
            else:  # ╯
                arc_x, arc_y = xmid - rad_x, ymid - rad_y
                in_q = (nx >= arc_x) & (ny >= arc_y)
                arm_h = (nx <= arc_x) & (np.abs(ny - ymid) <= half_w * (cw / ch))
                arm_v = (ny <= arc_y) & (np.abs(nx - xmid) <= half_w)
            dx = (nx - arc_x)
            dy = (ny - arc_y) * (ch / cw)
            dist = np.abs(np.hypot(dx, dy) - rad_x)
            on_arc = in_q & (dist <= half_w)
            return (on_arc | arm_h | arm_v).astype(np.float32)

        return _supersample(cw, ch, corner)

    if c in ("╱", "╲", "╳"):
        hw = max(0.6, t1 * 0.65) / math.hypot(cw, ch)

        def diag(nx, ny):
            d1 = np.abs(nx + ny - 1.0) / math.sqrt(2.0)
            d2 = np.abs(nx - ny) / math.sqrt(2.0)
            if c == "╱":
                return (d1 <= hw * 1.4).astype(np.float32)
            if c == "╲":
                return (d2 <= hw * 1.4).astype(np.float32)
            return ((d1 <= hw * 1.4) | (d2 <= hw * 1.4)).astype(np.float32)

        return _supersample(cw, ch, diag)

    return None


def _symbol_mask(c, cw, ch):
    """Antialiased procedural vector glyphs for UI symbols missing from standard monospace fonts."""
    ar = ch / float(cw)  # ~2.0

    def norm(nx, ny):
        # Aspect-corrected coords centred in the cell, radius 1 = half cell width
        return (nx - 0.5) * 2.0, (ny - 0.5) * 2.0 * ar

    if c == "⏾":  # sleep crescent moon
        def fn(nx, ny):
            x, y = norm(nx, ny)
            outer = np.hypot(x, y) <= 0.80
            inner = np.hypot(x - 0.34, y + 0.14) <= 0.66
            return (outer & ~inner).astype(np.float32)
        return _supersample(cw, ch, fn)

    if c == "⟳":  # clockwise circular arrow
        def fn(nx, ny):
            x, y = norm(nx, ny)
            r = np.hypot(x, y)
            ang = np.arctan2(y, x)
            ring = (np.abs(r - 0.62) <= 0.16) & ~((ang > -0.75) & (ang < 0.25))
            # Crisp clockwise arrowhead pointing down-right at ~-45 deg (0.44, -0.44)
            u = (x - 0.50) * 0.707 + (y + 0.44) * 0.707
            v = -(x - 0.50) * 0.707 + (y + 0.44) * 0.707
            head = (u >= -0.34) & (u <= 0.26) & (np.abs(v) <= (0.26 - u) * 0.72)
            return (ring | head).astype(np.float32)
        return _supersample(cw, ch, fn)

    if c == "✦":  # four-pointed star
        def fn(nx, ny):
            x, y = norm(nx, ny)
            return ((np.abs(x) ** 0.65 + np.abs(y) ** 0.65) <= 0.88).astype(np.float32)
        return _supersample(cw, ch, fn)

    if c == "✗":  # crisp ballot cross
        def fn(nx, ny):
            x, y = norm(nx, ny)
            box = (np.abs(x) <= 0.68) & (np.abs(y) <= 0.68)
            s1 = np.abs(x - y) <= 0.19
            s2 = np.abs(x + y) <= 0.19
            return (box & (s1 | s2)).astype(np.float32)
        return _supersample(cw, ch, fn)

    if c == "♥":  # heart
        def fn(nx, ny):
            x, y = norm(nx, ny)
            sx, sy = x / 0.78, -(y + 0.08) / 0.78
            v = (sx * sx + sy * sy - 1.0) ** 3 - (sx * sx) * (sy ** 3)
            return (v <= 0.0).astype(np.float32)
        return _supersample(cw, ch, fn)

    if c == "◆":
        def fn(nx, ny):
            x, y = norm(nx, ny)
            return ((np.abs(x) + np.abs(y)) <= 0.76).astype(np.float32)
        return _supersample(cw, ch, fn)

    if c == "●":
        def fn(nx, ny):
            x, y = norm(nx, ny)
            return (np.hypot(x, y) <= 0.72).astype(np.float32)
        return _supersample(cw, ch, fn)

    if c in ("▲", "▼", "◀", "▶", "◂", "▸"):
        s = 0.56 if c in ("◂", "▸") else 0.76

        def fn(nx, ny):
            x, y = norm(nx, ny)
            if c == "▲":
                return ((y <= s * 0.7) & (y >= -s * 0.8) & (np.abs(x) <= (y + s * 0.8) * 0.62)).astype(np.float32)
            if c == "▼":
                return ((y >= -s * 0.7) & (y <= s * 0.8) & (np.abs(x) <= (s * 0.8 - y) * 0.62)).astype(np.float32)
            if c in ("◀", "◂"):
                return ((x <= s * 0.75) & (x >= -s * 0.8) & (np.abs(y) <= (x + s * 0.8) * 0.65)).astype(np.float32)
            return ((x >= -s * 0.75) & (x <= s * 0.8) & (np.abs(y) <= (s * 0.8 - x) * 0.65)).astype(np.float32)
        return _supersample(cw, ch, fn)

    return None


# =============================================================================
# GlyphAtlas & CellRenderer
# =============================================================================
class GlyphAtlas:
    """Lazily rasterized monochrome glyph cache of exact (ch, cw) uint8 coverage masks."""

    def __init__(self, cw=DEFAULT_CELL_W, ch=None):
        self.cw = max(MIN_CELL_W, min(MAX_CELL_W, int(cw)))
        self.ch = int(ch) if ch is not None else self.cw * 2
        self._fonts = []       # list of (PIL ImageFont, set[int] codepoints or None)
        self._load_fonts()
        self._ids = {}
        self._cap = 256
        self._count = 0
        self.masks = np.zeros((self._cap, self.ch, self.cw), np.uint8)
        self.get_id(" ")       # id 0 is always blank space

    def _fit_font(self, path):
        from PIL import ImageFont
        # Start from proportional guess and fit so 'M' fits inside cell width without clipping
        sz = max(8, int(round(self.cw * 1.65)))
        font = ImageFont.truetype(path, sz)
        while sz > 7 and font.getlength("M") > self.cw * 0.98:
            sz -= 1
            font = ImageFont.truetype(path, sz)
        while sz < self.ch and font.getlength("M") <= self.cw * 0.86:
            nxt = ImageFont.truetype(path, sz + 1)
            if nxt.getlength("M") > self.cw * 0.98:
                break
            sz += 1
            font = nxt
        return font, sz

    def _load_fonts(self):
        from PIL import ImageFont
        primary, fallback = find_font_paths()
        primary_sz = max(8, int(round(self.cw * 1.55)))
        if primary:
            try:
                font, primary_sz = self._fit_font(primary[0])
                self._fonts.append((font, ttf_codepoints(primary[0])))
            except Exception:
                pass
        for path in fallback[:2]:
            try:
                font = ImageFont.truetype(path, max(8, int(round(primary_sz * 0.95))))
                self._fonts.append((font, ttf_codepoints(path)))
            except Exception:
                pass
        if not self._fonts:
            self._fonts.append((ImageFont.load_default(), None))
        # Compute shared vertical baseline offset from primary font metrics
        try:
            ascent, descent = self._fonts[0][0].getmetrics()
            self._base_y = (self.ch - (ascent + descent)) // 2
        except Exception:
            self._base_y = 0

    def _pick_font(self, c):
        cp = ord(c)
        for font, cps in self._fonts:
            if cps is None or cp in cps:
                return font, True
        return self._fonts[0][0], False

    def _rasterize(self, c):
        # 1. Exact pixel-crisp block elements, diagonals, and box drawing
        m = _block_mask(c, self.cw, self.ch)
        if m is not None:
            return m
        m = _box_mask(c, self.cw, self.ch)
        if m is not None:
            return m

        # 2. Check loaded fonts; use procedural vector glyph if missing from all fonts
        font, covered = self._pick_font(c)
        if not covered:
            m = _symbol_mask(c, self.cw, self.ch)
            if m is not None:
                return m

        # 3. Rasterize via Pillow into exact (cw, ch) mask
        from PIL import Image, ImageDraw
        im = Image.new("L", (self.cw, self.ch), 0)
        dr = ImageDraw.Draw(im)
        try:
            bbox = font.getbbox(c)
        except Exception:
            bbox = None
        if bbox is not None:
            gw = bbox[2] - bbox[0]
            gh = bbox[3] - bbox[1]
            # Center horizontally if the glyph is slightly wider/narrower than the cell
            if gw > self.cw:
                x = (self.cw - gw) // 2 - bbox[0]
            else:
                adv = font.getlength(c)
                x = round((self.cw - adv) * 0.5)
            y = self._base_y
            # For fallback symbol fonts whose metrics differ from primary monospace, vertically center
            if font is not self._fonts[0][0]:
                y = (self.ch - gh) // 2 - bbox[1]
        else:
            x, y = 0, self._base_y
        dr.text((x, y), c, fill=255, font=font)
        return np.asarray(im, dtype=np.uint8)

    def get_id(self, c):
        gid = self._ids.get(c)
        if gid is not None:
            return gid
        if self._count >= self._cap:
            new_cap = self._cap * 2
            grown = np.zeros((new_cap, self.ch, self.cw), np.uint8)
            grown[:self._cap] = self.masks
            self.masks = grown
            self._cap = new_cap
        gid = self._count
        self._count += 1
        self.masks[gid] = self._rasterize(c)
        self._ids[c] = gid
        return gid


class CellRenderer:
    """Diffing Canvas -> 32-bit BGRA framebuffer renderer."""

    def __init__(self, cw=DEFAULT_CELL_W):
        self.atlas = GlyphAtlas(cw)
        self.cols = 0
        self.rows = 0
        self.fb = None         # (rows * ch, cols * cw, 4) uint8 BGRA, C-contiguous
        self._fb_cells = None  # zero-copy view (rows, cols, ch, cw, 4)
        self._prev = None

    @property
    def cw(self):
        return self.atlas.cw

    @property
    def ch(self):
        return self.atlas.ch

    def set_cell_width(self, cw):
        cw = max(MIN_CELL_W, min(MAX_CELL_W, int(cw)))
        if cw == self.atlas.cw:
            return False
        self.atlas = GlyphAtlas(cw)
        self.invalidate()
        return True

    def invalidate(self):
        self._prev = None
        self.cols = 0
        self.rows = 0

    def _ensure_fb(self, cols, rows):
        if cols == self.cols and rows == self.rows and self.fb is not None:
            return
        self.cols, self.rows = cols, rows
        cw, ch = self.atlas.cw, self.atlas.ch
        self.fb = np.zeros((rows * ch, cols * cw, 4), np.uint8)
        self.fb[..., 3] = 255
        self._fb_cells = self.fb.reshape(rows, ch, cols, cw, 4).transpose(0, 2, 1, 3, 4)
        self._prev = None

    def render(self, cv, gain=1.0):
        """Update `self.fb` from `cv` and `gain`. Returns True if any pixel changed."""
        self._ensure_fb(cv.w, cv.h)
        fg, bg = cv.fg, cv.bg
        if gain != 1.0:
            fg = fg * gain
            bg = bg * gain
        f8 = np.clip(fg * 255.0 + 0.5, 0, 255).astype(np.uint8)
        b8 = np.clip(bg * 255.0 + 0.5, 0, 255).astype(np.uint8)
        ch = cv.ch
        bad = (ch < " ") | ((ch >= "\x7f") & (ch <= "\x9f"))
        if bad.any():
            ch = np.where(bad, " ", ch)

        prev = self._prev
        if prev is None or prev[0].shape != ch.shape:
            changed = np.ones(ch.shape, bool)
        else:
            pch, pfg, pbg = prev
            changed = (ch != pch) | (b8 != pbg).any(axis=-1) | ((f8 != pfg).any(axis=-1) & (ch != " "))
        self._prev = (ch.copy(), f8, b8)
        if not changed.any():
            return False

        ys, xs = np.nonzero(changed)
        ch_c = ch[ys, xs]
        fg_bgr = f8[ys, xs, ::-1]
        bg_bgr = b8[ys, xs, ::-1]
        fb_cells = self._fb_cells
        half = self.atlas.ch // 2

        # Fast path for blank spaces and half-block pixels (zero alpha-blend math)
        is_space = ch_c == " "
        if is_space.any():
            fb_cells[ys[is_space], xs[is_space], :, :, :3] = bg_bgr[is_space, None, None, :]
        is_top = ch_c == "▀"
        if is_top.any():
            ty, tx = ys[is_top], xs[is_top]
            fb_cells[ty, tx, :half, :, :3] = fg_bgr[is_top, None, None, :]
            fb_cells[ty, tx, half:, :, :3] = bg_bgr[is_top, None, None, :]

        other = ~(is_space | is_top)
        if other.any():
            oy, ox = ys[other], xs[other]
            chars = ch_c[other].tolist()
            atlas = self.atlas
            ids_map = atlas._ids
            gids = np.fromiter((ids_map[c] if c in ids_map else atlas.get_id(c) for c in chars),
                               dtype=np.int32, count=len(chars))
            masks = atlas.masks[gids]                              # (K, ch, cw) uint8
            fg_u16 = fg_bgr[other, None, None, :].astype(np.uint16)
            bg_u16 = bg_bgr[other, None, None, :].astype(np.uint16)
            a = masks[..., None].astype(np.uint16)
            fb_cells[oy, ox, :, :, :3] = ((bg_u16 * (255 - a) + fg_u16 * a + 127) // 255).astype(np.uint8)
        return True

    def to_rgb(self):
        """Current framebuffer as an RGB (H, W, 3) uint8 array (for tests/previews)."""
        if self.fb is None:
            return None
        return self.fb[..., 2::-1].copy()


# =============================================================================
# Native Win32 GUI Window (Windows only)
# =============================================================================
class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_int32), ("y", ctypes.c_int32)]


class _RECT(ctypes.Structure):
    _fields_ = [("left", ctypes.c_int32), ("top", ctypes.c_int32),
                ("right", ctypes.c_int32), ("bottom", ctypes.c_int32)]


class _MSG(ctypes.Structure):
    _fields_ = [
        ("hwnd", ctypes.c_void_p),
        ("message", ctypes.c_uint32),
        ("wParam", ctypes.c_size_t),
        ("lParam", ctypes.c_ssize_t),
        ("time", ctypes.c_uint32),
        ("pt", _POINT),
    ]


class _PAINTSTRUCT(ctypes.Structure):
    _fields_ = [
        ("hdc", ctypes.c_void_p),
        ("fErase", ctypes.c_int32),
        ("rcPaint", _RECT),
        ("fRestore", ctypes.c_int32),
        ("fIncUpdate", ctypes.c_int32),
        ("rgbReserved", ctypes.c_uint8 * 32),
    ]


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", ctypes.c_uint32),
        ("biWidth", ctypes.c_int32),
        ("biHeight", ctypes.c_int32),
        ("biPlanes", ctypes.c_uint16),
        ("biBitCount", ctypes.c_uint16),
        ("biCompression", ctypes.c_uint32),
        ("biSizeImage", ctypes.c_uint32),
        ("biXPelsPerMeter", ctypes.c_int32),
        ("biYPelsPerMeter", ctypes.c_int32),
        ("biClrUsed", ctypes.c_uint32),
        ("biClrImportant", ctypes.c_uint32),
    ]


class _MINMAXINFO(ctypes.Structure):
    _fields_ = [
        ("ptReserved", _POINT),
        ("ptMaxSize", _POINT),
        ("ptMaxPosition", _POINT),
        ("ptMinTrackSize", _POINT),
        ("ptMaxTrackSize", _POINT),
    ]


class _MONITORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", ctypes.c_uint32),
        ("rcMonitor", _RECT),
        ("rcWork", _RECT),
        ("dwFlags", ctypes.c_uint32),
    ]


_WNDPROC = getattr(ctypes, "WINFUNCTYPE", ctypes.CFUNCTYPE)(
    ctypes.c_ssize_t, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_ssize_t
)


class _WNDCLASSEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", ctypes.c_uint32),
        ("style", ctypes.c_uint32),
        ("lpfnWndProc", _WNDPROC),
        ("cbClsExtra", ctypes.c_int32),
        ("cbWndExtra", ctypes.c_int32),
        ("hInstance", ctypes.c_void_p),
        ("hIcon", ctypes.c_void_p),
        ("hCursor", ctypes.c_void_p),
        ("hbrBackground", ctypes.c_void_p),
        ("lpszMenuName", ctypes.c_wchar_p),
        ("lpszClassName", ctypes.c_wchar_p),
        ("hIconSm", ctypes.c_void_p),
    ]


# Win32 window constants
_CS_HREDRAW = 0x0002
_CS_VREDRAW = 0x0001
_CS_OWNDC = 0x0020
_WS_OVERLAPPEDWINDOW = 0x00CF0000
_WS_VISIBLE = 0x10000000
_GWL_STYLE = -16
_SWP_NOOWNERZORDER = 0x0200
_SWP_FRAMECHANGED = 0x0020
_HWND_TOP = 0
_MONITOR_DEFAULTTONEAREST = 2
_SPI_GETWORKAREA = 0x0030
_PM_REMOVE = 0x0001
_QS_ALLINPUT = 0x04FF
_DIB_RGB_COLORS = 0
_BI_RGB = 0
_BLACK_BRUSH = 4
_IDC_ARROW = 32512
_IDI_APPLICATION = 32512

_WM_DESTROY = 0x0002
_WM_SIZE = 0x0005
_WM_PAINT = 0x000F
_WM_CLOSE = 0x0010
_WM_ERASEBKGND = 0x0014
_WM_GETMINMAXINFO = 0x0024
_WM_KEYDOWN = 0x0100
_WM_CHAR = 0x0102
_WM_SYSKEYDOWN = 0x0104
_WM_MOUSEWHEEL = 0x020A

_VK_RETURN = 0x0D
_VK_SHIFT = 0x10
_VK_CONTROL = 0x11
_VK_MENU = 0x12
_VK_F11 = 0x7A
_VK_ADD = 0x6B
_VK_SUBTRACT = 0x6D
_VK_NUMPAD0 = 0x60
_VK_OEM_PLUS = 0xBB
_VK_OEM_MINUS = 0xBD
_MK_CONTROL = 0x0008


def _bind_win32(u32, g32, k32):
    k32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
    k32.GetModuleHandleW.restype = ctypes.c_void_p

    u32.RegisterClassExW.argtypes = [ctypes.POINTER(_WNDCLASSEXW)]
    u32.RegisterClassExW.restype = ctypes.c_uint16
    u32.UnregisterClassW.argtypes = [ctypes.c_wchar_p, ctypes.c_void_p]
    u32.UnregisterClassW.restype = ctypes.c_int32
    u32.CreateWindowExW.argtypes = [
        ctypes.c_uint32, ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    u32.CreateWindowExW.restype = ctypes.c_void_p
    u32.DestroyWindow.argtypes = [ctypes.c_void_p]
    u32.DestroyWindow.restype = ctypes.c_int32
    u32.DefWindowProcW.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_ssize_t]
    u32.DefWindowProcW.restype = ctypes.c_ssize_t
    u32.PeekMessageW.argtypes = [ctypes.POINTER(_MSG), ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
    u32.PeekMessageW.restype = ctypes.c_int32
    u32.TranslateMessage.argtypes = [ctypes.POINTER(_MSG)]
    u32.TranslateMessage.restype = ctypes.c_int32
    u32.DispatchMessageW.argtypes = [ctypes.POINTER(_MSG)]
    u32.DispatchMessageW.restype = ctypes.c_ssize_t
    u32.MsgWaitForMultipleObjects.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_int32,
                                              ctypes.c_uint32, ctypes.c_uint32]
    u32.MsgWaitForMultipleObjects.restype = ctypes.c_uint32
    u32.GetClientRect.argtypes = [ctypes.c_void_p, ctypes.POINTER(_RECT)]
    u32.GetClientRect.restype = ctypes.c_int32
    u32.GetWindowRect.argtypes = [ctypes.c_void_p, ctypes.POINTER(_RECT)]
    u32.GetWindowRect.restype = ctypes.c_int32
    u32.GetDC.argtypes = [ctypes.c_void_p]
    u32.GetDC.restype = ctypes.c_void_p
    u32.ReleaseDC.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    u32.ReleaseDC.restype = ctypes.c_int32
    u32.BeginPaint.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PAINTSTRUCT)]
    u32.BeginPaint.restype = ctypes.c_void_p
    u32.EndPaint.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PAINTSTRUCT)]
    u32.EndPaint.restype = ctypes.c_int32
    u32.InvalidateRect.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32]
    u32.InvalidateRect.restype = ctypes.c_int32
    u32.FillRect.argtypes = [ctypes.c_void_p, ctypes.POINTER(_RECT), ctypes.c_void_p]
    u32.FillRect.restype = ctypes.c_int32
    u32.GetKeyState.argtypes = [ctypes.c_int32]
    u32.GetKeyState.restype = ctypes.c_int16
    u32.LoadCursorW.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    u32.LoadCursorW.restype = ctypes.c_void_p
    u32.LoadIconW.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    u32.LoadIconW.restype = ctypes.c_void_p
    u32.SystemParametersInfoW.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32]
    u32.SystemParametersInfoW.restype = ctypes.c_int32
    u32.GetWindowLongW.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    u32.GetWindowLongW.restype = ctypes.c_int32
    u32.SetWindowLongW.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32]
    u32.SetWindowLongW.restype = ctypes.c_int32
    u32.SetWindowPos.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
                                 ctypes.c_int32, ctypes.c_int32, ctypes.c_uint32]
    u32.SetWindowPos.restype = ctypes.c_int32
    u32.MonitorFromWindow.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    u32.MonitorFromWindow.restype = ctypes.c_void_p
    u32.GetMonitorInfoW.argtypes = [ctypes.c_void_p, ctypes.POINTER(_MONITORINFO)]
    u32.GetMonitorInfoW.restype = ctypes.c_int32
    u32.ShowWindow.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    u32.ShowWindow.restype = ctypes.c_int32
    u32.UpdateWindow.argtypes = [ctypes.c_void_p]
    u32.UpdateWindow.restype = ctypes.c_int32

    g32.GetStockObject.argtypes = [ctypes.c_int32]
    g32.GetStockObject.restype = ctypes.c_void_p
    g32.SetDIBitsToDevice.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.POINTER(_BITMAPINFOHEADER), ctypes.c_uint32,
    ]
    g32.SetDIBitsToDevice.restype = ctypes.c_int32


def _enable_dpi_and_app_id(u32):
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 == (HANDLE)-4
        fn = u32.SetProcessDpiAwarenessContext
        fn.argtypes = [ctypes.c_void_p]
        fn.restype = ctypes.c_int32
        if not fn(ctypes.c_void_p(-4 & ((1 << (ctypes.sizeof(ctypes.c_void_p) * 8)) - 1))):
            u32.SetProcessDPIAware()
    except Exception:
        try:
            u32.SetProcessDPIAware()
        except Exception:
            pass
    try:
        sh = ctypes.WinDLL("shell32")
        sh.SetCurrentProcessExplicitAppUserModelID.argtypes = [ctypes.c_wchar_p]
        sh.SetCurrentProcessExplicitAppUserModelID.restype = ctypes.c_int32
        sh.SetCurrentProcessExplicitAppUserModelID("StasisKit.App")
    except Exception:
        pass


def _enable_dark_titlebar(hwnd):
    try:
        dwm = ctypes.WinDLL("dwmapi")
        dwm.DwmSetWindowAttribute.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32]
        dwm.DwmSetWindowAttribute.restype = ctypes.c_int32
        val = ctypes.c_int32(1)
        # 20 = DWMWA_USE_IMMERSIVE_DARK_MODE (Win 11 / Win 10 20H1+), 19 = older Win 10
        if dwm.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(val), 4) != 0:
            dwm.DwmSetWindowAttribute(hwnd, 19, ctypes.byref(val), 4)
    except Exception:
        pass


class Win32Window:
    """Native Windows GUI terminal surface implementing the App's Terminal interface."""

    is_gui = True

    def __init__(self, title="StasisKit"):
        self.title = title
        self._u32 = None
        self._g32 = None
        self._k32 = None
        self._hinst = None
        self._hwnd = None
        self._class_name = f"StasisKitWindow_{os.getpid()}"
        self._wndproc = None
        self._black_brush = None
        self._client_w = 1280
        self._client_h = 720
        self._default_cw = DEFAULT_CELL_W
        self.renderer = None
        self._keys = []
        self._closed = False
        self._fullscreen = False
        self._saved_style = _WS_OVERLAPPEDWINDOW
        self._saved_rect = None
        self._active = False
        self._need_repaint = True

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()
        return False

    def start(self):
        if sys.platform != "win32":
            raise RuntimeError("Win32Window is only available on Windows.")
        u32 = ctypes.WinDLL("user32")
        g32 = ctypes.WinDLL("gdi32")
        k32 = ctypes.WinDLL("kernel32")
        _bind_win32(u32, g32, k32)
        _enable_dpi_and_app_id(u32)
        self._u32, self._g32, self._k32 = u32, g32, k32
        self._hinst = k32.GetModuleHandleW(None)
        self._black_brush = g32.GetStockObject(_BLACK_BRUSH)

        # Size window generously on the primary monitor (~86% of work area, capped for comfort)
        work = _RECT(0, 0, 1440, 900)
        u32.SystemParametersInfoW(_SPI_GETWORKAREA, 0, ctypes.byref(work), 0)
        ww = max(800, work.right - work.left)
        wh = max(500, work.bottom - work.top)
        win_w = min(int(ww * 0.86), 1680)
        win_h = min(int(wh * 0.86), 1020)
        win_x = work.left + (ww - win_w) // 2
        win_y = work.top + (wh - win_h) // 2

        # Pick initial cell width so the window starts near ~150x44 cells on any DPI
        self._default_cw = max(8, min(14, round(win_w / 155)))
        self.renderer = CellRenderer(cw=self._default_cw)

        self._wndproc = _WNDPROC(self._on_message)
        # Prefer embedded executable icon (resource id 1), fall back to system icon
        icon = u32.LoadIconW(self._hinst, ctypes.c_void_p(1)) or u32.LoadIconW(None, ctypes.c_void_p(_IDI_APPLICATION))
        wc = _WNDCLASSEXW(
            cbSize=ctypes.sizeof(_WNDCLASSEXW),
            style=_CS_HREDRAW | _CS_VREDRAW | _CS_OWNDC,
            lpfnWndProc=self._wndproc,
            cbClsExtra=0,
            cbWndExtra=0,
            hInstance=self._hinst,
            hIcon=icon,
            hCursor=u32.LoadCursorW(None, ctypes.c_void_p(_IDC_ARROW)),
            hbrBackground=self._black_brush,
            lpszMenuName=None,
            lpszClassName=self._class_name,
            hIconSm=icon,
        )
        if not u32.RegisterClassExW(ctypes.byref(wc)):
            raise RuntimeError("Could not register StasisKit window class.")

        hwnd = u32.CreateWindowExW(
            0, self._class_name, self.title, _WS_OVERLAPPEDWINDOW | _WS_VISIBLE,
            win_x, win_y, win_w, win_h, None, None, self._hinst, None,
        )
        if not hwnd:
            u32.UnregisterClassW(self._class_name, self._hinst)
            raise RuntimeError("Could not create StasisKit window.")
        self._hwnd = hwnd
        _enable_dark_titlebar(hwnd)
        rc = _RECT()
        u32.GetClientRect(hwnd, ctypes.byref(rc))
        self._client_w = max(1, rc.right - rc.left)
        self._client_h = max(1, rc.bottom - rc.top)
        u32.ShowWindow(hwnd, 5)  # SW_SHOW
        u32.UpdateWindow(hwnd)
        self._active = True

    def stop(self):
        if not self._active:
            return
        self._active = False
        hwnd = self._hwnd
        self._hwnd = None
        if hwnd and self._u32 is not None:
            try:
                self._u32.DestroyWindow(hwnd)
            except Exception:
                pass
        if self._u32 is not None and self._hinst is not None:
            try:
                self._u32.UnregisterClassW(self._class_name, self._hinst)
            except Exception:
                pass

    def size(self):
        cw, ch = self.renderer.cw, self.renderer.ch
        return max(20, self._client_w // cw), max(10, self._client_h // ch)

    def invalidate(self):
        if self.renderer is not None:
            self.renderer.invalidate()
        self._need_repaint = True

    def write(self, data):
        pass  # unused in direct-present mode

    def _toggle_fullscreen(self):
        u32, hwnd = self._u32, self._hwnd
        if not hwnd:
            return
        if not self._fullscreen:
            self._saved_style = u32.GetWindowLongW(hwnd, _GWL_STYLE)
            rc = _RECT()
            u32.GetWindowRect(hwnd, ctypes.byref(rc))
            self._saved_rect = rc
            mon = u32.MonitorFromWindow(hwnd, _MONITOR_DEFAULTTONEAREST)
            mi = _MONITORINFO(cbSize=ctypes.sizeof(_MONITORINFO))
            if u32.GetMonitorInfoW(mon, ctypes.byref(mi)):
                mr = mi.rcMonitor
                u32.SetWindowLongW(hwnd, _GWL_STYLE, self._saved_style & ~_WS_OVERLAPPEDWINDOW)
                u32.SetWindowPos(hwnd, _HWND_TOP, mr.left, mr.top,
                                 mr.right - mr.left, mr.bottom - mr.top,
                                 _SWP_NOOWNERZORDER | _SWP_FRAMECHANGED)
                self._fullscreen = True
        else:
            u32.SetWindowLongW(hwnd, _GWL_STYLE, self._saved_style)
            r = self._saved_rect
            if r is not None:
                u32.SetWindowPos(hwnd, _HWND_TOP, r.left, r.top,
                                 r.right - r.left, r.bottom - r.top,
                                 _SWP_NOOWNERZORDER | _SWP_FRAMECHANGED)
            self._fullscreen = False
        self._need_repaint = True

    def _zoom(self, delta):
        if self.renderer is None:
            return
        target = self._default_cw if delta == 0 else self.renderer.cw + delta
        if self.renderer.set_cell_width(target):
            self._need_repaint = True
            if self._hwnd:
                self._u32.InvalidateRect(self._hwnd, None, 0)

    def _blit(self, hdc):
        fb = self.renderer.fb if self.renderer is not None else None
        cw, ch = self._client_w, self._client_h
        if fb is None:
            rc = _RECT(0, 0, cw, ch)
            self._u32.FillRect(hdc, ctypes.byref(rc), self._black_brush)
            return
        fh, fw = fb.shape[:2]
        ox = max(0, (cw - fw) // 2)
        oy = max(0, (ch - fh) // 2)
        # Fill thin black margins around the centred cell grid
        if oy > 0:
            self._u32.FillRect(hdc, ctypes.byref(_RECT(0, 0, cw, oy)), self._black_brush)
        if oy + fh < ch:
            self._u32.FillRect(hdc, ctypes.byref(_RECT(0, oy + fh, cw, ch)), self._black_brush)
        if ox > 0:
            self._u32.FillRect(hdc, ctypes.byref(_RECT(0, oy, ox, oy + fh)), self._black_brush)
        if ox + fw < cw:
            self._u32.FillRect(hdc, ctypes.byref(_RECT(ox + fw, oy, cw, oy + fh)), self._black_brush)
        bmi = _BITMAPINFOHEADER(
            biSize=ctypes.sizeof(_BITMAPINFOHEADER),
            biWidth=fw,
            biHeight=-fh,          # negative height = top-down DIB matching numpy row order
            biPlanes=1,
            biBitCount=32,
            biCompression=_BI_RGB,
        )
        self._g32.SetDIBitsToDevice(
            hdc, ox, oy, fw, fh, 0, 0, 0, fh,
            ctypes.c_void_p(fb.ctypes.data), ctypes.byref(bmi), _DIB_RGB_COLORS,
        )

    def present(self, cv, gain=1.0):
        if not self._hwnd or self._closed:
            return
        dirty = self.renderer.render(cv, gain)
        if not dirty and not self._need_repaint:
            return
        self._need_repaint = False
        hdc = self._u32.GetDC(self._hwnd)
        if hdc:
            try:
                self._blit(hdc)
            finally:
                self._u32.ReleaseDC(self._hwnd, hdc)

    def _on_message(self, hwnd, msg, wparam, lparam):
        u32 = self._u32
        if msg == _WM_ERASEBKGND:
            return 1
        if msg == _WM_PAINT:
            ps = _PAINTSTRUCT()
            hdc = u32.BeginPaint(hwnd, ctypes.byref(ps))
            if hdc:
                try:
                    self._blit(hdc)
                finally:
                    u32.EndPaint(hwnd, ctypes.byref(ps))
            return 0
        if msg == _WM_SIZE:
            w = int(lparam & 0xFFFF)
            h = int((lparam >> 16) & 0xFFFF)
            if w > 0 and h > 0:
                self._client_w, self._client_h = w, h
                self._need_repaint = True
            return 0
        if msg == _WM_GETMINMAXINFO and self.renderer is not None:
            mmi = ctypes.cast(lparam, ctypes.POINTER(_MINMAXINFO)).contents
            mmi.ptMinTrackSize.x = 40 * self.renderer.cw + 24
            mmi.ptMinTrackSize.y = 12 * self.renderer.ch + 48
            return 0
        if msg == _WM_CLOSE:
            self._closed = True
            self._keys.append("window-close")
            return 0
        if msg == _WM_DESTROY:
            self._closed = True
            return 0
        if msg == _WM_SYSKEYDOWN:
            vk = int(wparam)
            alt = bool(u32.GetKeyState(_VK_MENU) & 0x8000)
            ctrl = bool(u32.GetKeyState(_VK_CONTROL) & 0x8000)
            repeat = bool(lparam & (1 << 30))
            if vk == _VK_RETURN and alt and not ctrl and not repeat:
                self._toggle_fullscreen()
                return 0
            return u32.DefWindowProcW(hwnd, msg, wparam, lparam)
        if msg == _WM_KEYDOWN:
            vk = int(wparam)
            shift = bool(u32.GetKeyState(_VK_SHIFT) & 0x8000)
            ctrl = bool(u32.GetKeyState(_VK_CONTROL) & 0x8000)
            alt = bool(u32.GetKeyState(_VK_MENU) & 0x8000)
            ctrl_only = ctrl and not alt
            if vk == _VK_F11:
                if not (lparam & (1 << 30)):
                    self._toggle_fullscreen()
                return 0
            if ctrl_only:
                if vk in (_VK_OEM_PLUS, _VK_ADD):
                    self._zoom(+1)
                    return 0
                if vk in (_VK_OEM_MINUS, _VK_SUBTRACT):
                    self._zoom(-1)
                    return 0
                if vk in (0x30, _VK_NUMPAD0):
                    self._zoom(0)
                    return 0
            key = win_vk_to_key(vk, "", shift=shift, ctrl=ctrl, alt=alt)
            if key is not None:
                self._keys.append(key)
                return 0
            return u32.DefWindowProcW(hwnd, msg, wparam, lparam)
        if msg == _WM_CHAR:
            ctrl = bool(u32.GetKeyState(_VK_CONTROL) & 0x8000)
            alt = bool(u32.GetKeyState(_VK_MENU) & 0x8000)
            if ctrl and not alt:
                return 0
            code = int(wparam)
            if code >= 32 and code != 127:
                c = chr(code)
                self._keys.append("space" if c == " " else c)
            return 0
        if msg == _WM_MOUSEWHEEL:
            if wparam & _MK_CONTROL:
                delta = ctypes.c_int16((wparam >> 16) & 0xFFFF).value
                if delta > 0:
                    self._zoom(+1)
                elif delta < 0:
                    self._zoom(-1)
                return 0
            return 0
        return u32.DefWindowProcW(hwnd, msg, wparam, lparam)

    def _pump(self):
        msg = _MSG()
        u32 = self._u32
        while u32.PeekMessageW(ctypes.byref(msg), None, 0, 0, _PM_REMOVE):
            u32.TranslateMessage(ctypes.byref(msg))
            u32.DispatchMessageW(ctypes.byref(msg))

    def read_keys(self, timeout):
        if self._closed:
            return ["window-close"]
        self._pump()
        if self._keys:
            out, self._keys = self._keys, []
            return out
        deadline = time.perf_counter() + max(0.0, timeout)
        while not self._keys and not self._closed:
            left = deadline - time.perf_counter()
            if left <= 0:
                break
            ms = max(1, int(left * 1000))
            self._u32.MsgWaitForMultipleObjects(0, None, 0, ms, _QS_ALLINPUT)
            self._pump()
        out, self._keys = self._keys, []
        return out
