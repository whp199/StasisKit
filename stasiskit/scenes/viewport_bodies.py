# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shaders for the bodies the Forward Viewport drifts past (see viewport.py).

Everything is rasterised into a `Layer`: premultiplied RGB plus coverage at two square
pixels per character cell, which the scene then composites into cells.  Each shader
works on the part of its bounding box that is on screen, so a giant that fills the
window costs no more than the window.

Shading frame.  A body seen in direction d from the camera is shaded in (U, V, W):
U right and V down across its disc in units of its radius, W toward the camera.  `B`
holds those three axes in camera space, so the light, the spin axis and the ring plane
are plain 3-vectors in one frame, and the phase changes by itself as the ship passes.
"""

import math

import numpy as np

F32 = np.float32
PI = math.pi
FLOW_SECS = 90.0             # how long a gas giant's turbulence is sheared before it is renewed


def basis(d):
    """Rows: screen-right, screen-down and toward-camera axes for a body in direction d.
    (Plain arithmetic: this runs once per rock per frame, and numpy's cross on three numbers
    costs more than the rest of it together.)"""
    x, y, z = float(d[0]), float(d[1]), float(d[2])
    n = math.sqrt(x * x + y * y + z * z)
    x, y, z = x / n, y / n, z / n
    rx, ry, rz = 1.0 - x * x, -x * y, -x * z                  # screen-right, squared off against d
    n = math.sqrt(rx * rx + ry * ry + rz * rz)
    rx, ry, rz = rx / n, ry / n, rz / n
    return np.array([[rx, ry, rz], [y * rz - z * ry, z * rx - x * rz, x * ry - y * rx], [-x, -y, -z]])


def rot(axis, ang):
    """Rotation matrix about a unit axis (Rodrigues)."""
    x, y, z = axis
    c, s = math.cos(ang), math.sin(ang)
    k = 1 - c
    return np.array([[c + x * x * k, x * y * k - z * s, x * z * k + y * s],
                     [y * x * k + z * s, c + y * y * k, y * z * k - x * s],
                     [z * x * k - y * s, z * y * k + x * s, c + z * z * k]])


class Layer:
    """Premultiplied RGB + coverage, 2 px per cell, with the dirty box of the current frame."""

    def __init__(self, w, h2):
        self.W, self.H = w, h2
        self.rgb = np.zeros((h2, w, 3), F32)
        self.a = np.zeros((h2, w), F32)
        self.box = None

    def clear(self):
        if self.box is not None:
            x0, x1, y0, y1 = self.box
            self.rgb[y0:y1, x0:x1] = 0.0
            self.a[y0:y1, x0:x1] = 0.0
            self.box = None

    def window(self, xa, xb, ya, yb):
        """Clip a pixel box to the layer and note it as drawn on; None when nothing of it is on
        screen (or it is not a box at all: clamping first turns a NaN into an empty one)."""
        xa, xb, ya, yb = (min(1e9, max(-1e9, c)) for c in (xa, xb, ya, yb))
        x0, x1 = int(max(0.0, min(self.W, math.floor(xa)))), int(max(0.0, min(self.W, math.ceil(xb) + 1.0)))
        y0, y1 = int(max(0.0, min(self.H, math.floor(ya)))), int(max(0.0, min(self.H, math.ceil(yb) + 1.0)))
        if x0 >= x1 or y0 >= y1:
            return None
        b = self.box
        self.box = (x0, x1, y0, y1) if b is None else (min(b[0], x0), max(b[1], x1), min(b[2], y0), max(b[3], y1))
        return x0, x1, y0, y1

    def over(self, win, pre, alpha):
        """Composite premultiplied colour `pre` with coverage `alpha` over what is there."""
        x0, x1, y0, y1 = win
        k = 1.0 - alpha
        dst = self.rgb[y0:y1, x0:x1]
        dst *= k[..., None]
        dst += pre
        a = self.a[y0:y1, x0:x1]
        a *= k
        a += alpha

    def add(self, win, light):
        x0, x1, y0, y1 = win
        self.rgb[y0:y1, x0:x1] += light


def _uv(win, cx, cy, R):
    x0, x1, y0, y1 = win
    U = ((np.arange(x0, x1, dtype=F32) + F32(0.5 - cx)) / F32(R))[None, :]
    V = ((np.arange(y0, y1, dtype=F32) + F32(0.5 - cy)) / F32(R))[:, None]
    return U, V


# =============================================================================
class Sphere:
    """A planet or moon: mapped albedo, bump relief, clouds, glint, air, night glow."""

    def __init__(self, map, kt=3.0, bt=0.1, ld=0.0, flat=0.0, expo=0.8, amb=0.0, bump=1.0, sun=(1.0, 1.0, 1.0),
                 clouds=None, cloud_rate=0.0, cloud_col=(0.9, 0.92, 0.95), spec=None, atm=None, emis=None,
                 bands=None, flow=None, disp=0.0, omega0=0.0, jet=None, shine=False, limb=None, cls="BODY",
                 radius_km=1000.0, **_):
        self.map, self.kt, self.bt, self.ld, self.flat, self.expo, self.amb = map, kt, bt, ld, flat, expo, amb
        self.bump = bump
        self.sun = np.array(sun, F32)
        self.clouds, self.cloud_rate, self.cloud_col = clouds, cloud_rate, np.array(cloud_col, F32)
        self.spec, self.atm, self.emis = spec, atm, emis
        self.bands, self.flow, self.disp, self.omega0, self.jet, self.shine = bands, flow, disp, omega0, jet, shine
        self.limb = None if limb is None else np.array(limb, F32) - 1.0    # tint toward the limb (a star's is redder)
        self.cls, self.radius_km = cls, radius_km
        self.halo = atm["halo"] if atm else 0.0
        self.E = np.eye(3)                    # rows: local x, spin axis, local z (camera space)

    def draw(self, lay, cx, cy, R, B, L, spin=0.0, t=0.0, gain=1.0, casters=(), ring=None, ev=1.0):
        """Shade the disc at (cx, cy), radius R px, seen through basis B and lit from L (camera
        space).  gain fades the body in and out; ev is the exposure (it dims without thinning)."""
        Rd = max(R, 1.0)                      # sub-pixel bodies are drawn 1 px big, proportionally fainter
        dim = min(1.0, R / Rd) ** 2 * gain
        halo = max(self.halo * Rd, 0.9) if self.halo else 0.0       # the air beyond the limb, in pixels
        pad = halo * 3.0 + 1.0
        win = lay.window(cx - Rd - pad, cx + Rd + pad, cy - Rd - pad, cy + Rd + pad)
        if win is None:
            return
        U, V = _uv(win, cx, cy, Rd)
        r2 = U * U + V * V
        rr = np.sqrt(r2)
        W = np.sqrt(np.maximum(1.0 - r2, 0.0))
        cover = np.clip((1.0 - rr) * Rd + 0.5, 0.0, 1.0)
        M = (self.E @ B.T).tolist()
        Lc = (B @ L).tolist()
        Ll = (self.E @ L).tolist()
        X = U * M[0][0] + V * M[0][1] + W * M[0][2]
        Y = U * M[1][0] + V * M[1][1] + W * M[1][2]
        Z = U * M[2][0] + V * M[2][1] + W * M[2][2]
        v = np.arcsin(np.clip(Y, -1.0, 1.0)) * (1.0 / PI) + 0.5
        u = np.arctan2(Z, X) * (0.5 / PI) + (1.5 + spin % 1.0)
        lam = U * Lc[0] + V * Lc[1] + W * Lc[2]
        lod = math.log2(max(self.map.tw / (6.9 * Rd), 1e-3))
        soft = 1.0 - W
        soft *= soft                          # foreshortened limb texels: lean on the coarser mip
        if self.bands is None:
            tex = self.map.sample(u, v, lod, soft, smooth=True)       # (filtered: no texel crawl as it moves)
            alb = tex[..., :3]
        else:
            # gas giant: a 1D band profile over latitude, looked up through turbulence that the
            # zonal jets shear; storms ride their latitude's wind as a premultiplied decal
            tex = self.map.sample(u, v, lod, soft, rowshift=[((self.omega0 + j) * t) % 1.0 for j in self.jet])
            fl = self._flow(u, v, lod, soft, t)
            coarse = int(math.log2(max(len(self.bands[0]) / (4.0 * Rd), 1.0)))      # profile entries per pixel
            lut = self.bands[min(len(self.bands) - 1, coarse)]
            n = len(lut)
            lv = v + fl[..., 0] * self.disp + tex[..., 4]
            alb = np.take(lut, np.clip((lv * n).astype(np.int32), 0, n - 1), axis=0)
            alb *= 1.0 - tex[..., 3:4]
            alb += tex[..., :3]
            alb *= 1.0 + 0.32 * fl[..., 1:2]
        lamb = lam
        if self.bump and self.bands is None:
            c = np.sqrt(np.maximum(X * X + Z * Z, 0.02))
            east = (X * Ll[2] - Z * Ll[0]) / c
            north = c * Ll[1] - (Y / c) * (X * Ll[0] + Z * Ll[2])
            lamb = lam - self.bump * (tex[..., 4] * east + tex[..., 5] * north)
        atm = self.atm
        if self.shine:                                       # a star: lit from within
            illum = np.ones(W.shape, F32)
        else:
            illum = np.clip(lamb * self.kt + self.bt, 0.0, 1.0)
            illum *= np.clip(lam * 5.0 + 0.5, 0.0, 1.0)      # relief stays dark well past the terminator
            illum *= self.flat + (1.0 - self.flat) * np.clip(lamb, 0.0, 1.0)
        if ring is not None:
            illum *= ring.shadow_on_planet(U, V, W, lam, Lc)
        for pm, rm in casters:                               # a moon's shadow crossing the cloud tops
            dU, dV, dW = pm[0] - U, pm[1] - V, pm[2] - W
            along = dU * Lc[0] + dV * Lc[1] + dW * Lc[2]
            d = np.sqrt(np.maximum(dU * dU + dV * dV + dW * dW - along * along, 0.0))
            illum *= 1.0 - 0.9 * (along > 0.0) * np.clip((rm - d) / (0.35 * rm) + 0.5, 0.0, 1.0)
        # The dark side is never quite black (a black disc reads as a hole cut in the sky, not as
        # a globe): starlight; under air, a dusk that carries the daylight on past the terminator;
        # and under rings, ring-shine.  All of it faint - it is still the night side.
        night = self.amb
        if atm is not None and "twi" in atm:
            k, reach = atm["twi"]
            night = night + k * np.exp(np.minimum(lam, 0.0) * (1.0 / reach))
        if ring is not None:
            # the sunlit face of the rings lights the hemisphere it looks down on: mid latitudes
            # most (the equator sees the rings edge on, the pole low on its horizon); the other
            # hemisphere gets the little that filters through
            sun_side = Y * math.copysign(1.0, Ll[1])
            shine = np.abs(Y) * np.sqrt(np.maximum(1.0 - Y * Y, 0.0))
            shine *= np.where(sun_side > 0.0, 2.0, 0.5) * (ring.shine * min(1.0, abs(Ll[1]) * 3.0))
            night = night + shine
        light = illum * self.expo
        light += night
        mu = np.sqrt(W) if self.ld or self.limb is not None else None
        if self.ld:
            light *= (1.0 - self.ld) + self.ld * mu
        col = alb * light[..., None]
        col *= self.sun
        if self.limb is not None:
            col *= 1.0 + (1.0 - mu)[..., None] * self.limb
        if self.clouds is not None:
            cl = self.clouds.sample(u + (self.cloud_rate * t) % 1.0, v, lod, soft, smooth=True)[..., 0]
            csh = np.clip(lam * 2.2 + 0.15, 0.0, 1.0) * (0.25 + 0.75 * np.clip(lam, 0.0, 1.0)) * self.expo
            csh += night                                     # (cloud tops catch the dusk too)
            col *= (1.0 - cl)[..., None]
            col += (cl * csh)[..., None] * self.cloud_col
        if self.spec is not None:
            # the sun's glint: the half vector between the light and the viewer (who looks along W)
            hx, hy, hz = Lc[0], Lc[1], Lc[2] + 1.0
            hn = math.sqrt(hx * hx + hy * hy + hz * hz) or 1.0
            nh = np.clip((U * hx + V * hy + W * hz) / hn, 0.0, 1.0)
            sp = nh ** self.spec[0] * tex[..., 3] * np.clip(lam * 4.0, 0.0, 1.0)
            if self.clouds is not None:
                sp *= 1.0 - cl
            col += (sp * self.spec[1])[..., None] * np.array(self.spec[2], F32)
        if self.emis is not None:                            # lava and hot spots glow on the night side too
            e = tex[..., 3] * (self.emis[1] * (0.9 + 0.1 * math.sin(t * 0.21)))
            col += e[..., None] * np.array(self.emis[0], F32)
            if len(self.emis) > 2:
                col += (e * e * e)[..., None] * np.array(self.emis[2], F32)
        pre = None
        if atm is not None:
            a = atm
            wrap, air = a.get("wrap", 1.6), np.array(a["col"], F32)
            day = np.clip(lam * wrap + 0.42, 0.0, 1.0)
            edge = 1.0 - W
            # The line of lit air along the limb.  Seen against the light, air scatters forward, so
            # a crescent's limb is its brightest part and its horns reach round the dark side; and a
            # trace of it (`glow`) rings the whole globe, which is what tells night side from sky.
            fwd = a["rim"] * (1.0 + 1.6 * max(0.0, -Lc[2]) ** 2)
            glow = a.get("glow", 0.0)
            rim = edge ** a.get("pw", 3)
            # (the line itself is a pixel or two wide whatever the size of the disc)
            rim += np.clip(1.0 - (1.0 - rr) * (Rd / 1.7), 0.0, 1.0) * a.get("line", 0.5)
            rim *= day * fwd + glow
            col *= (1.0 - a.get("veil", 0.0) * edge)[..., None]
            col += rim[..., None] * air
            if "dusk" in a:                                  # a warm band hugging the terminator
                col *= 1.0 - np.exp(-(lam / 0.13) ** 2)[..., None] * (1.0 - np.array(a["dusk"], F32))
            if self.halo:
                # air glowing just beyond the limb: the same line, seen edge on
                lim = np.clip((U * Lc[0] + V * Lc[1]) / np.maximum(rr, 0.2) * wrap + 0.42, 0.0, 1.0)
                lim *= fwd
                lim += glow
                lim *= np.exp((1.0 - rr) * (Rd / halo)) * (rr > 1.0) * (0.8 * dim * ev)
                pre = lim[..., None] * air
        if ev != 1.0:
            col *= ev
        np.minimum(col, 1.0, out=col)
        alpha = cover * min(1.0, dim)
        if Rd < 6.0 and not self.shine:
            # a world a few pixels across shows only its sunlit part (as Rock does): its night side
            # would be a black pixel or two beside the light - a notch cut in the nebula, not a shape
            day = np.clip(lam * 4.0 + 0.5, 0.0, 1.0)
            alpha = alpha * (day + (1.0 - day) * max(0.0, (Rd - 2.0) / 4.0))
        col *= (cover * dim)[..., None]
        lay.over(win, col, alpha)
        if pre is not None:
            lay.add(win, pre)

    def _flow(self, u, v, lod, soft, t):
        """The giant's turbulence (centred on zero), sheared by the zonal jets.  Shear cannot
        run on for ever - it would tear the pattern into streaks - so two copies are used, as in
        a flow map: each is sheared for a spell from a fresh start, faded in and out around it,
        and the pair cross-faded, which reads as clouds forever sliding past each other."""
        out, norm = None, 0.0
        for k in (0, 1):
            cyc = t / FLOW_SECS + 0.5 * k
            p = cyc % 1.0
            w = 1.0 - abs(2.0 * p - 1.0)
            if w < 0.004:
                continue
            base = self.omega0 * t + 0.618 * int(cyc)        # every spell starts on another longitude
            lean = (p - 0.5) * FLOW_SECS
            fl = self.flow.sample(u, v, lod, soft, rowshift=[(base + j * lean) % 1.0 for j in self.jet])
            fl -= 0.5
            fl *= w
            out = fl if out is None else out + fl
            norm += w * w
        return out * (1.0 / math.sqrt(norm))                 # (keeps the contrast through the fade)


class Ring:
    """A ring system: optical depth and colour over radius, lit by single scattering."""

    def __init__(self, lut, rin, rout, shine=0.05):
        self.rin, self.rout = rin, rout
        self.shine = shine                                  # how brightly it lights its planet's night side
        self.levels = [np.ascontiguousarray(lut, F32)]
        while len(self.levels[-1]) > 32:
            a = self.levels[-1]
            self.levels.append(a.reshape(len(a) // 2, 2, 4).mean(1))
        self.pole = np.array([0.0, 0.0, 1.0])               # ring normal in (U, V, W), set per frame

    def _tau(self, rho, lvl, smooth=False):
        """Colour and optical depth at radius rho; `smooth` interpolates between the profile's
        entries (a gap a pixel wide would otherwise break into dashes round the ellipse)."""
        lut = self.levels[lvl]
        n = len(lut)
        q = (rho - self.rin) * (n / (self.rout - self.rin))
        inside = (q >= 0.0) & (q < n)
        if not smooth:
            return np.take(lut, np.clip(q, 0, n - 1).astype(np.int32), axis=0), inside
        q = np.clip(q - 0.5, 0.0, n - 1.001)
        i = q.astype(np.int32)
        out = np.take(lut, i, axis=0)
        out += (np.take(lut, i + 1, axis=0) - out) * (q - i)[..., None]
        return out, inside

    def shadow_on_planet(self, U, V, W, lam, Lc):
        """Light left on the globe under the rings: follow the sun ray back to the ring plane."""
        p = self.pole
        lp = Lc[0] * p[0] + Lc[1] * p[1] + Lc[2] * p[2]
        if abs(lp) < 0.02:
            return 1.0
        s = (U * p[0] + V * p[1] + W * p[2]) * (-1.0 / lp)
        rho = np.sqrt(np.maximum(1.0 + 2.0 * s * lam + s * s, 0.0))
        prof, inside = self._tau(rho, min(2, len(self.levels) - 1))
        return 1.0 - (1.0 - np.exp(prof[..., 3] * (-1.0 / max(abs(lp), 0.15)))) * (inside & (s > 0.0)) * 0.85

    def draw(self, lay, cx, cy, R, Lc, gain=1.0, expo=0.8):
        p = self.pole
        mu = max(abs(p[2]), 0.05)                           # how open the rings are to the viewer
        ext = self.rout * R                                 # box of the projected ellipse
        ex, ey = ext * math.sqrt(max(0.0, 1 - p[0] * p[0])), ext * math.sqrt(max(0.0, 1 - p[1] * p[1]))
        win = lay.window(cx - ex - 1, cx + ex + 1, cy - ey - 1, cy + ey + 1)
        if win is None or R < 0.6:
            return
        U, V = _uv(win, cx, cy, R)
        pw = math.copysign(mu, p[2] if p[2] else 1.0)
        Wr = (U * p[0] + V * p[1]) * (-1.0 / pw)             # where the view ray meets the ring plane
        r2d = U * U + V * V
        rho2 = r2d + Wr * Wr
        rho = np.sqrt(rho2)
        n0 = len(self.levels[0])
        foot = n0 / (self.rout - self.rin) / (R * mu)       # LUT cells under one pixel
        lvl = min(len(self.levels) - 1, max(0, int(math.log2(max(foot, 1.0)) + 0.5)))
        prof, inside = self._tau(rho, lvl, smooth=True)
        tau = prof[..., 3]
        mu0 = max(abs(Lc[0] * p[0] + Lc[1] * p[1] + Lc[2] * p[2]), 0.04)
        alpha = (1.0 - np.exp(tau * (-1.0 / mu))) * inside
        if (Lc[0] * p[0] + Lc[1] * p[1] + Lc[2] * p[2]) * p[2] > 0:   # the sunlit face
            bright = (1.0 - np.exp(tau * (-(1.0 / mu + 1.0 / mu0)))) * min(0.82, 1.5 * mu0 / (mu + mu0))
        else:                                               # light filtering through: dense rings go dark
            te = tau * (0.5 / mu + 0.5 / mu0)                # (dark, not black: the planet shines on them)
            bright = te * np.exp(-te) * 1.1 + 0.05 * (1.0 - np.exp(-tau))
        # the planet's shadow lies across the far side of the rings
        tl = U * Lc[0] + V * Lc[1] + Wr * Lc[2]
        dist = np.sqrt(np.maximum(rho2 - tl * tl, 0.0))
        bright *= 1.0 - (tl < 0.0) * np.clip((1.0 - dist) * (R * 0.5) + 0.5, 0.0, 1.0) * 0.96
        # ... and the planet hides the part of the rings that passes behind it
        vis = 1.0 - (Wr < 0.0) * np.clip((1.0 - np.sqrt(r2d)) * R + 0.5, 0.0, 1.0)
        vis *= inside * gain
        alpha *= vis
        lay.over(win, prof[..., :3] * (bright * vis * expo)[..., None], alpha)


# =============================================================================
class Rock:
    """An asteroid: a star-shaped solid r(direction), stretched to three unequal axes.

    The map holds the radius over direction, its slopes and an albedo.  Each pixel's ray is
    carried into the unstretched shape space.  Where it passes closest to the centre decides
    the silhouette (inside the radius there, it must hit); from there the surface is found
    by a damped fixed-point walk toward the viewer (intersect the sphere of the current
    radius guess, look the radius up at that point, repeat).  Normals come from the radius
    slopes; a short march toward the sun lets lumps and crater rims cast shadows, which is
    what makes the terminator ragged."""

    BOUND = 1.25                 # no map radius exceeds this

    def __init__(self, map, axes=(1.0, 0.8, 0.7), colour=(0.5, 0.47, 0.44), expo=0.9, **_):
        self.map = map
        self.axes = np.array(axes, np.float64)
        self.colour = np.array(colour, F32)
        self.expo = expo

    @staticmethod
    def _lonlat(qx, qy, qz):
        """Map coordinates (u >= 0 wrapping, v 0..1) of a direction in shape space."""
        inv = 1.0 / np.sqrt(np.maximum(qx * qx + qy * qy + qz * qz, 1e-6))
        return np.arctan2(qz, qx) * (0.5 / PI) + 1.5, np.arcsin(np.clip(qy * inv, -1.0, 1.0)) * (1.0 / PI) + 0.5

    def draw(self, lay, cx, cy, R, Q, Lc, gain=1.0):
        """Q: rows are the body's axes in (U, V, W); Lc: the light there; R: pixels per unit."""
        Rd = max(R, 0.8)
        dim = min(1.0, R / Rd) ** 2 * gain
        ext = Rd * self.BOUND * float(self.axes.max()) + 1.0
        win = lay.window(cx - ext, cx + ext, cy - ext, cy + ext)
        if win is None:
            return
        U, V = _uv(win, cx, cy, Rd)
        Ai = Q / self.axes[:, None]                         # shape = Ai @ (U, V, W)
        c1, c2, c3 = Ai[:, 0].tolist(), Ai[:, 1].tolist(), Ai[:, 2].tolist()
        dot = lambda a, b: a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
        alpha = dot(c3, c3)
        beta = U * dot(c1, c3) + V * dot(c2, c3)
        p2 = U * U * dot(c1, c1) + (U * V) * (2.0 * dot(c1, c2)) + V * V * dot(c2, c2) - beta * beta * (1.0 / alpha)
        inside = p2 < self.BOUND ** 2                        # rays that can touch the rock at all
        if not inside.any():
            return
        U, V = np.broadcast_to(U, p2.shape)[inside], np.broadcast_to(V, p2.shape)[inside]
        beta, p2 = beta[inside], np.maximum(p2[inside], 0.0)
        q0x, q0y, q0z = U * c1[0] + V * c2[0], U * c1[1] + V * c2[1], U * c1[2] + V * c2[2]
        m = self.map
        lvl = int(min(max(math.log2(max(m.tw / (6.9 * Rd), 1e-3)), 0.0), float(m.top)) + 0.5)
        coarse = min(m.top, lvl + 1)
        tau = beta * (-1.0 / alpha)                          # closest approach to the centre
        qx, qy, qz = q0x + tau * c3[0], q0y + tau * c3[1], q0z + tau * c3[2]
        # every radius lookup is filtered (and reads the radius channel alone, which is cheaper):
        # the walk and the shadow march decide the silhouette and the shading, and a nearest-texel
        # radius makes both hop as the rock turns.  (Not on a rock a few pixels across: there the
        # hops are not seen, and a field draws a dozen of those a frame.)
        rm, sm = m.channel(0), Rd >= 6.0
        rho = rm.tap(coarse, *self._lonlat(qx, qy, qz), smooth=sm)[..., 0]
        miss = np.sqrt(p2)
        cut = rho - miss                                     # > 0: the ray is inside the rock there
        steps = 2 if Rd < 4.0 else 3 if Rd < 9.0 else 4      # (a rock a few pixels across needs no more)
        for it in range(steps):
            tau = (np.sqrt(np.maximum(rho * rho - p2, 0.0) * alpha) - beta) * (1.0 / alpha)
            qx, qy, qz = q0x + tau * c3[0], q0y + tau * c3[1], q0z + tau * c3[2]
            u, v = self._lonlat(qx, qy, qz)
            if it < steps - 1:
                rho += (rm.tap(coarse, u, v, smooth=sm)[..., 0] - rho) * 0.8
        tex = m.tap(lvl, u, v, smooth=sm)
        cover = np.clip(np.maximum(cut, tex[..., 0] - np.maximum(rho, miss)) * (Rd * float(self.axes.mean())) + 0.5,
                        0.0, 1.0)
        rho = tex[..., 0]
        # normal in shape space: the radial direction tilted against the radius slopes
        inv = 1.0 / np.sqrt(np.maximum(qx * qx + qy * qy + qz * qz, 1e-6))
        wx, wy, wz = qx * inv, qy * inv, qz * inv
        c = np.sqrt(np.maximum(wx * wx + wz * wz, 0.02))
        ge, gn = tex[..., 1] / (rho * c), tex[..., 2] / rho
        nx = wx + ge * wz + gn * wy * wx / c
        ny = wy - gn * c
        nz = wz - ge * wx + gn * wy * wz / c
        Ls = Ai @ np.asarray(Lc)                            # the light carried into shape space
        a, b, cc = self.axes.tolist()
        lam = (nx * Ls[0] + ny * Ls[1] + nz * Ls[2]) / np.sqrt((nx / a) ** 2 + (ny / b) ** 2 + (nz / cc) ** 2)
        lit = np.clip(lam * 9.0, 0.0, 1.0)                  # airless: a hard terminator
        if Rd < 6.5:
            # a rock a few pixels across shows only its sunlit part: at that size a night side is
            # not a shape, just black cells - holes in the sky beside every rock of a field
            cover = cover * (lit + (1.0 - lit) * max(0.0, (Rd - 2.5) / 4.0))
        ls = (Ls / (float(np.linalg.norm(Ls)) or 1.0)).tolist()
        # cast shadows: is there rock toward the sun?  (They come in with size: a field of small
        # rocks is a dozen of these draws a frame, and on a rock a few pixels across they show nothing.)
        shade = min(1.0, (Rd - 4.0) / 4.0)
        for eps in (0.12, 0.34) if shade > 0.0 else ():
            sx, sy, sz = qx + ls[0] * eps, qy + ls[1] * eps, qz + ls[2] * eps
            over = rm.tap(coarse, *self._lonlat(sx, sy, sz), smooth=sm)[..., 0]
            over -= np.sqrt(sx * sx + sy * sy + sz * sz)
            lit *= 1.0 - shade * (1.0 - np.clip(0.5 - over * (14.0 / (1.0 + 6.0 * eps)), 0.0, 1.0))
        light = lit * (0.42 + 0.58 * np.clip(lam, 0.0, 1.0)) * self.expo + 0.003
        light *= tex[..., 3] * cover * dim
        pre = np.zeros(inside.shape + (3,), F32)
        pre[inside] = light[:, None] * self.colour
        al = np.zeros(inside.shape, F32)
        al[inside] = cover * min(1.0, dim)
        lay.over(win, pre, al)


# =============================================================================
# things that shine by themselves: comets and stars (additive light, no occlusion)
# =============================================================================
def _streak(noise, a, b):
    """Sample a tileable noise field at float texel coords (a >= 0, b), bilinear."""
    S = noise.shape[0]
    flat = noise.ravel()
    b = b - np.floor(b * (1.0 / S)) * S                     # wrap, then keep it non-negative
    i, j = a.astype(np.int32), b.astype(np.int32)
    fa, fb = a - i, b - j
    r0, r1, j0, j1 = (i % S) * S, ((i + 1) % S) * S, j % S, (j + 1) % S
    top = flat.take(r0 + j0)
    top += (flat.take(r0 + j1) - top) * fb
    bot = flat.take(r1 + j0)
    bot += (flat.take(r1 + j1) - bot) * fb
    top += (bot - top) * fa
    return top


def draw_comet(lay, hx, hy, S, tdir, Lt, noise, t, gain=1.0, bend=1.0, dust=1.0, ion=1.0):
    """A comet: a small green coma round a bright false nucleus, a straight blue ion tail of
    fine rays streaming directly away from the sun, and a broad, curved, pale-gold dust tail
    lagging to one side.  hx, hy: head; S: coma radius in pixels; tdir: the anti-sun direction
    on screen; Lt: visible tail length in coma radii; bend: which way (and how far) the dust
    tail curls."""
    ex = (Lt + 5.0) * S
    tx, ty = tdir
    side = (0.2 + abs(bend) * 0.5) * ex + 6 * S             # room for the dust tail's curl
    win = lay.window(min(hx, hx + tx * ex) - side, max(hx, hx + tx * ex) + side,
                     min(hy, hy + ty * ex) - side, max(hy, hy + ty * ex) + side)
    if win is None:
        return
    U, V = _uv(win, hx, hy, S)
    s = U * tx + V * ty                                     # along the tail, coma radii
    q = V * tx - U * ty                                     # across it
    # --- coma: squeezed on the sunward side, drawn out down the tail
    r2 = q * q + s * s * np.where(s < 0.0, 2.6, 0.35)
    coma = 1.0 / (1.0 + r2) ** 1.6
    out = (coma * (0.46 * gain))[..., None] * np.array([0.30, 0.90, 0.62], F32)
    out += (np.exp(r2 * -3.2) * (0.44 * gain))[..., None] * np.array([0.92, 1.0, 0.92], F32)
    sn = np.clip(s * (1.0 / Lt), 0.0, 1.0)
    ahead = np.clip(s * 2.0, 0.0, 1.0)
    fade = (1.0 - sn) ** 0.8
    # --- ion tail: narrow rays fanning from the head, a slow wave running down it
    wi = 0.55 + 0.085 * Lt * sn ** 0.85
    a = (q + 0.5 * wi * sn * np.sin(sn * 8.0 - t * 0.4)) / wi
    rays = _streak(noise, a * 7.0 + 128.0, sn * 9.0 - t * 0.5)
    rays = np.clip((rays - 0.36) * 3.6, 0.0, 1.3)
    ion_i = np.exp(-a * a) * np.exp(sn * -2.2) * fade * (0.22 + rays) * ahead
    out += (ion_i * (0.50 * ion * gain))[..., None] * np.array([0.30, 0.56, 1.0], F32)
    # --- dust tail: a broad curved fan, streaked along its length, banded across it
    wd = 0.9 + (0.12 + 0.10 * abs(bend)) * Lt * sn ** 0.7
    b = (q - bend * (0.08 * s + 0.42 * s * sn)) / wd
    grain = _streak(noise, b * 5.0 + 64.0, sn * 3.0 - t * 0.1 + 300.0)
    stria = _streak(noise, sn * 16.0 + b * 5.0 + 40.0, b * 1.5 - t * 0.2 + 200.0)
    dust_i = np.exp(-b * b) * np.exp(sn * -1.5) * fade * (0.2 + 0.8 * grain + 0.7 * stria) * ahead
    out += (dust_i * (0.36 * dust * gain))[..., None] * np.array([1.0, 0.84, 0.58], F32)
    lay.add(win, out)


def draw_star(lay, cx, cy, R, col, noise, t, gain=1.0, spikes=0.5, ang=0.3):
    """The glow of a nearby star: a tight aureole, a wide faint halo with slow corona rays,
    and soft four-point diffraction spikes.  (Its disc is a self-lit Sphere drawn on top.)"""
    Rg = max(R, 2.0)                                         # a far star is a faint soft point
    flux = min(1.0, R / Rg) ** 1.3 * gain
    if flux < 0.004:
        return
    ext = Rg * 10.0 + 4.0
    win = lay.window(cx - ext, cx + ext, cy - ext, cy + ext)
    if win is None:
        return
    U, V = _uv(win, cx, cy, Rg)
    r2 = U * U + V * V
    r = np.sqrt(r2)
    th = np.arctan2(V, U)
    rays = _streak(noise, th * (12.0 / PI) + 256.0, r * 0.8 + t * 0.2 + 64.0)
    glow = 0.62 / (1.0 + r2) ** 1.25 + (0.10 + 0.10 * rays) * np.exp(r * -0.30)
    c, s_ = math.cos(ang), math.sin(ang)
    p1, p2 = U * c + V * s_, V * c - U * s_                  # the spike axes
    wsp = max(0.35, 0.9 / Rg)
    spike = (np.exp(-(p2 / wsp) ** 2) / (1.0 + (p1 / 5.0) ** 2) + np.exp(-(p1 / wsp) ** 2) / (1.0 + (p2 / 5.0) ** 2))
    glow += spike * (spikes * 0.22) * np.exp(r * -0.12)
    glow *= np.clip(1.25 - r / 8.0, 0.0, 1.0)                # fade to nothing at the edge of the box
    lay.add(win, (glow * flux)[..., None] * np.array(col, F32))


def draw_pebbles(lay, x, y, r, col, shape, t, Lc, gain=1.0):
    """Many small rocks in one pass: lumpy, slowly turning silhouettes with a hard terminator.
    x, y, r: centres and radii in pixels; col (n, 3); shape (n, 6): turn phase, turn rate,
    elongation and three lump phases.  Rocks are stamped in buckets of like size, summed into
    the pixels they touch, and laid over the layer in one go."""
    W, H = lay.W, lay.H
    keep = (r > 0.05) & (x > -r - 2) & (x < W + r + 2) & (y > -r - 2) & (y < H + r + 2)
    if not keep.any():
        return
    x, y, r, col, shape = x[keep], y[keep], r[keep], col[keep], shape[keep]
    size = np.clip(np.ceil(r * 1.35 + 0.5).astype(np.int32), 1, 16)
    ix, iy = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
    where, cov, lum = [], [], []
    for k in np.unique(size):
        sel = np.flatnonzero(size == k)
        oy, ox = np.mgrid[-k:k + 1, -k:k + 1]
        ox, oy = ox.ravel()[None, :], oy.ravel()[None, :]
        rk = np.maximum(r[sel], 0.7)[:, None]
        dx = ox + (ix[sel] + 0.5 - x[sel])[:, None]
        dy = oy + (iy[sel] + 0.5 - y[sel])[:, None]
        a = (shape[sel, 0] + shape[sel, 1] * t)[:, None]
        ca, sa = np.cos(a), np.sin(a)
        # (a speck is drawn round: stretched, two pixels of rock read as a bright bar)
        el = 1.0 - (1.0 - shape[sel, 2]) * np.clip((r[sel] - 1.0) * 0.5, 0.0, 1.0)
        lx, ly = dx * ca + dy * sa, (dy * ca - dx * sa) / el[:, None]
        d = np.sqrt(lx * lx + ly * ly) / rk
        th = np.arctan2(ly, lx)
        facet = np.sin(3 * th + shape[sel, 5][:, None])
        lump = (1.0 + 0.17 * np.sin(2 * th + shape[sel, 3][:, None]) + 0.12 * facet
                + 0.07 * np.sin(5 * th + shape[sel, 4][:, None]))
        cover = np.clip((lump - d) * rk + 0.5, 0.0, 1.0) * np.minimum(1.0, r[sel] / 0.7)[:, None] ** 2
        nz = np.sqrt(np.clip(1.0 - (d / lump) ** 2, 0.0, 1.0))
        lam = (dx * Lc[0] + dy * Lc[1]) / (rk * lump) + nz * Lc[2] + 0.25 * facet * (1 - nz)
        day = np.clip(lam * 6.0, 0.0, 1.0)
        lit = day * (0.36 + 0.44 * np.clip(lam, 0.0, 1.0)) + 0.004
        # a speck shows only its lit part: one black pixel beside a grey one is not a night side,
        # just a hole in the sky
        cover *= day + (1.0 - day) * np.clip((r[sel] - 1.2) * (1.0 / 1.6), 0.0, 1.0)[:, None]
        # mottled, like the detailed rocks they stand in for
        lit *= 1.0 + 0.24 * (np.sin(lx / rk * 2.3 + shape[sel, 3][:, None])
                             * np.sin(ly / rk * 2.9 + shape[sel, 4][:, None]))
        px, py = ix[sel][:, None] + ox, iy[sel][:, None] + oy
        ok = (cover > 0.003) & (px >= 0) & (px < W) & (py >= 0) & (py < H)
        where.append((py * W + px)[ok])
        cov.append(cover[ok])
        lum.append((cover * lit)[ok][:, None] * np.broadcast_to(col[sel][:, None, :], cover.shape + (3,))[ok])
    where = np.concatenate(where)
    if not len(where):
        return
    cov, lum = np.concatenate(cov), np.concatenate(lum)
    y0, y1 = int(where.min()) // W, int(where.max()) // W + 1
    xs = where % W
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    local = (where // W - y0) * (x1 - x0) + (xs - x0)       # pixel index inside the touched box
    n = (y1 - y0) * (x1 - x0)
    al = np.bincount(local, cov, n).reshape(y1 - y0, x1 - x0)
    pre = np.stack([np.bincount(local, lum[:, c], n) for c in range(3)], -1).reshape(y1 - y0, x1 - x0, 3)
    pre *= (gain / np.maximum(al, 1.0))[..., None]           # where rocks overlap, average them
    win = lay.window(x0, x1 - 1, y0, y1 - 1)
    lay.over(win, pre.astype(F32), (np.minimum(al, 1.0) * min(1.0, gain)).astype(F32))


def draw_streak(lay, x0, y0, x1, y1, width, col):
    """A soft smear of light from (x0, y0) to (x1, y1): brightest toward its head (x1, y1),
    feathered across and at both ends."""
    pad = width * 3.0 + 2.0
    win = lay.window(min(x0, x1) - pad, max(x0, x1) + pad, min(y0, y1) - pad, max(y0, y1) + pad)
    if win is None:
        return
    L = math.hypot(x1 - x0, y1 - y0) or 1.0
    ux, uy = (x1 - x0) / L, (y1 - y0) / L
    U, V = _uv(win, x0, y0, 1.0)
    along = (U * ux + V * uy) * (1.0 / L)                    # 0 at the tail, 1 at the head
    across = (V * ux - U * uy) * (1.0 / width)
    body = np.clip(along * 1.4, 0.0, 1.0) ** 1.5 * np.clip((1.06 - along) * 9.0, 0.0, 1.0)
    lay.add(win, (np.exp(-across * across) * body)[..., None] * np.array(col, F32))
