# SPDX-License-Identifier: AGPL-3.0-or-later
"""The night sky over the HYDROPONICS BAY: what the bay's glass vault shows.

Everything here is closed-form per pixel, so it costs a few dozen numpy ops
over the sky region and is naturally smooth:

  * a zenith-to-horizon gradient with the moon's glow and a faint galactic band;
  * stars that live on the celestial sphere (they slide as the path turns);
  * the moon: a shaded sphere with a small albedo map (maria, ray craters), a
    terminator that follows the phase, earthshine on the dark limb;
  * thin clouds on a plane high above, silvered where they pass the moon;
  * the vault itself: every sky ray is intersected with a long glass barrel
    whose ribs and diagonal braces stride overhead as the camera walks;
  * a far line of tree tops, and the mist that lies on the horizon.
"""

import math

import numpy as np

from ..util import periodic_noise

MOONCOL = np.array([1.0, 0.95, 0.84], np.float32)
VAULT_R = 64.0        # radius of the glass barrel (m)
VAULT_Y = -18.0       # height of its axis (below the floor: we walk under a shallow arch)
RIB = 18.0            # spacing of the arches along the bay (m)
BAY = math.radians(7.5)   # angular width of one pane row
MARIA = 0.30          # how much darker the seas are than the highlands (the eye sees a pearl with soft grey seas)


def moon_albedo(n=96):
    """A small map of the near side: dark maria, bright highlands, a few ray craters."""
    v, u = np.mgrid[0:n, 0:n].astype(np.float64)
    u = (u + 0.5) / n * 2 - 1
    v = 1 - (v + 0.5) / n * 2                        # +v is lunar north
    warp = periodic_noise(n, n, beta=2.2, seed=11).astype(np.float64) - 0.5
    warp2 = periodic_noise(n, n, beta=2.2, seed=12).astype(np.float64) - 0.5
    uu, vv = u + warp * 0.16, v + warp2 * 0.16
    alb = 0.86 + 0.10 * (periodic_noise(n, n, beta=1.6, seed=13) - 0.5)
    maria = [(-0.56, 0.16, 0.30, 0.50), (-0.24, 0.50, 0.29, 0.26), (0.22, 0.42, 0.19, 0.19),      # Procellarum,
             (0.38, 0.14, 0.23, 0.19), (0.68, 0.30, 0.11, 0.10), (0.60, -0.08, 0.14, 0.17),       # Imbrium, ...
             (0.42, -0.24, 0.10, 0.10), (-0.18, -0.36, 0.23, 0.19), (-0.48, -0.38, 0.12, 0.11),
             (0.02, 0.78, 0.46, 0.06), (0.05, 0.20, 0.09, 0.07), (-0.38, -0.08, 0.16, 0.20)]
    dark = np.zeros_like(alb, dtype=np.float64)
    for cx, cy, rx, ry in maria:
        d = np.sqrt(((uu - cx) / rx) ** 2 + ((vv - cy) / ry) ** 2)
        dark = np.maximum(dark, 1.0 / (1.0 + np.exp((d - 1.0) * 9.0)))
    alb = alb * (1 - MARIA * dark)
    for cx, cy, r, gain in [(-0.10, -0.68, 0.055, 0.22), (-0.33, 0.13, 0.05, 0.20), (-0.60, 0.12, 0.035, 0.16),
                            (-0.67, 0.38, 0.03, 0.26), (0.30, -0.55, 0.04, 0.10)]:          # Tycho, Copernicus, ...
        d = np.hypot(u - cx, v - cy)
        ang = np.arctan2(v - cy, u - cx)
        rays = (0.5 + 0.5 * np.cos(ang * 9 + cx * 40)) ** 3 * np.exp(-d / (r * 9)) * 0.45
        alb = alb + gain * (np.exp(-(d / r) ** 2) + rays * (d > r))
    return np.clip(alb, 0.3, 1.08).astype(np.float32)


class Sky:
    def __init__(self, rng):
        self.rng = rng
        seed = int(rng.integers(1 << 30))
        self.cloud = periodic_noise(256, 256, beta=3.0, seed=seed)
        # the moon's map at several sizes: sampling one whose texels match the pixels keeps the
        # face steady as the disc drifts (a fine map would crawl)
        a = moon_albedo()
        self.albedo = [a]
        while self.albedo[-1].shape[0] > 12:
            b = self.albedo[-1]
            self.albedo.append((b[0::2, 0::2] + b[1::2, 0::2] + b[0::2, 1::2] + b[1::2, 1::2]) * 0.25)
        n = 2600
        az = rng.uniform(0, 2 * math.pi, n)
        el = np.arcsin(rng.uniform(0.0, 0.82, n))                 # uniform over the visible cap
        self.sdir = np.stack([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)], 1).astype(np.float32)
        self.smag = (rng.uniform(0.0, 1.0, n) ** 3.0 * 0.8 + 0.09).astype(np.float32)
        self.sph = rng.uniform(0, 6.28, n).astype(np.float32)
        self.sfreq = rng.uniform(0.5, 1.8, n).astype(np.float32)
        tint = rng.uniform(0, 1, (n, 1))
        self.scol = (np.array([0.75, 0.85, 1.0]) * (1 - tint) + np.array([1.0, 0.88, 0.72]) * tint).astype(np.float32)
        mw = np.array([0.35, 0.5, -0.8])
        self.mwn = (mw / np.linalg.norm(mw)).astype(np.float32)    # normal of the galactic plane
        # more faint stars inside the band
        self.smag *= (1.0 + 1.2 * np.exp(-((self.sdir @ self.mwn) / 0.18) ** 2)).astype(np.float32)
        # far tree line: two ridged profiles around the horizon (tan-elevation units)
        k = 1024
        r1 = periodic_noise(1, k, beta=1.7, seed=seed + 1)[0]
        r2 = periodic_noise(1, k, beta=1.2, seed=seed + 2)[0]
        self.ridge = (0.018 + 0.05 * r1 + 0.03 * np.abs(r2 - 0.5) * 2 * (r1 > 0.35)).astype(np.float32)
        self.cover = 0.3
        self.drift = np.zeros(2)
        self.mark = None
        self.W = 0

    def resize(self, W, H, f):
        self.W, self.H, self.f = W, H, f
        self.xr = ((np.arange(W, dtype=np.float32) + 0.5 - W / 2) / f)[None, :]
        self.ypix = np.arange(H, dtype=np.float32) + 0.5
        # (about one star to thirty pixels of sky at most: on a small screen a pixel is a big patch of sky, and
        # the whole catalogue would turn it to snow)
        self.nstar = int(np.clip(0.17 * f * f, 120, len(self.sdir)))

    def update(self, dt, t):
        self.drift = (self.drift + np.array([0.9, 0.35]) * dt) % 256.0      # (the cloud texture's period)
        self.cover = 0.34 + 0.2 * math.sin(t * 0.011 + 1.0) + 0.1 * math.sin(t * 0.027)

    # ------------------------------------------------------------------ render
    def draw(self, img, rows, cam, moon, t, look, soft=1.0, win=None):
        """Paint sky rows [0, rows) of img.  Also leaves `self.mist` (W, 3): the colour of
        the haze along the horizon, which the garden uses to fog everything else.
        `soft` < 1 dims the diffuse glows (clouds, haze): the ASCII renderer wants a quiet sky.
        `win` = (y0, y1, x0, x1) paints only that window (the one round the moon, see Garden._sky), its
        edges feathered into what img holds there."""
        W, f = cam.W, cam.f
        y0, y1, x0, x1 = (0, rows, 0, W) if win is None else win
        cs, sn = cam.cs, cam.sn
        xr = self.xr[:, x0:x1]
        yr = ((cam.hor - self.ypix[y0:y1]) / f)[:, None]
        dX = xr * cs + sn                       # world-space ray (camera-space z = 1)
        dZ = cs - xr * sn
        inv = 1.0 / np.sqrt(xr * xr + yr * yr + 1.0)
        sinel = yr * inv
        mx, my, mz = moon.dir
        I = moon.light
        cosm = (dX * mx + yr * my + dZ * mz) * inv
        g1 = np.exp((cosm - 1.0) * 9.0)
        g2 = np.exp((cosm - 1.0) * 140.0)
        zen = np.asarray(look["zenith"], np.float32)
        hzc = np.asarray(look["horizon"], np.float32)
        k = np.exp(np.clip(sinel, 0.0, 1.0) * (-1.0 / 0.21))
        sky = zen + (hzc - zen) * k[..., None]
        sky += (I * soft * (0.075 * g1 + 0.30 * g2))[..., None] * (MOONCOL * np.array([0.8, 0.9, 1.1], np.float32))
        # galactic band, washed out near the moon
        dm = (dX * self.mwn[0] + yr * self.mwn[1] + dZ * self.mwn[2]) * inv
        band = np.exp(-(dm * (1.0 / 0.15)) ** 2) * (0.75 + 0.25 * np.sin(dX * 9.0 + dZ * 5.0))
        sky += (band * (1.0 - 0.8 * np.minimum(1.0, I * g1 * 1.6)) * np.clip(sinel * 5.0, 0, 1))[..., None] \
            * np.asarray(look["milky"], np.float32)
        # ---- clouds on a plane far above (computed first: they veil stars and moon)
        iy = 1.0 / np.maximum(yr, 0.035)
        kc = f / 3.6 * 0.5
        U = dX * iy * kc + (cam.cz * 0.02 + self.drift[0])
        V = dZ * iy * kc + self.drift[1]
        tex = self.cloud
        n1 = tex[V.astype(np.int32) & 255, U.astype(np.int32) & 255]
        n2 = tex[(V * 2.7 + 31.0).astype(np.int32) & 255, (U * 2.7 + 77.0).astype(np.int32) & 255]
        dens = np.clip((n1 * 0.68 + n2 * 0.32 - (0.72 - self.cover * 0.5)) * 3.2, 0.0, 1.0)
        dens *= np.clip(yr * 7.0 - 0.15, 0.0, 1.0) * look["clouds"]
        # ---- stars
        self._stars(sky, cam, t, dens, g1 * I, y0, x0)
        # ---- the moon
        self._moon(sky, cam, moon, y0, x0)
        ccol = (np.asarray(look["cloud"], np.float32) * (0.45 + 0.55 * I)
                + (I * (0.16 * g1 + 0.36 * g2))[..., None] * MOONCOL) * soft
        sky += (ccol - sky * 0.55) * dens[..., None]
        # ---- the vault: intersect each ray with the glass barrel
        if look["ribs"] > 0 and y1 - y0 > 2 and x1 - x0 > 2:
            a = dX * dX + yr * yr
            ey = cam.eye - VAULT_Y
            b2 = cam.cx * dX + ey * yr
            tt = (np.sqrt(b2 * b2 - a * (cam.cx * cam.cx + ey * ey - VAULT_R * VAULT_R)) - b2) / np.maximum(a, 1e-6)
            u = (cam.cz % RIB + tt * dZ) * (1.0 / RIB)
            v = np.arctan2(cam.cx + tt * dX, ey + tt * yr) * (1.0 / BAY)
            line = 0.0
            for w, wid, amp in ((u, 1.5, 1.0), (v, 0.9, 0.55), (u + 0.5 * v, 0.8, 0.4), (u - 0.5 * v, 0.8, 0.4)):
                d = np.abs(w - np.rint(w))
                fw = np.empty_like(d)                        # pattern units per pixel (finite differences)
                gx = np.abs(np.diff(w, axis=1))
                gy = np.abs(np.diff(w, axis=0))
                fw[:, :-1] = gx
                fw[:, -1] = gx[:, -1]
                fw[:-1] += gy
                fw[-1] += gy[-1]
                line = line + amp * np.clip(wid - d / np.maximum(fw, 1e-6), 0.0, 1.0) * (fw < 0.45)
            rib = np.minimum(line, 1.0) * np.exp(tt * (-1.0 / 120.0)) * np.clip(yr * 30.0, 0, 1) * look["ribs"]
            # steel against the sky: a faint pale line on the dark, a dark bar across the moon and its clouds
            sky *= (1.0 - 0.55 * rib)[..., None]
            sky += (rib * (0.9 + 2.0 * I * g1) * soft)[..., None] * np.asarray(look["rib"], np.float32)
        # ---- far tree line, then the mist that lies on the horizon
        azc = (cam.yaw + np.arctan(xr[0])) * (1024.0 / (2 * math.pi))
        ridge = self.ridge[azc.astype(np.int32) & 1023] * look["treeline"]
        far = np.clip((ridge[None, :] - yr) * f + 0.5, 0.0, 1.0)[..., None]
        sky += (np.asarray(look["far"], np.float32) - sky) * far
        mist0 = np.asarray(look["mist"], np.float32) * (0.3 + 0.7 * I)
        tau = look["haze"] / np.maximum(sinel, 0.012)
        Tm = np.exp(-tau)[..., None]
        mist = mist0 * (1.0 + (2.2 * g1)[..., None] * I) * (0.5 + 0.5 * soft)
        sky = sky * Tm + mist * (1.0 - Tm)
        if win is None:
            img[:rows] = sky
            self.mist = mist[-1]
            return
        # (a window: weight 1 inside, falling to 0 over its last few pixels, except where it meets the frame's edge)
        e = 4.0
        wy = np.minimum((np.arange(y1 - y0) + 1.0) / e if y0 > 0 else 1.0, (y1 - y0 - np.arange(y1 - y0)) / e
                        if y1 < rows else 1.0)
        wx = np.minimum((np.arange(x1 - x0) + 1.0) / e if x0 > 0 else 1.0, (x1 - x0 - np.arange(x1 - x0)) / e
                        if x1 < W else 1.0)
        wgt = np.clip(np.broadcast_to(wy, (y1 - y0,))[:, None] * np.broadcast_to(wx, (x1 - x0,))[None, :], 0, 1)
        reg = img[y0:y1, x0:x1]
        reg += (sky - reg) * wgt[..., None].astype(np.float32)

    def _stars(self, sky, cam, t, dens, glare, oy=0, ox=0):
        """Add the stars to `sky`, which is the frame's window from row oy, column ox."""
        W, f = cam.W, cam.f
        rows, w = sky.shape[:2]
        d = self.sdir[:self.nstar]
        xc = d[:, 0] * cam.cs - d[:, 2] * cam.sn
        zc = d[:, 0] * cam.sn + d[:, 2] * cam.cs
        ok = zc > 0.15
        zs = np.where(ok, zc, 1.0)
        sx = W / 2 + f * xc / zs - 0.5 - ox
        sy = cam.hor - f * d[:, 1] / zs - 0.5 - oy
        ok &= (sx >= 0) & (sx < w - 1) & (sy >= 0) & (sy < rows - 1)
        if not ok.any():
            return
        sx, sy = sx[ok], sy[ok]
        x0, y0 = sx.astype(np.int32), sy.astype(np.int32)
        fx, fy = sx - x0, sy - y0
        k = np.flatnonzero(ok)
        mag = self.smag[k] * (0.72 + 0.28 * np.sin(t * self.sfreq[k] + self.sph[k]))        # a slow twinkle
        mag = mag * (1.0 - 0.85 * dens[y0, x0]) * np.clip(1.0 - 1.6 * glare[y0, x0], 0.0, 1.0)
        col = self.scol[k] * mag[:, None]
        np.add.at(sky, ((sy + 0.5).astype(np.int32), (sx + 0.5).astype(np.int32)), col)      # crisp single pixels

    def _moon(self, sky, cam, moon, oy=0, ox=0):
        """Paint the moon into `sky`, the frame's window from row oy, column ox (moon.sx, moon.sy and
        self.mark are in frame pixels)."""
        W, f = cam.W, cam.f
        rows, w = sky.shape[:2]
        mx, my, mz = moon.dir
        xc = mx * cam.cs - mz * cam.sn
        zc = mx * cam.sn + mz * cam.cs
        moon.sx = moon.sy = None
        self.mark = None
        if zc < 0.2:
            return
        sx = W / 2 + f * xc / zc
        sy = cam.hor - f * my / zc
        moon.sx, moon.sy = sx, sy
        R = moon.radius
        x0, x1 = int(max(ox, math.floor(sx - R - 1))), int(min(ox + w, math.ceil(sx + R + 2)))
        y0, y1 = int(max(oy, math.floor(sy - R - 1))), int(min(oy + rows, math.ceil(sy + R + 2)))
        if x0 >= x1 or y0 >= y1:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        u = (xx + 0.5 - sx) / R
        v = (sy - yy - 0.5) / R
        r2 = u * u + v * v
        cov = np.clip((1.0 - np.sqrt(r2)) * R + 0.5, 0.0, 1.0)
        w = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
        # the map is tilted a little, as the moon is when it stands low
        ca, sa = math.cos(moon.tilt), math.sin(moon.tilt)
        tu, tv = u * ca - v * sa, u * sa + v * ca
        tex = next((a for a in reversed(self.albedo) if a.shape[0] >= 2.4 * R), self.albedo[0])
        n = tex.shape[0]
        fu = np.clip((tu + 1) * 0.5 * n - 0.5, 0, n - 1.001)
        fv = np.clip((1 - tv) * 0.5 * n - 0.5, 0, n - 1.001)
        iu, iv = fu.astype(np.int32), fv.astype(np.int32)
        fu, fv = fu - iu, fv - iv
        alb = ((tex[iv, iu] * (1 - fu) + tex[iv, iu + 1] * fu) * (1 - fv)
               + (tex[iv + 1, iu] * (1 - fu) + tex[iv + 1, iu + 1] * fu) * fv)
        s = moon.sun                                    # direction of the sun, moon-centred (x right, y up, z to us)
        lit = np.clip((u * s[0] + v * s[1] + w * s[2]) * 3.5 + 0.12, 0.0, 1.0)
        # where the lit face is dark sea: what the ASCII renderer marks (Garden._ascii), the rest of the face it
        # leaves as plain bright cells
        self.mark = (y0, x0, np.clip((0.8 - alb) * 3.2, 0.0, 1.0) * np.clip(lit * 1.6 - 0.4, 0.0, 1.0) * (cov > 0.98))
        shade = alb * (lit * (0.80 + 0.20 * w) + 0.035)
        earthshine = np.array([0.012, 0.018, 0.035], np.float32)
        col = shade[..., None] * MOONCOL * 0.97 + ((1 - lit) * alb)[..., None] * earthshine
        reg = sky[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
        # the lit part covers the sky; the dark part hides the stars behind it but not the glow of the air in
        # front of it (or a crescent would sit in a black hole punched into its own halo)
        back = np.minimum(reg, reg.mean((0, 1)) * 1.1)
        reg += (col + back * (0.9 * (1.0 - lit))[..., None] - reg * 0.9) * cov[..., None]
