# SPDX-License-Identifier: AGPL-3.0-or-later
"""POOL ROOMS - an endless, empty, softly humming tiled pool complex.

The camera drifts along the centre lines of an infinite lattice of rooms (poolrooms_world: every
room is built from a hash of its coordinates, so the place never repeats in an obvious way) and
turns at room centres, a little more often toward rooms that hold something worth seeing - more
so the longer it has been since the last water slide - and rarely back into rooms it has lately
walked through.  It notices things (a slide, a waterfall, a skylight) from a few rooms away, eases
its gaze toward them and slows as it passes, and lets them go by at the side when they come
close; in a set-piece room it lingers at the crossing; in a lazy river it sinks to the water and
floats along.  A slide hall is an event: the walk comes to rest at its crossing, the gaze turns
to the top of a slide, rests there, glides slowly down its course to the splash pool, rests
again, and only then moves on (always after a while without one, now and then when slide halls
follow close on each other, never twice running at the same hall).  Once in a long while, in the
hall of the two covered slides, it takes one instead (poolrooms_ride): a slow drift down the
inside of the tube, a plunge into its splash pool, and up through the surface beside it.

The picture comes from a sector raycaster (poolrooms_render) plus analytic primitives for
free-standing objects (poolrooms_prims).  The half-block mode shows it as it is: white tile,
turquoise water, soft even light.  The ASCII mode is a rendition of its own, a toned drawing:
every character cell stands on a dimmed tone of the true picture (so daylight, dusk and night
look like themselves, and a white hall stays comfortable in a dark room), plain tile carries no
glyph at all, the tile joints and the edges of the architecture are thin strokes written in the
glyph of their direction, a shade darker than the tone (they give way to the tone while they
sweep past faster than the glyph grid can follow), water is written in a ramp of waves that the
caustics move through, lamps and glints in the dense end of the ramp, and free-standing things
in glyphs that follow their form - which is what makes a slide read at a glance.  It arrives on
the ship's feed like a channel from somewhere else.
"""

import math

import numpy as np

from . import poolrooms_prims as prims
from . import poolrooms_ride as tube
from .base import Scene
from .poolrooms_render import CAUSTICS, LOOKS, Renderer
from .poolrooms_world import ARCHE_NAMES, EYE, NW, P, PASTELS, RAD, SLIDES, World

DIRS = ((1, 0, "E"), (0, 1, "S"), (-1, 0, "W"), (0, -1, "N"))      # heading quarter-turns: 0 = east
STROKES = np.array([ord(c) for c in " -/\\|"], np.uint32)           # glyph of a stroke by its direction class
WAVES = np.arange(128, dtype=np.uint32)                              # classic ramp -> water ramp
for _a, _b in zip(" .:-=+*#%@", " .-~~=≈*%@"):
    WAVES[ord(_a)] = ord(_b)
SIGN_INK = {"daylight": (0.35, 0.6, 1.0), "night swim": (0.35, 0.75, 1.0), "vapor dusk": (0.6, 0.55, 1.0)}
ASCII_SAT = {"daylight": 1.7, "night swim": 1.25, "vapor dusk": 1.5}  # colour boost of the ASCII rendition
# ASCII cell backgrounds, from the true picture: gain, contrast exponent, vibrance (colours are
# dimmed less than white tile, which has to stay comfortable in a dark bedroom) and saturation
TONE = {"daylight": (0.46, 1.9, 0.7, 1.7), "night swim": (0.36, 0.8, 0.2, 1.1),
        "vapor dusk": (0.50, 1.9, 0.7, 2.0)}
# ...and the strokes drawn on them (edges, joints): colour = tone * (1 + (mul - 1) * strength) + add * strength
STROKE = {"daylight": (0.25, 0.0), "night swim": (2.2, 0.05), "vapor dusk": (0.25, 0.0)}
SPEED = 0.85                                                          # cells per second
TURN, GAZE = 0.32, 0.25                                               # most radians per second: body, eyes
RIDE_IN, RIDE_TIME, RIDE_OUT = 3.0, 26.0, 4.5                         # seconds: dissolve in, the ride, surfacing
PLUNGE = 27.0                                                         # seconds into the ride: under the splash pool
# the long look at a slide: seconds resting on its top, seconds per cell gliding down it, seconds on the splash
TOUR_TOP, TOUR_RUN, TOUR_END = 3.0, 1.6, 4.5
RIDE_GAP = 420.0                                                      # at least this long between rides
MEMORY = 72                                                           # rooms the walk remembers
TOUR_GAP = 150.0                                                      # a long look in every slide hall after this long


def _wrap(a):
    return (a + math.pi) % math.tau - math.pi


class PoolRooms(Scene):
    key = "poolrooms"
    title = "POOL ROOMS"
    subtitle = "interdimensional cable, channel 3"
    kind = "pixels"
    variants = ("daylight", "night swim", "vapor dusk", "channel surf")
    ambience = "pool"
    bgfill = 0.3
    floor = 0.05
    edges = 1.1

    def __init__(self, app=None, seed=None):
        super().__init__(app, seed)
        self.world = World(int(self.rng.integers(1 << 30)))
        self.ren = Renderer()
        self.win = None
        self.win_centre = None
        self.px, self.py = 6.5, 6.5
        q = next((q for q in range(4) if self.world.passable(0, 0, DIRS[q][2])), 0)
        self.heading = self.head_v = self.target_heading = q * math.pi / 2
        self.armed = False                      # a turn is chosen each time a room centre is reached
        self.linger = 0.0                       # seconds left standing at the crossing of a set piece
        self.pending = 0                        # the turn to make when the lingering is over
        self.eye = EYE
        self.speed_k = 1.0
        self.yaw = self.yaw_v = self.gaze = 0.0  # gaze offset toward a point of interest (smoothed twice)
        self.pitch = self.pitch_v = 0.0
        self.att = None                         # world position of the thing being looked at
        self.att_next = 0.0
        self.tour = None                        # a slow look down a slide: [points, lengths, phase, seconds in it]
        self.tour_pick = None                   # debug: which of a hall's slides the next look takes
        self.tour_last = -1e9                   # when the last long look began, and in which room
        self.tour_room = None
        self.drought = 60.0                     # seconds since the walk last entered a slide room
        self.recent = []                        # rooms walked through lately (the last 72): no need to go back
        self.river_run = 0                      # rooms spent on the lazy river in a row
        self.river_rest = 0.0                   # seconds before a river tempts again
        self.rush_next = 0.0
        self.rush_level = 0.0
        self.ride = None                        # a ride down a slide: [start time, colour, seed, landed, splash]
        self.mix = 0.0                          # how much of the last picture was the inside of the slide
        self._last_cam = None                   # (time, x, y, view angle) of the last picture
        self.ride_last = -RIDE_GAP * 0.5
        self.hold = False                       # debug: stand still (see view())
        self.look = "daylight"
        self.tone = None                        # ASCII: the background tone of every cell (h, w, 3)
        self.surf_next = 75.0
        self.static_t = -10.0
        self.osd_t = 0.0
        self.channel = 3
        self.on_variant()

    def on_enter(self):
        self.osd_t = self.t
        self.rush_level = 1.0                   # make the next report reach the (possibly new) sound layer

    def on_variant(self):
        v = self.variant_name
        if v != "channel surf":
            self.look = v
        self.osd_t = self.t
        self.static_t = self.t

    def resize(self, w, h):
        self.ren.resize(w, h * 2)

    # -------------------------------------------------------------- world window
    def _window(self):
        centre = (math.floor(self.px / P), math.floor(self.py / P))
        if self.win is None or centre != self.win_centre:
            self.win = self.world.window(*centre)
            prims.prepare(self.win)
            self.win_centre = centre
            self.wox = (centre[0] - RAD) * P - 1        # world = window-local + (wox, woy)
            self.woy = (centre[1] - RAD) * P - 1
        return self.win

    def _phase(self, k):
        return (k * self.wox) % math.tau, (k * self.woy) % math.tau

    # -------------------------------------------------------------- the walk
    def _choose(self, room):
        """At a room centre: carry on or turn, preferring ways that lead somewhere interesting."""
        w = self.world
        q = int(round(self.target_heading / (math.pi / 2))) % 4
        keen = min(1.3, 0.15 + self.drought / 200.0)    # the longer without a slide, the keener
        opts = []
        for dq, base in ((0, 0.56), (1, 0.22), (-1, 0.22)):
            dx, dy, side = DIRS[(q + dq) % 4]
            if not w.passable(room[0], room[1], side):
                continue
            # (back into a room walked through lately only reluctantly, and a little reluctantly into
            # one seen in the last half hour: the complex is endless, and a walk that keeps coming
            # round the same few rooms stops feeling like it)
            nxt = (room[0] + dx, room[1] + dy)
            k = base * (0.25 if nxt in self.recent[-24:] else 0.6 if nxt in self.recent else 1.0)
            for step, wgt in ((1, 0.9), (2, 0.4)):
                r = (room[0] + dx * step, room[1] + dy * step)
                a = w.arche(*r)
                if r in self.recent[-24:] or (a == "river" and self.river_rest > 0):
                    continue
                k += base * wgt * w.interest(*r) * (keen if a in SLIDES else 1.0)
            if dq == 0 and w.arche(*room) == "river" and w.arche(room[0] + dx, room[1] + dy) == "river":
                k *= max(1.0, 3.4 - 0.6 * self.river_run)     # stay with a lazy river for a while
            opts.append((k, dq))
        if not opts:
            return 2                            # dead end: turn back
        r = self.rng.random() * sum(k for k, _ in opts)
        for k, dq in opts:
            r -= k
            if r <= 0:
                return dq
        return opts[-1][1]

    def _walkable(self, win, x, y):
        """Can the walk go over this spot (window coordinates)?  Deck, or a wadeable channel."""
        xi, yi = int(math.floor(x)), int(math.floor(y))
        if not (0 <= xi < NW and 0 <= yi < NW):
            return False
        return -0.35 <= float(win.F2[yi, xi]) <= 0.02 and float(win.C2[yi, xi]) >= 0.75

    def _attend(self, win):
        """Pick the most interesting visible thing ahead to look at.  Things are best seen from a few
        rooms' width away: close by they fill the picture whichever way the eyes turn, and a stare
        at them from a step away is a stare at a tiled wall - so interest fades in from 2 to 5 cells."""
        pois = win.pois
        if not len(pois):
            return None
        lx, ly = self.px - self.wox, self.py - self.woy
        dx, dy = pois[:, 0] - lx, pois[:, 1] - ly
        d = np.hypot(dx, dy)
        rel = (np.arctan2(dy, dx) - self.target_heading + math.pi) % math.tau - math.pi
        score = (pois[:, 3] / (1.0 + (d / 7.0) ** 2) * np.clip((d - 2.0) / 3.0, 0.0, 1.0)
                 * (np.abs(rel) < 1.9) * (d < 17.0))
        for i in np.argsort(-score)[:3]:
            if score[i] < 0.12:
                break
            # line of sight on the cell grid (it is enough for a glance)
            n = int(d[i] * 2) + 2
            ts = (np.arange(1, n) / n)
            xs = np.clip((lx + dx[i] * ts).astype(int), 0, NW - 1)
            ys = np.clip((ly + dy[i] * ts).astype(int), 0, NW - 1)
            if not (win.F2[ys, xs] > 2.5).any():
                return (pois[i, 0] + self.wox, pois[i, 1] + self.woy, pois[i, 2], float(pois[i, 3]))
        return None

    def update(self, dt):
        super().update(dt)
        t = self.t
        if self.variant_name == "channel surf":
            self.surf_next -= dt
            if self.surf_next <= 0:
                self.surf_next = self.rng.uniform(60, 120)
                names = [n for n in LOOKS if n != self.look]
                self.look = names[self.rng.integers(len(names))]
                self.static_t = t
                self.osd_t = t
                self.channel = int(self.rng.integers(2, 99))
        win = self._window()
        CAUSTICS.warm()
        if self.ride is not None:
            self._riding(dt, win)
            return
        if self.hold:
            return
        w = self.world
        # build the rooms the next window will need ahead of time, one per frame, so that
        # re-centring the window never makes a frame late
        q = int(round(self.target_heading / (math.pi / 2))) % 4
        cx, cy = self.win_centre
        for k in range(-RAD, RAD + 1):
            r = (cx + DIRS[q][0] * (RAD + 1) + abs(DIRS[q][1]) * k, cy + DIRS[q][1] * (RAD + 1) + abs(DIRS[q][0]) * k)
            if r not in w.cache:
                w.room(*r)
                break
        # ---- turning: eased in and out (two smoothing stages), walking pauses while it turns
        a = min(1.0, dt * 1.2)
        self.head_v += max(-TURN * dt, min(TURN * dt, _wrap(self.target_heading - self.head_v) * a))
        self.heading += _wrap(self.head_v - self.heading) * a
        turn_err = _wrap(self.target_heading - self.heading)
        hx, hy = math.cos(self.target_heading), math.sin(self.target_heading)
        lx, ly = self.px - self.wox, self.py - self.woy
        if self.linger <= 0 and abs(turn_err) < 0.3 and not self._walkable(win, lx + hx * 0.8, ly + hy * 0.8):
            self.target_heading += math.pi      # never walk into anything: turn back instead
            self.armed = True
            return
        # (no walking while the body turns, nor while the eyes are still far behind the way to go)
        speed = (SPEED * max(0.0, 1.0 - abs(turn_err) / 0.6) * self.speed_k
                 * min(1.0, max(0.0, (2.0 - abs(self.yaw)) / 0.7)))
        self.px += hx * speed * dt
        self.py += hy * speed * dt
        # keep on the walkway centre line, with a slight drift
        lat = 0.35 * math.sin(t * 0.11)
        room = (math.floor(self.px / P), math.floor(self.py / P))
        if abs(hx) > 0.5:
            self.py += (room[1] * P + 6.5 + lat - self.py) * min(1.0, dt * 0.8)
        else:
            self.px += (room[0] * P + 6.5 + lat - self.px) * min(1.0, dt * 0.8)
        # ---- at a room centre: maybe linger, then carry on or turn
        dc = max(abs(self.px - room[0] * P - 6.5), abs(self.py - room[1] * P - 6.5))
        self.drought += dt
        self.river_rest -= dt
        slides = w.arche(*room) in SLIDES
        if dc > 1.9:
            self.armed = True
        elif dc < (1.5 if slides else 0.4) and self.armed:
            # (a slide hall is a set piece: the walk comes to rest at its crossing, coasting the last
            # stretch, and takes a long look at a slide before it goes on)
            self.armed = False
            self.pending = self._choose(room)
            if slides:
                self.drought = 0.0
            if w.arche(*room) == "river":
                self.river_run += 1
            elif self.river_run:
                self.river_run, self.river_rest = 0, 240.0
            self.recent = (self.recent + [room])[-MEMORY:]
            self.linger = float(self.rng.uniform(3.5, 6.5)) if w.interest(*room) >= 1.0 else 0.01
            # (the long look is the event of a slide hall, so it is kept fresh: always after a
            # while without one, only now and then when another hall follows soon after, and not
            # twice at the same hall - after its ride, say)
            fresh = room != self.tour_room or t - self.tour_last > 600.0
            again = 0.3 if w.arche(*room) == "kiddie" else 0.45
            if slides and (self.tour_pick is not None
                           or fresh and (t - self.tour_last > TOUR_GAP or self.rng.random() < again)):
                self._tour_start(room)
        if self.linger > 0 and self.tour is None:
            self.linger -= dt
            # (only the helix hall's slides are closed tubes, which is what the ride shows)
            if self.linger <= 0 and w.arche(*room) == "helix" and t - self.ride_last > RIDE_GAP \
                    and self.rng.random() < 0.4:
                self._ride_start(room)          # once in a long while: take the slide
            elif self.linger <= 0:
                new = self.target_heading + self.pending * math.pi / 2
                if abs(self.yaw) < 0.6:
                    self.target_heading = new   # the usual eased turn of the body
                    if abs(new) > 64:           # keep the angles small over long runs
                        k = round(new / math.tau) * math.tau
                        self.target_heading -= k
                        self.head_v -= k
                        self.heading -= k
                else:
                    # the gaze is far off to one side (it has been following a slide): set off the
                    # new way at once and let the gaze come round in its own time, so that the
                    # picture turns once, slowly, and not twice
                    new -= round(new / math.tau) * math.tau
                    view = self.heading + self.yaw
                    k = _wrap(view - new) - self.yaw
                    self.yaw += k
                    self.yaw_v += k
                    self.gaze += k
                    self.heading = self.head_v = self.target_heading = new
        # ---- the eye follows the ground a step ahead: wading into a channel lowers it to float
        ground = max(w.cell(win, lx, ly), w.cell(win, lx + hx * 0.9, ly + hy * 0.9))
        self.eye += (EYE + 0.8 * min(0.0, ground) - self.eye) * min(1.0, dt * 0.9)
        # ---- gaze: glance at whatever is worth seeing, slow down while passing something special
        self.att_next -= dt
        if self.att_next <= 0:
            self.att_next = 0.6
            self.att = self._attend(win)
        ty = tp = 0.0
        slow = 0.0 if self.linger > 0 else 1.0
        if self.tour is not None:
            ty, tp = self._tour_gaze(dt)
        elif self.att is not None:
            ax, ay, az, aw = self.att
            d = math.hypot(ax - self.px, ay - self.py)
            rel = _wrap(math.atan2(ay - self.py, ax - self.px) - self.heading)
            # (and as it comes close the eyes drift back to the way ahead and let it pass at the side)
            k = min(1.0, aw / 1.5) * min(1.0, max(0.0, (17.0 - d) / 5.0)) * min(1.0, max(0.0, (d - 1.5) / 3.0))
            ty = max(-1.1, min(1.1, rel)) * k
            tp = max(-0.07, min(0.2, math.atan2(az - self.eye, max(d, 1.0)) * 0.75)) * k
            if aw >= 1.5 and d < 7.0:
                slow = min(slow, 0.6)
        a = min(1.0, dt * 0.7)
        # the eye wanders, never darts - and keeps nearly still while the body turns, so that the
        # picture never swings at both rates at once
        rate = GAZE * (1.0 - 0.75 * min(1.0, abs(turn_err) / 0.4)) * dt
        self.gaze += max(-rate, min(rate, ty - self.gaze))
        ty = self.gaze
        self.yaw_v += (ty - self.yaw_v) * a
        self.yaw += (self.yaw_v - self.yaw) * a
        self.pitch_v += (tp - self.pitch_v) * a
        self.pitch += (self.pitch_v - self.pitch) * a
        self.speed_k += (slow - self.speed_k) * min(1.0, dt * 0.6)
        self._rush(dt, win, lx, ly)

    def _tour_start(self, room):
        """Begin a slow look down one of the room's slides (if it has any)."""
        tours = self.world.room(*room).tours
        if not tours:
            return
        which, self.tour_pick = self.tour_pick, None
        pick = int(self.rng.integers(len(tours))) if which is None else which % len(tours)
        pts = np.array(tours[pick], np.float64)
        pts[:, 0] += room[0] * P
        pts[:, 1] += room[1] * P
        cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        self.tour = [pts, cum, 0, 0.0]          # points, lengths along them, phase, seconds in that phase
        self.tour_last, self.tour_room = self.t, room

    def _tour_gaze(self, dt):
        """The look down a slide: turn to its top, rest there, glide down its course to the splash,
        rest there, then let the walk go on.  Returns the gaze targets (yaw, pitch)."""
        pts, cum, phase, clock = self.tour
        clock += dt
        run = max(6.0, TOUR_RUN * cum[-1])
        if phase == 2:
            u = min(1.0, clock / run)
            sdist = cum[-1] * u * u * (3.0 - 2.0 * u)
            gx, gy, gz = (float(np.interp(sdist, cum, pts[:, c])) for c in range(3))
        else:
            gx, gy, gz = (float(v) for v in pts[0 if phase < 2 else -1])
        d = math.hypot(gx - self.px, gy - self.py)
        # (the same direction, expressed as the angle nearest to where the gaze already is)
        ty = self.gaze + _wrap(math.atan2(gy - self.py, gx - self.px) - self.heading - self.gaze)
        tp = max(-0.12, min(0.32, 0.8 * math.atan2(gz - self.eye, max(d, 1.0))))
        if phase == 0 and (abs(ty - self.yaw) < 0.2 or clock > 16.0):
            phase, clock = 1, 0.0               # the eyes have arrived at the top
        elif phase == 1 and clock > TOUR_TOP:
            phase, clock = 2, 0.0
        elif phase == 2 and clock >= run:
            phase, clock = 3, 0.0
        elif phase == 3 and clock > TOUR_END:
            # (after a long look the eyes keep to the way ahead for a while: no glance back at the
            # same slide from close by on the way out)
            self.tour, self.linger = None, 0.01
            self.att, self.att_next = None, 9.0
            return ty, tp
        self.tour[2], self.tour[3] = phase, clock
        return ty, tp

    def _ride_start(self, room):
        """Take one of the hall's slides: the tube is drawn in its colour and the ride surfaces at
        its own splash pool.  ride = [start time, colour, seed, landed, splash point in the room]."""
        r = self.world.room(*room)
        pr = r.prims
        col = pr[pr[:, 11] == 1.25, 9] if len(pr) else np.zeros(0, np.float32)
        _, first = np.unique(col, return_index=True)
        cols = col[np.sort(first)]                  # the slides' colours, in the order they were built
        i = int(self.rng.integers(len(r.tours))) if r.tours else 0
        colour = int(cols[min(i, len(cols) - 1)]) if len(cols) else int(self.rng.choice(PASTELS))
        end = tuple(r.tours[i][-1][:2]) if r.tours else None
        self.ride = [self.t, colour, float(self.rng.uniform(0, 6.28)), False, end]
        self.ride_last = self.t
        self.tour_last, self.tour_room = self.t, room      # (having ridden it, no long look at it after)

    def _riding(self, dt, win):
        """A ride in progress: nothing walks; at the end the camera lands by the slide's outfall."""
        t0, _, _, landed, end = self.ride
        el = self.t - t0
        if el >= RIDE_IN + RIDE_TIME and not landed:
            self.ride[3] = True
            room = (math.floor(self.px / P), math.floor(self.py / P))
            x0, y0 = room[0] * P - self.wox, room[1] * P - self.woy     # this room in window coordinates
            spot = (6.5, 6.5)
            sx = sy = None
            here = [(k, x - x0, y - y0) for x, y, r, k in win.splash if 0 <= x - x0 < P and 0 <= y - y0 < P]
            if end is not None:
                here = [(1.0, end[0], end[1])]
            if here:
                # stand on the walkway next to the slide's splash (or the biggest one), facing back
                # toward the crossing
                _, sx, sy = max(here)
                opts = [(abs(sx - 6.5), (6.5, min(max(sy, 1.5), 11.5))),
                        (abs(sy - 6.5), (min(max(sx, 1.5), 11.5), 6.5))]
                for _, (x, y) in sorted(opts):
                    if self._walkable(win, x0 + x, y0 + y) and max(abs(x - 6.5), abs(y - 6.5)) > 1.6:
                        spot = (x, y)
                        break
            self._place(room[0] * P + spot[0], room[1] * P + spot[1],
                        math.atan2(6.5 - spot[1], 6.5 - spot[0]) if spot != (6.5, 6.5) else self.target_heading)
            self.eye, self.speed_k = EYE - 0.2, 0.0             # surfacing: low in the water, then up and on
            if sx is not None and spot != (6.5, 6.5):
                # ...still looking at the splash pool one has just come up out of; the eyes come
                # round to the way ahead in their own time
                rel = _wrap(math.atan2(sy - spot[1], sx - spot[0]) - self.heading)
                self.yaw = self.yaw_v = self.gaze = max(-1.9, min(1.9, rel))
                self.att_next = 3.0
        if el >= RIDE_IN + RIDE_TIME + RIDE_OUT:
            self.ride = None
        self.rush_next -= dt
        if self.rush_next <= 0:
            self.rush_next = 0.25
            u = (el - RIDE_IN * 0.5) / RIDE_TIME
            level = 0.55 * min(1.0, max(0.0, el / RIDE_IN)) + 0.3 * math.exp(-((u - 1.0) / 0.06) ** 2)
            self.rush_level = level * max(0.0, 1.0 - max(0.0, u - 1.0) * 8.0)
            self.emit("rush", layer="ambience", level=float(self.rush_level), pan=0.0)

    def _rush(self, dt, win, lx, ly):
        """Tell the pool ambience how much falling water is near (slides, water curtains)."""
        self.rush_next -= dt
        if self.rush_next > 0:
            return
        self.rush_next = 0.25
        level, pan = 0.0, 0.0
        src = [(x, y, 0.55 * k) for x, y, r, k in win.splash]
        src += [((x0 + x1) * 0.5, (y0 + y1) * 0.5, 1.0) for x0, y0, x1, y1 in win.falls]
        dx, dy = math.cos(self.heading + self.yaw), math.sin(self.heading + self.yaw)
        for x, y, k in src:
            d = math.hypot(x - lx, y - ly)
            if d < 16.0:
                g = k / (1.0 + (d / 3.5) ** 2)
                level += g
                pan += g * max(-1.0, min(1.0, ((y - ly) * dx - (x - lx) * dy) / max(d, 1.0)))
        pan = pan / level if level > 1e-6 else 0.0
        level = min(1.0, level)
        if level > 0.01 or self.rush_level > 0.01:
            self.emit("rush", layer="ambience", level=float(level), pan=float(pan))
        self.rush_level = level

    # -------------------------------------------------------------- render
    def draw_pixels(self, mode):
        H, W = self.h * 2, self.w
        t = self.t
        ren = self.ren
        img = self.image()
        if W < 1 or H < 2 or ren.W != W or ren.H != H:      # not laid out yet
            return img
        win = self._window()
        engaged = min(1.0, abs(self.yaw) / 0.5)
        ang = self.heading + self.yaw + (0.42 * math.sin(t * 0.09) + 0.1 * math.sin(t * 0.23 + 1)) * (1 - 0.6 * engaged)
        hor = H / 2.0 + 0.6 * math.sin(t * 0.8) * (H / 96.0) + math.tan(self.pitch) * ren.foc
        asc = mode == "ascii"
        # how the camera moved since the last picture (the ASCII strokes fade while they sweep fast)
        pc, motion = self._last_cam, (0.0, 0.0, 0.0, 1.0 / 24.0)
        if pc is not None and 0.0 < t - pc[0] < 0.5:
            fdt = t - pc[0]
            mx, my = (self.px - pc[1]) / fdt, (self.py - pc[2]) / fdt
            if mx * mx + my * my < 16.0:            # (not a jump)
                ca, sa = math.cos(ang), math.sin(ang)
                motion = (mx * ca + my * sa, my * ca - mx * sa, _wrap(ang - pc[3]) / fdt, fdt)
        self._last_cam = (t, self.px, self.py, ang)
        ren.motion = motion
        mix = self._ride_mix(H)
        self.mix = float(np.mean(mix))
        if self.mix < 1.0:
            ren.cast(win, self.px - self.wox, self.py - self.woy, ang, self.eye, hor)
            ren.shade(win, self.look, t, self._phase, asc)
            prims.draw(ren, win, self.look, t, ascii_=asc)
            ren.shafts(win, self.look, t, asc)
        if self.mix > 0.0:
            # inside the slide (or the pool it ends in); while it dissolves the hall shows through,
            # and each cell keeps the glyph work of whichever picture it mostly shows
            el = t - self.ride[0]
            parts = (ren.R, ren.G, ren.B, ren.A, ren.line, ren.ldir, ren.wet, ren.obj, ren.run, ren.overt)
            hall = [a.copy() for a in parts] if self.mix < 1.0 else None
            tube.frame(ren, self.look, self.ride[1], (el - RIDE_IN * 0.5) / RIDE_TIME, t, self.ride[2], asc,
                       dive=el - PLUNGE)
            if hall is not None:
                for a, b in zip(parts[:4], hall):
                    a[:] = b + (a - b) * mix
                pick = mix >= 0.5
                for a, b in zip(parts[4:], hall[4:]):
                    a[:] = np.where(pick, a, b)
                ren.bub *= pick
                ren.line *= np.abs(2.0 * mix - 1.0)     # (strokes fade out of one picture, into the other)
        if asc:
            # The ASCII rendition works in character cells (two pixel rows each).  The true picture,
            # dimmed, becomes the tone of the cell backgrounds (see draw_overlay)...
            if self.tone is None or self.tone.shape != (self.h, W, 3):
                self.tone = np.zeros((self.h, W, 3), np.float32)
            gain, power, vib, sat = TONE[self.look]
            # (fmax / fmin also turn a stray NaN into a number)
            tr, tg, tb = (np.fmin(np.fmax((a[0::2] + a[1::2]) * 0.5, 0.0), 1.25) for a in (ren.R, ren.G, ren.B))
            ink = np.fmin(np.fmax((ren.A[0::2] + ren.A[1::2]) * 0.5, 0.0), 1.0)
            hi = np.maximum(np.maximum(tr, tg), tb)
            lo = np.minimum(np.minimum(tr, tg), tb)
            lum = 0.2126 * tr + 0.7152 * tg + 0.0722 * tb
            k = gain * np.power(np.maximum(hi, 1e-3), power - 1.0) * (1.0 + vib * (hi - lo) / np.maximum(hi, 1e-3))
            # ...and what the canvas turns into glyphs is the same picture at the brightness of the
            # ink, its colours deepened
            k2 = ink / np.maximum(0.55 * lum + 0.45 * hi, 1e-3)
            gsat = ASCII_SAT[self.look]
            for c, a in enumerate((tr, tg, tb)):
                self.tone[..., c] = np.maximum(lum + (a - lum) * sat, 0.0) * k
                img[0::2, :, c] = img[1::2, :, c] = np.minimum(np.maximum(lum + (a - lum) * gsat, 0.0) * k2, 4.0)
        else:
            for c, a in enumerate((ren.R, ren.G, ren.B)):
                img[..., c] = np.fmin(np.fmax(a, 0.0), 4.0)
            if self.look == "night swim":
                img *= 0.85
        # VHS-ish touches
        st = t - self.static_t
        if st < 0.7:
            k = (1.0 - st / 0.7) ** 1.5
            noise = self.rng.random((H, W)).astype(np.float32)
            img[:] = img * (1 - k) + noise[..., None] * k * 0.9
        return img

    def _ride_mix(self, H):
        """How much of each pixel is the ride's own picture: 0 on a walk.  It dissolves in from the
        hall; at the end the hall comes back above a waterline that sinks from the top of the
        picture to below the horizon as the eye comes up out of the pool (a gentle wobble along
        it), and then the water below lets go of the picture too."""
        if self.ride is None:
            return 0.0
        el = self.t - self.ride[0]
        out = el - (RIDE_IN + RIDE_TIME)
        if out < 0.0:
            k = min(1.0, max(0.0, el / RIDE_IN))
            return k * k * (3.0 - 2.0 * k)
        w = out / RIDE_OUT
        a = min(1.0, w / 0.55)
        a = a * a * (3.0 - 2.0 * a)
        x = self.ren.xr.astype(np.float32)
        wl = ((-0.08 + 0.66 * a) * H + (H / 150.0) * (1.3 * np.sin(x * 0.07 + self.t * 1.3)
                                                    + 0.6 * np.sin(x * 0.23 - self.t * 2.1)))
        m = np.clip((self.ren.rows - wl) / (1.5 + H / 50.0), 0.0, 1.0)
        f = min(1.0, max(0.0, (w - 0.5) / 0.5))
        return m * (1.0 - f * f * (3.0 - 2.0 * f))

    def _glyphs(self, cv):
        """ASCII finish: open water is written in a ramp of waves, and the renderer's thin strokes
        (joints, edges) become line glyphs that follow their direction.  Returns the mask of the
        stroke cells and their strengths."""
        ren = self.ren
        codes = cv.ch.view(np.uint32)
        obj = ren.obj[0::2] | ren.obj[1::2]
        run = ren.run[0::2] | ren.run[1::2]
        wet = ((ren.wet[0::2] > 0) & (ren.wet[1::2] > 0) & ~obj) | run
        codes[wet] = WAVES[np.minimum(codes[wet], 127)]
        # inside an upright thing (a column, a box; not on its outline) the ramp's level glyphs would
        # stripe it like grooves: there - and = become : and +, which read as surface
        inner = obj & ~run & (ren.overt[0::2] | ren.overt[1::2])
        inner[1:-1] &= obj[:-2] & obj[2:]
        inner[:, 1:-1] &= obj[:, :-2] & obj[:, 2:]
        codes[inner & (codes == 45)] = 58
        codes[inner & (codes == 61)] = 43
        bub = np.maximum(ren.bub[0::2], ren.bub[1::2])
        if bub.any():                           # (the bubbles of the ride's splash-down, one glyph each)
            codes[bub > 0.0] = 46
            codes[bub > 1.0] = 111
        # strokes: the glyph of the stronger of the cell's two pixel rows; a level stroke sits high
        # or low in its cell, so gentle slopes climb as __--
        st, sb = ren.line[0::2], ren.line[1::2]
        upper = st >= sb
        strength = np.where(upper, st, sb)
        g = STROKES[np.where(upper, ren.ldir[0::2], ren.ldir[1::2])]
        g = np.where((g == 45) & ~upper, 95, g)
        # (not over free-standing things, nor over anything that is bright itself)
        ok = (strength > 0.02) & ~obj & (codes != 35) & (codes != 37) & (codes != 64)
        codes[ok] = g[ok]
        return ok, strength

    def _signs(self, cv):
        """ASCII finish: mosaic lettering on the walls is written as the words themselves, one
        letter per cell along the wall, as soon as it is big enough on screen to be spelled out."""
        ren, win = self.ren, self.win
        px, py, ang, eye, hor = ren.cam
        dx, dy = math.cos(ang), math.sin(ang)
        W, H, foc = ren.W, ren.H, ren.foc
        look = LOOKS[self.look]
        for x0, y0, x1, y1, nx, ny, text in win.texts:
            if (px - x0) * nx + (py - y0) * ny < 0.3:          # behind that face, or edge-on
                continue
            za, zb = (x0 - px) * dx + (y0 - py) * dy, (x1 - px) * dx + (y1 - py) * dy
            if min(za, zb) < 0.6 or max(za, zb) > 28.0:
                continue
            ca = W * 0.5 + foc * ((y0 - py) * dx - (x0 - px) * dy) / za
            cb = W * 0.5 + foc * ((y1 - py) * dx - (x1 - px) * dy) / zb
            n = len(text)
            pitch = int(min((cb - ca) / (n - 1), 3.0))          # whole cells from letter to letter
            if pitch < 1:
                continue
            c0 = int(round((ca + cb) * 0.5 - pitch * (n - 1) * 0.5))
            fog = 1.0 - math.exp(-0.5 * (za + zb) * look["fog"])
            fg = tuple(0.45 + 0.5 * c + (h - 0.45 - 0.5 * c) * fog for c, h in zip(SIGN_INK[self.look], look["haze"]))
            for k, ch in enumerate(text):
                u = (c0 + k * pitch + 0.5 - ca) / (cb - ca)     # where along the sign this cell is
                if not -0.06 <= u <= 1.06:                      # (the end letters may round just past the ends)
                    continue
                u = min(max(u, 0.0), 1.0)
                iz = (1 - u) / za + u / zb                      # (1 / depth is linear on screen)
                col, row = c0 + k * pitch, int(hor - foc * (0.61 - eye) * iz)
                if ch != " " and 0 <= col < W and 0 <= row < H and abs(float(ren.Z[row, col]) * iz - 1.0) < 0.08:
                    cv.put(col, row // 2, ch, fg)

    def draw_overlay(self, cv, mode):
        st = self.t - self.static_t
        if mode == "ascii" and cv.ch.shape == (self.h, self.w):
            strokes = self._glyphs(cv) if st >= 0.7 else None
            tone = self.tone
            if tone is not None and tone.shape == cv.bg.shape:
                # every cell stands on the soft tone of the surface it shows; glyphs that carry light
                # are a step lighter than it, strokes a shade darker (by night: lighter), like ink
                k = (1.0 - st / 0.7) ** 1.5 if 0.0 <= st < 0.7 else 0.0     # (the static fades into it)
                np.minimum(cv.fg + tone, 1.0, out=cv.fg)
                if strokes is not None:
                    ok, strength = strokes
                    mul, add = STROKE[self.look]
                    sk = strength[ok][:, None]
                    cv.fg[ok] = tone[ok] * (1.0 + (mul - 1.0) * sk) + add * sk
                cv.bg[:] = tone if k <= 0.0 else tone * (1.0 - k) + cv.bg * k
            if st >= 0.7 and self.mix < 0.5:
                self._signs(cv)
        el = self.t - self.osd_t
        if el < 5.0:
            g = (0.45, 1.0, 0.55) if el < 4.0 or int(el * 6) % 2 else (0.2, 0.5, 0.25)
            cv.text(3, 2, f"CH {self.channel:02d}", g)
            cv.text(3, 3, "▶ PLAY", g)
            s = self.look.upper()
            cv.text(cv.w - len(s) - 3, 2, s, g)

    # -------------------------------------------------------------- debug hooks
    def _find(self, name):
        if name not in ARCHE_NAMES and name != "river":
            raise ValueError(f"unknown room {name!r}: {', '.join(ARCHE_NAMES + ('river',))}")
        w = self.world
        rx, ry = math.floor(self.px / P), math.floor(self.py / P)
        hit = w.find(name, rx, ry)
        if hit is None:
            hit = (rx + 2, ry)
            w.force = {hit: name}
            w.cache.clear()
            self.win = None
        return hit

    def _place(self, x, y, heading, pitch=0.0, hold=False):
        self.px, self.py = x, y
        self.heading = self.head_v = self.target_heading = heading
        self.yaw = self.yaw_v = self.gaze = 0.0
        self.pitch = self.pitch_v = pitch
        self.att, self.att_next, self.hold, self.tour = None, 0.0, hold, None
        self.armed, self.linger, self.speed_k = True, 0.0, 1.0
        self.eye = EYE + 0.8 * min(0.0, self.world.cell(self._window(), x - self.wox, y - self.woy))

    def view(self, name, x=6.5, y=9.5, heading=-90.0, pitch=0.0, hold=True):
        """Stand at (x, y) of the nearest room of archetype `name`, looking along `heading`
        (degrees, 0 = east, 90 = south), both in the room's canonical frame.  hold=False walks on."""
        hit = self._find(name)
        fx, fy, tr = self.world.xform(*hit)
        vx, vy = math.cos(math.radians(heading)), math.sin(math.radians(heading))
        if fx:
            x, vx = 13.0 - x, -vx
        if fy:
            y, vy = 13.0 - y, -vy
        if tr:
            x, y, vx, vy = y, x, vy, vx
        self._place(hit[0] * P + x, hit[1] * P + y, math.atan2(vy, vx), math.radians(pitch), hold)
        return hit

    def goto(self, name, back=7.0, side="auto"):
        """Teleport to the nearest room of archetype `name`, `back` cells before its centre, and
        walk in through the first side that has a way through (or the given one of E, S, W, N)."""
        hit = self._find(name)
        for q in ((0, 1, 2, 3) if side == "auto" else ("ESWN".index(side),)):
            dx, dy, _ = DIRS[q]
            if self.world.passable(hit[0], hit[1], DIRS[(q + 2) % 4][2]):
                break
        self._place(hit[0] * P + 6.5 - dx * back, hit[1] * P + 6.5 - dy * back, q * math.pi / 2)
        return hit

    def quads(self, nw, ne, sw, se, **kw):
        """Show a plain room with the given corner features (see poolrooms_world.QUADS; also
        "kiddie"), e.g. sc.quads("steps", "island", "deep", "kiddie").  Keywords go to view()."""
        w = self.world
        w.quads = (nw, ne, sw, se)
        room = (math.floor(self.px / P) + 2, math.floor(self.py / P))
        w.force = {room: "quad"}
        w.cache.clear()
        self.win = None
        fx, fy, tr = w.xform(*room)
        x, y, heading = kw.pop("x", 6.5), kw.pop("y", 6.5), math.radians(kw.pop("heading", -135.0))
        vx, vy = math.cos(heading), math.sin(heading)
        if fx:
            x, vx = 13.0 - x, -vx
        if fy:
            y, vy = 13.0 - y, -vy
        if tr:
            x, y, vx, vy = y, x, vy, vx
        self._place(room[0] * P + x, room[1] * P + y, math.atan2(vy, vx), math.radians(kw.pop("pitch", 0.0)),
                    kw.pop("hold", True))
        w.quads = None
        return room

    def tour_now(self, name="helix", which=0, back=4.0, side="auto"):
        """Walk into the nearest slide hall (helix, flume, racer, kiddie) from `back` cells before
        its crossing; there the walk stops and takes its long look down slide number `which` (left
        to itself it does the same in every slide hall, choosing one of the slides at random)."""
        self.tour_pick = which
        return self.goto(name, back=back, side=side)

    def ride_now(self, name="helix"):
        """Go to the nearest slide hall and take the slide at once."""
        hit = self.goto(name, back=0.0)
        self._ride_start(hit)
        return hit

    def force_next(self, name, ahead=4):
        """Make the room `ahead` rooms further along the current heading an archetype `name`
        (far enough to be outside the visible window, so nothing pops)."""
        if name not in ARCHE_NAMES and name != "river":
            raise ValueError(f"unknown room {name!r}: {', '.join(ARCHE_NAMES + ('river',))}")
        q = int(round(self.target_heading / (math.pi / 2))) % 4
        room = (math.floor(self.px / P) + DIRS[q][0] * ahead, math.floor(self.py / P) + DIRS[q][1] * ahead)
        w = self.world
        if len(w.force) >= 8:
            w.force.pop(next(iter(w.force)))
        w.force[room] = name
        for k in [k for k in w.cache if abs(k[0] - room[0]) + abs(k[1] - room[1]) <= 1]:
            del w.cache[k]
        return room
