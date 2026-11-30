# SPDX-License-Identifier: AGPL-3.0-or-later
"""What grows where in the HYDROPONICS BAY.

The walk passes through a string of garden "rooms" (themes), each 50-90 m
long: an orchard avenue, a fern dell, a bamboo grove, a lily pond ...  A
variant is simply the list of rooms it draws from.  Planting is done one 2 m
row at a time, far ahead of the camera, inside the haze, and never revisited,
so the garden is endless yet only a window of it exists at any moment.

Each row also writes a few numbers into a small table that the floor shader
reads back per pixel (where the water is, how wide, what the path is paved
with, how much mist lies there), so ponds and paving follow the rooms.

A room may also set the walker's `pace` (1 = the usual stroll): through the
close-set culms of a bamboo grove the walk slows, so that they file past
calmly.
"""

import math

import numpy as np

DZ = 2.0                 # row length (m)
PATH_HALF = 0.85         # half width of the path (m)
NTAB = 96                # rows kept in the floor table
# floor table columns
T_WC, T_WW, T_BOTH, T_STONE, T_BOARD, T_MIST, T_CARPET, T_GLOW, T_LAWN = range(9)
NCOL = 9

# bands either side of the path: (nearest, farthest) distance from its centre line
BANDS = {"edge": (1.15, 2.3), "mid": (2.3, 5.5), "trees": (4.0, 9.5), "back": (9.5, 26.0)}


def _w(*pairs):
    """[(species, weight), ...] -> (names, cumulative probabilities)."""
    names = [p[0] for p in pairs]
    w = np.array([p[1] for p in pairs], np.float64)
    return names, np.cumsum(w / w.sum())


THEMES = {
    # ---------------------------------------------------------------- the mixed garden
    "orchard": dict(
        allee=(("cherry", "cherry", "pear"), 6.5, 4.3),
        edge=(0.8, _w(("tulips", 3), ("tulips pink", 2), ("daffodils", 3), ("grass", 3), ("daisies", 2),
                      ("tulips white", 1))),
        mid=(0.3, _w(("azalea", 3), ("box", 1), ("fern", 1), ("grass", 2), ("boulder", 0.5))),
        back=(0.4, _w(("cherry", 3), ("pear", 2), ("plum", 2), ("cypress", 1), ("canopy", 0.6))),
        lamp=("lantern", 28.0), petals=1.0, fire=6, carpet=0.8),
    "meadow": dict(
        edge=(0.85, _w(("daisies", 3), ("poppies", 3), ("grass", 3), ("lavender", 1.5), ("bluebells", 1),
                       ("daffodils", 1))),
        mid=(0.55, _w(("pampas", 2), ("grass", 3), ("foxgloves", 2), ("delphiniums", 2), ("poppies", 2),
                      ("boulder", 0.7), ("daisies", 2))),
        trees=(0.08, _w(("birch", 2), ("maple", 1), ("pear", 1))),
        back=(0.22, _w(("birch", 2), ("canopy", 1.5), ("cypress", 1), ("cherry", 1))),
        water=dict(kind="pond", p=0.7, off=(2.6, 4.2), half=(2.5, 5.0)),
        wedge=_w(("reeds", 3), ("iris", 2), ("grass", 1)), wplants=_w(("waterlilies", 1)),
        lamp=("lantern", 44.0), fire=16, mist=0.8),
    "fern dell": dict(
        edge=(0.9, _w(("fern", 5), ("mushrooms", 1.5), ("grass", 1), ("boulder", 1), ("bluebells", 1),
                      ("glowcaps", 0.8))),
        mid=(0.75, _w(("fern", 4), ("tree fern", 2.5), ("log", 1), ("boulder", 1.5), ("monstera", 1))),
        trees=(0.3, _w(("tree fern", 3), ("canopy", 2))),
        back=(0.5, _w(("canopy", 3), ("tree fern", 2))),
        fire=18, mist=1.9, stone=1.0, lawn=0.72),
    "bamboo": dict(
        edge=(0.6, _w(("fern", 3), ("grass", 2), ("boulder", 1), ("mushrooms", 0.6))),
        mid=(0.8, _w(("bamboo", 6), ("fern", 1))),
        trees=(0.55, _w(("bamboo", 1),)),
        back=(0.4, _w(("bamboo", 3), ("canopy", 1))),
        lamp=("stone lantern", 21.0), fire=8, mist=1.3, stone=1.0, lawn=0.8, pace=0.8),
    "tropical": dict(
        edge=(0.8, _w(("monstera", 3), ("fern", 2), ("lilies", 2), ("grass", 1), ("hydrangea", 1))),
        mid=(0.65, _w(("banana", 3), ("monstera", 2), ("tree fern", 2), ("hydrangea", 1), ("fern", 1))),
        trees=(0.32, _w(("palm", 3), ("banana", 1.5))),
        back=(0.4, _w(("palm", 3), ("canopy", 2))),
        water=dict(kind="stream", p=0.6, off=(2.3, 3.2), half=(0.7, 1.3)),
        wedge=_w(("iris", 1), ("fern", 2), ("reeds", 1)), wplants=_w(("lotus", 1)),
        lamp=("lantern", 34.0), fire=12, mist=1.2),
    "willow water": dict(
        edge=(0.75, _w(("iris", 2), ("grass", 2), ("lavender", 1), ("daisies", 2), ("hydrangea", 1))),
        mid=(0.35, _w(("hydrangea", 2), ("pampas", 2), ("fern", 1), ("boulder", 1))),
        trees=(0.2, _w(("willow", 3), ("birch", 1))),
        back=(0.3, _w(("willow", 2), ("birch", 1.5), ("canopy", 1))),
        water=dict(kind="pond", p=1.0, off=(2.4, 3.6), half=(3.0, 5.6), long=True),
        wedge=_w(("reeds", 3), ("iris", 2)), wplants=_w(("waterlilies", 2), ("lotus", 1)),
        lamp=("stone lantern", 30.0), fire=18, mist=1.3),
    "pergola": dict(
        over=(("pergola", "pergola", "pergola white"), 2.5, 0.62),
        edge=(0.8, _w(("lavender", 3), ("rose", 2), ("box", 1), ("tulips white", 1))),
        mid=(0.5, _w(("rose", 3), ("hydrangea", 2), ("topiary cone", 1), ("box", 1))),
        trees=(0.1, _w(("cypress", 2), ("maple", 1))),
        back=(0.35, _w(("canopy", 2), ("cypress", 2), ("cherry", 1))),
        lamp=("lantern", 30.0), petals=0.5, fire=6),
    "formal": dict(
        allee=(("cypress",), 5.0, 3.5),
        edge=(0.9, _w(("lavender", 4), ("box", 1.5), ("topiary ball", 1.5), ("tulips red", 1), ("tulips gold", 1))),
        mid=(0.4, _w(("rose", 3), ("topiary cone", 1.5), ("hydrangea", 2), ("box", 1))),
        over=(("rose arch",), 18.0, 1.0),
        back=(0.35, _w(("canopy", 2), ("cypress", 2), ("pear", 1))),
        lamp=("lantern", 24.0), fire=5),
    "birch grove": dict(
        edge=(0.9, _w(("bluebells", 4), ("fern", 2), ("foxgloves", 1.5), ("grass", 1))),
        mid=(0.7, _w(("bluebells", 3), ("fern", 2), ("foxgloves", 1.5), ("boulder", 1), ("birch", 2))),
        trees=(0.5, _w(("birch", 1),)),
        back=(0.5, _w(("birch", 3), ("canopy", 1))),
        fire=12, mist=1.4),
    "kitchen": dict(
        over=None,
        beds=("growbed", 4.0, 1.75),
        edge=(0.35, _w(("lavender", 2), ("sunflowers", 2), ("grass", 1))),
        mid=(0.6, _w(("sunflowers", 3), ("delphiniums", 2), ("pampas", 1), ("foxgloves", 1), ("tulips", 2))),
        trees=(0.12, _w(("pear", 2), ("plum", 1))),
        back=(0.3, _w(("canopy", 2), ("cypress", 2), ("pear", 1))),
        lamp=("lantern", 32.0), fire=5),
    "canopy wood": dict(
        edge=(0.85, _w(("fern", 3), ("bluebells", 2), ("mushrooms", 1), ("hydrangea", 1.5), ("grass", 1))),
        mid=(0.55, _w(("fern", 3), ("azalea", 2), ("log", 1), ("boulder", 1), ("hydrangea", 1))),
        trees=(0.42, _w(("canopy", 1),)),
        back=(0.5, _w(("canopy", 1),)),
        lamp=("lantern", 36.0), fire=14, mist=1.3, leaves=1.0, lawn=0.8),
    "maple court": dict(
        edge=(0.7, _w(("grass", 2), ("azalea", 2), ("fern", 1), ("boulder", 1), ("iris", 1))),
        mid=(0.5, _w(("boulder", 2), ("azalea", 2), ("fern", 1), ("maple", 2), ("bamboo", 0.8))),
        trees=(0.3, _w(("maple", 3), ("ginkgo", 1))),
        back=(0.4, _w(("bamboo", 2), ("canopy", 1), ("maple", 1))),
        water=dict(kind="pond", p=0.8, off=(2.4, 3.6), half=(2.2, 3.8)),
        wedge=_w(("iris", 2), ("reeds", 1), ("boulder", 1)), wplants=_w(("waterlilies", 2), ("lotus", 1)),
        lamp=("stone lantern", 18.0), fire=8, stone=1.0, leaves=0.6),
    # ---------------------------------------------------------------- blossom trees
    "plum grove": dict(
        edge=(0.8, _w(("tulips white", 2), ("tulips pink", 3), ("daffodils", 2), ("grass", 2), ("bluebells", 1))),
        mid=(0.4, _w(("azalea", 3), ("grass", 2), ("boulder", 0.6), ("plum", 1.5))),
        trees=(0.5, _w(("plum", 3), ("pear", 2), ("cherry", 2))),
        back=(0.55, _w(("plum", 2), ("pear", 2), ("cherry", 3))),
        lamp=("lantern", 30.0), petals=1.2, fire=8, carpet=1.0),
    "weeping stream": dict(
        edge=(0.75, _w(("daffodils", 3), ("iris", 1.5), ("grass", 2), ("tulips pink", 2), ("daisies", 1))),
        mid=(0.3, _w(("azalea", 2), ("boulder", 1), ("grass", 1))),
        trees=(0.34, _w(("weeping cherry", 3), ("cherry", 1.5))),
        back=(0.5, _w(("cherry", 3), ("weeping cherry", 1), ("pear", 2))),
        water=dict(kind="stream", p=1.0, off=(2.2, 3.0), half=(0.8, 1.6)),
        wedge=_w(("iris", 2), ("reeds", 1), ("daffodils", 1)), wplants=_w(("waterlilies", 1)),
        lamp=("stone lantern", 26.0), petals=1.4, fire=10, carpet=0.9, mist=1.2),
    "blossom tunnel": dict(
        allee=(("cherry",), 5.0, 3.3, 1.3),
        edge=(0.85, _w(("tulips pink", 3), ("tulips white", 2), ("daffodils", 2), ("grass", 2))),
        mid=(0.25, _w(("azalea", 2), ("grass", 1))),
        back=(0.5, _w(("cherry", 3), ("pear", 2), ("plum", 1))),
        lamp=("lantern", 20.0), petals=1.8, fire=6, carpet=1.2),
    # ---------------------------------------------------------------- fern grotto
    "tree fern avenue": dict(
        allee=(("tree fern",), 4.5, 3.4),
        edge=(0.9, _w(("fern", 5), ("glowcaps", 1.2), ("mushrooms", 1), ("boulder", 1))),
        mid=(0.6, _w(("fern", 4), ("log", 1), ("boulder", 1.5), ("monstera", 1.5))),
        back=(0.55, _w(("canopy", 2), ("tree fern", 3))),
        fire=22, mist=2.0, stone=1.0, lawn=0.7),
    "mossy rocks": dict(
        edge=(0.95, _w(("boulder", 3), ("fern", 3), ("glowcaps", 2), ("mushrooms", 1.5), ("log", 1))),
        mid=(0.8, _w(("boulder", 3), ("fern", 3), ("log", 1.5), ("tree fern", 1.5), ("glowcaps", 1))),
        trees=(0.25, _w(("tree fern", 2), ("canopy", 2))),
        back=(0.5, _w(("canopy", 3), ("tree fern", 1))),
        water=dict(kind="stream", p=0.9, off=(2.2, 3.0), half=(0.6, 1.2)),
        wedge=_w(("fern", 3), ("boulder", 2), ("iris", 1)), wplants=None,
        fire=24, mist=2.2, stone=1.0, lawn=0.65),
    # ---------------------------------------------------------------- lumen coral
    "coral avenue": dict(
        allee=(("lumen coral", "lumen coral", "violet coral"), 6.0, 3.9),
        edge=(0.8, _w(("glow fern", 3), ("glowcaps", 2), ("moon lily", 2), ("spore pod", 1.5))),
        mid=(0.4, _w(("glow fern", 2), ("spore pod", 2), ("boulder", 1), ("moon lily", 1))),
        back=(0.45, _w(("lumen coral", 3), ("violet coral", 2))),
        fire=10, mist=1.3, glow=1.0, spores=1.0),
    "lily meadow": dict(
        edge=(0.9, _w(("moon lily", 4), ("glow fern", 2), ("glowcaps", 1.5), ("spore pod", 1))),
        mid=(0.7, _w(("moon lily", 4), ("spore pod", 2), ("glow fern", 2), ("boulder", 1))),
        trees=(0.12, _w(("violet coral", 2), ("lumen coral", 1))),
        back=(0.3, _w(("lumen coral", 2), ("violet coral", 2))),
        water=dict(kind="pond", p=0.8, off=(2.6, 3.8), half=(2.5, 4.5)),
        wedge=_w(("moon lily", 2), ("glow fern", 1)), wplants=None,
        fire=14, mist=1.5, glow=1.0, spores=0.7),
    "coral thicket": dict(
        edge=(0.7, _w(("glowcaps", 3), ("glow fern", 3), ("spore pod", 2))),
        mid=(0.6, _w(("violet coral", 2), ("lumen coral", 2), ("glow fern", 2), ("spore pod", 1))),
        trees=(0.5, _w(("lumen coral", 3), ("violet coral", 2))),
        back=(0.5, _w(("lumen coral", 1), ("violet coral", 1))),
        fire=8, mist=1.6, glow=1.0, spores=1.3),
    # ---------------------------------------------------------------- lily pond
    "boardwalk": dict(
        edge=(0.7, _w(("reeds", 3), ("iris", 2), ("grass", 2), ("hydrangea", 1))),
        mid=(0.4, _w(("pampas", 2), ("reeds", 2), ("hydrangea", 1), ("boulder", 1))),
        trees=(0.12, _w(("willow", 2), ("weeping cherry", 1))),
        back=(0.35, _w(("willow", 3), ("birch", 1), ("canopy", 1))),
        water=dict(kind="cross", p=1.0, off=(0.0, 0.0), half=(7.0, 10.0)),
        wedge=_w(("reeds", 3), ("iris", 2)), wplants=_w(("waterlilies", 3), ("lotus", 2)), wdense=1.6,
        lamp=("stone lantern", 1e9), fire=22, mist=1.2),
    "lotus pool": dict(
        edge=(0.7, _w(("iris", 2), ("grass", 2), ("hydrangea", 1), ("lavender", 1), ("boulder", 1))),
        mid=(0.3, _w(("hydrangea", 2), ("pampas", 1), ("boulder", 1), ("azalea", 1))),
        trees=(0.14, _w(("willow", 2), ("maple", 1), ("weeping cherry", 1))),
        back=(0.3, _w(("willow", 2), ("canopy", 1), ("birch", 1))),
        water=dict(kind="pond", p=1.0, off=(2.2, 3.0), half=(3.2, 5.8), long=True, both=True),
        wedge=_w(("reeds", 3), ("iris", 2)), wplants=_w(("lotus", 3), ("waterlilies", 1)), wdense=1.4,
        lamp=("stone lantern", 22.0), fire=18, mist=1.2),
    "reed marsh": dict(
        edge=(0.8, _w(("reeds", 4), ("iris", 2), ("grass", 2), ("pampas", 1))),
        mid=(0.5, _w(("pampas", 2), ("reeds", 3), ("willow", 0.6))),
        trees=(0.1, _w(("willow", 1),)),
        back=(0.25, _w(("willow", 2), ("birch", 1))),
        water=dict(kind="stream", p=1.0, off=(2.3, 3.2), half=(1.0, 2.2), both=True),
        wedge=_w(("reeds", 1),), wplants=_w(("waterlilies", 1)),
        fire=26, mist=1.8),
    # ---------------------------------------------------------------- bamboo walk
    "bamboo corridor": dict(
        allee=(("bamboo",), 2.6, 2.7),
        edge=(0.5, _w(("fern", 2), ("boulder", 1), ("grass", 1))),
        mid=(0.9, _w(("bamboo", 1),)),
        trees=(0.6, _w(("bamboo", 1),)),
        back=(0.4, _w(("bamboo", 1),)),
        lamp=("stone lantern", 16.0), fire=10, mist=1.4, stone=1.0, lawn=0.75, leaves=0.5, pace=0.78),
    "bamboo stream": dict(
        edge=(0.7, _w(("fern", 3), ("iris", 1.5), ("boulder", 1.5), ("grass", 1))),
        mid=(0.7, _w(("bamboo", 4), ("fern", 1), ("maple", 0.8))),
        trees=(0.5, _w(("bamboo", 4), ("maple", 1))),
        back=(0.4, _w(("bamboo", 3), ("canopy", 1))),
        water=dict(kind="stream", p=1.0, off=(2.2, 3.0), half=(0.7, 1.3)),
        wedge=_w(("fern", 2), ("boulder", 2), ("iris", 1)), wplants=_w(("waterlilies", 1)),
        lamp=("stone lantern", 20.0), fire=14, mist=1.6, stone=1.0, lawn=0.75, leaves=0.4),
}

VARIANT_THEMES = {
    "mixed garden": ["orchard", "meadow", "fern dell", "bamboo", "tropical", "willow water", "pergola", "formal",
                     "birch grove", "kitchen", "canopy wood", "maple court"],
    "blossom trees": ["orchard", "plum grove", "weeping stream", "blossom tunnel"],
    "fern grotto": ["fern dell", "tree fern avenue", "mossy rocks"],
    "lumen coral": ["coral avenue", "lily meadow", "coral thicket"],
    "lily pond": ["boardwalk", "lotus pool", "willow water", "reed marsh"],
    "bamboo walk": ["bamboo corridor", "bamboo stream", "maple court", "bamboo"],
}
# the room each variant opens in
FIRST = {"mixed garden": "orchard", "blossom trees": "blossom tunnel", "fern grotto": "fern dell",
         "lumen coral": "coral avenue", "lily pond": "lotus pool", "bamboo walk": "bamboo corridor"}
# plants that are fully grown wherever they stand (backdrop, architecture)
MATURE = ("canopy", "cypress", "palm", "bamboo", "willow", "birch")


class Zone:
    def __init__(self, name, z0, z1, rng):
        self.name, self.z0, self.z1 = name, z0, z1
        self.th = th = THEMES[name]
        w = th.get("water")
        self.water = None
        if w and rng.random() < w["p"]:
            side = 1.0 if rng.random() < 0.5 else -1.0
            half = rng.uniform(*w["half"])
            off = rng.uniform(*w["off"])                        # from the path's centre line to the near bank
            if w.get("long") or w["kind"] in ("stream", "cross"):
                a, b = z0 + 4.0, z1 - 4.0
            else:
                L = rng.uniform(16.0, 30.0)
                a = rng.uniform(z0 + 4.0, max(z0 + 5.0, z1 - 6.0 - L))
                b = min(a + L, z1 - 4.0)
            self.water = dict(kind=w["kind"], side=side, off=off, half=half, a=a, b=b, ph=rng.uniform(0, 6.28, 3),
                              both=bool(w.get("both")))

    def water_at(self, z):
        """(centre offset from the path, half width) of this zone's water at z; width 0 = none."""
        w = self.water
        if w is None or not (w["a"] < z < w["b"]):
            return 0.0, 0.0
        u = (z - w["a"]) / (w["b"] - w["a"])
        ends = min(1.0, u / 0.16, (1 - u) / 0.16)
        ends = ends * ends * (3 - 2 * ends)                    # rounded ends
        if w["kind"] == "stream":
            half = w["half"] * (0.8 + 0.3 * math.sin(z / 5.3 + w["ph"][0])) * ends
            bank = w["off"] + 0.7 * math.sin(z / 9.0 + w["ph"][1])
        else:
            half = w["half"] * (0.82 + 0.18 * math.sin(z / 6.1 + w["ph"][0])) * math.sqrt(max(ends, 0.0))
            bank = w["off"] + 0.5 * math.sin(z / 11.0 + w["ph"][1])
        if w["kind"] == "cross":
            return 0.0, half
        return w["side"] * (max(bank, PATH_HALF + 0.75) + half), half


class Planter:
    """Draws the garden row by row and keeps the floor table."""

    def __init__(self, garden):
        self.g = garden
        self.reset(garden.variant_name)

    def reset(self, variant, first=None):
        """Start a fresh garden.  `first` names the room to start in (default: the variant's own)."""
        self.variant = variant
        self.first = first if first in THEMES else FIRST[variant]
        self.zones = []
        self.tab = np.zeros((NTAB, NCOL), np.float32)
        self.tab[:, T_MIST] = 1.0
        self.tab[:, T_LAWN] = 1.0
        self.tab0 = None                    # row index of table line 0
        self.water_rows = {}                # row -> (centre x, half width) for plants and fauna
        self.last = None

    # ---------------------------------------------------------------- zones
    def zone_at(self, z):
        rng = self.g.rng
        while not self.zones or self.zones[-1].z1 <= z:
            names = VARIANT_THEMES[self.variant]
            if not self.zones:                              # (the first room begins a little behind the walker)
                name, z0 = self.first, DZ * math.floor(z / DZ) - 6.0
            else:
                recent = [q.name for q in self.zones[-max(1, min(3, len(names) - 1)):]]
                cand = [n for n in names if n not in recent] or names
                name, z0 = cand[int(rng.integers(len(cand)))], self.zones[-1].z1
            self.zones.append(Zone(name, z0, z0 + rng.uniform(52.0, 84.0), rng))
        while len(self.zones) > 7:
            self.zones.pop(0)
        for q in reversed(self.zones):
            if q.z0 <= z:
                return q
        return self.zones[0]

    def _blend(self, z):
        """The zone at z, its neighbour across the nearest border, and how much of the neighbour (0 .. 0.5)."""
        q = self.zone_at(z)
        i = self.zones.index(q)
        d0, d1 = z - q.z0, q.z1 - z
        if d0 < 6.0 and i > 0:
            return q, self.zones[i - 1], 0.5 * (1 - d0 / 6.0)
        if d1 < 6.0:
            self.zone_at(q.z1 + 1.0)
            j = self.zones.index(q)
            if j + 1 < len(self.zones):
                return q, self.zones[j + 1], 0.5 * (1 - d1 / 6.0)
        return q, q, 0.0

    def next_species(self):
        """Species of the rooms from here to the horizon, the nearest room first (for building
        their models before they are needed)."""
        out = []
        for q in self.zones:
            if q.z1 < self.g.cz:
                continue
            th = q.th
            for key in ("edge", "mid", "trees", "back"):
                band = th.get(key)
                if band and band[1]:
                    out += band[1][0]
            for key in ("wedge", "wplants"):
                if th.get(key):
                    out += th[key][0]
            for key in ("allee", "over"):
                if th.get(key):
                    out += list(th[key][0])
            for key in ("lamp", "beds"):
                if th.get(key):
                    out.append(th[key][0])
        return out

    # ---------------------------------------------------------------- one row
    def _pick(self, table, rng):
        names, cum = table
        return names[int(np.searchsorted(cum, rng.random()))]

    def water_xw(self, row):
        """(centre x, half width, other bank centre or None) of the water in a row."""
        return self.water_rows.get(row, (0.0, 0.0, None))

    def in_water(self, x, z, margin=0.0):
        cx, hw, cx2 = self.water_xw(int(math.floor(z / DZ)))
        if hw <= 0.05:
            return False
        return abs(x - cx) < hw + margin or (cx2 is not None and abs(x - cx2) < hw + margin)

    def plant_row(self, row):
        g, rng = self.g, self.g.rng
        z0 = row * DZ
        zm = z0 + DZ * 0.5
        self.zone_at(zm)                                # (the very first call founds the first room around this row)
        self.zone_at(zm + 150.0)                        # decide the rooms ahead early, so their models can be built
        q, q2, mix = self._blend(zm)
        th = q.th
        px = float(g.path_x(zm))
        # ---- the floor table
        if self.tab0 is None:
            self.tab0 = row
        k = row - self.tab0
        if k >= NTAB:                                   # slide the table forward
            sh = k - NTAB + 16
            self.tab[:-sh] = self.tab[sh:]
            self.tab[-sh:] = self.tab[-sh - 1]
            self.tab0 += sh
            k -= sh
            self.water_rows = {r: v for r, v in self.water_rows.items() if r >= self.tab0 - 2}
        off, half = q.water_at(zm)
        f = lambda key, d=0.0: th.get(key, d) * (1 - mix) + q2.th.get(key, d) * mix
        line = self.tab[k]
        both = q.water is not None and q.water["both"] and half > 0.05
        if half > 0.05:
            if k and self.tab[k - 1, T_WW] <= 0.05:     # water begins: keep its centre line continuous
                self.tab[k - 1, T_WC] = off
            line[T_WC], line[T_WW], line[T_BOTH] = off, half, 1.0 if both else 0.0
        else:
            line[T_WW] = 0.0                            # (the centre offset carries over from the last row)
        line[T_STONE] = f("stone")
        line[T_BOARD] = 1.0 if (q.water and q.water["kind"] == "cross" and half > PATH_HALF) else 0.0
        line[T_MIST] = f("mist", 1.0)
        line[T_CARPET] = f("carpet")
        line[T_GLOW] = f("glow")
        line[T_LAWN] = f("lawn", 1.0)
        self.tab[k + 1:] = line                         # until those rows are planted too
        if half > 0.05:
            self.water_rows[row] = (px + off, half, px - off if both else None)
        cross = line[T_BOARD] > 0.5
        # ---- planting
        pick_theme = lambda: q2.th if (mix > 0 and rng.random() < mix) else th
        for side in (-1.0, 1.0):
            for band, (lo, hi) in BANDS.items():
                t = pick_theme()
                spec = t.get(band)
                if not spec or not spec[1] or rng.random() >= spec[0]:
                    continue
                name = self._pick(spec[1], rng)
                z = z0 + rng.uniform(0, DZ)
                x = float(g.path_x(z)) + side * rng.uniform(lo, hi)
                if self.in_water(x, z, 0.5) or (t.get("allee") and band == "trees"):
                    continue
                g.spawn(name, x, z, row, rng.uniform(0.85, 1.2) * (1.15 if band == "back" else 1.0),
                        mature=band == "back" or name in MATURE)
        al = th.get("allee")
        if al and not cross:                            # a formal double row of trees
            names, gap, lat = al[0], al[1], al[2]
            sc = al[3] if len(al) > 3 else 1.0
            for kk in range(int(math.ceil(z0 / gap)), int(math.ceil((z0 + DZ) / gap))):
                z = kk * gap
                for side in (-1.0, 1.0):
                    x = float(g.path_x(z)) + side * (lat + rng.uniform(-0.25, 0.25))
                    if not self.in_water(x, z, 0.4):
                        g.spawn(names[int(rng.integers(len(names)))], x, z + rng.uniform(-0.3, 0.3), row,
                                sc * rng.uniform(0.92, 1.12), mature=names[0] in MATURE)
        ov = th.get("over")
        if ov:                                          # arches and pergolas stand astride the path
            names, gap, frac = ov
            mid, span = 0.5 * (q.z0 + q.z1), 0.5 * (q.z1 - q.z0) * frac
            for kk in range(int(math.ceil(z0 / gap)), int(math.ceil((z0 + DZ) / gap))):
                z = kk * gap
                if abs(z - mid) < span and not cross:
                    g.spawn(names[int(rng.integers(len(names)))], float(g.path_x(z)), z, row, 1.0,
                            yaw=math.atan(g.path_dx(z)), mature=False)
        bd = th.get("beds")
        if bd:                                          # hydroponic trays in a neat line
            name, gap, lat = bd
            for kk in range(int(math.ceil(z0 / gap)), int(math.ceil((z0 + DZ) / gap))):
                z = kk * gap
                side = 1.0 if kk % 2 else -1.0
                g.spawn(name, float(g.path_x(z)) + side * lat, z, row, 1.0, yaw=math.atan(g.path_dx(z)) + math.pi / 2)
        lp = th.get("lamp")
        if lp:
            name, gap = lp
            for kk in range(int(math.ceil(z0 / gap)), int(math.ceil((z0 + DZ) / gap))):
                z = kk * gap + 1.0
                side = 1.0 if kk % 2 else -1.0
                x = float(g.path_x(z)) + side * (PATH_HALF + 0.6)
                if not self.in_water(x, z, 0.3):
                    g.spawn(name, x, z, row, 1.0, yaw=math.atan(g.path_dx(z)) - side * math.pi / 2)
        if half > 0.3:                                  # the pond's own plants
            dense = th.get("wdense", 1.0)
            cxs = [px + off] + ([px - off] if both else [])
            for cx in cxs:
                if th.get("wplants") and half > 1.2 and rng.random() < 0.55 * dense:
                    x = cx + rng.uniform(-1, 1) * (half - 0.9)
                    if abs(x - px) > PATH_HALF + 1.0 or not cross:
                        g.spawn(self._pick(th["wplants"], rng), x, z0 + rng.uniform(0, DZ), row, rng.uniform(0.8, 1.2))
                if th.get("wedge"):
                    for s in (-1.0, 1.0):
                        x = cx + s * (half + rng.uniform(-0.15, 0.35))
                        if rng.random() < 0.5 and abs(x - px) > PATH_HALF + 0.5:
                            g.spawn(self._pick(th["wedge"], rng), x, z0 + rng.uniform(0, DZ), row,
                                    rng.uniform(0.8, 1.15))
        self.last = q

    # ---------------------------------------------------------------- queries for the scene
    def theme_now(self, z):
        return self.zone_at(z).th
