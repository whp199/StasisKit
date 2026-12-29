# SPDX-License-Identifier: AGPL-3.0-or-later
"""VORONOI VINES — Sitting in the garden outside the StasisArk chapel, watching
procedural non-overlapping Voronoi vines creep over morphing stained glass.

palettes.py  variant palettes, pure-NumPy 2D SDF/blur/tone helpers, contracts
chapel.py    baked StasisArk chapel facade, Gothic frames, sky & foreground garden
glass.py     morphing Voronoi stained-glass windows & colored light spill
vines.py     5-stage procedural Voronoi vine forest & non-overlapping botanicals
scene.py     VoronoiVines Scene orchestrator (dual-mode blocks/ASCII + audio)
"""

from .scene import VoronoiVines

__all__ = ["VoronoiVines"]
