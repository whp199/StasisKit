# SPDX-License-Identifier: AGPL-3.0-or-later
"""The ceremony of opening one pack, written down as a script.

A Script is a list of steps laid end to end on a time axis (seconds).  The scene keeps one
number, its position on that axis, and draws whatever the script says is happening there; so
playing the ceremony is adding dt to the position, the v key is a fast-forward and V a rewind,
and nothing can ever jump.  The steps, in order:

  the opening   arrive   the sealed pack slides in and settles
                sealed   it rests                                           (quiet)
                tear     the seam travels along its top
                relax    the torn-off top rises away, the foil settles
                unwrap   the wrapper slides off the stack of cards
                settle   the stack is set down at the side of the table
                (title   instead of all that, where a pack cannot be drawn: the card back
                         names the pack for a moment)
  each card     wait     a pause; a longer one before the pack's prize
                lift     the top card leaves the stack and comes to the centre
                turn     it turns over: its back until it is edge-on, then its face without art
                         or words
                reveal   its words come up, then its art arrives
                glow     it settles; for the prize the light warms
                rest     the dwell                                          (quiet)
                leave    the art goes, the face simplifies to its miniature
                aside    it glides to the spread     (unturn, where there is no table: it turns
                                                      face down again and the next card follows)
                (deal    instead of all that, for a card the viewer skipped past: it goes
                         straight from the stack to the spread)
  the ending    spread   the whole pack lies revealed for a moment              (quiet)
                tidy     the spread becomes a list in the middle of the table
                summary  it rests, titled, the prize picked out                  (quiet)
                gather   the cards are pushed together
                away     and slide off the table

A "quiet" step shows a picture that does not depend on the position within it, so a key press
may jump across it without anything being seen to move.

Sound: `events` lists what can be heard and where on the axis it happens.  Each entry is
(position, kind, velocity, where, kind when crossed backwards or None, its velocity); `where`
is "stack", "centre" or "spread" - the scene turns it into a stereo position.
"""

import bisect

DUR = dict(arrive=2.2, sealed=1.2, tear=2.8, relax=1.4, unwrap=2.2, settle=1.7, title=3.5,
           wait=0.7, lift=1.2, turn=1.5, reveal=1.6, glow=0.5, leave=1.0, aside=1.4, unturn=1.2, deal=0.5,
           spread=1.2, tidy=2.2, summary=8.0, gather=1.8, away=1.5)
PRIZE = dict(wait=2.4, turn=2.5, reveal=2.6, glow=4.0)      # the pack's prize is slower to come: anticipation
QUIET = frozenset(("sealed", "rest", "spread", "summary"))
# what the opening sounds like, by wrapper: (step, kind, velocity)
OPENING = {"foil": (("arrive", "crinkle", 0.35), ("tear", "tear", 0.7), ("unwrap", "crinkle", 0.6)),
           "box": (("arrive", "slide", 0.4), ("relax", "slide", 0.45), ("unwrap", "slide", 0.4)),
           "band": (("arrive", "slide", 0.35), ("tear", "tear", 0.45), ("unwrap", "crinkle", 0.5))}


class Script:
    """The script for a pack whose cards rest `lingers` seconds each.

    prize   index of the card to make much of (the rare of a booster), or -1
    table   there is room for the stack and the spread beside the card
    pouch   the wrapper can be drawn (otherwise the card back names the pack)
    wrap    the kind of wrapper, for the sound of opening it
    deal    indices of the cards that are passed over: dealt straight onto the spread

    name / card / t0 / dur describe step k (card is -1 outside the cards' own steps); `end` is
    the length of it all."""

    def __init__(self, lingers, prize=-1, table=True, pouch=True, wrap="foil", deal=()):
        self.n, self.prize, self.table, self.pouch = len(lingers), prize, table, pouch
        steps = []

        def add(name, card=-1, dur=None):
            steps.append((name, card, DUR[name] if dur is None else dur))

        for name in ("arrive", "sealed", "tear", "relax", "unwrap") if pouch else ("title",):
            add(name)
        if table:
            add("settle")
        for i, linger in enumerate(lingers):
            if i in deal:
                if table:
                    add("deal", i)
                continue
            d = PRIZE if i == prize else DUR
            add("wait", i, d["wait"])
            if table:
                add("lift", i)
            for name in ("turn", "reveal", "glow"):
                add(name, i, d[name])
            add("rest", i, max(1.0, linger - d["glow"]))
            add("leave", i)
            add("aside" if table else "unturn", i)
        for name in ("spread", "tidy", "summary", "gather", "away") if table else ("away",) if pouch else ():
            add(name)
        self.name = [s[0] for s in steps]
        self.card = [s[1] for s in steps]
        self.dur = [s[2] for s in steps]
        self.t0, t = [], 0.0
        for d in self.dur:
            self.t0.append(t)
            t += d
        self.end = t
        self.where = {(nm, c): k for k, (nm, c) in enumerate(zip(self.name, self.card))}
        # when each card leaves the stack and when it has landed on the spread (table only)
        first = {}
        for k, c in enumerate(self.card):
            if c >= 0 and self.name[k] in ("lift", "deal"):
                first[c] = self.t0[k]
        self.lifts = sorted(first.values())
        self.lands = sorted(self.t0[k] + self.dur[k] for k, nm in enumerate(self.name) if nm in ("aside", "deal"))
        # the busy seconds before each step: quiet steps do not count (see busy())
        self._busy, b = [], 0.0
        for nm, d in zip(self.name, self.dur):
            self._busy.append(b)
            b += 0.0 if nm in QUIET else d
        self.events = self._events(wrap)

    def _events(self, wrap):
        ev, opening = [], {s: (k, v) for s, k, v in OPENING.get(wrap, OPENING["foil"])}
        for k, (name, card) in enumerate(zip(self.name, self.card)):
            a, b, prize = self.t0[k], self.t0[k] + self.dur[k], card == self.prize
            if name in opening:
                ev.append((a, *opening[name], "centre", None, 0.0))
            elif name == "settle":
                ev.append((a, "riffle", 0.4, "centre", None, 0.0))
            elif name == "lift":
                ev.append((a, "slide", 0.5, "stack", "place", 0.35))
            elif name == "turn":                            # (heard only on the way back: it lands face down)
                ev.append((a, None, 0.0, "centre", "flip", 0.45))
            elif name == "reveal":
                ev.append((a, "flip", 0.7 if prize else 0.6, "centre", None, 0.0))
            elif name == "glow" and prize:
                ev.append((a, "shimmer", 0.7, "centre", None, 0.0))
            elif name == "aside":
                ev.append((a, "slide", 0.45, "centre", None, 0.0))
                ev.append((b, "place", 0.5, "spread", "slide", 0.4))
            elif name == "unturn":
                ev.append((b, "flip", 0.4, "centre", None, 0.0))
            elif name == "deal":
                ev.append((a, "slide", 0.4, "stack", "place", 0.3))
                ev.append((b, "place", 0.4, "spread", "slide", 0.35))
            elif name == "tidy":
                ev.append((a, "riffle", 0.35, "spread", None, 0.0))
            elif name == "gather":
                ev.append((a, "riffle", 0.55, "centre", None, 0.0))
            elif name == "away" and self.table:
                ev.append((a, "slide", 0.5, "centre", None, 0.0))
        return sorted(ev, key=lambda e: e[0])

    # ---------------------------------------------------------------- looking things up
    def at(self, pos):
        """(step index, how far through it 0..1) at a position; positions off the ends clamp."""
        k = min(len(self.t0) - 1, max(0, bisect.bisect_right(self.t0, pos) - 1))
        return k, min(1.0, max(0.0, (pos - self.t0[k]) / self.dur[k]))

    def has(self, name, card=-1):
        return (name, card) in self.where

    def start(self, name, card=-1):
        return self.t0[self.where[(name, card)]]

    def stop(self, name, card=-1):
        k = self.where[(name, card)]
        return self.t0[k] + self.dur[k]

    def shown(self, pos):
        """The index of the card the script is busy with at `pos`: the one in hand, else the next
        to come (during the opening) or the last one (during the ending)."""
        k = self.at(pos)[0]
        if self.card[k] >= 0:
            return self.card[k]
        return next((c for c in self.card[k:] if c >= 0), self.n - 1)

    def on_stack(self, pos):
        """How many cards are still on the stack."""
        return self.n - bisect.bisect_right(self.lifts, pos)

    def on_spread(self, pos):
        """How many cards have landed on the spread."""
        return bisect.bisect_right(self.lands, pos)

    def busy(self, a, b):
        """Seconds of script between two positions in which something moves."""
        def upto(pos):
            k, u = self.at(pos)
            return self._busy[k] + (0.0 if self.name[k] in QUIET else u * self.dur[k])
        return abs(upto(b) - upto(a))

    def anchor(self, pos):
        """(step name, card, fraction): a position that survives the script being rebuilt."""
        k, u = self.at(pos)
        return self.name[k], self.card[k], u

    def locate(self, anchor):
        """The position of an anchor() from another script for the same pack.  A step this script
        does not have (another layout, a card no longer passed over) becomes the nearest thing:
        the start of that card's rest, or of its deal; else the start of the script."""
        name, card, u = anchor
        k = self.where.get((name, card))
        if k is not None:
            return self.t0[k] + u * self.dur[k]
        if card >= 0:
            for alt in ("rest", "deal"):
                if (alt, card) in self.where:
                    return self.start(alt, card)
            later = [k for k, c in enumerate(self.card) if c > card]
            return self.t0[later[0]] if later else self.end
        if name == "settle":                                # the stack was on its way to the table
            first = [k for k, c in enumerate(self.card) if c >= 0]
            return self.t0[first[0]] if first else self.end
        return self.end if name in ("spread", "tidy", "summary", "gather", "away") else 0.0
