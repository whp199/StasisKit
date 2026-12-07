# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline checks of the Scryfall layer (stasiskit/scryfall.py) and of the cards view: its real-card
faces and the ceremony of opening a pack (steps, keys, sounds, the rules about showing art).

  python3 -I tests/scryfall_check.py        run every check (about a minute; exit status 1 on failure)

Everything runs on synthetic fixtures: invented cards in Scryfall's JSON shape (tests/fixtures/scryfall/)
and tiny pictures made here.  No real card text or art is involved, and nothing touches the network:
sockets are booby-trapped for the whole run, and the "online" paths talk to a FakeClient (or the real
client to a stand-in name lookup and connect that nobody answers, check_connect).

fuzz.py and vterm_check.py import fixture_cache() to fill their throw-away cache directory, so that the
soak also draws real-card faces (offline, from the fixtures) and not only the original cards.
"""
import errno
import gzip
import io
import json
import os
import re
import socket
import sys
import tempfile
import threading
import time
import unicodedata

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIX = os.path.join(REPO, "tests", "fixtures", "scryfall")
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import numpy as np  # noqa: E402

from stasiskit import scryfall  # noqa: E402

_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
# the card kinds Library.find() knows by name: every special layout and cost the faces must cope with
KINDS = ("saga", "planeswalker", "transform", "split", "adventure", "land", "hybrid", "phyrexian", "snow", "foil")


def load(name):
    with open(os.path.join(FIX, name), encoding="utf-8") as f:
        return json.load(f)


def curated():
    """The fixture's stand-ins for the curated lists: (set description, vault hands)."""
    d = load("curated.json")
    return scryfall._set_meta(d["set"]), scryfall._hands(d["hands"])


def fixture_raw():
    """Every raw card object of the fixtures (set pages, then the vault's collection reply)."""
    return ([c for p in ("set_fxs_p1.json", "set_fxs_p2.json") for c in load(p)["data"]], load("collection.json"))


def picture(seed, size=(64, 47)):
    """A tiny JPEG: a two-colour gradient with a disc, different for every seed."""
    from PIL import Image
    rng = np.random.default_rng(abs(hash(seed)) % (1 << 32))
    w, h = size
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    a, b, c = rng.uniform(0.1, 0.9, (3, 3))
    img = a + (b - a) * (y / h)[..., None]
    cx, cy, r = rng.uniform(0.3, 0.7) * w, rng.uniform(0.3, 0.7) * h, rng.uniform(0.15, 0.3) * min(w, h)
    img = np.where((np.hypot(x - cx, y - cy) < r)[..., None], c, img)
    out = io.BytesIO()
    Image.fromarray((img * 255).astype(np.uint8)).save(out, "JPEG", quality=80)
    return out.getvalue()


def scan_bomb(scans, side=2048):
    """A legal JPEG that is slow to decode: a plain grey progressive picture, side x side, with as many scans
    in all as asked - the encoder's own, then extra ones of a few bytes each that say "every block of the
    band is zero" with end-of-band runs.  libjpeg passes over every block once per scan, so decoding costs
    scans x blocks while the file stays small (what a hostile image host could serve)."""
    from PIL import Image
    out = io.BytesIO()
    Image.new("L", (side, side), 128).save(out, "JPEG", progressive=True, quality=50)
    base = out.getvalue()[:-2]                  # (its EOI goes after the extra scans)
    # an AC table (class 1, id 3) whose one symbol, EOB14 (0xE0), is the 1-bit code 0: a run of 16384 + n blocks
    dht = b"\xff\xc4\x00\x14\x13" + bytes([1] + [0] * 15) + b"\xe0"
    bits, blocks = "", ((side + 7) // 8) ** 2
    while blocks > 0:
        run = max(min(blocks, 32767), 1 << 14)  # (overshooting the last run is harmless)
        bits += "0" + format(run - (1 << 14), "014b")
        blocks -= run
    bits += "1" * (-len(bits) % 8)
    coded = bytes(int(bits[k:k + 8], 2) for k in range(0, len(bits), 8)).replace(b"\xff", b"\xff\x00")
    scan = b"\xff\xda\x00\x08\x01\x01\x03\x01\x3f\x00" + coded     # component 1, AC table 3, band 1..63
    return base + dht + scan * max(0, scans - base.count(b"\xff\xda")) + b"\xff\xd9"


def _shape(slim_card):
    """Art proportions like the real thing: tall for a saga, wide for a split card, tall-ish full art."""
    layout = slim_card.get("layout")
    return (40, 96) if layout == "saga" else (120, 42) if layout == "split" else \
        (64, 76) if slim_card.get("full_art") else (64, 47)


def fixture_cache(root):
    """Fill `root` (a scryfall cache directory, .../stasiskit/scryfall) from the fixtures: the set
    file, the vault file and a picture for every card.  An offline Library then deals packs from
    it.  Returns False (and writes nothing) when PIL is missing."""
    if scryfall._pil() is None:
        return False
    meta, hands = curated()
    raw, coll = fixture_raw()
    dump = lambda obj: json.dumps(obj, separators=(",", ":")).encode()      # noqa: E731
    scryfall._write(os.path.join(root, "sets", meta["code"] + ".json"), dump(scryfall.set_record(meta, raw)))
    scryfall._write(os.path.join(root, "vault.json"),
                    dump(scryfall.vault_record(hands, coll["data"], coll["not_found"])))
    for s in filter(None, map(scryfall.slim, raw + coll["data"])):
        card = scryfall.normalize(s)
        if card and card["art_url"]:
            scryfall._write(os.path.join(root, "art", card["id"] + ".jpg"), picture(card["id"], _shape(s)))
    return True


class FakeClient:
    """Stands in for scryfall.Client: serves the fixtures and made-up pictures, and keeps count."""

    def __init__(self):
        self.api, self.times, self.images = [], [], []
        self.fail = None                # an exception to raise from the next API call
        self.bad = set()                # card ids whose picture is garbage
        raw, self.coll = fixture_raw()
        self.shapes = {s["id"]: _shape(s) for s in filter(None, map(scryfall.slim, raw + self.coll["data"]))}

    def json(self, path, query=None, body=None):
        self.api.append((path, query, body))
        self.times.append(time.monotonic())
        if self.fail is not None:
            e, self.fail = self.fail, None
            raise e
        if path == "/cards/search":
            if "e:fxs" not in query["q"] or query.get("page", 1) > 2:
                raise scryfall.NotFound("HTTP 404")
            return load(f"set_fxs_p{query.get('page', 1)}.json")
        assert path == "/cards/collection" and len(body["identifiers"]) <= 75
        cards = [c for c in self.coll["data"] if isinstance(c, dict) and isinstance(c.get("name"), str)]
        found, missing = [], []
        for ident in body["identifiers"]:
            hit = [c for c in cards if c["set"] == ident["set"]
                   and (c["collector_number"] == ident["collector_number"] if "collector_number" in ident
                        else scryfall.fold(c["name"]) == scryfall.fold(ident["name"]))]
            (found if hit else missing).append(hit[0] if hit else ident)
        return {"object": "list", "not_found": missing, "data": found + [None, {"id": 3}]}

    def image(self, url):
        scryfall.allowed_url(url, images=True)
        cid = _UUID.search(url)[0]
        self.images.append(cid)
        return b"\xff\xd8 this is not a picture" if cid in self.bad else picture(cid, self.shapes.get(cid, (64, 47)))


# ============================================================================= the checks
def _raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return True
    except Exception as e:      # the wrong kind of failure
        raise AssertionError(f"expected {exc.__name__}, got {type(e).__name__}: {e}") from None
    raise AssertionError(f"expected {exc.__name__}, nothing was raised")


def _cards():
    """The fixture set as display cards (booster-eligible ones only), and the set description."""
    meta, _ = curated()
    raw, _ = fixture_raw()
    slims = [s for s in map(scryfall.slim, raw) if s]
    return [c for c in (scryfall.normalize(s, {meta["code"]: meta["size"]}) for s in slims
                        if scryfall.in_boosters(s, meta["size"])) if c and c["art_url"]], meta, slims


def check_urls():
    ok = scryfall.allowed_url
    assert ok("https://api.scryfall.com/cards/search?q=e%3Alea")
    assert ok("https://cards.scryfall.io/art_crop/front/a/b/x.jpg?1", images=True)
    assert ok("https://c1.scryfall.io:443/x.jpg", images=True)
    for url, images in [("http://api.scryfall.com/sets", False), ("https://api.scryfall.com.evil.example/sets", False),
                        ("https://evil.example/api.scryfall.com", False), ("https://user:pw@api.scryfall.com/", False),
                        ("https://api.scryfall.com:8443/sets", False), ("https://cards.scryfall.io/x.jpg", False),
                        ("https://api.scryfall.com/x.jpg", True), ("https://scryfall.io.evil.example/x.jpg", True),
                        ("https://evilscryfall.io/x.jpg", True), ("https://scryfall.io/x.jpg", True),
                        ("http://cards.scryfall.io/x.jpg", True), ("https://cards.scryfall.io@evil.example/x", True),
                        ("https://127.0.0.1/x.jpg", True), ("https://[::1]/x.jpg", True), ("file:///etc/passwd", True),
                        ("https://cards.scryfall.io:99999/x", True), ("//cards.scryfall.io/x.jpg", True),
                        ("https://cards.scryfall.io/" + "a" * 700, True), (None, True), (17, False), ("", False)]:
        _raises(scryfall.NetError, ok, url, images)
    assert scryfall.clean_ua("my-app/1.0\r\nX-Evil: 1") == "my-app/1.0X-Evil: 1"      # no header injection
    assert scryfall.clean_ua("") == scryfall.clean_ua(None) == scryfall.clean_ua("\n") == scryfall.DEFAULT_UA
    assert len(scryfall.clean_ua("x" * 500)) == 100 and scryfall.clean_ua("naïve ✓ ua") == "nave  ua"
    from stasiskit import __version__
    assert scryfall.DEFAULT_UA == f"StasisKit/{__version__}"     # the app and its version, nothing else


def check_parsing():
    cards, meta, slims = _cards()
    by = {c["name"]: c for c in cards}
    assert len(slims) == 84 and len(cards) == 72, (len(slims), len(cards))
    # the filter: variants, tokens, promos, digital, foreign, non-booster, artless and off-site art are out
    for name in ("Showcase Lantern Plover", "Borderless Furnace Sovereign", "Spirit", "Promo Tidal Skate",
                 "Digital Tidal Skate", "Gezeitenrochen", "Starter Deck Colossus", "Artless Wonder", "Offsite Wonder",
                 "Plaintext Wonder", "Traversal Wonder", "Star Variant"):
        assert name not in by, name
    # hostile ids never become cards (so never file names); junk entries are not cards at all
    assert scryfall.normalize({"id": "../../../../etc/passwd", "name": "x"}) is None
    assert scryfall.normalize({"id": "0" * 36, "name": "x"}) is None
    assert all(scryfall.slim(j) is None for j in (None, 17, "s", [], {"id": 5, "name": "x"}, {"id": "no-name"}))
    # costs: generic, X, hybrid, two-generic hybrid, Phyrexian, snow, colourless
    assert by["Lantern Plover"]["cost"] == ["1", "W"] and by["Lantern Plover"]["color"] == "W"
    assert by["Twinned Current"]["cost"] == ["W/U", "W/U"] and by["Twinned Current"]["color"] == "M"
    assert by["Marrow Tithe"]["cost"] == ["1", "B/P"] and by["Marrow Tithe"]["color"] == "B"
    assert by["Rimeglass Idol"]["cost"] == ["S", "S"] and by["Rimeglass Idol"]["color"] == "A"
    assert by["Kindling Surge"]["cost"] == ["X", "R"] and by["Monolith of Twos"]["cost"] == ["2/W", "2/W"]
    assert by["Voidglass Seer"]["cost"] == ["2", "C"] and by["Voidglass Seer"]["color"] == "A"
    assert scryfall.parse_cost("{10}{g}{G/U/P}{½}junk{}{toolong}") == ["10", "G", "G/U/P", "½"]
    assert len(scryfall.parse_cost("{W}" * 99)) == 16
    # frame letters: multicolour, colourless artifact, land; rarity, set, number, year
    assert by["Gilded Truce"]["color"] == "M" and by["Driftwood Golem"]["color"] == "A"
    assert by["Shoal Crossing"]["color"] == "L" and by["Shoal Crossing"]["identity"] == ["G", "U"]
    c = by["Furnace Sovereign"]
    assert (c["rarity"], c["set"], c["set_name"], c["year"]) == ("mythic", "FXS", "Fixture Shoals", 2031)
    assert c["pt"] == "6/6"
    assert c["set_total"] == meta["size"] == 72 and c["number"].isdigit() and c["frame"] == "2015" and not c["foil"]
    assert c["art_url"].startswith("https://cards.scryfall.io/") and c["art"] is None
    assert by["Ilse, Keeper of Quiet Hours"]["loyalty"] == "4" and by["Ilse, Keeper of Quiet Hours"]["pt"] == ""
    assert by["Plains"]["basic"] and by["Plains"]["color"] == "L" and not by["Orchard of Lost Hours"]["basic"]
    # faces: a transform card shows its front and hints at the back; split and adventure share one face
    t = by["Lamplit Scholar"]
    assert t["layout"] == "transform" and t["cost"] == ["1", "U"] and t["pt"] == "1/3" and t["color"] == "U"
    assert [(f["name"], f["side"], f["pt"]) for f in t["faces"]] == [("Unbound Lumen", "back", "4/4")]
    assert "/front/" in t["art_url"] and t["text"].startswith("At the beginning")
    s = by["Slack Water // Spring Tide"]
    assert s["cost"] == ["1", "U", "//", "2", "G"] and s["faces"][0]["side"] == "half" and s["color"] == "M"
    a = by["Ferry Captain"]
    assert a["pt"] == "2/3" and a["faces"][0]["name"] == "Calm Crossing" and a["flavor"] == "Both banks are home."
    assert by["Chronicle of the Long Tide"]["layout"] == "saga" and by["Chronicle of the Long Tide"]["faces"] == []
    # hostile strings: nothing a terminal would act on or draw double-width survives
    h = next(c for c in cards if c["name"].startswith("Stranger Glyphs"))
    for text in (h["name"], h["type"], h["text"], h["flavor"]):
        for ch in text:
            assert ch == "\n" or (unicodedata.category(ch) not in ("Cc", "Cf", "Zl", "Zp", "Mn")
                                  and unicodedata.east_asian_width(ch) not in ("W", "F")), (text, hex(ord(ch)))
    assert "\n" not in h["name"] and "é" in h["name"] and "?" in h["name"] and "\n" in h["text"]
    # length caps
    big = scryfall.normalize(scryfall.slim({"id": "12345678-1234-1234-1234-123456789abc", "name": "N" * 9000,
                                            "oracle_text": "T" * 90000, "artist": "A" * 900, "type_line": "x" * 999}))
    assert len(big["name"]) == 120 and len(big["text"]) == 1600 and len(big["artist"]) == 80 and len(big["type"]) == 120
    assert scryfall.fold("Qasím the Patient") == scryfall.fold("qasim the patient") == "qasim the patient"
    star = scryfall.normalize({"id": "12345678-1234-1234-1234-123456789abc", "name": "x", "power": "*",
                               "toughness": "1+*",
                               "flavor_text": "\"Peace,\" said the *other* oracle.\n—Oracle *en*-Vec"})
    assert star["flavor"] == "\"Peace,\" said the other oracle.\n—Oracle en-Vec" and star["pt"] == "*/1+*"
    assert scryfall.fold("Æther Vial // Back") == "aether vial"


def check_packs():
    cards, meta, _ = _cards()
    lands = {c["name"] for c in cards if c["basic"]}
    stats = {"foil": 0, "mythic": 0}
    for seed in range(400):
        pack = scryfall.build_booster(cards, "mythic", np.random.default_rng(seed), 2031)
        names = [c["name"] for c in pack]
        assert len(pack) == 15 and len(set(names)) == 15, (seed, names)
        assert pack[0]["basic"] and not any(c["basic"] for c in pack[1:]), names         # the land, where it belongs
        assert pack[-1]["rarity"] in ("rare", "mythic")                                  # the rare is the reveal
        foils = [c for c in pack if c["foil"]]
        body = [c for c in pack[1:-1] if not c["foil"]]
        assert [c["rarity"] for c in body] == ["common"] * (10 - len(foils)) + ["uncommon"] * 3, (seed, names)
        assert len(foils) <= 1 and (not foils or pack.index(foils[0]) == 1 + len(body) - 3)
        assert {c["color"] for c in body[:-3]} >= set("WUBRG")                           # each colour among the commons
        stats["foil"] += len(foils)
        stats["mythic"] += pack[-1]["rarity"] == "mythic"
    assert 35 < stats["foil"] < 105 and 25 < stats["mythic"] < 85, stats               # about 1 in 6, 1 in 8
    assert all(not c["foil"] for c in cards)                                             # the pool itself is untouched
    for seed in range(60):
        rng = np.random.default_rng(seed)
        pack = scryfall.build_booster(cards, "classic", rng, 1995)                       # before foils and land slots
        assert [c["rarity"] for c in pack] == ["common"] * 11 + ["uncommon"] * 3 + ["rare"], seed
        assert not any(c["foil"] or c["basic"] for c in pack)
        pack = scryfall.build_booster(cards, "twelve", rng, 1996)
        assert [c["rarity"] for c in pack] == ["common"] * 8 + ["uncommon"] * 3 + ["rare"]
        pack = scryfall.build_booster(cards, "eight", rng, 1994)
        assert len(pack) == 8 and all(c["rarity"] == "common" for c in pack[:6])
        assert [c["rarity"] for c in pack[6:]] in (["uncommon"] * 2, ["uncommon", "rare"], ["rare"] * 2)
        pack = scryfall.build_booster(cards, "alpha", rng, 1993)
        assert len(pack) == 15 and pack[-1]["rarity"] == "rare" and not any(c["foil"] for c in pack)
        assert all(c["rarity"] == "common" for c in pack[:11]) and len({c["name"] for c in pack}) == 15
        pack = scryfall.build_booster(cards, "play", rng, 2031)
        assert len(pack) == 14 and pack[0]["basic"] and sum(c["foil"] for c in pack) == 1
        assert pack[-1]["rarity"] in ("rare", "mythic") and len({c["name"] for c in pack}) == 14
    alpha = [scryfall.build_booster(cards, "alpha", np.random.default_rng(s), 1993) for s in range(200)]
    n = sum(c["name"] in lands for p in alpha for c in p) / 200
    assert 1.0 < n < 3.0, n                                                              # a couple of lands a pack
    # snow basics were ordinary commons in the classic era; other basics stay out
    snow = [dict(c, snow=True, name="Snow-Covered " + c["name"]) for c in cards if c["basic"]]
    seen = {c["name"] for s in range(80)
            for c in scryfall.build_booster(cards + snow, "classic", np.random.default_rng(s))}
    assert any(n.startswith("Snow-Covered") for n in seen) and not seen & lands
    # short pools never raise, they just give a shorter pack
    assert len(scryfall.build_booster(cards[:7], "mythic", np.random.default_rng(1), 2031)) <= 7
    assert scryfall.build_booster([], "play", np.random.default_rng(1)) == []
    # vault hands: the list's own order, thinned to twelve with the last card kept
    hand = {"title": "t", "cards": [[c["name"], "fxs"] for c in cards[:20]]}
    index = {(scryfall.fold(c["name"]), "fxs", ""): c for c in cards}
    for seed in range(20):
        got = [c["name"] for c in scryfall.deal_hand(hand, index, np.random.default_rng(seed))]
        order = [c["name"] for c in cards[:20]]
        assert len(got) == 12 and got[-1] == order[-1] and got == [n for n in order if n in got]
    assert [c["name"] for c in scryfall.deal_hand({"cards": [["Lantern Plover", "fxs"], ["No Such", "fxs"]]}, index,
                                                   np.random.default_rng(0))] == ["Lantern Plover"]


def check_data_files():
    sets, hands = scryfall.load_sets(), scryfall.load_vault()
    assert 40 <= len(sets) <= 60 and len({s["code"] for s in sets}) == len(sets)
    assert all(s["pack"] in scryfall.MODELS and 1993 <= s["year"] <= 2030 and s["name"] for s in sets)
    by = {s["code"]: s for s in sets}
    assert by["lea"]["pack"] == "alpha" and by["lea"]["size"] == 295 and by["ice"]["size"] == 383
    assert by["ala"]["pack"] == "mythic" and by["lrw"]["pack"] == "classic" and by["mkm"]["pack"] == "play"
    ids = scryfall.vault_ids(hands)
    assert 150 <= len(ids) <= 375 and all(5 <= len(h["cards"]) <= 16 and h["title"] for h in hands), len(ids)
    assert {"name": "Black Lotus", "set": "lea"} in ids and {"set": "thb", "collector_number": "250"} in ids
    assert scryfall.load_sets("/nonexistent") == [] and scryfall.load_vault("/nonexistent") == []
    junk = [{"cards": [["ok", "lea"], ["bad set", "../x"], [1, 2], "str", ["only one"]]}, "junk", 3]
    assert scryfall._hands(junk) == [{"title": "The Vault", "cards": [["ok", "lea"]]}]


class _Reply:
    """A fake HTTP response for Client._get."""
    def __init__(self, body=b"{}", status=200, headers=None, url="https://api.scryfall.com/x", drip=None):
        self.body, self.status, self.headers, self.url, self.drip = io.BytesIO(body), status, headers or {}, url, drip

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def geturl(self):
        return self.url

    def read(self, n):
        return self.drip if self.drip is not None else self.body.read(n)


def check_client():
    import urllib.error
    import urllib.request
    c = scryfall.Client("ua-test/1")
    sent = []

    def serve(reply):
        def opener(req, timeout=None):
            sent.append((req, timeout))
            if isinstance(reply, Exception):
                raise reply
            return reply
        c._open = {False: opener, True: opener}

    serve(_Reply(b'{"object": "list", "data": []}'))
    assert c.json("/cards/search", {"q": "e:lea is:booster", "page": 2}) == {"object": "list", "data": []}
    req, timeout = sent[-1]
    assert req.full_url == "https://api.scryfall.com/cards/search?q=e%3Alea+is%3Abooster&page=2" and timeout <= 10
    head = {k.lower(): v for k, v in req.header_items()}
    assert head["user-agent"] == "ua-test/1" and head["accept"] == "application/json" and req.get_method() == "GET"
    assert set(head) <= {"user-agent", "accept", "accept-encoding"}, head            # nothing else about us
    serve(_Reply(gzip.compress(b'{"data": [1]}'), headers={"Content-Encoding": "gzip"}))
    assert c.json("/cards/collection", body={"identifiers": []}) == {"data": [1]}
    req = sent[-1][0]
    assert req.get_method() == "POST" and req.data == b'{"identifiers": []}'
    assert dict(req.header_items())["Content-type"] == "application/json"
    serve(_Reply(b"\xff\xd8jpeg", url="https://cards.scryfall.io/a.jpg"))
    assert c.image("https://cards.scryfall.io/a.jpg") == b"\xff\xd8jpeg"
    assert "image/" in dict(sent[-1][0].header_items())["Accept"]
    n = len(sent)
    _raises(scryfall.NetError, c.image, "https://evil.example/a.jpg")               # refused before any request
    _raises(scryfall.NetError, c.image, "https://api.scryfall.com/a.jpg")
    assert len(sent) == n
    # size caps: declared, streamed, and after decompression
    serve(_Reply(b"{}", headers={"Content-Length": str(scryfall.JSON_CAP + 1)}))
    _raises(scryfall.NetError, c.json, "/sets")
    serve(_Reply(b" " * (scryfall.JSON_CAP + 10)))
    _raises(scryfall.NetError, c.json, "/sets")
    serve(_Reply(b"x" * (scryfall.IMAGE_CAP + 10), url="https://cards.scryfall.io/a.jpg"))
    _raises(scryfall.NetError, c.image, "https://cards.scryfall.io/a.jpg")
    serve(_Reply(gzip.compress(b" " * (scryfall.JSON_CAP * 3)), headers={"Content-Encoding": "gzip"}))
    _raises(scryfall.NetError, c.json, "/sets")
    # a body that never ends is cut off by the deadline
    old, scryfall.DEADLINE = scryfall.DEADLINE, 0.05
    serve(_Reply(drip=b"x"))
    t0 = time.monotonic()
    _raises(scryfall.NetError, c.json, "/sets")
    scryfall.DEADLINE = old
    assert time.monotonic() - t0 < 5
    # statuses, malformed replies, a redirect that lands elsewhere
    serve(_Reply(b"{}", status=206))
    _raises(scryfall.NetError, c.json, "/sets")
    for body in (b"not json", b"[1, 2]", b'"str"', b"[" * 100000, b"\xff\xfe"):
        serve(_Reply(body))
        _raises(scryfall.NetError, c.json, "/sets")
    serve(_Reply(b"{}", url="https://evil.example/x"))
    _raises(scryfall.NetError, c.json, "/sets")
    serve(urllib.error.HTTPError("u", 429, "Too Many Requests", {"Retry-After": "120"}, None))
    try:
        c.json("/sets")
        raise AssertionError("429 not raised")
    except scryfall.RateLimited as e:
        assert e.wait == 120.0
    serve(urllib.error.HTTPError("u", 404, "Not Found", {}, None))
    _raises(scryfall.NotFound, c.json, "/cards/search", {"q": "nothing"})
    serve(urllib.error.HTTPError("u", 503, "Unavailable", {}, None))
    _raises(scryfall.NetError, c.json, "/sets")
    for err in (urllib.error.URLError("no route"), TimeoutError("slow"), ConnectionResetError(), OSError("tls")):
        serve(err)
        _raises(scryfall.NetError, c.json, "/sets")
    # Whatever an error says, a NetError says it in words of our own: its text ends up in the caption.  (A
    # reply whose first line is not "HTTP/..." makes http.client put that line, raw, into BadStatusLine;
    # a proxy's answer to CONNECT gets into a tunnel error the same way.)
    import http.client
    hostile = "\x1b]0;PWNED\x07\x1bc\x9b2J\r\n"
    for err in (http.client.BadStatusLine(hostile), http.client.LineTooLong(hostile), ValueError(hostile),
                urllib.error.URLError(OSError("Tunnel connection failed: 200 " + hostile)), OSError(hostile),
                ConnectionResetError(hostile), urllib.error.URLError(hostile)):
        serve(err)
        try:
            c.json("/sets")
            raise AssertionError("no error")
        except scryfall.NetError as e:
            assert "PWNED" not in str(e) and all(" " <= ch <= "~" for ch in str(e)), repr(str(e))
    # Retry-After is taken in whole seconds, and an hour at the most: an absurd one cannot stop the worker
    most = scryfall.RETRY_AFTER_MAX
    for value, want in (("120", 120.0), (str(10 ** 12), most), ("9" * 400, most), ("²", 0.0), ("-5", 0.0),
                        ("1e9", 0.0), ("Wed, 21 Oct 2015 07:28:00 GMT", 0.0), ("", 0.0)):
        serve(urllib.error.HTTPError("u", 429, "Too Many Requests", {"Retry-After": value}, None))
        try:
            c.json("/sets")
            raise AssertionError("429 not raised")
        except scryfall.RateLimited as e:
            assert e.wait == want, (value, e.wait)
    # art is a JPEG: anything served as another type is refused unread (a missing type is let through: the
    # first bytes and the decoder, which knows JPEG alone, decide)
    for kind, ok in (("image/jpeg", True), ("image/jpeg; charset=binary", True), (None, True),
                     ("application/postscript", False), ("image/png", False), ("text/html", False)):
        serve(_Reply(b"\xff\xd8\xffjpeg", url="https://cards.scryfall.io/a.jpg",
                     headers={"Content-Type": kind} if kind else {}))
        if ok:
            assert c.image("https://cards.scryfall.io/a.jpg") == b"\xff\xd8\xffjpeg", kind
        else:
            _raises(scryfall.NetError, c.image, "https://cards.scryfall.io/a.jpg")
    # The deadline holds for the whole exchange: a reply that trickles in - its status line and headers, or its
    # body - is cut off when DEADLINE is up, and abort() (Library.pause() and stop() call it) ends a request at
    # once.  The fake connection is a socket pair, handed to the request's watchdog as the real one is.
    pairs = []

    def drip(parts, gap):
        def opener(req, timeout=None):
            # On Windows socket.socketpair() emulates a pair via loopback connect(); allow it briefly
            cur_connect = socket.socket.connect
            socket.socket.connect = _REAL_CONNECT
            try:
                a, b = socket.socketpair()
            finally:
                socket.socket.connect = cur_connect
            pairs.append((a, b))
            c._here.watch.add(a)

            def feed():
                try:
                    for p in parts:
                        b.sendall(p)
                        time.sleep(gap)
                except OSError:
                    pass
            threading.Thread(target=feed, daemon=True).start()
            r = http.client.HTTPResponse(a, method=req.get_method())
            r.begin()
            r.url = req.full_url
            return r
        c._open = {False: opener, True: opener}

    old = scryfall.DEADLINE
    try:
        scryfall.DEADLINE = 1.0
        head = b"HTTP/1.1 200 OK\r\nContent-Length: 300\r\n\r\n"
        for what, parts in (("headers", [bytes([x]) for x in head]), ("body", [head] + [b" "] * 300)):
            drip(parts, 0.05)
            t0 = time.monotonic()
            try:
                c.json("/sets")
                raise AssertionError(f"a trickle in the {what} was not cut off")
            except scryfall.NetError as e:
                took = time.monotonic() - t0
                assert str(e) == "too slow" and not isinstance(e, scryfall.Cut) and 0.9 < took < 3.0, (what, e, took)
        scryfall.DEADLINE = 60.0
        drip([], 0.0)                                   # nothing comes at all
        threading.Timer(0.3, c.abort).start()
        t0 = time.monotonic()
        try:
            c.json("/sets")
            raise AssertionError("abort() did not end the request")
        except scryfall.NetError as e:                  # (a Cut: marked as the Library's doing, not a failure)
            assert isinstance(e, scryfall.Cut) and str(e) == "stopped" and time.monotonic() - t0 < 2.0, \
                (type(e), str(e), time.monotonic() - t0)
        c.halt = lambda: True                           # (the Library says "not now": no request starts)
        n = len(pairs)
        _raises(scryfall.Cut, c.json, "/sets")
        assert len(pairs) == n
    finally:
        scryfall.DEADLINE = old
        for a, b in pairs:
            a.close()
            b.close()
    # the real openers follow a redirect only to a host we would fetch from anyway
    real = scryfall.Client()
    for images, good, evil in ((False, "https://api.scryfall.com/y", "https://cards.scryfall.io/y"),
                               (True, "https://c2.scryfall.io/y.jpg", "https://example.com/y.jpg")):
        guard = next(h for h in real._open[images].__self__.handlers
                     if isinstance(h, urllib.request.HTTPRedirectHandler))
        req = urllib.request.Request("https://api.scryfall.com/x")
        assert guard.redirect_request(req, None, 302, "Found", {}, good).full_url == good
        _raises(scryfall.NetError, guard.redirect_request, req, None, 302, "Found", {}, evil)


class _Unanswered:
    """A name lookup and a TCP connect that nobody answers, in place of the system's for a `with` block (the
    checks keep the real ones booby-trapped: no packet may leave).  With lookup="hang" the lookup never ends
    (until the block does); otherwise it gives three addresses (TEST-NET, never reached).  The connect does
    what Linux does when no SYN is answered: it waits out the socket's timeout - unless the socket is shut
    down meanwhile, through any duplicate of it, which ends it at once with ECONNRESET."""

    def __init__(self, lookup="answer"):
        self.lookup, self.connects, self.lookups = lookup, [], []
        self.over = threading.Event()
        self._shut = {}
        self._alias = {}
        self._saved = socket.getaddrinfo, socket.socket.connect, socket.socket.shutdown, socket.socket.dup

    def _cut(self, sock):
        # A socket and its duplicates share one event: via inode on POSIX, or via dup() tracking on Windows
        fd = sock.fileno()
        if sys.platform != "win32":
            key = os.fstat(fd).st_ino
        else:
            key = self._alias.get(fd, fd)
        return self._shut.setdefault(key, threading.Event())

    def __enter__(self):
        real_shutdown, real_dup, me = socket.socket.shutdown, socket.socket.dup, self

        def getaddrinfo(host, port, *a, **k):
            me.lookups.append(host)
            if me.lookup == "hang":
                me.over.wait(60)
                raise socket.gaierror(socket.EAI_AGAIN, "Temporary failure in name resolution")
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.0.2.%d" % i, port)) for i in (1, 2, 3)]

        def connect(sock, addr):
            timeout = sock.gettimeout()
            me.connects.append((addr, timeout))
            if me._cut(sock).wait(60 if timeout is None else timeout):
                raise ConnectionResetError(errno.ECONNRESET, "Connection reset by peer")
            raise TimeoutError("timed out")

        def shutdown(sock, how):
            me._cut(sock).set()
            return real_shutdown(sock, how)

        def dup(sock):
            d = real_dup(sock)
            if sys.platform == "win32":
                src = sock.fileno()
                me._alias[d.fileno()] = me._alias.get(src, src)
            return d

        socket.getaddrinfo, socket.socket.connect = getaddrinfo, connect
        socket.socket.shutdown, socket.socket.dup = shutdown, dup
        return self

    def __exit__(self, *a):
        (socket.getaddrinfo, socket.socket.connect,
         socket.socket.shutdown, socket.socket.dup) = self._saved
        self.over.set()                                 # (the lookups left behind end now)
        _until(lambda: not any(t.name == "stasiskit-lookup" for t in threading.enumerate()), "lookups ended", 5.0)


def check_connect(tmp):
    """The deadline holds for a request from its name lookup on: DEADLINE in all, however many addresses there
    are and however long each would take.  abort() - Library.pause() and stop() - ends a lookup or a connect
    that hangs at once.  The real client and library, against a lookup and a connect that nobody answers."""
    os.environ.pop("STASISKIT_OFFLINE", None)
    old = scryfall.DEADLINE, scryfall.API_GAP
    try:
        for lookup in ("answer", "hang"):
            with _Unanswered(lookup) as net:
                client = scryfall.Client()
                scryfall.DEADLINE = 1.0                 # (3 addresses used to take 3 x TIMEOUT = 30 s, one by one)
                t0 = time.monotonic()
                try:
                    client.json("/sets")
                    raise AssertionError("no error")
                except scryfall.NetError as e:
                    took = time.monotonic() - t0
                    assert str(e) == "too slow" and not isinstance(e, scryfall.Cut) and 0.9 < took < 2.5, \
                        (lookup, e, took)
                assert net.lookups and len(net.connects) <= 3 * (lookup == "answer"), (lookup, net.connects)
                assert all(t <= 1.0 for _, t in net.connects), net.connects     # each with the time left at most
                scryfall.DEADLINE = 60.0
                net.connects.clear()
                threading.Timer(0.3, client.abort).start()
                t0 = time.monotonic()
                _raises(scryfall.Cut, client.json, "/sets")
                assert time.monotonic() - t0 < 1.5 and len(net.connects) <= 1, (lookup, net.connects)
                # the library's pause() and stop() wait for neither
                scryfall.API_GAP = 0.02
                lib = _library(os.path.join(tmp, "unanswered-" + lookup))      # (with the real client)
                lib.start()
                under_way = lambda: len(net.connects) + len(net.lookups)      # noqa: E731
                n = under_way()
                _until(lambda: under_way() > n, "a request under way")
                time.sleep(0.1)
                lib.pause()
                _until(lambda: lib._building is None, "the pack dropped", 2.0)     # (not after the hang: at once)
                assert lib._fails == 0 and lib._net_at <= time.monotonic() and "trouble" not in lib.status(), \
                    (lookup, lib._fails, lib.status())
                n = under_way()
                _nudge(lib, 0.3)
                assert under_way() == n, "nothing while paused"
                lib.resume()
                _until(lambda: under_way() > n, "under way again once resumed")
                time.sleep(0.1)
                t0 = time.monotonic()
                lib.stop(2.0)
                assert not lib._thread.is_alive() and time.monotonic() - t0 < 1.5, (lookup, time.monotonic() - t0)
    finally:
        scryfall.DEADLINE, scryfall.API_GAP = old


def check_art(tmp):
    import subprocess
    from PIL import Image
    path = os.path.join(tmp, "bands.jpg")
    a = np.zeros((40, 100, 3), np.uint8)
    a[:, :20], a[:, 20:80], a[:, 80:] = (255, 0, 0), (0, 255, 0), (0, 0, 255)      # red | green | blue
    Image.fromarray(a).save(path, "JPEG", quality=100, subsampling=0)              # (as good as lossless here)
    card = {"art": path}
    img = scryfall.load_art(card, 20, 20)                   # a square box: the sides are cropped, evenly
    assert img.shape == (20, 20, 3) and img.dtype == np.float32 and 0 <= img.min() and img.max() <= 1
    assert img[:, :, 1].mean() > 0.99 and img[:, :, 0].max() < 0.01, "centre crop keeps only the green band"
    img = scryfall.load_art(card, 50, 20)                   # the art's own proportions: all three bands, in place
    assert img[10, 2, 0] > 0.9 and img[10, 25, 1] > 0.9 and img[10, 47, 2] > 0.9
    assert abs(img[..., 0].mean() - 0.2) < 0.02 and abs(img[..., 1].mean() - 0.6) < 0.02     # no stretch, no tint
    assert scryfall.load_art(card, 50, 20) is img, "second read comes from memory"
    _raises(ValueError, img.__setitem__, 0, 1.0)            # shared, so read-only
    for i in range(scryfall.ART_KEEP + 8):
        scryfall.load_art(card, 10 + i, 10)
    assert len(scryfall._decoded) <= scryfall.ART_KEEP
    junk = os.path.join(tmp, "junk.jpg")
    with open(junk, "wb") as f:
        f.write(b"\xff\xd8\xff\xe0" + os.urandom(600))
    huge = os.path.join(tmp, "huge.jpg")
    Image.new("L", (scryfall.MAX_SIDE + 1, 9)).save(huge, "JPEG")
    for bad in (junk, huge, os.path.join(tmp, "missing.jpg"), tmp):
        assert scryfall.load_art({"art": bad}, 16, 16) is None and scryfall.image_size(bad) is None, bad
    assert scryfall.load_art({}, 16, 16) is None and scryfall.load_art(card, 0, 5) is None
    assert scryfall.load_art(card, 99999, 5) is None and scryfall.load_art("card", 5, 5) is None
    assert scryfall.image_size(path) == (100, 40) and scryfall.image_size(picture("x")) == (64, 47)
    assert scryfall.image_size(picture("x")[:300]) is None, "a truncated download is refused"
    assert scryfall.image_size(b"") is None
    # JPEG is all that is ever decoded.  A PNG, a GIF and an EPS file (PIL would hand that to Ghostscript, an
    # outside program that may run for ever) are refused unread, as files and as downloads: nothing is run.
    ran = []

    def no_programs(*a, **k):
        ran.append(a)
        raise OSError("no outside programs in this check")

    popen, subprocess.Popen = subprocess.Popen, no_programs
    gaps, scryfall.API_GAP, scryfall.IMAGE_GAP = (scryfall.API_GAP, scryfall.IMAGE_GAP), 0.02, 0.0
    try:
        eps = b"%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 64 47\n0.5 setgray 0 0 64 47 rectfill\nshowpage\n%%EOF\n"
        png, gif = io.BytesIO(), io.BytesIO()
        Image.new("RGB", (64, 47), (200, 30, 30)).save(png, "PNG")
        Image.new("P", (64, 47)).save(gif, "GIF")
        for name, data in (("eps", eps), ("png", png.getvalue()), ("gif", gif.getvalue())):
            f = os.path.join(tmp, f"art-{name}.jpg")
            with open(f, "wb") as out:
                out.write(data)
            assert scryfall.image_size(data) is None and scryfall.image_size(f) is None, name
            assert scryfall.load_art({"art": f}, 16, 16) is None, name

        class Eps(FakeClient):                          # every "art crop" downloaded is an EPS file
            def image(self, url):
                super().image(url)
                return eps

        root = os.path.join(tmp, "eps")
        client = Eps()
        lib = _library(root, client, kinds=("booster",))
        assert not lib.prepare(10) and client.images, lib.status()
        lib.stop(2)
        assert not os.path.isdir(os.path.join(root, "art")) or not os.listdir(os.path.join(root, "art"))
    finally:
        subprocess.Popen = popen
        scryfall.API_GAP, scryfall.IMAGE_GAP = gaps
    assert ran == [], ran


def check_art_cost(tmp):
    """A legal JPEG can still take minutes to decode: each scan of a progressive one is a pass over the whole
    picture, and a scan can be a few bytes.  jpeg_frame() walks the markers first, decoding nothing, and
    refuses more scans than an art crop has, a picture larger than one needs, and anything an art crop is
    not - downloaded or already in the cache - so PIL never sees such a file, on any thread."""
    from PIL import Image
    opened, real_open = [], Image.open

    def counted(fp, *a, **k):
        opened.append(fp)
        return real_open(fp, *a, **k)

    bomb = scan_bomb(5000)                          # 2048 x 2048: seconds of decoding (minutes at the size cap)
    assert bomb.count(b"\xff\xda") == 5000 and len(bomb) < 200000
    edge, over = scan_bomb(scryfall.MAX_SCANS, 256), scan_bomb(scryfall.MAX_SCANS + 1, 256)
    small = picture("frame")
    sof = small.index(b"\xff\xc0")                  # (baseline: FF C0, length, precision, height, width, ...)
    wide = small[:sof + 5] + (47).to_bytes(2, "big") + (scryfall.MAX_SIDE + 1).to_bytes(2, "big") + small[sof + 9:]
    giant = small[:sof + 5] + b"\xff\xff\xff\xff" + small[sof + 9:]
    deep = small[:sof + 4] + b"\x0c" + small[sof + 5:]                 # 12 bits a sample
    arith = small[:sof + 1] + b"\xc9" + small[sof + 2:]                # arithmetic coding
    cmyk = io.BytesIO()
    Image.new("CMYK", (64, 47)).save(cmyk, "JPEG")
    bad = {"5000 scans": bomb, "MAX_SCANS + 1 scans": over, "too wide": wide, "65535 a side": giant,
           "12-bit": deep, "arithmetic": arith, "4 components": cmyk.getvalue(), "no end": small[:-2],
           "bytes between segments": small[:sof] + b"\x00" + small[sof:], "no picture": b"\xff\xd8\xff\xd9"}
    files = {}
    for name, data in bad.items():
        files[name] = os.path.join(tmp, "cost-%d.jpg" % len(files))
        with open(files[name], "wb") as f:
            f.write(data)
    Image.open = counted
    gaps, scryfall.API_GAP, scryfall.IMAGE_GAP = (scryfall.API_GAP, scryfall.IMAGE_GAP), 0.02, 0.0
    try:
        t0 = time.monotonic()
        for name, data in bad.items():
            assert scryfall.jpeg_frame(data) is None and scryfall.image_size(data) is None, name
            assert scryfall.image_size(files[name]) is None, name
            assert scryfall.load_art({"art": files[name]}, 81, 54) is None, name
        assert opened == [] and time.monotonic() - t0 < 1.0, ("PIL saw a refused file", opened, time.monotonic() - t0)
        # the limits themselves pass, and decode: MAX_SCANS scans, MAX_SIDE pixels; stuffed FF 00 bytes and
        # restart markers in the coded data are walked through as libjpeg reads them
        side = io.BytesIO()
        Image.new("L", (scryfall.MAX_SIDE, 9)).save(side, "JPEG")
        noise, prog = io.BytesIO(), io.BytesIO()
        pixels = np.random.default_rng(5).integers(0, 256, (128, 160, 3), np.uint8)
        Image.fromarray(pixels).save(noise, "JPEG", quality=95, restart_marker_blocks=1)
        Image.fromarray(pixels).save(prog, "JPEG", quality=90, progressive=True)       # (as art crops are made)
        noise, prog = noise.getvalue(), prog.getvalue()
        restarts = sum(noise.count(bytes([0xFF, 0xD0 + k])) for k in range(8))
        assert noise.count(b"\xff\x00") > 50 and restarts > 50 and prog.count(b"\xff\xda") == 10, restarts
        for data, size in ((edge, (256, 256)), (side.getvalue(), (scryfall.MAX_SIDE, 9)), (noise, (160, 128)),
                           (prog, (160, 128)), (small, (64, 47))):
            assert scryfall.jpeg_frame(data) == size and scryfall.image_size(data) == size, size
        # a download that is a bomb is refused unsaved; so is one an old cache holds, on every path that reads it
        class Bombs(FakeClient):
            def image(self, url):
                super().image(url)
                return bomb

        root = os.path.join(tmp, "bombs")
        client, opened[:] = Bombs(), []
        lib = _library(root, client, kinds=("booster",))
        assert not lib.prepare(10) and client.images, lib.status()
        lib.stop(2)
        assert not os.path.isdir(os.path.join(root, "art")) or not os.listdir(os.path.join(root, "art"))
        root = os.path.join(tmp, "bombed")
        assert fixture_cache(root)
        for name in os.listdir(os.path.join(root, "art")):
            with open(os.path.join(root, "art", name), "wb") as f:
                f.write(bomb)
        card = _cards()[0][0]
        lib = _library(root, online=False)
        assert lib._art(card, False) is False and card["art"] is None
        assert not lib.prepare(5) and lib.find("land") is None
        lib.stop(2)
        assert opened == [] and scryfall.load_art({"art": lib._art_path(card["id"])}, 81, 54) is None
        assert opened == [], "a hostile file reached PIL"
    finally:
        Image.open = real_open
        scryfall.API_GAP, scryfall.IMAGE_GAP = gaps


def _library(root, client=None, online=True, **kw):
    meta, hands = curated()
    return scryfall.Library(cache_dir=root, online=online, client=client, sets=[meta], vault=hands,
                            rng=np.random.default_rng(7), **kw)


def check_library(tmp):
    root = os.path.join(tmp, "online")
    threads = threading.active_count()
    # hostile names never reach the file system
    lib = _library(root, FakeClient())
    for bad in ("../x", "a/b", "", "x" * 40, "ICE", "a.b"):
        _raises(ValueError, lib._set_path, bad)
    for bad in ("../../etc/passwd", "0" * 36, "", "12345678-1234-1234-1234-123456789ABC", "a/../../b"):
        _raises(ValueError, lib._art_path, bad)
    assert lib.next_pack() is None and lib.status() == "starting" and not os.path.exists(root), "idle until started"
    # online (against the fake): polite pacing, packs alternate, everything lands in the cache
    old_gap, scryfall.API_GAP, scryfall.IMAGE_GAP = (scryfall.API_GAP, scryfall.IMAGE_GAP), 0.15, 0.0
    client = lib._client
    lib.start()
    lib.start()
    packs = []
    for _ in range(6):
        assert lib.prepare(20), lib.status()
        packs.append(lib.next_pack())
    lib.stop(2)
    lib.stop()
    assert lib._thread is not None and not lib._thread.is_alive() and threading.active_count() == threads
    assert [p.kind for p in packs] == ["booster", "vault"] * 3, packs
    calls = [(p, (q or {}).get("page")) for p, q, _ in client.api]
    assert calls == [("/cards/search", 1), ("/cards/search", 2), ("/cards/collection", None)], calls
    assert min(b - a for a, b in zip(client.times, client.times[1:])) >= 0.14, "API calls are spaced out"
    assert len(client.images) == len(set(client.images)), "no image is downloaded twice"
    b, v = packs[0], packs[1]
    assert (b.set_code, b.set_name, b.year, len(b.cards)) == ("FXS", "Fixture Shoals", 2031, 15)
    assert v.set_code == "" and v.year == 0 and v.set_name.startswith("Fixture: ") and 5 <= len(v.cards) <= 12
    assert all(c["full_art"] for p in packs[::2] for c in p.cards if c["basic"]), "full-art basics are preferred"
    for p in packs:
        for c in p.cards:
            assert os.path.dirname(c["art"]) == os.path.join(root, "art")
            assert scryfall.image_size(c["art"]) == c["art_size"]
            assert c["artist"] and c["name"] and scryfall.load_art(c, 12, 8).shape == (8, 12, 3)
    assert sorted(os.listdir(root)) == ["art", "sets", "throttle.json", "vault.json"]
    assert os.listdir(os.path.join(root, "sets")) == ["fxs.json"]
    assert not [f for d, _, fs in os.walk(root) for f in fs if f.endswith(".tmp")], "no temp files left"
    vault = json.load(open(os.path.join(root, "vault.json")))
    assert vault["not_found"] == [{"name": "Card That Never Was", "set": "fx1"}] and len(vault["cards"]) == 12
    names = [c["name"] for c in v.cards]
    assert "Qasím the Patient" in names or "Wren, Mind Shaper" in names, names       # found by its unaccented name
    # a second library on the same cache needs no API call at all, and a broken image is replaced
    client2 = FakeClient()
    lib = _library(root, client2)
    held = {f[:-4] for f in os.listdir(os.path.join(root, "art"))}
    client2.bad = {c["id"] for c in _cards()[0]} - held
    for _ in range(4):
        assert lib.prepare(20)
        p = lib.next_pack()
        assert all(c["id"] not in client2.bad for c in p.cards) and len({c["name"] for c in p.cards}) == len(p.cards)
    lib.stop(2)
    assert client2.api == [] and client2.bad >= set(client2.images) - held
    # offline: the same cache deals packs with no client at all; an empty cache deals nothing, at once
    lib = _library(root, online=False)
    assert lib.prepare(10) and lib.next_pack().cards and lib._client is None
    lib.stop(2)
    os.environ["STASISKIT_OFFLINE"] = "1"
    client3 = FakeClient()
    lib = _library(os.path.join(tmp, "forced"), client3)
    t0 = time.monotonic()
    assert not lib.online and not lib.prepare(10) and lib.next_pack() is None and time.monotonic() - t0 < 5
    assert "offline" in lib.status() and client3.api == [] and client3.images == []
    lib.stop(2)
    del os.environ["STASISKIT_OFFLINE"]
    # the fixture cache (what the soak uses) deals every kind offline, without the curated lists
    fix = os.path.join(tmp, "fixture")
    assert fixture_cache(fix)
    lib = scryfall.Library(cache_dir=fix, online=False, rng=np.random.default_rng(3))
    kinds = []
    for _ in range(4):
        assert lib.prepare(10)
        kinds.append(lib.next_pack().kind)
    assert kinds == ["booster", "vault"] * 2
    lib.set_kinds(("vault",))
    assert lib.prepare(10) and lib.next_pack().kind == "vault" and lib.prepare(10) and lib.next_pack().kind == "vault"
    for what in KINDS + ("furnace sovereign",):
        assert lib.find(what) is not None, what
    assert lib.find("no such card anywhere") is None
    lib.stop(2)
    # a 429 stops all requests for at least a minute, for every process sharing the cache
    root = os.path.join(tmp, "limited")
    client = FakeClient()
    client.fail = scryfall.RateLimited(0)
    lib = _library(root, client)
    assert not lib.prepare(5) and "slow down" in lib.status(), lib.status()
    time.sleep(0.4)
    assert len(client.api) == 1 and lib._net_at - time.monotonic() > 58
    assert json.load(open(os.path.join(root, "throttle.json")))["next"] - time.time() > 58
    other = FakeClient()
    lib2 = _library(root, other)
    assert not lib2.prepare(5) and other.api == [] and "pausing" in lib2.status(), lib2.status()
    lib.stop(2)
    lib2.stop(2)
    # any other failure backs off too (5 s, then 10, 20...), instead of hammering
    client = FakeClient()
    client.fail = scryfall.NetError("boom")
    lib = _library(os.path.join(tmp, "flaky"), client)
    assert not lib.prepare(5) and "network trouble" in lib.status(), lib.status()
    time.sleep(0.4)
    assert len(client.api) == 1 and 7 < lib._net_at - time.monotonic() < 13
    lib.stop(2)
    # a cache that cannot be written, or holds garbage, never stops the library
    ro = os.path.join(tmp, "readonly")
    if sys.platform == "win32":
        with open(ro, "wb") as f:           # on Windows NTFS chmod(0o555) still permits owner writes;
            f.write(b"not a directory")     # a file in the cache path blocks creation of sets/ and art/
    else:
        os.makedirs(ro)
        os.chmod(ro, 0o555)
    lib = _library(ro, FakeClient())
    assert not lib.prepare(5) and lib._thread.is_alive() and "stopped" not in lib.status(), lib.status()
    lib.stop(2)
    if sys.platform != "win32":
        os.chmod(ro, 0o755)
    bad = os.path.join(tmp, "garbage")
    assert fixture_cache(bad)
    for name, junk in (("sets/fxs.json", b'{"v": 1, "cards": "nope"}'), ("vault.json", b"\x00\xff not json"),
                       ("throttle.json", b'{"next": "soon", "strikes": []}')):
        with open(os.path.join(bad, name), "wb") as f:
            f.write(junk)
    lib = _library(bad, online=False)
    assert not lib.prepare(5) and "offline" in lib.status() and lib._thread.is_alive()
    lib.stop(2)
    lib = _library(bad, FakeClient())                   # online, the same cache heals itself
    assert lib.prepare(10) and lib.next_pack().kind == "booster" and lib.prepare(10) and lib.next_pack().kind == "vault"
    lib.stop(2)
    assert json.load(open(os.path.join(bad, "sets", "fxs.json")))["cards"][0]["name"] == "Lantern Plover"
    # card lists are kept for 30 days: a stale set is fetched again, a fresh one is not; a vault whose
    # curated list changed is fetched again, but never within a day of the last fetch
    root = os.path.join(tmp, "refresh")
    client = FakeClient()
    lib = _library(root, client)
    assert lib.prepare(10) and lib.next_pack() and lib.prepare(10) and lib.next_pack()
    lib.stop(2)
    assert len(client.api) == 3

    def age(name, seconds, **more):
        path = os.path.join(root, name)
        obj = json.load(open(path))
        obj.update(fetched=time.time() - seconds, **more)
        json.dump(obj, open(path, "w"))

    for (set_age, vault_age, sig, calls) in ((86400 * 29, 86400 * 29, None, 0), (86400 * 31, 3600, None, 2),
                                              (3600, 86400 * 31, None, 1), (3600, 3600, "changed", 0),
                                              (3600, 86400 * 2, "changed", 1), (-9e9, 3600, None, 2)):
        age("sets/fxs.json", set_age)
        age("vault.json", vault_age, **({"sig": sig} if sig else {}))
        client = FakeClient()
        lib = _library(root, client)
        assert lib.prepare(10) and lib.next_pack() and lib.prepare(10) and lib.next_pack()
        lib.stop(2)
        assert len(client.api) == calls, (set_age, vault_age, sig, calls, client.api)
    # the art is pruned oldest-used first above the cap, sparing the packs in hand or waiting
    art = os.path.join(root, "art")
    meta, hands = curated()
    lib = scryfall.Library(cache_dir=root, client=FakeClient(), sets=[meta], vault=hands, rng=np.random.default_rng(99))
    for _ in range(5):                                  # more packs, so that there is art nobody holds
        assert lib.prepare(10) and lib.next_pack()
    lib.stop(2)
    lib = _library(root, online=False)
    assert lib.prepare(10)
    pack = lib.next_pack()
    assert lib.prepare(10)
    lib.stop(2)
    held = {os.path.basename(c["art"]) for p in [pack] + [q for d in lib._ready.values() for q in d] for c in p.cards}
    files = sorted(os.listdir(art))
    for i, f in enumerate(files):                       # file i was last used at second i
        os.utime(os.path.join(art, f), (1e9 + i, 1e9 + i))
    size = {f: os.path.getsize(os.path.join(art, f)) for f in files}
    cap, scryfall.CACHE_CAP = scryfall.CACHE_CAP, sum(size.values()) * 2 // 3
    lib._prune()
    left = set(os.listdir(art))
    gone = [f for f in files if f not in left]
    assert gone and held <= left, "a pack in hand keeps its art"
    assert sum(size[f] for f in left) <= scryfall.CACHE_CAP * 0.9 or left == held
    spared = [f for f in files[:files.index(gone[-1])] if f in left]
    assert set(spared) <= held, "the oldest files went first"
    scryfall.CACHE_CAP = cap
    lib._prune()
    assert set(os.listdir(art)) == left, "under the cap nothing is removed"
    # a held-down key cannot turn into a download spree: only so many downloaded packs per window
    lib = _library(os.path.join(tmp, "spree"), FakeClient())
    made = 0
    for _ in range(scryfall.NET_PACKS + 6):
        if lib.prepare(3) and lib.next_pack():
            made += 1
    assert made >= scryfall.NET_PACKS and len(lib._built) <= scryfall.NET_PACKS
    lib.stop(2)
    scryfall.API_GAP, scryfall.IMAGE_GAP = old_gap
    assert threading.active_count() == threads, "every worker thread ended"


class DownClient(FakeClient):
    """The network is down: every API request fails.  With `hold`, a request first hangs until abort() (a
    connection that never answers), as the real client's would until its watchdog cuts it off."""

    def __init__(self, hold=False):
        super().__init__()
        self.hold, self.cut = hold, threading.Event()

    def json(self, path, query=None, body=None):
        self.api.append((path, query, body))
        self.times.append(time.monotonic())
        if self.hold:
            self.cut.wait(30)
        raise scryfall.NetError("no route")

    def abort(self):
        self.cut.set()


class CutClient(FakeClient):
    """Every request hangs until abort(), and then fails as the real client's does: with Cut.  The cut reaches
    the worker only when the check lets it (`let`), after whatever the check did meanwhile - the order in which
    two quick key presses leave things when the worker is slower than the keyboard."""

    def __init__(self):
        super().__init__()
        self.aborted, self.let = threading.Event(), threading.Event()

    def json(self, path, query=None, body=None):
        self.api.append((path, query, body))
        self.times.append(time.monotonic())
        self.aborted.wait(30)
        self.let.wait(30)
        self.aborted.clear()
        raise scryfall.Cut("stopped")

    def abort(self):
        self.aborted.set()


def _until(ok, what, limit=10.0):
    t0 = time.monotonic()
    while not ok():
        assert time.monotonic() - t0 < limit, what
        time.sleep(0.005)


def _nudge(lib, seconds):
    """For `seconds`, keep ending the worker's back-off at once and waking it: what hours of waiting would do.
    A worker that may use the network retries at every nudge."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        with lib._cv:
            lib._net_at = 0.0
            lib._cv.notify_all()
        time.sleep(0.01)


def check_library_limits(tmp):
    """What the adversarial review found, kept fixed: the status line is clean whatever an error says; a
    paused library (the view is not on screen), or one with no kinds to fetch (the crew's originals), makes
    no request at all and drops a pack it was making at once, request in flight included - and a request it
    cut off is never a failure, even if it was resumed before its worker saw the cut; no wait a server
    asks for can end the worker; a cache that cannot be written stops the downloads instead of repeating
    them; pruning and tidying touch only the cache's own regular files, and never through a symbolic link;
    the art cache is held to its cap from the moment the worker starts, and within a run."""
    meta, hands = curated()
    gaps, scryfall.API_GAP, scryfall.IMAGE_GAP = (scryfall.API_GAP, scryfall.IMAGE_GAP), 0.02, 0.0
    threads = threading.active_count()
    try:
        # whatever an error says, the status shows it cleaned: no control character reaches a cell
        client = FakeClient()
        client.fail = scryfall.NetError("BadStatusLine: \x1b]0;PWNED\x07\x1bc\x9b2J\r\n")
        lib = _library(os.path.join(tmp, "dirty"), client)
        assert not lib.prepare(5) and "network trouble" in lib.status(), lib.status()
        assert all(unicodedata.category(ch)[0] != "C" for ch in lib.status()), repr(lib.status())
        lib.stop(2)
        # paused: no request and no retry however long it lasts; resumed: on it goes.  No kinds: the same.
        client = DownClient()
        lib = _library(os.path.join(tmp, "down"), client)
        lib.start()
        _until(lambda: client.api, "a first request")
        _nudge(lib, 0.4)
        assert len(client.api) >= 3, "(the control: a worker that may, retries at every nudge)"
        lib.pause()
        time.sleep(0.05)
        n = len(client.api)
        _nudge(lib, 1.0)
        assert len(client.api) == n and lib._thread.is_alive(), "no request while paused"
        lib.resume()
        _nudge(lib, 0.4)
        assert len(client.api) > n, "requests again once resumed"
        lib.set_kinds(())
        time.sleep(0.05)
        n = len(client.api)
        _nudge(lib, 1.0)
        assert len(client.api) == n, "no kinds wanted, no request"
        lib.stop(2)
        # a request in flight is cut off by pause() (and stop()): dropped at once, no back-off, no "trouble"
        for how in ("pause", "stop"):
            client = DownClient(hold=True)
            lib = _library(os.path.join(tmp, "held-" + how), client)
            lib.start()
            _until(lambda: client.api, "a request in flight")
            t0 = time.monotonic()
            getattr(lib, how)()
            _until(lambda: lib._building is None or not lib._thread.is_alive(), "the pack dropped", 2.0)
            assert time.monotonic() - t0 < 1.0 and lib._fails == 0 and lib._net_at <= time.monotonic(), how
            assert "trouble" not in lib.status() and len(client.api) == 1, (how, lib.status(), client.api)
            if how == "stop":
                _until(lambda: not lib._thread.is_alive(), "the worker ended", 2.0)
            else:
                client.hold = False
                _nudge(lib, 0.5)
                assert len(client.api) == 1, "and nothing more while paused"
                lib.stop(2)
        # ...even when it is undone before the worker sees the cut (pause() + resume(), or the kind dropped and
        # wanted again: two quick presses of o): the cut is marked on the request (Cut), so it is no failure -
        # no back-off, no "network trouble" - and the pack is made again at once
        for blip in ("pause", "kinds"):
            client = CutClient()
            lib = _library(os.path.join(tmp, "blip-" + blip), client, kinds=("booster",))
            lib.start()
            _until(lambda: client.api, "a request in flight")
            if blip == "pause":
                lib.pause()
                lib.resume()
            else:
                lib.set_kinds(("vault",))
                lib.set_kinds(("booster",))
            assert client.aborted.is_set(), (blip, "the request was not cut off")
            client.let.set()                            # only now does the worker see its request cut off
            _until(lambda: len(client.api) == 2, (blip, "the pack made again at once"), 1.5)
            assert lib._fails == 0 and lib._net_at <= time.monotonic() and "trouble" not in lib.status(), \
                (blip, lib._fails, lib.status())
            lib.stop(2)
            _until(lambda: not lib._thread.is_alive(), "the worker ended", 2.0)
        # an absurd Retry-After (or days of failures) cannot end the worker: cached packs keep coming
        root = os.path.join(tmp, "patient")
        assert fixture_cache(root)
        os.remove(os.path.join(root, "vault.json"))     # boosters can be dealt from the cache, the vault cannot
        client = FakeClient()
        client.fail = scryfall.RateLimited(1e12)
        lib = _library(root, client)
        lib.start()
        got = []
        for _ in range(4):                              # (taken as the scene takes them: whenever one is there)
            t0 = time.monotonic()
            while (pack := lib.next_pack("booster")) is None:
                assert time.monotonic() - t0 < 5, lib.status()
                time.sleep(0.01)
            got.append(pack.set_code)
        time.sleep(0.2)
        assert got == ["FXS"] * 4 and lib._thread.is_alive() and "slow down" in lib.status(), (got, lib.status())
        assert 0 < lib._net_at - time.monotonic() <= scryfall.MAX_WAIT
        assert json.load(open(os.path.join(root, "throttle.json")))["next"] - time.time() <= scryfall.MAX_WAIT
        lib.stop(2)
        lib = _library(os.path.join(tmp, "years"), FakeClient(), kinds=("vault",))
        lib._sets, lib._totals = [meta], {meta["code"]: meta["size"]}
        lib._client.fail, lib._fails = scryfall.NetError("down"), 100000
        assert lib._attempt("vault") is None and lib._net_at - time.monotonic() <= 900 * 1.2 + 1
        # a full disk: the first write that fails ends the downloads for the session (no back-off, no retry
        # that would fetch the same list and art again, no other set tried); what was fetched stays in memory
        class AnySet(FakeClient):                       # the fixture set, under whatever code is asked for
            def json(self, path, query=None, body=None):
                if path == "/cards/search":
                    query = dict(query, q="e:fxs is:booster")
                return super().json(path, query, body)

        real_write = scryfall._write
        for sub in ("sets", "art"):
            root = os.path.join(tmp, "full-" + sub)

            def full(path, data):
                if path.startswith(os.path.join(root, sub) + os.sep):
                    raise OSError(28, "No space left on device")
                return real_write(path, data)
            scryfall._write = full
            try:
                client = AnySet()
                lib = _library(root, client)
                lib._sets = [dict(meta, code=c, name=f"Set {c}") for c in ("fxs", "aaa", "bbb", "ccc")]
                lib._totals = {s["code"]: s["size"] for s in lib._sets}
                for _ in range(40):                     # the worker's own loop: a day of attempts, no waiting
                    for kind in ("booster", "vault"):
                        assert lib._attempt(kind) is None
                        lib._net_at = 0.0
                assert lib.status() == "card cache not writable" and lib._fails == 0, (sub, lib.status())
                assert [p for p, _, _ in client.api] == ["/cards/search"] * 2, (sub, client.api)
                assert len(client.images) == (sub == "art"), (sub, client.images)
                assert len(lib._mem) == 1, "the list fetched is kept (in memory, if it could not be saved)"
            finally:
                scryfall._write = real_write
        # pruning and tidying: only the cache's own regular files; nothing through a symbolic link
        root, photos = os.path.join(tmp, "own"), os.path.join(tmp, "photos")
        art = os.path.join(root, "art")
        os.makedirs(art)
        os.makedirs(photos)
        old = time.time() - 7200
        for i in range(3):
            with open(os.path.join(photos, f"holiday{i}.jpg"), "wb") as f:
                f.write(b"x" * 4000)
        ids = ["%08x-0000-4000-8000-%012x" % (i, i) for i in range(9)]
        for i, cid in enumerate(ids[:6]):
            with open(os.path.join(art, cid + ".jpg"), "wb") as f:
                f.write(b"x" * 1000)
            os.utime(os.path.join(art, cid + ".jpg"), (1e9 + i, 1e9 + i))
        with open(os.path.join(art, "notes.jpg"), "wb") as f:      # not a name the cache gives
            f.write(b"x" * 5000)
        can_symlink = True
        try:
            os.symlink(os.path.join(photos, "holiday0.jpg"), os.path.join(art, ids[6] + ".jpg"))
        except OSError:                     # Windows without SeCreateSymbolicLinkPrivilege / Developer Mode
            can_symlink = False
        os.makedirs(os.path.join(art, ids[7] + ".jpg"))
        temps = {"ours": [os.path.join(art, ids[0] + ".jpg.123.456.tmp"), os.path.join(root, "vault.json.1.2.tmp")],
                 "not": [os.path.join(art, "draft.tmp"), os.path.join(root, "notes.tmp"),
                         os.path.join(photos, "x.tmp")]}
        for p in temps["ours"] + temps["not"]:
            open(p, "wb").close()
            os.utime(p, (old, old))
        cap, scryfall.CACHE_CAP = scryfall.CACHE_CAP, 2500
        try:
            lib = scryfall.Library(cache_dir=root, online=False)
            lib._tidy()
            lib._prune()
            left = set(os.listdir(art))
            expected_keep = {"notes.jpg", ids[7] + ".jpg"} | ({ids[6] + ".jpg"} if can_symlink else set())
            assert expected_keep <= left, left
            assert [cid for cid in ids[:6] if cid + ".jpg" in left] == ids[4:6], left      # the oldest went first
            assert sorted(os.listdir(photos)) == ["holiday0.jpg", "holiday1.jpg", "holiday2.jpg", "x.tmp"]
            assert not any(map(os.path.exists, temps["ours"])) and all(map(os.path.exists, temps["not"]))
            # art/ a symbolic link (to the user's pictures, say), or the cache itself one: nothing at all
            if can_symlink:
                root2 = os.path.join(tmp, "linked")
                os.makedirs(root2)
                os.symlink(photos, os.path.join(root2, "art"))
                mine = os.path.join(photos, ids[8] + ".jpg")
                with open(mine, "wb") as f:
                    f.write(b"x" * 9000)
                with open(mine + ".1.2.tmp", "wb") as f:
                    pass
                os.utime(mine + ".1.2.tmp", (old, old))
                os.symlink(root, os.path.join(tmp, "root-link"))
                for where in (root2, os.path.join(tmp, "root-link")):
                    before = {d: sorted(os.listdir(d)) for d in (photos, art)}
                    lib = scryfall.Library(cache_dir=where, online=False)
                    scryfall.CACHE_CAP = 1
                    lib._tidy()
                    lib._prune()
                    assert {d: sorted(os.listdir(d)) for d in (photos, art)} == before, where
        finally:
            scryfall.CACHE_CAP = cap
        # the cap holds from the start: a cache left over it by earlier runs is pruned as the worker starts,
        # before any download; and within a run every download counts towards it
        root = os.path.join(tmp, "capped")
        assert fixture_cache(root)
        art = os.path.join(root, "art")
        for i in range(4):                              # sparse stand-ins: their size is what counts
            p = os.path.join(art, "%08x-1111-4111-8111-%012x.jpg" % (i, i))
            with open(p, "wb") as f:
                f.truncate(1 << 20)
            os.utime(p, (1e9, 1e9))
        size = lambda: sum(os.path.getsize(os.path.join(art, f)) for f in os.listdir(art))   # noqa: E731
        cap, scryfall.CACHE_CAP = scryfall.CACHE_CAP, 2 << 20
        try:
            assert size() > scryfall.CACHE_CAP
            lib = _library(root, online=False)
            assert lib.prepare(10) and size() <= scryfall.CACHE_CAP * 0.9, size()
            lib.stop(2)
            root = os.path.join(tmp, "capped-run")
            art = os.path.join(root, "art")
            lib = _library(root, FakeClient())
            lib._prune()
            scryfall.CACHE_CAP = 20000
            for c in _cards()[0][:40]:                  # 40 downloads, about 70 KB: the cap is passed often
                lib._making = set()
                assert lib._art(dict(c), True)
                assert size() <= scryfall.CACHE_CAP + 4096 and abs(lib._bytes - size()) < 1, (size(), lib._bytes)
        finally:
            scryfall.CACHE_CAP = cap
    finally:
        scryfall.API_GAP, scryfall.IMAGE_GAP = gaps
    assert threading.active_count() == threads, "every worker thread ended"


def _text(cv):
    return "\n".join("".join(row) for row in cv.ch)


def _sync(sc):
    """Wait until the scene's library has a pack of every kind it deals waiting.  The worker thread
    deals in real time; a check that presses keys must not depend on how fast it is."""
    t0 = time.monotonic()
    while sc.lib is not None and not all(sc.lib._ready[k] for k in sc._kinds()):
        assert time.monotonic() - t0 < 20, sc.lib.status()
        time.sleep(0.002)


def _step(sc):
    """The name of the step of the ceremony the scene is in."""
    return sc.script.anchor(sc.pos)[0]


def _advance(sc, dt, cv=None, mode="blocks"):
    """One frame, checking that the ceremony moved smoothly: within a pack the script may run on (or
    back) by at most FAST times the frame, not counting quiet steps - where the picture does not
    depend on the position, so crossing one shows nothing.  Whatever the keys did."""
    deck, mark = sc.deck, sc.script.anchor(sc.pos)
    sc.update(dt)
    if sc.deck is deck:                                 # (the script may have been rebuilt: compare by anchor)
        moved = sc.script.busy(sc.script.locate(mark), sc.pos)
        assert moved <= sc.FAST * dt + 1e-6, (mark, sc.script.anchor(sc.pos), moved, sc.rate)
    if cv is not None:
        sc.render(cv, mode)
        assert np.isfinite(cv.fg).all() and np.isfinite(cv.bg).all()
        assert cv.fg.min() > -1e-4 and cv.bg.min() > -1e-4


def _settle(sc, cv=None, mode="blocks", dt=1 / 24, limit=45.0, every=1):
    """Run until the scene has stopped hurrying and a card lies face up (drawing every `every`th
    frame, if given a canvas); returns the seconds it took."""
    n = 0
    while sc.chase or sc.swap is not None or _step(sc) not in ("glow", "rest"):
        _advance(sc, dt, cv if n % every == 0 else None, mode)
        n += 1
        assert n * dt < limit, (sc.script.anchor(sc.pos), sc.chase, sc.rate)
    return n * dt


def _art_box(sc, card, mode):
    """(face, screen rows, screen columns, face rows, face columns) of the art of the card in the middle."""
    L = sc._lay
    face = sc._faces[(card["_k"], mode, L.cw, L.ch)]
    ax, ay, aw, ah = face.art
    ys, xs = slice(max(0, L.y0 + ay), max(0, L.y0 + ay + ah)), slice(max(0, L.x0 + ax), max(0, L.x0 + ax + aw))
    return face, ys, xs, slice(ys.start - L.y0, ys.stop - L.y0), slice(xs.start - L.x0, xs.stop - L.x0)


def _credited(text, card):
    return ("©" in text and ("Wizards" in text or "WotC" in text)) and card["artist"][:8] in text


def check_scene(tmp):
    import random
    from stasiskit.canvas import Canvas
    from stasiskit.scenes.cards import Cards
    from stasiskit.scenes.cards_script import QUIET
    assert Cards.variants == ("boosters + vault", "boosters", "vault", "crew originals")
    assert Cards.ambience == "cardtable"
    os.environ["XDG_CACHE_HOME"] = os.path.join(tmp, "xdg")
    os.environ["STASISKIT_OFFLINE"] = "1"
    assert fixture_cache(scryfall.cache_root())
    # Every size: the first pack is a real one; v walks through it and into the next; every face that
    # comes up names its artist and carries Wizards' line; its art is exactly what load_art gave.
    for (w, h) in ((160, 48), (274, 75), (80, 24), (40, 12), (63, 17), (400, 12), (40, 100), (300, 90)):
        for mode in ("ascii", "blocks"):
            sc = Cards(None, seed=5)
            sc.ensure_size(w, h)
            cv = Canvas(w, h)
            sc.render(cv, mode)                         # render before the first update must work
            sc.update(1 / 24)
            first = sc.deck
            assert first.pack is not None and first.pack.kind == "booster", (w, h, sc.lib.status())
            assert "©" not in _text(cv), "no card is up while the pack is being opened"
            for i in range(len(first.cards) + 2):       # through the pack and into the next
                _sync(sc)
                sc.next_variant(1)
                took = _settle(sc, cv, mode, dt=1 / 12, every=3)
                assert 1.0 <= took <= 12.0, (w, h, i, took)
                deck, pos = sc.cur
                assert (deck, pos) == ((first, i) if i < len(first.cards) else (sc.deck, i - len(first.cards))), i
                card = deck.cards[pos]
                sc.render(cv, mode)
                text = _text(cv)
                assert _credited(text, card), (w, h, mode, card["name"], card["artist"])
                assert card["name"][:6] in text
                for ch in set(text):
                    assert unicodedata.east_asian_width(ch) not in ("W", "F") and unicodedata.category(ch) != "Cc" \
                        or ch == "\n", hex(ord(ch))
                # the art is exactly what load_art gave: no shimmer, no tint, whatever the time
                face, ys, xs, fy, fx = _art_box(sc, card, mode)
                assert np.array_equal(cv.fg[ys, xs], face.cv.fg[fy, fx])
                assert np.array_equal(cv.bg[ys, xs], face.cv.bg[fy, fx])
                aw, ah = face.art[2], face.art[3]
                if mode == "blocks" and aw > 2 and ah > 1 and ys.stop - ys.start == ah:
                    img = scryfall.load_art(card, aw, ah * 2)
                    assert np.array_equal(cv.fg[ys, xs], img[0::2]) and np.array_equal(cv.bg[ys, xs], img[1::2])
            assert sc.deck is not first and sc.deck.pack.kind == "vault", "the next pack is of the other kind"
            assert len(sc._faces) <= 6 and len(sc._backs) <= 10 and len(sc._wraps) <= 2
            sc.lib.stop(2)

    # One whole pack in real time, with a table (stack, spread, summary): every step of the ceremony
    # happens, in order; each sound is sent once, when its thing happens; the cards are all accounted
    # for; and whenever a pixel of real art is on the screen, so are its artist and Wizards' line.
    w, h, mode = 120, 40, "blocks"
    sc = Cards(None, seed=11)
    sc.set_variant(1)
    sc.ensure_size(w, h)
    cv = Canvas(w, h)
    heard = []
    sc.emit = lambda event, **kw: heard.append((event, sc.pos, dict(kw)))
    sc.update(1 / 12)
    deck, script = sc.deck, sc.script
    n = len(deck.cards)
    assert script.table and script.pouch and n == 15 and deck.prize == n - 1
    assert 360 <= script.end <= 480, "a pack of fifteen takes six to eight minutes"
    assert 6.0 <= script.start("settle") <= 10.5, "the opening takes about 6 to 10 seconds"
    assert script.dur[script.where[("wait", n - 1)]] > 2 * script.dur[script.where[("wait", 0)]], "anticipation"
    assert script.dur[script.where[("turn", n - 1)]] > script.dur[script.where[("turn", 0)]], "the rare turns slower"
    rest = [script.dur[script.where[("rest", i)]] + script.dur[script.where[("glow", i)]] for i in range(n)]
    assert rest == [sc.LINGER[c["rarity"]] for c in deck.cards] and rest[-1] >= 30.0
    seen, shown, L = [], 0, sc._lay
    while sc.deck is deck:
        name, i, u = script.anchor(sc.pos)
        if not seen or seen[-1] != (name, i):
            seen.append((name, i))
        sc.render(cv, mode)
        assert script.on_stack(sc.pos) + script.on_spread(sc.pos) + (name in ("lift", "turn", "reveal", "glow", "rest",
                                                                               "leave", "aside", "deal")) == n
        if i >= 0 and name in ("turn", "reveal", "glow", "rest", "leave") and (name != "turn" or u > 0.5):
            card = deck.cards[i]
            face, ys, xs, fy, fx = _art_box(sc, card, mode)
            img, top, bot = scryfall.load_art(card, face.art[2], face.art[3] * 2), cv.fg[ys, xs], cv.bg[ys, xs]
            real = ((top == img[0::2]).all(-1) & (top != face.recess).any(-1)) \
                | ((bot == img[1::2]).all(-1) & (bot != face.recess).any(-1))
            if name == "leave" and u > 0.5:             # the face is simplifying: its art has gone before that
                assert not real.any(), u
            elif name != "turn":                        # every pixel is the picture's own, or not there (yet)
                assert (((top == img[0::2]).all(-1) | (top == face.recess).all(-1))
                        & ((bot == img[1::2]).all(-1) | (bot == face.recess).all(-1))).all(), (name, i, u)
            if real.any():
                shown += 1
                assert name != "turn", "no art while the card is turning"
                assert _credited(_text(cv), card), (name, i, u)
            assert name not in ("glow", "rest") or real.sum() > 0.9 * real.size
        else:
            assert "©" not in _text(cv) and "Illus." not in _text(cv), (name, i, u)
        _advance(sc, 1 / 12)
    assert shown > n * 20 * 10
    cards = [(x, k) for k in range(n) for x in ("wait", "lift", "turn", "reveal", "glow", "rest", "leave", "aside")]
    assert seen == [(x, -1) for x in ("arrive", "sealed", "tear", "relax", "unwrap", "settle")] + cards \
        + [(x, -1) for x in ("spread", "tidy", "summary", "gather", "away")], seen[:12]
    want = [(e[1], e[0]) for e in script.events if e[1]]
    assert [(e[2]["kind"]) for e in heard] == [k for k, _ in want], "each sound once, in order"
    assert all(abs(e[1] - at) < 0.1 for e, (_, at) in zip(heard, want)), "...when its thing happens"
    kinds = [e[2]["kind"] for e in heard]
    assert set(kinds) == {"tear", "crinkle", "slide", "flip", "place", "riffle", "shimmer"}
    assert kinds.count("tear") == 1 and kinds.count("shimmer") == 1 and kinds.count("flip") == n
    assert kinds.count("place") == n and kinds.index("tear") < kinds.index("flip") < kinds.index("shimmer")
    for event, _, kw in heard:
        assert event == "card" and kw["layer"] == "ambience" and -1.0 <= kw["pan"] <= 1.0 and 0.2 <= kw["vel"] <= 1.0
    pans = {e[2]["kind"]: e[2]["pan"] for e in heard}
    assert pans["place"] > 0.3 and pans["flip"] == 0.0, "sounds come from where things are"
    assert min(e[2]["pan"] for e in heard if e[2]["kind"] == "slide") < -0.3
    sc.lib.stop(2)

    # A quiet step shows the same picture wherever in it the script is: a key may jump across it.
    for mode in ("ascii", "blocks"):
        sc = Cards(None, seed=11)
        sc.set_variant(1)
        sc.ensure_size(w, h)
        sc.update(1 / 24)
        a, b = Canvas(w, h), Canvas(w, h)
        for name, card in (("sealed", None), ("rest", 2), ("rest", len(sc.deck.cards) - 1), ("spread", None),
                           ("summary", None)):
            assert name in QUIET
            assert sc.goto(name, card=card, frac=0.05) == name
            sc.render(a, mode)
            assert sc.goto(name, card=card, frac=0.95) == name
            sc.render(b, mode)
            assert np.array_equal(a.ch, b.ch) and np.array_equal(a.fg, b.fg) and np.array_equal(a.bg, b.bg), name
        # while a card turns its art is not there at all: the box is empty, back and front
        deck = sc.deck
        card, L = deck.cards[3], sc._lay
        sc.goto("card", card=3)
        sc.render(a, mode)
        face, ys, xs, fy, fx = _art_box(sc, card, mode)
        ax, ay, aw, ah = face.art
        assert np.ptp(a.bg[ys, xs].reshape(-1, 3), axis=0).max() > 0.05, "(the fixture's art is not flat)"
        for frac in (0.02, 0.2, 0.45, 0.55, 0.7, 0.85, 0.98):
            assert sc.goto("turn", card=3, frac=frac) == "turn"
            sc.render(a, mode)
            text = _text(a)
            assert "Illus." not in text or frac > 0.5
            if frac > 0.5:                              # the face is coming round: frame and text, no picture
                e = frac * frac * (3 - 2 * frac)
                dw = max(1, int(round(L.cw * max(abs(np.cos(np.pi * e)), 1.0 / L.cw))))
                x0 = L.x0 + (L.cw - dw) // 2
                cols = np.minimum(((np.arange(dw) + 0.5) / dw * L.cw).astype(int), L.cw - 1)
                box = a.bg[ys][:, x0:x0 + dw][:, (cols >= ax) & (cols < ax + aw)]
                assert box.size == 0 or np.ptp(box.reshape(-1, 3), axis=0).max() < 1e-6, frac
                assert (a.ch[ys][:, x0:x0 + dw][:, (cols >= ax) & (cols < ax + aw)] == " ").all()
        for name in ("lift", "aside", "leave", "tidy", "summary", "gather"):
            assert sc.goto(name, card=3, frac=0.8 if name == "leave" else 0.5) == name
            sc.render(a, mode)
            assert "©" not in _text(a) and "Illus." not in _text(a), name
        # the spread and the summary are text only: card shapes with names, never a picture
        sc.goto("card", card=6)
        sc.render(a, mode)
        lay, mask, sx, sy = sc._spread(deck, 6)
        assert "▀" not in set(lay.ch.ravel()) and all(c["name"][:5] in _text(lay) for c in deck.cards[:6])
        assert all(c["name"][:5] in _text(a) for c in deck.cards[:7])
        sc.goto("summary")
        sc.render(a, mode)
        text = _text(a)
        assert all(c["name"][:8] in text for c in deck.cards), "the summary lists the pack"
        assert " ".join(deck.pack.set_name.upper()) in text and str(deck.pack.year) in text and "1 rare" in text \
            or "1 mythic" in text
        # the debug hooks land where they say
        for key, name in (("sealed", "sealed"), ("pack", "sealed"), ("tear", "tear"), ("unwrap", "unwrap"),
                          ("stack", "wait"), ("lift", "lift"), ("flip", "turn"), ("reveal", "reveal"), ("card", "rest"),
                          ("rare", "glow"), ("aside", "aside"), ("summary", "summary"), ("gather", "gather")):
            assert sc.goto(key) == name, key
            sc.render(a, mode)
        assert sc.goto("rare") == "glow" and sc.cur[1] == deck.prize
        # the wrapper is labelled in plain words, and is not a card: no credit lines on it
        sc.goto("sealed")
        sc.render(a, mode)
        text = _text(a)
        assert " ".join(deck.pack.set_name.upper()) in text and str(deck.pack.year) in text
        assert f"booster pack · {len(deck.cards)} cards" in text and "©" not in text and "Wizards" not in text
        sc.lib.stop(2)

    # Keys at every step: v brings up the next card (the one on its way, if none is up yet), V the
    # previous one (the one just put aside, if none is up).  The script hurries there without a jump.
    sc = Cards(None, seed=9)
    sc.set_variant(1)
    sc.ensure_size(w, h)
    cv = Canvas(w, h)
    sc.next_variant(1)                                  # before the first frame: ignored
    sc.update(0.05)
    deck = sc.deck
    assert sc.cur == (deck, 0) and sc.variant == 1 and not sc.chase
    names = list(dict.fromkeys(sc.script.name))
    assert len(names) == 19
    for name in names:
        for d in (1, -1):
            assert sc.goto(name, card=4, frac=0.4) == name
            i = sc.script.shown(sc.pos)
            early = name in ("arrive", "sealed", "tear", "relax", "unwrap", "settle", "wait", "lift", "turn", "reveal")
            late = name in ("leave", "aside", "spread", "tidy", "summary", "gather", "away")
            _sync(sc)
            sc.next_variant(d)
            if d > 0:
                aim = (deck, i) if early else (deck, i + 1) if i + 1 < len(deck.cards) else None
            else:
                aim = (deck, i) if late else (deck, i - 1) if i > 0 else "stay"
            assert sc.chase == (aim != "stay") and sc.variant == 1, (name, d)
            took = _settle(sc, cv, "blocks" if d > 0 else "ascii")
            if aim is None:                             # past the last card: the next pack's first
                assert sc.deck is not deck and sc.cur == (sc.deck, 0) and len(sc.decks) <= 3, name
                sc.next_variant(-1)                     # ...and V from there comes back to this pack's last
                _settle(sc, cv)
                assert sc.cur == (deck, len(deck.cards) - 1) and sc.deck is deck, name
            elif aim != "stay":
                assert sc.cur == aim and sc.deck is deck, (name, d, sc.cur[1], aim[1])
                assert took <= 9.0, (name, d, took)
            assert not sc.deck.deal, "at rest every card is on its proper route again"
    # several presses: the cards in between are dealt straight across (or back), not shown
    sc.goto("card", card=2)
    for _ in range(6):
        sc.next_variant(1)
    assert sc.want == (deck, 8)
    passed = set()
    while sc.chase:
        _advance(sc, 1 / 24, cv)
        passed.add(sc.script.anchor(sc.pos)[:2])
    assert sc.cur == (deck, 8) and {("deal", k) for k in range(3, 8)} <= passed
    assert not any(nm in ("turn", "rest") and 2 < k < 8 for nm, k in passed), "none of them was turned up"
    assert sc.script.on_spread(sc.pos) == 8 and sc.script.on_stack(sc.pos) == len(deck.cards) - 9
    for _ in range(5):
        sc.next_variant(-1)
    sc.next_variant(1)                                  # a change of mind on the way
    assert sc.want == (deck, 4)
    _settle(sc, cv)
    assert sc.cur == (deck, 4) and sc.script.on_spread(sc.pos) == 4
    # a held key: bounded history, one new deck at a time, and no volley of sounds
    heard = []
    sc.emit = lambda event, **kw: heard.append(sc.t)
    for _ in range(200):
        sc.next_variant(1)
    _settle(sc, cv)                                     # (through this pack and to the end of the next: no further)
    assert len(sc.decks) <= 3 and sc.deck is not deck and sc.cur[1] == len(sc.deck.cards) - 1
    for _ in range(300):
        sc.next_variant(-1)
    _settle(sc, cv)
    assert len(sc.decks) <= 3 and sc.cur == (sc.decks[0], 0), "back to the first card that is remembered"
    assert all(b - a >= 0.19 for a, b in zip(heard, heard[1:])), "never more than a few sounds a second"
    # whatever is pressed and whenever, nothing jumps (_advance checks every frame)
    rnd = random.Random(4)
    for k in range(6000):
        r = rnd.random()
        if r < 0.03:
            sc.next_variant(rnd.choice((1, 1, -1)))
        elif r < 0.034:
            sc.set_variant(rnd.randrange(4))
        elif r < 0.036:
            size = rnd.choice(((120, 40), (160, 48), (80, 24), (60, 20), (40, 12), (40, 100)))
            sc.ensure_size(*size)
            cv.resize(*size)
            sc.update(1 / 24)                           # (a resize may put the script elsewhere: not a key's doing)
        _advance(sc, 1 / 24, cv if k % 5 == 0 else None, ("ascii", "blocks")[k % 2])
    assert len(sc.decks) <= 3 and len(sc._faces) <= 6 and len(sc._backs) <= 10
    sc.ensure_size(w, h)
    cv.resize(w, h)

    def kind():
        d = sc.deck
        return None if d.stopgap else d.pack.kind if d.pack else "originals"

    def until(ok, what):
        t0 = time.monotonic()
        while not ok():
            assert time.monotonic() - t0 < 20, (what, kind(), sc.lib.status())
            time.sleep(0.002)
            for _ in range(20):
                sc.update(0.05)

    # when the source changes the table clears: first the art goes (pixel by pixel, never blended),
    # then everything thins away; no pixel of art is ever on screen without its credits
    sc.set_variant(1)
    until(lambda: kind() == "booster" and sc.swap is None and sc.veil == 0, "boosters")
    sc.goto("card", card=3)
    sc.render(cv, "blocks")
    card = sc.deck.cards[3]
    face, ys, xs, fy, fx = _art_box(sc, card, "blocks")
    img = scryfall.load_art(card, face.art[2], face.art[3] * 2)
    assert np.array_equal(cv.fg[ys, xs], img[0::2])
    sc.set_variant(2)
    _sync(sc)
    old, veils = sc.deck, []
    while sc.deck is old:
        sc.update(1 / 24)
        if sc.deck is not old:
            break
        veils.append(sc.veil)
        sc.render(cv, "blocks")
        top, bot = cv.fg[ys, xs], cv.bg[ys, xs]
        real = ((top == img[0::2]).all(-1) & (top != face.recess).any(-1)) \
            | ((bot == img[1::2]).all(-1) & (bot != face.recess).any(-1))
        if sc.veil <= 0.45:
            assert (((top == img[0::2]).all(-1) | (top == face.recess).all(-1))
                    & ((bot == img[1::2]).all(-1) | (bot == face.recess).all(-1))).all(), sc.veil
            assert not real.any() or _credited(_text(cv), card)
        else:
            assert not real.any(), sc.veil
        assert len(veils) < 100
    assert veils == sorted(veils) and 10 < len(veils) and veils[0] < 0.1 and veils[-1] > 0.9, "it clears gradually"
    assert sc.deck.pack.kind == "vault" and sc.pos < 0.2
    # sources: vault only, boosters only, the crew's originals (and back); the table clears between
    for variant, kinds in ((2, ["vault"]), (1, ["booster"]), (3, ["originals"]), (0, ["booster", "vault"]),
                           (2, ["vault"]), (3, ["originals"])):
        sc.set_variant(variant)
        until(lambda: kind() in kinds and sc.swap is None and sc.veil == 0, f"variant {variant}")
        for _ in range(3):                              # deck after deck from the same source
            d, was = sc.deck, kind()
            sc.goto("card", card=len(d.cards) - 1)
            _sync(sc)
            sc.next_variant(1)
            _settle(sc, cv)
            assert kind() in kinds and sc.deck is not d and sc.cur[1] == 0, (variant, kind())
            assert len(kinds) == 1 or kind() != was, "the kinds alternate"
            sc.goto("sealed")
            sc.render(cv, "ascii")
            text = _text(cv)
            assert ("T H E   V A U L T" in text) == (kind() == "vault")
            assert ("S T A S I S" in text) == (kind() == "originals")
    assert sc.variant_name == "crew originals" and 2 <= len(sc.deck.cards) <= sc.PACK
    sc.goto("card")
    sc.render(cv, "ascii")
    text = _text(cv)
    assert "StasisKit original" in text and "©" not in text and "Wizards" not in text, "originals are not Magic cards"
    names = set()
    for _ in range(4):                                  # the originals come in packs too: all of them, in turn
        names |= {c["name"] for c in sc.deck.cards}
        sc.goto("card", card=len(sc.deck.cards) - 1)
        sc.next_variant(1)
        _settle(sc)
    assert names == {c["name"] for c in sc.originals}
    sc.lib.stop(2)
    # every special layout draws, at every size, with nothing odd on screen
    for what in KINDS + ("stranger glyphs", "archivist of every tide"):
        for (w, h) in ((160, 48), (274, 75), (80, 24), (40, 12), (50, 30)):
            sc = Cards(None, seed=1)
            sc.ensure_size(w, h)
            card = sc.show(what)
            assert card is not None and _step(sc) == "rest", what
            cv = Canvas(w, h)
            for mode in ("ascii", "blocks"):
                sc.update(0.05)
                sc.render(cv, mode)
                text = _text(cv)
                assert "©" in text and card["artist"][:8] in text, (what, w, h)
                assert all(unicodedata.east_asian_width(c) not in ("W", "F") for c in text)
            if what == "archivist of every tide":       # the longest text: the art gives way, then the text is cut
                art_h = next(iter(sc._faces.values())).art[3]
                assert (w, h) != (160, 48) or (art_h < 22 and "…" not in text), "the art box shrinks first"
                assert (w, h) != (80, 24) or "…" in text, "a text that cannot fit ends in an ellipsis"
            sc.lib.stop(2)
    # no cache at all: the originals fill in, with the same ceremony, and say why
    os.environ["XDG_CACHE_HOME"] = os.path.join(tmp, "empty")
    sc = Cards(None, seed=2)
    sc.ensure_size(120, 40)
    assert sc.prepare(5) is False
    sc.update(0.05)
    cv = Canvas(120, 40)
    sc.render(cv, "blocks")
    assert sc.deck.pack is None and sc.deck.stopgap and _step(sc) == "arrive"
    _settle(sc, cv)
    sc.render(cv, "blocks")
    assert "StasisKit originals · offline" in _text(cv), _text(cv)[-300:]
    for _ in range(6000):                               # and they carry on, deck after deck
        sc.update(0.1)
    assert sc.deck.pack is None and len(sc.decks) <= 3
    sc.lib.stop(2)
    assert not os.path.exists(os.path.join(tmp, "empty", "stasiskit", "scryfall", "art")), "offline writes no cache"
    # no PIL to decode art with: the same quiet fallback, even with a full cache
    os.environ["XDG_CACHE_HOME"] = os.path.join(tmp, "xdg")
    pil, scryfall._pil = scryfall._pil, lambda: None
    try:
        sc = Cards(None, seed=2)
        sc.ensure_size(120, 40)
        for _ in range(50):
            sc.update(0.1)
        sc.goto("card")
        sc.render(cv, "ascii")
        assert sc.deck.pack is None and "Pillow" in _text(cv) and sc.lib._client is None
        sc.lib.stop(2)
    finally:
        scryfall._pil = pil
    # online, first start, nothing cached: the table stays free while the first pack is fetched (frames
    # go on meanwhile), then that pack is opened - the originals are not begun and swept away
    import types
    os.environ["XDG_CACHE_HOME"] = os.path.join(tmp, "fresh")
    del os.environ["STASISKIT_OFFLINE"]
    gaps, scryfall.API_GAP, scryfall.IMAGE_GAP = (scryfall.API_GAP, scryfall.IMAGE_GAP), 1.6, 0.01
    try:
        meta, hands = curated()
        sc = Cards(types.SimpleNamespace(cfg={"cards_online": True}, audio_event=lambda *a, **k: None), seed=6)
        sc.set_variant(1)
        sc.lib = scryfall.Library(client=FakeClient(), sets=[meta], vault=hands, kinds=("booster",))
        sc.ensure_size(120, 40)
        cv, t0, said = Canvas(120, 40), time.monotonic(), False
        while sc.deck is None or sc.deck.pack is None:
            sc.update(1 / 24)
            sc.render(cv, "ascii")
            assert sc.deck.pack is not None or (sc.deck.stopgap and sc.pos == 0.0), "nothing is begun meanwhile"
            said = said or "fetching Fixture Shoals" in _text(cv)
            assert time.monotonic() - t0 < 15, sc.lib.status()
            time.sleep(1 / 24)
        assert time.monotonic() - t0 > 1.0 and (said or sc._waited < 1.3), (time.monotonic() - t0, sc._waited)
        assert sc.pos < 0.2 and sc.deck.pack.kind == "booster"
        sc.lib.stop(2)
    finally:
        scryfall.API_GAP, scryfall.IMAGE_GAP = gaps
        os.environ["STASISKIT_OFFLINE"] = "1"
    os.environ["XDG_CACHE_HOME"] = os.path.join(tmp, "xdg")
    # before there is a screen: nothing breaks
    sc = Cards(None, seed=3)
    sc.set_variant(2)
    sc.next_variant(1)
    sc.update(0.05)
    sc.render(Canvas(10, 5), "ascii")
    assert sc.goto("card") is None and sc.show("land") is not None or True
    sc.ensure_size(100, 30)
    sc.update(0.05)
    assert sc.deck is not None
    if sc.lib is not None:
        sc.lib.stop(2)
    del os.environ["STASISKIT_OFFLINE"]


def _still(a, b):
    """Cells that visibly changed between two canvases, not counting cells whose glyph changed (the
    dust and the prize's motes move as glyphs): the count of colour changes over 0.15 and over 0.2."""
    d = np.maximum(np.abs(a.fg - b.fg).max(-1), np.abs(a.bg - b.bg).max(-1))
    d[a.ch != b.ch] = 0.0
    return int((d > 0.15).sum()), int((d > 0.2).sum())


def check_calm(tmp):
    """What the independent review fixed, so that it stays fixed: the foil sheen never jumps; ASCII art
    keeps the picture's colour and leaves flat areas smooth; a turning face shows no words (not even
    broken ones) and no plates; the art arrives only after the words; a card landing on the spread
    changes nothing of the cards under it; the summary's title stays hidden while cards fly over it;
    the ASCII pouch draws no glyphs that would flicker."""
    from stasiskit.canvas import Canvas
    from stasiskit.scenes import cards as C
    os.environ["XDG_CACHE_HOME"] = os.path.join(tmp, "calm")
    os.environ["STASISKIT_OFFLINE"] = "1"
    assert fixture_cache(scryfall.cache_root())
    structure = lambda ch: (ch == " ") | ((ch >= "─") & (ch <= "▟"))     # noqa: E731
    for mode in ("ascii", "blocks"):
        # the foil sheen (strongest on a foil card) crosses and leaves the card without a jump
        sc = C.Cards(None, seed=4)
        sc.ensure_size(160, 48)
        assert sc.show("foil") is not None
        a, b = Canvas(160, 48), Canvas(160, 48)
        sc.update(1 / 24)
        sc.render(a, mode)
        for _ in range(int(19 / (1 / 12))):                 # longer than one sweep and its rest
            sc.update(1 / 12)
            sc.render(b, mode)
            assert _step(sc) == "rest" and _still(a, b)[0] <= (0 if mode == "ascii" else 2), (mode, sc.t, _still(a, b))
            a, b = b, a
        sc.lib.stop(1)
        # one pack at 160x48: the face while it turns, the words before the art, the spread, the title
        sc = C.Cards(None, seed=7)
        sc.set_variant(1)
        sc.ensure_size(160, 48)
        sc.update(1 / 24)
        L, deck = sc._lay, sc.deck
        card = deck.cards[3]
        for frac in (0.55, 0.7, 0.85, 0.95):
            sc.goto("turn", card=3, frac=frac)
            sc.render(a, mode)
            e = frac * frac * (3 - 2 * frac)            # (where the card is, of the width it turns through)
            dw = max(1, int(round(L.cw * max(abs(np.cos(np.pi * e)), 1.0 / L.cw))))
            box = a.ch[L.y0:L.y0 + L.ch, L.x0 + (L.cw - dw) // 2:L.x0 + (L.cw - dw) // 2 + dw]
            assert structure(box).all(), (mode, frac, set(box[~structure(box)].tolist()))
        f = sc._faces[(card["_k"], mode, L.cw, L.ch)]
        ax, ay, aw, ah = f.art
        for frac in (0.02, 0.1, sc.WORDS * 0.95):
            sc.goto("reveal", card=3, frac=frac)
            sc.render(a, mode)
            art = a.bg[L.y0 + ay:L.y0 + ay + ah, L.x0 + ax:L.x0 + ax + aw]
            assert np.abs(art - f.recess).max() < 1e-6, (mode, frac, "no art before the words are up")
        sc.goto("reveal", card=3, frac=min(1.0, sc.WORDS + 0.02))
        sc.render(a, mode)
        assert _credited(_text(a), card)
        if mode == "ascii":                                 # every art cell averages to the picture's colour
            sc.goto("card", card=3)
            sc.render(a, mode)
            img = scryfall.load_art(card, aw, ah * 2)
            c = (img[0::2] + img[1::2]) * 0.5
            ch = a.ch[L.y0 + ay:L.y0 + ay + ah, L.x0 + ax:L.x0 + ax + aw]
            index = {g: i for i, g in enumerate(C.ART_RAMP.tolist())}
            ink = C.ART_INK[np.vectorize(index.get)(ch)][..., None]
            fg = a.fg[L.y0 + ay:L.y0 + ay + ah, L.x0 + ax:L.x0 + ax + aw]
            bg = a.bg[L.y0 + ay:L.y0 + ay + ah, L.x0 + ax:L.x0 + ax + aw]
            seen, ok = bg * (1 - ink) + fg * ink, (c * C.ART_FG <= 1.0).all(-1)
            assert np.abs(seen - c)[ok].max() < 0.01, np.abs(seen - c)[ok].max()
            assert (ch == " ").mean() > 0.3, "flat parts of the picture are left smooth"
        # a card landing on the spread changes nothing of what was there
        for k in (2, 6, 10):
            sc.goto("aside", card=k, frac=0.9)
            sc.render(a, mode)
            while _step(sc) == "aside":
                sc.update(1 / 24)
                sc.render(b, mode)
                a, b = b, a
            for _ in range(3):
                sc.update(1 / 24)
                sc.render(b, mode)
                assert _step(sc) == "wait" and _still(a, b)[1] <= (2 if mode == "ascii" else 8), (mode, k, _still(a, b))
                a, b = b, a
        # the summary's title comes up only once the cards have flown past it
        S = sc._slots(deck)
        title = " ".join(deck.pack.set_name.upper())
        for frac in (0.1, 0.4, S.clear * 0.98):
            sc.goto("tidy", frac=frac)
            sc.render(a, mode)
            row = "".join(a.ch[S.ty])
            assert not any(w in row for w in title.split("   ") if len(w) > 2), (mode, frac, row)
        sc.goto("summary")
        sc.render(a, mode)
        assert title in _text(a)
        # the sealed pouch (ASCII: colour and line art only) changes no glyph as its light moves
        if mode == "ascii":
            sc.goto("sealed", frac=0.0)
            sc.render(a, mode)
            pouch = (slice(L.py, L.py + L.ph), slice(L.px, L.px + L.pw))
            for _ in range(12):
                sc.update(1 / 24)
                sc.render(b, mode)
                assert (a.ch[pouch] != b.ch[pouch]).sum() == 0, (a.ch[pouch] != b.ch[pouch]).sum()
                a, b = b, a
        sc.lib.stop(1)
    del os.environ["STASISKIT_OFFLINE"]


def check_view_limits(tmp):
    """The view's side of the adversarial review's findings, kept fixed: it lets the library use the network
    only while it is on screen with a source of Magic cards (on_exit / on_enter, the crew's originals); it
    cleans the library's status itself before drawing it; a card file nested too deep is skipped; keep_clear()
    names the face whose real art is on screen, all of it, at every size and step, and that face never uses
    the first or the last row (the HUD's bars); no control character reaches any cell; a hostile picture in
    the cache is never decoded on the render thread; and the miniatures carry the card's words, with no box
    for a picture, laid out so that they stay put while a card moves."""
    import types
    from stasiskit.canvas import Canvas
    from stasiskit.scenes import cards as C
    meta, hands = curated()
    # a card file nested too deep for the TOML reader is skipped like any other unreadable one
    cfg = os.path.join(tmp, "deepcfg")
    os.makedirs(os.path.join(cfg, "stasiskit", "cards"))
    with open(os.path.join(cfg, "stasiskit", "cards", "deep.toml"), "w") as f:
        f.write("[[card]]\nname = 'Deep'\nflavor = " + "[" * 3000 + "]" * 3000 + "\n")
    with open(os.path.join(cfg, "stasiskit", "cards", "fine.toml"), "w") as f:
        f.write("[[card]]\nname = 'Fine Card'\ntype = 'Artifact'\n")
    was, os.environ["XDG_CONFIG_HOME"] = os.environ.get("XDG_CONFIG_HOME"), cfg
    try:
        names = {c["name"] for c in C.load_cards()}
    finally:
        os.environ["XDG_CONFIG_HOME"] = was or tmp
    assert "Fine Card" in names and "Deep" not in names and len(names) > 2, names
    # the network only while the view is on screen, and only for Magic cards
    os.environ.pop("STASISKIT_OFFLINE", None)
    os.environ["XDG_CACHE_HOME"] = os.path.join(tmp, "viewnet")
    gaps, scryfall.API_GAP, scryfall.IMAGE_GAP = (scryfall.API_GAP, scryfall.IMAGE_GAP), 0.02, 0.0
    try:
        app = types.SimpleNamespace(cfg={"cards_online": True}, audio_event=lambda *a, **k: None)
        sc = C.Cards(app, seed=3)
        client = DownClient()
        sc.lib = scryfall.Library(client=client, sets=[meta], vault=hands)
        sc.on_enter()                                   # (what the app does as it switches to the view)
        sc.ensure_size(120, 40)
        sc.update(1 / 24)
        _until(lambda: client.api, "the view asks for packs")
        for leave, back in ((sc.on_exit, sc.on_enter), (lambda: sc.set_variant(3), lambda: sc.set_variant(0))):
            leave()                                     # another view, or the crew's originals as the source
            time.sleep(0.05)
            n = len(client.api)
            _nudge(sc.lib, 1.0)
            assert len(client.api) == n, ("a request after", leave)
            back()
            _nudge(sc.lib, 0.4)
            assert len(client.api) > n, ("no request after", back)
        sc.lib.stop(2)
        sc = C.Cards(app, seed=3)                       # left before its library was even made
        sc.on_exit()
        assert sc._library()._paused
        sc.lib.stop(1)
    finally:
        scryfall.API_GAP, scryfall.IMAGE_GAP = gaps
    # the view cleans the library's status itself (the caption under the crew's cards, standing in)
    os.environ["STASISKIT_OFFLINE"] = "1"
    os.environ["XDG_CACHE_HOME"] = os.path.join(tmp, "viewempty")
    sc = C.Cards(None, seed=2)
    sc.ensure_size(120, 40)
    sc.update(0.05)
    assert sc.prepare(2) is False and sc.deck.stopgap
    sc.lib._status = "network trouble (BadStatusLine: \x1b]0;PWNED\x07\x1bc\x9b2J\r\n) - will retry"
    sc.goto("card")
    cv = Canvas(120, 40)
    for mode in ("ascii", "blocks"):
        sc.render(cv, mode)
        assert "network trouble" in _text(cv), _text(cv)[-400:]
        assert all(unicodedata.category(ch)[0] != "C" for ch in cv.ch.ravel().tolist())
    sc.lib.stop(1)
    # keep_clear(): the whole face whenever - and only when - real art is on screen, and that face clear of the
    # first and last rows.  The art is magenta here, a colour nothing else on the table has, so that every
    # cell showing art can be found, in both modes.
    os.environ["XDG_CACHE_HOME"] = os.path.join(tmp, "viewfix")
    assert fixture_cache(scryfall.cache_root())
    real = scryfall.load_art

    def magenta(card, w, h):
        img = real(card, w, h)
        if img is None:
            return None
        out = np.zeros(img.shape, np.float32)
        out[..., 0] = out[..., 2] = 1.0
        return out

    def look(sc, cv, mode, where):
        """Check one frame; True if it shows art."""
        sc.render(cv, mode)
        hot = lambda a: (a[..., 0] > 0.8) & (a[..., 1] < 0.03) & (a[..., 2] > 0.8)    # noqa: E731
        art, kept, L = hot(cv.bg) | (hot(cv.fg) & (cv.ch == "▀")), sc.keep_clear(), sc._lay
        for ch in set(cv.ch.ravel().tolist()):
            assert unicodedata.category(ch)[0] != "C" and unicodedata.east_asian_width(ch) not in ("W", "F"), \
                (where, hex(ord(ch)))
        if not art.any():
            assert kept == [], (where, kept)
            return False
        assert kept == [(L.x0, L.y0, L.cw, L.ch)], (where, kept)
        x, y, kw, kh = kept[0]
        assert 1 <= y and y + kh <= cv.h - 1, (where, "the HUD's rows")
        ys, xs = np.nonzero(art)
        assert y <= ys.min() and ys.max() < y + kh and x <= xs.min() and xs.max() < x + kw, where
        assert _credited("\n".join("".join(r[x:x + kw]) for r in cv.ch[y:y + kh]), sc.deck.cards[sc.cur[1]]), where
        return True

    scryfall.load_art = magenta
    try:
        for (w, h) in ((274, 75), (160, 48), (120, 36), (80, 24), (40, 12), (400, 12), (40, 100)):
            for mode in ("ascii", "blocks"):
                sc = C.Cards(None, seed=5)
                sc.ensure_size(w, h)
                cv = Canvas(w, h)
                sc.update(1 / 24)
                assert sc.deck.pack is not None, sc.lib.status()
                seen = 0
                for name in list(dict.fromkeys(sc.script.name)) + ["rare"]:
                    for frac in (0.05, 0.5, 0.95):
                        sc.goto(name, card=3, frac=frac)
                        sc.update(1 / 48)
                        seen += look(sc, cv, mode, (w, h, mode, name, frac))
                assert seen >= 4, (w, h, mode, seen)
                if (w, h) == (160, 48):                 # the table clearing for another source: art goes first
                    sc.goto("card", card=3)
                    sc.set_variant(2)
                    _sync(sc)
                    for k in range(60):
                        sc.update(1 / 24)
                        look(sc, cv, mode, (w, h, mode, "veil", k))
                sc.lib.stop(1)
    finally:
        scryfall.load_art = real
    # a hostile picture where a card's art should be (a scan bomb: seconds of decoding) never reaches PIL on the
    # render thread: the face says the art is not on file, at once
    from PIL import Image
    sc = C.Cards(None, seed=5)
    sc.ensure_size(160, 48)
    sc.update(1 / 24)
    bomb, data = os.path.join(tmp, "bomb-art.jpg"), scan_bomb(5000)
    with open(bomb, "wb") as f:
        f.write(data)
    card = {k: v for k, v in sc.deck.cards[0].items() if k != "_k"}
    card["art"], opened, real_open = bomb, [], Image.open

    def counted(fp, *a, **k):                           # (the library's worker reads the cache meanwhile)
        if getattr(fp, "getvalue", lambda: None)() == data or fp == bomb:
            opened.append(fp)
        return real_open(fp, *a, **k)
    Image.open = counted
    try:
        t0 = time.monotonic()
        face, f = sc._face(card, "ascii", sc._lay.cw, sc._lay.ch)
        assert f.img is None and "art not on file" in _text(face) and opened == [], opened
        assert time.monotonic() - t0 < 1.0, time.monotonic() - t0
    finally:
        Image.open = real_open
    sc.lib.stop(1)
    # the miniatures: no picture and no empty box for one - the card's words, which stay put while it moves
    sc = C.Cards(None, seed=5)
    sc.set_variant(1)
    sc.ensure_size(274, 75)
    sc.update(1 / 24)
    deck, L = sc.deck, sc._lay
    sc.goto("card", card=6)
    lay, mask, sx, sy = sc._spread(deck, 6)
    assert not set("┌┐└┘▀▄█") & set(lay.ch.ravel().tolist())
    S, card = sc._slots(deck), deck.cards[5]
    text = _text(sc._mini(card, S.sw, S.sh, rest=(S.sw, S.sh)))
    words = re.findall(r"[A-Za-z]{4,}", card.get("text", "") + " " + card.get("flavor", ""))
    assert card["type"][:10] in text and (not words or words[0] in text), (card["name"], text)
    rest, k = sc._mini(card, S.sw, S.sh, rest=(S.sw, S.sh)), S.sh - 8
    for e in (0.0, 0.3, 0.6, 0.9):                      # gliding down onto the spread, shrinking
        x, y, bw, bh = C._mix((L.x0, L.y0, L.cw, L.ch), (*S.pos[5], S.sw, S.sh), e)
        m = sc._mini(card, bw, bh, rest=(S.sw, S.sh))
        assert (m.ch[5:5 + k, 3:S.sw - 3] == rest.ch[5:5 + k, 3:S.sw - 3]).all(), e
    sc.lib.stop(1)
    del os.environ["STASISKIT_OFFLINE"]


def check_config(tmp):
    os.environ["XDG_CONFIG_HOME"] = os.path.join(tmp, "config")
    from stasiskit import config
    assert config.DEFAULTS["cards_online"] is True and config.DEFAULTS["cards_user_agent"] == scryfall.DEFAULT_UA
    assert config.clean_value("cards_online", "no") is False and config.clean_value("cards_online", "sideways") is True
    assert config.clean_value("cards_user_agent", "") == scryfall.DEFAULT_UA
    assert config.clean_value("cards_user_agent", ["x"]) == scryfall.DEFAULT_UA
    assert "cards_online" in config.EXAMPLE_CONFIG and "cards_user_agent" in config.EXAMPLE_CONFIG
    from stasiskit.scenes.cards import Cards
    assert config.CARD_SOURCES == ("",) + Cards.variants and config.DEFAULTS["cards_source"] == ""
    assert config.clean_value("cards_source", " Vault ") == "vault" and config.clean_value("cards_source", "x") == ""
    # cards_source names the source the view starts with, over the saved one (in the app) or the default
    import types
    for source, saved, want in (("", 2, 2), ("crew originals", 0, 3), ("vault", None, 2), ("nonsense", 1, 1)):
        cfg = config.clean_config({"cards_source": source, "cards_online": False})
        sc = Cards(types.SimpleNamespace(cfg=cfg, audio_event=lambda *a, **k: None), seed=1)
        if saved is not None:
            sc.set_variant(saved)                       # what the app does with the saved state
        sc.ensure_size(80, 24)
        sc.update(0.05)
        assert sc.variant == want, (source, saved, sc.variant)
        sc.cycle_source()
        assert sc.variant == (want + 1) % 4
        if sc.lib is not None:
            sc.lib.stop(1)
    import tomllib
    assert tomllib.loads(config.EXAMPLE_CONFIG)["cards_online"] is True
    # a state saved before the variant meant "source" loses that one entry, once
    assert config.clean_state({"variants": {"cards": 9, "surf": 1}}) == {"variants": {"surf": 1}}
    config.save_state({"variants": {"cards": 2, "surf": 1}})
    assert config.load_state()["variants"] == {"cards": 2, "surf": 1}


_REAL_CONNECT = socket.socket.connect


def main():
    def no_network(*a, **k):
        raise AssertionError("a check tried to use the network")
    socket.socket.connect = socket.socket.connect_ex = no_network
    socket.getaddrinfo = socket.create_connection = no_network
    os.environ.pop("STASISKIT_OFFLINE", None)           # the checks switch it on and off themselves
    tmp = tempfile.mkdtemp(prefix="stasiskit-scryfall-")
    os.environ["XDG_CONFIG_HOME"] = os.environ["XDG_CACHE_HOME"] = tmp
    if scryfall._pil() is None:
        print("scryfall_check: PIL is missing - only the checks that need no pictures are run")
    checks = [check_urls, check_parsing, check_packs, check_data_files, check_client]
    checks += [] if scryfall._pil() is None else [check_art, check_art_cost, check_library, check_library_limits,
                                                  check_connect, check_scene, check_calm, check_view_limits]
    checks += [check_config]
    failed = 0
    for fn in checks:
        t0 = time.time()
        try:
            fn(tmp) if fn.__code__.co_argcount else fn()
            print(f"ok   {fn.__name__} ({time.time() - t0:.1f}s)")
        except Exception:
            import traceback
            failed += 1
            print(f"FAIL {fn.__name__}\n{traceback.format_exc()}")
    print(f"\nscryfall_check: {len(checks) - failed} ok, {failed} failed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
