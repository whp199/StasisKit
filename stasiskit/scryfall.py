# SPDX-License-Identifier: AGPL-3.0-or-later
"""Real Magic: The Gathering cards for the Arcane Archive, from the Scryfall API.

Four layers, bottom up:

  client   urllib over HTTPS to api.scryfall.com and, for card art, to hosts
           ending in .scryfall.io - nothing else, ever.  No cookies, nothing
           about the user or the machine, a generic User-Agent, size caps on
           every response and a deadline over each whole exchange, from the
           name lookup to the last byte (a watchdog cuts it off wherever it
           waits: lookup, connect, handshake, headers and body alike).
  cache    $XDG_CACHE_HOME/stasiskit/scryfall/: sets/<code>.json, vault.json and
           art/<card id>.jpg.  File names come only from validated ids, writes
           are atomic, art is pruned least-recently-used above 150 MB (only the
           files the cache wrote itself; a cache that cannot be written stops
           the downloads for the session).
  packs    pure functions.  slim() and normalize() turn untrusted JSON into clean
           display dicts; build_booster() deals a pack with the composition of
           the set's era; deal_hand() deals a "vault" hand of famous cards.
  Library  what the scene talks to.  A daemon thread keeps a couple of packs
           ready.  A pack is ready only when its card data AND its art are on
           disk, so next_pack() never blocks and the render path never waits on
           the network.  Offline, rate-limited or broken, it deals from the
           cache, or nothing at all (the scene then shows its own originals).
           The scene pauses it whenever the view is not on screen: no request,
           no download, no retry until it is resumed.

Manners (Scryfall's API rules): one API request a second at most (their limit is
two), shared between processes through a stamp in the cache; a 429 stops all
requests for at least a minute, twice as long each time it repeats; other
failures back off exponentially; card lists are kept for 30 days; art is fetched
one image at a time with a pause, and never twice.  No pause is ever longer than
MAX_WAIT, whatever a server asks for.

Everything downloaded is untrusted: JSON is type- and length-checked field by
field, every string is cleaned for the terminal (a failed request is described
in words of our own, never with the text of its error), and images must be JPEG -
by their Content-Type, by their first bytes, and to PIL, which is given no other
decoder.  Before anything decodes them, downloaded and cached alike, their markers
are walked (jpeg_frame()): a picture larger than an art crop needs, or with more
scans than one has, is refused, so decoding one costs milliseconds wherever it
happens - the render thread included.  STASISKIT_OFFLINE=1 forbids the network
outright.

The image rules that the scene must keep: the art crop is shown with its artist
and Wizards' copyright line next to it, scaled uniformly (load_art() centre-crops,
it never stretches), and never tinted.

A booster is dealt from Scryfall's own list of a set's booster cards (the search
"e:CODE is:booster", every printing, minus what in_boosters() refuses) by one of
the MODELS.  It is a plausible pack, not a simulation of the print sheets:
  - rarity is Scryfall's.  The U1 / U2 / C1 sheet frequencies of the first sets are
    not modelled, beyond rares being scarcer on the uncommon sheet they shared in
    the 8-card packs;
  - Alpha and Revised commons include a basic land now and then (the real sheets
    carried far more of them), and the rare is never an Island;
  - there are no special slots: no timeshifted, double-faced, legendary or
    planeswalker slot, no "The List"; a play booster's wildcards are drawn by
    plain rarity odds;
  - from Urza's Legacy on (1999) about one pack in six has a foil, of any rarity,
    in place of a common; a play booster always has one;
  - where a set has full-art basic lands, only those are dealt;
  - offline, a pack is dealt from the cards whose art is cached, so it may be short.
"""

import collections
import json
import os
import re
import stat
import sys
import threading
import time
import tomllib
import unicodedata

import numpy as np

from . import __version__
from .config import cache_dir

API = "https://api.scryfall.com"
API_HOST = "api.scryfall.com"
IMAGE_SUFFIX = ".scryfall.io"
DEFAULT_UA = f"StasisKit/{__version__}"     # names the application and its version, nothing of who runs it
JSON_CAP = 4 << 20                           # bytes per API response
IMAGE_CAP = 3 << 20                          # bytes per image
TIMEOUT = 10.0                               # per socket operation, seconds
DEADLINE = 25.0                              # whole exchange, seconds (a watchdog cuts a drip-fed one off)
MAX_WAIT = 7200.0                            # the longest pause of any kind (a 429's, a back-off, a sleep)
RETRY_AFTER_MAX = 3600.0                     # the most of a server's Retry-After that is taken seriously
API_GAP = 1.0                                # seconds between API requests (Scryfall allows two a second)
IMAGE_GAP = 0.12                             # pause between image downloads
REFRESH = 30 * 86400.0                       # card lists are refetched after 30 days...
MIN_REFRESH = 86400.0                        # ...and never more often than daily, whatever changed
CACHE_CAP = 150 << 20                        # bytes of art kept on disk
MAX_SIDE = 2048                              # px; art crops are under 900 a side: larger pictures are refused undecoded
MAX_SCANS = 32                               # an art crop has 10; each scan is a pass over all of it (jpeg_frame())
MIN_PACK = 5                                 # fewer usable cards than this is not a pack
NET_PACKS, NET_WINDOW = 6, 300.0             # packs that may be downloaded per so many seconds (a held key!)
KINDS = ("booster", "vault")
RARITIES = ("common", "uncommon", "rare", "mythic", "special", "bonus")
FRAMES = ("1993", "1997", "2003", "2015", "future")
DATA = os.path.join(os.path.dirname(__file__), "data")

_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_CODE = re.compile(r"[a-z0-9]{2,6}")
_JPEG = b"\xff\xd8\xff"                     # how every JPEG file starts (SOI and the first marker)
# jpeg_frame()'s walk: a marker is FF (any number of fill bytes FF), then its code; a scan's coded data ends at the
# first FF that is neither a stuffed data byte (FF 00) nor a restart marker (FF D0..D7) - libjpeg's own reading
_MARKER = re.compile(rb"\xff+([^\xff])")
_SCAN_END = re.compile(rb"\xff[^\x00\xd0-\xd7\xff]")
_SOF = (0xC0, 0xC1, 0xC2)                   # Huffman-coded frames: baseline, extended sequential, progressive
_SKIPPED = frozenset([0xC4, 0xDB, 0xDD, 0xFE, *range(0xE0, 0xF0)])   # tables, restart interval, comment, APPn
_SEGMENTS = 256                             # markers in a file at most (an art crop has 25)
_ART_FILE = re.compile(_UUID.pattern + r"\.jpg")
# the temp files _write() leaves behind if it is killed, by cache folder: _tidy() removes these and nothing else
_TEMPS = {"": re.compile(r"(?:vault|throttle)\.json\.\d+\.\d+\.tmp"),
          "sets": re.compile(_CODE.pattern + r"\.json\.\d+\.\d+\.tmp"),
          "art": re.compile(_UUID.pattern + r"\.jpg\.\d+\.\d+\.tmp")}
_SYMBOL = re.compile(r"\{([0-9A-Za-z/½∞]{1,5})\}")
_HOST = re.compile(r"[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?(\.[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?)+")


class NetError(Exception):
    """A request failed (network, HTTP status, size cap, malformed reply)."""


class RateLimited(NetError):
    """HTTP 429.  `wait` is the server's Retry-After in seconds, if it sent one."""
    def __init__(self, wait=0.0):
        super().__init__("rate limited")
        self.wait = wait


class NotFound(NetError):
    """HTTP 404: for a search, simply no matching cards."""


class Cut(NetError):
    """The request was cut off by Client.abort(), or not begun because `halt` said so: the Library's own doing
    (it paused, stopped, or no longer wants the pack being made), so never a failure of the network.  It is
    marked on the request itself because the Library may have resumed before its worker sees the error."""


class _Later(Exception):
    """The network may not be used for another `wait` seconds."""
    def __init__(self, wait):
        super().__init__(f"waiting {wait:.0f} s")
        self.wait = wait


class _Stopped(Exception):
    """stop() was called while the worker waited."""


class _Halted(Exception):
    """The pack being made is dropped: the Library was paused, or its kind is no longer wanted."""


class _CacheError(Exception):
    """The cache could not be written (a full or read-only disk)."""


def _clamp(seconds):
    """A pause, kept within 0..MAX_WAIT (NaN and infinity too): a server can ask for any wait at all, and a
    Condition.wait() longer than threading.TIMEOUT_MAX raises OverflowError."""
    s = float(seconds)
    return s if 0.0 <= s <= MAX_WAIT else 0.0 if s < 0.0 else MAX_WAIT


def offline_forced():
    """True when STASISKIT_OFFLINE forbids all network use (tests set it)."""
    return os.environ.get("STASISKIT_OFFLINE", "").strip().lower() not in ("", "0", "false", "no", "off")


def cache_root():
    return os.path.join(cache_dir(), "scryfall")


def clean_ua(ua):
    """A safe User-Agent header value: printable ASCII, no line breaks, not too long."""
    ua = "".join(c for c in str(ua or "") if " " <= c <= "~").strip()[:100]
    return ua or DEFAULT_UA


def clean(s, keep_nl=False):
    """Make a string safe to draw one char per cell: control chars and odd
    spaces become spaces, combining/format marks are dropped, and double-width
    (CJK, fullwidth, emoji) or unassigned chars become '?' so rows stay aligned."""
    out = []
    for c in unicodedata.normalize("NFC", s):
        cat = unicodedata.category(c)
        if keep_nl and (c == "\n" or cat in ("Zl", "Zp")):
            out.append("\n")
        elif cat == "Cc" or cat[0] == "Z":
            out.append(" ")
        elif cat in ("Mn", "Me", "Cf"):
            continue
        elif ord(c) > 0xFFFF or cat in ("Co", "Cs", "Cn") or unicodedata.east_asian_width(c) in ("W", "F"):
            out.append("?")
        else:
            out.append(c)
    return "".join(out)


def allowed_url(url, images=False):
    """`url` if it is https to the API host (or, for images, to *.scryfall.io); NetError otherwise."""
    from urllib.parse import urlsplit
    try:
        p = urlsplit(url) if isinstance(url, str) and len(url) < 600 else None
        host = (p.hostname or "") if p else ""
        ok = (p is not None and p.scheme == "https" and p.username is None and p.password is None
              and p.port in (None, 443) and _HOST.fullmatch(host) is not None
              and (host.endswith(IMAGE_SUFFIX) if images else host == API_HOST))
    except ValueError:                          # a malformed port or IPv6 literal
        ok = False
    if not ok:
        raise NetError("blocked a URL outside Scryfall")
    return url


# =============================================================================
# client
# =============================================================================
def _why(e):
    """What went wrong with a request, in a few words of our own.  Never the error's own message: that can
    carry bytes from the network (http.client puts a malformed status line into BadStatusLine, a proxy's
    reply ends up in a tunnel error), and the Library's status is drawn on screen."""
    import http.client
    import socket
    import ssl
    import urllib.error
    import zlib
    if isinstance(e, urllib.error.URLError) and isinstance(e.reason, BaseException):
        e = e.reason
    for kind, words in ((socket.gaierror, "no name lookup"), (TimeoutError, "timed out"),
                        (ConnectionRefusedError, "connection refused"),
                        (ssl.SSLCertVerificationError, "certificate refused"), (ssl.SSLError, "TLS failed"),
                        (ConnectionError, "connection lost"), (http.client.HTTPException, "malformed reply"),
                        (zlib.error, "malformed reply"), (ValueError, "malformed reply")):
        if isinstance(e, kind):
            return words
    if isinstance(e, OSError) and type(e.errno) is int and e.errno > 0:
        return os.strerror(e.errno)            # the C library's words for the error number ("Network is unreachable")
    return type(e).__name__


def _broken(why):
    """The error for a request its watch cut off: by abort() ("stopped") a Cut, the Library's own doing; by
    the deadline ("too slow") a NetError like any other failure."""
    return Cut(why) if why == "stopped" else NetError(why)


class _Watch:
    """One request, held so that another thread can cut it off: its deadline timer, or the Library pausing
    or stopping.  Shutting a socket down wakes whatever is blocked on it at once - a connect() nobody
    answers, the TLS handshake, a proxy's reply, the status line, the headers, the body - however slowly
    the bytes trickle in; a name lookup is given up (lookup()).  It keeps a duplicate of each socket, its
    own (closed when the request is over), so it can never shut down a descriptor that has been closed and
    reused meanwhile.  `end` is the request's deadline, on the time.monotonic() clock."""

    def __init__(self, end):
        self.end = end
        self._lock = threading.Lock()
        self._news = threading.Condition(self._lock)    # notified when it is cut off, or a name lookup ends
        self._socks = []
        self.cut = None                     # why it was cut off ("too slow", "stopped"); None while it runs
        self._over = False

    def add(self, sock):
        """Hold a socket (called in the thread making the request, before the socket connects); returns the
        duplicate held, for drop(), or None."""
        try:
            dup = sock.dup()
        except OSError:
            return None
        with self._lock:
            if not self._over:
                self._socks.append((dup, sock))
                if self.cut is not None:    # (cut off already: whatever the socket tries next fails at once)
                    self._shut(dup, sock)
                return dup
        dup.close()
        return None

    def drop(self, dup):
        """Let go of a socket that did not connect (the next address gets a socket of its own)."""
        with self._lock:
            pair = next((p for p in self._socks if p[0] is dup), None)
            if pair is None:
                return
            self._socks.remove(pair)
        dup.close()

    def cut_off(self, why):
        with self._lock:
            if self._over or self.cut is not None:
                return
            self.cut = why
            for dup, orig in self._socks:
                self._shut(dup, orig)
            self._news.notify_all()

    def lookup(self, host, port):
        """socket.getaddrinfo() for a TCP connection to (host, port), waited for while the deadline allows and
        nothing cuts the request off.  A system name lookup cannot be interrupted, so it runs in a daemon
        thread of its own; one that is late is abandoned (it ends by itself later, its answer unused)."""
        import socket
        got = []

        def look():
            try:
                answer = socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
            except Exception as e:          # (socket.gaierror; anything else is passed on as it is)
                answer = e
            with self._lock:
                got.append(answer)
                self._news.notify_all()
        threading.Thread(target=look, name="stasiskit-lookup", daemon=True).start()
        with self._lock:
            while not got and self.cut is None and (left := self.end - time.monotonic()) > 0:
                self._news.wait(left)
            answer = got[0] if got and self.cut is None else None
        if answer is None:
            self.cut_off("too slow")        # (past the deadline, unless something else cut it off first)
            raise TimeoutError("name lookup")
        if isinstance(answer, Exception):
            raise answer
        return answer

    @staticmethod
    def _shut(sock, orig=None):
        import socket
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:                     # the far end has already gone
            pass
        if sys.platform == "win32" and orig is not None:
            # Winsock shutdown(SD_BOTH) does not unblock a pending recv() while the peer stays silent
            # (it waits out the 120 s FIN_WAIT_2 timer); CancelIoEx aborts it immediately.
            try:
                fd = orig.fileno()
                if fd != -1:
                    import ctypes
                    k32 = ctypes.WinDLL("kernel32")
                    k32.CancelIoEx.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
                    k32.CancelIoEx.restype = ctypes.c_int32
                    k32.CancelIoEx(ctypes.c_void_p(fd), None)
            except Exception:
                pass

    def close(self):
        with self._lock:
            self._over, socks, self._socks = True, self._socks, []
        for dup, _ in socks:
            dup.close()


class Client:
    """The only code that touches the network.  json() talks to the API, image()
    fetches card art; both raise NetError (RateLimited, NotFound) on any failure.
    abort() cuts off whatever request is in progress, from any thread (it then
    raises Cut); `halt`, if set, is asked before each request starts and between
    the addresses it tries (the Library's way of saying "not now")."""

    def __init__(self, user_agent=DEFAULT_UA):
        import http.client
        import urllib.request as ur             # imported here: a view that is never opened costs nothing
        here = threading.local()                # the request this thread is making (its _Watch)
        client = self

        class Guard(ur.HTTPRedirectHandler):    # a redirect is followed only to a host we would fetch from anyway
            max_redirections = 3

            def __init__(self, images):
                self.images = images

            def redirect_request(self, req, fp, code, msg, headers, newurl):
                allowed_url(newurl, self.images)
                return super().redirect_request(req, fp, code, msg, headers, newurl)

        class Conn(http.client.HTTPSConnection):
            """HTTPS whose connection is made under the request's _Watch (Client._dial()): the name lookup and
            the connect are bounded by its deadline and cut short by abort(), and the socket is held by it
            from before it connects, so the deadline covers the proxy's CONNECT and the TLS handshake too."""
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                connect = self._create_connection

                def create(address, timeout=TIMEOUT, source_address=None, *a, **k):
                    watch = getattr(here, "watch", None)
                    if watch is None:                   # (not one of our requests: the stock way)
                        return connect(address, timeout, source_address, *a, **k)
                    return client._dial(watch, address, timeout, source_address)
                self._create_connection = create

        class Https(ur.HTTPSHandler):           # (it replaces the default handler in the opener)
            def https_open(self, req):
                return self.do_open(Conn, req, context=self._context)

        self.ua = clean_ua(user_agent)
        self._ur, self._here = ur, here
        self._lock = threading.Lock()
        self._busy = set()                      # the _Watch of every request in progress
        self.halt = None
        self._open = {i: ur.build_opener(Guard(i), Https()).open for i in (False, True)}

    def abort(self):
        """Cut off every request in progress (it fails at once with Cut); safe from any thread."""
        with self._lock:
            busy = list(self._busy)
        for watch in busy:
            watch.cut_off("stopped")

    def _dial(self, watch, address, timeout, source_address=None):
        """socket.create_connection(), under the request's watch: the name lookup (_Watch.lookup()), then each
        address in turn, with a timeout of the time left at most.  Each socket is held by the watch before it
        connects, so a connect() that nobody answers is cut off by the deadline or by abort() like any other
        wait; no further address is tried once the request is cut off or `halt` says so."""
        import socket
        per = timeout if isinstance(timeout, (int, float)) else TIMEOUT
        err = None
        for family, kind, proto, _, addr in watch.lookup(*address[:2]):
            if self.halt is not None and self.halt():
                watch.cut_off("stopped")
            left = watch.end - time.monotonic()
            if watch.cut is not None or left <= 0:
                break
            sock = dup = None
            try:
                sock = socket.socket(family, kind, proto)
                dup = watch.add(sock)
                sock.settimeout(min(per, left))
                if source_address:
                    sock.bind(source_address)
                sock.connect(addr)
                sock.settimeout(per)
                return sock
            except OSError as e:
                err = e
                if dup is not None:
                    watch.drop(dup)
                if sock is not None:
                    sock.close()
        if watch.cut is not None or time.monotonic() >= watch.end:
            watch.cut_off("too slow")           # (past the deadline, unless something else cut it off first)
            raise TimeoutError("connect")
        raise err if err is not None else OSError("no address to connect to")

    def _get(self, url, images, cap, body=None):
        import http.client
        import urllib.error
        import zlib
        allowed_url(url, images)
        head = {"User-Agent": self.ua, "Accept": "image/jpeg, image/*;q=0.8" if images else "application/json"}
        if not images:
            head["Accept-Encoding"] = "gzip"                # a page of 175 cards shrinks about sixfold
        if body is not None:
            head["Content-Type"] = "application/json"
        req = self._ur.Request(url, data=body, headers=head, method="GET" if body is None else "POST")
        end = time.monotonic() + DEADLINE
        # The deadline holds for the whole exchange, name lookup and connect included: at `end` the watchdog
        # shuts the connection down, wherever the request is blocked.  (A socket timeout alone restarts with
        # every byte, and applies to each address and lookup on its own.)
        watch = _Watch(end)
        with self._lock:
            self._busy.add(watch)                           # (before `halt` is asked: abort() then sees it)
        timer = threading.Timer(DEADLINE, watch.cut_off, ("too slow",))
        timer.daemon = True
        self._here.watch = watch
        try:
            if self.halt is not None and self.halt():
                raise Cut("stopped")
            timer.start()
            with self._open[images](req, timeout=TIMEOUT) as r:
                allowed_url(r.geturl(), images)             # where we ended up, after any redirect
                if r.status != 200:
                    raise NetError(f"HTTP {r.status}")
                kind = r.headers.get("Content-Type", "").split(";")[0].strip().lower()
                if images and kind not in ("", "image/jpeg", "image/jpg", "image/pjpeg"):
                    raise NetError("not a JPEG")            # art crops are JPEG: anything else is refused unread
                size = r.headers.get("Content-Length", "")
                if size.isdigit() and int(size) > cap:
                    raise NetError("response too large")
                raw = bytearray()
                while chunk := r.read(65536):
                    raw += chunk
                    if len(raw) > cap:
                        raise NetError("response too large")
                    if watch.cut or time.monotonic() > end:
                        raise _broken(watch.cut or "too slow")
                if watch.cut:                               # cut off: what arrived is not the whole of it
                    raise _broken(watch.cut)
                if r.headers.get("Content-Encoding", "").strip().lower() == "gzip":
                    z = zlib.decompressobj(16 + zlib.MAX_WBITS)
                    data = z.decompress(bytes(raw), cap + 1)    # bounded: a compression bomb stops here
                    if len(data) > cap or z.unconsumed_tail:
                        raise NetError("response too large")
                    return data
                return bytes(raw)
        except urllib.error.HTTPError as e:
            if e.code == 429:
                wait = str(e.headers.get("Retry-After", "") if e.headers else "").strip()
                if not re.fullmatch(r"[0-9]+", wait):       # (an HTTP date is not taken: the least pause holds)
                    raise RateLimited(0.0) from None
                raise RateLimited(min(float(wait), RETRY_AFTER_MAX) if len(wait) <= 12 else RETRY_AFTER_MAX) from None
            if e.code == 404:
                raise NotFound("HTTP 404") from None
            raise NetError(f"HTTP {e.code}") from None
        except (OSError, http.client.HTTPException, zlib.error, ValueError) as e:   # URLError, timeouts, TLS, ...
            raise (_broken(watch.cut) if watch.cut else NetError(_why(e))) from None
        finally:
            timer.cancel()
            self._here.watch = None
            with self._lock:
                self._busy.discard(watch)
            watch.close()

    def json(self, path, query=None, body=None):
        """GET (or POST `body` as JSON to) an API path; returns the parsed JSON object."""
        from urllib.parse import urlencode
        url = API + path + ("?" + urlencode(query) if query else "")
        data = self._get(url, False, JSON_CAP, None if body is None else json.dumps(body).encode())
        try:
            obj = json.loads(data)
        except (ValueError, RecursionError):
            raise NetError("malformed JSON") from None
        if not isinstance(obj, dict):
            raise NetError("unexpected JSON")
        return obj

    def image(self, url):
        """The bytes of one image from *.scryfall.io (served as a JPEG, or with no type at all)."""
        return self._get(url, True, IMAGE_CAP)


# =============================================================================
# untrusted JSON -> display dicts
# =============================================================================
_TEXT = ("id", "name", "mana_cost", "type_line", "oracle_text", "flavor_text", "power", "toughness", "loyalty",
         "defense", "rarity", "set", "set_name", "collector_number", "released_at", "artist", "frame",
         "border_color", "layout", "image_status", "lang")
_FACE_TEXT = ("name", "mana_cost", "type_line", "oracle_text", "flavor_text", "power", "toughness", "loyalty",
              "defense", "artist")
_LISTS = ("colors", "color_identity", "finishes", "promo_types", "frame_effects")
_FLAGS = ("booster", "promo", "variation", "digital", "full_art", "oversized")
_EXTRA = ("token", "double_faced_token", "emblem", "art_series", "planar", "scheme", "vanguard", "augment", "host")
_BACKED = ("transform", "modal_dfc", "reversible_card")      # layouts with a second printed side


def _art_url(d):
    """The validated art-crop URL of a card or face object (raw Scryfall, or already slimmed)."""
    uris = d.get("image_uris")
    url = d.get("art_crop") or (uris.get("art_crop") if isinstance(uris, dict) else None)
    try:
        return allowed_url(url, images=True)
    except NetError:
        return None


def _fields(d, names):
    out = {k: d[k][:4000] for k in names if isinstance(d.get(k), str)}
    out.update({k: [s[:24] for s in d[k][:8] if isinstance(s, str)] for k in _LISTS if isinstance(d.get(k), list)})
    url = _art_url(d)
    if url:
        out["art_crop"] = url
    return out


def slim(raw):
    """The fields we use of one Scryfall card object, each checked for type and length; None if
    it is not a card.  This is what the cache stores, and it is re-checked on every load."""
    if not isinstance(raw, dict) or not isinstance(raw.get("id"), str) or not isinstance(raw.get("name"), str):
        return None
    out = _fields(raw, _TEXT)
    out.update({k: raw[k] for k in _FLAGS if isinstance(raw.get(k), bool)})
    faces = raw.get("card_faces")
    if isinstance(faces, list):
        out["card_faces"] = [_fields(f, _FACE_TEXT) for f in faces[:6] if isinstance(f, dict)]
    return out


def parse_cost(mana_cost):
    """'{2}{W/U}{U}' -> ['2', 'W/U', 'U'] (at most 16 symbols)."""
    return [m.upper() for m in _SYMBOL.findall(mana_cost or "")][:16]


def _face(f):
    """Display fields of one card face (or of a whole single-faced card)."""
    def text(k, n, nl=False):
        return clean(f.get(k, ""), keep_nl=nl).strip()[:n]
    power, tough = text("power", 6), text("toughness", 6)
    return {"name": text("name", 120) or "?", "cost": parse_cost(f.get("mana_cost", "")),
            "type": text("type_line", 120), "text": text("oracle_text", 1600, True),
            "flavor": re.sub(r"\*([^*\n]+)\*", r"\1", text("flavor_text", 700, True)),   # *emphasis* marks: drop them
            "pt": f"{power}/{tough}" if power and tough else "", "loyalty": text("loyalty", 4) or text("defense", 4)}


def normalize(c, totals=None):
    """A slim card -> the dict the scene draws (strings cleaned and capped), or None if unusable.

    Keys: id, name, cost [symbols], type, text, flavor, pt, loyalty, color (frame letter W U B R G,
    M multicolour, A colourless non-land, L land), identity [letters], rarity, artist, set (upper
    case), set_name, number, set_total (0 = unknown), year, frame, border, layout, basic, snow,
    full_art, finishes, foil (False until a pack says otherwise), faces (the other faces of a multi-faced
    card: the same display fields plus side = "back" for a second printed side or "half" for a
    part sharing the front), art_url, and art / art_size once the Library has the image."""
    cid = c.get("id", "").lower()
    if not _UUID.fullmatch(cid):
        return None
    layout = clean(c.get("layout", "normal"))[:24]
    raw_faces = [f for f in c.get("card_faces", []) if isinstance(f, dict)]
    front = raw_faces[0] if raw_faces else c
    out = _face({**c, **front} if raw_faces else c)          # a face's own fields win over the card's
    out["faces"] = [dict(_face(f), side="back" if layout in _BACKED else "half") for f in raw_faces[1:5]]
    if layout == "split" and out["faces"]:                   # both halves are on the one face: name them both
        out["name"] = clean(c.get("name", "")).strip()[:120] or out["name"]
        out["cost"] = (out["cost"] + [x for f in out["faces"] for x in ["//"] + f["cost"]])[:16]
    colors = front.get("colors") if isinstance(front.get("colors"), list) else c.get("colors", [])
    colors = [x for x in colors if x in ("W", "U", "B", "R", "G")]
    kinds = out["type"].split("—")[0].split()
    out["basic"] = "Basic" in kinds and "Land" in kinds
    out["snow"] = "Snow" in kinds
    out["color"] = "L" if "Land" in kinds else "M" if len(colors) > 1 else colors[0] if colors else "A"
    out["identity"] = [x for x in c.get("color_identity", []) if x in ("W", "U", "B", "R", "G")]
    rarity = c.get("rarity", "")
    out["rarity"] = rarity if rarity in RARITIES else "common"
    out["artist"] = clean(front.get("artist") or c.get("artist", "")).strip()[:80]
    code = c.get("set", "").lower()
    out["set"] = code.upper() if _CODE.fullmatch(code) else "?"
    out["set_name"] = clean(c.get("set_name", "")).strip()[:80]
    out["number"] = clean(c.get("collector_number", "")).strip()[:8]
    out["set_total"] = int((totals or {}).get(code, 0))
    year = c.get("released_at", "")[:4]
    out["year"] = int(year) if year.isdigit() else 0
    out["frame"] = c.get("frame") if c.get("frame") in FRAMES else "2015"
    out["border"] = clean(c.get("border_color", "black"))[:12]
    out["finishes"] = [x for x in c.get("finishes", []) if x in ("foil", "nonfoil", "etched")]
    out["full_art"] = c.get("full_art") is True
    out.update(id=cid, layout=layout, foil=False, art=None, art_size=None,
               art_url=_art_url(front) or _art_url(c))
    return out


def in_boosters(c, size=0):
    """Is this slim card one of a set's ordinary booster cards?  Not a promo, token, digital
    card or art variant (showcase, borderless, extended art: those also sit above collector
    number `size`), with real art to show, and in English (a basic land may be in any
    language: its art crop has no words, and Scryfall's name and type are English)."""
    number = c.get("collector_number", "")
    num = re.match(r"\d+", number)
    return (c.get("booster", True) and not c.get("promo") and not c.get("digital") and not c.get("oversized")
            and (c.get("lang", "en") == "en" or c.get("type_line", "").startswith("Basic"))
            and c.get("layout") not in _EXTRA
            and re.fullmatch(r"[0-9A-Za-z]*", number) is not None           # no star or dagger variants
            and not (c.get("layout") == "meld" and number.endswith("b"))    # the melded back is not a card
            and c.get("border_color") != "borderless" and "boosterfun" not in c.get("promo_types", [])
            and not {"showcase", "extendedart"} & set(c.get("frame_effects", []))
            and c.get("image_status") not in ("missing", "placeholder")
            and not (size and num and int(num[0]) > size))


# =============================================================================
# packs
# =============================================================================
class Pack:
    """One pack to open.  kind is "booster" (set_code / set_name / year say which set) or
    "vault" (set_name is the hand's title, set_code "" and year 0); cards are display dicts
    in opening order, each with its art on disk."""
    __slots__ = ("kind", "set_code", "set_name", "year", "cards")

    def __init__(self, kind, set_code, set_name, year, cards):
        self.kind, self.set_code, self.set_name, self.year, self.cards = kind, set_code, set_name, year, cards

    def __repr__(self):
        return f"Pack({self.kind} {self.set_code or self.set_name!r} {self.year}: {len(self.cards)} cards)"


# What a booster held, by era.  c / u / r: common, uncommon and rare slots; land: a basic-land
# slot; mythic: chance that the rare is a mythic; wild / foil: play-booster wildcards of any
# rarity; lands: chance that a common slot holds a basic land (the first core sets printed them
# on the common sheet); sheet: the rare-ish cards shared the uncommon sheet (small early sets).
MODELS = {
    "alpha": dict(c=11, u=3, r=1, lands=0.18),
    "eight": dict(c=6, u=2, r=0, sheet=True),
    "twelve": dict(c=8, u=3, r=1),
    "classic": dict(c=11, u=3, r=1),
    "mythic": dict(c=10, u=3, r=1, land=1, mythic=1 / 8),
    "play": dict(c=7, u=3, r=1, land=1, mythic=1 / 7, wild=1, foil=1),
}
FOIL_FROM = 1999            # Urza's Legacy brought premium foil cards
FOIL_ODDS = 1 / 6           # packs with a foil in place of a common (always, in play boosters)
_ANY_RARITY = (("common", 0.56), ("uncommon", 0.30), ("rare", 0.12), ("mythic", 0.02))


def build_booster(cards, model, rng, year=0):
    """Deal one booster from a set's display cards, in opening order: the basic land, the
    commons (a foil after them, if any), the uncommons, wildcards, and the rare or mythic
    last.  No card twice.  Short pools give a shorter pack; the caller decides if it will do."""
    m = MODELS.get(model, MODELS["classic"])
    pools = {r: [] for r in ("common", "uncommon", "rare", "mythic", "land")}
    for c in cards:
        if c["basic"] and not (c["snow"] and "land" not in m and "lands" not in m):
            pools["land"].append(c)                 # snow basics were ordinary commons in Ice Age
        else:
            pools[{"special": "rare", "bonus": "mythic"}.get(c["rarity"], c["rarity"])].append(c)
    used = set()

    def take(pool, n=1, foil=False):
        out = []
        for i in rng.permutation(len(pool)) if n > 0 else ():
            c = pool[i]
            if c["name"] not in used and not (foil and c["finishes"] and "foil" not in c["finishes"]):
                used.add(c["name"])
                out.append(dict(c, foil=foil))
                if len(out) == n:
                    break
        return out

    def any_rarity(foil=False):
        r = rng.random()
        for name, p in _ANY_RARITY:
            r -= p
            if r < 0:
                break
        return take(pools[name], 1, foil) or take(pools["common"], 1, foil)

    rare = []
    if m["r"]:
        rare = (rng.random() < m.get("mythic", 0) and take(pools["mythic"])) or take(pools["rare"]) \
            or take(pools["mythic"])
    if m.get("sheet"):                              # two picks off the uncommon sheet, where rares were scarcer
        sheet = [c for c in pools["uncommon"] for _ in range(2)] + pools["rare"]
        unc = sorted(take(sheet, m["u"]), key=lambda c: c["rarity"] == "rare")
    else:
        unc = take(pools["uncommon"], m["u"])
    land = take(pools["land"], m.get("land", 0))
    n_common = m["c"] + m.get("land", 0) - len(land)    # a set without basics gives a common instead
    foils = any_rarity(True) if m.get("foil") else []
    if not foils and "foil" not in m and year >= FOIL_FROM and rng.random() < FOIL_ODDS:
        foils = any_rarity(True)
        n_common -= len(foils)
    n_land = int(rng.binomial(n_common, m["lands"])) if "lands" in m else 0
    lands = take(pools["land"], n_land)
    # real commons were collated so that every colour turned up: start with one of each
    first = []
    for col in rng.permutation(list("WUBRG")):
        first += take([c for c in pools["common"] if c["color"] == col])
    commons = (first + take(pools["common"], max(0, n_common - len(lands) - len(first))) + lands)
    commons = [commons[i] for i in rng.permutation(len(commons))][:max(0, n_common)]
    wild = [c for _ in range(m.get("wild", 0)) for c in any_rarity()]
    return land + commons + foils + unc + wild + rare


def fold(name):
    """Card names compared loosely: case, accents and the back half of 'A // B' do not matter."""
    s = unicodedata.normalize("NFKD", str(name).split(" // ")[0].replace("Æ", "Ae").replace("æ", "ae"))
    return "".join(c for c in s if not unicodedata.combining(c)).casefold().strip()


def deal_hand(hand, cards, rng, most=12):
    """A vault hand: the cards of one themed list that we have, in the list's own order (it ends
    on the showpiece).  A long list is thinned at random, but the last card always stays."""
    got = [dict(c) for c in (cards.get(_vault_key(e)) for e in hand["cards"]) if c]
    if len(got) > most:
        keep = sorted(rng.permutation(len(got) - 1)[:most - 1])
        got = [got[i] for i in keep] + got[-1:]
    return got


def _vault_key(entry):
    """(folded name, set, pinned collector number or '') for a [name, set] / [name, set, number] entry."""
    return fold(entry[0]), entry[1], entry[2] if len(entry) > 2 else ""


def load_sets(path=None):
    """The curated booster sets: [{code, name, year, pack (a MODELS key), size (the printed set
    size, 0 if the cards print none), last (highest booster collector number, 0 = size)}]."""
    try:
        with open(path or os.path.join(DATA, "mtg_sets.toml"), "rb") as f:
            rows = tomllib.load(f).get("set", [])
    except (OSError, ValueError):
        return []
    return [s for s in (_set_meta(r) for r in rows if isinstance(r, dict)) if s]


def _set_meta(r):
    code = str(r.get("code", "")).lower()
    if not _CODE.fullmatch(code):
        return None
    year, size, last = r.get("year", 0), r.get("size", 0), r.get("last", 0)
    return {"code": code, "name": clean(str(r.get("name", code.upper())))[:80],
            "year": year if type(year) is int and 1990 < year < 2200 else 0,
            "pack": r.get("pack") if r.get("pack") in MODELS else "classic",
            "size": size if type(size) is int and 0 < size < 2000 else 0,
            "last": last if type(last) is int and 0 < last < 2000 else 0}


def load_vault(path=None):
    """The curated vault: [{title, cards: [[name, set] or [name, set, collector number], ...]}]."""
    try:
        with open(path or os.path.join(DATA, "mtg_vault.toml"), "rb") as f:
            rows = tomllib.load(f).get("hand", [])
    except (OSError, ValueError):
        return []
    return _hands(rows)


def _hands(rows):
    out = []
    for h in rows if isinstance(rows, list) else []:
        cards = [[str(x)[:120] for x in e[:3]] for e in (h.get("cards", []) if isinstance(h, dict) else [])
                 if isinstance(e, list) and len(e) >= 2 and all(isinstance(x, str) for x in e[:3])]
        cards = [[e[0], e[1].lower()] + e[2:] for e in cards if _CODE.fullmatch(e[1].lower())]
        if cards:
            out.append({"title": clean(str(h.get("title", "The Vault")))[:60], "cards": cards[:40]})
    return out[:200]


def set_record(meta, raw_cards):
    """The JSON object cached as sets/<code>.json: the set's own description and its slimmed cards."""
    return {"v": 1, "fetched": time.time(), **{k: meta[k] for k in ("code", "name", "year", "pack", "size", "last")},
            "cards": [s for s in map(slim, raw_cards) if s]}


def vault_record(hands, raw_cards, not_found=()):
    """The JSON object cached as vault.json.  It keeps the hands it was fetched for (and their
    signature), so the file alone can deal vault packs offline, whatever the curated list says later."""
    return {"v": 1, "fetched": time.time(), "sig": vault_sig(hands), "hands": hands,
            "cards": [s for s in map(slim, raw_cards) if s],
            "not_found": [{k: str(v)[:120] for k, v in list(x.items())[:3]} for x in not_found if isinstance(x, dict)]}


def vault_sig(hands):
    """A fingerprint of the curated hands: a cached vault with another one was fetched for an older list."""
    import hashlib                          # (only the worker needs it: keep it out of the app's start-up)
    return hashlib.sha256(json.dumps(hands, sort_keys=True).encode()).hexdigest()[:16]


def vault_ids(hands):
    """The /cards/collection identifiers for every entry of the hands, without repeats."""
    ids = []
    for e in (e for h in hands for e in h["cards"]):
        ident = {"set": e[1], "collector_number": e[2]} if len(e) > 2 else {"name": e[0], "set": e[1]}
        if ident not in ids:
            ids.append(ident)
    return ids


# =============================================================================
# art
# =============================================================================
_decoded = collections.OrderedDict()        # (path, w, h) -> float32 image: the few arts on screen
_decoded_lock = threading.Lock()
ART_KEEP = 24


def _pil():
    try:
        from PIL import Image
        return Image
    except Exception:                       # not installed, or broken
        return None


def jpeg_frame(data):
    """(width, height) of JPEG bytes that are cheap to decode, found without decoding anything; else None.

    libjpeg's time grows with the number of scans times the size of the picture: each scan of a progressive
    JPEG is a pass over every block of its components, and a legal file of 3 MB can hold a hundred thousand
    scans of 30 bytes - minutes of decoding, on whatever thread asked.  So the markers are walked first (a
    scan's coded data is jumped over to the next marker, past its stuffed FF 00 bytes and restart markers, as
    libjpeg reads it), and the file must be what an art crop is: one 8-bit Huffman-coded frame (baseline,
    extended or progressive) of one or three components, 8..MAX_SIDE pixels a side, at most MAX_SCANS scans,
    no other kind of marker, nothing out of place between segments, and an end.  Real art crops have 10
    scans and decode in about 4 ms; the costliest file that passes, about 45 ms."""
    if not isinstance(data, (bytes, bytearray)) or data[:2] != b"\xff\xd8":
        return None
    size, scans, i = None, 0, 2
    for _ in range(_SEGMENTS):
        m = _MARKER.match(data, i)
        if m is None:
            return None                     # bytes out of place, or no end
        code, i = m.group(1)[0], m.end()
        if code == 0xD9:                    # EOI: the picture is complete (anything after it is never read)
            return size if scans else None
        n = int.from_bytes(data[i:i + 2], "big")
        end = i + n
        if n < 2 or end > len(data):
            return None
        if code in _SOF:
            seg = data[i + 2:end]
            if size is not None or n < 8 or seg[0] != 8 or seg[5] not in (1, 3) or n != 8 + 3 * seg[5]:
                return None
            h, w = int.from_bytes(seg[1:3], "big"), int.from_bytes(seg[3:5], "big")
            if not (8 <= w <= MAX_SIDE and 8 <= h <= MAX_SIDE):
                return None
            size = (w, h)
        elif code == 0xDA:                  # SOS: the scan's header, then its coded data up to the next marker
            scans += 1
            m = _SCAN_END.search(data, end) if size is not None and scans <= MAX_SCANS else None
            if m is None:
                return None
            end = m.start()
        elif code not in _SKIPPED:
            return None                     # arithmetic coding, lossless, hierarchical, a second image, ...
        i = end
    return None                             # more segments than any art crop has


def _read_art(path):
    """The bytes of an art file; None unless it is a regular file of at most IMAGE_CAP bytes that can be read.
    It is read once, so the bytes that are checked are the bytes that are decoded, whatever happens to the
    file meanwhile; and opened without blocking, so that a FIFO in its place cannot hang the reader."""
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0)
                     | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0))
    except (OSError, TypeError, ValueError):
        return None
    try:
        with open(fd, "rb") as f:
            st = os.fstat(f.fileno())
            if not stat.S_ISREG(st.st_mode) or st.st_size > IMAGE_CAP:
                return None
            data = f.read(IMAGE_CAP + 1)
    except OSError:
        return None
    return data if len(data) <= IMAGE_CAP else None


def image_size(src):
    """(width, height) of a JPEG file or of JPEG bytes if it is sane and PIL can open it, else None.

    jpeg_frame() looks at the bytes first, so nothing whose decoding could take long ever reaches PIL.
    JPEG is all that is ever decoded, here and in load_art(): an art crop is one, and PIL, given every
    plugin it has, would hand an EPS file to Ghostscript (an outside program, unbounded in time).  Bytes
    (a fresh download) are decoded once, at 1/8 scale, to make sure all of them decode; a file is only
    opened (load_art() decodes it when it is shown)."""
    fresh = isinstance(src, (bytes, bytearray))
    data = bytes(src) if fresh else _read_art(src)
    size = jpeg_frame(data) if data is not None else None
    Image = _pil()
    if size is None or Image is None:
        return None
    try:
        import io
        with Image.open(io.BytesIO(data), formats=("JPEG",)) as im:
            if im.size != size:             # (PIL reads the frame header as the walk did: if not, refuse)
                return None
            if fresh:
                im.draft("RGB", (64, 64))
                im.load()
            return size
    except Exception:                       # PIL raises many kinds of error on hostile files
        return None


def load_art(card, w, h):
    """The card's art as a float32 sRGB image of exactly (h, w, 3) in 0..1, or None.

    The picture is scaled uniformly until it covers w x h pixels and the overflow is cropped
    evenly from both sides (never stretched); the resampling is a plain area average (no
    sharpening, no colour change).  Decoding takes a few ms, so the most recent results are
    kept in memory; call it from the render path only for a card that is about to be shown
    (or warm it first with Library.warm()).  The file is read once and walked by jpeg_frame()
    before PIL sees it - whatever the cache holds, and whoever wrote it - so even on the
    render thread a hostile file costs milliseconds, not minutes."""
    path = card.get("art") if isinstance(card, dict) else None
    w, h = int(w), int(h)
    if not isinstance(path, str) or not (0 < w <= 2000 and 0 < h <= 2000):
        return None
    key = (path, w, h)
    with _decoded_lock:
        img = _decoded.get(key)
        if img is not None:
            _decoded.move_to_end(key)
            return img
    data = _read_art(path)
    size = jpeg_frame(data) if data is not None else None
    Image = _pil()
    if size is None or Image is None:
        return None
    try:
        import io
        with Image.open(io.BytesIO(data), formats=("JPEG",)) as im:     # (JPEG only: see image_size())
            if im.size != size:
                return None
            im.draft("RGB", (w * 2, h * 2))             # JPEG: decode at 1/2 .. 1/8 size while that oversamples
            im = im.convert("RGB")
            W, H = im.size
            s = max(w / W, h / H)                       # cover the box...
            bw, bh = min(W, w / s), min(H, h / s)       # ...and crop what hangs over, centred
            x0, y0 = max(0.0, (W - bw) / 2), max(0.0, (H - bh) / 2)     # (clamped: rounding must not leave the image)
            box = (x0, y0, min(W, x0 + bw), min(H, y0 + bh))
            img = np.asarray(im.resize((w, h), getattr(Image, "Resampling", Image).BOX, box=box), np.float32) / 255.0
    except Exception:
        return None
    img.setflags(write=False)
    with _decoded_lock:
        _decoded[key] = img
        while len(_decoded) > ART_KEEP:
            _decoded.popitem(last=False)
    return img


# =============================================================================
# cache files
# =============================================================================
def _write(path, data):
    """Write bytes atomically: a reader sees the old file or the new one, never half of it."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except OSError:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _read_json(path, cap=24 << 20):
    try:
        if os.path.getsize(path) > cap:
            return None
        with open(path, "rb") as f:
            obj = json.loads(f.read())
        return obj if isinstance(obj, dict) else None
    except (OSError, ValueError, RecursionError):
        return None


# =============================================================================
# Library
# =============================================================================
class Library:
    """Deals packs of real cards to the scene; see the module docstring.

      Library(cache_dir=None, online=True, user_agent=DEFAULT_UA, rng=None, kinds=KINDS)
      start() / stop()      start or stop the daemon worker (both idempotent; nothing runs before start;
                            stop() cuts off a request in flight)
      pause() / resume()    leave the network alone meanwhile: no request, no download, no retry, and
                            a pack being made is dropped at once (the view is not on screen)
      next_pack(kind=None)  a ready Pack or None, at once.  Without `kind` the kinds alternate
      prepare(timeout)      block until a pack is ready or surely none is coming (snapshots, tests)
      status()              one short line for a caption: "ready", "fetching Ice Age…", "offline", ...
      set_kinds(kinds)      which kinds to keep ready from now on (a subset of KINDS; none: idle)
      warm(card, w, h)      decode a card's art in the background so load_art() finds it in memory
      find(what)            debug: one cached card by name or kind, read in the calling thread

    `online=False` or STASISKIT_OFFLINE=1 mean no network: packs then come from whatever the
    cache holds (without PIL there are no packs at all).  However fast packs are taken, at most
    NET_PACKS per NET_WINDOW seconds are downloaded; the rest are dealt from the cache.  A cache
    that cannot be written (a full or read-only disk) ends the downloads for the session: they
    would be lost, and made again at every retry.
    `client`, `sets` and `vault` replace the network client and the curated lists (tests)."""

    def __init__(self, cache_dir=None, online=True, user_agent=DEFAULT_UA, rng=None, kinds=KINDS,
                 client=None, sets=None, vault=None):
        self.root = os.path.abspath(cache_dir or cache_root())
        self.online = bool(online) and not offline_forced()
        self.ua = clean_ua(user_agent)
        seed = int(rng.integers(1 << 62)) if rng is not None else None
        self._rng = np.random.default_rng(seed)     # its own generator: the worker never shares the scene's
        self._client = client
        self._sets_arg, self._vault_arg = sets, vault
        self._cv = threading.Condition()
        self._ready = {k: collections.deque() for k in KINDS}
        self._kinds = tuple(k for k in kinds if k in KINDS)
        self._last = None                   # kind of the last pack handed out
        self._status = "starting"
        self._idle = False                  # the worker can do nothing more for now
        self._stop = threading.Event()
        self._thread = None
        self._net_at = 0.0                  # monotonic time before which the network is left alone
        self._fails = 0
        self._strikes = 0                   # 429s in a row
        self._next_api = 0.0
        self._mem = collections.OrderedDict()   # set code -> (meta, cards): the last few sets used
        self._vault = None                  # (hands, {key: card})
        self._bag = {"set": [], "hand": []}     # shuffled orders, so nothing repeats until all were seen
        self._recent = collections.deque(maxlen=4)      # packs whose art must survive pruning
        self._bad = set()                   # set codes and card ids that failed this session
        self._last_set = None               # code of the last booster's set
        self._work = 0                      # requests made so far (API and images)
        self._built = collections.deque()   # when the last few downloaded packs were made
        self._paused = False                # pause(): the network is left alone until resume()
        self._building = None               # the kind of pack the worker is making, if any
        self._dropped = False               # the worker dropped a pack it was making (a halt), this round
        self._nowrite = False               # the cache could not be written: no more downloads this session
        self._bytes = 0                     # art on disk, as far as we know: the start-up scan plus what we wrote
        self._making = set()                # art files of the pack being made (spared by _prune())

    # ---------------------------------------------------------------- public
    def start(self):
        with self._cv:
            if self._thread is None and not self._stop.is_set():
                self._thread = threading.Thread(target=self._run, name="stasiskit-scryfall", daemon=True)
                self._thread.start()

    def stop(self, timeout=0.5):
        """Ask the worker to end.  A request in flight is cut off at once, name lookup and connect
        included (a system lookup that will not end is left behind in a daemon thread of its own);
        and the worker is a daemon thread too, so nothing can delay exit."""
        self._stop.set()
        with self._cv:
            self._cv.notify_all()
            t = self._thread
        self._abort()
        if t is not None and t is not threading.current_thread():
            t.join(timeout)

    def pause(self):
        """Leave the network alone until resume(): no request, no download, no retry.  A pack being
        made is dropped at once - a request in flight is cut off - and what it had cached stays on
        disk, so making it again later costs little."""
        with self._cv:
            self._paused = True
            self._cv.notify_all()
        self._abort()

    def resume(self):
        with self._cv:
            if self._paused:
                self._paused = self._idle = False
                self._cv.notify_all()

    def set_kinds(self, kinds):
        """Which kinds to keep ready.  A pack being made of a kind no longer wanted is dropped at once."""
        with self._cv:
            self._kinds = tuple(k for k in kinds if k in KINDS)
            self._idle = False
            self._cv.notify_all()
            drop = self._building is not None and self._building not in self._kinds
        if drop:
            self._abort()

    def next_pack(self, kind=None):
        with self._cv:
            order = [kind] if kind else sorted(self._kinds, key=lambda k: k == self._last)
            for k in order:
                if k in self._ready and self._ready[k]:
                    self._last = k
                    pack = self._ready[k].popleft()
                    self._recent.append(pack)
                    self._idle = False
                    self._cv.notify_all()           # wake the worker: there is room for another pack
                    return pack
        return None

    def prepare(self, timeout=20.0):
        """Wait (at most `timeout` s) until next_pack() would deliver; False if it will not."""
        self.start()
        with self._cv:
            self._cv.wait_for(lambda: self._have() or self._idle or self._stop.is_set(), timeout)
            return self._have()

    def status(self):
        with self._cv:
            return self._status

    def warm(self, card, w, h):
        if (card.get("art"), int(w), int(h)) not in _decoded:
            threading.Thread(target=load_art, args=(card, w, h), name="stasiskit-art", daemon=True).start()

    def find(self, what):
        """Debug helper: one cached card with its art on disk whose name contains `what`, or that
        is of that kind ("saga", "planeswalker", "transform", "split", "adventure", "land", "hybrid",
        "phyrexian", "snow", "foil").  Reads the cache from the calling thread, never the network."""
        q = str(what).lower()
        kinds = {"saga": lambda c: c["layout"] == "saga", "planeswalker": lambda c: "Planeswalker" in c["type"],
                 "transform": lambda c: c["layout"] in _BACKED, "split": lambda c: c["layout"] == "split",
                 "adventure": lambda c: c["layout"] == "adventure", "land": lambda c: c["basic"],
                 "snow": lambda c: "S" in c["cost"], "foil": lambda c: "foil" in c["finishes"],
                 "hybrid": lambda c: any("/" in s and "P" not in s for s in c["cost"]),
                 "phyrexian": lambda c: any(s.endswith("/P") for s in c["cost"])}
        test = kinds.get(q, lambda c: q in c["name"].lower())
        files = [os.path.join(self.root, "vault.json")] + [self._set_path(c) for c in self._cached_codes()]
        totals = {s["code"]: s["size"] for s in load_sets()}
        for obj in filter(None, map(_read_json, files)):
            for c in (normalize(s, totals) for s in map(slim, obj.get("cards", [])[:2000]) if s):
                if c and test(c):
                    path = self._art_path(c["id"])
                    size = image_size(path) if os.path.exists(path) else None
                    if size:
                        c.update(art=path, art_size=size, foil=q == "foil")
                        return c
        return None

    # ---------------------------------------------------------------- worker
    def _have(self):
        return any(self._ready[k] for k in self._kinds)

    def _say(self, status):
        """Set the status line.  It is drawn on screen, so it is cleaned like any text from outside,
        whatever it was made of."""
        status = clean(str(status)).strip()[:100]
        with self._cv:
            self._status = status

    def _abort(self):
        """Cut off the request in flight, if any (a stand-in client may have no such thing)."""
        abort = getattr(self._client, "abort", None)
        if abort is not None:
            abort()

    def _halted(self):
        """Is the pack being made to be dropped: after stop(), while paused, or when its kind is no
        longer wanted?  (The client asks this too, before each request.)"""
        return self._stop.is_set() or self._paused or (self._building is not None
                                                       and self._building not in self._kinds)

    def _check(self):
        """Before (and after a failure of) each request: raise _Stopped or _Halted if it is not to be."""
        if self._stop.is_set():
            raise _Stopped
        if self._halted():
            raise _Halted

    def _short(self):
        """The kinds that need another pack, the most urgent first.  Two packs wait in all:
        one of each kind when both are dealt, two of the one otherwise.  None while paused."""
        with self._cv:
            if self._paused:
                return []
            goal = 1 if len(self._kinds) > 1 else 2
            short = [k for k in self._kinds if len(self._ready[k]) < goal]
            return sorted(short, key=lambda k: (len(self._ready[k]), k == self._last))

    def _run(self):
        try:
            if _pil() is None:
                self._say("Pillow is not installed - card art cannot be shown")
                return
            self._sets = self._sets_arg if self._sets_arg is not None else load_sets()
            self._totals = {s["code"]: s["size"] for s in self._sets}
            if self.online and self._client is None:
                try:
                    self._client = Client(self.ua)
                except Exception:           # no usable urllib / TLS here: the cache is all there is
                    self.online = False
            if hasattr(self._client, "halt"):
                self._client.halt = self._halted    # no request starts once we are paused or stopping
            self._tidy()
            self._prune()                   # whatever earlier runs left: back under the cap before anything else
            while not self._stop.is_set():
                self._dropped = False
                short = self._short()
                kind, pack = next(((k, p) for k, p in ((k, self._attempt(k)) for k in short) if p), (None, None))
                with self._cv:
                    if pack:
                        self._ready[kind].append(pack)
                        if time.monotonic() >= self._net_at:    # (else the caption keeps saying why we wait)
                            self._status = "ready"
                    # A pack dropped for a pause or a change of kinds: if there is work again already (resumed
                    # at once, the kind wanted again - two quick presses of a key - or other kinds wanted), the
                    # next round starts now.  (resume() and set_kinds() notified before this wait: lost on it.)
                    again = not pack and self._dropped and bool(self._short())
                    self._idle = not pack and not again
                    self._cv.notify_all()
                    if not pack and not again and not self._stop.is_set():
                        # nothing to do, or nothing possible: sleep until a pack is taken, the kinds change
                        # or we are resumed, and (online) until the network may be tried once more
                        wait = None
                        if short and self.online and not self._paused and not self._nowrite:
                            wait = min(MAX_WAIT, max(2.0, self._net_at - time.monotonic()))
                        self._cv.wait(wait)
        except _Stopped:
            pass
        except Exception as e:              # a bug here must never reach the app; the scene falls back
            self._say(f"card library stopped ({type(e).__name__})")
        finally:
            with self._cv:
                self._idle = True
                self._cv.notify_all()

    def _attempt(self, kind):
        """One pack of `kind`, using the network if allowed; from the cache alone if it fails.  None at
        once while paused or when `kind` is no longer wanted; a pack being made then is dropped."""
        with self._cv:
            if self._paused or kind not in self._kinds:
                return None
            self._building = kind
        self._making = set()
        try:
            return self._make(kind)
        except _Halted:
            self._dropped = True
            return None                     # paused, or the source changed: not the network's fault, no back-off
        finally:
            self._building = None

    def _make(self, kind):
        make = self._booster if kind == "booster" else self._hand
        if self._can_net():
            work = self._work
            try:
                pack = make(True)
                if pack:
                    self._fails = 0
                    if self._work != work:
                        self._built.append(time.monotonic())
                    return pack
                if self._nowrite:           # a card list could not be saved, so no art was fetched either
                    raise _CacheError
                raise NetError("no pack could be made")     # not a tight loop either: back off like a failure
            except _CacheError:
                # A full or read-only disk.  Retrying would download the same lists and art again, and
                # lose them again, all day: no more downloads this session.  The cache still deals.
                self._nowrite = True
                self._say("card cache not writable")
            except RateLimited as e:
                self._strikes += 1
                wait = _clamp(max(60.0, e.wait) * 2 ** min(self._strikes - 1, 5))
                self._book(wait)
                self._pause(wait, f"Scryfall asked us to slow down - pausing {wait / 60:.0f} min")
            except _Later as e:
                self._pause(e.wait, f"pausing requests for {e.wait / 60:.0f} min")
            except (NetError, OSError) as e:
                self._fails += 1
                self._pause(min(900.0, 5.0 * 2.0 ** min(self._fails, 10)) * float(self._rng.uniform(0.8, 1.2)),
                            f"network trouble ({str(e)[:40]}) - will retry")
        pack = make(False)
        if not pack and not self.online:
            self._say("offline - no cached Magic cards yet" if not self._cached_codes() else "offline")
        elif not pack and self._nowrite:
            self._say("card cache not writable")
        elif not pack and time.monotonic() >= self._net_at:
            self._say("resting between downloads")     # the pack budget is spent and the cache has nothing to deal
        return pack

    def _can_net(self):
        """May the network be used now?  Not while paused or backing off, not once the cache has
        proved unwritable, and not for more than NET_PACKS downloaded packs per NET_WINDOW:
        whatever asks for packs faster gets cached ones."""
        now = time.monotonic()
        while self._built and now - self._built[0] > NET_WINDOW:
            self._built.popleft()
        return (self.online and self._client is not None and now >= self._net_at and not self._paused
                and not self._nowrite and len(self._built) < NET_PACKS)

    def _pause(self, seconds, status):
        self._net_at = time.monotonic() + _clamp(seconds)
        self._say(status)

    # ---------------------------------------------------------------- polite API access
    def _throttle(self):
        return _read_json(os.path.join(self.root, "throttle.json"), 4096) or {}

    def _book(self, gap):
        """No API request (from any process sharing this cache) before now + gap."""
        self._next_api = time.time() + _clamp(gap)
        try:
            _write(os.path.join(self.root, "throttle.json"),
                   json.dumps({"next": self._next_api, "strikes": self._strikes}).encode())
        except OSError:
            pass                            # read-only cache: the in-memory stamp still holds

    def _api(self, path, query=None, body=None):
        while True:
            self._check()
            t = self._throttle()
            nxt, now = t.get("next", 0.0), time.time()
            nxt = nxt if isinstance(nxt, (int, float)) and nxt <= now + MAX_WAIT else 0.0   # ignore an absurd stamp
            wait = max(self._next_api, nxt) - now
            if wait <= 0:
                break
            if wait > 5:                    # a long pause, set after a 429: deal cached packs meanwhile
                raise _Later(wait)
            with self._cv:                  # (woken early by stop(), pause() or a change of kinds)
                self._cv.wait_for(self._halted, wait)
        if isinstance(t.get("strikes"), int):
            self._strikes = max(self._strikes, min(t["strikes"], 6))
        self._book(API_GAP)
        self._work += 1
        try:
            out = self._client.json(path, query, body)
        except Cut:
            self._check()                   # (stop(): the worker ends)
            raise _Halted from None         # we cut it off ourselves: a halt, even if resumed by now
        except NetError:
            self._check()                   # a stand-in client's cut, by pause() or stop(): not the network's fault
            raise
        self._strikes = 0
        return out

    def _save(self, path, data):
        """_write() for the cache: a failure (a full or read-only disk) is a _CacheError, not a network one."""
        try:
            _write(path, data)
        except OSError:
            raise _CacheError from None

    # ---------------------------------------------------------------- cache
    def _set_path(self, code):
        if not _CODE.fullmatch(code):
            raise ValueError(code)
        return os.path.join(self.root, "sets", code + ".json")

    def _art_path(self, cid):
        if not _UUID.fullmatch(cid):
            raise ValueError(cid)
        return os.path.join(self.root, "art", cid + ".jpg")

    def _cached_codes(self):
        try:
            names = os.listdir(os.path.join(self.root, "sets"))
        except OSError:
            return []
        return sorted(n[:-5] for n in names if n.endswith(".json") and _CODE.fullmatch(n[:-5]))

    def _ours(self, sub, pattern):
        """(path, stat) of every regular file in a cache folder whose name matches `pattern`: the files
        the Library itself writes there, and no others.  Nothing at all when the cache or the folder is
        a symbolic link - it may lead to a directory that is not the cache's (a user's pictures, say)."""
        d = os.path.join(self.root, sub)
        if os.path.islink(self.root) or os.path.islink(d):
            return []
        out = []
        try:
            with os.scandir(d) as it:
                for e in it:
                    try:
                        if pattern.fullmatch(e.name) and e.is_file(follow_symlinks=False):
                            out.append((e.path, e.stat(follow_symlinks=False)))
                    except OSError:         # (gone meanwhile)
                        pass
        except OSError:
            pass
        return out

    def _tidy(self):
        """Remove temp files a crash left behind (only the names _write() gives them)."""
        for sub, pattern in _TEMPS.items():
            for path, st in self._ours(sub, pattern):
                if time.time() - st.st_mtime > 3600:
                    try:
                        os.unlink(path)
                    except OSError:
                        pass

    def _prune(self):
        """Keep the art under CACHE_CAP: oldest-used files go first, never those of the packs in hand,
        waiting or being made.  Only the <card id>.jpg files the Library wrote count, or are removed.
        It runs when the worker starts and whenever the art written since takes the total over the cap."""
        files = [(st.st_mtime, st.st_size, path) for path, st in self._ours("art", _ART_FILE)]
        total = sum(f[1] for f in files)
        with self._cv:
            packs = list(self._recent) + [p for q in self._ready.values() for p in q]
        keep = {c["art"] for p in packs for c in p.cards} | self._making
        for _, size, path in sorted(files):
            if total <= CACHE_CAP * 0.9:
                break
            if path not in keep:
                try:
                    os.unlink(path)
                    total -= size
                except OSError:
                    pass
        self._bytes = total

    def _fresh(self, obj):
        return isinstance(obj.get("fetched"), (int, float)) and 0 <= time.time() - obj["fetched"] < REFRESH

    def _recently(self, obj):
        return isinstance(obj.get("fetched"), (int, float)) and 0 <= time.time() - obj["fetched"] < MIN_REFRESH

    def _art(self, card, net):
        """Make sure the card's art is on disk (downloading it if allowed); set card['art'], ['art_size']."""
        path = self._art_path(card["id"])
        size = image_size(path) if os.path.exists(path) else None
        if size is None and net and not self._nowrite and card["art_url"] and card["id"] not in self._bad:
            with self._cv:                  # (woken early by stop(), pause() or a change of kinds)
                self._cv.wait_for(self._halted, IMAGE_GAP)
            self._check()
            self._work += 1
            try:
                data = self._client.image(card["art_url"])
            except RateLimited:
                raise
            except Cut:
                self._check()
                raise _Halted from None     # we cut it off ourselves (see _api): neither image nor network to blame
            except NetError:
                self._check()               # cut off by pause() or stop(): the image is not to blame
                self._bad.add(card["id"])   # this one image; the rest of the pack may be fine
                raise
            # only a JPEG is kept, and only a JPEG is ever decoded: anything else is refused unread
            size = image_size(data) if bytes(data[:3]) == _JPEG else None
            if size is None:
                self._bad.add(card["id"])
                return False
            self._save(path, data)
            self._making.add(path)
            self._bytes += len(data)
            if self._bytes > CACHE_CAP:     # the cap holds within a run too, however long it is
                self._prune()
        if size is None:
            return False
        try:
            os.utime(path)                  # most recently used: pruned last
        except OSError:
            pass
        card["art"], card["art_size"] = path, size
        self._making.add(path)
        return True

    def _with_art(self, cards, net, spare=()):
        """`cards` with art on disk, each one that cannot get it replaced from `spare` (same rarity first)."""
        out, spare, misses = [], list(spare), 0
        for c in cards:
            while c is not None:
                try:
                    if self._art(c, net):
                        out.append(c)
                        break
                except RateLimited:
                    raise
                except NetError:
                    misses += 1
                    if misses > 3:          # the network is down, not one image: stop asking
                        raise
                names = {x["name"] for x in out + cards}
                c = next((s for s in spare if s["rarity"] == c["rarity"] and s["name"] not in names), None)
                if c is not None:
                    spare.remove(c)
                    c = dict(c, foil=False)
        return out

    # ---------------------------------------------------------------- boosters
    def _load_set(self, meta, net):
        """(meta, display cards) of a set: from memory, the cache, or - if allowed - Scryfall."""
        code = meta["code"]
        if code in self._mem:
            self._mem.move_to_end(code)
            return self._mem[code]
        obj = _read_json(self._set_path(code))
        if obj is not None and (obj.get("v") != 1 or not isinstance(obj.get("cards"), list)):
            obj = None
        if net and not self._nowrite and (obj is None or not self._fresh(obj)):     # (nowrite: it would be lost)
            try:
                obj = self._fetch_set(meta)
            except (RateLimited, _Later):
                raise
            except NetError:
                if obj is None:
                    raise
        if obj is None:
            return None
        if code not in self._totals:        # not one of the curated sets (any more): the file describes itself
            meta = _set_meta({**obj, "code": code}) or meta
        totals = {**self._totals, code: meta["size"]}
        last, cards = meta["last"] or meta["size"], []
        for i, s in enumerate(map(slim, obj["cards"][:2000])):
            if i % 8 == 7:
                time.sleep(0.001)           # a few hundred cards: let the frame loop have the interpreter in between
            c = normalize(s, totals) if s and in_boosters(s, last) else None
            if c and c["art_url"]:
                cards.append(c)
        if any(c["basic"] and c["full_art"] for c in cards):    # a set with full-art basics: deal those
            cards = [c for c in cards if c["full_art"] or not c["basic"]]
        self._mem[code] = (meta, cards)
        while len(self._mem) > 3:
            self._mem.popitem(last=False)
        return self._mem[code]

    def _fetch_set(self, meta):
        code, cards = meta["code"], []
        self._say(f"fetching {meta['name']}…")
        for page in range(1, 8):            # 175 cards a page; no set comes near 7 pages
            try:
                d = self._api("/cards/search", {"q": f"e:{code} is:booster", "unique": "prints", "order": "set",
                                                "page": page})
            except NotFound:
                break
            data = d.get("data")
            cards += data[:200] if isinstance(data, list) else []
            if d.get("has_more") is not True:
                break
        obj = set_record(meta, cards)
        if len(obj["cards"]) < MIN_PACK:
            self._bad.add(code)
            raise NetError(f"no cards for {code}")
        try:
            self._save(self._set_path(code), json.dumps(obj, separators=(",", ":")).encode())
        except _CacheError:
            self._nowrite = True            # the list is kept in memory (_mem); nothing more is downloaded
        return obj

    def _set_order(self, net):
        """Sets to try, in order.  Online: mostly sets we already hold (no API calls), now and
        then a new one, so the collection grows slowly.  Offline: only what the cache has."""
        known = {s["code"]: s for s in self._sets}
        cached = [c for c in self._cached_codes() if c not in self._bad]
        held = [known.get(c) or _set_meta({"code": c}) for c in cached]
        new = [s for s in self._sets if s["code"] not in cached and s["code"] not in self._bad]
        self._rng.shuffle(held)
        self._rng.shuffle(new)
        held.sort(key=lambda s: s["code"] == self._last_set)    # not the same set twice running, given a choice
        if not net:
            return held
        explore = new and (len(held) < 3 or self._rng.random() < 0.4)
        return new[:1] + held + new[1:3] if explore else held + new[:3]

    def _booster(self, net):
        for meta in self._set_order(net):
            if self._stop.is_set():
                raise _Stopped
            try:
                got = self._load_set(meta, net)
            except NetError:
                if meta["code"] in self._bad:
                    continue                # this set does not work; another may
                raise
            if not got:
                continue
            meta, cards = got
            pool = cards if net else [c for c in cards if os.path.exists(self._art_path(c["id"]))]
            if len(pool) < MIN_PACK:
                continue
            pick = build_booster(pool, meta["pack"], self._rng, meta["year"])
            names = {c["name"] for c in pick}
            if net:                         # one steady line for the whole pack: a caption should not flicker
                self._say(f"fetching {meta['name']}…")
            pick = self._with_art(pick, net, [c for c in pool if c["name"] not in names] if net else ())
            if len(pick) >= MIN_PACK:
                self._last_set = meta["code"]
                return Pack("booster", meta["code"].upper(), meta["name"], meta["year"], pick)
        return None

    # ---------------------------------------------------------------- the vault
    def _load_vault(self, net):
        """(hands, {key: display card}) from memory, the cache or Scryfall's /cards/collection."""
        if self._vault is not None:
            return self._vault
        want = _hands(self._vault_arg) if self._vault_arg is not None else load_vault()
        sig = vault_sig(want)
        obj = _read_json(os.path.join(self.root, "vault.json"))
        if obj is not None and (obj.get("v") != 1 or not isinstance(obj.get("cards"), list)):
            obj = None
        stale = obj is None or not self._fresh(obj) or (obj.get("sig") != sig and not self._recently(obj))
        if net and want and stale and not self._nowrite:
            try:
                obj = self._fetch_vault(want)
            except (RateLimited, _Later):
                raise
            except NetError:
                if obj is None:
                    raise
        if obj is None:
            return None
        hands = _hands(obj.get("hands")) or want    # the cached file knows which hands its cards belong to
        cards = {}
        for i, s in enumerate(map(slim, obj["cards"][:2000])):
            if i % 8 == 7:
                time.sleep(0.001)
            c = normalize(s, self._totals) if s else None
            if c and c["art_url"]:
                cards[(fold(c["name"]), c["set"].lower(), "")] = c
                cards[(fold(c["name"]), c["set"].lower(), c["number"])] = c
        self._vault = (hands, cards)
        return self._vault

    def _fetch_vault(self, hands):
        self._say("fetching the vault…")
        ids, cards, missing = vault_ids(hands), [], []
        for i in range(0, len(ids), 75):    # the endpoint takes 75 identifiers at a time
            d = self._api("/cards/collection", body={"identifiers": ids[i:i + 75]})
            data, nf = d.get("data"), d.get("not_found")
            cards += data[:80] if isinstance(data, list) else []
            missing += nf[:80] if isinstance(nf, list) else []
        obj = vault_record(hands, cards, missing)
        if not obj["cards"]:
            raise NetError("the vault came back empty")
        try:
            self._save(os.path.join(self.root, "vault.json"), json.dumps(obj, separators=(",", ":")).encode())
        except _CacheError:
            self._nowrite = True            # kept in memory (self._vault); nothing more is downloaded
        return obj

    def _hand(self, net):
        got = self._load_vault(net)
        if not got:
            return None
        hands, cards = got
        for _ in range(len(hands)):
            if self._stop.is_set():
                raise _Stopped
            if not self._bag["hand"]:
                self._bag["hand"] = [int(i) for i in self._rng.permutation(len(hands))]
            hand = hands[self._bag["hand"].pop()]
            pick = deal_hand(hand, cards, self._rng)
            if not net:
                pick = [c for c in pick if os.path.exists(self._art_path(c["id"]))]
            else:
                self._say("fetching the vault…")
            pick = self._with_art(pick, net) if len(pick) >= MIN_PACK else []
            if len(pick) >= MIN_PACK:
                return Pack("vault", "", hand["title"], 0, pick)
        return None
