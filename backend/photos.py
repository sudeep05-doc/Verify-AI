"""Has this photo already been in a fact-check?

A small library of photos from fact-checkers' articles, and a search that finds the same photo
again after it was cropped, shrunk, mirrored, stamped or put in a post screenshot.

- The library keeps no pictures: only numbers that describe up to 500 small details of each
  photo (SIFT), with the article's link, title and date.
- Searching has two steps: which library photos share many similar details, then a strict check
  that the same details sit in the same arrangement in both pictures.
- Details that turn up in many *different* pictures (app buttons, frames, logos) are ignored,
  so two screenshots don't match only because both show the same Like button.

`python photos.py update` reads the fact-checkers' feeds and adds new articles. The website runs
it once a day in a separate process (start_updates). A match says the photo was in a fact-check;
no match says nothing about whether a photo is genuine.
"""
import hashlib
import io
import json
import logging
import os
import re
import sqlite3
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from email.utils import parsedate_to_datetime
from html import unescape
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from urllib.robotparser import RobotFileParser

try:  # optional: without them image checks still read the text
    import cv2
    import numpy as np
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = 50_000_000   # refuse "decompression bomb" files
except ImportError:  # pragma: no cover - depends on the environment
    cv2 = np = Image = None

import httpx

import article as articles

logger = logging.getLogger(__name__)
LIBRARY = Path(os.getenv("PHOTO_LIBRARY") or Path(__file__).parent / ".cache" / "photo-library.sqlite")
UPDATE_HOURS = float(os.getenv("PHOTO_LIBRARY_HOURS") or 24)
MAX_PHOTOS = int(os.getenv("PHOTO_LIBRARY_MAX") or 1500)

SIDE = 640            # photos are compared at this size
DETAILS = 500         # details kept per photo
SMALL = 32            # numbers per detail in the quick first step (128 in the strict one)
MIN_POINTS = 10       # details in the same arrangement for a match (chosen on practice photos)
SURE_POINTS = 20      # below this the photos may only show the same place, so we say "may"
SAME_PICTURE = 25     # library photos this similar, across COVERS of one of them, are copies of one picture
COVERS = 0.6          # (sharing only a frame or a logo doesn't make two pictures copies)
REPEATED = 5          # a detail in this many different pictures is a button, frame or logo
NEAR = 0.40
_SCALE = 512.0

# (site, name, feed, use the cover picture). Most covers are stamped collages with the
# fact-checker's own frame, which would match each other; photos inside the article are used.
SITES = (
    ("altnews.in", "Alt News", "https://www.altnews.in/feed/", False),
    ("boomlive.in", "BOOM", "https://www.boomlive.in/feed", False),
    ("factly.in", "Factly", "https://factly.in/feed/", False),
    ("newschecker.in", "Newschecker", "https://newschecker.in/feed/", False),
    ("vishvasnews.com", "Vishvas News", "https://www.vishvasnews.com/english/feed/", False),
    ("snopes.com", "Snopes", "https://www.snopes.com/feed/", True),
    ("factcheck.org", "FactCheck.org", "https://www.factcheck.org/feed/", True),
)
USER_AGENT = "Mozilla/5.0 (compatible; FactCheckPhotoIndex/1.0)"
PAUSE = 0.7                    # seconds between requests to one site
MAX_PHOTO_BYTES = 8_000_000
MAX_PER_ARTICLE = 8
MIN_SIDE = 200

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value BLOB);
CREATE TABLE IF NOT EXISTS articles (
    id INTEGER PRIMARY KEY, url TEXT UNIQUE NOT NULL, site TEXT NOT NULL, name TEXT NOT NULL,
    title TEXT NOT NULL, published TEXT NOT NULL, added REAL NOT NULL);
CREATE TABLE IF NOT EXISTS photos (
    id INTEGER PRIMARY KEY, article_id INTEGER NOT NULL REFERENCES articles(id) ON DELETE CASCADE,
    sha TEXT NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL,
    points BLOB NOT NULL, details BLOB NOT NULL, keep BLOB NOT NULL, picture INTEGER,
    UNIQUE (article_id, sha));
"""


def _connect(path=None):
    path = Path(path or LIBRARY)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.execute("PRAGMA journal_mode=WAL")     # searches keep working during an update
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript(_SCHEMA)
    return db


def _meta(db, key, default=None):
    row = db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return default if row is None else row[0]


def _set_meta(db, key, value):
    db.execute("INSERT INTO meta VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))


# ---------------------------------------------------------------- comparing photos

def open_photo(data):
    """The picture as RGB, no larger than it needs to be. Raises ValueError if it can't be read."""
    try:
        with Image.open(io.BytesIO(data)) as picture:
            picture.draft("RGB", (SIDE * 2, SIDE * 2))   # JPEG: decode at a smaller size
            picture = picture.convert("RGB")
    except Exception as error:   # Pillow raises many kinds of errors for broken files
        raise ValueError("unreadable picture") from error
    picture.thumbnail((SIDE, SIDE))
    return picture


def describe(picture):
    """(points, details, (height, width)): where the picture's details are and what they look like."""
    grey = cv2.cvtColor(np.asarray(picture), cv2.COLOR_RGB2GRAY)
    points, found = cv2.SIFT_create(nfeatures=DETAILS).detectAndCompute(grey, None)
    if found is None or len(points) < MIN_POINTS:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.uint8), grey.shape
    found = np.sqrt(found / (found.sum(1, keepdims=True) + 1e-7))
    return (np.float32([point.pt for point in points]),
            np.clip(np.rint(found * _SCALE), 0, 255).astype(np.uint8), grey.shape)


def _agreeing(a, b):
    """The points of a and b that show the same details in the same arrangement, as two lists.

    a and b are (points, details). A detail counts only when its best partner is clearly better
    than its second best, and all of them must agree on one shift, size and rotation."""
    nothing = np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
    if min(len(a[1]), len(b[1])) < MIN_POINTS:
        return nothing
    left, right = a[1].astype(np.float32) / _SCALE, b[1].astype(np.float32) / _SCALE
    apart = np.maximum(0, (left ** 2).sum(1)[:, None] + (right ** 2).sum(1)[None] - 2 * left @ right.T)
    best = np.argpartition(apart, 1, axis=1)[:, :2]
    value = np.take_along_axis(apart, best, 1)
    swap = value[:, 0] > value[:, 1]
    best[swap], value[swap] = best[swap][:, ::-1], value[swap][:, ::-1]
    clear = value[:, 0] < 0.75 ** 2 * value[:, 1]
    source, target = a[0][clear], b[0][best[clear, 0]]
    if len(source) < MIN_POINTS:
        return nothing
    cv2.setRNGSeed(1)
    move, agree = cv2.estimateAffinePartial2D(source, target, method=cv2.RANSAC,
                                              ransacReprojThreshold=4, maxIters=2000)
    if move is None or not 0.15 < float(np.hypot(move[0, 0], move[1, 0])) < 6:
        return nothing
    agree = agree.ravel().astype(bool)
    return source[agree], target[agree]


def same_arrangement(a, b):
    """How many different places in the two pictures show the same thing (0 = none)."""
    return min(len(np.unique(points.round(), axis=0)) for points in _agreeing(a, b))


def _same_picture(a, b):
    """Is one a copy (cropped, framed, resized) of the other, rather than two with one shared part?"""
    agreeing = _agreeing(a, b)
    if min(len(np.unique(points.round(), axis=0)) for points in agreeing) < SAME_PICTURE:
        return False

    def covered(points, shared):    # share of the picture's detailed squares that agree
        low, size = points.min(0), np.ptp(points, axis=0) + 1
        squares = lambda some: {tuple(square) for square in ((some - low) / size * 5).astype(int)}
        return len(squares(shared)) / len(squares(points))

    return max(covered(a[0], agreeing[0]), covered(b[0], agreeing[1])) >= COVERS


def _project(details, projection):
    return np.ascontiguousarray(details.astype(np.float32) / _SCALE @ projection)


class _Tree:
    """Finds similar details quickly, however large the library is (a k-d forest)."""

    def __init__(self, small):
        self.small = small      # the forest points into this array, so it must stay alive
        self.forest = cv2.flann.Index()
        self.forest.build(small, {"algorithm": 1, "trees": 2, "random_seed": 1})

    def nearest(self, queries, k):
        """Row numbers of the k most similar details for each query detail."""
        return self.forest.knnSearch(queries, min(k, len(self.small)), params={"checks": 96})[0]


def _photo(db, photo_id, everything=False):
    points, details, keep = db.execute("SELECT points, details, keep FROM photos WHERE id=?", (photo_id,)).fetchone()
    points = np.frombuffer(points, np.float32).reshape(-1, 2)
    details = np.frombuffer(details, np.uint8).reshape(-1, 128)
    if everything:
        return points, details
    keep = np.frombuffer(keep, np.uint8).astype(bool)
    return points[keep], details[keep]


class _Index:
    """The quick first step, kept in memory: 32 small numbers per detail."""

    def __init__(self, db):
        self.version = _meta(db, "version", 0)
        self.projection = np.frombuffer(_meta(db, "projection"), np.float32).reshape(128, SMALL)
        self.photos, small, owner = [], [], []
        for photo_id, details, keep in db.execute("SELECT id, details, keep FROM photos ORDER BY id"):
            keep = np.frombuffer(keep, np.uint8).astype(bool)
            details = np.frombuffer(details, np.uint8).reshape(-1, 128)[keep]
            if len(details) < MIN_POINTS:
                continue
            owner.append(np.full(len(details), len(self.photos), np.int32))
            small.append(_project(details, self.projection))
            self.photos.append(photo_id)
        if self.photos:
            self.tree = _Tree(np.concatenate(small))
            self.owner = np.concatenate(owner)
            self.sizes = np.bincount(self.owner)

    def candidates(self, details, count=12):
        near = self.tree.nearest(_project(details, self.projection), 5)
        votes = np.bincount(self.owner[near].ravel(), minlength=len(self.photos)) / np.sqrt(self.sizes + 50)
        return [self.photos[i] for i in np.argsort(-votes)[:count] if votes[i] > 0]


_index = None
_index_lock = threading.Lock()
_slot = threading.Semaphore(1)      # one photo search at a time: it is short and uses every core


def _ready_index(db):
    global _index
    with _index_lock:
        if _index is None or _index.version != _meta(db, "version", 0):
            _index = _Index(db)
        return _index


def installed():
    return cv2 is not None


def status():
    """What the admin page and the health check show about the library."""
    empty = {"installed": installed(), "photos": 0, "articles": 0, "updated": None, "sites": {}}
    if not LIBRARY.exists():
        return empty
    try:
        with closing(_connect()) as db:
            photos, article_count = db.execute("SELECT COUNT(*), COUNT(DISTINCT article_id) FROM photos").fetchone()
            return {"installed": installed(), "photos": photos, "articles": article_count,
                    "updated": _meta(db, "updated"), "sites": json.loads(_meta(db, "sites", "{}"))}
    except sqlite3.Error:
        logger.exception("The photo library can't be read")
        return empty


def search(data, limit=3):
    """Fact-checks that show this photo, best match first; None when the search can't run.

    [{name, title, url, published, points, sure, mirrored}]"""
    if not installed() or not LIBRARY.exists():
        return None
    picture = open_photo(data)
    with _slot, closing(_connect()) as db:
        if _meta(db, "projection") is None:
            return None
        index = _ready_index(db)
        if not index.photos:
            return None
        best = {}
        for mirrored in (False, True):
            points, details, _ = describe(picture.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if mirrored else picture)
            if len(details) < MIN_POINTS:
                continue
            for photo_id in index.candidates(details):
                agree = same_arrangement((points, details), _photo(db, photo_id))
                if agree < MIN_POINTS:
                    continue
                url, name, title, published = db.execute(
                    "SELECT a.url, a.name, a.title, a.published FROM photos p JOIN articles a ON a.id = p.article_id "
                    "WHERE p.id=?", (photo_id,)).fetchone()
                if agree > best.get(url, {"points": 0})["points"]:
                    best[url] = {"name": name, "title": title, "url": url, "published": published,
                                 "points": agree, "sure": agree >= SURE_POINTS, "mirrored": mirrored}
    return sorted(best.values(), key=lambda match: -match["points"])[:limit]


# ---------------------------------------------------------------- building the library

def add_article(db, site, name, url, title, published, pictures):
    """Store one article and the details of its pictures [(sha, PIL picture)]. Returns new photo ids."""
    row = db.execute("INSERT OR IGNORE INTO articles (url, site, name, title, published, added) VALUES (?,?,?,?,?,?)",
                     (url, site, name, title, published, time.time()))
    if not row.rowcount:
        return []
    added = []
    for sha, picture in pictures:
        points, details, (height, width) = describe(picture)
        if len(details) < MIN_POINTS:
            continue
        photo = db.execute(
            "INSERT OR IGNORE INTO photos (article_id, sha, width, height, points, details, keep) VALUES (?,?,?,?,?,?,?)",
            (row.lastrowid, sha, width, height, points.tobytes(), details.tobytes(), np.ones(len(details), np.uint8).tobytes()))
        if photo.rowcount:
            added.append(photo.lastrowid)
    return added


def finish(db):
    """After adding articles: drop site furniture, group copies of one picture, ignore repeated details."""
    # The same file in three or more articles of one site is an author photo, banner or logo.
    db.execute("""DELETE FROM photos WHERE id IN (
        SELECT p.id FROM photos p JOIN articles a ON a.id = p.article_id JOIN (
            SELECT p2.sha AS sha, a2.site AS site FROM photos p2 JOIN articles a2 ON a2.id = p2.article_id
            GROUP BY p2.sha, a2.site HAVING COUNT(DISTINCT p2.article_id) >= 3
        ) often ON often.sha = p.sha AND often.site = a.site)""")
    extra = db.execute("SELECT COUNT(*) FROM photos").fetchone()[0] - MAX_PHOTOS
    if extra > 0:   # the oldest go first; their articles stay listed so they aren't fetched again
        db.execute("DELETE FROM photos WHERE id IN (SELECT id FROM photos ORDER BY id LIMIT ?)", (extra,))
    rows = db.execute("SELECT id, details, keep, picture FROM photos ORDER BY id").fetchall()
    if rows:
        _compare_new(db, rows)
    _set_meta(db, "version", int(_meta(db, "version", 0)) + 1)


def _compare_new(db, rows):
    ids = [row[0] for row in rows]
    details = [np.frombuffer(row[1], np.uint8).reshape(-1, 128) for row in rows]
    keep = np.concatenate([np.frombuffer(row[2], np.uint8) for row in rows]).copy()
    picture = {row[0]: row[3] for row in rows}
    sizes = np.array([len(d) for d in details])
    starts = np.concatenate([[0], np.cumsum(sizes)])
    owner = np.repeat(np.arange(len(rows)), sizes)
    everything = np.concatenate(details)
    if _meta(db, "projection") is None:   # the 32 directions that say most; fixed from then on
        sample = everything[:: max(1, len(everything) // 60_000)].astype(np.float64) / _SCALE
        directions = np.linalg.eigh(sample.T @ sample)[1][:, ::-1][:, :SMALL]
        _set_meta(db, "projection", directions.astype(np.float32).tobytes())
    projection = np.frombuffer(_meta(db, "projection"), np.float32).reshape(128, SMALL)
    small = np.concatenate([_project(d, projection) for d in details])
    tree = _Tree(small)
    new = [i for i, photo_id in enumerate(ids) if picture[photo_id] is None]
    near = {}
    for i in new:   # which earlier photos show the same picture?
        near[i] = tree.nearest(small[starts[i]:starts[i + 1]], 24)
        picture[ids[i]] = ids[i]
        votes = np.bincount(owner[near[i]].ravel(), minlength=len(rows)) / np.sqrt(sizes + 50)
        votes[i] = 0
        mine = _photo(db, ids[i], everything=True)
        for j in np.argsort(-votes)[:12]:
            other = ids[j]
            if votes[j] <= 0 or picture[other] is None or picture[other] == picture[ids[i]]:
                continue
            if _same_picture(mine, _photo(db, other, everything=True)):
                joined, gone = sorted((picture[other], picture[ids[i]]))
                picture.update({photo_id: joined for photo_id, p in picture.items() if p == gone})
    group = np.array([picture[photo_id] for photo_id in ids])[owner]
    for i in new:   # details also found in several other, different pictures
        mine = details[i].astype(np.float32) / _SCALE
        for row, neighbours in enumerate(near[i]):
            apart = ((everything[neighbours].astype(np.float32) / _SCALE - mine[row]) ** 2).sum(1)
            close = neighbours[apart < NEAR ** 2]
            if len(set(group[close])) >= REPEATED:
                keep[close] = 0
                keep[starts[i] + row] = 0
    for i, photo_id in enumerate(ids):
        db.execute("UPDATE photos SET keep=?, picture=? WHERE id=?",
                   (keep[starts[i]:starts[i + 1]].tobytes(), int(picture[photo_id]), photo_id))


# ---------------------------------------------------------------- reading the fact-checkers' sites

def _download(client, url):
    """A picture's bytes, checking every redirect like the article reader does."""
    current = articles.check_url(url)
    for _ in range(4):
        with client.stream("GET", current) as response:
            if response.is_redirect:
                current = articles.check_url(urljoin(current, response.headers.get("location", "")))
                continue
            response.raise_for_status()
            body = bytearray()
            for chunk in response.iter_bytes():
                body.extend(chunk)
                if len(body) > MAX_PHOTO_BYTES:
                    raise ValueError("picture too large")
            return bytes(body)
    raise ValueError("too many redirects")


def feed_items(xml):
    """[(link, title, ISO date)] from an RSS feed; articles that aren't in English are skipped."""
    items = []
    for item in re.findall(r"<item\b.*?</item>", xml, re.S):
        def field(name):
            found = re.search(rf"<{name}>(.*?)</{name}>", item, re.S)
            return unescape(re.sub(r"<!\[CDATA\[|\]\]>", "", found.group(1))).strip() if found else ""
        link, title = field("link"), re.sub(r"\s+", " ", unescape(field("title")))
        letters = [ch for ch in title if ch.isalpha()]
        if not link or not letters or sum(ch.isascii() for ch in letters) < 0.7 * len(letters):
            continue
        if re.search(r"/(?:telugu|hindi|tamil|kannada|bengali|marathi)[-/]", link):
            continue
        try:
            day = parsedate_to_datetime(field("pubDate")).date().isoformat()
        except (TypeError, ValueError):
            day = ""
        items.append((link, title, day))
    return items


def picture_links(html, url, cover):
    """The pictures inside the article (not menus or related stories), plus its cover if wanted."""
    found = (re.search(r'<meta[^>]+property=["\']og:image["\'][^>]*content=["\']([^"\']+)', html)
             or re.search(r'<meta[^>]+content=["\']([^"\']+)["\'][^>]*property=["\']og:image["\']', html))
    front = urljoin(url, unescape(found.group(1))) if found else ""
    links = [front] if cover and front else []
    if articles.trafilatura is not None:
        body = articles.trafilatura.extract(html, include_images=True, output_format="xml", url=url) or ""
        links += [urljoin(url, unescape(src)) for src in re.findall(r'<graphic[^>]*\bsrc="([^"]+)"', body)]
    # WordPress keeps several sizes of one picture: photo-1024x576.jpg is photo.jpg.
    plain = lambda link: re.sub(r"-\d+x\d+(?=\.\w+$)", "", urlsplit(link).path)
    seen, keep = set() if cover or not front else {plain(front)}, []
    for link in links:
        if link.startswith("http") and plain(link) not in seen:
            seen.add(plain(link))
            keep.append(link)
    return keep[:MAX_PER_ARTICLE]


def _read_site(site, known, pages):
    """New articles of one site: ([(url, title, date, pictures)], a short note for the admin page)."""
    domain, _name, feed, cover = site
    found, problems = [], 0
    with httpx.Client(timeout=15, headers={"User-Agent": USER_AGENT}, follow_redirects=False) as client:
        rules = RobotFileParser()
        with httpx.Client(timeout=15, headers={"User-Agent": USER_AGENT}, follow_redirects=True) as easy:
            root = "{0.scheme}://{0.netloc}".format(urlsplit(feed))
            answer = easy.get(root + "/robots.txt")
            if answer.status_code >= 500 or answer.status_code in (401, 403):
                return [], "robots.txt not readable, skipped"
            rules.parse(answer.text.splitlines() if answer.status_code == 200 else [])
            pause = max(PAUSE, float(rules.crawl_delay("*") or 0))
            links = {}
            for page in range(1, pages + 1):
                address = feed + (f"?paged={page}" if page > 1 else "")
                if not rules.can_fetch("*", address):
                    break
                answer = easy.get(address)
                fresh = {item[0]: item for item in feed_items(answer.text) if item[0] not in links} \
                    if answer.status_code == 200 else {}
                if not fresh:
                    break
                links.update(fresh)
                time.sleep(pause)
        if not links:
            return [], "no articles in the feed"
        for link, title, day in links.values():
            if link in known or not rules.can_fetch("*", link):
                continue
            try:
                final, html = articles.fetch_html(link, client)
                pictures = []
                for address in picture_links(html, final, cover):
                    try:
                        data = _download(client, address)
                        with Image.open(io.BytesIO(data)) as size:
                            if min(size.size) < MIN_SIDE:
                                continue
                        pictures.append((hashlib.sha256(data).hexdigest()[:32], open_photo(data)))
                    except (ValueError, OSError, httpx.HTTPError, articles.ArticleError, Image.DecompressionBombError):
                        problems += 1
                    time.sleep(pause / 3)
                found.append((link, title, day, pictures))
            except (httpx.HTTPError, articles.ArticleError):
                problems += 1
            time.sleep(pause)
    note = f"{len(found)} new articles" + (f", {problems} not readable" if problems else "")
    return found, note


def update(pages=None, sites=SITES, path=None):
    """Read the feeds and add what is new. Returns {site name: note}."""
    with closing(_connect(path)) as db:
        known = {row[0] for row in db.execute("SELECT url FROM articles")}
        with db:
            _set_meta(db, "attempted", time.time())
    pages = pages or (2 if known else 4)

    def read(site):
        try:
            return _read_site(site, known, pages)
        except Exception as error:   # one site being down must not stop the others
            logger.warning("Photo library: %s failed (%s)", site[1], type(error).__name__)
            return [], f"failed ({type(error).__name__})"

    with ThreadPoolExecutor(max_workers=len(sites)) as pool:
        results = list(pool.map(read, sites))
    notes = {site[1]: note for site, (_, note) in zip(sites, results)}
    with closing(_connect(path)) as db, db:
        for site, (found, _) in zip(sites, results):
            for link, title, day, pictures in found:
                add_article(db, site[0], site[1], link, title, day, pictures)
        finish(db)
        _set_meta(db, "sites", json.dumps(notes))
        if any(found for found, _ in results) or not all(note.startswith("failed") for note in notes.values()):
            _set_meta(db, "updated", time.time())
    return notes


def _due():
    if not LIBRARY.exists():
        return True
    with closing(_connect()) as db:
        return time.time() - float(_meta(db, "attempted", 0)) > UPDATE_HOURS * 3600


def start_updates():
    """Keep the library fresh from the running website: checked every hour, updated once a day in a
    separate low-priority process, so its memory is returned when it ends."""
    if not installed() or os.getenv("PHOTO_LIBRARY_UPDATE") == "0":
        return None

    def loop():
        time.sleep(120)      # let the site start first
        while True:
            try:
                if _due():
                    subprocess.run(["nice", "-n", "10", sys.executable, str(Path(__file__)), "update"],
                                   timeout=3600, check=False, stdout=subprocess.DEVNULL)
            except Exception:
                logger.exception("The photo library update failed")
            time.sleep(3600)

    thread = threading.Thread(target=loop, daemon=True, name="photo-library")
    thread.start()
    return thread


if __name__ == "__main__":
    if sys.argv[1:2] != ["update"]:
        sys.exit("usage: python photos.py update [pages]")
    if not installed():
        sys.exit("Install opencv-python-headless and pillow first.")
    began = time.time()
    for name, note in update(int(sys.argv[2]) if len(sys.argv) > 2 else None).items():
        print(f"{name}: {note}")
    print(f"{status()['photos']} photos from {status()['articles']} fact-checks, {time.time() - began:.0f} s")
