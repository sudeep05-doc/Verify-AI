"""Local copy of English Wikipedia: full-text search and article text without the online API.

Built by build_wikipedia_index.py from the free Wikimedia dump on Hugging Face
(wikimedia/wikipedia). Lookups never touch the network, so they have no rate limit and
give the same answer every time (useful for the evaluation in the paper).

SQLite layout:
  pages(id = Wikipedia page id, title, title_key = casefolded title, url, body = zlib text)
  search = contentless FTS5 index over (title, lead) with porter stemming
  meta(key, value): "complete" = "1" once every shard is indexed, "snapshot", ...
"""
import os
import re
import sqlite3
import threading
import zlib
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parent / ".cache" / "wikipedia-local" / "enwiki.sqlite"
LEAD_CHARS = 1200       # text indexed for search (the intro carries most of the facts)
MAX_BODY_CHARS = 60000  # stored article text (long enough for "History" sections)
TITLE_WEIGHT = 10.0

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "in", "is",
    "it", "its", "of", "on", "or", "that", "the", "this", "to", "was", "were", "which", "with",
}


def title_key(title):
    return re.sub(r"\s+", " ", title or "").strip().casefold()


def search_terms(query):
    words = re.findall(r"[^\W_]+(?:['’][^\W_]+)?", query or "")
    terms = []
    for word in words:
        word = word.replace("’", "'")
        if word.casefold() in _STOPWORDS or (len(word) < 2 and not word.isdigit()):
            continue
        if word.casefold() not in {t.casefold() for t in terms}:
            terms.append(word)
    return terms[:12]


def _quoted(term):
    return '"' + term.replace('"', '""') + '"'


class LocalWikipedia:
    """Read-only access; one SQLite connection per thread."""

    def __init__(self, path):
        self.path = Path(path)
        self._local = threading.local()
        meta = dict(self._db().execute("SELECT key, value FROM meta").fetchall())
        self.complete = meta.get("complete") == "1"
        self.snapshot = meta.get("snapshot", "")
        self.pages = int(meta.get("pages", "0") or 0)

    def _db(self):
        db = getattr(self._local, "db", None)
        if db is None:
            db = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, check_same_thread=False)
            self._local.db = db
        return db

    def _result(self, row):
        page_id, title, url = row
        return title, url or f"https://en.wikipedia.org/?curid={page_id}", str(page_id)

    def search(self, query, limit=3):
        """Best pages for a query: an exact title match first, then BM25 (title weighted)."""
        db = self._db()
        results, seen = [], set()
        for row in db.execute(
            "SELECT id, title, url FROM pages WHERE title_key = ? LIMIT 1", (title_key(query),)
        ):
            results.append(self._result(row))
            seen.add(str(row[0]))
        terms = search_terms(query)
        if not terms:
            return tuple(results[:limit])
        # All terms first; if that finds too little, any term (still ranked by BM25).
        for joiner in (" AND ", " OR "):
            if len(results) >= limit:
                break
            match = joiner.join(_quoted(term) for term in terms)
            try:
                rows = db.execute(
                    "SELECT p.id, p.title, p.url FROM search JOIN pages p ON p.id = search.rowid "
                    "WHERE search MATCH ? ORDER BY bm25(search, ?, 1.0) LIMIT ?",
                    (match, TITLE_WEIGHT, limit + len(seen)),
                ).fetchall()
            except sqlite3.OperationalError:
                rows = []
            for row in rows:
                if str(row[0]) not in seen:
                    results.append(self._result(row))
                    seen.add(str(row[0]))
            if len(terms) == 1:
                break
        return tuple(results[:limit])

    def page(self, page_id):
        """(page_id, title, url, text) or None."""
        try:
            key = int(page_id)
        except (TypeError, ValueError):
            return None
        row = self._db().execute("SELECT id, title, url, body FROM pages WHERE id = ?", (key,)).fetchone()
        if not row:
            return None
        page_id, title, url, body = row
        text = zlib.decompress(body).decode()
        # The dump drops pronunciations, leaving "Albert Einstein ( ; ; 14 March 1879 ...".
        text = re.sub(r"\(\s*(?:[;,]\s*)+", "(", text)
        text = re.sub(r"\s*\(\s*\)", "", text)
        return str(page_id), title, url or f"https://en.wikipedia.org/?curid={page_id}", text


_instance = None
_instance_lock = threading.Lock()
_checked = False


def get():
    """The local copy, or None when it is missing, unfinished or switched off.

    WIKIPEDIA_LOCAL=0 switches it off; WIKIPEDIA_LOCAL=partial also uses an unfinished
    index (for testing); WIKIPEDIA_LOCAL_PATH points at another file.
    """
    global _instance, _checked
    if _checked:
        return _instance
    with _instance_lock:
        if _checked:
            return _instance
        setting = os.getenv("WIKIPEDIA_LOCAL", "1").strip().lower()
        path = Path(os.getenv("WIKIPEDIA_LOCAL_PATH", str(DEFAULT_PATH)))
        if setting not in ("0", "off", "false") and path.exists():
            try:
                local = LocalWikipedia(path)
                if local.complete or setting == "partial":
                    _instance = local
            except sqlite3.Error:
                _instance = None
        _checked = True
        return _instance


def reset():
    """Forget the cached instance (tests, or after a rebuild)."""
    global _instance, _checked
    with _instance_lock:
        _instance, _checked = None, False
