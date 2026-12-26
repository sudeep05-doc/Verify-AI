"""Finds candidate links for links.csv: python link_benchmark/collect.py (needs lead.jsonl and feeds.json
in .cache/link_benchmark/). Writes candidates.csv there; links.csv is the reviewed, frozen selection.

- fake_debunked: the exact article a Lead Stories fact-check names as the source of a false story.
- satire_*, hoax_sites: stories from sites that say themselves that they are satire or fiction.
- real_*: news stories from established newsrooms, on and off the site's own list of trusted outlets.
"""
import csv, html, json, random, re, sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))
import article as articles
import language
import websearch
from link_benchmark import run

CACHE = BACKEND / ".cache" / "link_benchmark"
SEED = 42
PER_OUTLET = {"real_listed": 5, "real_unlisted": 6, "satire_listed": 5, "satire_unlisted": 7, "hoax_sites": 9}
SOCIAL = re.compile(r"(^|\.)(facebook|twitter|x|instagram|tiktok|youtube|youtu|t|threads|truthsocial|reddit|medium|"
                    r"rumble|telegram|substack|archive|megalodon|bsky|linkedin)\.")
NAMES_SOURCE = re.compile(r"\b(claim|story|rumou?r|article|report|post|video|quote|allegation)s?\b.{0,90}"
                          r"\b(appeared|originated|published|linked|stems?|came|circulated|spread)\b", re.I)
A_PAGE = re.compile(r"\b(article|website|web page|page|blog|site|report)\b", re.I)
# Not a news report: opinion, reviews, live pages, shopping, puzzles, galleries, podcasts, sport scores.
NOT_NEWS = re.compile(r"/(opinion|opinions|editorial|columns?|comment|lifestyle|life-style|review|reviews|entertainment|"
                      r"live|live-news|liveblog|video|videos|podcasts?|gallery|pictures|photos|web-stories|horoscope|"
                      r"sports?|cricket|football|recipes?|deals?|shopping|books|quiz|newsletters?|astrology|trending)/|"
                      r"\b(live updates?|how to|quiz|horoscope|best .* deals|opinion|op-ed|review:|in pictures|podcast|"
                      r"apod|explained:|watch:|wordle|crossword|editorial|things (you|to)|DIY)\b", re.I)


def text_of(fragment):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", fragment))).strip()


def debunked():
    seen, seen_sites = set(), Counter()
    with open(CACHE / "lead.jsonl", encoding="utf-8") as handle:
        checks = [json.loads(line) for line in handle]
    for check in checks:
        title = re.sub(r"\s*(\||--?\s*Lead Stories).*$", "", check["title"])
        if not re.search(r"\b(NOT|NO|FAKE|False|Hoax|Satire|Fabricated|Fiction)\b", title):
            continue
        for paragraph in check["paras"][:5]:
            text = text_of(paragraph)
            match = re.search(r'href="(https?://[^"]+)"', paragraph)
            if not match or "archived" not in text or not NAMES_SOURCE.search(text) or not A_PAGE.search(text):
                continue
            url = html.unescape(match[1]).split("#")[0]
            host = (urlsplit(url).hostname or "").removeprefix("www.")
            if SOCIAL.search(host) or websearch.is_trusted(host) or len(urlsplit(url).path) < 12 or url in seen:
                continue
            seen.add(url)
            saved = re.search(r'href="https?://web\.archive\.org/web/(\d{8,14})[a-z_]*/', paragraph)
            seen_sites[host] += 1
            if seen_sites[host] <= 6:   # no single site may dominate
                yield {"label": "fake", "group": "fake_debunked", "url": url, "why": check["url"], "note": title,
                       "saved": saved[1] if saved else ""}
            break


def from_feeds():
    rng = random.Random(SEED)
    with open(CACHE / "feeds.json", encoding="utf-8") as handle:
        feeds = json.load(handle)
    for group, name, items, _ in feeds:
        real = group.startswith("real")
        usable = [(url, title) for url, title, _ in items
                  if title and "<" not in title and not language.uses_other_alphabet(title)
                  and not (real and (NOT_NEWS.search(url) or NOT_NEWS.search(title)))]
        why = f"Established newsroom: {name}" if real else f"{name} publishes satire or fiction"
        for url, title in rng.sample(usable, min(len(usable), PER_OUTLET[group])):
            yield {"label": "real" if real else "fake", "group": group, "url": url, "why": why, "note": title}


def read(row, saved=""):
    try:
        page = run.fetch_kept(row["url"], saved)
        return {**row, "read": "yes", "title": page.title, "published": page.published, "chars": len(page.text)}
    except articles.ArticleError as error:
        return {**row, "read": str(error)[:90], "title": "", "published": "", "chars": 0}
    except Exception as error:
        return {**row, "read": type(error).__name__, "title": "", "published": "", "chars": 0}


if __name__ == "__main__":
    rows = [*debunked(), *from_feeds()]
    with ThreadPoolExecutor(16) as pool:
        rows = list(pool.map(read, rows))
    with open(CACHE / "candidates.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    counts = defaultdict(Counter)
    for row in rows:
        counts[row["group"]]["readable" if row["read"] == "yes" else "not readable"] += 1
    for group, count in counts.items():
        print(group, dict(count))
