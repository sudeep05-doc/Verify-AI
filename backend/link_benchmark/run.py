"""Labelled test of real and fake news links: how often is the link checker's answer right?

    python link_benchmark/run.py run --split dev        # answers -> .cache/link_benchmark/dev.jsonl
    python link_benchmark/run.py run --split dev --undebunked   # fakes, with fact-checkers hidden
    python link_benchmark/run.py report --split dev     # tables

Runs the same code as the website (main.analyze_link), in its own process and with its own empty
database. Fix problems on the `dev` links only; the `test` links are for one final measurement.
A stopped run continues where it left off.
"""
import argparse, csv, hashlib, json, os, sys, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
BACKEND = HERE.parent
LINKS = HERE / "links.csv"
OUT = BACKEND / ".cache" / "link_benchmark"
SEED = 42
ANSWERS = {"real": "real", "fake": "fake", "mixed": "unsure", "unclear": "unsure"}


def load_links(split):
    with open(LINKS, newline="", encoding="utf-8") as handle:
        return [row for row in csv.DictReader(handle) if split == "all" or row["split"] == split]


def result_file(split, undebunked=False):
    return OUT / f"{split}{'-undebunked' if undebunked else ''}.jsonl"


def read_results(path):
    """The latest result of every link; links that failed with an error are tried again by the next run."""
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as handle:
        return {row["id"]: row for row in map(json.loads, handle)}


def _hide_fact_checkers(websearch):
    """A brand-new fake: no fact-checker has written about it yet."""
    search = websearch._google_news

    def without_fact_checks(query, bucket):
        return tuple(item for item in search(query, bucket) if not websearch._is_fact_check(item[2], item[0]))

    websearch._google_news = without_fact_checks


def _public_address(host, port, **_):
    return [(2, 1, 6, "", ("93.184.216.34", port))]


def fetch_kept(url, saved=""):
    """The article, always read from the same local copy of its page, so runs can be compared.

    The first read keeps the copy: from the website itself or, for a page that has been taken down,
    from the Internet Archive (`saved` is the archive's date stamp). The checker sees the original address.
    """
    import article, httpx
    copy = OUT / "pages" / (hashlib.sha256(url.encode()).hexdigest()[:24] + ".json")
    if not copy.exists():
        if saved:
            page = httpx.get(f"https://web.archive.org/web/{saved}id_/{url}", timeout=30, follow_redirects=True)
            page.raise_for_status()
            final_url, text = url, page.text
        else:
            final_url, text = article.fetch_html(article.check_url(url))
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_text(json.dumps([final_url, text]), encoding="utf-8")
    final_url, text = json.loads(copy.read_text(encoding="utf-8"))
    kept = httpx.MockTransport(lambda _: httpx.Response(200, headers={"content-type": "text/html; charset=utf-8"},
                                                        content=text.encode("utf-8", "replace")))
    with httpx.Client(transport=kept) as client:   # nothing is contacted, so the address may no longer exist
        return article.fetch_article(final_url, client=client, resolve=_public_address)


def _evidence_used(result):
    """The deciding facts of one answer, short enough to read when looking into a mistake."""
    source = result.get("source") or {}
    cross = source.get("cross_check") or {}
    return {
        "headline": (source.get("headline") or {}).get("result"),
        "reporting": [item["name"] for item in cross.get("reporting", [])],
        "disputing": [item["name"] for item in cross.get("disputing", [])],
        "fact_checks": [[item["name"], item["verdict"], item["title"]] for item in result.get("fact_checks", [])],
        "claims": [[claim.get("label"), claim["claim"][:200],
                    [[item["source"], item.get("stance"), item["snippet"][:200]]
                     for item in claim.get("evidence", []) if item.get("stance") in ("SUPPORTS", "REFUTES")][:2]]
                   for claim in result.get("claims", [])],
    }


def run(split, undebunked=False, workers=2, limit=None):
    OUT.mkdir(parents=True, exist_ok=True)
    os.environ["DATABASE_URL"] = f"sqlite:///{OUT / 'scratch.db'}"   # never the website's database
    os.environ["PHOTO_LIBRARY_UPDATE"] = "0"
    sys.path.insert(0, str(BACKEND))
    os.chdir(BACKEND)
    import detector, main, websearch
    from fastapi import HTTPException
    if undebunked:
        _hide_fact_checkers(websearch)

    path = result_file(split, undebunked)
    done = {key: row for key, row in read_results(path).items() if row["answer"] != "error"}
    links = [row for row in load_links(split) if row["id"] not in done]
    if undebunked:
        links = [row for row in links if row["group"] == "fake_debunked"]
    links = links[:limit]
    saved = {row["url"]: row["saved"] for row in links}
    fetch = main.articles.fetch_article
    # fetch_kept itself calls fetch_article, with its own client: that call goes straight through.
    main.articles.fetch_article = lambda url, **how: fetch(url, **how) if how else fetch_kept(url, saved.get(url, ""))
    print(f"{len(done)} done before, {len(links)} to check", flush=True)
    detector.warm_up()

    def check(row):
        started = time.time()
        out = {"id": row["id"]}
        try:
            page, result = main.analyze_link(row["url"])
            plain = result["plain"]
            out.update(answer=ANSWERS[plain["tone"]], shown=plain["answer"], summary=plain["summary"],
                       title=page.title, domain=page.domain, **_evidence_used(result))
        except HTTPException as error:
            out.update(answer="unread", shown=str(error.detail))
        except Exception as error:   # one bad page must not stop the run; it is counted and shown
            out.update(answer="error", shown=f"{type(error).__name__}: {error}")
        out["seconds"] = round(time.time() - started, 1)
        return out

    with open(path, "a", encoding="utf-8") as handle, ThreadPoolExecutor(workers) as pool:
        for number, out in enumerate(pool.map(check, links), 1):
            handle.write(json.dumps(out, ensure_ascii=False) + "\n")
            handle.flush()
            if number % 10 == 0:
                print(f"{number}/{len(links)}", flush=True)


def scores(rows):
    """rows: (label, answer) pairs of links that could be read. "unsure" is never counted as right."""
    from evaluate import bootstrap_ci, macro_f1
    gold, answers = [g for g, _ in rows], [a for _, a in rows]
    decided = [(g, a) for g, a in rows if a != "unsure"]
    low, high = bootstrap_ci(gold, answers, ["real", "fake"], SEED)
    return {
        "links": len(rows),
        "accuracy": sum(g == a for g, a in rows) / len(rows),
        "macro_f1": macro_f1(gold, answers, ["real", "fake"]), "ci": (low, high),
        "decided": len(decided) / len(rows),
        "right_when_decided": sum(g == a for g, a in decided) / len(decided) if decided else 0.0,
    }


def site_interval(rows, resamples=2000):
    """95% interval of macro F1 when whole websites are drawn, not single links: links from one website
    are recognised (or missed) together, so they are not independent."""
    import random
    from evaluate import macro_f1

    sites = {"real": defaultdict(list), "fake": defaultdict(list)}
    for row, result in rows:
        sites[row["label"]][urlsplit(row["url"]).hostname].append((row["label"], result["answer"]))
    draw, values = random.Random(SEED), []
    for _ in range(resamples):
        pairs = [pair for groups in sites.values() if groups
                 for site in draw.choices(list(groups), k=len(groups)) for pair in groups[site]]
        values.append(macro_f1([gold for gold, _ in pairs], [answer for _, answer in pairs], ["real", "fake"]))
    values.sort()
    return values[int(0.025 * resamples)], values[int(0.975 * resamples) - 1]


def report(split, undebunked=False):
    sys.path.insert(0, str(BACKEND))
    results = read_results(result_file(split, undebunked))
    rows = [(row, results[row["id"]]) for row in load_links(split) if row["id"] in results]
    if not rows:
        sys.exit("No results yet: use `run` first.")
    groups = defaultdict(Counter)
    for row, result in rows:
        groups[row["group"]]["right" if result["answer"] == row["label"] else
                             "wrong" if result["answer"] in ("real", "fake") else result["answer"]] += 1
    print(f"## {split} links{' (fact-checkers hidden)' if undebunked else ''}\n")
    sites = defaultdict(set)
    for row, _ in rows:
        sites[row["group"]].add(urlsplit(row["url"]).hostname)
    print("| Group | Links | Websites | Right | Wrong | Can't tell / disputed | Not readable | Errors |\n|---|---|---|---|---|---|---|---|")
    for group, count in groups.items():
        print(f"| {group} | {sum(count.values())} | {len(sites[group])} | {count['right']} | {count['wrong']} | {count['unsure']} "
              f"| {count['unread']} | {count['error']} |")
    read = [(row, result) for row, result in rows if result["answer"] not in ("unread", "error")]
    easy = {"satire_listed"}   # recognised by their address alone, so also scored without them
    hard = [(row, result) for row, result in read if row["group"] not in easy]
    for name, chosen in (("All readable links", read), ("Without satire sites we recognise by name", hard)):
        if not chosen:
            continue
        s = scores([(row["label"], result["answer"]) for row, result in chosen])
        low, high = site_interval(chosen)
        print(f"\n**{name}** ({s['links']}): right {s['accuracy']:.1%}, macro F1 {s['macro_f1']:.3f} "
              f"(95% CI by link {s['ci'][0]:.3f}-{s['ci'][1]:.3f}, by website {low:.3f}-{high:.3f}), definite answer for {s['decided']:.1%}, "
              f"right when definite {s['right_when_decided']:.1%}")
    seconds = sorted(result["seconds"] for _, result in rows)
    print(f"\nTypical time {seconds[len(seconds) // 2]} s per link\n\n### Wrong answers\n")
    for row, result in rows:
        if result["answer"] in ("real", "fake") and result["answer"] != row["label"]:
            print(f"- {row['id']} ({row['group']}) should be {row['label']}, said \"{result['shown']}\": {result['title']}\n"
                  f"  {row['url']}\n  {result['summary']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("run", "report"))
    parser.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    parser.add_argument("--undebunked", action="store_true", help="fakes only, with every fact-check hidden")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.command == "run":
        run(args.split, args.undebunked, args.workers, args.limit)
    else:
        report(args.split, args.undebunked)
