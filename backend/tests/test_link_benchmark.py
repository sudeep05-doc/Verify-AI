"""The labelled link test: its list is well formed and its scoring is honest about "can't tell"."""
import csv
import importlib.util
from collections import defaultdict
from pathlib import Path

import article
import websearch

FOLDER = Path(__file__).resolve().parent.parent / "link_benchmark"
spec = importlib.util.spec_from_file_location("link_benchmark_run", FOLDER / "run.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def rows():
    with open(FOLDER / "links.csv", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_links_are_unique_and_labelled():
    links = rows()
    assert len({row["id"] for row in links}) == len({row["url"] for row in links}) == len(links)
    assert {row["label"] for row in links} == {"real", "fake"}
    assert {row["split"] for row in links} == {"dev", "test"}
    assert all(row["why"] for row in links)
    assert all(row["why"].startswith("https://leadstories.com/") for row in links if row["group"] == "fake_debunked")


def test_no_website_is_in_both_halves():
    splits = defaultdict(set)
    for row in rows():
        splits[websearch.site_key(websearch.domain_of(row["url"]))].add(row["split"])
    assert not [site for site, found in splits.items() if len(found) > 1]


def test_groups_match_the_lists_in_the_code():
    for row in rows():
        domain = websearch.domain_of(row["url"])
        if row["group"] == "satire_listed":
            assert article._matches(domain, article.SATIRE_DOMAINS), row["url"]
        if row["group"] in ("satire_unlisted", "hoax_sites", "real_unlisted"):
            assert not article._matches(domain, article.SATIRE_DOMAINS) and not websearch.is_trusted(domain), row["url"]
        if row["group"] == "real_listed":
            assert websearch.is_trusted(domain), row["url"]


def test_cant_tell_is_never_counted_as_right():
    score = bench.scores([("real", "real"), ("real", "unsure"), ("fake", "fake"), ("fake", "real")])
    assert score["accuracy"] == 0.5
    assert score["decided"] == 0.75
    assert abs(score["right_when_decided"] - 2 / 3) < 1e-9


def test_hiding_fact_checkers_keeps_other_news():
    class Search:
        _is_fact_check = staticmethod(websearch._is_fact_check)

        @staticmethod
        def _google_news(query, bucket):
            return (("Fact Check: no, it did not", "a", "leadstories.com", "Lead Stories", ""),
                    ("Mayor opens bridge", "b", "bbc.com", "BBC", ""))

    bench._hide_fact_checkers(Search)
    assert [item[2] for item in Search._google_news("q", 0)] == ["bbc.com"]
