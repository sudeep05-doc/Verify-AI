"""Third evidence step (Wikidata, Google News, Brave) with mocked responses only."""
import httpx
import pytest

import detector
import websearch

RSS = """<rss><channel>
<item><title>Keir Starmer meets Modi in Delhi - BBC</title><link>https://news.google.com/rss/articles/abc</link>
<pubDate>Tue, 15 Dec 2026 08:48:01 GMT</pubDate><source url="https://www.bbc.com">BBC</source></item>
<item><title>Shocking secret the PM hides - Random Blog</title><link>https://news.google.com/rss/articles/def</link>
<pubDate>Tue, 15 Dec 2026 09:00:00 GMT</pubDate><source url="https://random-blog.example">Random Blog</source></item>
</channel></rss>"""


def wikidata_response(params):
    action = params["action"]
    if action == "wbsearchentities":
        return {"search": [{"id": "Q145"}]}
    if params.get("props") == "labels":
        return {"entities": {"Q1": {"labels": {"en": {"value": "Keir Starmer"}}},
                             "Q2": {"labels": {"en": {"value": "London"}}},
                             "Q3": {"labels": {"en": {"value": "Prime Minister of the United Kingdom"}}}}}
    statement = lambda value, **extra: {"rank": "normal", "mainsnak": {"datavalue": {"value": value}}, **extra}
    return {"entities": {"Q145": {
        "labels": {"en": {"value": "United Kingdom"}},
        "claims": {
            "P6": [statement({"id": "Q9"}, qualifiers={"P582": [{}]}), statement({"id": "Q1"})],
            "P36": [statement({"id": "Q2"})],
            "P1082": [statement({"amount": "+67326569"}, qualifiers={
                "P585": [{"datavalue": {"value": {"time": "+2021-00-00T00:00:00Z", "precision": 9}}}]})],
        },
    }}}


@pytest.fixture(autouse=True)
def _fresh_caches(monkeypatch):
    for cached in (websearch._wikidata_entity_ids, websearch._wikidata_entities, websearch._wikidata_labels,
                   websearch._google_news, websearch._brave):
        cached.cache_clear()
    monkeypatch.setattr(websearch, "_wikidata", wikidata_response)
    monkeypatch.setattr(websearch, "_get", lambda url, **kw: httpx.Response(
        200, text=RSS, request=httpx.Request("GET", url)))
    yield


def test_trusted_domains():
    assert websearch.is_trusted("www.bbc.co.uk") and websearch.is_trusted("pib.gov.in")
    assert websearch.is_trusted("india.gov.in") and websearch.is_trusted("altnews.in")
    assert not websearch.is_trusted("random-blog.example") and not websearch.is_trusted("bbc.co.uk.evil.example")


def test_wikidata_facts_are_current_plain_sentences():
    item = websearch.wikidata_facts("UK")
    assert item["source"] == "Wikidata: United Kingdom"
    assert item["url"] == "https://www.wikidata.org/wiki/Q145"
    text = item["snippet"]
    assert "The head of government (such as the prime minister) of United Kingdom is Keir Starmer." in text
    assert "The capital of United Kingdom is London." in text
    assert "The population of United Kingdom is 67,326,569 (as of 2021)." in text
    assert "Q9" not in text  # the ended statement is left out


def test_news_keeps_only_trusted_outlets_and_strips_source_suffix():
    items = websearch.news_headlines("Keir Starmer Modi")
    assert [(i["source"], i["snippet"], i["_published"]) for i in items] == [
        ("News: BBC", "Keir Starmer meets Modi in Delhi", "2026-12-15")
    ]


def test_web_pages_need_a_brave_key(monkeypatch):
    monkeypatch.setattr(websearch, "BRAVE_API_KEY", "")
    assert websearch.web_pages("claim", "query", lambda *a: (0, "")) == []


def test_one_failing_source_does_not_drop_the_others(monkeypatch):
    def broken(name):
        raise httpx.ConnectError("down")
    monkeypatch.setattr(websearch, "wikidata_facts", broken)
    items, failed = websearch.evidence("Keir Starmer met Modi.", "Keir Starmer Modi", ["Keir Starmer"],
                                       lambda claim, title, text: (1, text))
    assert failed is True
    assert [item["source"] for item in items] == ["News: BBC"]
    assert all(item["_fresh"] for item in items)


def scores(entailment, contradiction):
    return {"entailment": entailment, "neutral": 1 - entailment - contradiction, "contradiction": contradiction}


def test_live_facts_outrank_old_wikipedia_for_changing_facts(monkeypatch):
    monkeypatch.setattr(detector, "WEB_SEARCH", True)
    old_copy = [{"source": "Wikipedia: Rishi Sunak", "url": "w", "snippet": "Sunak is Prime Minister.", "_primary": True}]
    live = [{"source": "Wikidata: United Kingdom", "url": "d", "snippet": "Head of government is Keir Starmer.",
             "_fresh": True}]
    monkeypatch.setattr(detector, "_retrieve_evidence", lambda claim: list(old_copy))
    monkeypatch.setattr(detector, "_reportedness_check", lambda *a: (None, []))
    monkeypatch.setattr(detector.websearch, "evidence", lambda *a: (list(live), False))
    monkeypatch.setattr(detector, "_nli_scores", lambda premise, hypothesis: (
        scores(0.95, 0.01) if "Sunak" in premise else scores(0.01, 0.95)))
    result = detector._check_claim("Rishi Sunak is the current Prime Minister of the United Kingdom.")
    assert result["label"] == "REFUTES"
    assert result["evidence"][0]["source"] == "Wikidata: United Kingdom"


def test_web_step_skipped_when_subject_article_decides(monkeypatch):
    monkeypatch.setattr(detector, "WEB_SEARCH", True)
    monkeypatch.setattr(detector.websearch, "evidence", lambda *a: pytest.fail("web searched"))
    evidence = [{"_scores": scores(0.95, 0.01), "_primary": True}]
    assert detector._with_web_evidence("Mars has two moons.", evidence) == (evidence, False)
