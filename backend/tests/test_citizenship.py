"""Citizenship claims, decided by the countries on record and never by the language models."""
import pytest

import citizenship
import detector
import websearch

MUSK = ("Elon Musk", "https://www.wikidata.org/wiki/Q317521", [("South Africa", False), ("Canada", False), ("United States", False)])
NEUTRAL = {"entailment": 0.05, "neutral": 0.9, "contradiction": 0.05}


def judged(claim, *held):
    asked = citizenship.claimed(claim)
    answer = citizenship.judge(asked, [country if isinstance(country, tuple) else (country, False) for country in held])
    return answer and answer.holds


@pytest.mark.parametrize("claim, subject", [
    ("Elon Musk is an European Citizen", "Elon Musk"),      # as a visitor typed it
    ("Elon Musk is a citizen of the U.S.", "Elon Musk"),
    ("Rishi Sunak holds British nationality.", "Rishi Sunak"),
    ("Shakira's nationality is Colombian", "Shakira"),
    ("He is an Indian citizen", None),
    ("India is an Asian country", None),
    ("Elon Musk is an American businessman", None),
    ("Paris is in France", None),
])
def test_reads_only_citizenship_claims(claim, subject):
    asked = citizenship.claimed(claim)
    assert (asked and asked.subject) == subject


def test_compares_with_the_countries_on_record():
    held = ["South Africa", "Canada", "United States"]
    assert judged("Elon Musk is an European Citizen", *held) is False
    assert judged("Elon Musk is an African citizen", *held) is True
    assert judged("Elon Musk is a Canadian citizen", *held) is True
    assert judged("Elon Musk is not a citizen of the UK", *held) is True
    assert judged("Elon Musk holds no Canadian citizenship", *held) is False


def test_reason_reads_well_for_one_or_two_countries():
    asked = citizenship.claimed("Roger Federer is an Asian citizen")
    assert citizenship.judge(asked, [("Switzerland", False), ("South Africa", False)]).because.endswith("neither of which is in Asia")
    assert citizenship.judge(asked, [("Switzerland", False)]).because == "is a citizen of Switzerland, which is not in Asia"


def test_leaves_doubtful_records_undecided():
    assert judged("Sundar Pichai is an Indian citizen", "United States", "India") is None     # India allows only one
    assert judged("Rishi Sunak is a European citizen", "United Kingdom") is None              # not of the Union
    assert judged("Franz Example is a German citizen", "Austria-Hungary", "France") is None   # a state we cannot place
    assert judged("Franz Example is a German citizen", ("Germany", True), "France") is None   # given up at some point
    assert judged("Franz Example was a German citizen", ("Germany", True), "France") is True
    assert judged("Nobody Known is a German citizen") is None


def _run(monkeypatch, claim, record=MUSK, article=(), scores=NEUTRAL):
    monkeypatch.setattr(detector, "WEB_SEARCH", True)
    monkeypatch.setattr(websearch, "citizenships", lambda name: record)
    monkeypatch.setattr(detector.wikilocal, "get", lambda: object())
    monkeypatch.setattr(detector, "_opening_sentences", lambda name, count=15: ((name, "https://w/x"), list(article)))
    item = {"source": "Wikipedia: Elon Musk", "url": "https://en.wikipedia.org/wiki/Elon_Musk", "snippet": "Musk ...",
            "stance": detector._passage_stance(scores), "scores": dict(scores), "_scores": dict(scores), "_primary": True}
    evidence = detector._citizenship(claim, [item])
    label = detector._aggregate_stance([one["_scores"] for one in evidence])[0]
    return label, evidence


def test_european_citizen_is_refuted_with_the_reason(monkeypatch):
    label, evidence = _run(monkeypatch, "Elon Musk is an European Citizen", article=["Musk became a U.S. citizen in 2002."])
    assert label == "REFUTES"
    assert evidence[0]["snippet"] == ("Elon Musk is a citizen of South Africa, Canada and the United States, "
                                      "none of which is in Europe.")


def test_article_that_hints_otherwise_stops_a_no(monkeypatch):
    label, _ = _run(monkeypatch, "Elon Musk is a French citizen", article=["Later he was granted French citizenship."])
    assert label == "NOT ENOUGH INFO"
    # "is British" can also mean where the family comes from
    label, _ = _run(monkeypatch, "Elon Musk is British", article=["He is a businessman.", "x", "He has British ancestry."])
    assert label == "NOT ENOUGH INFO"


def test_namesake_or_missing_record_changes_nothing(monkeypatch):
    assert _run(monkeypatch, "Elon Musk is a French citizen", record=None)[0] == "NOT ENOUGH INFO"
    other = ("Kimbal Musk", MUSK[1], MUSK[2])
    assert _run(monkeypatch, "Elon Musk is a French citizen", record=other)[0] == "NOT ENOUGH INFO"


def test_record_outweighs_a_passage_the_model_misread(monkeypatch):
    misread = {"entailment": 0.9, "neutral": 0.05, "contradiction": 0.05}
    assert _run(monkeypatch, "Elon Musk is a French citizen", scores=misread)[0] == "REFUTES"
