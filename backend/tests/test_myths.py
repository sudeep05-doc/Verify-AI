"""Popular myths: Wikipedia's lists of misconceptions, pages that quote a myth, and odd headlines."""
import pytest

import detector
from tests.test_one_answer import models, scores, silent, verdict

LIST = ("List of common misconceptions about science, technology, and mathematics", "https://en.wikipedia.org/wiki/List")
CORRECTIONS = ["Lightning can, and often does, strike the same place twice.",
               "The Great Wall of China is not the only human-made object visible from the Moon."]


@pytest.fixture
def lists(monkeypatch):
    monkeypatch.setattr(detector.wikilocal, "get", lambda: object())
    monkeypatch.setattr(detector, "_corrections", lambda: [
        (sentence, {detector._stem(word) for word in detector._content_words(sentence)}, LIST) for sentence in CORRECTIONS])


def news(text, outlet="Hindustan Times", entailment=0.92):
    return dict(silent("x", entailment=entailment), source=f"News: {outlet}", snippet=text, _primary=False)


def test_a_correction_settles_the_myth_over_a_passage_that_seems_to_agree(lists, monkeypatch):
    models(monkeypatch, {"Lightning can": scores(contradiction=0.99)})
    found = detector._known_myth("Lightning never strikes the same place twice.", [silent("Lightning", entailment=0.8)])
    assert verdict(found) == "REFUTES" and found[0]["snippet"] == CORRECTIONS[0]


def test_both_models_must_be_nearly_certain(lists, monkeypatch):
    models(monkeypatch, {"Lightning can": scores(contradiction=0.99)}, {"Lightning can": scores(contradiction=0.9)})
    evidence = [silent("Lightning")]
    assert detector._known_myth("Lightning never strikes the same place twice.", evidence) == evidence


def test_the_lists_never_confirm_a_claim(lists, monkeypatch):
    models(monkeypatch, {"Great Wall": scores(0.97)})
    evidence = [silent("Great Wall of China")]
    assert detector._known_myth("The Great Wall of China is visible from the Moon.", evidence) == evidence


def test_a_claim_that_shares_few_words_is_not_even_looked_at(lists, monkeypatch):
    def never(*_):
        raise AssertionError("no model should run")
    monkeypatch.setattr(detector, "_nli_batch", never)
    evidence = [silent("Marco Polo")]
    assert detector._known_myth("Marco Polo was born in Venice.", evidence) == evidence


def test_a_page_about_a_myth_quotes_it_and_does_not_support_it(lists, monkeypatch):
    models(monkeypatch, {})
    page = silent("Ten-percent-of-the-brain myth", entailment=0.96)
    assert verdict(detector._known_myth("Humans use only 10 percent of their brains.", [page])) == "NOT ENOUGH INFO"
    assert verdict(detector._known_myth("The ten percent of the brain idea is a myth.", [page])) == "SUPPORTS"


def test_one_odd_headline_does_not_make_a_general_fact(lists, monkeypatch):
    monkeypatch.setattr(detector, "_kind_of_thing", lambda claim: "sky" in claim)
    odd = news("Sky turns green in South Dakota")
    assert verdict(detector._without_odd_headlines("The sky is green.", [odd])) == "NOT ENOUGH INFO"
    assert verdict(detector._without_odd_headlines("Green lights appeared over Sioux Falls.", [odd])) == "SUPPORTS"


def test_a_fact_checkers_headline_names_what_it_debunks(lists, monkeypatch):
    monkeypatch.setattr(detector, "_kind_of_thing", lambda claim: False)
    item = news("Image of Modi with a sword was digitally altered", outlet="AFP Fact Check")
    assert verdict(detector._without_odd_headlines("Modi posed with a sword.", [item])) == "NOT ENOUGH INFO"


@pytest.mark.parametrize("claim, expected", [
    ("Lemons are sweet.", True), ("The sky is green.", True), ("India has 28 states.", False),
    ("Lemons are sold in Kolkata.", False), ("The sky turned green in 2022.", False), ("Zorblats are sweet.", False),
])
def test_kinds_of_things_are_told_from_names(monkeypatch, claim, expected):
    pages = {"lemon": "The lemon is a tree. Ripe lemons are yellow.", "sky": "Seen from the ground, the sky is blue by day.",
             "india": "India is a country in South Asia."}
    monkeypatch.setattr(detector, "_opening_sentences", lambda name, count=15: ((name, "u"), pages[name].split(". ")) if name in pages else (None, []))
    assert detector._kind_of_thing(claim) is expected


def test_a_denial_needs_more_in_common_with_a_correction(lists, monkeypatch):
    models(monkeypatch, {"": scores(contradiction=0.99)})
    evidence = [silent("Great Wall")]
    assert detector._known_myth("China is not visible.", evidence) == evidence
