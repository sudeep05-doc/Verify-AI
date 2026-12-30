"""Typed claims such as "The Sahara is the largest desert in the world": a limited title or a lower place is no support."""
import pytest

import detector
import titles

SAHARA = ["The Sahara is a desert spanning North Africa.",
          "With an area of 9200000 km2, it is the largest hot desert in the world and the third-largest desert overall, "
          "smaller only than the deserts of Antarctica and the northern Arctic."]
K2 = ["K2, at 8611 metres above sea level, is the second-highest mountain on Earth, after Mount Everest at 8849 metres.",
      "Of the five highest mountains in the world, K2 has long been the deadliest."]
CANADA = ["Its provinces extend northward into the Arctic Ocean, making it the second-largest country by total area, with the longest coastline."]


@pytest.mark.parametrize("claim, sentences, found", [
    ("The Sahara Desert is the largest desert in the world.", SAHARA, True),
    ("K2 is the highest mountain in the world.", K2, True),
    ("Canada is the largest country in the world.", CANADA, True),
    ("Canada is the largest country.", CANADA, True),
    ("K2 is the second highest mountain in the world.", K2, False),
    ("K2 is not the highest mountain in the world.", K2, False),
    ("K2 is the highest mountain in Pakistan.", K2, False),                      # a smaller scope: nothing said about it
    ("The Sahara is the smallest desert in the world.", SAHARA, False),
    ("Everest is the highest mountain in the world.", ["Mount Everest is the highest mountain in the world."], False),
    ("Asia is the largest continent.", ["Asia is the largest continent.", "It has the second-largest country in the world."], False)])
def test_a_lower_place_speaks_against_the_claim(claim, sentences, found):
    assert bool(titles.lower_place(claim, sentences)) is found


def test_the_quoted_sentence_is_wikipedias_own():
    assert titles.lower_place("Canada is the largest country in the world.", CANADA) == CANADA[0]


def test_the_article_may_leave_out_the_kind():
    assert titles.subjects("The Sahara Desert is the largest desert in the world.") == ["Sahara Desert", "Sahara"]
    assert titles.subjects("The Sahara is the largest hot desert in the world.") == []


def scored(text, entailment):
    return detector._fact_item(("Sahara", "u"), text, {"entailment": entailment, "neutral": 1 - entailment, "contradiction": 0.0})


def test_a_typed_claim_is_refuted_and_true_ones_are_left_alone(monkeypatch):
    monkeypatch.setattr(detector.wikilocal, "get", lambda: object())
    monkeypatch.setattr(detector, "_opening_sentences", lambda name, count=15: (("Sahara", "u"), SAHARA) if name == "Sahara" else (None, []))
    support = [scored("The Sahara is the world's largest hot desert.", 0.99)]
    out = detector._titled_right("The Sahara Desert is the largest desert in the world.", support)
    assert [item["stance"] for item in out] == ["REFUTES", "NOT ENOUGH INFO"] and out[0]["snippet"] == SAHARA[1]
    for claim in ("The Sahara is the largest hot desert in the world.", "The Sahara is a desert in Africa."):
        assert detector._titled_right(claim, support) == support


def test_support_for_a_smaller_title_is_dropped_without_an_article(monkeypatch):
    monkeypatch.setattr(detector.wikilocal, "get", lambda: None)
    support = [scored("The elephant is the largest land animal.", 0.99)]
    assert detector._titled_right("The elephant is the largest animal in the world.", support)[0]["stance"] == "NOT ENOUGH INFO"
    assert detector._titled_right("The elephant is the largest land animal.", support) == support
