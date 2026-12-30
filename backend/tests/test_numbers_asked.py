"""Questions that ask for a number, and the sentences that give that very number."""
import pytest

import chat
import detector
import main
import numbers_asked as numbers


def words(text):
    return {detector._stem(word) for word in detector._content_words(text)}


def found(question, *pages):
    asked = numbers.parse(question)
    return asked, numbers.answers(asked, [((title, "url"), title, sentences) for title, sentences in pages], words)


def values(question, *pages, drafted=""):
    asked, rows = found(question, *pages)
    return [row[3] for row in numbers.agreed(asked, rows, drafted)]


@pytest.mark.parametrize("question, kind, thing, subject", [
    ("How many bones are in the human body?", "count", "bones", "human body"),
    ("how many states are there in India ?", "count", "states", "India"),
    ("How many legs does a spider have?", "count", "legs", "spider"),
    ("how deep is the Mariana Trench", "measure", "deep", "Mariana Trench"),
    ("What is the boiling point of water?", "value", "boiling point", "water")])
def test_what_a_question_asks(question, kind, thing, subject):
    assert numbers.parse(question)[:3] == (kind, thing, subject)


@pytest.mark.parametrize("question", ["Who wrote Hamlet?", "When did the Titanic sink?", "How are you?", "Is the Earth flat?"])
def test_other_questions_are_left_alone(question):
    assert numbers.parse(question) is None and detector.number_sentences(question) == (None, [])


def test_a_length_is_not_a_depth():
    trench = ("Mariana Trench", ["The Mariana Trench is the deepest trench on Earth, about 200 km east of the Mariana Islands.",
                                 "It measures about 2550 km in length.", "It reported a maximum depth of 10924 m.",
                                 "The vessel reached the bottom of the Mariana Trench at a depth of 10909 m."])
    assert sorted(values("How deep is the Mariana Trench?", trench)) == [10909, 10924]


def test_part_of_the_things_is_not_all_of_them():
    page = ("Solar System", ["The Solar System has eight planets.", "These four planets are part of the inner Solar System.",
                             "The four giant planets of the Solar System have rings.", "The Solar System once had nine planets."])
    assert values("How many planets are in the solar system?", page) == [8]


def test_bones_at_birth_are_not_the_answer():
    pages = [("Human skeleton", ["It is composed of around 270 bones at birth \u2013 this total decreases to around 206 bones by adulthood."]),
             ("Human musculoskeletal system", ["Humans are born with over 300 bones.", "As a result, an average adult skeleton consists of 206 bones."])]
    assert values("How many bones are in the human body?", *pages) == [206, 206]


JUPITER = ("Moons of Jupiter", ["There are 115 known moons of the planet Jupiter As of 2026.", "Jupiter has at least 115 moons.",
                                "In July 2018 there were 79 known moons of Jupiter.", "The four largest moons of Jupiter were seen in 1610."])


def test_an_old_count_is_outdated():
    asked, rows = found("How many moons does Jupiter have?", JUPITER)
    assert [row[3] for row in numbers.agreed(asked, rows)] == [115, 115]
    assert numbers.contradicted(asked, rows, "Jupiter has 79 moons.")
    assert not numbers.contradicted(asked, rows, "Jupiter has 115 moons.")


def test_a_right_answer_said_in_another_way_is_kept():
    page = ("Human genome", ["Humans have two sets of 23 chromosomes.", "Human cells have 46 chromosomes."])
    asked, rows = found("How many chromosomes do humans have?", page)
    assert not numbers.contradicted(asked, rows, "Humans have 46 chromosomes.")


def test_numbers_that_disagree_give_no_answer_unless_the_model_knew_one():
    page = ("Football", ["A football team usually has 18 players.", "Some football teams have seven players.", "A football team has 11 players."])
    question = "How many players are in a football team?"
    assert values(question, page) == [] and values(question, page, drafted="There are 11 players in a football team.") == [11]


def test_units_are_compared():
    asked = numbers.parse("How deep is the Mariana Trench?")
    group = [(4.4, ("Mariana Trench", "u"), "It has a depth of 11034 m.", 11034.0)]
    assert numbers.says(asked, "It is 11,034 feet deep.", group) is False
    assert numbers.says(asked, "It is 36,201 feet deep.", group) and numbers.says(asked, "It is in the Pacific.", group) is None


def test_the_answer_is_checked_with_the_sentences_that_give_it(monkeypatch):
    yes, no = {"entailment": 0.95, "neutral": 0.04, "contradiction": 0.01}, {"entailment": 0.01, "neutral": 0.06, "contradiction": 0.93}
    monkeypatch.setattr(detector, "_nli_batch", lambda premises, claim: [dict(yes) for _ in premises])
    asked, rows = found("How many chambers does the human heart have?", ("Heart", ["The human heart has four chambers."]))
    item = lambda text: {**detector._fact_item(("Atrium (heart)", "a"), text, dict(no)), "_primary": False}
    token = detector._GIVEN.set((asked, tuple(rows)))
    try:
        out = detector._with_given("The human heart has four chambers.", [item("The atrium is one of the two upper heart parts.")])
        assert [one["stance"] for one in out] == ["SUPPORTS", "NOT ENOUGH INFO"]
        # A sentence that gives another number still counts against an answer, and a wrong answer gets no help.
        assert detector._with_given("The human heart has four chambers.", [item("The heart has three chambers.")])[1]["stance"] == "REFUTES"
        assert len(detector._with_given("The human heart has five chambers.", [item("The heart has four chambers.")])) == 1
    finally:
        detector._GIVEN.reset(token)


def test_a_confirmed_but_outdated_number_is_replaced(monkeypatch):
    asked, rows = found("How many moons does Jupiter have?", JUPITER)
    monkeypatch.setattr(detector, "number_sentences", lambda question, drafted="", every=False: (
        asked, rows if every else numbers.agreed(asked, rows, drafted)))
    monkeypatch.setattr(main, "analyze_text", lambda text, given=None: {"plain": {"answer": "Likely REAL", "tone": "real"}, "claims": [
        {"claim": text, "evidence": [{"source": "Wikipedia: Moons of Jupiter", "url": "u", "stance": "SUPPORTS", "snippet": " ".join(JUPITER[1])}]}]})
    monkeypatch.setattr(chat, "read_answer", lambda *_: "Jupiter has 115 moons.")
    assert main.answer_question("How many moons does Jupiter have?", "Jupiter has 79 moons.")["reply"] == "Jupiter has 115 moons."
    # Without a newer number to give, the old one isn't shown either.
    monkeypatch.setattr(chat, "read_answer", lambda *_: "")
    out = main.answer_question("How many moons does Jupiter have?", "Jupiter has 79 moons.")
    assert out["plain"]["answer"] == "Can't tell" and not out.get("reply")


def test_a_very_short_name_is_still_a_name(monkeypatch):
    class Local:
        page = lambda self, page_id: ("K2", "u", 1, "K2, also known as Mount Godwin-Austen, at 8611 metres above sea level, is the second-highest mountain.")
        search = lambda self, *_, **__: []
        _doc_count = lambda self, term: 1
    monkeypatch.setattr(detector.wikilocal, "get", lambda: Local())
    monkeypatch.setattr(detector, "_page_titled", lambda name: ("K2", "u", 1) if name == "K2" else None)
    assert [row[3] for row in detector.number_sentences("How tall is K2?", every=True)[1]] == [8611]
