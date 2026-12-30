"""Simple questions of general knowledge: finding the sentence that says the answer, and refusing one that says less."""
import pytest

import chat
import detector
import main
import titles


class Local:
    """A tiny Wikipedia."""
    PAGES = {"Bengal tiger": "The Bengal tiger is a population of the tiger. The tiger is the national animal of Bangladesh and India.",
             "Tigers in India": "Tigers in India constituted most of the world's tigers. Its national parks protect the animal.",
             "Lion": "The lion is a large cat native to Africa and India."}

    def search(self, query, limit=3):
        return [(title, title, title) for title in self.PAGES]

    def page(self, page_id):
        return page_id, page_id, 1, self.PAGES[page_id]


@pytest.fixture
def local(monkeypatch):
    monkeypatch.setattr(detector.wikilocal, "get", lambda: Local())
    monkeypatch.setattr(detector, "_page_titled", lambda name: None)


def test_the_sentence_that_says_the_answer_is_found(local):
    question = "What is the national animal of India?"
    assert [row[2] for row in detector.answer_sentences(question, "The national animal of India is the tiger.")] == [
        "The tiger is the national animal of Bangladesh and India."]
    assert detector.answer_sentences(question, "The national animal of India is the lion.") == []
    assert detector.answer_sentences(question, question) == []


def test_what_speaks_against_an_answer_still_counts(monkeypatch):
    yes, no = {"entailment": 0.95, "neutral": 0.04, "contradiction": 0.01}, {"entailment": 0.01, "neutral": 0.06, "contradiction": 0.93}
    monkeypatch.setattr(detector, "_nli_batch", lambda premises, claim: [dict(yes) for _ in premises])
    against = detector._fact_item(("India", "u"), "The national animal of India is the elephant.", dict(no))
    token = detector._GIVEN.set((None, ((2.0, ("Bengal tiger", "u"), "The tiger is the national animal of India.", None),)))
    try:
        assert [item["stance"] for item in detector._with_given("The national animal of India is the tiger.", [against])] == ["SUPPORTS", "REFUTES"]
    finally:
        detector._GIVEN.reset(token)


@pytest.mark.parametrize("answer, evidence, narrower", [
    ("The largest desert in the world is the Sahara Desert.", "The Sahara is the world's largest hot desert.", True),
    ("The largest desert in the world is the Sahara Desert.", "It is the largest hot, non-polar desert.", True),
    ("The Sahara Desert is the largest desert.", "It is the largest hot desert in the world and the third-largest desert overall.", True),
    ("The largest hot desert is the Sahara.", "The Sahara is the world's largest hot desert.", False),
    ("The largest ocean is the Pacific.", "The Pacific is the largest and deepest ocean.", False),
    ("Antarctica is the largest desert.", "Antarctica is the largest desert.", False),
    ("K2 is the second highest mountain.", "K2 is the second-highest mountain on Earth.", False),
    ("Canberra is the capital of Australia.", "Canberra is the capital.", False)])
def test_a_title_with_a_limit_is_not_the_whole_title(answer, evidence, narrower):
    assert titles.limited(answer, evidence) is narrower


def test_an_answer_confirmed_only_with_a_limit_is_not_given():
    result = {"plain": {"answer": "Likely REAL", "tone": "real"}, "claims": [{"evidence": [
        {"stance": "SUPPORTS", "snippet": "The Sahara is the world's largest hot desert."}]}]}
    question = "Which is the largest desert in the world?"
    assert not main._confirms(result, question, "The largest desert in the world is the Sahara Desert.")


@pytest.mark.parametrize("question, asks", [("In which city is the Eiffel Tower?", True), ("From which country does sushi come?", True),
                                            ("In 1947 India became independent.", False), ("Which planet has rings?", True)])
def test_a_question_may_open_with_a_small_word(question, asks):
    assert bool(chat._WH.match(question)) is asks


@pytest.mark.parametrize("question, kind", [("What is gravity?", "question"), ("What does WWW stand for?", "question"),
                                            ("What is the best phone?", "say"), ("What is your name?", "say"), ("Which phone should I buy?", "say")])
def test_a_plain_question_is_not_small_talk(monkeypatch, question, kind):
    replies = [{"kind": "smalltalk", "statement": ""}, "Gravity is the force that attracts objects; WWW stands for World Wide Web."]
    monkeypatch.setattr(chat.llm, "ask", lambda *_, **__: replies.pop(0))
    assert chat.understand(question)["kind"] == kind
