"""Questions about how many people live somewhere, and answers whose numbers must come from the evidence."""
import pytest

import chat
import detector
import figures
import llm
import main

INDIA = ("Wikipedia: India", "https://en.wikipedia.org/wiki/India",
         ["India's population grew from 361 million in 1951 to approximately 1.464 billion in 2025.",
          "The Muslim population of India was 172 million in 2011.", "The population is expected to reach 1.6 billion in 2050."])
RECORD = {"label": "India", "url": "https://www.wikidata.org/wiki/Q668", "area": 3287593.0,
          "populations": [(1349217956, 2018), (1326093247, 2020)]}


@pytest.fixture
def no_model(monkeypatch):
    def ask(*_, **__):
        raise AssertionError("the language model must not be needed")
    monkeypatch.setattr(llm, "ask", ask)


@pytest.fixture
def india(monkeypatch):
    monkeypatch.setattr(detector.websearch, "country_figures", lambda name: RECORD if name == "India" else None)
    monkeypatch.setattr(detector.wikilocal, "get", lambda: object())
    monkeypatch.setattr(detector.websearch, "news_headlines", lambda *_, **__: [])
    monkeypatch.setattr(detector, "_opening_sentences", lambda title, size: ((title, INDIA[1]), INDIA[2]) if title == "India" else (None, []))
    monkeypatch.setattr(detector, "WEB_SEARCH", True)


def item(snippet, entailment=0.86, source="Wikidata: India", url=RECORD["url"]):
    scores = {"entailment": entailment, "neutral": 1 - entailment, "contradiction": 0.0}
    return {"source": source, "url": url, "snippet": snippet, "stance": detector._passage_stance(scores), "scores": scores, "_scores": scores}


@pytest.mark.parametrize("message", ["so what is the current population of india ?", "And what's India's population?", "ok, how many people live in india"])
def test_opening_words_do_not_hide_a_question(no_model, message):
    out = chat.understand(message)
    assert out["kind"] == "question" and figures.asked(out["statement"]) == ("population", "India")


def test_two_questions_are_answered_one_by_one(no_model):
    out = chat.understand("so what is the current population of india ?\nwhere it stands in asia level ?")
    assert out["kind"] == "several" and out["parts"] == ["so what is the current population of india ?", "where it stands in asia level ?"]
    turns = [{"role": "assistant", "text": "India had a population of about 1.464 billion in 2025."}]
    assert chat.understand(out["parts"][1], turns, True)["statement"] == "India is the most populous country in Asia."


@pytest.mark.parametrize("message", [
    "Did you know? The Earth orbits the Sun.", "The Earth is flat, right? tell me", "Is it true?\nThe Moon is made of cheese.",
    "What is this? https://example.com/news how is it so?", "How tall is the Eiffel Tower?"])
def test_other_messages_are_not_split(message):
    assert chat.questions_in(message) == []


def test_there_and_its_mean_the_country_just_talked_about():
    said = ["What is the population of Japan?", "Japan had a population of about 123 million in 2026."]
    assert figures.asked(figures.with_country("how many people live there?", said)) == ("population", "Japan")
    assert figures.asked(figures.with_country("what is its population density?", said)) == ("density", "Japan")
    unsure = ["The capital of Australia is Canberra."]
    assert figures.with_country("how many people live there?", unsure) == "how many people live there?"


def test_the_newest_population_of_the_whole_country_is_used():
    found = figures.populations("India", [INDIA])
    assert figures.newest(RECORD["populations"], found)[:2] == (1.464e9, 2025)
    # A figure that ordinary growth can't reach is about something else.
    odd = figures.Figure(1.2e8, 2025, "120 million", "", "", "")
    assert figures.newest(RECORD["populations"], [odd])[:2] == (1326093247, 2020)
    assert figures.newest([], found) is None


def test_density_is_worked_out_and_the_sum_is_shown(india, no_model):
    assert detector.figure_reply("how densely populated is india ?") == "India has about 445 people per square kilometre."
    claim = "India has about 445 people per square kilometre."
    out = detector._country_figures(claim, [item("The population of India is 1,326,093,247 (as of July 2020).")])
    assert [one["stance"] for one in out] == ["SUPPORTS", "SUPPORTS"] and "2020" not in str(out)
    told = detector._explain(claim, "SUPPORTS", [{**out[0], "snippet": INDIA[2][0]}], False)
    assert "1.464 billion people (2025) \u00f7 3,287,593" in told["why"] and told["worked_out"]
    text, written = chat.explain({"claims": [{"claim": claim, "explanation": told}], "reply": claim}, "Likely REAL", "real")
    assert text == told["why"] and not written


def test_a_total_never_confirms_a_rate(monkeypatch):
    monkeypatch.setattr(detector, "WEB_SEARCH", False)
    claim = "Kerala has about 860 people per square kilometre."
    total = item("The population of Kerala is 33,406,061.", source="Wikidata: Kerala")
    stated = item("Kerala has a density of 860 people per square kilometre.", source="Wikipedia: Kerala")
    out = detector._country_figures(claim, [total, stated])
    assert [one["stance"] for one in out] == ["NOT ENOUGH INFO", "SUPPORTS"]


@pytest.mark.parametrize("claim, holds", [
    ("India's population density is approximately 450 people per square kilometre.", True),
    ("India has 1,200 people per square mile.", True),
    ("India has 900 people per square kilometre.", False),
    ("The population of India is 1.46 billion", True),
    ("The population of India is 900 million", False),
    ("India has a population of 1.3 billion", None),
    ("India had a population of 1.3 billion in 2018", None)])
def test_claims_about_a_countrys_people(claim, holds):
    figure = figures.Figure(1.464e9, 2025, "1.464 billion", "", "", "")
    assert figures.judge(figures.claimed(claim), figure, 3287593.0) is holds


@pytest.mark.parametrize("answer, text, missing", [
    ("India has 450 people per square kilometre.", "The population of India is 1,326,093,247.", ["450"]),
    ("Everest is 8,849 m high.", "Mount Everest is 8,848.86 m high.", []),
    ("India has 1.46 billion people.", "approximately 1.464 billion in 2025", []),
    ("The heart has 4 chambers.", "The heart is divided into four chambers.", []),
    ("The Titanic sank in 1913.", "The Titanic sank on 15 April 1912.", ["1913"])])
def test_every_number_must_be_in_the_evidence(answer, text, missing):
    assert figures.unstated(answer, text) == missing


def test_a_guessed_number_the_evidence_lacks_is_not_shown(monkeypatch):
    evidence = [{"source": "Wikidata: Kerala", "url": "u", "snippet": "The population of Kerala is 33,406,061.", "stance": "SUPPORTS"}]
    monkeypatch.setattr(main, "analyze_text", lambda text: {"plain": {"answer": "Likely REAL", "tone": "real"}, "claims": [{"claim": text, "evidence": evidence}]})
    monkeypatch.setattr(main.detector, "question_passages", lambda *_: [])
    monkeypatch.setattr(main.detector, "figure_reply", lambda *_: "")
    monkeypatch.setattr(llm, "ask", lambda *_, **__: "UNKNOWN")
    out = main.answer_question("how dense is kerala?", "Kerala has 900 people per square kilometre.")
    assert out["plain"]["tone"] == "unclear" and "900" not in str(out)


def test_first_in_the_world_is_first_on_its_continent(monkeypatch):
    monkeypatch.setattr(detector, "_nli_scores", lambda premise, claim: {"entailment": 0.97 if "world" in claim else 0.5, "neutral": 0.03, "contradiction": 0.0})
    page = item("India is the world's most populous country.", 0.5, "Wikipedia: India")
    assert detector._first_in_the_world("India is the most populous country in Asia.", [page])[0]["stance"] == "SUPPORTS"
    assert detector._first_in_the_world("India is the most populous country in Europe.", [page]) == [page]


def test_an_old_unclear_fact_check_does_not_explain_the_answer():
    result = {"claims": [], "fact_checks": [{"name": "NewsMeter", "title": "India has not surpassed China", "verdict": "unclear"},
                                            {"name": "Reuters", "title": "Yes, India is first", "verdict": "true"}]}
    assert chat._quotes(result, "real") == [("Reuters", "Yes, India is first")]


@pytest.mark.parametrize("claim, rate", [
    ("Kerala has 860 people per square kilometre.", True), ("Prague Castle only brings in 5,000 people a year.", True),
    ("The heart beats 72 times per minute.", True), ("Uranium-235 was discovered by a person who was born in August.", False),
    ("The Boeing 767 is only a personal aircraft.", False), ("India won 3 matches in a year.", False)])
def test_what_counts_as_a_rate(claim, rate):
    assert figures.is_rate(claim) is rate


SAID = ["so what is the current population of india ?", "India had a population of about 1.464 billion in 2025.",
        "where it stands in asia level ?", "India is the most populous country in Asia."]


@pytest.mark.parametrize("message, full", [
    ("what about according to 2026 latest report ?", "what is the population of India in 2026?"),
    ("what about China?", "what is the population of China?"), ("and in 2015?", "what is the population of India in 2015?"),
    ("what about the density?", "what is the population density of India?"),
    ("what about cricket?", ""), ("What about the Taj Mahal in 2020?", ""), ("in which year was Gandhi born?", "")])
def test_a_follow_up_keeps_the_topic(message, full):
    assert figures.continued(message, SAID) == full


def test_a_follow_up_is_not_tied_to_an_old_topic():
    assert figures.continued("what about 2026?", [*SAID, "who wrote Hamlet?", "William Shakespeare was the author of Hamlet."]) == ""


def headline(text, published="2026-11-20"):
    return {"source": "News: The Times of India", "url": "n", "snippet": text, "_published": published}


@pytest.mark.parametrize("text, published, value", [
    ("UNFPA puts India's population at 1.47 billion in 2026, calls for investment", "2026-11-20", 1.47e9),
    ("1.48 Billion And Counting: Delhi Billboard Showing India's Population Goes Viral", "2026-11-11", None),
    ("India's population crosses 1.48 billion in 2026, says viral post", "2026-11-11", None),          # no official body
    ("Is India's population at 1.6 billion in 2026? UN report explained", "2026-11-11", None),
    ("India's Population To Hit 1.6 Billion In 2047: UN Report", "2026-06-10", None),                  # a forecast
    ("UN: China's population at 1.40 billion in 2026", "2026-06-10", None)])
def test_only_an_official_figure_in_the_news_counts(text, published, value):
    known = figures.Figure(1.464e9, 2025, "1.464 billion", "", "", "")
    found = figures.in_headlines("India", [headline(text, published)], known)
    assert (found.value if found else None) == value


def test_the_newest_report_answers_and_a_missing_year_is_said(india, no_model, monkeypatch):
    class Today(detector.date):
        @classmethod
        def today(cls):
            return cls(2026, 12, 30)
    monkeypatch.setattr(detector, "date", Today)
    monkeypatch.setattr(detector.websearch, "news_headlines", lambda *_, **__: [headline("UNFPA puts India's population at 1.47 billion in 2026")])
    assert detector.figure_reply("what is the population of India in 2026?") == "India had a population of about 1.47 billion in 2026."
    assert detector.figure_reply("what is the population of India in 2018?") == "India had a population of about 1,349,217,956 in 2018."
    assert detector.figure_reply("what is the population of India in 2030?") == ""
    monkeypatch.setattr(detector.websearch, "news_headlines", lambda *_, **__: [])
    evidence = [{"source": "Wikipedia: India", "url": "u", "stance": "SUPPORTS", "snippet": INDIA[2][0]}]
    monkeypatch.setattr(main, "analyze_text", lambda text, given=None: {
        "plain": {"answer": "Likely REAL", "tone": "real"}, "claims": [{"claim": text, "evidence": evidence}]})
    out = main.answer_question("what is the population of India in 2026?", "what is the population of India in 2026?")
    assert "1.464 billion in 2025" in out["reply"] and out["note"].startswith("We found no trusted figure for 2026 yet")


def test_other_topics_can_be_continued_too(monkeypatch):
    turns = [{"role": "user", "text": "How tall is Mount Everest?"}, {"role": "assistant", "text": "Mount Everest is 8,849 metres tall."}]
    replies = ["How tall is K2?", {"kind": "question", "statement": ""}, "K2 is 8,611 metres tall."]
    monkeypatch.setattr(llm, "ask", lambda *_, **__: replies.pop(0))
    out = chat.understand("what about K2?", turns, True)
    assert out["question"] == "How tall is K2?" and out["statement"] == "K2 is 8,611 metres tall."
    # A rewrite that drops what was asked, or brings in something new, is not used.
    for wrong in ("How tall is Mount Everest?", "How tall is K2 in Pakistan's Karakoram?", "UNKNOWN"):
        monkeypatch.setattr(llm, "ask", lambda *_, **__: wrong)
        assert chat._full_question("what about K2?", turns, "user: How tall is Mount Everest?") == ""


QUOTES = [("News: The Times of India", "UNFPA puts India's population at 1.47 billion in 2026"),
          ("Wikipedia: India", "India's population grew from 361 million in 1951 to approximately 1.464 billion in 2025."),
          ("Wikipedia: List of countries by population", "As of 2026, India and China both exceed 1.4 billion.")]


@pytest.mark.parametrize("text, right", [
    ("The Times of India reports 1.47 billion in 2026. Wikipedia states that as of 2026 it is 1.47 billion.", False),
    ("The Times of India reports 1.47 billion in 2026. Wikipedia (India) gives 1.464 billion in 2025.", True),
    ("Wikipedia (India) states 1.4 billion as of 2026.", False),        # that is the other page
    ("Wikipedia (India) gives 1.464 billion in 2025. It adds that it was 1.47 billion in 2026.", False),
    ("Two sources agree. The Times of India says 1.47 billion.", True)])
def test_a_number_is_credited_to_the_source_that_gives_it(text, right):
    assert chat._credits_right(text, QUOTES) is right


def test_an_explanation_with_a_false_credit_is_not_shown(monkeypatch):
    result = {"reply": "India had a population of about 1.47 billion in 2026.", "question": "what about 2026?",
              "plain": {"summary": "Trusted sources confirm this."}, "claims": [{"claim": "c", "label": "SUPPORTS", "evidence": [
                  {"source": source, "snippet": text, "stance": "SUPPORTS"} for source, text in QUOTES]}]}
    monkeypatch.setattr(llm, "ask", lambda *_, **__: "Wikipedia states that India's population is 1.47 billion in 2026.")
    assert chat.explain(result, "Likely REAL", "real") == ("Trusted sources confirm this.", False)
