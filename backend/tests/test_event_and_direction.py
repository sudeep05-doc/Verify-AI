"""Right words, wrong meaning: another event's year, a reversed statement, a headline that only asks."""
import pytest

import detector
import wikilocal

YES = {"entailment": 0.85, "neutral": 0.1, "contradiction": 0.05}


@pytest.mark.parametrize("claim, premise, kept", [
    ("The Titanic was launched in 1912.", "The sinking of the RMS Titanic on April 14, 1912 led to an inquiry.", False),
    ("The Titanic was launched in 1912.", "The Titanic sank in April 1912. A report followed on 28 May 1912.", False),
    ("The Titanic was launched in 1911.", "Titanic was launched on 31 May 1911 and sank in 1912.", True),
    ("The Titanic sank in 1912.", "The sinking of the RMS Titanic on April 14, 1912 led to an inquiry.", True),
    ("The Eiffel Tower was built in 1889.", "The tower, completed in 1889, was designed by an engineer.", True),
    ("The bridge was built in 1889.", "The bridge dates from 1889.", True),          # no other event named
    ("Einstein was born in 1879.", "Albert Einstein (14 March 1879 \u2013 18 April 1955) was a physicist.", True),
    ("The club was founded in 1990.", "The club won the cup.", True),                # no year given: not this rule
])
def test_the_year_must_belong_to_the_same_event(claim, premise, kept):
    scores = detector._event_checked_scores(premise, claim, dict(YES))
    assert (scores["entailment"] >= detector.STRONG_STANCE) is kept


@pytest.mark.parametrize("claim, swapped", [
    ("The Earth orbits the Moon.", "the Moon orbits The Earth."),
    ("The Sun is larger than the Earth.", "the Earth is larger than The Sun."),
    ("The Moon does not orbit Mars.", None),
    ("A near-Earth object is one whose orbit brings it into proximity with Earth.", None),
    ("Everest is taller than 8000 metres.", None),
    ("India defeated Australia in 2011.", None),     # they may have beaten each other, in different matches
])
def test_relations_that_hold_one_way_only(claim, swapped):
    assert detector._swapped_claim(claim) == swapped


@pytest.mark.parametrize("headline, supports", [
    ("The moon is made of cheese? Ridiculous! - video", False),
    ("Is the moon made of cheese?", False),
    ("The moon is made of cheese, scientists say", True),
    ("How Do We Know The Moon Is Made Of Cheese?", True),
])
def test_a_headline_that_asks_does_not_confirm(headline, supports):
    item = {"source": "News: X", "snippet": headline, "_scores": dict(YES), "scores": dict(YES), "stance": "SUPPORTS"}
    assert (detector._limit_headline_refutation("The moon is made of cheese.", item)["stance"] == "SUPPORTS") is supports


def test_start_of_building_is_not_the_year_it_was_built():
    item = {"source": "Wikidata: Eiffel Tower", "snippet":
            "Eiffel Tower is in the country France. Eiffel Tower was founded or created on 28 January 1887."}
    assert "1887" not in detector._matching_measures("The Eiffel Tower was built in 1889.", item)["snippet"]
    assert "1887" in detector._matching_measures("The Eiffel Tower was founded in 1887.", item)["snippet"]


def test_dated_event_in_small_letters_is_written_as_a_name(monkeypatch):
    titles = {"1983 cricket world cup": "1983 Cricket World Cup"}
    local = type("Local", (), {"title_of": lambda self, name: titles.get(name.casefold(), "")})()
    monkeypatch.setattr(wikilocal, "get", lambda: local)
    assert detector._capitalized_event("India won the 1983 cricket world cup.") == "India won the 1983 Cricket World Cup."
    assert detector._capitalized_event("In 2011 the company was sold.") == "In 2011 the company was sold."


@pytest.mark.parametrize("claim, denied", [
    ("The Eiffel Tower was built in 1889.", False), ("The Eiffel Tower was built in 1875.", True),
    ("The Eiffel Tower was not built in 1889.", True)])
def test_the_last_year_of_building_is_not_a_contradiction(claim, denied):
    scores = detector._event_checked_scores("The company designed and built the tower from 1887 to 1889.", claim,
                                            {"entailment": 0.06, "neutral": 0.23, "contradiction": 0.71})
    assert (scores["contradiction"] >= detector.BLOCKING_STANCE) is denied


@pytest.mark.parametrize("claim, premise, kept", [
    ("Mumbai is the capital of India.", "Mumbai is known as the financial and commercial capital of India.", False),
    ("Mumbai is the capital of India.", "Mumbai is the capital city of the Indian state of Maharashtra and the financial capital of India.", False),
    ("Paris is the capital of France.", "Paris is the capital and largest city of France.", True),
    ("Paris is the capital of France.", "Paris is the capital and most populous city of France, and a fashion capital.", True),
    ("Mumbai is the capital of Maharashtra.", "Mumbai, the financial capital of India, is the capital city of Maharashtra.", True),
    ("Mumbai is the financial capital of India.", "Mumbai is known as the financial and commercial capital of India.", True),
    ("Canberra is the capital of Australia.", "Canberra is the nation's capital.", True)])
def test_a_financial_capital_is_not_the_capital(claim, premise, kept):
    assert (detector._capital_checked_scores(premise, claim, dict(YES))["entailment"] >= detector.STRONG_STANCE) is kept


def test_the_same_figure_counts_beside_other_figures():
    import quantities
    claim = "Mount Everest is 29,032 feet high."
    found = quantities.compare(claim, "Its height was measured as 8,848.86 m; nearby Lhotse is 8516 m and Khumbutse 6636 m.", "Mount Everest")
    scores = detector._amount_checked_scores({"entailment": 0.1, "neutral": 0.8, "contradiction": 0.1}, found, True)
    assert scores["entailment"] >= detector.STRONG_STANCE


@pytest.mark.parametrize("claim, name", [
    ("The first president of India was Rajendra Prasad.", "Rajendra Prasad"),
    ("The longest river in India is the Ganges.", "Ganges"),
    ("The tower in Paris is tall.", None)])
def test_the_page_about_the_answer_is_read_too(monkeypatch, claim, name):
    monkeypatch.setattr(detector, "_page_titled", lambda title: title)
    assert detector._answer_page(claim) == name


def item(source, snippet, **scores):
    scores = {"entailment": 0.0, "neutral": 0.0, "contradiction": 0.0, **scores}
    return {"source": source, "snippet": snippet, "_scores": scores, "scores": scores, "stance": detector._passage_stance(scores)}


@pytest.mark.parametrize("claim, source, fact, refutes", [
    ("Germany won the 2014 FIFA World Cup.", "Wikidata: FIFA", "An official language of FIFA is English.", False),
    ("Sydney is the capital of Australia.", "Wikidata: Australia", "The capital of Australia is Canberra.", True),
    ("Sachin Tendulkar was born in Delhi.", "Wikidata: Sachin Tendulkar", "Sachin Tendulkar was born in Mumbai.", True),
    ("The Eiffel Tower is in Rome.", "Wikidata: Eiffel Tower", "Eiffel Tower is in the country France.", True)])
def test_facts_contradict_only_the_same_property(claim, source, fact, refutes):
    assert (detector._limit_fact_refutation(claim, item(source, fact, contradiction=0.95))["stance"] == "REFUTES") is refutes


@pytest.mark.parametrize("claim, article, label", [
    ("The first president of India was Rajendra Prasad.", 0.98, "SUPPORTS"),
    ("The first president of India was Rajendra Prasad.", 0.7, "CONFLICTING"),           # the article is not that clear
    ("The current president of India is Rajendra Prasad.", 0.98, "CONFLICTING")])        # news may be newer
def test_a_headline_does_not_cancel_a_clear_article(claim, article, label):
    evidence = [item("Wikipedia: Rajendra Prasad", "He was the first president.", entailment=article),
                item("News: X", "Why Nehru preferred Rajaji as India's first President", contradiction=0.95)]
    kept = detector._article_over_headline(claim, evidence)
    assert detector._aggregate_stance([entry["_scores"] for entry in kept])[0] == label
