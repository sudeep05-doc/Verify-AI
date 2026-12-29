"""How many: "India has 28 states", "Spiders have six legs"."""
import pytest

import counts
import detector
import quantities
from tests.test_one_answer import models, scores, silent, verdict

PAGES = {
    "United States": ["The United States is a federal republic of 50 states.", "The 48 contiguous states border Canada.",
                      "Power is shared with the 50 states."],
    "Spider": ["Each of the eight legs of a spider has seven parts.", "Silk comes from up to six spinnerets."],
    "Cricket": ["Cricket is played between two teams of eleven players.", "During play, thirteen players are on the field.",
                "Each side has eleven players."],
    "Moons of Mars": ["The two moons of Mars are Phobos and Deimos."],
}


@pytest.fixture
def wiki(monkeypatch):
    class Local:
        def about_things_of(self, things, owner, limit=3):
            return [title for title in PAGES if title.casefold() == f"{things} of {owner}".casefold()]

        def search(self, query, limit=3):
            return ()
    monkeypatch.setattr(detector.wikilocal, "get", lambda: Local())
    monkeypatch.setattr(detector, "_opening_sentences", lambda name, count=15: next(
        (((title, f"u/{title}"), lines) for title, lines in PAGES.items() if title.casefold() == name.casefold()), (None, [])))


@pytest.mark.parametrize("claim, subject, number, noun", [
    ("India has 28 states.", "India", 28, "states"), ("A cricket team has eleven players.", "cricket team", 11, "players"),
    ("The European Union has 27 member states.", "European Union", 27, "states"),
    ("A volleyball team has twelve players on the court.", "volleyball team", 12, "players"),
    ("The alphabet consists of twenty-six letters.", "alphabet", 26, "letters"),
    ("Brazil has won the FIFA World Cup five times.", "Brazil", 5, "times"),
])
def test_what_a_claim_counts(claim, subject, number, noun):
    asked = counts.counted(claim)
    assert (asked.subject, asked.number, asked.noun) == (subject, number, noun)


@pytest.mark.parametrize("claim", ["India has 1.4 billion people.", "The Nile is 6,650 km long.", "Mars has no moons.",
                                   "The tower has 300 metres of stairs.", "Penguins are birds."])
def test_measurements_and_other_claims_are_left_alone(claim):
    assert counts.counted(claim) is None


def test_the_numbers_a_sentence_gives():
    given = lambda claim, sentence: counts.numbers_given(counts.counted(claim), sentence)
    assert given("Humans have 46 chromosomes.", "Humans have 23 pairs of chromosomes.") == {46}
    assert given("The body has 9 tissues.", "The body consists of four types of tissues.") == set()
    assert given("The US has 48 states.", "The 48 contiguous states and 50 states in all.") == {48, 50}
    assert given("Brazil has won the World Cup nine times.", "Brazil won the tournament five times, Italy four times.") == {5, 4}


def test_more_than_and_fewer_than():
    more, fewer = counts.counted("Jupiter has more than 90 moons."), counts.counted("Earth has fewer than 5 moons.")
    assert counts.fits(more, 97) and not counts.fits(more, 80)
    assert counts.fits(fewer, 1) and not counts.fits(fewer, 7)


def test_the_right_number_refutes_the_wrong_one(wiki, monkeypatch):
    models(monkeypatch, {"eight legs": scores(contradiction=0.99)})
    found = detector._counted("Spiders have six legs.", [silent("Spider")])
    assert verdict(found) == "REFUTES" and "eight legs" in found[0]["snippet"]


def test_the_page_about_the_things_is_read_too(wiki, monkeypatch):
    models(monkeypatch, {"two moons": scores(contradiction=0.99)})
    assert detector._counted("Mars has 12 moons.", [silent("Mars")])[0]["source"] == "Wikipedia: Moons of Mars"


def test_a_number_given_twice_is_not_outvoted_by_a_different_count(wiki, monkeypatch):
    models(monkeypatch, {"eleven": scores(0.99), "thirteen": scores(contradiction=0.99)})
    assert verdict(detector._counted("A cricket team has 11 players.", [silent("Cricket team")])) == "SUPPORTS"


def test_the_claimed_number_standing_anywhere_blocks_a_no(wiki, monkeypatch):
    models(monkeypatch, {"50 states": scores(contradiction=0.99)})
    evidence = [silent("United States")]
    assert detector._counted("The United States has 48 states.", evidence) == evidence


def test_a_partial_count_no_longer_confirms_the_claim(wiki, monkeypatch):
    models(monkeypatch, {"50 states": scores(contradiction=0.99), "48 contiguous": scores(0.95)})
    seemed = [silent("United States", entailment=0.95)]
    assert verdict(detector._counted("The United States has 48 states.", seemed)) == "NOT ENOUGH INFO"


def test_about_allows_a_slightly_different_figure():
    assert quantities.nearly("The Nile is about 6,650 km long.", "At 7,088 km long, it is the longest river.")
    assert not quantities.nearly("The Nile is 6,650 km long.", "At 7,088 km long, it is the longest river.")
    assert not quantities.nearly("The Nile is under 7,000 km long.", "At 7,088 km long, it is the longest river.")
    assert not quantities.nearly("The Nile is about 3,000 km long.", "At 7,088 km long, it is the longest river.")


@pytest.mark.parametrize("claim, text, primary, kept", [
    ("Mount Everest is 8,849 metres high.", "Its height was measured as 8,848.86 m.", True, True),
    ("Mount Everest is 8,849 metres high.", "Its height was measured as 8,848.86 m.", False, False),
    ("Mount Everest is 6,480 metres high.", "A moss grows at 6480 m on Mount Everest, the highest plant.", True, False),
    # a neighbour's height, exactly and roughly
    ("Mount Everest is 7,580 metres high.", "Other high mountains are Lhotse, 8516 m, and Changtse, 7580 m.", True, False),
    ("Mount Everest is 25,000 feet high.", "Other high mountains are Lhotse, 8516 m, and Changtse, 7580 m.", True, False),
])
def test_only_the_subjects_own_figure_needs_no_second_model(monkeypatch, claim, text, primary, kept):
    monkeypatch.setattr(detector, "WIKI_NLI_MODEL", "a second model")
    models(monkeypatch, {})
    item = {**silent("Mount Everest", entailment=0.8), "snippet": text, "_primary": primary, "_title": "Mount Everest"}
    item["_scores"]["_same_amount"] = "a figure"
    assert (verdict(detector._without_unbacked_support(claim, [item])) == "SUPPORTS") == kept


def test_various_partial_counts_do_not_unsettle_a_confirmed_number(wiki, monkeypatch):
    monkeypatch.setitem(PAGES, "Octopus", ["An octopus has eight arms.", "It walks on two arms.", "It hunts with six arms."])
    models(monkeypatch, {"two arms": scores(contradiction=0.99), "six arms": scores(contradiction=0.99)})
    evidence = [silent("Octopus", entailment=0.99)]
    assert detector._counted("An octopus has eight arms.", evidence) == evidence


def test_the_subjects_article_does_not_win_a_conflict_unbacked(monkeypatch):
    monkeypatch.setattr(detector, "WIKI_NLI_MODEL", "a second model")
    models(monkeypatch, {})
    own = {**silent("Mount Everest", entailment=0.8), "_primary": True, "_title": "Mount Everest"}
    other = silent("Everest (1998 film)", contradiction=0.99)
    found = detector._without_unbacked_support("Mount Everest is 25,000 feet high.", [own, other])
    assert found[0]["_scores"]["entailment"] == 0 and found[1] == other


HEIGHTS = {"K2": ["K2, at 8611 metres above sea level, is the second-highest mountain, after Mount Everest at 8849 metres."],
           "Qutb Minar": ["The height of Qutb Minar is 72.5 metres."],
           "Danube": ["Today, 2415 km of its total length are navigable."],
           "Mount Everest": ["Its height was measured as 8,848.86 m.", "Climbers start from base camps above 5000 m."]}


@pytest.mark.parametrize("claim, text, objects, expected", [
    ("K2 is 7,200 metres high.", "above sea level", True, "REFUTES"),
    ("The Danube is 2,850 km long.", "2415", True, "NOT ENOUGH INFO"),
    ("The Qutb Minar is 120 metres tall.", "72.5", True, "REFUTES"),
    # another mountain's height in the same sentence neither confirms the claim nor lets it be denied
    ("K2 is 8,849 metres high.", "above sea level", True, "NOT ENOUGH INFO"),
    ("K2 is a mountain.", "above sea level", True, "NOT ENOUGH INFO"),
])
def test_the_opening_of_the_article_settles_a_size(monkeypatch, claim, text, objects, expected):
    monkeypatch.setattr(detector.wikilocal, "get", lambda: object())
    monkeypatch.setattr(detector, "_opening_sentences", lambda name, count=15: ((name, f"u/{name}"), HEIGHTS.get(name, [])))
    models(monkeypatch, {text: scores(contradiction=0.99) if objects else scores()})
    assert verdict(detector._measured(claim, [silent("Something else")])) == expected


def test_a_size_is_confirmed_with_the_articles_own_figure(monkeypatch):
    monkeypatch.setattr(detector.wikilocal, "get", lambda: object())
    monkeypatch.setattr(detector, "_opening_sentences", lambda name, count=15: ((name, f"u/{name}"), HEIGHTS[name]))
    asked = []
    monkeypatch.setattr(detector, "_nli_batch", lambda premises, claim: asked.append(claim) or [scores(0.95)] * len(premises))
    assert verdict(detector._measured("The Qutb Minar is 73 metres tall.", [silent("Something else")])) == "SUPPORTS"
    assert "72.5 metres" in asked[0]


def test_rounding_to_the_claims_last_digit_is_the_same_figure():
    same = lambda a, b: quantities.same_figure(quantities.find_quantities(a)[0], quantities.find_quantities(b)[0])
    assert same("It is 73 metres tall.", "It is 72.5 metres tall.") and same("It is 8,849 metres high.", "It is 8,848.86 m high.")
    assert not same("It is 74 metres tall.", "It is 72.5 metres tall.") and not same("It is 5 km long.", "It is 5.4 km long.")


def test_a_height_reached_far_down_the_article_is_not_the_height(monkeypatch):
    filler = ["It is a mountain."] * detector.MEASURE_SENTENCES
    monkeypatch.setattr(detector.wikilocal, "get", lambda: object())
    pages = {"K2": filler + ["They managed to reach 7,200 metres above sea level."],
             "Golden Gate Bridge": filler + ["The total length of the Golden Gate Bridge is 8,981 ft."]}
    monkeypatch.setattr(detector, "_opening_sentences", lambda name, count=15: ((name, f"u/{name}"), pages[name]))
    models(monkeypatch, {"reach": scores(0.95), "total length": scores(0.95)})
    assert verdict(detector._measured("K2 is 7,200 metres high.", [silent("Something else")])) == "NOT ENOUGH INFO"
    assert verdict(detector._measured("The Golden Gate Bridge is 2,737 metres long.", [silent("Something else")])) == "SUPPORTS"
