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
    detector._title_told.cache_clear()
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


def says(claim, who, sentence):
    return bool(titles.stated(titles.title(claim), who, [sentence]))


@pytest.mark.parametrize("claim, who, sentence, plain", [
    ("Greenland is the largest island in the world.", "Greenland", "It is the world's largest island and lies between two oceans.", True),
    ("The blue whale is the largest animal in the world.", "Blue whale", "The blue whale is the largest animal known ever to have existed.", True),
    ("The giraffe is the tallest animal in the world.", "Giraffe", "They are the tallest living terrestrial animals on Earth.", True),
    ("The Pacific Ocean is the largest ocean in the world.", "Pacific Ocean",
     "The Pacific Ocean is the largest and deepest of Earth's five oceanic divisions.", True),
    ("Vatican City is the smallest country in the world.", "Vatican City",
     "With an area of 0.49 km2, Vatican City is both the smallest country by area and the least populous.", True),
    ("Burj Khalifa is the tallest building in the world.", "Burj Khalifa", "It has been the tallest building in the world since 2011.", True),
    ("Goa is the smallest state in India.", "Goa", "It is India's smallest state by area.", True),
    # Another title, a limit, the past, another subject or a doubt: no plain statement.
    ("The Sahara is the largest desert in the world.", "Sahara", "It is the largest hot desert in the world.", False),
    ("The ostrich is the fastest bird in the world.", "Ostrich", "They are the fastest birds on land.", False),
    ("Taipei 101 is the tallest building in the world.", "Taipei 101", "It replaced the Petronas Towers as the world's tallest building.", False),
    ("Taipei 101 is the tallest building in the world.", "Taipei 101", "Taipei 101 is the eleventh-tallest building in the world.", False),
    ("Lake Michigan is the largest lake in the world.", "Lake Michigan", "It is the world's largest lake, by area, located fully in one country.", False),
    ("The Murray River is the longest river in the world.", "Murray River", "It is Australia's longest river, spanning 2508 km.", False),
    ("Kangchenjunga is the highest mountain in the world.", "Kangchenjunga", "Until 1852, it was assumed to be the highest mountain in the world.", False),
    ("Whidbey Island is the largest island in the world.", "Whidbey Island", "In the state of Washington, it is the largest island, followed by Orcas Island.", False),
    ("Myanmar is the largest country in the world.", "Myanmar", "It is the largest country by area in Mainland Southeast Asia.", False),
    ("Santa Isabel is the longest island in the world.", "Santa Isabel", "It is also the longest island, with the third largest surface area, in the country.", False),
    ("Indianapolis is the largest city in India.", "Indianapolis", "Indianapolis is the largest city in Indiana.", False),
    ("Madagascar is the largest island in India.", "Madagascar", "Madagascar is the largest island in the Indian Ocean.", False),
    ("Rajasthan is the largest state in India.", "Rajasthan", "It is the largest Indian state by area.", True),
    ("K2 is the highest mountain in the world.", "K2", "K2 lies near Mount Everest, which is the highest mountain in the world.", False)])
def test_only_a_plain_statement_gives_the_title(claim, who, sentence, plain):
    assert says(claim, who, sentence) is plain


class Local:
    PAGES = {"Asia": "Asia is the largest continent in the world by both land area and population.",
             "Africa": "Africa is a continent. Its largest country is Algeria.", "Largest things": "This is a list of the largest continents."}

    def with_title(self, top, thing, limit=60):
        return [(title, title, title) for title in self.PAGES]

    def page(self, page_id):
        return page_id, page_id, 1, self.PAGES[page_id]


@pytest.fixture
def world(monkeypatch):
    detector._title_told.cache_clear()
    monkeypatch.setattr(detector.wikilocal, "get", lambda: Local())
    monkeypatch.setattr(detector, "_opening_sentences", lambda name, count=15: (
        ((name, name), detector._split_evidence_sentences(Local.PAGES[name])) if name in Local.PAGES else (None, [])))
    yield
    detector._title_told.cache_clear()


def test_a_title_that_another_subject_holds(world):
    claim = "Africa is the largest continent in the world."
    assert detector._title_told(claim) == (("Asia", "Asia"), Local.PAGES["Asia"], False)
    support = [scored("Africa is a very large continent, the largest of all.", 0.9)]
    assert [item["stance"] for item in detector._titled_right(claim, support)] == ["REFUTES", "NOT ENOUGH INFO"]
    assert detector._title_told("Asia is the largest continent in the world.")[2] is True
    assert detector._title_told("Atlantis is the largest continent in the world.") is None        # no article of its own


def test_two_holders_settle_nothing(world, monkeypatch):
    monkeypatch.setitem(Local.PAGES, "Eurasia", "Eurasia is the largest continent on Earth.")
    assert detector._title_told("Africa is the largest continent in the world.") is None


def test_the_subjects_own_statement_beats_a_misread_passage(world):
    misread = detector._fact_item(("Asia", "Asia"), "Asia has the largest of three parts.", {"entailment": 0.02, "neutral": 0.13, "contradiction": 0.85})
    assert [item["stance"] for item in detector._titled_right("Asia is the largest continent in the world.", [misread])] == ["SUPPORTS", "NOT ENOUGH INFO"]


def test_another_citys_page_settles_nothing(world, monkeypatch):
    monkeypatch.setitem(Local.PAGES, "Delhi", "Delhi is the largest city in India by area.")
    monkeypatch.setitem(Local.PAGES, "Mumbai", "Mumbai is a city on the west coast.")
    assert detector._title_told("Mumbai is the largest city in India.") is None


def test_a_doubtful_mention_does_not_confirm_a_title():
    claim = "Australia is the largest island in the world."
    assert titles.limited(claim, "Australia is sometimes considered the world's largest island and is often dubbed the island continent.")
    assert not titles.limited("Greenland is the largest island in the world.", "Greenland is the world's largest island.")
    assert not titles.limited("The Caspian Sea is the largest lake in the world.", "It is the largest inland body of water, also described as the world's largest lake.")
