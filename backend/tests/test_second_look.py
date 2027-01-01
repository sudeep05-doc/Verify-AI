"""The second look: more pages, read sentence by sentence, for claims the first passages left open."""
import re

import pytest

import detector

PAGES = {
    "Kesha": "Kesha is an American singer. She released her first album in 2010. While furthering her career in the studio, "
             "Kesha earned her living as a waitress.",
    "The Fly (1986 film)": "The Fly is a 1986 American science fiction horror film directed by David Cronenberg. " + "It was praised by critics at the time. " * 90,
    "The Fly (Alien: Earth)": "The Fly is an episode of a series about aliens on Earth.",
    "The World": "The World is a radio programme about news from many countries.",
    "World Trade Center": "The World Trade Center was a complex of buildings with twin towers in New York City.",
    "Game of Thrones season 7": "The seventh season of Game of Thrones was first broadcast in 2017 on HBO.",
}


class Local:
    """A tiny Wikipedia with the same methods as wikilocal.LocalWikipedia."""
    complete = True

    def _row(self, title):
        return title, f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}", str(list(PAGES).index(title) + 1)

    def has_title(self, name):
        return name.casefold() in {title.casefold() for title in PAGES}

    def title_of(self, name):
        return next((title for title in PAGES if title.casefold() == name.casefold()), "")

    def variants(self, name, limit=40):
        return [self._row(t) for t in PAGES if t.casefold() == name.casefold() or t.casefold().startswith(name.casefold() + " (")]

    def search(self, query, limit=3):
        return tuple(self._row(t) for t in PAGES if query.casefold() in t.casefold())[:limit]

    def page(self, page_id):
        title = list(PAGES)[int(page_id) - 1]
        name, url, _ = self._row(title)
        return page_id, name, url, PAGES[title]


@pytest.fixture
def wiki(monkeypatch):
    monkeypatch.setattr(detector.wikilocal, "get", lambda: Local())
    monkeypatch.setattr(detector, "_page_titled", lambda title: Local()._row(title) if title in PAGES else None)


def scores(entailment=0.0, contradiction=0.0):
    return {"entailment": entailment, "neutral": 1 - entailment - contradiction, "contradiction": contradiction}


def item(title="Kesha", source=None, **given):
    return {"source": source or f"Wikipedia: {title}", "url": f"https://en.wikipedia.org/wiki/{title}", "snippet": "Kesha is a singer.",
            "_title": title if not source else "", "_scores": scores(**given), "_primary": True}


def models(monkeypatch, first, second=None):
    """first / second: {part of a sentence: scores} for the Wikipedia model and the other one."""
    def batch(premises, claim):
        table = first if detector._WIKI_EVIDENCE.get() else (first if second is None else second)
        return [next((dict(v) for k, v in table.items() if k in premise), scores()) for premise in premises]
    monkeypatch.setattr(detector, "_nli_batch", batch)
    monkeypatch.setattr(detector, "_nli_scores", lambda premise, claim: batch([premise], claim)[0])


def test_the_titles_in_a_claim_keep_the_and_brackets(wiki):
    assert detector._titles_in_claim("The Fly is a science fiction horror film.") == ["The Fly"]
    assert "World Trade Center" in detector._titles_in_claim("The World Trade Center had three towers.")
    assert detector._titles_in_claim("Game of Thrones (season 7) will introduce new cast members.") == ["Game of Thrones season 7"]


def test_the_well_known_film_comes_before_an_episode_of_the_same_name(wiki):
    pages = detector._second_look_pages("The Fly is a science fiction horror film.", [])
    assert pages[0][0] == "The Fly (1986 film)"


def test_a_clear_sentence_deep_in_the_page_settles_the_claim(wiki, monkeypatch):
    models(monkeypatch, {"waitress": scores(entailment=0.95)})
    found = detector._second_look("Kesha worked as a waitress.", [item()])
    assert found[0]["stance"] == "SUPPORTS"
    assert found[0]["snippet"].startswith("While furthering her career")     # shown without the added title
    assert len(found) == 1                                                   # the weak passage of the same page is replaced


@pytest.mark.parametrize("second", [scores(entailment=0.2), scores(contradiction=0.9)])
def test_both_models_must_agree(wiki, monkeypatch, second):
    models(monkeypatch, {"waitress": scores(entailment=0.95)}, {"waitress": second})
    before = [item()]
    assert detector._second_look("Kesha worked as a waitress.", before) is before


def test_almost_sure_is_not_enough_to_call_a_claim_false(wiki, monkeypatch):
    models(monkeypatch, {"waitress": scores(contradiction=0.95)})
    before = [item()]
    assert detector._second_look("Kesha earned her living as a lawyer.", before) is before


def test_sentences_that_disagree_settle_nothing(wiki, monkeypatch):
    models(monkeypatch, {"waitress": scores(contradiction=0.99), "first album": scores(entailment=0.95)})
    before = [item()]
    assert detector._second_look("Kesha earned her living as a studio lawyer.", before) is before


def test_a_settled_claim_is_not_looked_at_again(wiki, monkeypatch):
    monkeypatch.setattr(detector, "_second_look_pages", lambda *a: pytest.fail("looked again"))
    before = [item(entailment=0.9)]
    assert detector._second_look("Kesha is a singer.", before) is before


def test_breaking_news_and_current_facts_get_no_second_look(wiki, monkeypatch):
    monkeypatch.setattr(detector, "_second_look_pages", lambda *a: pytest.fail("looked again"))
    for claim in ("A massive earthquake hit Kolkata today.", "The current president of Kesha is a waitress."):
        before = [item()]
        assert detector._second_look(claim, before) is before


def test_a_fact_checkers_verdict_is_never_dropped(wiki, monkeypatch):
    models(monkeypatch, {"waitress": scores(entailment=0.95)})
    evidence = [item("The World", contradiction=0.9), item(source="Snopes", contradiction=0.95) | {"url": "https://snopes.example"},
                item(entailment=0.7)]
    found = detector._second_look("Kesha worked as a waitress.", evidence)
    assert [x["source"] for x in found] == ["Wikipedia: Kesha", "Snopes"]    # the namesake page gives way, Snopes stays


@pytest.mark.parametrize("claim, sentence, elsewhere", [
    ("The Titanic was launched in 1912.", "The fleet comprised 29 steamers by 1912 and, at the time of their launch, the largest vessels.", True),
    ("The Titanic was launched in 1911.", "Titanic was launched on 31 May 1911 and sank in 1912.", False),
    ("The Titanic was launched in 1912.", "Titanic was launched on 31 May 1911 and sank in 1912.", True),
    ("Tatum O'Neal married in 1986.", "They married in 1986.", False),
    ("Kesha was born in 1987.", "Kesha (March 1, 1987) is a singer.", False),     # no event word: not this rule
    ("Kesha is a singer.", "Kesha was born in 1987.", False),
    ("The Titanic was launched in 1912.", "It was here on 15 April 1912 that lifeboats were lowered.", True),
    ("Filming began after 2002.", "Filming began on October 14, 2015.", False),
])
def test_the_year_and_the_event_must_be_said_together(claim, sentence, elsewhere):
    assert detector._year_elsewhere(claim, sentence) is elsewhere


@pytest.mark.parametrize("claim, title, snippet, other", [
    ("In 1986, Tatum O'Neal got married.", "Cameron Tatum", "Cameron Tatum (born 1988) is a basketball player.", True),
    ("In 1986, Tatum O'Neal got married.", "John McEnroe", "He married Tatum O'Neal in 1986.", False),
    ("Shawn Carlson was born in Spain.", "Amy Carlson", "Amy Carlson is an American actress.", True),
])
def test_part_of_a_name_is_not_the_person(monkeypatch, claim, title, snippet, other):
    monkeypatch.setattr(detector, "_wikipedia_subject", lambda *a: "Tatum O'Neal" if "Tatum" in claim else "Shawn Carlson")
    passage = {"source": f"Wikipedia: {title}", "_title": title, "snippet": snippet, "_primary": False}
    assert detector._about_other_subject(claim, passage) is other


@pytest.mark.parametrize("claim, found, expected", [
    ("In 1986, Tatum O'Neal got married.", "Cameron Tatum", "In 1986, Tatum O'Neal got married."),
    ("Elizabeth I was the aunt of Henry VIII.", "William Henry", "Elizabeth I was the aunt of Henry VIII."),
    ("Punch-Drunk Love was a film.", "Punch-Drunk with Love", "Punch-Drunk Love was a film."),
    ("In Delhi, Modi's party won.", "Narendra Modi", "In Delhi, Narendra Modi's party won."),
    ("In 2014 Modi won the election.", "Narendra Modi", "In 2014 Narendra Modi won the election."),
])
def test_only_a_name_standing_alone_is_completed(monkeypatch, claim, found, expected):
    monkeypatch.setattr(detector, "_cached_wikipedia_search",
                        lambda name: ((found, "", "1"),) if name.split()[-1] in found else ())
    monkeypatch.setattr(detector.wikilocal, "get", lambda: None)
    assert detector.normalize_claim(claim) == expected


BORN = "World Trade Center"      # its one sentence shares a single word ("towers") with the claims below


@pytest.mark.parametrize("first, second, decided", [
    (0.975, 0.96, True),
    (0.96, 0.96, False),         # the Wikipedia model is not sure enough
    (0.975, 0.94, False),        # nor is the other one
])
def test_the_subjects_own_page_may_say_no_with_one_shared_word(wiki, monkeypatch, first, second, decided):
    models(monkeypatch, {"twin towers": scores(contradiction=first)}, {"twin towers": scores(contradiction=second)})
    found = detector._second_look("World Trade Center featured triplet towers.", [item(BORN)])
    assert (found[0].get("stance") == "REFUTES") is decided


def test_another_page_still_needs_more_to_say_no(wiki, monkeypatch):
    models(monkeypatch, {"twin towers": scores(contradiction=0.975)}, {"twin towers": scores(contradiction=0.96)})
    monkeypatch.setattr(detector, "_title_matches_subject", lambda *a: False)
    monkeypatch.setattr(detector, "_is_subject_page", lambda *a: False)
    before = [item(BORN)]
    assert detector._second_look("World Trade Center featured triplet towers.", before) is before


def test_a_weak_yes_on_the_page_stops_the_own_page_no(wiki, monkeypatch):
    no, yes = scores(contradiction=0.975), scores(entailment=0.6)
    models(monkeypatch, {"waitress": no, "first album": yes}, {"waitress": no, "first album": yes})
    before = [item()]
    assert detector._second_look("Kesha earned money as a lawyer.", before) is before

