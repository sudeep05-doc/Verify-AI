"""Finding the article a claim is about, and not letting an article about someone else decide."""
import pytest

import detector

PAGES = {
    "Paramore": "Paramore is an American rock band formed in Franklin, Tennessee, in 2004.",
    "Tennessee": "Tennessee is a state in the Southeastern region of the United States.",
    "Uranium": "Uranium is a chemical element; it has symbol U and atomic number 92.",
    "Ice-T": "Ice-T began his career as an underground rapper in the 1980s.",
    "Ice": "Ice is water that is frozen into a solid state.",
    "Greek language": "Greek is an Indo-European language spoken mainly in Greece and Cyprus.",
    "The Greek": "The Greek is a theatre in Los Angeles used for concerts.",
    "Horse": "The horse is a domesticated, one-toed, hoofed mammal.",
    "Floyd Mayweather Jr.": "Floyd Mayweather Jr. is an American former professional boxer.",
    "Chris Benoit": "Chris Benoit was a Canadian professional wrestler.",
    "Tim McGraw": "Tim McGraw is an American country singer.",
    "The Blind Side": "The Blind Side is a book about American football.",
    "Brick (film)": "Brick is a 2005 American mystery film.",
    "Tool": "A tool is an object that can extend an individual's ability.",
    "Tool (band)": "Tool is an American rock band from Los Angeles.",
    "Inside (album)": "Inside is a 1986 album.",
    "Halsey (singer)": "Halsey is an American singer and songwriter.",
    "Juventus FC": "Juventus is an Italian football club based in Turin.",
    "Colosseum": "The Colosseum is an ancient amphitheatre in Rome.",
    "The Colosseum (album)": "The Colosseum is a live album.",
    "Overexposed": "Overexposed is the fourth studio album by Maroon 5.",
    "Song": "A song is a musical composition performed by the human voice.",
}


class FakeWikipedia:
    def __init__(self):
        self.titles = {title.casefold(): title for title in PAGES}

    def _row(self, title):
        return title, f"https://en.wikipedia.org/wiki/{title}", str(list(PAGES).index(title))

    def has_title(self, name):
        return name.casefold() in self.titles

    def title_of(self, name):
        return name if self.has_title(name) else ""

    def variants(self, name, limit=40):
        key = name.casefold()
        return [self._row(t) for k, t in self.titles.items() if k == key or k.startswith(key + " (")][:limit]

    def search(self, query, limit=3):
        exact = [self.titles[query.casefold()]] if self.has_title(query) else []
        return tuple(self._row(title) for title in exact)

    def page(self, page_id):
        title = list(PAGES)[int(page_id)]
        return page_id, title, f"https://en.wikipedia.org/wiki/{title}", PAGES[title]


@pytest.fixture(autouse=True)
def fake_wikipedia(monkeypatch):
    local = FakeWikipedia()
    caches = (detector._titled_span, detector._cached_wikipedia_search, detector._cached_wikipedia_page_extract,
              detector._cached_wikipedia_for_topic)
    for cache in caches:
        cache.cache_clear()
    monkeypatch.setattr(detector.wikilocal, "get", lambda: local)
    monkeypatch.setattr(detector, "_wikipedia_get", lambda params, purpose: {"query": {}})
    yield local
    for cache in caches:
        cache.cache_clear()


@pytest.mark.parametrize("claim, subject", [
    ("Paramore formed in Tennessee.", "Paramore"),
    ("Uranium's symbol is U.", "Uranium"),
    ("In the 1980s Ice-T began his career as a rapper.", "Ice-T"),
    ("The Greek language is spoken in Albania.", "Greek language"),
    ("The horse was not called an Eohippus.", "horse"),
    ("Floyd Mayweather Jr. is incapable of boxing.", "Floyd Mayweather Jr."),
    ("Chris Benoit's maiden name is Michael.", "Chris Benoit"),
    ("Tim McGraw played a role in The Blind Side.", "Tim McGraw"),
    ("Brick (film) is an American film.", "Brick (film)"),
    ("The Colosseum is in ruin.", "Colosseum"),            # not the album of that name
    ("Halsey signed her first recording contract.", "Halsey"),
])
def test_the_name_a_claim_opens_with_is_its_subject(claim, subject):
    assert detector._wikipedia_subject(claim, "") == subject


@pytest.mark.parametrize("claim", [
    "American films grossed more in 2019.",     # "American" is not the subject
    "These plates move slowly.",                # points back to the paragraph's topic
    "A song is on Overexposed.",                # about Overexposed, not songs
    "Inside specialized cells, chlorophyll absorbs sunlight.",     # not the album "Inside"
])
def test_other_openings_are_not_taken_as_the_subject(claim):
    assert detector._opening_title(claim) == ""


@pytest.mark.parametrize("claim, title", [
    ("Tool is not a band.", "Tool (band)"),
    ("Halsey signed her first recording contract with Dreamworks.", "Halsey (singer)"),
    ("Uranium's symbol is U.", "Uranium"),
])
def test_the_right_article_comes_first(claim, title):
    assert detector._cached_wikipedia_for_topic(claim, "")[0][0] == title


def test_a_renamed_page_is_found(monkeypatch):
    asked = []

    def api(params, purpose):
        asked.append(params["titles"])
        return {"query": {"redirects": [{"from": "Juventus Football Club", "to": "Juventus FC"}]}}

    monkeypatch.setattr(detector, "WIKIPEDIA_RENAMES", True)
    monkeypatch.setattr(detector, "_wikipedia_get", api)
    assert detector._wikipedia_subject("Juventus Football Club has worn stripes since 1903.", "") == "Juventus FC"
    assert len(asked) == 1
    detector._wikipedia_subject("Paramore formed in Tennessee.", "")
    assert len(asked) == 1      # a known title needs no request


def test_a_failed_rename_lookup_is_harmless(monkeypatch):
    def broken(params, purpose):
        raise detector.httpx.ConnectError("offline")

    monkeypatch.setattr(detector, "WIKIPEDIA_RENAMES", True)
    monkeypatch.setattr(detector, "_wikipedia_get", broken)
    assert detector._opening_title("Juventus Football Club has worn stripes since 1903.") == ""


def test_film_bracket_stays_with_the_name_but_facts_are_still_split_off():
    assert detector._split_atomic_claims("Brick (film) is an American film.") == ["Brick (film) is an American film."]
    parts = detector._split_atomic_claims("The Eiffel Tower (completed in 1889) is located in Paris.")
    assert len(parts) == 2 and "1889" in parts[0]


@pytest.mark.parametrize("found", ["Severin Fortress", "Portrait of Team Fortress"])
def test_a_name_is_never_rewritten_to_a_different_thing(monkeypatch, found):
    monkeypatch.setattr(detector, "_cached_wikipedia_search", lambda name: ((found, "", "1"),))
    claim = "Team Fortress was led by Robin Walker."
    assert "Team Fortress was led" in detector.normalize_claim(claim)
    assert found not in detector.normalize_claim(claim)


def _refuting(monkeypatch):
    monkeypatch.setattr(detector, "_nli_scores",
                        lambda premise, claim: {"entailment": 0.0, "neutral": 0.02, "contradiction": 0.98})


def _passage(title, text, primary=False):
    return {"source": f"Wikipedia: {title}", "url": "", "snippet": text, "_title": title, "_primary": primary}


def test_an_article_about_someone_else_cannot_decide(monkeypatch):
    _refuting(monkeypatch)
    claim = "Shawn Carlson was born in Spain."
    other = detector._score_passages(claim, [_passage("Amy Carlson", "Carlson was born in Illinois.")])
    assert other[0]["stance"] == "NOT ENOUGH INFO" and "different subject" in other[0]["note"]
    own = detector._score_passages(claim, [_passage("Shawn Carlson", "He was born in the United States.")])
    assert own[0]["stance"] == "REFUTES"
    named = detector._score_passages(claim, [_passage("Science fairs", "Shawn Carlson was born in Boston.")])
    assert named[0]["stance"] == "REFUTES"


def test_news_reports_are_not_held_to_the_article_rule(monkeypatch):
    _refuting(monkeypatch)
    item = {"source": "News: BBC", "url": "", "snippet": "Carlson was born in Boston, records show.", "_title": ""}
    assert detector._score_passages("Shawn Carlson was born in Spain.", [item])[0]["stance"] == "REFUTES"


def test_news_claims_do_not_use_a_general_article_as_their_subject():
    claim = "The horse was stolen from a farm on Friday."
    assert detector._opening_title(claim) == "horse"
    token = detector._NEWS_MODE.set(True)
    try:
        assert detector._opening_title(claim) == ""
        assert detector._opening_title("Paramore formed in Tennessee.") == "Paramore"
    finally:
        detector._NEWS_MODE.reset(token)


def _direction_model(facts):
    """The standard model is sure of the stated direction only; the Wikipedia-trained one accepts both."""
    def nli(premise, hypothesis):
        yes = detector._WIKI_EVIDENCE.get() or any(p in premise and h in hypothesis for p, h in facts)
        return {"entailment": 0.98, "neutral": 0.02, "contradiction": 0.0} if yes else {
            "entailment": 0.02, "neutral": 0.02, "contradiction": 0.96}
    return nli


def _as_wikipedia(premise, claim):
    token = detector._WIKI_EVIDENCE.set(True)
    try:
        return detector._direction_checked_scores(premise, claim, detector._nli_scores(premise, claim))
    finally:
        detector._WIKI_EVIDENCE.reset(token)


def test_a_reversed_claim_is_caught_even_if_the_trained_model_accepts_both(monkeypatch):
    monkeypatch.setattr(detector, "_nli_scores", _direction_model([("Plants", "light energy into chemical")]))
    scores = _as_wikipedia("Plants convert light energy into chemical energy.",
                           "Plants convert chemical energy into light energy.")
    assert detector._passage_stance(scores) == "REFUTES"


@pytest.mark.parametrize("claim, stance", [
    ("An electric motor converts electrical energy into mechanical energy.", "SUPPORTS"),
    ("An electric motor converts mechanical energy into electrical energy.", "REFUTES"),
])
def test_an_article_stating_both_directions_is_read_as_a_whole(monkeypatch, claim, stance):
    motor = "An electric motor converts electrical energy into mechanical energy."
    generator = "A generator converts mechanical energy into electrical energy."

    def nli(premise, hypothesis):
        stated = "mechanical energy into electrical" if premise == generator else "electrical energy into mechanical"
        yes = detector._WIKI_EVIDENCE.get() or stated in hypothesis
        return {"entailment": 0.98 if yes else 0.02, "neutral": 0.02, "contradiction": 0.0 if yes else 0.96}

    monkeypatch.setattr(detector, "_nli_scores", nli)
    assert detector._passage_stance(_as_wikipedia(f"{motor} {generator}", claim)) == stance
