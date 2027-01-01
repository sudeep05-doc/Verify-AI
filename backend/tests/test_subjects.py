"""Only the person or thing that is asked about, and the real reason when nothing proves an answer."""
import chat
import detector
import main
import pytest
import reasons
import subjects

FILM = "PM Narendra Modi is a 2019 Indian Hindi-language biographical drama film directed by Omung Kumar."
LALIT = "Lalit Kumar Modi (born 29 November 1963) is an Indian businessman and cricket administrator."
COPY = "Texas's Eiffel Tower is a landmark in the city of Paris, Texas. It is a scale model of the Eiffel Tower in Paris, France."


@pytest.mark.parametrize("title, opening, name, meant, claim, out", [
    ("PM Narendra Modi (film)", FILM, "PM Modi", "Narendra Modi", "PM Modi was born in 1950.", True),
    ("PM Narendra Modi (film)", FILM, "PM Modi", "Narendra Modi", "PM Modi was played by Vivek Oberoi in a film.", False),
    ("Modi: Journey of a Common Man", "Modi: Journey of a Common Man is an Indian web series.", "Modi", "Narendra Modi", "Modi is a politician.", True),
    ("Lalit Modi", LALIT, "Modi", "Narendra Modi", "Modi was born in 1950.", True),
    ("Lalit Modi", LALIT, "Modi", "Narendra Modi", "Modi and Lalit Modi met in 2010.", False),
    ("Premiership of Narendra Modi", "The premiership of Narendra Modi began on 26 May 2014.", "Modi", "Narendra Modi", "Modi became PM in 2014.", False),
    ("Eiffel Tower (Paris, Texas)", COPY, "The Eiffel Tower", "Eiffel Tower", "The Eiffel Tower is in Texas.", True),
    ("Eiffel Tower (Paris, Texas)", COPY, "The Eiffel Tower", "Eiffel Tower", "A replica of the Eiffel Tower is in Texas.", False),
    ("Gandhi (surname)", "Gandhi is an Indian surname.", "Gandhi", "Mahatma Gandhi", "Gandhi was born in 1869.", True),
    ("Michelle Obama", "Michelle Obama is the wife of Barack Obama.", "Obama", "Barack Obama", "Obama has a wife.", False),
    ("Kolkata", "Kolkata is the capital of West Bengal.", "Modi", "Narendra Modi", "Modi was born in Kolkata.", False),
    ("House (TV series)", "House is an American medical drama television series.", "House", "House", "House is a Fox prime-time drama.", False),
])
def test_namesakes(title, opening, name, meant, claim, out):
    assert subjects.namesake(title, opening, name, meant, claim) is out


def test_roles_and_surnames():
    assert subjects.without_role("PM Modi") == "Modi" and subjects.without_role("King") == "King"
    assert subjects.without_role("former President Obama") == "Obama"
    assert subjects.surname("Kohli is a surname of Punjabi Khatris.") and not subjects.surname("Virat Kohli is a cricketer.")
    assert subjects.lists_names("Mercury most commonly refers to: Mercury (planet)") and not subjects.surname("Mercury most commonly refers to:")


def test_whom_readers_look_for():
    assert subjects.most_read("Kohli", [("F. C. Kohli", 250), ("Virat Kohli", 200000), ("Kohli (film)", 900000)])[0] == "Virat Kohli"
    who, others = subjects.most_read("Ambani", [("Mukesh Ambani", 30048), ("Dhirubhai Ambani", 14727), ("Antilia (building)", 15050)])
    assert who is None and others == ["Mukesh Ambani", "Dhirubhai Ambani"]


@pytest.fixture
def library(monkeypatch):
    pages = {"Narendra Modi": "Narendra Modi is an Indian politician. Modi was born and raised in Vadnagar.", "PM Narendra Modi (film)": FILM,
             "Lalit Modi": LALIT, "Yogi": "A yogi is a practitioner of Yoga.",
             "Yogi Adityanath": "Yogi Adityanath (born 5 June 1972) is an Indian monk and politician."}
    titles = list(pages)

    class Local:
        complete, snapshot = True, "2026-12-01"
        page = lambda self, page_id: (page_id, titles[int(page_id)], "u", pages[titles[int(page_id)]])
        title_of = lambda self, name: next((title for title in titles if title.casefold() == name.casefold()), "")
        has_title = lambda self, name: bool(self.title_of(name))
        search = lambda self, name, limit=3: [(title, "u", str(place)) for place, title in enumerate(titles)
                                              if subjects.words(name) & subjects.words(title)]
        variants = lambda self, name, limit=40: []
        _doc_count = lambda self, term: 1
    local = Local()
    asked = []

    def website(params, purpose):
        asked.append(params)
        if params.get("list") == "search":
            return {"query": {"search": [{"title": "Yogi Adityanath"}]}}
        title = {"Modi": "Narendra Modi", "PM Modi": "Narendra Modi"}.get(params.get("titles"))
        return {"query": {"pages": {"1": {"title": title} if title else {"missing": ""}}}}
    monkeypatch.setattr(detector.wikilocal, "get", lambda: local)
    monkeypatch.setattr(detector, "WIKIPEDIA_ONLINE", True)
    monkeypatch.setattr(detector, "_wikipedia_get", website)
    monkeypatch.setattr(detector, "_opening_title", lambda claim: "Modi" if "modi" in claim.casefold() else "")
    caches = (detector._name_meant, detector._cached_wikipedia_search, detector._cached_wikipedia_for_topic, detector._cached_wikipedia_page_extract)
    for cache in caches:
        cache.cache_clear()
    yield asked
    for cache in caches:
        cache.cache_clear()


def test_a_short_name_leads_to_its_person(library):
    assert detector.name_meant("PM Modi")[0][0] == "Narendra Modi" == detector.name_meant("Modi")[0][0]
    assert detector.name_meant("CM Yogi")[0][0] == "Yogi Adityanath"      # not the article on yogis
    assert detector.name_meant("photosynthesis") == (None, ())            # no name: the website is not asked
    assert detector._is_subject_page("Narendra Modi", "PM Modi") and not detector._is_subject_page("Lalit Modi", "PM Modi")


def test_only_the_person_meant_is_read(library):
    assert [page[0] for page in detector._cached_wikipedia("Modi was born in Vadnagar.")] == ["Narendra Modi"]
    with detector.features(exact_subject=False):
        assert len(detector._cached_wikipedia("Modi was born in Vadnagar.")) > 1


def test_a_failed_lookup_never_fails_a_check(library, monkeypatch):
    def down(*_):
        raise detector.httpx.ConnectTimeout("slow")
    monkeypatch.setattr(detector, "_wikipedia_get", down)
    monkeypatch.setattr(detector.websearch, "article_of", down)
    assert detector.name_meant("Modi") == (None, ())


@pytest.mark.parametrize("given, said", [
    (dict(text="Ambani is rich.", name="Ambani", others=("Mukesh Ambani", "Anil Ambani")), "could mean Mukesh Ambani or Anil Ambani"),
    (dict(text="India will win in 2027."), "hasn't happened yet"),
    (dict(text="Kolkata is the most beautiful city."), "depends on opinion"),
    (dict(text="Zorblax was founded in Pune.", name="Zorblax"), "found no Wikipedia article or trusted news report about \u201cZorblax\u201d"),
    (dict(text="Kohli owns a tiger.", article="Virat Kohli", missing=["tiger"], read=["Wikipedia: Virat Kohli"]), "never mentions \u201ctiger\u201d"),
    (dict(text="Modi visited Assam in 2027.", article="Narendra Modi", read=["Wikipedia: Narendra Modi"], snapshot="2026-12-01"), "from December 2026"),
    (dict(text="What does he eat?", read=["Wikipedia: Virat Kohli", "Wikidata: Virat Kohli"], question=True), "no sentence that clearly answers this"),
    (dict(text="Who ate the cake?", question=True), "searched Wikipedia and the news"),
    (dict(text="It rained.", article="Rain", read=["Wikipedia: Rain"], leaning="true"), "suggests this may be true"),
])
def test_the_reason_is_named(given, said):
    assert said in reasons.unproven(**given)


def test_an_open_claim_says_what_was_missing(library):
    evidence = [{"source": "Wikipedia: Narendra Modi", "url": "u", "snippet": "Modi was born and raised in Vadnagar.", "stance": "NOT ENOUGH INFO", "_scores": {}}]
    told = detector._explain("Modi owns a submarine.", "NOT ENOUGH INFO", evidence, False)
    assert told["result"] == "unclear" and "never mentions" in told["why"] and "submarine" in told["why"] and "quote" not in told
    plain = detector._plain_answer([{"label": "NOT ENOUGH INFO", "explanation": told}], "Not enough evidence")
    assert plain["answer"] == "Can't tell" and plain["summary"] == told["why"]


def test_an_open_question_never_shows_the_guess(library):
    guess = {"claims": [{"claim": "Modi was born in Delhi.", "evidence": [
        {"source": "Wikipedia: Narendra Modi", "url": "u", "snippet": "Modi was born and raised in Vadnagar.", "stance": "REFUTES"}]}]}
    told = main._no_answer("where was modi born?", guess)
    assert "Wikipedia's article on Narendra Modi" in told["plain"]["summary"] and "Delhi" not in str(told)
    assert told["closest"]["quote"].endswith("Vadnagar.")


def test_short_answers_become_statements():
    assert chat._full_answer("where was modi born?", "Vadnagar.") == "Modi was born in Vadnagar."
    assert chat._full_answer("when was the red fort built?", "12 May 1639") == "The red fort was built on 12 May 1639."


def test_predictions_and_opinions_are_told_apart():
    assert "hasn't happened yet" in reasons.nothing_to_check("India will win.") and "opinion" in reasons.nothing_to_check("Cats are lovely.")


def test_a_name_in_small_letters_is_still_a_name(library):
    assert detector._question_subject("who is cm yogi ?", "cm yogi") == "Yogi Adityanath"
    assert detector.question_passages("who is cm yogi ?")[0][0] == "Wikipedia: Yogi Adityanath"


def test_todays_leader_does_not_refute_a_former_one():
    def item(stance, entailment, contradiction, fresh=False):
        return {"stance": stance, "_fresh": fresh, "source": "Wikidata: Delhi" if fresh else "Wikipedia: Arvind Kejriwal",
                "_scores": {"entailment": entailment, "neutral": 0.0, "contradiction": contradiction}}
    evidence = [item("REFUTES", 0.0, 0.99, True), item("SUPPORTS", 0.99, 0.0)]
    told = lambda claim: detector._fresh_override(claim, "CONFLICTING", 0.5, evidence)[0]
    assert told("Kejriwal was the chief minister of Delhi.") == "SUPPORTS"
    assert told("Kejriwal is the current chief minister of Delhi.") == "REFUTES"


def test_who_somebody_is_comes_from_their_own_article(library, monkeypatch):
    assert detector.who_is("who is cm yogi ?") == ("Yogi Adityanath is an Indian monk and politician.", ("Yogi Adityanath", "u"), "")
    assert detector.who_is("who is the wife of modi?") is None and detector.who_is("when was modi born?") is None
    monkeypatch.setattr(main, "analyze_text", lambda text, given=None: {"plain": {"answer": "Likely REAL", "tone": "real"}, "claims": []})
    told = main.answer_question("who is cm yogi ?", "Yogi Anand is the Chief Minister of Jharkhand.")
    assert told["reply"] == "Yogi Adityanath is an Indian monk and politician." and "own article, Yogi Adityanath" in told["said"]


def test_introductions():
    rahul = "Rahul Gandhi (Hindi: (raahul); born 19 June 1970) is an Indian politician. He is a member of the Congress."
    assert subjects.introduced(rahul, "Rahul Gandhi") == "Rahul Gandhi is an Indian politician."
    assert subjects.introduced("The list shows things. It is long.", "Rahul Gandhi") == ""


def test_several_people_of_one_name_are_listed(library, monkeypatch):
    monkeypatch.setattr(detector, "name_meant", lambda name: (None, ("Mukesh Ambani", "Anil Ambani")) if "ambani" in name.casefold() else (None, ()))
    monkeypatch.setattr(detector, "_page_titled", lambda name: ("Ambani", "u", "0") if name == "Ambani" else None)      # the surname's page
    told = main.answer_question("who is ambani?", "Ambani is Ajit Singh.")
    assert not told.get("reply") and "could mean Mukesh Ambani or Anil Ambani" in told["plain"]["summary"] and "Ajit" not in str(told)
