"""How tall, high, long or deep: the thing's own article, its current size, and the unit asked for."""
import chat
import detector
import main
import measures
import pytest
import websearch

TOWER = ["The Eiffel Tower is a wrought-iron tower on the Champ de Mars in Paris, France.",
         "The tower is 330 m tall, about the same height as an 81-storey building, and the tallest structure in Paris.",
         "Prior to its construction, no structure had ever been built to a height of 300 m.",
         "A television antenna was first installed on the tower in 1957, increasing its height by 18.7 m.",
         "Two years later Franz Reichelt jumped from the first level of the tower (a height of 57 m)."]
TEXAS = ["Texas's Eiffel Tower is a landmark in the city of Paris, Texas.",
         "It is a rough scale model of the Eiffel Tower in Paris, France; at 65 ft in height, it is roughly one-sixteenth of the original."]


@pytest.fixture
def library(monkeypatch):
    """A small Wikipedia with the tower and its copy, and the record of the real one."""
    pages = {"Eiffel Tower": TOWER, "Eiffel Tower (Paris, Texas)": TEXAS}
    titles = list(pages)

    class Local:
        page = lambda self, page_id: (titles[page_id], "u", page_id, " ".join(pages[titles[page_id]]))
        search = lambda self, *_, **__: [(title, "u", place) for place, title in enumerate(titles)][::-1]
        title_of = lambda self, name: next((title for title in titles if title.casefold() == name.casefold()), "")
        _doc_count = lambda self, term: 1
    local = Local()
    monkeypatch.setattr(detector.wikilocal, "get", lambda: local)
    monkeypatch.setattr(detector, "_page_titled", lambda name: next(
        ((title, "u", place) for place, title in enumerate(titles) if title.casefold() == (name or "").casefold()), None))
    monkeypatch.setattr(detector, "WEB_SEARCH", True)
    monkeypatch.setattr(websearch, "article_of", lambda name: "")
    monkeypatch.setattr(websearch, "sizes", lambda title, *_: ("w", [(330.0, True)] if title == "Eiffel Tower" else []))
    detector._size_of.cache_clear()
    yield
    detector._size_of.cache_clear()


@pytest.mark.parametrize("question, kind, subject, unit", [
    ("How tall is the Eiffel Tower in feet ?", "tall", "the Eiffel Tower", "feet"),
    ("How tall is the Eiffel Tower in feet in paris ?", "tall", "the Eiffel Tower in paris", "feet"),
    ("i mean Eiffel tower height in feet ?", "tall", "Eiffel tower", "feet"),
    ("What is the length of the Nile in km?", "long", "the Nile", "kilometres"),
    ("height of qutub minar?", "tall", "qutub minar", ""),
    ("how deep is lake baikal", "deep", "lake baikal", ""),
])
def test_what_is_asked(question, kind, subject, unit):
    assert measures.asked(question) == (kind, subject, unit)


@pytest.mark.parametrize("question", [
    "How long is a football match?", "how tall is it in feet?", "how deep is your love", "How tall are you?", "Is the Eiffel Tower 330 metres tall?",
    "How long was the war?", "Who built the Eiffel Tower in Paris?", "What is the average height of a man?", "The Nile is 6,650 km long.", "How far is the Moon from the Earth?"])
def test_other_messages_are_not_sizes(question, library):
    size = measures.asked(question)
    assert size is None or detector.size_of(question) is None


@pytest.mark.parametrize("question", ["How tall is the Eiffel Tower in feet ?", "How tall is the Eiffel Tower in feet in paris ?", "i mean Eiffel tower height in feet ?"])
def test_the_tower_in_paris_answers_not_its_copy_in_texas(question, library):
    statement, page, sentence, metres = detector.size_of(question)
    assert statement == "The Eiffel Tower is 330 metres tall." and page[0] == "Eiffel Tower" and metres == 330
    assert "330 m tall" in sentence
    read = chat.understand(question)        # without the language model
    assert read["kind"] == "question" and "Eiffel" in read["question"]


def test_a_tower_in_another_place_is_another_tower(library):
    assert detector.size_of("How tall is the Eiffel Tower in Texas?") is None
    asked, found = detector.number_sentences("How tall is the Eiffel Tower?", every=True)
    assert found and {page[0] for _, page, _, _ in found} == {"Eiffel Tower"}
    asked, found = detector.number_sentences("How tall is the Eiffel Tower of Paris, Texas?", every=True)
    assert "Eiffel Tower (Paris, Texas)" in {page[0] for _, page, _, _ in found}


def test_an_old_size_is_not_the_answer():
    pages = ["In 1856 the peak was given the height of 29002 ft.", "The new official height is 8,848.86 metres."]
    found = measures.given("high", "Mount Everest", pages)
    assert measures.best(found, [(8848.86, True)]).number == "8,848.86"
    assert measures.best(measures.given("tall", "Eiffel Tower", TOWER[2:]), [(330.0, True)]) is None      # only its old height is left


def test_parts_and_bases_are_not_the_thing():
    taj = ["The Taj Mahal is a mausoleum in Agra.", "It is a white marble structure standing on a 6 m high square plinth with sides measuring 95.5 m in length."]
    assert measures.best(measures.given("tall", "Taj Mahal", taj), []) is None
    amazon = ["It has a recognized length of 6,400 km, but its length varies from 6,575 to 7,062 km."]
    assert measures.best(measures.given("long", "Amazon River", amazon), []).metres == 6_400_000


def test_the_answer_is_given_in_the_unit_asked_for():
    said, note = measures.converted("The Eiffel Tower is 330 metres tall.", "feet")
    assert said == "The Eiffel Tower is about 1,083 feet (330 metres) tall." and "330 metres" in note and "1,083" in note
    assert measures.converted("The Moon is about 378,000 km from Earth.", "miles")[0] == "The Moon is about 234,878 miles (378,000 kilometres) from Earth."
    assert measures.converted("The statue is 30 m high, excluding its 8 m pedestal.", "feet")[0] == (
        "The statue is about 98.4 feet (30 metres) high, excluding its 26.2 feet (8 metres) pedestal.")
    assert measures.converted("Big Ben is 316 feet tall.", "feet") is None and measures.converted("It is tall.", "feet") is None
    assert measures.converted("The Eiffel Tower is 330 metres tall.", "") is None


def test_a_size_only_the_record_gives():
    assert measures.on_record("tall", "Taj Mahal", [(73.0, False)]).sentence == "The height of Taj Mahal is 73 metres."
    assert measures.on_record("long", "Nile", [(2850000.0, False), (6650000.0, True)]).number == "6,650"
    assert measures.on_record("tall", "Empire State Building", [(453.0, False), (381.0, False)]) is None
    assert measures.differs("The Nile is 7,088 km long.", [(6650000.0, True)]) == ("Sources differ: Wikidata gives 6,650 kilometres.", 7088 / 6650)
    assert measures.differs("The Eiffel Tower is 330 metres tall.", [(330.0, True)]) == ("", 1)
    assert measures.differs("The outer wall of Angkor Wat is 4.5 m high.", [(65.0, False)])[1] > 10
    assert measures.converted("The reef is over 2300 kilometres long.", "miles")[0] == "The reef is over 1,429 miles (2300 kilometres) long."


def test_in_feet_continues_the_last_question():
    assert measures.continued("in feet ?", ["How tall is the Eiffel Tower?"]) == "How tall is the Eiffel Tower in feet?"
    assert measures.continued("and in miles?", ["how long is the nile", "ok"]) == "How long is the nile in miles?"
    assert measures.continued("in paris?", ["How tall is the Eiffel Tower?"]) == "" and measures.continued("in feet?", ["Who wrote Hamlet?"]) == ""


def test_the_whole_answer(library, monkeypatch):
    checked = []

    def analyze(text, given=None):
        checked.append((text, given))
        return {"plain": {"answer": "Likely REAL", "tone": "real"}, "claims": [{"claim": text, "evidence": [
            {"source": "Wikipedia: Eiffel Tower", "url": "u", "stance": "SUPPORTS", "snippet": given[1][0][2]}]}]}
    monkeypatch.setattr(main, "analyze_text", analyze)
    out = main.answer_question("How tall is the Eiffel Tower in feet ?", "The Eiffel Tower is 984 feet tall.")
    assert out["reply"] == "The Eiffel Tower is about 1,083 feet (330 metres) tall." and out["question"] == "How tall is the Eiffel Tower in feet ?"
    assert [text for text, _ in checked] == ["The Eiffel Tower is 330 metres tall."]       # never the 984 feet from memory


def test_the_size_of_a_part_is_no_answer(library, monkeypatch):
    monkeypatch.setattr(detector, "size_of", lambda question: None)
    monkeypatch.setattr(main, "_answer_question", lambda question, drafted: {
        "reply": "The first level of the Eiffel Tower is 57 m high.", "plain": {"answer": "Likely REAL", "tone": "real"}, "claims": []})
    out = main.answer_question("How high is the Eiffel Tower?", "")
    assert out["plain"]["answer"] == "Can't tell" and not out.get("reply")


def test_a_record_alone_never_beats_the_article(monkeypatch):
    monkeypatch.setattr(detector, "size_of", lambda question: (
        "Tokyo Tower is 399.6 metres tall.", ("Wikidata: Tokyo Tower", "w"), "The height of Tokyo Tower is 399.6 metres.", 399.6))
    evidence = [{"source": "Wikidata: Tokyo Tower", "url": "w", "stance": "SUPPORTS", "snippet": "The height of Tokyo Tower is 399.6 metres."}]
    monkeypatch.setattr(main, "analyze_text", lambda text, given=None: {"plain": {"answer": "Likely REAL", "tone": "real"}, "claims": [{"claim": text, "evidence": evidence}]})
    assert main._size_answer("How tall is Tokyo Tower?")["reply"] == "Tokyo Tower is 399.6 metres tall."
    evidence.append({"source": "Wikipedia: Tokyo Tower", "url": "u", "stance": "REFUTES", "snippet": "Tokyo Tower is 332.9 metres tall."})
    assert main._size_answer("How tall is Tokyo Tower?") is None


def test_a_doubted_size_is_no_answer():
    loch = ["A 2016 survey claimed to have discovered a crevice extending to a depth of 889 ft, but further research determined this to be a sonar anomaly."]
    stated = measures.given("deep", "Loch Ness", loch)
    assert measures.best(stated, [(272.0, False)]) is None and stated[0][2]      # the record repeats it: not used alone either
    howrah = ["The bridge was then 1528 ft long and 62 ft wide."]
    assert measures.best(measures.given("long", "Howrah Bridge", howrah), []) is None


def test_over_a_mile_in_brackets_is_read():
    canyon = ["The Grand Canyon is 277 mi long, up to 18 mi wide and attains a depth of over a mile (6093 ft)."]
    assert round(measures.best(measures.given("deep", "Grand Canyon", canyon), [(1300.0, False)]).metres) == 1857      # not Wikidata's 1,300
