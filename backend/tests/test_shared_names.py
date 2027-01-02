"""Wrong answers found on 2 January 2027: things that share a name, "not mentioned" read as "false", and how long something lasted."""
import pytest

import citizenship
import detector
import judge
import lasting
import llm
import wikilocal

YES, NO, OPEN = ((0.95, 0.04, 0.01), (0.01, 0.04, 0.95), (0.05, 0.9, 0.05))


def scores(values):
    return dict(zip(("entailment", "neutral", "contradiction"), values))


def item(title, text, values):
    return {"source": f"Wikipedia: {title}", "url": f"https://example.org/{title}", "snippet": text, "stance": "NEUTRAL", "scores": scores(values),
            "_scores": scores(values), "_primary": False, "_fresh": False, "_title": title}


class Copy:
    """A small Wikipedia: {title: text}."""
    def __init__(self, pages):
        self.pages = pages

    def _all(self, wanted):
        return [(title, f"https://example.org/{title}", title) for title in sorted(self.pages) if wanted(title.casefold())]

    def has_title(self, name):
        return bool(self.title_of(name))

    def title_of(self, name):
        return next((title for title in self.pages if title.casefold() == name.casefold()), "")

    def variants(self, name, limit=40):
        name = name.casefold()
        return self._all(lambda title: title == name or title.startswith(name + " ("))[:limit]

    def numbered(self, name, limit=40):
        return self._all(lambda title: title.startswith(name.casefold() + " of "))[:limit]

    def search(self, query, limit=3):
        return self._all(lambda title: title == query.casefold())

    def page(self, page_id):
        return (page_id, page_id, "", self.pages[page_id])


@pytest.fixture
def wikipedia(monkeypatch):
    def use(pages, says):
        copy = Copy(pages)
        answer = lambda premises, _: [scores(says(premise)) for premise in premises]
        monkeypatch.setattr(wikilocal, "get", lambda: copy)
        monkeypatch.setattr(detector, "_similarities", lambda claim, sentences: [1.0 - n / 100 for n, _ in enumerate(sentences)])
        monkeypatch.setattr(detector, "_nli_batch", answer)
        monkeypatch.setattr(detector, "_score_passages", lambda claim, found: [{**one, "_scores": answer([one["snippet"]], claim)[0]} for one in found])
        for cached in (detector._opening_title, detector._wikipedia_subject, detector._titled_span, detector._name_meant, detector._cached_wikipedia_search):
            getattr(cached, "cache_clear", lambda: None)()
        return copy
    yield use
    detector._cached_wikipedia_search.cache_clear()
    detector._name_meant.cache_clear()


SCANDAL = {"Scandal (Australian band)": "Scandal were an Australian pop rock band.", "Scandal (American band)": "Scandal is an American rock band.",
           "Scandal (1989 film)": "Scandal is a 1989 British drama film."}


def label(evidence):
    return detector._aggregate_stance([one["_scores"] for one in evidence])[0]


def test_one_thing_of_that_name_saying_yes_outweighs_the_others(wikipedia):
    wikipedia(SCANDAL, lambda text: YES if "American" in text else NO)
    found = detector._any_of_that_name("Scandal is a band from America.", [item("Scandal (Australian band)", SCANDAL["Scandal (Australian band)"], NO)])
    assert label(found) == "SUPPORTS" and found[0]["source"] == "Wikipedia: Scandal (American band)"


def test_a_no_stays_when_nothing_of_that_name_says_yes(wikipedia):
    wikipedia(SCANDAL, lambda text: NO)
    evidence = [item("Scandal (Australian band)", SCANDAL["Scandal (Australian band)"], NO)]
    assert detector._any_of_that_name("Scandal is a band from Japan.", evidence) is evidence


def test_nearly_a_yes_takes_the_denial_away_but_proves_nothing(wikipedia):
    pages = {"Lost (song)": "Lost is a song by an American singer.", "Lost (TV series)": "Lost is an American television series."}
    wikipedia(pages, lambda text: (0.5, 0.45, 0.05) if "series" in text else NO)
    found = detector._any_of_that_name("Lost is an American drama.", [item("Lost (song)", pages["Lost (song)"], NO)])
    assert label(found) == "NOT ENOUGH INFO" and [one["_title"] for one in found] == ["Lost (TV series)"]


def test_its_own_article_saying_no_is_final(wikipedia):
    pages = {"Titanic": "The Titanic was a British ship.", "Titanic (film)": "Titanic is an American film."}
    wikipedia(pages, lambda text: YES)
    evidence = [item("Titanic", pages["Titanic"], NO)]
    assert detector._any_of_that_name("Titanic was an American ship.", evidence) is evidence


def test_kings_who_share_a_number(wikipedia):
    pages = {"Henry III": "Henry III may refer to:", "Henry III of England": "Henry III was the son of King John.", "Henry III of Luxembourg": "Henry III succeeded his father, Conrad I."}
    wikipedia(pages, lambda text: YES if "John" in text else NO)
    found = detector._any_of_that_name("Henry III's father was King John.", [item("Henry III of Luxembourg", pages["Henry III of Luxembourg"], NO)])
    assert label(found) == "SUPPORTS" and found[0]["_title"] == "Henry III of England"


def test_another_one_of_that_name_does_not_prove_a_not(wikipedia):
    wikipedia(SCANDAL, lambda text: YES)
    evidence = [item("Scandal (Australian band)", "", OPEN)]
    assert detector._any_of_that_name("Scandal is not a film.", evidence) is evidence


def test_it_can_be_switched_off(wikipedia, monkeypatch):
    wikipedia(SCANDAL, lambda text: YES)
    monkeypatch.setitem(detector.FEATURES, "namesakes", False)
    evidence = [item("Scandal (Australian band)", "", NO)]
    assert detector._any_of_that_name("Scandal is a band from America.", evidence) is evidence


def test_the_longer_name_is_meant(wikipedia):
    wikipedia({"No Strings": "", "No Strings Attached (film)": "", "Great Depression": "", "The Great Depression (TV series)": ""}, lambda text: OPEN)
    assert detector._opening_title("No Strings Attached came out in January of 2011.") == "No Strings Attached"
    assert detector._opening_title("The Great Depression lasted ten years.") == "Great Depression"


def test_or_inside_a_name_does_not_cut_the_claim():
    assert detector._split_atomic_claims("Make It or Break It ended in May 14th, 2012.") == ["Make It or Break It ended in May 14th, 2012."]
    assert detector._split_atomic_claims("DNA, or deoxyribonucleic acid, is a molecule.") == ["DNA is a molecule."]
    assert detector._split_atomic_claims("DNA or deoxyribonucleic acid, is a molecule.") == ["DNA is a molecule."]


def test_a_people_is_not_the_subject():
    assert detector._named_subject("An American punk rock band made Kerplunk.") == "Kerplunk"
    assert detector._named_subject("Albert Einstein was born in Germany.") == "Albert Einstein"
    assert citizenship.only_a_people("American") and not citizenship.only_a_people("America") and not citizenship.only_a_people("Lost")


# ---- "not mentioned" is not "false" ----
CLAIM = "Honus Wagner had three children with his wife."
WAGNER = {"Honus Wagner": "Honus Wagner was an American baseball player. He was one of nine children of his parents. "
                          "In 1916 Wagner married and the couple had three daughters together."}


def read_again(monkeypatch, wikipedia, again):
    wikipedia(WAGNER, lambda text: OPEN)
    monkeypatch.setattr(llm, "can_judge", lambda: True)
    monkeypatch.setattr(llm, "chances", lambda prompt, words, _: dict(zip(words, again if "three daughters" in prompt else (0.02, 0.95, 0.03))))
    evidence = [item("Honus Wagner", "He was one of nine children of his parents.", OPEN)]
    return detector._judged({"_evidence": evidence, "_source_error": False, "claim": CLAIM, "normalized_claim": CLAIM, "label": "NOT ENOUGH INFO",
                             "confidence": 0.0, "evidence_status": "neutral", "evidence": detector._public_evidence(evidence)})


def test_a_false_is_turned_round_when_the_article_says_it_elsewhere(monkeypatch, wikipedia):
    result = read_again(monkeypatch, wikipedia, (0.97, 0.01, 0.02))
    assert result["label"] == "SUPPORTS" and "three daughters" in result["evidence"][0]["snippet"]
    assert len(result["evidence"]) == 1


def test_a_false_is_dropped_when_the_article_leans_the_other_way(monkeypatch, wikipedia):
    assert read_again(monkeypatch, wikipedia, (0.5, 0.4, 0.1))["label"] == "NOT ENOUGH INFO"


@pytest.mark.parametrize("again", [(0.01, 0.97, 0.02), (0.05, 0.3, 0.65)])
def test_a_false_stays_otherwise(monkeypatch, wikipedia, again):
    assert read_again(monkeypatch, wikipedia, again)["label"] == "REFUTES"


def test_a_false_stays_when_the_second_reading_is_not_possible(monkeypatch):
    monkeypatch.setattr(llm, "can_judge", lambda: True)

    def busy(*_):
        raise llm.Unavailable("busy")
    monkeypatch.setattr(llm, "chances", busy)
    assert judge.look_again(CLAIM, "Honus Wagner", ["A line."]) is None and judge.look_again(CLAIM, "Honus Wagner", []) is None


# ---- how long something lasted ----
CIVIL = "The American Civil War (April 12, 1861 – May 26, 1865; also known by other names) was fought in the United States."


def lasted(claim, *sentences, name="American Civil War"):
    said, known = lasting.claimed(claim), lasting.span(list(sentences), name)
    return lasting.agrees(said, known[0]) if said and known else None


@pytest.mark.parametrize("claim, right", [
    ("The American Civil War lasted 4 years.", True), ("The American Civil War lasted four years", True),
    ("The American Civil War lasted 4 decades.", False), ("The American Civil War lasted for over three years.", True),
    ("The American Civil War lasted less than a year.", False), ("The American Civil War lasted ten months.", False),
    ("The American Civil War lasted about five years.", None), ("The American Civil War did not last 4 years.", None),
    ("The American Civil War was fought in the United States.", None)])
def test_years_from_the_dates_in_the_article(claim, right):
    assert lasted(claim, CIVIL) is right


@pytest.mark.parametrize("name, sentence, right, wrong", [
    ("World War I", "World War I (28 July 1914 – 11 November 1918), or the First World War, was a global conflict.", "four years", "ten years"),
    ("Battle of Gettysburg", "The Battle of Gettysburg (July 1–3, 1863) was fought in Pennsylvania.", "three days", "a month"),
    ("Six-Day War", "The Six-Day War (5–10June 1967) was fought between Israel and its neighbours.", "six days", "six months"),
    ("Falklands War", "The Falklands War was a ten-week war in 1982.", "ten weeks", "five years"),
    ("Seven Years' War", "The Seven Years' War, 1756 to 1763, was a global conflict.", "seven years", "three years"),
    ("Siege of Leningrad", "The siege of Leningrad was a blockade of the city (present-day Saint Petersburg) from 1941 to 1944.", "over two years", "less than a month"),
    ("French Revolution", "The French Revolution began with the Estates General of 1789 and ended with the Coup on 9 November 1799.", "ten years", "50 years")])
def test_the_ways_an_article_gives_it(name, sentence, right, wrong):
    assert lasted(f"The {name} lasted {right}.", sentence, name=name) is True
    assert lasted(f"The {name} lasted {wrong}.", sentence, name=name) is False


def test_it_keeps_quiet_when_the_dates_are_not_plain():
    assert lasting.span(["Honus Wagner (February 24, 1874 – December 6, 1955) was an American baseball player and singer."], "Honus Wagner") is None
    assert lasting.span(["The Roman Republic (509 BC – 27 BC) was a state."], "Roman Republic") is None
    assert lasting.span(["The war was fought for land."], "Cod War") is None
    assert not lasting.an_event("Honus Wagner", ["Honus Wagner played baseball."])


def test_the_dates_decide_over_the_models_reading(wikipedia):
    wikipedia({"American Civil War": CIVIL}, lambda text: OPEN)
    wrongly = [item("American Civil War", "The war was long.", NO)]
    found = detector._how_long("The American Civil War lasted 4 years.", wrongly)
    assert label(found) == "SUPPORTS" and "1861" in found[0]["snippet"]
    assert label(detector._how_long("The American Civil War lasted 4 decades.", [item("American Civil War", "A war.", YES)])) == "REFUTES"
    assert detector._how_long("The American Civil War was long.", wrongly) is wrongly


def test_a_correction_must_be_about_the_whole_name(monkeypatch, wikipedia):
    """"West Indian ... National Front" is no correction about the Indian National Congress."""
    wikipedia({"Indian National Congress": "The Indian National Congress is a party."}, lambda text: NO)
    texts = ["Many were West Indian; National Front groups founded it.", "The Indian National Congress was not founded in India."]
    rows = lambda: [(text, {detector._stem(word) for word in text.casefold().replace(";", "").replace(".", "").split()}, ("A list", "https://example.org"))
                    for text in found]
    monkeypatch.setattr(detector, "_corrections", rows)
    found = texts[:1]
    assert detector._known_myth("The Indian National Congress was founded in India.", []) == []
    found = texts
    assert detector._known_myth("The Indian National Congress was founded in India.", [])[0]["snippet"] == texts[1]


# ---- the answer stands further down the article ----
def read_whole(monkeypatch, wikipedia, line=(0.97, 0.01, 0.02), yes="three daughters", checker=None, pages=WAGNER, claim=CLAIM, name="Honus Wagner"):
    """The found passage settles nothing; the article's own line is read by the judge (true, false, unknown) and by the checker."""
    wikipedia(pages, lambda text: (checker or YES) if yes in text else OPEN)
    monkeypatch.setattr(llm, "can_judge", lambda: True)
    monkeypatch.setattr(llm, "chances", lambda prompt, words, _: dict(zip(words, line if yes in prompt else (0.05, 0.05, 0.9))))
    evidence = [item(name, "An opening that settles nothing.", OPEN)]
    return detector._judged({"_evidence": evidence, "_source_error": False, "claim": claim, "normalized_claim": claim, "label": "NOT ENOUGH INFO",
                             "confidence": 0.0, "evidence_status": "neutral", "evidence": detector._public_evidence(evidence)})


def test_a_line_further_down_the_article_settles_it_and_is_shown(monkeypatch, wikipedia):
    result = read_whole(monkeypatch, wikipedia)
    assert (result["label"], result["decided_by"]) == ("SUPPORTS", "judge")
    assert "three daughters" in result["evidence"][0]["snippet"] and result["evidence"][0]["source"] == "Wikipedia: Honus Wagner"


def test_it_can_say_false_too(monkeypatch, wikipedia):
    assert read_whole(monkeypatch, wikipedia, line=(0.01, 0.97, 0.02), checker=NO)["label"] == "REFUTES"


@pytest.mark.parametrize("line, checker", [
    ((0.97, 0.01, 0.02), OPEN),                                                       # only the judge says so: a guess
    ((0.97, 0.01, 0.02), NO),                                                         # they disagree
    ((0.6, 0.1, 0.3), None),                                                          # the judge isn't sure
])
def test_both_models_must_read_the_line_the_same_way(monkeypatch, wikipedia, line, checker):
    assert read_whole(monkeypatch, wikipedia, line=line, checker=checker)["label"] == "NOT ENOUGH INFO"


def test_it_can_be_switched_off(monkeypatch, wikipedia):
    monkeypatch.setitem(detector.FEATURES, "own_article", False)
    assert read_whole(monkeypatch, wikipedia)["label"] == "NOT ENOUGH INFO"


def test_a_namesake_with_a_bracket_cannot_deny(monkeypatch, wikipedia):
    album = {"No Way Out (album)": "No Way Out is an album by Puff Daddy. It was released in the year 1997 by Bad Boy."}
    result = read_whole(monkeypatch, wikipedia, line=(0.01, 0.97, 0.02), yes="1997", checker=NO, pages=album,
                        claim="No Way Out was released in 1987.", name="No Way Out (album)")
    assert result["label"] == "NOT ENOUGH INFO"
