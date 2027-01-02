"""Who holds an office now: the opening of a person's own article says it, an old report does not."""
import pytest

import offices

AMAZON = offices.asked("who is the CEO of Amazon?")


@pytest.mark.parametrize("question, role, org", [
    ("who is the CEO of Amazon?", "CEO", "Amazon"), ("who is Amazon's CEO?", "CEO", "Amazon"), ("Who is the current prime minister of the UK?", "prime minister", "United Kingdom"),
    ("who is the finance minister of India?", "finance minister", "India"), ("who is the secretary general of the United Nations?", "secretary general", "United Nations"),
])
def test_questions_about_an_office(question, role, org):
    office = offices.asked(question)
    assert (office.role, office.org) == (role, org)


@pytest.mark.parametrize("question", ["who was the CEO of Apple?", "who is the first president of India?", "who is Narendra Modi?", "who is the wife of Obama?",
                                      "who was the prime minister of the United Kingdom during World War II?", "who is the captain of the India national cricket team?"])
def test_other_questions_are_left_alone(question):
    assert offices.asked(question) is None


@pytest.mark.parametrize("claim, who", [("Jeff Bezos is the CEO of Amazon.", "Jeff Bezos"), ("Justin Trudeau is currently the prime minister of Canada.", "Justin Trudeau"),
                                        ("Jeff Bezos was the CEO of Amazon.", None), ("Jeff Bezos is the founder of Amazon.", None), ("Indira Gandhi is the first woman prime minister of India.", None)])
def test_claims_about_an_office(claim, who):
    found = offices.claimed(claim)
    assert (found[0] if found else None) == who


@pytest.mark.parametrize("question, opening, now", [
    ("who is the CEO of Amazon?", ["Andrew R. Jassy (born January 13, 1968) is an American business executive who is the president and chief executive officer of Amazon since July 2021."], 2),
    ("who is the CEO of Amazon?", ["Jeffrey Preston Bezos (born January 12, 1964) is an American businessman, and the founder, executive chairman, and former president and CEO of Amazon, the world's largest e-commerce company."], 0),
    ("who is the prime minister of Canada?", ["Justin Trudeau (born December 25, 1971) is a Canadian politician who served as the 23rd prime minister of Canada from 2015 to 2025."], 0),
    ("who is the CEO of Apple?", ["Tim Cook (born November 1, 1960) is an American business executive who served as the chief executive officer (CEO) of Apple from August 24, 2011, to August 31, 2026, and has been the company's executive chairman since September 1, 2026."], 0),
    ("who is the secretary general of the United Nations?", ["António Guterres (born 30 April 1949) is a Portuguese politician who, since 2017, has served as the ninth secretary-general of the United Nations."], 2),
    ("who is the chief justice of India?", ["Surya Kant (born 10 February 1962) is an Indian jurist and the 53rd Chief Justice of India."], 1),
    ("who is the CEO of Amazon?", ["Aicha Evans (born 1969) is an American chief executive officer of Amazon's self-driving car subsidiary Zoox."], None),
    ("who is the CEO of Twitter?", ["Kyamagero (born 1989) is also the founder and CEO of ManCaveUg, a Twitter/X space he hosts every Saturday."], None),
    ("who is the prime minister of India?", ["Shaktikanta Das (born 26 February 1957) is an Indian bureaucrat currently serving as the 16th Principal Secretary to the Prime Minister of India."], None),
    ("who is the prime minister of Canada?", ["Kim Campbell (born 1947) is a politician.", "Campbell is the first and only female prime minister of Canada."], None),
    ("who is the president of France?", ["Brigitte Macron (born 13 April 1953) is a French former teacher.", "She is married to Emmanuel Macron, who has served as President of France since 14 May 2017."], None),
    ("who is the king of the United Kingdom?", ["Lorelei King (born 1953) is an American actress who has been based in the United Kingdom since 1981."], None),
    ("who is the finance minister of India?", ["Jayant Patil (born 1962) is an Indian politician.", "He is the longest-serving Finance Minister of Maharashtra."], None),
])
def test_a_persons_own_article_says_who_holds_it_now(question, opening, now):
    assert offices.holds(opening, offices.asked(question))[0] == now


def test_a_long_sentence_is_read_at_once():
    import time
    start = time.time()
    offices.holds(["He (born 1950) is the CEO of " + "one large company and " * 400 + "Amazon."], AMAZON)
    assert time.time() - start < 1


def test_the_pope_is_the_head_of_the_church():
    office = offices.asked("who is the pope?")
    assert offices.holds(["Pope Leo XIV (born Robert Francis Prevost; September 14, 1955) is the head of the Catholic Church and sovereign of Vatican City."], office)[0] == 1
    assert offices.title_of(office) == "the pope"


def proof(source, snippet):
    return {"source": source, "snippet": snippet, "stance": "SUPPORTS"}


@pytest.mark.parametrize("question, reply, item, now", [
    ("who is the CEO of Twitter?", "Jack Dorsey is the CEO of Twitter.", proof("News: Magazine", "Twitter Names Co-Founder Jack Dorsey As New CEO"), False),
    ("who is the prime minister of Canada?", "Mark Carney is the prime minister of Canada.", proof("Wikidata: Canada", "The head of government of Canada is Mark Carney."), True),
    ("who is the CEO of Twitter?", "Jack Dorsey is the CEO of Twitter.", proof("Wikipedia: Jack Dorsey", "Dorsey is a businessman who has been the CEO of Twitter since 2030."), True),
    ("who is the CEO of Amazon?", "Jeff Bezos is the CEO of Amazon.", proof("Wikipedia: Amazon Prime Air", "In 2013, Amazon CEO Jeff Bezos revealed plans."), False),
    ("who is the CEO of Infosys?", "S. Ramadorai was the CEO of Infosys.", proof("Wikipedia: S. Ramadorai", "S. Ramadorai is an executive who was formerly the CEO of Infosys."), False),
    ("who is the prime minister of Bangladesh?", "The Prime Minister of Bangladesh is Sheikh Hasina.", proof("Wikipedia: Prime Minister of Bangladesh", "Sheikh Hasina is the current prime minister of Bangladesh."), False),
])
def test_an_old_report_does_not_say_who_holds_it_now(question, reply, item, now):
    import main
    assert main._says_it_now({"reply": reply, "claims": [{"evidence": [item]}]}, offices.asked(question)) is now


def scored(source, snippet, published=""):
    scores = {"entailment": 0.95, "neutral": 0.05, "contradiction": 0.0}
    return {"source": source, "url": source, "snippet": snippet, "stance": "SUPPORTS", "scores": scores, "_scores": scores, "_published": published}


def test_a_former_holder_is_refuted_by_their_own_article(monkeypatch):
    import detector
    page = ("Justin Trudeau", "u", "1")
    text = "Justin Trudeau (born December 25, 1971) is a Canadian politician who served as the 23rd prime minister of Canada from 2015 to 2025."
    monkeypatch.setattr(detector.wikilocal, "get", lambda: object())
    monkeypatch.setattr(detector, "name_meant", lambda who: (None, ()))
    monkeypatch.setattr(detector, "_page_titled", lambda name: page)
    monkeypatch.setattr(detector, "_opening", lambda page_id, length=700: text)
    old = scored("Wikipedia: Foreign policy", "In January 2023, Canadian prime minister Justin Trudeau traveled to Mexico.")
    out = detector._holds_office("Justin Trudeau is the prime minister of Canada.", [old])
    assert out[0]["stance"] == "REFUTES" and "from 2015 to 2025" in out[0]["snippet"]
    assert out[1]["_scores"]["entailment"] == 0
    assert detector._holds_office("Justin Trudeau was the prime minister of Canada.", [old]) == [old]


@pytest.mark.parametrize("source, snippet, published, counts", [
    ("News: A", "Twitter Names Co-Founder Jack Dorsey As New CEO", "2015-10-05", False),
    ("News: B", "Jack Dorsey steps down as Twitter CEO", "today", False),
    ("News: C", "Twitter CEO Jack Dorsey opens an office", "", False),
    ("News: D", "Twitter CEO Jack Dorsey opens an office", "today", True),
    ("Wikipedia: Twitter, Inc.", "Twitter was created by Jack Dorsey, who was its first CEO.", "", False),
    ("Wikipedia: Twitter, Inc.", "Jack Dorsey is the current CEO of Twitter.", "", True),
    ("Wikidata: Twitter", "The chief executive officer of Twitter is Jack Dorsey.", "", True),
])
def test_old_news_is_no_proof_of_today(monkeypatch, source, snippet, published, counts):
    import detector
    monkeypatch.setattr(detector.wikilocal, "get", lambda: object())
    monkeypatch.setattr(detector, "name_meant", lambda who: (None, ()))
    monkeypatch.setattr(detector, "_page_titled", lambda name: None)
    monkeypatch.setattr(detector, "holder_of", lambda office: None)
    day = detector.date.today().isoformat() if published == "today" else published
    others = [scored("News: E", snippet, day)] if source.startswith("News:") else []
    out = detector._holds_office("Jack Dorsey is the CEO of Twitter.", [scored(source, snippet, day), *others])
    assert (out[0]["_scores"]["entailment"] > 0) is counts
    if others:      # one outlet alone may have put a new date on an old story
        assert detector._holds_office("Jack Dorsey is the CEO of Twitter.", [scored(source, snippet, day)])[0]["_scores"]["entailment"] == 0


def test_the_head_of_a_branch_is_not_the_head_of_it_all():
    office = offices.asked("who is the pope?")
    assert offices.holds(["Bejoy D'Cruze (born 1956) is a prelate.", "He is the current head of the Catholic Church in Bangladesh."], office)[0] is None
    assert offices.holds(["He (born 1960) was named and has been the CEO of Amazon in July 2021."], AMAZON)[0] is not None


def test_the_king_says_nothing_about_the_prime_minister(monkeypatch):
    import detector
    text = "Andy Burnham (born 7 January 1970) is a British politician who has served as Prime Minister of the United Kingdom since July 2026."
    monkeypatch.setattr(detector.wikilocal, "get", lambda: object())
    monkeypatch.setattr(detector, "name_meant", lambda who: (None, ()))
    monkeypatch.setattr(detector, "_page_titled", lambda name: ("Andy Burnham", "u", "1"))
    monkeypatch.setattr(detector, "_opening", lambda page_id, length=700: text)
    scores = {"entailment": 0.0, "neutral": 0.0, "contradiction": 1.0}
    row = lambda snippet: {"source": "Wikidata: United Kingdom", "url": "w", "snippet": snippet, "stance": "REFUTES", "scores": scores, "_scores": scores, "_fresh": True}
    king = detector._holds_office("Andy Burnham is the prime minister of the United Kingdom.", [row("The head of state (such as the president or monarch) is Charles III.")])
    newer = detector._holds_office("Andy Burnham is the prime minister of the United Kingdom.", [row("The head of government (such as the prime minister) is Jane Doe.")])
    assert king[0]["stance"] == "SUPPORTS" and king[1]["_scores"]["contradiction"] == 0
    assert newer[1]["_scores"]["contradiction"] == 1


def test_the_right_date_is_confirmed_by_the_things_own_article(monkeypatch):
    import detector
    said = "RMS Lusitania was a British ocean liner launched by the Cunard Line in 1906."
    monkeypatch.setattr(detector.wikilocal, "get", lambda: object())
    monkeypatch.setattr(detector, "when_it_happened", lambda question: ("It was launched in 1906.", [(3.0, ("RMS Lusitania", "u"), said, None)], {"1906"}))
    scores = {"entailment": 0.0, "neutral": 0.0, "contradiction": 1.0}
    province = {"source": "Wikipedia: Lusitania", "url": "p", "snippet": "Lusitania was a Roman province.", "stance": "REFUTES", "scores": scores, "_scores": scores}
    right = detector._own_article_says("The Lusitania was launched in 1906.", [province])
    wrong = detector._own_article_says("The Lusitania was launched in 1915.", [province])
    assert right[0]["stance"] == "SUPPORTS" and right[1]["_scores"]["contradiction"] == 0
    assert wrong[0]["stance"] == "REFUTES"


@pytest.mark.parametrize("question, opening, now", [
    ("who is the prime minister of Bangladesh?", ["Zaima Rahman (born 26 October 1995) is a Bangladeshi barrister.", "Her father, Tarique Rahman, is the current Prime Minister of Bangladesh."], None),
    ("who is the president of Brazil?", ["Afonso Pena International Airport is the main airport serving Curitiba.", "Since July 15, 1985 it is named after Afonso Pena (1847\u20131909), the 6th President of Brazil."], None),
    ("who is the president of Brazil?", ["Lula da Silva (born 27 October 1945) is a Brazilian politician, trade unionist, and former metalworker who has served as the 39th president of Brazil since 2023."], 2),
    ("who is the CEO of Nike?", ["Elliott Hill, born 2 October 1963, is the president and CEO of Nike."], 1),
])
def test_the_sentence_must_be_about_the_person(question, opening, now):
    assert offices.holds(opening, offices.asked(question))[0] == now


def test_the_longest_serving_one_is_not_serving_now():
    sentences = ["Sheikh Hasina (born 28 September 1947) is a Bangladeshi politician who twice served as the Prime Minister of Bangladesh from 1996 to 2001 and again from 2009 until her resignation in 2024.",
                 "She is Bangladesh's longest-serving prime minister and the longest-serving female head of government in history."]
    assert offices.holds(sentences, offices.asked("who is the prime minister of Bangladesh?"))[0] == 0
    shah = ["Amit Shah (born 22 October 1964) is an Indian politician who has served as the 31st Minister of Home Affairs since 2019, the longest-serving holder of the office in Indian history."]
    assert offices.holds(shah, offices.asked("who is the home minister of India?"))[0] == 2


@pytest.mark.parametrize("question, opening, now", [
    ("who is the CEO of Meta?", ["Mark Zuckerberg (born May 14, 1984) is an American businessman who co-founded Facebook and its parent company Meta Platforms.", "He is its chairman, chief executive officer (CEO), and controlling shareholder."], 1),
    ("who is the CEO of AMD?", ["Lisa Su (born November 7, 1969) is a business executive who has been the president and CEO of the American semiconductor company AMD since 2014."], 2),
    ("who is the prime minister of Pakistan?", ["Shehbaz Sharif (born 23 September 1951) is a Pakistani politician who has served as the prime minister of Pakistan since 2024, having previously served from 2022 to 2023."], 2),
    ("who is the defence minister of India?", ["Rajnath Singh (born 10 July 1951) is an Indian politician who is serving as the 29th Minister of Defence since 2019 and as the Deputy Leader of the House, Lok Sabha since 2014."], 2),
    ("who is the defence minister of India?", ["Sunil Sharma is an Indian politician.", "Sharma is considered a close aide of Chief Minister Yogi Adityanath, Defence Minister Rajnath Singh."], None),
    ("who is the prime minister of Israel?", ["Yigal Amir (born May 31, 1970) is an Israeli murderer who assassinated the incumbent prime minister of Israel, Yitzhak Rabin, on November 4, 1995."], None),
    ("who is the chief minister of Kerala?", ["Methil Devika (born 1976) is a dancer.", "She is currently doing Kerala Chief minister's Nava Kerala Post Doctoral Fellowship."], None),
])
def test_other_ways_of_saying_it(question, opening, now):
    assert offices.holds(opening, offices.asked(question))[0] == now


@pytest.mark.parametrize("question, opening", [
    ("who is the CEO of Intel?", ["Renée James (born 1964) was the president of Intel.", "She founded Ampere Computing in October 2017, is currently its Chairman and CEO."]),
    ("who is the president of India?", ["A. A. Rahim (born 1980) is an Indian politician.", "He is currently officiating as the all India president of Democratic Youth Federation of India."]),
])
def test_the_head_of_something_else(question, opening):
    assert offices.holds(opening, offices.asked(question))[0] is None


def test_a_governor_of_long_ago():
    said = ["Francis Lubbock (October 16, 1815) was a politician.", "He was a key player in Texas politics, serving as the 6th lieutenant governor of Texas and later the 9th governor of Texas during the Civil War."]
    assert not offices.holds(said, offices.asked("who is the governor of Texas?"))[0]


def test_the_first_woman_to_hold_it_may_have_left():
    said = ["Anandiben Patel (born 21 November 1941) is an Indian politician.", "She has served as the first and to date, the only female Chief Minister of Gujarat."]
    assert not offices.holds(said, offices.asked("who is the chief minister of Gujarat?"))[0]


def test_countries_with_an_article():
    assert offices.title_of(offices.asked("who is the king of the Netherlands?")) == "the king of the Netherlands"
