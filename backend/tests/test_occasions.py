"""When something happened and who wrote a work: the right article decides, not the language model's memory."""
import pytest

import detector
import main
import occasions


@pytest.mark.parametrize("question, thing, said", [
    ("When was the Titanic launched?", "the Titanic", "launched"),
    ("when did the Titanic sink?", "the Titanic", "sank"),
    ("In which year was Google founded?", "Google", "founded"),
    ("when did the construction of the Burj Khalifa begin?", "the Burj Khalifa", None),
])
def test_what_is_asked(question, thing, said):
    asked = occasions.when_asked(question)
    assert (asked[0], asked[2]) == (thing, said)


@pytest.mark.parametrize("question", ["when was Modi born?", "who launched the Titanic?", "when did the war end?", "how tall is it?"])
def test_other_questions_are_left_alone(question):
    assert occasions.when_asked(question) is None


def dates(sentences, thing="the Titanic", word="launched"):
    asked = occasions.when_asked(f"when was {thing} {word}?")
    return [one[2] for one in occasions.dated(sentences, asked[1], [thing.removeprefix("the ")])]


def test_only_the_things_own_event_counts():
    assert dates(["RMS Titanic was a liner that sank on 15 April 1912.", "Titanic was launched at 12:15 pm on 31 May 1911 in Belfast."]) == ["31 May 1911"]
    assert dates(["In 2013, YouTube launched a music award.", "YouTube was launched in 2005."], "YouTube") == ["2005"]
    assert dates(["Opened in 2010, the Green Line was Delhi Metro's fifth line."], "Delhi Metro", "opened") == []
    assert dates(["Opened on May 24, 1883, the Brooklyn Bridge was the first crossing."], "the Brooklyn Bridge", "opened") == ["24 May 1883"]
    assert dates(["An example is Microsoft Canada, which it established in 1985."], "Microsoft", "founded") == []
    assert dates(["Delhi Metro's first line was opened in 2002."], "Delhi Metro", "opened") == []
    assert dates(["X.", "A series of local BBC radio stations was established in 1967."], "the BBC", "founded") == []
    filler = ["Something else."] * 20
    assert dates([*filler, "It opened in 1894 and is 158 m tall."], "the Eiffel Tower", "opened") == []       # Blackpool Tower


def test_a_ship_is_launched_when_it_floats():
    assert dates(["Victory was ordered in 1758 and laid down in 1759.", "When Victory was finally floated out in 1765, she was laid up."], "Victory") == ["1765"]
    assert dates(["X."] * 20 + ["After floating out on 21 March 2003, the Queen Mary 2 was fitted out."], "the Queen Mary 2") == ["21 March 2003"]
    assert dates(["Bismarck was a battleship.", "Named after Otto von Bismarck, the ship was laid down in July 1936 and launched in February 1939."],
                 "the Bismarck") == ["1939"]
    sure = {"entailment": 0.9, "neutral": 0.1, "contradiction": 0.0}
    checked = detector._event_checked_scores("She was ordered in 1758 and laid down in 1759.", "HMS Victory was launched in 1759.", sure)
    assert checked["entailment"] < detector.BLOCKING_STANCE


def test_the_year_of_a_novel_is_not_the_year_it_sank():
    asked = occasions.when_asked("when did the Andrea Doria sink?")
    told = occasions.dated(["Andrea Doria finally sank on 26 July 1956.", "In Serpent (1999), Andrea Doria was sunk by a brotherhood."], asked[1], ["Andrea Doria"])
    assert [one[2] for one in told] == ["26 July 1956"]


def test_construction_of_another_building_does_not_count():
    asked = occasions.when_asked("when did construction of the Burj Khalifa begin?")
    told = lambda *sentences: [one[2] for one in occasions.dated(sentences, asked[1], ["Burj Khalifa"])]
    assert told("Construction of the Burj Khalifa began in 2004.") == ["2004"]
    assert told(*["Something else."] * 20, "Construction began in 1999 on the mall.") == []


def test_dates_that_disagree_settle_nothing():
    assert occasions.settled([(3, "a", "1911"), (2.9, "b", "31 May 1911")]) == "31 May 1911"
    assert occasions.settled([(3, "a", "1874"), (2.9, "b", "1914")]) == ""
    assert occasions.settled([]) == ""


def test_answers_read_well():
    assert occasions.happened("the Titanic", "launched", "31 May 1911") == "The Titanic was launched on 31 May 1911."
    assert occasions.happened("the Titanic", "sank", "1912") == "The Titanic sank in 1912."
    assert occasions.happened("the Burj Khalifa", None, "2004") == "Construction of the Burj Khalifa began in 2004."


@pytest.mark.parametrize("question, work", [
    ("who wrote Pather Panchali?", "Pather Panchali"), ("Who is the author of Hamlet?", "Hamlet"), ("who wrote the novel Dune?", "Dune"),
    ("who wrote the film Sholay?", ""), ("who directed Jaws?", ""), ("who wrote the song Imagine?", ""),
])
def test_which_work_is_asked(question, work):
    assert occasions.work_asked(question) == work


@pytest.mark.parametrize("sentences, work, book, name", [
    (["Dune is a 1965 science fiction novel by American author Frank Herbert."], "Dune", True, "Frank Herbert"),
    (["The Godfather is a crime novel by Italian American author Mario Puzo."], "The Godfather", True, "Mario Puzo"),
    (["Romeo and Juliet is a tragedy written by William Shakespeare about the romance between two young Italians from feuding families."],
     "Romeo and Juliet", True, "William Shakespeare"),
    (["Pinjar is a 1950 Punjabi novel written by notable Indian poet and novelist, Amrita Pritam."], "Pinjar", True, "Amrita Pritam"),
    (["Harry Potter is a series of seven fantasy novels written by British author J. K. Rowling."], "Harry Potter", False, "J. K. Rowling"),
    (["Pather Panchali is a 1955 drama film written and directed by Satyajit Ray.",
      "It is an adaptation of Bibhutibhushan Bandyopadhyay's 1929 Bengali novel of the same name."], "Pather Panchali", False, "Bibhutibhushan Bandyopadhyay"),
    (["Aparajito is a 1956 film directed by Satyajit Ray.", "It is adapted from Bibhutibhushan Bandyopadhyay's novel Pather Panchali and its sequel Aparajito."],
     "Aparajito", False, "Bibhutibhushan Bandyopadhyay"),
    (["Blade Runner is a 1982 film.", "It is based on Philip K. Dick's 1968 novel Do Androids Dream of Electric Sheep?"], "Blade Runner", False, None),
    (["Sholay is a 1975 film written by Salim-Javed."], "Sholay", False, None),
])
def test_the_author_is_the_one_of_the_book(sentences, work, book, name):
    found = occasions.author(sentences, work, book)
    assert (found and found[0]) == name


def test_a_later_novel_does_not_take_a_plays_name():
    assert occasions.written_work("Macbeth is a tragedy by William Shakespeare.")
    assert not occasions.written_work("Pather Panchali is a 1955 Indian drama film based on a novel.")
    assert occasions.BOOK_BRACKET.search("Dune (novel)") and not occasions.BOOK_BRACKET.search("Macbeth (Nesb\u00f8 novel)")


def test_the_article_is_read_before_the_memory(monkeypatch):
    seen = []
    monkeypatch.setattr(detector, "who_wrote", lambda question: None)
    monkeypatch.setattr(detector, "when_it_happened", lambda question: (
        "The Titanic was launched on 31 May 1911.", [(3, ("Titanic", "u"), "Titanic was launched on 31 May 1911.", None)], {"1911"}))

    def analyze(text, given=None):
        seen.append(text)
        return {"plain": {"answer": "Likely REAL", "tone": "real"}, "claims": [{"evidence": [
            {"stance": "SUPPORTS", "snippet": "Titanic was launched on 31 May 1911.", "source": "Wikipedia: Titanic"}]}]}
    monkeypatch.setattr(main, "analyze_text", analyze)
    told = main.answer_question("When was the Titanic launched?", "The Titanic was launched in 1912.")
    assert told["reply"] == "The Titanic was launched on 31 May 1911." and seen == ["The Titanic was launched on 31 May 1911."]
    assert main._not_denied("When was the Titanic launched?", "The Titanic was launched in 1912.") == "When was the Titanic launched?"
    assert main._not_denied("When was the Titanic launched?", "The Titanic was launched in May 1911.") == "The Titanic was launched in May 1911."


@pytest.mark.parametrize("claim, question, year", [
    ("The Titanic was launched in 1912.", "when was The Titanic launched?", "1912"),
    ("The Titanic sank on 15 April 1913.", "when did The Titanic sink?", "1913"),
    ("Mahatma Gandhi died in 1950.", "when did Mahatma Gandhi die?", "1950"),
    ("Albert Einstein was born on March 14, 1885.", "when was Albert Einstein born?", "1885"),
    ("The Titanic was launched in Belfast.", None, None),
    ("The ship was launched by the queen in 1912 and sank in 1915.", None, None),
])
def test_a_claim_with_a_date_asks_its_own_article(claim, question, year):
    assert occasions.dated_claim(claim) == ((question, year) if question else None)


@pytest.mark.parametrize("claim, asked", [
    ("Hamlet was written by Christopher Marlowe.", ("who wrote Hamlet?", "Christopher Marlowe")),
    ("Charles Dickens wrote Pride and Prejudice.", ("who wrote Pride and Prejudice?", "Charles Dickens")),
    ("Charles Dickens wrote many novels.", None),
    ("Charles Dickens wrote his first novel in 1836.", None),
])
def test_a_claim_about_an_author_asks_who_wrote_it(claim, asked):
    assert occasions.written_claim(claim) == asked


def test_the_second_sentence_may_name_the_author():
    sentences = ['"Vande Mataram" is a poem that was adopted as the national song of the Republic of India in 1950.',
                 "It was written in Bengali by Bankim Chandra Chatterjee in the 1870s, and was first published in 1882."]
    assert occasions.written_work(sentences[0])
    assert occasions.author(sentences, "Vande Mataram", True)[0] == "Bankim Chandra Chatterjee"
    assert occasions.work_asked("who wrote the national song Vande Mataram?") == "Vande Mataram"


def test_a_full_date_is_compared_in_full(monkeypatch):
    import detector
    said = "Winfield Scott Moore III (December 27, 1931 \u2013 June 28, 2016) was an American guitarist."
    monkeypatch.setattr(detector.wikilocal, "get", lambda: object())
    monkeypatch.setattr(detector, "when_it_happened", lambda question: ("Scotty Moore was born on 27 December 1931.", [(3.0, ("Scotty Moore", "u"), said, None)], {"1931"}))
    stance = lambda claim: detector._own_article_says(claim, [])[0]["stance"]
    assert stance("Scotty Moore was born on December 27, 1931.") == "SUPPORTS"
    assert stance("Scotty Moore was born in 1931.") == "SUPPORTS"
    assert stance("Scotty Moore was born on May 27, 1931.") == "REFUTES"
    assert stance("Scotty Moore was born in 1940.") == "REFUTES"
