"""Questions are answered from sentences found with the question's own words; what the language model remembers is only a hint."""
import pytest

import asking
import occasions


@pytest.mark.parametrize("question, terms", [
    ("who was the first woman prime minister of india?", ["first", "woman", "prime", "minister", "india"]),
    ("In which year did World War II end?", ["world", "war", "ii", "end"]),
    ("what is the capital of Kazakhstan?", ["capital", "kazakhstan"]),
    ("which gas do plants absorb during photosynthesis?", ["gas", "plants", "absorb", "photosynthesis"]),
])
def test_the_words_that_carry_a_question(question, terms):
    assert asking.terms(question) == terms


def test_words_that_say_the_same_are_searched_too():
    query = asking.near(["composed", "seasons"])
    assert '"composed" "seasons"' in query and '"composer" "seasons"' in query and " OR " in query
    assert asking.near(["gold"]) == '"gold"'
    assert asking.near(['a"b', "c"]) == 'NEAR("ab" "c", 16)'        # a quote can't break out of the search
    assert len(asking.near(["sang", "won", "played", "died"]).split(" OR ")) <= asking.MOST_QUERIES


@pytest.mark.parametrize("answer, question, named", [
    ("No one person discovered oxygen.", "who discovered oxygen?", False),
    ("Joseph Priestley discovered oxygen.", "who discovered oxygen?", True),
    ("The Mughal Empire was founded by Babur.", "who founded the Mughal Empire?", True),
    ("", "who discovered oxygen?", False),
])
def test_an_answer_to_who_names_somebody(answer, question, named):
    assert asking.names_somebody(answer, question) is named


@pytest.mark.parametrize("question, asked", [
    ("when did Mahatma Gandhi die?", ("Mahatma Gandhi", "died")),
    ("When was Virat Kohli born?", ("Virat Kohli", "was born")),
    ("what year was Albert Einstein born?", ("Albert Einstein", "was born")),
    ("when was the Titanic launched?", None),
    ("where was Albert Einstein born?", None),
])
def test_questions_about_a_life(question, asked):
    assert occasions.life_asked(question) == asked


def test_life_dates_come_from_the_opening_sentence():
    gandhi = "Mohandas Karamchand Gandhi (2 October 1869 \u2013 30 January 1948) was an Indian lawyer."
    assert occasions.life_date(gandhi, "died") == "30 January 1948" and occasions.life_date(gandhi, "was born") == "2 October 1869"
    kohli = "Virat Kohli (born 5 November 1988) is an Indian cricketer."
    assert occasions.life_date(kohli, "was born") == "5 November 1988"
    assert occasions.life_date(kohli, "died") == ""                  # alive: no date to give
    assert occasions.life_date("Julius Caesar (12 July 100 BC \u2013 15 March 44 BC) was a Roman general.", "died") == ""


@pytest.mark.parametrize("remembered", ["Sarojini Naidu was the first woman prime minister of India.", ""])
def test_a_wrong_or_missing_memory_gives_way_to_the_evidence(monkeypatch, remembered):
    import main
    page = ("Indira Gandhi", "https://en.wikipedia.org/wiki/Indira_Gandhi")
    sentence = "Indira Gandhi was the first female prime minister of India."
    right = "Indira Gandhi was the first woman prime minister of India."
    monkeypatch.setattr(main.detector, "answering_sentences", lambda question: [(2.0, page, sentence, None)])
    monkeypatch.setattr(main.detector, "answer_sentences", lambda question, drafted: [])
    monkeypatch.setattr(main.detector, "when_it_happened", lambda question: None)
    monkeypatch.setattr(main.chat, "read_answer", lambda question, passages, about="", most=5: right)
    monkeypatch.setattr(main.chat, "remembered", lambda question: remembered)
    monkeypatch.setattr(main, "_number_answer", lambda *a: None)
    evidence = [{"source": "Wikipedia: Indira Gandhi", "url": page[1], "snippet": sentence, "stance": "SUPPORTS"}]
    monkeypatch.setattr(main, "analyze_text", lambda text, given=None: {
        "plain": {"answer": "x", "tone": "real" if text == right else "unclear"}, "claims": [{"claim": text, "evidence": evidence}]})
    question = "who was the first woman prime minister of india?"
    assert main._answer_question(question, question)["reply"] == right


@pytest.mark.parametrize("question, shown, speaks", [
    ("who founded the Gupta Empire?", "Skandagupta, son of Kumaragupta I, was the last of the great Gupta emperors.", False),
    ("who founded the Gupta Empire?", "Gupta founded the Gupta Empire.", True),
    ("who directed Lagaan?", "Lagaan is a 2001 film written and directed by Ashutosh Gowariker.", True),
    ("what is the capital of Assam?", "Dispur is the capital of Assam.", True),
])
def test_the_proof_speaks_of_what_was_asked(question, shown, speaks):
    assert asking.speaks_of(question, [shown]) is speaks


@pytest.mark.parametrize("question, answer, full", [
    ("which planet has the Great Red Spot?", "Jupiter", "Jupiter has the Great Red Spot."),
    ("which river flows through Vienna?", "Danube", "Danube flows through Vienna."),
    ("which state is Kaziranga National Park in?", "Assam", "Kaziranga National Park is in Assam."),
    ("in which country is Mount Kilimanjaro?", "Tanzania", "Mount Kilimanjaro is in Tanzania."),
    ("which planet is known as the red planet?", "Mars", "Mars is known as the red planet."),
    ("which gas do plants absorb during photosynthesis?", "carbon dioxide", "The gas plants absorb during photosynthesis is carbon dioxide."),
    ("which country hosted the 2016 Summer Olympics?", "Brazil", "Brazil hosted the 2016 Summer Olympics."),
    ("lack of which vitamin causes scurvy?", "vitamin C", "Lack of vitamin C causes scurvy."),
    ("which year did India win the World Cup?", "1983", ""),
])
def test_a_one_word_answer_becomes_a_sentence_to_check(question, answer, full):
    assert asking.in_full(question, answer) == full


@pytest.mark.parametrize("question, answer, shown, fits", [
    ("who was the first Indian to win a Nobel Prize?", "Raman won the Nobel Prize in Physics in 1930.", "In 1930, Raman won the Nobel Prize.", False),
    ("who was the first Indian to win a Nobel Prize?", "The first Indian to win a Nobel Prize was Tagore.", "Tagore became the first Indian to win a Nobel Prize.", True),
    ("who was the second president of india?", "The second president of India was Rajendra Prasad.", "Prasad was the first president of India.", False),
    ("who was the second president of india?", "The second president of India was Rajendra Prasad.", "Second term as President: Dr Rajendra Prasad sworn in.", False),
    ("who was the second president of india?", "The second president of India was Radhakrishnan.", "He was elected as the second President of India.", True),
    ("who was the second president of india?", "The second president of India was Hussain.", "He was the second vice president of India.", False),
    ("who was the second prime minister of india?", "Rajiv Gandhi was the second prime minister.", "The first policy was made in 1968, the second by Prime Minister Rajiv Gandhi.", False),
    ("who was the first person in space?", "Yuri Gagarin was the first person in space.", "Gagarin was the first human to journey into space.", True),
    ("who was the first woman prime minister of india?", "Indira Gandhi was the first woman prime minister.", "She was India's first female prime minister.", True),
    ("who was the first Indian to win an individual gold?", "Bindra was the first Indian to win one.", "He is the first and one of only two Indians to win an individual gold.", True),
    ("when did the first train run in India?", "It ran in 1853.", "A train ran in 1853.", True),
    ("who won the first world war?", "The Allies won it.", "The Allies won the war.", True),
    ("who wrote Hamlet?", "Shakespeare wrote Hamlet.", "Hamlet is by Shakespeare.", True),
])
def test_first_and_second_have_to_be_said(question, answer, shown, fits):
    assert asking.same_place(question, answer, [shown]) is fits


@pytest.mark.parametrize("shown, whole", [
    ("Cuttack is widely known as the commercial capital of Odisha.", False),
    ("Cuttack is the second largest city and the former capital of Odisha.", False),
    ("Bhubaneswar is the capital and the largest city of Odisha.", True),
    ("Mumbai is the financial capital of India and the capital city of Maharashtra.", True),
])
def test_a_commercial_capital_is_not_the_capital(shown, whole):
    assert asking.whole_capital("what is the capital of Odisha?", [shown]) is whole
    assert asking.whole_capital("what is the currency of India?", [shown])


def test_the_second_president_is_searched_as_a_phrase():
    assert asking.nth_phrase("who was the second president of india?") == 'NEAR("second president" "india", 16)'
    assert asking.nth_phrase("who was the first woman in space?") == 'NEAR("first woman" "space", 16)'
    assert asking.nth_phrase("who wrote Hamlet?") == ""


def test_a_question_word_in_the_middle_is_still_a_question(monkeypatch):
    import chat
    monkeypatch.setattr(chat.llm, "ask", lambda *a, **k: {"kind": "claim", "statement": "Lack of vitamin C causes scurvy."})
    assert chat.understand("lack of which vitamin causes scurvy?")["kind"] == "question"
