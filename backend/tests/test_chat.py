"""The chat: the language model may word things, but it must never change the claim, the evidence or the verdict."""
import pytest

import chat
import llm


def says(monkeypatch, *replies):
    queue = list(replies)
    calls = []

    def ask(messages, schema=None, **_):
        calls.append(messages)
        reply = queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply
    monkeypatch.setattr(llm, "ask", ask)
    return calls


def claim(statement, kind="claim"):
    return {"kind": kind, "statement": statement}


RESULT = {
    "plain": {"summary": "Trusted sources say something different.", "answer": "Likely FAKE", "tone": "fake"},
    "claims": [{"claim": "The Eiffel Tower is in Rome.", "label": "REFUTES",
                "explanation": {"result": "false", "why": "Wikipedia says otherwise.", "source": "Wikipedia (Eiffel Tower)",
                                "quote": "The Eiffel Tower is a lattice tower in Paris, France, completed in 1889."},
                "evidence": []}]}


def test_yes_no_question_becomes_the_same_claim(monkeypatch):
    says(monkeypatch, claim("The Earth is larger than the Sun."))
    assert chat.understand("is the earth larger than the sun?") == {
        "kind": "claim", "statement": "The Earth is larger than the Sun.", "reply": ""}


@pytest.mark.parametrize("corrected", [
    "The Sun is larger than the Earth.",                                   # swapped
    "The Earth is larger than the Sun, which is 1392700 km wide.",         # added a number
    "The Sun contains most of the mass of the entire Solar System.",       # another fact
])
def test_a_corrected_claim_is_never_checked_as_the_visitors(monkeypatch, corrected):
    says(monkeypatch, claim(corrected), claim(corrected))
    assert chat.understand("is the earth larger than the sun?")["reply"] == chat.REPHRASE
    # A statement is checked exactly as it was written.
    assert chat.understand("the earth is larger than the sun")["statement"] == "The earth is larger than the sun"


def test_pronoun_is_filled_in_from_the_conversation(monkeypatch):
    says(monkeypatch, claim("The Eiffel Tower was built in 1889."))
    turns = [{"role": "user", "text": "The Eiffel Tower is in Paris."}, {"role": "assistant", "text": "Yes."}]
    assert chat.understand("was it built in 1889?", turns)["statement"] == "The Eiffel Tower was built in 1889."


def test_links_long_texts_and_greetings_do_not_need_the_model(monkeypatch):
    calls = says(monkeypatch)
    assert chat.understand("check https://example.com/news/1.") == {
        "kind": "link", "statement": "https://example.com/news/1", "reply": ""}
    text = "The Eiffel Tower is in Paris and was completed in 1889. " * 5
    assert chat.understand(text)["statement"] == text.strip()
    assert chat.understand("Hello!")["reply"] == chat.HELLO
    assert chat.understand("thanks a lot")["reply"] == chat.THANKS
    assert chat.understand("why?")["reply"] == chat.NO_LAST
    assert chat.understand("why?", has_result=True)["kind"] == "followup"
    assert calls == []


def test_without_the_model_statements_are_still_checked(monkeypatch):
    says(monkeypatch, llm.Unavailable("busy"), llm.Unavailable("busy"), llm.Unavailable("busy"))
    assert chat.understand("The Moon orbits the Earth")["statement"] == "The Moon orbits the Earth"
    assert chat.understand("does the moon orbit the earth?")["reply"] == chat.REPHRASE
    assert chat.explain(RESULT, "Likely FAKE", "fake") == ("Trusted sources say something different.", False)


def test_a_yes_no_question_is_never_answered_with_a_new_fact(monkeypatch):
    says(monkeypatch, claim("The Eiffel Tower is in Paris.", "question"))
    assert chat.understand("is the eiffel tower in rome?")["reply"] == chat.REPHRASE


def test_grounded_explanation_is_shown(monkeypatch):
    text = "This is false. Wikipedia says the Eiffel Tower is in Paris, France, and was completed in 1889."
    says(monkeypatch, text)
    assert chat.explain(RESULT, "Likely FAKE", "fake") == (text, True)


@pytest.mark.parametrize("invented", [
    "This is false. The tower is in Paris and is 330 metres tall.",        # number from memory
    "This is false. The tower in Paris was designed by Gustave Eiffel.",   # name from memory
    "This is true. The tower is in Rome.",                                 # another verdict
    "This is false. See https://example.com for more.",
])
def test_invented_explanations_are_dropped(monkeypatch, invented):
    says(monkeypatch, invented)
    assert chat.explain(RESULT, "Likely FAKE", "fake") == ("Trusted sources say something different.", False)


def test_nothing_found_is_never_explained_by_the_model(monkeypatch):
    calls = says(monkeypatch)
    text, written = chat.explain({"plain": {"summary": "No proof found."}, "claims": []}, "Can't tell", "unclear")
    assert (text, written, calls) == ("No proof found.", False, [])


def test_drafted_answer_is_hidden_unless_the_evidence_confirms_it(monkeypatch):
    import main
    evidence = [{"source": "Wikipedia: India", "url": "https://en.wikipedia.org/wiki/India",
                 "snippet": "India became independent in 1947.", "stance": "REFUTES"}]
    checked = lambda tone: {"plain": {"answer": "x", "tone": tone}, "claims": [{"claim": "c", "evidence": evidence}]}
    monkeypatch.setattr(main, "analyze_text", lambda text: checked("fake"))
    monkeypatch.setattr(main.detector, "question_passages", lambda text, drafted: [])
    says(monkeypatch, "UNKNOWN")
    out = main.answer_question("When did India become independent?", "India became independent in 1950.")
    assert "1950" not in str(out) and out["plain"]["tone"] == "unclear" and "1947" in out["closest"]["quote"]
    evidence[0]["stance"] = "SUPPORTS"
    monkeypatch.setattr(main, "analyze_text", lambda text: checked("real"))
    # A source says the same as the model remembers: that is an answer.
    assert main.answer_question("When?", "India became independent in 1947.")["reply"] == "India became independent in 1947."
    monkeypatch.setattr(main, "analyze_text", lambda text: checked("real" if "1947" in text else "fake"))
    # It remembers the wrong year: the right one is read in the evidence.
    says(monkeypatch, "India became independent in 1947.")
    monkeypatch.setattr(main.detector, "question_passages", lambda text, drafted: [("Wikipedia: India", evidence[0]["snippet"])])
    assert main.answer_question("When did India become independent?", "India became independent in 1950.")["reply"] == "India became independent in 1947."


@pytest.mark.parametrize("message, statement, kept", [
    ("I heard on WhatsApp that hot water kills the virus, is it real?", "Hot water kills the virus.", True),
    ("einstein invented the telephone right?", "Albert Einstein invented the telephone.", True),
    ("Isn't the moon made of cheese?", "The Moon is made of cheese.", True),
    ("Paris is in France, isn't it?", "Paris is in France.", True),
    ("The Earth is not flat, right?", "The Earth is flat.", False),
    ("Is Mars the only planet with moons?", "Mars is a planet with moons.", False),
    ("is the eiffel tower in rome?", "The Eiffel Tower is in Paris.", False),
    ("Did India win the 1983 World Cup?", "India won the World Cup.", False),
    ("Did India win the 1983 World Cup?", "India won the 1983 World Cup.", True),
    ("did the tower fall in Rome?", "The tower fell in Ravenna.", False),
])
def test_rewriting_keeps_the_meaning(message, statement, kept):
    assert chat._keeps_the_claim(statement, message) is kept


def test_a_question_is_searched_with_its_own_words_not_from_memory(monkeypatch):
    says(monkeypatch, claim("", "question"), claim("", "question"))
    assert chat.understand("What is the capital of Australia?") == {
        "kind": "question", "statement": "What is the capital of Australia?", "reply": ""}
    assert chat.understand("Who is the mayor of Smalltown?")["statement"] == "Who is the mayor of Smalltown?"
    says(monkeypatch, claim("", "question"), "UNKNOWN")
    assert chat.understand("who built it?")["reply"] == chat.NO_ANSWER
    # The hint for a second search. It says UNKNOWN too easily: asked again, it guesses.
    says(monkeypatch, "UNKNOWN", "Mandarin Chinese has the most native speakers.")
    assert chat.remembered("Which language has the most native speakers?") == "Mandarin Chinese has the most native speakers."


def test_predictions_and_advice_are_not_checked(monkeypatch):
    says(monkeypatch)
    assert chat.understand("who will win the next election?")["reply"] == chat.NOT_YET
    assert chat.understand("which phone should i buy?")["reply"] == chat.NOT_A_FACT


@pytest.mark.parametrize("question, answer, full", [
    ("who wrote Hamlet", "William Shakespeare.", "William Shakespeare wrote Hamlet."),
    ("Who painted the Mona Lisa?", "Leonardo da Vinci", "Leonardo da Vinci painted the Mona Lisa."),
    ("What is the capital of Australia?", "The capital of Australia is Canberra.", "The capital of Australia is Canberra."),
    ("What is the capital of Australia?", "Canberra.", "The capital of Australia is Canberra."),       # nothing to check in one bare name
    ("Who is the mayor of Smalltown?", "UNKNOWN", ""),
])
def test_a_bare_name_is_not_a_checkable_answer(question, answer, full):
    assert chat._full_answer(question, answer) == full


@pytest.mark.parametrize("claim_text, headline, mentions", [
    ("The Sun is larger than the Earth.", "These planets are 1,000 times bigger than Earth", False),
    ("The Sun is larger than the Earth.", "Why the Sun is so much bigger than Earth", True),
    ("Narendra Modi resigned as Prime Minister.", "Modi has not resigned, says PMO", True),
])
def test_a_headline_must_mention_every_name_to_contradict(claim_text, headline, mentions):
    import detector
    assert detector._mentions_every_name(claim_text, headline) is mentions


def test_a_wrong_memory_is_replaced_by_what_the_evidence_says(monkeypatch):
    import main
    monkeypatch.setattr(main.detector, "question_passages", lambda text, drafted: [
        ("Wikipedia: Titanic", "Titanic was launched on 31 May 1911.")])
    monkeypatch.setattr(main, "analyze_text", lambda text: {
        "plain": {"answer": "x", "tone": "real" if "1911" in text else "unclear"},
        "claims": [{"claim": text, "evidence": [{"source": "Wikipedia: Titanic", "url": "u", "stance": "SUPPORTS",
                                                "snippet": "Titanic was launched on 31 May 1911."}]}]})
    says(monkeypatch, "The Titanic was launched on 31 May 1911.")
    out = main.answer_question("When was the Titanic launched?", "The Titanic was launched in 1912.")
    assert out["reply"] == "The Titanic was launched on 31 May 1911." and out["question"] == "When was the Titanic launched?"


@pytest.mark.parametrize("answer", ["The Titanic was launched in 1912.", "The Titanic was launched by Bruce Ismay.", "UNKNOWN"])
def test_an_answer_that_is_not_in_the_passages_is_refused(monkeypatch, answer):
    says(monkeypatch, answer)
    assert chat.read_answer("When was the Titanic launched?", [("Wikipedia: Titanic", "Titanic was launched on 31 May 1911.")]) == ""


@pytest.mark.parametrize("question, answer, full", [
    ("how deep is the Mariana Trench?", "The Mariana Trench is about 2550 km in length and 69 km in width.", ""),
    ("how deep is the Mariana Trench?", "The Mariana Trench is about 10,984 metres deep.", "The Mariana Trench is about 10,984 metres deep."),
    ("How tall is the Eiffel Tower?", "The Eiffel Tower is 330 m.", "The Eiffel Tower is 330 m."),
    ("who is the author of Harry Potter?", "J. K. Rowling", "The author of Harry Potter is J. K. Rowling."),
    ("who wrote Pather Panchali?", "The author of *Pather Panchali* is Bibhutibhushan.", "The author of Pather Panchali is Bibhutibhushan."),
])
def test_an_answer_must_answer_what_was_asked(question, answer, full):
    assert chat._full_answer(question, answer) == full


def test_the_explanation_of_an_answer_does_not_call_it_a_claim(monkeypatch):
    calls = says(monkeypatch, "Wikipedia gives this date.")
    result = {"reply": "The Titanic was launched on 31 May 1911.", "question": "when was it launched?", "claims": [
        {"claim": "c", "label": "SUPPORTS", "explanation": {"source": "Wikipedia (Titanic)", "quote": "Titanic was launched on 31 May 1911."}}]}
    assert chat.explain(result, "Likely REAL", "real") == ("Wikipedia gives this date.", True)
    sent = calls[0][1]["content"]
    assert "Claim:" not in sent and "Likely REAL" not in sent and "31 May 1911" in sent


@pytest.mark.parametrize("said, tidy", [
    ("The Earth orbits the Moon, right?", "The Earth orbits the Moon."),
    ("so the earth is flat, isn't it?", "The earth is flat."),
    ("Mars has two moons is that true?", "Mars has two moons."),
    ("Is the Earth flat?", "Is the Earth flat?"),
    ("Nobody was right.", "Nobody was right."),
    ("Andes is a mountain range.", "Andes is a mountain range."),
])
def test_chatty_endings_are_removed_from_the_claim(said, tidy):
    assert chat._tidy(said) == tidy


def test_a_leftover_right_never_reaches_the_check(monkeypatch):
    says(monkeypatch, claim("The Earth orbits the Moon, right?"))
    assert chat.understand("so the earth orbits the moon, right?")["statement"] == "The Earth orbits the Moon."


class _Titles:
    known = {"mona lisa": "Mona Lisa", "taj mahal": "Taj Mahal", "capital city": "Capital city", "2007 cricket world cup": "2007 Cricket World Cup"}

    def title_of(self, name):
        return self.known.get(name.casefold(), "")


@pytest.mark.parametrize("message, statement, fixed", [
    ("who painted the mona lisa?", "Leonardo da Vinci painted the mona lisa.", "Leonardo da Vinci painted the Mona Lisa."),
    ("the taj mahal is in delhi", "The taj mahal is in Delhi.", "The Taj Mahal is in Delhi."),
    ("paris is a capital city", "Paris is a capital city.", "Paris is a capital city."),
    ("Is the taj mahal in Delhi?", "The taj mahal is in Delhi.", "The taj mahal is in Delhi."),   # typed with capitals: left alone
    ("who painted the mona lisa?", "", ""),
])
def test_names_typed_in_small_letters_get_their_capitals(monkeypatch, message, statement, fixed):
    monkeypatch.setattr(chat.wikilocal, "get", lambda: _Titles())
    assert chat._with_names(statement, message) == fixed


def test_names_are_left_alone_without_the_local_wikipedia(monkeypatch):
    monkeypatch.setattr(chat.wikilocal, "get", lambda: None)
    assert chat._with_names("He painted the mona lisa.", "he painted the mona lisa") == "He painted the mona lisa."


def no_model(monkeypatch):
    def asked(*args, **kwargs):
        raise AssertionError("the language model must not be needed")
    monkeypatch.setattr(llm, "ask", asked)


@pytest.mark.parametrize("message, reply", [
    ("who are you actually ?", chat.ABOUT),
    ("what's your name?", chat.ABOUT),
    ("who build you ?", chat.MAKER),
    ("did you know about your creater ?", chat.MAKER),
    ("who build you ?\ndid you know about your creater ?", chat.MAKER),     # one reply, not two
    ("do you know who created this website?", chat.MAKER),
    ("who owns Verify AI", chat.MAKER),
    ("are you chatgpt?", chat.MODEL),
    ("who are you?\nwho made you?", chat.ABOUT + " " + chat.MAKER),
])
def test_questions_about_the_site_itself_are_never_searched(monkeypatch, message, reply):
    no_model(monkeypatch)
    assert chat.understand(message) == {"kind": "say", "statement": "", "reply": reply}


@pytest.mark.parametrize("message", [
    "who created youtube?", "who founded You Tube?", "Who is the developer of Minecraft?", "who runs NASA?",
    "Can you see the Great Wall of China from the Moon?", "Did you know that honey never spoils?",
    "what is this disease called malaria?"])
def test_ordinary_questions_are_not_taken_for_questions_about_the_site(message):
    assert chat.about_itself(message) == ""


def test_several_statements_are_checked_as_written(monkeypatch):
    no_model(monkeypatch)
    text = "Mars has two moons, Phobos and Deimos. Jupiter is the largest planet in the Solar System."
    assert chat.understand(text) == {"kind": "claim", "statement": text, "reply": ""}


def test_a_long_post_with_a_link_is_checked_as_the_post(monkeypatch):
    no_model(monkeypatch)
    post = "The Eiffel Tower is in Paris and was completed in 1889. " * 5 + "https://example.com/story"
    assert chat.understand(post)["statement"] == post
    assert chat.understand("Is this true? https://example.com/story")["kind"] == "link"
