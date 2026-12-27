"""Accepting plain facts as claims, and picking whole, real sentences from an article."""
import pytest

import detector


@pytest.mark.parametrize("claim", [
    "An electric motor converts electrical energy into mechanical energy.",
    "The heart pumps blood around the body.",
    "The lungs absorb oxygen from the air we breathe.",
])
def test_a_plain_fact_without_a_name_or_number_is_checked(claim):
    assert detector.extract_claims(claim) == [claim]


@pytest.mark.parametrize("text", [
    "The nice weather today, lovely!",
    "I think the motor converts energy.",
    "Does the heart pump blood around the body?",
])
def test_remarks_opinions_and_questions_are_still_left_out(text):
    assert detector.extract_claims(text) == []


@pytest.mark.parametrize("text, sentences", [
    ('Philip "Mickey" Rourke Jr. (born September 16, 1952) is an American actor. He first acted in the year 1979.',
     ['Philip "Mickey" Rourke Jr. (born September 16, 1952) is an American actor.', "He first acted in the year 1979."]),
    ("Kontinen is a former world No. 1 in doubles. He retired from tennis in 2021.",
     ["Kontinen is a former world No. 1 in doubles.", "He retired from tennis in 2021."]),
    ("J. K. Rowling wrote the Harry Potter books.", ["J. K. Rowling wrote the Harry Potter books."]),
    ("The depot was sold to the U.S. Army in 1950.", ["The depot was sold to the U.S. Army in 1950."]),
    ("In 1990 she moved to the U.S. She became a citizen later.",
     ["In 1990 she moved to the U.S.", "She became a citizen later."]),
    ("The startup was bought by Apple Inc. The price was not made public.",
     ["The startup was bought by Apple Inc.", "The price was not made public."]),
    ("A heading that has no full stop\nThe city lies on the river Rhone.", ["The city lies on the river Rhone."]),
])
def test_sentences_are_not_cut_at_abbreviations(text, sentences):
    assert detector._split_evidence_sentences(text) == sentences


def test_a_book_list_entry_does_not_replace_a_real_sentence():
    extract = ("Tatum O'Neal is an American actress. "
               "Over the years many magazines wrote about the family and its long history in the film business. "
               "O'Neal married the tennis player John McEnroe in 1986 and they had three children together. "
               "The couple separated in 1992 and were divorced in 1994 after several difficult years. "
               "Tatum O'Neal; Hilary Liftin (2011). Tatum O'Neal; John McEnroe (2005).")
    _, premise = detector._best_page_passage("Tatum O'Neal had four children with John McEnroe.", "Tatum O'Neal", extract)
    assert "three children" in premise and "Liftin" not in premise
