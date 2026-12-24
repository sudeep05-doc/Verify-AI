"""Statements split from one sentence keep its subject, and names never gain new facts."""
import pytest

import detector


def split(text):
    return [claim for claim, _topic in detector._claims_with_topics(text)]


@pytest.mark.parametrize("text, expected", [
    # The user's report: the last part lost "The Eiffel Tower".
    ("The Eiffel Tower (completed in 1889) is located in Paris, is 330 metres tall, "
     "and was designed by the company of Gustave Eiffel.",
     "The Eiffel Tower was designed by the company of Gustave Eiffel."),
    ("Marie Curie was born in Warsaw, won two Nobel Prizes, and was married to Pierre Curie.",
     "Marie Curie was married to Pierre Curie."),
    # The whole subject, not just the first name in it.
    ("The tower in Paris was built in 1889 and was visited by Thomas Edison.",
     "The tower in Paris was visited by Thomas Edison."),
    ("Halsey's debut EP is titled Room 93 and was released in 2015.",
     "Halsey's debut EP was released in 2015."),
    ("Lost was on ABC and was frequently censored.", "Lost was frequently censored."),
    ("In 1889, the Eiffel Tower was opened and was visited by Thomas Edison.",
     "The Eiffel Tower was visited by Thomas Edison."),
    ("Rajnath Singh, born in Varanasi, is the defence minister of India.",
     "Rajnath Singh was born in Varanasi."),
    ("The Africa Cup of Nations is a football championship and founded in 1984.",
     "The Africa Cup of Nations was founded in 1984."),
    # Verbs we don't list must not be swallowed into the subject.
    ("Python features automatic memory management and is very usable.", "Python is very usable."),
    ("The State of Palestine claims the Gaza Strip and is contested.", "The State of Palestine is contested."),
    ("US officials in Delhi were questioned and were sent to London.",
     "US officials in Delhi were sent to London."),
])
def test_later_statements_keep_the_subject(text, expected):
    assert expected in split(text)


def test_a_name_from_elsewhere_in_the_sentence_is_never_used_as_the_subject():
    claims = split("Tremont Street Subway served a station on the MBTA Green Line and is located in Boston.")
    assert not any(claim.startswith("MBTA") for claim in claims)
    assert detector._grammatical_subject("In the city of Paris") == ""


def test_removed_brackets_leave_no_gap():
    assert "The Eiffel Tower is located in Paris." in split("The Eiffel Tower (completed in 1889) is located in Paris.")


def test_separate_subjects_are_left_alone():
    text = "Isaac Asimov wrote Foundation and Isaac Newton wrote Principia."
    assert split(text) == [text]


def test_a_fuller_name_never_adds_a_year(monkeypatch):
    monkeypatch.setattr(detector, "_cached_wikipedia_search",
                        lambda name: (("1992 Nobel Prizes", "https://example.test", "1"),))
    claim = "Marie Curie won two Nobel Prizes."
    assert detector.normalize_claim(claim) == claim


def test_sharing_only_a_place_is_not_the_same_story():
    claim = "In one North Carolina county, a dog is helping out."
    cinema = {"source": "Wikipedia: Carolina Theater", "_title": "Carolina Theater (Fayetteville, North Carolina)",
              "snippet": "Carolina Theater was a historic movie theater located at Fayetteville, "
                         "Cumberland County, North Carolina.",
              "_scores": {"entailment": 0.91, "neutral": 0.07, "contradiction": 0.02}, "stance": "SUPPORTS"}
    assert detector._about_story(claim, cinema) is False
    token = detector._NEWS_MODE.set(True)
    try:
        [gated] = detector._story_gate(claim, [cinema])
    finally:
        detector._NEWS_MODE.reset(token)
    assert gated["stance"] == "NOT ENOUGH INFO"
    dog = {"_title": "Detection dog", "snippet": "Counties in North Carolina use a dog to find leaks."}
    assert detector._about_story(claim, dog) is True
