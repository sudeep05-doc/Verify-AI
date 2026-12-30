"""False beliefs about kinds of things: word forms, namesakes, "X are Y", pages about a myth, and lost titles."""
import pytest

import beliefs
import detector
import titles
from tests.test_myths import LIST, lists  # noqa: F401 - the fixture
from tests.test_one_answer import models, scores, silent, verdict


@pytest.mark.parametrize("word, other, same", [
    ("hyperactive", "hyperactivity", True), ("arthriti", "osteoarthriti", True), ("bats", "bat", True), ("caus", "cause", True),
    ("animal", "animation", False), ("rat", "rate", False), ("sun", "sunday", False), ("art", "heart", False), ("child", "chilean", False)])
def test_forms_of_a_word(word, other, same):
    assert beliefs.alike(word, other) is same and beliefs.alike(other, word) is same


def corrections(monkeypatch, *sentences):
    monkeypatch.setattr(detector, "_corrections", lambda: [
        (one, {detector._stem(word) for word in detector._content_words(one)}, LIST) for one in sentences])


@pytest.mark.parametrize("claim, correction", [
    ("Sugar makes children hyperactive.", "Sugar does not cause clinical hyperactivity in children."),
    ("Cracking your knuckles causes arthritis.", "Cracking one's knuckles does not cause osteoarthritis.")])
def test_a_correction_in_other_word_forms_is_found(lists, monkeypatch, claim, correction):  # noqa: F811
    corrections(monkeypatch, correction)
    models(monkeypatch, {correction[:12]: scores(contradiction=0.99)})
    assert verdict(detector._known_myth(claim, [silent("x")])) == "REFUTES"


def test_a_correction_about_something_else_is_not_read(lists, monkeypatch):  # noqa: F811
    corrections(monkeypatch, "Originating from the British working class, many of its adherents were Indian.")
    models(monkeypatch, {"Originating": scores(contradiction=0.99)})
    evidence = [silent("Diwali")]
    assert detector._known_myth("Diwali originated in India.", evidence) == evidence


@pytest.mark.parametrize("title, work", [
    ("Goldfish (band)", True), ("Bats (Irish band)", True), ("Spider: The Secret of Bryce Manor", True), ("Honey (Mariah Carey song)", True),
    ("Spider", False), ("Mercury (planet)", False), ("Seal (animal)", False)])
def test_named_works(title, work):
    assert beliefs.named_work(title) is work


@pytest.mark.parametrize("claim, many", [
    ("Spiders are insects.", True), ("Bats are blind.", True), ("Ostriches bury their heads.", True), ("Tool released a series of albums.", False),
    ("Bones is a movie.", False), ("Eagles released a song.", False), ("Honey lasts for years.", False), ("Penguins live at the North Pole.", True)])
def test_claims_about_a_kind_in_the_plural(claim, many):
    assert beliefs.of_many(claim) is many


@pytest.mark.parametrize("claim, general", [
    ("Bats are blind.", True), ("Dolphins are mammals.", True), ("Farmers are protesting in Delhi.", False),
    ("Shops are closed today.", False), ("Pink is a vegetarian.", False), ("The bridge is closed.", False), ("Rebels have seized the city.", False)])
def test_a_general_statement_is_no_breaking_news(claim, general):
    assert beliefs.general(claim) is general


def test_a_mention_is_not_a_membership():
    assert beliefs.only_mentions("insects", "A spider survives by spinning webs and eating insects.")
    assert not beliefs.only_mentions("mammals", "Dolphins are aquatic, highly social marine mammals.")
    assert not beliefs.only_mentions("tools", "Forceps are a handheld, hinged instrument.")       # names no class: the models judge
    assert beliefs.denies_membership("Spiders", "insects", ["Spiders eat insects.", "Unlike insects, spiders do not have antennae."]).startswith("Unlike")
    assert beliefs.denies_membership("Tomatoes", "berries", ["Unlike other berries, tomatoes are savoury."]) == ""


def test_games_and_mentions_do_not_make_spiders_insects(monkeypatch):
    pages = {"spider": ["Spiders are arthropods.", "Unlike insects, spiders do not have antennae."], "insect": ["Insects have six legs."]}
    monkeypatch.setattr(detector.wikilocal, "get", lambda: object())
    monkeypatch.setattr(detector, "_kind_of_thing", lambda claim: True)
    monkeypatch.setattr(detector, "_opening_sentences", lambda name, count=15: (
        ((name, name), pages[name.casefold()][:count]) if name.casefold() in pages else (None, [])))
    game = dict(silent("Spider: The Secret of Bryce Manor", entailment=0.98), _title="Spider: The Secret of Bryce Manor")
    assert verdict(detector._about_the_kind("Spiders are insects.", [game])) == "REFUTES"
    pages["spider"].pop()
    assert verdict(detector._about_the_kind("Spiders are insects.", [game])) == "NOT ENOUGH INFO"


def test_a_page_about_a_myth_refutes_what_the_myth_says(lists, monkeypatch):  # noqa: F811
    opening = "The ten-percent-of-the-brain myth states that humans generally use only one-tenth (or some other small fraction) of their brains."
    monkeypatch.setattr(detector, "_opening_sentences", lambda name, count=15: ((name, name), [opening]))
    models(monkeypatch, {"Humans generally use": scores(0.99)})
    page = dict(silent("Ten-percent-of-the-brain myth", entailment=0.9), _title="Ten-percent-of-the-brain myth")
    assert verdict(detector._known_myth("Humans use only 10 percent of their brains.", [page])) == "REFUTES"
    assert detector._told_as_a_myth("Humans do not use only 10 percent of their brains.", [page]) is None
    models(monkeypatch, {})
    assert detector._told_as_a_myth("Humans have brains.", [page]) is None


@pytest.mark.parametrize("sentence, gone", [
    ("The Eiffel Tower was the world's tallest structure when completed in 1889, a distinction it retained until 1929.", True),
    ("In 1930, the tower lost the title of the world's tallest structure when the Chrysler Building was completed.", True),
    ("It is the world's tallest building.", False), ("It was the tallest building in Paris until 1973.", False)])
def test_a_title_that_was_lost(sentence, gone):
    assert bool(titles.lost(titles.title("The Eiffel Tower is the tallest building in the world."), [sentence])) is gone


@pytest.mark.parametrize("sentence, taken_back", [
    ("Some writers and artists have penguins based at the North Pole, but there are no wild penguins in the Arctic.", True),
    ("Bats are commonly believed to be blind.", True), ("Penguins live almost exclusively in the Southern Hemisphere.", False),
    ("Camels are large, but gentle, animals.", False)])
def test_a_sentence_that_takes_it_back_confirms_nothing(sentence, taken_back):
    assert beliefs.takes_back("Penguins live at the North Pole.", sentence) is taken_back


def test_the_kind_a_claim_opens_with(monkeypatch):
    pages = {"penguin": ["A penguin is a bird.", "Most penguins swim."], "ranger": ["The Rangers play hockey.", "Rangers won."]}
    monkeypatch.setattr(detector, "_opening_sentences", lambda name, count=15: (
        ((name, name), pages[name.casefold()]) if name.casefold() in pages else (None, [])))
    assert detector._opening_kind("Penguins live at the North Pole.")[0] == "penguin"
    assert detector._opening_kind("Rangers live at the North Pole.") is None
    assert detector._opening_kind("The Moon produces its own light.") is None


class OnePage:
    BODY = "The dog is a domesticated animal. People have long kept dogs at home. Their vision is dichromatic, in yellow, blue and gray."

    def page(self, page_id):
        return page_id, "Dog", 1, self.BODY

    def has_title(self, name):
        return False


def test_a_sentence_that_shares_no_word_with_the_claim_settles_it(monkeypatch):
    monkeypatch.setattr(detector.wikilocal, "get", lambda: OnePage())
    monkeypatch.setattr(detector, "_page_titled", lambda name: ("Dog", "Dog", "1") if name.casefold() == "dog" else None)
    monkeypatch.setattr(detector, "_second_look_pages", lambda claim, evidence: [])
    monkeypatch.setattr(detector, "_second_look_sentences", lambda claim, title, text: [])
    monkeypatch.setattr(detector, "_similarities", lambda claim, sentences: [0.8 if "vision" in one else 0.1 for one in sentences])
    models(monkeypatch, {"Their vision": scores(contradiction=0.99)})
    found = detector._second_look("Dogs see only in black and white.", [silent("x")])
    assert verdict(found) == "REFUTES" and "dichromatic" in found[0]["snippet"]
    # Close in meaning is enough to refute a claim, not to confirm it.
    models(monkeypatch, {"Their vision": scores(0.99)})
    assert verdict(detector._second_look("Dogs see only in black and white.", [silent("x")])) == "NOT ENOUGH INFO"


def test_a_claim_about_always_needs_a_sentence_that_says_so():
    claim = "Owls can turn their heads completely around."
    assert beliefs.goes_further(claim, "Owls can rotate their heads and necks as much as 270 degrees.")
    assert not beliefs.goes_further(claim, "Owls can turn their heads all the way round.")
    assert not beliefs.goes_further("Owls hunt at night.", "Most owls are nocturnal.")
