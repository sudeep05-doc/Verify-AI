"""Facts with one answer ("Vincent van Gogh painted the Mona Lisa") and comparisons ("K2 is taller than Mount Everest")."""
import pytest

import detector
import oneanswer

PAGES = {
    "Mona Lisa": "The Mona Lisa is a half-length portrait painting by the Italian artist Leonardo da Vinci. It hangs in the Louvre.",
    "President of India": "The president of India is the head of state. The office was created in 1950, with Rajendra Prasad as its first incumbent.",
    "2014 FIFA World Cup": "The tournament took place in Brazil. In the final, Germany defeated Argentina 1-0 to win the title.",
    "Radio": "Radio is a technology. It was invented by several people. Marconi invented the first practical system.",
    "K2": "K2, at 8611 metres above sea level, is the second-highest mountain on Earth, after Mount Everest at 8849 metres.",
    "Mount Everest": "Mount Everest is Earth's highest mountain above sea level.",
    "Venus": "Venus is the second planet from the Sun.",
    "Jupiter": "Jupiter is the fifth planet from the Sun, and the largest in the Solar System.",
    "Sun": "The Sun is the star at the centre of the Solar System. In geocentric models the Sun orbits the Earth.",
    "Earth": "Earth is a planet. Earth orbits the Sun every 365.2564 mean solar days. As the Moon orbits Earth, its face changes.",
    "Moon": "The Moon is Earth's only natural satellite.",
    "Russia": "Russia is a country in Eurasia. It is the largest country in the world.",
    "China": "China is a country in East Asia. It is the second-most populous country in the world.",
}


class Local:
    complete = True

    def _row(self, title):
        return title, f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}", str(list(PAGES).index(title) + 1)

    def title_of(self, name):
        return next((title for title in PAGES if title.casefold() == name.casefold()), "")

    def page(self, page_id):
        title = list(PAGES)[int(page_id) - 1]
        return page_id, title, self._row(title)[1], PAGES[title]


@pytest.fixture
def wiki(monkeypatch):
    local = Local()
    monkeypatch.setattr(detector.wikilocal, "get", lambda: local)
    monkeypatch.setattr(detector, "_page_titled", lambda name: local._row(local.title_of(name)) if local.title_of(name) else None)
    monkeypatch.setattr(detector, "_titles_in_claim", lambda claim, limit=6: [])


def scores(entailment=0.0, contradiction=0.0):
    return {"entailment": entailment, "neutral": 1 - entailment - contradiction, "contradiction": contradiction}


def models(monkeypatch, wiki_says, other_says=None):
    def batch(premises, claim):
        table = wiki_says if detector._WIKI_EVIDENCE.get() or other_says is None else other_says
        return [next((dict(v) for k, v in table.items() if k in premise), scores()) for premise in premises]
    monkeypatch.setattr(detector, "_nli_batch", batch)


def silent(title, **given):
    return {"source": f"Wikipedia: {title}", "url": f"https://en.wikipedia.org/wiki/{title}", "snippet": f"{title} is known.",
            "stance": "NEUTRAL", "scores": scores(**given), "_scores": scores(**given), "_primary": True}


def verdict(evidence):
    return detector._aggregate_stance([item["_scores"] for item in evidence])[0]


@pytest.mark.parametrize("claim, kind, thing", [
    ("Vincent van Gogh painted the Mona Lisa.", "made", "Mona Lisa"),
    ("Mahatma Gandhi was the first president of India.", "the_one", "president of India"),
    ("Sydney is the capital of Australia.", "capital", "Australia"),
    ("Argentina won the 2014 FIFA World Cup.", "winner", "2014 FIFA World Cup"),
])
def test_claims_with_a_single_answer_are_recognised(claim, kind, thing):
    asked = oneanswer.question(claim)
    assert asked.kind == kind and thing in asked.objects


@pytest.mark.parametrize("claim", [
    "Vincent van Gogh never painted the Mona Lisa.", "Paris is one of the first cities in Europe.",
    "John Lennon co-wrote the song.", "Camden is the only location of Rutgers University.", "Penguins are birds.", "Argentina won the World Cup.",
])
def test_other_claims_are_left_alone(claim):
    assert oneanswer.question(claim) is None


def test_the_paintings_own_article_names_the_painter(wiki, monkeypatch):
    models(monkeypatch, {"Leonardo da Vinci": scores(contradiction=0.97)})
    found = detector._one_answer("Vincent van Gogh painted the Mona Lisa.", [silent("Vincent van Gogh")])
    assert verdict(found) == "REFUTES"
    assert found[0]["source"] == "Wikipedia: Mona Lisa" and "Leonardo da Vinci" in found[0]["snippet"]


def test_both_models_must_read_a_clear_no(wiki, monkeypatch):
    models(monkeypatch, {"Leonardo da Vinci": scores(contradiction=0.97)}, {"Leonardo da Vinci": scores(contradiction=0.4)})
    evidence = [silent("Vincent van Gogh")]
    assert detector._one_answer("Vincent van Gogh painted the Mona Lisa.", evidence) == evidence


def test_a_true_claim_is_never_called_false_from_the_same_page(wiki, monkeypatch):
    models(monkeypatch, {"": scores(contradiction=0.99)})     # even if the models said "no" to everything
    for claim, title in (("Leonardo da Vinci painted the Mona Lisa.", "Leonardo da Vinci"), ("Rajendra Prasad was the first president of India.", "Rajendra Prasad"),
                         ("Germany won the 2014 FIFA World Cup.", "Germany"), ("Guglielmo Marconi invented the radio.", "Guglielmo Marconi")):
        evidence = [silent(title)]
        found = detector._one_answer(claim, evidence)
        assert found == evidence, claim


def test_the_loser_of_a_final_did_not_win_it(wiki, monkeypatch):
    models(monkeypatch, {"Germany defeated Argentina": scores(contradiction=0.98)})
    assert verdict(detector._one_answer("Argentina won the 2014 FIFA World Cup.", [silent("Argentina")])) == "REFUTES"


def test_an_answer_already_found_is_kept(wiki, monkeypatch):
    models(monkeypatch, {"": scores(contradiction=0.99)})
    evidence = [silent("Vincent van Gogh", entailment=0.95)]
    assert detector._one_answer("Vincent van Gogh painted the Mona Lisa.", evidence) == evidence


@pytest.mark.parametrize("claim, expected", [
    ("K2 is taller than Mount Everest.", "REFUTES"), ("Mount Everest is taller than K2.", "SUPPORTS"),
    ("K2 is shorter than Mount Everest.", "SUPPORTS"), ("Venus is bigger than Jupiter.", "REFUTES"),
    ("Russia is smaller than China.", "REFUTES"), ("Russia is larger than China.", "SUPPORTS"),
])
def test_comparisons_follow_the_ranks_in_the_articles(wiki, claim, expected):
    # the model reads "second-highest mountain, after Mount Everest" as a yes for K2: that passage must not win
    assert verdict(detector._one_answer(claim, [silent("K2", entailment=0.94)])) == expected


@pytest.mark.parametrize("claim", [
    "Jupiter is bigger than the Sun.",              # the largest planet is not larger than a star
    "China is larger in population than Russia.",   # ranks by area say nothing about people
    "K2 is not taller than Mount Everest.",
])
def test_comparisons_the_ranks_do_not_settle_are_left_alone(wiki, claim):
    evidence = [silent("Jupiter")]
    assert detector._one_answer(claim, evidence) == evidence


def test_the_rules_can_be_switched_off(wiki, monkeypatch):
    monkeypatch.setitem(detector.FEATURES, "one_answer", False)
    evidence = [silent("K2", entailment=0.94)]
    assert detector._one_answer("K2 is taller than Mount Everest.", evidence) == evidence


def test_someone_with_the_same_first_name_is_not_the_subject():
    assert not oneanswer.names('Vincent Delieuvin said "Leonardo was painting"', "Vincent van Gogh")
    assert oneanswer.names("Leonardo's assistant owned a portrait", "Leonardo da Vinci")
    assert oneanswer.names("It was painted by van Gogh", "Vincent van Gogh")


def test_a_past_first_is_not_treated_as_changing_news():
    assert oneanswer.settled_long_ago("Mahatma Gandhi was the first president of India.")
    assert not oneanswer.settled_long_ago("Mahatma Gandhi is the president of India.")


def test_only_the_loser_of_the_final_itself_counts():
    asked = oneanswer.question("Brazil won the 2014 FIFA World Cup.")
    assert oneanswer.lost_the_final(asked, "In the final, Germany beat Brazil 2-0.")
    assert not oneanswer.lost_the_final(asked, "In the semi-final, Germany beat Brazil 7-1.")
    assert not oneanswer.lost_the_final(asked, "In the final, Brazil beat Germany 2-0.")


def test_a_city_in_the_next_clause_is_not_credited_as_the_capital():
    sentence = "Canberra is the nation's capital, while its most populous cities are Sydney and Melbourne."
    asked = oneanswer.question("Sydney is the capital of Australia.")
    assert oneanswer.gives_it_to_another(asked, sentence) and not oneanswer.credits_subject(asked, [sentence])
    asked = oneanswer.question("Canberra is the capital of Australia.")
    assert not oneanswer.gives_it_to_another(asked, sentence) and oneanswer.credits_subject(asked, [sentence])


def test_one_clubs_page_says_nothing_about_all_teams(monkeypatch):
    monkeypatch.setattr(detector, "_wikipedia_subject", lambda claim, topic="": "")
    page = {"source": "Wikipedia: List", "_title": "List of Middlesex County Cricket Club players", "snippet": "119 cricketers have played.", "url": "u"}
    assert detector._about_other_subject("A cricket team has 11 players.", page)
    assert not detector._about_other_subject("A cricket team has 11 players.", {**page, "_title": "Cricket team"})


def bats(entailment, title="Greater round-eared bat", primary=False):
    return dict(silent(title, entailment=entailment), _primary=primary, snippet="It hunts small birds.")


def test_an_unsure_yes_from_one_model_alone_does_not_count(monkeypatch):
    monkeypatch.setattr(detector, "WIKI_NLI_MODEL", "a second model")
    models(monkeypatch, {"birds": scores(0.88)}, {"birds": scores(0.02)})
    assert verdict(detector._without_unbacked_support("Bats are birds.", [bats(0.88)])) == "NOT ENOUGH INFO"


@pytest.mark.parametrize("item, other", [
    (bats(0.88), 0.3),                          # the other model sees it too, if weakly
    (bats(0.99), 0.0),                          # nearly certain
    (bats(0.92, "Bat", primary=True), 0.0),     # fairly certain, on the subject's own page
    (dict(bats(0.8), source="BBC"), 0.0),       # news is not read by the Wikipedia model
])
def test_a_backed_or_sure_yes_is_kept(monkeypatch, item, other):
    monkeypatch.setattr(detector, "WIKI_NLI_MODEL", "a second model")
    models(monkeypatch, {"birds": scores(0.88)}, {"birds": scores(other)})
    assert detector._without_unbacked_support("Bats are birds.", [item]) == [item]


def test_a_board_game_does_not_complete_a_nickname(monkeypatch):
    class Titles:
        def has_title(self, name):
            return False
    monkeypatch.setattr(detector.wikilocal, "get", lambda: Titles())
    monkeypatch.setattr(detector, "_cached_wikipedia_search", lambda name: (("Mission: Red Planet", "u", "1"),))
    monkeypatch.setattr(detector, "_entity_mentions", lambda text: ["Red Planet"])
    assert detector.normalize_claim("Mars is known as the Red Planet.") == "Mars is known as the Red Planet."


def test_with_one_model_there_is_no_second_opinion_to_ask(monkeypatch):
    monkeypatch.setattr(detector, "WIKI_NLI_MODEL", "")
    models(monkeypatch, {"birds": scores(0.0)})
    assert detector._without_unbacked_support("Bats are birds.", [bats(0.88)]) == [bats(0.88)]


@pytest.mark.parametrize("claim, expected", [
    ("The Sun revolves around the Earth.", "REFUTES"), ("The Earth revolves around the Sun.", "SUPPORTS"),
    ("The Moon orbits the Earth.", "SUPPORTS"), ("The Earth orbits the Moon.", "REFUTES"),
])
def test_what_orbits_what_is_read_from_the_article(wiki, claim, expected):
    assert verdict(detector._one_answer(claim, [silent("Sun")])) == expected


@pytest.mark.parametrize("claim", ["The Sun does not revolve around the Earth.", "Venus orbits Jupiter.", "The road circles the lake."])
def test_orbits_nobody_describes_are_left_alone(wiki, claim):
    evidence = [silent("Venus")]
    assert detector._one_answer(claim, evidence) == evidence
