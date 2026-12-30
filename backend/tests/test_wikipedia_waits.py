"""A refusing or silent Wikipedia website must not keep visitors waiting when there is a local copy."""
import httpx
import pytest

import detector

REQUEST = httpx.Request("GET", "https://en.wikipedia.org/w/api.php")


@pytest.fixture
def website(monkeypatch):
    """Answers in turn with what is in `answers`; `calls` are the timeouts asked for. No test really sleeps."""
    class Site:
        answers, calls, slept, now = [], [], [], 1000.0
    site = Site()
    site.answers, site.calls, site.slept = [], [], []

    def get(url, timeout=None, **_):
        site.calls.append(timeout)
        answer = site.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer
    monkeypatch.setattr(detector.httpx, "get", get)
    monkeypatch.setattr(detector, "_wikipedia_cache", None)
    monkeypatch.setattr(detector, "_wikipedia_down_until", 0.0)
    monkeypatch.setattr(detector.time, "time", lambda: site.now)
    monkeypatch.setattr(detector.time, "sleep", site.slept.append)
    return site


def answer(status=200, **headers):
    return httpx.Response(status, json={"query": {}}, headers=headers, request=REQUEST)


def ask(name="Geese"):
    return detector._wikipedia_get({"titles": name}, "test")


@pytest.fixture
def local_copy(monkeypatch):
    monkeypatch.setattr(detector.wikilocal, "get", lambda: object())


def test_after_a_refusal_the_extras_are_skipped_for_as_long_as_asked(website, local_copy):
    website.answers = [answer(429, **{"Retry-After": "20"}), answer()]
    with pytest.raises(httpx.HTTPStatusError):
        ask()
    for name in ("Geese", "Mice", "Oxen"):
        with pytest.raises(httpx.HTTPError):
            ask(name)
    assert len(website.calls) == 1 and website.slept == []
    website.now += 21
    assert ask() == {"query": {}}


@pytest.mark.parametrize("asked, seconds", [("3600", 60), ("0", 1), ("Wed, 21 Oct 2026 07:28:00 GMT", 30)])
def test_the_pause_has_limits(website, local_copy, asked, seconds):
    website.answers = [answer(429, **{"Retry-After": asked})]
    with pytest.raises(httpx.HTTPStatusError):
        ask()
    assert detector._wikipedia_down_until == website.now + seconds


def test_a_silent_website_is_asked_once_and_not_for_long(website, local_copy):
    website.answers = [httpx.ReadTimeout("slow"), answer()]
    for _ in range(3):
        with pytest.raises(httpx.HTTPError):
            ask()
    assert website.calls == [detector.WIKIPEDIA_EXTRA_TIMEOUT]
    website.now += detector.WIKIPEDIA_SLOW_COOLDOWN + 1
    assert ask() == {"query": {}}


def test_a_missing_page_is_no_reason_to_pause(website, local_copy):
    website.answers = [answer(404), answer()]
    with pytest.raises(httpx.HTTPStatusError):
        ask()
    assert ask() == {"query": {}}


def test_without_a_local_copy_the_website_is_asked_again(website):
    website.answers = [answer(429), answer(429), answer()]
    assert ask() == {"query": {}}
    assert website.calls == [detector.SOURCE_TIMEOUT] * 3 and len(website.slept) == 2


def test_an_answer_found_meanwhile_is_not_kept(monkeypatch):
    looked = []

    def look(claim, topic, context=()):
        looked.append(claim)
        detector._wikipedia_misses += len(looked) == 1      # only the first time does the website refuse
        return ()
    monkeypatch.setattr(detector, "_cached_wikipedia_for_topic", detector.lru_cache(look))
    for _ in range(3):
        detector._cached_wikipedia("Geese are birds.")
    assert len(looked) == 2


def test_an_old_saved_answer_is_used_when_the_website_fails(website, local_copy, monkeypatch, tmp_path):
    monkeypatch.setattr(detector, "_wikipedia_cache", detector._WikipediaCache(str(tmp_path / "w.sqlite"), 60))
    website.answers = [answer(), answer(429), answer()]
    assert ask() == {"query": {}}
    website.now += 3600                                 # the saved answer is out of date
    assert ask() == {"query": {}} and len(website.calls) == 2
    website.now += 3600
    ask()
    assert len(website.calls) == 3                      # asked again as soon as the pause is over


@pytest.mark.parametrize("core, verb, title", [
    (["Mice"], "are", "Mouse"), (["Potatoes"], "are", "Potato"), (["Oysters"], "make", "Oyster"),
    (["Cherries"], "are", "Cherry"), (["Juventus", "F.C."], "is", "Juventus FC"), (["Arsenal", "FC"], "is", "Arsenal F.C."),
    (["Williams"], "was", ""), (["Williams"], "won", ""), (["Glass"], "can", ""), (["Bombay"], "is", ""),
])
def test_common_forms_of_a_name_need_no_website(monkeypatch, core, verb, title):
    class Local:
        def title_of(self, name):
            titles = ("Mouse", "Potato", "Oyster", "Cherry", "Juventus FC", "Arsenal F.C.", "William", "Glas")
            return next((known for known in titles if known.casefold() == name.casefold()), "")
    monkeypatch.setattr(detector.wikilocal, "get", Local)
    assert detector._own_form(core, verb) == title
