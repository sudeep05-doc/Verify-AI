"""Fake-news links: copycat websites, sites that admit to satire, debunks and other outlets' reports."""
import pytest

import article
import detector
import main
import websearch
from test_article import resolver

STORY = "<article>" + "<p>The minister bought a large underground bunker in the north of the country on Friday.</p>" * 5 + "</article>"
MENU = "".join(f'<a href="https://kyivindependent.com/section-{n}">Section {n}</a>' for n in range(15))


def fetched(html, url, monkeypatch):
    article._links_back.cache_clear()
    monkeypatch.setattr(article, "fetch_html", lambda link, client=None, resolve=None:
                        (url, html) if link == url else (link, "<p>The real home page</p>"))
    return article.fetch_article(url, resolve=resolver())


def kinds(page):
    return [signal["kind"] for signal in page.signals]


def test_a_copy_of_a_newspaper_is_recognised_by_its_copied_menu(monkeypatch):
    page = fetched(f"<html><title>Bunker bought</title><body>{MENU}{STORY}</body></html>", "https://kyivindependent.eu/a", monkeypatch)
    assert page.signals[0]["kind"] == "copycat" and page.signals[0]["original"] == "kyivindependent.com"


@pytest.mark.parametrize("url", [
    "https://kyivindependent.com/a",       # the real site
    "https://news.kyivindependent.com/a",  # its own subdomain
    "https://another-paper.example/a",     # links to the paper, but has its own name
])
def test_real_sites_are_not_called_copies(url, monkeypatch):
    page = fetched(f"<html><title>Bunker bought</title><body>{MENU}{STORY}</body></html>", url, monkeypatch)
    assert "copycat" not in kinds(page)


@pytest.mark.parametrize("domain,original", [("bbc.co.uk", "bbc.com"), ("the-sun.com", "thesun.co.uk"), ("themirror.com", "mirror.co.uk")])
def test_outlets_with_two_addresses_are_not_copies(domain, original):
    assert article.copied_outlet("".join(f'<a href="https://{original}/{n}">x</a>' for n in range(50)), domain) == ""


@pytest.mark.parametrize("small_print", [
    "Disclaimer: This article is satire. Mouse Trap News is a parody site. None of this is real.",
    "By The Needling, Seattle's Only Real Fake News",
])
def test_satire_admitted_on_the_page(small_print, monkeypatch):
    page = fetched(f"<html><title>Bunker bought</title><body>{STORY}<footer>{small_print}</footer></body></html>", "https://funny.example/a", monkeypatch)
    assert "satire" in kinds(page)


def test_news_about_satire_is_not_satire(monkeypatch):
    text = "The French satirical magazine Charlie Hebdo reopened its office in Paris on Friday, its editor said."
    page = fetched(f"<html><title>Office reopens</title><body><article>{f'<p>{text}</p>' * 5}</article></body></html>", "https://paper.example/a", monkeypatch)
    assert "satire" not in kinds(page)


@pytest.mark.parametrize("about,admits", [
    ("Dunning-Kruger-Times is a subsidiary of a network of parody, satire, and tomfoolery.", True),
    ("Empire News is intended for entertainment purposes only. Our website uses only fictional names.", True),
    ("We are an independent newspaper founded in 1896, covering politics, business and sport.", False),
    ("Our columnist won the national prize for satire in 2019.", False),
    ("<nav>Books Satire News Specials</nav><ul><li><a href='/s'>Satire</a><li><a href='/n'>News</a></ul>", False),
    ("<div><a href='/s'><span>Satire</span></a> <a href='/w'>WTF News</a></div>", False),
    ("The A.V. Club began in the backpages of the satirical newspaper in 1993.", False),
])
def test_satire_admitted_on_the_about_page(about, admits, monkeypatch):
    article._read_about.cache_clear()
    asked = []
    monkeypatch.setattr(article, "fetch_html", lambda link, *a, **k: asked.append(link) or (link, f"<p>{about}</p>"))
    page = article.Article("https://x.example/a", "https://x.example/a", "x.example", about_url="https://x.example/about-us/")
    assert bool(article.admits_satire(page)) is admits
    assert asked == ["https://x.example/about-us/"]


def test_about_link_stays_on_the_same_site():
    html = '<a href="https://other.example/about">About</a><a href="/disclaimer">Disclaimer</a><a href="/about-us">About us</a>'
    assert article._about_link(html, "https://x.example/story") == "https://x.example/disclaimer"


@pytest.mark.parametrize("home,copied", [
    ('<a href="https://hackaday.com/blog">Blog</a>', ""),            # they link to each other: one organisation
    ('<a href="https://nothackaday.com/">Other</a>', "hackaday.io"),
    (article.ArticleError("blocked"), ""),                           # can't check, not a known newsroom
])
def test_sister_sites_link_back_to_each_other(home, copied, monkeypatch):
    def fetch(link, *args, **kwargs):
        if isinstance(home, Exception):
            raise home
        return link, home
    article._links_back.cache_clear()
    monkeypatch.setattr(article, "fetch_html", fetch)
    page = "".join(f'<a href="https://hackaday.io/project/{n}">x</a>' for n in range(20))
    assert article.copied_outlet(page, "hackaday.com") == copied


def test_copycat_answer_names_the_real_site():
    page = article.Article("u", "u", "page-six.us", signals=[{"kind": "copycat", "original": "pagesix.com"}])
    result = {"overall_verdict": "Not enough evidence", "plain": {}, "claims": []}
    main._link_answer(result, page, {"result": "matches"}, {"reporting": [{"name": "A"}] * 5})
    assert result["plain"]["tone"] == "fake" and "pagesix.com" in result["plain"]["summary"]


# ---- debunks

def news(*titles, domain="leadstories.com", name="Lead Stories", published=""):
    return tuple((title, f"u{n}", domain, name, published) for n, title in enumerate(titles))


@pytest.mark.parametrize("title,verdict", [
    ("Fact Check: Al Gore Did NOT Receive a $90 Million Custom Gulfstream -- Story Originated On Satire Site", "false"),
    ("Fact Check: Bondi Beach bystander who disarmed gunman not named Edward Crabtree", "false"),
    ("Fact check: Trump did not say he would resign", "false"),
    ("The prime minister did not attend the summit", "unclear"),   # an ordinary headline
])
def test_did_not_in_a_fact_check_means_false(title, verdict):
    assert detector._fact_check_verdict(title) == verdict


def test_every_fact_checker_is_searched(monkeypatch):
    searches = []
    monkeypatch.setattr(websearch, "_google_news", lambda query, bucket: searches.append(query) or ())
    websearch.fact_check_headlines("minister bought bunker")
    assert all(any(f"site:{site}" in query for query in searches) for site in websearch.FACT_CHECK_SITES)


def test_vague_headline_is_matched_to_its_debunk_through_the_story(monkeypatch):
    monkeypatch.setattr(detector, "WEB_SEARCH", True)
    monkeypatch.setattr(websearch, "_google_news", lambda query, bucket: news(
        "Fact Check: Page Six Did NOT Report Zelensky Bought Harvey Weinstein's Townhouse For $37 Million -- Impostor Website"))
    text = "Volodymyr Zelensky has bought the Manhattan townhouse of Harvey Weinstein for 37 million dollars, documents show."
    found = detector.fact_checker_lookup("From Weinstein to Zelensky: Manhattan townhouse changes hands", text, "page-six.us", text)
    assert [item["verdict"] for item in found] == ["false"]
    other = "Volodymyr Zelensky met Harvey Milk's nephew in Manhattan to discuss aid for Ukraine worth 37 million dollars."
    assert not detector.fact_checker_lookup("Zelensky visits Manhattan for aid talks", other, "x.example", other)


# ---- other outlets' reports

def test_newsrooms_count_as_reports_but_fact_checks_do_not(monkeypatch):
    monkeypatch.setattr(websearch, "_google_news", lambda query, bucket: (
        *news("Finland summons Russian ambassador", domain="aa.com.tr", name="Anadolu"),
        *news("Fact Check: Finland did not summon ambassador", domain="reuters.com", name="Reuters"),
        *news("Finland summons ambassador", domain="random-blog.example", name="Blog")))
    names = [item["source"] for item in websearch.news_headlines("Finland ambassador", reports=True)]
    assert names == ["News: Anadolu"]
    assert all("Anadolu" not in item["source"] for item in websearch.news_headlines("Finland ambassador"))   # claims: as before


@pytest.mark.parametrize("ours,theirs,same", [
    ("2026-12-26", "2026-12-24", True), ("2020-01-04", "2026-12-24", False), ("", "2026-12-24", True), ("2026-12-26", None, True)])
def test_news_from_another_time_is_another_story(ours, theirs, same):
    assert detector._same_time(ours, theirs) is same


def test_story_lead_skips_place_names_and_menu_lines():
    text = "Washington, D.C. \nSee more of our coverage in your search results.\nSenator Chuck Schumer moved 16 million dollars through a shell company, records show."
    assert detector.story_lead("Chuck Schumer's NASA Scam: $16 Million through NJ Shell Company", text).startswith("Senator Chuck Schumer")
    assert detector.story_lead("", "") == ""


def _about_page(monkeypatch, replies):
    """fetch_html gives these replies in turn; returns how often it was asked."""
    article._read_about.cache_clear()
    asked = []

    def fetch(url, *_, **__):
        asked.append(url)
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return url, reply
    monkeypatch.setattr(article, "fetch_html", fetch)
    return asked


def _timeout():
    error = article.ArticleError("too slow")
    error.__cause__ = article.httpx.ReadTimeout("too slow")
    return error


def test_a_failed_about_page_is_not_remembered(monkeypatch):
    asked = _about_page(monkeypatch, [_timeout(), _timeout(), "<p>We are a satire website.</p>"])
    assert article._about_text("https://joke.example/about/") == ""          # two tries, both too slow
    assert "satire" in article._about_text("https://joke.example/about/")    # the next check asks again
    assert "satire" in article._about_text("https://joke.example/about/")    # and a good answer is remembered
    assert len(asked) == 3


def test_a_site_that_blocks_us_is_asked_only_once(monkeypatch):
    asked = _about_page(monkeypatch, [article.ArticleError("blocked")])
    assert article._about_text("https://joke.example/about/") == ""
    assert len(asked) == 1
