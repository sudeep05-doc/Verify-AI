"""English only: a clear message for other languages, and no nonsense read from their pictures."""
import pytest

import language
import main
import ocr
import photos
from article import Article
from test_feedback_share import client  # noqa: F401  (shared fixture)
from test_ocr import FIXTURE, _data_url

HINDI = "ताजमहल आगरा में स्थित है और इसे शाहजहाँ ने बनवाया था।"
BENGALI = "তাজমহল আগ্রায় অবস্থিত এবং শাহজাহান এটি নির্মাণ করেছিলেন।"
NONSENSE = "OAs Ss SST aS A ST TAS at Seri te we dhe 8 ROR 4 atte GT fea stete TINT fear"


@pytest.mark.parametrize("text, other", [
    (HINDI, True), (BENGALI, True), ("يقع برج إيفل في باريس، فرنسا", True),
    ("The Taj Mahal is in Agra.", False), ("", False), (None, False), ("12345 !!! 😀", False),
    ("Café São Paulo: Zoë’s naïve résumé", False),
    ("𝗕𝗿𝗲𝗮𝗸𝗶𝗻𝗴: 𝗙𝗹𝗼𝗼𝗱 in Chennai", False),                       # styled letters used in posts
    ("The minister said 'यह गलत है' at the rally in Delhi on Monday.", False),   # an English report with a quote
])
def test_other_alphabets_are_recognised(text, other):
    assert language.uses_other_alphabet(text) is other


@pytest.mark.parametrize("text", [HINDI, BENGALI])
def test_other_languages_get_a_clear_message_and_keep_the_free_check(client, text):
    before = client.get("/api/guest").json()["remaining"]
    r = client.post("/api/verify", json={"text": text})
    assert r.status_code == 422 and "English text only" in r.json()["detail"]
    assert not main.detector.analyze.called
    assert client.get("/api/guest").json()["remaining"] == before


def test_a_caption_in_another_language_is_refused(client):
    r = client.post("/api/verify", json={"image": _data_url(FIXTURE.read_bytes()), "caption": HINDI})
    assert r.status_code == 422 and "caption in English" in r.json()["detail"]


def test_an_article_in_another_language_is_refused(client, monkeypatch):
    page = Article(url="https://a.in/1", final_url="https://a.in/1", domain="a.in", title="Taj Mahal", text=HINDI * 5)
    monkeypatch.setattr(main.articles, "fetch_article", lambda url: page)
    r = client.post("/api/verify", json={"url": "https://a.in/1"})
    assert r.status_code == 422 and "another language" in r.json()["detail"]


@pytest.fixture
def pieces(monkeypatch):
    # Known words are one piece, others three, without loading the model's files.
    known = set("huge flood hits chennai airport passengers stranded flights cancelled".split())
    monkeypatch.setattr(language, "_pieces_per_word", lambda words: sum(1 if w in known else 3 for w in words) / len(words))


def test_nonsense_from_a_foreign_picture_is_not_checked(client, monkeypatch, pieces):
    monkeypatch.setattr(ocr, "read_text", lambda data: NONSENSE)
    monkeypatch.setattr(photos, "search", lambda data: [])
    image = _data_url(FIXTURE.read_bytes())
    r = client.post("/api/verify", json={"image": image})
    assert r.status_code == 422 and "readable English text" in r.json()["detail"]
    caption = "Huge flood hits the airport in Chennai today"
    r = client.post("/api/verify", json={"image": image, "caption": caption})
    assert r.status_code == 200
    assert main.detector.analyze.call_args.args[0] == caption and r.json()["source"]["text"] == ""


def test_an_english_headline_without_common_words_is_kept(pieces):
    assert language.reads_as_english("Huge flood hits Chennai airport, passengers stranded, flights cancelled")
    assert not language.reads_as_english("")


def test_missing_model_files_do_not_block_the_check(monkeypatch):
    def broken(words):
        raise OSError("no files")
    monkeypatch.setattr(language, "_pieces_per_word", broken)
    assert language.reads_as_english("Huge flood hits Chennai airport")
