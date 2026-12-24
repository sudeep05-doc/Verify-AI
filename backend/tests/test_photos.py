"""The photo library, captions, and how a matching fact-check changes the answer."""
import io
import random
import time

import pytest

pytest.importorskip("cv2")
from PIL import Image, ImageDraw, ImageFilter, ImageOps

import main
import ocr
import photos
from test_feedback_share import client, sign_up  # noqa: F401  (shared fixture)
from test_ocr import FIXTURE, _data_url

STORY = "Huge flood submerges Chennai airport runway this morning after heavy rain"
DEBUNK = "Fact Check: Old photo of flooded runway falsely shared as Chennai airport flood"


def scene(seed, size=(900, 600)):
    """A made-up 'photo' with plenty of detail."""
    rnd = random.Random(seed)
    picture = Image.new("RGB", size, tuple(rnd.randrange(60, 200) for _ in range(3)))
    draw = ImageDraw.Draw(picture)
    for _ in range(260):
        x, y, w, h = rnd.randrange(size[0]), rnd.randrange(size[1]), rnd.randrange(8, 90), rnd.randrange(8, 90)
        shape = rnd.choice((draw.ellipse, draw.rectangle))
        shape((x, y, x + w, y + h), fill=tuple(rnd.randrange(256) for _ in range(3)))
    return picture.filter(ImageFilter.GaussianBlur(1.2))


def jpeg(picture, **options):
    data = io.BytesIO()
    picture.save(data, "JPEG", quality=80, **options)
    return data.getvalue()


@pytest.fixture
def library():
    with photos.closing(photos._connect()) as db, db:
        photos.add_article(db, "altnews.in", "Alt News", "https://www.altnews.in/runway", DEBUNK, "2026-12-01",
                           [("a", photos.open_photo(jpeg(scene(1))))])
        for i in range(2, 6):
            photos.add_article(db, "boomlive.in", "BOOM", f"https://www.boomlive.in/{i}", f"Other story {i}", "",
                               [(str(i), photos.open_photo(jpeg(scene(i))))])
        photos.finish(db)
        photos._set_meta(db, "updated", time.time())


@pytest.mark.parametrize("change", [
    lambda p: p.crop((90, 60, 810, 560)),
    lambda p: p.resize((330, 220)),
    ImageOps.mirror,
    lambda p: ImageOps.expand(p, (40, 220), "white"),   # inside a post screenshot
])
def test_finds_a_changed_copy_of_a_library_photo(library, change):
    found = photos.search(jpeg(change(scene(1))))
    assert [match["url"] for match in found] == ["https://www.altnews.in/runway"]
    assert found[0]["sure"]


def test_a_mirrored_copy_is_reported_as_mirrored(library):
    assert photos.search(jpeg(ImageOps.mirror(scene(1))))[0]["mirrored"] is True
    assert photos.search(jpeg(scene(1)))[0]["mirrored"] is False


def test_an_unknown_or_plain_photo_matches_nothing(library):
    assert photos.search(jpeg(scene(77))) == []
    assert photos.search(jpeg(Image.new("RGB", (600, 400), "navy"))) == []


def test_search_without_a_library_says_it_did_not_look():
    assert photos.search(jpeg(scene(1))) is None
    assert photos.status()["photos"] == 0


def test_a_shared_frame_does_not_make_different_photos_match():
    """Many fact-checks show the same app frame around different photos."""
    frame = scene(500, (900, 260))

    def post(seed):
        page = Image.new("RGB", (900, 860), "white")
        page.paste(frame, (0, 0))
        page.paste(scene(seed), (0, 260))
        return page

    with photos.closing(photos._connect()) as db, db:
        for i in range(10, 18):
            photos.add_article(db, "factly.in", "Factly", f"https://factly.in/{i}", f"Story {i}", "",
                               [(str(i), photos.open_photo(jpeg(post(i))))])
        photos.finish(db)
    assert photos.search(jpeg(post(99))) == []
    assert photos.search(jpeg(post(12)))[0]["url"] == "https://factly.in/12"


def test_an_article_is_added_once_and_new_ones_are_found_without_a_restart(library):
    with photos.closing(photos._connect()) as db, db:
        assert photos.add_article(db, "x", "X", "https://www.altnews.in/runway", "again", "", []) == []
    assert photos.search(jpeg(scene(40))) == []
    with photos.closing(photos._connect()) as db, db:
        photos.add_article(db, "snopes.com", "Snopes", "https://www.snopes.com/new", "New one", "",
                           [("n", photos.open_photo(jpeg(scene(40))))])
        photos.finish(db)
    assert photos.search(jpeg(scene(40)))[0]["name"] == "Snopes"


def test_the_library_stays_within_its_limit(library, monkeypatch):
    monkeypatch.setattr(photos, "MAX_PHOTOS", 3)
    with photos.closing(photos._connect()) as db, db:
        photos.finish(db)
    assert photos.status()["photos"] == 3
    assert photos.search(jpeg(scene(1))) == []      # the oldest went first


def test_feed_items_and_picture_links():
    xml = """<item><title><![CDATA[Fact Check: Old &amp; false]]></title><link>https://s.in/a</link>
      <pubDate>Mon, 21 Dec 2026 10:00:00 +0000</pubDate></item>
      <item><title>\u0c35\u0c30\u0c26 \u0c2b\u0c4b\u0c1f\u0c4b \u0c28\u0c3f\u0c1c\u0c2e\u0c3e</title><link>https://s.in/telugu-b</link></item>"""
    assert photos.feed_items(xml) == [("https://s.in/a", "Fact Check: Old & false", "2026-12-21")]
    html = '<meta property="og:image" content="https://s.in/cover-1024x576.jpg"><article><p>Text</p></article>'
    assert photos.picture_links(html, "https://s.in/a", cover=True) == ["https://s.in/cover-1024x576.jpg"]
    assert photos.picture_links(html, "https://s.in/a", cover=False) == []


def test_one_site_failing_does_not_stop_the_update(monkeypatch):
    def read(site, known, pages):
        if site[1] == "BOOM":
            raise OSError("down")
        return ([("https://a.in/1", "Title", "2026-12-20", [("s", photos.open_photo(jpeg(scene(3))))])], "1 new articles") \
            if site[1] == "Alt News" else ([], "0 new articles")

    monkeypatch.setattr(photos, "_read_site", read)
    notes = photos.update()
    assert notes["BOOM"].startswith("failed") and notes["Alt News"] == "1 new articles"
    status = photos.status()
    assert status["photos"] == 1 and status["updated"] and not photos._due()


# ---------------------------------------------------------------- captions

def test_the_caption_comes_first_and_repeats_and_scraps_are_left_out():
    words = "The runway of Chennai airport is completely under water today"
    assert ocr.join_caption("", words) == words
    assert ocr.join_caption("Flood in Chennai", "") == "Flood in Chennai"
    assert ocr.join_caption("Flood in Chennai", "EXIT 24 kx |~ aa1 Gate") == "Flood in Chennai"
    assert ocr.join_caption("Flood in Chennai", words) == f"Flood in Chennai.\n\n{words}"
    assert ocr.join_caption(words + " and flights are off", words) == words + " and flights are off"
    assert ocr.join_caption("Chennai airport under water", words) == words


def verdict(tone, answer, overall, label):
    return {"verdict": "Not evaluated", "probability": 0.5, "overall_verdict": overall,
            "plain": {"tone": tone, "answer": answer, "summary": "Summary."},
            "claims": [{"claim": STORY, "label": label, "evidence": []}]}


@pytest.fixture
def post_image(client, monkeypatch):
    """Send a photo with a caption; the claim checker's own answer is given by the test."""
    monkeypatch.setattr(ocr, "read_text", lambda data: "")
    monkeypatch.setattr(main.detector, "fact_checker_lookup", lambda *a, **k: [])

    def send(picture, answer=None, **body):
        answer = answer or verdict("unclear", "Can't tell", "Not enough evidence", "NOT ENOUGH INFO")
        seen = []
        monkeypatch.setattr(main.detector, "analyze", lambda text, **k: seen.append(text) or answer)
        response = client.post("/api/verify", json={"image": _data_url(picture, "image/jpeg"), **body})
        return response, seen
    return send


def test_a_debunk_of_the_same_story_decides_the_answer(library, post_image):
    response, seen = post_image(jpeg(scene(1)), caption=STORY)
    result = response.json()
    assert seen == [STORY]
    assert result["plain"]["answer"] == "Likely FAKE"
    assert result["fact_checks"][0]["name"] == "Alt News"
    match = result["source"]["photo"]["matches"][0]
    assert match["same_story"] and match["verdict"] == "false"


def test_a_real_event_with_a_debunked_photo_is_partly_false(library, post_image):
    result = post_image(jpeg(scene(1)), verdict("real", "Likely REAL", "Mostly supported", "SUPPORTS"),
                        caption=STORY)[0].json()
    assert result["plain"]["answer"] == "Partly FALSE" and "photo" in result["plain"]["summary"]


@pytest.mark.parametrize("words, title, same", [
    ("Families search for loved ones after the Asansol coal mine tragedy",
     "Religious cult video from Pune falsely viral as Asansol mine tragedy", True),
    ("Devotees of a religious cult gather in Pune",      # the photo's true story
     "Religious cult video from Pune falsely viral as Asansol mine tragedy", False),
    ("Old video from Pune is shared as the Asansol mine tragedy, it is fake",   # already a debunk
     "Religious cult video from Pune falsely viral as Asansol mine tragedy", False),
    ("Proud of our Indian soldiers guarding Siachen in the snow",
     "This video shows French mountain infantry inside a snow shelter, not Indian soldiers in Siachen", True),
    ("French mountain infantry sleeping in a snow shelter",
     "This video shows French mountain infantry inside a snow shelter, not Indian soldiers in Siachen", False),
    ("Tribal protesters march to the Chhattisgarh Assembly today",
     "Video of Zulu cultural procession in South Africa shared as tribal protesters march towards Chhattisgarh Assembly", True),
    ("Indian flag trampled by people in Canada, shameful",
     "Viral Video Of People Trampling Indian National Flag In Canada Is Altered", True),
    ("Beautiful sunset at Marina beach in Chennai this evening",
     "Viral Video Of People Trampling Indian National Flag In Canada Is Altered", False),
    ("Rahul Gandhi visits a school in Wayanad and meets students",      # only the name is shared
     "Viral video shows Ritu Barala accusing Delhi Police of assault, not Rahul Gandhi of misbehaviour", False),
    ("India beat Canada in the hockey final today",
     "Viral Video Of People Trampling Indian National Flag In Canada Is Altered", False),
])
def test_same_story_compares_the_post_with_the_false_part_of_the_headline(words, title, same):
    found, answer = main.detector.same_photo_story(words, title)
    assert found is same
    assert not same or answer == "false"


def test_a_photo_from_another_story_does_not_change_the_answer(library, post_image):
    real = verdict("real", "Likely REAL", "Mostly supported", "SUPPORTS")
    result = post_image(jpeg(scene(1)), real, caption="The Eiffel Tower is in Paris, the capital of France.")[0].json()
    assert result["plain"]["answer"] == "Likely REAL"
    assert "be careful with the photo" in result["plain"]["summary"]
    assert result["source"]["photo"]["matches"][0]["same_story"] is False
    assert result["fact_checks"] == []


def test_an_unknown_photo_is_never_called_genuine(library, post_image):
    result = post_image(jpeg(scene(88)), caption=STORY)[0].json()
    assert result["source"]["photo"]["searched"] and result["source"]["photo"]["matches"] == []
    assert result["plain"]["answer"] == "Can't tell"
    assert "can't yet tell" in result["source"]["note"]


def test_a_known_photo_with_no_words_is_shown_without_a_verdict(library, post_image):
    response, seen = post_image(jpeg(scene(1)))
    result = response.json()
    assert response.status_code == 200 and seen == []
    assert result["plain"]["answer"] == "Can't tell" and len(result["source"]["photo"]["matches"]) == 1


def test_no_words_and_no_match_asks_for_a_caption(library, post_image):
    response, _ = post_image(jpeg(scene(88)))
    assert response.status_code == 422 and "what the post says" in response.json()["detail"]


def test_a_failing_photo_search_never_fails_the_check(post_image, monkeypatch):
    def broken(data):
        raise RuntimeError("broken")
    monkeypatch.setattr(photos, "search", broken)
    response, _ = post_image(jpeg(scene(1)), caption=STORY)
    assert response.status_code == 200 and response.json()["source"]["photo"]["searched"] is False


def test_recheck_keeps_caption_and_photo_match(library, client, post_image):
    sign_up(client)
    first = post_image(jpeg(scene(1)), caption=STORY, photo_info={"taken": "2019-08-01", "software": "Photoshop"})[0].json()
    again = client.post(f"/api/history/{first['id']}/recheck")
    assert again.status_code == 200, again.text
    source = again.json()["source"]
    assert source["caption"] == STORY and source["info"]["taken"] == "2019-08-01"
    assert source["photo"]["matches"][0]["name"] == "Alt News"
    assert again.json()["plain"]["answer"] == "Likely FAKE"


def test_a_shared_result_leaves_out_the_photos_hidden_data(library, client, post_image):
    sign_up(client)
    first = post_image(jpeg(scene(1)), caption=STORY, photo_info={"taken": "2019-08-01"})[0].json()
    assert first["source"]["info"] == {"taken": "2019-08-01"}
    token = client.post("/api/share", json={"check_id": first["id"]}).json()["token"]
    assert "info" not in client.get(f"/api/shared/{token}").json()["source"]
    assert client.get(f"/api/history/{first['id']}").json()["source"]["info"] == {"taken": "2019-08-01"}


def test_hidden_data_is_limited_to_a_date_and_a_program(post_image):
    assert post_image(jpeg(scene(1)), caption=STORY, photo_info={"taken": "yesterday"})[0].status_code == 422
    result = post_image(jpeg(scene(1)), caption=STORY, photo_info={"software": "GIMP", "gps": "22.5,88.3"})[0].json()
    assert result["source"]["info"] == {"software": "GIMP"}
