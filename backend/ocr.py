"""Read the text in an uploaded image (a screenshot of a post, a forwarded picture with a caption).

Uses the free Tesseract OCR program (`brew install tesseract`, or `apt-get install
tesseract-ocr` on a Linux server). The image bytes go to Tesseract on stdin and are never
written to disk or stored. This module only reads words; photos.py looks for the photo itself.
"""
import base64
import binascii
import os
import re
import shutil
import subprocess
import threading

MAX_IMAGE_BYTES = 5 * 1024 * 1024
MIN_TEXT = 30
OCR_TIMEOUT = 40
OCR_LANGUAGE = "eng"      # Verify AI checks English only (see language.py)
_slots = threading.BoundedSemaphore(2)   # OCR is CPU-heavy: at most two images at a time

_SIGNATURES = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
)


class ImageError(ValueError):
    """A problem the user can fix (wrong file, too big, no readable text)."""


def _tesseract():
    """The Tesseract program. A background service (launchd) has no Homebrew folders on its
    PATH, so the usual install places are tried too; TESSERACT_CMD overrides them."""
    for candidate in (os.getenv("TESSERACT_CMD"), shutil.which("tesseract"),
                      "/opt/homebrew/bin/tesseract", "/usr/local/bin/tesseract", "/usr/bin/tesseract"):
        if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def available():
    return _tesseract() is not None


def _mime(data):
    for signature, mime in _SIGNATURES:
        if data.startswith(signature):
            return mime
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def decode(data_url):
    """'data:image/png;base64,....' (or bare base64) -> (bytes, mime). Checks the real file type."""
    payload = data_url.split(",", 1)[1] if data_url.startswith("data:") else data_url
    try:
        data = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as error:
        raise ImageError("That file couldn't be read. Please upload a PNG, JPEG or WebP image.") from error
    if len(data) > MAX_IMAGE_BYTES:
        raise ImageError("That image is too large. Please upload one under 5 MB.")
    mime = _mime(data)
    if mime is None:
        raise ImageError("Please upload a PNG, JPEG, WebP or GIF image.")
    return data, mime


def read_text(data):
    """The text Tesseract finds in the image bytes."""
    program = _tesseract()
    if not program:
        raise RuntimeError("Tesseract is not installed")
    with _slots:
        done = subprocess.run(
            [program, "stdin", "stdout", "-l", OCR_LANGUAGE, "--psm", "3"],
            input=data, capture_output=True, timeout=OCR_TIMEOUT, check=False,
        )
    if done.returncode != 0:
        raise ImageError("We couldn't read that image. Please try a clearer screenshot.")
    return done.stdout.decode("utf-8", "replace")


# App buttons and counters that screenshots of posts are full of.
_CHROME = re.compile(
    r"^(?:like|reply|share|comment|comments|retweet|repost|follow|following|send|save|more|"
    r"\d+[.,]?\d*\s*[kKmM]?\s*(?:likes?|views?|comments?|shares?|retweets?|reposts?)|"
    r"\d{1,2}:\d{2}(?:\s*[ap]m)?|[\W\d_]+)$",
    re.I,
)


_UI_WORDS = re.compile(
    r"\b(?:like[sd]?|reply|replies|share[sd]?|comments?|retweets?|reposts?|quotes?|views?|follow(?:ing|ers)?|"
    r"send|save[sd]?|bookmarks?|more|translate|see\s+translation|show\s+more|read\s+more|sponsored|"
    r"verified|edited|pinned|[\d.,]+\s*[kKmM]?)\b", re.I)
# A post header: "Science Daily @sciencefacts · 2h", "Asha Roy · 5 Jan", "@user replied".
_HEADER = re.compile(r"@\w{2,}|(?:^|\s)[·•|-]\s*(?:\d{1,2}\s*[smhdw]|\d{1,2}\s+[A-Z][a-z]{2}|[A-Z][a-z]{2}\s+\d{1,2})\b")


def _is_chrome(line):
    if _CHROME.match(line):
        return True
    if len(line) <= 70 and _HEADER.search(line):
        return True
    # "Reply  Repost  2.4K likes  Share": nothing left once the buttons and counts are removed.
    return sum(ch.isalpha() for ch in _UI_WORDS.sub("", line)) < 3


def clean(text):
    """Join the lines of each paragraph, drop app buttons and stray symbols."""
    paragraphs, current = [], []
    for line in text.splitlines():
        line = re.sub(r"\s+", " ", line).strip()
        if not line or _is_chrome(line) or sum(ch.isalpha() for ch in line) < 3:
            if current:
                paragraphs.append(" ".join(current))
                current = []
            continue
        if current and current[-1].endswith("-") and line[:1].islower():
            current[-1] = current[-1][:-1] + line   # a word split across lines
        else:
            current.append(line)
    if current:
        paragraphs.append(" ".join(current))
    joined = "\n\n".join(p for p in paragraphs if len(p) >= 3)
    return joined[:8000]


def _words(text):
    return re.findall(r"[^\W_]{2,}", text.casefold())


def _readable(text):
    """Is this a sentence someone wrote, rather than scraps read from signs and shirts in a photo?"""
    tokens = text.split()
    real = [token for token in tokens if re.fullmatch(r"[\"'(\u201c\u2018]?[^\W\d_]{2,}[^\w\s]{0,2}", token)]
    return len(tokens) >= 6 and len(real) >= 0.6 * len(tokens)


def join_caption(caption, found):
    """The text to check: the caption first, then the words in the image unless they repeat it.

    Without a caption the image's words are used as they are. With one, scraps are left out: a
    wrong word read from a photo must not become a statement of the post."""
    if not caption:
        return found
    ours, theirs = set(_words(caption)), set(_words(found))
    if not theirs or not _readable(found):
        return caption
    shared = len(ours & theirs)
    if shared >= 0.8 * len(theirs):
        return caption
    if ours and shared >= 0.8 * len(ours):
        return found
    end = "" if caption[-1] in ".!?\u201d\"" else "."
    return f"{caption}{end}\n\n{found}"[:8000]
