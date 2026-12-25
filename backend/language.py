"""Is this English? Verify AI checks English-language news only.

Two different questions:
- uses_other_alphabet(): text somebody typed, or an article, written mostly in another alphabet
  (Hindi, Bengali, Arabic ...). Languages in our own alphabet, such as Hindi typed in English
  letters, are not recognised.
- reads_as_english(): words read from a picture. The reader (Tesseract) only knows English, so it
  turns a Hindi picture into nonsense such as "OAs Ss SST aS A ST". Real English words are mostly
  known to the claim model as one piece, nonsense falls into many. The limits were chosen on 29
  pictures from fact-check articles.
"""
import functools
import logging
import re
import threading
import unicodedata

ENGLISH_ONLY = "Verify AI checks English text only."
MAX_PIECES = 1.45       # word pieces per word
MAX_ORDINARY = 1.15     # the same for lowercase words of 4+ letters
MIN_COMMON = 0.2        # or: this share of very common words (for text full of names)
_COMMON = set(
    "the of and in to is was for on that with as by at from are his has have it an be this not who were or its after "
    "their which but her he she they had will been about into more than when over all out up against no before between "
    "during under says said new first one two also if can would there what how why where you your we our my do does did "
    "just only most other some now".split())
_lock = threading.Lock()


def uses_other_alphabet(text):
    """Are most letters from another alphabet? An English post that quotes some Hindi still counts as English."""
    latin = other = 0
    for ch in unicodedata.normalize("NFKC", text or ""):     # styled letters in posts become plain ones
        if ch.isascii():
            latin += ch.isalpha()
        elif unicodedata.category(ch)[0] in "LM":            # letters, and the vowel signs of Indian scripts
            if "LATIN" in unicodedata.name(ch, ""):
                latin += 1
            else:
                other += 1
    return other > latin


@functools.lru_cache(maxsize=1)
def _tokenizer():
    from transformers import AutoTokenizer
    import detector
    return AutoTokenizer.from_pretrained(detector.NLI_MODEL)


def _pieces_per_word(words):
    with _lock:      # one tokenizer, many requests
        return sum(len(_tokenizer().tokenize(word)) for word in words) / len(words)


def reads_as_english(text):
    written = re.findall(r"[^\W\d_]{2,}", text or "")[:400]
    words = [word.casefold() for word in written]
    if not words:
        return False
    if sum(word in _COMMON for word in words) >= MIN_COMMON * len(words):
        return True
    try:
        # Names fall into pieces too, so a headline full of them is judged by its ordinary words.
        ordinary = [word for word in written if word.islower() and len(word) >= 4]
        return _pieces_per_word(words) <= MAX_PIECES or (
            len(ordinary) >= 3 and _pieces_per_word(ordinary) <= MAX_ORDINARY)
    except Exception:    # the model files are missing: better to check the words than to refuse them
        logging.exception("The English check could not run")
        return True
