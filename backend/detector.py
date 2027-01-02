"""Claim verification using free public evidence sources and a writing-style model."""
import contextvars
from datetime import date, datetime
from collections import Counter
from contextlib import contextmanager
import json
import logging
import math
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
import time
from functools import lru_cache

import httpx

import article as articles
import beliefs
import citizenship
import counts
import figures
import judge
import lasting
import measures
import reasons
import subjects
import numbers_asked
import occasions
import offices
import asking
import oneanswer
import titles
import quantities
import websearch
import wikilocal
from pathlib import Path

TEXT_MODEL = os.getenv("TEXT_MODEL", "hamzab/roberta-fake-news-classification")
FAKE_LABEL = os.getenv("FAKE_LABEL", "FAKE")
DEFAULT_NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"


def _resolve_nli_model(value):
    """NLI_MODEL may name a fine-tuned copy: a Hugging Face name, or a folder given from
    backend/ ("nli_models/verify-ai-nli") or as a full path. Empty means the standard model."""
    if not value:
        return DEFAULT_NLI_MODEL
    inside = Path(__file__).parent / value
    return str(inside) if inside.is_dir() else value


NLI_MODEL = _resolve_nli_model(os.getenv("NLI_MODEL"))
# A copy fine-tuned on Wikipedia passages (training/README.md) judges Wikipedia evidence only;
# news and web snippets, which it never saw in training, stay with NLI_MODEL. Empty: off.
WIKI_NLI_MODEL = _resolve_nli_model(os.getenv("WIKI_NLI_MODEL")) if os.getenv("WIKI_NLI_MODEL") else ""
# The larger, more accurate model re-scores only the few passages that can decide a claim.
LARGE_NLI_MODEL = os.getenv("LARGE_NLI_MODEL", "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli")
LARGE_NLI_PASSAGES = 3
FACTCHECK_KEY = os.getenv("FACTCHECK_KEY")
# Wikimedia throttles anonymous API clients; a contact (URL or email) in the
# User-Agent, as their policy asks, makes 429 responses much rarer.
WIKIPEDIA_CONTACT = os.getenv("WIKIPEDIA_CONTACT", "")
# With a local Wikipedia copy (wikilocal.py) the online API is only a fallback for pages the
# copy lacks; WIKIPEDIA_ONLINE=0 turns that fallback off (fully offline, reproducible runs).
WIKIPEDIA_ONLINE = os.getenv("WIKIPEDIA_ONLINE", "1") != "0"
# Ask Wikipedia for the new title of a page the local copy lacks ("Meghan Markle" is now
# "Meghan, Duchess of Sussex"). One small request per unknown name, kept in the disk cache.
WIKIPEDIA_RENAMES = WIKIPEDIA_ONLINE
# Third step (websearch.py): live Wikidata facts, news headlines and (with BRAVE_API_KEY) web
# pages, used when Wikipedia cannot decide or the claim is about something that changes.
WEB_SEARCH = os.getenv("WEB_SEARCH", "1") != "0"
_TIME_SENSITIVE = re.compile(
    r"\b(?:current(?:ly)?|now|present|incumbent|latest|recent(?:ly)?|today|this (?:year|month|week)|"
    r"as of|still|new(?:ly)? (?:elected|appointed)|prime minister|president|chief minister|governor|"
    r"ceo|chief executive|chairman|chairperson|captain|head of|leader|minister|population|"
    r"record|richest|20(?:2[3-9]|[3-9]\d))\b",
    re.I,
)
MAX_CLAIMS = 5
SOURCE_TIMEOUT = 5
# GDELT is often slow or unreachable (from the Mac server it never answers), so it is off
# unless GDELT=1. Google News covers recent headlines and the "big event" check instead.
GDELT_ENABLED = os.getenv("GDELT", "0") == "1"
# When on, fail fast and stop asking for a while.
GDELT_TIMEOUT = float(os.getenv("GDELT_TIMEOUT", "2"))
GDELT_COOLDOWN = 300
# Parallel claim checks; Wikipedia requests are capped separately to avoid HTTP 429.
CLAIM_WORKERS = 4
WIKIPEDIA_CONCURRENCY = 3
MIN_STYLE_WORDS = 60

logger = logging.getLogger(__name__)
_style_clf = None
_nli_clf = None
_wiki_nli_clf = None
_WIKI_EVIDENCE = contextvars.ContextVar("wiki_evidence", default=False)   # scoring a Wikipedia passage
_model_lock = threading.Lock()  # guards model loading
_style_lock = threading.Lock()  # one inference at a time per model
_nli_lock = threading.Lock()
_wikipedia_slots = threading.BoundedSemaphore(WIKIPEDIA_CONCURRENCY)
_gdelt_down_until = 0.0

_NUMBER_OR_DATE = re.compile(
    r"\b\d+(?:[.,]\d+)*(?:%|st|nd|rd|th)?\b|"
    r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|"
    r"Dec(?:ember)?)\s+\d{1,2}(?:,\s*\d{4})?\b|"
    r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
    re.I,
)
_NAMED_ENTITY = re.compile(
    r"\b[A-Z]{2,}\b|\b[A-Z][a-z]+(?:\s+(?:of|the|and|de|van)\s+)?"
    r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b"
)
_FACTUAL_VERB = re.compile(
    r"\b(?:is|are|was|were|be|been|being|has|have|had|does|do|did|"
    r"can|will|contains?|includes?|located|founded|created|invented|"
    r"discovered|announced|reported|won|lost|died|born|became|reached|"
    r"completed|designed|constructed|weighs?|stands?|attracts?|"
    r"produced|caused|increased|decreased|occurred|happened|acquired|"
    r"bought|sold|visited|developed|released|introduced|serves?|"
    r"leads?|wrote|published|signed|passed|approved|banned|requires?|"
    r"consists?|measures?|weighs?|costs?|covers?|owns?|controls?|"
    r"runs?|operates?|states?|shows?|found|built|launched|opened|"
    r"closed|named|appointed|elected|resigned|attended|played|scored|"
    r"ranked|lies|orbits|flows|crosses|extends|reaches)\b",
    re.I,
)
_OPINION = re.compile(
    r"\b(?:i think|i believe|in my opinion|in my view|seems to me|"
    r"i feel|should|ought to|worst|wonderful|terrible|amazing|"
    r"boring|beautiful|ugly|obviously)\b",
    re.I,
)
_COMMON_SENTENCE_STARTS = {
    "a", "an", "according", "after", "although", "as", "at", "before",
    "because", "based", "but", "by", "during", "for", "from", "he",
    "here", "i", "if", "in", "it", "meanwhile", "most", "once", "on",
    "one", "or", "she", "since", "some", "that", "the", "their", "there",
    "these", "they", "this", "those", "to", "we", "when", "while", "with",
}
_ROLE_ENTITY = re.compile(
    r"\b(?:PM|Prime Minister|President|Chief Minister|CM|King|Queen|Pope)\s+"
    r"(?:of\s+)?[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}\b"
)
_PROPER_NAME = re.compile(
    r"\b[A-Z][a-z]+(?:\s+(?:(?:of|the|and|de|van)\s+)?[A-Z][a-z]+)+\b"
)
_SINGLE_ENTITY = re.compile(r"\b[A-Z][a-z]{2,}\b")
# Acronyms such as DNA, RNA, NASA, WHO (optionally pluralised: "GPUs").
_ACRONYM = re.compile(r"\b[A-Z]{2,}(?:s\b|\b)")
# Subject written before a comma or "or": "DNA, or deoxyribonucleic acid, is ...".
_LEADING_SUBJECT = re.compile(
    r"^\s*(?:the\s+)?(?P<subject>[A-Z][\w'-]*(?:\s+[A-Z][\w'-]*){0,4})\s*(?:,|\s+or\s)",
)
# "DNA, or deoxyribonucleic acid, is ..." -> alias clause removed before splitting.
_SUBJECT_ALIAS = re.compile(
    r"^(?P<subject>\s*(?:the\s+)?[A-Z][\w'-]*(?:\s+[A-Z][\w'-]*){0,4})"
    r"\s*,?\s+or\s+(?P<alias>[^,()]{2,80}?)\s*,\s*",
)
_DISAMBIGUATION = re.compile(r"\(disambiguation\)\s*$", re.I)
_LEADING_PRONOUN = re.compile(
    r"^(?P<pronoun>It|Its|This\s+(?:process|method|molecule|system|organism|structure|"
    r"technique|reaction|compound|substance|organ|disease|event|theory))\b(?P<rest>.*)$",
    re.S,
)
# Sentence subject before its main verb: "Photosynthesis is ...", "The Eiffel Tower was ...".
_SENTENCE_SUBJECT = re.compile(
    r"^(?:the\s+)?(?P<subject>[A-Z][\w'-]+(?:\s+[\w'-]+){0,3}?)\s+"
    r"(?:is|are|was|were|has|have|had|can|will|does|do)\b",
)
# Words that open a sentence but are not its topic ("These plates ...", "Where ...").
_NON_TOPIC_STARTS = {
    "these", "this", "those", "such", "where", "when", "while", "many", "most", "some",
    "each", "every", "all", "both", "its", "it", "they", "there", "here", "what", "which",
}
# A claim that refers back to the paragraph topic ("These plates ...", "This process ...").
_ANAPHORIC_START = re.compile(r"^(?:these|this|those|such|they|it|its|their)\b", re.I)
# ", known as the asthenosphere," and similar appositives stay inside their clause.
_APPOSITIVE = re.compile(
    r",\s*((?:also\s+)?(?:known|referred\s+to)\s+as|(?:also\s+)?called|named)\s+([^,]{1,80}),",
    re.I,
)
# "convert(s) A into B", "transform A into B", "turn A into B", "change A to B".
_DIRECTIONAL = re.compile(
    r"\b(?P<verb>(?:convert|transform|turn|chang)(?:s|es|ed|ing|e)?)\s+(?P<a>[^,;.]+?)\s+"
    r"(?P<prep>into|to)\s+(?P<b>[^,;.]+?)(?=\s*(?:[,;.]|$|\s+(?:and|which|while|by|in|for)\b))",
    re.I,
)
# "The Earth orbits the Moon", "Mars is larger than Venus": true one way round only.
_ONE_WAY = re.compile(
    r"^(?P<a>[^,;]+?)\s+(?:(?:is|are|was|were)\s+(?:\w+\s+)?(?!(?:other|rather)\b)(?:\w+er|more\s+\w+|less\s+\w+)\s+than|"
    r"orbit(?:s|ed)?|(?:revolves?|revolved|circles?|goes|moves)\s+a?round)\s+"
    r"(?P<b>[^,;.]+?)(?=\s*(?:[,;.?!]|$|\s+(?:and|which|while|by|in|on|at|for|during|every|once|to|with)\b))", re.I)
# Paragraph topic for the claim being verified (set by analyze()).
_TOPIC = contextvars.ContextVar("claim_topic", default="")
# Domain of an article being checked from a link: it must never count as evidence for itself.
_EXCLUDE_SITE = contextvars.ContextVar("exclude_site", default="")
# News mode (claims from a news link): background sources may only decide claims about their own story.
_NEWS_MODE = contextvars.ContextVar("news_mode", default=False)
# Off while an answer drafted by the chat's language model is checked: the judge is the same model underneath.
_JUDGE_ALLOWED = contextvars.ContextVar("judge_allowed", default=True)
# Names and places from the whole pasted paragraph ("India", "West Bengal"): pages that only
# share the subject's name ("Brainware", a US company) are dropped unless they mention one.
_CONTEXT = contextvars.ContextVar("paragraph_context", default=())


def _evidence_domain(item):
    if item.get("_domain"):
        return item["_domain"]
    name, _, detail = item.get("source", "").partition(": ")
    if name == "GDELT" and detail:
        return detail
    return websearch.domain_of(item.get("url", ""))


def _without_own_site(items):
    excluded = _EXCLUDE_SITE.get()
    if not excluded:
        return items
    return [item for item in items if not websearch.same_site(_evidence_domain(item), excluded)]

# NLI thresholds for claim-level aggregation (max-evidence logic).
# Switches for the ablation study in evaluate.py. Everything is on in production.
FEATURES = {
    "max_evidence": True,      # off: majority vote of passage stances
    "sentence_premise": True,  # off: the first INTRO_CHARS characters of each page
    "direction_check": True,   # reversed "A into B" claims
    "amount_check": True,      # numbers and units compared with the source
    "primary_override": True,  # the subject's own article settles conflicts
    "title_spans": True,       # exact article titles written in the claim pick the subject
    "opening_title": True,     # the name a claim opens with is its subject ("Uranium's symbol is U")
    "kind_variants": True,     # "Tool is a band" also reads "Tool (band)"
    "whole_sentences": True,   # "Rourke Jr. (born 1952) is ..." is one sentence, not two
    "real_sentences": True,    # book-list scraps ("Tatum O'Neal (2005).") lose to real sentences
    "other_subject": True,     # an article about someone else ("Amy Carlson") cannot decide
    "paragraph_context": True, # namesake pages outside the paragraph's places/names dropped
    "ranking_check": True,     # "the best / beats any X in India" checked against rankings
    "second_look": os.getenv("SECOND_LOOK", "1") == "1",  # undecided claims: more pages, read sentence by sentence
    "own_page_refute": True,   # the subject's own article may say "no" with one shared word when both models are sure
    "myths": True,             # Wikipedia's lists of misconceptions; one headline does not make a general fact
    "counts": True,            # "India has 28 states": the number on the subject's own page
    "backed_support": True,    # a not-quite-sure "yes" from the Wikipedia model needs a hint of it from the other model
    "general_facts": True,     # one club's page says nothing about what all teams are like
    "one_answer": True,        # who painted / won / was first, and "X is taller than Y", from the other thing's article
    "citizenship": True,       # "Elon Musk is a European citizen" compared with the countries on record
    "exact_subject": True,     # "PM Modi" is Narendra Modi: films, copies and other people of that name are left out
    "namesakes": True,         # several things share the subject's name: one saying something else is no denial
    "how_long": True,          # "the war lasted 4 years", worked out from the dates in its article
    "look_again": True,        # the judge may say "false" only if the article's closest lines don't lean to "true"
    "own_article": True,       # still undecided: one line of the subject's own article that both models read the same way
    "judge": True,             # undecided claims: our fine-tuned judge reads the same passages (needs JUDGE_ADDON)
    "figures": True,           # a country's newest population, and its density worked out from it
    # Phase 1 experiments: helped the tuning claims, gave no held-out gain (Dec 2026), so off by default.
    "sentence_nli": os.getenv("SENTENCE_NLI", "0") == "1",       # the 8 best sentences per page scored one by one
    "meaning_variants": os.getenv("MEANING_VARIANTS", "0") == "1",  # "Soul Food (film)" vs "Soul food"
    "large_nli": os.getenv("LARGE_NLI", "0") == "1",             # deciding passages re-scored by the large model
}
INTRO_CHARS = 1200


@contextmanager
def features(**flags):
    """Temporarily switch pipeline features on or off (used by evaluate.py)."""
    unknown = set(flags) - set(FEATURES)
    if unknown:
        raise ValueError(f"Unknown features: {sorted(unknown)}")
    saved = dict(FEATURES)
    FEATURES.update(flags)
    _cached_wikipedia_for_topic.cache_clear()
    try:
        yield
    finally:
        FEATURES.clear()
        FEATURES.update(saved)
        _cached_wikipedia_for_topic.cache_clear()


STRONG_STANCE = 0.6
BLOCKING_STANCE = 0.5
# The model's own "contradiction" must be this strong to call a claim false. Tuned on FEVER
# claims kept apart from the test sample: at 0.6 it called many claims false that Wikipedia
# simply does not cover. Rule-based contradictions (a wrong amount, a reversed direction)
# keep STRONG_STANCE.
REFUTE_STANCE = float(os.getenv("REFUTE_STANCE", "0.85"))


def _refute_level(scores):
    return STRONG_STANCE if scores.get("_amount") or scores.get("_direction_reversed") else REFUTE_STANCE


def _refutes(scores):
    return scores["contradiction"] >= _refute_level(scores)
MAX_EVIDENCE_PAGES = 3
MAX_PREMISE_SENTENCES = 3
_HONORIFIC_PREFIX = re.compile(r"\b(?:Shri|Sri)\s+(?!Lanka\b)(?=[A-Z])", re.I)
_HONORIFIC_SUFFIX = re.compile(r"\s+Ji\b", re.I)
_SINGULAR_NAME_VERB = re.compile(
    r"\b(?P<name>[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\s+"
    r"(?P<verb>have|are|were|do)\b",
    re.I,
)
_CLAUSE_PREDICATE = re.compile(
    r"(?:is|are|was|were|has|have|does|do|weighs?|measures?|contains?|"
    r"includes?|serves?|stands?|reaches?|completed|designed|built|opened|"
    r"founded|created|constructed|invented|located|became|produced|caused|"
    r"won|lost|died|born|increased|decreased|occurred|happened)",
    re.I,
)
_CLAUSE_SPLIT = re.compile(
    rf";\s*|,\s*(?:and\s+)?(?={_CLAUSE_PREDICATE.pattern}\b)|"
    rf"\s+and\s+(?={_CLAUSE_PREDICATE.pattern}\b)",
    re.I,
)
_PAST_PARTICIPLE = re.compile(
    r"^(?:completed|designed|built|opened|founded|created|constructed|invented)\b",
    re.I,
)
_EVENT_PATTERNS = {
    "death": re.compile(
        r"\b(?:died|dies|dead|death|deaths|killed|assassinated|assassination|"
        r"passed\s+away|passes\s+away)\b",
        re.I,
    ),
    "earthquake": re.compile(r"\b(?:earthquake|quakes?|aftershocks?|seismic)\b", re.I),
    "flood": re.compile(r"\b(?:floods?|flooding|inundation)\b", re.I),
    "cyclone": re.compile(r"\b(?:hurricanes?|cyclones?|typhoons?)\b", re.I),
    "wildfire": re.compile(r"\b(?:wildfires?|forest\s+fires?)\b", re.I),
    "tsunami": re.compile(r"\btsunamis?\b", re.I),
    "tornado": re.compile(r"\btornadoes?\b", re.I),
    "eruption": re.compile(r"\b(?:volcanic\s+eruption|eruptions?)\b", re.I),
    "explosion": re.compile(r"\b(?:explosions?|blasts?|bombings?)\b", re.I),
    "crash": re.compile(r"\b(?:plane|aircraft|train|ship|vehicle)\s+crashes?\b", re.I),
    "landslide": re.compile(r"\blandslides?\b", re.I),
}
_RUMOR_CUES = re.compile(
    r"\b(?:rumou?rs?|hoax|fake|false|unconfirmed|debunk(?:ed|s)?|"
    r"den(?:y|ies|ied)|not\s+true)\b",
    re.I,
)
_NON_ENTITY_WORDS = {
    "a", "an", "the", "pm", "cm", "prime", "minister", "president",
    "chief", "king", "queen", "pope", "earthquake", "flood", "cyclone",
    "hurricane", "typhoon", "wildfire", "fire", "tsunami", "tornado",
    "eruption", "explosion", "crash", "landslide", "died", "dies", "dead",
    # Dates are not names to look up ("14 March 1879" must not become "Middle March").
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december", "monday", "tuesday", "wednesday", "thursday", "friday",
    "saturday", "sunday",
}
_QUERY_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "is", "are", "was", "were",
    "be", "been", "being", "has", "have", "had", "does", "do", "did",
    "can", "will", "would", "could", "should", "in", "on", "at", "for",
    "from", "by", "as", "to", "of", "with", "without", "about", "after",
    "before", "during", "into", "it", "its", "this", "that", "these",
    "those", "which", "who", "whom", "whose", "what", "where", "when",
    "why", "how", "he", "she", "they", "them", "their", "there", "here",
    "tall", "high", "long", "wide", "deep", "heavy", "famous", "known",
}


# On a Mac, PyTorch otherwise reserves graphics memory 1 GB at a time and keeps it. Smaller blocks need about
# 1.8 GB instead of 2.9 GB for the three models, at the same speed. Read when the first model is loaded.
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.15")


def _half_precision():
    """On a Mac's graphics chip, half precision gives the same answers and lets the three models share one
    1 GB block of memory instead of two. Processors without it keep each model's own setting."""
    import torch

    return {"dtype": torch.float16} if torch.backends.mps.is_available() else {}


def _style_classifier():
    global _style_clf
    with _model_lock:
        if _style_clf is None:
            from transformers import pipeline

            _style_clf = pipeline("text-classification", model=TEXT_MODEL, **_half_precision())
        return _style_clf


def _active_nli_model():
    """The NLI model for the passage being scored: the Wikipedia-tuned one for Wikipedia."""
    return WIKI_NLI_MODEL if WIKI_NLI_MODEL and _WIKI_EVIDENCE.get() else NLI_MODEL


def _nli_classifier():
    global _nli_clf, _wiki_nli_clf
    with _model_lock:
        from transformers import pipeline

        if WIKI_NLI_MODEL and _active_nli_model() == WIKI_NLI_MODEL:
            if _wiki_nli_clf is None:
                _wiki_nli_clf = pipeline("text-classification", model=WIKI_NLI_MODEL, top_k=None, **_half_precision())
            return _wiki_nli_clf
        if _nli_clf is None:
            _nli_clf = pipeline("text-classification", model=NLI_MODEL, top_k=None, **_half_precision())
        return _nli_clf


def _is_wikipedia(item):
    return str(item.get("source", "")).startswith("Wikipedia")


def _scored_as(item, score, *args):
    """Run one scoring step with the NLI model that suits the item's source."""
    token = _WIKI_EVIDENCE.set(_is_wikipedia(item))
    try:
        return score(*args)
    finally:
        _WIKI_EVIDENCE.reset(token)


_large_nli_clf = None
_large_nli_failed = False


def _large_nli_classifier():
    """The large NLI model, or None if it cannot be loaded (then the base model decides)."""
    global _large_nli_clf, _large_nli_failed
    with _model_lock:
        if _large_nli_clf is None and not _large_nli_failed:
            try:
                from transformers import pipeline
                _large_nli_clf = pipeline("text-classification", model=LARGE_NLI_MODEL, top_k=None)
            except Exception:
                logger.warning("Large NLI model unavailable; using the base model", exc_info=True)
                _large_nli_failed = True
        return _large_nli_clf


@lru_cache(maxsize=4096)
def _cached_large_nli_scores(premise, hypothesis):
    classifier = _large_nli_classifier()
    if classifier is None:
        return None
    with _nli_lock:
        outputs = classifier({"text": premise, "text_pair": hypothesis}, truncation=True, max_length=512)
    outputs = outputs if isinstance(outputs, list) else [outputs]
    if outputs and isinstance(outputs[0], list):
        outputs = outputs[0]
    scores = {"entailment": 0.0, "neutral": 0.0, "contradiction": 0.0}
    for output in outputs:
        key = _SCORE_KEYS[_nli_label(output["label"], classifier)]
        scores[key] = max(scores[key], float(output["score"]))
    return tuple(scores.items())


def _deciding_scores(premises, hypothesis, base):
    """Base-model scores, with the LARGE_NLI_PASSAGES most decisive premises re-scored by
    the large model (they are the ones that can make a claim true or false)."""
    if not FEATURES["large_nli"] or not premises:
        return base
    order = sorted(range(len(premises)), key=lambda i: -max(base[i]["entailment"], base[i]["contradiction"]))
    upgraded = list(base)
    for i in order[:LARGE_NLI_PASSAGES]:
        large = _cached_large_nli_scores(premises[i], hypothesis)
        if large is None:
            break
        upgraded[i] = dict(large)
    return upgraded


def _fake_probs(texts):
    classifier = _style_classifier()
    model_inputs = [_format_style_input(text) for text in texts]
    with _style_lock:
        outputs = classifier(
            model_inputs,
            truncation=True,
            max_length=512,
            padding=True,  # pad to the longest input, not always 512 tokens
            batch_size=8,
        )
    return [
        output["score"] if output["label"] == FAKE_LABEL else 1 - output["score"]
        for output in outputs
    ]


# A sentence runs to . ! or ? but not through decimals (50.5%), titles (Dr.) or initials (J. K.).
_SEGMENT = re.compile(
    r"(?:(?<=\d)\.(?=\d)"
    r"|\b(?:Mr|Mrs|Ms|Dr|Prof|St|Jr|Sr|vs|No)\.(?=\s)"
    r"|(?<![A-Za-z])(?:[A-Z]\.){2,}(?=\s+[a-z0-9])"
    r"|(?<![A-Za-z])[A-Z]\.(?=\s?[A-Z])"
    r"|[^.!?\n])+[.!?]*\s*|\n+"
)


def _segments(text):
    segments = _SEGMENT.findall(text)
    return segments if "".join(segments) == text else [text]


def _format_style_input(text):
    """Format text using the title/content markers required by the model card."""
    segments = _segments(text.strip())
    if len(segments) > 1:
        title = segments[0].strip()
        content = "".join(segments[1:]).strip()
    else:
        title = ""
        content = text.strip()
    return f"<title> {title} <content> {content} <end>"


def _is_opinion(claim):
    """Personal taste is not checkable; "X is the best university in India" is a ranking
    claim and is checked (see _boast_limit), but "the best day of my life" is not."""
    if _OPINION.search(claim):
        return True
    if not re.search(r"\bbest\b(?![- ](?:known|selling|seller))", claim, re.I):
        return False
    # "the best day of my life": about the writer, not a ranking anyone can check.
    personal = re.search(r"\b(?:I|[Mm]e|[Mm]y|[Mm]ine|[Ww]e|[Oo]ur|us|[Yy]ou|[Yy]our)\b", claim)   # not "US"
    return bool(personal) or not _boast_limit(claim) or not _entity_mentions(claim)


def _too_thin(claim):
    """A cut-off fragment ("He is k...") or a phrase too short to check."""
    stripped = claim.strip()
    return stripped.endswith(("...", "\u2026")) or len(_content_words(stripped)) < 2


def _plain_fact(words):
    """"An electric motor converts electrical energy ...": a statement about a kind of thing,
    with no name, number or usual verb in it."""
    return (len(words) >= 4 and words[0].casefold() in ("a", "an", "the", "most", "all", "every", "each", "some", "many")
            and any(_is_verb(word, words[i + 1]) or re.fullmatch(r"[a-z]{3,}(?:s|ed)", word)
                    for i, word in enumerate(words[:-1]) if i))


def extract_claims(text):
    """Return up to five factual-looking statements, excluding opinions and questions."""
    return [claim for claim, _topic in _claims_with_topics(text)]


def _sentence_topic(sentence):
    subject = _leading_subject(sentence)
    if not subject:
        match = _SENTENCE_SUBJECT.match(sentence)
        first = match.group("subject").split()[0].casefold() if match else ""
        if match and first not in _COMMON_SENTENCE_STARTS and first not in _NON_TOPIC_STARTS:
            subject = match.group("subject")
    return _clean_entity(subject) if subject else ""


def _not_a_statement(claim):
    """A dateline ("West Bengal, December 16, 2026"), a bare date or a photo credit
    ("Credit: X/ANI video screengrab"): nothing in it can be checked."""
    return not articles.strip_dateline(claim) or articles.is_caption(claim)


def _claims_with_topics(text):
    """Like extract_claims, paired with the paragraph topic in force for each claim."""
    claims = []
    topic = ""
    for segment in _segments(text):
        sentence = articles.strip_dateline(segment.strip())   # "Kolkata, Dec 16 (PTI) - ..."
        if not sentence or articles.is_caption(sentence):
            continue
        if topic:
            sentence = _resolve_leading_pronoun(sentence, topic)
        opened = _sentence_topic(sentence)
        topic = ("" if FEATURES["namesakes"] and citizenship.only_a_people(opened) else opened) or topic or _named_subject(sentence)
        for claim in _split_atomic_claims(sentence):
            if (not claim or claim.endswith("?") or _is_opinion(claim) or _too_thin(claim)
                    or _not_a_statement(claim)):
                continue
            words = claim.split()
            first_word = re.sub(r"^[^A-Za-z]+|[^A-Za-z]+$", "", words[0])
            has_entity = bool(re.search(r"\b[A-Z]{2,}\b", claim)) or bool(
                _NAMED_ENTITY.search(claim)
            ) or any(re.fullmatch(r"[A-Z][a-z]+[,.]?", word) for word in words[1:])
            if first_word.lower() not in _COMMON_SENTENCE_STARTS:
                has_entity = has_entity or bool(re.fullmatch(r"[A-Z][a-z]+", first_word))
            if (_NUMBER_OR_DATE.search(claim) or has_entity or _FACTUAL_VERB.search(claim)
                    or _plain_fact(words)):
                claims.append((claim, topic))
                if len(claims) == MAX_CLAIMS:
                    return claims
    return claims


def _leading_subject(sentence):
    """Return the subject written before a comma or "or" (e.g. "DNA, or ..."), if any."""
    match = _LEADING_SUBJECT.match(sentence)
    if not match:
        return ""
    subject = match.group("subject").strip()
    if subject.casefold() in _COMMON_SENTENCE_STARTS:
        return ""
    return subject


def _entity_mentions(claim):
    mentions = []
    leading = _leading_subject(claim)
    if leading:
        mentions.append(leading)
    for match in _ACRONYM.finditer(claim):
        acronym = match.group()
        if acronym.casefold() in _NON_ENTITY_WORDS:
            continue
        if acronym.casefold() not in {item.casefold() for item in mentions}:
            mentions.append(acronym)
    for pattern in (_ROLE_ENTITY, _PROPER_NAME):
        for match in pattern.finditer(claim):
            mention = match.group().strip()
            if mention.casefold() not in {item.casefold() for item in mentions}:
                mentions.append(mention)
    for match in _SINGLE_ENTITY.finditer(claim):
        mention = match.group()
        if (
            match.start() == 0
            or mention.casefold() in _NON_ENTITY_WORDS
            or mention.casefold() in _COMMON_SENTENCE_STARTS
        ):
            continue
        if any(
            re.search(rf"\b{re.escape(mention)}\b", existing, re.I)
            for existing in mentions
        ):
            continue
        if mention.casefold() not in {item.casefold() for item in mentions}:
            mentions.append(mention)
    return mentions


def _query_terms(text):
    terms = re.findall(
        r"\b\d+(?:[,.]\d+)*(?:%|st|nd|rd|th)?\b|[A-Za-z][A-Za-z'-]*",
        text,
    )
    return [
        term
        for term in terms
        if (
            term.casefold() not in _QUERY_STOPWORDS
            and len(term) > 1
            and not _FACTUAL_VERB.fullmatch(term)
        )
    ]


def _clean_entity(entity):
    return re.sub(r"^(?:the|a|an)\s+", "", entity, flags=re.I).strip()


def _build_retrieval_query(claim):
    terms = []
    seen = set()
    for entity in _entity_mentions(claim)[:2]:
        for term in _query_terms(_clean_entity(entity)):
            if term.casefold() not in seen:
                terms.append(term)
                seen.add(term.casefold())
    for term in _query_terms(claim):
        if term.casefold() not in seen:
            terms.append(term)
            seen.add(term.casefold())
    return " ".join(terms[:12])


def _build_entity_only_query(claim):
    entities = _entity_mentions(claim)
    return _clean_entity(entities[0]) if entities else ""


def _named_subject(claim):
    """The first name in the claim. "An American punk rock band made Kerplunk" is about Kerplunk: "American" only describes."""
    names = [_clean_entity(name) for name in _entity_mentions(claim)]
    if FEATURES["namesakes"] and len(names) > 1 and re.match(r"an?\s", claim, re.I) and citizenship.only_a_people(names[0]):
        return next((name for name in names[1:] if not citizenship.only_a_people(name)), names[0])
    return names[0] if names else ""


def _complete_claim_clause(clause, source):
    clause = clause.strip(" ,;")
    if clause and source.rstrip().endswith((".", "!", "?")) and clause[-1] not in ".!?":
        clause += "."
    return clause


def _resolve_leading_pronoun(sentence, topic):
    """Replace a sentence-initial "It"/"Its"/"This process" with the paragraph's subject."""
    match = _LEADING_PRONOUN.match(sentence)
    if not match:
        return sentence
    replacement = f"{topic}'s" if match.group("pronoun") == "Its" else topic
    return f"{replacement}{match.group('rest')}"


# Clauses that open with their verb ("was designed by ...") have lost the sentence's subject.
_VERB_FIRST = re.compile(rf"{_CLAUSE_PREDICATE.pattern}\b", re.I)
# In "Rajnath Singh, born in Varanasi, is ..." the clause needs "was" as well as the name.
_BARE_PARTICIPLE = re.compile(
    r"^(?:born|located|completed|designed|built|founded|created|constructed|invented|produced|opened)\b"
    r"(?P<passive>\s+(?:by|in|on|at|near|between)\b)?", re.I)
_REPORTING_VERB = re.compile(r"^(?:announced|reported|states?|shows?|found|named)$", re.I)
_OPENING_PHRASE = re.compile(r"^(?:in|on|at|by|after|before|during|since|from|until)\b[^,]*,\s*", re.I)
_NOT_A_SUBJECT = re.compile(
    r"^(?:in|on|at|by|after|before|during|since|from|until|if|when|while|although|because|as|there|where)\b", re.I)
MAX_SUBJECT_WORDS = 10
_LEADING_NAME = re.compile(
    r"^(?:the\s+|a\s+|an\s+)?[A-Z0-9][\w.'’&-]*(?:\s+(?:(?:of|the|and|de|van|du|la|for|in)\s+){0,2}[A-Z0-9][\w.'’&-]*)*\s*",
    re.U)
_VERB_LIKE = re.compile(
    r"^(?:[a-z]{3,}(?:s|ed)|came|made|went|took|gave|ran|said|told|got|began|grew|led|wrote|beat|held|kept|"
    r"left|met|put|sang|spoke|taught|thought|fought|sold|drew|flew|rose|fell|show)$")


def _grammatical_subject(clause):
    """The words before the main verb of a sentence's first clause: "The tower in Paris" for
    "The tower in Paris was built in 1889". Empty when it can't be told."""
    text = _OPENING_PHRASE.sub("", clause.strip(" ,;"))
    if not text or _NOT_A_SUBJECT.match(text):
        return ""
    verb = next((m for m in _FACTUAL_VERB.finditer(text)
                 if m.start() and m.group().islower() and not _REPORTING_VERB.match(m.group())), None)
    subject = (text[:verb.start()] if verb else text).strip(" ,;.")
    words = subject.split()
    # A comma is fine in a list ("Bank of Baroda, HDFC and ICICI"), not in "Modi, the leader".
    if not words or ("," in subject and " and " not in subject):
        return ""
    # A verb we don't list may still be in there: "Issa Rae features various content created ...",
    # "The Endless River came out". Straight after a name, it ends the subject.
    name = _LEADING_NAME.match(subject)
    after = subject[name.end():].split() if name else []
    if after and _VERB_LIKE.match(after[0]) and not _REPORTING_VERB.match(after[0]):
        # "US officials were", "Indian forces in Delhi have": a plural noun, not a verb.
        noun = after[0].endswith("s") and verb and (
            len(after) == 1 or verb.group() in ("are", "were", "have"))
        if not noun:
            subject = name.group().strip()
            return "" if subject.split()[-1].casefold() in _TITLE_JOINERS else subject
    elif any(re.fullmatch(r"[a-z]{3,}ed", word) and not _REPORTING_VERB.match(word) for word in words):
        return ""
    if len(words) > MAX_SUBJECT_WORDS or (not verb and (after or not name)):
        return ""       # with no verb at all, only a plain name can be the subject
    return subject[0].upper() + subject[1:]


# The bracket of an article title: "Brick (film)", "The Raven (2012 film)", "Psych (season 2)".
_TITLE_BRACKET = re.compile(
    r"\(((?:[\w.'&-]+\s+){0,3}(?:film|movie|series|season \d+|album|song|single|band|group|singer|rapper|musician|"
    r"actor|actress|director|producer|writer|author|politician|footballer|wrestler|boxer|cricketer|"
    r"character|novel|book|play|musical|comics?|magazine|newspaper|video game|game|company|brand|franchise|"
    r"city|town|state|river|island|mythology|god|goddess|planet|element|disambiguation))\)", re.I)


def _keep_title_brackets(sentence):
    """Mark brackets that belong to a name, so they are not split off as a separate fact."""
    return _TITLE_BRACKET.sub(lambda m: f"\x01{m.group(1)}\x02", sentence)


def _split_atomic_claims(sentence):
    subject = _build_entity_only_query(sentence)
    sentence = _keep_title_brackets(sentence)
    alias = _SUBJECT_ALIAS.match(sentence)
    # "Make It or Break It ended in May 14th, 2012": that "or" belongs to the name, and what follows it is the claim itself.
    if alias and (not FEATURES["namesakes"] or re.match(r"\s*,", sentence[alias.end("subject"):]) or not re.search(r"\d|\b(?:in|on|at|by|for|to)\b|\w{3}ed\b", alias["alias"])
                  and not _CLAUSE_PREDICATE.search(alias["alias"])):
        # Keep "DNA is a molecule ..." instead of the fragment "DNA, or deoxyribonucleic acid".
        sentence = f"{alias.group('subject').strip()} {sentence[alias.end():]}"
    # Keep ", known as X," inside its clause instead of splitting at the next comma.
    sentence = _APPOSITIVE.sub(lambda m: f"\x00 {m.group(1)} {m.group(2)}\x00", sentence)
    parentheticals = re.findall(r"\(([^()]*)\)", sentence)
    main_sentence = re.sub(r"\([^()]*\)", " ", sentence)
    atomic = []

    for parenthetical in parentheticals:
        detail = re.sub(r"^(?:which|that)\s+", "", parenthetical.strip(), flags=re.I)
        if not (_FACTUAL_VERB.search(detail) or _NUMBER_OR_DATE.search(detail)):
            continue
        if subject and not _entity_mentions(detail):
            if _PAST_PARTICIPLE.match(detail):
                detail = f"{subject} was {detail}"
            elif not _FACTUAL_VERB.search(detail):
                detail = f"{subject} is {detail}"
            else:
                detail = f"{subject} {detail}"
        atomic.append(_complete_claim_clause(detail, sentence))

    clauses = [re.sub(r"^(?:and|or)\s+", "", part.strip(), flags=re.I)
               for part in _CLAUSE_SPLIT.split(main_sentence)]
    clauses = [clause for clause in clauses if clause.strip(" ,;.")]
    sentence_subject = _grammatical_subject(clauses[0]) if len(clauses) > 1 else ""
    # "Rajnath Singh, born in Varanasi, is ...": the first part is only the name, not a claim.
    only_a_name = bool(sentence_subject) and clauses[0].strip(" ,;.").casefold() == sentence_subject.casefold()
    if only_a_name:
        clauses = clauses[1:]
    elif not sentence_subject and clauses and subject and re.match(
            rf"(?:the\s+|an?\s+)?{re.escape(subject)}\b", clauses[0], re.I):
        sentence_subject = subject      # the sentence opens with this name; any other is a guess

    for index, clause in enumerate(clauses):
        if sentence_subject and (index or only_a_name) and _VERB_FIRST.match(clause):
            participle = _BARE_PARTICIPLE.match(clause)
            linking = "was " if participle and (only_a_name or participle.group("passive")) else ""
            clause = f"{sentence_subject} {linking}{clause}"
        elif subject and not _entity_mentions(clause):
            if _CLAUSE_PREDICATE.match(clause):
                clause = f"{subject} {clause}"
            elif (_NUMBER_OR_DATE.search(clause) and not _FACTUAL_VERB.search(clause)
                  and articles.strip_dateline(clause)):   # never "West Bengal is December 16, 2026."
                clause = f"{subject} is {clause}"
        atomic.append(_complete_claim_clause(clause, sentence))
    return [re.sub(r"\s+", " ", claim.replace("\x00", ",").replace("\x01", "(").replace("\x02", ")"))
            for claim in atomic]


@lru_cache(maxsize=256)
def _cached_wikipedia_search(name):
    local = wikilocal.get()
    if local:
        results = local.search(name[:120], limit=3)
        # The full official dump has every article: online search is only a fallback for a
        # query the copy finds nothing for (it is slower and rate-limited).
        if not WIKIPEDIA_ONLINE or results:
            return results
    if not WIKIPEDIA_ONLINE:
        return ()
    data = _wikipedia_get({
        "action": "query",
        "list": "search",
        "srsearch": name[:120],
        "srnamespace": 0,
        "srlimit": 3,
        "format": "json",
    }, "entity resolution")
    results = data.get("query", {}).get("search", [])
    return tuple(
        (
            item.get("title", ""),
            f"https://en.wikipedia.org/?curid={item['pageid']}",
            str(item["pageid"]),
        )
        for item in results
        if item.get("title") and item.get("pageid")
    )


def _fix_simple_grammar(claim):
    def correct_subject_verb(match):
        if match.group("name").split()[0].casefold() in {
            "the", "these", "those", "some", "many", "several",
        }:
            return match.group()
        verb = match.group("verb").casefold()
        corrected = {"have": "has", "are": "is", "were": "was", "do": "does"}[verb]
        if match.group("verb")[0].isupper():
            corrected = corrected.capitalize()
        return f"{match.group('name')} {corrected}"

    claim = _SINGULAR_NAME_VERB.sub(correct_subject_verb, claim)
    return re.sub(r"\b(is|was)\s+died\b", "has died", claim, flags=re.I)


_NAME_THEN_YEAR = re.compile(r"\b((?:[A-Za-z]+\s+){1,4}[A-Za-z]+)\s+(1[89]\d\d|20\d\d)\b")
_DATED_NAME = re.compile(r"\b(?:1[89]\d\d|20\d\d)(?:\s+[A-Za-z]+){2,5}")


def _dated_event_page(claim):
    """The article about the event a claim dates: "the 1983 Cricket World Cup", "FIFA World Cup 2014". The year
    is part of the name, so a search for "Cricket World Cup" alone finds other years or nothing useful."""
    local = wikilocal.get()
    if not local:
        return None
    names = []
    for match in _DATED_NAME.finditer(claim):
        words = match.group().split()
        names += [" ".join(words[:size]) for size in range(len(words), 2, -1)]
    for match in _NAME_THEN_YEAR.finditer(claim):
        words = match.group(1).split()
        names += [f"{match.group(2)} {' '.join(words[start:])}" for start in range(len(words) - 1)]
    for name in names:
        if page := _page_titled(name):
            return page
    return None


_NAMED_ANSWER = re.compile(
    r"^The\s+(?P<role>[^,;]+?\s+(?:of|in)\s+[^,;]+?)\s+(?:is|was)\s+(?:the\s+)?(?P<name>[A-Z][\w.'\u2019-]*(?:\s+[A-Z][\w.'\u2019-]*){0,4})\W*$")


def _page_titled(name):
    local = wikilocal.get()
    title = local.title_of(name) if local and name else ""
    if not title or _DISAMBIGUATION.search(title):
        return None
    return next((parts for parts in map(_search_result_parts, _cached_wikipedia_search(title))
                 if parts[2] and parts[0].casefold() == title.casefold()), None)


def _opening(page_id, length=700):
    local = wikilocal.get()
    page = local.page(page_id) if local else None
    return re.sub(r"\s+", " ", page[3][:length]) if page else ""


@lru_cache(maxsize=1024)
def _name_meant(name):
    """(page, others): the article a name means, as Wikipedia itself settles it ("Modi" leads to Narendra Modi), or None.
    others: well-known people of a surname when nobody stands out."""
    name = re.sub(r"^the\s+", "", name.strip(), flags=re.I)
    if not name:
        return None, ()
    short = subjects.without_role(name)
    for called in dict.fromkeys((name, short)):
        page = _page_titled(called)
        opening = _opening(page[2]) if page else ""
        # "CM Yogi" is a person: the article on yogis is not meant.
        if page and not subjects.lists_names(opening) and (called == name or subjects.person(opening)):
            return page, ()
        if not WIKIPEDIA_ONLINE:
            continue
        if not page:
            page = _page_titled(_leads_to(called))
            if page and not subjects.lists_names(_opening(page[2])):
                return page, ()
        if page and " " not in called and subjects.surname(_opening(page[2])):       # a surname's own page: whom do readers look for?
            data = _wikipedia_get({"action": "query", "generator": "search", "gsrsearch": f"intitle:{called[:60]}", "gsrlimit": 10,
                                   "gsrsort": "incoming_links_desc", "prop": "pageviews", "pvipdays": 14, "format": "json"}, "name lookup")
            title, others = subjects.most_read(called, [
                (item.get("title", ""), sum(views or 0 for views in (item.get("pageviews") or {}).values()))
                for item in (data.get("query") or {}).get("pages", {}).values()])
            return (_page_titled(title) if title else None), tuple(others)
    if short != name and WIKIPEDIA_ONLINE:      # "CM Yogi" -> Yogi Adityanath
        data = _wikipedia_get({"action": "query", "list": "search", "srsearch": subjects.role_in_full(name)[:120], "srlimit": 3,
                               "format": "json"}, "name lookup")
        for item in (data.get("query") or {}).get("search", []):
            page = _page_titled(item.get("title", "")) if subjects.words(short) <= subjects.words(item.get("title", "")) else None
            if page and subjects.person(_opening(page[2])):
                return page, ()
    return None, ()


def _leads_to(name):
    """The title Wikipedia sends readers to for this name ("Modi" -> "Narendra Modi"), or ""."""
    try:
        data = _wikipedia_get({"action": "query", "titles": name[:120], "redirects": 1, "format": "json"}, "name lookup")
    except (httpx.HTTPError, ValueError) as error:
        logger.info("Wikipedia's website didn't say what %r means (%s); asking Wikidata", name, type(error).__name__)
        return websearch.article_of(name)
    found = next(iter((data.get("query") or {}).get("pages", {}).values()), {})
    title = "" if "missing" in found or "invalid" in found else found.get("title", "")
    return "" if title.startswith("List of") else title


def name_meant(name):
    """As _name_meant, for a name as written in a claim. Never fails a check."""
    if not FEATURES["exact_subject"] or wikilocal.get() is None or not name or not re.search(r"[A-Z]", name):
        return None, ()
    try:
        return _name_meant(name)
    except Exception as error:  # noqa: BLE001 - without it the ordinary search still finds pages
        logger.warning("Could not look up whom a name means (%s)", type(error).__name__)
        return None, ()


def _is_subject_page(title, subject):
    """Is this the article about the claim's subject ("Narendra Modi" for "PM Modi")?"""
    if _title_matches_subject(title, subject):
        return True
    meant = name_meant(subject)[0]
    return bool(meant) and meant[0] == title


def _only_meant(claim, subject, pages):
    """The pages about the thing the claim means, its own article first; films, copies and other people of that name go."""
    if not subject or not FEATURES["exact_subject"] or wikilocal.get() is None:
        return pages
    # A page already found under exactly this name ("Paro, Bhutan" for Paro) is what it means.
    town = pages[0] if pages and pages[0][0].casefold().startswith(subject.strip().casefold() + ", ") else None
    own = next((page for page in pages[:1] if _title_matches_subject(page[0], subject) and "(" not in page[0]
                and not subjects.lists_names(_opening(page[2]))), None)
    meant = town or (own if own and " " in subject.strip() else name_meant(subject)[0] or own)
    if not meant:
        # Nobody stands out ("Ambani"): read about each of the best known, never a list of the surname.
        known = [page for page in map(_page_titled, name_meant(subject)[1]) if page]
        ids = {page[2] for page in known}
        return known + [page for page in pages if page[2] not in ids and not (known and subjects.lists_names(_opening(page[2])))]
    others = [page for page in pages if page[2] != meant[2]
              and not subjects.namesake(page[0], _opening(page[2]), subject, meant[0], claim)]
    return [meant] + others


def _answer_page(claim):
    """"The first president of India was Rajendra Prasad": his own article says so, and the claim opens
    with his office, which has none."""
    match = _NAMED_ANSWER.match(claim)
    return _page_titled(match.group("name").rstrip(".")) if match else None


def _capitalized_event(claim):
    """"India won the 1983 cricket world cup" -> "... 1983 Cricket World Cup", when Wikipedia has that article:
    a name typed in small letters is otherwise not seen as a name."""
    local, match = wikilocal.get(), _DATED_NAME.search(claim)
    if not local or not match or match.group() != match.group().lower():
        return claim
    words = match.group().split()
    for size in range(len(words), 2, -1):
        name = " ".join(words[:size])
        title = local.title_of(name)
        if title:
            return claim[:match.start()] + title + claim[match.start() + len(re.match(r"\s+".join(words[:size]), match.group()).group()):]
    return claim


def _part_of_longer_name(claim, name):
    """True for "Tatum" and "Neal" in "Tatum O'Neal": the name touches another capitalised word, an apostrophe or a
    hyphen, so it is a piece of a name that is already written out, not a short name to complete."""
    match = re.search(rf"\b{re.escape(name)}\b", claim)
    if not match:
        return False
    before, after = claim[:match.start()], claim[match.end():]
    if re.search(r"\w['\u2019-]$", before) or re.match(r"['\u2019-](?!s\b)\w|\s+[A-Z]", after):
        return True
    word = re.search(r"([A-Z][\w.'\u2019-]*)\s+$", before)
    return bool(word) and word.group(1).casefold() not in _COMMON_SENTENCE_STARTS | _QUERY_STOPWORDS


_BARE_KINDS = {"records", "university", "college", "school", "company", "corporation", "institute", "hospital", "airport", "station", "bank",
               "museum", "church", "party", "league", "association", "foundation", "studios", "pictures", "entertainment", "group", "club"}


def normalize_claim(claim):
    """Clean common honorifics and resolve proper names using Wikipedia search."""
    normalized = _HONORIFIC_PREFIX.sub("", claim)
    normalized = _HONORIFIC_SUFFIX.sub("", normalized)
    normalized = _capitalized_event(re.sub(r"\s+", " ", normalized).strip())

    for mention in _entity_mentions(normalized)[:2]:
        if FEATURES["namesakes"] and mention.strip().casefold() in _BARE_KINDS:
            continue    # "asylum Records" is not short for "Madhouse Records"
        # A name with its own article is never replaced below, so it needs no (slow) search.
        if (known := wikilocal.get()) and known.has_title(re.sub(r"^the\s+", "", mention.strip(), flags=re.I)):
            continue
        if _part_of_longer_name(normalized, mention):
            continue
        if meant := name_meant(mention)[0]:     # Wikipedia knows this name: nothing to guess from a search
            short = subjects.without_role(re.sub(r"^the\s+", "", mention.strip(), flags=re.I))
            full = re.sub(r"\s*\([^)]*\)$", "", meant[0]).strip()
            if (full.split()[-1:] == short.split()[-1:] and len(full.split()) > len(short.split())
                    and subjects.words(short) <= subjects.words(full) and not subjects.words(full) & _TITLE_JOINERS
                    and ", " not in full and full.casefold() not in normalized.casefold()):
                normalized = re.sub(rf"\b{re.escape(short)}\b", full, normalized, count=1)
            continue
        try:
            matches = _cached_wikipedia_search(mention)
        except (httpx.HTTPError, ValueError, KeyError) as error:
            logger.warning("Wikipedia entity resolution failed (%s)", type(error).__name__)
            continue
        if not matches:
            continue
        # Only a fuller form of the same name: "Modi" -> "Narendra Modi". Never a different
        # thing that contains it ("The Eiffel Tower" -> "The Eiffel Tower and Other Mythologies").
        title = re.sub(r"\s*\([^)]*\)$", "", matches[0][0]).strip()
        core = re.sub(r"^the\s+", "", mention.strip(), flags=re.I)
        last = core.split()[-1].casefold() if core.split() else ""
        local = wikilocal.get()
        if (last and title.casefold().split()[-1:] == [last] and title.casefold() != core.casefold()
                and len(title.split()) <= len(core.split()) + 2
                # A fuller form keeps every word: "Team Fortress" is not "Severin Fortress".
                and {w.casefold() for w in core.split()} - _NON_ENTITY_WORDS <= {w.casefold() for w in title.split()}
                # "Portrait of Meghan Markle" is about something else.
                and not ({w.casefold() for w in title.split()} - {w.casefold() for w in core.split()}) & _TITLE_JOINERS
                # "Nobel Prizes" must not become "1992 Nobel Prizes": a year is a new fact.
                and set(re.findall(r"\d+", title)) <= set(re.findall(r"\d+", core))
                and title.casefold() not in normalized.casefold()   # no "The The Bassoon King"
                # "New York" is a name of its own, not short for "New Kingston, New York".
                # and "The Earth" has its own article: it is not short for "Hollow Earth".
                # "Red Planet" is not short for the board game "Mission: Red Planet".
                and ", " not in title and ": " not in title and not (local and local.has_title(core))):
            normalized = re.sub(re.escape(core), title, normalized, count=1, flags=re.I)

    return _fix_simple_grammar(re.sub(r"\s+", " ", normalized).strip())


@lru_cache(maxsize=256)
def _cached_fact_checks(claim):
    if not FACTCHECK_KEY:
        return ()
    response = httpx.get(
        "https://factchecktools.googleapis.com/v1alpha1/claims:search",
        params={"query": claim[:200], "key": FACTCHECK_KEY, "languageCode": "en"},
        timeout=SOURCE_TIMEOUT,
    )
    response.raise_for_status()
    results = []
    for item in response.json().get("claims", [])[:3]:
        review = (item.get("claimReview") or [{}])[0]
        publisher = review.get("publisher") or {}
        rating = review.get("textualRating", "")
        checked_claim = item.get("text", "")
        publisher_name = publisher.get("name") or "Google Fact Check"
        snippet = (
            f'A fact-check review by {publisher_name} rated the claim '
            f'"{checked_claim}" as "{rating}".'
        )
        if snippet and (url := review.get("url", "")):
            results.append((checked_claim, publisher.get("name", ""), rating, url, snippet))
    return tuple(results)


class _WikipediaCache:
    """Small SQLite cache of Wikipedia API responses (default 7 days).

    Repeat checks of the same text become instant and give the same answer, and the
    app sends far fewer requests, which avoids Wikipedia's HTTP 429 throttling.
    """

    def __init__(self, path, ttl):
        import sqlite3

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.ttl = ttl
        self.lock = threading.Lock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, saved REAL, body TEXT)"
        )
        self.db.commit()

    def get(self, key, expired=False):
        """The saved answer, or None. `expired`: an old one will do."""
        with self.lock:
            row = self.db.execute("SELECT saved, body FROM responses WHERE key = ?", (key,)).fetchone()
        if row and (expired or time.time() - row[0] < self.ttl):
            return json.loads(row[1])
        return None

    def put(self, key, value):
        with self.lock:
            self.db.execute(
                "INSERT OR REPLACE INTO responses VALUES (?, ?, ?)",
                (key, time.time(), json.dumps(value)),
            )
            self.db.commit()


def _open_wikipedia_cache():
    path = os.getenv("WIKIPEDIA_CACHE", str(Path(__file__).parent / ".cache" / "wikipedia.sqlite"))
    if not path or path == "0":
        return None
    try:
        return _WikipediaCache(path, float(os.getenv("WIKIPEDIA_CACHE_TTL", 7 * 86400)))
    except Exception:  # noqa: BLE001 - the cache is optional
        logger.exception("Wikipedia cache unavailable")
        return None


_wikipedia_cache = _open_wikipedia_cache()
_inflight = {}
_inflight_lock = threading.Lock()


def _wikipedia_get(params, purpose):
    """GET the Wikipedia API with a disk cache and one shared request per key.

    Parallel claims often need the same page at the same moment; only one request is
    sent and the others wait for its result.
    """
    key = json.dumps(params, sort_keys=True)
    if _wikipedia_cache and (cached := _wikipedia_cache.get(key)) is not None:
        return cached
    with _inflight_lock:
        event = _inflight.get(key)
        leader = event is None
        if leader:
            event = _inflight[key] = threading.Event()
            event.result = event.error = None
    if not leader:
        event.wait(3 * SOURCE_TIMEOUT)
        if event.error:
            raise event.error
        if event.result is not None:
            return event.result
    try:
        data = _wikipedia_fetch(params, purpose)
        if leader:
            event.result = data
            if _wikipedia_cache:
                _wikipedia_cache.put(key, data)
        return data
    except Exception as error:
        # The website refuses or is silent: what it said last time is better than nothing.
        if _wikipedia_cache and (old := _wikipedia_cache.get(key, expired=True)) is not None:
            if leader:
                event.result = old
            return old
        if leader:
            event.error = error
        raise
    finally:
        if leader:
            with _inflight_lock:
                _inflight.pop(key, None)
            event.set()


# With the local copy, the website only adds extras (today's title of a renamed page). When it refuses or does not answer,
# those are skipped for a while: retrying each of them, one after another, kept visitors waiting 30 seconds or more.
WIKIPEDIA_EXTRA_TIMEOUT = 2.5
WIKIPEDIA_COOLDOWN, WIKIPEDIA_MAX_COOLDOWN = 30, 60     # after 403 / 429 / 5xx: as long as asked, within these limits
WIKIPEDIA_SLOW_COOLDOWN = 15                            # after no answer
_wikipedia_down_until = 0.0
_wikipedia_misses = 0       # lookups that failed or were skipped: an answer found meanwhile is not kept


def _wikipedia_fetch(params, purpose):
    """GET the Wikipedia API. Without a local copy it is the main source, so a refused request is (briefly) retried."""
    global _wikipedia_down_until, _wikipedia_misses
    if wikilocal.get() is None:
        return _wikipedia_request(params, purpose, attempts=3, timeout=SOURCE_TIMEOUT)
    try:
        return _wikipedia_request(params, purpose, attempts=1, timeout=WIKIPEDIA_EXTRA_TIMEOUT)
    except httpx.HTTPError as error:
        _wikipedia_misses += 1
        status = error.response.status_code if isinstance(error, httpx.HTTPStatusError) else 0
        if status in (403, 429) or status >= 500:
            try:
                asked = float(error.response.headers.get("Retry-After", WIKIPEDIA_COOLDOWN))
            except ValueError:
                asked = WIKIPEDIA_COOLDOWN
            _wikipedia_down_until = time.time() + min(max(asked, 1), WIKIPEDIA_MAX_COOLDOWN)
        elif isinstance(error, httpx.TransportError):
            _wikipedia_down_until = time.time() + WIKIPEDIA_SLOW_COOLDOWN
        raise


def _wikipedia_request(params, purpose, attempts, timeout):
    for attempt in range(attempts):
        with _wikipedia_slots:
            if attempts == 1 and time.time() < _wikipedia_down_until:
                raise httpx.HTTPError("Wikipedia asked us to slow down; skipped for now")
            response = httpx.get(
                "https://en.wikipedia.org/w/api.php",
                params=params,
                headers={"User-Agent": (
                    f"VerifyAI/1.0 ({WIKIPEDIA_CONTACT}; {purpose})"
                    if WIKIPEDIA_CONTACT else f"VerifyAI/1.0 ({purpose})"
                )},
                timeout=timeout,
            )
        if getattr(response, "status_code", 200) != 429 or attempt == attempts - 1:
            break
        try:
            delay = min(float(response.headers.get("Retry-After", 1)), 2.0)
        except ValueError:
            delay = 1.0
        time.sleep(delay * (attempt + 1))
    response.raise_for_status()
    return response.json()


@lru_cache(maxsize=512)
def _cached_wikipedia_page_extract(page_id):
    """Full plain-text extract of one page.

    TextExtracts returns only one full (non-intro) extract per request, so pages are
    fetched one at a time and cached individually.
    """
    local = wikilocal.get()
    if local and (page := local.page(page_id)):
        page_id, title, url, text = page
        text = re.sub(r"[ \t]+", " ", text)
        return page_id, title, url, re.sub(r"\n\s*", "\n", text).strip()
    if not WIKIPEDIA_ONLINE:
        return None
    data = _wikipedia_get({
        "action": "query",
        "pageids": page_id,
        "prop": "extracts|info",
        "inprop": "url",
        "explaintext": 1,
        "exsectionformat": "plain",
        # Whole article: a 16,000-char cap cut DNA before "History" (1953, Watson and Crick).
        "format": "json",
    }, "evidence retrieval")
    for page in data.get("query", {}).get("pages", {}).values():
        if page.get("extract"):
            text = re.sub(r"[ \t]+", " ", page["extract"])
            return (
                str(page.get("pageid", page_id)),
                page.get("title", "Wikipedia"),
                page.get("fullurl") or f"https://en.wikipedia.org/?curid={page.get('pageid', page_id)}",
                re.sub(r"\n\s*", "\n", text).strip(),
            )
    return None


def _cached_wikipedia_page_extracts(page_ids):
    """Extracts for several pages; one failed page does not discard the others."""
    extracts = []
    first_error = None
    for page_id in page_ids:
        try:
            extract = _cached_wikipedia_page_extract(page_id)
        except (httpx.HTTPError, ValueError, KeyError) as error:
            logger.warning("Wikipedia extract failed for page %s (%s)", page_id, type(error).__name__)
            first_error = first_error or error
            continue
        if extract:
            extracts.append(extract)
    if not extracts and first_error:
        raise first_error
    return tuple(extracts)


# A full stop after these never ends a sentence ("Dr. Watson", "J. K. Rowling", "world No. 1") ...
_INNER_STOP = re.compile(r"(?:^|[\s(\"'“‘])(?:Dr|Mr|Mrs|Ms|St|Mt|Ft|Prof|Gen|Col|Lt|Sgt|Capt|Gov|Sen|Rep|Rev|Hon|vs|v|"
                         r"No|Nos|Vol|pp|ca|c|approx|e\.g|i\.e|[A-Z]|[A-Z]\.[A-Z])\.$")
# ... and after these only when a new sentence clearly starts ("Rourke Jr. (born 1952)", "the U.S. Army").
_MAYBE_STOP = re.compile(r"(?:\b(?:Jr|Sr|Inc|Ltd|Co|Corp|Bros|etc|Ph\.D|a\.m|p\.m)|\b[A-Z]\.(?:[A-Z]\.)*[A-Z])\.$")
_NEW_SENTENCE = re.compile(r"[\"'“‘(]?(?:The|A|An|He|She|It|They|We|His|Her|Its|Their|This|These|That|Those|There|In|On|At|By|"
                           r"For|From|After|Before|During|Since|While|When|As|Although|However|But|And|Both|Some|Many|"
                           r"Most|According|With|Following|Despite|If|One|Two)\b")


def _sentence_pieces(text):
    for line in re.split(r"\n+", text):
        piece = ""
        for part in re.split(r"(?<=[.!?])\s+", line):
            initials = bool(re.search(r"(?:^|\s)[A-Z]\.[A-Z]\.$", piece))
            inner = _INNER_STOP.search(piece) and not (initials and _NEW_SENTENCE.match(part))
            if piece and (inner or (_MAYBE_STOP.search(piece) and not _NEW_SENTENCE.match(part))):
                piece += " " + part
                continue
            if piece:
                yield piece
            piece = part
        if piece:
            yield piece


@lru_cache(maxsize=256)
def _split_evidence_sentences_cached(text, joined):
    sentences = []
    for item in _sentence_pieces(text) if joined else re.split(r"(?<=[.!?])\s+|\n+", text):
        sentence = re.sub(r"\s+", " ", item).strip()
        if len(sentence) < 20 or len(sentence) > 600 or "may refer to" in sentence:
            continue
        if sentence.endswith(("...", "…")) or not re.search(r"[.!?][\"')\]]*$", sentence):
            continue
        sentences.append(sentence)
    return tuple(sentences)


def _split_evidence_sentences(text):
    """Split an extract into whole sentences; drop a trailing sentence that was cut off."""
    return list(_split_evidence_sentences_cached(text, FEATURES["whole_sentences"]))


def _keyword_overlap_score(claim, passage, title):
    claim_terms = set(_query_terms(claim))
    passage_terms = set(_query_terms(passage)) | set(_query_terms(title))
    overlap = claim_terms & passage_terms
    if not overlap:
        return 0.0
    score = len(overlap) / (len(claim_terms) * len(passage_terms)) ** 0.5
    # Numbers and years are the most specific part of a claim ("... in 1953"):
    # prefer sentences that contain them.
    numbers = {term for term in claim_terms if term[0].isdigit()}
    if numbers:
        score *= 1 + 0.5 * len(numbers & passage_terms) / len(numbers)
    return score


def _search_result_parts(result):
    title = result[0]
    url = result[1] if len(result) > 1 else ""
    page_id = result[2] if len(result) > 2 else ""
    return title, url, page_id


def _singular(text):
    text = text.strip().casefold()
    if text.endswith(("us", "is", "ss", "ous")):   # octopus, analysis, glass, famous
        return text
    for plural, single in (("uses", "us"), ("ies", "y"), ("ses", "s"), ("es", "e"), ("s", "")):
        if text.endswith(plural) and len(text) - len(plural) >= 3 and not text.endswith("ss"):
            return text[: -len(plural)] + single
    return text


def _title_matches_subject(title, subject):
    if subject and title.strip().casefold() == subject.strip().casefold():
        return True   # "Brick (film)"
    base = re.sub(r"\s*\([^)]*\)$", "", title).strip().casefold()
    return bool(subject) and _singular(base) == _singular(subject)


def _claim_entity_terms(claim):
    return {
        term.casefold()
        for entity in _entity_mentions(claim)
        for term in _query_terms(_clean_entity(entity))
    }


def _title_shares_entity(title, entity_terms, claim=""):
    if not entity_terms:
        return True  # nothing to filter on
    title_terms = {_singular(term) for term in _query_terms(re.sub(r"\s*\([^)]*\)$", "", title))}
    if title_terms & {_singular(term) for term in entity_terms}:
        return True
    # An article named after a thing the claim mentions ("Unicorn", "National animal"),
    # even when the claim writes it in lower case.
    claim_terms = {_singular(term) for term in _query_terms(claim)}
    return bool(title_terms) and title_terms <= claim_terms


LEAD_SENTENCES = 3  # a page's opening sentences describe its subject ("It is ...")


def _resolve_lead_pronouns(sentence, title):
    """Name the subject in an opening sentence, so the model is not misled by "it".

    "It is the world's seventh-largest country by area and its most populous."
    -> "India is the world's seventh-largest country by area and the world's most populous."
    """
    subject = re.sub(r"\s*\([^)]*\)$", "", title).strip()
    if subject:
        sentence = re.sub(r"^It(?=\s+(?:is|was|has|had|lies|became|remains)\b)", subject, sentence)
    if "the world's" in sentence:
        sentence = re.sub(r"\band its (?=(?:most|largest|second|third|fourth|fifth|\w+est)\b)",
                          "and the world's ", sentence)
    return sentence


SENTENCE_CANDIDATES = 8
CONTRADICTING_CANDIDATES = 0
SINGLE_SENTENCE_CONFIRM = float(os.getenv("SINGLE_SENTENCE_CONFIRM", "0.6"))
EMBED_SENTENCE_LIMIT = 200
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_embedder = None
_embed_lock = threading.Lock()
_PRONOUN_START = re.compile(r"^(?:He|She|It|They|His|Her|Its|Their|This|These)\b")


def _sentence_embedder():
    """(tokenizer, model) for the small MiniLM sentence model, through plain transformers
    (no extra library): mean-pooled, normalised vectors, as sentence-transformers makes."""
    global _embedder
    with _embed_lock:
        if _embedder is None:
            from transformers import AutoModel, AutoTokenizer
            _embedder = (AutoTokenizer.from_pretrained(EMBED_MODEL), AutoModel.from_pretrained(EMBED_MODEL).eval())
        return _embedder


def _embed(texts):
    import torch
    tokenizer, model = _sentence_embedder()
    vectors = []
    with _embed_lock, torch.no_grad():
        for start in range(0, len(texts), 64):
            batch = tokenizer(texts[start:start + 64], padding=True, truncation=True, max_length=128,
                              return_tensors="pt")
            hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            vectors.append(torch.nn.functional.normalize(pooled, dim=1))
    return torch.cat(vectors)


def _similarities(claim, sentences):
    """Cosine similarity of the claim to each sentence (meaning, not shared words)."""
    if not sentences:
        return []
    vectors = _embed([claim, *sentences])
    return (vectors[1:] @ vectors[0]).tolist()


VARIANT_PAGES = 1
VARIANT_LIMIT = 25


def _meaning_variants(claim, subject):
    """Articles named like the claim's subject or first name with a bracket ("Soul Food
    (film)", "Hebe (mythology)", "Quay (film)") whose opening sentence is closest in meaning
    to the claim, best first. Keyword search finds the plain title, often another thing."""
    local = wikilocal.get()
    if local is None:
        return []
    opening = re.match(r"(?:The\s+)?[A-Z][\w'.&-]*(?:\s+(?:of\s+|the\s+)?[A-Z][\w'.&-]*)*", claim)
    names = [subject] + ([opening.group()] if opening else []) + _entity_mentions(claim)[:1]
    names = [form for name in names if name for form in (name.strip(), _clean_entity(name).strip())]
    candidates, seen = [], set()
    for name in dict.fromkeys(names):
        found = local.variants(name, VARIANT_LIMIT)
        if len(found) < 2:
            continue   # one article only: keyword search already finds it
        for title, url, page_id in found:
            if page_id in seen or _DISAMBIGUATION.search(title):
                continue
            page = local.page(page_id)
            lead = next(iter(_split_evidence_sentences(page[3][:800])), "") if page else ""
            if not lead or "may refer to" in lead:
                continue
            candidates.append((title, url, page_id, f"{title}. {lead}"))
            seen.add(page_id)
    if len(candidates) < 2:
        return []
    try:
        similarity = _similarities(claim, [text for *_, text in candidates])
    except Exception:
        logger.warning("Variant ranking failed", exc_info=True)
        return []
    ranked = sorted(zip(similarity, range(len(candidates))), reverse=True)
    return [candidates[i][:3] for _, i in ranked[:VARIANT_PAGES]]


def _strongest_sentence(claim, title, sentences, keyword_scores, joined):
    """Score the best candidate sentences one at a time and return the premise that most
    clearly supports or contradicts the claim (the joined 1-3 sentences are a candidate too).

    Candidates are ranked by shared words plus meaning, so "He was born in Ulm" can match
    "Einstein's birthplace was Ulm" although they share almost no words."""
    order = sorted(range(len(sentences)), key=lambda i: (-keyword_scores[i], i))
    pool = sorted(set(order[:EMBED_SENTENCE_LIMIT - LEAD_SENTENCES]) | set(range(min(LEAD_SENTENCES, len(sentences)))))
    try:
        similarity = dict(zip(pool, _similarities(claim, [sentences[i] for i in pool])))
    except Exception:   # the embedding model is optional: fall back to shared words
        logger.warning("Sentence embedding failed", exc_info=True)
        similarity = {}
    ranked = sorted(pool, key=lambda i: -(keyword_scores[i] + similarity.get(i, 0.0)))
    candidates = []
    for i in ranked[:SENTENCE_CANDIDATES]:
        sentence = sentences[i]
        if i < LEAD_SENTENCES:
            sentence = _resolve_lead_pronouns(sentence, title)
        elif _PRONOUN_START.match(sentence) and i > 0:
            sentence = f"{sentences[i - 1]} {sentence}"   # "He ..." needs the sentence before
        candidates.append(sentence)
    premises = list(dict.fromkeys([joined, *candidates]))
    scored = _nli_batch([_same_number_style(p) for p in premises], _same_number_style(claim))
    # Any candidate may confirm the claim. Only the closest matches may contradict it: one
    # sentence out of context ("He moved to Paris") often looks like a contradiction of a
    # claim the article never addresses.
    confirming = max(range(len(premises)), key=lambda k: (scored[k]["entailment"], k == 0))
    if scored[confirming]["entailment"] >= (STRONG_STANCE if confirming == 0 else SINGLE_SENTENCE_CONFIRM):
        return premises[confirming]
    close = {0} | {premises.index(c) for c in candidates[:CONTRADICTING_CANDIDATES]}
    contradicting = max(close, key=lambda k: (scored[k]["contradiction"], k == 0))
    if scored[contradicting]["contradiction"] >= REFUTE_STANCE:
        return premises[contradicting]
    return joined


_COMPARED_SIZE = re.compile(
    r"\b(?:larger|bigger|smaller|taller|shorter|heavier|lighter|longer|wider|deeper|higher)\s+than\s+(?:the\s+)?"
    r"(?P<b>[^,;.?!]+)", re.I)
_SIZE_WORDS = re.compile(
    r"\b(?:diameter|radius|size|mass|height|length|area|volume|times|larger|largest|bigger|smaller|smallest|taller|"
    r"tallest|heavier|longer|longest|deeper|higher|highest)\b", re.I)


OPENING_SENTENCES = 12
_WON = re.compile(r"\b(?:won|wins?|winners?|winning|champions?|victor(?:y|s|ious)|defeat(?:ed|ing)|beat)\b", re.I)
_LENGTH_GIVEN = re.compile(r"\d\s*(?:-\s*)?(?:m|km|cm|mm|ft|feet|foot|metres?|meters?|kilomet\w+|miles?|inch\w*)\b", re.I)
_NUMBER_GIVEN = re.compile(r"\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|no)\b", re.I)


def _question_subject(question, asked):
    """Whom or what a question is about. asked: the question without "who is". Names are often typed in small
    letters: "who is cm yogi ?" is about Yogi Adityanath."""
    named = re.match(r"^\W*(?:who|where)(?:'s|\s+(?:is|are|was|were))\s+(?:the\s+)?([\w.' -]+?)\W*$", question, re.I)
    if named and len(named.group(1).split()) <= 4:
        name = " ".join(word.upper() if word.casefold() in ("pm", "cm") else word[:1].upper() + word[1:] for word in named.group(1).split())
        page, others = name_meant(name)
        if page or others:
            return page[0] if page else name
    return _wikipedia_subject(f"{asked[:1].upper()}{asked[1:]}.", "") if asked else ""


def who_is(question):
    """(statement, (title, url), what comes next when that says little), () when it could be several people, for "who is rahul gandhi ?": how the person's own article introduces them, or None."""
    asked = re.match(r"^\W*who(?:'s|\s+(?:is|was))\s+([\w.' -]+?)\W*$", question, re.I)
    if not asked:
        return None
    title = _question_subject(question, asked.group(1))
    if name_meant(title)[1] and not name_meant(title)[0]:
        return ()               # "who is ambani?": several people, and nobody stands out
    page = _page_titled(title) if title else None
    opening = _opening(page[2], 900) if page else ""
    if not page or not subjects.person(opening) or not subjects.words(subjects.without_role(asked.group(1))) <= subjects.words(title):
        return None             # "who is the wife of obama?" is not answered by who Obama is
    statement = subjects.introduced(opening, title)
    more = [text for text in _split_evidence_sentences(opening)[1:2] if text.endswith((".", "\u201d"))] if len(statement) < 90 else []
    return (statement, page[:2], _quote(more[0]) if more else "") if statement else None


def when_it_happened(question):
    """(answer, [given sentences], years) for "when was the Titanic launched?", from the thing's own article. answer is ""
    when its sentences disagree. None: not such a question, or the article does not date it."""
    if life := occasions.life_asked(question):
        page = _page_of(life[0])
        first = next(iter(_split_evidence_sentences(_whole_text(page))), "") if page else ""
        date = occasions.life_date(first, life[1])
        return (f"{re.sub(r' [(].*[)]$', '', page[0])} {life[1]} {'on' if re.match(r'[0-9]{1,2} |[A-Z]', date) else 'in'} {date}.",
                [(3.0, page[:2], first, None)], {occasions.YEAR.search(date).group()}) if date else None
    asked = occasions.when_asked(question)
    if not asked:
        return None
    thing, pattern, said = asked
    def read(page):
        sentences = _split_evidence_sentences(re.sub(r"[ \t]+", " ", _whole_text(page)))
        names = [re.sub(r"^the\s+", "", thing, flags=re.I), re.sub(r"\s*\(.*\)$|,.*$", "", page[0])]
        names += [name.split(" ", 1)[1] for name in names if name.split(" ")[0] in occasions.SHIPS and " " in name]     # "Victory was floated out"
        names += re.findall(r"\(([A-Z]{2,6})\b", sentences[0] if sentences else "")      # the RBI
        return occasions.dated(sentences, pattern, [name for name in names if name])

    page = _page_of(thing)
    found = read(page) if page else []
    local = wikilocal.get()
    if not found and local and said in ("launched", "sank", "sunk"):
        # "Lusitania" is a Roman province; what was launched is the "RMS Lusitania". A small ship of 1804 had that name
        # too: the famous one has by far the longest article.
        plain = re.sub(r"^the\s+", "", thing, flags=re.I)
        ships = {item[2]: (len(_whole_text(item)), item) for item in (_page_titled(f"{kind} {plain}") for kind in occasions.SHIPS)
                 if item and not subjects.lists_names(_opening(item[2]))}
        ships = list(ships.values())
        ships.sort(key=lambda one: -one[0])
        dates = [(item, read(item)) for _, item in ships[:3]]
        if ships and (len(ships) == 1 or ships[0][0] >= 2 * ships[1][0]):
            page, found = dates[0]
        elif years := {occasions.YEAR.search(one[2]).group() for _, rows in dates for one in rows}:
            return "", [], years
    if not found:
        return None
    date = occasions.settled(found)
    good = [one for one in found if not date or occasions.YEAR.search(date).group() in one[2]][:3]
    return (occasions.happened(thing, said, date) if date else "", [(score, page[:2], sentence, None) for score, sentence, _ in good],
            {occasions.YEAR.search(one[2]).group() for one in found})


def who_wrote(question):
    """(answer, [given sentence]) for "who wrote Pather Panchali?": from the book's own article, or from the film's when
    that names the book it is based on. None when neither does."""
    work = occasions.work_asked(question)
    if not work:
        return None
    page = _page_of(work)
    if page and not subjects.words(work) - {"the"} <= subjects.words(page[0]):
        page = None             # "The Alchemist" is not "Alchemy"
    # "Macbeth" is the play: a later novel of that name is asked for as "the novel Macbeth".
    itself = bool(page) and occasions.written_work(_opening(page[2], 400))
    books = [] if itself else [item for item in _bracketed_titles(re.sub(r"\s*\([^()]*\)$", "", page[0]) if page else work)
                               if occasions.ANY_BOOK.search(item[0])][:5]
    read = lambda item, book: occasions.author(_split_evidence_sentences(re.sub(r"[ \t]+", " ", _whole_text(item)))[:12], work, book)
    # "Twilight" is a short story by one writer and a series of novels by another: then nothing is settled here.
    writers = {found[0].split()[-1] for item in books if (found := read(item, True))}
    if len(writers) > 1:
        return None
    books = [item for item in books if occasions.BOOK_BRACKET.search(item[0])]
    for book, item in [*((True, item) for item in books[:1]), *([(itself, page)] if page else [])]:
        if found := read(item, book):
            name, sentence = found
            title = re.sub(r"\s*\([^()]*\)$", "", item[0])
            return f"{title} was written by {name}.", [(9.0, item[:2], sentence, None)]
    return None


def _page_of(thing):
    """The article a question's words name, also in small letters, by its title or the name readers mean."""
    plain = re.sub(r"^the\s+", "", thing, flags=re.I)
    return _page_titled(thing) or _page_titled(plain) or name_meant(plain[:1].upper() + plain[1:])[0]


def _whole_text(page):
    local = wikilocal.get()
    found = local.page(page[2]) if local else None
    return found[3] if found else ""


OFFICE_PAGES = 160


@lru_cache(maxsize=256)
def holder_of(office):
    """((title, url), sentence) of the one person whose own article says they hold this office now, or None."""
    local = wikilocal.get()
    if local is None:
        return None
    looked, holders = set(), {}
    for query in offices.queries(office):
        for title, url, page_id, size in local.matching(query)[:OFFICE_PAGES]:
            if page_id in looked or re.match(r"(?:List|Family|Records|Presidency|Premiership|Early life|Electoral history|Political positions|Political career|Public image)\b", title):
                continue
            looked.add(page_id)
            opening = _opening(page_id, 1500)
            if (subjects.person(opening) or offices.BORN.search(opening[:200])) and not subjects.lists_names(opening):
                now, sentence = offices.holds(_split_evidence_sentences(opening), office)
                if now:
                    holders[title] = ((title, url), sentence, size, now)
    sure = max((one[3] for one in holders.values()), default=0)
    best = sorted((one for one in holders.values() if one[3] == sure), key=lambda one: -one[2])
    # Two articles that both say "since": one was not brought up to date, and nobody can tell which.
    return best[0][:2] if len(best) == 1 or (best and best[0][2] > 4 * best[1][2]) else None


def _says_it_today(item, office, days=365):
    """Does this passage say who holds the office now: a record, this year's news, or an article's "since" or "current"?"""
    if item["source"].startswith("Wikidata:"):
        return True
    if _is_wikipedia(item):
        return offices.now_said(item["snippet"], office)
    try:
        recent = (date.today() - datetime.fromisoformat(item.get("_published") or "").date()).days <= days
    except (TypeError, ValueError):
        return False
    return recent and not offices.LEFT.search(item["snippet"])


def _holds_office(claim, evidence):
    """"Jeff Bezos is the CEO of Amazon": his own article calls him the former one, whatever an old report says."""
    # A news article of 2015 is not wrong because somebody else holds the office today.
    asked = offices.claimed(claim) if wikilocal.get() is not None and not _NEWS_MODE.get() else None
    if not asked:
        return evidence
    who, office = asked
    meant = name_meant(who)[0]
    page = _page_titled(meant[0] if isinstance(meant, tuple) else meant or who) or _page_titled(who)
    opening = _opening(page[2], 1500) if page else ""
    now, sentence = offices.holds(_split_evidence_sentences(opening), office) if subjects.person(opening) or offices.BORN.search(opening[:200]) else (None, "")
    if now is None and (other := holder_of(office)) and not subjects.words(who) & subjects.words(other[0][0]):
        now, page, sentence = False, other[0], other[1]
    if now is None:
        # "Twitter names Jack Dorsey as new CEO" was true on the day it was printed.
        # One headline is not enough either: news sites put today's date on old stories.
        sides = [item for item in evidence if item["_scores"]["entailment"] >= BLOCKING_STANCE]
        today = [item for item in sides if _says_it_today(item, office)]
        press = {item["source"] for item in today if item["source"].startswith(("News:", "GDELT:"))}
        if len(press) == 1 and len(today) == sum(item["source"] in press for item in today):
            today = []
        return [_silenced(item) if item in sides and item not in today else item for item in evidence]
    sure = {"entailment": OFFICE_SURE if now else 0.0, "neutral": round(1 - OFFICE_SURE, 4), "contradiction": 0.0 if now else OFFICE_SURE}
    against = "contradiction" if now else "entailment"
    # News from after our copy of Wikipedia was made may know better, but not "the head of state is Charles III" about a prime minister.
    newer = lambda item: item.get("_fresh") and re.search(rf"\b(?:{office.pattern})\b", item["snippet"], re.I)
    kept = [item if now and newer(item) else _silenced(item) if item["_scores"][against] >= BLOCKING_STANCE else item
            for item in evidence if item["snippet"] != sentence]
    return [_fact_item(page[:2], sentence, sure)] + kept


def _own_article_says(claim, evidence):
    """"The Titanic was launched in 1912": its own article says 31 May 1911. Only a clear answer to the very thing claimed counts."""
    if wikilocal.get() is None or _NEWS_MODE.get():
        return evidence
    if dated := occasions.dated_claim(claim):
        found = when_it_happened(dated[0])
        if not found or not found[0]:
            return evidence
        agrees = found[2] == {dated[1]}
        if dated[1] in found[2]:
            claimed, known = occasions.day_of(claim), occasions.day_of(found[0])
            if not agrees or claimed and not known:
                return evidence
            agrees = not claimed or claimed == known        # "on May 27, 1931" is not "on December 27, 1931"
    elif written := occasions.written_claim(claim):
        found = who_wrote(written[0])
        who = subjects.words(written[1])
        agrees = False
        if not found or not who or any(who & subjects.words(text) for text in (found[0].split(" was written by ")[-1], found[1][0][2])):
            return evidence
    else:
        return evidence
    _, page, sentence, _ = found[1][0]
    sure = {"entailment": OFFICE_SURE if agrees else 0.0, "neutral": round(1 - OFFICE_SURE, 4), "contradiction": 0.0 if agrees else OFFICE_SURE}
    return [_fact_item(page, sentence, sure)] + [
        _silenced(item) if item["_scores"]["contradiction" if agrees else "entailment"] >= BLOCKING_STANCE else item for item in evidence if item["snippet"] != sentence]


def _how_long(claim, evidence):
    """"The American Civil War lasted 4 years", worked out from "(April 12, 1861 – May 26, 1865)" in its own article."""
    said = lasting.claimed(claim) if FEATURES["how_long"] and wikilocal.get() is not None and not _NEWS_MODE.get() else None
    name = re.sub(r"^the\s+", "", said[0], flags=re.I) if said else ""
    page = next((page for called in (name, name.replace("-", "\u2013"), said[0]) if (page := _page_titled(called))), None) if said else None
    if not page:
        return evidence
    sentences = _split_evidence_sentences(_opening(page[2], 1500))
    known = lasting.span(sentences, page[0]) if lasting.an_event(page[0], sentences) else None
    agrees = lasting.agrees(said, known[0]) if known else None
    if agrees is None:
        return evidence
    against = "contradiction" if agrees else "entailment"
    sure = {"entailment": OFFICE_SURE if agrees else 0.0, "neutral": round(1 - OFFICE_SURE, 4), "contradiction": 0.0 if agrees else OFFICE_SURE}
    return [_fact_item(page[:2], known[1], sure)] + [_silenced(item) if item["_scores"][against] >= BLOCKING_STANCE else item
                                                     for item in evidence if item["snippet"] != known[1]]


_REGNAL = re.compile(r"\b[IVX]+$")
NAMESAKES, NAMESAKES_READ, NAMESAKE_SENTENCES = 80, 12, 2


def _namesakes(subject):
    """Every article the claim's subject may mean: "Lost (film)", "Lost (TV series)" ... or "Henry III of England" and the others."""
    local = wikilocal.get()
    name = re.sub(r"\s*\([^()]*\)$", "", subject or "")
    if not name or local is None or not hasattr(local, "numbered"):
        return []
    found = [*local.variants(name, NAMESAKES), *(local.numbered(name) if _REGNAL.search(name) else ())]
    return [page for page in found if not _DISAMBIGUATION.search(page[0])]


def _any_of_that_name(claim, evidence):
    """"Lost is an American drama": a song called "Lost" is no denial while a series called "Lost" is one. When several things
    share the subject's name and none of them has confirmed the claim, the openings of all of them are read."""
    if not FEATURES["namesakes"] or wikilocal.get() is None or _NEWS_MODE.get():
        return evidence
    label = _aggregate_stance([item["_scores"] for item in evidence])[0] if evidence else "NOT ENOUGH INFO"
    subject = _wikipedia_subject(claim, _TOPIC.get())
    # "Paul Nicholls is not an actor": a horse trainer of that name doesn't show it, the actor does.
    if label == "SUPPORTS" or not subject or subject.endswith(")") or _NEGATED.search(claim):
        return evidence
    family = _namesakes(subject)
    # Its own article says no: this is not about a shared name.
    if len(family) < 2 or any(item.get("_title") == subject and item["_scores"]["contradiction"] >= BLOCKING_STANCE for item in evidence):
        return evidence
    rows = []
    for title, url, page_id in family:
        sentences = _split_evidence_sentences(_opening(page_id, 900))
        if sentences and not subjects.lists_names(sentences[0]):
            rows += [(title, url, _resolve_lead_pronouns(sentence, title)) for sentence in sentences[:NAMESAKE_SENTENCES]]
    if not rows:
        return evidence
    nearest = sorted(zip(_similarities(claim, [f"{row[0]}. {row[2]}" for row in rows]), range(len(rows))), reverse=True)[:NAMESAKES_READ]
    rows = [rows[index] for _, index in nearest]
    hypothesis, premises = _same_number_style(claim), [_same_number_style(row[2]) for row in rows]
    first = _scored_as({"source": "Wikipedia"}, _nli_batch, premises, hypothesis)
    second = _nli_batch(premises, hypothesis)
    level, number = max((min(a["entailment"], b["entailment"]), -index) for index, (a, b) in enumerate(zip(first, second)))
    title, url, sentence = rows[-number]
    others = {page[0] for page in family if page[0] != title}
    if level < NAMESAKE_SURE:
        if level < NAMESAKE_LEANS:
            return evidence
        # Nearly a yes: the series "Lost" was made in America. The song of that name can't be the denial.
        return [_fact_item((title, url), sentence, dict(first[-number]))] + [item for item in evidence if item.get("_title") not in others]
    checked = _score_passages(claim, [{"source": f"Wikipedia: {title}", "url": url, "snippet": sentence, "_title": title, "_claim": "",
                                       "_rating": "", "_primary": True}])[0]["_scores"]
    if checked["entailment"] < STRONG_STANCE:
        return evidence         # the number, date or direction in it is another one
    return [_fact_item((title, url), sentence, dict(first[-number]))] + [
        _silenced(item) if item["_scores"]["contradiction"] >= BLOCKING_STANCE else item for item in evidence if item["snippet"] != sentence]


NAMESAKE_SURE, NAMESAKE_LEANS = 0.8, 0.35
OFFICE_SURE = 0.97
ANSWER_PAGES, ANSWER_SENTENCES = 14, 7


def answering_sentences(question):
    """[(score, (title, url), sentence, None)], best first: the sentences of Wikipedia that may answer a question. They are
    found by the question's own words standing close together, never by what the language model remembers."""
    local = wikilocal.get()
    wanted = asking.terms(question)
    if not local or not wanted or not hasattr(local, "matching"):
        return []
    forms = {word: {_stem(form) for form in asking.said_as(word)} | {_stem(word)} for word in wanted}
    weight = {word: 1.0 if len(asking.said_as(word)) > 1 else 1.4 for word in wanted}
    stems = lambda text: {_stem(word) for word in re.findall(r"[^\W_]+(?:-[^\W_]+)*", text.casefold().replace("\u2019s", "").replace("'s", ""))}
    covers = lambda words: {word for word in wanted if forms[word] & words}

    own = []                # the articles the question names
    for name in asking.names_in(question):
        for item in filter(None, (_page_titled(name), *_bracketed_titles(name)[:12])):
            if item[2] not in {page[2] for page in own} and not (len(own) > 1 and len(name.split()) == 1 and len(wanted) > 3):
                own.append(item)
    sizes = {item[2]: len(_whole_text(item)) for item in own[:30]}
    own = sorted(own[:30], key=lambda item: -len(covers(stems(item[0]))) - sizes[item[2]] / 200_000)[:6]

    found, queries = [], [wanted, *asking.looser(wanted)[:4]]
    phrase, nth = asking.nth_phrase(question), asking.nth_said(question)
    for words in [*([None] if phrase else []), *queries]:
        try:
            found += local.matching(phrase if words is None else asking.near(words))[:40]
        except Exception as error:  # noqa: BLE001 - a word the index cannot take: the named articles remain
            logger.info("Searching for a question's words failed (%s)", type(error).__name__)
        if len({item[2] for item in found}) >= ANSWER_PAGES:
            break
    found = sorted({item[2]: item for item in found}.values(), key=lambda item: -len(covers(stems(item[0]))) - item[3] / 60_000)[:ANSWER_PAGES]
    rows, named = [], {item[2] for item in own}
    for item in [*own, *(item for item in found if item[2] not in named)]:
        if _DISAMBIGUATION.search(item[0]) or item[0].startswith("List of"):
            continue
        text, titled = _whole_text(item), covers(stems(item[0]))
        big = min(len(text) / 60_000, 1)
        for place, sentence in enumerate(_split_evidence_sentences(text if item[2] in named else text[:5000])):
            here = covers(stems(sentence))
            if not here or place > 400:
                continue
            share = sum(weight[word] * (1 if word in here else 0.75 if word in titled and place < 12 else 0.4 if word in titled else 0)
                        for word in wanted) / sum(weight.values())
            if share >= 0.45:
                rows.append([share + 0.2 * big + (0.15 if place < 3 else 0), item, sentence])
    rows.sort(key=lambda row: -row[0])
    rows = rows[:48]
    for row, close in zip(rows, _similarities(question, [f"{row[1][0]}: {row[2]}" for row in rows])):
        row[0] += close
    needs = {"date": occasions.YEAR.search, "person": re.compile(r"[a-z,(]\s+\(?[A-Z][\w.'-]+\s+[A-Z]|^[A-Z][\w.'-]+\s+[A-Z]").search}.get(asking.kind(question))
    for row in rows:
        if needs and needs(row[2]):
            row[0] += 0.15
        if nth and nth.search(row[2]):       # "the second president", not "his second term as president"
            row[0] += 0.5
    rows.sort(key=lambda row: -row[0])
    best, per_page = [], {}
    for score, item, sentence in rows:
        if per_page.get(item[2], 0) < 3 and sentence not in {one[2] for one in best}:
            per_page[item[2]] = per_page.get(item[2], 0) + 1
            best.append((round(score, 3), item[:2], sentence, None))
    return best[:ANSWER_SENTENCES]


def question_passages(question, drafted=""):
    """[(source, text)] for a question: the sentences of the best pages that share its words, and hold a date
    for "when" or a number for "how many". drafted: an unconfirmed answer; the names in it are looked up too,
    because people type "who was the first president of india?" without capitals."""
    asked = re.sub(r"^\W*(?:who|whom|whose|what|which|when|where|why|how)\b(?:\s+(?:is|are|was|were|do|does|did|has|have|had))?\s*",
                   "", question.strip(), flags=re.I).rstrip("?!. ")
    subject = _question_subject(question, asked) or _wikipedia_subject(drafted, "")
    wanted = {_stem(word) for word in _content_words(asked)}
    needs = (_YEAR if re.match(r"\W*(?:when|(?:in\s+)?(?:what|which)\s+year)\b", question, re.I) else
             _LENGTH_GIVEN if re.match(r"\W*how\s+(?:tall|high|long|deep|far|wide)\b", question, re.I) else
             _NUMBER_GIVEN if re.match(r"\W*how\s+(?:many|much|old|big|large|fast|heavy)\b|.*\bpopulation\b", question, re.I)
             else None)
    pages = _wikipedia_pages(question, subject, _build_retrieval_query(question), subject, asked)
    named_pages = [_page_titled(re.sub(r"^the\s+", "", name, flags=re.I)) for name in _entity_mentions(drafted)[:3]]
    named_pages += [_answer_page(drafted), _dated_event_page(drafted), _dated_event_page(question)]
    # The article on the person or thing asked about is read first: "where was modi born?" is answered on
    # Narendra Modi's page, not on that of a place the first guess named.
    own = [page for page in pages[:1] if subject and _is_subject_page(page[0], subject)]
    pages = list({page[2]: page for page in [*own, *filter(None, named_pages), *pages]}.values())[:4]
    passages = []
    texts = {page_id: text for page_id, _, _, text in _cached_wikipedia_page_extracts(tuple(p[2] for p in pages))} if pages else {}
    for title, _, page_id in pages:
        named = {_stem(word) for word in _content_words(title)}
        ranked = []
        for position, sentence in enumerate(_split_evidence_sentences(texts.get(page_id, ""))):
            shared = wanted & ({_stem(word) for word in _content_words(sentence)} | named)
            score = len(shared - named) + 0.25 * len(shared & named) + (1.0 if needs and needs.search(sentence) else 0)
            # The opening sums the subject up; deep inside, "won the tournament" may be about a qualifier.
            score += 1.0 if position == 0 else 0.75 if position < OPENING_SENTENCES else 0
            ranked.append((-score, position, sentence))
        best = sorted(sorted(ranked)[:4], key=lambda item: item[1])
        if best:
            passages.append((f"Wikipedia: {title}", " ".join(sentence for _, _, sentence in best)))
    return passages


def _best_page_passage(claim, title, extract):
    """Return (score, premise) built from the page's 1-3 best-matching whole sentences.

    A sentence must share words with the claim itself; the page title only counts
    for the opening sentences, which are about the page's subject. (Whole articles
    are long: crediting the title everywhere let short unrelated sentences win.)
    """
    has_amounts = FEATURES["amount_check"] and bool(quantities.find_quantities(claim))
    won = bool(_WON.search(claim) and re.match(r"(?:1[89]|20)\d\d\s", title))
    compared = _COMPARED_SIZE.search(claim)
    other = {_stem(word) for word in _content_words(compared.group("b"))} if compared else set()
    scored = []
    for position, sentence in enumerate(_split_evidence_sentences(extract)):
        lead = position < LEAD_SENTENCES
        score = _keyword_overlap_score(claim, sentence, title if lead else "")
        if FEATURES["real_sentences"] and len(re.findall(r"[a-z]{2,}", sentence)) < 4:
            score *= 0.3    # hardly any ordinary words: a title, a species name, a reference
        if lead and score:
            score *= 1.75 if position == 0 else 1.25  # the first sentence defines the subject
        # A sentence giving the same kind of amount about the same thing (a rate,
        # a time span) is shown and checked even if it shares few other words.
        if has_amounts and quantities.compare(claim, sentence, title):
            score += 1.0
        # The article on a cup or an election: who won it is said in its opening.
        if won and position < OPENING_SENTENCES and _WON.search(sentence):
            score += 0.6
        # "larger than the Earth": "Its diameter is 109 times that of Earth" says it in other words.
        if other and _SIZE_WORDS.search(sentence) and other <= {_stem(w) for w in _content_words(sentence)}:
            score += 0.6
        if score > 0:
            scored.append((score, position, _resolve_lead_pronouns(sentence, title) if lead else sentence))
    if not scored:
        return 0.0, ""
    best = sorted(scored, key=lambda item: (-item[0], item[1]))[:MAX_PREMISE_SENTENCES]
    if not FEATURES["sentence_premise"]:
        return best[0][0], extract[:INTRO_CHARS]
    premise = " ".join(sentence for _, _, sentence in sorted(best, key=lambda item: item[1]))
    if FEATURES["sentence_nli"]:
        sentences = _split_evidence_sentences(extract)
        keyword_scores = [0.0] * len(sentences)
        for score, position, _ in scored:
            keyword_scores[position] = score
        premise = _scored_as({"source": "Wikipedia"}, _strongest_sentence, claim, title, sentences,
                             keyword_scores, premise)
    return best[0][0], premise


def _wikipedia_pages(claim, subject, *queries):
    """Search results for the queries, subject page first, unrelated titles dropped."""
    entity_terms = _claim_entity_terms(claim)
    if subject:
        entity_terms |= {term.casefold() for term in _query_terms(subject)}
    pages = []
    seen = set()
    subject_page = None
    searched = set()
    for query in queries:
        if not query or query.casefold() in searched:
            continue
        searched.add(query.casefold())
        for result in _cached_wikipedia_search(query):
            title, url, page_id = _search_result_parts(result)
            if not page_id or page_id in seen or _DISAMBIGUATION.search(title):
                continue
            # "DNA" beats "DNA (Ghali album)": a bracketed title only stands in for the
            # subject page until the exact one turns up, and never replaces it.
            exact = bool(subject) and (
                title.strip().casefold() == subject.strip().casefold()
                # "Paro, Bhutan" for "Paro" when the claim names Bhutan
                or (title.casefold().startswith(subject.strip().casefold() + ", ")
                    and {t.casefold() for t in _query_terms(title.split(",", 1)[1])}
                    <= entity_terms - {t.casefold() for t in _query_terms(subject)}))   # never "India, India"
            if (_title_matches_subject(title, subject) or exact) and (
                    subject_page is None or (exact and subject_page[0].casefold() != title.casefold())):
                if subject_page is not None:
                    pages.insert(0, subject_page)
                subject_page = (title, url, page_id)
                seen.add(page_id)
            elif _title_shares_entity(title, entity_terms, claim):
                pages.append((title, url, page_id))
                seen.add(page_id)
    # Only the subject page plus the best other results are fetched (rate limits).
    return _only_meant(claim, subject, ([subject_page] if subject_page else []) + pages)[:MAX_EVIDENCE_PAGES]


def _wikipedia_passages(claim, pages):
    if not pages:
        return ()
    extracts = _cached_wikipedia_page_extracts(tuple(page_id for _, _, page_id in pages))
    extracts_by_id = {page_id: (title, url, text) for page_id, title, url, text in extracts}
    subject_id = pages[0][2]
    ranked = []
    for order, (title, search_url, page_id) in enumerate(pages):
        page_title, page_url, extract = extracts_by_id.get(page_id, (title, search_url, ""))
        score, premise = _best_page_passage(claim, page_title, extract)
        if premise:
            ranked.append((score, order, page_id, page_title, page_url, premise))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    # The page titled after the subject (pages[0] when found) always comes first.
    subject_entry = [item for item in ranked if item[2] == subject_id and item[1] == 0]
    others = [item for item in ranked if item not in subject_entry]
    kept = (subject_entry + others)[:MAX_EVIDENCE_PAGES]
    return tuple((title, url, premise) for _, _, _, title, url, premise in kept)


def _cached_wikipedia(claim):
    """Wikipedia evidence for a claim: (page title, url, 1-3 sentence premise) per page."""
    misses = _wikipedia_misses
    found = _cached_wikipedia_for_topic(claim, _TOPIC.get(), _context_terms(claim))
    if misses != _wikipedia_misses:     # looked up without the website's help: look again next time
        _cached_wikipedia_for_topic.cache_clear()
    return found


_cached_wikipedia.cache_clear = lambda: _cached_wikipedia_for_topic.cache_clear()


def _mentions_topic(claim, topic):
    """True if the claim names the topic ("photosynthesis", "plates" for "Plate tectonics")
    or refers back to it ("These boundary interactions ...")."""
    if not topic:
        return False
    if re.search(rf"\b{re.escape(topic)}\b", claim, re.I) or _ANAPHORIC_START.match(claim):
        return True
    return any(
        re.search(rf"\b{re.escape(term)}", claim, re.I)
        for term in re.findall(r"[A-Za-z]{4,}", topic)
    )


_LEADING_NOUN = re.compile(r"^\s*(?:(?:the|a|an)\s+)?([A-Za-z][a-z]{3,})\s+(?:is|are|was|were|has|have|had|can|lay|eat|live)\b", re.I)


def _paragraph_context(text):
    """Names and places mentioned anywhere in the text, for _CONTEXT."""
    terms = []
    for sentence in _segments(text) or [text]:
        for mention in _entity_mentions(sentence):
            mention = _clean_entity(mention).strip()
            if len(mention) > 2 and mention.casefold() not in {t.casefold() for t in terms}:
                terms.append(mention)
    return tuple(terms[:20])


def _context_terms(claim):
    """The paragraph's context plus the claim's own names, as a hashable tuple."""
    terms = list(_CONTEXT.get())
    for mention in _entity_mentions(claim):
        mention = _clean_entity(mention).strip()
        if len(mention) > 2 and mention.casefold() not in {t.casefold() for t in terms}:
            terms.append(mention)
    return tuple(terms)


def _mentions_term(text, term):
    return re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text, re.I) is not None


def _in_context(pages, subject, context):
    """Drop namesake pages (a title sharing a word with the subject's) that mention none of
    the context terms the subject's own article mentions: for "Brainware University ... in
    India", the US company "Brainware" and a game book titled "... Brainware Blowout" go.
    Pages unrelated to the subject's name are left alone."""
    subject_words = {w.casefold() for w in _query_terms(subject)}
    extracts = {page_id: text for page_id, _, _, text in _cached_wikipedia_page_extracts(
        tuple(page_id for _, _, page_id in pages))}
    subject_text = extracts.get(pages[0][2], "")
    terms = [t for t in context
             if not {w.casefold() for w in _query_terms(t)} <= subject_words and _mentions_term(subject_text, t)]
    if not terms:
        return pages
    kept = [pages[0]]
    for page in pages[1:]:
        title_words = {w.casefold() for w in _query_terms(page[0])}
        namesake = bool(title_words & subject_words)
        if page[0].casefold() == subject.casefold():
            kept.append(page)
            continue
        if namesake and not any(_mentions_term(extracts.get(page[2], ""), t) for t in terms):
            logger.info("Dropped namesake page %r: not about this paragraph's context", page[0])
            continue
        kept.append(page)
    return kept


_TITLE_JOINERS = {"of", "the", "and", "or", "a", "an", "in", "on", "for", "to", "de", "la", "le", "du", "da",
                  "it", "is", "von", "van", "at", "&"}
_SPAN_LAST_BAD = {"of", "the", "and", "or", "a", "an", "in", "on", "for", "to", "at", "&", "is"}
_SPAN_TOKEN_END = re.compile(r"(?:['’]s)?[.,;:!?\"'’]*$")


@lru_cache(maxsize=1024)
def _titled_span(claim):
    """The first run of capitalised words in the claim that is exactly an article title
    ("The Godfather Part II", "Make It or Break It", "Raabta (song)"), longest at that
    position, or "". The subject usually comes first, so "Colin Kaepernick ... National
    Football League" gives "Colin Kaepernick".

    Uses the local Wikipedia copy's title index (milliseconds). Only spans of two or more
    words count: single words ("Paper", "Life") are often other things.
    """
    local = wikilocal.get()
    if local is None:
        return ""
    tokens = claim.split()
    for start in range(len(tokens)):
        if not (tokens[start][:1].isupper() or tokens[start][:1].isdigit()):
            continue
        for end in range(min(len(tokens), start + 7), start + 1, -1):
            words = tokens[start:end - 1] + [_SPAN_TOKEN_END.sub("", tokens[end - 1])]
            if words[-1].casefold() in _SPAN_LAST_BAD or not all(
                    w[:1].isupper() or w[:1].isdigit() or w.startswith("(") or w.casefold() in _TITLE_JOINERS
                    for w in words):
                continue
            for candidate in (" ".join(words), " ".join(words[1:]) if words[0] == "The" and len(words) > 2 else ""):
                if candidate and local.has_title(candidate):
                    return candidate
    return ""


_TIME_OPENING = re.compile(
    r"^(?:in|on|by|during|since|after|before|as\s+of)\s+(?:the\s+)?(?:early\s+|late\s+|mid-?\s*)?"
    r"(?:[A-Z][a-z]+\s+)?(?:\d{1,2},?\s+)?\d{4}s?,?\s+", re.I)
_KIND_OPENING = re.compile(
    r"^(?:the\s+)?(?:film|movie|band|song|album|novel|book|musical|show|series|actor|actress|singer|rapper)\s+(?=[A-Z])", re.I)
_VERB_AFTER_NAME = re.compile(
    r"(?:[a-z]{2,}ed|began|came|made|went|took|gave|ran|said|told|got|grew|led|wrote|beat|held|kept|left|met|put|sang|"
    r"spoke|taught|fought|sold|drew|flew|rose|fell|became|had|did|may|might|must|could|would|should|cannot|"
    r"never|also|only|still|currently|originally|once|always|often|barely|not)", re.I)
_OPENING_PREPOSITION = {"inside", "outside", "within", "without", "beyond", "above", "below", "under", "near", "behind",
                        "beside", "between", "among", "across", "along", "through", "throughout", "against", "despite",
                        "before", "after", "until", "since", "like", "unlike", "besides", "following", "including"}
_PREPOSITION = {"in", "on", "at", "of", "from", "by", "with", "around", "during"}


def _is_verb(token, following=""):
    """Whether the word after a name is (probably) the sentence's verb."""
    token = token.strip(".,;:")
    if not token.islower():
        return False
    if _VERB_AFTER_NAME.fullmatch(token) or _FACTUAL_VERB.fullmatch(token) or _CLAUSE_PREDICATE.fullmatch(token):
        return True
    # "stars", "avoids": a verb, unless another verb follows ("American films grossed ...").
    return bool(re.fullmatch(r"[a-z]{3,}s", token)) and not (following and _is_verb(following))


def _opening_words(claim):
    """The claim's words from its subject on: "In the 1980s Ice-T began" starts at "Ice-T"."""
    return _KIND_OPENING.sub("", _TIME_OPENING.sub("", claim.strip())).split()


def _name_forms(words):
    """Ways the name may be written as a title: with or without "The", a final "." or "'s"."""
    last = re.sub(r"[,;:!?\"”]+$", "", words[-1])
    lasts = dict.fromkeys((re.sub(r"['’]s?$", "", last), last, last.rstrip(".")))
    capitalised = all(w[:1].isupper() or w[:1].isdigit() for w in words[1:])
    for last in lasts:
        full = words[:-1] + [last]
        short = full[1:] if full[0].casefold() in ("the", "a", "an") else []
        for form in ((full, short) if capitalised else (short, full)):   # "The Raven", but "horse" for "The horse"
            if form and form[-1]:
                yield " ".join(form)


def _bracketed_titles(name):
    """Articles titled `name (something)`, as (title, url, page id)."""
    local = wikilocal.get()
    if local is None or not name or not hasattr(local, "variants"):
        return []
    return [item for item in local.variants(name, 200)
            if re.search(r"\([^()]*\)$", item[0]) and not _DISAMBIGUATION.search(item[0])]


def _opening_title(claim):
    """The article title a claim opens with, longest first, or "": "Paramore" in "Paramore formed
    in Tennessee", "Greek language" in "The Greek language is spoken ...", "Chris Benoit" in
    "Chris Benoit's maiden name". A name the local copy lacks is looked up as a renamed page."""
    local = wikilocal.get()
    if local is None:
        return ""
    words = _opening_words(claim)
    if not words or not (words[0][:1].isupper() or words[0][:1].isdigit()) or (
            words[0].casefold() in _NON_TOPIC_STARTS | {"i", "he", "she", "we", "you"}):
        return ""
    bracketed = ""
    for end in range(min(len(words) - 1, 10), 0, -1):
        name, after = words[:end], words[end]
        core = name[1:] if name[0].casefold() in ("the", "a", "an") else name
        if not core or core[-1].casefold().strip(".,") in _SPAN_LAST_BAD:
            continue
        ends_here = bool(re.search(r"['’]s?$", name[-1])) or _is_verb(after, words[end + 1] if end + 1 < len(words) else "")
        proper = len(core) > 1 and all(w[:1].isupper() or w[:1].isdigit() or w.startswith("(")
                                       or w.casefold() in _TITLE_JOINERS or w.endswith(")") for w in core)
        if len(core) == 1 and core[0].casefold().strip(".,") in _NON_ENTITY_WORDS | _COMMON_SENTENCE_STARTS:
            continue
        if len(name) == 1 and name[0].casefold() in _OPENING_PREPOSITION and after.casefold() not in ("is", "was", "has"):
            continue    # "Inside specialized cells ..." is not about the album "Inside"
        if not (ends_here or proper or (len(core) > 1 and after in _PREPOSITION)):
            continue
        if _NEWS_MODE.get() and not any(w[:1].isupper() for w in core):
            continue    # "The police said ...": a general article is no evidence about today's story
        if name[0].casefold() in ("a", "an") and not proper and _entity_mentions(claim):
            continue    # "A song is on Overexposed" is about Overexposed
        for form in _name_forms(name):
            if local.has_title(form):
                # "No Strings Attached came out ...": "No Strings Attached (film)" is meant, not "No Strings".
                longer = len(re.sub(r"^(?:the|an?)\s+", "", bracketed, flags=re.I).split()) > len(core)
                return bracketed if longer and FEATURES["namesakes"] else form
            # "Halsey" has no article of its own, only "Halsey (singer)" and others.
            if not bracketed and form[:1].isupper() and _bracketed_titles(form):
                bracketed = form
    # Not a current title: up to the verb, it may be an old one ("Juventus F.C.", "Meghan Markle").
    for end in range(1, min(len(words), 9)):
        if re.search(r"['’]s?$", words[end - 1]) or _is_verb(words[end], words[end + 1] if end + 1 < len(words) else ""):
            core = words[1:end] if words[0].casefold() in ("the", "a", "an") else words[:end]
            if core and any(w[:1].isupper() for w in core):
                if title := _own_form(core, words[end]):
                    return title
                return _renamed_title(tuple(dict.fromkeys(_name_forms(words[:end])))) or bracketed
            break
    return bracketed


_ODD_PLURALS = {"mice": "mouse", "geese": "goose", "oxen": "ox", "wolves": "wolf", "calves": "calf", "leaves": "leaf",
                "teeth": "tooth", "feet": "foot", "children": "child", "men": "man", "women": "woman", "lice": "louse"}
_OF_MANY = {"are", "were", "have", "can", "cannot", "can't", "aren't", "don't", "do", "live", "eat", "lay", "make", "need"}


def _own_form(core, verb):
    """A title the local copy has under another common form: "Mice are" -> "Mouse", "Juventus F.C." -> "Juventus FC".
    Saves asking the website. Only before a verb of many: "Williams was born ..." is not about "William"."""
    local = wikilocal.get()
    if core[-1] in ("F.C.", "FC", "F.C") and len(core) > 1:
        other = " ".join(core[:-1] + ["FC" if "." in core[-1] else "F.C."])
        return local.title_of(other)
    word = core[0].casefold()
    if len(core) != 1 or verb.casefold() not in _OF_MANY or not word.isalpha():
        return ""
    forms = [_ODD_PLURALS[word]] if word in _ODD_PLURALS else (
        [word[:-3] + "y"] if word.endswith("ies") and len(word) > 5 else
        [word[:-1], word[:-2]] if word.endswith("es") else
        [word[:-1]] if word.endswith("s") and not word.endswith("ss") else [])
    return next((title for form in forms if len(form) > 1 and (title := local.title_of(form))), "")


def _renamed_title(names):
    """Today's title of a page known under one of these older or alternative names, or ""."""
    if not WIKIPEDIA_RENAMES or not names:
        return ""
    local = wikilocal.get()
    try:
        # Answers are kept in the disk cache; a failed request is tried again next time.
        query = _wikipedia_get({
            "action": "query", "titles": "|".join(names[:5]), "redirects": 1, "format": "json",
        }, "entity resolution").get("query", {})
    except (httpx.HTTPError, ValueError, KeyError) as error:
        logger.warning("Wikipedia title lookup failed (%s)", type(error).__name__)
        return ""
    steps = {item["from"]: item["to"] for part in ("normalized", "redirects") for item in query.get(part, [])}
    for name in names:
        title = steps.get(name, name)
        title = steps.get(title, title)
        if title != name and not _DISAMBIGUATION.search(title) and local and local.has_title(title):
            return title
    return ""


# Words in a claim that tell which kind of thing its subject is, as written in title brackets.
_KIND_WORDS = (
    (re.compile(r"\b(?:films?|movies?|directed|starring|stars|screenplay|cinemas?)\b", re.I), {"film"}),
    (re.compile(r"\b(?:episodes?|seasons?|aired|airs|sitcom|television|tv|cast)\b", re.I), {"tv", "series"}),
    (re.compile(r"\b(?:albums?|tracklist)\b", re.I), {"album", "ep"}),
    (re.compile(r"\b(?:songs?|singles?|lyrics)\b", re.I), {"song"}),
    (re.compile(r"\b(?:bands?|musicians?|guitarist|drummer)\b", re.I), {"band", "group", "musician"}),
    (re.compile(r"\b(?:sings|singer|recording contract|rapper)\b", re.I), {"singer", "rapper", "musician"}),
    (re.compile(r"\b(?:acted|actor|actress|acting)\b", re.I), {"actor", "actress"}),
    (re.compile(r"\b(?:writer|director|producer)\b", re.I), {"filmmaker", "director", "writer", "producer"}),
    (re.compile(r"\b(?:novels?|books?)\b", re.I), {"novel", "book"}),
    (re.compile(r"\b(?:nintendo|playstation|xbox|gameplay|video\s+game)\b", re.I), {"game"}),
)
KIND_VARIANTS = 2


def _kind_variants(claim, subject):
    """Articles named like the subject whose bracket fits the claim: "Tool (band)" for "Tool is a
    band", "Chinatown (1974 film)" for "Chinatown is a film". Best first."""
    local = wikilocal.get()
    if local is None or not subject or subject.endswith(")"):
        return []
    own_article = local.has_title(subject)
    wanted = {_singular(word) for word in _query_terms(claim)} - {_singular(w) for w in _query_terms(subject)}
    kinds = set().union(*(words for pattern, words in _KIND_WORDS if pattern.search(claim)))
    found = []
    for name in dict.fromkeys((subject, _clean_entity(subject))):
        for title, url, page_id in _bracketed_titles(name):
            bracket = re.search(r"\(([^()]*)\)$", title)
            if page_id in {item[2] for _, item in found}:
                continue
            if own_article and "," in bracket.group(1) and FEATURES["exact_subject"]:
                continue        # "Eiffel Tower (Paris, Texas)" is a copy, not the tower people mean
            words = {_singular(word) for word in re.findall(r"\w+", bracket.group(1))}
            score = 2 * len(words & wanted) + 2 * bool(words & kinds)
            if score or not own_article:
                found.append((score, (title, url, page_id)))
    found.sort(key=lambda item: -item[0])
    if len(found) > KIND_VARIANTS:   # several films of that name: the one whose opening fits best
        def fit(entry):
            page = local.page(entry[1][2])
            return entry[0], _keyword_overlap_score(claim, page[3][:600], "") if page else 0
        found = sorted(found[:15], key=fit, reverse=True)
    return [page for _, page in found[:KIND_VARIANTS]]


_TITLE_LINKS = _TITLE_JOINERS | {"&", "for", "in", "at", "on", "to", "with", "by", "from", "la", "le", "de", "du", "von", "van", "ka"}
SECOND_LOOK_PAGES = 5
SECOND_LOOK_SENTENCES = 10


def _title_at(tokens, start, local):
    """(name, words used): the longest article title or ambiguous name that starts at this word."""
    first = tokens[start].lstrip("(\"“'")
    if not (first[:1].isupper() or first[:1].isdigit()):
        return "", 0
    for end in range(min(len(tokens), start + 12), start, -1):
        words = [first, *tokens[start + 1:end]]
        words[-1] = re.sub(r"(?:['’]s?|[,;:!?\"”.]+)$", "", words[-1])
        if not words[-1] or words[-1].casefold() in _SPAN_LAST_BAD | _TITLE_LINKS or not all(
                w[:1].isupper() or w[:1].isdigit() or w.startswith("(") or w.endswith(")") or w.casefold() in _TITLE_LINKS
                for w in words):
            continue
        if len(words) == 1 and (words[0].isdigit() or words[0].casefold() in
                                _NON_ENTITY_WORDS | _COMMON_SENTENCE_STARTS | _QUERY_STOPWORDS):
            continue
        name = re.sub(r"\s\((season|series) (\d+)\)$", r" \1 \2", " ".join(words))   # Wikipedia dropped these brackets
        if local.has_title(name) or _bracketed_titles(name):
            return name, end - start
    return "", 0


def _titles_in_claim(claim, limit=6):
    """The article titles written in the claim, longest first at each place, with "The" or brackets when they
    belong to it: "The Fly", "World Trade Center", "Selena Gomez & the Scene", "Fargo season 3"."""
    local = wikilocal.get()
    if local is None:
        return []
    tokens, found, start = claim.split(), [], 0
    while start < len(tokens) and len(found) < limit:
        name, used = _title_at(tokens, start, local)
        if tokens[start].casefold() in ("the", "a", "an") and start + 1 < len(tokens):
            inner, inner_used = _title_at(tokens, start + 1, local)
            if inner_used >= used:      # "The World" + "Trade Center" loses to "World Trade Center"
                found += [name] if name else []
                name, used = inner, inner_used + 1
        if name:
            found.append(name)
        start += max(used, 1)
    return found


def _best_variants(claim, name, rows):
    """Of the articles "Scream (1996 film)", "Scream (album)" ..., the ones the claim most likely means: those
    that share its words, and the well-known ones, which have the longest articles."""
    fits = []
    for row in rows[:80]:
        page = wikilocal.get().page(row[2])
        text = page[3] if page else ""
        bracket = row[0].rsplit("(", 1)[-1]
        fits.append((_keyword_overlap_score(claim, f"{bracket} {text[:600]}", name)
                     + 0.12 * math.log2(1 + len(text) / 1000), row))
    return [row for _, row in sorted(fits, key=lambda item: -item[0])]


def _second_look_pages(claim, evidence):
    """[(title, url, page id)] worth reading when the first pages settled nothing: the articles named in the
    claim, the likeliest "Name (something)" articles for its subject, then the pages already found."""
    local = wikilocal.get()
    if local is None:
        return []
    pages, later = [], []
    names = list(dict.fromkeys(_titles_in_claim(claim)))
    for number, name in enumerate(names):
        rows = [row for row in local.variants(name, 200) if not _DISAMBIGUATION.search(row[0])]
        plain = [row for row in rows if row[0].casefold() == name.casefold()]
        others = [row for row in rows if row not in plain]
        pages += plain[:1]
        if others and (number == 0 or not plain):
            best = _best_variants(claim, name, others)
            pages += best[:2]
            later += best[2:3]
    for name in _entity_mentions(claim):    # "United Nations Charter" -> "Charter of the United Nations"
        if len(name.split()) > 1 and name not in names:
            pages += [row for row in map(_search_result_parts, local.search(name, 1)) if _title_matches_subject(row[0], name)]
    for title in dict.fromkeys(item["_title"] for item in evidence if item.get("_title")):
        pages += [page for page in [_page_titled(title)] if page]
    return _only_meant(claim, _wikipedia_subject(claim, _TOPIC.get()), list({page[2]: page for page in pages + later}.values()))[:SECOND_LOOK_PAGES]


def _second_look_sentences(claim, title, text):
    """The sentences of a page that share most with the claim, each readable on its own."""
    named = {_stem(word) for word in _content_words(title)}
    # "Bats" on the page "Bat" says nothing new: the telling word is "blind".
    wanted = {word for word in {_stem(word) for word in _content_words(claim)} - named
              if not any(beliefs._bare(word) == beliefs._bare(name) for name in named)}
    ranked = []
    for position, sentence in enumerate(_split_evidence_sentences(text)):
        words = {_stem(word) for word in _content_words(sentence)}
        if len(re.findall(r"[a-z]{2,}", sentence)) < 4:
            continue
        ranked.append((-(len(words & wanted) + (0.5 if position == 0 else 0) - 0.004 * len(words)), position, sentence))
    chosen = []
    for score, position, sentence in sorted(ranked)[:SECOND_LOOK_SENTENCES]:
        lead = position < LEAD_SENTENCES
        chosen.append((-score, _resolve_lead_pronouns(sentence, title) if lead else f"{title}: {sentence}"))
    return chosen


def _wikipedia_subject(claim, topic):
    # The name the claim opens with, unless it only points back ("These plates ...").
    opening = _opening_title(claim) if FEATURES["opening_title"] else ""
    if opening:
        return opening
    titled = _titled_span(claim) if FEATURES["title_spans"] else ""
    # Prefer the paragraph's topic when the claim is about it, unless the claim names a
    # fuller article title containing it ("The Bassoon King" for the topic "Bassoon King").
    if _mentions_topic(claim, topic):
        if titled and topic.casefold() in titled.casefold() and len(titled) > len(topic):
            return titled
        return topic
    # "Octopuses have three hearts": a common noun opening the sentence is the subject.
    subject = _named_subject(claim) or (
        _singular(match.group(1)).capitalize() if (match := _LEADING_NOUN.match(claim)) else "")
    # An exact article title written in the claim beats a guessed subject ("II", "Make It")
    # when it contains it or comes first; "Jupiter ... the Solar System" keeps "Jupiter".
    if titled and len(titled.split()) >= len(subject.split()):
        at_title, at_subject = claim.casefold().find(titled.casefold()), claim.casefold().find(subject.casefold())
        if not subject or subject.casefold() in titled.casefold() or at_subject < 0 or at_title <= at_subject:
            return titled
    return subject


@lru_cache(maxsize=256)
def _cached_wikipedia_for_topic(claim, topic, context=()):
    query = _build_retrieval_query(claim)
    subject = _wikipedia_subject(claim, topic)
    # The subject search (e.g. "DNA") guarantees the page titled after the subject is included.
    # "Octopuses" is searched as "Octopus" too: articles are named in the singular.
    single = _singular(subject).capitalize() if subject and " " not in subject.strip() else ""
    single = single if single and single.casefold() != subject.strip().casefold() else ""
    # "Paro is the capital of Bhutan": the town's article is titled "Paro, Bhutan".
    places = [f"{subject}, {_clean_entity(other)}" for other in _entity_mentions(claim)
              if subject and _clean_entity(other).casefold() != subject.casefold()][:2]
    pages = _wikipedia_pages(claim, subject, *places, query, subject, single)
    if FEATURES["kind_variants"] and (variants := _kind_variants(claim, subject)):
        ids = {page[2] for page in variants}
        others = [page for page in pages if page[2] not in ids]
        # A plain "Tool" is another thing; "Tool (band)" is the claim's subject, so it leads.
        pages = (variants + others)[:MAX_EVIDENCE_PAGES]
    if FEATURES["meaning_variants"]:
        variants = _meaning_variants(claim, subject)
        if variants:
            # After the two best keyword pages, so a good page ("Paro, Bhutan") is not pushed out.
            merged, seen = [], set()
            for page in pages[:2] + variants + pages[2:]:
                if page[2] not in seen:
                    merged.append(page)
                    seen.add(page[2])
            pages = merged[:MAX_EVIDENCE_PAGES]
    for extra in (_answer_page(claim), _dated_event_page(claim)):
        if extra and extra[2] not in {page[2] for page in pages[:2]}:
            pages = (pages[:1] + [extra] + [page for page in pages[1:] if page[2] != extra[2]])[:MAX_EVIDENCE_PAGES]
    if FEATURES["paragraph_context"] and context and pages and subject and _title_matches_subject(pages[0][0], subject):
        pages = _in_context(pages, subject, context)
    return _wikipedia_passages(claim, pages)


@lru_cache(maxsize=256)
def _cached_gdelt_news(query):
    response = httpx.get(
        "https://api.gdeltproject.org/api/v2/doc/doc",
        params={
            "query": query[:200],
            "mode": "artlist",
            "format": "json",
            "maxrecords": 10,
            "timespan": "1week",
            "sort": "datedesc",
        },
        headers={"User-Agent": "VerifyAI/1.0 (news retrieval)"},
        timeout=GDELT_TIMEOUT,
    )
    response.raise_for_status()
    articles = response.json().get("articles") or []
    return tuple(
        (
            article.get("title", "").strip(),
            article.get("url", ""),
            article.get("domain", "GDELT"),
            article.get("seendate", ""),
        )
        for article in articles[:10]
        if article.get("title") and article.get("url")
    )


_gdelt_failures = 0
_gdelt_state_lock = threading.Lock()


def _gdelt_news(query):
    """Recent news headlines, or None when GDELT is unavailable.

    After a failure GDELT is skipped for GDELT_COOLDOWN seconds so every claim does
    not wait for the same timeout again.
    """
    global _gdelt_down_until, _gdelt_failures
    if not GDELT_ENABLED:
        return ()   # switched off: no headlines, and not a source error
    if time.monotonic() < _gdelt_down_until:
        return None
    try:
        found = _cached_gdelt_news(query)
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
        # Each failure in a row doubles the pause (5 min, 10, 20 ... up to 6 h), so a network
        # that can't reach GDELT doesn't make every check wait for its timeout.
        with _gdelt_state_lock:
            if time.monotonic() >= _gdelt_down_until:
                _gdelt_failures += 1
                pause = min(GDELT_COOLDOWN * 2 ** (_gdelt_failures - 1), 6 * 3600)
                _gdelt_down_until = time.monotonic() + pause
                logger.warning("GDELT news retrieval failed (%s); skipping GDELT for %ss",
                               type(error).__name__, int(pause))
        return None
    _gdelt_failures = 0
    return found


def _extraordinary_events(claim):
    return [
        event
        for event, pattern in _EVENT_PATTERNS.items()
        if pattern.search(claim)
    ]


def _reports_event(article_text, events):
    if _RUMOR_CUES.search(article_text):
        return False
    return all(_EVENT_PATTERNS[event].search(article_text) for event in events)


_PAST_YEAR = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")
# Written as happening now ("has died", "has hit", "is dead", "just", "today"): breaking news.
_BREAKING = re.compile(
    r"\b(?:has|have|is|are)\s+(?:been\s+|just\s+|now\s+|reportedly\s+)?\w+|\b(?:just|today|tonight|"
    r"breaking|now|this\s+(?:morning|evening|week))\b",
    re.I,
)


def _is_breaking(claim):
    return bool(_BREAKING.search(claim))


# What to search news for, per event type (Google News matches word forms, e.g. "blast").
_EVENT_SEARCH = {"death": "died", "eruption": "eruption", "crash": "crash", "cyclone": "cyclone"}


def _recent_entity_news(entity, events=()):
    """This week's headlines that name `entity`: (title, url, source, published) tuples.
    GDELT when it is switched on and answers, otherwise trusted outlets via Google News.
    None when no news source could be searched (unknown), [] when nothing was reported."""
    found = _gdelt_news(f'"{entity}"')
    if found:
        return [(title, url, f"GDELT: {domain}", published) for title, url, domain, published in found]
    if not WEB_SEARCH:
        return None
    try:
        words = " ".join(_EVENT_SEARCH.get(event, event) for event in events[:1])
        items = websearch.news_headlines(f'"{entity}" {words} when:7d'.replace("  ", " "), limit=10)
    except Exception as error:  # noqa: BLE001 - news is optional evidence
        logger.warning("Recent news search failed (%s)", type(error).__name__)
        return None
    return [(item["snippet"], item["url"], item["source"], item.get("_published", "")) for item in items]


def _reportedness_check(claim, normalized_claim, evidence):
    """For dramatic events ("X has died", "earthquake in Y"): do this week's news reports
    mention it? Claims about a named past year are history, not breaking news, and skipped."""
    events = _extraordinary_events(claim)
    if not events:
        return None, ()
    this_year = time.gmtime().tm_year
    if any(int(year) < this_year for year in _PAST_YEAR.findall(claim)):
        return None, ()

    entities = _entity_mentions(normalized_claim)
    if not entities:
        return None, ()
    recent_entity_news = _recent_entity_news(entities[0], events)
    if recent_entity_news is None:
        return None, ()          # could not search: don't judge
    if not recent_entity_news and not _is_breaking(claim):
        return None, ()

    headlines = [article[0] for article in recent_entity_news]
    headlines.extend(
        item["snippet"]
        for item in evidence
        if item["source"].startswith(("GDELT:", "News:"))
    )
    if any(_reports_event(headline, events) for headline in headlines):
        return None, recent_entity_news
    return "no credible reports found", recent_entity_news


class _RetrievedEvidence(list):
    def __init__(self, items=(), source_error=False):
        super().__init__(items)
        self.source_error = source_error


def _retrieve_evidence(claim):
    evidence = []
    source_error = False
    news_query = _build_retrieval_query(claim) or claim
    news = _gdelt_news(news_query)
    if news is None:
        source_error = True
    if news:
        evidence.extend(
            {
                "source": f"GDELT: {domain}",
                "url": url,
                "snippet": title,
                "_claim": "",
                "_rating": "",
                "_published": published,
            }
            for title, url, domain, published in news
        )
    if FACTCHECK_KEY:
        try:
            for checked_claim, publisher, rating, url, snippet in _cached_fact_checks(claim):
                evidence.append({
                    "source": publisher or "Google Fact Check",
                    "url": url,
                    "snippet": snippet,
                    "_claim": checked_claim,
                    "_rating": rating,
                })
        except (httpx.HTTPError, ValueError, KeyError) as error:
            logger.warning("Google Fact Check retrieval failed (%s)", type(error).__name__)
            source_error = True
    try:
        subject = _wikipedia_subject(claim, _TOPIC.get())
        for title, url, snippet in _cached_wikipedia(claim):
            evidence.append({
                "source": f"Wikipedia: {title}",
                "url": url,
                "snippet": snippet,
                "_title": title,
                "_claim": "",
                "_rating": "",
                # The article titled after the claim's subject is the primary source.
                "_primary": _is_subject_page(title, subject),
            })
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
        logger.warning("Wikipedia retrieval failed (%s)", type(error).__name__)
        source_error = True
    return _RetrievedEvidence(evidence, source_error=source_error)


def _nli_label(label, classifier):
    normalized = label.lower().replace("_", " ")
    if "entail" in normalized:
        return "SUPPORTS"
    if "contrad" in normalized:
        return "REFUTES"
    if "neutral" in normalized:
        return "NOT ENOUGH INFO"

    match = re.search(r"\d+", normalized)
    if match:
        id2label = getattr(classifier.model.config, "id2label", {})
        configured = id2label.get(int(match.group()), id2label.get(match.group(), ""))
        configured = configured.lower()
        if "entail" in configured:
            return "SUPPORTS"
        if "contrad" in configured:
            return "REFUTES"
    return "NOT ENOUGH INFO"


_SCORE_KEYS = {
    "SUPPORTS": "entailment",
    "REFUTES": "contradiction",
    "NOT ENOUGH INFO": "neutral",
}


_NLI_MEMO = {}   # filled by _nli_batch; read before the single-pair model call
_NLI_MEMO_LIMIT = 20000


def _nli_scores(premise, hypothesis):
    """Return entailment/neutral/contradiction probabilities for premise -> hypothesis."""
    memo = _NLI_MEMO.get((premise, hypothesis, _active_nli_model()))
    if memo is not None:
        return dict(memo)
    return dict(_cached_nli_scores(premise, hypothesis, _active_nli_model()))


def _nli_batch(premises, hypothesis):
    """Scores for several premises against one hypothesis in one batched model call."""
    model = _active_nli_model()
    missing = [p for p in dict.fromkeys(premises) if (p, hypothesis, model) not in _NLI_MEMO]
    if missing:
        classifier = _nli_classifier()
        with _nli_lock:
            outputs = classifier([{"text": p, "text_pair": hypothesis} for p in missing],
                                 truncation=True, max_length=512, batch_size=8)
        if len(_NLI_MEMO) > _NLI_MEMO_LIMIT:
            _NLI_MEMO.clear()
        for premise, output in zip(missing, outputs):
            output = output if isinstance(output, list) else [output]
            scores = {"entailment": 0.0, "neutral": 0.0, "contradiction": 0.0}
            for item in output:
                key = _SCORE_KEYS[_nli_label(item["label"], classifier)]
                scores[key] = max(scores[key], float(item["score"]))
            _NLI_MEMO[(premise, hypothesis, model)] = tuple(scores.items())
    return [dict(_NLI_MEMO[(p, hypothesis, model)]) for p in premises]


@lru_cache(maxsize=4096)
def _cached_nli_scores(premise, hypothesis, model=None):
    """model only keys the cache: the classifier comes from the current passage's source."""
    classifier = _nli_classifier()
    with _nli_lock:
        outputs = classifier(
            {"text": premise, "text_pair": hypothesis},
            truncation=True,
            max_length=512,
        )
    if isinstance(outputs, dict):
        outputs = [outputs]
    if outputs and isinstance(outputs[0], list):
        outputs = outputs[0]
    scores = {"entailment": 0.0, "neutral": 0.0, "contradiction": 0.0}
    for output in outputs:
        key = _SCORE_KEYS[_nli_label(output["label"], classifier)]
        scores[key] = max(scores[key], float(output["score"]))
    return tuple(scores.items())


def _classify_stance(premise, hypothesis):
    scores = _nli_scores(premise, hypothesis)
    key = max(scores, key=scores.get)
    label = {value: name for name, value in _SCORE_KEYS.items()}[key]
    return label, scores[key]


_BEFORE_NOUN = re.compile(r"(?:\b(?:whose|its|their|his|her|the|an?|this|that|each|every|in|of|low|high)|['\u2019]s?)$", re.I)
_NEGATED = re.compile(r"\b(?:not|never|no|cannot)\b|n['\u2019]t\b", re.I)


def _swapped_claim(claim):
    """"X converts A into B" -> "X converts B into A"; None if the claim has no direction."""
    match = _DIRECTIONAL.search(claim) or (None if _NEGATED.search(claim) else _ONE_WAY.search(claim))
    # "is older than 500 years" can't be turned round, and in "whose orbit brings it" orbit is not a verb.
    if not match or re.search(r"\d", match.group("b")) or _BEFORE_NOUN.search(match.group("a")):
        return None
    a, b = match.group("a"), match.group("b")
    return (
        claim[: match.start("a")] + b + claim[match.end("a"): match.start("b")] + a
        + claim[match.end("b"):]
    )


DIRECTION_MARGIN = 0.25


# "The Cincinnati Kid is a 1965 American sports drama film": Wikipedia's first sentence about a
# creative work gives its year, so a claim that puts its making in another year is wrong.
_WORK_YEAR = re.compile(
    r"\b(?:is|was)\s+an?\s+(?P<year>1[89]\d\d|20\d\d)\b[^.]{0,90}?\b(?P<kind>film|movie|album|novel|book|"
    r"song|single|video\s+game|television\s+series|tv\s+series|series|play|musical|documentary|opera|painting)\b",
    re.I)
_RELEASE_VERB = re.compile(r"\b(?:released|premiered|published|came\s+out|debuted|launched|aired)\b", re.I)
_MAKING_VERB = re.compile(
    r"\b(?:released|directed|produced|premiered|published|came\s+out|written|recorded|filmed|"
    r"painted|composed|debuted|launched|aired)\b", re.I)
# Writing, filming or producing happens before release: only a gap this large before it counts.
MAKING_YEARS_BEFORE = 5
_REMAKE_WORDS = re.compile(r"\b(?:re-?released|remaster\w*|reissue\w*|remade|remake|re-?run|sequel|"
                           r"anniversary|home\s+video|dvd|blu-?ray|vhs|4k|discs?|formats?|digital\w*|"
                           r"versions?|streaming|re-?published|editions?|translat\w*|adapt\w*)\b", re.I)
WORK_YEAR_REFUTES = 0.9


def _year_checked_scores(item, claim, scores):
    """A creative work's year in its article's first sentence against the year a claim gives
    for making or releasing it. Only for the work's own article, and only when the claim's year
    appears nowhere in the passage (it may be a re-release or another event)."""
    if not FEATURES["amount_check"] or not _is_wikipedia(item) or scores["contradiction"] >= WORK_YEAR_REFUTES:
        return scores
    claim_years = set(re.findall(r"\b(1[89]\d\d|20\d\d)\b", claim))
    if len(claim_years) != 1 or not _MAKING_VERB.search(claim) or _REMAKE_WORDS.search(claim):
        return scores
    snippet = item.get("snippet", "")
    lead = _split_evidence_sentences(snippet)[:1]
    match = _WORK_YEAR.search(lead[0]) if lead else None
    page = item.get("_title") or item.get("source", "").removeprefix("Wikipedia: ")
    if re.search(r"\([^)]*\)$", page):
        return scores   # "The Man in the Iron Mask (1923 film)": one of several works with this name
    title = page
    claimed = next(iter(claim_years))
    if match and not _RELEASE_VERB.search(claim):
        gap = int(match.group("year")) - int(claimed)
        if 0 < gap < MAKING_YEARS_BEFORE:
            return scores   # "written in 2011" for a 2015 film can be true
    if (not match or match.group("year") == claimed or claimed in snippet
            or not title or title.casefold() not in claim.casefold()
            or not lead[0].casefold().startswith(title.casefold()[:20])):
        return scores
    contradiction = WORK_YEAR_REFUTES
    return {**scores, "contradiction": contradiction, "entailment": min(scores["entailment"], 1 - contradiction),
            "neutral": max(0.0, 1 - contradiction - min(scores["entailment"], 1 - contradiction)),
            "_amount": (match.group("year"), claimed),
            "_note": f"Different year: the source says it is a {match.group('year')} {match.group('kind').lower()}, "
                     f"the claim says {claimed}."}


# Things that happen to a subject once. "The sinking of the Titanic in 1912" has the right year for
# "The Titanic was launched in 1912" but is about another event, so it confirms nothing.
_EVENTS = {
    "launch": r"launch\w*|floated|floating\s+out|maiden\s+voyage|set\s+sail",
    "keel": r"laid\s+down|keel",        # a ship's building starts; it is launched years later
    "end": r"sank|sunk|sink\w*|wreck\w*|destroy\w*|collaps\w*|demolish\w*|disaster",
    "death": r"died|dies|death|killed|assassinat\w*|murder\w*",
    "birth": r"born|birth",
    "start": r"found(?:ed|ing|ation)|establish\w*|formed|formation|incorporated|created|creation|began|started|set\s+up",
    "build": r"built|build(?:ing)?|construct\w*|complet\w*|erect\w*|finished|open(?:ed|ing)|inaugurat\w*",
    "wedding": r"married|marri\w*|wedding|wed\b",
    "breakup": r"divorc\w*|separated|disband\w*|dissol\w*|closed|closure|abolish\w*",
}
_YEAR = re.compile(r"\b(1\d{3}|20\d\d)\b")


# "The financial capital of India" does not make Mumbai the capital of India.
_CAPITAL_CLAIM = re.compile(r"\b(?:is|was|are|became|as)\s+(?:the\s+)?capital(?:\s+city)?\s+of\b|\bthe\s+capital(?:\s+city)?\s+of\b[^.]*\b(?:is|was)\b", re.I)
_CAPITAL_PLACE = re.compile(r"\bcapital(?:\s+city)?\s+of\s+(?:the\s+)?(.+?)(?=\s+(?:is|was|and|since|in|from|until)\b|[,.;]|$)", re.I)
_FIGURATIVE_CAPITAL = re.compile(
    r"\b(?:financial|commercial|economic|business|cultural|entertainment|film|fashion|music|industrial|sports?|tourism|culinary|"
    r"food|technology|tech|it|startup|spiritual|religious|literary|media|trade|trading|diamond|textile|former|ancient|old|"
    r"summer|winter|judicial|legislative|unofficial|de\s+facto)(?:\s*(?:,|and|&)\s*\w+)*\s+capital\b", re.I)


def _capital_checked_scores(premise, claim, scores):
    if scores["entailment"] < BLOCKING_STANCE or not _CAPITAL_CLAIM.search(claim) or _FIGURATIVE_CAPITAL.search(claim):
        return scores
    rest, found = _FIGURATIVE_CAPITAL.subn(" ", premise)
    place = _CAPITAL_PLACE.search(claim)
    place = {_stem(word) for word in _content_words(place.group(1))} if place else set()
    for match in re.finditer(r"\bcapital\b(?:\s+(?:and\s+[\w\s]{1,30})?(?:city\s+)?of\s+(?:the\s+)?([^,.;()]*?)(?=\s+and\b|[,.;()]|$))?", rest, re.I):
        # "the nation's capital" counts; "capital city of the Indian state of Maharashtra" is another place.
        if not match.group(1) or not place or place <= {_stem(word) for word in _content_words(match.group(1))}:
            return scores
        found += 1
    if not found:
        return scores
    entailment = BLOCKING_STANCE - 0.01
    return {**scores, "entailment": entailment, "neutral": max(0.0, 1 - entailment - scores["contradiction"]),
            "_note": "The source calls it a capital in another sense, or of another place."}


_YEARS_LONG = re.compile(r"\b(?:1\d{3}|20\d\d)\s*(?:to|until|till|and|-|\u2013|\u2014)\s*(1\d{3}|20\d\d)\b")


def _events(text):
    return {name for name, words in _EVENTS.items() if re.search(rf"\b(?:{words})", text, re.I)}


def _event_checked_scores(premise, claim, scores):
    """Support for "X was launched in 1912" must not come from sentences that give 1912 to another event."""
    years, ours = set(_YEAR.findall(claim)), _events(claim)
    if not FEATURES["amount_check"] or len(years) != 1 or len(ours) != 1:
        return scores
    if (scores["contradiction"] >= BLOCKING_STANCE and ours == {"build"} and not _NEGATED.search(claim)
            and any(match.group(1) in years and "build" in _events(sentence)
                    for sentence in _split_evidence_sentences(premise) for match in _YEARS_LONG.finditer(sentence))):
        # "designed and built the tower from 1887 to 1889" does not deny "built in 1889".
        return {**scores, "contradiction": BLOCKING_STANCE - 0.01,
                "neutral": max(0.0, 1 - scores["entailment"] - BLOCKING_STANCE + 0.01)}
    if scores["entailment"] < BLOCKING_STANCE:
        return scores
    dated = [_events(sentence) for sentence in _split_evidence_sentences(premise) or [premise]
             if years & set(_YEAR.findall(sentence))]
    if not any(dated) or any(ours & found for found in dated):
        return scores
    entailment = min(scores["entailment"], BLOCKING_STANCE - 0.01)
    return {**scores, "entailment": entailment, "neutral": max(0.0, 1 - entailment - scores["contradiction"]),
            "_note": f"The source gives {next(iter(years))} for a different event."}


def _direction_checked_scores(premise, claim, scores):
    """Catch reversed statements ("chemical energy into light energy").

    NLI models often miss swapped arguments. For a directional claim each premise
    sentence is scored against the claim and against its swapped version; if the
    swapped version is clearly entailed and the original is not, the passage counts
    as contradicting the claim.
    """
    swapped = _swapped_claim(claim) if FEATURES["direction_check"] else None
    if not swapped:
        return scores
    # The model trained on Wikipedia claims often accepts both directions, so the standard one decides.
    token = _WIKI_EVIDENCE.set(False)
    try:
        pairs = [(_nli_scores(sentence, claim), _nli_scores(sentence, swapped))
                 for sentence in _split_evidence_sentences(premise) or [premise]]
        whole = _nli_scores(premise, claim)
    finally:
        _WIKI_EVIDENCE.reset(token)

    def one_way(yes, no):
        return yes["entailment"] >= STRONG_STANCE and yes["entailment"] - no["entailment"] >= DIRECTION_MARGIN

    if any(one_way(original, reverse) for original, reverse in pairs):
        # An article on motors also says what a generator does: then the whole passage decides.
        return whole if any(one_way(reverse, original) for original, reverse in pairs) else scores
    for original, reverse in pairs:
        if one_way(reverse, original) and original["entailment"] < BLOCKING_STANCE:
            contradiction = max(reverse["entailment"], original["contradiction"])
            return {
                "entailment": original["entailment"],
                "neutral": max(0.0, 1 - contradiction - original["entailment"]),
                "contradiction": contradiction,
                "_direction_reversed": True,
            }
    return scores


def _amount_comparisons(claim, item):
    title = item.get("_title", "")
    return [
        comparison
        for sentence in _split_evidence_sentences(item["snippet"]) or [item["snippet"]]
        for comparison in quantities.compare(claim, sentence, title)
    ]


SAME_FIGURE_FACTOR = 1.0005  # the very same figure, to the last digit
SAME_AMOUNT_FACTOR = 1.03   # within 3%: the same figure, rounded ("8,849" for 8,848.86)


def _amount_checked_scores(scores, comparisons, any_agreement):
    """Count a passage as contradicting when its amounts are 10x or more off the claim's.

    Skipped when any source passage agrees with the claim's amount: the claim may then
    simply be about a different measurement than the mismatching sentence.
    """
    mismatches = [item for item in comparisons if not item.agrees]
    exact = re.compile(r"^\d[\d,.]*\s*[A-Za-z²³ ]+$")   # "8,849 metres", not "a few cm" or "10–15 m"
    agreements = [item for item in comparisons if item.agrees and item.factor <= SAME_AMOUNT_FACTOR
                  and exact.match(item.claim_text) and exact.match(item.source_text)]
    # The very same figure, to the last digit, stays an agreement next to other mountains' heights.
    same = [item for item in agreements if item.factor <= SAME_FIGURE_FACTOR and len(re.sub(r"\D", "", item.claim_text)) >= 4]
    if FEATURES["amount_check"] and agreements and (same or not mismatches) and scores["entailment"] < STRONG_STANCE:
        # The source gives the same amount for the same measure ("the 8848 m height" for
        # "8,849 metres tall"): the model reads small rounding differences as a contradiction.
        best = min(agreements, key=lambda item: item.factor)
        entailment = max(scores["entailment"], 0.8)
        return {
            "entailment": entailment, "neutral": 1 - entailment, "contradiction": 0.0,
            "_note": f"Same amount: the source gives \u201c{best.source_text}\u201d, "
                     f"the claim says \u201c{best.claim_text}\u201d.",
            "_same_amount": best.source_text,
        }
    if not FEATURES["amount_check"] or not mismatches or any_agreement:
        return scores
    worst = max(mismatches, key=lambda item: item.factor)
    contradiction = max(scores["contradiction"], quantities.mismatch_confidence(worst.factor))
    entailment = min(scores["entailment"], 1 - contradiction)
    return {
        "entailment": entailment,
        "neutral": max(0.0, 1 - contradiction - entailment),
        "contradiction": contradiction,
        "_amount": (worst.source_text, worst.claim_text),
        "_note": (
            f"Amount mismatch: the source gives \u201c{worst.source_text}\u201d, "
            f"the claim says \u201c{worst.claim_text}\u201d."
        ),
    }


def _passage_stance(scores):
    if scores["entailment"] >= STRONG_STANCE:
        return "SUPPORTS"
    if _refutes(scores):
        return "REFUTES"
    return "NOT ENOUGH INFO"


def _primary_override(label, confidence, evidence):
    """When sources conflict, trust the subject's own article if it is decisive.

    E.g. "Photosynthesis" contradicts a reversed claim while "Artificial
    photosynthesis" (a different topic) appears to support it.
    """
    if label != "CONFLICTING" or not FEATURES["primary_override"]:
        return label, confidence
    primary = [item["_scores"] for item in evidence if item.get("_primary")]
    if not primary:
        return label, confidence
    scores = primary[0]
    if scores["entailment"] >= STRONG_STANCE and scores["contradiction"] < BLOCKING_STANCE:
        return "SUPPORTS", scores["entailment"]
    if _refutes(scores) and scores["entailment"] < BLOCKING_STANCE:
        return "REFUTES", scores["contradiction"]
    return label, confidence


def _aggregate_stance(evidence_scores):
    """Max-evidence aggregation: neutral passages never outvote a supporting or refuting one.

    SUPPORTS if some passage has entailment >= 0.6 and none has contradiction >= 0.5;
    REFUTES if some passage refutes it (contradiction >= REFUTE_STANCE, or >= 0.6 from the
    amount or direction check) and none has entailment >= 0.5; CONFLICTING if both
    directions are strong; otherwise NOT ENOUGH INFO.
    """
    if not evidence_scores:
        return "NOT ENOUGH INFO", 0.0
    if not FEATURES["max_evidence"]:
        return _majority_stance(evidence_scores)
    entailment = max(scores["entailment"] for scores in evidence_scores)
    contradiction = max(scores["contradiction"] for scores in evidence_scores)
    refuting = [scores["contradiction"] for scores in evidence_scores if _refutes(scores)]
    if entailment >= STRONG_STANCE and contradiction < BLOCKING_STANCE:
        return "SUPPORTS", entailment
    if refuting and entailment < BLOCKING_STANCE:
        return "REFUTES", max(refuting)
    if entailment >= STRONG_STANCE or refuting:
        return "CONFLICTING", max(entailment, contradiction)
    return "NOT ENOUGH INFO", max(scores["neutral"] for scores in evidence_scores)


def _majority_stance(evidence_scores):
    """Ablation baseline: the most common passage stance wins (ties: not enough info)."""
    votes = Counter(_passage_stance(scores) for scores in evidence_scores)
    ranked = votes.most_common()
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        label = "NOT ENOUGH INFO"
    else:
        label = ranked[0][0]
    key = _SCORE_KEYS[label]
    return label, max(scores[key] for scores in evidence_scores)


def _evidence_status(label, evidence, source_error):
    if not evidence:
        return "none", "source_error" if source_error else "no_match"
    if label == "SUPPORTS":
        return "supporting", None
    if label == "REFUTES":
        return "contradicting", None
    if label == "CONFLICTING":
        return "conflicting", None
    return "neutral", None


def _public_evidence(evidence):
    return [
        {key: value for key, value in item.items() if not key.startswith("_")}
        for item in evidence
    ]


_UNIT_NAMES = {"km2": "square kilometres", "km²": "square kilometres", "sq km": "square kilometres",
               "km3": "cubic kilometres", "km": "kilometres", "m": "metres", "cm": "centimetres",
               "mm": "millimetres", "ft": "feet", "mi": "miles", "kg": "kilograms"}
_NUMBER_UNIT = re.compile(r"(?<![\w.,])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?:\s*(km2|km²|sq km|km3|km|m|cm|mm|ft|mi|kg)\b(?![\w/]))?")


def _same_number_style(text):
    """Write numbers and units one way for the model: "1642 m" and "1,642 metres" are the
    same amount, but the model reads different spellings as different amounts."""
    def fix(match):
        whole, fraction, unit = match.group(1), match.group(2) or "", match.group(3)
        digits = whole.replace(",", "")
        # Years and short numbers stay as written ("in 1889", "two of 30").
        if len(digits) >= 4 and not (unit is None and 1000 <= int(digits) <= 2100 and not fraction):
            whole = f"{int(digits):,}"
        return whole + fraction + (f" {_UNIT_NAMES[unit]}" if unit else "")
    return _NUMBER_UNIT.sub(fix, text)


_HEDGE = re.compile(
    r"\b(something of a|sort of|kind of|is (?:often|sometimes|widely )?(?:considered|regarded|seen|described)"
    r"|unofficial(?:ly)?|is thought|is believed|may be|might be|arguably|in some (?:sense|ways))\b", re.I)


def _without_hedged_refutation(premise, claim, scores):
    """A hedged sentence ("The golden eagle is something of a national icon") cannot disprove a
    claim ("The unicorn is the national animal of Scotland"): if the contradiction only comes
    from hedged sentences, score the premise without them."""
    if scores["contradiction"] < BLOCKING_STANCE or not _HEDGE.search(premise):
        return scores
    plain = " ".join(s for s in re.split(r"(?<=[.!?])\s+", premise) if not _HEDGE.search(s))
    if not plain.strip():
        return {**scores, "contradiction": min(scores["contradiction"], BLOCKING_STANCE - 0.01),
                "neutral": max(scores["neutral"], 1 - scores["entailment"] - (BLOCKING_STANCE - 0.01))}
    rescored = _nli_scores(plain, claim)
    return rescored if rescored["contradiction"] < scores["contradiction"] else scores


_PROPER_RUN = re.compile(r"\b[A-Z][\w'\u2019-]+(?:\s+[A-Z][\w'\u2019-]+)+")


def _about_other_subject(claim, item):
    """True for a Wikipedia passage that never names what the claim is about: "Amy Carlson" for
    "Shawn Carlson was born in Spain". Full names must match; a shared surname is not enough."""
    if not FEATURES["other_subject"] or not _is_wikipedia(item) or item.get("_primary"):
        return False
    names = [_clean_entity(name) for name in _entity_mentions(claim)]
    names = [name for name in names if " " in name] or names
    subject = _wikipedia_subject(claim, _TOPIC.get())
    if subject:
        # A piece of the subject's own name is not a name: "Tatum" of "Tatum O'Neal" is not "Cameron Tatum".
        subject = re.sub(r"\s*\([^)]*\)$", "", subject)
        own_words = {word.casefold() for word in re.findall(r"\w+", subject)}
        names = [name for name in names if not {w.casefold() for w in re.findall(r"\w+", name)} < own_words] + [subject]
    text = f"{item.get('_title', '')} {item['snippet']}"
    if not names and FEATURES["general_facts"]:
        # "A cricket team has 11 players" is not about "List of Middlesex County Cricket Club players".
        return any(not _mentions_term(claim, name) for name in _PROPER_RUN.findall(item.get("_title", "")))
    return bool(names) and not any(_mentions_term(text, name) for name in names if name)


def _score_passages(claim, retrieved):
    """NLI scores (with the direction and amount checks) for each retrieved passage."""
    comparisons = [_amount_comparisons(claim, item) for item in retrieved]
    any_agreement = any(item.agrees for found in comparisons for item in found)
    evidence = []
    premises = [_same_number_style(item["snippet"]) for item in retrieved]
    hypothesis = _same_number_style(claim)
    base = [_scored_as(item, _nli_scores, p, hypothesis) for item, p in zip(retrieved, premises)]
    deciding = _deciding_scores(premises, hypothesis, base)
    for item, compared, scores in zip(retrieved, comparisons, deciding):
        # The premise is exactly the snippet shown in the UI.
        scores = _scored_as(item, _without_hedged_refutation, item["snippet"], claim, scores)
        scores = _scored_as(item, _direction_checked_scores, item["snippet"], claim, scores)
        scores = _amount_checked_scores(scores, compared, any_agreement)
        if FEATURES["counts"] and scores["contradiction"] >= BLOCKING_STANCE and quantities.nearly(claim, item["snippet"]):
            # "about 6,650 km" is not denied by "7,088 km".
            level = BLOCKING_STANCE - 0.01
            scores = {**scores, "contradiction": level, "neutral": max(0.0, 1 - level - scores["entailment"]),
                      "_note": "The source gives a slightly different figure."}
        scores = _event_checked_scores(item["snippet"], claim, scores)
        scores = _capital_checked_scores(item["snippet"], claim, scores)
        scores = _year_checked_scores(item, claim, scores)
        if _about_other_subject(claim, item) and max(scores["entailment"], scores["contradiction"]) >= BLOCKING_STANCE:
            scores = {"entailment": 0.0, "neutral": 1.0, "contradiction": 0.0,
                      "_note": "This article is about a different subject."}
        note = (
            "The source states the reverse direction of this claim."
            if scores.get("_direction_reversed") else scores.get("_note")
        )
        evidence.append({
            "source": item["source"],
            "url": item["url"],
            "snippet": item["snippet"],
            "stance": _passage_stance(scores),
            "scores": {
                key: round(value, 4) for key, value in scores.items() if not key.startswith("_")
            },
            **({"note": note} if note else {}),
            "_scores": scores,
            "_primary": item.get("_primary", False),
            "_fresh": item.get("_fresh", False),
            "_published": item.get("_published", ""),
            "_title": item.get("_title", ""),
        })
    return evidence


# One sentence settles a claim only when both models agree. Chosen on 480 practice claims, where every setting
# near these gave the same gain. "False" needs more: a sentence about something else often sounds like a "no".
LOOK_CONFIRM, LOOK_CONFIRM_SECOND = 0.8, 0.5
LOOK_REFUTE, LOOK_REFUTE_SECOND, LOOK_REFUTE_WORDS = 0.98, 0.5, 2
# On the subject's own article one shared word is enough when both models are this sure: "Born in New Orleans, Rice ..."
# for "Anne Rice was born in Japan". Of 408 undecided practice claims it settled 34: 25 rightly, 9 labelled "not enough
# info", no true claim called false.
LOOK_OWN_REFUTE, LOOK_OWN_REFUTE_SECOND, LOOK_OWN_REFUTE_WORDS = 0.97, 0.95, 0.5
LOOK_LEANING = 0.5      # and no sentence that both models read as a "yes", even a weak one


def _year_elsewhere(claim, sentence):
    """For "The Titanic was launched in 1912": True unless the sentence says the launch and 1912 together.
    "... 29 steamers by 1912 and, at the time of their launch, ..." does not, nor does "On 15 April 1912
    the lifeboats were lowered". Lives are often dated without a verb: "Kesha (March 1, 1987) is a singer"."""
    years, ours = set(_YEAR.findall(claim)), _events(claim)
    if len(years) != 1 or len(ours) != 1 or re.search(r"\b(?:before|after|since|until|by|between)\b[^.]*\b[12]\d{3}\b", claim, re.I):
        return False
    if not ours & _events(sentence):
        return not ours & {"birth", "death"}
    parts = re.split(r"[,;:()]|\band\b|\bbut\b|\bwhile\b", sentence)
    return not any(years & set(_YEAR.findall(part)) and ours & _events(part) for part in parts)


def _second_look(claim, evidence):
    """Read more pages, one sentence at a time, for a claim the first passages left open. Returns the evidence,
    with the deciding sentence in it when there is one and nothing found here says the opposite."""
    if (not FEATURES["second_look"] or wikilocal.get() is None or _NEWS_MODE.get() or _TIME_SENSITIVE.search(claim)
            or (_is_breaking(claim) and not (beliefs.general(claim) and _kind_of_thing(claim))) or _extraordinary_events(claim)
            or _aggregate_stance([item["_scores"] for item in evidence])[0] in ("SUPPORTS", "REFUTES")):
        return evidence
    subject, context = _wikipedia_subject(claim, _TOPIC.get()), _context_terms(claim)
    pages = _second_look_pages(claim, evidence)
    if FEATURES["paragraph_context"] and context and pages and subject and _title_matches_subject(pages[0][0], subject):
        pages = _in_context(pages, subject, context)
    rows, kind, own = [], None, None
    if FEATURES["myths"]:
        own = _opening_kind(claim)
        if own or beliefs.of_many(claim) and _kind_of_thing(claim):
            kind = _claimed_class(claim)
            pages = [page for page in pages if not beliefs.named_work(page[0])] or pages
        elif subject and not beliefs.named_work(subject) and _kind_of_thing(claim):
            own = next((page[:2] for page in pages if page[0].casefold() == _singular(subject) or page[0].casefold() == subject.casefold()), None)
        if own and own[0] not in [page[0] for page in pages]:
            pages = [_page_titled(own[0])] + pages[:SECOND_LOOK_PAGES - 1]
    for title, url, page_id in pages:
        page = wikilocal.get().page(page_id)
        passage = lambda text: {"source": f"Wikipedia: {title}", "url": url, "snippet": text, "_title": title, "_claim": "", "_rating": "",
                                "_primary": bool(own and title == own[0]) or _is_subject_page(title, subject)}
        chosen = _second_look_sentences(claim, title, page[3] if page else "")
        rows += [(shared, passage(text)) for shared, text in chosen]
        if own and title == own[0]:
            read = " ".join(text for _, text in chosen)
            rows += [(near, {**passage(sentence), "_near": True}) for near, sentence in _nearest_in_meaning(claim, own) if sentence not in read]
    if not rows:
        return evidence
    hypothesis = _same_number_style(claim)
    first = _scored_as(rows[0][1], _nli_batch, [_same_number_style(item["snippet"]) for _, item in rows], hypothesis)
    strong = [row for row, scores in zip(rows, first) if scores["entailment"] >= LOOK_CONFIRM
              or (scores["contradiction"] >= LOOK_REFUTE and row[0] >= LOOK_REFUTE_WORDS)
              or (FEATURES["own_page_refute"] and row[1]["_primary"] and scores["contradiction"] >= LOOK_OWN_REFUTE
                  and row[0] >= LOOK_OWN_REFUTE_WORDS)]
    if not strong:
        return evidence
    second = _nli_batch([_same_number_style(item["snippet"]) for _, item in strong], hypothesis)    # the other model
    confirming, refuting, own_refuting = [], [], []
    for (shared, _), other, item in zip(strong, second, _score_passages(claim, [item for _, item in strong])):
        scores = item["_scores"]
        if (scores["entailment"] >= LOOK_CONFIRM and other["entailment"] >= LOOK_CONFIRM_SECOND
                and (not kind or not beliefs.only_mentions(kind[1], item["snippet"]))
                and not (own and (beliefs.takes_back(claim, item["snippet"]) or beliefs.goes_further(claim, item["snippet"])))
                # Close in meaning is not the same.
                and not item.get("_near")
                and not _year_elsewhere(claim, item["snippet"])):
            confirming.append((scores["entailment"], item))
        elif (scores["contradiction"] >= LOOK_REFUTE and other["contradiction"] >= LOOK_REFUTE_SECOND
                and shared >= LOOK_REFUTE_WORDS):
            refuting.append((scores["contradiction"], item))
        elif (FEATURES["own_page_refute"] and item["_primary"] and scores["contradiction"] >= LOOK_OWN_REFUTE
                and other["contradiction"] >= LOOK_OWN_REFUTE_SECOND):
            own_refuting.append((scores["contradiction"], item))
    if own_refuting and not confirming and not refuting:
        leaning = [_same_number_style(row[1]["snippet"]) for row, scores in zip(rows, first) if scores["entailment"] >= LOOK_LEANING]
        if not any(scores["entailment"] >= LOOK_LEANING for scores in (_nli_batch(leaning, hypothesis) if leaning else [])):
            refuting = own_refuting
    if bool(confirming) == bool(refuting):
        return evidence
    _, best = max(confirming or refuting, key=lambda pair: pair[0])
    if best["snippet"].startswith(f"{best['_title']}: "):
        best["snippet"] = best["snippet"][len(best["_title"]) + 2:]
    # The first passages were weak or contradicted each other; the clear sentence replaces them where it decides.
    # Only Wikipedia pages give way (usually a namesake): a fact-checker's or a news report's verdict stays.
    kept = [item for item in evidence if item["url"] != best["url"] and (
        not _is_wikipedia(item) or max(item["_scores"]["entailment"], item["_scores"]["contradiction"]) < BLOCKING_STANCE)]
    return [best] + kept


# A "yes" from the Wikipedia model alone counts when it is nearly certain, or fairly certain on the subject's own page.
# Otherwise the other model must see at least a hint of it: a page about bats hunting birds does not say "Bats are birds".
SURE_SUPPORT, SURE_OWN_SUPPORT, SUPPORT_BACKING = 0.98, 0.9, 0.1


_A_MEASURE = re.compile(r"\b(?:heights?|high|tall|elevation|summit|lengths?|long|depths?|deep|widths?|wide|area|mass|weigh\w*|sea level)\b", re.I)
_A_PART = re.compile(r"\bof (?:its|the|their)\s+(?:(?:total|entire|whole|overall)\s+)?(?:length|height|depth|course)\b|\bnavigable\b", re.I)


def _only_figure(claim, sentence):
    """True if the claimed figure is the only one of its kind in the sentence ("72.5 m (238 ft)" is one)."""
    claimed = quantities.find_quantities(claim)
    stated = [one for one in quantities.find_quantities(sentence) if claimed and one.kind == claimed[0].kind]
    return bool(stated) and any(quantities.same_figure(claimed[0], one) for one in stated) and all(
        max(one.high, claimed[0].high) <= SAME_AMOUNT_FACTOR * min(one.low, claimed[0].low) for one in stated)


def _gives_the_figure(claim, item):
    """True if the subject's own article gives the claimed figure in a sentence without any other ("8,848.86 m").

    A list ("Lhotse, 8516 m; Nuptse, 7855 m; Changtse, 7580 m") gives the figures of other things, and so does "a type of
    moss grows at 6480 m"."""
    if not item.get("_primary") or not item["_scores"].get("_same_amount"):
        return False
    for sentence in _split_evidence_sentences(item["snippet"]) or [item["snippet"]]:
        if (_A_MEASURE.search(sentence) and quantities.compare(claim, sentence, item.get("_title", ""))
                and _only_figure(claim, sentence)):
            return True
    return False


def _without_unbacked_support(claim, evidence):
    if not FEATURES["backed_support"] or not WIKI_NLI_MODEL:
        return evidence
    # Sources that disagree count too: the subject's own article would then decide alone (_primary_override).
    if _primary_override(*_aggregate_stance([item["_scores"] for item in evidence]), evidence)[0] != "SUPPORTS":
        return evidence
    yes = [item for item in evidence if item["_scores"]["entailment"] >= BLOCKING_STANCE]
    # The same figure in the source ("8,848.86 m" for "8,849 metres") needs no second opinion.
    if any(_gives_the_figure(claim, item) or not _is_wikipedia(item) or item["_scores"]["entailment"] >= (SURE_OWN_SUPPORT if item.get("_primary") else SURE_SUPPORT)
           for item in yes):
        return evidence
    second = _nli_batch([_same_number_style(item["snippet"]) for item in yes], _same_number_style(claim))
    if any(scores["entailment"] >= SUPPORT_BACKING for scores in second):
        return evidence
    neutral, dropped = {"entailment": 0.0, "neutral": 1.0, "contradiction": 0.0}, {id(item) for item in yes}
    return [{**item, "stance": _passage_stance(neutral), "scores": dict(neutral), "_scores": dict(neutral)} if id(item) in dropped else item
            for item in evidence]


# Wikipedia keeps lists of common misconceptions in which every sentence is a correction ("Lightning can, and often does,
# strike the same place twice"). Most claims share too few words with any of them to be looked at.
_MYTH_LISTS = tuple(f"List of common misconceptions about {topic}" for topic in (
    "history", "the Middle Ages", "science, technology, and mathematics", "arts and culture", "language learning"))
_MYTH_PAGES = ("Flat Earth", "Vaccines and autism")     # articles of their own, whose opening denies the myth outright
_DENIES = re.compile(r"\b(?:disproven|conspiracy theor\w+|(?:does|do|did) not cause|no (?:credible )?link|debunked)\b", re.I)
_ABOUT_A_MYTH = re.compile(r"\b(?:myths?|paradox(?:es)?|misconceptions?|conspiracy|hoax(?:es)?|urban legends?|denial|pseudoscience)\b", re.I)
MYTH_WORDS, MYTH_SURE, MYTH_SENTENCES = 0.6, 0.95, 8


@lru_cache(maxsize=1)
def _corrections():
    """[(sentence, its words, (title, url))] from the lists of common misconceptions."""
    found = []
    for name in _MYTH_LISTS:
        page, sentences = _opening_sentences(name, 2000)
        for sentence in sentences[2:]:      # the first two explain the list itself
            words = {_stem(word) for word in _content_words(sentence)}
            if 3 <= len(words) <= 45:
                found.append((sentence, words, page))
    for name in _MYTH_PAGES:
        page, sentences = _opening_sentences(name, 40)
        found += [(sentence, {_stem(word) for word in _content_words(sentence)}, page) for sentence in sentences if _DENIES.search(sentence)]
    return found


def _silenced(item):
    """The same passage, no longer counted for or against the claim."""
    neutral = {"entailment": 0.0, "neutral": 1.0, "contradiction": 0.0}
    return {**item, "stance": _passage_stance(neutral), "scores": dict(neutral), "_scores": neutral}


MYTH_SAID = 0.9


def _told_as_a_myth(claim, evidence):
    """The sentence that calls the claim itself a myth, when both models read the myth as the claim, or None: "The
    ten-percent-of-the-brain myth states that humans generally use only one-tenth of their brains"."""
    if _ABOUT_A_MYTH.search(claim) or _NEGATED.search(claim):
        return None
    told = []
    for title in dict.fromkeys(item["_title"] for item in evidence if _is_wikipedia(item) and item.get("_title")):
        page, sentences = _opening_sentences(title, 400)
        told += [(said, sentence, page) for said, sentence in beliefs.myth_told(title, sentences)][:MYTH_SENTENCES] if page else []
    if not told:
        return None
    hypothesis, premises = _same_number_style(claim), [_same_number_style(said[0].upper() + said[1:] + ".") for said, _, _ in told]
    first, second = _scored_as({"source": "Wikipedia"}, _nli_batch, premises, hypothesis), _nli_batch(premises, hypothesis)
    level, (_, sentence, page) = max(((min(a["entailment"], b["entailment"]), row) for row, a, b in zip(told, first, second)), key=lambda found: found[0])
    return _fact_item(page, sentence, {"entailment": 0.01, "neutral": 0.02, "contradiction": 0.97}) if level >= MYTH_SAID else None


def _about_the_kind(claim, evidence):
    """For a claim about a kind of thing ("Spiders are insects"): a song, a film or a game called "Spider" is no evidence, nor
    is a sentence that only mentions insects. "Unlike insects, spiders ..." in its own article settles it."""
    if not FEATURES["myths"] or wikilocal.get() is None or _NEWS_MODE.get() or not beliefs.of_many(claim) or not _kind_of_thing(claim):
        return evidence
    kind = _claimed_class(claim)
    evidence = [_silenced(item) if _is_wikipedia(item) and max(item["_scores"]["entailment"], item["_scores"]["contradiction"]) >= BLOCKING_STANCE
                and (beliefs.named_work(item.get("_title") or "") or kind and item["_scores"]["entailment"] >= BLOCKING_STANCE
                     and beliefs.only_mentions(kind[1], item["snippet"])) else item for item in evidence]
    if kind:
        page, sentences = _kind_page(kind[0], 400)
        if page and (sentence := beliefs.denies_membership(*kind, sentences)):
            return [_fact_item(page, sentence, {"entailment": 0.01, "neutral": 0.02, "contradiction": 0.97})] + [
                _silenced(item) if item["_scores"]["entailment"] >= BLOCKING_STANCE else item for item in evidence]
    return evidence


def _opening_kind(claim):
    """The page of the kind of thing the claim opens with: "Penguin" for "Penguins live at the North Pole", or None."""
    match = beliefs._MANY.match(claim.strip()) if beliefs.of_many(claim) else None
    if not match:
        return None
    page, sentences = _kind_page(match["who"], 80)
    # Its own article writes it in small letters; "Rangers" and "Guardians" are names.
    small = re.compile(rf"\b{re.escape(_singular(match['who']))}")
    return page if page and sum(bool(small.search(sentence)) for sentence in sentences) >= 2 else None


# A sentence that settles the claim may share no word with it: "Dogs' vision is dichromatic" for "Dogs see only in black and
# white". Such a sentence may refute the claim, never confirm it.
MEANING_SENTENCES, MEANING_READ, MEANING_NEAR = 12, 400, 0.5


def _nearest_in_meaning(claim, page):
    """[(similarity, sentence)] of the article: those closest in meaning to the claim."""
    sentences = [one for one in _opening_sentences(page[0], MEANING_READ)[1] if len(one.split()) >= 4]
    found = sorted(zip(_similarities(claim, sentences), sentences), key=lambda row: row[0], reverse=True)[:MEANING_SENTENCES]
    return [(near, sentence) for near, sentence in found if near >= MEANING_NEAR]


def _claimed_class(claim):
    """("Spiders", "insects"), when the second word is itself a kind of thing with an article; "blind" is not."""
    kind = beliefs.membership(claim)
    return kind if kind and re.search(r"[^s]s$", claim.strip(" .!"), re.I) and _kind_page(kind[1])[0] else None


def _kind_page(name, count=1):
    """The article about a kind of thing: "Spiders" is titled "Spider"."""
    return next((found for one in dict.fromkeys((_singular(name), name)) if (found := _opening_sentences(one, count))[0]), (None, []))


def _known_myth(claim, evidence):
    """Popular myths, settled by Wikipedia's corrections of them. A page about a myth quotes it, which is no support."""
    if not FEATURES["myths"] or wikilocal.get() is None or _NEWS_MODE.get():
        return evidence
    if not _ABOUT_A_MYTH.search(claim):
        evidence = [_silenced(item) if _is_wikipedia(item) and _ABOUT_A_MYTH.search(item["source"])
                    and item["_scores"]["entailment"] >= BLOCKING_STANCE else item for item in evidence]
    if told := _told_as_a_myth(claim, evidence):
        return [told] + [_silenced(item) if item["_scores"]["entailment"] >= BLOCKING_STANCE else item for item in evidence]
    words = beliefs.telling({_stem(word) for word in _content_words(claim)})
    if len(words) < 2:
        return evidence
    # "Arizona is not a state" shares two words with a sentence about something else: a denial needs more in common.
    shared = max(4 if _NEGATED.search(claim) else 2, MYTH_WORDS * len(words))
    # A correction found only through other forms of the words must be about the same thing: "originating from the working
    # class, many were Indian" is not about Diwali.
    subject = next((_stem(word) for word in re.findall(r"[a-z0-9]+", claim.casefold()) if _stem(word) in words), "")
    # "The Indian National Congress was founded in India" is not about "West Indian ... National Front".
    name = re.match(r"(?:The\s+)?((?:[A-Z]\w{3,}\s+){2,}[A-Z]\w{3,})\b", claim) if FEATURES["namesakes"] else None
    called = {_stem(word) for word in name[1].casefold().split()} if name else set()
    rows = sorted(((common / len(words), -len(theirs), sentence, page) for sentence, theirs, page in _corrections()
                   if (common := beliefs.shared(words, theirs)) >= shared
                   and (len(words & theirs) >= shared or beliefs.shared({subject}, theirs)) and called <= theirs), key=lambda row: row[:2], reverse=True)[:MYTH_SENTENCES]
    if not rows:
        return evidence
    hypothesis, premises = _same_number_style(claim), [_same_number_style(row[2]) for row in rows]
    first = _scored_as({"source": "Wikipedia"}, _nli_batch, premises, hypothesis)
    second = _nli_batch(premises, hypothesis)
    # Only a "no" counts. The lists deny things, and may mention a myth while denying another one: "The Great Wall of China
    # is not the only human-made object visible from space or from the Moon".
    if any(min(a["entailment"], b["entailment"]) >= LOOK_LEANING for a, b in zip(first, second)):
        return evidence
    level, row, scores = max(((min(a["contradiction"], b["contradiction"]), row, a) for row, a, b in zip(rows, first, second)),
                             key=lambda found: (round(found[0], 2), -len(found[1][2])))
    if level < MYTH_SURE:
        return evidence
    return [_fact_item(row[3], row[2], dict(scores))] + [
        _silenced(item) if item["_scores"]["entailment"] >= BLOCKING_STANCE else item for item in evidence]


def _kind_of_thing(claim):
    """"Lemons are sweet", "The sky is green": about a kind of thing, not somebody or something with a name. Its own
    article writes it in small letters."""
    words = re.findall(r"[^\W\d_][\w'\u2019-]*", claim)
    if any(word[0].isupper() for word in words[1:]) or re.search(r"\b(?:1[5-9]|20)\d\d\b", claim):
        return False
    if words and words[0].casefold() in ("the", "a", "an", "all", "most", "every", "each", "some", "many"):
        words = words[1:]
    name = words[0].casefold() if words else ""
    for title in dict.fromkeys((name, name.removesuffix("s"), name.removesuffix("es"))):
        page, sentences = _opening_sentences(title, 80) if title else (None, [])
        if page and any(re.search(rf"\b{re.escape(_stem(name))}", sentence) for sentence in sentences):
            return True
    return False


def _without_odd_headlines(claim, evidence):
    """"Sky turns green in South Dakota" is about one evening, not about what the sky is like; and a fact-checker's
    headline names the false claim it debunks."""
    yes = [item for item in evidence if item["source"].startswith("News:") and item["_scores"]["entailment"] >= BLOCKING_STANCE]
    if not FEATURES["myths"] or not yes or _NEWS_MODE.get():
        return evidence
    general = _kind_of_thing(claim)
    return [_silenced(item) if any(item is one for one in yes) and (general or re.search(r"fact.?check", item["source"], re.I)) else item
            for item in evidence]


# Both models must read the sentence about someone else as a clear "no".
ONE_ANSWER_REFUTE, ONE_ANSWER_REFUTE_SECOND, ONE_ANSWER_SENTENCES = 0.9, 0.9, 12


def _opening_sentences(name, count=15):
    """((title, url), first sentences) of the article titled `name`, or (None, [])."""
    page = _page_titled(name)
    body = wikilocal.get().page(page[2]) if page else None
    return ((page[0], page[1]), _split_evidence_sentences(body[3])[:count]) if body else (None, [])


NUMBER_SEARCH_SECONDS = 4


def number_sentences(question, drafted="", every=False):
    """(what is asked, [(score, (title, url), sentence, value)]) for "How many bones are in the human body?": the sentences
    of Wikipedia that give that number and agree on it (every: also those that don't). (None, []) for other questions, or when nothing gives it."""
    asked, local = numbers_asked.parse(question), wikilocal.get()
    if not asked or not local or not asked.subject:
        return None, []
    words = lambda text: {_stem(word) for word in _content_words(text)} | {
        name.casefold() for name in re.findall(r"\b[A-Z]+\d+\b", text)}       # K2 is a name, however short

    def namesake(title):
        """"Eiffel Tower (Paris, Texas)", when the question doesn't mention Texas and the Eiffel Tower has its own article."""
        name, _, which = title.partition(" (")
        return bool(which) and not words(which) <= words(question) and _page_titled(name) is not None
    looked, pages, found, start = set(), [], [], time.monotonic()

    def read(results):
        nonlocal found
        for title, url, page_id in results:
            if page_id not in looked and not _DISAMBIGUATION.search(title) and not namesake(title):
                looked.add(page_id)
                pages.append(((title, url), title, _split_evidence_sentences((local.page(page_id) or ("",) * 4)[3])))
        found = numbers_asked.answers(asked, pages, words)

    queries = numbers_asked.queries(asked)
    # Articles titled like the subject first: at once, and the likeliest to say it.
    exact = [page for name in queries if (page := _page_titled(name))]
    if asked.kind == "count":
        exact = [*filter(None, map(_page_titled, local.about_things_of(asked.thing, asked.subject, 2))), *exact]
    read(exact)
    for query in queries:
        if len([one for one in found if one[0] >= 2.5]) >= 2 or time.monotonic() - start > NUMBER_SEARCH_SECONDS:
            break
        if min(map(local._doc_count, wikilocal.search_terms(query)), default=wikilocal.COMMON_TERM) < wikilocal.COMMON_TERM / 4:
            read(local.search(query, limit=5))       # only very common words ("football team") take many seconds
    return asked, found if every else numbers_asked.agreed(asked, found, drafted)


_LINKING = set("known called named used term considered regarded commonly also mainly many official officially".split())


def answer_sentences(question, drafted):
    """[(score, (title, url), sentence, None)] that say what an unconfirmed answer says: "The tiger is the national animal of
    Bangladesh and India" for "The national animal of India is the tiger." The question's own search opens the articles
    about India's symbols and tigers in India; the sentence is in "Bengal tiger"."""
    local = wikilocal.get()
    if not local or not drafted or drafted == question:
        return []
    words = lambda text: {_stem(word) for word in _content_words(text) - _LINKING}
    asked, said = words(question), words(drafted)
    answer = said - asked
    if not answer or not asked & said:
        return []
    names = [*_entity_mentions(drafted)[:3], " ".join(word for word in re.findall(r"[\w'-]+", drafted) if _stem(word.casefold()) in answer)]
    pages = [*filter(None, map(_page_titled, names)), *local.search(" ".join(
        word for word in re.findall(r"[\w'-]+", drafted) if _stem(word.casefold()) in said), limit=12)]
    found = []
    for title, url, page_id in dict.fromkeys(pages):
        if _DISAMBIGUATION.search(title):
            continue
        titled = words(title)
        for place, sentence in enumerate(_split_evidence_sentences((local.page(page_id) or ("",) * 4)[3])):
            here = words(sentence)
            if not answer <= here or len(said & here) < 0.8 * len(said):
                continue
            score = 2 * len(said & here) / len(said) + (0.5 if titled <= said else 0) + (0.3 if place < 6 else 0)
            found.append((score - 0.5 * min(len(sentence), 600) / 600, (title, url), sentence, None))
    return sorted(found, key=lambda one: -one[0])[:4]


_GIVEN = contextvars.ContextVar("given", default=(None, ()))     # number_sentences() for the question being answered


def _with_given(claim, evidence):
    """An answer to "How many ...?" is checked against the very sentences that give the number. A passage about
    something near it ("the two upper chambers of the heart") says nothing against "four chambers"."""
    asked, found = _GIVEN.get()
    if not found or asked and numbers_asked.says(asked, claim, found) is False:
        return evidence
    rows = found[:4]
    premises, hypothesis = [_same_number_style(row[2]) for row in rows], _same_number_style(claim)
    first = _scored_as({"source": "Wikipedia"}, _nli_batch, premises, hypothesis)
    second = _nli_batch(premises, hypothesis)
    good = [_fact_item(row[1], row[2], a) for row, a, b in zip(rows, first, second)
            if a["entailment"] >= LOOK_CONFIRM and b["entailment"] >= LOOK_CONFIRM_SECOND]
    if not good:
        return evidence
    for item in good[1:]:
        item["_primary"] = False
    quoted = {item["snippet"] for item in good}
    if not asked:       # not a number: what speaks against the answer still counts
        return good + [item for item in evidence if item["snippet"] not in quoted]
    against = lambda item: item["_scores"]["contradiction"] >= BLOCKING_STANCE and (
        _is_wikipedia(item) or item["source"].startswith(("News:", "GDELT:"))) and numbers_asked.says(asked, item["snippet"], found) is not False
    return good + [_silenced(item) if against(item) else item for item in evidence if item["snippet"] not in quoted]


def _fact_item(page, sentence, scores):
    title, url = page
    return {"source": title if title.startswith("Wikidata: ") else f"Wikipedia: {title}", "url": url, "snippet": sentence, "stance": _passage_stance(scores),
            "scores": {key: round(value, 4) for key, value in scores.items()}, "_scores": scores, "_primary": True,
            "_fresh": False, "_title": title}


def _compared(claim, evidence):
    """"K2 is taller than Mount Everest", settled by the ranks in the two articles ("the second-highest mountain on
    Earth"). The model reads such a sentence as a yes, so the other Wikipedia passages step back."""
    asked, pair = oneanswer.comparison(claim), oneanswer.orbit(claim)
    if not asked and not pair:
        return evidence
    if pair:        # "The Sun revolves around the Earth": the article on Earth says "Earth orbits the Sun"
        pages = [_opening_sentences(name, 400) for name in pair]
        said = [(page, sentence, agrees) for page, sentences in pages if page
                for agrees, (one, other) in ((True, pair), (False, pair[::-1]))
                if (sentence := oneanswer.orbit_stated(one, other, sentences))]
        if len({agrees for _, _, agrees in said}) != 1:
            return evidence
        page, sentence, agrees = said[0]
    else:
        (page_a, lead_a), (page_b, lead_b) = _opening_sentences(asked.a), _opening_sentences(asked.b)
        found = oneanswer.compare(asked, lead_a, lead_b) if page_a and page_b else None
        if not found:
            return evidence
        more, sentence, side = found
        page, agrees = page_a if side == "a" else page_b, more == asked.a_is_more
    item = _fact_item(page, sentence,
                      {"entailment": 0.97 if agrees else 0.01, "neutral": 0.02, "contradiction": 0.01 if agrees else 0.97})
    neutral = {"entailment": 0.0, "neutral": 1.0, "contradiction": 0.0}
    others = [{**old, "stance": _passage_stance(neutral), "scores": dict(neutral), "_scores": dict(neutral), "_primary": False}
              if _is_wikipedia(old) and old["stance"] != item["stance"] else old for old in evidence if old["snippet"] != sentence]
    return [item] + others


def _titled_right(claim, evidence):
    """"The Sahara is the largest desert in the world": the models take "the largest hot desert" for a yes, though the
    same article calls it the third-largest desert overall."""
    evidence = [_silenced(item) if item["_scores"]["entailment"] >= BLOCKING_STANCE and titles.limited(claim, item["snippet"])
                else item for item in evidence]
    if wikilocal.get() is None or _NEWS_MODE.get() or not (told := _title_told(claim)):
        return evidence
    page, sentence, agrees = told
    item = _fact_item(page, sentence, {"entailment": 0.97 if agrees else 0.01, "neutral": 0.02, "contradiction": 0.01 if agrees else 0.97})
    against = "contradiction" if agrees else "entailment"
    return [item] + [_silenced(old) if old["_scores"][against] >= BLOCKING_STANCE and (_is_wikipedia(old) or not agrees) else old
                     for old in evidence if old["snippet"] != sentence]


HOLDER_SECONDS = 2


@lru_cache(maxsize=256)
def _title_told(claim):
    """((title, url), sentence, does it agree?) when an article plainly gives the claim's title to its own subject ("It is
    the world's largest island"), gives the subject a lower place, or another article holds the title. Else None."""
    asked = titles.title(claim)
    names = titles.subjects(claim) or ([asked.who] if asked else [])
    page, sentences = next((found for name in names if (found := _opening_sentences(name, 400))[0]), (None, []))
    if not page:
        return None
    if asked and (sentence := titles.stated(asked, page[0], sentences)):
        return page, sentence, True
    if sentence := titles.lower_place(claim, sentences[:12]):
        return page, sentence, False
    if asked and (sentence := titles.lost(asked, sentences)):
        return page, sentence, False
    if not asked or asked.thing in ("city", "town"):     # the largest by area or by people? Another city's page can't say
        return None
    holders, start = {}, time.monotonic()
    for title, url, page_id in wikilocal.get().with_title(asked.top, asked.thing, 250):
        if time.monotonic() - start > HOLDER_SECONDS:
            return None         # one holder found in half of the pages may not be the only one
        body = wikilocal.get().page(page_id)
        lead = _split_evidence_sentences(body[3][:6000])[:12] if body else []
        if sentence := titles.stated(asked, re.sub(r"\s*\(.*\)$", "", title), lead):
            holders[title] = (url, sentence)
    # Only one can be the largest. Two holders mean two ways of measuring, and "Pacific" may be the Pacific Ocean itself.
    if len(holders) != 1:
        return None
    (title, (url, sentence)), = holders.items()
    own, other = titles._words(page[0]) - {asked.thing}, titles._words(title) - {asked.thing}
    return None if own & other else ((title, url), sentence, False)


def _one_answer(claim, evidence):
    """"Vincent van Gogh painted the Mona Lisa": his article is silent, the painting's names the painter."""
    if (not FEATURES["one_answer"] or wikilocal.get() is None or _NEWS_MODE.get()
            or (_TIME_SENSITIVE.search(claim) and not oneanswer.settled_long_ago(claim))):
        return evidence
    evidence = _compared(claim, evidence)
    asked = oneanswer.question(claim)
    if not asked or _aggregate_stance([item["_scores"] for item in evidence])[0] in ("SUPPORTS", "REFUTES"):
        return evidence
    rows, seen = [], set()
    for name in asked.objects + _titles_in_claim(asked.objects[0]):
        page, sentences = _opening_sentences(name, 400)
        if not page or page[0] in seen or oneanswer.names(page[0], asked.subject):
            continue
        seen.add(page[0])
        if oneanswer.credits_subject(asked, sentences):
            return evidence
        rows += [(page, sentence) for sentence in sentences if oneanswer.gives_it_to_another(asked, sentence)][:ONE_ANSWER_SENTENCES]
    if not rows:
        return evidence
    hypothesis, premises = _same_number_style(claim), [_same_number_style(sentence) for _, sentence in rows]
    first = _scored_as({"source": "Wikipedia"}, _nli_batch, premises, hypothesis)
    second = _nli_batch(premises, hypothesis)
    if any(a["entailment"] >= LOOK_LEANING and b["entailment"] >= LOOK_LEANING for a, b in zip(first, second)):
        return evidence
    clear = [(a["contradiction"] + b["contradiction"], row, a) for row, a, b in zip(rows, first, second)
             if (a["contradiction"] >= ONE_ANSWER_REFUTE and b["contradiction"] >= ONE_ANSWER_REFUTE_SECOND)
             or (a["contradiction"] >= ONE_ANSWER_REFUTE and oneanswer.lost_the_final(asked, row[1]))]
    if not clear:
        return evidence
    _, (page, sentence), scores = max(clear, key=lambda found: found[0])
    return [_fact_item(page, sentence, dict(scores))] + [item for item in evidence if item["url"] != page[1]]


_SIZE = re.compile(r"^(?P<subject>.+?)\s+(?:is|are|was|stands|measures)\s+(?P<about>(?:about|around|approximately|roughly|nearly|almost)\s+)?"
                   r"\d[\d,.]*\s*[a-z]+\s+(?:high|tall|long|deep|wide)[.!]*$", re.I)
MEASURE_SENTENCES = 15      # the opening of the article, where its main measurements stand


def _measured(claim, evidence):
    """"K2 is 7,200 metres high": the opening of its article says "at 8611 metres above sea level"."""
    match = _SIZE.match(claim) if FEATURES["counts"] and wikilocal.get() is not None and not _NEWS_MODE.get() else None
    claimed = quantities.find_quantities(claim) if match else []
    if len(claimed) != 1 or claimed[0].kind != "length":
        return evidence
    page, sentences = _opening_sentences(re.sub(r"^the\s+", "", match["subject"], flags=re.I), 2000)
    rows = [(place, sentence, stated) for place, sentence in enumerate(sentences) if _A_MEASURE.search(sentence) and not _A_PART.search(sentence)
            and (stated := [one for one in quantities.find_quantities(sentence) if one.kind == "length"])]
    apart = quantities.ABOUT_FACTOR if match["about"] else SAME_AMOUNT_FACTOR
    # The claimed figure anywhere in the article, other than in a list of several things, is a reason to doubt a "no".
    near = any(max(one.high, claimed[0].high) <= apart * min(one.low, claimed[0].low)
               for _, _, stated in rows if len(stated) < 3 for one in stated)
    named = _stem(match["subject"].split()[-1].casefold())
    shown = {sentence: sentence if named in sentence.casefold() else f"{page[0]}: {sentence}" for _, sentence, _ in rows}
    judge = lambda premises, hypotheses: list(zip(
        _scored_as({"source": "Wikipedia"}, _nli_batch, premises, hypotheses), _nli_batch(premises, hypotheses)))
    quiet = lambda items, side: [_silenced(item) if item["_scores"][side] >= BLOCKING_STANCE else item for item in items]
    # "Big Ben is 96 metres tall" is asked as "Big Ben is 316 ft tall": the models cannot convert or round.
    # Further down, "they managed to reach 7,200 metres" is common, so only a sentence on the whole size counts there.
    whole = re.compile(rf"\b(?:total|overall|full)\s+(?:length|height|depth)\b|\b(?:length|height|depth|elevation)\s+of\s+(?:the\s+)?"
                       rf"{re.escape(re.sub('^the ', '', match['subject'], flags=re.I))}\b", re.I)
    same = [(sentence, one) for place, sentence, stated in rows
            if len(stated) < 3 and (place < MEASURE_SENTENCES or whole.search(sentence))    # three depths: three basins of a lake
            for one in stated if quantities.same_figure(claimed[0], one)][:4]
    doubted = False
    for sentence, one in same:
        first, second = judge([shown[sentence]], claim[:claimed[0].start] + one.text + claim[claimed[0].end:])[0]
        if min(first["entailment"], second["entailment"]) >= COUNT_CONFIRM:
            return [_fact_item(page, shown[sentence], dict(first))] + quiet(
                [item for item in evidence if item["url"] != page[1]], "contradiction")
        doubted = doubted or first["entailment"] >= COUNT_REFUTE
    if doubted:     # one model reads the claimed figure in the article: no reason left to call the claim false
        return quiet(evidence, "contradiction")
    rows = [row for row in rows if row[0] < MEASURE_SENTENCES]
    if near or not rows:
        return evidence
    judged = judge([_same_number_style(shown[sentence]) for _, sentence, _ in rows], _same_number_style(claim))
    no = [(sentence, first) for (_, sentence, _), (first, second) in zip(rows, judged)
          if min(first["contradiction"], second["contradiction"]) >= COUNT_REFUTE]
    if not no:
        return evidence
    return [_fact_item(page, shown[no[0][0]], dict(no[0][1]))] + quiet([item for item in evidence if item["url"] != page[1]], "entailment")


COUNT_CONFIRM, COUNT_REFUTE, COUNT_SENTENCES = 0.8, 0.9, 12


def _counted(claim, evidence):
    """"The United States has 28 states": its article says "consisting of 50 states"."""
    asked = counts.counted(claim) if FEATURES["counts"] and wikilocal.get() is not None and not _NEWS_MODE.get() else None
    so_far = _aggregate_stance([item["_scores"] for item in evidence])[0]
    if not asked or _TIME_SENSITIVE.search(claim) or so_far == "REFUTES":
        return evidence
    rows, seen = [], set()
    names = counts.article_names(asked)
    if not asked.event:
        # "Human skeleton" for the bones of the human body; not "Ecuadorian hermit crab" for the legs of crabs
        own = _stem(asked.subject.split()[0].casefold())
        names += wikilocal.get().about_things_of(asked.noun, asked.subject) + [
            title for title, _, _ in wikilocal.get().search(f"{asked.noun} {asked.subject}", 4)
            if _stem(title.split()[0].casefold()) == own]
    for name in names:
        page, sentences = _opening_sentences(name, 2000)
        if not page or page[0] in seen:
            continue
        seen.add(page[0])
        found = [(page, sentence, given) for sentence in sentences if (given := counts.numbers_given(asked, sentence))]
        rows += sorted(found, key=lambda row: not any(counts.fits(asked, n) for n in row[2]))[:COUNT_SENTENCES]
    if not rows:
        return evidence
    shown = [sentence if re.search(rf"\b{re.escape(_stem(asked.subject.split()[-1].casefold()))}", sentence, re.I) else f"{page[0]}: {sentence}"
             for page, sentence, _ in rows]
    hypothesis, premises = _same_number_style(claim), [_same_number_style(text) for text in shown]
    first = _scored_as({"source": "Wikipedia"}, _nli_batch, premises, hypothesis)
    second = _nli_batch(premises, hypothesis)
    judged = [(page, text, a, min(a["entailment"], b["entailment"]), min(a["contradiction"], b["contradiction"]),
               any(counts.fits(asked, n) for n in given)) for (page, _, given), text, a, b in zip(rows, shown, first, second)]
    # Quote the plainest of the deciding sentences: one that names the subject itself, and a short one.
    plainest = lambda row: (not row[1].startswith(f"{row[0][0]}: "), -len(row[1]))
    yes = [row for row in judged if row[5] and row[3] >= COUNT_CONFIRM]
    no = [row for row in judged if not row[5] and row[4] >= COUNT_REFUTE]
    # "thirteen players and two umpires are on the field" does not outvote two sentences on "teams of eleven players".
    # The claimed number standing anywhere for the same thing ("the 48 contiguous states") is a reason to doubt a "no".
    if so_far == "SUPPORTS":
        # "The 48 contiguous states" seemed to confirm 48 states, but the articles say "50 states" more often. Several
        # different numbers ("two rear arms", "six arms") are partial counts and prove nothing.
        rival = max((sum(given == other for (_, _, given), row in zip(rows, judged) if row[4] >= COUNT_REFUTE)
                     for _, _, other in rows if not any(counts.fits(asked, n) for n in other)), default=0)
        if rival < 2 or rival <= sum(row[5] for row in judged):
            return evidence
        return [_silenced(item) if item["_scores"]["entailment"] >= BLOCKING_STANCE else item for item in evidence]
    if len(yes) < len(no) if yes else (not no or any(row[5] or row[3] >= LOOK_LEANING for row in judged)):
        return evidence
    page, text, scores = max(yes or no, key=plainest)[:3]
    return [_fact_item(page, text, dict(scores))] + [item for item in evidence if item["url"] != page[1]]


def _web_subjects(claim):
    subjects = [_wikipedia_subject(claim, _TOPIC.get())]
    for mention in _entity_mentions(claim):
        if mention.casefold() not in {item.casefold() for item in subjects if item}:
            subjects.append(mention)
    return [item for item in subjects if item][:2]


def _decided_by_subject_article(evidence):
    """True if a strong passage comes from the claim's own subject article."""
    return any(
        item.get("_primary") and max(item["_scores"]["entailment"], item["_scores"]["contradiction"]) >= STRONG_STANCE
        for item in evidence
    )


def _with_web_evidence(claim, evidence):
    """Add live evidence when Wikipedia is undecided, decided only by unrelated-looking
    articles, or the claim may have changed since (leaders, populations, "current" ...)."""
    time_sensitive = bool(_TIME_SENSITIVE.search(claim))
    if not WEB_SEARCH:
        return evidence, False
    label, _ = _aggregate_stance([item["_scores"] for item in evidence]) if evidence else ("NOT ENOUGH INFO", 0)
    if label in ("SUPPORTS", "REFUTES") and not time_sensitive and _decided_by_subject_article(evidence):
        return evidence, False
    try:
        # Wikidata holds standing facts (capitals, leaders, birth dates), not today's news,
        # so news-link statements skip it and only search news.
        subjects = [] if _NEWS_MODE.get() else _web_subjects(claim)
        extra, failed = websearch.evidence(
            claim, claim, subjects, _best_page_passage, _EXCLUDE_SITE.get()
        )
        extra = [item for item in _without_own_site(extra) if _headline_overlap(claim, item) is not False]
        extra = [item for item in (_matching_measures(claim, item) for item in extra) if item]
    except Exception:  # noqa: BLE001 - the web step is optional
        logger.exception("Web evidence failed")
        return evidence, True
    added = [_limit_fact_refutation(claim, _limit_headline_refutation(claim, item)) for item in _score_passages(claim, extra)]
    return _article_over_headline(claim, evidence + added), failed


def _citizenship(claim, evidence):
    """"Elon Musk is a European citizen": the record lists South Africa, Canada and the United States."""
    asked = citizenship.claimed(claim) if FEATURES["citizenship"] and WEB_SEARCH and not _NEWS_MODE.get() else None
    label = _aggregate_stance([item["_scores"] for item in evidence])[0] if evidence else "NOT ENOUGH INFO"
    if not asked or (asked.plain and label in ("SUPPORTS", "REFUTES")):
        return evidence
    try:
        found = websearch.citizenships(asked.subject)
    except Exception:  # noqa: BLE001 - live records are optional
        logger.warning("Citizenship record unavailable", exc_info=True)
        return evidence
    if not found or not citizenship.same_person(asked.subject, found[0]):
        return evidence
    name, url, held = found
    answer = citizenship.judge(asked, held)
    if not answer:
        return evidence
    if answer.holds == asked.denied:    # the record shows no such citizenship: does the person's article hint at one?
        page, sentences = _opening_sentences(name, 2000) if wikilocal.get() is not None else (None, [])
        if (asked.plain and not page) or citizenship.doubt(asked, sentences):
            return evidence
    said = f"{name} {answer.because}."
    scores = {"entailment": 0.97 if answer.holds else 0.01, "neutral": 0.02, "contradiction": 0.01 if answer.holds else 0.97}
    against = "contradiction" if answer.holds else "entailment"
    others = [_silenced(item) if item["_scores"][against] >= BLOCKING_STANCE else item for item in evidence if item["url"] != url]
    return [{"source": f"Wikidata: {name}", "url": url, "snippet": said, "stance": _passage_stance(scores), "scores": dict(scores),
             "_scores": scores, "_primary": True, "_fresh": True, "_title": name}] + others


def country_people(name, year=None):
    """(newest population as a figures.Figure, area in square kilometres, Wikidata's record), or None.
    year: the figure of that year, if there is one."""
    try:
        record = websearch.country_figures(name)
    except Exception:  # noqa: BLE001 - live records are optional
        logger.warning("Population record unavailable", exc_info=True)
        return None
    if not record or citizenship._NAMES.get(citizenship._plain(record["label"])) != name:
        return None
    pages, the = [], figures._the(name)
    if wikilocal.get() is not None:
        for title in (name, f"Demographics of {the}"):
            page, sentences = _opening_sentences(title, 3000)
            if page:
                pages.append((f"Wikipedia: {page[0]}", page[1], sentences))
    written = figures.populations(name, pages)
    found = figures.newest(record["populations"], written)
    if not found:
        return None
    if year and year < found.year:
        then = figures.newest([one for one in record["populations"] if one[1] <= year], [one for one in written if one.year <= year])
        found = then if then and then.year == year else found
    elif found.year < date.today().year:
        try:        # an encyclopedia is a year behind the newest report
            found = figures.in_headlines(name, websearch.news_headlines(
                f"{name} population {date.today().year} {'billion' if found.value >= 1e9 else 'million'}", limit=10), found) or found
        except Exception:  # noqa: BLE001 - live news is optional
            logger.warning("Population headlines unavailable", exc_info=True)
    if not found.sentence:
        found = found._replace(source=f"Wikidata: {record['label']}", url=record["url"],
                               sentence=f"The population of {the} is {found.text} (as of {found.year}).")
    return found, record["area"], record


def _first_in_the_world(claim, evidence):
    """"India is the most populous country in Asia": its own article says "the world's most populous", which settles it."""
    top = figures.top_of_continent(claim) if FEATURES["figures"] else None
    if not top:
        return evidence
    name, wider, continent = top
    found = []
    for item in evidence:
        if item["source"] in (f"Wikipedia: {name}", f"Wikipedia: Demographics of {figures._the(name)}") and item["_scores"]["entailment"] < 0.9:
            scores = _scored_as(item, _nli_scores, item["snippet"], wider)
            if scores["entailment"] >= 0.8:
                scores = {**scores, "_because": f"{_source_name(item['source'])} says this for the whole world, so it is also true for {continent}."}
                item = {**item, "stance": _passage_stance(scores), "_scores": scores,
                        "scores": {key: round(value, 4) for key, value in scores.items() if not key.startswith("_")}}
        found.append(item)
    return found


def _country_figures(claim, evidence):
    """"India has 450 people per square kilometre": worked out from its newest population and its area. A passage that
    gives only a total does not confirm a rate, however sure the model is."""
    if not FEATURES["figures"]:
        return evidence
    if figures.is_rate(claim):
        number = quantities.find_quantities(claim)
        states = lambda text: any(quantities.same_figure(one, other) for one in number for other in quantities.find_quantities(text)) or (
            bool(figures.numbers(claim) & figures.numbers(text)))
        evidence = [_silenced(item) if item["_scores"]["entailment"] >= BLOCKING_STANCE and not states(item["snippet"]) else item for item in evidence]
    said = figures.claimed(claim) if WEB_SEARCH and not _NEWS_MODE.get() else None
    known = country_people(said.country, said.year) if said else None
    if not known or (said.kind == "density" and not known[1]):
        return evidence
    figure, area, record = known
    holds = figures.judge(said, figure, area)
    # An older total ("1,326,093,247 as of July 2020") is no evidence once a newer one is known.
    evidence = [item for item in evidence if item["url"] != record["url"] and item["snippet"] != figure.sentence]
    if holds is None:
        return evidence
    scores = {"entailment": 0.97 if holds else 0.01, "neutral": 0.02, "contradiction": 0.01 if holds else 0.97}
    if said.kind == "density":
        scores["_because"], scores["_worked_out"] = figures.worked_out(said.country, figure, area), True
    elif not holds:
        scores["_because"] = f"{_source_name(figure.source)} gives {figure.text} for {figure.year}."
    against = "contradiction" if holds else "entailment"
    shown = [(figure.source, figure.url, figure.sentence)]
    if said.kind == "density":
        shown.append((f"Wikidata: {record['label']}", record["url"], f"The area of {figures._the(said.country)} is {area:,.0f} square kilometres."))
    items = [{"source": source, "url": url, "snippet": text, "stance": _passage_stance(scores), "_scores": scores, "_primary": place == 0,
              "scores": {key: value for key, value in scores.items() if not key.startswith("_")}, "_fresh": True, "_title": said.country}
             for place, (source, url, text) in enumerate(shown)]
    return items + [_silenced(item) if item["_scores"][against] >= BLOCKING_STANCE else item for item in evidence]


def _recorded_size(kind, title):
    try:
        return websearch.sizes(title, measures.RECORDS[kind], measures.RECORD_UNITS) if WEB_SEARCH else ("", [])
    except Exception:  # noqa: BLE001 - the article alone can be clear enough
        logger.warning("Size record unavailable")
        return "", []


def size_remark(question, answer):
    """"Sources differ: Wikidata gives 6,650 kilometres." when the answer to a question about a size says something else."""
    asked = measures.asked(question)
    page = next(filter(None, (_page_titled(name) for name, _ in measures.names(asked.subject))), None) if asked else None
    return measures.differs(answer, _recorded_size(asked.kind, page[0])[1]) if page else ("", 1)


@lru_cache(maxsize=256)
def _size_of(question, _bucket):
    """(statement, (title, url), sentence, metres) for "How tall is the Eiffel Tower in feet?": what the tower's own article says, where
    the record agrees. Not a copy of it in Texas, not its height in 1889. None when that isn't clear."""
    asked, local = measures.asked(question), wikilocal.get()
    if not asked or not local:
        return None
    for name, place in measures.names(asked.subject):
        page = _page_titled(name) or _page_titled(measures.FULL_NAMES.get(asked.kind, "{}").format(name))
        if not page and WEB_SEARCH:     # "qutub minar" is another name of an article
            try:
                page = _page_titled(websearch.article_of(name))
            except Exception:  # noqa: BLE001 - live records are optional
                logger.warning("No record of another name")
        if not page:
            continue
        title, url, page_id = page
        sentences = _split_evidence_sentences((local.page(page_id) or ("",) * 4)[3])
        if place and not {word.casefold() for word in _content_words(place)} <= {
                word.casefold() for sentence in sentences[:12] for word in re.findall(r"\w+", sentence)}:
            continue        # "the Eiffel Tower in Texas" is another tower
        source, recorded = _recorded_size(asked.kind, title)
        stated = measures.given(asked.kind, title, sentences)
        found = measures.best(stated, recorded)
        # The record alone counts only where the article's opening gives no other size.
        if not found and not any(opening for _, _, opening in stated) and (found := measures.on_record(asked.kind, title, recorded)):
            url, source = source, "Wikidata: " + title
        else:
            source = title
        if found:
            opening = " ".join(sentences[:2])
            named = len(re.findall(rf"\b{re.escape(title)}\b", opening, re.I))
            with_the = len(re.findall(rf"\bthe\s+{re.escape(title)}\b", opening, re.I))
            the = with_the * 2 > named or bool(re.search(rf"\bthe\s+{re.escape(title)}\b", question, re.I))
            many = bool(re.search(rf"\b{re.escape(title)}\b[^.]{{0,60}}?\bare\b", opening, re.I)) and title.endswith("s")
            many = many or bool(re.search(r"\b(?:towers|pyramids|mountains|islands|caves|gardens)$", title, re.I))
            return measures.statement(asked.kind, title, found, the, many), (source, url), found.sentence, found.metres
    return None


def size_of(question):
    return _size_of(question, websearch._time_bucket())


def figure_reply(question, drafted=""):
    """"India had a population of about 1.464 billion in 2025." for a question about a country's people, or "".
    drafted: the language model's guess, which shows what "its population" is about. Its number is not used."""
    if not FEATURES["figures"] or not WEB_SEARCH:
        return ""
    year = figures.year_asked(question)
    said = figures.claimed(drafted) if re.search(r"populat|densit|people", question, re.I) else None
    wanted = figures.asked(question) or (said and (said.kind, said.country))
    known = country_people(wanted[1], year) if wanted else None
    if known and year and (year < known[0].year or (year > known[0].year and year > date.today().year)):
        return ""       # nothing for that year, or a year still to come
    return figures.reply(*wanted, known[0], known[1]) if known and (wanted[0] == "population" or known[1]) else ""


# Wikidata measures and the words a claim uses for each: "1,642 metres deep" is a depth,
# so "The elevation of Lake Baikal is 456 metres" must not be compared with it.
_MEASURE_WORDS = {
    "population": r"population|people|inhabitants|residents|populous|lives?\b|living",
    "elevation": r"elevation|altitude|above sea level",
    "height": r"height|tall|high\b|higher|highest",
    "area": r"\barea|square|sq\b|km2|km²|acres|hectares|largest|smallest|big",
}
_MEASURE_SENTENCE = re.compile(r"^The (population|elevation|height|area) of\b")


def _matching_measures(claim, item):
    """Drop Wikidata measures the claim is not about; None if nothing is left."""
    if not item.get("source", "").startswith("Wikidata:"):
        return item
    kept = []
    for sentence in re.split(r"(?<=\.)\s+", item.get("snippet", "")):
        if " was founded or created on " in sentence and _events(claim) & {"build", "launch"}:
            continue   # the Eiffel Tower: begun in 1887, built by 1889
        measure = _MEASURE_SENTENCE.match(sentence)
        if measure and not re.search(_MEASURE_WORDS[measure.group(1)], claim, re.I):
            continue
        kept.append(sentence)
    if not kept:
        return None
    return {**item, "snippet": " ".join(kept)}


HEADLINE_RELEVANT = 0.34   # share of the claim's key words a news headline must mention
HEADLINE_REFUTES = 0.5     # a headline may only contradict a claim it closely matches


def _headline_overlap(claim, item):
    """For short news headlines: the share of the claim's key words they mention.

    Returns None for other evidence and False for headlines about a different story.
    """
    if not item.get("source", "").startswith(("News:", "GDELT:")):
        return None
    ours = _content_words(claim)
    if not ours:
        return False   # nothing to compare: a headline can't be evidence for it
    shared = ours & _content_words(item.get("snippet", ""))
    overlap = len(shared) / len(ours)
    return overlap if len(shared) >= 2 and overlap >= HEADLINE_RELEVANT else False


def _mentions_every_name(claim, headline):
    """ "These planets are 1,000 times bigger than Earth" says nothing about "The Sun is larger than the
    Earth": it never mentions the Sun. One word of each name is enough ("Modi" for "Narendra Modi")."""
    written = {_stem(word) for word in re.findall(r"[^\W_]+", _expand_abbreviations(headline).casefold())}
    for name in _entity_mentions(_expand_abbreviations(claim)):
        # Job titles are not names: "Prime Minister" may be left out of a headline.
        parts = {_stem(word) for word in re.findall(r"[^\W_]+", name.casefold())
                 if word not in _GENERIC_NAME_WORDS and word not in ("prime", "president")}
        if parts and not parts & written:
            return False
    return True


_ASKED = re.compile(r"^(?!\W*(?:how|why|what|when|where|who|which)\b)[^?.:]{8,}\?", re.I)


def _limit_headline_refutation(claim, item):
    """A headline about a related but different story must not mark a claim false, and nor may
    one that only words the same news differently."""
    overlap = _headline_overlap(claim, item)
    if overlap is None:
        return item
    item = _paraphrase_is_not_refutation(claim, item)
    if item["stance"] == "SUPPORTS" and _ASKED.match(item["snippet"]):
        # "The moon is made of cheese? Ridiculous!" repeats the claim to question it.
        scores = {**item["_scores"], "entailment": BLOCKING_STANCE - 0.01}
        return {**item, "_scores": scores, "stance": _passage_stance(scores),
                "scores": {key: round(value, 4) for key, value in scores.items() if not key.startswith("_")}}
    if item["stance"] != "REFUTES" or (overlap and overlap >= HEADLINE_REFUTES
                                       and _mentions_every_name(claim, item["snippet"])):
        return item
    scores = {**item["_scores"], "contradiction": min(item["_scores"]["contradiction"], STRONG_STANCE - 0.01)}
    return {**item, "_scores": scores, "stance": _passage_stance(scores),
            "scores": {key: round(value, 4) for key, value in scores.items() if not key.startswith("_")}}


def _with_scores(item, **changed):
    scores = {**item["_scores"], **changed}
    return {**item, "_scores": scores, "stance": _passage_stance(scores),
            "scores": {key: round(value, 4) for key, value in scores.items() if not key.startswith("_")}}


_PLACE_CLAIM = re.compile(r"\b(?:is|are|was|were|lies|stands)\s+(?:located\s+|situated\s+)?(?:in|on|at|from)\b", re.I)


def _limit_fact_refutation(claim, item):
    """"An official language of FIFA is English" does not deny "Germany won the 2014 FIFA World Cup". Wikidata's
    facts may contradict only a claim about the same property ("capital", "born"), or about where something is."""
    if item["stance"] != "REFUTES" or not item["source"].startswith("Wikidata:") or _PLACE_CLAIM.search(claim) or (
            _TIME_SENSITIVE.search(claim)):   # offices have many names: "head of government" is the prime minister
        return item
    names = {_stem(word.casefold()) for word in re.findall(r"[^\W\d_]+", claim) if word[0].isupper()}
    names |= {_stem(word) for word in re.findall(r"[^\W_]+", item["source"].split(": ", 1)[1].casefold())}
    ours = {_stem(word) for word in _content_words(claim)} - names
    if ours & {_stem(word) for word in _content_words(item["snippet"])}:
        return item
    return _with_scores(item, contradiction=BLOCKING_STANCE - 0.01)


ARTICLE_SETTLES = 0.9
_LONG_SETTLED = re.compile(r"\b(?:first|second|third|fourth|fifth|former|1\d{3}|20[01]\d)\b", re.I)   # "the first president"


def _article_over_headline(claim, evidence):
    """A few words of a headline ("Why Nehru preferred Rajaji as India's first President") must not cancel an
    article that plainly confirms the claim. Not for things that change, where news is newer than the article."""
    if _NEWS_MODE.get() or (_TIME_SENSITIVE.search(claim) and not _LONG_SETTLED.search(claim)):
        return evidence
    headline = [item["source"].startswith(("News:", "GDELT:")) for item in evidence]
    if not any(not short and item["_scores"]["entailment"] >= ARTICLE_SETTLES for item, short in zip(evidence, headline)) or any(
            not short and item["_scores"]["contradiction"] >= BLOCKING_STANCE for item, short in zip(evidence, headline)):
        return evidence
    return [_with_scores(item, contradiction=BLOCKING_STANCE - 0.01)
            if short and item["_scores"]["contradiction"] >= BLOCKING_STANCE else item
            for item, short in zip(evidence, headline)]


def _paraphrase_is_not_refutation(claim, item):
    """Two short headlines often look contradictory to the model when one only adds detail
    ("Centre to send two teams ... on Siang river project" vs "Government to send teams ...
    on Siang dam project"). A real contradiction holds both ways: read from our claim, their
    headline is contradicted too. One that holds in one direction only is not a dispute."""
    if item["_scores"]["contradiction"] < BLOCKING_STANCE:
        return item
    backward = _nli_scores(_same_number_style(claim), _same_number_style(item["snippet"]))
    if backward["contradiction"] >= BLOCKING_STANCE:
        return item
    scores = {**item["_scores"], "contradiction": min(item["_scores"]["contradiction"], BLOCKING_STANCE - 0.01)}
    return {**item, "_scores": scores, "stance": _passage_stance(scores),
            "scores": {key: round(value, 4) for key, value in scores.items() if not key.startswith("_")},
            "note": "Worded differently, not a contradiction: this headline reports the same news."}


NEWS_TOPIC_OVERLAP = 0.3   # news mode: share of the claim's key words a background source must share


def _key_names(text):
    """Names, acronyms and numbers in a claim: India, US, Goyal, 500 ..."""
    names = set()
    for word in re.findall(r"\b(?:[A-Z][A-Za-z]+|[A-Z]{2,}|\d[\d,.]*)", text or ""):
        word = word.rstrip(".,").casefold()
        if word and word not in _NON_ENTITY_WORDS and word not in _QUERY_STOPWORDS:
            names.add(word)
    return names


# Words that go with place names; sharing them doesn't put a page on the same story.
_PLACE_WORDS = {"county", "city", "town", "village", "district", "state", "province", "region", "country",
                "north", "south", "east", "west", "northern", "southern", "eastern", "western", "one", "two"}


def _about_story(claim, item):
    """News mode: is this background source (an encyclopedia article, a Wikidata fact) about
    the claim's own story, or only about a word in it ("Dairy" for a trade-deal story)?"""
    names = _key_names(claim)
    text = f"{item.get('_title', '')} {item.get('snippet', '')}"
    words = set(re.findall(r"[a-z0-9]+", text.casefold()))
    shared_names = {name for name in names if all(part in words for part in re.findall(r"[a-z0-9]+", name))}
    ours = _content_words(claim)
    theirs = _content_words(text)
    overlap = len(ours & theirs) / len(ours) if ours else 0.0
    # Being about the same place isn't enough: "In one North Carolina county, a dog is helping
    # out" shares only the place with an article on a cinema in a North Carolina county.
    name_words = {part for name in names for part in re.findall(r"[a-z0-9]+", name)}
    subject_words = ours - name_words - _PLACE_WORDS
    if subject_words and not _stems(" ".join(subject_words)) & _stems(text):
        return False
    return bool(names) and len(shared_names) >= min(2, len(names)) and overlap >= NEWS_TOPIC_OVERLAP


def _story_gate(claim, evidence):
    """In news mode, sources that are not about this story stay visible as background but
    cannot mark the claim true or false. News outlets' headlines have their own relevance rule."""
    if not _NEWS_MODE.get():
        return evidence
    gated = []
    cap = BLOCKING_STANCE - 0.01
    for item in evidence:
        if item.get("_gated") or item.get("source", "").startswith(("News:", "GDELT:")):
            gated.append(item)
            continue
        about = _about_story(claim, item)
        if about and item["_scores"]["contradiction"] < BLOCKING_STANCE:
            gated.append(item)
            continue
        if about:
            # An encyclopedia written before the event can confirm background facts but can't
            # disprove the news itself ("Sinha was elected to the Lok Sabha" is not a contradiction
            # of "Sinha nominated five members on Tuesday"). Refuting news is for other outlets
            # and fact-checkers.
            scores = {**item["_scores"], "contradiction": cap}
            note = "Background only: an encyclopedia can't disprove a news event that happened after it was written."
        else:
            scores = {**item["_scores"], "entailment": min(item["_scores"]["entailment"], cap),
                      "contradiction": min(item["_scores"]["contradiction"], cap)}
            note = "Background only: this source is not about this news story."
        gated.append({
            **item, "_scores": scores, "_gated": True, "stance": _passage_stance(scores), "_primary": False,
            "scores": {key: round(value, 4) for key, value in scores.items() if not key.startswith("_")},
            "note": note,
        })
    return gated


_HELD_OFFICE = re.compile(
    r"\b(?:was|were|served\s+as|used\s+to\s+be|became)\s+(?:once\s+)?(?:the\s+|an?\s+)?(?:\w+\s+){0,2}?(?:chief\s+minister|prime\s+minister|minister|"
    r"president|governor|mayor|chancellor|ceo|chairman|chairperson|captain|coach|king|queen|leader)\b(?!.*\b(?:now|currently|today|still)\b)", re.I)


def _fresh_override(claim, label, confidence, evidence):
    """Live sources outrank Wikipedia for things that change (leaders, populations) and when
    Wikipedia's strong passages come only from articles about something else."""
    if label != "CONFLICTING":
        return label, confidence
    if not _TIME_SENSITIVE.search(claim) and _decided_by_subject_article(evidence):
        return label, confidence
    if _HELD_OFFICE.search(claim):
        # Who leads Delhi today doesn't say who led it before.
        past = [item["_scores"] for item in evidence if not (item.get("_fresh") and item["stance"] == "REFUTES")]
        return _aggregate_stance(past) if past else (label, confidence)
    fresh = [item["_scores"] for item in evidence if item.get("_fresh")]
    if not fresh:
        return label, confidence
    fresh_label, fresh_confidence = _aggregate_stance(fresh)
    if fresh_label in ("SUPPORTS", "REFUTES"):
        return fresh_label, fresh_confidence
    return label, confidence


def verify_with_evidence(claim, passages):
    """Label a claim against given passages instead of retrieved ones (evaluate.py).

    passages: list of {"snippet": str, "title": str (optional)}.
    """
    claim = normalize_claim(claim)
    retrieved = [
        {"source": "given", "url": "", "snippet": item["snippet"], "_title": item.get("title", "")}
        for item in passages if item.get("snippet", "").strip()
    ]
    evidence = _score_passages(claim, retrieved)
    if not evidence:
        return "NOT ENOUGH INFO", 0.0
    label, confidence = _aggregate_stance([item["_scores"] for item in evidence])
    return _primary_override(label, confidence, evidence)


# "X is the best / number one / can beat any university in India": a claim about rank.
_BOAST = re.compile(
    r"\b(?:the\s+)?(?:best(?![- ](?:known|selling|seller|of\b))|greatest|finest|number\s*(?:one|1)\b|no\.?\s*1\b|#\s*1\b"
    r"|first[- ]ranked|highest[- ]ranked|top[- ]ranked)"
    r"|\b(?:can\s+)?(?:beat|beats|outperforms?|surpass(?:es)?|better\s+than)\s+(?:any|all|every)\b"
    r"|\bunbeatable\b|\bunmatched\b|\bsecond\s+to\s+none\b", re.I)
_TOP_N = re.compile(r"\b(?:among\s+the\s+|in\s+the\s+)?top\s+(\d{1,3}|ten|five|three|twenty|fifty|hundred)\b", re.I)
_WORD_NUMBERS = {"three": 3, "five": 5, "ten": 10, "twenty": 20, "fifty": 50, "hundred": 100}
_BOAST_SCOPE = re.compile(r"\b(?:in|of)\s+(?:the\s+)?(world|[A-Z][\w.-]+(?:\s+[A-Z][\w.-]+){0,2})", re.U)
_RANK_IN_SENTENCE = re.compile(
    r"\b(\d{1,4})(?:st|nd|rd|th)\s+(?:position|place|rank)"
    r"|\brank(?:ed|s|ing)?\s+(?:at\s+|as\s+)?(?:#|no\.?\s*|number\s+)?(\d{1,4})(?:st|nd|rd|th)?\b(?!\s*(?:%|per))"
    r"|\bposition\s+(?:of\s+)?(\d{1,4})\b"
    r"|\b(\d{1,4})(?:st|nd|rd|th)\b(?=[^.]{0,40}\brank)"
    r"|\b(\d{2,4})\s*[\u2013-]\s*\d{2,4}\b(?=[^.]{0,40}\brank)", re.I)
_RANK_WORD = re.compile(r"\brank|\bposition\b|\bplaced\b", re.I)
_SCOPE_ALIASES = {"india": ("india", "indian", "nirf", "national"), "world": ("world", "global", "international")}
RANKING_REFUTES = 0.97
UNRANKED_BOAST = 10 ** 6


def _boast_limit(claim):
    """For a claim about being the best: the rank it claims (1, or N for "top N"), else 0."""
    if re.search(r"\bone\s+of\s+the\s+(?:best|greatest|finest|top|leading)\b", claim, re.I):
        return UNRANKED_BOAST    # "one of the best": no single rank can disprove it
    top = _TOP_N.search(claim)
    if top:
        value = top.group(1).casefold()
        return int(value) if value.isdigit() else _WORD_NUMBERS[value]
    return 1 if _BOAST.search(claim) else 0


def _boast_scope(claim):
    """"in India" -> "India", "in the world" -> "world", else "" (any ranking counts)."""
    for match in _BOAST_SCOPE.finditer(claim):
        if _BOAST.search(claim[:match.start()]) or _TOP_N.search(claim[:match.start()]):
            return match.group(1).rstrip(".-")
    return ""


def _sentence_rank(sentence):
    """The best (lowest) rank a ranking sentence states, or None."""
    if not _RANK_WORD.search(sentence):
        return None
    ranks = [int(g) for match in _RANK_IN_SENTENCE.finditer(sentence) for g in match.groups() if g]
    ranks = [rank for rank in ranks if 0 < rank < 1900]   # not years
    return min(ranks) if ranks else None


def _ranking_evidence(claim, limit):
    """A ranking sentence from the subject's own article showing it ranks below what the
    claim says ("70th position within India" for "can beat any university in India"),
    as an evidence item, or None."""
    subject = _wikipedia_subject(claim, _TOPIC.get())
    if not subject:
        return None
    try:
        pages = _wikipedia_pages(claim, subject, subject)
        if not pages or not _title_matches_subject(pages[0][0], subject):
            return None
        extracts = _cached_wikipedia_page_extracts((pages[0][2],))
    except (httpx.HTTPError, ValueError, KeyError) as error:
        logger.warning("Ranking lookup failed (%s)", type(error).__name__)
        return None
    if not extracts:
        return None
    _, title, url, text = extracts[0]
    scope = _boast_scope(claim)
    aliases = _SCOPE_ALIASES.get(scope.casefold(), (scope.casefold(),)) if scope else ()
    found = []
    for sentence in _split_evidence_sentences(text.replace("\n", ". ")):
        rank = _sentence_rank(sentence)
        if rank is None or rank <= limit:
            continue
        if aliases and not any(_mentions_term(sentence, alias) for alias in aliases):
            continue
        found.append((rank, sentence.strip()))
    if not found:
        return None
    rank, sentence = min(found)
    scores = {"entailment": 0.0, "neutral": 1 - RANKING_REFUTES, "contradiction": RANKING_REFUTES,
              "_ranking": (rank, scope)}
    return {
        "source": f"Wikipedia: {title}",
        "url": url,
        "snippet": sentence,
        "stance": "REFUTES",
        "scores": {"entailment": 0.0, "neutral": round(1 - RANKING_REFUTES, 4), "contradiction": RANKING_REFUTES},
        "note": f"The source ranks it {_ordinal(rank)}, not {'first' if limit == 1 else f'in the top {limit}'}.",
        "_scores": scores,
        "_primary": True,
        "_fresh": False,
        "_title": title,
    }


def _ordinal(number):
    suffix = "th" if 10 <= number % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")
    return f"{number}{suffix}"


def _boast_reason(limit, scope):
    where = f" in {'the world' if scope.casefold() == 'world' else scope}" if scope else ""
    claim = ("being the best" if limit == 1 else "being one of the best" if limit == UNRANKED_BOAST
             else f"being in the top {limit}")
    return (f"This is a claim about {claim}{where}. We found no ranking or record that backs it up, "
            "so treat it as an unproven boast.")


def _check_claim(claim):
    normalized_claim = normalize_claim(claim)
    retrieval_result = _retrieve_evidence(normalized_claim)
    source_error = getattr(retrieval_result, "source_error", False)
    retrieved = list(retrieval_result)
    reason, entity_news = _reportedness_check(claim, normalized_claim, retrieved)
    known_urls = {item["url"] for item in retrieved}
    for title, url, source, published in entity_news:
        if url not in known_urls:
            retrieved.append({
                "source": source,
                "url": url,
                "snippet": title,
                "_published": published,
            })
            known_urls.add(url)

    retrieved = _without_own_site(retrieved)
    evidence = _story_gate(normalized_claim, _score_passages(normalized_claim, retrieved))
    evidence = _measured(normalized_claim, _counted(normalized_claim, _one_answer(normalized_claim, _without_unbacked_support(
        normalized_claim, _known_myth(normalized_claim, _second_look(normalized_claim, _about_the_kind(normalized_claim, evidence)))))))
    evidence, web_failed = _with_web_evidence(normalized_claim, evidence)
    evidence = _titled_right(normalized_claim, evidence)
    evidence = _with_given(normalized_claim, _first_in_the_world(normalized_claim, evidence))
    evidence = _own_article_says(normalized_claim, _holds_office(normalized_claim, evidence))
    evidence = _how_long(normalized_claim, _any_of_that_name(normalized_claim, evidence))
    evidence = _country_figures(normalized_claim, _citizenship(normalized_claim, _without_odd_headlines(normalized_claim, evidence)))
    evidence = _story_gate(normalized_claim, evidence)
    source_error = source_error or (web_failed and not evidence)
    boast = _boast_limit(normalized_claim) if FEATURES["ranking_check"] else 0
    ranking = _ranking_evidence(normalized_claim, boast) if boast else None
    if ranking:
        for item in evidence:
            item["_primary"] = False
        evidence = [ranking] + evidence

    def unconfirmed():
        evidence_status, evidence_reason = _evidence_status(
            "NOT ENOUGH INFO", evidence, source_error
        )
        return {
            "_evidence": evidence,
            "_source_error": source_error,
            "claim": claim,
            "normalized_claim": normalized_claim,
            "label": "UNCONFIRMED",
            "confidence": 0.0,
            "reason": reason,
            "evidence_status": evidence_status,
            "evidence": _public_evidence(evidence),
            **({"evidence_reason": evidence_reason} if evidence_reason else {}),
        }

    # "No credible reports" decides claims our sources cannot, and breaking-news claims (below).
    if not evidence:
        if boast:
            reason = _boast_reason(boast, _boast_scope(normalized_claim))
            return {**unconfirmed(), "kind": "boast"}
        if reason:
            return unconfirmed()
        evidence_status, evidence_reason = _evidence_status(
            "NOT ENOUGH INFO", evidence, source_error
        )
        return {
            "_evidence": evidence,
            "_source_error": source_error,
            "claim": claim,
            "normalized_claim": normalized_claim,
            "label": "NOT ENOUGH INFO",
            "confidence": 0.0,
            "evidence_status": evidence_status,
            "evidence_reason": evidence_reason,
            "evidence": [],
        }

    label, confidence = _aggregate_stance([item["_scores"] for item in evidence])
    # Live facts first (for things that change), then the subject's own article.
    label, confidence = _fresh_override(normalized_claim, label, confidence, evidence)
    label, confidence = _primary_override(label, confidence, evidence)
    if boast and label not in ("SUPPORTS", "REFUTES"):
        reason = _boast_reason(boast, _boast_scope(normalized_claim))
        return {**unconfirmed(), "kind": "boast"}
    # Breaking news needs this week's reports: an encyclopedia confirming an older, similar
    # event ("an earthquake hit Kolkata" in 1934) must not confirm it. Past-tense history
    # ("Gandhi was assassinated") keeps its verdict, and so does a refuted claim.
    if reason and (label == "NOT ENOUGH INFO" or (label != "REFUTES" and _is_breaking(claim))):
        return unconfirmed()
    if (label == "SUPPORTS" and _is_breaking(claim) and _extraordinary_events(claim)
            and not any(item["source"].startswith(("News:", "GDELT:")) and item["_scores"]["entailment"] >= 0.6
                        for item in evidence)):
        # Only a news report can confirm breaking news; Wikipedia describes older events.
        label, confidence = "NOT ENOUGH INFO", 0.0
    elif label == "SUPPORTS" and _is_breaking(claim) and _extraordinary_events(claim):
        # Quote the news report that confirms it, not an older event in an encyclopedia.
        news = [item for item in evidence if item["source"].startswith(("News:", "GDELT:"))]
        best = max(news, key=lambda item: item["_scores"]["entailment"])
        for item in evidence:
            item["_primary"] = item is best
    evidence_status, _ = _evidence_status(label, evidence, source_error)
    # Strongest passages first so the deciding evidence is visible at the top.
    order = {"SUPPORTS": "entailment", "REFUTES": "contradiction"}.get(label)
    if order:
        evidence.sort(key=lambda item: -item["_scores"][order])
    elif label == "CONFLICTING":
        evidence.sort(key=lambda item: -max(
            item["_scores"]["entailment"], item["_scores"]["contradiction"]
        ))
    return {
        "_evidence": evidence,
        "_source_error": source_error,
        "claim": claim,
        "normalized_claim": normalized_claim,
        "label": label,
        "confidence": round(confidence, 4),
        "evidence_status": evidence_status,
        "evidence": _public_evidence(evidence),
        **({"kind": "boast"} if boast else {}),
    }


def _quote(text, limit=260):
    """Shorten text at a word boundary for display."""
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0].rstrip(",;:") + "\u2026"


def _source_name(source):
    """"Wikipedia: Plate tectonics" -> "Wikipedia (Plate tectonics)"."""
    name, _, detail = source.partition(": ")
    return f"{name} ({detail})" if detail else source


def _key_sentence(claim, item, amount_text=None, stance=None):
    """The one sentence of a passage that decided this claim, for the quote shown to users.

    A figure the verdict rests on picks its sentence. Otherwise each sentence is scored with the
    NLI model and the one that most strongly supports (or refutes) the claim is quoted, so a
    passage judged as a whole never shows an unrelated sentence from it as the reason.
    """
    sentences = _split_evidence_sentences(item["snippet"]) or [item["snippet"]]
    if amount_text:
        for sentence in sentences:
            if amount_text in sentence:
                return sentence

    def overlap(sentence):
        return _keyword_overlap_score(claim, sentence, item.get("_title", ""))

    if len(sentences) > 1 and stance in ("SUPPORTS", "REFUTES"):
        key = "entailment" if stance == "SUPPORTS" else "contradiction"
        try:
            scored = [
                (_nli_scores(_same_number_style(sentence), _same_number_style(claim))[key], overlap(sentence), sentence)
                for sentence in sentences
            ]
            best = max(scored, key=lambda row: (row[0], row[1]))
            if best[0] >= BLOCKING_STANCE:
                return best[2]
        except Exception:  # the quote is cosmetic: never fail a check over it
            logger.warning("Could not score quote sentences", exc_info=True)
    return max(sentences, key=overlap)


RARE_WORD = 50       # articles


def why_unproven(claim, evidence, question=""):
    """{"why", and the closest sentence found} for a claim, or a question, that the evidence did not settle.
    evidence: the items as shown, with "source", "url" and "snippet"."""
    text = question or claim
    asked = re.sub(r"^\W*(?:(?:who|whom|whose|what|which|when|where|why|how)\b(?:\s+(?:is|are|was|were|do|does|did|has|have|had))?\s*)", "",
                   question, flags=re.I).rstrip("?!. ")
    subject = _question_subject(question, asked) or _wikipedia_subject(claim, _TOPIC.get())
    subject = re.sub(r"\s*\([^)]*\)$", "", subject)
    page, others = name_meant(subject)
    # The page "Ambani" is only about the surname: it is not the person's article.
    page = page or (_page_titled(subject) if subject and not others else None)
    read = list(dict.fromkeys(item["source"] for item in evidence if ": List of" not in item["source"]))
    if not page and not others:
        # Pages about something else say nothing about a name that none of them uses.
        shown = {_stem(word) for item in evidence for word in _content_words(f"{item['source']} {item['snippet']}")}
        unknown = [word for word in re.findall(r"[^\W\d_]{3,}", subject or asked or claim) if {_stem(w) for w in _content_words(word)} - shown]
        if not subject:         # typed in small letters: only a word hardly any article has is a name we don't know
            unknown = [word for word in unknown if wikilocal.get() and wikilocal.get()._doc_count(word) < RARE_WORD]
        if unknown:
            subject, read, evidence = subject or unknown[0], [], []
    article, missing = page[0] if page and question else "", []       # question_passages has read it
    if page and any(item["source"] == f"Wikipedia: {page[0]}" for item in evidence):
        article = page[0]
        full = wikilocal.get().page(page[2])
        said = {_stem(word) for word in _content_words(f"{article} {full[3]}")} if full else set()
        named = {_stem(word) for word in _content_words(subject)}
        # Only what the whole article never says, as far as its words show.
        missing = [word for word in dict.fromkeys(re.findall(r"[^\W_]+(?:-[^\W_]+)*", claim))
                   if len(word) > 3 and word not in reasons.MONTHS and {_stem(w) for w in _content_words(word)} - said - named] if full else []
    scores = [item.get("_scores") or item.get("scores") or {} for item in evidence]
    yes, no = (max((score.get(key, 0) for score in scores), default=0) for key in ("entailment", "contradiction"))
    leaning = "" if question or max(yes, no) < 0.5 or min(yes, no) >= 0.3 else "true" if yes > no else "false"
    local = wikilocal.get()
    told = {"why": reasons.unproven(text, subject, others if not page else (), article, missing, read, leaning,
                                    local.snapshot if local else "", bool(question))}
    words = {_stem(word) for word in _content_words(asked or claim)} - {_stem(word) for word in _content_words(" ".join([subject, *read]))}
    near = [(len(words & {_stem(word) for word in _content_words(sentence)}), item["source"] == f"Wikipedia: {article}", -number, item, sentence)
            for number, item in enumerate(evidence) for sentence in _split_evidence_sentences(item["snippet"])]
    if near and (best := max(near, key=lambda row: row[:3]))[0]:
        told.update(quote=_quote(best[4]), source=_source_name(best[3]["source"]), url=best[3]["url"], closest=True)
    return told


def _explain(claim, label, evidence, source_error, reason=None):
    """A short plain-English reason for one claim's verdict, with the source sentence."""
    stance = {"SUPPORTS": "SUPPORTS", "REFUTES": "REFUTES"}.get(label)
    matching = [item for item in evidence if item["stance"] == stance] if stance else []
    # Quote the subject's own article when it agrees with the verdict; it is the clearest source.
    deciding = next((item for item in matching if item.get("_primary")), matching[0] if matching else None)
    if deciding is None:
        if label == "CONFLICTING":
            why = "Trusted sources disagree about this, so treat it with caution."
        elif label == "UNCONFIRMED":
            why = ("No trusted news outlet has reported this in the past week, so treat it as unconfirmed."
                   if reason in (None, "no credible reports found") else reason)
        elif not evidence and source_error:
            why = "We couldn't reach our sources for this statement. Please try again in a minute."
        else:
            try:
                return {"result": "unclear", **why_unproven(claim, evidence)}
            except Exception:  # the reason is an extra: never fail a check over it
                logger.warning("Could not say why a claim stayed open", exc_info=True)
                why = "We couldn't find a trusted source that confirms or denies this."
        return {"result": "unclear", "why": why}
    scores = deciding["_scores"]
    source = _source_name(deciding["source"])
    amount = scores.get("_amount")
    quote = scores.get("_quote") or _scored_as(deciding, _key_sentence, claim, deciding,
                       amount[0] if amount else scores.get("_same_amount"), label)
    if scores.get("_because"):
        why = scores["_because"]
    elif label == "SUPPORTS":
        why = f"{source} confirms this."
    elif amount:
        why = f"Wrong amount: {source} says \u201c{amount[0]}\u201d, not \u201c{amount[1]}\u201d."
    elif scores.get("_direction_reversed"):
        why = f"It is the other way round. {source} says the opposite."
    elif scores.get("_ranking"):
        rank, scope = scores["_ranking"]
        where = f" in {'the world' if scope.casefold() == 'world' else scope}" if scope else ""
        why = f"Not true: {source} ranks it {_ordinal(rank)}{where}, so it is not the best."
    else:
        why = f"{source} says something different."
    return {
        "result": "true" if label == "SUPPORTS" else "false",
        "why": why,
        "quote": _quote(quote),
        "source": source,
        "url": deciding["url"],
        **({"worked_out": True} if scores.get("_worked_out") else {}),
    }


@contextmanager
def without_judge():
    token = _JUDGE_ALLOWED.set(False)
    try:
        yield
    finally:
        _JUDGE_ALLOWED.reset(token)


def _closest_lines(claim, item=None, page=None):
    """The opening of this Wikipedia article and its sentences closest in meaning to the claim, from anywhere in it."""
    local = wikilocal.get()
    page = page or (_page_titled(item["source"].removeprefix("Wikipedia: ")) if local else None)
    text = local.page(page[2]) if page else None
    if not text:
        return []
    sentences = [one for one in _split_evidence_sentences(text[3][:60000]) if 4 <= len(one.split()) <= 60][:400]
    opening, rest = " ".join(sentences[:2]), sentences
    if item is None:        # with the name in front, "He is ranked third" is about him
        rest = sentences[2:]
    named = [f"{page[0]}: {one}" for one in rest] if item is None else rest
    near = sorted(zip(_similarities(claim, named), rest), reverse=True)[:6]
    return [line for line in [opening, *(sentence for _, sentence in near if sentence not in opening)] if line]


LINE_BACKING = 0.5      # how clearly the evidence checker must read the same line the same way


def _own_article_line(claim, searched, evidence):
    """(label, {answer: chance}, passage, quote) from the article about the claim's subject, read from start to end: the found
    passages are often its opening, and the answer stands further down. Both models must read one and the same line that way.
    Without that the judge guesses: "Ed and Lorraine Warren were priests", from a line calling them church members."""
    pages = _second_look_pages(searched, evidence)[:1]
    lines = _closest_lines(searched, page=pages[0]) if pages and judge.available() else []
    if not lines:
        return None
    title, url = pages[0][:2]
    chances = judge.look_again(claim, title, lines)
    answer = max(judge.LABELS, key=chances.get) if chances else None
    if not chances or chances[answer] < judge.CONFIDENT:
        return None
    # "No Way Out was released in 1997": an album of that name says nothing about the film.
    if answer == "false" and title.endswith(")") and title.casefold() not in claim.casefold():
        return None
    score = "entailment" if answer == "true" else "contradiction"
    read = _nli_batch([f"{title}: {line}" for line in lines], searched)      # the standard model: a second opinion, not our own one
    backed = sorted((row for row in zip(lines, read) if row[1][score] >= LINE_BACKING), key=lambda row: -row[1][score])
    line = judge.proving_line(claim, title, [row[0] for row in backed], answer)
    if line is None:
        return None
    return judge.LABELS[answer], chances, _fact_item((title, url), line, dict(dict(backed)[line])), line


def _judged(result):
    """An undecided claim, read once more by our fine-tuned judge (judge.py). It sees only the evidence already found."""
    claim = result["claim"]      # in the writer's words: the search form may have filled in the wrong name
    if (result["label"] != "NOT ENOUGH INFO" or not FEATURES["judge"] or not _JUDGE_ALLOWED.get()
            or _NEWS_MODE.get() or judge.todays_news(claim) or _is_breaking(claim) and _extraordinary_events(claim)):
        return result      # today's news: an encyclopedia can't settle it
    evidence = result["_evidence"]
    found = judge.read(claim, evidence, _split_evidence_sentences)
    if not found:
        found = _own_article_line(claim, result.get("normalized_claim") or claim, evidence) if FEATURES["own_article"] else None
        return _as_judged(result, evidence, *found) if found else result
    label, chances, deciding, quote = found
    if label == "REFUTES" and FEATURES["look_again"]:
        lines = _closest_lines(claim, deciding)
        again = judge.look_again(claim, deciding["source"].removeprefix("Wikipedia: "), lines)
        if again and again["true"] >= again["false"]:       # the article itself leans the other way
            if again["true"] < judge.CONFIDENT:
                return result
            label, chances, quote = "SUPPORTS", again, judge.clearest_line(claim, deciding["source"].removeprefix("Wikipedia: "), lines)
            evidence = [item for item in evidence if item is not deciding]
            deciding = {**deciding, "snippet": quote}
    return _as_judged(result, evidence, label, chances, deciding, quote)


def _as_judged(result, evidence, label, chances, deciding, quote):
    """The result with this answer, and the passage it rests on shown first."""
    source = _source_name(deciding["source"])
    because = (f"From what {source} says, this appears to be true." if label == "SUPPORTS"
               else f"From what {source} says, this appears to be false.")
    read = {"entailment": chances["true"], "neutral": chances["unknown"], "contradiction": chances["false"]}
    shown = {**deciding, "stance": label, "scores": {key: round(value, 4) for key, value in read.items()}, "_primary": True,
             "_scores": {**deciding["_scores"], **read, "_because": because, "_quote": quote}}
    evidence = [shown] + [{**item, "_primary": False} for item in evidence if item is not deciding]
    return {**result, "_evidence": evidence, "evidence": _public_evidence(evidence), "label": label,
            "confidence": round(max(chances.values()), 4), "evidence_status": _evidence_status(label, evidence, False)[0],
            "decided_by": "judge"}


def _verify_claim(claim):
    result = _judged(_check_claim(claim))
    evidence = result.pop("_evidence")
    source_error = result.pop("_source_error")
    result["explanation"] = _explain(
        result.get("normalized_claim") or claim, result["label"], evidence, source_error,
        result.get("reason"),
    )
    return result


_PLAIN_ANSWERS = {
    "Mostly supported": ("real", "Likely REAL", "The main facts in this text match trusted sources."),
    "Mostly refuted": ("fake", "Likely FAKE", "Trusted sources contradict what this text says."),
    "Mixed": ("mixed", "Partly FALSE", "Some of this is true, but some of it is wrong."),
    "Partly unproven": ("mixed", "Partly UNPROVEN",
                        "Some details are true, but its main boast isn't backed by any ranking or record."),
    "Not enough evidence": (
        "unclear", "Can't tell",
        "We couldn't find enough evidence to say whether this is real or fake.",
    ),
}


def _plain_count(number, word):
    return f"{number} {word}" if number else ""


def _plain_answer(claims, overall):
    """The simple answer shown first: real / fake / partly false / can't tell, and why."""
    tone, answer, summary = _PLAIN_ANSWERS[overall]
    counts = _claim_counts(claims)
    unclear = counts["total"] - counts["supported"] - counts["refuted"]
    parts = [
        _plain_count(counts["supported"], "true"),
        _plain_count(counts["refuted"], "false"),
        _plain_count(unclear, "unclear"),
    ]
    parts = [part for part in parts if part]
    statements = "statement" if counts["total"] == 1 else "statements"
    breakdown = (
        f"We checked {counts['total']} {statements}: " + ", ".join(parts) + "."
        if counts["total"] else "We could not find any checkable statements in this text."
    )
    if overall == "Not enough evidence" and claims:
        # Say why, not only that we can't tell.
        open_ones = [why for claim in claims if (why := (claim.get("explanation") or {}).get("why"))
                     and claim["explanation"].get("result") == "unclear"]
        if len(claims) == 1 and open_ones:
            summary = open_ones[0]
        elif open_ones:
            summary = f"We couldn't prove {len(open_ones)} of the {len(claims)} statements. For the first one: {open_ones[0]}"
    return {"tone": tone, "answer": answer, "summary": summary, "breakdown": breakdown}


def _claim_counts(claims):
    labels = [item["label"] for item in claims]
    return {
        "total": len(labels),
        "supported": labels.count("SUPPORTS"),
        "refuted": labels.count("REFUTES"),
        "conflicting": labels.count("CONFLICTING"),
        "not_enough_info": len(labels)
        - labels.count("SUPPORTS")
        - labels.count("REFUTES")
        - labels.count("CONFLICTING"),
    }


def _overall_verdict(claims):
    counts = _claim_counts(claims)
    total, supports, refutes = counts["total"], counts["supported"], counts["refuted"]
    unproven_boast = any(item.get("kind") == "boast" and item["label"] != "SUPPORTS" for item in claims)
    if total and supports >= 0.6 * total and not refutes and not unproven_boast:
        return "Mostly supported"
    if supports and unproven_boast and not refutes:
        return "Partly unproven"
    # Stricter fake-news rule: any claim proven false, with nothing supported,
    # marks the text as likely fake.
    if refutes and not supports:
        return "Mostly refuted"
    if supports and refutes:
        return "Mixed"
    return "Not enough evidence"


def _verdict_summary(claims):
    counts = _claim_counts(claims)
    total = counts["total"]
    if not total:
        return "No factual claims found"
    noun = "claim" if total == 1 else "claims"
    parts = [f"{counts['supported']} of {total} {noun} supported"]
    if counts["refuted"]:
        parts.append(f"{counts['refuted']} refuted")
    if counts["conflicting"]:
        parts.append(f"{counts['conflicting']} conflicting")
    if counts["not_enough_info"]:
        parts.append(f"{counts['not_enough_info']} without enough evidence")
    return ", ".join(parts)


def _legacy_fact_checks(claims):
    checks = []
    for claim in claims:
        if not FACTCHECK_KEY:
            break
        try:
            checks.extend(
                {
                    "claim": checked_claim,
                    "publisher": publisher,
                    "rating": rating,
                    "url": url,
                }
                for checked_claim, publisher, rating, url, _ in _cached_fact_checks(claim)
            )
        except (httpx.HTTPError, ValueError, KeyError) as error:
            logger.warning("Google Fact Check retrieval failed (%s)", type(error).__name__)
    return checks


def _style_scores(text, segments, indices):
    """Experimental writing-style risk: (style_risk, {segment index: score})."""
    scores = {}
    if len(text.split()) < MIN_STYLE_WORDS:
        return None, scores
    if len(indices) > 1:
        # One batched call for the whole text and each sentence.
        probs = _fake_probs([text] + [segments[i].strip() for i in indices])
        full_score, sentence_scores = probs[0], probs[1:]
        scores = dict(zip(indices, sentence_scores))
        return 0.6 * full_score + 0.4 * sum(scores.values()) / len(scores), scores
    full_score = _fake_probs([text])[0]
    if indices:
        scores[indices[0]] = full_score
    return full_score, scores


def headline_check(headline, body):
    """Does an article's own text back up its headline? (clickbait / misleading headlines)

    Returns {"result": "matches" | "contradicts" | "unclear", "quote": str, "scores": {...}}
    or None when there is no headline or body.
    """
    headline = re.sub(r"\s+", " ", headline or "").strip()
    if not headline or not body:
        return None
    _, premise = _best_page_passage(headline, "", body)
    if not premise:
        return {"result": "unclear", "quote": "", "scores": {}}
    scores = _nli_scores(premise, headline)
    if scores["entailment"] >= STRONG_STANCE and scores["contradiction"] < BLOCKING_STANCE:
        result = "matches"
    elif scores["contradiction"] >= STRONG_STANCE and scores["entailment"] < BLOCKING_STANCE:
        result = "contradicts"
    else:
        result = "unclear"
    return {
        "result": result,
        "quote": _quote(premise),
        "scores": {key: round(value, 4) for key, value in scores.items()},
    }


def _verify_with_topic(claim, topic, exclude_site="", context=(), given=(None, ()), may_judge=True):
    judge_token = _JUDGE_ALLOWED.set(may_judge)
    given_token = _GIVEN.set(given)
    token = _TOPIC.set(topic)
    context_token = _CONTEXT.set(tuple(context))
    site_token = _EXCLUDE_SITE.set(exclude_site)
    news_token = _NEWS_MODE.set(bool(exclude_site))   # claims from a news link
    try:
        return _verify_claim(claim)
    finally:
        _JUDGE_ALLOWED.reset(judge_token)
        _GIVEN.reset(given_token)
        _NEWS_MODE.reset(news_token)
        _EXCLUDE_SITE.reset(site_token)
        _CONTEXT.reset(context_token)
        _TOPIC.reset(token)


CROSS_CHECK_LIMIT = 18   # other outlets' headlines compared with the article's
SAME_STORY = 0.5         # entailment from another outlet's headline to ours


def _content_words(text):
    return {word for word in re.findall(r"[a-z0-9]+", text.casefold()) if len(word) > 2} - _QUERY_STOPWORDS


def _name_phrases(run, lead_names, has_lead):
    """Split a run of capitalised headline words into names the first sentence confirms:
    "Understanding India" -> ["India"], "United States" -> ["United States"]."""
    phrases, current = [], []
    for word in run.split():
        key = word.casefold()
        if (word.isupper() or not has_lead or key in lead_names) and key in _key_names(word):
            current.append(word)
        elif current:
            phrases.append(" ".join(current))
            current = []
    if current:
        phrases.append(" ".join(current))
    return phrases


def _story_terms(headline, lead):
    """The story's key names (India, US, Goyal) and topic words (trade, deal), from its
    headline and first sentence: what other outlets' coverage of the same story shares.
    Headlines are often in title case, so a capitalised headline word only counts as a name
    when it is an acronym or the first sentence capitalises it too."""
    headline, lead = headline or "", lead or ""
    lead_names = _key_names(lead)
    ordered = []
    name_run = r"\b(?:[A-Z]{2,}|[A-Z][a-z]+)(?:\s+(?:[A-Z]{2,}|[A-Z][a-z]+))*"
    for match in re.finditer(name_run, headline):   # "United States" stays one name
        for phrase in _name_phrases(match.group(), lead_names, bool(lead)):
            ordered.append(phrase)
    # Multi-word names stay together ("New Delhi"); the sentence's opening word is not a name.
    for match in re.finditer(r"\b(?:[A-Z]{2,}|[A-Z][a-z]+)(?:\s+(?:[A-Z]{2,}|[A-Z][a-z]+))*", lead):
        phrase = match.group()
        if match.start() == 0 and " " not in phrase and not phrase.isupper():
            continue
        if all(part.casefold() in lead_names for part in phrase.split()):
            ordered.append(phrase)
    names = []
    for word in ordered:
        if word.casefold() not in {name.casefold() for name in names}:
            names.append(word)
    name_keys = {part.casefold() for name in names for part in name.split()}
    lead_words = _content_words(lead)
    topic = [word for word in re.findall(r"[a-z0-9]+", headline.casefold())
             if len(word) > 2 and word not in _QUERY_STOPWORDS and word not in name_keys]
    topic = sorted(dict.fromkeys(topic), key=lambda word: word not in lead_words)
    # Words the first sentence repeats about the story ("summit", "nominated") help too.
    extra = [word for word in re.findall(r"[a-z0-9]+", lead.casefold())
             if len(word) > 3 and word not in _QUERY_STOPWORDS and word not in name_keys and word not in topic]
    return names[:6], (topic[:5] + list(dict.fromkeys(extra))[:3])


_ABBREVIATIONS = (
    (re.compile(r"\bJ\s*&\s*K\b"), "Jammu and Kashmir"),
    (re.compile(r"\bLt\.?\s+Gov(?:ernor|\.)?|\bLG\b"), "Lieutenant Governor"),
    (re.compile(r"\bHC\b"), "High Court"),
    (re.compile(r"\bSC\b"), "Supreme Court"),
    (re.compile(r"\bCM\b"), "Chief Minister"),
    (re.compile(r"\bPM\b"), "Prime Minister"),
    (re.compile(r"\bU\.S\.(?:A\.)?|\bUSA?\b"), "United States"),
    (re.compile(r"\bU\.?K\.?\b(?!\w)"), "United Kingdom"),
    (re.compile(r"\bLoP\b"), "Leader of the Opposition"),
)


def _expand_abbreviations(text):
    """Headlines abbreviate what articles spell out: J&K, LG, HC, PM, US ..."""
    for pattern, full in _ABBREVIATIONS:
        text = pattern.sub(full, text)
    return text


def _stems(text):
    return {_stem(word) for word in _content_words(text)} or {""}


_FIGURE = re.compile(
    r"(?:rs\.?|inr|\u20b9|\$|\u00a3|\u20ac)?\s*\d[\d,.]*\s*(?:lakh|crore|million|billion|thousand|"
    r"per\s*cent|percent|%|km|kg)?\b", re.I)


def _only_figures_differ(theirs, ours):
    """Do two headlines agree once their amounts and numbers are taken out?"""
    a, b = _FIGURE.sub(" ", theirs), _FIGURE.sub(" ", ours)
    if a == theirs and b == ours:
        return False   # no figures: the contradiction is about something else
    return _nli_scores(a, b)["contradiction"] < BLOCKING_STANCE


# Capitalised words that are not names of this story's places or people: titles, institutions,
# directions, agencies, number words and live-blog labels.
_GENERIC_NAME_WORDS = {
    "live", "updates", "update", "breaking", "news", "video", "videos", "photos", "watch", "explained",
    "exclusive", "opinion", "editorial", "analysis", "report", "rs", "inr", "usd", "ist", "gmt", "utc",
    "pti", "ani", "ians", "uni", "reuters", "afp", "ap", "ibns", "tnn", "ens",
    "army", "navy", "police", "government", "govt", "centre", "center", "union", "state", "states", "national",
    "minister", "ministry", "ministers", "chief", "official", "officials", "department", "court", "district",
    "city", "village", "company", "limited", "ltd", "college", "university", "hospital", "medical",
    "commission", "commissioner", "committee", "council", "party", "team", "teams", "project", "river",
    "upper", "lower", "north", "south", "east", "west", "northern", "southern", "eastern", "western",
    "central", "new", "old", "great", "greater", "mr", "mrs", "ms", "dr", "sri", "shri", "smt", "indian",
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "hundred", "thousand",
    "first", "second", "third", "today", "tonight", "yesterday", "tomorrow", "inter", "joint", "secretary",
    "secretaries", "says", "said", "say", "home", "affairs", "authority", "survey", "board", "corporation",
    "institute", "agency", "ministerial", "power", "coal", "mine", "mines", "colliery", "collieries",
} | _NON_ENTITY_WORDS | _QUERY_STOPWORDS | _COMMON_SENTENCE_STARTS


def story_names(headline, lead="", text=""):
    """Words naming the story's places, people and organisations (Bengal, Asansol, Siang, CBI),
    from its headline, first sentence and opening paragraphs. Another outlet's headline has to
    mention one of them to be about the same story: "Seven bodies found in Oklahoma" shares only
    generic words with a Bengal mine story. A capitalised headline word counts when the article
    text capitalises it too (headlines are often in title case), or when it is an acronym.
    text: the article text; names come from its opening (INTRO_CHARS), and a word it also
    writes in lower case anywhere ("project", "river") is not a name."""
    headline, lead, text = (_expand_abbreviations(part or "") for part in (headline, lead, text))
    context = " ".join(part for part in (lead, text[:INTRO_CHARS]) if part)
    lowercase = set(re.findall(r"\b[a-z][a-z]+\b", f"{headline} {lead} {text}"))
    word = r"[A-Z][a-z]+(?:['\u2019]s)?|[A-Z]{2,}"
    mid, starts = set(), set()
    for segment in re.split(r"(?<=[.!?:;])\s+|\n+", context):
        for index, match in enumerate(re.finditer(rf"(?<![\w])(?:{word})(?![\w])", segment)):
            key = re.sub(r"['\u2019]s$", "", match.group()).casefold()
            at_start = not segment[:match.start()].strip(" \u201c\"'(-\u2013\u2014")
            (starts if at_start and not match.group().isupper() else mid).add(key)
    names = set(mid)
    for match in re.finditer(rf"(?<![\w])(?:{word})(?![\w])", headline or ""):
        key = re.sub(r"['\u2019]s$", "", match.group()).casefold()
        if match.group().isupper() or not context or key in mid:
            names.add(key)
    return {name for name in names if len(name) > 2 and name not in _GENERIC_NAME_WORDS
            and name not in lowercase and not name.isdigit()}


def shares_story_name(names, text):
    """Does this headline mention one of the story's names? (Always true when the story has none.)"""
    if not names:
        return True
    words = set(re.findall(r"[a-z0-9]+", _expand_abbreviations(text or "").casefold()))
    return bool(names & words)


def _same_story_topic(names, topic, headline):
    """Another outlet's headline about the same story: two of its key names and a topic word."""
    if len(names) < 2:
        return False   # one name is too loose to call it the same story
    words = set(re.findall(r"[a-z0-9]+", headline.casefold()))
    shared_names = [name for name in names if all(part.casefold() in words for part in name.split())]
    return len(shared_names) >= 2 and bool(words & set(topic))


STORY_DAYS = 45   # other outlets' reports of the same event appear within this many days of the article


def _same_time(published, other):
    """Could two reports be about the same event? Unknown dates count as yes."""
    try:
        days = (datetime.fromisoformat(published) - datetime.fromisoformat(other)).days
    except (TypeError, ValueError):
        return True
    return abs(days) <= STORY_DAYS


def story_lead(headline, text):
    """The article's first real sentence: not a place name, a menu line or a teaser."""
    segments = [segment.strip() for segment in _segments(text or "")[:12] if segment.strip()]
    full = [segment for segment in segments if len(_content_words(segment)) >= 5]
    about = _stems(headline or "")
    return next((segment for segment in full if _stems(segment) & about), (full or segments or [""])[0])


def cross_check(headline, own_domain, lead="", text="", published=""):
    """Do other trusted news outlets report the same story as this article's headline?

    text: the article's text, for the story's names (places, people) that another outlet's
    headline must share. published: the article's date; news from another time is another story.
    Returns {"searched", "reporting": [...], "disputing": [...]} where each outlet is
    {name, title, url, published}. The article's own site is never counted.
    """
    result = {"searched": False, "reporting": [], "disputing": []}
    headline, lead = _expand_abbreviations(headline or ""), _expand_abbreviations(lead or "")
    # The story is described by its headline, each part of a two-part headline
    # ("LG nominates 5 to J&K assembly; Valley parties allege ...") and its first sentence.
    clauses = [part.strip() for part in re.split(r"[;:]\s+", headline)] if re.search(r"[;:]\s", headline) else []
    statements = list(dict.fromkeys(
        text.strip() for text in (headline, *clauses, lead)
        if len(_content_words(text or "")) >= 3   # "Home", "Live updates" ... are not stories
    ))
    if not statements or not WEB_SEARCH:
        return result
    names, topic = _story_terms(headline, lead)
    must_share = story_names(headline, lead, text)
    queries = [statements[0], *(_build_retrieval_query(text) or text[:150] for text in statements[1:])]
    if len(names) + len(topic) >= 3:
        queries.append(" ".join(names + topic[:3]))   # the story's names and topic, not its exact wording
    items, seen = [], set()

    def search(query):
        try:
            return websearch.news_headlines(query, limit=CROSS_CHECK_LIMIT, exclude=own_domain, reports=True)
        except (httpx.HTTPError, ValueError, KeyError) as error:
            logger.warning("Cross-check news search failed (%s)", type(error).__name__)
            return None

    with ThreadPoolExecutor(max_workers=max(1, len(queries))) as pool:   # all searches at once
        searches = list(pool.map(search, queries))
    for found in searches:
        if found is None:
            continue
        result["searched"] = True
        for item in found:
            if websearch.site_key(item["_domain"]) not in seen:
                seen.add(websearch.site_key(item["_domain"]))
                items.append(item)
    # No place or name of ours: a different story with similar words ("seven bodies ... Oklahoma").
    items = [item for item in items if shares_story_name(must_share, item["snippet"])
             and _same_time(published, item.get("_published"))]
    for item in items[:CROSS_CHECK_LIMIT]:
        their_title = _expand_abbreviations(item["snippet"])
        theirs = _stems(their_title)
        # Pick the statement this headline is closest to; skip different stories.
        overlap, statement = max(
            (len(_stems(text) & theirs) / len(_stems(text)), text) for text in statements
        )
        same_topic = bool(names) and _same_story_topic(names, topic, their_title)
        if overlap < 0.25 and not same_topic:
            continue
        scores = _nli_scores(their_title, statement)
        # The other direction: our article's first sentence states what their headline says
        # (a headline is short, so it rarely entails our longer sentence by itself).
        backward = None
        if lead and len(_content_words(lead)) >= 3:
            backward = _nli_scores(lead, their_title)
            if backward["entailment"] > scores["entailment"] and backward["contradiction"] < BLOCKING_STANCE:
                scores = {**scores, "entailment": backward["entailment"]}
            if backward["contradiction"] < BLOCKING_STANCE:
                # Two short headlines often look contradictory to the model when they are only worded
                # differently: a dispute needs our article's first sentence to contradict theirs too.
                scores = {**scores, "contradiction": min(scores["contradiction"], BLOCKING_STANCE - 0.01)}
        outlet = {
            "name": item["source"].partition(": ")[2] or item["_domain"],
            "title": item["snippet"],
            "url": item["url"],
            "published": item.get("_published", ""),
            "_domain": item.get("_domain", ""),
        }
        disputes = (scores["contradiction"] >= 0.6 and scores["contradiction"] > scores["entailment"]
                    and overlap >= HEADLINE_REFUTES)   # only a close match can dispute the story
        if disputes and _only_figures_differ(their_title, statement):
            # Same event, different figures (Rs 1 crore demanded vs Rs 90 lakh agreed):
            # the outlet reports the story; the figures are flagged for the reader.
            result["reporting"].append({**outlet, "figures_differ": True})
        elif disputes:
            result["disputing"].append(outlet)
        elif (scores["entailment"] >= SAME_STORY or overlap >= 0.6
              or (same_topic and scores["contradiction"] < BLOCKING_STANCE)):
            result["reporting"].append(outlet)
    _cross_check_articles(result, statements, own_domain, must_share)
    for outlet in result["reporting"] + result["disputing"]:
        outlet.pop("_domain", None)
    return result


def _cross_check_articles(result, statements, own_domain, must_share=frozenset()):
    """With a Brave key: read other trusted outlets' full articles about the story and look in
    each for the sentences that match the headline or first sentence (much stronger than
    comparing two headlines worded differently)."""
    if not websearch.BRAVE_API_KEY:
        return
    try:
        articles = websearch.brave_articles(statements[0], exclude=own_domain)
    except (httpx.HTTPError, ValueError, KeyError) as error:
        logger.warning("Cross-check article search failed (%s)", type(error).__name__)
        return
    result["searched"] = True
    by_site = {
        websearch.site_key(outlet.get("_domain") or websearch.domain_of(outlet["url"])): outlet
        for outlet in result["reporting"] + result["disputing"]
    }
    for found in articles:
        best = None
        for statement in statements:
            _, passage = _best_page_passage(statement, found["title"], found["text"])
            if not passage:
                continue
            scores = _nli_scores(passage, statement)
            if best is None or max(scores["entailment"], scores["contradiction"]) > max(
                best[1]["entailment"], best[1]["contradiction"]
            ):
                best = (passage, scores)
        if best is None or not shares_story_name(must_share, f"{found['title']} {best[0]}"):
            continue
        passage, scores = best
        outlet = {
            "name": found["name"], "title": found["title"], "url": found["url"],
            "published": found.get("published", ""), "quote": _quote(passage),
        }
        site = websearch.site_key(websearch.domain_of(found["url"]))
        if scores["entailment"] >= STRONG_STANCE and scores["entailment"] > scores["contradiction"]:
            if site in by_site and by_site[site] in result["disputing"]:
                result["disputing"].remove(by_site[site])
            if site in by_site and by_site[site] in result["reporting"]:
                by_site[site].update(quote=outlet["quote"])   # same outlet: add the article quote
            else:
                result["reporting"].append(outlet)
        elif scores["contradiction"] >= 0.7 and site not in by_site:
            result["disputing"].append(outlet)


FACT_CHECK_FALSE = re.compile(
    r"\b(?:false(?:ly)?|fake|misleading|doctored|morphed|edited|ai[\s-]?(?:edited|generated|made)|deepfake|"
    r"manipulated|fabricated|hoax|debunk\w*|not true|old (?:video|image|photo|clip)|unrelated|"
    r"misattributed|scripted|staged|altered|clipped|satire|no evidence|do(?:es)? not show|(?:is|are|isn't|aren't|not) (?:not )?(?:real|genuine|authentic))\b"
    r"|^\s*no,", re.I)
FACT_CHECK_TRUE = re.compile(r"\b(?:true|correct|genuine|accurate|real)\b|^\s*yes,", re.I)
FACT_CHECK_MATCH = 0.6   # share of the fact-check's distinctive words the story must contain
# Words every fact-check headline uses; they say nothing about which claim it is about.
_FACT_CHECK_GENERIC = {
    "fact", "check", "viral", "video", "clip", "image", "photo", "picture", "post", "claim", "share",
    "show", "false", "falsely", "fake", "misleading", "edit", "manipulat", "doctor", "morph", "deepfake",
    "old", "unrelat", "real", "true", "new", "social", "media", "netizen", "user", "debunk", "here",
    "truth", "know", "not", "allegedly", "original", "footage", "ai", "generat", "made", "state", "dont",
}


def _stem(word):
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def _claim_words(text):
    return {_stem(word) for word in _content_words(text)} - _FACT_CHECK_GENERIC


# "Fact Check: Al Gore Did NOT Receive ..." / "Fact check: Trump did not say ...": the claim is denied.
_FACT_CHECK_DENIES = re.compile(
    r"\b(?:NOT|NO)\b|(?i:^\s*fact[\s-]?check\b.*\b(?:did|does|do|was|were|is|are|has|have|had|will)(?:n['\u2019]t| not)\b)|(?i:\bnot named\b)")


def _fact_check_verdict(title):
    if FACT_CHECK_FALSE.search(title) or _FACT_CHECK_DENIES.search(title):
        return "false"
    if FACT_CHECK_TRUE.search(title):
        return "true"
    return "unclear"


def _without_site_suffix(title):
    return re.sub(r"\s+[|\-\u2013\u2014]\s+[^|\-\u2013\u2014]{2,30}$", "", title).strip()


_NEGATION = r"(?i)\b(?:not|no|never|denie[sd]|deny|denying|\w+n['\u2019]t)\b"
_QUALIFIERS = r"\b(only|first|last|every|all|always|never|ever|entire|whole|completely)\b"


def _checked_claim(title):
    """The claim part of a fact-check headline: "Fact Check: X Did NOT Do Y -- Made-Up Story" -> X ... Y."""
    return re.split(r"\s+(?:--|\u2014|\u2013)\s+", _without_site_suffix(title))[0]


# "Page Six Did NOT Report ...", "FAKE Interview NOT Published by ...": how the claim was spread.
_SPREAD_WORDS = {_stem(word) for word in (
    "report", "reported", "publish", "published", "article", "story", "website", "site", "announce", "announced",
    "says", "said", "page", "bbc", "quote", "statement")}


def _fact_check_is_about(headline, text, title, names_from=""):
    """Is this fact-check about the article's own story, told in its headline and opening text?

    Headlines of fake stories are often vague ("McKinsey has a new favorite in France"), so the
    fact-check may use words of the opening; its headline words must still meet the article's
    headline in at least two of them."""
    claim = _checked_claim(title)
    if re.search(_NEGATION, headline or ""):
        return False   # our article denies something itself
    theirs = _claim_words(claim) - _SPREAD_WORDS
    ours = _claim_words(f"{headline} {text[:INTRO_CHARS]}")
    if len(theirs) < 3:
        return False
    qualifiers = lambda part: set(re.findall(_QUALIFIERS, part.casefold()))
    if qualifiers(claim) - qualifiers(f"{headline} {text[:INTRO_CHARS]}"):
        return False
    shared = theirs & ours
    names = {_stem(name) for name in _key_names(names_from or text[:INTRO_CHARS])}
    return (len(shared) >= 3 and len(shared) / len(theirs) >= FACT_CHECK_MATCH
            and len(theirs & _claim_words(headline)) >= 2 and bool(shared - names))


def _fact_check_matches(story, title, names_from=""):
    """Is this fact-check about the story's own claim (not another claim about the same person)?

    Most of the fact-check headline's distinctive words must appear in the story, at least three,
    including at least one that is not a name: "Woman blaming Punjab CM Mann for drug addiction"
    matches a story about that video, but "Punjab CM Mann in an intoxicated state" does not.
    """
    title = _without_site_suffix(title)   # "... | BOOM"
    theirs = _claim_words(title)
    ours = _claim_words(story)
    if len(theirs) < 3:
        return False
    shared = theirs & ours
    # Names come from the story's own sentence: fact-check headlines are usually in Title Case.
    names = {_stem(name) for name in _key_names(names_from or story)}
    # "No, Venus not ONLY planet that rotates clockwise" checks a different claim from
    # "Venus rotates in the opposite direction to most other planets".
    qualifiers = lambda text: set(re.findall(_QUALIFIERS, text.casefold()))
    if qualifiers(title) - qualifiers(story):
        return False
    return len(shared) >= 3 and len(shared) / len(theirs) >= FACT_CHECK_MATCH and bool(shared - names)


# "Festival video from Pune falsely viral as Asansol mine tragedy": the false story is the second
# part. "Video shows French troops, not Indian soldiers in Siachen": it follows "not".
_FALSE_STORY = re.compile(
    r"\b(?:viral|shared|circulated|linked|related|passed off|peddled)\b(?:\s+[\w-]+){0,2}?\s+(?:as|to)\s+(?P<shared>.+)$"
    r"|,\s*(?:and\s+)?not\s+(?:from\s+)?(?P<other>.+)$", re.I)
_ALREADY_DEBUNKING = re.compile(
    r"\bfact[\s-]?check|\b(?:fake|falsely|misleading|debunked|misinformation)\b|\bold (?:photo|video|image|picture)"
    r"|\bnot (?:from|real|true)\b", re.I)


def same_photo_story(words, title):
    """(same story?, verdict) for a fact-check that shows the very photo of a post.

    The photo already ties the two together, so fewer shared words are needed than in
    _fact_check_matches, but they must be words of the *false* story the headline names: a post
    that tells the photo's true story must not be called false."""
    title = _without_site_suffix(title)
    verdict = _fact_check_verdict(title)
    ours = _claim_words(words)
    part = _FALSE_STORY.search(title)
    theirs = _claim_words(part["shared"] or part["other"]) if part else set()
    if len(theirs) >= 2:
        verdict, needed, share = "false", 2, FACT_CHECK_MATCH
    else:
        theirs, needed, share = _claim_words(title), 3, 0.5
    shared = theirs & ours
    # Sharing only a person's or place's name isn't the same story (unless the post is In Title Case,
    # where names can't be told apart).
    written = re.findall(r"[^\W\d_]{4,}", words)
    title_case = sum(word[0].isupper() for word in written) > 0.7 * len(written)
    names = set() if title_case else {_stem(part) for name in _key_names(words) for part in name.casefold().split()}
    same = len(shared) >= needed and len(shared) >= share * len(theirs) and bool(shared - names)
    return same and not _ALREADY_DEBUNKING.search(words), verdict


def fact_checker_lookup(headline, lead="", own_domain="", text=""):
    """Fact-checkers (Alt News, BOOM, Factly, Snopes ...) that have checked this story's claim.

    Returns [{name, title, url, published, verdict}] with verdict "false", "true" or "unclear",
    read from the fact-check's headline. The story's own website never counts.
    text: the article's text, when a link is checked.
    """
    story = f"{headline or ''} {lead or ''}".strip()
    if not WEB_SEARCH or len(_claim_words(story)) < 3:
        return []
    query = headline if len(_content_words(headline or "")) >= 3 else (_build_retrieval_query(lead) or lead)
    try:
        found = websearch.fact_check_headlines(query, exclude=own_domain)
    except (httpx.HTTPError, ValueError, KeyError) as error:
        logger.warning("Fact-checker search failed (%s)", type(error).__name__)
        return []
    matches = []
    for item in found:
        if (_fact_check_matches(story, item["title"], lead or headline)
                or text and _fact_check_is_about(headline, text, item["title"], lead)):
            item = {key: value for key, value in item.items() if not key.startswith("_")}
            item["title"] = _without_site_suffix(item["title"])
            matches.append({**item, "verdict": _fact_check_verdict(item["title"])})
    return matches


def warm_up():
    """Load the models ahead of the first request (called at server start)."""
    try:
        _nli_classifier()
        if WIKI_NLI_MODEL:
            _scored_as({"source": "Wikipedia"}, _nli_classifier)
        _style_classifier()
        if FEATURES["sentence_nli"] or FEATURES["meaning_variants"]:
            _sentence_embedder()
        if FEATURES["large_nli"]:
            _large_nli_classifier()
    except Exception:  # noqa: BLE001 - warm-up is best effort
        logger.exception("Model warm-up failed")


def analyze(text: str, exclude_site: str = "", given=(None, ())) -> dict:
    """given: number_sentences() of the question this text answers, if it does."""
    segments = _segments(text)
    indices = [i for i, segment in enumerate(segments) if len(segment.strip()) >= 25][:15]
    pairs = _claims_with_topics(text)
    context = _paragraph_context(text)
    # Claims are checked in parallel (network-bound) while the style model runs.
    with ThreadPoolExecutor(max_workers=CLAIM_WORKERS + 1) as pool:
        style_future = pool.submit(_style_scores, text, segments, indices)
        claim_futures = [
            pool.submit(_verify_with_topic, claim, topic, exclude_site, context, given, _JUDGE_ALLOWED.get())
            for claim, topic in pairs
        ]
        claims = [future.result() for future in claim_futures]
        style_risk, scores = style_future.result()
    fact_checks = _legacy_fact_checks([item["claim"] for item in claims])
    debunked = any(
        re.search(r"false|fake|misleading|incorrect|hoax|pants on fire|unproven|satire|fabricated", item["rating"], re.I)
        for item in fact_checks
    )
    result = {
        "probability": round(style_risk, 4) if style_risk is not None else 0.5,
        "verdict": (
            "Likely fake" if style_risk is not None and style_risk >= 0.7
            else "Likely real" if style_risk is not None and style_risk <= 0.3
            else "Uncertain" if style_risk is not None
            else "Not evaluated"
        ),
        "confidence": (
            round(max(style_risk, 1 - style_risk), 4)
            if style_risk is not None else None
        ),
        "segments": [
            {"t": segment, "s": round(scores[index], 3) if index in scores else None}
            for index, segment in enumerate(segments)
        ],
        "fact_checks": fact_checks,
        "debunked": debunked,
        "claims": claims,
        "overall_verdict": _overall_verdict(claims),
        "plain": _plain_answer(claims, _overall_verdict(claims)),
        "verdict_summary": _verdict_summary(claims),
        "claim_counts": _claim_counts(claims),
    }
    if not claims:
        result["plain"]["summary"] = reasons.nothing_to_check(text)
    if style_risk is not None:
        result["style_risk"] = round(style_risk, 4)
    return result
