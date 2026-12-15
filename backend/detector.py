"""Claim verification using free public evidence sources and a writing-style model."""
import logging
import os
import re
import threading
from functools import lru_cache

import httpx

TEXT_MODEL = os.getenv("TEXT_MODEL", "hamzab/roberta-fake-news-classification")
FAKE_LABEL = os.getenv("FAKE_LABEL", "FAKE")
NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
FACTCHECK_KEY = os.getenv("FACTCHECK_KEY")
MAX_CLAIMS = 5
SOURCE_TIMEOUT = 5
MIN_STYLE_WORDS = 60

logger = logging.getLogger(__name__)
_style_clf = None
_nli_clf = None
_model_lock = threading.Lock()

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
    r"i feel|should|ought to|best|worst|wonderful|terrible|amazing|"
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


def _style_classifier():
    global _style_clf
    with _model_lock:
        if _style_clf is None:
            from transformers import pipeline

            _style_clf = pipeline("text-classification", model=TEXT_MODEL)
        return _style_clf


def _nli_classifier():
    global _nli_clf
    with _model_lock:
        if _nli_clf is None:
            from transformers import pipeline

            _nli_clf = pipeline("text-classification", model=NLI_MODEL, top_k=None)
        return _nli_clf


def _fake_probs(texts):
    classifier = _style_classifier()
    model_inputs = [_format_style_input(text) for text in texts]
    with _model_lock:
        outputs = classifier(
            model_inputs,
            truncation=True,
            max_length=512,
            padding="max_length",
            batch_size=8,
        )
    return [
        output["score"] if output["label"] == FAKE_LABEL else 1 - output["score"]
        for output in outputs
    ]


def _segments(text):
    segments = re.findall(r"[^.!?\n]+[.!?]*\s*|\n+", text)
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


def extract_claims(text):
    """Return up to five factual-looking statements, excluding opinions and questions."""
    claims = []
    for segment in _segments(text):
        for claim in _split_atomic_claims(segment.strip()):
            if not claim or claim.endswith("?") or _OPINION.search(claim):
                continue
            words = claim.split()
            first_word = re.sub(r"^[^A-Za-z]+|[^A-Za-z]+$", "", words[0])
            has_entity = bool(re.search(r"\b[A-Z]{2,}\b", claim)) or bool(
                _NAMED_ENTITY.search(claim)
            ) or any(re.fullmatch(r"[A-Z][a-z]+[,.]?", word) for word in words[1:])
            if first_word.lower() not in _COMMON_SENTENCE_STARTS:
                has_entity = has_entity or bool(re.fullmatch(r"[A-Z][a-z]+", first_word))
            if _NUMBER_OR_DATE.search(claim) or has_entity or _FACTUAL_VERB.search(claim):
                claims.append(claim)
                if len(claims) == MAX_CLAIMS:
                    return claims
    return claims


def _entity_mentions(claim):
    mentions = []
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


def _complete_claim_clause(clause, source):
    clause = clause.strip(" ,;")
    if clause and source.rstrip().endswith((".", "!", "?")) and clause[-1] not in ".!?":
        clause += "."
    return clause


def _split_atomic_claims(sentence):
    subject = _build_entity_only_query(sentence)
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

    for clause in _CLAUSE_SPLIT.split(main_sentence):
        clause = re.sub(r"^(?:and|or)\s+", "", clause.strip(), flags=re.I)
        if not clause:
            continue
        if subject and not _entity_mentions(clause):
            if _CLAUSE_PREDICATE.match(clause):
                clause = f"{subject} {clause}"
            elif _NUMBER_OR_DATE.search(clause) and not _FACTUAL_VERB.search(clause):
                clause = f"{subject} is {clause}"
        atomic.append(_complete_claim_clause(clause, sentence))
    return atomic


@lru_cache(maxsize=256)
def _cached_wikipedia_search(name):
    response = httpx.get(
        "https://en.wikipedia.org/w/api.php",
        params={
            "action": "query",
            "list": "search",
            "srsearch": name[:120],
            "srnamespace": 0,
            "srlimit": 3,
            "format": "json",
        },
        headers={"User-Agent": "FactChecker.ai/1.0 (entity resolution)"},
        timeout=SOURCE_TIMEOUT,
    )
    response.raise_for_status()
    results = response.json().get("query", {}).get("search", [])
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


def normalize_claim(claim):
    """Clean common honorifics and resolve proper names using Wikipedia search."""
    normalized = _HONORIFIC_PREFIX.sub("", claim)
    normalized = _HONORIFIC_SUFFIX.sub("", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()

    for mention in _entity_mentions(normalized)[:2]:
        try:
            matches = _cached_wikipedia_search(mention)
        except (httpx.HTTPError, ValueError, KeyError) as error:
            logger.warning("Wikipedia entity resolution failed (%s)", type(error).__name__)
            continue
        if not matches:
            continue
        title = matches[0][0]
        identifying_word = mention.split()[-1].casefold()
        if identifying_word in {word.casefold() for word in title.split()}:
            normalized = re.sub(
                re.escape(mention), title, normalized, count=1, flags=re.I
            )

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


@lru_cache(maxsize=256)
def _cached_wikipedia_page_extracts(page_ids):
    if not page_ids:
        return ()
    response = httpx.get(
        "https://en.wikipedia.org/w/api.php",
        params={
            "action": "query",
            "pageids": "|".join(page_ids),
            "prop": "extracts",
            "inprop": "url",
            "explaintext": 1,
            "exsectionformat": "plain",
            "exchars": 16000,
            "format": "json",
        },
        headers={"User-Agent": "FactChecker.ai/1.0 (evidence retrieval)"},
        timeout=SOURCE_TIMEOUT,
    )
    response.raise_for_status()
    pages = response.json().get("query", {}).get("pages", {}).values()
    return tuple(
        (
            str(page.get("pageid", "")),
            page.get("title", "Wikipedia"),
            page.get("fullurl") or f"https://en.wikipedia.org/?curid={page['pageid']}",
            re.sub(r"\s+", " ", page.get("extract", "")).strip(),
        )
        for page in pages
        if page.get("extract")
    )


def _split_evidence_sentences(text):
    return [
        sentence
        for sentence in (
            re.sub(r"\s+", " ", item).strip()
            for item in re.split(r"(?<=[.!?])\s+|\n+", text)
        )
        if len(sentence) >= 20
    ]


def _keyword_overlap_score(claim, passage, title):
    claim_terms = set(_query_terms(claim))
    passage_terms = set(_query_terms(passage)) | set(_query_terms(title))
    overlap = claim_terms & passage_terms
    if not overlap:
        return 0.0
    return len(overlap) / (len(claim_terms) * len(passage_terms)) ** 0.5


def _wikipedia_passages_for_query(claim, query):
    search_results = _cached_wikipedia_search(query)
    if not search_results:
        return ()
    page_ids = tuple(result[2] for result in search_results if len(result) > 2)
    extracts = _cached_wikipedia_page_extracts(page_ids)
    extracts_by_id = {page_id: (title, url, text) for page_id, title, url, text in extracts}
    ranked = []
    sequence = 0
    for title, search_url, page_id in search_results:
        page_title, page_url, extract = extracts_by_id.get(
            page_id, (title, search_url, "")
        )
        for sentence in _split_evidence_sentences(extract):
            score = _keyword_overlap_score(claim, sentence, page_title)
            if score:
                ranked.append((score, sequence, page_title, page_url, sentence))
            sequence += 1
    ranked.sort(key=lambda item: (-item[0], item[1]))
    return tuple((title, url, sentence) for _, _, title, url, sentence in ranked[:3])


@lru_cache(maxsize=256)
def _cached_wikipedia(claim):
    query = _build_retrieval_query(claim)
    evidence = _wikipedia_passages_for_query(claim, query) if query else ()
    entity_query = _build_entity_only_query(claim)
    if not evidence and entity_query and entity_query.casefold() != query.casefold():
        evidence = _wikipedia_passages_for_query(claim, entity_query)
    return evidence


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
        headers={"User-Agent": "FactChecker.ai/1.0 (news retrieval)"},
        timeout=SOURCE_TIMEOUT,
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


def _gdelt_news(query):
    try:
        return _cached_gdelt_news(query)
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
        logger.warning("GDELT news retrieval failed (%s)", type(error).__name__)
        return None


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


def _reportedness_check(claim, normalized_claim, evidence):
    events = _extraordinary_events(claim)
    if not events:
        return None, ()

    entities = _entity_mentions(normalized_claim)
    if not entities:
        return None, ()
    recent_entity_news = _gdelt_news(f'"{entities[0]}"')
    if not recent_entity_news:
        return None, ()

    headlines = [article[0] for article in recent_entity_news]
    headlines.extend(
        item["snippet"]
        for item in evidence
        if item["source"].startswith("GDELT:")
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
        for title, url, snippet in _cached_wikipedia(claim):
            evidence.append({
                "source": f"Wikipedia: {title}",
                "url": url,
                "snippet": snippet,
                "_claim": "",
                "_rating": "",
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


def _classify_stance(premise, hypothesis):
    classifier = _nli_classifier()
    with _model_lock:
        outputs = classifier(
            {"text": premise, "text_pair": hypothesis},
            truncation=True,
            max_length=512,
        )
    if isinstance(outputs, dict):
        outputs = [outputs]
    best = max(outputs, key=lambda output: output["score"])
    return _nli_label(best["label"], classifier), float(best["score"])


def _evidence_status(label, evidence, source_error):
    if not evidence:
        return "none", "source_error" if source_error else "no_match"
    if label == "SUPPORTS":
        return "supporting", None
    if label == "REFUTES":
        return "contradicting", None
    return "neutral", None


def _verify_claim(claim):
    normalized_claim = normalize_claim(claim)
    retrieval_result = _retrieve_evidence(normalized_claim)
    source_error = getattr(retrieval_result, "source_error", False)
    retrieved = list(retrieval_result)
    reason, entity_news = _reportedness_check(claim, normalized_claim, retrieved)
    known_urls = {item["url"] for item in retrieved}
    for title, url, domain, published in entity_news:
        if url not in known_urls:
            retrieved.append({
                "source": f"GDELT: {domain}",
                "url": url,
                "snippet": title,
                "_published": published,
            })
            known_urls.add(url)

    evidence = []
    for item in retrieved:
        premise = item["snippet"]
        stance, confidence = _classify_stance(premise, normalized_claim)
        evidence.append({
            "source": item["source"],
            "url": item["url"],
            "snippet": item["snippet"],
            "stance": stance,
            "_confidence": confidence,
        })

    if reason:
        evidence_status, evidence_reason = _evidence_status(
            "NOT ENOUGH INFO", evidence, source_error
        )
        return {
            "claim": claim,
            "normalized_claim": normalized_claim,
            "label": "UNCONFIRMED",
            "confidence": 0.0,
            "reason": reason,
            "evidence_status": evidence_status,
            "evidence": [
                {key: value for key, value in item.items() if not key.startswith("_")}
                for item in evidence
            ],
            **({"evidence_reason": evidence_reason} if evidence_reason else {}),
        }

    if not evidence:
        evidence_status, evidence_reason = _evidence_status(
            "NOT ENOUGH INFO", evidence, source_error
        )
        return {
            "claim": claim,
            "normalized_claim": normalized_claim,
            "label": "NOT ENOUGH INFO",
            "confidence": 0.0,
            "evidence_status": evidence_status,
            "evidence_reason": evidence_reason,
            "evidence": [],
        }

    strongest = max(evidence, key=lambda item: item["_confidence"])
    label = strongest["stance"]
    confidence = strongest["_confidence"]
    evidence_status, _ = _evidence_status(label, evidence, source_error)
    return {
        "claim": claim,
        "normalized_claim": normalized_claim,
        "label": label,
        "confidence": round(confidence, 4),
        "evidence_status": evidence_status,
        "evidence": [
            {key: value for key, value in item.items() if not key.startswith("_")}
            for item in evidence
        ],
    }


def _overall_verdict(claims):
    supports = sum(item["label"] == "SUPPORTS" for item in claims)
    refutes = sum(item["label"] == "REFUTES" for item in claims)
    if claims and supports > len(claims) / 2:
        return "Mostly supported"
    if claims and refutes > len(claims) / 2:
        return "Mostly refuted"
    if supports and refutes:
        return "Mixed"
    return "Not enough evidence"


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


def analyze(text: str) -> dict:
    segments = _segments(text)
    indices = [i for i, segment in enumerate(segments) if len(segment.strip()) >= 25][:15]
    scores = {}
    style_risk = None
    if len(text.split()) >= MIN_STYLE_WORDS:
        full_score = _fake_probs([text])[0]
        if len(indices) > 1:
            scores = dict(zip(indices, _fake_probs([segments[i].strip() for i in indices])))
            style_risk = 0.6 * full_score + 0.4 * sum(scores.values()) / len(scores)
        else:
            style_risk = full_score
            if indices:
                scores[indices[0]] = full_score

    claims = [_verify_claim(claim) for claim in extract_claims(text)]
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
    }
    if style_risk is not None:
        result["style_risk"] = round(style_risk, 4)
    return result
