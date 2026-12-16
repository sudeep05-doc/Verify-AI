"""Compare amounts in a claim with amounts in a source sentence.

NLI models rarely treat a wrong number as a contradiction ("several meters per year"
against "zero to 10 cm annually"). This module finds rates, durations, ages and
lengths, converts them to one base unit per kind and compares them.

Only differences of at least an order of magnitude count as a mismatch, and only when
the source sentence is about the same thing as the claim's clause, so normal rounding
or a different measurement in the same article does not refute a true claim.
"""
import math
import re
from dataclasses import dataclass

MISMATCH_FACTOR = 10  # at least 10x apart -> the amounts disagree
AGREE_FACTOR = 3  # within 3x -> the amounts agree

_NUMBER_WORDS = {
    "zero": 0, "one": 1, "a": 1, "an": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}
_VAGUE = {
    "a few": (2, 5), "few": (2, 5), "a couple of": (2, 3), "several": (3, 9),
    "many": (5, 99), "dozens of": (24, 99), "tens of": (20, 90),
    "hundreds of": (200, 999), "thousands of": (2_000, 9_999),
    "millions of": (2e6, 999e6), "billions of": (2e9, 999e9),
}
_SCALES = {"hundred": 1e2, "thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}

# Base units: metres for length, years for time.
_LENGTH = {
    "mm": 1e-3, "millimetre": 1e-3, "millimeter": 1e-3, "cm": 1e-2, "centimetre": 1e-2,
    "centimeter": 1e-2, "m": 1.0, "metre": 1.0, "meter": 1.0, "km": 1e3,
    "kilometre": 1e3, "kilometer": 1e3, "inch": 0.0254, "ft": 0.3048, "foot": 0.3048,
    "feet": 0.3048, "mi": 1609.34, "mile": 1609.34,
}
_TIME = {
    "second": 1 / 31_557_600, "sec": 1 / 31_557_600, "s": 1 / 31_557_600,
    "minute": 1 / 525_960, "min": 1 / 525_960, "hour": 1 / 8_766, "hr": 1 / 8_766,
    "h": 1 / 8_766, "day": 1 / 365.25, "week": 7 / 365.25, "month": 1 / 12,
    "year": 1.0, "yr": 1.0, "a": 1.0, "annum": 1.0, "decade": 10.0, "century": 100.0,
    "centurie": 100.0, "millennium": 1000.0, "millennia": 1000.0,
}

_NUM = r"(?<![\d,.])(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|" + "|".join(
    word for word in _NUMBER_WORDS if word not in {"a", "an"}
) + ")"
_AMOUNT = (
    r"(?:(?P<vague>a\s+few|a\s+couple\s+of|few|several|many|dozens\s+of|tens\s+of|"
    r"hundreds\s+of|thousands\s+of|millions\s+of|billions\s+of)"
    r"(?:\s+(?P<vscale>hundred|thousand|million|billion)s?\s+of)?"
    r"|(?P<lo>" + _NUM + r"|an?)(?:\s*(?:–|—|-|to|and)\s*(?P<hi>" + _NUM + r"))?"
    r"(?:\s+(?P<scale>hundred|thousand|million|billion|trillion))?)"
)
_LENGTH_UNIT = (
    r"(?P<length>millimet(?:re|er)s?|mm|centimet(?:re|er)s?|cm|kilomet(?:re|er)s?|km|"
    r"met(?:re|er)s?|miles?|mi|m|inch(?:es)?|ft|feet|foot)"
)
_TIME_UNIT = (
    r"(?P<time>seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|weeks?|months?|years?|yrs?|"
    r"decades?|centur(?:y|ies)|millenni(?:um|a))"
)
_RATE_SUFFIX = (
    r"(?P<rate>\s*/\s*(?P<slash>yr|year|a|s|sec|h|hr|day)\b"
    r"|\s+(?:per|a|an|each|every)\s+(?P<per>second|minute|hour|day|week|month|year|decade|century)\b"
    r"|\s+per\s+annum\b|\s+annually\b|\s+yearly\b)"
)
_QUANTITY = re.compile(
    r"\b" + _AMOUNT + r"[\s-]*(?:" + _LENGTH_UNIT + r"(?![A-Za-z0-9²³])" + _RATE_SUFFIX + r"?"
    r"|" + _TIME_UNIT + r"(?![A-Za-z]))",
    re.I,
)
_DURATION_LEAD = re.compile(
    r"\b(?:over|within|in|for|during|across|after|takes?|took|lasting|spanning)\s+"
    r"(?:(?:the\s+)?(?:period|course|span)\s+of\s+)?(?:the\s+)?(?:next|past|last|following)?\s*$",
    re.I,
)
_AGE_TAIL = re.compile(r"^\s*(?:ago|old)\b", re.I)
_RELATIVE_TAIL = re.compile(r"^\s*(?:later|earlier|before|after)\b", re.I)

_GENERIC = {
    "about", "approximately", "around", "roughly", "typically", "nearly", "almost",
    "which", "that", "this", "these", "those", "with", "from", "have", "been", "were",
    "their", "there", "into", "than", "over", "under", "within", "during", "across",
    "after", "before", "some", "most", "more", "less", "also", "only", "such", "each",
    "every", "other", "between", "range", "ranges", "rate", "rates", "speed", "period",
    "course", "span", "time", "times", "year", "years", "annually", "several", "many",
    "few", "hundreds", "thousands", "millions", "billions", "hundred", "thousand",
    "million", "billion", "decade", "decades", "century", "centuries", "meters",
    "metres", "meter", "metre", "kilometres", "kilometers", "centimetres", "centimeters",
    "millimetres", "millimeters", "miles", "feet", "inches", "where", "when", "while",
    "largely", "mainly", "very", "much", "long", "slowly", "quickly", "major", "large",
    "small", "they", "them", "then", "will", "would", "could", "should", "being",
}
# How many shared content words make a source sentence "about the same thing".
_MIN_SHARED = {"rate": 1, "duration": 2, "age": 2, "length": 2}


@dataclass(frozen=True)
class Quantity:
    kind: str  # rate (m/year), duration (years), age (years ago), length (m)
    low: float
    high: float
    text: str
    start: int
    end: int


@dataclass(frozen=True)
class Comparison:
    agrees: bool
    factor: float
    claim_text: str
    source_text: str


def _number(token):
    token = token.casefold()
    if token in _NUMBER_WORDS:
        return float(_NUMBER_WORDS[token])
    return float(token.replace(",", ""))


def _singular(unit):
    unit = unit.casefold()
    for plural, single in (("ies", "y"), ("es", ""), ("s", "")):
        candidate = unit[: -len(plural)] + single if unit.endswith(plural) else None
        if candidate and (candidate in _LENGTH or candidate in _TIME):
            return candidate
    return unit


def find_quantities(text):
    """Rates, durations, ages and lengths in the text, in base units."""
    found = []
    for match in _QUANTITY.finditer(text):
        if match.group("vague"):
            low, high = _VAGUE[re.sub(r"\s+", " ", match.group("vague").casefold())]
            if match.group("vscale"):
                factor = _SCALES[match.group("vscale").casefold()]
                low, high = low * factor, high * factor
        else:
            low = _number(match.group("lo"))
            high = _number(match.group("hi")) if match.group("hi") else low
            if match.group("scale"):
                factor = _SCALES[match.group("scale").casefold()]
                low, high = low * factor, high * factor
        low, high = min(low, high), max(low, high)
        before, after = text[: match.start()], text[match.end():]
        if match.group("length"):
            metres = _LENGTH[_singular(match.group("length"))]
            if match.group("rate"):
                per = match.group("slash") or match.group("per") or "year"
                per_years = _TIME.get(_singular(per), 1.0)
                kind, scale = "rate", metres / per_years
            else:
                kind, scale = "length", metres
        else:
            years = _TIME[_singular(match.group("time"))]
            if _AGE_TAIL.match(after):
                kind = "age"
            elif _RELATIVE_TAIL.match(after):
                continue
            elif _DURATION_LEAD.search(before[-60:]):
                kind = "duration"
            else:
                continue
            scale = years
        found.append(Quantity(kind, low * scale, high * scale, match.group(0).strip(),
                              match.start(), match.end()))
    return found


# Unit words: the amount's kind already says it is a length or a time, and sources
# abbreviate them ("1642 m" for "1,642 metres").
_UNIT_STEMS = {"metre", "meter", "kilom", "centi", "milli", "miles", "feet", "inche", "years", "month",
               "weeks", "hours", "minut", "secon", "annum"}


# Words for the same measure: "8,849 metres tall" and "the 8848 m height" are both a height.
_MEASURE_SYNONYMS = {
    "tall": "heigh", "talle": "heigh", "high": "heigh", "highe": "heigh", "heigh": "heigh", "elevat": "heigh",
    "deep": "deep", "deepe": "deep", "depth": "deep",
    "long": "lengt", "longe": "lengt", "lengt": "lengt",
    "wide": "width", "wider": "width", "wides": "width", "width": "width", "broad": "width",
}


def _stems(text, excluded=()):
    words = {
        word for word in re.findall(r"[a-z]{4,}", text.casefold())
        if word not in _GENERIC
    }
    stems = {_MEASURE_SYNONYMS.get(word[:5], word[:5]) for word in words}
    return {stem for stem in stems if not any(_same_stem(stem, other) for other in excluded)}


def _same_stem(first, second):
    return first.startswith(second) or second.startswith(first)


def _shared(claim_stems, source_stems):
    return sum(1 for stem in claim_stems if any(_same_stem(stem, other) for other in source_stems))


def _clause(text, quantity):
    """The comma or semicolon separated part of the claim that holds the quantity."""
    start = max(text.rfind(",", 0, quantity.start), text.rfind(";", 0, quantity.start)) + 1
    ends = [index for index in (text.find(",", quantity.end), text.find(";", quantity.end)) if index >= 0]
    return text[start: min(ends) if ends else len(text)]


def _factor(claim, source):
    if claim.low > source.high:
        return claim.low / max(source.high, 1e-12)
    if claim.high < source.low:
        return source.low / max(claim.high, 1e-12)
    return 1.0


def compare(claim, sentence, title=""):
    """Comparisons between the claim's amounts and the sentence's amounts of the same kind.

    A sentence only counts when it shares enough content words with the claim's clause
    (words from the article title do not count: every sentence of the page is about it).
    """
    claim_quantities = find_quantities(claim)
    if not claim_quantities:
        return []
    source_quantities = find_quantities(sentence)
    if not source_quantities:
        return []
    title_stems = _stems(title)
    sentence_stems = _stems(sentence, title_stems)
    comparisons = []
    for claimed in claim_quantities:
        clause_stems = _stems(_clause(claim, claimed), title_stems) - _UNIT_STEMS
        # A short claim ("Lake Baikal is about 1,642 metres deep") may have one describing word.
        needed = min(_MIN_SHARED[claimed.kind], max(len(clause_stems), 1))
        if _shared(clause_stems, sentence_stems - _UNIT_STEMS) < needed:
            continue
        for stated in source_quantities:
            if stated.kind != claimed.kind:
                continue
            factor = _factor(claimed, stated)
            if factor >= MISMATCH_FACTOR or factor <= AGREE_FACTOR:
                comparisons.append(Comparison(
                    agrees=factor <= AGREE_FACTOR,
                    factor=factor,
                    claim_text=claimed.text,
                    source_text=stated.text,
                ))
    return comparisons


def mismatch_confidence(factor):
    """0.8 at 10x apart, up to 0.97 at 1000x or more."""
    if math.isinf(factor):
        return 0.97
    return round(min(0.97, 0.8 + 0.085 * (math.log10(factor) - 1)), 4)
