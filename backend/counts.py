"""How many: "India has 28 states", "Spiders have six legs", "Brazil has won the FIFA World Cup five times".

This module only reads text: what a claim counts, and which sentences of an article count the same thing. The NLI models
then judge those sentences (detector._counted). No model, no network."""
import re
from collections import namedtuple

Count = namedtuple("Count", "subject number noun bound event")     # bound: "", "more" or "less"; event: "FIFA World Cup"

_UNITS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
          "eighteen nineteen").split()
_TENS = {word: 10 * place for place, word in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
_WORD = rf"(?:(?:{'|'.join(_TENS)})(?:-(?:{'|'.join(_UNITS[1:10])}))?|{'|'.join(_UNITS[1:])})"
_NUMBER = rf"(?<![\d.,])(?:\d{{1,3}}(?:,\d{{3}})+|\d+)(?![\d]|[.,]\d)|\b{_WORD}\b"
_BOUNDS = {"more than": "more", "over": "more", "at least": "more", "less than": "less", "fewer than": "less", "under": "less"}
_LEAD = rf"(?:(?P<bound>{'|'.join(_BOUNDS)})\s+|(?:exactly|only|about|around|a\s+total\s+of)\s+)?"
_HAS = re.compile(
    rf"^(?P<subject>[^,;]+?)\s+(?:(?:typically|usually|normally|generally|always)\s+)?"
    rf"(?:has|have|had|contains?|consists?\s+of|comprises?|is\s+made\s+up\s+of)\s+{_LEAD}"
    rf"(?P<n>{_NUMBER})\s+(?P<thing>[a-z][a-z-]*(?:\s+[a-z][a-z-]*)*)[.!]*$", re.I)
_WON = re.compile(rf"^(?P<subject>[^,;]+?)\s+(?:has\s+|have\s+)?won\s+(?:the\s+)?(?P<event>[^,;]+?)\s+(?P<n>{_NUMBER})\s+times[.!]*$", re.I)
_STOP = re.compile(r"\s+(?:on|in|of|by|at|for|per|with|from|to|and|or|that|who|which|during|each)\b.*$", re.I)
_MEASURES = re.compile(r"^(?:metres?|meters?|km|kilomet\w+|miles?|feet|foot|inch\w*|kg|kilos?|tonnes?|tons?|degrees?|percent|million|billion|"
                       r"thousand|hundred|years?|people|inhabitants|residents|dollars|rupees|crores?|lakhs?|minutes?|hours?|seconds?)$", re.I)
_NEGATED = re.compile(r"\b(?:not|never|no|nor|neither)\b|n't\b", re.I)


def number(token):
    token = token.casefold().replace(",", "")
    if token.isdigit():
        return int(token)
    tens, _, unit = token.partition("-")
    return _TENS[tens] + (_UNITS.index(unit) if unit else 0) if tens in _TENS else _UNITS.index(token)


def _stem(noun):
    noun = noun.casefold()
    return noun[:-3] if noun.endswith("ies") else noun[:-1] if noun.endswith("s") and not noun.endswith("ss") else noun


def counted(claim):
    """What the claim counts, or None. Measurements and populations are left to quantities.py."""
    claim = claim.strip()
    if _NEGATED.search(claim):
        return None
    if match := _WON.match(claim):
        return Count(match["subject"], number(match["n"]), "times", "", match["event"])
    match = _HAS.match(claim)
    noun = _STOP.sub("", match["thing"]).split()[-1] if match else ""
    if not match or _MEASURES.match(noun) or _MEASURES.match(match["thing"].split()[0]):
        return None
    return Count(re.sub(r"^(?:the|an?|every|each|all)\s+", "", match["subject"], flags=re.I), number(match["n"]), noun,
                 _BOUNDS.get(re.sub(r"\s+", " ", (match["bound"] or "").casefold()), ""), "")


def numbers_given(asked, sentence):
    """The numbers a sentence gives for the same thing: {50} for "consisting of 50 states" when states are counted."""
    if asked.event:
        thing = r"(?:times|titles|(?:world\s+)?championships|wins|victories|trophies)"
        if not re.search(rf"\b{re.escape(asked.subject)}\b", sentence, re.I):
            return set()
    else:
        thing = rf"{re.escape(_stem(asked.noun))}(?:s|es|y|ies)?"
    # "23 pairs of chromosomes" is 46; "two types of tissue" says nothing about how many tissues there are.
    pairs = {2 * number(match["n"]) for match in re.finditer(rf"(?P<n>{_NUMBER})\s+pairs\s+of\s+(?:[a-z][a-z-]*\s+)?{thing}\b", sentence, re.I)}
    return pairs | {number(match["n"]) for match in re.finditer(
        rf"(?P<n>{_NUMBER})[\s-]+(?:(?!of\b|and\b|or\b)[a-z][a-z-]*\s+){{0,2}}{thing}\b", sentence, re.I)}


def fits(asked, given):
    """True if a number found in an article agrees with the claim."""
    return given > asked.number if asked.bound == "more" else given < asked.number if asked.bound == "less" else given == asked.number


def article_names(asked):
    """Titles of articles likely to give the number, best first."""
    if asked.event:
        return [asked.event, f"{asked.subject} national football team"]
    subject, plural = asked.subject, asked.noun
    one = subject[:-1] if subject.casefold().endswith("s") and not subject.casefold().endswith("ss") else subject
    names = [subject, one, f"{plural} of {subject}", f"{plural} of the {subject}", f"{one} {plural}", f"{one} {_stem(plural)}"]
    if " " in one and one == one.lower():       # "cricket team" -> "Cricket"
        names.append(one.rsplit(" ", 1)[0])
    return list(dict.fromkeys(names))
