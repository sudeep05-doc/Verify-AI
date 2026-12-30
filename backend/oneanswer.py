"""Facts with a single answer, and comparisons: "Vincent van Gogh painted the Mona Lisa", "K2 is taller than Mount Everest".

The subject's own article is silent about such false claims: van Gogh's never says who did not paint what. The answer is
in the article about the other thing (the painting, the office, the tournament). This module only reads text: which claims
have one answer, where it is written, and whether a sentence gives that answer to someone else. No model, no network."""
import re
from collections import namedtuple

Question = namedtuple("Question", "kind subject objects relation")

_THE = re.compile(r"^(?:the|a|an)\s+", re.I)
_SUPERLATIVE = r"(?:first|second|third|largest|biggest|smallest|highest|tallest|longest|deepest|oldest|fastest)"
_NEGATED = re.compile(r"\b(?:not|never|no|n't|nobody|neither|without|one\s+of|among|partly|also|co-?\w+)\b|n't\b", re.I)

# verb in the claim -> how an article about the work says it
_MADE = {
    "painted": r"paint(?:ed|ing)s?\b",
    "sculpted": r"sculpt(?:ed|ure)\b|statue\b",
    "composed": r"compos(?:ed|ition)\b|(?:opera|symphony|ballet|concerto)\b",
    "wrote": r"written\b|(?:novel|novella|book|play|tragedy|comedy|poem|epic|short\s+story)\b",
    "authored": r"written\b|(?:novel|novella|book|play|tragedy|comedy|poem|epic|short\s+story)\b",
    "directed": r"directed\b",
    "invented": r"invented\b",
    "discovered": r"discovered\b",
}
_ATTRIBUTION = re.compile(rf"^(?P<who>[A-Z][^,;]*?)\s+(?P<verb>{'|'.join(_MADE)})\s+(?P<what>[^,;]+?)[.!]*$")
_THE_ONE = re.compile(rf"^(?P<who>.+?)\s+(?:is|was|became)\s+the\s+(?P<what>{_SUPERLATIVE}\b.+?)[.!]*$", re.I)
_CAPITAL = re.compile(r"^(?P<who>.+?)\s+is\s+the\s+capital(?:\s+city)?\s+of\s+(?P<what>[^,;]+?)[.!]*$", re.I)
_WINNER = re.compile(r"^(?P<who>.+?)\s+won\s+the\s+(?P<what>[^,;]*\b(?:1[89]|20)\d\d\b[^,;]*?)[.!]*$")


def question(claim):
    """The single-answer question a claim answers, or None. `objects` are phrases to look for an article about."""
    claim = claim.strip()
    if _NEGATED.search(claim):
        return None
    if match := _CAPITAL.match(claim):
        return Question("capital", match["who"], [_THE.sub("", match["what"])], r"\bcapital\b")
    if match := _WINNER.match(claim):
        return Question("winner", match["who"], [match["what"]], r"\b(?:won|winners?|champions?|defeat\w*|beat\w*|victory|title)\b")
    if match := _ATTRIBUTION.match(claim):
        return Question("made", match["who"], [match["what"], _THE.sub("", match["what"])], _MADE[match["verb"]])
    if match := _THE_ONE.match(claim):
        what = match["what"]
        rank, rest = what.split(None, 1) if " " in what else (what, "")
        # "first president of India" -> the article "President of India"
        return Question("the_one", match["who"], [rest], rf"\b{re.escape(rank)}\b") if rest else None
    return None


def surname(name):
    """The word a text uses for a person or place later on: "Gogh" for "Vincent van Gogh"."""
    words = re.findall(r"[^\W\d_][\w'\u2019-]*", _THE.sub("", re.sub(r"\s*\([^)]*\)", "", name)))
    return words[-1] if words else ""


def names(text, who):
    """True if the text names `who` by any part of the name: "Leonardo's assistant" is about Leonardo da Vinci. A part
    that opens someone else's name does not count: "Vincent Delieuvin" is not Vincent van Gogh."""
    words = [word for word in re.findall(r"[^\W\d_][\w'\u2019-]*", _THE.sub("", who)) if len(word) > 3 and word[0].isupper()]
    for word in words or [surname(who)]:
        for match in re.finditer(rf"\b{re.escape(word)}\b", text, re.I) if word else ():
            following = re.match(r"\s+([A-Z][\w'\u2019-]+)", text[match.end():])
            if word == surname(who) or not following or following[1].casefold() in who.casefold():
                return True
    return False


_CLAUSES = re.compile(r";\s+|,?\s+(?:while|whereas|although|but)\s+", re.I)


_BEATEN = r"(?:beat(?:ing|en)?|defeat(?:ed|ing|s)?|over|against|runners?-up)\s+(?:\w+\s+){0,3}?"


def gives_it_to_another(asked, sentence):
    """True if the sentence answers the question without naming the claim's subject as the answer."""
    # "Canberra is the nation's capital, while its most populous cities are Sydney and Melbourne"
    clause = next((part for part in _CLAUSES.split(sentence) if re.search(asked.relation, part, re.I)), "")
    if not clause or _HEDGED.search(sentence):
        return False
    if asked.kind == "made" and not re.search(r"\bby\b", sentence):
        return False
    if asked.kind == "winner":      # "Germany won the tournament, beating Argentina 1-0"
        sentence = re.sub(rf"\b{_BEATEN}{re.escape(surname(asked.subject))}\b", " ", sentence, flags=re.I)
    return not names(clause if asked.kind == "capital" else sentence, asked.subject)


def lost_the_final(asked, sentence):
    """"In the final, Germany defeated Argentina 1-0": Argentina did not win."""
    return (asked.kind == "winner" and re.search(r"(?<!semi-)(?<!semi)(?<!quarter-)\bfinal\b", sentence, re.I)
            and not re.search(r"\bsemi-?finals?\b|\bquarter-?finals?\b", sentence, re.I)
            and re.search(rf"\b{_BEATEN}{re.escape(surname(asked.subject))}\b", sentence, re.I) is not None)


def settled_long_ago(claim):
    """"was the first president of India" never changes, unlike "is the president of India"."""
    match = _THE_ONE.match(claim.strip())
    return bool(match and re.search(r"\b(?:was|became)\s+the\s+(?:first|second|third)\b", claim, re.I))


def credits_subject(asked, sentences):
    """True if the article itself links the subject to the answer somewhere, so silence elsewhere proves nothing."""
    return asked.kind != "winner" and any(
        re.search(asked.relation, clause, re.I) and names(clause, asked.subject)
        for sentence in sentences for clause in (_CLAUSES.split(sentence) if asked.kind == "capital" else [sentence]))


_HEDGED = re.compile(r"\b(?:believed|thought|alleged\w*|disputed|claimed|attributed|possibly|perhaps|may\s+have|might\s+have|"
                     r"some\s+(?:sources|scholars|historians)|contested|debated?|if)\b", re.I)

# ---- comparisons ----------------------------------------------------------------------------------------------------
_WORSE = {"smaller", "shorter", "lower", "shallower"}
_SCALES = {
    "size": ({"bigger", "larger", "smaller"}, {"largest": 1, "biggest": 1, "smallest": -1}),
    "height": ({"taller", "higher", "shorter", "lower"}, {"highest": 1, "tallest": 1, "lowest": -1}),
    "length": ({"longer", "shorter"}, {"longest": 1, "shortest": -1}),
    "depth": ({"deeper", "shallower"}, {"deepest": 1, "shallowest": -1}),
}
_COMPARED = re.compile(
    r"^(?P<a>[^,;]+?)\s+(?:is|are)\s+(?P<neg>not\s+)?(?:much\s+|far\s+|slightly\s+)?"
    r"(?P<how>bigger|larger|smaller|taller|higher|shorter|lower|longer|deeper|shallower)\s+(?:in\s+(?:size|area|height|length|depth)\s+)?than\s+(?P<b>[^,;]+?)[.!]*$", re.I)
_ORDINALS = {"second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10}
_RANK = re.compile(rf"\b(?:(?P<nth>{'|'.join(_ORDINALS)}|\d+(?:st|nd|rd|th))[\s-]+)?"
                   r"(?P<top>largest|biggest|smallest|highest|tallest|lowest|longest|shortest|deepest|shallowest)\b(?P<rest>[^.;]*)", re.I)
_EVERY_RANK = re.compile(_RANK.pattern.replace("(?P<rest>[^.;]*)", "(?=(?P<rest>[^.;]*))"), re.I)
_KINDS = ("planet", "mountain", "ocean", "country", "continent", "river", "lake", "island", "desert", "sea", "building", "animal", "bird")
_WHOLE_WORLD = re.compile(r"\b(?:world|earth|overall|solar\s+system|planet)(?:'s|\u2019s)?\b", re.I)

Comparison = namedtuple("Comparison", "a b scale a_is_more")


def comparison(claim):
    match = _COMPARED.match(claim.strip())
    if not match or match["neg"]:
        return None
    how = match["how"].lower()
    scales = [name for name, (words, _) in _SCALES.items() if how in words]
    return Comparison(_THE.sub("", match["a"]), _THE.sub("", match["b"]), scales, how not in _WORSE)


def _kinds(sentence):
    return {kind for kind in _KINDS if re.search(rf"\b{kind}(?:s|ic\s+divisions)?\b", sentence, re.I)
            or (kind == "country" and re.search(r"\bcountries\b", sentence, re.I))}


def world_rank(sentences, scale, every=False):
    """[(place counted from the top, sentence, kinds)] for "K2 is the second-highest mountain on Earth"; from the bottom
    the place is negative. every: also a second rank in one sentence. Only ranks among everything of that kind in the world count, not "largest city in Australia"."""
    found, tops = [], _SCALES[scale][1]
    for sentence in sentences:
        for match in (_EVERY_RANK if every else _RANK).finditer(sentence):
            sign = tops.get(match["top"].lower())
            if not sign or not _kinds(sentence):
                continue
            before = sentence[max(0, match.start() - 25):match.start()]
            if not (_WHOLE_WORLD.search(match["rest"][:70]) or re.search(r"(?:world|earth|planet)['\u2019]s\s+$", before, re.I)):
                continue
            if re.search(r"\bby\s+(?:population|gdp|nominal|number)|\bpopul|\beconom", match["rest"][:60], re.I):
                continue
            nth = (match["nth"] or "").lower()
            place = _ORDINALS.get(nth) or (int(re.sub(r"\D", "", nth)) if nth else 1)
            found.append((sign * place, sentence, _kinds(sentence)))
    return found


def compare(asked, a_lead, b_lead):
    """(True if A is more than B, the deciding sentence, "a" or "b") from the two articles' opening sentences, or None."""
    for scale in asked.scale:
        a, b = world_rank(a_lead, scale), world_rank(b_lead, scale)
        for x, from_a, kinds_a in a:
            for y, from_b, kinds_b in b:
                if kinds_a & kinds_b and x != y:
                    if (x > 0) != (y > 0):
                        return x > 0, from_a, "a"
                    return x < y, *((from_a, "a") if abs(x) > abs(y) else (from_b, "b"))
        for own, other, side in ((a, b_lead, "a"), (b, a_lead, "b")):
            for place, sentence, kinds in own:
                # "Jupiter is the largest planet" settles it against any other planet, not against the Sun.
                if abs(place) == 1 and other and kinds & _kinds(other[0]):
                    return (place > 0) == (side == "a"), sentence, side
    return None


# ---- what orbits what -----------------------------------------------------------------------------------------------
_ORBITS = r"(?:orbits?|revolves?\s+around|circles?|goes\s+around|moves\s+around|travels\s+around)"
_ORBIT_CLAIM = re.compile(rf"^(?:the\s+)?(?P<a>[\w'\u2019-]+(?:\s+[\w'\u2019-]+)?)\s+{_ORBITS}\s+(?:the\s+)?(?P<b>[\w'\u2019-]+(?:\s+[\w'\u2019-]+)?)[.!]*$", re.I)


def orbit(claim):
    """("Sun", "Earth") for "The Sun revolves around the Earth", else None."""
    match = _ORBIT_CLAIM.match(claim.strip())
    return (match["a"], match["b"]) if match and not _NEGATED.search(claim) and match["a"].casefold() != match["b"].casefold() else None


def orbit_stated(a, b, sentences):
    """The sentence that says in so many words that `a` orbits `b`: "Earth orbits the Sun every 365.2564 ... days"."""
    said = re.compile(rf"(?:^|\b(?:the|as|that|because|while)\s+|,\s+){re.escape(a)}\s+{_ORBITS}\s+(?:the\s+)?{re.escape(b)}\b", re.I)
    doubted = re.compile(r"\b(?:geocentric|believed|thought|model|models|theory|appears?|if|not|myth|claimed)\b", re.I)
    return next((sentence for sentence in sentences if said.search(sentence) and not doubted.search(sentence)), "")
