"""How tall, high, long, deep or wide something is: "How tall is the Eiffel Tower in feet?".

The number comes from the thing's own article, where the record (Wikidata) agrees with it, so neither a copy of the tower in
Texas nor its height in 1889 can answer. "in feet" is the unit to answer in, and the sum is shown when the source uses another.
This module only reads text and calculates. No model, no network."""
import re
from collections import namedtuple

Measured = namedtuple("Measured", "kind subject unit")       # kind: "tall", "high", "long", "deep" or "wide"; unit: "feet" or ""
Given = namedtuple("Given", "metres number unit sentence")      # what one sentence says: 330.0, "330", "m"

_UNITS = [(r"km|kilomet(?:re|er)s?", "kilometres", 1000), (r"cm|centimet(?:re|er)s?", "centimetres", .01), (r"m|met(?:re|er)s?", "metres", 1),
          (r"ft|feet|foot", "feet", .3048), (r"mi|miles?", "miles", 1609.344), (r"inch(?:es)?", "inches", .0254), (r"yards?", "yards", .9144)]
_UNIT = "|".join(pattern for pattern, _, _ in _UNITS)
_NUMBER = r"(?<![\d.,])(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
_KINDS = {      # kind: (noun in questions, words beside the number)
    "tall": (r"height", r"tall|high|heights?"),
    "high": (r"elevation|altitude", r"high|tall|heights?|elevation|altitude|above\s+(?:mean\s+)?sea\s+level"),
    "long": (r"length", r"long|lengths?"), "deep": (r"depth", r"deep|depths?"), "wide": (r"width", r"wide|widths?"),
}
RECORDS = {"tall": ("P2048", "P2044"), "high": ("P2048", "P2044"), "long": ("P2043",), "deep": ("P4511",), "wide": ("P2049",)}
FULL_NAMES = {"tall": "Mount {}", "high": "Mount {}", "long": "{} River", "deep": "Lake {}"}      # "Kilimanjaro", "Ganges", "Baikal"
RECORD_UNITS = {"Q11573": 1, "Q3710": .3048, "Q828224": 1000, "Q174728": .01, "Q253276": 1609.344, "Q218593": .0254, "Q482798": .9144}

_START = re.compile(r"^\W*(?:(?:so|and|but|no|ok(?:ay)?|well|actually|sorry|please|i\s+(?:mean|meant|asked|am\s+asking)(?:\s+(?:about|for))?|"
                    r"(?:can|could)\s+you\s+tell\s+me|tell\s+me|give\s+me|i\s+want\s+(?:to\s+know)?)\b[\s,:]*)+", re.I)
_IN_UNIT = re.compile(rf"\s*,?\s*\(?\bin\s+(?:the\s+)?(?P<unit>{_UNIT})\b\)?", re.I)
_NOUN = "|".join(noun for noun, _ in _KINDS.values())
_SIZE = r"(?:exact|total|actual|current|full|official|maximum|max|average|overall)\s+"
_QUESTIONS = [re.compile(pattern, re.I) for pattern in (
    rf"^how\s+(?P<how>{'|'.join(_KINDS)})\s+(?:is|are|was|were)\s+(?P<subject>.+)$",
    rf"^(?:what(?:['\u2019]?s|\s+(?:is|are|was))\s+)?(?:the\s+)?(?:{_SIZE})?(?P<noun>{_NOUN})\s+of\s+(?P<subject>.+)$",
    rf"^(?:what(?:['\u2019]?s|\s+(?:is|are|was))\s+)?(?P<subject>[^?]+?)(?:['\u2019]s)?\s+(?:{_SIZE})?(?P<noun>{_NOUN})$",
)]
_NOT_A_THING = re.compile(r"^(?:it|its|this|that|these|those|they|he|she|there|you|your|my|i|me|we|his|her|their|what|which|who|how|when|where|why|average|normal|"
                          r"minimum|ideal|a|an)\b|\b(?:average|you|your)\b", re.I)


OPENING = 6          # sentences: an article starts with what matters most about its subject


def unit_name(word):
    return next((name for pattern, name, _ in _UNITS if re.fullmatch(pattern, word, re.I)), "")


def _metres(word):
    return next((size for pattern, name, size in _UNITS if name == word or re.fullmatch(pattern, word, re.I)), None)


def without_start(message):
    """"i mean Eiffel tower height in feet ?" asks for the "Eiffel tower height in feet"."""
    return _START.sub("", message)


def _without_unit(text):
    unit = _IN_UNIT.search(text)
    return (_IN_UNIT.sub("", text).strip(" ,"), unit_name(unit["unit"])) if unit else (text, "")


def asked(question):
    """What size of what does the message ask for? None for anything else."""
    text = re.sub(r"\s+", " ", without_start(question)).strip().rstrip("?!. ")
    if len(text) > 120 or re.search(r"[.?!]\s+\w", text):
        return None
    text, unit = _without_unit(text)
    for pattern in _QUESTIONS:
        match = pattern.match(text)
        if not match:
            continue
        subject = match["subject"].strip(" ,")
        if not subject or _NOT_A_THING.search(re.sub(r"^the\s+", "", subject, flags=re.I)) or re.search(r"\b(?:is|are|was|were|than|and|or|from|to)\b", subject, re.I):
            return None
        how = (match.groupdict().get("how") or "").lower()
        kind = how or next(kind for kind, (noun, _) in _KINDS.items() if re.fullmatch(noun, match["noun"], re.I))
        return Measured(kind, subject, unit)
    return None


def without_unit(question):
    """"How far is the Moon in miles?" -> "How far is the Moon?": a source may give kilometres."""
    return _without_unit(question)[0]


def unit_asked(question):
    """The unit a question wants: "How far is the Moon in miles?" -> "miles"."""
    return _without_unit(question)[1]


def continued(message, before=()):
    """"in feet ?" after "How tall is the Eiffel Tower?" -> "How tall is the Eiffel Tower in feet?", or ""."""
    text = re.sub(r"\s+", " ", without_start(message)).strip().rstrip("?!. ")
    match = re.fullmatch(rf"(?:(?:what|how)\s+about\s+)?in\s+(?P<unit>{_UNIT})", text, re.I)
    if not match:
        return ""
    for said in [*reversed(list(before)[-4:])]:
        if was := asked(said):
            return question(was._replace(unit=unit_name(match["unit"])))
    return ""


def question(size):
    """The same question in plain order: "How tall is the Eiffel Tower in feet?"."""
    return f"How {size.kind} is {size.subject}{' in ' + size.unit if size.unit else ''}?"


def names(subject):
    """[(name, place)] to look up: "Eiffel Tower in paris" is also the "Eiffel Tower", if that stands in Paris."""
    subject = re.sub(r"^the\s+", "", subject, flags=re.I)
    short = re.match(r"(?P<name>.+?)\s*(?:,|\b(?:in|at|near)\b)\s*(?:the\s+)?(?P<place>[^,].*)$", subject, re.I)
    return [(subject, "")] + ([(short["name"], short["place"])] if short else [])


_DOUBTED = re.compile(r"\banomal|\bclaimed\s+to\b|\b(?:dis|un)prov|\bmistak|\bincorrect|\bwrong|\brevised\s+to|\bwas\s+then\b|\bprevious(?:ly)?\b", re.I)
_PART = re.compile(
    r"\b(?:first|second|third|upper|lower|top)\s+(?:level|floor|platform|stage)|\bfloor\b|(?<!sea )\blevel\b|\bspans?\b|\bpedestal|\bclearance|\bwalls?\s+(?:is|are)|\beach\b|\bincreas|\badd(?:s|ed|ing)?\b|"
    r"\bplan(?:s|ned)?\b|\bpropos|\boriginal|\bprior\b|\bformerly|\bwould\b|\bonce\b|\bmodel\b|\breplica|\bhands?\b|\bcables?\b|\brooms?\b|\bdoors?\b|\bwindows?\b|\bjump|\bdive[sd]?\b|\bfell\b|"
    r"\bprominence|\bexpedition|\bsurvey|\bbelieved\b|\bplinth|\bplatform|\bwould\s+have|\bbase\b|\bshort(?:er|est)|\btaller\s+than|\btributar|\bdelta\b|\bsection|\bstretch\s+of|\bpart\s+of\s+(?:the|its)|\bportion", re.I)
_BODY = ("tower|building|structure|statue|bridge|mountain|peak|summit|river|canal|lake|trench|monument|dam|waterfalls?|falls|wall|reef|minaret|minar|skyscraper|temple|mausoleum|"
         "obelisk|canyon|valley|ocean|sea|strait|tunnel|railway|road|highway|volcano|pyramid|arch|cathedral|church|mosque|wheel|stadium|ship|hill|towers")


def _pattern(kind):
    words, number = _KINDS[kind][1], rf"(?P<number>{_NUMBER})\s*-?(?P<unit>{_UNIT})\b"
    nouns = "|".join(word for word in words.split("|") if re.match(r"height|elevation|altitude|length|depth|width", word))
    about = r"(?:(?:about|around|approximately|roughly|nearly|almost|over|some|just|an?|estimated|recorded|recognized|measured|between|to|at|is|was|of|stands|reaches|a)\s+)*"
    return [re.compile(pattern, re.I) for pattern in (
        rf"\b{number}(?:\s*\([^)]*\))?(?:\s+(?:in|of))?(?:\s+(?:total|maximum|overall))?\s+(?:{words})\b",
        rf"\b(?:{nouns})\b(?:\s+(?:of|from|for)\s+(?:the\s+)?[\w' -]{{1,60}}?)?\s*,?\s*{about}(?:miles?\s*|kilomet(?:re|er)\s*)?\(?{number}")]


def given(kind, title, sentences):
    """[(Given, clear, opening?)] in the order of the article: every size of this kind it states. clear: the sentence is about the thing itself
    ("The tower is 330 m tall"), not a part of it, a plan or something else."""
    own = "|".join([re.escape(re.sub(r"\s*\(.*\)$", "", title)), rf"{re.escape(title.split()[-1])}"])
    start = re.compile(rf"^(?:[^,.]{{0,40}},\s+)?(?:the\s+)?(?:{own}|{_BODY}|it|they|its|(?:{_SIZE})?(?:{_NOUN}))\b|^(?:at|with|standing|rising)\s"
                       rf"|^[^.;]{{0,90}},\s+(?:it|the\s+(?:{_BODY}))\s+(?:is|was|has)\b", re.I)
    named = re.compile(rf"^the\s+(?:{_SIZE})?(?:{_KINDS[kind][0]})\s+of\s+(?:the\s+)?(?:{own})\b[^,;]{{0,40}}?\s(?:is|was)\s", re.I)
    found = []
    for place, sentence in enumerate(sentences):
        sentence = re.split(r"\n", sentence)[-1].strip()       # a heading stands in front of its first sentence
        for pattern in _pattern(kind):
            for match in pattern.finditer(sentence):
                size = float(match["number"].replace(",", "")) * _metres(match["unit"])
                near = sentence[max(0, match.start() - 60):match.end() + 25]
                # "a 6 m high square plinth" is the size of the plinth.
                other = re.search(r"\ban?\s*$", sentence[:match.start()], re.I) and re.match(r"\s+(?!and\b|or\b|in\b|at\b|to\b|with\b)\w", sentence[match.end():])
                clear = not other and bool(start.match(sentence)) and not _PART.search(near) and (place < 60 or bool(named.match(sentence)))
                # A doubted size is no answer, and a record that repeats it isn't either: it counts as said, but never as clear.
                doubted = bool(_DOUBTED.search(sentence))
                found.append((Given(size, match["number"], match["unit"], sentence), None if doubted else clear, doubted or place < OPENING))
    return found


def best(found, recorded):
    """The size to answer with. recorded: [(metres, preferred?)]. The article and the record must agree, and a record that is
    marked as the current one decides; without a record only a clear sentence counts, and only if no other clear one differs."""
    close = lambda one, other, apart=1.03: max(one, other) <= apart * min(one, other)
    top = [size for size, preferred in recorded if preferred] or [size for size, _ in recorded]
    for want_clear in (True, False):
        agreeing = [(one, size) for one, clear, _ in found if clear or (clear is not None and not want_clear) for size in top if close(one.metres, size)]
        if agreeing:
            return min(agreeing, key=lambda pair: abs(pair[0].metres - pair[1]) / pair[1])[0]
    clear = [(one, opening) for one, good, opening in found if good]
    if any(preferred for _, preferred in recorded) or not clear:
        return None
    first, opening = clear[0]      # later on, "It is 7 ft tall" is about the clock face
    same = [close(first.metres, one.metres, 1.1) for one, _ in clear[1:5]]
    return first if opening or all(same) or any(same[:1]) else None


def on_record(kind, title, recorded):
    """Given() for a size that only the record states, if it states one: "The height of Taj Mahal is 73 metres."."""
    top = {size for size, preferred in recorded if preferred} or {size for size, _ in recorded}
    if len(top) != 1:
        return None
    size = top.pop()
    number, unit = (size / 1000, "kilometres") if size >= 10_000 else (size, "metres")
    number = f"{number:,.2f}".rstrip("0").rstrip(".")
    return Given(size, number, unit, f"The {_KINDS[kind][0].split('|')[0]} of {title} is {number} {unit}.")


def differs(answer, recorded):
    """(a remark, how many times bigger or smaller) when the record gives another size than the answer, else ("", 1)."""
    found, size = list(_LENGTH.finditer(answer)), on_record("long", "", recorded)
    if not found or not size or found[0]["scale"]:
        return "", 1
    said = float(found[0]["number"].replace(",", "")) * _metres(found[0]["unit"])
    apart = max(said, size.metres) / max(min(said, size.metres), 1e-9)
    return ("", 1) if apart <= 1.05 else (f"Sources differ: Wikidata gives {size.number} {size.unit}.", apart)


def _written(number, unit):
    digits = number.replace(",", "")
    whole = f"{int(digits.partition('.')[0]):,}" + (f".{digits.partition('.')[2]}" if "." in digits else "")
    return f"{whole} {unit_name(unit)}"


def statement(kind, title, found, the=False, many=False):
    """"The Eiffel Tower is 330 metres tall.": the source's own number, which the evidence check then reads."""
    return f"{'The ' if the else ''}{title} {'are' if many else 'is'} {_written(found.number, found.unit)} {kind}."


_LENGTH = re.compile(rf"(?P<number>{_NUMBER})(?P<scale>\s+(?:million|billion))?(?P<gap>\s*-?)(?P<unit>{_UNIT})\b")


def converted(answer, unit):
    """(the answer in the unit asked for, how it was worked out), or None when it already is or can't be.
    "... is 330 metres tall." -> "... is about 1,083 feet (330 metres) tall." """
    sizes = list(_LENGTH.finditer(answer))
    if not unit or not sizes or any(unit_name(one["unit"]) == unit for one in sizes):
        return None

    def into(one):
        scale = {"million": 1e6, "billion": 1e9}.get((one["scale"] or "").strip().lower(), 1)
        value = float(one["number"].replace(",", "")) * scale * _metres(one["unit"]) / _metres(unit)
        said = f"{value:,.0f}" if value >= 100 else f"{value:,.1f}".removesuffix(".0") if value >= 1 else f"{value:.2g}"
        return said, f"{one['number']}{one['scale'] or ''} {unit_name(one['unit'])}"
    text, end = "", 0
    for one in sizes:       # "30 m high, excluding its 8 m pedestal" has two
        said, source = into(one)
        before = re.sub(r"\b(?:about|approximately|around|roughly)\s*$", "", answer[end:one.start()])
        plain = one is not sizes[0] or re.search(r"\b(?:over|under|nearly|almost|than|to|least)\s*$", before)
        text, end = f"{text}{before}{'' if plain else 'about '}{said} {unit} ({source})", one.end()
    said, source = into(sizes[0])
    return text + answer[end:], f"The source says {source}. We converted it to {unit}: about {said}."
