"""What a question asks, as words to look for: the sentence that answers "who composed the Four Seasons?" says
"composed", "composer" or "concertos" close to "Four Seasons". Nothing here comes from a language model's memory."""
import re
from itertools import product

_START = re.compile(r"^\W*(?:(?:in|on|at|of|for|by|to|from|with)\s+)?(?:who|whom|whose|what|which|when|where|how)\b(?:'s|\u2019s)?", re.I)
_EMPTY = frozenset("""a an the is are was were be been do does did has have had of in on at to for by from with and or as it its that this
there their his her which who whom whose what when where how please tell me name many much known called person thing one
kind type sort year date time place people used ever currently now today current get got come came take took give gave during""".split())
# the word asked -> other words that say the same in an article
_SAME = {
    "sang": "sang sung vocals singer performed recorded song", "sung": "sang sung vocals singer performed", "sing": "sang sung vocals singer performed",
    "composed": "composed composer concertos music", "composer": "composed composer", "directed": "directed director", "director": "directed director",
    "produced": "produced producer production", "painted": "painted painting painter", "painter": "painted painting painter",
    "invented": "invented inventor invention", "inventor": "invented inventor invention", "invent": "invented inventor invention",
    "discovered": "discovered discovery discoverer isolated", "discover": "discovered discovery", "founded": "founded founder established",
    "founder": "founded founder established", "established": "founded established", "designed": "designed designer architect", "architect": "designed architect",
    "built": "built constructed commissioned", "wrote": "written wrote author", "written": "written wrote author", "author": "written wrote author",
    "won": "won winners champions defeated winning", "win": "won winners champions defeated", "winner": "won winners champions",
    "woman": "woman female", "female": "woman female", "women": "women female", "played": "played portrayed starring stars", "acted": "played starring",
    "aeroplane": "airplane aeroplane", "airplane": "airplane aeroplane", "ceo": "ceo chief", "headquarters": "headquartered headquarters",
    "headquartered": "headquartered headquarters", "spoken": "spoken official language", "speak": "spoken official", "died": "died death", "die": "died death",
    "born": "born birthplace", "fought": "fought battle", "begin": "began started beginning", "start": "began started", "started": "began started",
    "end": "ended end", "ended": "ended end", "hosted": "hosted held", "host": "hosted held", "held": "held hosted", "located": "located",
    "biggest": "largest biggest", "largest": "largest biggest", "tallest": "tallest highest", "highest": "highest tallest", "longest": "longest",
    "flows": "flows banks river", "flow": "flows banks", "stand": "abbreviation acronym", "stands": "abbreviation acronym", "caused": "caused results deficiency",
    "causes": "caused causes", "lack": "lack deficiency", "abundant": "abundant common", "invention": "invented inventor invention", "sunlight": "sunlight sun",
    "independent": "independence independent", "assassinated": "assassinated killed", "killed": "assassinated killed", "absorb": "absorb consume uptake", "absorbed": "absorb consume uptake",
    "release": "release produce emit", "released": "release produce emit", "gas": "gas dioxide",
}
MOST_QUERIES = 24


def terms(question):
    """The words that carry a question, in order: "who was the first woman prime minister of india?" ->
    ["first", "woman", "prime", "minister", "india"]."""
    rest = _START.sub(" ", question, count=1)
    found = []
    for word in re.findall(r"[^\W_]+(?:-[^\W_]+)*", re.sub(r"['\u2019]s\b", "", rest)):
        if word.casefold() not in _EMPTY and word.casefold() not in found and (len(word) > 1 or word.isdigit()):
            found.append(word.casefold())
    return found[:8]


def said_as(word):
    return _SAME.get(word, word).split()


def near(words, distance=16):
    """A full-text query for articles whose introduction has all these words, or others that say the same, close together."""
    quoted = lambda word: '"' + word.replace('"', "") + '"'
    ways = list(product(*(said_as(word) for word in words)))[:MOST_QUERIES]
    return " OR ".join(f"NEAR({' '.join(map(quoted, way))}, {distance})" if len(way) > 1 else quoted(way[0]) for way in ways)


def looser(words):
    """The same words with one left out, the words that name the thing kept longest."""
    weak = [word for word in words if word in _SAME]
    order = weak + [word for word in words if word not in weak]
    return [[word for word in words if word != left] for left in order] if len(words) > 1 else []


def names_in(question):
    """Runs of two to five words that may be a title, longest first, then the single words."""
    words = re.findall(r"[^\W_]+(?:['\u2019-][^\W_]+)*", _START.sub(" ", question, count=1))
    runs = [" ".join(words[start:start + size]) for size in range(min(6, len(words)), 0, -1) for start in range(len(words) - size + 1)]
    return [run for run in runs if run.split()[0].casefold() not in _EMPTY - {"the", "a"} and run.split()[-1].casefold() not in _EMPTY]


def kind(question):
    """What an answer must hold: "person", "date", "place" or ""."""
    if re.match(r"\W*(?:who|whom|whose)\b", question, re.I):
        return "person"
    if re.match(r"\W*(?:when|(?:in\s+)?(?:what|which)\s+year)\b", question, re.I):
        return "date"
    return "place" if re.match(r"\W*where\b", question, re.I) else ""


def names_somebody(answer, question):
    """Does an answer to "who ...?" hold a name that the question doesn't?"""
    asked = {word.casefold() for word in re.findall(r"[^\W\d_]+", question)}
    names = [word for word in re.findall(r"(?<![\w])[^\W\d_a-z][\w'\u2019.-]*", answer)]
    return any(word.casefold().rstrip(".'\u2019s") not in asked and word.casefold().rstrip(".") not in asked and word not in ("No", "The", "It", "A", "An", "Nobody", "In")
               for word in names)


_NTHS = "first second third fourth fifth sixth seventh eighth ninth tenth only last".split()
_NTH_ASKED = re.compile(rf"\b({'|'.join(_NTHS)})\b(?!\s+(?:world\s+war|lady|name|aid|half|class|edition|season|part|book|battle|republic)\b)", re.I)
_VERB = r"(?:has|have|had|is|are|was|were|flows?|runs?|lies|borders?|contains?|produces?|causes?|holds?|hosts?|makes?|owns?|won|became|made|held|built|gave|wrote|led|\w{3,}ed)"


_PEOPLE = ("person", "people", "man", "men", "human", "humans")
_SOME_CAPITAL = re.compile(r"\b(?:commercial|financial|economic|business|industrial|cultural|judicial|legislative|administrative|former|ancient|old|historic\w*|"
                           r"previous|summer|winter|spiritual|religious|literary|fashion|sports?|educational|tourist|tourism|culinary|textile|diamond|silk|IT|"
                           r"tech\w*|film|entertainment|district|provincial|regional|colonial|medieval|erstwhile|temporary|world|unofficial)\s+capital\b", re.I)


def whole_capital(question, shown):
    """"Cuttack is the commercial capital of Odisha" does not make it the capital of Odisha."""
    if not re.search(r"\bcapital\b", question, re.I) or _SOME_CAPITAL.search(question):
        return True
    return any(re.search(r"\bcapital\b", _SOME_CAPITAL.sub(" ", text), re.I) for text in shown)


def nth_phrase(question):
    """A full-text query for "second president" as a phrase, near the question's other words, or ""."""
    asked = _NTH_ASKED.search(question)
    after = re.match(r"\s+((?:[^\W\d_]+\s+){0,3}?[^\W\d_]+)(?=\s+(?:of|in|to|from|on|at|for|by|with|who|that)\b|\W*$)", question[asked.end():]) if asked else None
    if not after:
        return ""
    phrase = f"{asked[1]} {after[1]}".casefold()
    rest = [word for word in terms(question) if word not in phrase.split()][:2]
    return f"NEAR({' '.join(chr(34) + one + chr(34) for one in [phrase, *rest])}, 16)" if rest else f'"{phrase}"'


def nth_said(question):
    """Does a text say "the second president" of the same thing? None for a question that doesn't ask for the first, second..."""
    asked = _NTH_ASKED.search(question)
    if not asked or kind(question) == "date":
        return None
    after = re.findall(r"[^\W_]+", question[asked.end():])
    thing = next((word.casefold() for word in after if word.casefold() not in _EMPTY - {"person", "people"}), "")
    if not thing:
        return re.compile(rf"\b{asked[1]}\b", re.I)
    forms = "|".join(re.escape(form[:6]) for form in (_PEOPLE if thing in _PEOPLE else said_as(thing)))
    # "the second president", "the first and only Indian", but not "his second term as president"
    return re.compile(rf"\b{asked[1]}\b(?:[\s,-]+(?!(?:term|time|tenure|stint|year|wife|husband|son|daughter|visit|attempt|edition|vice|deputy|by|from|in|to|at|for|under|as|was|were)s?\b)[\w'\u2019-]+){{0,6}}?[\s,-]+(?:{forms})", re.I)


def same_place(question, answer, shown):
    """"Who was the second president?" is only answered by a sentence that says "second president", and an answer that says "second"."""
    close = nth_said(question)
    if close is None:
        return True
    return bool(re.search(rf"\b{_NTH_ASKED.search(question)[1]}\b", answer, re.I)) and any(close.search(text) for text in shown)


def in_full(question, answer):
    """"Jupiter" for "which planet has the Great Red Spot?" -> "Jupiter has the Great Red Spot.", or ""."""
    start = lambda text: text[:1].upper() + text[1:]
    inside = re.match(r"^\W*([\w-]+\s+of\s+)(?:which|what)\s+([\w-]+)\s+(.+?)\W*$", question, re.I)
    if inside:      # "lack of which vitamin causes scurvy?" -> "Lack of vitamin C causes scurvy."
        return f"{start(inside[1])}{answer} {inside[3]}."
    where = re.match(r"^\W*(?:in\s+)?(?:which|what)\s+((?:[\w-]+\s+){1,3}?)(is|are|was|were)\s+(.+?)(?:\s+(?:located|situated|found))?(?:\s+in)?\W*$", question, re.I)
    if where and re.search(r"\b(?:in|located|situated|found)\W*$|^\W*in\s", question, re.I):
        return f"{start(where[3])} {where[2].lower()} in {answer}."
    does = re.match(r"^\W*(?:which|what)\s+((?:[\w-]+\s+){1,3}?)(?:do|does)\s+(.+?)\W*$", question, re.I)
    if does:
        return f"The {does[1]}{does[2]} is {answer[:1] + answer[1:]}."
    plain = re.match(rf"^\W*(?:which|what)\s+(?:(?!(?:do|does|did|can|is|are|was|were)\b)[\w-]+\s+){{1,3}}?({_VERB}\s+.+?)\W*$", question, re.I)
    return f"{start(answer)} {plain[1]}." if plain else ""


def speaks_of(question, shown):
    """Does one of the sentences say what was asked? "Skandagupta, son of Kumaragupta I, was the last great emperor" says
    nothing of who founded the empire."""
    asked = [word for word in terms(question) if word in _SAME]
    stem = lambda word: word[:5]
    return not asked or any(all(any(re.search(rf"\b{re.escape(stem(form))}", text, re.I) for form in said_as(word)) for word in asked[:2])
                            for text in shown)
