"""Who holds an office now. An old report ("Amazon CEO Jeff Bezos revealed ...") says nothing about today; the opening of a
person's own article does: "served as the 23rd prime minister of Canada from 2015 to 2025". Text only; detector.py looks it up."""
import re
from typing import NamedTuple

_ROLES = {
    "ceo": r"chief\s+executive(?:\s+officer)?(?:\s*\(CEO\))?|CEO",
    "prime minister": r"prime\s+minister|PM", "chief minister": r"chief\s+minister|CM", "president": r"president", "vice president": r"vice[\s-]president",
    "governor": r"governor", "mayor": r"mayor", "chancellor": r"chancellor", "king": r"king", "queen": r"queen", "emperor": r"emperor",
    "chairman": r"chair(?:man|person|woman)?", "secretary general": r"secretary[\s-]general", "director general": r"director[\s-]general",
    "chief justice": r"chief\s+justice", "speaker": r"speaker", "premier": r"premier", "first minister": r"first\s+minister", "taoiseach": r"taoiseach",
}
_PORTFOLIO = r"finance|home(?:\s+affairs)?|defen[cs]e|external\s+affairs|foreign(?:\s+affairs)?|education|health|railways?|law|interior|agriculture|labou?r|justice|energy"
_ANY_ROLE = "|".join([rf"(?:{_PORTFOLIO})\s+minister", rf"minister\s+(?:of|for)\s+(?:{_PORTFOLIO})",
                      *sorted((f"(?:{text})" for text in _ROLES.values()), key=len, reverse=True)])
_NOW = r"(?:(?:the\s+)?(?:current|present|sitting|incumbent|new)\s+)?"
_ASKED = re.compile(rf"^\W*who(?:'s|\u2019s|\s+is)\s+(?:currently\s+|now\s+)?(?:the\s+)?{_NOW}(?:(?P<owner>[\w.&' -]+?)(?:'s|\u2019s)\s+{_NOW})?(?P<role>{_ANY_ROLE})"
                    rf"(?:\s+(?:of|at|for|in)\s+(?:the\s+)?(?P<org>[\w.&,'\u2019 -]+?))?(?:\s+(?:now|today|currently|at\s+present))?\W*$", re.I)
_CLAIMED = re.compile(rf"^(?P<who>[A-Z][\w.'\u2019 -]+?)\s+is\s+(?:currently\s+|now\s+|still\s+)?(?:the\s+)?{_NOW}(?:(?P<owner>[\w.&' -]+?)(?:'s|\u2019s)\s+{_NOW})?(?P<role>{_ANY_ROLE})"
                      rf"(?:\s+(?:of|at|for)\s+(?:the\s+)?(?P<org>[\w.&,'\u2019 -]+?))?(?:\s+(?:now|today|currently))?\W*$", re.I)
_PAST = re.compile(r"\b(?:former|formerly|ex|erstwhile|previously|past|later?)\b[\w\s-]{0,40}$", re.I)
_VERB = re.compile(r"\b(?P<now>is|are|serves|serving|has\s+(?:\w+\s+)?served|has\s+(?:\w+\s+)?been|heads|leads|became)\b|\b(?P<then>was|were|served|had\s+been)\b", re.I)
_TIME = rf"(?:(?:\d{{1,2}}\s+)?(?:[A-Z][a-z]+\s+)?(?:\d{{1,2}},?\s+)?(?:1[6-9]|20)\d\d)"
_ENDED = re.compile(rf"^[^.;]{{0,90}}?(?:\bfrom\s+{_TIME},?\s+(?:to|until|till)\s+(?!(?:the\s+)?present\b|now\b)|\bbetween\s+{_TIME}\s+and\b|\b(?:until|till)\s+(?:his|her|their|{_TIME})"
                    rf"|\(?{_TIME}\s*[\u2013-]\s*{_TIME})")
_SINCE = re.compile(rf"^[^.;]{{0,110}}?\bsince\s+(?:the\s+)?(?:\w+\s+)?{_TIME}")
_ADJECTIVE = {"india": "indian", "france": "french", "germany": "german", "japan": "japanese", "canada": "canadian", "australia": "australian", "pakistan": "pakistani",
              "china": "chinese", "russia": "russian", "italy": "italian", "spain": "spanish", "brazil": "brazilian", "israel": "israeli", "the united kingdom": "british",
              "united kingdom": "british", "united states": "american", "bangladesh": "bangladeshi", "nepal": "nepalese", "sri lanka": "sri lankan"}
_SHORT = {"uk": "United Kingdom", "us": "United States", "usa": "United States", "rbi": "Reserve Bank of India", "un": "United Nations", "england": "United Kingdom",
          "britain": "United Kingdom", "great britain": "United Kingdom", "america": "United States", "tcs": "Tata Consultancy Services"}


class Office(NamedTuple):
    role: str           # as asked
    pattern: str        # every way to write it
    org: str
    minister: str = ""  # the portfolio


def _office(found):
    org = (found["org"] or found["owner"] or "").strip(" ,")
    role = re.sub(r"\s+", " ", found["role"])
    if not org or re.search(r"\b(?:first|last|only|youngest|oldest|team|cricket|football)\b", org, re.I):
        return None
    org = _SHORT.get(org.casefold(), org)
    portfolio = re.search(_PORTFOLIO, role, re.I) if re.search(r"minister", role, re.I) else None
    if portfolio:
        name = re.sub(r"\s+affairs", "", portfolio[0], flags=re.I)
        more = r"(?:\s+affairs)?" if name.casefold() in ("home", "external", "foreign") else ""
        return Office(role, rf"{name}{more}\s+minister|minister\s+(?:of|for)\s+{name}{more}", org, name)
    pattern = next(text for text in sorted(_ROLES.values(), key=len, reverse=True) if re.fullmatch(text, role, re.I))
    return Office(role, pattern, org)


def asked(question):
    """The office in "who is the CEO of Amazon?", or None. Not "who was ...", and not "the first ..."."""
    if re.match(rf"^\W*who(?:'s|\u2019s|\s+is)\s+(?:the\s+)?{_NOW}pope\W*$", question, re.I):
        return Office("pope", r"head|pope", "Catholic Church")
    found = _ASKED.match(question)
    return _office(found) if found else None


def claimed(claim):
    """("Jeff Bezos", office) for "Jeff Bezos is the CEO of Amazon.", or None."""
    found = _CLAIMED.match(claim)
    office = _office(found) if found else None
    return (found["who"].strip(), office) if office else None


_MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*"


def _org(office):
    return r"(?<![\w-])(?i:" + r"\s+".join(map(re.escape, re.sub(r"^the\s+", "", office.org, flags=re.I).split())) + ")"


def _in_place(office):
    """The office of this very organisation: "CEO of Amazon", not "CEO of Amazon Web Services"."""
    return re.compile(rf"{_org(office)}(?:\.com|\s+(?:Inc|Ltd|Limited|Corporation|(?:Motor\s+)?Company|Platforms)\b\.?)?(?!\s+(?!(?:IAS|IPS|After|He|She|In|On|From|Since|Until)\b)[A-Z]|[\w-]|['\u2019]s\b|\s+in\s+(?:the\s+)?(?!{_MONTH}\b)[A-Z])")


_DIED = re.compile(rf"\([^()]*{_TIME}\s*[\u2013-]\s*(?:[^()\d]{{0,20}})?{_TIME}[^()]*\)")
LEFT = re.compile(r"\b(?:former|formerly|ex|steps?\s+down|stepped\s+down|stepping\s+down|resign\w*|ousted|fired|removed|quits?|returning|replaces?|replaced|successor|used\s+to|was)\b", re.I)
BORN = re.compile(r",\s+born\s+(?:in\s+|on\s+)?(?:\w+\s+){0,2}\d")     # "Elliott Hill, born 2 October 1963, is"
_SERVING = re.compile(r"(?<![\w-])(?:current(?:ly)?|incumbent|serving|serves|has\s+(?:\w+\s+)?(?:served|been)|sitting)\b", re.I)
_RANKED = re.compile(r"\b(?:first|only|second|third|last|oldest|youngest|longest|[a-z]+est)\b", re.I)
_BREAKS = set("a an who which that where when is was by in on".split())


def _belongs(between):
    """Is what stands between the office and the organisation only "of the", or "of Tesla and"? Not "of ManCaveUg, a Twitter space"."""
    if re.search(r"[.;:]", between):
        return False
    words = re.findall(r"[\w&'\u2019-]+|,", between.casefold())
    preps = [place for place, word in enumerate(words) if word in ("of", "at", "for")]
    if len(preps) != 1:         # "president of the University of France"
        return False
    rest = [word for word in words[preps[0] + 1:] if word not in ("the", "both")]
    return not _BREAKS & set(rest) and (not rest or rest[-1] in ("and", "&", "company", "firm", "corporation", "giant", "conglomerate", "bank"))


_ELSEWHERE = re.compile(r"\b(?:of|for|in)\s+(?:the\s+)?(?:state\s+of\s+)?(?!Indian?\b|Corporate\b|Finance\b|Home\b|Foreign\b|External\b)[A-Z]|\b[Gg]overnment\s+of\s+(?!Indian?\b)")
_NOT_THEIRS = re.compile(r"\b(?:wife|husband|spouse|partner|married|son|daughter|father|mother|brother|sister|widow|nephew|niece|cousin|"
                         r"representative|adviser|advisor|aide|spokes\w+|candidate|nominee|ran|contest\w*|elect|designate|next|future|line|become|succeed|islamic|presence)\b[^.;]{0,90}$", re.I)


def _serves(before):
    """"serving as the", "is the current", not "assassinated the incumbent"."""
    for found in _SERVING.finditer(before):
        if not re.match(r"current|incumbent|sitting", found[0], re.I):
            return True
        if re.search(r"(?:\b(?:is|as|been|and|or|currently)|[,&]|^)\s*(?:the\s+)?(?:\d+\w\w\s+)?(?:and\s+)?(?:the\s+)?$", before[:found.start()]) or found[0].casefold() == "currently":
            return True
    return False


def _tokens(text):
    return {word.casefold() for word in re.findall(r"[^\W\d_]{2,}", text)}


def _about(sentence, name):
    """Is this sentence about the person the article is about?"""
    subject = re.split(r"\(|\b(?:is|was|were|has|had|serves|served|became|who|held)\b", sentence)[0]
    if re.search(r"\b(?:he|she)\b", subject, re.I) or not subject.strip():
        return True
    return not re.match(r"\W*(?:His|Her|Their)\b|.*['\u2019]s\s", subject) and bool(_tokens(subject) & name)


def holds(sentences, office):
    """(2, sentence) when a person's own article says the office is held now ("since 2024", "the current"), (1, sentence) when it
    only says "is", (0, sentence) when it was held before, (None, "") when its opening says neither."""
    name = _tokens(re.split(r"\(|,|\s(?:is|was|has)\s", sentences[0])[0]) if sentences else set()
    dead = bool(_DIED.search(" ".join(sentences[:1])[:300]))
    only = ""
    # "King of the United Kingdom", not "Lorelei King"
    of_it = r"(?=\s+of\b)" if office.role.casefold() in ("king", "queen", "emperor") else ""
    role = re.compile(rf"(?<![\w-])(?:{office.pattern})(?!\w){of_it}", re.I)
    place, past = _in_place(office), ""
    own_country = re.compile(rf"\b{_ADJECTIVE.get(office.org.casefold(), chr(0))}\b", re.I)
    for number, sentence in enumerate(sentences[:4]):
        if not _about(sentence, name):       # "Her father, Tarique Rahman, is the current Prime Minister"
            continue
        for found in role.finditer(sentence):
            before, after = sentence[:found.start()], sentence[found.end():]
            if re.search(r"\b(?:deputy|vice|assistant|lieutenant|shadow|associate|acting|interim|junior|state|then)[\s\u2013-]+$", before, re.I):
                continue
            if re.search(r"(?:\b(?:to|of|under|by|with|for|succeeding|succeeded|replacing)\s+(?:the\s+)?(?:(?:then|current|former)\s+)?(?:\d+\w\w\s+)?|['\u2019]s\s+)$", before, re.I):
                continue        # "Principal Secretary to the Prime Minister", "son of the president"
            named = re.match(r"\s+([A-Z][\w'\u2019-]+)", after)
            if re.match(r"['\u2019]s\b", after) or named and not _tokens(named[1]) & name and not place.match(after.lstrip()):
                continue        # "Defence Minister Rajnath Singh" in the article of somebody else, "the Chief Minister's fellowship"
            near = place.search(after[:130])
            if near and not _belongs(after[:near.start()]):
                near = None     # "CEO of ManCaveUg, a Twitter space"
            owned = re.search(_org(office) + r"(?:['\u2019]s)?\s+(?:[\w-]+\s+){0,2}$", before[-60:])      # "Amazon CEO", "Amazon's current CEO"
            if owned and re.match(r"\s+of\s", after):
                owned = None    # "the all India president of the Youth Federation"
            if owned and re.search(r"\b(?:of|to|by|under|for)\s+(?:the\s+)?$", before[-60:][:owned.start()], re.I):
                owned = None    # "representative of the United Nations Secretary-General"
            here = near or owned or (office.minister and own_country.search(" ".join(sentences[:1])) and not _ELSEWHERE.search(re.split(r",|\bsince\b|\bas\b", after[:90])[0])
                                     and not re.search(r"\b(?!India)[A-Z]\w+['\u2019]s\s+(?:[\w-]+\s+){0,3}$", before))
            if _NOT_THEIRS.search(before) and not re.search(r"\bis\s+(?:the\s+)?(?:current\s+)?(?:\d+\w\w\s+)?$", before):
                continue
            if not here and number and re.match(r"\W*(?:[\w.'\u2019-]+\s+){1,3}(?:is|serves\s+as)\s+(?:currently\s+)?its\s+(?:[\w-]+,?\s+){0,4}$", before) and place.search(" ".join(sentences[:number])):
                here = True     # "co-founded Meta Platforms. He is its chairman, chief executive officer"
            if not here and not (number and place.search(" ".join(sentences[:number])) and re.match(r"\s*(?:,|from|between|\(|until)", after)):
                continue
            verb = None
            for verb in _VERB.finditer(re.sub(r"(?<=-)serv(?=ing)", "xxxx", before)):       # "the longest-serving"
                pass
            clause = re.split(r",", after)[0]
            if (_SINCE.match(clause) and not _ENDED.match(clause) and not dead and verb and not _PAST.search(re.split(r"[,;]|\bwho\b", before)[-1])
                    and _serves(before[verb.start():])):
                return 2, sentence      # "since 2024, having previously served from 2022 to 2023"
            if _PAST.search(re.split(r"[,;]|\bwho\b", before)[-1]) or _ENDED.match(after) or re.search(r"\b(?:times|twice|terms)\b", after[:80]):
                past = past or sentence
            elif dead:
                past = past or (sentence if verb and verb["then"] else "")
            elif _SINCE.match(after) or (_serves(before[max(verb.start() if verb else 0, len(before) - 90):])
                                         and not re.search(r"\b(?:first|only)\b", before[-60:])):      # "has served as the first woman chief minister"
                return 2, sentence
            elif verb and verb["now"] and verb["now"].casefold() != "became":
                if not _RANKED.search(before[verb.start():]) and not re.search(r"\bwho\b", before[verb.start():]):       # "is the only female prime minister"
                    only = only or sentence
            elif verb and verb["then"]:
                past = past or sentence
    return (1, only) if only and not past else (0, past) if past else (None, "")


def queries(office):
    """Full-text queries for articles whose introduction names the office and the organisation together."""
    quoted = lambda text: '"' + re.sub(r'[^\w\s]', " ", text).strip() + '"'
    names = [f"minister of {office.minister}", f"{office.minister} minister"] if office.minister else {
        "ceo": ["CEO", "chief executive"], "chief executive": ["CEO", "chief executive"], "chief executive officer": ["CEO", "chief executive"],
        "pope": ["head"], "pm": ["prime minister"], "cm": ["chief minister"]}.get(office.role.casefold(), [office.role])
    org = quoted(re.sub(r"^the\s+", "", office.org, flags=re.I))
    places = [org] + ([quoted(_ADJECTIVE[office.org.casefold()])] if office.minister and office.org.casefold() in _ADJECTIVE else [])
    near = lambda *extra: " OR ".join(f"NEAR({quoted(name)} {' '.join([place, *extra])}, 24)" for name in names for place in places)
    return [near('"since"'), near('"current"'), near()]


def title_of(office):
    """"the CEO of Amazon", as an answer says it."""
    role = {"pm": "prime minister", "cm": "chief minister", "ceo": "CEO"}.get(office.role.casefold(), office.role.lower())
    if office.role == "pope":
        return "the pope"
    article = "the " if re.match(r"(?:united|reserve|european|world|people|netherlands|philippines|maldives|bahamas|czech)\b", office.org, re.I) else ""
    return f"the {role} of {article}{office.org if office.org != office.org.lower() else office.org.title()}"


def now_said(text, office):
    """Does a passage, whoever's article it is from, say "the current CEO" or "has been the CEO since 2021"?"""
    for found in re.finditer(rf"(?<![\w-])(?:{office.pattern})(?!\w)", text, re.I):
        before = re.split(r"[.;]", text[:found.start()])[-1]
        if not _PAST.search(re.split(r"[,;]|\bwho\b", before)[-1]) and (_SINCE.match(text[found.end():]) or _SERVING.search(before[-60:])):
            return True
    return False
