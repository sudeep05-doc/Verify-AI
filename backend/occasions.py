"""When something happened to a thing, and who wrote a work, read from sentences of the right article.

The language model remembers "The Titanic was launched in 1912" (it sank then) and "Pather Panchali was written by
Satyajit Ray" (he wrote the film). Some page nearly always seems to agree, so the thing's own article is read first."""
import re

YEAR = re.compile(r"\b(?:1\d{3}|20\d\d)\b")
_MONTH = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
_DATE = re.compile(rf"\b(?:(?P<day>\d{{1,2}})\s+(?P<month>{_MONTH}),?\s+|(?P<month2>{_MONTH})\s+(?P<day2>\d{{1,2}}),?\s+)?(?P<year>1\d{{3}}|20\d\d)\b")
_WHEN = re.compile(r"^\W*(?:when|(?:in\s+)?(?:what|which)\s+year)\s+(was|were|did)\s+(.+?)\s+(?:first\s+|officially\s+)?(\w+)\W*$", re.I)
_WORKS = re.compile(r"^(?:the\s+)?(?:construction|building|work)\s+(?:of|on)\s+", re.I)
_OPENED = r"opened|opening|inaugurated|inauguration|commissioned"
_FOUNDED = r"founded|established|formed|incorporated|set\s+up"
# the word asked -> (the words that say so, the word used in the answer)
_EVENTS = {
    "launched": (r"launched|floated(?:\s+out)?|floating\s+out", "launched"), "opened": (_OPENED, "opened"), "inaugurated": (_OPENED, "inaugurated"),
    "completed": (r"completed?|finished", "completed"), "finished": (r"completed?|finished", "completed"),
    "founded": (_FOUNDED, "founded"), "established": (_FOUNDED, "established"), "formed": (_FOUNDED, "formed"),
    "nationalised": (r"nationali[sz]ed", "nationalised"), "nationalized": (r"nationali[sz]ed", "nationalised"),
    "sink": (r"sank|sunk|sinking", "sank"), "sunk": (r"sank|sunk|sinking", "sunk"),
}
SHIPS = ("RMS", "SS", "MS", "HMHS", "HMS", "USS", "INS", "HMAS", "German battleship", "Japanese battleship", "Russian battleship", "Japanese aircraft carrier")
_BEGAN = r"began|begun|started|commenced"


def when_asked(question):
    """(thing, pattern of the event, how the answer says it) for "when was the Titanic launched?", or None."""
    asked = _WHEN.match(question)
    if not asked:
        return None
    helper, thing, word = asked.group(1).lower(), asked.group(2), asked.group(3).lower()
    if _WORKS.match(thing):
        if word not in ("begin", "start", "begun", "started", "commence"):
            return None
        thing = _WORKS.sub("", thing)
        return thing, (rf"(?:construct\w*|building|work)\b[^.;]{{0,60}}?\b(?:{_BEGAN})|(?:{_BEGAN})\b[^.;]{{0,20}}?\bconstruct\w*"), None
    if word not in _EVENTS or (helper == "did") != (word == "sink"):
        return None
    pattern, said = _EVENTS[word]
    return thing, pattern, said


def _words(text):
    return {word for word in re.findall(r"[^\W_]+", text.casefold()) if word not in ("the", "of", "a", "an")}


_ITS_OWN = re.compile(r"(?:^\W*|,\s*|\b(?:was|were|been|being|is|and|later|first|\w+ly)\s+)$", re.I)


_LINKED = re.compile(r"(?:\s*\([^()]*\))?(?:,[^,]{1,80},)?\s*(?:(?:was|were|has|had|have|been|is|first|later|then|\w+ly|\w+ed\s+and|and)\s*)*$", re.I)


def _happened_to_it(before, said, after):
    """"YouTube was launched", "the tower opened in 1889", "a liner launched by Cunard"; not "YouTube launched a new app"."""
    return bool(not re.search(r"ed$", said, re.I) or said.casefold().startswith("float") or _ITS_OWN.search(before) or re.match(r"\s*(?:[,.]|$|(?:in|on|by|to|at|into|as|from|with)\b)", after, re.I))


def _about(before, after, names, place):
    """Does the sentence say this of the thing itself? before, after: the text around the event's word. names: what the
    thing is called. place: how far down the article the sentence is; below the top, "It opened in 1894" may be about Blackpool Tower."""
    early = place < 12
    called = "|".join(sorted((re.escape(name).replace(r"\ ", r"\s+") for name in names), key=len, reverse=True))
    if re.fullmatch(r"\W*(?:After\s+)?", before):          # "Commissioned in 1943, the bridge was ..."
        subject = re.match(r"[^,]{0,40}(?:,\s+(?:1\d{3}|20\d\d))?,\s+(.*)", after, re.S)      # not "Opened in 2010, the Green Line was ..."
        return bool(subject) and bool(
            re.match(rf"(?:the\s+)?(?:\w+\s+)?(?:{called})\b(?!['\u2019]s|\s+(?-i:[A-Z]))", subject.group(1), re.I) or early and
            re.match(r"(?:it|she|the\s+(?:[\d.,]+\s+\w+\s+)?[a-z]+)\s+(?:was|is|has|had|remains|succeeded|became)\b", subject.group(1), re.I))
    # "Named after Otto von Bismarck, the ship was laid down in 1936 and launched in 1939."
    if place < 3 and re.search(r"(?:^\W*|,\s*)(?:it|she|the\s+[a-z]+)\s+(?:was|were)\b", before, re.I):
        return True
    named = list(re.finditer(rf"\b(?:{called})\b", before, re.I))
    if named:
        rest = before[named[-1].end():]
        # "Microsoft Canada, which it established in 1985", "Delhi Metro's first line was opened in 2002"
        if re.match(r"['\u2019]s|\s+[A-Z]", rest) or re.search(r"\b(?:it|they|he|she|we|who)\s*$", rest, re.I):
            return False
        # Further down only "the BBC was ...", not "the BBC radio stations were ..."
        return place == 0 or bool(_LINKED.match(rest))
    return early and bool(re.match(r"\W*(?:it|she|the\s+[a-z]+)\s+(?:(?:was|were|had|has|been|finally|formally|officially|first|completely)\s+)*(?:[a-z]+\s+and\s+(?:\w+\s+)?)?$", before, re.I)
                          or re.match(r"\W*construction\s*$", before, re.I))


def dated(sentences, pattern, names):
    """[(score, sentence, date as written)] of the sentences that date the event, best first. names: what
    the thing is called."""
    found = []
    event = re.compile(rf"\b(?:{pattern})\b", re.I)
    for place, sentence in enumerate(sentences):
        best = None
        for said in event.finditer(sentence):
            for date in _DATE.finditer(sentence):
                if sentence[:date.start()].endswith("(") and sentence[date.end():].startswith(")"):
                    continue        # "In Cussler's Serpent (1999), the Andrea Doria was sunk by ...": the novel's year
                gap = date.start() - said.end() if date.start() >= said.end() else said.start() - date.end()
                between = sentence[min(said.end(), date.end()):max(said.start(), date.start())]
                if gap > 70 or re.search(r"[;]|\b(?:since|until|before|after|by)\s*$|\b(?:but|while|whereas)\b", between, re.I):
                    continue
                before, after = sentence[:said.start()], sentence[said.end():]
                if not _happened_to_it(before, said.group(), after):
                    continue
                # "Construction of the Burj Khalifa began in 2004"; a bare "Construction began" only near the top.
                works = re.match(r"(?:construct|build|work)", said.group(), re.I) and not before.strip() and (
                    place < 12 or any(name.casefold() in said.group().casefold() for name in names))
                if not works and not _about(before, after, names, place):
                    continue
                score = 2 - gap / 70 + (0.8 if date.start() >= said.end() else 0) + (1.0 if place < 3 else 0.5 if place < 12 else 0)
                if best is None or score > best[0]:
                    best = (score, sentence, date)
        if best:
            found.append((best[0], best[1], _plain_date(best[2])))
    return sorted(found, key=lambda one: -one[0])


def _plain_date(date):
    day, month = date["day"] or date["day2"], date["month"] or date["month2"]
    return f"{int(day)} {month} {date['year']}" if day else date["year"]


def settled(found):
    """The date the best sentences agree on, the fullest wording of it, or "" when they give different years."""
    if not found:
        return ""
    close = [one for one in found if one[0] >= found[0][0] - 0.5]
    years = {YEAR.search(one[2]).group() for one in close}
    if len(years) > 1:
        return ""
    return max((one[2] for one in close), key=len)


def happened(thing, said, date):
    """The answer: "The Titanic was launched on 31 May 1911."."""
    thing = thing[:1].upper() + thing[1:]
    on = "on" if " " in date else "in"
    if said is None:
        return f"Construction of {thing[:1].lower() + thing[1:] if thing.lower().startswith('the ') else thing} began {on} {date}."
    return f"{thing} {said} {on} {date}." if said == "sank" else f"{thing} was {said} {on} {date}."


_BOOK = r"(?:novels?|novellas?|books?|plays?|poems?|poetry|epic|tragedy|comedy|memoirs?|autobiography|epics|short\s+stor(?:y|ies)|stories|essays?|trilogy|treatise)"
ANY_BOOK = re.compile(rf"\([^()]*\b{_BOOK}\b[^()]*\)$", re.I)
BOOK_BRACKET = re.compile(rf"\({_BOOK}\)$", re.I)        # not "Macbeth (Nesb\u00f8 novel)"
_SCREEN = re.compile(r"\b(?:films?|movies?|television|TV|web\s+series|miniseries|albums?|songs?|video\s+games?|musical|opera)\b", re.I)
_AUTHOR_ASKED = (
    re.compile(r"^\W*who\s+(?:wrote|authored)\s+(.+?)\W*$", re.I),
    re.compile(r"^\W*who\s+(?:is|was)\s+the\s+(?:author|writer)\s+of\s+(.+?)\W*$", re.I),
    re.compile(r"^\W*(?:by\s+whom|who)\s+was\s+(.+?)\s+written(?:\s+by)?\W*$", re.I),
)
_NAME = r"(?:[A-Z]\.\s?)*[A-Z][\w'\u2019-]*[a-z](?:\s+(?:(?:de|van|von|der|la|le|du|bin|al)\s+)*(?:(?:[A-Z]\.\s?)+)?[A-Z][\w'\u2019-]*)*"
_WRITER = r"(?:author|writer|novelist|poet|playwright|dramatist|journalist|screenwriter|essayist|philosopher|historian|economist|politician|physicist|scientist)(?:ess)?"
_ROLE = rf"(?:(?:the\s+)?(?:[\w-]+\s+){{0,5}}?{_WRITER}(?:\s*(?:,|and|&)\s*(?:[a-z-]+\s+)?{_WRITER})*,?\s+)?"
_BY = re.compile(rf"\b(?i:{_BOOK})\b(?P<title>[^.;]{{0,80}}?)\bby\s+{_ROLE}(?P<name>{_NAME})(?!\s+(?:[a-z-]+\s+)?{_WRITER})")
_IT_WAS_WRITTEN = re.compile(rf"^(?:It|The\s+{_BOOK})\s+was\s+(?:\w+ly\s+)?(?:written|composed|authored)\s+(?:in\s+[A-Z]\w+\s+)?by\s+{_ROLE}(?P<name>{_NAME})")
_A_PEOPLE = re.compile(r"^[A-Z]\w+(?:ians?|ish|ese|eans?)$")
_OWNED = re.compile(rf"(?P<name>{_NAME})(?:'s|\u2019s|'|\u2019)\s+(?:(?:\d{{4}}|[A-Z]?[a-z-]+)\s+){{0,5}}?(?i:{_BOOK})\b(?P<title>[^.;]{{0,60}})")
_BASED = re.compile(r"\b(?:based\s+(?:up)?on|adapt(?:ed|ation)|derived\s+from)\b", re.I)


def written_work(opening):
    """Is this the article of something written: "Macbeth is a tragedy", "The Ramayana is an epic"?"""
    called = re.search(r"\b(?:is|was|are)\s+(.{0,140})", opening, re.S)
    kind = re.split(r"\s(?:that|which|who|when)\b", called.group(1))[0] if called else ""     # "a poem that was adopted as the national song"
    return bool(re.search(rf"\b{_BOOK}\b", kind, re.I)) and not _SCREEN.search(kind)


def work_asked(question):
    """The title in "who wrote Hamlet?", without "the novel", or ""."""
    question = re.sub(r"\bthe\s+national\s+(?:song|anthem)\s+(?=[A-Z\"'\u201c])", "", question)
    if _SCREEN.search(question):
        return ""
    for pattern in _AUTHOR_ASKED:
        if asked := pattern.match(question):
            return re.sub(rf"^(?:the\s+)?(?:\w+\s+)?{_BOOK}\s+(?=\S)", "", asked.group(1), flags=re.I).strip("\"'\u201c\u201d ")
    return ""


def _another(title, work):
    """Does the sentence name a different book ("the 1968 novel Do Androids Dream of Electric Sheep?")?"""
    named = re.match(r"[\s,\"'\u201c]*(?:titled\s+|called\s+)?[\"'\u201c]?([A-Z][\w'\u2019-]*(?:\s+[\w'\u2019-]+)*)", title)
    return bool(named) and not _words(named.group(1)) & _words(work)


def author(sentences, work, book):
    """(name, sentence): who wrote the work. book: these are the sentences of the book's own article; otherwise only
    "based on the novel by ..." or a first sentence that calls the work a book counts."""
    for place, sentence in enumerate(sentences):
        said = _IT_WAS_WRITTEN.match(sentence) if book and 0 < place < 3 else None
        if said and not _A_PEOPLE.match(said["name"].strip()):
            return said["name"].strip(), sentence
        based = _BASED.search(sentence)
        for pattern in (_BY, _OWNED):
            said = pattern.search(sentence, based.start() if based else 0)
            if not said or _A_PEOPLE.match(said["name"].strip()):
                continue
            # "adapted from the novel Pather Panchali and its sequel Aparajito" is about Aparajito too.
            if _another(said["title"], work) and not (based and work.casefold() in sentence[said.start():].casefold()):
                continue
            if _SCREEN.search(sentence[based.end() if based else 0:said.end()]):
                continue
            if based and not book or place == 0 and not based and pattern is _BY or book and place < 2 and not based:
                return said["name"].strip(), sentence
    return None


_LIFE = re.compile(r"^\W*(?:when|(?:on|in)?\s*(?:what|which)\s+(?:year|date|day))\s+(?:(?P<died>did)|was|is)\s+(?P<who>.+?)\s+(?(died)(?:die|pass\s+away)|born)\W*$", re.I)
_LIVED = re.compile(r"\((?P<before>[^()]{0,120}?)(?P<born>(?:\d{1,2}\s+)?(?:[A-Z][a-z]+\s+)?(?:\d{1,2},\s+)?1?\d{3}|20\d\d)\s*[\u2013-]\s*(?P<died>[^();]{4,40}?)\)")
_BORN = re.compile(rf"\(\s*(?:[^()]{{0,120}}?[;,]\s*)?born\s+(?P<born>{_DATE.pattern})")


def life_asked(question):
    """("Mahatma Gandhi", "died") for "when did Mahatma Gandhi die?", or None."""
    found = _LIFE.match(question)
    return (found["who"].strip(), "died" if found["died"] else "was born") if found else None


def life_date(opening, said):
    """The date of birth or death in the first sentence of a person's article: "(2 October 1869 - 30 January 1948)", or ""."""
    lived = _LIVED.search(opening[:400])
    if lived:
        date = lived["died" if said == "died" else "born"].strip()
        whole = _DATE.fullmatch(date)
        return date if whole else ""
    born = _BORN.search(opening[:400]) if said == "was born" else None
    return born["born"].strip() if born else ""


_DATED_CLAIM = re.compile(rf"^(?P<thing>.+?)\s+(?:(?P<was>was|were)\s+(?:first\s+|officially\s+)?(?P<done>launched|opened|inaugurated|completed|founded|established|formed|born|nationali[sz]ed|sunk)"
                          rf"|(?P<did>sank|died|opened))\s+(?:in|on)\s+(?:the\s+year\s+)?{_DATE.pattern}[.!]*$")
_WRITTEN_CLAIM = re.compile(r"^(?P<work>.+?)\s+(?:was|is)\s+(?:a\s+\w+\s+)?written\s+by\s+(?P<who>[^,;]+?)[.!]*$")
_WROTE_CLAIM = re.compile(r"^(?P<who>[A-Z][\w.'\u2019 -]+?)\s+(?:wrote|is\s+the\s+author\s+of)\s+(?P<work>[^,;]+?)[.!]*$")


def dated_claim(claim):
    """("when was the Titanic launched?", "1912") for "The Titanic was launched in 1912.", or None."""
    found = _DATED_CLAIM.match(claim)
    if not found or YEAR.search(found["thing"]) and re.search(r"\b(?:was|were|and)\b", found["thing"]):      # two events in one sentence
        return None
    if found["did"]:
        question = f"when was {found['thing']} opened?" if found["did"] == "opened" else f"when did {found['thing']} {'sink' if found['did'] == 'sank' else 'die'}?"
    else:
        question = f"when did {found['thing']} sink?" if found["done"] == "sunk" else f"when {found['was']} {found['thing']} {found['done']}?"
    return question, found["year"]


def written_claim(claim):
    """("who wrote Hamlet?", "Christopher Marlowe") for "Hamlet was written by Christopher Marlowe.", or None."""
    found = _WRITTEN_CLAIM.match(claim) or _WROTE_CLAIM.match(claim)
    return (f"who wrote {found['work']}?", found["who"]) if found and not re.search(r"\b(?:and|an?|many|his|her|their)\b", found["who"] + " " + found["work"][:4], re.I) else None


_DAY = re.compile(r"\b(?:(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?)?(January|February|March|April|May|June|July|August|September|October|November|December)(?:\s+(\d{1,2})(?:st|nd|rd|th)?)?,?\s+\d{4}\b")


def day_of(text):
    """("27", "May") for "on May 27, 1931" and "on 27 May 1931"; None without a day."""
    found = _DAY.search(text)
    day = found and (found[1] or found[3])
    return (day.lstrip("0"), found[2]) if day else None
