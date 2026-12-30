"""Titles such as "the largest desert in the world": does the evidence give that title, a smaller one, or a lower place?

"The largest hot desert" does not make the Sahara the largest desert, and "the third-largest desert overall" says it is
not. The language models read both as a yes. No model, no network."""
import re
from collections import namedtuple

import oneanswer

_NTH = rf"(?:{'|'.join(oneanswer._ORDINALS)}|\d+(?:st|nd|rd|th))"
_NO_TITLE = r"(?:west|east|north\w*|south\w*|forest|interest|rest|test|guest|request|harvest|honest|modest|protest|contest|invest|arrest|conquest|priest|nearest|latest)"
_MOST = re.compile(rf"\b(?P<most>(?!{_NO_TITLE}\b)[a-z]{{2,}}est|most\s+[a-z]+)\s+(?P<thing>[a-z]{{3,}})\b", re.I)
_LIMITS_NOTHING = {"known", "single", "overall", "ever", "living", "existing", "surviving", "world", "the", "s", "and", "or"}
_NOT_TOP = re.compile(r"\b(?:not|never|no|one\s+of|among|former(?:ly)?|once|was|were|had|until|used\s+to|than)\b|n['\u2019]t\b", re.I)
_HEDGE = re.compile(r"\b(?:sometimes|occasionally|once|formerly|previously|erroneously|incorrectly|mistakenly|wrongly)\s+(?:been\s+)?"
                    r"(?:considered|called|described|regarded|cited|said|thought|believed|listed|claimed|named|assumed)\b", re.I)
_CLAIMED = re.compile(r"^(?P<who>[^,;]+?)\s+(?:is|are)\s+the\s+(?:world['\u2019]s\s+)?(?P<top>[a-z]+est)\s+(?P<thing>[a-z]+)"
                      r"(?P<where>\s+(?:in|on)\s+(?:the\s+)?(?:whole\s+|entire\s+)?(?:world|earth|planet|solar\s+system))?\s*[.!]*$", re.I)


def _words(text):
    return set(re.findall(r"[a-z]+", text.casefold()))


def limited(claim, shown):
    """Does the evidence give the claim's title only with a limit? "The largest and deepest ocean" sets no limit."""
    match = _MOST.search(claim)
    if not match:
        return False
    most, thing = r"\s+".join(map(re.escape, match["most"].split())), re.escape(match["thing"].rstrip("s"))
    if not re.search(rf"\b{_NTH}[\s-]+{most}\b", claim, re.I):
        shown = re.sub(rf"\b{_NTH}[\s-]+{most}\b", " ", shown, flags=re.I)      # "the third-largest desert" is another title
    # "Australia is sometimes considered the world's largest island" is no plain yes.
    sure = shown if _HEDGE.search(claim) else re.sub(rf"{_HEDGE.pattern}[^.;]*?\b{most}\b[^.;]*?\b{thing}", " ", shown, flags=re.I)
    if sure != shown and not re.search(rf"\b{most}\b[^.;]*?\b{thing}", sure, re.I):
        return True
    shown = sure
    found = [match[1] for match in re.finditer(rf"\b{most}\b,?((?:[\s,-]+[\w'\u2019-]+){{0,4}}?)[\s-]+{thing}", shown, re.I)]
    limits = [_words(between) - _LIMITS_NOTHING - _words(claim) for between in found
              if not re.search(r"\b(?:of|in|is|was|on|at|to|by)\b", between, re.I)]
    # "largest and deepest": the second title sets no limit on the first.
    return bool(limits) and all(any(not word.endswith("est") for word in limit) for limit in limits)


def _worldwide(sentence):
    """"The second-largest country by total area" is a place in the world, though it doesn't say so."""
    return re.sub(rf"\b({_NTH}[\s-]+[a-z]+est\s+(?:country|ocean|continent|planet|mountain|desert|island)\s+by\s+(?:total\s+|land\s+|surface\s+)?area)\b(?!\s+(?:in|on|of)\b)",
                  r"\1 overall", sentence, flags=re.I)


def lower_place(claim, sentences):
    """The sentence of the subject's own article that gives it a lower place than the claim does, or "": "K2 is the
    second-highest mountain on Earth" for "K2 is the highest mountain in the world"."""
    match = _CLAIMED.match(claim.strip())
    scale = next((name for name, (_, tops) in oneanswer._SCALES.items() if match["top"].casefold() in tops), None) if match else None
    kinds = oneanswer._kinds(match["thing"]) if match else set()
    if not scale or not kinds or _NOT_TOP.search(claim):
        return ""
    sign = oneanswer._SCALES[scale][1][match["top"].casefold()]
    ranks = [(place, sentence) for place, sentence, about in oneanswer.world_rank(map(_worldwide, sentences), scale, every=True)
             if about & kinds and place * sign > 0 and not _NOT_TOP.search(sentence.split(match["top"])[0])]
    # First place is "the highest mountain", not "of the five highest mountains".
    first = re.compile(rf"(?<!-)\b(?:the|world['\u2019]s|is|and)\s+{match['top']}\b(?:\s+and\s+\w+est)?\s+(?:known\s+|single\s+)?{re.escape(match['thing'].rstrip('s'))}\b", re.I)
    if any(abs(place) == 1 and first.search(sentence) for place, sentence in ranks):
        return ""
    return next((re.sub(r"(area) overall\b", r"\1", sentence) for place, sentence in ranks if abs(place) > 1 and re.search(
        rf"\b{_NTH}[\s-]+{match['top']}\s+(?:of\s+(?:the\s+)?(?:world|earth)['\u2019]s\s+(?:\w+\s+)?)?{re.escape(match['thing'].rstrip('s'))}", sentence, re.I)), "")


def subjects(claim):
    """[names under which the subject's own article may be found]"""
    match = _CLAIMED.match(claim.strip())
    if not match:
        return []
    who = re.sub(r"^the\s+", "", match["who"], flags=re.I)
    return list(dict.fromkeys([who, re.sub(rf"\s+{match['thing']}$", "", who, flags=re.I)]))      # "Sahara Desert" is "Sahara"


Title = namedtuple("Title", "who top thing where")      # where: "" for the whole world, else "India"
_TITLE = re.compile(r"^(?:the\s+)?(?P<who>[^,;]+?)\s+(?:is|are)\s+the\s+(?:world['\u2019]s\s+)?(?P<top>[a-z]+est)\s+(?P<thing>[a-z]+)"
                    r"(?:\s+(?:in|on)\s+(?:the\s+)?(?P<where>[^,;.]+?))?\s*[.!]*$", re.I)
_WORLD = re.compile(r"^(?:whole\s+|entire\s+)?(?:world|earth|planet|solar\s+system)$", re.I)
_DOUBT = re.compile(r"\b(?:not|never|no|one\s+of|among|formerly|once|was|were|had|until|assumed|believed|thought|considered|claimed|if|may|might|"
                    r"after|than|includ(?:es|ing)|near|former|similar|like|represent\w*|home|located|of)\b|n['\u2019]t\b|,", re.I)
# "it is the world's largest ...", "are the ...", "has been the tallest ... since": the title is said of the subject itself.
_IS_THE = re.compile(r"^(?P<who>.*?)\b(?:is|are|(?P<been>has\s+been|have\s+been))\s+(?:(?:both|also|currently|now|easily|by\s+far)\s+)*(?:the\s+)?"
                     r"(?:(?P<whose>[\w ]+)['\u2019]s\s+)?(?:[a-z]+est(?:\s+and|,)?\s+)*$", re.I)
_LIMIT_AFTER = re.compile(r"\b(?:until|from\s+\d{4}|between\s+\d{4}|when|not|n't|located|fully|entirely|wholly|outside|other\s+than|except|excluding|without|"
                          r"by\s+(?:volume|population|mass|weight|number|gdp))\b", re.I)
_OPEN_TAIL = re.compile(r"^\s*(?:$|[.,;:()]|(?:in|of)\s+the\s+(?:world|solar\s+system)\b|on\s+(?:the\s+)?(?:earth|planet)\b|(?:known|alive|ever|overall|and\s+(?:the|is|are|lies|has|covers)|since|with|at|covering|that\s+has\s+ever)\b"
                        r"|by\s+(?:both\s+)?(?:total\s+|land\s+|surface\s+)?(?:area|size|height)\b)", re.I)

# "It is the largest island" on a page about Washington State's islands is no title of the whole world.
_WORLDWIDE = re.compile(r"\b(?:world|earth|solar\s+system|ever|living|extant|known)\b", re.I)
_ELSEWHERE = re.compile(r"\b(?:in|within|of|on)\s+(?:the\s+)?(?!World\b|Earth\b|Solar\b)(?:[A-Z]|country\b|state\b|region\b|area\b)")


def title(claim):
    """"Greenland is the largest island in the world" -> Title("Greenland", "largest", "island", ""), or None."""
    match = _TITLE.match(claim.strip())
    if not match or re.search(rf"{_NO_TITLE}$", match["top"], re.I) and re.fullmatch(_NO_TITLE, match["top"], re.I) or _NOT_TOP.search(match["who"]):
        return None
    where = match["where"] or ""
    if not where and not oneanswer._kinds(match["thing"]):
        return None         # "the largest state": of what?
    return Title(match["who"], match["top"].casefold(), match["thing"].casefold().rstrip("s"), "" if _WORLD.match(where) else where)


def stated(asked, who, sentences):
    """The sentence of `who`'s own article that plainly gives it the title, or "". A limit ("the largest freshwater lake",
    "the fastest birds on land"), a doubt or another subject in the sentence is no plain statement."""
    names = _words(who) - {"the", "of"}
    form = re.compile(rf"\b{asked.top}\b((?:[\s,-]+[\w'\u2019-]+){{0,4}}?)[\s-]+{re.escape(asked.thing)}(?:s|ic\s+divisions?)?\b", re.I)
    whole = re.compile(rf"\b{asked.top}(?:\s+and\s+\w+est)?()\s+of\s+(?:the\s+)?(?:earth|world)['\u2019]s\s+(?:\w+\s+)?{re.escape(asked.thing)}\w*(?:\s+divisions?)?", re.I)
    free = _LIMITS_NOTHING | ({"land", "terrestrial"} if asked.top == "tallest" else set())
    place = re.escape(asked.where)
    # "India", "Indian", "India's", but not "Indiana" or "the Indian Ocean"
    placed = re.compile(rf"\b{place}n?(?:['\u2019]s)?\b(?!\s+ocean)", re.I) if place else None
    for sentence in sentences:
        for match in [*form.finditer(sentence), *whole.finditer(sentence)]:
            before, tail = sentence[:match.start()], sentence[match.end():]
            between = _words(match[1]) - free - {word for word in _words(match[1]) if placed and placed.fullmatch(word)}
            said = _IS_THE.search(re.sub(r"\([^)]*\)", " ", before))
            if not said or len(before) > 160 or any(not word.endswith("est") for word in between) or _LIMIT_AFTER.search(tail[:90]):
                continue
            if said["whose"] and not (placed and placed.fullmatch(said["whose"])) and not _WORLD.match(said["whose"]):
                continue        # "Australia's longest river"
            if said["been"] and not re.search(r"\bsince\b", tail):
                continue
            opening = said["who"]
            # "With an area of 0.49 km2, Vatican City is ..."
            told = re.search(rf"(?:^|,\s*)(?:it|they|(?:the\s+)?{re.escape(who)})\s*$", opening, re.I) or (not _DOUBT.search(opening) and (
                names <= _words(opening) or names <= {word.rstrip("s") for word in _words(opening)}))
            if not told:
                continue
            if place:
                near = f"{said['whose'] or ''} {match[0]} {tail[:30]}"
                if placed.search(near) and not re.match(rf"\s+(?:in|of|on)\s+(?!(?:the\s+)?{place}\b(?!\s+ocean))", tail, re.I):
                    return sentence
            elif _OPEN_TAIL.match(tail) and not _ELSEWHERE.search(tail[:60]) and (
                    _WORLDWIDE.search(f"{said['whose'] or ''} {match[0]} {tail[:60]}")
                    or asked.thing in ("country", "continent", "ocean", "planet") and not re.match(r"\W*(?:in|on|within|among)\b", before, re.I)):
                return sentence
    return ""


_SAME_THING = {"building": "building|structure|skyscraper|tower", "tower": "tower|structure|building"}
_LOST = r"(?:until|lost\s+the\s+(?:title|record)|surpassed|overtaken|superseded)"


def lost(asked, sentences):
    """The sentence of the subject's own article that says it no longer holds the title, or "": "In 1930, the tower lost the
    title of the world's tallest structure when the Chrysler Building was completed"."""
    if asked.where:
        return ""
    thing = _SAME_THING.get(asked.thing, re.escape(asked.thing))
    most = rf"\b{asked.top}\s+(?:[\w-]+\s+){{0,2}}?(?:{thing})s?\b"
    told = re.compile(rf"\b(?:it|the\s+\w+)\s+(?:lost|was\s+stripped\s+of)\s+the\s+(?:title|record)\s+of\s+(?:the\s+)?world['\u2019]s\s+{most}"
                      rf"|\b(?:was|were|had\s+been|remained|became|become)\s+(?:by\s+far\s+)?the\s+(?:world['\u2019]s\s+)?{most}(?=[^.;]*\bworld\b|[^.;]*)[^.;]*?\b"
                      rf"(?:until|retained\s+until|held\s+(?:it\s+)?(?:for|until))\b", re.I)
    return next((sentence for sentence in sentences if told.search(sentence) and re.search(r"\bworld\b", sentence, re.I)), "")
