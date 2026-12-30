"""Questions that ask for a number: "How many bones are in the human body?", "How deep is the Mariana Trench?".

Finds the sentences that give that very number: "206 bones" for "how many bones", a length beside "depth" for "how deep".
A sentence that merely shares words with the question ("about 2550 km in length") is no answer. No model, no network."""
import re
from collections import namedtuple
from datetime import date

Asked = namedtuple("Asked", "kind thing subject gives")      # gives: finds the number in a sentence

_NUM = (r"(?:\d[\d,]*(?:\.\d+)?(?:\s*(?:\u00b1|\+/-)\s*\d+)?|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|"
        r"seventeen|eighteen|nineteen|(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:-\w+)?|hundreds?)")
_LENGTH = (r"\s*-?\s*(?:million\s+|billion\s+)?(?:km|kilomet(?:re|er)s?|m|met(?:re|er)s?|ft|feet|foot|mi|miles?|cm|centimet(?:re|er)s?|mm|"
           r"millimet(?:re|er)s?|inch(?:es)?|AU|astronomical\s+units?|light[- ]years?|fathoms?)\b")
_MEASURES = {       # what people ask: (words beside the number, unit)
    "deep": (r"deep\w*|depths?", _LENGTH), "tall": (r"tall|heights?|high|elevation|stands?|above\s+(?:mean\s+)?sea\s+level", _LENGTH), "high": (r"high\w*|heights?|elevation|altitude|summit|tall|above\s+(?:mean\s+)?sea\s+level", _LENGTH),
    "long": (r"long|lengths?|stretch\w*|spans?", rf"(?:{_LENGTH}|\s*(?:years?|months?|days?|hours?|minutes?)\b)"), "wide": (r"wide|widths?|breadth", _LENGTH),
    "far": (r"distances?|away|far|from", _LENGTH), "heavy": (r"weigh\w*|mass|heavy", r"\s*(?:kg|kilograms?|grams?|g|tonnes?|tons?|pounds?|lb)\b"),
    "fast": (r"speeds?|fast\w*|velocity", r"\s*(?:km/h|km/s|m/s|mph|kilomet\w+\s+(?:per|an)\s+\w+|met(?:re|er)s?\s+per\s+\w+|miles?\s+(?:per|an)\s+\w+|knots)"),
    "hot": (r"temperatures?|hot", r"\s*(?:\u00b0\s*[CFK]|K\b|degrees?)"), "cold": (r"temperatures?|cold", r"\s*(?:\u00b0\s*[CFK]|K\b|degrees?)"),
}
_NOUNS = {"far": "distance", "fast": "speed", "deep": "depth", "tall": "height", "high": "height", "long": "length", "wide": "width",
          "heavy": "mass", "hot": "temperature", "cold": "temperature"}
_ELSEWHERE = r"(?!\s+(?:north|south|east|west|away|off|from|inland|in\s+(?:length|width|diameter|area)|long\b(?=.*\bdeep)))"
_AUX = r"(?:are|is|was|were|does|do|did|has|have|had|can|make|makes|made)"
_COUNT = re.compile(rf"^how\s+many\s+(?P<thing>[\w' -]+?)\s+(?P<aux>{_AUX})\b\s*(?P<rest>.*)$", re.I)
_HOW = re.compile(rf"^how\s+(?P<how>{'|'.join(_MEASURES)})\s+{_AUX}\s+(?P<rest>.+)$", re.I)
_VALUE = re.compile(rf"^what(?:['\u2019]s|\s+(?:is|was))\s+the\s+(?P<thing>(?:average\s+|normal\s+|total\s+)?(?:\w+\s+)?(?:point|temperature|speed|height|depth|length|distance|width|weight|mass|"
                    r"diameter|radius|circumference|area|age|number)(?:\s+of\s+(?=\w+\s+(?:in|of)))?)\s+(?:of|in|from|between|to)\s+(?P<rest>.+)$", re.I)
_FILLER = re.compile(r"^(?:there|a|an|the|in|on|of|at|each|one|by)\s+|\s+(?:have|has|had|there|in\s+total|contain|get|away|made\s+of|called)$", re.I)


def _one(word):
    """"bones" -> "bone", "bodies" -> "body": enough to match a noun in either number."""
    word = word.casefold()
    if word in ("teeth", "feet", "people", "men", "women", "children"):
        return {"teeth": "tooth", "feet": "foot", "people": "people", "men": "man", "women": "woman", "children": "child"}[word]
    return re.sub(r"ies$", "y", word) if word.endswith("ies") else re.sub(r"(?<=[^s])s$", "", word)


def _either(noun):
    """A pattern for a noun in the singular or plural, and as "four-chambered"."""
    single = _one(noun)
    odd = {"tooth": "teeth", "foot": "feet", "man": "men", "woman": "women", "child": "children"}.get(single)
    return rf"(?:{re.escape(single)}(?:s|es|ed)?|{re.escape(single[:-1])}ies|{odd or re.escape(noun)})"


def parse(question):
    """What number does this question ask for? None for other questions."""
    text = re.sub(r"\s+", " ", question).strip().rstrip("?!. ")

    def clean(rest):
        before = None
        while before != rest:
            before, rest = rest, _FILLER.sub("", rest).strip()
        return rest
    if match := _COUNT.match(text):
        noun = _either(match["thing"].split()[-1])
        gives = re.compile(rf"\b{_NUM}\b(?:[\s-]+(?!and\b|or\b|of\b)[\w'-]+){{0,3}}?[\s-]+{noun}\b|\bnumber\s+of\s+(?:\w+\s+)?{noun}\b[^.;]{{0,40}}?\b{_NUM}\b|\b{noun}\b[^.;,]{{0,25}}?\((?:\w+\s+)?{_NUM}\b", re.I)
        return Asked("count", match["thing"], clean(match["rest"]), gives)
    if match := _HOW.match(text):
        words, unit = _MEASURES[match["how"].casefold()]
        if match["how"].casefold() != "far":
            unit += _ELSEWHERE       # "the deepest trench, about 200 km east of the islands" gives no depth
        near = rf"(?:\b(?:{words})\b[^;]{{0,90}}?\b{_NUM}{unit}|\b{_NUM}{unit}[^;]{{0,60}}?\b(?:{words})\b)"
        rest = re.sub(r"\s+(?:away|from\s+(?:here|us))$", "", clean(match["rest"]), flags=re.I)
        return Asked("measure", match["how"].casefold(), rest, re.compile(near, re.I))
    if match := _VALUE.match(text):
        head = match["thing"].split()[-1]
        near = rf"\b{re.escape(match['thing'])}\b[^;]{{0,90}}?\b{_NUM}(?:\s*(?:million|billion))?|\b{_NUM}[^;]{{0,60}}?\b{re.escape(match['thing'])}\b" if head else ""
        return Asked("value", match["thing"], clean(match["rest"]), re.compile(near, re.I))
    return None


def queries(asked):
    """What to look up, best first: the subject itself, then the subject with the thing counted or measured."""
    subject = "association football" if re.fullmatch(r"(?:football|soccer)(?:\s+team)?", asked.subject, re.I) else asked.subject
    asked = asked._replace(subject=subject)
    parts = [part for part in re.split(r"\s+(?:from|to|and)\s+(?:the\s+)?", asked.subject) if part]
    if not parts:
        return [asked.thing]
    noun = _one(asked.thing) if asked.kind == "count" else asked.thing if asked.kind == "value" else _NOUNS.get(asked.thing, "")
    *before, last = parts[0].split()
    first = [asked.subject, *parts]
    if last.islower():
        first.append(" ".join([*before, _one(last)]))
        first.append(f"{_one(last)} {noun}")             # "human tooth", "heart chamber"
        first += [_one(last), " ".join(before)]          # "human heart" -> "heart", "football team" -> "football"
    first += [f"{asked.subject} {noun}", f"{noun} {asked.subject}"]
    if asked.kind == "count":
        first += [f"{asked.thing} {asked.subject}", noun]        # the search does not know that "bones" are "bone"
    return list(dict.fromkeys(" ".join(query.split()) for query in first if query.strip()))


_WORDS = {word: number for number, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {word: 10 * number for number, word in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
_METRES = [(r"km|kilomet", 1000), (r"mm|millimet", .001), (r"cm|centimet", .01), (r"mi\b|mile", 1609.34), (r"ft|feet|foot", .3048), (r"inch", .0254),
           (r"AU|astronomical", 1.495979e11), (r"light", 9.4607e15), (r"fathom", 1.8288), (r"m\b|met", 1)]
_STAGE = re.compile(r"\b(?:at\s+birth|born|newborns?|bab(?:y|ies)|infants?|embryos?|children|initially|originally|formerly|once\s+had|at\s+first|"
                    r"proposed|planned|fossils?|prehistoric|extinct|mutations?|disorders?|fiction\w*|record\s+dive)\b", re.I)
_ONLY_SOME = re.compile(r"\b(?:these|those|other|another|first|last|next|remaining|additional|extra|more|fewer|only|of\s+the|(?:sets?|pairs?)\s+of|the\s+(?:outer|inner|upper|lower)|announced|discovered|found|identified|added|"
                        r"gained|lost|sighted|includ(?:es|ing))\s*(?:(?:the|a|an|about|around|some|at\s+least)\s*)*$", re.I)


def _value(asked, text):
    """The number of a match, in one unit per kind so that "36,000 feet" and "10,973 m" agree."""
    found = [*re.finditer(rf"\b{_NUM}\b(?P<unit>[^\d]*)", text, re.I)]
    if not found:
        return None
    one = found[-1] if asked.kind == "measure" and not re.match(_NUM, text, re.I) else found[0]
    token = re.match(_NUM, one.group(), re.I).group().casefold()
    if token[0].isdigit():
        value = float(re.match(r"\d[\d,]*(?:\.\d+)?", token).group().replace(",", ""))
    else:
        tens, _, units = token.partition("-")
        value = _WORDS.get(token, _TENS.get(tens, 0) + _WORDS.get(units, 0) if tens in _TENS else None)
    if value is None or asked.kind == "count":
        return value
    unit = one["unit"].strip(" -")
    value *= 1e6 if unit.startswith("million") else 1e9 if unit.startswith("billion") else 1
    unit = re.sub(r"^(?:million|billion)\s+", "", unit)
    if asked.kind == "measure" and _MEASURES[asked.thing][1].startswith(_LENGTH[:6]) or asked.thing == "far":
        value *= next((factor for pattern, factor in _METRES if re.match(pattern, unit, 0 if pattern == "AU|astronomical" else re.I)), 1)
    return value


def answers(asked, pages, words):
    """[(score, page, sentence, value)] that give the number, best first. pages: [(page, title, sentences)] in the order
    found; words(text) -> its stems. The subject must be in the sentence or in the page's title."""
    subject, thing, found = words(asked.subject), words(asked.thing), []
    for order, (page, title, sentences) in enumerate(pages):
        titled = words(re.sub(r"\s*\(.*\)$", "", title))
        for place, sentence in enumerate(sentences):
            here, best = None, None
            for match in asked.gives.finditer(sentence):
                value = _value(asked, match.group())
                here = here or words(sentence)
                about = len(subject & (here | titled)) / max(len(subject), 1)
                near = sentence[max(0, match.start() - 25):match.end() + 25]
                if value is None or about < 0.5 or (_STAGE.search(near) and not _STAGE.search(f"{asked.thing} {asked.subject}")):
                    # "300 bones at birth" is not how many people have.
                    continue
                score = 2 * about + len(subject & here) / max(len(subject), 1)
                score += 1.5 if titled and titled <= subject | thing else 0.5 if titled & subject else 0
                score += 0.6 if place == 0 else 0.4 if place < 6 else 0
                if asked.kind == "count":
                    # "eight planets" counts them all; "these four planets" and "two upper chambers" count some.
                    between = len(re.findall(r"[\w']+", match.group())) - 2
                    score -= 1.2 * min(between, 2) if "number of" not in match.group().casefold() else 0
                    if re.search(r"\b(?:\w+(?:est|ean)|main|major|biggest|most|new|irregular)\b", match.group(), re.I):
                        continue             # "the four largest moons"
                    dated = [int(year) for year in re.findall(r"\b(?:1[5-9]|20)\d\d\b", sentence)]
                    score -= 3 if dated and max(dated) < date.today().year - 2 else 0       # "In 2018 ... 79 known moons"
                    score -= 2 if _ONLY_SOME.search(sentence[:match.start()]) else 0
                    score -= 1 if re.search(r"\bthe\s*$", sentence[:match.start()], re.I) else 0     # "the four giant planets"
                score -= 0.05 * order + 0.5 * min(len(sentence), 600) / 600
                if best is None or score > best[0]:
                    best = (score, page, sentence, value)
            if best:
                found.append(best)
    return sorted(found, key=lambda one: -one[0])


def agreed(asked, found, drafted=""):
    """The sentences that agree on one number, or []. A count must be the same; measured depths of one trench differ a little.

    A number that the language model also gave from memory needs one sentence: two independent sources agree. Any other
    number needs a clear sentence, and clearly more behind it than any other number has."""
    apart, groups = 1.0 if asked.kind == "count" else 1.04, []
    for _, _, _, value in found[:12]:
        group = [one for one in found[:12] if max(one[3], value) <= apart * min(one[3], value) or one[3] == value]
        groups.append((sum(max(one[0], 0) ** 2 for one in group), group))
    if not groups:
        return []
    weight, best = max(groups, key=lambda pair: pair[0])
    rest = max((total for total, group in groups if not any(one in best for one in group)), default=0)
    clear = [one for one in best if one[0] >= (4 if len(best) == 1 else 3)] or (
        len({one[1] for one in best}) > 1 and min(one[0] for one in best) >= 1)      # or two articles that agree
    if clear and rest <= 0.6 * weight:
        return best
    return [one for one in found if says(asked, drafted, [one])] if drafted else []


def contradicted(asked, found, answer):
    """Do the clearest sentences give another number than this answer, while no good sentence gives the answer's?"""
    clear = agreed(asked, found)
    return bool(clear) and says(asked, answer, clear) is False and not any(
        one[0] > 1.5 and says(asked, answer, [one]) for one in found)


def says(asked, text, group):
    """Does the text give a number of the group? (True, False, or None when it gives no such number at all.)"""
    values = [value for match in asked.gives.finditer(text) if (value := _value(asked, match.group())) is not None]
    apart = 1.0 if asked.kind == "count" else 1.05
    return any(max(value, one[3]) <= apart * min(value, one[3]) for value in values for one in group) if values else None
