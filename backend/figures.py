"""Figures that change, for countries: how many people live there, and how densely.

A population is only worth quoting with its year, and the newest one wins: Wikidata may still say 1.33 billion (2020)
where the country's own article says 1.464 billion (2025). A density nobody states is worked out, and the sum is shown.
This module only reads text and calculates. No model, no network."""
import re
from collections import namedtuple
from datetime import date

import citizenship

Figure = namedtuple("Figure", "value year text source url sentence")

_SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9}
_NUMBER = r"(?P<number>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?:\s+(?P<scale>thousand|million|billion))?"
_YEAR = re.compile(r"\b(?:19|20)\d\d\b")
_TOTAL = re.compile(
    rf"\b(?:population|inhabitants|people|residents)\b[^.;:%]{{0,90}}?\b(?:of|to|at|is|was|were|reached|exceeded|total(?:s|l?ed)|estimated|stood|slightly|over|around|about|approximately|nearly|almost)\s+"
    rf"{_NUMBER}(?!\s*(?:%|per\s?cent|percent|per\b|years?|km|square))", re.I)
_HOME_TO = re.compile(rf"\b(?:home\s+to|has|had|with)\s+(?:an?\s+(?:estimated\s+)?population\s+of\s+)?(?:(?:over|around|about|approximately|nearly|almost|roughly|some|an\s+estimated)\s+)*{_NUMBER}\s+(?:people|inhabitants|residents)\b", re.I)
# Parts of a population, other places, other times and forecasts.
_PART = re.compile(
    r"\b(?:urban|rural|city|cities|capital|town|metropolitan|province|state\s+of|region|island\s+of|north(?:ern)?\s+india|male|female|men|women|children|youth|aged?|under|elderly|muslims?|christians?|"
    r"hindus?|jews?|jewish|buddhists?|catholics?|immigrants?|migrants?|refugees?|foreign|ethnic|speakers?|speak|native|indigenous|diaspora|abroad|overseas|expatriates?|workforce|labou?r|"
    r"live\s+in|living\s+in|below|poverty|deaths?|died|killed|births?|increase\s+of|increased\s+by|grew\s+by|decline\s+of|users?|voters?|students?|displaced|slaves?|animals?|livestock|households?|"
    r"projected|expected|forecast|predicted|will|would|could|by\s+20[3-9]\d|density|gdp|world['\u2019]s\s+population|world\s+population|continent|area\s+had|tourists?|visitors?|unemployed|citizens|serving|army|military)\b", re.I)


def _value(match):
    return float(match["number"].replace(",", "")) * _SCALE.get((match["scale"] or "").lower(), 1)


def populations(country, pages, today=None):
    """Every dated total for the country in its articles [(source, url, sentences)], newest first."""
    this_year, found = (today or date.today()).year, []
    for source, url, sentences in pages:
        for sentence in sentences:
            if _PART.search(sentence):
                continue
            for match in [*_TOTAL.finditer(sentence), *_HOME_TO.finditer(sentence)]:
                value = _value(match)
                # The year that belongs to the number is the nearest one, in the same sentence.
                years = [(min(abs(y.start() - match.end("number")), abs(match.start("number") - y.end())), int(y.group()))
                         for y in _YEAR.finditer(sentence) if not match.start("number") <= y.start() < match.end("number")]
                near = [year for gap, year in sorted(years) if gap <= 60 and year <= this_year]
                if value >= 500 and near and not (value < 2100 and not match["scale"] and "," not in match["number"]):
                    text = sentence[match.start("number"):match.end("scale") if match["scale"] else match.end("number")]
                    found.append(Figure(value, near[0], text, source, url, sentence))
    return sorted(found, key=lambda one: -one.year)


def newest(recorded, written, today=None):
    """The newest population: a figure from the articles if it fits the record (Wikidata's [(value, year)]), else the record's.
    A sentence may be about one city or one people, so a figure that nobody would reach by ordinary growth is dropped."""
    recorded = sorted(((value, year) for value, year in recorded if value and year), key=lambda one: -one[1])
    if not recorded:
        return None
    value, year = recorded[0]
    for one in written:
        apart = 1.08 + 0.03 * abs(one.year - year)
        if one.year > year and max(one.value, value) <= apart * min(one.value, value):
            return one
    return Figure(value, year, f"{value:,.0f}", "", "", "")


_BODY = re.compile(r"\b(?:UN|UNFPA|U\.N\.|United\s+Nations|World\s+Bank|[Cc]ensus)\b")
_IN_HEADLINE = re.compile(rf"\bpopulation\b[^.;:?]{{0,40}}?\b(?:at|is|was|reach(?:es|ed)|hits?|crosse[sd]|stands\s+at|of|to\s+(?:hit|reach|be))\s+{_NUMBER}[^.;:?]{{0,12}}?\bin\s+(?P<year>20\d\d)", re.I)


def in_headlines(name, headlines, newest):
    """The newest population a trusted headline gives with its year and the official body behind it: "UNFPA puts India's
    population at 1.47 billion in 2026". Not a viral billboard, a forecast, or a figure far from the one already known."""
    best = None
    for item in headlines:
        text, match = item["snippet"], _IN_HEADLINE.search(item["snippet"])
        if not match or "?" in text or not _BODY.search(text) or not re.search(rf"\b{re.escape(name)}\b", text, re.I) or not match["scale"]:
            continue
        value, year, published = _value(match), int(match["year"]), (item.get("_published") or "")[:4]
        apart = 1.03 + 0.02 * abs(year - newest.year)
        if not published or year > int(published) or year <= newest.year or max(value, newest.value) > apart * min(value, newest.value):
            continue
        if best is None or year > best.year:
            best = Figure(value, year, text[match.start("number"):match.end("scale")], item["source"], item["url"], text)
    return best


_PLACE = r"(?:the\s+)?(?P<place>[^\W\d][\w.'\u2019 -]*?)"
_ABOUT = r"(?:(?:about|around|approximately|roughly|nearly|almost|over|more\s+than|some|an\s+estimated)\s+)*"
_FOLK = r"(?:people|persons|inhabitants|residents|humans)"
_AREA = r"(?:per|/|a|in\s+(?:each|every|a))\s*(?P<unit>square\s+kilomet(?:re|er)s?|sq\.?\s*km|km2|km\u00b2|square\s+miles?|sq\.?\s*mi(?:les?)?)"
_WHEN = r"(?:,?\s*(?:\(|in\s+|as\s+of\s+)(?P<year>(?:19|20)\d\d)\)?)?"
_IS = r"(?:is|was|stands\s+at|stood\s+at|reached)"
_NUM = _NUMBER
_DENSITY_CLAIMS = [re.compile(pattern, re.I) for pattern in (
    rf"^{_PLACE}['\u2019]s\s+population\s+density\s+{_IS}\s+{_ABOUT}{_NUM}\s*{_FOLK}?\s*{_AREA}{_WHEN}$",
    rf"^the\s+population\s+density\s+(?:of|in)\s+{_PLACE}\s+{_IS}\s+{_ABOUT}{_NUM}\s*{_FOLK}?\s*{_AREA}{_WHEN}$",
    rf"^{_PLACE}\s+(?:has|had)\s+(?:a\s+population\s+density\s+of\s+)?{_ABOUT}{_NUM}\s*{_FOLK}?\s*{_AREA}{_WHEN}$",
)]
_POPULATION_CLAIMS = [re.compile(pattern, re.I) for pattern in (
    rf"^{_PLACE}['\u2019]s\s+(?:current\s+|total\s+)?population\s+{_IS}\s+{_ABOUT}{_NUM}(?:\s+{_FOLK})?{_WHEN}$",
    rf"^the\s+(?:current\s+|total\s+)?population\s+of\s+{_PLACE}\s+{_IS}\s+{_ABOUT}{_NUM}(?:\s+{_FOLK})?{_WHEN}$",
    rf"^{_PLACE}\s+(?:has|had)\s+(?:a\s+(?:current\s+|total\s+)?population\s+of\s+)?{_ABOUT}{_NUM}\s+{_FOLK}{_WHEN}$",
    rf"^{_PLACE}\s+(?:has|had)\s+a\s+(?:current\s+|total\s+)?population\s+of\s+{_ABOUT}{_NUM}{_WHEN}$",
    rf"^{_ABOUT}{_NUM}\s+{_FOLK}\s+(?:live|lived)\s+in\s+{_PLACE}{_WHEN}$",
)]
_NOW = r"(?:\s+(?:now|today|currently|right\s+now|at\s+present|these\s+days))?"
_KIND = r"(?:current|total|latest|present|exact|recent|whole)\s+"
_DENSITY_QUESTIONS = [re.compile(pattern, re.I) for pattern in (
    rf"^how\s+(?:densely|thickly)\s+(?:is|are)\s+{_PLACE}\s+populated{_NOW}$",
    rf"^how\s+densely\s+populated\s+(?:is|are)\s+{_PLACE}{_NOW}$",
    rf"^(?:what(?:['\u2019]?s|\s+is)\s+)?(?:the\s+)?(?:{_KIND})?population\s+density\s+(?:of|in)\s+{_PLACE}{_NOW}$",
    rf"^what(?:['\u2019]?s|\s+is)\s+{_PLACE}['\u2019]s\s+population\s+density{_NOW}$",
    rf"^how\s+many\s+{_FOLK}\s+(?:live\s+|are\s+there\s+)?per\s+(?:square\s+kilomet(?:re|er)|sq\.?\s*km|km2)\s+in\s+{_PLACE}{_NOW}$",
)]
_POPULATION_QUESTIONS = [re.compile(pattern, re.I) for pattern in (
    rf"^(?:what(?:['\u2019]?s|\s+is)\s+)?(?:the\s+)?(?:{_KIND})*population\s+(?:of|in)\s+{_PLACE}{_NOW}$",
    rf"^what(?:['\u2019]?s|\s+is)\s+{_PLACE}['\u2019]s\s+(?:{_KIND})*population{_NOW}$",
    rf"^how\s+(?:big|large|high)\s+is\s+the\s+(?:{_KIND})*population\s+of\s+{_PLACE}{_NOW}$",
    rf"^how\s+many\s+{_FOLK}\s+(?:live|are\s+living|are\s+there|are|reside)\s+in\s+{_PLACE}{_NOW}$",
    rf"^how\s+many\s+{_FOLK}\s+(?:does|do)\s+{_PLACE}\s+have{_NOW}$",
    rf"^how\s+(?:populated|populous)\s+is\s+{_PLACE}{_NOW}$",
)]

_CONTINENT = r"(?P<scope>asia|europe|africa|north\s+america|south\s+america|oceania)"
_TOP = re.compile(
    rf"^{_PLACE}\s+(?P<is>is|has)\s+(?P<what>(?:the\s+)?(?:\w+est|most\s+\w+)\b[\w\s,-]*?)\s+(?:in|of)\s+{_CONTINENT}$", re.I)
_RANK = re.compile(r"\b(?:stands?|ranks?|ranked|ranking|position|place)\b", re.I)
_SCOPE = re.compile(rf"\b(?:{_CONTINENT}|(?P<world>world|globally|worldwide|global))", re.I)
_PEOPLE = re.compile(r"\bpopulat\w*|\bpopulous\b|\bpeople\b|\binhabitants\b", re.I)


def _scope(name):
    return " ".join(word.capitalize() for word in name.split())


def top_of_continent(claim):
    """(country, the same claim about the whole world, continent) for "India is the most populous country in Asia", or None.
    What is first in the world is also first on its own continent."""
    text = re.sub(r"\s+", " ", claim).strip().rstrip("!. ")
    match = _TOP.match(text)
    name = country(match["place"]) if match else ""
    if not name or _scope(match["scope"]) not in citizenship.CONTINENTS.get(name, ()):
        return None
    return name, f"{match['place']} {match['is']} {match['what']} in the world.", _scope(match["scope"])


def rank_asked(question, before=()):
    """A statement to check for "where does it stand in Asia?" after talk about India's population, or "".
    Only the first place can be checked this way; before: the earlier messages, newest last."""
    scope = _SCOPE.search(question)
    if not scope or not _RANK.search(question):
        return ""
    recent = [question, *reversed(list(before)[-4:])]
    if not any(_PEOPLE.search(text) for text in recent):
        return ""
    for text in recent:
        names = [country(run) for run in re.findall(r"[A-Za-z][\w.'-]*(?:\s+(?:and\s+|of\s+)?[A-Z][\w.'-]*)*", re.sub(r"['\u2019]s\b", "", text))]
        if name := next(filter(None, names), ""):
            where = _scope(scope["scope"]) if scope["scope"] else "the world"
            return f"{_start(_the(name))} is the most populous country in {where}."
    return ""


Claimed = namedtuple("Claimed", "kind country value year")


_MOST_POPULOUS = re.compile(rf"^{_PLACE}\s+is\s+the\s+(?:[\w-]+\s+)?most\s+populous\b", re.I)


def country(name):
    """The country a visitor means by "india" or "the US", or "". Not "Georgia": that may be the American state."""
    found = citizenship._NAMES.get(citizenship._plain(re.sub(r"^the\s+", "", name.strip(" ?.!"), flags=re.I)), "")
    return "" if found == "Georgia" else found


_IN_YEAR = re.compile(r"\s*,?\s*\b(?:in|for|as\s+of|during|by|according\s+to(?:\s+the)?)\s+(?:the\s+year\s+)?(?:19|20)\d\d"
                      r"(?:\s+(?:latest\s+|official\s+)?(?:reports?|data|figures?|estimates?))?\b", re.I)


def year_asked(question):
    found = _YEAR.findall(question)
    return int(found[-1]) if found else None


_GOES_ON = re.compile(r"^\W*(?:(?:so|and|but|ok(?:ay)?|then|now)\W+)*(?:(?:what|how)\s+about|in|for|as\s+(?:per|of)|according\s+to|by|from|since)\b", re.I)
_SAYS_LITTLE = set("so and but ok okay then now what how about in for as per of according to by from since the a an is are latest newest new recent current official "
                   "report reports data figure figures estimate estimates number numbers year un unfpa united nations census survey this today it its their "
                   "population people density please tell me give show".split())


def continued(question, before=()):
    """"what about according to 2026 latest report ?" after India's population -> "what is the population of India in 2026?",
    and "what about China?" the same for China. "" when the message brings a topic of its own."""
    text = re.sub(r"\s+", " ", question).strip().rstrip("?!. ")
    year = year_asked(text)
    if not _GOES_ON.match(text) or len(text.split()) > 14:
        return ""
    own = " ".join(word for word in re.findall(r"[^\W\d_][\w.'\u2019-]*", text) if word.casefold().strip(".") not in _SAYS_LITTLE)
    place = country(own) if own else ""
    if (own and not place) or not (year or place or re.search(r"\b(?:latest|newest|recent|current|now|today|density|population)\b", text, re.I)):
        return ""
    for said in reversed(list(before)[-6:]):
        topic = claimed(said) or (match := _MOST_POPULOUS.match(said)) and Claimed("population", country(match["place"]), 0, None)
        if topic is None and (wanted := asked(said)):
            topic = Claimed(*wanted, 0, None)
        if topic and topic.country:
            kind = "density" if re.search(r"\bdens", text, re.I) else "population" if re.search(r"\bpopulation\b", text, re.I) else topic.kind
            return (f"what is the population{' density' if kind == 'density' else ''} of {_the(place or topic.country)}"
                    f"{f' in {year}' if year else ''}?")
        if len(said.split()) > 3 and re.search(r"\b(?:is|was|has|had)\b", said) and not re.match(r"\W*(?:we|please|i)\b", said, re.I):
            return ""       # the talk has moved on to something else
    return ""


def asked(question):
    """("population" or "density", country) for a question about a country's people, else None."""
    text = _IN_YEAR.sub("", re.sub(r"\s+", " ", question).strip().rstrip("?!. ")).strip(" ,")
    for kind, patterns in (("density", _DENSITY_QUESTIONS), ("population", _POPULATION_QUESTIONS)):
        for pattern in patterns:
            if (match := pattern.match(text)) and (name := country(match["place"])):
                return kind, name
    return None


def with_country(question, before=()):
    """"how many people live there?" after "Japan had a population of ..." -> "how many people live in Japan?".
    Only when the last answer starts with the country: after "The capital of Australia is Canberra", "there" may be either."""
    name = ""
    for text in reversed(list(before)[-4:]):
        words = re.sub(r"^the\s+", "", text.strip(), flags=re.I).split()[:4]
        name = next(filter(None, (country(re.sub(r"['\u2019]s$", "", " ".join(words[:size]))) for size in range(len(words), 0, -1))), "")
        if name:
            break
    if not name:
        return question
    text = re.sub(r"\b(live|living|are|reside)\s+there\b", rf"\1 in {name}", question, flags=re.I)
    text = re.sub(r"\b(?:its|their)\b", f"{name}'s", text, flags=re.I)
    return re.sub(r"\bit\b", name, text, flags=re.I)


def claimed(claim):
    """The population or density (per square kilometre) a claim gives a country, or None."""
    text = re.sub(r"\s+", " ", claim).strip().rstrip("!. ")
    for kind, patterns in (("density", _DENSITY_CLAIMS), ("population", _POPULATION_CLAIMS)):
        for pattern in patterns:
            if (match := pattern.match(text)) and (name := country(match["place"])):
                value = _value(match)
                if kind == "density" and re.search(r"mi", match["unit"], re.I) and not re.search(r"kilo|km", match["unit"], re.I):
                    value /= 2.589988
                return Claimed(kind, name, value, int(match["year"]) if match["year"] else None)
    return None


def _the(name):
    return f"the {name}" if re.match(r"United |Netherlands|Philippines|Maldives|Bahamas|Gambia|Comoros|Seychelles|Czech|Dominican Rep|Central Af|Marshall|Solomon|"
                                     r"Democratic Rep|Republic of", name) else name


def _start(text):
    return text[:1].upper() + text[1:]


def density(figure, area):
    exact = figure.value / area
    return round(exact) if exact >= 10 else round(exact, 1)


def reply(kind, name, figure, area=None):
    """The answer as one sentence with its year, which then goes through the ordinary check."""
    if kind == "population":
        return f"{_start(_the(name))} had a population of about {figure.text} in {figure.year}."
    return f"{_start(_the(name))} has about {density(figure, area):,} people per square kilometre."


def worked_out(name, figure, area):
    return (f"No source gives this directly, so we worked it out: {figure.text} people ({figure.year}) \u00f7 {area:,.0f} square kilometres "
            f"= about {density(figure, area):,} per square kilometre.")


def judge(said, figure, area=None):
    """True, False, or None when the claim is too close to call or about another year."""
    if said.kind == "population":
        if said.year and said.year != figure.year:
            return None
        ours, close, far = figure.value, 1.05, 1.25
    else:
        # Counting only land or also lakes moves a density by some percent.
        ours, close, far = figure.value / area, 1.15, 1.5
    apart = max(said.value, ours) / max(min(said.value, ours), 1e-9)
    return True if apart <= close else False if apart >= far else None


_PER_UNIT = r"(?:square|sq|km|kilomet(?:re|er)|mile|hour|minute|second|day|week|month|year|person|capita|head|lit(?:re|er))\b"
_RATE = re.compile(rf"\d[\d,.]*\s+(?:(?:[a-z]+\s+){{0,3}}(?:per|every)|(?!(?:is|was|has|had|by)\b)[a-z]+\s+an?)\s+{_PER_UNIT}", re.I)


def numbers(text):
    return {number.replace(",", "").rstrip(".") for number in re.findall(r"\d+(?:[.,]\d+)*", text or "")}


def is_rate(claim):
    """"450 people per square kilometre": a source that gives only a total does not say this."""
    return bool(_RATE.search(claim))


_VALUE = re.compile(_NUMBER, re.I)
_SMALL = {word: number for number, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())}


def unstated(answer, text):
    """The numbers of an answer that the text does not give, also not rounded: 1.46 billion is fine for 1.464 billion,
    450 is not fine for a text that says 445 or gives no such number."""
    given = [_value(match) for match in _VALUE.finditer(text)]
    given += [number for word, number in _SMALL.items() if re.search(rf"\b{word}\b", text, re.I)]
    missing = []
    for match in _VALUE.finditer(answer):
        value, decimals = _value(match), len(match["number"].partition(".")[2])
        step = _SCALE.get((match["scale"] or "").lower(), 1) * 10 ** -decimals
        margin = 0.5 * step * 1.0001 if value >= 20 else 1e-9
        if not any(abs(value - other) <= margin for other in given):
            missing.append(match.group())
    return missing
