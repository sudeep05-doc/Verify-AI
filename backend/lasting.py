"""How long something lasted, worked out from the start and end dates in its own article.

"The American Civil War lasted 4 years" is right because its article opens "(April 12, 1861 – May 26, 1865)". The
evidence model compares words, not dates: it called this false and "lasted 4 decades" true. Pure logic, no models.
"""
import re
from datetime import date

_UNITS = {"day": 1, "week": 7, "month": 30.44, "year": 365.25, "decade": 3652.5, "century": 36525}
_WORDS = {word: number for number, word in enumerate(
    "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(), 1)}
_WORDS |= {"a": 1, "an": 1, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
           "hundred": 100, "a hundred": 100, "one hundred": 100}
_NUMBER = (r"\d+(?:\.\d+)?|(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)-(?:one|two|three|four|five|six|seven|eight|nine)|(?:a|one) hundred|"
           + "|".join(sorted((word for word in _WORDS if " " not in word), key=len, reverse=True)))
_UNIT = r"days?|weeks?|months?|years?|decades?|centur(?:y|ies)"
_LIMIT = (r"(?P<limit>only|just|exactly|about|around|approximately|roughly|nearly|almost|over|more than|at least|less than|fewer than|under|"
          r"at most|up to)?")
_CLAIM = re.compile(rf"^(?P<what>.+?)\s+(?:lasted|went on|continued|was fought|raged)(?:\s+for)?(?:\s+a total of)?\s*{_LIMIT}\s*"
                    rf"(?P<number>{_NUMBER})\s+(?P<unit>{_UNIT})(?P<half>\s+and a half)?\s*[.!]?$", re.I)
_MONTHS = "January February March April May June July August September October November December".split()
_MONTH = "|".join(_MONTHS)
# "12 April 1861", "April 12, 1861", "April 1861", "1861"; the start may leave out what the end says: "July 1–3, 1863".
_START = (rf"(?:(?P<ad1>\d{{1,2}})(?!\d)\s*)?(?:(?P<am>{_MONTH})\s*)?(?:(?P<ad2>\d{{1,2}})(?!\d),?\s*)?(?P<ay>\d{{3,4}})?")
_END = (rf"(?:(?P<bd1>\d{{1,2}})(?!\d)\s*)?(?:(?P<bm>{_MONTH})\s*)?(?:(?P<bd2>\d{{1,2}})(?!\d),?\s*)?,?\s*(?P<by>\d{{3,4}})")
_BRACKET = re.compile(rf"^(?:c\.\s*)?{_START}\s*[–—-]\s*{_END}$")
_FROM = re.compile(rf"(?:\b(?:from|between)|,)\s+{_START}\s*(?:to|until|till|and|–|—)\s+{_END}\b")
_ADJECTIVE = re.compile(rf"\b(?:a|an|the|this)\s+(?P<number>{_NUMBER})-(?P<unit>day|week|month|year)(?:-long)?\s+(?!old)[a-z]")
_LASTED = re.compile(rf"\b(?:lasted|lasting|continued)\s+(?:for\s+)?(?:about |around |approximately |nearly |almost |over |more than |some )?"
                     rf"(?P<number>{_NUMBER})\s+(?P<unit>{_UNIT})\b")
_BEGAN = re.compile(rf"\b(?:began|started|broke out)\b[^.;]*?\b(?:in|on|of)\s+{_START}\b[^.;]*?\bended\b[^.;]*?\b(?:in|on|of)\s+{_END}\b")
_BC = re.compile(r"\b(?:BC|BCE|century|present(?!-day))\b")
_AT_LEAST, _AT_MOST = {"over", "more than", "at least"}, {"less than", "fewer than", "under", "at most", "up to"}
_BELOW = {"nearly", "almost"}
_HAPPENED = re.compile(r"\b(?:war|battle|siege|conflict|revolution|rebellion|uprising|revolt|mutiny|crisis|famine|pandemic|epidemic|plague|campaign|"
                       r"invasion|occupation|blockade|strike|genocide|dynasty|empire|era|age|period|movement|depression|recession|expedition|"
                       r"voyage|mission|trial|reign|republic|drought|games|olympics|tournament|world cup|festival|exhibition|emergency)\b", re.I)


def claimed(claim):
    """(what, limit word, days said, days in one unit) for "The war lasted four years", or None."""
    match = _CLAIM.match(claim.strip())
    if not match or re.search(r"\b(?:not|never|until|since)\b", match["what"], re.I):
        return None
    return match["what"], (match["limit"] or "").casefold(), *_days(match["number"], match["unit"], match["half"])


def _edges(year, month, day):
    """(earliest, latest) day a written date can be, or None."""
    try:
        if month and day:
            exact = date(int(year), _MONTHS.index(month) + 1, int(day))
            return exact, exact
        if month:
            number = _MONTHS.index(month) + 1
            return date(int(year), number, 1), date(int(year), number, 28)
        return date(int(year), 1, 1), date(int(year), 12, 31)
    except ValueError:
        return None


def _span(match):
    """(fewest, most) days from the start to the end, or None."""
    begun, ended = match["ad1"] or match["ad2"], match["bd1"] or match["bd2"]
    if not (match["ay"] or match["am"] or begun):
        return None
    if (begun or ended) and not (match["am"] or match["bm"]):
        return None
    start = _edges(match["ay"] or match["by"], match["am"] or (match["bm"] if begun else None), begun)
    end = _edges(match["by"], match["bm"] or (match["am"] if ended else None), ended)
    if not start or not end or start[0] > end[1]:
        return None
    return max(0, (end[0] - start[1]).days) + 1, (end[1] - start[0]).days + 1


def _days(number, unit, half=""):
    """(days, days in one unit)"""
    word = number.casefold()
    if "-" in word:
        tens, ones = word.split("-")
        count = _WORDS[tens] + _WORDS[ones]
    else:
        count = _WORDS.get(word) or float(word)
    one = _UNITS[re.sub(r"ies$", "y", unit.casefold()).rstrip("s")]
    return (count + (0.5 if half else 0)) * one, one


def _told(sentence):
    """(fewest, most) days when the sentence says how long it was: "a ten-week war", "lasted nearly eight years"."""
    found = [_days(match["number"], match["unit"]) for match in (*_ADJECTIVE.finditer(sentence), *_LASTED.finditer(sentence))]
    return (found[0][0] - 0.5 * found[0][1], found[0][0] + 0.5 * found[0][1]) if len(found) == 1 else None


def span(sentences, name):
    """((fewest, most) days, sentence) as the article's opening gives it, or None. name: the article's title."""
    title = re.sub(r"\s*\([^)]*\)$", "", name)
    words = {word for word in re.findall(r"\w+", title.casefold()) if len(word) > 3}
    for number, sentence in enumerate(sentences[:3]):
        said = set(re.findall(r"\w+", sentence.casefold()))
        if words and not words & said:
            continue
        if number == 0 and re.search(r"\b(?:born|politician|actor|actress|singer|writer)\b", sentence):
            return None            # a person: those are the dates of a life
        found = []
        for bracket in re.findall(r"\(([^()]*)\)", sentence) if number == 0 else ():
            for part in re.split(r";\s*", bracket):
                if (match := _BRACKET.match(part.strip())) and not _BC.search(bracket):
                    found.append(_span(match))
        if not found and not _BC.search(sentence):
            found = [_span(match) for pattern in (_FROM, _BEGAN) for match in pattern.finditer(sentence)]
        found = [one for one in found if one]
        if not found and (told := _told(sentence)):
            found = [told]
        if len(found) == 1:
            return found[0], sentence
        if found:
            return None
    return None


def an_event(name, sentences):
    return bool(_HAPPENED.search(name) or sentences and _HAPPENED.search(sentences[0][:250]))


def agrees(said, known):
    """True, False, or None when it is too close to call. said: from claimed(); known: (fewest, most) days."""
    _, limit, days, unit = said
    fewest, most = known
    if limit in _AT_LEAST:
        return True if fewest >= days * 0.99 else False if most < days * 0.9 else None
    if limit in _AT_MOST:
        return True if most <= days * 1.01 else False if fewest > days * 1.1 else None
    low, high = (days - 0.5 * unit, days + 0.99 * unit) if limit not in _BELOW else (days - unit, days + 0.5 * unit)
    if fewest >= low and most <= high or unit >= 365 and most - fewest > unit and fewest <= days <= most:
        return True
    # People round: "six years" for five years and nine months is right, "ten years" is not.
    slack = max(1.5 * unit if days > 2 * unit else 0.9 * unit, 0.25 * days) if limit != "exactly" else unit
    return False if most < days - slack or fewest > days + slack else None
