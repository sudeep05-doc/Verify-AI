"""Why a check ended in "Can't tell", in plain words: what was read, what is missing and what the visitor can do.

Only what the check really found is said here. Nothing in this file decides an answer.
"""

import re

_FUTURE = re.compile(r"\b(?:will|won't|going\s+to|shall)\b(?!\s+(?:smith|ferrell|durant|rogers|turner)\b)", re.I)
_TASTE = re.compile(
    r"\b(?:beautiful|ugly|boring|amazing|awesome|greatest|coolest|nicest|funniest|tastiest|overrated|underrated|worst|lovely|"
    r"delicious|should|ought\s+to|better\s+than|worse\s+than)\b", re.I)
NEWER = ("today", "yesterday", "tonight", "this week", "this month", "this year", "just", "recently", "currently", "now", "latest", "new")


def listed(names, joiner="or"):
    names = list(names)
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} {joiner} {names[-1]}" if names else ""


MONTHS = ("January February March April May June July August September October November December").split()


def pages(sources):
    """["Wikipedia: Angkor Wat", "Wikidata: Pune"] -> "Wikipedia's article on Angkor Wat and Wikidata's record of Pune"."""
    said = []
    for source in sources:
        site, _, page = source.partition(": ")
        said.append({"Wikipedia": "Wikipedia's article on {}", "Wikidata": "Wikidata's record of {}"}.get(site, f"a report from {page or site}").format(page))
    return listed(list(dict.fromkeys(said))[:2], "and")


def future(text):
    return bool(_FUTURE.search(text))


def opinion(text):
    return bool(_TASTE.search(text))


def nothing_to_check(text):
    """Why a text holds no statement we can check."""
    if taste := _TASTE.search(text):
        return f"This is an opinion (\u201c{taste.group().lower()}\u201d), not a fact, so evidence can't prove it true or false."
    if _FUTURE.search(text):
        return "This is about something that hasn't happened yet, so there is no evidence to check."
    return ("We found no statement here that can be checked. Write a full sentence that says something about a person, "
            "place, event or number.")


def _newer(text, snapshot):
    """Could this be newer than our copy of Wikipedia? snapshot: "2026-12-01"."""
    snapshot = re.sub(r"\D", "", snapshot or "")
    if not re.fullmatch(r"\d{8}", snapshot):
        return ""
    years = [int(year) for year in re.findall(r"\b20\d\d\b", text)]
    if not (any(year >= int(snapshot[:4]) for year in years) or any(re.search(rf"\b{word}\b", text, re.I) for word in NEWER)):
        return ""
    return f" Our copy of Wikipedia is from {MONTHS[int(snapshot[4:6]) - 1]} {snapshot[:4]}, so anything newer may be missing."


def unproven(text, name="", others=(), article="", missing=(), read=(), leaning="", snapshot="", question=False):
    """The reason as one or two sentences.
    name/others: the subject, and the people it could mean when nobody stands out. article: the subject's own
    article, when there is one. missing: words of the claim that article never uses. read: the sources looked at.
    leaning: "true" or "false" when the evidence pointed one way, but too weakly."""
    this = "this question" if question else "this"
    if others:
        return (f"\u201c{name}\u201d could mean {listed(others)}, and we couldn't tell which one you mean. "
                "Write the full name and we'll check again.")
    if _FUTURE.search(text):
        return f"This is about something that hasn't happened yet, so no source can {'answer' if question else 'prove'} it."
    if taste := _TASTE.search(text):
        return (f"This depends on opinion (\u201c{taste.group().lower()}\u201d), so facts alone can't "
                f"{'answer it' if question else 'prove it true or false'}.")
    newer = _newer(text, snapshot)
    if not article and not read:
        if question and not name:
            return f"We searched Wikipedia and the news, but found no sentence that clearly answers this. We'd rather say so than guess.{newer}"
        about = f" about \u201c{name}\u201d" if name else f" on {this}"
        return (f"We found no Wikipedia article or trusted news report{about}. It may be very new, very local, or spelled differently."
                f"{newer}")
    where = f"Wikipedia's article on {article}" if article else pages(read)
    if question:
        return (f"We read {where}, but found no sentence that clearly answers this. We'd rather say so than guess.{newer}")
    if leaning:
        return (f"What we found in {where} suggests this may be {leaning}, but it isn't clear enough to be sure.{newer}")
    if article and missing:
        words = listed([f"\u201c{word}\u201d" for word in missing[:2]])
        return f"We read {where}, and it never mentions {words}. So we can't say whether this is true or false.{newer}"
    return f"We read {where}. It covers this topic, but no sentence clearly says whether this is true or false.{newer}"
