"""Which article a name means, and which pages are only about something of the same name.

"PM Modi" is Narendra Modi: not Lalit Modi, not the film "PM Narendra Modi". "The Eiffel Tower" is the one
in Paris: not its copy in Texas. Text only; detector.py does the looking up.
"""

import re

_ROLES = re.compile(
    r"^(?:the\s+)?(?:(?:former|late|current|then|ex)[\s-]+)*(?:pm|cm|prime\s+minister|chief\s+minister|president|vice\s+president|"
    r"chancellor|home\s+minister|finance\s+minister|minister|governor|senator|mr|mrs|ms|dr|prof|professor|sir|shri|smt|ceo|actor|"
    r"actress|singer|cricketer|footballer|captain|justice|saint|king|queen|emperor)\.?\s+(?=\w)", re.I)
_REFERS = re.compile(r"\b(?:may\s+(?:also\s+)?|(?:most\s+)?commonly\s+|usually\s+|often\s+|can\s+)refers?\s+to\b", re.I)
_SURNAME = re.compile(
    r"\b(?:is|are|was)\b[^.]{0,90}\b(?:sur|family\s+|given\s+|first\s+|last\s+|clan\s+)name\b|"
    r"\b(?:sur|family\s+|given\s+)name\b[^.]{0,60}\bof\b", re.I)
_WORK = (r"(?:films?|movies?|television\s+series|tv\s+series|web\s+series|miniseries|series|documentary|docudrama|biopic|sitcom|albums?|"
         r"songs?|singles?|soundtrack|novels?|books?|biograph(?:y|ies)|bibliography|play|musical|opera|paintings?|video\s+games?|games?|"
         r"comics?|magazine|episode|podcast)")
_WORK_WORD = re.compile(rf"\b{_WORK}\b", re.I)
_IS_WORK = re.compile(rf"^[^.]{{0,200}}?\b(?:is|was|are)\s+(?:an?|the|one\s+of)\b[^.,;]{{0,90}}?\b{_WORK}\b", re.I)
# Words that show the claim is about a work, though it never says "film" or "song".
_ABOUT_WORK = re.compile(
    rf"\b(?:{_WORK}|starr(?:ing|ed|s)|directed|director|producer|screenplay|box\s+office|gross(?:ed|ing)?|premiered|released?|episodes?|"
    r"oscars?|academy\s+awards?|grammys?|emmys?|bafta|cast|sequel|remake|soundtrack|lyrics|charts?|billboard|netflix|hbo|portray(?:ed|s)|"
    r"dramas?|comed(?:y|ies)|sitcom|shows?|aired|airs|prime-time|played\s+by|written\s+by|wrote|season|stars|novelist|fiction(?:al)?|characters?|band|tour|recorded|published)\b", re.I)
_COPY = re.compile(r"\b(?:replicas?|statues?|cop(?:y|ies)|scale\s+models?|miniatures?|derivatives?|imitations?|popular\s+culture)\b", re.I)
_SMALL = {"the", "a", "an", "of", "and", "in", "on", "at", "for", "to", "de", "la", "le", "is", "was"}


def words(text):
    return {re.sub(r"(?:'s|\u2019s)$", "", word) for word in re.findall(r"[^\W_]+(?:['\u2019][^\W_]+)?", text.casefold())} - _SMALL


def without_role(name):
    """"PM Modi" -> "Modi". "King" alone stays."""
    while (shorter := _ROLES.sub("", name.strip())) != name.strip() and shorter:
        name = shorter
    return name.strip()


def surname(opening):
    """Is this article about a family name, not about one person?"""
    return bool(_SURNAME.search(opening[:400]))


def lists_names(opening):
    """Is this article only about a surname, or a list of things of that name?"""
    return surname(opening) or bool(_REFERS.search(opening[:200]))


def role_in_full(name):
    return re.sub(r"^CM\b", "Chief Minister", re.sub(r"^PM\b", "Prime Minister", name, flags=re.I), flags=re.I)


def person(opening):
    return bool(re.search(r"\((?:[^()]{0,80}\b)?(?:born\b|[^()]*\b\d{3,4}\s*[\u2013-]\s*[^()]*\d{3,4})|\b(?:is|was)\s+an?\b[^.]{0,80}\b(?:politician|"
                          r"actor|actress|cricketer|footballer|singer|businessman|businesswoman|scientist|writer|leader|monk|lawyer|player)\b",
                          opening[:500], re.I))


def introduced(opening, title):
    """"Rahul Gandhi (born 19 June 1970) is an Indian politician and ..." -> the same without the brackets, or ""."""
    text = re.sub(r"\s*\((?:[^()]|\([^()]*\))*\)", "", opening)
    found = re.match(r"(.{15,400}?(?:[a-z0-9\u201d\"']{2}))\.(?=\s+[A-Z\u201c]|\s*$)", text)
    sentence = re.sub(r"\s+([,;])", r"\1", found.group(1)).strip() if found else ""
    if not re.search(r"\b(?:is|was)\b", sentence) or not words(title.split()[-1]) <= words(sentence.split(" is ")[0].split(" was ")[0]):
        return ""
    if len(sentence) > 230:         # a long list of offices: the first ones are enough
        cut = max(sentence.rfind(mark, 60, 230) for mark in (", ", "; ", " and ", " who ", " since "))
        sentence = sentence[:cut].rstrip(",; ") if cut > 0 else ""
    return sentence and sentence + "."


def most_read(name, pages, lead=3):
    """The person most readers want by a surname: pages is [(title, views)]. None when nobody stands out.
    Also returns the best known others, to tell the visitor whom we found."""
    last = words(name)
    people = sorted(((views, title) for title, views in pages
                     if "(" not in title and last and last <= words(title) and words(title.split()[-1]) <= last
                     and 1 < len(title.split()) <= 4), reverse=True)
    if not people:
        return None, []
    others = [title for _, title in people[:3]]
    if len(people) > 1 and people[0][0] < lead * max(people[1][0], 1):
        return None, others
    return people[0][1], others


def namesake(title, opening, name, meant, claim):
    """Is this page about something else that only shares the name? title/opening: the page. name: what the claim
    calls its subject. meant: the title of the article it means. Everything the claim itself mentions stays."""
    if title.casefold() == meant.casefold():
        return False
    ours, theirs, said = words(re.sub(r"\([^)]*\)", "", meant)) | words(name), words(title), words(claim)
    if not theirs & ours:
        return False                # shares no name: another subject's page, judged elsewhere
    if lists_names(opening):
        return True
    bracket = re.search(r"\(([^()]*)\)\s*$", title)
    about_work = bool(_ABOUT_WORK.search(claim))
    if not about_work and (bracket and _WORK_WORD.search(bracket.group(1)) or _IS_WORK.search(opening)):
        return True
    if not _COPY.search(claim) and (_COPY.search(title) or _COPY.search(re.split(r"(?<=[a-z)])\.\s", opening)[0])):
        return True
    if bracket and "," in bracket.group(1) and not _COPY.search(claim) and words(title[:bracket.start()]) == words(meant):
        return True                 # a copy somewhere else: "The Eiffel Tower is in Texas" is about the one in Paris
    extra = theirs - ours - said
    if bracket and not about_work and not (words(bracket.group(1)) & said):
        bare = words(title[:bracket.start()])
        if bare <= ours:
            return True             # "Eiffel Tower (Paris, Texas)", "Gandhi (crater)"
    # "Lalit Modi" for "Modi": another person of the surname, unless the page is about ours as well.
    person = len(meant.split()) > 1 and title.split()[-1].casefold() == meant.split()[-1].casefold() and "(" not in title
    return bool(person and extra and meant.casefold() not in opening.casefold()
                and not {w.casefold() for w in meant.split()} <= theirs)
