"""Common beliefs about kinds of things: "Bats are blind", "Spiders are insects". No model, no network."""
import re

_NEGATED = re.compile(r"\b(?:not|never|no|cannot)\b|n['\u2019]t\b", re.I)
_FILLERS = {"your", "their", "our", "his", "her", "one", "people", "person", "someone", "really", "actually", "very"}


def _bare(word):
    """"bats" -> "bat", "cause" -> "caus": what is left when an ending says nothing."""
    word = word[:-1] if len(word) >= 4 and word.endswith("s") and not word.endswith(("ss", "us")) else word
    return word[:-1] if len(word) >= 5 and word.endswith("e") else word


def alike(word, other):
    """hyperactive ~ hyperactivity, arthritis ~ osteoarthritis, bats ~ bat; not animal ~ animation."""
    short, long = sorted((_bare(word), _bare(other)), key=len)
    if short == long:
        return True
    return (len(short) >= 7 and (long.endswith(short) or (long.startswith(short[:-1]) and len(long) - len(short) <= 4))
            or len(short) >= 5 and long.startswith(short) and len(long) - len(short) <= 3)


def shared(words, others):
    """How many of `words` appear among `others` in some form."""
    return sum(word in others or any(alike(word, other) for other in others) for word in words)


def telling(words):
    """The words that say what the claim is about: "cracking your knuckles" without "your"."""
    return {word for word in words if word not in _FILLERS} or set(words)


# "Goldfish (band)", "Spider: The Secret of Bryce Manor": named things, which say nothing about goldfish or spiders.
_NAMED_WORK = re.compile(r"\((?:[^)]*\s)?(?:band|album|song|film|series|game|novel|book|EP|single|musical|magazine|comics?|character|company|group|"
                         r"duo|rapper|singer|musician|play|opera|soundtrack|episode|manga|anime|team|club|podcast|brand|franchise|software|X-League|rugby union)\)$"
                         r"|^[^:]{2,40}: [A-Z]", re.I)


def named_work(title):
    return bool(_NAMED_WORK.search(title))


_CLASS = re.compile(r"^(?:all\s+|the\s+|an?\s+)?(?P<who>[a-z]+(?:\s+[a-z]+)?)\s+(?:is|are)\s+(?:an?\s+)?(?:(?:type|kind|sort|species)s?\s+of\s+)?(?P<kind>[a-z]+)\s*[.!]*$", re.I)


# "Bats are blind" is no news, "Pink is a vegetarian" may be about a singer, and "Farmers are protesting" and "Shops are closed today" may be.
_GENERAL = re.compile(r"^(?:all\s+|most\s+)?[a-z]+s\s+are\s+(?:not\s+)?(?!(?:now|just|today)\b)(?!\w+(?:ing|ed)\b)[^,;]+$", re.I)
_LATELY = re.compile(r"\b(?:today|tonight|now|yesterday|currently|this\s+(?:week|month|year|morning|evening)|breaking|just)\b", re.I)


def general(claim):
    return bool(_GENERAL.match(claim.strip()) and not _LATELY.search(claim))


def _forms(word):
    """A pattern for a noun in one and many: insect(s), tomato(es), berry/berries."""
    word = word.casefold()
    single = word
    for ending, instead in (("ies", "y"), ("ches", "ch"), ("shes", "sh"), ("toes", "to"), ("sses", "ss"), ("xes", "x"), ("s", "")):
        if word.endswith(ending) and not word.endswith(("ss", "us", "is")) and len(word) - len(ending) >= 2:
            single = word[:-len(ending)] + instead
            break
    many = {word, single, f"{single}s", f"{single}es", re.sub(r"y$", "ies", single)}
    return "(?:" + "|".join(sorted(map(re.escape, many), key=len, reverse=True)) + ")"


def membership(claim):
    """"Spiders are insects" -> ("Spiders", "insects"); None for "Bats are blind" (told by the caller: "blind" is no noun)."""
    match = None if _NEGATED.search(claim) else _CLASS.match(claim.strip())
    return (match["who"], match["kind"]) if match else None


_MANY = re.compile(r"^(?:all\s+|most\s+|some\s+)?(?P<who>[a-z]{2,}[^su\W]s)\b", re.I)
_WORKS = re.compile(r"\b(?:albums?|bands?|songs?|films?|movies?|series|shows?|sitcoms?|episodes?|seasons?|games?|novels?|books?|releas\w+|singles?|tracks?|lyrics|"
                    r"characters?|starr\w+|cast|directed|written|produced|played|broadcast|aired|network|compan\w+|brands?|teams?|clubs?|league|coach\w*)\b|\(", re.I)


def of_many(claim):
    """Is it about a kind of thing in the plural ("Bats", "Goldfishes"), with no hint of a band, a film or a team?
    "Tool released albums" is about the band."""
    return bool(_MANY.match(claim.strip()) and not _WORKS.search(claim) and not re.match(r"^\w+\s+(?:is|was|has)\b", claim.strip(), re.I))


def only_mentions(kind, text):
    """Does the text name the class without putting anything in it ("webs that catch insects")? "Forceps are an instrument",
    for "a tool", names no class at all: the models may judge that."""
    return bool(re.search(rf"\b{_forms(kind)}\b", text, re.I)) and not says_membership(kind, text)


def says_membership(kind, text):
    """Does the text put something in that class ("are marine mammals")?"""
    return bool(re.search(rf"\b(?:is|are|was|were|being|as|other|including|belongs?\s+to|(?:group|species|genus|family|order|class|type|kind)\s+of)"
                          rf"(?:[\s,]+(?!(?:that|which|who|to|by|from|for|eat|on)\b)[\w()'\u2019-]+){{0,14}}?[\s,]+{_forms(kind)}\b", text, re.I))


def denies_membership(who, kind, sentences):
    """"Unlike insects, spiders do not have antennae": a spider is no insect. The sentence, or ""."""
    who, kind = _forms(who.split()[-1]), _forms(kind)
    apart = re.compile(rf"\bunlike\s+(?:the\s+|true\s+)?{kind},\s+(?:\w+\s+){{0,2}}?{who}\b|\b{who}\s+(?:is|are)\s+not\s+(?:an?\s+|true\s+|actually\s+)*{kind}\b(?!\s+(?:in|of|at|until|only)\b)", re.I)
    return next((sentence for sentence in sentences if apart.search(sentence)), "")


_MYTH_TITLE = re.compile(r"\b(?:myths?|misconceptions?|urban legends?|hoax(?:es)?|conspiracy theor(?:y|ies))\b", re.I)
_STATES = re.compile(r"^.{0,120}?\b(?:myth|misconception|legend|hoax|belief|claim|idea|notion|theor(?:y|ies))s?\b[^.;]{0,60}?\b(?:that|states?\s+that|holds?\s+that|claims?\s+that|claim)\s+(?P<said>[^.;]{15,240})", re.I)
_TOLD = re.compile(r"\b(?:myth|misconception|old wives['\u2019] tale|urban legend|false belief|mistaken belief)\s+(?:is\s+|holds\s+|states\s+)?that\s+(?P<said>[^.;]{15,240}?)(?=\s+(?:is|are|has|have)\s+(?:without|been|not|untrue|false)\b|[.;]|$)", re.I)


def myth_told(title, sentences):
    """[(what the myth says, the sentence)]: "The ten-percent-of-the-brain myth states that humans use only one-tenth of
    their brains". From the opening of an article about a myth, or from a sentence that calls something a myth."""
    found = []
    if _MYTH_TITLE.search(title) and (match := _STATES.search(sentences[0] if sentences else "")):
        found.append((re.sub(r"\s*\([^)]*\)", "", match["said"]).strip(), sentences[0]))
    for sentence in sentences:
        if match := _TOLD.search(sentence):
            found.append((re.sub(r"\s*\([^)]*\)", "", match["said"]).strip(), sentence))
    return found


_TAKEN_BACK = re.compile(r"\b(?:but|however|although|though|despite|whereas|contrary\s+to|in\s+fact|in\s+reality)\b[^.;]*(?:\b(?:no|not|never|none|nor|cannot|false|untrue|incorrect)\b|n['\u2019]t\b)"
                         r"|\b(?:fiction\w*|writers|folklore|legends?|myths?|mytholog\w+|superstition\w*|stereotyp\w+|misconception\w*|cartoons?|depict\w+|portray\w+|"
                         r"(?:popularly|commonly|widely|often|sometimes|once|mistakenly|wrongly|falsely)\s+(?:believed|thought|said|considered|assumed|claimed|supposed|held))\b", re.I)


def takes_back(claim, sentence):
    """"Some writers have penguins at the North Pole, but there are no wild penguins in the Arctic" confirms nothing."""
    return bool(_TAKEN_BACK.search(sentence)) and not _TAKEN_BACK.search(claim) and not _NEGATED.search(claim)


_WHOLLY = re.compile(r"\b(?:completely|entirely|totally|fully|wholly|always|only|solely|exclusively|every|all|any|each|entire|whole|constantly|invariably|without\s+exception|"
                     r"100\s*(?:%|percent)|360)\b", re.I)


def goes_further(claim, sentence):
    """"Completely around" claims more than "as much as 270\u00b0": a claim about always or all needs a sentence that says so."""
    return bool(_WHOLLY.search(claim)) and not _WHOLLY.search(sentence)
