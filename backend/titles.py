"""Titles such as "the largest desert in the world": does the evidence give that title, a smaller one, or a lower place?

"The largest hot desert" does not make the Sahara the largest desert, and "the third-largest desert overall" says it is
not. The language models read both as a yes. No model, no network."""
import re

import oneanswer

_NTH = rf"(?:{'|'.join(oneanswer._ORDINALS)}|\d+(?:st|nd|rd|th))"
_NO_TITLE = r"(?:west|east|north\w*|south\w*|forest|interest|rest|test|guest|request|harvest|honest|modest|protest|contest|invest|arrest|conquest|priest|nearest|latest)"
_MOST = re.compile(rf"\b(?P<most>(?!{_NO_TITLE}\b)[a-z]{{2,}}est|most\s+[a-z]+)\s+(?P<thing>[a-z]{{3,}})\b", re.I)
_LIMITS_NOTHING = {"known", "single", "overall", "ever", "living", "existing", "surviving", "world", "the", "s", "and", "or"}
_NOT_TOP = re.compile(r"\b(?:not|never|no|one\s+of|among|former(?:ly)?|once|was|were|had|until|used\s+to|than)\b|n['\u2019]t\b", re.I)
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
        rf"\b{_NTH}[\s-]+{match['top']}\s+{re.escape(match['thing'].rstrip('s'))}", sentence, re.I)), "")


def subjects(claim):
    """[names under which the subject's own article may be found]"""
    match = _CLAIMED.match(claim.strip())
    if not match:
        return []
    who = re.sub(r"^the\s+", "", match["who"], flags=re.I)
    return list(dict.fromkeys([who, re.sub(rf"\s+{match['thing']}$", "", who, flags=re.I)]))      # "Sahara Desert" is "Sahara"
