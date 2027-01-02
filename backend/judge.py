"""A last reading of the evidence by our own fine-tuned judge, when the evidence checker can't tell.

It is Qwen3-4B with a small add-on we trained to answer one question: do these passages show that the
claim is right, show that it is wrong, or not settle it? It reads only passages the checker has already
found, is never asked what it remembers, and is used only when it is at least CONFIDENT. On 300
practice claims kept apart from its training it settled 42 of the undecided ones, 38 of them rightly.

It steps in for statements checked against Wikipedia. It stays out of:
- news links and breaking news, where an encyclopedia can't know what happened today;
- answers the chat's language model drafted from memory: that is the same model, so it would be
  marking its own homework.

Settings (backend/.env): JUDGE_ADDON is the add-on file; empty switches the judge off.
"""
import re
import time

import llm

CONFIDENT = 0.7          # fixed before the trial
MAX_PASSAGES = 5
TIME_LIMIT = 20          # seconds for one claim, waiting for other visitors included; then it stays "Can't tell"
LOOK_AGAIN_LIMIT = 8      # seconds for reading the article's closest lines before saying "false"
ANSWERS = ("true", "false", "unknown")
LABELS = {"true": "SUPPORTS", "false": "REFUTES"}
SYSTEM = (      # word for word as in training
    "You check a claim against evidence. Use only the evidence, not what you remember. Some passages may be about "
    "something else. Answer with one word: true if the evidence shows the claim is right, false if the evidence shows "
    "it is wrong, unknown if the evidence does not settle it.")
_TODAY = re.compile(r"\b(?:today|tonight|yesterday|breaking|currently|right now|just (?:now|been|\w+ed)|"
                    r"(?:this|last) (?:morning|evening|night|week|month))\b", re.I)
_CONTROL = re.compile(r"<\|[^|>]*\|>|</?think>")      # a visitor's text must not act as the model's own markers


def _clean(text, limit):
    return re.sub(r"\s+", " ", _CONTROL.sub(" ", text)).strip()[:limit]


def todays_news(claim):
    return bool(_TODAY.search(claim))


def prompt(claim, passages):
    evidence = "\n".join(f"[{number}] {_clean(passage, 1500)}" for number, passage in enumerate(passages, 1))
    return (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\nEvidence:\n{evidence}\n\nClaim: {_clean(claim, 600)}"
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def _passage(item):
    return f"{item['source'].removeprefix('Wikipedia: ')}: {item['snippet']}"


def _ask(claim, parts, deadline):
    left = deadline - time.monotonic()
    if left <= 0:
        raise llm.Unavailable("out of time")
    return llm.chances(prompt(claim, parts), ANSWERS, left)


def _clearest(claim, parts, answer, enough, deadline):
    """(part number, chance) of the first part that, read alone, gives this answer clearly enough, else of the best one."""
    best, highest = 0, -1.0
    for number, part in enumerate(parts):
        chance = _ask(claim, [part], deadline)[answer]
        if chance > highest:
            best, highest = number, chance
        if chance >= enough:
            break
    return best, highest


def _shown(claim, passages, answer, sentences_of, deadline):
    """The passage that gives this answer, and the words in it to quote."""
    deciding = passages[0]
    try:
        if len(passages) > 1:
            deciding = passages[_clearest(claim, [_passage(item) for item in passages], answer, CONFIDENT, deadline)[0]]
        sentences = list(sentences_of(deciding["snippet"]))
        if len(sentences) > 1:
            best, chance = _clearest(claim, [_passage({**deciding, "snippet": sentence}) for sentence in sentences],
                                     answer, 1.1, deadline)      # all of them: the quote is what people read
            if chance >= 0.5:      # below that, only the sentences together say it
                return deciding, sentences[best]
    except llm.Unavailable:
        pass      # the answer stands; the passage is shown whole
    return deciding, deciding["snippet"]


def read(claim, evidence, sentences_of):
    """(label, {answer: chance}, the passage that shows it, the words in it to quote) or None when the judge can't tell either,
    or isn't available."""
    passages = [item for item in evidence if item["source"].startswith("Wikipedia: ") and item.get("snippet")][:MAX_PASSAGES]
    if not passages or not llm.can_judge():
        return None
    deadline = time.monotonic() + TIME_LIMIT
    try:
        chances = _ask(claim, [_passage(item) for item in passages], deadline)
    except llm.Unavailable:
        return None
    answer = max(ANSWERS, key=chances.get)
    if answer not in LABELS or chances[answer] < CONFIDENT:
        return None
    return (LABELS[answer], chances, *_shown(claim, passages, answer, sentences_of, deadline))


def look_again(claim, title, lines):
    """The same question asked of an article's own lines closest to the claim: {answer: chance}, or None when it can't be asked.
    A "false" given because a few sentences don't mention something is taken back when these say it ("Honus Wagner had three
    children")."""
    if not lines or not llm.can_judge():
        return None
    try:
        return _ask(claim, [f"{title}: {line}" for line in lines], time.monotonic() + LOOK_AGAIN_LIMIT)
    except llm.Unavailable:
        return None


def available():
    return llm.can_judge()


def proving_line(claim, title, lines, answer):
    """The first of these lines that gives this answer when it is read alone, or None."""
    deadline = time.monotonic() + LOOK_AGAIN_LIMIT
    try:
        for line in lines:
            if _ask(claim, [f"{title}: {line}"], deadline)[answer] >= CONFIDENT:
                return line
    except llm.Unavailable:
        pass      # not proven in time: it stays "Can't tell"
    return None


def clearest_line(claim, title, lines):
    """The line that best shows the claim is right, to quote."""
    try:
        return lines[_clearest(claim, [f"{title}: {line}" for line in lines], "true", CONFIDENT, time.monotonic() + LOOK_AGAIN_LIMIT)[0]]
    except llm.Unavailable:
        return lines[0]
