"""The decision model: turns the evidence scores for a claim into supported / refuted / not enough.

The NLI models read one passage at a time. This small network looks at all of them together (how sure
both models are, whether they agree, whether the passage is the subject's own article and covers the
claim's words, names and numbers) and gives the chance that each answer is right. It is trained by
training/train_decision.py on practice claims and stored as plain numbers, so nothing extra is needed
to run it.

Not used by the website: on 2,956 practice claims it was no better than the fixed rules (see README.md).
"""
import json
import math
import re
from functools import lru_cache
from pathlib import Path

MODEL_FILE = Path(__file__).resolve().parent / "decision_model.json"
LABELS = ("NOT ENOUGH INFO", "REFUTES", "SUPPORTS")
_NEGATION = re.compile(r"\b(?:not|never|no|none|nobody|nothing|neither|without|incapable|unable|cannot|isn't|wasn't|"
                       r"doesn't|didn't|hasn't|failed|refused|avoid(?:s|ed)?)\b", re.I)
_ABSOLUTE = re.compile(r"\b(?:only|solely|exclusively|always|first|last|every|all|any|entirely|yet)\b", re.I)
_SMALL = {"the", "and", "was", "were", "are", "has", "had", "have", "his", "her", "its", "for", "from", "with", "that",
          "this", "who", "which", "been", "being", "did", "does", "not", "but", "one", "into", "than", "their", "there"}


def _words(text):
    return {word.casefold() for word in re.findall(r"[^\W\d_]{3,}", text)} - _SMALL


def _stems(words):
    return {re.sub(r"(?:ing|ed|es|s)$", "", word)[:6] for word in words}


def _log_odds(value):
    value = min(max(float(value), 0.002), 0.998)
    return math.log(value / (1 - value)) / 6     # about -1 to 1


def _passage(claim, passage):
    """Numbers describing one passage; both models' scores come first."""
    first, second = passage["scores"], passage["second"]
    text = f"{passage['title']} {passage['text']}"
    words, names = _stems(_words(claim)), {n for n in re.findall(r"\b[A-Z][\w'’-]+", claim[1:])}
    numbers, there = set(re.findall(r"\d+", claim)), set(re.findall(r"\d+", text.replace(",", "")))
    return [
        _log_odds(first["entailment"]), _log_odds(first["contradiction"]),
        _log_odds(second["entailment"]), _log_odds(second["contradiction"]),
        min(first["entailment"], second["entailment"]), min(first["contradiction"], second["contradiction"]),
        len(words & _stems(_words(text))) / max(len(words), 1),
        sum(name.casefold() in text.casefold() for name in names) / len(names) if names else 1.0,
        len(numbers & there) / len(numbers) if numbers else 1.0,
        float(bool(first.get("_direction_reversed") or first.get("_note"))),
    ]


PASSAGE_SIZE = 10


def features(claim, passages):
    """Fixed-length description of a claim and its evidence: the subject's own article, then the
    strongest supporting and the strongest contradicting passage from the others."""
    own = next((p for p in passages if p["primary"]), None)
    others = [p for p in passages if p is not own]
    support = max(others, key=lambda p: p["scores"]["entailment"], default=None)
    contradict = max(others, key=lambda p: p["scores"]["contradiction"], default=None)
    row = []
    for passage in (own, support, contradict):
        row += [1.0, *_passage(claim, passage)] if passage else [0.0] * (PASSAGE_SIZE + 1)
    return row + [min(len(claim.split()), 30) / 30, float(bool(_NEGATION.search(claim))),
                  float(bool(_ABSOLUTE.search(claim))), float(bool(re.search(r"\d", claim))), len(passages) / 3]


@lru_cache(maxsize=1)
def load():
    """The trained model, or None when it has not been trained."""
    if not MODEL_FILE.exists():
        return None
    return json.loads(MODEL_FILE.read_text(encoding="utf-8"))


def _run(network, row):
    hidden = [math.tanh(sum(w * x for w, x in zip(weights, row)) + bias)
              for weights, bias in zip(network["w1"], network["b1"])]
    out = [sum(w * h for w, h in zip(weights, hidden)) + bias for weights, bias in zip(network["w2"], network["b2"])]
    top = max(out)
    powers = [math.exp(value - top) for value in out]
    return [power / sum(powers) for power in powers]


def probabilities(claim, passages, model=None):
    """{label: chance it is right}, averaged over the trained networks."""
    model = model or load()
    row = [(x - m) / s for x, m, s in zip(features(claim, passages), model["mean"], model["std"])]
    results = [_run(network, row) for network in model["networks"]]
    return {label: sum(r[i] for r in results) / len(results) for i, label in enumerate(LABELS)}


def decide(claim, passages, model=None):
    """(label, chance it is right). Unsure answers become NOT ENOUGH INFO."""
    model = model or load()
    chance = probabilities(claim, passages, model)
    label = "SUPPORTS" if chance["SUPPORTS"] >= chance["REFUTES"] else "REFUTES"
    if chance[label] >= model["threshold"][label]:
        return label, chance[label]
    return "NOT ENOUGH INFO", chance["NOT ENOUGH INFO"]
