"""Builds fresh practice claims and a locked test set from public data that no model of ours was trained on.

  python training/prepare_claims.py          # needs the raw files below in .cache/new-claims/raw

Sources (raw files kept as downloaded):
* fm2-dev.jsonl, fm2-test.jsonl   FoolMeTwice, Apache-2.0, github.com/google-research/fool-me-twice. True and false claims
                                  players wrote from Wikipedia to fool each other. We trained on its train part only; its
                                  parts share no Wikipedia page.
* creak-dev.json                  CREAK, MIT, github.com/yasumasaonoe/creak. Everyday true and false claims about things.

FoolMeTwice dev -> practice, test -> locked. CREAK dev is divided by entity, so no entity is in both.
The same rules clean every part. Nothing here prints a claim of the locked set: read practice claims only.
"""
import argparse
import collections
import hashlib
import json
import re
from pathlib import Path

CACHE = Path(__file__).resolve().parent.parent / ".cache"
HOME, RAW, TRAINING = CACHE / "new-claims", CACHE / "new-claims" / "raw", CACHE / "training-data"
SMALL = set("the a an of in on at to and or for with from by is are was were be been has had have his her its their he she it they "
            "that this which who as".split())
WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)?")


def words(text):
    return [word.casefold() for word in WORD.findall(text)]


def key(text):
    return " ".join(words(text))


def close(text):
    """The claim's content words: two claims sharing nearly all of them say the same or its opposite."""
    return frozenset(word for word in words(text) if word not in SMALL)


def training_claims():
    for line in open(TRAINING / "pairs-mixed.jsonl"):
        row = json.loads(line)
        yield row.get("hypothesis") or row.get("claim")
    for name, field in (("foolmetwice", "text"), ("vitaminc", "claim"), ("feverous", "claim"), ("hover", "claim")):
        for line in open(TRAINING / name / "train.jsonl"):
            yield json.loads(line).get(field) or ""


def problem(claim, subject):
    """Why a claim is left out, or ''."""
    count = len(claim.split())
    if not 4 <= count <= 35:
        return "too short or too long"
    if len(re.findall(r"[.!?](?:\s+[A-Z]|$)", re.sub(r"\b(?:[A-Z]|St|Mr|Mrs|Dr|Jr|Sr|vs|No|U\.S)\.", "", claim.strip().rstrip(".!") + "."))) > 1:
        return "more than one sentence"
    if claim.rstrip().endswith("?"):
        return "a question"
    names = [word for word in words(re.sub(r"\(.*?\)", "", subject)) if word not in SMALL]
    if names and not any(word[:5] in {other[:5] for other in words(claim)} for word in names):
        return "does not name its subject"
    return ""


def raw():
    for part, name in (("practice", "fm2-dev"), ("test", "fm2-test")):
        for line in open(RAW / f"{name}.jsonl"):
            row = json.loads(line)
            yield {"id": f"fm2-{row['id']}", "claim": row["text"], "gold": row["label"], "subject": row["wikipedia_page"],
                   "category": row["category"], "source": "foolmetwice", "part": part}
    # Subjects whose claims were read while choosing the data belong to practice.
    read_before = set(json.loads((RAW / "creak-seen.json").read_text())) if (RAW / "creak-seen.json").exists() else set()
    for line in open(RAW / "creak-dev.json"):
        row = json.loads(line)
        half = int(hashlib.sha256(row["entity"].casefold().encode()).hexdigest(), 16) % 2
        yield {"id": f"creak-{row['ex_id']}", "claim": row["sentence"], "gold": "SUPPORTS" if row["label"] == "true" else "REFUTES",
               "subject": row["entity"], "category": "Everyday", "source": "creak", "part": "test" if half and row["entity"] not in read_before else "practice"}


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    if (HOME / "test-locked.jsonl").exists():
        raise SystemExit("The locked test set exists already. It must not change once results depend on it.")
    exact, by_word = set(), collections.defaultdict(set)
    trained = []
    for claim in training_claims():
        if key(claim) not in exact:
            exact.add(key(claim))
            trained.append(close(claim))
    frequency = collections.Counter(word for one in trained for word in one)
    for index, one in enumerate(trained):
        for word in sorted(one, key=frequency.get)[:3]:
            by_word[word].add(index)

    def trained_on(claim):
        if key(claim) in exact:
            return True
        own = close(claim)
        near = set().union(*(by_word.get(word, ()) for word in own)) if own else ()
        return any(len(own & trained[index]) >= 0.8 * len(own | trained[index]) for index in near)

    kept, dropped, seen = {"practice": [], "test": []}, collections.Counter(), set()
    for row in raw():
        row["claim"] = re.sub(r"\s+", " ", row["claim"]).strip()
        why = problem(row["claim"], row["subject"]) or ("repeated" if key(row["claim"]) in seen else "") or (
            "in training data" if trained_on(row["claim"]) else "")
        seen.add(key(row["claim"]))
        dropped[(row["source"], row["part"], why or "kept")] += 1
        if not why:
            kept[row.pop("part")].append(row)
    pages = {row["subject"] for row in kept["practice"]} & {row["subject"] for row in kept["test"]}
    kept["practice"] = [row for row in kept["practice"] if row["subject"] not in pages]
    for name, rows in (("practice", kept["practice"]), ("test-locked", kept["test"])):
        path = HOME / f"{name}.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        print(name, len(rows), dict(collections.Counter((row["source"], row["gold"]) for row in rows)),
              "sha256", hashlib.sha256(path.read_bytes()).hexdigest()[:16])
    for name, count in sorted(dropped.items()):
        print("  ", *name, count)
    print("subjects in both parts, removed from practice:", len(pages))


if __name__ == "__main__":
    main()
