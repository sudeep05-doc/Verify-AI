"""Add cleaned public datasets to our own NLI pairs, for the next training run.

Usage (from backend/, no AI model needed):
    python -I training/build_mixed_pairs.py --ours pairs.jsonl --data .cache/training-data \
        --fever-dev .cache/eval/fever_shared_task_dev.jsonl --out pairs-mixed.jsonl

Sources, and what is left out because its label can't be trusted for a yes/no/can't-tell checker:
* ours         build_nli_pairs.py: all kept
* vitaminc     claims that small edits make true or false. Its "not enough info" labels are often really
               true, so they are replaced by the same claim with an unrelated sentence of the same page
* foolmetwice  tricky true and false claims written by players of a game
* feverous     only evidence that reads as sentences (not table cells), with the link codes removed
* paws         only pairs that mean the same in a different word order. "Different meaning" isn't "false"
(HoVer was tried and dropped: its claims are puzzles such as "this person's solo album", and its second
label mixes false claims with undecided ones.)
* swap         made here: "A was founded by B" -> "B was founded by A" is false on the same evidence

A true or false example is kept only if its evidence names the claim's subject; otherwise the model would
learn to accept passages about someone else. Claims that also appear in FEVER dev (our tuning and test
claims) are removed. Each line: {"premise", "hypothesis", "label", "claim_id", "kind"}; claim_id keeps
examples about one case together when train_nli.py sets validation pairs aside.
"""
import argparse
import collections
import json
import random
import re
from pathlib import Path

S, R, N = "SUPPORTS", "REFUTES", "NOT ENOUGH INFO"
CAPS = {"vitaminc": {S: 14000, R: 14000, N: 9000}, "foolmetwice": {S: 5000, R: 5000},
        "feverous": {S: 5000, R: 5000, N: 1500}, "paws": {S: 2000}, "swap": {S: 4000, R: 4000}}
MAX_WORDS = 170
_PTB = {"-LRB-": "(", "-RRB-": ")", "-LSB-": "[", "-RSB-": "]", "-LCB-": "{", "-RCB-": "}", "-COLON-": ":",
        "``": '"', "''": '"'}
_COMMON = set("""the a an in on at it he she they his her its their this that these those there during after before
while when as for from of by with to and but or if all both some many most no not one two three only every each
since until under over between among according despite although because through""".split())


def tidy(text):
    """Undo tokenised text and link codes: "[[Alan_Jones|Alan Jones]] 's" -> "Alan Jones's"."""
    text = re.sub(r"\[\[([^\]|]*)\|([^\]]*)\]\]", r"\2", text)
    text = re.sub(r"\[\[([^\]]*)\]\]", lambda m: m.group(1).replace("_", " "), text)
    for token, plain in _PTB.items():
        text = text.replace(token, plain)
    text = re.sub(r"\s+([.,;:!?%)\]])", r"\1", text)
    text = re.sub(r"\s+(['’](?:s|re|ve|ll|d|m|t)\b)", r"\1", text)
    text = re.sub(r"\b(\w+) (n['’]t)\b", r"\1\2", text)
    text = re.sub(r"([(\[$£€])\s+", r"\1", text)
    return re.sub(r"\s+", " ", text).strip(" *,")


def words(text):
    return re.findall(r"[^\W_]+", text.lower())


def content(text):
    return {w for w in words(text) if len(w) > 2 and w not in _COMMON}


def names(text):
    """Capitalised words that can name something (an ordinary first word doesn't count)."""
    found = re.findall(r"\b[A-Z][\w’'-]*", text)
    return [w.lower().removesuffix("'s").removesuffix("’s") for w in found if w.lower() not in _COMMON]


def names_subject(claim, evidence):
    subject = names(claim)[:2]
    present = set(words(evidence))
    return bool(subject) and any(part in present for name in subject for part in words(name))


def reads_as_sentences(text):
    tokens = text.split()
    lower = sum(t[0].islower() for t in tokens)
    return len(tokens) >= 8 and lower / len(tokens) >= 0.35 and re.search(r"[.!?]", text) is not None


def rows(path):
    with open(path) as handle:
        for line in handle:
            yield json.loads(line)


def vitaminc(path, rng):
    seen = collections.defaultdict(set)
    pages = collections.defaultdict(list)
    keep = []
    for row in rows(path):
        claim, evidence = tidy(row["claim"]), tidy(row["evidence"])
        if len(evidence.split()) < 5:
            continue
        seen[(claim, evidence)].add(row["label"])
        pages[row["page"]].append((row["case_id"], evidence))
        if row["label"] != N:
            keep.append((claim, evidence, row["label"], row["case_id"], row["page"]))
    rng.shuffle(keep)
    undecided = 0
    for claim, evidence, label, case, page in keep:
        if len(seen[(claim, evidence)]) > 1:
            continue
        yield claim, evidence, label, case
        if undecided >= 3 * CAPS["vitaminc"][N]:
            continue
        about = content(claim) - content(page)
        # an unrelated sentence of the same page: little in common with the claim or its own evidence
        for other_case, other in rng.sample(pages[page], min(6, len(pages[page]))):
            shared = content(other)
            if (other_case != case and about and len(about & shared) / len(about) <= 0.2 and names_subject(claim, other)
                    and len(content(evidence) & shared) / max(1, len(shared)) <= 0.3 and len(shared) >= 5):
                undecided += 1
                yield claim, other, N, case
                break


def foolmetwice(path, rng):
    for row in rows(path):
        yield tidy(row["text"]), tidy(" ".join(e["text"] for e in row["gold_evidence"])), row["label"], row["wikipedia_page"]


def feverous(path, rng):
    for n, row in enumerate(rows(path)):
        yield tidy(row["claim"]), tidy(row["evidence"]), {"0": S, "1": R, "2": N}[str(row["label"])], n


def paws(path, rng):
    for row in rows(path):
        if int(row["label"]) == 1:
            yield tidy(row["sentence1"]), tidy(row["sentence2"]), S, row["id"]


_NAME = r"(?:the |The )?[A-Z][\w’'.-]*(?: (?:of|the|de|and|&|van|von|[A-Z][\w’'.-]*|\d+))*"
_ONE_WAY = (r"(?:(?:is|was|were|are) (?:directed|written|produced|founded|owned|created|developed|composed|painted|"
            r"discovered|invented|designed|succeeded|preceded|defeated|acquired|bought|conquered|ruled|published|"
            r"released|recorded|commissioned|killed|influenced|coached|managed|taught|led|played) by|"
            r"defeated|beat|acquired|bought|purchased|founded|invented|discovered|directed|succeeded|preceded|conquered|"
            r"invaded|sued|owns|owned|wrote|created|killed|fathered|taught|mentored|replaced|"
            r"(?:is|was) (?:the |a )?(?:capital|author|founder|director|son|daughter|father|mother|member|part|president|"
            r"creator|subsidiary|suburb|student|leader|king|queen) of|"
            r"(?:is|was) (?:located|born|based|situated) in|"
            r"(?:(?:is|was|are|were) )?(?:the )?(?:north|south|east|west) of|(?:is|was|are|were) (?:\w+er|more \w+|less \w+) than|"
            r"lost to|won against|won over|came before|came after|(?:is|was) followed by|(?:is|was) named after|"
            r"(?:is|was) based on|converts|"
            r"sold (?:the )?[A-Z]?[\w’' -]{2,30}? to)")
# Exchanging these gives nonsense ("Ohio was born in Smith"), which teaches little: keep only a few.
_UNLIKE = re.compile(r"born in|located in|based in|situated in|directed|written|produced by|released by|recorded by|"
                     r"published by|created|wrote|played by|member of|part of|capital of|king of|queen of")
_FROM_TO = re.compile(rf"\bfrom ({_NAME}) to ({_NAME})(?=[ .,]|$)")
# "A road from A to B" is just as true the other way round; a movement isn't.
_MOVED = re.compile(r"\b(?:mov|migrat|emigrat|immigrat|relocat|transfer|travel|fl[ey]w|fled|sail|march|went|sent|switch|"
                    r"convert|chang|renam|return|deport|extradit|traded|walk|drove|rode)\w*")
_DATE = re.compile(r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December|\d{4})\b")
_SWAP = re.compile(rf"^({_NAME}) ({_ONE_WAY}) ({_NAME})(\b(?: (?:in|on|for|during|at) [^,;]{{1,60}})?)\.?$")


def swapped(claim):
    """(claim with its two sides exchanged, relation, left, right), or None if it isn't a simple one-way statement."""
    route = _FROM_TO.search(claim)
    match = _SWAP.match(claim)
    if route and _MOVED.search(claim[:route.start()]) and not _DATE.search(route.group()):
        left, right = (part.rstrip(". ") for part in route.groups())
        if left == right:
            return None
        return (claim[:route.start()] + f"from {right} to {left}" + claim[route.end():], "from ... to", left, right)
    if not match or _DATE.search(match.group(1) + " " + match.group(3)):
        return None
    left, relation, right, rest = match.groups()
    right = right.rstrip(". ")
    if set(content(left)) & set(content(right)) or not content(left) or not content(right):
        return None
    if re.search(r"\band\b|&", left + right):        # "A and B defeated ..." may hold both ways
        return None
    relation_name = "sold to" if relation.startswith("sold") else "than" if relation.endswith("than") else relation
    return f"{right[0].upper()}{right[1:]} {relation} {re.sub('^The ', 'the ', left)}{rest.rstrip('. ')}.", relation_name, left, right


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ours", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--fever-dev", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    key = lambda text: " ".join(words(tidy(text)))
    blocked = {key(row["claim"]) for row in rows(args.fever_dev)}
    out, used, dropped = [], set(), collections.Counter()

    def add(kind, claim, evidence, label, group):
        pair = (key(claim), key(evidence))
        if pair[0] in blocked:
            dropped[kind, "claim is in FEVER dev"] += 1
        elif pair in used:
            dropped[kind, "repeated"] += 1
        else:
            used.add(pair)
            out.append({"premise": evidence, "hypothesis": claim, "label": label, "claim_id": f"{kind}:{group}", "kind": kind})
            return True
        return False

    supported = []
    for row in rows(args.ours):
        if add("ours", row["hypothesis"], row["premise"], row["label"], row["claim_id"]) and row["label"] == S:
            supported.append(("ours", row["hypothesis"], row["premise"], row["claim_id"]))
    data = Path(args.data)
    for source, name in ((vitaminc, "vitaminc/train.jsonl"), (foolmetwice, "foolmetwice/train.jsonl"),
                         (feverous, "feverous/train.jsonl"), (paws, "paws/final-rows.jsonl")):
        kind = source.__name__
        got = collections.Counter()
        examples = list(source(data / name, rng))
        rng.shuffle(examples)
        for claim, evidence, label, group in examples:
            if len(evidence.split()) > MAX_WORDS or not 4 <= len(claim.split()) <= 60:
                dropped[kind, "too long or short"] += 1
            elif kind == "feverous" and not reads_as_sentences(evidence):
                dropped[kind, "table cells"] += 1
            elif kind == "vitaminc" and label == S and re.search(r"\bonly\b", claim):
                dropped[kind, '"only" claims labelled true'] += 1
            elif label != N and not names_subject(claim, evidence):
                dropped[kind, "evidence doesn't name the subject"] += 1
            else:
                if label == S and kind != "paws":
                    supported.append((kind, claim, evidence, group))
                if got[label] < CAPS[kind].get(label, 0):
                    got[label] += add(kind, claim, evidence, label, group)
    # swaps: the true statement and its reverse, on the same evidence, in the same validation group
    rng.shuffle(supported)
    made, per_relation, seen_claims = 0, collections.Counter(), set()
    for kind, claim, evidence, group in supported:
        reverse = swapped(claim)
        if made >= CAPS["swap"][R] or not reverse or claim in seen_claims:
            continue
        reverse, relation, left, right = reverse
        present = set(words(evidence))
        if per_relation[relation] >= (40 if _UNLIKE.search(relation) else 350) or not (content(left) & present and content(right) & present):
            continue
        seen_claims.add(claim)
        if add("swap", reverse, evidence, R, "") :
            out[-1]["claim_id"] = f"{kind}:{group}"
            made += 1
            per_relation[relation] += 1
            if add("swap", claim, evidence, S, ""):
                out[-1]["claim_id"] = f"{kind}:{group}"
    rng.shuffle(out)
    with open(args.out, "w") as handle:
        for row in out:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    table = collections.Counter((row["kind"], row["label"]) for row in out)
    for kind in ("ours", *CAPS):
        print(f"{kind:12}", *(f"{label[:3]} {table[kind, label]:6}" for label in (S, R, N)))
    print("total", len(out), dict(collections.Counter(row["label"] for row in out)))
    print("left out:", {" / ".join(k): v for k, v in sorted(dropped.items())})
    print("swaps by relation:", per_relation.most_common(60))


if __name__ == "__main__":
    main()
