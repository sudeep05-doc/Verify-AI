"""Second round of judge training data: claims that are only partly shown, and the passages our own search finds.

Usage (from backend/, after build_judge_set.py):
    python training/add_partly.py --base .cache/qwen-judge --out .cache/qwen-judge-2

Why: on new claims (1 Jan 2027) a third of the first version's confident mistakes were claims that the evidence
mostly showed, but with one detail it didn't ("... has won several awards, including an Oscar"). The answer there
is "unknown". Three kinds are added to the first version's files, which stay as they are:

* joined   two claims about one page put together ("X was born in Y and won Z"). Both shown: true. One contradicted:
           false. One not settled: unknown. All three are made, so that a long claim is no hint by itself.
* detail   a FoolMeTwice claim with sentences of its page that repeat much of it but not one name or number
* site     FEVER claims with exactly the passages our search found (collect_decisions.py), when people's label and
           two NLI models agree on what those passages show

Pages and claims of the first validation file stay out of training. Pages of our practice and locked test claims,
and FEVER claims about the same subject as a held-out test claim, aren't used at all; only a program compares them.
"""
import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))

from build_judge_set import ANSWER, CACHE, DATA, MAX_CHARS, SecondOpinion, share   # noqa: E402
from build_mixed_pairs import N, R, S, content, rows, tidy, words                  # noqa: E402
from prepare_claims import close, key                                             # noqa: E402

WANTED = {"joined": {S: 900, R: 900, N: 1700}, "detail": {N: 2000}, "site": {S: 700, R: 700, N: 900}}
VERB = (r"(?:is|was|were|are|has|had|have|did|never|also|can|could|won|wrote|began|became|made|grew|left|sold|took|led|held|met|ran|gave|got|came|"
        r"went|spent|built|lost|fought|sang|drew|taught|died|[a-z]{3,}ed)")
START = re.compile(rf"^((?:The )?[A-Z][\w’'.-]*(?: (?:of|the|and|de|van|von|[A-Z][\w’'.-]*))*) ({VERB} .+?)\.?$")


def parts(claim, page):
    """('Charles Ives', 'was born in Danbury') when the claim starts with the page's subject, else None."""
    match = START.match(claim)
    if not match or match[1].endswith(("'s", "’s", "'", "’")):
        return None
    own = {w for w in words(match[1]) if w != "the"}
    return (match[1], match[2]) if own and own <= set(words(page)) | {"of", "and"} else None


def details(claim, page):
    """Names and numbers in the claim that the page's title doesn't have (the first word doesn't count)."""
    title = set(words(page))
    found = re.findall(r"(?<=\s)(?:[A-Z][\w’'-]+|\d[\d,.]*\d|\d)", claim)
    return sorted({w for part in found for w in words(part.removesuffix("'s").removesuffix("’s"))} - title - {"the", "i"})


def subject(claim):
    """The first run of capitalised words, e.g. 'tatum o neal'."""
    match = re.search(r"[A-Z][\w’'.-]*(?: [A-Z][\w’'.-]*)*", claim.removeprefix("The ").removeprefix("There ").removeprefix("In "))
    return " ".join(words(match[0])) if match else key(claim)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rng = random.Random(12)
    base = {name: list(rows(Path(args.base) / f"judge-{name}.jsonl")) for name in ("train", "val")}
    val_groups, train_groups = ({row["group"] for row in base[name]} for name in ("val", "train"))
    val_claims = {key(row["claim"]) for row in base["val"]}
    held = [row for name in ("practice", "test-locked") for row in rows(CACHE / "new-claims" / f"{name}.jsonl")]
    held_pages = {key(row["subject"]) for row in held if row.get("subject")}
    held_close = [close(row["claim"]) for row in held]
    opinion, left_out, made = SecondOpinion(CACHE / "second-opinion.json"), collections.Counter(), []

    # ---------- FoolMeTwice pages ----------
    page_claims, page_text = collections.defaultdict(list), collections.defaultdict(set)
    for row in rows(DATA / "foolmetwice" / "train.jsonl"):
        page = tidy(row["wikipedia_page"].replace("_", " "))
        if key(page) in held_pages:
            left_out["page of a practice or test claim"] += 1
            continue
        gold = tidy(" ".join(item["text"] for item in row["gold_evidence"]))
        if row["label"] in (S, R) and 6 <= len(gold.split()) <= 120:
            page_claims[page].append((tidy(row["text"]), gold, row["label"]))
        for item in [*row["gold_evidence"], *row["retrieved_evidence"]]:
            if 8 <= len(item["text"].split()) <= 90:
                page_text[page].add(tidy(item["text"]))

    joined, detail = [], []
    for page, found in sorted(page_claims.items()):
        group, text = f"foolmetwice:{page}", sorted(page_text[page])
        able = [(parts(claim, page), claim, gold, label) for claim, gold, label in found if parts(claim, page)]
        pairs = [(a, b) for a in able for b in able if a is not b and a[3] == S and key(a[1]) != key(b[1])]
        for a, b in rng.sample(pairs, min(10, len(pairs))):
            first, second = (a, b) if rng.random() < .5 else (b, a)
            name = max(a[0][0], b[0][0], key=len)
            claim = f"{name} {first[0][1]}{rng.choice([' and ', ', and '])}{second[0][1]}."
            if len(claim.split()) <= 34 and len(content(a[1]) & content(b[1]) - content(page)) <= 1:
                joined.append({"claim": claim, "group": group, "page": page, "a": a, "b": b, "spare": [p for p in text if p not in (a[2], b[2])]})
        for claim, gold, label in found:
            # A false claim with a wrong number, next to other numbers, may really be contradicted: only names there.
            able = [w for w in details(claim, page) if label == S or not w[0].isdigit()]
            if not set(words(claim)) & content(page):
                continue          # "The site is in Peru": it doesn't say what it is about
            for missing in rng.sample(able, min(1, len(able))):
                about = content(claim) - content(page)
                near = sorted((p for p in text if missing not in set(words(p))), key=lambda p: -len(about & content(p)))[:rng.choice([1, 2, 3, 3])]
                together = content(" ".join(near))
                if about and .3 <= len(about & together) / len(about) <= .85:
                    rng.shuffle(near)
                    detail.append({"claim": claim, "group": group, "page": page, "near": near})
    rng.shuffle(joined), rng.shuffle(detail)
    joined, detail = joined[:7000], detail[:5200]
    print("candidates: joined", len(joined), "detail", len(detail), flush=True)

    titled = lambda page, passage: f"{page}: {passage}"
    ask = []
    for item in joined:
        ask += [(titled(item["page"], item["a"][2]), item["a"][1]), (titled(item["page"], item["b"][2]), item["b"][1]), (titled(item["page"], item["a"][2]), item["b"][1])]
    for item in detail:
        ask += [(titled(item["page"], " ".join(item["near"])), item["claim"]), *((titled(item["page"], p), item["claim"]) for p in item["near"])]
    opinion.read(ask)
    score = lambda page, passage, claim: opinion.known[titled(page, passage) + "\n" + claim]

    count = collections.Counter()

    def add(kind, label, row_claim, group, page, passages):
        passages = list(dict.fromkeys(passages))
        if count[kind, label] >= WANTED[kind].get(label, 0) or sum(map(len, passages)) > MAX_CHARS:
            return
        rng.shuffle(passages)
        count[kind, label] += 1
        made.append({"claim": row_claim, "evidence": [titled(page, p) if page and (kind == "site" or rng.random() < .85) else p for p in passages],
                     "answer": ANSWER[label], "kind": kind, "group": group})

    for item in joined:
        (_, claim_a, gold_a, _), (_, claim_b, gold_b, label_b), page = item["a"], item["b"], item["page"]
        if score(page, gold_a, claim_a)["e"] < .6:
            left_out["joined: first half not clearly shown"] += 1
            continue
        other, alone = score(page, gold_b, claim_b), score(page, gold_a, claim_b)
        undecided = alone["n"] >= .85
        want_unknown = count["joined", N] * (WANTED["joined"][S] + WANTED["joined"][R]) <= (count["joined", S] + count["joined", R]) * WANTED["joined"][N]
        if undecided and want_unknown:
            # Another sentence of the page may join in, if it doesn't touch the missing half.
            extra = [p for p in item["spare"] if share(claim_b, p) <= .3][:rng.choice([0, 1, 1, 2])]
            add("joined", N, item["claim"], item["group"], page, [gold_a, *extra])
        elif label_b == S and other["e"] >= .6:
            add("joined", S, item["claim"], item["group"], page, [gold_a, gold_b])
        elif label_b == R and other["c"] >= .6:
            add("joined", R, item["claim"], item["group"], page, [gold_a, gold_b])
    for item in detail:
        seen = [score(item["page"], " ".join(item["near"]), item["claim"]), *(score(item["page"], p, item["claim"]) for p in item["near"])]
        if max(max(s["e"], s["c"]) for s in seen) >= .25 or max(share(item["claim"], titled(item["page"], p)) for p in item["near"]) >= .67:
            left_out["detail: the other sentences may settle it"] += 1
            continue
        add("detail", N, item["claim"], item["group"], item["page"], item["near"])

    # ---------- what our own search found ----------
    import evaluate
    test = [row["claim"] for name in ("fever", "fever-numeric") for row in evaluate.load_dataset(name, 500, 42)]
    test_subjects = {subject(claim) for claim in test}
    held_close += [close(claim) for claim in test]
    collected = list(rows(CACHE / "accuracy" / "decisions.jsonl"))
    rng.shuffle(collected)
    for row in collected:
        if len(row["claims"]) != 1 or not row["claims"][0]["passages"]:
            continue
        claim, passages = row["claim"], row["claims"][0]["passages"][:4]
        if subject(claim) in test_subjects:
            left_out["site: same subject as a held-out claim"] += 1
            continue
        mean = [{k: (p["scores"][k] + (p.get("second") or p["scores"])[k]) / 2 for k in ("entailment", "contradiction")} for p in passages]
        e, c = max(m["entailment"] for m in mean), max(m["contradiction"] for m in mean)
        label = (S if row["gold"] == S and e >= .8 and c < .3 else R if row["gold"] == R and c >= .8 and e < .3 else
                 N if (row["gold"] in (S, R) and max(e, c) <= (.2 if row["gold"] == S else .08)) or (row["gold"] not in (S, R) and max(e, c) < .85) else None)
        if label == N and row["gold"] == S and max(share(claim, f"{p['title']}: {p['text']}") for p in passages) >= .75:
            label = None          # it repeats nearly the whole claim: probably shown after all
        if not label:
            left_out["site: people and models disagree"] += 1
            continue
        add("site", label, claim, f"site:{subject(claim)}", "", [f"{p['title']}: {p['text']}" for p in passages])

    # ---------- keep training, validation and every test apart ----------
    by_word = collections.defaultdict(set)
    for index, one in enumerate(held_close):
        for word in one:
            by_word[word].add(index)
    new = {"train": [], "val": []}
    site_groups = sorted({row["group"] for row in made if row["kind"] == "site"})
    site_val = set(rng.sample(site_groups, 90))
    used = {key(row["claim"]) + row["answer"] for name in base for row in base[name]}
    for row in made:
        own, name = close(row["claim"]), "val" if row["group"] in val_groups or row["group"] in site_val else "train"
        near = set().union(*(by_word[word] for word in own if word in by_word)) if own else ()
        if any(len(own & held_close[i]) >= 0.8 * len(own | held_close[i]) for i in near):
            left_out["close to a practice or test claim"] += 1
        elif key(row["claim"]) + row["answer"] in used or (name == "train" and key(row["claim"]) in val_claims):
            left_out["repeated"] += 1
        else:
            used.add(key(row["claim"]) + row["answer"])
            new[name].append(row)
    asked = {key(row["claim"]) for row in new["val"]} | val_claims
    new["train"] = [row for row in new["train"] if key(row["claim"]) not in asked]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("train", "val"):
        everything = base[name] + new[name]
        if name == "train":
            everything = [row for row in everything if row["group"] not in site_val]
        rng.shuffle(everything)
        with open(out / f"judge-{name}.jsonl", "w") as handle:
            for row in everything:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(name, len(everything), dict(collections.Counter(row["answer"] for row in everything)), "new:",
              {" ".join(k): v for k, v in sorted(collections.Counter((row["kind"], row["answer"]) for row in new[name]).items())})
    print("left out:", dict(left_out))


if __name__ == "__main__":
    main()
