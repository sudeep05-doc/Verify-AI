"""Training examples that teach the chat's language model (Qwen3-4B) to judge evidence.

Usage (from backend/):
    python training/build_judge_set.py --out .cache/qwen-judge
The first run takes a few minutes: the standard NLI model gives a second opinion on the less reliable labels.

It turns the pairs of build_mixed_pairs.py into what the website would really ask: one claim and one to
four numbered passages, only some of which matter. The answer is "true", "false" or "unknown".

* ours, vitaminc, foolmetwice, feverous, paws, swap   see build_mixed_pairs.py for where they come from
* numbers    made here from invented names: is 1,280 metres more than 1.5 km? Qwen gets these wrong
* reports    made here: something denied, planned or alleged hasn't been shown to have happened

Left out: decisive passages that don't name the claim's subject, "unknown" examples whose passage repeats nearly
the whole claim (often really true), labels the standard NLI model strongly disagrees with, and any claim close to our practice or locked test claims. Those files are
only compared by a program; nothing here prints a claim from them.

Writes judge-train.jsonl and judge-val.jsonl: {"claim", "evidence": [...], "answer", "kind", "group"}. No group
(page or claim) is in both files, and two kinds of number question appear only in the validation file.
"""
import argparse
import collections
import json
import random
import re
from pathlib import Path

from build_mixed_pairs import N, R, S, content, foolmetwice, names, names_subject, rows, tidy, words
from prepare_claims import close, key

CACHE = Path(__file__).resolve().parent.parent / ".cache"
DATA = CACHE / "training-data"
ANSWER = {S: "true", R: "false", N: "unknown"}
WANTED = {"ours": {S: 5000, R: 5000, N: 6000}, "vitaminc": {S: 2900, R: 2900, N: 2800}, "foolmetwice": {S: 2600, R: 2600, N: 1300},
          "feverous": {S: 1200, R: 1200, N: 300}, "paws": {S: 300}, "swap": {S: 500, R: 800}}
NUMBERS, REPORTS = 2700, 300
MAX_CHARS = 1400          # all passages together: what the website sends is shorter than this
HOW_MANY = [1] * 25 + [2] * 27 + [3] * 43 + [4] * 5      # like the evidence in the trial of 31 Dec 2026
VALIDATION = 1500


def share(claim, passage):
    own = content(claim)
    return len(own & content(passage)) / max(1, len(own))


def same_kind(claim, passage):
    """"X was a scientist" next to "X was a novelist": undecided or false? People disagree, so it isn't used."""
    return re.match(r"^.{2,60}? (?:is|was|are|were) (?:an?|the|only) ", claim) and re.search(r" (?:is|was|are|were) (?:an?|the) ", passage[:300])


def full_name(claim, passage):
    """Dean Martin isn't "Martin, the dean of ...": two capitalised first words must appear side by side."""
    start = re.match(r"^(?:The )?([A-Z][\w’'.-]* [A-Z][\w’'.-]*)", claim)
    return not start or " ".join(words(start.group(1))) in " ".join(words(passage))


class SecondOpinion:
    """The standard NLI model (never trained on these examples) on (passage, claim) pairs; answers are kept in a file."""

    def __init__(self, path):
        self.path = path
        self.known = json.loads(path.read_text()) if path.exists() else {}

    def read(self, pairs):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        name = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
        todo = sorted({pair for pair in pairs if "\n".join(pair) not in self.known}, key=lambda pair: len(pair[0]))
        if not todo:
            return
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(name)
        model = AutoModelForSequenceClassification.from_pretrained(name).float().to(device).eval()
        order = [model.config.id2label[i].lower() for i in range(3)]
        for start in range(0, len(todo), 32):
            batch = todo[start:start + 32]
            inputs = tokenizer(*map(list, zip(*batch)), truncation="only_first", max_length=320, padding=True, return_tensors="pt").to(device)
            with torch.no_grad():
                scores = model(**inputs).logits.softmax(-1).cpu().tolist()
            for pair, row in zip(batch, scores):
                self.known["\n".join(pair)] = {label[0]: round(value, 3) for label, value in zip(order, row)}
            if start // 32 % 100 == 99:
                print(f"   second opinion {start + 32} of {len(todo)}", flush=True)
                self.path.write_text(json.dumps(self.known))
        self.path.write_text(json.dumps(self.known))

    def disagrees(self, row):
        """The label is probably wrong. e/n/c = entailment / neutral / contradiction."""
        if row["answer"] == "unknown":
            return any(max(self.known[passage + "\n" + row["claim"]][k] for k in "ec") >= 0.9 for passage in row["_ask"])
        score = self.known[row["_ask"][0] + "\n" + row["claim"]]
        return score["n"] >= 0.9 or score["c" if row["answer"] == "true" else "e"] >= 0.9


# ---------- number questions ----------
FIRST = "Asher Bram Calder Denholm Elmsworth Farrow Garrick Halden Ister Jorvik Kestrel Lorne Marden Norwell Ostrava Penrith Quill Ravna Selby Tarn Umber Velden Wexley Yarrow Zell Anand Bhavani Chitra Devgarh Kaveri Mohan Nandi Palash Rohini Surya".split()
LAST = "Bay Bridge Cross Dale End Falls Gate Hill Junction Lake Moor North Point Ridge Springs Vale".split()
PEOPLE = "Arun Beatriz Chen Dalia Emeka Farida Goran Hana Imran Jonas Kavya Lucia Mateo Nisha Oskar Priya Rafael Sana Tomas Uma Viktor Yara".split()
SURNAMES = "Achar Bellamy Castell Duarte Ekberg Fontaine Ghosh Halvorsen Iyer Jansen Kapoor Lindqvist Mbeki Novak Okafor Petrov Rahman Sethi Tanaka Verma".split()


def shown(value):
    return f"{value:,.0f}" if value >= 10 and value == round(value) else f"{value:,.1f}".rstrip("0").rstrip(".")


def compared(rng, value, forms, label):
    """'more than 1.5 km': a comparison with `value` that is true or false by a clear margin."""
    other = value * rng.choice([rng.uniform(0.35, 0.88), rng.uniform(1.13, 2.6)])
    unit, size = rng.choice(forms)
    amount = other / size
    digits = 10 ** max(0, len(str(int(amount))) - 2) if amount >= 10 else 0.1
    amount = round(amount / digits) * digits
    if amount <= 0 or abs(amount * size - value) / value < 0.06:
        return compared(rng, value, forms, label)
    more = value > amount * size
    if label == R:
        more = not more
    return f"{rng.choice(['more than', 'over', 'at least'] if more else ['less than', 'under', 'fewer than' if unit in ('people', '') else 'below'])} {shown(amount)}{' ' + unit if unit else ''}"


def place(rng):
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


def person(rng):
    return f"{rng.choice(PEOPLE)} {rng.choice(SURNAMES)}"


def length(rng, label):
    name, metres = f"{rng.choice(FIRST)} {rng.choice(['Bridge', 'Tunnel', 'Dam', 'Viaduct'])}", rng.choice([rng.randrange(120, 990, 10), rng.randrange(1000, 9900, 10)])
    said = rng.choice([f"{metres:,} metres", f"{metres / 1000:g} km"])
    fact = f"The {name} is {said} long."
    if label == N:
        fact = rng.choice([f"The {name} was opened in {rng.randrange(1890, 2020)} and carries two lanes of traffic.", f"The {name} is {rng.randrange(12, 90)} metres high and was built by a local firm."])
    return fact, f"The {name} is {compared(rng, metres, [('metres', 1), ('kilometres', 1000), ('km', 1000)], label)} long."


def weight(rng, label):
    name, kilos = f"{rng.choice(FIRST)} {rng.choice(['Bell', 'Stone', 'Engine', 'Satellite'])}", rng.choice([rng.randrange(200, 990, 5), rng.randrange(1000, 60000, 50)])
    fact = f"The {name} weighs {rng.choice([f'{kilos:,} kg', f'{kilos / 1000:g} tonnes'])}."
    if label == N:
        fact = f"The {name} was made in {rng.randrange(1700, 2015)} and is kept in {place(rng)}."
    return fact, f"The {name} weighs {compared(rng, kilos, [('kilograms', 1), ('kg', 1), ('tonnes', 1000)], label)}."


def people_in(rng, label):
    name, count = place(rng), rng.choice([rng.randrange(900, 99000), rng.randrange(100000, 9000000)])
    year = rng.randrange(1995, 2024)
    fact = f"{name} is a town in the north of the region. Its population was {count:,} at the {year} census."
    if label == N:
        fact = f"{name} is a town in the north of the region. It covers an area of {rng.randrange(8, 400)} square kilometres."
    forms = [("people", 1)] + ([("million people", 1e6)] if count > 1.2e6 else [])
    return fact, f"{name} has a population of {compared(rng, count, forms, label)}."


def dated(rng, label):
    name, year = f"{rng.choice(FIRST)} {rng.choice(['Museum', 'Library', 'Station', 'College', 'Hospital'])}", rng.randrange(1820, 2020)
    fact = f"The {name} opened on {rng.randrange(1, 29)} {rng.choice('January March April June July August October November'.split())} {year}."
    if label == N:
        fact = f"The {name} has {rng.randrange(3, 40)} rooms and is run by the town council."
    kind = rng.choice(["before", "decade", "century"])
    true = label == S
    if kind == "before":
        gap = rng.randrange(2, 40)
        limit = year + gap if rng.random() < .5 else year - gap
        word = ("before" if limit > year else "after") if true else ("after" if limit > year else "before")
        return fact, f"The {name} opened {word} {limit}."
    if kind == "decade":
        decade = year // 10 * 10
        return fact, f"The {name} opened in the {decade if true else decade + rng.choice([-30, -20, -10, 10, 20])}s."
    century = (year - 1) // 100 + 1
    said = century if true else century + rng.choice([-1, 1])
    return fact, f"The {name} opened in the {said}{'st' if said == 21 else 'nd' if said == 22 else 'th'} century."


def lifetime(rng, label):
    name, born = person(rng), rng.randrange(1840, 1950)
    age = rng.randrange(28, 96)
    fact = f"{name} (born 4 January {born}, died 20 December {born + age}) was a painter."
    if label == N:
        fact = f"{name} (born 4 January {born}) was a painter from {place(rng)}."
    limit = age + rng.choice([-1, 1]) * rng.randrange(4, 22)
    longer = (age > limit) == (label != R)
    return fact, f"{name} lived for {'more' if longer else 'less'} than {limit} years."


def total(rng, label):
    name, first, second = f"{rng.choice(FIRST)} {rng.choice(['Council', 'Orchestra', 'Expedition', 'Committee'])}", rng.randrange(3, 60), rng.randrange(3, 60)
    fact = f"The {name} is made up of {first} women and {second} men."
    if label == N:
        fact = f"The {name} is led by {person(rng)} and meets twice a month."
    said = first + second if label != R else first + second + rng.choice([-9, -6, -4, -3, 3, 4, 7, 11])
    return fact, f"The {name} has {max(1, said)} members."


def percent(rng, label):
    name, share_ = place(rng), rng.randrange(6, 95)
    fact = f"In the vote, {share_}% of people in {name} backed the plan."
    if label == N:
        fact = f"People in {name} voted on the plan in {rng.randrange(1990, 2024)}, after a long debate."
    options = [("More than half", share_ > 50), ("Fewer than half", share_ < 50), ("More than a quarter", share_ > 25), ("Less than a third", share_ < 33.3),
               ("At least three quarters", share_ >= 75)]
    picks = [words_ for words_, holds in options if holds == (label != R)]
    if share_ in (50, 25, 33, 75) or not picks:
        return percent(rng, label)
    return fact, f"{rng.choice(picks)} of the people in {name} who voted backed the plan."


def rank(rng, label):
    name, place_ = f"{rng.choice(FIRST)} {rng.choice(['Lake', 'Peak', 'Forest', 'Island'])}", rng.choice(["second", "third", "fourth", "fifth"])
    measure = rng.choice(["largest", "oldest", "most visited"])
    region = f"the {rng.choice(FIRST)} region"
    fact = f"{name} is the {place_} {measure} in {region}."
    if label == S:
        return fact, f"{name} isn't the {measure} in {region}."
    if label == R:
        return fact, f"{name} is the {measure} in {region}."
    return f"{name} is in {region} and is popular with walkers.", f"{name} is the {measure} in {region}."


def money(rng, label):
    name, amount = f"{rng.choice(FIRST)} {rng.choice(['Films', 'Motors', 'Foods', 'Media'])}", rng.randrange(11, 980) * 100000
    sign = rng.choice(["$", "£", "₹"])
    fact = f"{name} made a profit of {rng.choice([f'{sign}{amount / 1e6:g} million', f'{sign}{amount:,}'])} last year."
    if label == N:
        fact = f"{name} has {rng.randrange(20, 900)} employees and was founded in {rng.randrange(1950, 2015)}."
    said = compared(rng, amount / 1e6, [("million", 1)], label).split()
    return fact, f"{name} made a profit of {' '.join(said[:-2])} {sign}{said[-2]} million last year."


def faster(rng, label):
    one, two = rng.sample([f"{first} Express" for first in FIRST], 2)
    a, b = rng.sample(range(45, 320, 5), 2)
    fact = f"The {one} takes {a} minutes for the journey, and the {two} takes {b} minutes."
    if label == N:
        fact = f"The {one} and the {two} both leave from {place(rng)} every morning."
    quick, slow = (one, two) if a < b else (two, one)
    if label == R:
        quick, slow = slow, quick
    return fact, f"The {quick} is faster than the {slow}."


MAKERS = (length, weight, people_in, dated, lifetime, total, percent, rank)
UNSEEN_MAKERS = (money, faster)          # validation only: has it learned to compare, or only these sentences?


def number_examples(rng, makers, count):
    for n in range(count):
        label = (S, R, N)[n % 3]
        fact, claim = rng.choice(makers)(rng, label)
        yield claim, fact, label


REPORT = [("{o} denied reports that it had {did}.", N), ("{o} is considering whether to {do}, but no decision has been made.", N),
          ("A former employee claimed that {o} had {did}; this has not been confirmed.", N), ("{o} plans to {do} next year.", N),
          ("Posts shared online say {o} {did}. Reporters found no record of it.", N),
          ("{o} {did} in {y}, the company said in its annual report.", S), ("In {y}, {o} {did} after a vote by its members.", S),
          ("{o} never {did}, an official inquiry found.", R), ("A court confirmed that {o} had not {did}.", R)]
ACTS = [("close its factory", "closed its factory"), ("sell its head office", "sold its head office"), ("raise its prices", "raised its prices"),
        ("recall its products", "recalled its products"), ("cut its staff", "cut its staff"), ("ban visitors", "banned visitors")]


def report_examples(rng, count):
    for n in range(count):
        label = (S, R, N)[n % 3]
        o, (do, did) = f"{rng.choice(FIRST)} {rng.choice(['Foods', 'Motors', 'Rail', 'Energy', 'College', 'Council'])}", rng.choice(ACTS)
        frame = rng.choice([text for text, kind in REPORT if kind == label])
        yield f"{o} {did}.", frame.format(o=o, do=do, did=did, y=rng.randrange(1990, 2024)), label


# ---------- putting examples together ----------
def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    dropped = collections.Counter()

    page_of, on_page = {}, collections.defaultdict(list)
    for row in rows(DATA / "vitaminc" / "train.jsonl"):
        passage = tidy(row["evidence"])
        page_of[passage] = row["page"]
        if len(passage.split()) >= 6:
            on_page["vitaminc", row["page"]].append(passage)
    for row in rows(DATA / "foolmetwice" / "train.jsonl"):
        for passage in [*row["gold_evidence"], *row["retrieved_evidence"]]:
            if len(passage["text"].split()) >= 6:
                on_page["foolmetwice", row["wikipedia_page"]].append(tidy(passage["text"]))
    for page in on_page:
        on_page[page] = sorted(set(on_page[page]))

    claims = collections.defaultdict(list)
    for row in rows(DATA / "pairs-mixed.jsonl"):
        claims[row["kind"], row["claim_id"], row["hypothesis"]].append((row["premise"], row["label"]))
    pool = [premise for (kind, _, _), found in claims.items() if kind in ("ours", "feverous") for premise, _ in found]

    def titled(kind, group, passage):
        page = page_of.get(passage) if kind in ("vitaminc", "swap") else group.split(":", 1)[1] if kind == "foolmetwice" else None
        page = tidy(page.replace("-LRB-", "(").replace("-RRB-", ")")) if page else page
        return f"{page}: {passage}" if page and rng.random() < 0.85 else passage

    def together(kind, group, claim, decisive, own):
        """The passages for one example: what decides it, then others that don't, in any order."""
        size = rng.choice(HOW_MANY)
        chosen, spare = [decisive], [passage for passage in own if passage != decisive]
        page = page_of.get(decisive) if kind in ("vitaminc", "swap") else group.split(":", 1)[1] if kind == "foolmetwice" else None
        if page:
            source = "foolmetwice" if kind == "foolmetwice" else "vitaminc"
            near = [p for p in on_page[source, page] if share(claim, p) <= 0.34 and len(content(p) & content(decisive)) <= 0.4 * len(content(p))]
            spare += rng.sample(near, min(3, len(near)))
        rng.shuffle(spare)
        while len(chosen) < size:
            extra = spare.pop() if spare else rng.choice(pool)
            if extra not in chosen and (extra in own or share(claim, extra) <= 0.34):
                chosen.append(extra)
        while len(chosen) > 1 and sum(map(len, chosen)) > MAX_CHARS:
            chosen.pop()
        if sum(map(len, chosen)) > MAX_CHARS:
            return None
        rng.shuffle(chosen)
        return chosen, [titled(kind, group, passage) for passage in chosen]

    made, got = [], collections.Counter()

    def add(kind, group, claim, label, passages, decisive=None):
        if passages:
            got[kind, label] += 1
            made.append({"claim": claim, "evidence": passages[1], "answer": ANSWER[label], "kind": kind, "group": group,
                         "_ask": [decisive] if decisive else passages[1]})

    items = list(claims.items())
    rng.shuffle(items)
    for (kind, group, claim), found in items:
        labels = {label for _, label in found}
        label = R if R in labels else S if S in labels else N
        if {S, R} <= labels:
            dropped[kind, "both true and false"] += 1
            continue
        if got[kind, label] >= WANTED[kind].get(label, 0):
            continue
        if label == N:
            good = [premise for premise, _ in found if share(claim, premise) < 0.8 and not same_kind(claim, premise)]
            if len(good) < len(found):
                dropped[kind, '"unknown" but the passage may settle it'] += 1
                continue
            add(kind, group, claim, N, together(kind, group, claim, good[0], good))
            continue
        both = names(claim)[:2]
        good = [premise for premise, own in found if own == label and (kind == "paws" or names_subject(claim, premise)) and
                (kind != "ours" or full_name(claim, premise) and all(part in set(words(premise)) for name in both for part in words(name)))]
        if not good:
            dropped[kind, "decisive passage doesn't name the subject"] += 1
            continue
        # The shortest few are usually the clean gold sentence; take any so that both kinds are seen.
        decisive = rng.choice(good)
        add(kind, group, claim, label, together(kind, group, claim, decisive, [premise for premise, own in found if own == N]), decisive)

    # "unknown" examples about the right page: a true or false claim with other sentences of the same article.
    for row_claim, evidence, _, page in rng.sample(list(foolmetwice(DATA / "foolmetwice" / "train.jsonl", rng)), 6000):
        if got["foolmetwice", N] >= WANTED["foolmetwice"][N]:
            break
        about = content(row_claim) - content(page)
        near = [p for p in on_page["foolmetwice", page] if about and len(about & content(p)) / len(about) <= 0.15 and
                len(content(p) & content(evidence)) <= 0.25 * len(content(p))]
        if near and names_subject(row_claim, page):
            group = f"foolmetwice:{page}"
            add("foolmetwice", group, row_claim, N, together("foolmetwice", group, row_claim, rng.choice(near), near[:3]))

    opinion = SecondOpinion(CACHE / "second-opinion.json")
    # People labelled VitaminC, PAWS and FoolMeTwice's true claims carefully; the rest gets checked.
    checked = [row for row in made if row["answer"] == "unknown" or row["kind"] in ("ours", "feverous") or
               (row["kind"] == "foolmetwice" and row["answer"] == "false")]
    opinion.read([(passage, row["claim"]) for row in checked for passage in row["_ask"]])
    wrong = {id(row) for row in checked if opinion.disagrees(row)}
    dropped.update((row["kind"], f"second opinion disagrees with {row['answer']}") for row in made if id(row) in wrong)
    made = [row for row in made if id(row) not in wrong]

    for kind, source in (("numbers", number_examples(rng, MAKERS, NUMBERS)), ("numbers-new", number_examples(rng, UNSEEN_MAKERS, 150)),
                         ("reports", report_examples(rng, REPORTS))):
        for n, (claim, fact, label) in enumerate(source):
            chosen = [fact] + rng.sample(pool, rng.choice([0, 0, 1, 2]))
            rng.shuffle(chosen)
            got[kind, label] += 1
            made.append({"claim": claim, "evidence": chosen, "answer": ANSWER[label], "kind": kind, "group": f"{kind}:{n}"})

    # Never train on a claim that is (nearly) a practice or locked test claim. Only the number removed is shown.
    held = [close(row["claim"]) for name in ("practice", "test-locked") for row in rows(CACHE / "new-claims" / f"{name}.jsonl")]
    dev = {key(row["claim"]) for row in rows(CACHE / "eval" / "fever_shared_task_dev.jsonl")}
    by_word = collections.defaultdict(set)
    for index, one in enumerate(held):
        for word in one:
            by_word[word].add(index)
    kept, seen = [], set()
    for row in made:
        own = close(row["claim"])
        near = set().union(*(by_word[word] for word in own if word in by_word)) if own else ()
        once = (key(row["claim"]), row["answer"])
        if any(len(own & held[i]) >= 0.8 * len(own | held[i]) for i in near):
            dropped["all", "close to a practice or test claim"] += 1
        elif key(row["claim"]) in dev:
            dropped["all", "claim is in FEVER dev"] += 1
        elif once in seen and row["kind"] != "swap":
            dropped["all", "repeated"] += 1
        else:
            seen.add(once)
            row.pop("_ask", None)
            kept.append(row)

    # Validation: whole groups, spread over the kinds; swaps share the group of the claim they came from.
    groups = sorted({row["group"] for row in kept if row["kind"] != "numbers-new"})
    rng.shuffle(groups)
    size = collections.Counter(row["group"] for row in kept)
    chosen, count = set(), 0
    for group in groups:
        if count >= VALIDATION - 150:
            break
        chosen.add(group)
        count += size[group]
    val = [row for row in kept if row["group"] in chosen or row["kind"] == "numbers-new"]
    asked = {key(row["claim"]) for row in val}
    train = [row for row in kept if row["group"] not in chosen and row["kind"] != "numbers-new" and key(row["claim"]) not in asked]
    rng.shuffle(train), rng.shuffle(val)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("val", val)):
        with open(out / f"judge-{name}.jsonl", "w") as handle:
            for row in part:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        table = collections.Counter((row["kind"], row["answer"]) for row in part)
        print(name, len(part), dict(collections.Counter(row["answer"] for row in part)))
        for kind in sorted({row["kind"] for row in part}):
            print(f"   {kind:12}", *(f"{answer} {table[kind, answer]:5}" for answer in ANSWER.values()))
    print("left out:", {" / ".join(k): v for k, v in sorted(dropped.items())})


if __name__ == "__main__":
    main()
