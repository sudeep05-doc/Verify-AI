"""Scores the checker on the fresh claims from prepare_claims.py, with Wikipedia only (no live search).

  python training/check_claims.py foolmetwice 300 1 out.jsonl     # source, how many, seed, results file
  python training/check_claims.py foolmetwice 300 1 out.jsonl --final-test    # the locked set: once, at the very end

Results go to .cache/new-claims/. Practice claims scored before are skipped, so every run is on claims not looked at yet;
--again scores the same claims as an earlier results file, to compare two versions of the code.
"""
import argparse
import collections
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("DATABASE_URL", "sqlite://")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import evaluate  # noqa: E402  (before detector: it sets the model options)
import detector  # noqa: E402

HOME = Path(__file__).resolve().parent.parent / ".cache" / "new-claims"
UNSURE = "NOT ENOUGH INFO"


def rows(path):
    return [json.loads(line) for line in open(path)]


def answer(claim):
    checked = [detector._verify_with_topic(text, topic) for text, topic in detector._claims_with_topics(claim) or [(claim, "")]]
    first = next((item for one in checked for item in one["evidence"]), None)
    return evaluate.VERDICT_LABELS[detector._overall_verdict(checked)], first and [first["source"], first["snippet"][:300]]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", choices=("foolmetwice", "creak"))
    parser.add_argument("size", type=int)
    parser.add_argument("seed", type=int)
    parser.add_argument("out")
    parser.add_argument("--again", help="score the claims of this earlier results file")
    parser.add_argument("--final-test", action="store_true")
    args = parser.parse_args()
    assert detector.WIKI_NLI_MODEL, "the Wikipedia model is not switched on in .env"
    detector.WIKIPEDIA_ONLINE = detector.WEB_SEARCH = False
    detector.FACTCHECK_KEY, detector._gdelt_news = None, lambda query: ()

    pool = [row for row in rows(HOME / ("test-locked.jsonl" if args.final_test else "practice.jsonl")) if row["source"] == args.source]
    if args.again:
        wanted = {row["id"] for row in rows(HOME / args.again)}
        sample = [row for row in pool if row["id"] in wanted]
    else:
        used = {row["id"] for path in HOME.glob("scored-*.jsonl") for row in rows(path)}
        fresh = [row for row in pool if row["id"] not in used]
        sample = random.Random(args.seed).sample(fresh, min(args.size, len(fresh)))
    detector.warm_up()
    started, count, by = time.time(), collections.Counter(), collections.defaultdict(collections.Counter)
    with open(HOME / f"scored-{args.out}", "w") as out:
        for row in sample:
            given, evidence = answer(row["claim"])
            result = "right" if given == row["gold"] else "can't tell" if given not in ("SUPPORTS", "REFUTES") else "wrong"
            count[result] += 1
            by[row["gold"]][result] += 1
            by[row["category"]][result] += 1
            out.write(json.dumps({**row, "answer": given, "result": result, "evidence": evidence}, ensure_ascii=False) + "\n")
            out.flush()
    clear = count["right"] + count["wrong"]
    print(f"{args.source}: {len(sample)} claims, {dict(count)}, right {count['right'] / max(1, len(sample)):.1%}, "
          f"right when it gives a clear answer {count['right'] / max(1, clear):.1%}, {time.time() - started:.0f} s")
    for name, result in by.items():
        print("  ", name, dict(result))


if __name__ == "__main__":
    main()
