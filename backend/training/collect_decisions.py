"""Evidence scores for practice claims: the training data of the decision model (decision.py).

    python training/collect_decisions.py --size 3000

Runs the checker offline (local Wikipedia only) on FEVER claims and keeps, for every claim, what
the fixed rules saw: each passage with the scores of both NLI models. Never uses the claims of
the held-out test (evaluate.load_dataset) or those listed in --exclude. Continues where it stopped.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))
os.chdir(BACKEND)

import evaluate   # noqa: E402  (loads backend/.env first)
import detector   # noqa: E402

OUT = BACKEND / ".cache" / "accuracy"


def held_out():
    return {row["id"] for name in ("fever", "fever-numeric") for row in evaluate.load_dataset(name, 500, 42)}


def offline():
    detector.WIKIPEDIA_ONLINE = detector.WIKIPEDIA_RENAMES = detector.WEB_SEARCH = False
    detector.FACTCHECK_KEY = None
    detector._gdelt_news = lambda query: ()


def passage_row(claim, item):
    """One passage as the rules saw it, plus the other model's opinion of the same text."""
    token = detector._WIKI_EVIDENCE.set(False)
    try:
        second = detector._nli_scores(detector._same_number_style(item["snippet"]), detector._same_number_style(claim))
    finally:
        detector._WIKI_EVIDENCE.reset(token)
    return {"title": item.get("_title", ""), "primary": bool(item.get("_primary")), "text": item["snippet"],
            "scores": dict(item["_scores"]), "second": second}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=77)
    parser.add_argument("--out", default=str(OUT / "decisions.jsonl"))
    parser.add_argument("--exclude", default=str(OUT / "reserved_ids.json"), help="ids kept for checking")
    args = parser.parse_args()
    offline()
    skip = held_out() | set(json.loads(Path(args.exclude).read_text()))
    sample = evaluate.stratified([row for row in evaluate.load_fever() if row["id"] not in skip], args.size, args.seed)
    out = Path(args.out)
    done = {json.loads(line)["id"] for line in out.open()} if out.exists() else set()
    detector.warm_up()
    seen, check = [], detector._check_claim   # the full evidence is dropped from the public result

    def keep(claim):
        result = check(claim)
        seen.append((result["normalized_claim"], result["label"], list(result["_evidence"])))
        return result

    detector._check_claim = keep
    started = time.time()
    with out.open("a", encoding="utf-8") as handle:
        for number, row in enumerate(sample, 1):
            if row["id"] in done:
                continue
            seen.clear()
            claims = [detector._verify_with_topic(claim, topic)
                      for claim, topic in detector._claims_with_topics(row["claim"]) or [(row["claim"], "")]]
            handle.write(json.dumps({
                **row, "rules": evaluate.VERDICT_LABELS[detector._overall_verdict(claims)],
                "claims": [{"claim": claim, "label": label, "passages": [passage_row(claim, item) for item in evidence]}
                           for claim, label, evidence in seen]}, ensure_ascii=False) + "\n")
            handle.flush()
            if number % 250 == 0:
                print(f"{number}/{len(sample)} {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
