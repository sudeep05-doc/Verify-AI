"""Evaluate the verification pipeline on a small, stratified FEVER dev sample."""
import argparse
import json
import math
from collections import Counter

import httpx

import detector

FEVER_DEV_URL = "https://raw.githubusercontent.com/awslabs/fever/master/shared_task_dev.jsonl"
LABELS = ("SUPPORTS", "REFUTES", "NOT ENOUGH INFO")


def load_fever_sample(size):
    per_label = math.ceil(size / len(LABELS))
    counts = Counter()
    examples = []
    with httpx.stream("GET", FEVER_DEV_URL, timeout=30, follow_redirects=True) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line:
                continue
            row = json.loads(line)
            label = row.get("label")
            claim = row.get("claim")
            if label not in LABELS or not claim or counts[label] >= per_label:
                continue
            examples.append((claim, label))
            counts[label] += 1
            if len(examples) >= size:
                break
    if not examples:
        raise RuntimeError("The FEVER sample could not be loaded from the public dataset.")
    return examples


def score_predictions(expected, predicted):
    accuracy = sum(a == p for a, p in zip(expected, predicted)) / len(expected)
    class_f1 = []
    for label in LABELS:
        true_positive = sum(a == label and p == label for a, p in zip(expected, predicted))
        false_positive = sum(a != label and p == label for a, p in zip(expected, predicted))
        false_negative = sum(a == label and p != label for a, p in zip(expected, predicted))
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0
        class_f1.append(2 * precision * recall / (precision + recall) if precision + recall else 0)
    return accuracy, sum(class_f1) / len(class_f1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-size", type=int, default=30)
    args = parser.parse_args()
    if not 1 <= args.sample_size <= 300:
        parser.error("--sample-size must be between 1 and 300")

    sample = load_fever_sample(args.sample_size)
    expected, predicted = [], []
    for claim, label in sample:
        result = detector.analyze(claim)
        expected.append(label)
        predicted.append(result["claims"][0]["label"] if result["claims"] else "NOT ENOUGH INFO")
    accuracy, macro_f1 = score_predictions(expected, predicted)
    print(f"FEVER dev examples: {len(sample)}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")


if __name__ == "__main__":
    main()
