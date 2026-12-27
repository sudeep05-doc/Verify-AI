"""Train the decision model (decision.py) on the rows of collect_decisions.py.

    python training/train_decision.py            # cross-validated results only
    python training/train_decision.py --save     # also writes decision_model.json

Every number printed comes from claims a network did not train on (5 folds, split by claim).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

BACKEND = Path(__file__).resolve().parent.parent
import decision   # noqa: E402  (next to this file)

ROWS = BACKEND / ".cache" / "accuracy" / "decisions.jsonl"


def load_rows(path):
    """Claims checked as one statement: the label then belongs to exactly that evidence."""
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    return [row for row in rows if len(row["claims"]) == 1 and row["claims"][0]["passages"]]


def train(x, y, hidden, decay, seed, epochs=300):
    torch.manual_seed(seed)
    model = torch.nn.Sequential(torch.nn.Linear(x.shape[1], hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, 3))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=decay)
    for _ in range(epochs):
        optimizer.zero_grad()
        torch.nn.functional.cross_entropy(model(x), y, label_smoothing=0.05).backward()
        optimizer.step()
    return model


def fit(x, y, hidden, decay, networks=5):
    mean, std = x.mean(0), x.std(0)
    std[std < 1e-6] = 1.0
    scaled = torch.tensor((x - mean) / std, dtype=torch.float32)
    models = [train(scaled, torch.tensor(y), hidden, decay, seed) for seed in range(networks)]
    return {"mean": mean.round(5).tolist(), "std": std.round(5).tolist(), "networks": [
        {"w1": m[0].weight.detach().numpy().round(4).tolist(), "b1": m[0].bias.detach().numpy().round(4).tolist(),
         "w2": m[2].weight.detach().numpy().round(4).tolist(), "b2": m[2].bias.detach().numpy().round(4).tolist()}
        for m in models]}


def predict(model, x):
    scaled = (x - np.array(model["mean"])) / np.array(model["std"])
    total = 0
    for n in model["networks"]:
        out = np.tanh(scaled @ np.array(n["w1"]).T + np.array(n["b1"])) @ np.array(n["w2"]).T + np.array(n["b2"])
        out = np.exp(out - out.max(1, keepdims=True))
        total = total + out / out.sum(1, keepdims=True)
    return total / len(model["networks"])


def answers(chance, support, refute):
    pick = np.where(chance[:, 2] >= chance[:, 1], 2, 1)
    sure = np.where(pick == 2, chance[:, 2] >= support, chance[:, 1] >= refute)
    return np.where(sure, pick, 0)


def report(name, gold, found):
    clear = found != 0
    print(f"{name:26} right {np.mean(gold == found):.1%}  clear {clear.mean():.1%}  "
          f"right when clear {np.mean(gold[clear] == found[clear]):.1%}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", default=str(ROWS))
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--support", type=float, default=0.6, help="how sure it must be to say supported")
    parser.add_argument("--refute", type=float, default=0.6)
    parser.add_argument("--hidden", type=int, default=16)
    parser.add_argument("--decay", type=float, default=0.1)
    args = parser.parse_args()
    rows = load_rows(args.rows)
    x = np.array([decision.features(r["claims"][0]["claim"], r["claims"][0]["passages"]) for r in rows])
    y = np.array([decision.LABELS.index(r["gold"]) for r in rows])
    rules = np.array([decision.LABELS.index(r["rules"]) if r["rules"] in decision.LABELS else 0 for r in rows])
    fold = np.random.default_rng(0).permutation(len(rows)) % 5
    print(len(rows), "claims,", x.shape[1], "features")
    report("fixed rules", y, rules)
    for hidden, decay in ((4, 0.3), (8, 0.1), (16, 0.1), (16, 1.0), (32, 1.0)):
        chance = np.zeros((len(rows), 3))
        for k in range(5):
            chance[fold == k] = predict(fit(x[fold != k], y[fold != k], hidden, decay, 3), x[fold == k])
        loss = -np.log(chance[np.arange(len(y)), y]).mean()
        print(f"-- hidden {hidden} decay {decay}: loss {loss:.3f}")
        for level in (0.45, 0.5, 0.6, 0.7, 0.8):
            report(f"   sure at {level}", y, answers(chance, level, level))
    if args.save:
        model = fit(x, y, args.hidden, args.decay)
        model["threshold"] = {"SUPPORTS": args.support, "REFUTES": args.refute}
        model["trained_on"] = len(rows)
        decision.MODEL_FILE.write_text(json.dumps(model), encoding="utf-8")
        print("saved", decision.MODEL_FILE.name)


if __name__ == "__main__":
    main()
