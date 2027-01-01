"""Fine-tune Qwen3-4B to judge evidence (QLoRA, on a free Kaggle GPU).

    python train_judge.py --data /kaggle/input/... --out qwen-judge

The original model isn't changed. Training makes a small add-on (a LoRA adapter, roughly 100 to 250 MB) that the
website can switch on for judging evidence and off for chatting, so the chat can't get worse.

For every example the model reads one claim with numbered passages and must answer with one word: true, false or
unknown. Only that word is trained. The chance it gives each word is saved too, so that the website can treat an
unsure answer as "Can't tell".

Safe to leave alone: it saves its progress, stops in time for Kaggle's 12-hour limit and always writes its result.
"""
import argparse
import collections
import json
import math
import os
import random
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")          # one GPU, also on Kaggle's "T4 x2"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

BASE = "Qwen/Qwen3-4B"
ANSWERS = ("true", "false", "unknown")
# The website must send exactly this text. It is saved with the result.
SYSTEM = ("You check a claim against evidence. Use only the evidence, not what you remember. Some passages may be about "
          "something else. Answer with one word: true if the evidence shows the claim is right, false if the evidence "
          "shows it is wrong, unknown if the evidence does not settle it.")
END = "<|im_end|>"


def question(claim, evidence):
    passages = "\n".join(f"[{n}] {passage}" for n, passage in enumerate(evidence, 1))
    return f"Evidence:\n{passages}\n\nClaim: {claim}"


def prompt(claim, evidence):
    """Qwen3's own chat format with its step-by-step thinking switched off, as llama-server writes it."""
    return (f"<|im_start|>system\n{SYSTEM}{END}\n<|im_start|>user\n{question(claim, evidence)}{END}\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n")


def load(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


class Batches:
    """Left-padded batches, so the answer is always in the last places."""

    def __init__(self, tokenizer, rows, max_tokens, device):
        self.device, self.pad = device, tokenizer.pad_token_id
        self.words = [tokenizer.encode(word, add_special_tokens=False) for word in ANSWERS]
        assert all(len(word) == 1 for word in self.words), "each answer must be one token"
        self.words = [word[0] for word in self.words]
        self.end = tokenizer.convert_tokens_to_ids(END)
        self.items, self.left_out = [], 0
        for index, row in enumerate(rows):
            tokens = tokenizer.encode(prompt(row["claim"], row["evidence"]), add_special_tokens=False)
            if len(tokens) > max_tokens:
                self.left_out += 1
                continue
            self.items.append((index, tokens, ANSWERS.index(row["answer"])))

    def make(self, items, with_answer):
        lines = [tokens + ([self.words[answer], self.end] if with_answer else []) for _, tokens, answer in items]
        width = max(map(len, lines))
        ids = torch.tensor([[self.pad] * (width - len(line)) + line for line in lines], device=self.device)
        mask = torch.tensor([[0] * (width - len(line)) + [1] * len(line) for line in lines], device=self.device)
        return ids, mask

    def shuffled(self, size, rng):
        """Batches of similar length (less padding), in random order."""
        items = self.items[:]
        rng.shuffle(items)
        batches = []
        for start in range(0, len(items), size * 50):
            block = sorted(items[start:start + size * 50], key=lambda item: len(item[1]))
            batches += [block[i:i + size] for i in range(0, len(block), size)]
        rng.shuffle(batches)
        return batches


@torch.no_grad()
def judge(model, data, size, autocast):
    """{row number: [chance of true, false, unknown]}"""
    model.eval()
    chances = {}
    items = sorted(data.items, key=lambda item: len(item[1]))
    for start in range(0, len(items), size):
        batch = items[start:start + size]
        ids, mask = data.make(batch, with_answer=False)
        with autocast():
            logits = model(input_ids=ids, attention_mask=mask, logits_to_keep=1).logits[:, -1, :]
        for (index, _, _), row in zip(batch, logits[:, data.words].float().softmax(-1).tolist()):
            chances[index] = [round(value, 4) for value in row]
    model.train()
    return chances


def report(title, rows, chances):
    """Counts as on the website: right, confident mistakes, can't tell."""
    def line(name, picked):
        right = wrong = open_ = undecided = 0
        for index in picked:
            answer = ANSWERS[max(range(3), key=chances[index].__getitem__)]
            gold = rows[index]["answer"]
            right += answer == gold
            wrong += answer != gold and answer != "unknown"
            open_ += answer == "unknown" and gold != "unknown"
        total = max(1, len(picked))
        print(f"   {name:13}{total:6}   right {right / total:6.1%}   confident mistakes {wrong / total:6.1%}   missed {open_ / total:6.1%}", flush=True)
        return {"count": total, "right": right / total, "mistakes": wrong / total, "missed": open_ / total}
    print(title, flush=True)
    result = {"all": line("all", list(chances))}
    for kind in sorted({rows[index]["kind"] for index in chances}):
        result[kind] = line(kind, [index for index in chances if rows[index]["kind"] == kind])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", required=True, help="folder with judge-train.jsonl and judge-val.jsonl")
    parser.add_argument("--out", default="qwen-judge")
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--hours", type=float, default=9.0, help="stop training after this long and save")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--accumulate", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=640)
    parser.add_argument("--limit", type=int, default=0, help="use only this many examples (a quick try-out)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--plain", action="store_true", help="no 4-bit loading (for tests without a GPU)")
    args = parser.parse_args()
    began = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    cuda = torch.cuda.is_available()
    if not cuda and not args.plain:
        raise SystemExit("No GPU found. In Kaggle: Session options > Accelerator > GPU T4 x2.")
    device = "cuda" if cuda else "cpu"
    autocast = lambda: torch.autocast("cuda", dtype=torch.float16, enabled=cuda)

    folder, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train_rows, val_rows = load(folder / "judge-train.jsonl"), load(folder / "judge-val.jsonl")
    if args.limit:
        train_rows, val_rows = train_rows[:args.limit], val_rows[:max(8, args.limit // 4)]
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = "<|endoftext|>"
    written = tokenizer.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": question("A.", ["B."])}],
                                            tokenize=False, add_generation_prompt=True, enable_thinking=False)
    assert written == prompt("A.", ["B."]), f"Qwen's chat format has changed:\n{written!r}"
    train = Batches(tokenizer, train_rows, args.max_tokens, device)
    val = Batches(tokenizer, val_rows, args.max_tokens, device)
    print(f"train {len(train.items)} {dict(collections.Counter(row['answer'] for row in train_rows))}, validation {len(val.items)}; "
          f"too long and left out: {train.left_out} and {val.left_out}", flush=True)

    if args.plain:
        model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float32)
    else:
        from peft import prepare_model_for_kbit_training
        from transformers import BitsAndBytesConfig
        model = AutoModelForCausalLM.from_pretrained(
            args.base, device_map={"": 0}, dtype=torch.float16,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                                   bnb_4bit_compute_dtype=torch.float16))
        model = prepare_model_for_kbit_training(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    before = report("BEFORE training, on examples it never sees in training:", val_rows, judge(model, val, args.batch * 2, autocast))

    alpha = args.rank * 2
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=alpha, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    learned = [p for p in model.parameters() if p.requires_grad]
    for p in learned:
        p.data = p.data.float()              # mixed precision needs the trained numbers in full precision
    print(f"training {sum(p.numel() for p in learned) / 1e6:.0f} million numbers", flush=True)

    rng = random.Random(args.seed)
    batches = train.shuffled(args.batch, rng)
    steps = math.ceil(len(batches) / args.accumulate)
    warm = max(1, steps // 20)
    optimizer = torch.optim.AdamW(learned, lr=args.lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: (s + 1) / warm if s < warm else
                                                 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    model.train()
    start, losses, bad, step, finished = time.time(), [], 0, 0, True
    for number, batch in enumerate(batches, 1):
        ids, mask = train.make(batch, with_answer=True)
        with autocast():
            # the last three places: before the answer, the answer, the end mark
            logits = model(input_ids=ids, attention_mask=mask, logits_to_keep=3).logits[:, :2, :]
        loss = torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), ids[:, -2:].reshape(-1))
        if not torch.isfinite(loss):
            bad += 1
            if bad > 20:
                raise SystemExit("Training became unstable (the loss is not a number). Run again with --lr 5e-5.")
            continue
        scaler.scale(loss / args.accumulate).backward()
        losses.append(loss.item())
        if number % args.accumulate == 0 or number == len(batches):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(learned, 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            schedule.step()
            step += 1
            if step % 50 == 0 or step == 5:
                spent = time.time() - start
                print(f"step {step}/{steps}   loss {sum(losses[-100:]) / len(losses[-100:]):.4f}   "
                      f"{spent / 60:.0f} min done, about {spent / number * (len(batches) - number) / 60:.0f} min left", flush=True)
            if step % 500 == 0:
                model.save_pretrained(out)               # progress, in case the session ends
        if time.time() - began > args.hours * 3600:
            print(f"Time limit reached at step {step} of {steps}: saving what it has learned.", flush=True)
            finished = False
            break

    model.save_pretrained(out)
    chances = judge(model, val, args.batch * 2, autocast)
    after = report("AFTER training, on the same examples:", val_rows, chances)
    (out / "judge.json").write_text(json.dumps({"base": args.base, "system": SYSTEM, "answers": ANSWERS, "rank": args.rank, "alpha": alpha,
                                                "steps": step, "of": steps, "finished": finished, "skipped_batches": bad,
                                                "before": before, "after": after}, indent=1))
    with open(out / "validation-answers.jsonl", "w") as handle:       # to check the add-on works the same on the Mac
        for index, row in enumerate(val_rows):
            if index in chances:
                handle.write(json.dumps({**row, "chances": chances[index]}, ensure_ascii=False) + "\n")
    print(f"saved to {out}   total {(time.time() - began) / 60:.0f} minutes", flush=True)


if __name__ == "__main__":
    main()
