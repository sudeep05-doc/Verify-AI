# Phase 2: fine-tuning the evidence-checking model

The site's NLI model (DeBERTa-v3-base, trained on MNLI, FEVER and ANLI) learned from clean,
hand-picked evidence. On the live site it judges the passages our retriever pulls from today's
Wikipedia instead. This folder teaches it that kind of passage, using only free tools.

Only FEVER **training** claims are used. The FEVER dev claims, which hold our tuning and test
sets, are never read, so the evaluation numbers stay honest.

## 1. Build training pairs (on the Mac, about 3–4 hours, runs in the background)

Inputs:

- FEVER `train.jsonl` from https://fever.ai/download/fever/train.jsonl
- gold evidence text: `train.jsonl` from the Hugging Face dataset `copenlu/fever_gold_evidence`

```bash
cd backend
LARGE_NLI=1 nice -n 10 python training/build_nli_pairs.py \
    --fever-train fever_train.jsonl --gold gold_train.jsonl --out pairs.jsonl --claims 12000
```

The script runs the real offline retrieval for each claim and keeps the passages it finds. A
passage gets a label only when that label can be trusted:

| Case | Label |
|---|---|
| The passage contains a gold evidence set for a true or false claim | the claim's FEVER label |
| The passage lacks the evidence; the large model is ≥ 0.9 sure and agrees with FEVER | the claim's FEVER label |
| The passage lacks the evidence; the large model is ≥ 0.9 sure it decides nothing | NOT ENOUGH INFO |
| Any other passage | skipped |
| A passage retrieved for a NOT ENOUGH INFO claim | NOT ENOUGH INFO |
| FEVER's own gold evidence | the claim's FEVER label |

If the run stops, start it again with the same command: it resumes where it left off.

## 2. Train on a free GPU (about 1 hour)

1. Open `Verify_AI_train_NLI.ipynb` in Google Colab (File > Upload notebook).
2. Choose Runtime > Change runtime type > T4 GPU, then Runtime > Run all.
3. Upload `pairs.jsonl` when asked.

The notebook prints macro F1 on held-out pairs before and after training. At the end it
downloads `verify-ai-nli.zip`. On Kaggle, turn on GPU T4 and Internet, and add `pairs.jsonl`
as a dataset.

Don't train on a Mac. Apple's MPS backend corrupts DeBERTa's weights, so `train_nli.py` falls
back to the CPU there, which is far too slow for a full run.

## 3. Use it

1. Unzip the download into `backend/nli_models/`. You should get `backend/nli_models/verify-ai-nli/`. Git ignores this folder.
2. Add this line to `backend/.env`:

   ```
   WIKI_NLI_MODEL=nli_models/verify-ai-nli
   ```

   The trained model then judges Wikipedia passages only. News and web snippets keep the standard
   model, because the trained model never saw that kind of text. On QuanTemp's web evidence it
   answered only 12% of tuning claims, against 44% for the standard model.
3. Measure it on the tuning claims first, then once on the test claims, using
   `evaluate.py --offline`.
4. Publish only if it helps.

To switch back, remove the `.env` line. Use `NLI_MODEL=` only to replace the standard model
everywhere, which isn't recommended for this model.

## Results (December 2026)

Pair-level, on 2,184 held-out training pairs from unseen claims (part of their labels come from the teacher):

| | Accuracy | Macro F1 |
|---|---|---|
| Before training | 81.0% | 0.808 |
| After training | 88.0% | 0.878 |

End to end, macro F1:

| Claims | Before | After |
|---|---|---|
| FEVER tuning (300) | 0.648 | 0.706 |
| QuanTemp tuning (300) | 0.169 | 0.169 (unchanged with routing; 0.084 if the trained model judged web text too) |

Held-out test, 500 claims per dataset, measured once, macro F1 (right-when-answering in brackets):

| Dataset | Standard model | Routing (live since 20 Dec 2026) |
|---|---|---|
| FEVER | 0.620 (67%) | **0.660 (82%)** |
| FEVER-numeric | 0.598 (66%) | **0.613 (72%)** |
| QuanTemp | 0.176 (39%) | 0.176 (39%), unchanged |

## Tried and not used: a decision model (December 2026)

`collect_decisions.py` keeps the evidence scores for 3,000 FEVER dev claims (never the held-out test
claims) and `train_decision.py` trains a small network (`decision.py`) to turn them into an answer in
place of the fixed rules. Cross-validated on 2,956 claims, at the same share of clear answers:

| | Right | Right when clear |
|---|---|---|
| Fixed rules | 68.9% | 80.6% |
| Decision model | 68.8% | 80.8% |

It fixed 116 answers and broke 117, so the website keeps the rules. On claims FEVER labels true or
false, the rules' clear answers are 94.7% right; most other errors are clear answers to claims
labelled "not enough info", and 370 of the 609 undecided true or false claims had no passage in which
either model saw a signal.

## Second training run: our pairs plus public datasets (trained 27 Dec 2026 on Kaggle)

`build_mixed_pairs.py` cleans five public sources and adds them to our own pairs:

```bash
cd backend
python -I training/build_mixed_pairs.py --ours pairs.jsonl --data .cache/training-data \
    --fever-dev .cache/eval/fever_shared_task_dev.jsonl --out pairs-mixed.jsonl
```

| Source | Supported | Refuted | Not enough info | Licence |
|---|---|---|---|---|
| Our own pairs | 10,012 | 11,613 | 21,557 | FEVER, CC BY-SA 3.0 |
| VitaminC | 14,000 | 14,000 | 9,000 (made by us) | CC BY-SA 3.0 |
| FEVEROUS | 5,000 | 5,000 | 1,500 | CC BY-SA 3.0 |
| FoolMeTwice | 3,209 | 3,319 | | Apache 2.0 |
| PAWS | 1,821 | | | free for any use |
| Swapped statements (made by us) | 931 | 1,132 | | from the sources above |

Total 102,094. The top of the script says what is left out and why. Claims that also appear in FEVER
dev are removed, so the tuning and test claims stay unseen. AVeriTeC (news claims, non-commercial
licence) isn't used here, because this model judges Wikipedia passages only.

Train with `Verify_AI_train_NLI.ipynb` on Kaggle (steps at its top). Use the new model only if it
beats the current one on practice claims it hasn't seen.

## Evidence sentences (27 Dec 2026)

Sentences are no longer cut at "Jr." or "U.S.", and scraps are picked less often. On 400 unseen FEVER
dev claims this fixed 2 answers and broke none (67.0% to 67.5% right). On the 103 development links
nothing got worse: 68.9% right, 0 wrong.

### Results of the second run (`verify-ai-nli-2`)

On held-out pairs, accuracy rose from 77.6% to 87.7%. End to end on 600 FEVER dev claims that no earlier step had
used (never the held-out test claims), against the first trained model:

| | First model | Second model |
|---|---|---|
| Right | 67.5% | 68.5% |
| Macro F1 | 0.681 | 0.691 |
| Clear answers | 53.3% | 51.7% |
| Right when clear | 79.7% | 81.9% |

It fixed 21 answers and broke 15, so this difference may be chance (p about 0.4). The clear gain is on reversed
statements ("The Earth orbits the Moon"): 17 of 24 caught, against 12, with no wrong answer from either model. All
103 practice news links got the same answer. The held-out test has not been run with this model yet.
