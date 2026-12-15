# Verify AI (evidence-based text verification)

React + Vite + Tailwind frontend, FastAPI + SQLAlchemy backend, and Hugging Face text models.
Pages: Landing, Sign up, Log in, Dashboard, Verify, History, Profile (+ 404).

## Run locally (two terminals)
```
cd backend  && pip install -r requirements.txt && uvicorn main:app --reload      # http://127.0.0.1:8000
cd frontend && npm install && npm run dev                                         # http://localhost:5173
```
The first verification downloads the style and NLI models from Hugging Face and may take a while. SQLite
(`verify.db`) is used by default. Models and evidence APIs are free to use; Google Fact Check is optional.

## Environment variables (backend)
`DATABASE_URL` (Neon/Supabase Postgres URL for production), `FACTCHECK_KEY` (free Google Fact Check Tools key),
`TEXT_MODEL`, `FAKE_LABEL` (check the model card for which label means fake), `COOKIE_SECURE=1` (HTTPS only).
`WIKIPEDIA_CONTACT` (optional URL or email added to the Wikipedia User-Agent, as Wikimedia asks; reduces HTTP 429 throttling).
`WIKIPEDIA_CACHE` (SQLite file for cached Wikipedia responses, default `backend/.cache/wikipedia.sqlite`; `0` disables),
`WIKIPEDIA_CACHE_TTL` (seconds, default 7 days), `GDELT_TIMEOUT` (seconds, default 3), `FACTCHECK_WARMUP=0` (skip
loading the models at server start).

## Performance
- Models are loaded once in the background when the server starts, so the first check is not slowed by loading.
- Claims are checked in parallel (up to 4 at a time) while the experimental style model runs; at most 3 Wikipedia
  requests are in flight, identical requests are shared, and responses are cached on disk, so repeat checks are fast
  and give the same answer.
- After a GDELT failure, GDELT is skipped for 5 minutes instead of every claim waiting for the same timeout.
Wikipedia search/extract and recent-news search through the GDELT DOC API work without a key. The GDELT lookup
searches the prior week; each source request has a 5-second timeout and results are cached in memory (LRU).
Authenticated verification requests are limited to 6 per user per minute.

## Verification output
The API splits compound input into up to five atomic factual-looking claims. A sentence-initial "It"/"Its" is
replaced by the paragraph's subject, and "X, or Y, is ..." keeps "X is ..." as the claim. Entity extraction keeps
acronyms (DNA, RNA, NASA, WHO) and the subject written before a comma or "or". For each claim the API searches
Wikipedia with a compact entity/key-term query and with the subject alone; the page whose title matches the subject
is always included and listed first, disambiguation pages and result pages whose title shares no entity with the
claim are dropped, and at most three pages are used. Each page's premise is its 1-3 best-matching whole sentences
(by keyword overlap, kept in page order, never a truncated sentence); that same text is the snippet shown in the UI.
Google Fact Check reviews and GDELT headlines are also retrieved when available.

Each evidence passage is scored against its claim with `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`
(entailment / neutral / contradiction, exposed as `scores`). Claims are aggregated with max-evidence logic, so
neutral passages never outvote a supporting or refuting one:
- `SUPPORTS`: some passage has entailment >= 0.6 and no passage has contradiction >= 0.5;
- `REFUTES`: some passage has contradiction >= 0.6 and no passage has entailment >= 0.5;
- `CONFLICTING`: a strong passage exists but the other direction is also >= 0.5;
- `NOT ENOUGH INFO`: no passage reaches 0.6 either way (and always when there is no evidence).

Reversed statements ("convert chemical energy into light energy") are caught by also scoring the swapped claim
against each premise sentence; if only the swapped version is supported, the passage counts as contradicting.
Wrong amounts are caught by comparing numbers and units (`backend/quantities.py`): rates ("several meters per
year" vs "zero to 10 cm annually"), time spans ("over a few decades" vs "over many millions of years"), ages
("X years ago") and lengths are converted to one unit and compared with source sentences about the same thing.
A gap of 10x or more counts as contradicting (shown as an "Amount mismatch" note); if any source agrees with the
claim's amount (within 3x), no amount refutation is made.
A sentence-initial "It"/"This process" is replaced by the paragraph's topic, the topic's own article is used as
the primary source, and when sources conflict a decisive primary article settles the claim.

For extraordinary death/disaster claims, recent entity coverage without event reporting yields `UNCONFIRMED`.
The overall verdict is `Mostly supported` (shown as "Likely real") when at least 60% of claims are `SUPPORTS`
and none is `REFUTES`; `Mostly refuted` ("Likely fake") when at least one claim is `REFUTES` and none is
`SUPPORTS`; `Mixed` ("Partly false") when both appear; and `Not enough evidence` ("Can't verify") otherwise.
`verdict_summary` (for example "4 of 5 claims supported, 1 without enough evidence") and `claim_counts` give the counts.
Results distinguish `evidence_status: none` (with `evidence_reason` set to `source_error` or `no_match`) from
`evidence_status: neutral`, where passages were found but did not support or refute the claim. Retrieval failures
are logged; neutral passages remain visible for inspection.

The existing RoBERTa probability/verdict fields remain in the stored result for compatibility. Style risk is only
computed and shown for inputs of at least 60 words, inside collapsed details labelled experimental and not a
factual verdict. Short inputs omit `style_risk`; the required legacy database probability field uses a neutral
`0.5` placeholder and `Not evaluated` verdict. For longer inputs the classifier follows the
[model card input format](https://huggingface.co/hamzab/roberta-fake-news-classification): `<title> ... <content> ... <end>`.
If no separate title is provided, the first sentence is used as the title when the input has multiple sentences;
a single-sentence input is supplied as content. The style score is not used to determine factual claims or the
overall verdict. Result JSON is extended without changing the database schema, so existing accounts and history remain available.

GDELT DOC API searches are free and require no key. GDELT's [API documentation](https://blog.gdeltproject.org/gdelt-doc-2-0-api-debuts/)
describes the rolling recent-news search and `timespan` filters. Its [terms of use](https://www.gdeltproject.org/about.html#termsofuse)
allow use without fee; redistribution requires citing and linking to GDELT. The UI attributes and links to GDELT
as well as the original article. Article content remains subject to each publisher's terms.

## Tests and evaluation
From `backend/`, run the mocked unit tests with `python -m pytest`. To download the models and run the real-pipeline
smoke test, use `RUN_REAL_MODELS=1 python -m pytest -k real_model_verification_smoke`. To run the pipeline against a
small stratified FEVER development sample (requires free internet access and model downloads), run `python evaluate.py`
or use `python evaluate.py --sample-size 15`. It prints accuracy and macro F1.

## Deploy (free, single container)
Push to GitHub, create a HuggingFace Space with the Docker SDK, add `DATABASE_URL` as a secret. The root `Dockerfile`
builds the React app and serves it from FastAPI, so cookies stay same-origin. Open the direct `*.hf.space` URL, not the
embedded page. Without `DATABASE_URL` accounts reset on restart.

## Schema (ready for multimodal)
`users` -> `checks` (input_type, verdict, probability, result JSONB) -> `check_inputs` (kind: text|image|pdf|url,
content, url, file_path, mime). Adding images/PDFs/links later means new `kind` values and new code, not a new schema.
