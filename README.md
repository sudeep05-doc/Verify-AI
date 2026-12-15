# FactChecker.ai (evidence-based text verification)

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
Wikipedia search/extract and recent-news search through the GDELT DOC API work without a key. The GDELT lookup
searches the prior week; each source request has a 5-second timeout and results are cached in memory (LRU).
Authenticated verification requests are limited to 6 per user per minute.

## Verification output
The API splits compound input into up to five atomic factual-looking claims. For each claim it builds a compact
entity/key-term Wikipedia query (not a whole-sentence query), fetches page introductions and section extracts,
splits them into sentences, and ranks the best three passages by keyword overlap. If that search finds no usable
passage, it retries with the entity-only query. Google Fact Check reviews are also retrieved when configured.
Each evidence passage is classified against its claim with
`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`. For extraordinary death/disaster claims, recent entity coverage
without event reporting yields `UNCONFIRMED` rather than a true/false-style stance. Claim stances are `SUPPORTS`,
`REFUTES`, `NOT ENOUGH INFO`, or `UNCONFIRMED`; claims without evidence are always `NOT ENOUGH INFO`. The overall
verdict is `Mostly supported`, `Mixed`,
`Mostly refuted`, or `Not enough evidence`.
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
