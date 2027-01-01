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

## News links
`POST /api/verify` accepts `{"url": "..."}` instead of `{"text": "..."}`. `backend/article.py` downloads the page and
extracts the headline, site, publication date and article text (with `trafilatura` when installed, otherwise a
built-in extractor). The headline plus article text then go through the normal claim checks, and the result gets a
`source` block with plain-English notes: satire site, fact-checking site, old article (over a year), missing date,
and whether the article's own text backs up its headline (NLI). Every link and redirect is checked first: only
http(s) on ports 80/443, and never private, local or cloud-metadata addresses. Sites that block automated readers or
need a login return a message asking the user to paste the text instead.

## Image checks (caption, text and photo)

The Verify page is one conversation: type a question or a claim, or paste a post or a news link. To check
an **image**, upload, drag in or paste a forwarded photo or a screenshot, and
add what the post says. Three things happen (`analyze_image` in `backend/main.py`):

1. **The words.** The caption and the text in the image, read with the free
   [Tesseract](https://github.com/tesseract-ocr/tesseract) OCR program (`backend/ocr.py`), are checked
   with the same pipeline as pasted text. Scraps read from signs in a photo are ignored when there is a caption.
2. **The photo.** It is looked up in our library of photos from fact-checkers' articles
   (`backend/photos.py`), also when it was cropped, shrunk, stamped, mirrored or put in a screenshot.
   A fact-check changes the answer only when it is about the same story as the words.
3. **Hidden data.** The browser reads the day the photo was taken and the program that saved it, before
   shrinking the photo. It is shown as a note only and left out of shared results. The location is never read.

**Photo library**
- Sources: the feeds of Alt News, BOOM, Factly, Newschecker, Vishvas News, Snopes and FactCheck.org,
  following each site's `robots.txt` with pauses between requests.
- It stores descriptions of small details (SIFT) with the article's link, title and date, never the pictures.
- The server updates it once a day in a separate process. By hand, from `backend/`: `python photos.py update`.
  The admin page (System) shows its size, the last update and what each site gave.
- Settings: `PHOTO_LIBRARY` (file, default `backend/.cache/photo-library.sqlite`), `PHOTO_LIBRARY_MAX`
  (photos kept, newest first, default 1500: up to about 0.4 GB of memory), `PHOTO_LIBRARY_HOURS` (default 24), `PHOTO_LIBRARY_UPDATE=0` (off).
- Trial result: about 83% of altered copies found (840 copies we made ourselves from 140 library photos),
  1 of 842 unrelated pictures wrongly matched. Real forwarded photos may do worse.

**Setup and limits**
- Install: `brew install tesseract` (Mac) or `apt-get install tesseract-ocr` (Linux; the Dockerfile does this);
  OpenCV and Pillow come with `requirements.txt`. `/api/health` reports `image_reading` and `photo_library`.
- PNG, JPEG, WebP or GIF, up to 5 MB (large photos are shrunk in the browser first).
- Privacy: the image is handled in memory and never written to disk.
- English only (`backend/language.py`). Text, captions and articles written mostly in another alphabet get a
  clear message and don't use up a free check. Pictures with other languages come out of Tesseract as nonsense,
  which is recognised and left out. Other languages typed in English letters are not recognised.
- Not yet: deciding whether the **picture itself** is real, edited or AI-generated. Not finding a photo
  in the library does not mean it is genuine, and the result says so.

## Chat (small language model on this computer)
The `/chat` page lets people ask in their own words. A small language model, Qwen3-4B (Apache 2.0), runs locally
through llama.cpp, so messages are not sent to any AI company.

- `backend/chat.py` turns a message into one checkable statement. Code checks the rewording: if names, numbers or "not"
  changed, the visitor's own words are used.
- **The verdict always comes from the evidence check**, never from the language model's memory. For an open question the model
  drafts an answer, which is shown only when the evidence supports it.
- The model then explains the result. An explanation with a number, name or verdict that isn't in the evidence is
  replaced by fixed wording.
- `backend/llm.py` starts `llama-server` on the first message, on a private port, and lets it sleep after 3 idle minutes
  to free memory. If the program or model is missing, the chat still works with fixed wording.

Setup: `brew install llama.cpp`, then put `Qwen3-4B-Q4_K_M.gguf` (2.5 GB, from the official `Qwen/Qwen3-4B-GGUF` page on
Hugging Face) in `backend/llm_models/`. Turn it off with `CHAT_LLM=0`.

## The judge

When the evidence checker can't tell, `backend/judge.py` reads the same Wikipedia passages once more with our own
fine-tuned model: the chat's Qwen3-4B plus a 132 MB add-on we trained (`backend/training/`). It answers true, false or
unknown, and only an answer with a chance of at least 0.7 is used. On 300 practice claims that were not in its training,
right answers rose from 115 to 153 and wrong ones from 11 to 15.

- It never answers from memory and never overrules the checker.
- It is not used for news links, breaking news, or answers the chat model drafted itself.
- Switch it on with `JUDGE_ADDON=llm_models/verify-ai-judge-2.gguf` in `backend/.env`. Without the file, or while the
  language model is busy, the answer stays "Can't tell".

## Admin page

`/admin` (also in the account menu) shows how the site is used and the answers people marked as wrong:

- **Overview**: checks per day (signed-in vs guest), failed checks, average time, answers shown,
  what people check (text, links, images), feedback and share counts, and system health
  (models, image reading, email, disk space, last backup). The counts come from the `check_events`
  table, which holds no text: only the kind of check, signed-in or guest, time taken and the answer.
- **Feedback inbox**: every 👎 with the text, our answer, the user's comment and the claim labels.
  Mark items as reviewed, or **Export as JSONL** to study mistakes or build training data.

- **Messages**: what people sent through the contact form (`/contact`), with mark-as-handled and
  a mailto link to reply. When email is set up, admins also get each message by email.
- **Users**: search accounts, see their check counts, **disable** (logs them out and blocks logging
  in) or **delete** (removes their checks, feedback and share links). Admin accounts and your own
  account can't be changed here.
- **Share links**: every public result link, with views; **Turn off** removes a link.
- **System**: health, models, disk, last backup, recent failed checks, and two switches that apply
  at once and survive restarts: **Live web search** and **Free guest checks**.

Who is an admin: accounts whose email is in `ADMIN_EMAILS` in `backend/.env` (comma separated).
Restart with `bash scripts/publish.sh` after changing it.

## Password reset emails

"Forgot password?" on the login page emails a one-time link that works for 30 minutes. Only a hash
of the link is stored, the link carries its secret after `#` (never sent to the server in page
requests), and using it logs the account out everywhere else.

To send the emails, add an SMTP account to `backend/.env` (see `.env.example`). With Gmail:
turn on 2-step verification, create an **app password**, then set `SMTP_HOST=smtp.gmail.com`,
`SMTP_PORT=587`, `SMTP_USER` and `SMTP_FROM` to the Gmail address and `SMTP_PASSWORD` to the app
password. Until then, reset links are written to `backend/logs/server.log` and the admin page says
email is off: pass the link to the user yourself.

## Result pages, re-checks and PDFs

Every saved check has its own page, `/check/<id>` (from History or the Dashboard). **Check again**
runs the same text, link or image text again and saves it as a new check, saying whether the answer
changed. **Download PDF** opens the browser's print dialog (choose "Save as PDF") with a separate A4
report, `frontend/src/Report.jsx` styled by `report.css`: the answer, each statement with its quote,
numbered sources and page numbers. Shared results and fresh results on Verify print the same report.
History loads older checks 50 at a time.

## Information pages

`/methodology` (how a claim is checked, sources, accuracy, limits), `/privacy`, `/terms` and `/contact`,
linked from the footer. Update their numbers and dates when the system changes
(`frontend/src/pages/Info.jsx`).

## Running the public site from this Mac
The Mac is the server: `scripts/serve-mac.sh` builds the React site and serves site + API from one backend on
`127.0.0.1:8080` (no auto-reload, secure HTTPS-only cookies, security headers, visitor addresses taken from the
tunnel). `scripts/install-mac-service.sh` makes it a background service that starts at login, restarts after a
crash and keeps the Mac awake on power (`--remove` uninstalls it). Log: `backend/logs/server.log`; status:
`curl -s http://127.0.0.1:8080/api/health`.

**Tailscale Funnel** publishes it at a stable HTTPS address without opening anything on the router: install
Tailscale, sign in, then `tailscale funnel --bg 8080`. Keep the Mac on power, awake and online while the site
should be reachable. For a paid server later, the `Dockerfile` builds the same app; build or copy the Wikipedia copy
on the server (`requirements-build.txt`, `python build_wikipedia_dump.py`) and mount it at `WIKIPEDIA_LOCAL_PATH`.

### Changing the site while it is live

The live site runs in production mode and serves a built copy, so editing files never changes
what visitors see until you publish.

1. Work on a branch: `git checkout -b ui/my-change`.
2. `scripts/dev.sh` starts the backend (port 8000) and the website (http://localhost:5173), both
   reloading as you edit, with their own test database `backend/dev.db` (the live `verify.db` is
   never used). The live site keeps running. Ctrl+C stops both. A second backend needs about 2 GB
   more memory.
3. Merge to `main`, then `scripts/publish.sh`: it checks that the website builds and the backend
   starts (if not, nothing is restarted), restarts the live site (about 10-30 s offline), waits
   until it is healthy and checks the public address.

Do not run `npm run build` by hand while the site is live: it replaces the copy visitors are served.

### Daily database backup

`scripts/backup-db.sh --install` backs up `backend/verify.db` (accounts, history, guest counts) every day at 03:00, or at the next wake if the Mac was asleep. Each copy is taken with SQLite's online backup (the site keeps running), integrity-checked, gzipped and kept for 14 days in `~/Backups/Verify-AI`. Run `scripts/backup-db.sh` for a backup now, `--remove` to stop the schedule.

To restore: stop the server, then `gunzip -c ~/Backups/Verify-AI/verify-<date>.db.gz > backend/verify.db`, and start it again.

### Uptime monitoring

The site runs on this Mac, so a free external monitor emails you when it can't be reached (lid
closed, battery empty, Wi-Fi down, or a macOS restart). Create a free UptimeRobot account and add
this monitor:

| Setting | Value |
|---|---|
| Type | HTTP(s) - Keyword |
| URL | `https://verify-ai.tail8d5a31.ts.net/api/health` |
| Keyword | `ok` |
| Interval | 5 minutes |

Crashes are already handled: launchd restarts the server, and `caffeinate` stops the Mac sleeping
while it is idle.

### User feedback and share links

Every result has "Was this answer right?" buttons and a share link (`/r/<token>`, with the answer
in the WhatsApp or Telegram preview). To see where answers go wrong:

```bash
cd backend && python ../scripts/feedback_report.py --days 7
```

Deleting a check or an account also deletes its share link and feedback.

## Private settings (API keys)
Copy `backend/.env.example` to `backend/.env` and fill in the keys you have (all optional and free):
`BRAVE_API_KEY` (Brave Search free plan), `FACTCHECK_KEY` (Google Fact Check Tools) and `WIKIPEDIA_CONTACT`.
The backend reads the file when it starts (restart it after a change); values set in the real environment win.
`.env` is in `.gitignore`: never commit it.

## News links: cross-check with other outlets
For a pasted link, the article's own site is never used as evidence. Its headline and first sentence are searched
on Google News, and other trusted outlets reporting the same story are listed. With a Brave key, the top trusted
articles about the story are also opened and searched for the sentence that matches the headline, so outlets that
word their headlines differently still count (the quote is shown). Two or more confirming outlets give "Likely
REAL"; satire sites answer "SATIRE: not real news"; fact-check sites answer with their own finding. Brave requests
are spaced about a second apart (free-plan rate) and paused for 5 minutes after HTTP 429.

An outlet counts as reporting the story when it is on the trusted list or on the wider `NEWSROOM_DOMAINS` list in
`backend/websearch.py`, and its report is within 45 days of the article's date. A fact-check never counts as a report.

**Fake websites.** Two checks don't need a list of bad sites:
- *Copycat sites* (for example a copy of a newspaper at another address) keep the real site's menus. A page with at
  least 10 links to a website of the same name at a different address gets "Likely FAKE: copycat website", unless
  the other website links back (then both belong to one organisation, like hackaday.com and hackaday.io).
- *Satire in small print.* If the page, or the site's own About or Disclaimer page, says its stories are satire or
  fictional, the answer is "SATIRE: not real news". This opens one extra page on sites we don't know.

**How good is it?** `backend/link_benchmark/` holds 208 labelled real and fake links and the script that scores them.
On the 105 links kept for the final measurement (26 December 2026), 69.5% of answers were right, none were wrong and
30.5% were "Can't tell" or "Disputed" (macro F1 0.803, 95% interval by website 0.709-0.884). For fakes that no
fact-checker has covered yet it is weaker: 10 of 22 right, 11 "Can't tell", 1 wrongly called real. Details and limits
are in [its README](backend/link_benchmark/README.md).

## Local Wikipedia copy (no rate limits)
Wikipedia's online API limits how many requests one server can send. `python build_wikipedia_dump.py` builds a
local, searchable copy of the complete English Wikipedia (about 6.8 million articles) from Wikimedia's official
dump (dumps.wikimedia.org, latest finished dump, e.g. 3 December 2026). It streams the ~27 GB of dump parts and
converts Wikipedia's markup to plain text on the fly (`mwparserfromhell`, see `requirements-build.txt`), so the
downloads are never stored; the result is about 15 GB in `backend/.cache/wikipedia-local/enwiki.sqlite` (SQLite
FTS5 with BM25, title weighted). It resumes at the next unfinished part; try it with `--parts 1 --limit-mb 20`.
Wikimedia publishes a new dump twice a month, so rebuilding every month or two keeps it current.
(`build_wikipedia_index.py` builds an older, incomplete copy from the Hugging Face `wikimedia/wikipedia` 2023 dump,
which lacks some very large articles.)

When the copy is complete, the checker searches it and reads article text from it (milliseconds, no network) and
only asks the online API for pages the copy lacks (newer articles, redirects such as "USA"). `WIKIPEDIA_ONLINE=0`
turns that fallback off; `WIKIPEDIA_LOCAL=0` ignores the copy; `python evaluate.py --offline` runs the evaluation
against the copy only, so results are reproducible. Delete the file to free the space.

A short, name-like search with no article of exactly that title (an article newer than the dump, or one the older Hugging Face copy lacks) is sent to the online API. Searches order their words rarest first and leave out words found in 200,000+ articles, which keeps every search to milliseconds.

## Second look (when the first passages settle nothing)

`detector._second_look` runs only for claims Wikipedia left undecided. It opens up to 5 better-fitting articles (titles
written in the claim, and the best-known "Name (film)" for an ambiguous name) and reads the 10 closest sentences of each,
one at a time. A sentence decides only when both NLI models agree; calling a claim false needs near-certainty. It never
runs for news links, breaking news, or facts that change ("current president"), and never overrides a fact-checker.

On 600 practice claims that nothing was tuned on (28 December 2026, local Wikipedia only), right answers rose from 66.8%
to 69.8% (26 gained, 8 lost, p = 0.003); answers given were right 81.9% of the time (82.8% before). It takes about 0.6
seconds. `SECOND_LOOK=0` turns it off. These are practice claims: the held-out score is measured once, at the end.

The subject's own article may call a claim false with a single shared word ("Born in New Orleans ..." for "Anne Rice was
born in Japan") when both models are at least 97% and 95% sure and no sentence leans the other way. On 1,200 further
practice claims (28 December 2026) this corrected 15 answers and lost 4 (p = 0.02); no true claim was called false.

### Facts with one answer, and comparisons (`backend/oneanswer.py`)

"Vincent van Gogh painted the Mona Lisa" cannot be settled on van Gogh's page: it never says what he did not paint. For
who painted / wrote / directed / discovered something, who won a dated tournament, who was first, and capital cities, the
article about the *other* thing is read. If it gives the answer to someone else, never credits the subject, and both models
read that sentence as a clear "no", the claim is false. "K2 is taller than Mount Everest" is settled by the ranks in the two
articles ("the second-highest mountain on Earth"), without a model. So is what orbits what ("Earth orbits the Sun").

A "yes" that only the Wikipedia model sees, and is not nearly certain about, no longer counts by itself.

Measured with Wikipedia alone on 60 everyday facts written before any answer was seen: 37 -> 45 right, 3 -> 1 wrong. On
1,200 unused FEVER claims, which rarely have this form: 806 -> 807 right. Switches: `one_answer`, `backed_support` and
`general_facts` in `FEATURES`. Known miss: "Bats are birds" (both models misread the
passage).

### Popular myths and odd headlines

Wikipedia's five "List of common misconceptions about ..." pages hold about 1,050 corrections. When a claim shares at least
60% of its words with one and both models are at least 95% sure it says "no", the claim is false. The lists never confirm a
claim, and a page *about* a myth ("Ten-percent-of-the-brain myth") does not either, because it quotes it. A headline no
longer confirms a general statement ("Sky turns green in South Dakota" for "The sky is green"), and a fact-checker's
headline never confirms a claim. On 35 unseen myths and facts with live search: 21 -> 25 right, 5 -> 2 wrong. Switch: `myths`.

### How many (`backend/counts.py`)

"India has 28 states", "Spiders have six legs", "Brazil has won the FIFA World Cup five times": the numbers given for the
same thing are read from the subject's own article and from articles such as "Moons of Mars" or "Human skeleton" ("23 pairs
of chromosomes" is 46). Both models must agree with the sentence. A "no" needs a different number and the claimed one
nowhere; a "yes" from a partial count ("the 48 contiguous states") is dropped when the articles say another number more
often. "About 6,650 km" is not denied by a figure within 10%.

Sizes ("K2 is 7,200 metres high") are read from the opening of the subject's article. For a "yes" the claim is asked with the
article's own figure ("Big Ben is 316 ft tall" for 96 metres), because the models cannot convert or round. A list of several
heights, a part ("2415 km of its total length are navigable") and heights reached by climbers prove nothing. On 28 sizes
written before any answer was seen (Wikipedia alone): 16 -> 20 right, 2 -> 0 wrong.

On 36 number facts written before any answer was seen (Wikipedia alone): 17 -> 28 right, 1 -> 2 wrong; one of the two wrong
ones was fixed afterwards. Switch: `counts`. Known miss: "Neptune has two moons".

## Live web evidence (third step)
Evidence is gathered in three steps: the local Wikipedia copy, then online Wikipedia, then `backend/websearch.py`:
live **Wikidata** facts (heads of government, capitals, populations, dates, positions held with start/end dates),
**Google News** RSS headlines and, with a free `BRAVE_API_KEY`, **Brave Search** web pages (read with the link
reader). The third step runs only when Wikipedia cannot decide, when its strong passages come from articles about
something else, or when the claim is about something that changes ("current", prime minister, population, years
from 2023 on). For those changing facts, decisive live sources outrank the Wikipedia copy. Only sites on a
trusted list (news agencies, established newspapers, public broadcasters, government, science and fact-checking
sites) count as evidence, results are cached for 6 hours, and each source can fail without affecting the others.
`WEB_SEARCH=0` turns the step off; `evaluate.py --offline` always does. Headlines are short, so news evidence is
weaker than an article: it is shown with its outlet and link.

## Tests and evaluation
From `backend/`, run the mocked unit tests with `python -m pytest`. To download the models and run the real-pipeline
smoke test, use `RUN_REAL_MODELS=1 python -m pytest -k real_model_verification_smoke`.

`python evaluate.py` runs the evaluation and ablation study used for the research paper (free public data, downloaded
once into `backend/.cache/eval/`):

- **Datasets:** `fever` (FEVER dev, evidence retrieved live from Wikipedia), `fever-numeric` (FEVER claims containing a
  number) and `quantemp` (QuanTemp real-world numerical claims, scored against the dataset's own BM25 evidence so every
  system sees the same passages). Samples are stratified (equal claims per label) with a fixed seed.
- **Systems:** `style` (writing-style classifier baseline), `basic` (NLI with every improvement off), `full` (as
  deployed) and leave-one-out ablations such as `-amount_check`, `-direction_check`, `-max_evidence`,
  `-sentence_premise` and `-primary_override` (switches in `detector.FEATURES`).
- **Metrics:** accuracy, macro F1 with a 95% bootstrap interval, per-class precision/recall/F1, coverage (share of
  decisive answers), accuracy on those, seconds per claim, and QuanTemp macro F1 by claim category.
- **Output:** `eval_results/results.md` (tables), `results.json` and `predictions.csv` (for error analysis). A
  non-zero "source errors" count means Wikipedia rate-limited some requests; re-run (the cache fills) before reporting.

Quick run: `python evaluate.py --datasets quantemp --size 30 --systems full basic style`.

## Deploy (free, single container)
Push to GitHub, create a HuggingFace Space with the Docker SDK, add `DATABASE_URL` as a secret. The root `Dockerfile`
builds the React app and serves it from FastAPI, so cookies stay same-origin. Open the direct `*.hf.space` URL, not the
embedded page. Without `DATABASE_URL` accounts reset on restart.

## Schema (ready for multimodal)
`users` -> `checks` (input_type, verdict, probability, result JSONB) -> `check_inputs` (kind: text|image|pdf|url,
content, url, file_path, mime). Adding images/PDFs/links later means new `kind` values and new code, not a new schema.
