# Labelled test of real and fake news links

`links.csv` is a frozen, hand-reviewed list (collected 26 December 2026). It measures how often the link checker
gives the right answer, separately from FEVER and QuanTemp, which only contain claims.

| Group | Label | Where the label comes from |
|---|---|---|
| `fake_debunked` | fake | The exact article a [Lead Stories](https://leadstories.com) fact-check names as the source of a false story, including copycat sites that imitate real newspapers. The fact-check is in `why`. |
| `hoax_sites` | fake | Made-up stories written to look like news, from sites that call themselves satire in small print. Not on our satire list. |
| `satire_unlisted` | fake | Satire sites that are not on our satire list. |
| `satire_listed` | fake | Satire sites on our list. Recognised by their address, so results are also shown without them. |
| `real_listed` | real | News reports from outlets on our trusted list. |
| `real_unlisted` | real | News reports from established newsrooms that are not on our trusted list. |

**Rules.** English only. Opinion, analysis, reviews, lists and shopping pages were left out, as were stories whose
label was doubtful. A website is only ever in one half: `dev` is for finding and fixing problems, `test` is for one
final measurement.

    python link_benchmark/run.py run --split dev
    python link_benchmark/run.py run --split dev --undebunked   # fakes with all fact-checks hidden: brand-new fakes
    python link_benchmark/run.py report --split dev

**How the list was made.** Candidate links came from about 3,300 Lead Stories fact-checks (January 2025 to December
2026) and from the news feeds of the outlets and satire sites. `collect.py` opened each one, and the final links were
then chosen by hand. The small scripts that downloaded the feeds are not in this repository; the frozen list is what
makes a run repeatable. Eight fake pages are read from the Internet Archive (`saved` column) because the originals
are gone or have changed.

## Results (26 December 2026)

| | Links | Right | Wrong | Can't tell / disputed | Macro F1 (95% interval by link; by website) |
|---|---|---|---|---|---|
| `dev`, before the fixes | 103 | 35.9% | 1 | 63.1% | 0.523 (0.422-0.621; not computed) |
| `dev`, after the fixes | 103 | 68.9% | 0 | 31.1% | 0.798 (0.728-0.859; 0.687-0.878) |
| **`test`, measured once** | **105** | **69.5%** | **0** | **30.5%** | **0.803 (0.736-0.863; 0.709-0.884)** |
| `test` without satire sites on our list | 97 | 67.0% | 0 | 33.0% | 0.796 (0.721-0.857; 0.697-0.872) |

Quote the `test` rows: the fixes were made by looking at `dev`. The code was not changed between the last `dev` run and
the `test` run. The old code was not run on `test`, so before/after can only be compared on `dev`.

| `test` group | Right | Can't tell / disputed |
|---|---|---|
| `fake_debunked` | 15 of 22 | 7 |
| `hoax_sites` | 12 of 12 | 0 |
| `satire_unlisted` | 12 of 12 | 0 |
| `satire_listed` | 8 of 8 | 0 |
| `real_listed` | 18 of 25 | 7 |
| `real_unlisted` | 8 of 26 | 18 |

- All 73 definite answers were right. With 73 answers, the true share of wrong ones could still be up to about 5%.
- About half of the real stories (25 of 51) get "Can't tell". Most are local or exclusive reports for which the checker
  found no other outlet.
- **Brand-new fakes** (`--undebunked`, only the `fake_debunked` group): `test` 10 of 22 right, 11 "Can't tell" and
  **1 wrong**; `dev` 14 of 22 right, 8 "Can't tell". The wrong one attached an invented scene to a subject that trusted
  outlets were covering, so it was called "Likely REAL". With fact-checks visible the same link is "Disputed".
  The macro F1 the script prints for these runs means little, because every link in them is fake.

**Limits to state when quoting results**
- "Real" is judged by the newsroom, not by checking each story again.
- Only links that could be opened on the collection day are in the list. Websites that block automated readers are
  not, and fake pages are often taken down quickly.
- The checker searches live news, so answers change with time. Report the date of the run.
- "Can't tell" and "Disputed" are never counted as right.
- Some groups come from few websites (`hoax_sites` from 2 in each half), and links from one website are recognised or
  missed together. Quote the wider "by website" interval, not only the one by link.
- Lead Stories can also appear in the checker's own fact-check search. `--undebunked` removes that help.
- The list of newsrooms whose reports count as other coverage (`NEWSROOM_DOMAINS`) was written after the links were
  collected and includes some of the `real_unlisted` outlets. An outlet's own site never counts as coverage of its
  own story, but this group is not fully independent of the checker.
