# Data and RAG: hand-off for the agent layer

Owner of this part: Mahmoud (`feat/schemas-baseline`). This page is for whoever builds the agents on top.
Everything below runs on a laptop CPU with no API key.

## One-time setup

```bash
pip install -r requirements.txt
python -m src.verify_setup          # corpus gate, schemas, saved index and rule evidence
```

The retrieval index and the rule evidence are committed (`data/processed/index/`), so nothing is embedded at
start-up. If you change a PDF, a card or the chunking, rebuild them:

```bash
python -m src.rag.index --check     # current / stale / missing
python -m src.rag.index --build     # reuses saved vectors when the chunks are unchanged (5-6 min otherwise)
```

After any change to a PDF, `data/excluded_pages.json`, a program card or the search settings, run
`python -m src.rag.ingest_pipeline` (the corpus gate) and then `python -m src.rag.index --build`. The agents will
not run on outdated evidence: `evidence_for` raises an error naming that command instead of returning old pages.
If only the saved vectors are outdated, the first search rebuilds them itself, which takes 3-5 minutes.

## What the agents call

| Step | Call | Returns | Time (measured, CPU) |
|---|---|---|---|
| Read the form | `run_preflight(form_json)` (`src/programs/preflight.py`) | refused (with reason), or the screened profile plus the exact-rule filter (selected grant) or the ordered list (open submission) | 26 ms for TC-17 including the steps below |
| Pick programs to check deeply | `top_for_deep_check(result.recommendation, n=6)` (`src/programs/recommend.py`) | program ids; a tie at the cut is kept whole | under 1 ms |
| Rules left for the model | `rules_for_model(profile, program_ids, service)` (`src/programs/model_rules.py`) | `ModelCheck(program_id, requirement, evidence)`; evidence was looked up in advance | 6 ms per rule's evidence |
| Text for the tuned checker | `applicant_excerpt(profile, requirement)` and `checker_user_message(requirement, excerpt)` (`src/programs/excerpt.py`) | the user turn, in the exact training format | under 1 ms |
| Map the checker's answer | `to_rule_outcome(label)` | met -> pass, not_met -> fail, needs_human_review -> unknown; anything else raises | |
| Free question about a program | `RetrievalService.load().search(question, program_ids=[...], k=5)` (`src/rag/service.py`) | `Retrieved(chunk, citation, score, flagged)`, screened for injected text and cited | load 0.7 s once; about 1-1.4 s per question (cross-encoder rerank) |

Both form types use the same pieces:

- **Selected grant** (`mode = check_one`): `run_preflight` -> `result.filter`; then
  `rules_for_model(profile, [result.filter.program_id], service)`.
- **Open submission** (`mode = recommend`): `run_preflight` -> `result.recommendation`; then
  `rules_for_model(profile, top_for_deep_check(result.recommendation), service)`.

Search: always pass the programs in play. An empty list is an error (it used to search every program); pass
`None` only for a deliberate whole-corpus search, which is much weaker for applicant questions. Questions must be
in English. The reranker sees the fused top 20 plus each retriever's own top 3, so an exact quote that keyword
search ranks first is never lost.

Every text value in the form (summaries, job titles, employers, institutions, fields) is screened for
instructions before it reaches any model; wrap what you put in a prompt with `wrap_untrusted` as well.

Rules: exact rules are decided in code and never sent to a model. Only judgement rules (`check_kind = model`)
go to the tuned checker, one rule at a time. Every citation passes `check_citations` (`src/schemas/evidence.py`).

## How the open-submission order works (no score)

1. Group from the application window: `open_now`, `dates_vary`, `next_window`.
2. Field of study, only where the program's documents list fields (`data/program_fields.json`): match, then
   neutral, then no match. Field data never excludes a program.
3. Preferred host countries, only if the applicant named some.

Equal programs share a rank (1, 1, 3, ...). Each item reports `rules_checked` of `rules_total`, so a reader can
see how much was checked in code. `tests/test_recommend_fairness.py` holds the counterfactual tests (field order,
free-text language, university name and applicant id do not change the result; renaming program ids does not
change the order).

## Data files

| File | What it is |
|---|---|
| `data/raw_calls/*.pdf`, `data/corpus_manifest.csv` | 24 official documents for 12 programs, with checksums |
| `data/processed/clean_pages.jsonl` | cleaned pages (226), the only text the system reads |
| `data/excluded_pages.json` | pages left out on purpose, each with a reason (3 news pages of the Egypt Chevening capture) |
| `data/program_cards/*.json` | one card per program: dates, levels and every rule quoted word for word with its page |
| `data/model_reasons.json` | why each of the 32 judgement rules needs the model |
| `data/program_fields.json` | fields of study per program, quoted (draft) |
| `data/processed/index/` | saved vectors (section and fixed chunking) and the rule evidence |
| `eval/checker_handoff/excerpts.jsonl` | 92 checker inputs from the 40 test cases, for the checker's owner |
| `eval/test_set/cases/TC-*.json` | the 40 end-to-end cases |
| `eval/retrieval/new_program_queries.jsonl` | 15 applicant questions for the 5 programs added on 21 Dec |

## Contract changes that need team review

- `RecommendationItem`: `fit_score` removed; `group`, `field_match`, `rules_checked`, `rules_total` added; ranks
  may be shared.
- `RequiredCitizenshipRule.list_complete` (default true). False means the corpus proves only part of the list, so
  a citizenship not listed is `unknown`, never `fail` (used by Chevening).

## Open items

- The GKS and Chevening cards and `data/program_fields.json` are drafts until Mahmoud approves them. While the
  cards are drafts their pages are not accepted as verified citations, so 11 test cases fail the citation test.
- The form from the UI teammate is not pushed yet; once it is, run its real output through `run_preflight` and
  the 40 cases and compare it with `schemas/json/ApplicantProfile.json`.
- The checker's real accuracy on `excerpts.jsonl` is not measured yet (no gold labels for these 92 inputs).
