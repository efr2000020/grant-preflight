# Data and RAG fixes: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make retrieval one fast, cited, fair call for both form types; complete the rule evidence; add the
form-to-text step for the tuned checker; make the recommender explainable and unbiased.

**Architecture:** A cached retrieval index (`src/rag/index.py`) feeds one service (`src/rag/service.py`) that the
agents call; rule evidence is computed with the index and stored. The programs layer gains the list of rules left
for the model, the excerpt builder for the tuned checker, and a grouped recommender. Data changes (two rules made
exact, judgement-rule reasons, field data) are reviewed by Mahmoud like the cards.

**Tech Stack:** Python 3.13, pydantic 2, numpy, rank-bm25, fastembed (bge-small-en-v1.5), cross-encoder
ms-marco-MiniLM-L-6-v2, PyMuPDF 1.28, pytest.

**Spec:** `docs/superpowers/specs/2026-12-23-rag-and-data-fixes-design.md`

## Global Constraints
- Commit as `mahmoudeldin41-sudo <mahmoud.eldin41@gmail.com>`, no co-author lines, branch `feat/schemas-baseline` only; fetch and fast-forward before every push.
- Every fix starts with a test that fails for the stated root cause; the full suite (`python3 -W error -m pytest -p no:cacheprovider -q`) passes after each task.
- Chosen retrieval setup: section chunks, BM25 + dense (`BAAI/bge-small-en-v1.5`) fused by RRF (k=60, depth 50), cross-encoder rerank of the top 20; filter by program whenever the program is known; always rerank unfiltered searches.
- Approved cards change only where a rule becomes exact (Chevening scholarship, GKS); Mahmoud re-approves them.
- Funders' exclusions are never changed; the field of study never excludes a program.
- Every number reported is measured before and after; none is estimated.

## Review Focus
- A cache built by another embedding model, or for a corpus that changed by one page, must be detected as stale, never used.
- An empty query, an unknown program id, or a query in Arabic must give a clear result (error or measured, documented behaviour), never a crash or silent empty list.
- A program with no stated fields, or an applicant with no target field, must not move down the ranking.
- Two programs with equal fit must show the same rank, and the order between them must not depend on their names.
- An excerpt for a rule whose form fields are empty must say the data is missing, not invent it.

---

### Task 1: Saved embeddings (cached index)
**Files:** Create `src/rag/index.py`; Modify `src/rag/retrieval.py` (`DenseRetriever` accepts precomputed vectors); Test `tests/test_rag_index.py`; Data `data/processed/index/section_bge-small-en-v1.5.npy` + `.json`
**Produces:** `load_index(strategy: str = "section", rebuild: bool = False, embedders=None) -> RetrievalIndex` (fields: `chunks`, `vectors`, `key`), `index_key(chunks, model_name) -> str` (sha256 over model name + every `index_text`), `RetrievalIndex.is_stale() -> bool`.
- [ ] Test `test_cache_hit_embeds_nothing`: build once with a counting fake embedder, load again → 0 document embeddings.
- [ ] Test `test_changed_text_or_model_is_stale`: one chunk's text changed, or another model name → `is_stale()` True and a rebuild happens.
- [ ] Test `test_corrupt_cache_rebuilds`: truncated `.npy` → rebuild, not a crash.
- [ ] Run: fail (module missing). Implement; vectors saved as float32 with the key in the `.json`.
- [ ] Measure start-up before (about 190-211 s) and after (target: under 5 s on this machine); record in `docs/retrieval_results.md`. Commit.

### Task 2: One retrieval call for the agents
**Files:** Create `src/rag/service.py`; Test `tests/test_rag_service.py`
**Consumes:** `load_index` (Task 1), `HybridRetriever`, `Reranked`, `Filter`, `screen_chunks`, `citation_for`.
**Produces:** `RetrievalService.load() -> RetrievalService`; `search(query: str, program_ids: set[str] | None = None, k: int = 5) -> list[Retrieved]` where `Retrieved` holds `chunk: CorpusChunk`, `citation: CorpusCitation`, `score: float`; `retrieved_ids(results) -> set[str]` for `check_citations`.
- [ ] Tests: results carry citations that pass `check_citations` with the returned ids; an injected chunk is screened (uses the RT-08 payload on a synthetic page); `program_ids` restricts results; empty query and unknown program raise `ValueError` naming the problem; unfiltered search reranks.
- [ ] Test `test_arabic_query_behaviour`: measure what an Arabic query returns; assert the documented behaviour (record the measured result first, then pin it).
- [ ] Implement; time one filtered and one unfiltered query (target: about 1 s, as measured). Commit.

### Task 3: Rule evidence looked up when the corpus is built
**Files:** Modify `src/rag/index.py` (`build_rule_evidence`), `src/verify_setup.py` (gate checks staleness); Data `data/processed/index/rule_evidence.json`; Test `tests/test_rag_index.py`
**Produces:** `rule_evidence() -> dict[str, list[EvidenceRef]]` keyed by requirement id (top 5 chunk ids, scores, citation); `RetrievalService.evidence_for(requirement_id: str) -> list[Retrieved]`.
- [ ] Tests: every requirement of every card has evidence; each requirement's own source page is in its evidence (report any miss by id; the build fails on a miss); stale when a card file or the index key changes; the gate fails with the rebuild command when stale.
- [ ] Implement; `python -m src.rag.index --build` writes both files. Measure: evidence lookup time per rule (target: no live search). Commit.

### Task 4: Retrieval measured on all 12 programs, per program
**Files:** Modify `src/rag/eval_retrieval.py` (query set `card`; applicant-style set `new_programs`; per-program output), `docs/retrieval_results.md`; Create `eval/retrieval/new_program_queries.jsonl` (hand-written, 3 per new program, each citing the card requirement it targets); Test `tests/test_retrieval.py`
- [ ] Tests (fast, BM25 + saved vectors): per-program recall@10 floors from the 23 Dec measurement: filtered hybrid + rerank = 1.00 on the card set for every program; unfiltered hybrid + rerank >= 0.85 for every program; the `new_programs` set reports every one of the 5 programs.
- [ ] Run the full evaluation; write the per-program table and the bias finding (F5) to `docs/retrieval_results.md`. Commit.

### Task 5: Judgement rules: reasons, and making two of them exact
**Files:** Create `data/program_cards/model_reasons.json`; Modify `data/program_cards/gks_korea.json`, `data/program_cards/chevening_scholarship.json` (after the PDF is added), `data/corpus_manifest.csv`; Test `tests/test_program_cards.py`
- [ ] Test `test_every_model_rule_has_a_reason`: each `check_kind == "model"` requirement has an entry with `reason` in {`hedged_wording`, `information_not_in_form`, `needs_interpretation`, `list_not_in_corpus`} and a one-line note; fails today (file missing).
- [ ] Test `test_no_list_rule_when_the_list_is_in_the_corpus`: a rule marked `list_not_in_corpus` must not have its list (Egypt) on any page of its program's documents.
- [ ] Write the 34 reasons from reading each rule against the corpus (no reason written without the page checked).
- [ ] GKS: change `gks_korea-designated-country` to `code`, `required_citizenship` EG, source `GKS_U_GUIDELINES_2027` p. 4 (verbatim quote from the quota table); set `review_status: draft`.
- [ ] Chevening (blocked on Mahmoud's PDF of `https://www.chevening.org/scholarship/egypt/`): add it to `data/raw_calls/`, `--fix --accept`, then make `chevening_scholarship-eligible-country` exact the same way; `review_status: draft`.
- [ ] Mahmoud re-approves both cards. Update `docs/program_card_review.md`. Commit.

### Task 6: Rules left for the model
**Files:** Create `src/programs/model_rules.py`; Test `tests/test_model_rules.py`
**Produces:** `rules_for_model(profile: ApplicantProfile, program_ids: list[str]) -> list[ModelCheck]` (`program_id`, `requirement`, `evidence: list[Retrieved]`), level-aware (`applies_to_levels`).
- [ ] Tests: counts on TC-01 and TC-17 recomputed from the cards after Task 5 (before Task 5: 1 and 15); a rule for another level is never included; order is stable.
- [ ] Implement. Commit.

### Task 7: Form to applicant text for the tuned checker
**Files:** Create `src/programs/excerpt.py`; Create `eval/checker_handoff/excerpts.jsonl` (export for Amr); Test `tests/test_excerpt.py`
**Produces:** `applicant_excerpt(profile: ApplicantProfile, requirement: Requirement) -> str`; `to_rule_outcome(label: str) -> Literal["pass","fail","unknown"]` (`met`→pass, `not_met`→fail, `needs_human_review`→unknown; anything else raises).
- [ ] Tests: starts with `Applicant <id>`; at most 78 words for every model rule in all 40 cases; only fields for the rule's category (a grade rule never mentions work); empty fields produce "not given on the form", never a value; only screened text is used; deterministic.
- [ ] Implement; export one line per (case, model rule) in the training chat format for Amr. Commit.

### Task 8: Recommender: groups, field of study, neutrality, ties, fairness
**Files:** Modify `src/programs/recommend.py`, `src/schemas/run.py` (`RecommendationItem.group`, shared rank for ties, `rules_checked`/`rules_total`), `schemas/json/*`; Create `data/program_fields.json` (verbatim quotes, pages, `review_status`); Tests `tests/test_filter.py`, `tests/test_recommend_fairness.py`, `tests/test_e2e_cases.py` (update TC-17 to TC-21 expectations by hand)
- [ ] Tests (each written to fail on today's code): Civil engineering vs Fine arts changes order only where a program's field data says so, with a cited reason; a program with no exact rule is not ranked below one with exact rules for that reason alone; equal fit gives equal rank and renaming program ids does not change the order; groups follow the window and filter outcome; counterfactuals (field order, free-text wording and language, university name, applicant id) leave the result unchanged; every `why` line has a source.
- [ ] Field data: read each program's documents for its fields; Eiffel's seven areas from `FRANCE_EIFFEL_2027` p. 2; programs that state nothing are `not_stated`. Mahmoud approves.
- [ ] Implement; `top_for_deep_check(result, n: int = 6) -> list[str]` returns the first 6 by group order, the rest stay listed. Measure model checks saved on TC-17 and TC-18. Commit; note the shared-contract change for team review.

### Task 9: Small open items
**Files:** Modify `src/rag/ingest_pipeline.py`, `src/safety/injection.py`; Tests `tests/test_corpus.py`, `tests/test_injection.py`
- [ ] `--accept` with a file name not on disk, or without `--fix`, reports an error (test first).
- [ ] Arabic override pattern needs a qualifier (all, previous, above); the descriptive sentence "تجاهل الشروط يؤدي إلى الرفض" is not flagged; RT-03 still caught; 0 false alarms on corpus and benign excerpts.
- [ ] Commit.

### Task 10: The teammate's form (blocked until pushed)
- [ ] Run its real output through `intake`, preflight and the 40 cases; report every field that differs from `schemas/json/ApplicantProfile.json`.

### Task 11: Close out
- [ ] Re-run the full suite on a fresh clone; re-run the red team; update the team doc and `docs/retrieval_results.md`; final whole-branch review; push.
