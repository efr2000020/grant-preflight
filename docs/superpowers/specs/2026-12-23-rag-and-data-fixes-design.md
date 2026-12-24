# Data and RAG fixes: design

Date: 23 December 2026. Owner: Mahmoud (modules M1 retrieval, data, and the code between them).
Every finding below was measured or read in the repository on 23 December; nothing is assumed.

## Intent
Make the data and RAG part ready for the agents and the live demo: one correct, fast retrieval call for
both form types, complete evidence for the rules, a form-to-text step for the tuned checker, and a
recommender whose ranking is explainable and not biased by our own modelling choices.

## Findings this design rests on
| # | Finding | Evidence |
|---|---|---|
| F1 | No single retrieval call: the chosen setup (section chunks, hybrid, program filter, rerank top 20, injection screen, citations) has to be assembled by hand | `src/rag/` exposes parts only; assembling it by hand failed once in this session |
| F2 | Every start embeds all 548 chunks: about 190 to 211 s on this 2-core machine; saved vectors load in under 1 ms | timed 23 Dec |
| F3 | Each live query costs about 1 s, 0.9 s of it the reranker; check-one needs 0 to 7 judgement rules, open submission up to 15 (TC-17) | timed and counted 23 Dec |
| F4 | Retrieval was never evaluated on the 5 programs added on 21 Dec: gold queries come from `rules.jsonl`, which covers the original 7 | `eval_retrieval.py` lines 27-28; per-program counts |
| F5 | On the 79 card quotes (all 12 programs), hybrid + rerank filtered to the program finds the rule's own page 79/79; unfiltered dense falls to 0.33-0.43 for the smallest programs (Eiffel 26 chunks, Fulbright faculty 5) against 1.00 for large ones; unfiltered hybrid + rerank is 0.975 overall, 0.86 Fulbright faculty, 0.88 Chevening | measured 23 Dec |
| F6 | 3 judgement rules point to a list instead of containing it: Chevening "eligible country" (list not in corpus), GKS "designated countries" (list is in `GKS_U_GUIDELINES_2027` p. 4, Egypt 3 places), Eiffel "seven thematic areas" (listed in `FRANCE_EIFFEL_2027` p. 2) | corpus search 23 Dec; official Chevening Egypt page exists (`chevening.org/scholarship/egypt/`) |
| F7 | The tuned checker was trained on short, rule-focused excerpts: median 30 words, max 78 | `data/finetune/splits/train.jsonl` |
| F8 | The ranking ignores the field of study, breaks ties by program name, scores programs with no code-checkable rule lower (0.25 vs 0.40), and uses hand-set weights | `src/programs/recommend.py`; Civil engineering vs Fine arts gave the same ranking |
| F9 | Only Mahmoud's code uses `RecommendationItem` / `RecommendationResult` | grep 23 Dec |

## Goals
- One retrieval call for the agents, both form types, with injection screen and citations built in.
- Start-up in seconds (saved embeddings) and no live search for rule evidence (looked up when the corpus is built).
- Retrieval measured on all 12 programs, per program, including applicant-style questions for the 5 new ones.
- Every judgement rule has a written, tested reason for needing the model; rules whose information is in the
  corpus become exact rules.
- A form-to-text step that produces excerpts like the training data, and a label mapping.
- A recommender that groups programs, uses the field of study with a citation, does not reward code-checkable
  programs, shows ties honestly, and passes fairness tests.

## Non-goals
- Building the agents, tools, judge, observability or the demo app (other modules).
- Training data for the 5 new programs (module M2).
- Changing the funders' published eligibility rules: exclusions stay exactly as the documents state.

## Approaches considered (retrieval speed)
1. Save embeddings, search live: check-one up to about 7 s, open submission about 15 s of retrieval.
2. **Chosen (approved 23 Dec):** save embeddings and look up each rule's evidence when the corpus is built;
   only the Planner's own questions search live (about 1 s each).
3. Drop the reranker: 0.05 s per query, but recall on applicant questions falls from 0.943 to 0.907.

## Approaches considered (recommender)
1. Keep one blended score, with fixes.
2. **Chosen (approved 23 Dec):** groups ("You can apply now", "Check closer first", "Closed, opens on [date]"),
   ordered by fit within each group; plus the field-of-study, neutrality, tie and fairness fixes.

## Decisions (with reasons)
- Saved vectors and rule evidence are committed to the repo with a key (embedding model name and the sha256 of
  every indexed text, plus the card files), so a fresh clone and the demo machine start in seconds; any change
  to the corpus or cards makes the key stale, and the gate fails with the rebuild command. (Mahmoud's call)
- Unfiltered searches always rerank; searches filter by program whenever the program is known (F5).
- Judgement-rule reasons live in `data/program_cards/model_reasons.json`, not inside the approved cards, so the
  approved cards change only where a rule becomes exact (Chevening, GKS), and those two cards are re-approved.
- Field-of-study data lives in `data/program_fields.json` with verbatim quotes and pages, reviewed and approved
  like the cards; a program whose documents do not state fields is "not stated" and is never moved down for it.
- The field of study never excludes a program; it only orders within a group and adds a cited note.
- The excerpt for the tuned checker contains only the form fields relevant to the rule's category and stays
  within the training length (at most 78 words).

## Constraints
- Commits as mahmoudeldin41-sudo, no co-author, branch `feat/schemas-baseline` only.
- Shared contracts (`src/schemas/`) change through the team review the module table requires.
- Every fix: failing test first, root cause named, full suite green, numbers before and after.

## Needs from people
- Mahmoud: save the official Chevening Egypt page as a PDF (the shell cannot reach the site), review it, and
  re-approve the Chevening and GKS cards and the new field data.
- Amr: run the tuned checker on the exported excerpts (the weights are not reachable from this machine) so the
  form-to-text step is validated by the real model.
- Teammate with the form: push it, so its real output can be checked.
