# Retrieval results (21 December 2026)

Corpus: 23 documents, 221 pages, 12 programs. Embeddings: `BAAI/bge-small-en-v1.5`; reranker:
`ms-marco-MiniLM-L-6-v2` (both via fastembed, CPU). Queries: 140 synthetic applicant excerpts, each
linked to the page holding the rule it is about (see `src/rag/eval_retrieval.py`). A hit is any chunk
on that page. Raw numbers: `eval/results/retrieval_eval.json` and `retrieval_eval_rerank.json`.

## Applicant-excerpt queries

| Chunking | Program filter | Retriever | R@1 | R@5 | R@10 | MRR@10 |
|---|---|---|---|---|---|---|
| fixed (339 chunks) | yes | dense | 0.314 | 0.800 | 0.900 | 0.501 |
| fixed | yes | BM25 | 0.557 | 0.857 | 0.921 | 0.679 |
| fixed | yes | hybrid (RRF) | 0.486 | 0.871 | 0.929 | 0.648 |
| fixed | yes | hybrid + rerank | 0.471 | 0.893 | 0.943 | 0.639 |
| section (548 chunks) | yes | dense | 0.343 | 0.771 | 0.886 | 0.517 |
| section | yes | BM25 | 0.529 | 0.864 | 0.936 | 0.667 |
| section | yes | hybrid (RRF) | 0.493 | 0.857 | 0.907 | 0.649 |
| section | yes | hybrid + rerank | 0.529 | 0.843 | 0.943 | 0.654 |
| fixed | no | dense | 0.150 | 0.357 | 0.436 | 0.228 |
| fixed | no | BM25 | 0.307 | 0.543 | 0.643 | 0.407 |
| fixed | no | hybrid (RRF) | 0.207 | 0.521 | 0.664 | 0.337 |
| fixed | no | hybrid + rerank | 0.243 | 0.543 | 0.607 | 0.362 |
| section | no | dense | 0.179 | 0.336 | 0.393 | 0.243 |
| section | no | BM25 | 0.300 | 0.514 | 0.643 | 0.401 |
| section | no | hybrid (RRF) | 0.221 | 0.521 | 0.643 | 0.349 |
| section | no | hybrid + rerank | 0.279 | 0.493 | 0.636 | 0.373 |

With 140 queries, one query is 0.007, so differences under about 0.03 are within noise.

## What the numbers say

- **Hybrid beats plain dense retrieval** in every setting (with the filter, R@10 0.929 vs 0.900 on
  fixed chunks; without it, 0.664 vs 0.436). This is the comparison the brief asks for.
- **BM25 alone is strong on this corpus.** Scholarship calls are full of exact terms (IELTS 6.5,
  2,800 hours, programme names), and applicant excerpts repeat them. BM25 has the best R@1 in most
  settings; the small embedding model adds little on its own.
- **The program filter matters most.** Check mode knows the program and reaches R@10 0.92-0.94;
  recommend mode searches all 12 programs and falls to about 0.64. Recommend mode should therefore
  retrieve per candidate program (filtered), not over the whole corpus.
- **Reranking helps when filtered** (R@10 0.943 for both chunkings, the best in the table) and is mixed
  without the filter. It costs about 57 query-passage pairs per second on two CPU cores, so depth 20.
- **Chunking:** fixed and section chunks are close. Section chunks keep the heading for citations and,
  with rerank, give the best R@1 with the filter (0.529).

## Choice for the system

Section chunking, hybrid retrieval with the program filter, reranking the top 20. In recommend mode,
run one filtered search per candidate program. Reported in the write-up with the caveat on noise above.


# Per-program results on all 12 programs (24 December 2026)

Run: `python -m src.rag.eval_retrieval --retrievers bm25 dense hybrid hybrid+rerank --query-sets excerpt rule card new_programs`
(results in `eval/results/retrieval_eval.json`, every set also broken down per program). Corpus after adding the
Egypt Chevening page: 24 documents, 557 section chunks. (On 24 Dec its 3 news pages were left out, giving 554 chunks; the per-program floor test was re-run on 554 and still passes.) Dense uses the saved vectors (`src/rag/index.py`).

Two new query sets cover the 5 programs the fine-tune data does not:
- `card`: every program-card rule (79), searched exactly as the stored rule evidence is (context + rule text).
  Gold: the rule's own page plus any page with the same words.
- `new_programs`: 15 applicant-style questions written for MEXT, GKS, Fulbright master's, Türkiye and Italy
  (`eval/retrieval/new_program_queries.jsonl`), 3 per program, each aimed at one card rule.

Recall@10, section chunking:

| Retriever | excerpt, filtered | excerpt, unfiltered | card, unfiltered | new programs, filtered | new programs, unfiltered |
|---|---|---|---|---|---|
| bm25 | 0.936 | 0.643 | 1.000 | 0.800 | 0.600 |
| dense | 0.879 | 0.393 | 0.759 | 0.867 | 0.867 |
| hybrid | 0.907 | 0.650 | 0.861 | 0.800 | 0.867 |
| hybrid+rerank | 0.943 | 0.629 | 0.987 | 1.000 | 0.933 |

Card rules per program with the chosen setup (hybrid + rerank), recall@10:

| Program | rules | filtered | unfiltered | unfiltered, dense only |
|---|---|---|---|---|
| chevening_fellowship | 5 | 1.00 | 1.00 | 0.60 |
| chevening_scholarship | 8 | 1.00 | 1.00 | 0.75 |
| daad | 4 | 1.00 | 1.00 | 0.50 |
| erasmus_mundus | 4 | 1.00 | 1.00 | 1.00 |
| france_eiffel | 3 | 1.00 | 1.00 | 0.33 |
| fulbright_egypt | 7 | 1.00 | 0.86 | 0.43 |
| fulbright_egypt_masters | 8 | 1.00 | 1.00 | 0.75 |
| gks_korea | 7 | 1.00 | 1.00 | 1.00 |
| invest_your_talent_italy | 6 | 1.00 | 1.00 | 0.83 |
| mext_japan | 12 | 1.00 | 1.00 | 0.75 |
| stipendium_hungaricum | 6 | 1.00 | 1.00 | 1.00 |
| turkiye_burslari | 9 | 1.00 | 1.00 | 0.89 |

What this shows:
- With the program filter, the chosen setup finds every card rule's own page in all 12 programs (79/79) and all
  15 new-program questions. The tests hold this: filtered = 1.00 and unfiltered >= 0.85 for every program
  (`tests/test_retrieval.py::test_every_program_is_found_with_the_chosen_setup`).
- Without the filter, applicant-style questions are much weaker (0.63 on the excerpt set). The system therefore
  always searches inside the programs in play: a selected grant searches its own documents, an open submission
  uses each program's stored rule evidence. Never search the whole corpus for an applicant question.
- Dense alone is uneven across programs (Eiffel 0.33, Fulbright faculty 0.43 unfiltered). Bigger programs have
  more chunks (Stipendium Hungaricum 154 sections, Türkiye 3), so an unfiltered search favours them; this is the
  bias the program filter removes.
- Türkiye has one page in the corpus, so its 1.00 says little: any search inside it returns that page.
- BM25 alone scores highest on the card and rule sets because those queries copy the documents' words; that is
  why the hybrid keeps BM25, and why the excerpt and new-program sets (other words) are the fairer measure.
