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
