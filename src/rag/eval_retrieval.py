"""Compare chunking strategies and retrievers on a gold set built from the fine-tune data.

Gold set: every generated example links an applicant excerpt to a rule, and every rule records the
page it was copied from. Two query sets come out of that:
- "excerpt": one applicant excerpt per rule (labelled 'met', no injection text). This is the realistic
  task: find the rule an applicant's facts are about, worded the way an applicant writes.
- "rule": the rule's own text. A sanity check; any retriever should score near 100%.

A hit is any retrieved chunk on a gold page: the page the rule was copied from, plus any other page
that contains the same rule word for word (66 of the 281 rules repeat across the Stipendium
Hungaricum calls). Metrics: recall@1/3/5/10 and MRR@10, with and without
restricting the search to the rule's program (check mode knows the program; recommend mode does not).

    python -m src.rag.eval_retrieval                              # BM25 only, no downloads
    python -m src.rag.eval_retrieval --retrievers bm25 dense hybrid hybrid+rerank
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from src.rag.chunking import STRATEGIES, chunk_pages, load_pages
from src.rag.retrieval import BM25Retriever, DenseRetriever, Filter, HybridRetriever, Reranked

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = REPO_ROOT / "data" / "finetune" / "generated" / "examples_verified.jsonl"
RULES = REPO_ROOT / "data" / "finetune" / "generated" / "rules.jsonl"
KS = (1, 3, 5, 10)


def _jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _norm(text: str) -> str:
    return " ".join(text.split()).lower()


def gold_queries(kind: str, pages: dict[tuple[str, int], str]) -> list[dict]:
    """One query per rule whose page is still in the corpus. `pages` maps (doc_id, page) to its text."""
    rules = {r["rule_id"]: r for r in _jsonl(RULES)}
    normed = {k: _norm(t) for k, t in pages.items()}

    def gold(r: dict) -> list[tuple[str, int]]:
        needle = _norm(r["rule_text"])
        return sorted({(r["doc_id"], r["page"])} | {k for k, t in normed.items() if needle in t})

    out, seen = [], set()
    if kind == "rule":
        for r in rules.values():
            if (r["doc_id"], r["page"]) in pages:
                out.append({"query": r["rule_text"], "gold": gold(r), "program_id": r["program_id"]})
        return out
    for ex in sorted(_jsonl(EXAMPLES), key=lambda e: e["example_id"]):
        rid = ex["rule_id"]
        if rid in seen or ex["label"] != "met" or ex.get("injection") or rid not in rules:
            continue
        r = rules[rid]
        if (r["doc_id"], r["page"]) in pages:
            seen.add(rid)
            out.append({"query": ex["applicant_excerpt"], "gold": gold(r), "program_id": r["program_id"]})
    return out


def evaluate(retriever, queries: list[dict], by_program: bool) -> dict:
    recall, rr = Counter(), 0.0
    for q in queries:
        flt = Filter(program_ids={q["program_id"]}) if by_program else None
        hits = retriever.search(q["query"], max(KS), flt)
        gold = {tuple(g) for g in q["gold"]}
        ranks = [i for i, h in enumerate(hits, 1) if (h.chunk.doc_id, h.chunk.page) in gold]
        if ranks:
            rr += 1 / ranks[0]
            for k in KS:
                recall[k] += ranks[0] <= k
    n = len(queries)
    return {"n": n, **{f"recall@{k}": recall[k] / n for k in KS}, "mrr@10": rr / n}


def _scorer(cache: dict):
    if "scorer" not in cache:
        from src.rag.retrieval import cross_encoder_scorer

        cache["scorer"] = cross_encoder_scorer()
    return cache["scorer"]


def build(name: str, chunks, cache: dict):
    if name == "bm25":
        return BM25Retriever(chunks)
    if name == "dense":
        if "embedders" not in cache:
            from src.rag.retrieval import default_embedders

            cache["embedders"] = default_embedders()
        return DenseRetriever(chunks, *cache["embedders"])
    if name == "hybrid":
        return HybridRetriever([build("bm25", chunks, cache), build("dense", chunks, cache)])
    if name == "hybrid+rerank":
        return Reranked(build("hybrid", chunks, cache), _scorer(cache), depth=cache["rerank_depth"])
    if name == "bm25+rerank":
        return Reranked(build("bm25", chunks, cache), _scorer(cache), depth=cache["rerank_depth"])
    raise ValueError(f"unknown retriever {name!r}")


def display_path(path: Path) -> str:
    """Repo-relative when the file is inside the repo, absolute otherwise."""
    path = path.resolve()
    return path.relative_to(REPO_ROOT).as_posix() if path.is_relative_to(REPO_ROOT) else path.as_posix()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--retrievers", nargs="+", default=["bm25"], choices=["bm25", "dense", "hybrid", "bm25+rerank", "hybrid+rerank"]
    )
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "eval" / "results" / "retrieval_eval.json")
    ap.add_argument("--query-sets", nargs="+", default=["excerpt", "rule"], choices=["excerpt", "rule"])
    ap.add_argument("--rerank-depth", type=int, default=20, help="candidates the cross-encoder rescores per query")
    args = ap.parse_args(argv)
    args.out = args.out.resolve()

    pages = load_pages()
    page_text = {(p["doc_id"], p["page_number"]): p["clean_text"] for p in pages}
    query_sets = {kind: gold_queries(kind, page_text) for kind in args.query_sets}
    rows = []
    for strategy in STRATEGIES:
        chunks = chunk_pages(pages, strategy)
        cache: dict = {"rerank_depth": args.rerank_depth}
        for name in args.retrievers:
            retriever = build(name, chunks, cache)
            for kind, queries in query_sets.items():
                for by_program in (True, False):
                    m = evaluate(retriever, queries, by_program)
                    print(f"  done: {strategy} {name} {kind} filter={by_program}", flush=True)
                    rows.append(
                        {
                            "chunking": strategy,
                            "chunks": len(chunks),
                            "retriever": name,
                            "queries": kind,
                            "program_filter": by_program,
                            **m,
                        }
                    )

    head = "| Chunking | Chunks | Retriever | Queries | Program filter | n | R@1 | R@3 | R@5 | R@10 | MRR@10 |"
    print(head + "\n|" + "---|" * 11)
    for r in rows:
        print(
            f"| {r['chunking']} | {r['chunks']} | {r['retriever']} | {r['queries']} "
            f"| {'yes' if r['program_filter'] else 'no'} "
            f"| {r['n']} | {r['recall@1']:.3f} | {r['recall@3']:.3f} | {r['recall@5']:.3f} | {r['recall@10']:.3f} "
            f"| {r['mrr@10']:.3f} |"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"\nresults -> {display_path(args.out)}")


if __name__ == "__main__":
    main()
