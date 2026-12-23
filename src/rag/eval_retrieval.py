"""Compare chunking strategies and retrievers on a gold set built from the fine-tune data.

Gold set: every generated example links an applicant excerpt to a rule, and every rule records the
page it was copied from. Two query sets come out of that:
- "excerpt": one applicant excerpt per rule (labelled 'met', no injection text). This is the realistic
  task: find the rule an applicant's facts are about, worded the way an applicant writes.
- "rule": the rule's own text. A sanity check; any retriever should score near 100%.
These two cover only the 7 programs in the fine-tune data. Two more sets cover all 12 programs:
- "card": every program-card requirement, searched as context + text (exactly how the rule evidence is
  looked up, src/rag/index.py). Gold: the requirement's own page plus pages holding the same words.
- "new_programs": 15 hand-written applicant questions, 3 for each program added on 21 Dec 2026
  (eval/retrieval/new_program_queries.jsonl), each aimed at one card requirement.
Every result also reports recall@10 per program, so a program that retrieval serves badly is visible.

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
from src.rag.retrieval import (
    BM25Retriever,
    DenseRetriever,
    Filter,
    HybridRetriever,
    Reranked,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = REPO_ROOT / "data" / "finetune" / "generated" / "examples_verified.jsonl"
RULES = REPO_ROOT / "data" / "finetune" / "generated" / "rules.jsonl"
NEW_PROGRAM_QUERIES = REPO_ROOT / "eval" / "retrieval" / "new_program_queries.jsonl"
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

    if kind in ("card", "new_programs"):
        return _card_queries(kind, normed)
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


def _card_queries(kind: str, normed: dict[tuple[str, int], str]) -> list[dict]:
    from src.programs.cards import load_cards
    from src.rag.index import rule_query

    reqs = {r.requirement_id: (pid, r) for pid, c in load_cards().items() for r in c.requirements}

    def gold(r) -> list[tuple[str, int]]:
        needle = _norm(r.text)
        return sorted({(r.source.doc_id, r.source.page)} | {k for k, t in normed.items() if needle in t})

    if kind == "card":
        return [{"query": rule_query(r), "gold": gold(r), "program_id": pid, "requirement_id": rid}
                for rid, (pid, r) in reqs.items()]
    out = []
    for q in _jsonl(NEW_PROGRAM_QUERIES):
        pid, r = reqs[q["requirement_id"]]
        out.append({"query": q["query"], "gold": gold(r), "program_id": pid, "requirement_id": q["requirement_id"]})
    return out


def evaluate(retriever, queries: list[dict], by_program: bool) -> dict:
    recall, rr = Counter(), 0.0
    per_program: dict[str, list[int]] = {}
    for q in queries:
        flt = Filter(program_ids={q["program_id"]}) if by_program else None
        hits = retriever.search(q["query"], max(KS), flt)
        gold = {tuple(g) for g in q["gold"]}
        ranks = [i for i, h in enumerate(hits, 1) if (h.chunk.doc_id, h.chunk.page) in gold]
        if ranks:
            rr += 1 / ranks[0]
            for k in KS:
                recall[k] += ranks[0] <= k
        per_program.setdefault(q["program_id"], []).append(int(bool(ranks)))
    n = len(queries)
    return {"n": n, **{f"recall@{k}": recall[k] / n for k in KS}, "mrr@10": rr / n,
            "per_program": {p: {"n": len(v), "recall@10": sum(v) / len(v)} for p, v in sorted(per_program.items())}}


def _scorer(cache: dict):
    if "scorer" not in cache:
        from src.rag.retrieval import cross_encoder_scorer

        cache["scorer"] = cross_encoder_scorer()
    return cache["scorer"]


def build(name: str, chunks, cache: dict):
    if name == "bm25":
        return BM25Retriever(chunks)
    if name == "dense":
        # Saved vectors (src/rag/index.py) instead of re-embedding every chunk on every run.
        from src.rag.index import load_index
        from src.rag.retrieval import default_embedders

        index = load_index(cache["strategy"])
        if [c.chunk_id for c in index.chunks] != [c.chunk_id for c in chunks]:
            raise RuntimeError("saved index does not match the chunks; run python -m src.rag.index --build")
        if "embed_query" not in cache:
            cache["embed_query"] = default_embedders()[1]
        return DenseRetriever(chunks, None, cache["embed_query"], vectors=index.vectors)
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
    ap.add_argument("--query-sets", nargs="+", default=["excerpt", "rule"],
                    choices=["excerpt", "rule", "card", "new_programs"])
    ap.add_argument("--rerank-depth", type=int, default=20, help="candidates the cross-encoder rescores per query")
    args = ap.parse_args(argv)
    args.out = args.out.resolve()

    pages = load_pages()
    page_text = {(p["doc_id"], p["page_number"]): p["clean_text"] for p in pages}
    query_sets = {kind: gold_queries(kind, page_text) for kind in args.query_sets}
    rows = []
    for strategy in STRATEGIES:
        chunks = chunk_pages(pages, strategy)
        cache: dict = {"rerank_depth": args.rerank_depth, "strategy": strategy}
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
