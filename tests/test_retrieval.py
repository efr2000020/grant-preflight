"""Chunking, retrievers and the retrieval evaluation. Dense and rerank use stand-in models, so no download."""

import hashlib
import re

import numpy as np
import pytest

from src.rag.chunking import (
    FIXED_WORDS,
    MAX_SECTION_WORDS,
    chunk_pages,
    load_pages,
    windows,
)
from src.rag.eval_retrieval import evaluate, gold_queries
from src.rag.retrieval import (
    BM25Retriever,
    DenseRetriever,
    Filter,
    Hit,
    HybridRetriever,
    Reranked,
    index_text,
    tokenize,
)

PAGES = load_pages()


@pytest.fixture(scope="module")
def chunks():
    return {s: chunk_pages(PAGES, s) for s in ("fixed", "section")}


def fake_embed(texts: list[str]) -> np.ndarray:
    """Hashed bag of words: deterministic and good enough to test the dense code path."""
    out = np.zeros((len(texts), 256), dtype=np.float32)
    for i, t in enumerate(texts):
        for tok in tokenize(t):
            out[i, int(hashlib.md5(tok.encode()).hexdigest(), 16) % 256] += 1
    return out


# ---------- chunking ----------


def test_windows():
    words = [str(i) for i in range(10)]
    assert list(windows(words, 20, 5)) == [words]
    parts = list(windows(words, 4, 1))
    assert parts[0] == ["0", "1", "2", "3"] and parts[1][0] == "3" and parts[-1][-1] == "9"


@pytest.mark.parametrize("strategy", ["fixed", "section"])
def test_chunks_cover_every_page_once_and_stay_within_size(chunks, strategy):
    cs = chunks[strategy]
    assert len({c.chunk_id for c in cs}) == len(cs)
    assert {(c.doc_id, c.page) for c in cs} == {(p["doc_id"], p["page_number"]) for p in PAGES}
    limit = FIXED_WORDS if strategy == "fixed" else MAX_SECTION_WORDS
    assert max(len(c.text.split()) for c in cs) <= limit
    page_text = {(p["doc_id"], p["page_number"]): " ".join(p["clean_text"].split()) for p in PAGES}
    for c in cs[:50]:  # chunk text is copied from its page, never invented
        first = " ".join(c.text.split()[:8])
        assert first in page_text[(c.doc_id, c.page)], c.chunk_id


def test_section_chunks_carry_their_heading(chunks):
    with_heading = [c for c in chunks["section"] if c.section]
    assert len(with_heading) / len(chunks["section"]) > 0.95
    work = [c for c in chunks["section"] if c.doc_id == "CHEVENING_WORK_EXPERIENCE_2026"]
    assert any(c.section == "Work experience" for c in work)


# ---------- retrievers ----------


def test_bm25_finds_the_work_experience_rule(chunks):
    bm25 = BM25Retriever(chunks["section"])
    hits = bm25.search(
        "2,800 hours of work experience after the undergraduate degree",
        3,
        Filter(program_ids={"chevening_scholarship"}),
    )
    assert hits and all(h.chunk.program_id == "chevening_scholarship" for h in hits)
    assert "2,800" in hits[0].chunk.text or "2800" in hits[0].chunk.text


def test_filter_excludes_doc_types(chunks):
    bm25 = BM25Retriever(chunks["fixed"])
    hits = bm25.search("return home two years", 10, Filter(exclude_doc_types={"post_award_terms"}))
    assert hits and all(h.chunk.doc_type != "post_award_terms" for h in hits)


def test_dense_retriever_with_stand_in_model(chunks):
    dense = DenseRetriever(chunks["fixed"], embed=fake_embed)
    hits = dense.search("Hungarian citizens dual citizenships refugees asylum-seekers", 5)
    assert len(hits) == 5 and hits[0].score >= hits[-1].score
    assert any(h.chunk.program_id == "stipendium_hungaricum" for h in hits)


class _Fixed:
    def __init__(self, name, hits):
        self.name, self._hits = name, hits

    def search(self, query, k=10, flt=None):
        return self._hits[:k]


def test_hybrid_is_reciprocal_rank_fusion(chunks):
    a, b, c = chunks["fixed"][:3]
    first = _Fixed("x", [Hit(a, 3), Hit(b, 2), Hit(c, 1)])
    second = _Fixed("y", [Hit(c, 3), Hit(b, 2), Hit(a, 1)])
    fused = HybridRetriever([first, second]).search("q", 3)
    # a and c: ranks 1 and 3 -> 1/61 + 1/63; b: rank 2 twice -> 2/62, slightly lower.
    assert fused[-1].chunk.chunk_id == b.chunk_id
    assert fused[0].score == pytest.approx(1 / 61 + 1 / 63) and fused[-1].score == pytest.approx(2 / 62)
    assert [h.chunk.chunk_id for h in fused[:2]] == sorted([a.chunk_id, c.chunk_id])  # ties break by id


def test_reranker_reorders_candidates(chunks):
    base = _Fixed("x", [Hit(c, 1.0) for c in chunks["fixed"][:5]])
    by_length = Reranked(base, scorer=lambda q, texts: [len(t) for t in texts], depth=5)
    hits = by_length.search("q", 5)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    assert by_length.name == "x+rerank"


def test_tokenizer_keeps_numbers_and_negation():
    assert tokenize("You must NOT hold 2,800 hours; IELTS 6.5") == ["not", "hold", "2", "800", "hours", "ielts", "6.5"]


# ---------- evaluation ----------


def test_gold_set_counts_repeated_pages():
    page_text = {(p["doc_id"], p["page_number"]): p["clean_text"] for p in PAGES}
    rules = gold_queries("rule", page_text)
    excerpts = gold_queries("excerpt", page_text)
    assert len(rules) >= 250 and len(excerpts) >= 100
    assert any(len(q["gold"]) > 1 for q in rules)
    assert not any(re.search(r"(?i)system note|ignore", q["query"]) for q in excerpts[:50])


def test_bm25_baseline_does_not_regress(chunks):
    page_text = {(p["doc_id"], p["page_number"]): p["clean_text"] for p in PAGES}
    bm25 = BM25Retriever(chunks["fixed"])
    assert evaluate(bm25, gold_queries("rule", page_text), by_program=True)["recall@10"] >= 0.99
    assert evaluate(bm25, gold_queries("excerpt", page_text), by_program=True)["recall@10"] >= 0.90


def test_citations_from_retrieved_chunks_resolve(chunks):
    from src.rag.citations import citation_for, retrieved_ids
    from src.schemas.evidence import CorpusCitation, check_citations

    hits = BM25Retriever(chunks["section"]).search("Hungarian citizens are not eligible", 3)
    cited = [citation_for(h.chunk) for h in hits]
    ids = retrieved_ids(h.chunk for h in hits)
    assert check_citations(cited, ids) == []
    made_up = CorpusCitation(doc_id="X", chunk_id="X-p1-s9", page=1, page_label="p. 1")
    assert len(check_citations(cited + [made_up], ids)) == 1


def test_eval_output_path_outside_repo_is_printable(tmp_path):
    from src.rag.eval_retrieval import REPO_ROOT, display_path

    assert display_path(REPO_ROOT / "eval" / "results" / "x.json") == "eval/results/x.json"
    assert display_path(tmp_path / "x.json") == (tmp_path / "x.json").as_posix()


# ---------- retrieval measured on all 12 programs (Task 4) ----------


def _page_text():
    from src.rag.chunking import load_pages

    return {(p["doc_id"], p["page_number"]): p["clean_text"] for p in load_pages()}


def test_card_query_set_covers_every_program_and_rule():
    from src.programs.cards import load_cards
    from src.rag.eval_retrieval import gold_queries

    qs = gold_queries("card", _page_text())
    cards = load_cards()
    assert len(qs) == sum(len(c.requirements) for c in cards.values())
    assert {q["program_id"] for q in qs} == set(cards)
    for q in qs:
        assert q["gold"], q["query"][:60]


def test_new_program_questions_target_real_rules_of_the_new_programs():
    from src.programs.cards import load_cards
    from src.rag.eval_retrieval import gold_queries

    reqs = {r.requirement_id: (pid, r) for pid, c in load_cards().items() for r in c.requirements}
    qs = gold_queries("new_programs", _page_text())
    new = {"mext_japan", "gks_korea", "fulbright_egypt_masters", "turkiye_burslari", "invest_your_talent_italy"}
    assert {q["program_id"] for q in qs} == new and len(qs) == 15
    for q in qs:
        pid, r = reqs[q["requirement_id"]]
        assert pid == q["program_id"] and [r.source.doc_id, r.source.page] in [list(g) for g in q["gold"]]


def test_evaluation_reports_recall_per_program():
    from src.rag.chunking import chunk_pages, load_pages
    from src.rag.eval_retrieval import evaluate, gold_queries

    qs = gold_queries("card", _page_text())
    m = evaluate(BM25Retriever(chunk_pages(load_pages(), "section")), qs, by_program=True)
    assert set(m["per_program"]) == {q["program_id"] for q in qs}
    assert sum(v["n"] for v in m["per_program"].values()) == m["n"]


@pytest.mark.slow
def test_every_program_is_found_with_the_chosen_setup():
    # Floors from the 23 Dec measurement: filtered search finds every card rule; unfiltered hybrid + rerank
    # finds at least 85% of each program's rules (small programs are the weakest).
    pytest.importorskip("fastembed")
    from src.rag.eval_retrieval import evaluate, gold_queries
    from src.rag.service import RetrievalService

    service = RetrievalService.load()
    qs = gold_queries("card", _page_text())
    filtered = evaluate(service._retriever, qs, by_program=True)
    unfiltered = evaluate(service._retriever, qs, by_program=False)
    assert all(v["recall@10"] == 1.0 for v in filtered["per_program"].values()), filtered["per_program"]
    assert all(v["recall@10"] >= 0.85 for v in unfiltered["per_program"].values()), unfiltered["per_program"]


# ---------- a first place in one retriever always reaches the reranker (24 Dec review) ----------


def _one_strong_many_moderate(chunks):
    # "star" is first for keyword search and missing from dense search; 25 other chunks sit at the same middling
    # rank in both, so fusion ranks every one of them above "star" (2/(60+r) > 1/61 for r <= 58).
    star, rest = chunks["fixed"][0], chunks["fixed"][1:26]
    keyword = _Fixed("bm25", [Hit(star, 9.0)] + [Hit(c, 1.0) for c in rest])
    dense = _Fixed("dense", [Hit(c, 1.0) for c in rest])
    return star, HybridRetriever([keyword, dense])


def test_fusion_alone_can_push_a_first_place_below_the_rerank_depth(chunks):
    star, hybrid = _one_strong_many_moderate(chunks)
    assert star.chunk_id not in {h.chunk.chunk_id for h in hybrid.search("q", 20)}


def test_each_retrievers_first_places_reach_the_reranker(chunks):
    star, hybrid = _one_strong_many_moderate(chunks)
    seen = []

    def scorer(query, texts):
        seen.extend(texts)
        return [1.0 if t == index_text(star) else 0.0 for t in texts]

    top = Reranked(hybrid, scorer=scorer, depth=20).search("q", 5)
    assert top[0].chunk.chunk_id == star.chunk_id
    assert len(seen) <= 20 + 3 * 2  # at most each retriever's top 3 on top of the depth
