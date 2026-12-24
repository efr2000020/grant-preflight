"""The one retrieval call the agents use.

    service = RetrievalService.load()          # saved index: about 0.2 s; models load once
    results = service.search("Do I need two years of work experience?", program_ids={"chevening_scholarship"})
    for r in results: r.chunk.text, r.citation, r.flagged

The setup is the one measured best in docs/retrieval_results.md: section chunks, BM25 + dense
(BAAI/bge-small-en-v1.5) fused by reciprocal rank fusion, cross-encoder rerank of the top 20 candidates plus each
retriever's own top 3 (so a first place in one retriever is never lost in fusion). Every
result passes the injection screen (src/safety/injection.py) and carries a page citation. Filter by program
whenever the program is known: unfiltered search finds small programs less often (measured 23 Dec 2026).

Questions must be in English: the corpus, the BM25 tokenizer and both models are English-only, and an Arabic
question returned the wrong pages with no warning (measured 23 Dec 2026). Such a question raises ValueError.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from src.rag.citations import citation_for
from src.rag.index import (
    EVIDENCE_PATH,
    RetrievalIndex,
    _evidence_key,
    cards_key,
    load_index,
    load_rule_evidence,
)
from src.rag.retrieval import (
    BM25Retriever,
    DenseRetriever,
    Filter,
    HybridRetriever,
    Reranked,
    cross_encoder_scorer,
    default_embedders,
    tokenize,
)
from src.safety.injection import screen_chunks
from src.schemas.documents import CorpusChunk
from src.schemas.evidence import CorpusCitation

RERANK_DEPTH = 20
_ARABIC = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")


@dataclass(frozen=True)
class Retrieved:
    chunk: CorpusChunk  # screened copy: instruction-like sentences removed, chunk id unchanged
    citation: CorpusCitation
    score: float
    flagged: list[str] = field(default_factory=list)  # injection-screen rules that removed text from this chunk


def retrieved_ids(results: Iterable[Retrieved]) -> set[str]:
    """The ids to pass to check_citations as the retrieved set."""
    return {r.chunk.chunk_id for r in results}


class RetrievalService:
    def __init__(
        self,
        index: RetrievalIndex,
        embed_query: Callable | None = None,
        scorer: Callable[[str, list[str]], list[float]] | None = None,
        rerank_depth: int = RERANK_DEPTH,
    ):
        if embed_query is None:
            embed_query = default_embedders(index.model_name)[1]
        self.index = index
        self.programs = {c.program_id for c in index.chunks if c.program_id}
        dense = DenseRetriever(index.chunks, None, embed_query, vectors=index.vectors)
        hybrid = HybridRetriever([BM25Retriever(index.chunks), dense])
        self._retriever = Reranked(hybrid, scorer or cross_encoder_scorer(), depth=rerank_depth)
        self._evidence: dict | None = None
        self.evidence_path = EVIDENCE_PATH

    @classmethod
    def load(cls) -> RetrievalService:
        return cls(load_index())

    def evidence_for(self, requirement_id: str) -> list[Retrieved]:
        """The stored evidence for one card requirement (python -m src.rag.index --build): no live search."""
        if self._evidence is None:
            stored = load_rule_evidence(self.evidence_path)
            expected = _evidence_key(self.index.key, cards_key())
            if stored.get("key") != expected:
                raise RuntimeError(
                    "The stored rule evidence was built for another corpus, card set or search setting. "
                    "Rebuild it: python -m src.rag.index --build"
                )
            self._evidence = stored["rules"]
        refs = self._evidence.get(requirement_id)
        if refs is None:
            raise ValueError(f"Unknown requirement id: {requirement_id}")
        by_id = {c.chunk_id: c for c in self.index.chunks}
        chunks = [by_id[r["chunk_id"]] for r in refs]
        clean, findings = screen_chunks(chunks)
        flagged: dict[str, list[str]] = {}
        for f in findings:
            flagged.setdefault(f.source, []).append(f.kind)
        return [Retrieved(chunk=c, citation=citation_for(c), score=r["score"],
                          flagged=sorted(set(flagged.get(c.chunk_id, [])))) for c, r in zip(clean, refs, strict=True)]

    def search(self, query: str, program_ids: set[str] | None = None, k: int = 5) -> list[Retrieved]:
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        if _ARABIC.search(query or ""):
            raise ValueError("Questions must be in English: the corpus and the retrieval models are English-only.")
        if not tokenize(query or ""):
            raise ValueError("The query is empty.")
        if program_ids is not None and not program_ids:
            raise ValueError("No programs given: pass None to search every program, or at least one program id.")
        unknown = set(program_ids or ()) - self.programs
        if unknown:
            raise ValueError(f"Unknown program id(s): {', '.join(sorted(unknown))}")
        flt = Filter(program_ids=set(program_ids)) if program_ids else None
        hits = self._retriever.search(query, k=k, flt=flt)
        clean, findings = screen_chunks([h.chunk for h in hits])
        by_chunk: dict[str, list[str]] = {}
        for f in findings:
            by_chunk.setdefault(f.source, []).append(f.kind)
        return [
            Retrieved(chunk=c, citation=citation_for(c), score=h.score,
                      flagged=sorted(set(by_chunk.get(c.chunk_id, []))))
            for c, h in zip(clean, hits, strict=True)
        ]
