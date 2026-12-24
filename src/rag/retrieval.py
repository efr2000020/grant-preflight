"""Retrievers over CorpusChunks: BM25, dense, hybrid (reciprocal rank fusion) and a reranking step.

Every retriever returns `Hit`s (chunk + score, best first) and accepts the same metadata filter,
so the agents can restrict a search to one program or document type. Dense embeddings and the
cross-encoder are passed in as functions. The defaults load the models lazily with fastembed (ONNX,
no PyTorch), or with sentence-transformers if fastembed is not installed; BM25 and the tests need
no model download.
"""

import os
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from rank_bm25 import BM25Okapi

from src.rag.chunking import index_text
from src.schemas.documents import CorpusChunk

DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # fastembed hosts the same model as Xenova/...
FASTEMBED_RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"


def _fastembed_available() -> bool:
    try:
        import fastembed  # noqa: F401
    except ImportError:
        return False
    # Plain HTTPS downloads from the Hub; the Xet transfer service is often blocked on locked-down networks.
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    return True


RRF_K = 60
KEEP_TOP = 3  # each retriever's first places always reach the reranker (see HybridRetriever.candidates)

_TOKEN = re.compile(r"[a-z0-9]+(?:[.'’][a-z0-9]+)*")
_STOP = frozenset(
    ["a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "in", "is", "it", "its", "of", "on", "or", "that", "the", "their", "this", "to", "was", "were", "will", "with", "you", "your", "must", "may", "can", "should", "not"]
) - {"not"}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


@dataclass(frozen=True)
class Hit:
    chunk: CorpusChunk
    score: float


@dataclass
class Filter:
    """Metadata filter; empty fields match everything."""

    program_ids: set[str] = field(default_factory=set)
    doc_types: set[str] = field(default_factory=set)
    exclude_doc_types: set[str] = field(default_factory=set)

    def __call__(self, c: CorpusChunk) -> bool:
        return (
            (not self.program_ids or c.program_id in self.program_ids)
            and (not self.doc_types or c.doc_type in self.doc_types)
            and c.doc_type not in self.exclude_doc_types
        )


def _top(chunks: Sequence[CorpusChunk], scores: np.ndarray, k: int, flt: Filter | None) -> list[Hit]:
    order = np.argsort(-scores, kind="stable")
    hits = []
    for i in order:
        if flt is None or flt(chunks[i]):
            hits.append(Hit(chunks[i], float(scores[i])))
            if len(hits) == k:
                break
    return hits


class BM25Retriever:
    name = "bm25"

    def __init__(self, chunks: Sequence[CorpusChunk]):
        self.chunks = list(chunks)
        docs = [tokenize(index_text(c)) for c in self.chunks]
        self._tokens = [set(d) for d in docs]
        self._bm25 = BM25Okapi(docs)

    def search(self, query: str, k: int = 10, flt: Filter | None = None) -> list[Hit]:
        tokens = tokenize(query)
        words = set(tokens)
        # Only chunks that share a word with the query: the rest are noise in the fusion. (A score > 0 test would
        # be wrong: BM25's IDF is 0 for a word in half the chunks, so a real match can score 0.)
        shares = [bool(words & t) for t in self._tokens]
        scores = np.asarray(self._bm25.get_scores(tokens), dtype=float) if words else np.zeros(len(self.chunks))
        scores = np.where(shares, scores, -np.inf)
        return [h for h in _top(self.chunks, scores, k, flt) if np.isfinite(h.score)]


def default_embedders(model_name: str = DEFAULT_EMBED_MODEL):
    """(embed documents, embed queries). bge models expect a search instruction on queries, which fastembed adds."""
    if _fastembed_available():
        from fastembed import TextEmbedding

        model = TextEmbedding(model_name)
        return (
            lambda texts: np.asarray(list(model.embed(texts))),
            lambda texts: np.asarray(list(model.query_embed(texts))),
        )
    embed = sentence_transformer_embedder(model_name)
    prefix = "Represent this sentence for searching relevant passages: " if "bge" in model_name else ""
    return embed, (lambda texts: embed([prefix + t for t in texts]))


def sentence_transformer_embedder(model_name: str = DEFAULT_EMBED_MODEL) -> Callable[[list[str]], np.ndarray]:
    from sentence_transformers import (
        SentenceTransformer,  # loaded only when dense retrieval is used
    )

    model = SentenceTransformer(model_name)

    def embed(texts: list[str]) -> np.ndarray:
        return np.asarray(model.encode(texts, normalize_embeddings=True, show_progress_bar=False))

    return embed


class DenseRetriever:
    name = "dense"

    def __init__(
        self,
        chunks: Sequence[CorpusChunk],
        embed: Callable[[list[str]], np.ndarray] | None = None,
        embed_query: Callable[[list[str]], np.ndarray] | None = None,
        vectors: np.ndarray | None = None,
    ):
        """`vectors`: precomputed document vectors in chunk order (src/rag/index.py); then nothing is embedded."""
        self.chunks = list(chunks)
        if embed is None and embed_query is None:
            embed, embed_query = default_embedders()
        self.embed = embed
        self.embed_query = embed_query or embed
        if vectors is not None:
            if len(vectors) != len(self.chunks):
                raise ValueError(f"{len(vectors)} vectors for {len(self.chunks)} chunks")
            self._matrix = self._normalise(vectors)
        else:
            self._matrix = self._normalise(self.embed([index_text(c) for c in self.chunks]))
        self._query_cache: dict[str, np.ndarray] = {}

    @staticmethod
    def _normalise(m: np.ndarray) -> np.ndarray:
        m = np.asarray(m, dtype=np.float32)
        norms = np.linalg.norm(m, axis=-1, keepdims=True)
        return m / np.where(norms == 0, 1, norms)

    def _query_vector(self, query: str) -> np.ndarray:
        # The same query is searched several times (filters, hybrid fusion); embed it once.
        if query not in self._query_cache:
            self._query_cache[query] = self._normalise(self.embed_query([query]))[0]
        return self._query_cache[query]

    def search(self, query: str, k: int = 10, flt: Filter | None = None) -> list[Hit]:
        q = self._query_vector(query)
        return _top(self.chunks, self._matrix @ q, k, flt)


class HybridRetriever:
    """Reciprocal rank fusion of several retrievers: score = sum over retrievers of 1 / (RRF_K + rank)."""

    name = "hybrid"

    def __init__(self, retrievers: Sequence, depth: int = 50):
        self.retrievers, self.depth = list(retrievers), depth

    def search(self, query: str, k: int = 10, flt: Filter | None = None) -> list[Hit]:
        fused: dict[str, float] = {}
        by_id: dict[str, CorpusChunk] = {}
        for r in self.retrievers:
            for rank, hit in enumerate(r.search(query, self.depth, flt), 1):
                fused[hit.chunk.chunk_id] = fused.get(hit.chunk.chunk_id, 0.0) + 1.0 / (RRF_K + rank)
                by_id[hit.chunk.chunk_id] = hit.chunk
        ranked = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return [Hit(by_id[cid], score) for cid, score in ranked]

    def candidates(self, query: str, k: int, flt: Filter | None = None, keep_top: int = KEEP_TOP) -> list[Hit]:
        """Fused top k, plus each retriever's own top `keep_top` if fusion left them out.

        Fusion rewards chunks that every retriever ranks moderately well, so a chunk ranked first by one retriever
        and missed by another can fall below k (measured: a word-for-word rule quote, BM25 rank 1, fused rank 21).
        The reranker then never sees it. Adding each retriever's first places keeps it in play; the reranker
        decides the order.
        """
        hits = self.search(query, k, flt)
        seen = {h.chunk.chunk_id for h in hits}
        for r in self.retrievers:
            for hit in r.search(query, keep_top, flt):
                if hit.chunk.chunk_id not in seen:
                    seen.add(hit.chunk.chunk_id)
                    hits.append(Hit(hit.chunk, 0.0))
        return hits


def cross_encoder_scorer(model_name: str = DEFAULT_RERANK_MODEL) -> Callable[[str, list[str]], list[float]]:
    if _fastembed_available():
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        reranker = TextCrossEncoder(FASTEMBED_RERANK_MODEL if model_name == DEFAULT_RERANK_MODEL else model_name)
        return lambda query, texts: [float(s) for s in reranker.rerank(query, texts)]
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(model_name)

    def score(query: str, texts: list[str]) -> list[float]:
        return [float(s) for s in model.predict([(query, t) for t in texts], show_progress_bar=False)]

    return score


class Reranked:
    """Take `depth` candidates from a first-stage retriever and reorder them with a cross-encoder."""

    def __init__(self, base, scorer: Callable[[str, list[str]], list[float]] | None = None, depth: int = 30):
        self.base, self.depth = base, depth
        self.scorer = scorer or cross_encoder_scorer()
        self.name = f"{base.name}+rerank"

    def search(self, query: str, k: int = 10, flt: Filter | None = None) -> list[Hit]:
        pool = getattr(self.base, "candidates", None)
        candidates = pool(query, self.depth, flt) if pool else self.base.search(query, self.depth, flt)
        if not candidates:
            return []
        scores = self.scorer(query, [index_text(h.chunk) for h in candidates])
        order = sorted(range(len(candidates)), key=lambda i: (-scores[i], i))[:k]
        return [Hit(candidates[i].chunk, float(scores[i])) for i in order]
