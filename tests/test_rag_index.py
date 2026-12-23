"""Saved embeddings (src/rag/index.py): reuse the vectors only when they match the corpus and the model exactly."""

import json

import numpy as np
import pytest

from src.rag.index import cache_status, load_index


class CountingEmbedder:
    """Deterministic stand-in for the embedding model; counts every text it embeds."""

    def __init__(self):
        self.docs = 0

    def __call__(self, texts):
        self.docs += len(texts)
        return np.array([[float((hash(t) >> s) % 97) + 1.0 for s in range(8)] for t in texts], dtype=np.float32)


PAGES = [
    {"doc_id": "DOC_A", "page_number": 1, "clean_text": "## Eligibility\n" + "applicants must hold a degree " * 30,
     "program_id": "prog_a", "doc_type": "call", "title": "A", "source_page_label": "p. 1"},
    {"doc_id": "DOC_B", "page_number": 1, "clean_text": "## Language\n" + "an English test is required " * 30,
     "program_id": "prog_b", "doc_type": "call", "title": "B", "source_page_label": "p. 1"},
]
MANIFEST = {"DOC_A": {"publication_date": "2026-01-01"}, "DOC_B": {"publication_date": "2026-01-01"}}


def build(tmp_path, pages=PAGES, model="model-x", emb=None):
    emb = emb or CountingEmbedder()
    idx = load_index("section", embedders=(emb, emb), model_name=model, pages=pages, manifest=MANIFEST,
                     cache_dir=tmp_path)
    return idx, emb


def test_cache_hit_embeds_nothing(tmp_path):
    first, emb1 = build(tmp_path)
    assert emb1.docs == len(first.chunks) > 0
    second, emb2 = build(tmp_path)
    assert emb2.docs == 0
    assert np.array_equal(first.vectors, second.vectors)
    assert [c.chunk_id for c in first.chunks] == [c.chunk_id for c in second.chunks]


def test_changed_text_is_stale_and_rebuilt(tmp_path):
    build(tmp_path)
    changed = [dict(PAGES[0], clean_text=PAGES[0]["clean_text"] + " one more sentence."), PAGES[1]]
    assert cache_status("section", model_name="model-x", pages=changed, manifest=MANIFEST, cache_dir=tmp_path) == "stale"
    _, emb = build(tmp_path, pages=changed)
    assert emb.docs > 0


def test_other_model_is_stale_and_rebuilt(tmp_path):
    build(tmp_path)
    assert cache_status("section", model_name="model-y", pages=PAGES, manifest=MANIFEST, cache_dir=tmp_path) != "current"
    _, emb = build(tmp_path, model="model-y")
    assert emb.docs > 0


def test_missing_cache_is_reported(tmp_path):
    assert cache_status("section", model_name="model-x", pages=PAGES, manifest=MANIFEST, cache_dir=tmp_path) == "missing"


@pytest.mark.parametrize("damage", ["truncate_vectors", "bad_json"])
def test_damaged_cache_rebuilds(tmp_path, damage):
    idx, _ = build(tmp_path)
    npy, meta = sorted(tmp_path.glob("*.npy"))[0], sorted(tmp_path.glob("*.json"))[0]
    if damage == "truncate_vectors":
        npy.write_bytes(npy.read_bytes()[:40])
    else:
        meta.write_text("{not json", encoding="utf-8")
    assert cache_status("section", model_name="model-x", pages=PAGES, manifest=MANIFEST, cache_dir=tmp_path) != "current"
    again, emb = build(tmp_path)
    assert emb.docs == len(idx.chunks)
    assert json.loads(meta.read_text(encoding="utf-8"))["key"] == again.key


def test_dense_retriever_with_saved_vectors_matches_embedding(tmp_path):
    from src.rag.retrieval import DenseRetriever

    idx, emb = build(tmp_path)
    fresh = DenseRetriever(idx.chunks, emb, emb)
    saved = DenseRetriever(idx.chunks, None, emb, vectors=idx.vectors)
    q = "English test"
    assert [h.chunk.chunk_id for h in fresh.search(q, 5)] == [h.chunk.chunk_id for h in saved.search(q, 5)]
    with pytest.raises(ValueError, match="vectors for"):
        DenseRetriever(idx.chunks, None, emb, vectors=idx.vectors[:1])
