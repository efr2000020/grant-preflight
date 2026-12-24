"""The retrieval index: chunks plus their embeddings, saved to disk so a start takes seconds, not minutes.

Embedding all 548 section chunks takes about 190-211 s on a 2-core machine (measured 23 Dec 2026); loading the
saved vectors takes under a millisecond. The saved vectors are used only when their key matches: the key is a
sha256 over the embedding model name, the chunking strategy, and every chunk's id and indexed text, so a changed
page, a changed chunker or another model always triggers a rebuild.

    python -m src.rag.index --build     # rebuild the saved index (and the rule evidence, see build_rule_evidence)
    python -m src.rag.index --check     # report whether the saved files match the corpus and cards
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.rag.chunking import chunk_pages, index_text, load_manifest, load_pages
from src.rag.retrieval import DEFAULT_EMBED_MODEL
from src.schemas.documents import CorpusChunk

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "data" / "processed" / "index"
CARDS_DIR = REPO_ROOT / "data" / "program_cards"
EVIDENCE_PATH = CACHE_DIR / "rule_evidence.json"
EVIDENCE_K = 5

Embedder = Callable[[list[str]], np.ndarray]


@dataclass
class RetrievalIndex:
    strategy: str
    model_name: str
    chunks: list[CorpusChunk]
    vectors: np.ndarray  # float32, one row per chunk, in chunk order
    key: str


def index_key(chunks: list[CorpusChunk], model_name: str, strategy: str) -> str:
    h = hashlib.sha256(f"{model_name}\n{strategy}\n".encode())
    for c in chunks:
        h.update(f"{c.chunk_id}\t{index_text(c)}\n".encode())
    return h.hexdigest()


def _paths(cache_dir: Path, strategy: str, model_name: str) -> tuple[Path, Path]:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", model_name.split("/")[-1])
    return cache_dir / f"{strategy}_{slug}.npy", cache_dir / f"{strategy}_{slug}.json"


def _read_saved(npy: Path, meta: Path, key: str, n: int) -> np.ndarray | None:
    """The saved vectors if they exist, parse, and match the key and chunk count; otherwise None."""
    try:
        info = json.loads(meta.read_text(encoding="utf-8"))
        if info.get("key") != key or info.get("n") != n:
            return None
        vectors = np.load(npy, allow_pickle=False)
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    if vectors.ndim != 2 or vectors.shape[0] != n or not np.isfinite(vectors).all():
        return None
    return vectors.astype(np.float32, copy=False)


def _atomic_write(path: Path, write: Callable[[str], None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=path.suffix)
    os.close(fd)
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _save_npy(path: str, vectors: np.ndarray) -> None:
    with open(path, "wb") as f:  # a file object keeps numpy from appending ".npy" to the temporary name
        np.save(f, vectors, allow_pickle=False)


def _chunks(strategy: str, pages: list[dict] | None, manifest: dict | None) -> list[CorpusChunk]:
    pages = pages if pages is not None else load_pages()
    manifest = manifest if manifest is not None else load_manifest()
    return chunk_pages(pages, strategy, manifest)


def cache_status(
    strategy: str = "section",
    model_name: str = DEFAULT_EMBED_MODEL,
    pages: list[dict] | None = None,
    manifest: dict | None = None,
    cache_dir: Path = CACHE_DIR,
) -> str:
    """'current', 'stale' (saved for other text or another model, or damaged) or 'missing'."""
    chunks = _chunks(strategy, pages, manifest)
    npy, meta = _paths(Path(cache_dir), strategy, model_name)
    if not npy.exists() and not meta.exists():
        return "missing"
    key = index_key(chunks, model_name, strategy)
    return "current" if _read_saved(npy, meta, key, len(chunks)) is not None else "stale"


def load_index(
    strategy: str = "section",
    rebuild: bool = False,
    embedders: tuple[Embedder, Embedder] | None = None,
    model_name: str = DEFAULT_EMBED_MODEL,
    pages: list[dict] | None = None,
    manifest: dict | None = None,
    cache_dir: Path = CACHE_DIR,
) -> RetrievalIndex:
    """Chunks and their vectors: from the saved files when they match, otherwise embedded and saved."""
    chunks = _chunks(strategy, pages, manifest)
    key = index_key(chunks, model_name, strategy)
    npy, meta = _paths(Path(cache_dir), strategy, model_name)
    vectors = None if rebuild else _read_saved(npy, meta, key, len(chunks))
    if vectors is None:
        if embedders is None:
            from src.rag.retrieval import default_embedders

            embedders = default_embedders(model_name)
        vectors = np.asarray(embedders[0]([index_text(c) for c in chunks]), dtype=np.float32)
        _atomic_write(npy, lambda p: _save_npy(p, vectors))
        info = {"key": key, "n": len(chunks), "dim": int(vectors.shape[1]), "model": model_name, "strategy": strategy,
                "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        _atomic_write(meta, lambda p: Path(p).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8"))
    return RetrievalIndex(strategy=strategy, model_name=model_name, chunks=chunks, vectors=vectors, key=key)


def cards_key(cards_dir: Path = CARDS_DIR) -> str:
    h = hashlib.sha256()
    for f in sorted(Path(cards_dir).glob("*.json")):
        h.update(f.name.encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()


def _evidence_key(index_key_: str, cards_key_: str) -> str:
    from src.rag import retrieval
    from src.rag.service import RERANK_DEPTH

    # Every setting that changes which pages a rule gets, so a change makes the stored evidence stale.
    settings = f"k={EVIDENCE_K}|depth={RERANK_DEPTH}|keep_top={retrieval.KEEP_TOP}|rrf={retrieval.RRF_K}"
    return hashlib.sha256(f"{index_key_}|{cards_key_}|{settings}".encode()).hexdigest()


def load_rule_evidence(path: Path = EVIDENCE_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def evidence_status(cards_dir: Path = CARDS_DIR, path: Path = EVIDENCE_PATH,
                    model_name: str = DEFAULT_EMBED_MODEL) -> str:
    """'current', 'stale' (the corpus, the cards or the settings changed) or 'missing'."""
    if not Path(path).exists():
        return "missing"
    try:
        stored = load_rule_evidence(path)["key"]
    except (OSError, ValueError, KeyError):
        return "stale"
    current = _evidence_key(index_key(_chunks("section", None, None), model_name, "section"), cards_key(cards_dir))
    return "current" if stored == current else "stale"


def rule_query(requirement) -> str:
    """The search text for a requirement: its context line, then its text. A list item such as "Applicants applying
    for bachelor's ... in the same application round," means nothing without "Applications will not be considered
    in the following cases:"; searched alone it matched the other Stipendium call's title instead of its own page."""
    return f"{requirement.context} {requirement.text}" if requirement.context else requirement.text


def build_rule_evidence(service=None, path: Path = EVIDENCE_PATH) -> dict:
    """Search every card requirement's text within its program once, and store the top results.

    Fails if a requirement's own source page is not among its results: the evidence must contain the rule itself.
    """
    from src.programs.cards import load_cards
    from src.rag.service import RetrievalService

    service = service or RetrievalService.load()
    rules, missing = {}, []
    for card in load_cards().values():
        for r in card.requirements:
            results = service.search(rule_query(r), program_ids={card.program_id}, k=EVIDENCE_K)
            rules[r.requirement_id] = [
                {"chunk_id": x.chunk.chunk_id, "doc_id": x.citation.doc_id, "page": x.citation.page,
                 "page_label": x.citation.page_label, "score": round(x.score, 4)}
                for x in results
            ]
            if (r.source.doc_id, r.source.page) not in {(x.citation.doc_id, x.citation.page) for x in results}:
                missing.append(f"{r.requirement_id} ({r.source.doc_id} {r.source.page_label})")
    if missing:
        raise RuntimeError(f"own page not in the top {EVIDENCE_K} for: " + "; ".join(missing))
    data = {"key": _evidence_key(service.index.key, cards_key()), "k": EVIDENCE_K,
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "rules": rules}
    _atomic_write(Path(path), lambda p: Path(p).write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8"))
    return data


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--build", action="store_true", help="build what is missing or stale (reuses saved vectors)")
    group.add_argument("--rebuild", action="store_true", help="re-embed everything, then rebuild the rule evidence")
    group.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    if args.check:
        status, ev = cache_status(), evidence_status()
        print(f"saved index: {status} | rule evidence: {ev}")
        return 0 if status == ev == "current" else 1
    idx = load_index(rebuild=args.rebuild)
    print(f"saved index: {len(idx.chunks)} chunks, key {idx.key[:12]}")
    data = build_rule_evidence()
    print(f"rule evidence: {len(data['rules'])} requirements, top {data['k']} each")
    return 0


if __name__ == "__main__":
    sys.exit(main())
