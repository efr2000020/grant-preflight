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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--build", action="store_true")
    group.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    if args.check:
        status = cache_status()
        print(f"saved index: {status}")
        return 0 if status == "current" else 1
    idx = load_index(rebuild=True)
    print(f"saved index: {len(idx.chunks)} chunks, key {idx.key[:12]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
