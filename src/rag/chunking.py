"""Two chunking strategies over data/processed/clean_pages.jsonl, compared in src/rag/eval_retrieval.py.

- "fixed":   windows of FIXED_WORDS words with FIXED_OVERLAP words of overlap.
- "section": split at the '## ' headings the ingestion step detected; sections shorter than
             MIN_SECTION_WORDS are merged into the next one, longer than MAX_SECTION_WORDS are windowed.

Chunks never cross a page boundary, so every chunk cites exactly one page. Each chunk carries its
document metadata (CorpusChunk), and `index_text` prefixes the title and section for retrieval.
"""

import csv
import json
import re
from collections.abc import Iterable
from pathlib import Path

from src.schemas.documents import CorpusChunk

REPO_ROOT = Path(__file__).resolve().parents[2]
PAGES_PATH = REPO_ROOT / "data" / "processed" / "clean_pages.jsonl"
MANIFEST_PATH = REPO_ROOT / "data" / "corpus_manifest.csv"

FIXED_WORDS, FIXED_OVERLAP = 200, 40
MIN_SECTION_WORDS, MAX_SECTION_WORDS = 80, 250
STRATEGIES = ("fixed", "section")
_HEADING = re.compile(r"(?m)^## +(.+)$")


def load_pages(path: Path = PAGES_PATH) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_manifest(path: Path = MANIFEST_PATH) -> dict[str, dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return {r["doc_id"]: r for r in csv.DictReader(f)}


def windows(words: list[str], size: int, overlap: int) -> Iterable[list[str]]:
    if len(words) <= size:
        yield words
        return
    step = size - overlap
    for start in range(0, len(words), step):
        yield words[start : start + size]
        if start + size >= len(words):
            break


def _page_sections(text: str, carried: str | None) -> list[tuple[str | None, str]]:
    """Split a page at headings. Text before the first heading keeps the section carried from the last page."""
    parts, last, section = [], 0, carried
    for m in _HEADING.finditer(text):
        if text[last : m.start()].strip():
            parts.append((section, text[last : m.start()].strip()))
        section, last = m.group(1).strip(), m.start()
    if text[last:].strip():
        parts.append((section, text[last:].strip()))
    return parts


def _merge_small(parts: list[tuple[str | None, str]]) -> list[tuple[str | None, str]]:
    merged: list[tuple[str | None, str]] = []
    pending: tuple[str | None, str] | None = None
    for section, body in parts:
        if pending:
            section, body = pending[0], pending[1] + "\n\n" + body
            pending = None
        if len(body.split()) < MIN_SECTION_WORDS:
            pending = (section, body)
        else:
            merged.append((section, body))
    if pending:
        if merged:
            merged[-1] = (merged[-1][0], merged[-1][1] + "\n\n" + pending[1])
        else:
            merged.append(pending)
    return merged


def chunk_pages(pages: list[dict], strategy: str, manifest: dict[str, dict] | None = None) -> list[CorpusChunk]:
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}")
    manifest = manifest if manifest is not None else load_manifest()
    chunks: list[CorpusChunk] = []
    carried: dict[str, str | None] = {}
    for page in sorted(pages, key=lambda p: (p["doc_id"], p["page_number"])):
        doc, pno, text = page["doc_id"], page["page_number"], page["clean_text"]
        if strategy == "fixed":
            heads = page.get("detected_headings") or []
            pieces = [
                (heads[0] if heads else carried.get(doc), " ".join(w))
                for w in windows(text.split(), FIXED_WORDS, FIXED_OVERLAP)
            ]
        else:
            pieces = []
            for section, body in _merge_small(_page_sections(text, carried.get(doc))):
                for w in windows(body.split(), MAX_SECTION_WORDS, FIXED_OVERLAP):
                    pieces.append((section, " ".join(w)))
        heads = page.get("detected_headings") or []
        if heads:
            carried[doc] = heads[-1]
        meta = manifest.get(doc, {})
        for n, (section, body) in enumerate(pieces, 1):
            chunks.append(
                CorpusChunk(
                    chunk_id=f"{doc}-p{pno}-{strategy[0]}{n}",
                    doc_id=doc,
                    text=body,
                    program_id=page.get("program_id"),
                    doc_type=page.get("doc_type"),
                    title=page.get("title"),
                    section=section,
                    page=pno,
                    page_label=page.get("source_page_label"),
                    cycle_status=page.get("cycle_status"),
                    deadline_date=page.get("deadline_date"),
                    publication_date=meta.get("publication_date"),
                    is_2026=page.get("is_2026"),
                )
            )
    return chunks


def index_text(chunk: CorpusChunk) -> str:
    """What the retrievers see: title and section first, then the chunk text."""
    head = " | ".join(x for x in (chunk.title, chunk.section) if x)
    return f"{head}\n{chunk.text}" if head else chunk.text
