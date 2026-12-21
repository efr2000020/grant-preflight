"""Corpus and manifest checks. The ingestion gate test needs pymupdf and is skipped without it."""

import csv
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = REPO_ROOT / "data" / "corpus_manifest.csv"
PAGES = REPO_ROOT / "data" / "processed" / "clean_pages.jsonl"

AUDIENCES = {"students", "researchers", "faculty", "existing_holders", "post_award", "unknown"}
DATE_BASES = {"pdf_moddate", "printed_in_document", "printed_in_page", "webpage_capture", "auto_inferred"}


def manifest_rows() -> list[dict]:
    with MANIFEST.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_manifest_columns_and_values():
    rows = manifest_rows()
    ids = [r["doc_id"] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate doc_id"
    for r in rows:
        assert r["audience"] in AUDIENCES, r["doc_id"]
        assert r["date_basis"] in DATE_BASES, r["doc_id"]
        assert r["is_2026"] in {"true", "false"}, r["doc_id"]
        assert (REPO_ROOT / r["filename"]).exists(), r["filename"]
        assert r["source_url"].startswith("https://"), r["doc_id"]


def test_freshness_is_at_least_30_percent():
    rows = manifest_rows()
    assert sum(r["is_2026"] == "true" for r in rows) / len(rows) >= 0.30


def test_pages_belong_to_manifest_and_have_no_toc_lines():
    import re

    ids = {r["doc_id"] for r in manifest_rows()}
    toc = re.compile(r"\.{6,}\s*\d+\s*$", re.MULTILINE)
    with PAGES.open(encoding="utf-8") as f:
        pages = [json.loads(line) for line in f]
    assert pages
    for p in pages:
        assert p["doc_id"] in ids
        assert p["clean_text"].strip()
        assert not toc.search(p["clean_text"]), f"{p['doc_id']} p{p['page_number']} still has TOC lines"
    keys = [(p["doc_id"], p["page_number"]) for p in pages]
    assert len(keys) == len(set(keys)), "duplicate page"


def test_ingestion_manifest_columns_match_file():
    pytest.importorskip("pymupdf")
    from src.rag.ingest_pipeline import MANIFEST_COLS

    with MANIFEST.open(encoding="utf-8", newline="") as f:
        assert next(csv.reader(f)) == MANIFEST_COLS


def test_strip_toc_lines():
    pytest.importorskip("pymupdf")
    from src.rag.ingest_pipeline import strip_toc_lines

    page = "Contents\n1. Intro ........ 4\n2. Rules ........ 5\n3. Apply ........ 9\n\n## I. Intro\nReal text here."
    text, n = strip_toc_lines(page)
    assert n == 3 and text == "## I. Intro\nReal text here."
    untouched = "Applicants must be 18 ........ 4\nOther text"  # fewer than 3 TOC lines: left alone
    assert strip_toc_lines(untouched) == (untouched, 0)


@pytest.mark.slow
def test_ingestion_gate_passes_in_check_only_mode():
    pytest.importorskip("pymupdf")
    from src.rag.ingest_pipeline import run_pipeline

    before = PAGES.read_bytes(), MANIFEST.read_bytes()
    assert run_pipeline(fix=False)
    assert (PAGES.read_bytes(), MANIFEST.read_bytes()) == before, "check-only mode changed files"
