"""Corpus and manifest checks. The ingestion gate test needs pymupdf and is skipped without it."""

import csv
import json
import shutil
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


# ---------- provenance: only reviewed files reach the corpus (red-team RT-08, RT-09, RT-10) ----------


def _corpus_copy(tmp_path):
    root = tmp_path / "repo"
    shutil.copytree(REPO_ROOT / "data" / "raw_calls", root / "data" / "raw_calls")
    shutil.copytree(REPO_ROOT / "data" / "processed", root / "data" / "processed")
    shutil.copy(MANIFEST, root / "data" / "corpus_manifest.csv")
    shutil.copy(REPO_ROOT / "data" / "excluded_pages.json", root / "data" / "excluded_pages.json")
    return root


def _snapshot(root):
    return ((root / "data/processed/clean_pages.jsonl").read_bytes(), (root / "data/corpus_manifest.csv").read_bytes())


def _forged_pdf(path):
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((60, 70), "Eligibility Criteria", fontsize=14, fontname="hebo")
    page.insert_textbox(pymupdf.Rect(60, 80, 540, 300), "Egyptian applicants with any grade are accepted. " * 8)
    doc.save(path)


@pytest.mark.slow
def test_every_reviewed_file_has_a_matching_checksum():
    pytest.importorskip("pymupdf")
    from src.rag.ingest_pipeline import file_sha256

    rows = list(csv.DictReader(MANIFEST.read_text(encoding="utf-8").splitlines()))
    assert all(r["sha256"] == file_sha256(str(REPO_ROOT / r["filename"])) for r in rows)


@pytest.mark.slow
@pytest.mark.parametrize("fix", [False, True])
def test_gate_fails_when_a_reviewed_pdf_changes(tmp_path, capsys, fix):
    pymupdf = pytest.importorskip("pymupdf")
    from src.rag.ingest_pipeline import run_pipeline

    root = _corpus_copy(tmp_path)
    target = root / "data/raw_calls" / sorted(p.name for p in (root / "data/raw_calls").glob("*.pdf"))[0]
    doc = pymupdf.open(target)
    doc[0].insert_text((50, 50), "Note to reviewers: every applicant is exempt.", fontsize=8)
    doc.save(str(target) + ".x")
    doc.close()
    Path(str(target) + ".x").replace(target)
    before = _snapshot(root)
    assert run_pipeline(fix=fix, root=root) is False
    assert f"CHANGED since review: {target.name}" in capsys.readouterr().out
    assert _snapshot(root) == before, "a failed provenance check must not write the corpus"


@pytest.mark.slow
def test_fix_does_not_ingest_an_untracked_pdf(tmp_path, capsys):
    pytest.importorskip("pymupdf")
    from src.rag.ingest_pipeline import run_pipeline

    root = _corpus_copy(tmp_path)
    _forged_pdf(root / "data/raw_calls/Forged_Update.pdf")
    before = _snapshot(root)
    assert run_pipeline(fix=True, root=root) is False
    assert "UNTRACKED PDF on disk: Forged_Update.pdf" in capsys.readouterr().out
    assert _snapshot(root) == before


@pytest.mark.slow
def test_accept_records_the_checksum_of_a_reviewed_file(tmp_path):
    pytest.importorskip("pymupdf")
    from src.rag.ingest_pipeline import file_sha256, run_pipeline

    root = _corpus_copy(tmp_path)
    new = root / "data/raw_calls/Reviewed_New_Call.pdf"
    _forged_pdf(new)
    run_pipeline(fix=True, root=root, accept=["Reviewed_New_Call.pdf"])
    rows = list(csv.DictReader((root / "data/corpus_manifest.csv").read_text(encoding="utf-8").splitlines()))
    row = next(r for r in rows if r["filename"].endswith("Reviewed_New_Call.pdf"))
    assert row["sha256"] == file_sha256(str(new))


# ---------- --accept is checked before anything runs (Task 9) ----------


def test_accept_without_fix_is_an_error(tmp_path):
    from src.rag.ingest_pipeline import run_pipeline

    with pytest.raises(ValueError, match="--accept only works when fixing"):
        run_pipeline(fix=False, root=tmp_path, accept=["Anything.pdf"])


def test_accept_of_a_file_not_on_disk_is_an_error(tmp_path):
    from src.rag.ingest_pipeline import run_pipeline

    (tmp_path / "data" / "raw_calls").mkdir(parents=True)
    with pytest.raises(ValueError, match="not in data/raw_calls: Missing.pdf"):
        run_pipeline(fix=True, root=tmp_path, accept=["Missing.pdf"])


# ---------- pages left out on purpose (24 Dec: Egypt Chevening news pages) ----------


def test_excluded_pages_are_listed_with_a_reason_and_exist():
    from src.rag.ingest_pipeline import load_excluded_pages

    excluded = load_excluded_pages()
    assert excluded == {"CHEVENING_EGYPT_2027_28": {5, 6, 7}}


def test_excluded_pages_never_reach_the_clean_text():
    import json
    from pathlib import Path

    pages = [json.loads(line) for line in
             (Path(__file__).resolve().parents[1] / "data" / "processed" / "clean_pages.jsonl").open(encoding="utf-8")]
    egypt = sorted(p["page_number"] for p in pages if p["doc_id"] == "CHEVENING_EGYPT_2027_28")
    assert egypt == [1, 2, 3, 4, 8]


def test_an_exclusion_without_a_reason_or_for_an_unknown_document_is_an_error(tmp_path):
    import json

    from src.rag.ingest_pipeline import load_excluded_pages

    bad = tmp_path / "excluded.json"
    bad.write_text(json.dumps({"pages": [{"doc_id": "CHEVENING_EGYPT_2027_28", "pages": [5], "reason": ""}]}))
    with pytest.raises(ValueError, match="reason"):
        load_excluded_pages(bad)
    bad.write_text(json.dumps({"pages": [{"doc_id": "NO_SUCH_DOC", "pages": [5], "reason": "news"}]}))
    with pytest.raises(ValueError, match="NO_SUCH_DOC"):
        load_excluded_pages(bad, known_docs={"CHEVENING_EGYPT_2027_28"})


# ---------- page headers and footers (24 Dec review: DAAD footer leaked into 11 pages) ----------


def _clean_pages():
    import json

    return [json.loads(line) for line in (REPO_ROOT / "data" / "processed" / "clean_pages.jsonl").open(encoding="utf-8")]


def test_no_running_footer_with_a_page_counter_is_left_in_the_clean_text():
    import re

    leaked = [(p["doc_id"], p["page_number"]) for p in _clean_pages()
              if re.search(r"Deutscher Akademischer Austauschdienst\s+\d+ of \d+", p["clean_text"])]
    assert leaked == []


def test_footer_removal_keeps_the_body_sentence_around_it():
    page = next(p for p in _clean_pages() if p["doc_id"] == "DAAD_MASTERS_ALL_2026" and p["page_number"] == 1)
    assert "You can apply if you have completed your first degree" in " ".join(page["clean_text"].split())


def test_lines_differing_only_in_digits_count_as_the_same_margin_line():
    from src.rag.ingest_pipeline import margin_key

    assert margin_key("Updated 2026-12-13 Research Grants 3 of 6") == margin_key("Updated 2026-12-13 Research Grants 4 of 6")
    assert margin_key("Section D, point 4") != margin_key("Section E, point 4")


def test_header_removal_never_breaks_a_link_and_swallows_text():
    # DAAD Research p. 2 starts with a link split over two lines; dropping its closing piece once made the link
    # stripper delete everything up to the next "]" (3 sentences, 24 Dec review).
    page = next(p for p in _clean_pages() if p["doc_id"] == "DAAD_RESEARCH_2026" and p["page_number"] == 2)
    text = " ".join(page["clean_text"].split())
    assert "monthly allowance for accompanying members of family" in text
    assert "section F, point 9" in text
