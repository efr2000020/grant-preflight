import csv
import os
import importlib
from pypdf import PdfReader

REQUIRED_PACKAGES = ["pydantic", "openai", "langgraph", "pypdf", "rank_bm25", "chromadb", "streamlit"]
REQUIRED_COLS = ["doc_id", "title", "source_url", "publication_date", "license", "is_2026", "filename"]

print("=== 1. Checking Python Packages ===")
for pkg in REQUIRED_PACKAGES:
    try:
        importlib.import_module(pkg)
        print(f"  [OK] {pkg}")
    except ImportError:
        print(f"  [MISSING] {pkg} -> run: pip install -r requirements.txt")

print("\n=== 2. Checking corpus_manifest.csv & PDFs ===")
with open("data/corpus_manifest.csv", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    if reader.fieldnames != REQUIRED_COLS:
        raise ValueError(f"Bad CSV headers: {reader.fieldnames}")
    rows = list(reader)

total = len(rows)
count_2026 = sum(1 for r in rows if r["is_2026"].strip().lower() == "true")
pct_2026 = (count_2026 / total * 100) if total else 0
print(f"  Total entries: {total} | 2026 entries: {count_2026} ({pct_2026:.1f}% — requires >= 30%)")

ready_pdfs = 0
for r in rows:
    path = r["filename"]
    if not os.path.exists(path):
        print(f"  [MISSING FILE] {r['doc_id']} -> {path}")
        continue
    try:
        pdf = PdfReader(path)
        num_pages = len(pdf.pages)
        sample_text = (pdf.pages[0].extract_text() or "").strip().replace("\n", " ")[:80]
        if num_pages > 0 and len(sample_text) > 10:
            print(f"  [OK PDF] {r['doc_id']} ({num_pages} pages) | Preview: \"{sample_text}...\"")
            ready_pdfs += 1
        else:
            print(f"  [WARNING] {r['doc_id']} opened ({num_pages} pages) but extracted very little text (might be a scanned image PDF).")
    except Exception as e:
        print(f"  [CORRUPT PDF] {r['doc_id']} -> {e}")

print(f"\n=== Summary: {ready_pdfs}/{total} PDFs ready for RAG ===")
