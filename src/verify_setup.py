import csv
import importlib
import json
import os
import re
from collections import Counter
import pymupdf

REQUIRED_PACKAGES = ["pydantic", "openai", "langgraph", "pypdf", "pymupdf", "rank_bm25", "chromadb", "streamlit"]
REQUIRED_COLS = [
    "doc_id", "program_id", "country_region", "application_cycle", "cycle_status",
    "deadline_date", "doc_type", "title", "source_url", "publication_date",
    "date_source", "license", "is_2026", "filename"
]
CLEAN_JSONL = "data/processed/clean_pages.jsonl"

print("=== 1. Checking Python Packages ===")
for pkg in REQUIRED_PACKAGES:
    try:
        importlib.import_module(pkg)
        print(f"  [OK] {pkg}")
    except ImportError:
        print(f"  [MISSING] {pkg}")

print("\n=== 2. Auditing Raw Corpus (corpus_manifest.csv & PDFs) ===")
with open("data/corpus_manifest.csv", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    if reader.fieldnames != REQUIRED_COLS:
        raise ValueError(f"Bad CSV headers: {reader.fieldnames}")
    rows = list(reader)

total = len(rows)
count_2026 = sum(1 for r in rows if r["is_2026"].strip().lower() == "true")
pct_2026 = (count_2026 / total * 100) if total else 0
print(f"  Manifest entries: {total} | 2026 entries: {count_2026} ({pct_2026:.1f}% — requires >= 30%)")

manifest_files = set()
pages_by_program = Counter()
total_pages = 0
ready = 0

for r in rows:
    path = r["filename"]
    manifest_files.add(os.path.basename(path))
    if not os.path.exists(path):
        print(f"  [MISSING FILE] {r['doc_id']} -> {path}")
        continue
    doc = pymupdf.open(path)
    n_pages = len(doc)
    texts = [p.get_text("text").strip() for p in doc]
    doc.close()
    avg_chars = sum(len(t) for t in texts) // max(n_pages, 1)
    size_kb = os.path.getsize(path) / 1024

    status = "OK" if (n_pages > 0 and avg_chars > 200) else "LOW_TEXT"
    if status == "OK":
        ready += 1
    total_pages += n_pages
    pages_by_program[r["program_id"]] += n_pages
    print(f"  [{status}] {r['doc_id']:<35} | {n_pages:>2} pp | {size_kb:>5.0f} KB | {avg_chars:>4} ch/pg | {r['cycle_status']:<21} | {r['doc_type']}")

disk_files = {f for f in os.listdir("data/raw_calls") if not f.startswith(".")}
orphans = disk_files - manifest_files
print(f"  Orphan check : {'[OK] Zero orphan files' if not orphans else f'[WARNING] {orphans}'}")
print(f"  Total pages  : {total_pages} (Max single-program share: {max(pages_by_program.values()) / total_pages * 100:.1f}%)")

print("\n=== 3. Auditing Processed RAG Corpus (clean_pages.jsonl) ===")
records = [json.loads(line) for line in open(CLEAN_JSONL, encoding="utf-8")]
bad_urls = sum(len(re.findall(r"\[\s*https?://", r["clean_text"])) for r in records)
bad_hdrs = sum(len(re.findall(r"12/13/26,\s*\d+:\d+\s*[AP]M", r["clean_text"])) for r in records)
bad_hyph = sum(len(re.findall(r"[A-Za-z]-\n[a-z]", r["clean_text"])) for r in records)
glued_caps = sum(len(re.findall(r"[A-Z]{14,}", r["clean_text"])) for r in records)

hd_by_doc = Counter()
for r in records:
    hd_by_doc[r["doc_id"]] += len(r["detected_headings"])

print(f"  Clean page records       : {len(records)}/{total_pages}")
print(f"  Leftover [http...] URLs  : {bad_urls}")
print(f"  Leftover web timestamps  : {bad_hdrs}")
print(f"  Leftover broken hyphens  : {bad_hyph}")
print(f"  Glued ALL-CAPS headers   : {glued_caps}")
print("  Section headings per doc :")
for r in rows:
    did = r["doc_id"]
    sample_h = next((rec["detected_headings"][:3] for rec in records if rec["doc_id"] == did and rec["detected_headings"]), [])
    print(f"    - {did:<35}: {hd_by_doc[did]:>2} headings | sample={sample_h}")

all_clean = (
    ready == total
    and not orphans
    and len(records) == total_pages
    and bad_urls == 0
    and bad_hdrs == 0
    and bad_hyph == 0
    and glued_caps == 0
    and all(hd_by_doc[r["doc_id"]] >= 2 for r in rows)
)
print(f"\n=== FINAL RAG DATA GATE: {'PASSED (100% READY FOR RAG)' if all_clean else 'FAILED — CHECK WARNINGS ABOVE'} ===")
