import importlib
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.rag.ingest_pipeline import run_pipeline

REQUIRED_PACKAGES = ["pydantic", "openai", "langgraph", "pypdf", "pymupdf", "rank_bm25", "chromadb", "streamlit"]

print("=== 1. Checking Python Packages ===")
missing = []
for pkg in REQUIRED_PACKAGES:
    try:
        importlib.import_module(pkg)
        print(f"  [OK] {pkg}")
    except ImportError:
        print(f"  [MISSING] {pkg}")
        missing.append(pkg)

print("\n=== 2. Running Unified Ingestion, Repair & RAG Verification Layer ===")
ok = run_pipeline(fix=True) and not missing
raise SystemExit(0 if ok else 1)
