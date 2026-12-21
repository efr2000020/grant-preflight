"""Check that the environment and the corpus are ready.

    python -m src.verify_setup         # audit only: installs nothing, changes no files
    python -m src.verify_setup --fix   # also rebuild clean_pages.jsonl and repair the manifest
"""

import argparse
import importlib
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.rag.ingest_pipeline import run_pipeline  # noqa: E402

REQUIRED_PACKAGES = ["pydantic", "openai", "langgraph", "pypdf", "pymupdf", "rank_bm25", "chromadb", "streamlit"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fix", action="store_true", help="rebuild the processed corpus and repair the manifest")
    args = ap.parse_args(argv)

    print("=== 1. Checking Python Packages ===")
    missing = []
    for pkg in REQUIRED_PACKAGES:
        try:
            importlib.import_module(pkg)
            print(f"  [OK] {pkg}")
        except ImportError:
            print(f"  [MISSING] {pkg}")
            missing.append(pkg)

    mode = "repair and rebuild" if args.fix else "check only"
    print(f"\n=== 2. Ingestion and RAG Verification Gate ({mode}) ===")
    ok = run_pipeline(fix=args.fix) and not missing
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
