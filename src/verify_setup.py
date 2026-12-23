"""Check that the environment and the corpus are ready.

    python -m src.verify_setup         # audit only: installs nothing, changes no files
    python -m src.verify_setup --fix   # also rebuild clean_pages.jsonl and repair the manifest
    python -m src.verify_setup --fix --accept NEW.pdf   # after reviewing a new or updated PDF

Every PDF must match the checksum recorded when it was reviewed (manifest column sha256); a changed or
untracked PDF fails the gate and nothing is rebuilt until a person reviews it and passes it with --accept.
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
    ap.add_argument("--accept", nargs="+", default=[], metavar="FILE",
                    help="with --fix: PDF file names you have reviewed; records their checksums")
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
    ok = run_pipeline(fix=args.fix, accept=args.accept) and not missing

    print("\n=== 3. Saved retrieval index and rule evidence ===")
    files_ok, message = check_retrieval_files()
    print(f"  [{'OK' if files_ok else 'STALE'}] {message}")
    return 0 if ok and files_ok else 1


def check_retrieval_files() -> tuple[bool, str]:
    """The saved embeddings and rule evidence must match the current corpus and cards (src/rag/index.py)."""
    import src.rag.index as index

    status, evidence = index.cache_status(), index.evidence_status()
    message = f"saved index: {status}; rule evidence: {evidence}"
    if status == evidence == "current":
        return True, message
    return False, message + " (run: python -m src.rag.index --build)"


if __name__ == "__main__":
    raise SystemExit(main())
