"""Write JSON Schema files for the shared contracts, so any tool or teammate can validate against them.

    python -m src.schemas.export           # rewrite schemas/json/*.json
    python -m src.schemas.export --check   # exit 1 if a file is missing or out of date (used by tests)
"""

import argparse
import json
import sys
from pathlib import Path

from src.schemas.applicant import ApplicantProfile
from src.schemas.programs import ProgramCard
from src.schemas.run import FilterResult, RecommendationResult

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "schemas" / "json"
MODELS = {
    "ApplicantProfile": ApplicantProfile,
    "ProgramCard": ProgramCard,
    "FilterResult": FilterResult,
    "RecommendationResult": RecommendationResult,
}


def rendered() -> dict[str, str]:
    return {name: json.dumps(model.model_json_schema(), indent=2, ensure_ascii=False) + "\n"
            for name, model in MODELS.items()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="only report files that are missing or stale")
    args = ap.parse_args(argv)

    stale = []
    for name, text in rendered().items():
        path = OUT_DIR / f"{name}.json"
        current = path.read_text(encoding="utf-8") if path.exists() else None
        if current == text:
            continue
        if args.check:
            stale.append(path.relative_to(REPO_ROOT).as_posix())
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
            print(f"wrote {path.relative_to(REPO_ROOT).as_posix()}")
    if stale:
        print("out of date (run: python -m src.schemas.export): " + ", ".join(stale), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
