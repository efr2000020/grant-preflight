"""Validate labelled examples, split them by program, and write chat-format JSONL.

Usage (from the repo root):
    python -m src.finetune.dataset --input data/finetune/seed_examples.jsonl --out data/finetune/splits

Writes, for each split (train / val / test):
    <split>.jsonl        the validated examples (used by evaluate.py as the gold labels)
    <split>_chat.jsonl   {"messages": [system, user, assistant]} rows for SFT training

Splitting is by program_id, never at random: pages from the same call are near-duplicates,
so a random split would leak test content into training and inflate the scores.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from src.finetune.schema import LABELS, EligibilityExample

REPO_ROOT = Path(__file__).resolve().parents[2]
PROMPT_DIR = REPO_ROOT / "prompts" / "v1"

# Whole programs held out. Change these here (and say so in the report) if the team agrees.
TEST_PROGRAMS = {"chevening_scholarship", "chevening_fellowship"}
VAL_PROGRAMS = {"france_eiffel"}


def load_system_prompt(name: str = "eligibility_checker_v1") -> str:
    """Everything after the first '---' line of prompts/v1/<name>.md."""
    path = PROMPT_DIR / f"{name}.md"
    text = path.read_text(encoding="utf-8")
    _, sep, body = text.partition("\n---\n")
    if not sep:
        raise ValueError(f"{path} has no '---' separator line")
    return body.strip()


def build_user_message(ex: EligibilityExample) -> str:
    """The user turn. Shared by training and by every model at evaluation time."""
    context = f"Context: {ex.rule_context}\n" if ex.rule_context else ""
    return (
        f"Rule {ex.rule_id} (from {ex.rule_source.doc_id}, {ex.rule_source.page_label}):\n"
        f"{context}{ex.rule_text}\n\n"
        f"Applicant excerpt:\n{ex.applicant_excerpt}"
    )


def to_chat(ex: EligibilityExample, system_prompt: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": build_user_message(ex)},
            {"role": "assistant", "content": ex.verdict().model_dump_json()},
        ]
    }


def load_examples(path: Path) -> list[EligibilityExample]:
    """Parse and validate every line; stop with a clear message on the first bad one."""
    examples, seen = [], set()
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                ex = EligibilityExample.model_validate_json(line)
            except Exception as e:  # pydantic ValidationError or bad JSON
                raise SystemExit(f"{path}:{lineno}: invalid example\n{e}")
            if ex.example_id in seen:
                raise SystemExit(f"{path}:{lineno}: duplicate example_id {ex.example_id}")
            seen.add(ex.example_id)
            examples.append(ex)
    return examples


def split_of(ex: EligibilityExample) -> str:
    if ex.program_id in TEST_PROGRAMS:
        return "test"
    if ex.program_id in VAL_PROGRAMS:
        return "val"
    return "train"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, required=True, nargs="+", help="one or more example JSONL files")
    ap.add_argument("--out", type=Path, required=True, help="output folder for the split files")
    args = ap.parse_args(argv)

    examples = [ex for p in args.input for ex in load_examples(p)]
    system_prompt = load_system_prompt()
    splits: dict[str, list[EligibilityExample]] = {"train": [], "val": [], "test": []}
    for ex in examples:
        splits[split_of(ex)].append(ex)

    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        with (args.out / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for ex in rows:
                f.write(ex.model_dump_json() + "\n")
        with (args.out / f"{name}_chat.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for ex in rows:
                f.write(json.dumps(to_chat(ex, system_prompt), ensure_ascii=False) + "\n")

    print(f"{len(examples)} examples validated -> {args.out}")
    for name, rows in splits.items():
        counts = Counter(ex.label for ex in rows)
        programs = sorted({ex.program_id for ex in rows})
        label_str = ", ".join(f"{lab}={counts.get(lab, 0)}" for lab in LABELS)
        print(f"  {name:5s} n={len(rows):4d}  {label_str}  programs={programs}")
        missing = [lab for lab in LABELS if counts.get(lab, 0) == 0]
        if rows and missing:
            print(f"        warning: no '{', '.join(missing)}' examples in {name}", file=sys.stderr)


if __name__ == "__main__":
    main()
