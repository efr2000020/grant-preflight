"""Smoke tests that keep the existing fine-tune scripts working while the schemas change."""

import json
from pathlib import Path

from src.finetune.dataset import build_user_message, load_examples, load_system_prompt
from src.finetune.dataset import main as split_main
from src.finetune.evaluate import parse_output, score

REPO_ROOT = Path(__file__).resolve().parents[1]
SEED = REPO_ROOT / "data" / "finetune" / "seed_examples.jsonl"


def test_seed_examples_validate():
    examples = load_examples(SEED)
    assert len(examples) == 13
    assert "Applicant excerpt:" in build_user_message(examples[0])


def test_checker_prompt_loads():
    assert "needs_human_review" in load_system_prompt()


def test_split_writes_three_splits(tmp_path):
    split_main(["--input", str(SEED), "--out", str(tmp_path)])
    for name in ("train", "val", "test"):
        assert (tmp_path / f"{name}.jsonl").exists() and (tmp_path / f"{name}_chat.jsonl").exists()
    chat = json.loads((tmp_path / "train_chat.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert [m["role"] for m in chat["messages"]] == ["system", "user", "assistant"]


def test_evaluate_scores_a_perfect_model():
    gold = {ex.example_id: ex.label for ex in load_examples(SEED)}
    preds = [{"example_id": k, "model": "oracle", "raw_output": json.dumps({"label": v, "reason": "ok"})}
             for k, v in gold.items()]
    r = score(gold, preds)
    assert r["accuracy"] == 1.0 and r["schema_valid_rate"] == 1.0
    assert parse_output("not json") is None
