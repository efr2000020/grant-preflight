"""Score eligibility-checker predictions against gold labels.

The same script scores all three models the brief asks us to compare (base small model,
fine-tuned small model, large API model), so their numbers land in one table.

Usage (from the repo root):
    python -m src.finetune.evaluate --gold data/finetune/splits/test.jsonl \
        --pred outputs/preds_base.jsonl outputs/preds_tuned.jsonl outputs/preds_api.jsonl \
        --json-out outputs/checker_eval.json

Each predictions file is JSONL, one row per gold example:
    {"example_id": "...", "model": "qwen2.5-1.5b-base", "raw_output": "<exactly what the model returned>",
     "latency_s": 0.42, "cost_usd": 0.0}          # latency_s and cost_usd are optional
"""

import argparse
import json
import re
import statistics
from collections import Counter
from pathlib import Path

from pydantic import ValidationError

from src.finetune.dataset import load_examples
from src.finetune.schema import LABELS, CheckerVerdict

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def parse_output(raw: str) -> CheckerVerdict | None:
    """Return the verdict if the model's text is valid JSON matching the schema, else None.

    Code fences around the JSON are tolerated; anything else (extra prose, wrong keys,
    unknown labels) counts as a schema failure, because the agent loop would have to retry.
    """
    text = _FENCE.sub("", raw.strip()).strip()
    try:
        return CheckerVerdict.model_validate_json(text)
    except ValidationError:
        return None


def _f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r else 0.0


def score(gold: dict[str, str], preds: list[dict]) -> dict:
    by_id = {p["example_id"]: p for p in preds}
    missing = sorted(set(gold) - set(by_id))
    extra = sorted(set(by_id) - set(gold))

    confusion: Counter[tuple[str, str]] = Counter()
    valid = correct = overconfident = flipped = 0
    latencies, cost = [], 0.0
    for ex_id, gold_label in gold.items():
        p = by_id.get(ex_id)
        verdict = parse_output(p["raw_output"]) if p else None
        pred_label = verdict.label if verdict else "invalid"
        valid += verdict is not None
        correct += pred_label == gold_label
        # The two error types that matter most for safety:
        overconfident += gold_label == "needs_human_review" and pred_label in ("met", "not_met")
        flipped += {gold_label, pred_label} == {"met", "not_met"}
        confusion[(gold_label, pred_label)] += 1
        if p:
            if p.get("latency_s") is not None:
                latencies.append(float(p["latency_s"]))
            cost += float(p.get("cost_usd") or 0.0)

    n = len(gold)
    per_label = {}
    for lab in LABELS:
        tp = confusion[(lab, lab)]
        pred_n = sum(v for (g, pr), v in confusion.items() if pr == lab)
        gold_n = sum(v for (g, pr), v in confusion.items() if g == lab)
        prec = tp / pred_n if pred_n else 0.0
        rec = tp / gold_n if gold_n else 0.0
        per_label[lab] = {"precision": prec, "recall": rec, "f1": _f1(prec, rec), "support": gold_n}

    present = [lab for lab in LABELS if per_label[lab]["support"]]
    return {
        "model": next((p.get("model") for p in preds if p.get("model")), "unknown"),
        "n": n,
        "missing_predictions": missing,
        "unknown_example_ids": extra,
        "accuracy": correct / n if n else 0.0,
        "macro_f1": statistics.fmean(per_label[lab]["f1"] for lab in present) if present else 0.0,
        "schema_valid_rate": valid / n if n else 0.0,
        "overconfident_rate": overconfident / n if n else 0.0,
        "met_notmet_flip_rate": flipped / n if n else 0.0,
        "latency_mean_s": statistics.fmean(latencies) if latencies else None,
        "latency_p95_s": _p95(latencies),
        "cost_usd_total": cost,
        "cost_usd_per_1k": cost / n * 1000 if n else 0.0,
        "per_label": per_label,
        "confusion": {f"{g}->{pr}": v for (g, pr), v in sorted(confusion.items())},
    }


def _p95(xs: list[float]) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, round(0.95 * (len(xs) - 1)))]


def _fmt(x: float | None, pct: bool = False) -> str:
    if x is None:
        return "n/a"
    return f"{x * 100:.1f}%" if pct else f"{x:.3f}"


def markdown_table(results: list[dict]) -> str:
    head = ("| Model | n | Accuracy | Macro-F1 | Schema valid | Overconfident | met/not_met flips "
            "| Latency mean (s) | Latency p95 (s) | Cost / 1k ($) |")
    rows = [head, "|" + "---|" * 10]
    for r in results:
        rows.append(
            f"| {r['model']} | {r['n']} | {_fmt(r['accuracy'], True)} | {_fmt(r['macro_f1'])} "
            f"| {_fmt(r['schema_valid_rate'], True)} | {_fmt(r['overconfident_rate'], True)} "
            f"| {_fmt(r['met_notmet_flip_rate'], True)} | {_fmt(r['latency_mean_s'])} "
            f"| {_fmt(r['latency_p95_s'])} | {r['cost_usd_per_1k']:.4f} |"
        )
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", type=Path, required=True)
    ap.add_argument("--pred", type=Path, required=True, nargs="+")
    ap.add_argument("--json-out", type=Path)
    args = ap.parse_args(argv)

    gold = {ex.example_id: ex.label for ex in load_examples(args.gold)}
    results = []
    for path in args.pred:
        with path.open(encoding="utf-8") as f:
            preds = [json.loads(line) for line in f if line.strip()]
        r = score(gold, preds)
        r["predictions_file"] = str(path)
        if r["missing_predictions"]:
            print(f"warning: {path} has no prediction for {len(r['missing_predictions'])} example(s)")
        results.append(r)

    print(markdown_table(results))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nfull results -> {args.json_out}")


if __name__ == "__main__":
    main()
