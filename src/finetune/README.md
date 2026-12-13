# M2 — Fine-tuned eligibility checker

**Sub-task:** given ONE eligibility rule from a call and ONE excerpt from an application, return
`met`, `not_met` or `needs_human_review`, with a short reason. The Reviewer/Verifier agents call it
for each rule and attach the citation themselves (the rule's `doc_id` and page are already known).

**Comparison required by the brief:** the fine-tuned small model vs. (a) the same base model with
prompting only and (b) a large API model with prompting, on a held-out set, reporting quality and
cost/latency. All three use the same prompt: [`prompts/v1/eligibility_checker_v1.md`](../../prompts/v1/eligibility_checker_v1.md).

## Files

| File | What it is |
|---|---|
| `schema.py` | `EligibilityExample` (one labelled example), `CheckerVerdict` (the model's output) |
| `dataset.py` | Validates examples, splits them by program, writes chat-format JSONL for training |
| `evaluate.py` | Scores any model's predictions; prints the comparison table |
| `../../data/finetune/seed_examples.jsonl` | 13 hand-written examples using real rules from the corpus |

## Example format (`data/finetune/*.jsonl`, one JSON object per line)

```json
{"example_id": "seed-002", "program_id": "chevening_scholarship", "rule_id": "CHEV-WORK-EXP",
 "rule_text": "Have at least two years' work experience, ... equivalent to 2,800 hours.",
 "rule_source": {"doc_id": "CHEVENING_ELIGIBILITY_2026", "page": 1, "page_label": "p. 1"},
 "applicant_excerpt": "Applicant APP-SYN-002. ... Part-time teaching assistant, 20 h/week, ...",
 "label": "not_met", "reason": "About 24 months x ~86 h/month = ~2,080 hours, below 2,800.",
 "label_source": "human"}
```

- `rule_text` is copied word-for-word from `data/processed/clean_pages.jsonl`.
- `applicant_excerpt` is **synthetic** — invented people (`APP-SYN-xxx`), never real data.
- `label_source`: `human`, `teacher` (labelled by a large model), or `teacher_human_checked`.

## Splits — by program, never random

| Split | Programs |
|---|---|
| test | `chevening_scholarship`, `chevening_fellowship` |
| val | `france_eiffel` |
| train | everything else |

Pages from one call are near-duplicates, so a random split would leak test content into training.
Change `TEST_PROGRAMS` / `VAL_PROGRAMS` in `dataset.py` if the team agrees on a different hold-out.
Keep this test set separate from the team's 40-case end-to-end test set.

```bash
python -m src.finetune.dataset --input data/finetune/seed_examples.jsonl --out data/finetune/splits
```

## Scoring

```bash
python -m src.finetune.evaluate --gold data/finetune/splits/test.jsonl \
    --pred outputs/preds_base.jsonl outputs/preds_tuned.jsonl outputs/preds_api.jsonl \
    --json-out outputs/checker_eval.json
```

Predictions are JSONL rows `{"example_id", "model", "raw_output", "latency_s", "cost_usd"}`, where
`raw_output` is exactly what the model returned. Metrics: accuracy, macro-F1, schema-valid rate,
**overconfident rate** (gold is `needs_human_review` but the model decided anyway), **met/not_met
flips**, latency mean/p95, and cost per 1,000 calls.

## Plan

1. ~~Format, prompt, split and scoring~~ (this folder)
2. Grow the dataset to ~300–1,000 examples: extract rules from the corpus, write synthetic
   excerpts, label with a teacher model, hand-check a sample. Keep the three labels balanced.
3. Run the two baselines (base small model, `gpt-4o-mini`) on the test split.
4. QLoRA-train a ~1.5–3B instruct model on `train_chat.jsonl`, tune on `val`.
5. Score all three with `evaluate.py`; add the row to the team's ablation table.
6. Wrap the tuned model in one function the agents call, returning `CheckerVerdict`.
