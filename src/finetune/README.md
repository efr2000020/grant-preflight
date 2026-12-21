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
| `generate.py` | Builds the dataset with a teacher model, plus a human review step |
| `llm.py` | OpenAI-compatible client (reads `.env`) and a fake client for tests |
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
- `label_source`: `human`, `teacher` (labelled by a large model), `teacher_human_checked` (relabelled by a person in `review_queue.csv`), or `teacher_llm_checked` (relabelled in the same file by another large model instead of a person, marked `llm` in its `reviewed_by` column).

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

## Setup (Windows PowerShell)

Data generation, splitting and scoring only need three small packages; training packages come later.

```powershell
cd grant-preflight
py -3.13 -m venv .venv                     # once; .venv/ is git-ignored
.venv\Scripts\python -m pip install "pydantic>=2.7" "python-dotenv>=1.0.1" "openai>=1.40"
Copy-Item .env.example .env                # then put your key in .env (never commit it)
.venv\Scripts\python -m src.finetune.generate rules --limit 5
```

Calling `.venv\Scripts\python` directly avoids activating the venv. Running plain `python`
uses your system Python, which fails with `No module named 'pydantic'`.

### Free API keys

`llm.py` works with any OpenAI-compatible provider. Free options (limits change, so check each console):

| Provider | Get a key | `.env` settings |
|---|---|---|
| **Google Gemini** (recommended: biggest free daily quota) | aistudio.google.com, "Get API key" | `LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/`, `LLM_MODEL=gemini-3.5-flash` (stable; preview models hit 503/429 often), `LLM_MIN_INTERVAL_S=12` |
| Groq | console.groq.com/keys | `LLM_BASE_URL=https://api.groq.com/openai/v1`, `LLM_MODEL=` a model id from the Groq console, `LLM_MIN_INTERVAL_S=3` |

On a free tier, Google may use prompts to improve its products. That is fine here (public call
documents and invented applicants), but never send real applicant data through a free key.
If a daily limit runs out mid-step, just run the same step again the next day: it resumes.

**Two providers at once.** Keep your main provider in the `LLM_*` lines and a backup under its own
prefix, for example `GROQ_API_KEY` and `GROQ_MODEL`. Then add `--provider groq` to any step to use the
backup, e.g. when Gemini's daily quota is used up:

```powershell
.venv\Scripts\python -m src.finetune.generate excerpts --provider groq
```

Every generated row records `teacher_model` (and `verifier_model` after `verify`), so the report can
say which model produced which part of the dataset.

## Generating the dataset (`generate.py`)

A teacher model (the API model in `.env`) writes the bulk of the data; humans check the parts that
matter. Run each step from the repo root. Every step resumes where it stopped and never pays for
the same call twice. Add `--limit 5` to try a step on a few items first, or `--fake` to test the
whole pipeline with no API key and no cost.

```bash
python -m src.finetune.generate rules      # 1. pull rules from corpus pages, word for word
python -m src.finetune.generate excerpts   # 2. synthetic applicant excerpts per rule and label
python -m src.finetune.generate verify     # 3. teacher re-labels each excerpt without the answer
python -m src.finetune.generate review     # 4. export review_queue.csv for humans
# ... fill in review_queue.csv (Excel is fine) ...
python -m src.finetune.generate merge      # 5. -> data/finetune/generated_examples.jsonl
python -m src.finetune.dataset --input data/finetune/seed_examples.jsonl \
    data/finetune/generated_examples.jsonl --out data/finetune/splits
```

| Step | Checks built in |
|---|---|
| rules | A rule is kept only if its text appears word-for-word on the page (rejections are logged in `rules_log.jsonl`); duplicates within a program are dropped; the Stipendium document-upload checklist and post-award terms are skipped (`--include-post-award` adds the latter back). |
| excerpts | 2 excerpts per label per rule (4 for the Chevening test programs); ~15% of rules get one prompt-injection excerpt; excerpts that look like emails, phone or ID numbers are dropped; rules the teacher marks "not checkable" only get `needs_human_review` examples. |
| verify | The teacher labels each excerpt again, blind, with the real checker prompt at temperature 0. Disagreements are flagged. |
| review | Queues **every test-split example**, every disagreement, and 40 random agreed ones. |
| merge | Train/val examples the teacher agreed on are kept as `teacher`; reviewed rows become `teacher_human_checked`; anything still unreviewed is left out. |

**Why every test example is human-checked:** the large API model is also one of the three models we
compare. If it wrote the test labels, it would be graded against its own answers.

**Reviewing the CSV:** for each row fill `final_label` (`met` / `not_met` / `needs_human_review`), and
`final_reason` if you changed the label. Put `no` in `keep` to drop a bad example (wrong rule,
unrealistic excerpt, label impossible to decide). The review work can be shared across the team.

A full run is about 110 + 90 + ~550 API calls. With the fake run's token counts as a guide, that is
roughly 0.35M input and 0.15M output tokens; set `LLM_PRICE_IN_PER_1M` / `LLM_PRICE_OUT_PER_1M`
in `.env` to have each step print its cost.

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
2. ~~Dataset generator~~ (`generate.py`). Still to do: run it with a real key, review the CSV.
3. Run the two baselines (base small model, `gpt-4o-mini`) on the test split.
4. QLoRA-train a ~1.5–3B instruct model on `train_chat.jsonl`, tune on `val`.
5. Score all three with `evaluate.py`; add the row to the team's ablation table.
6. Wrap the tuned model in one function the agents call, returning `CheckerVerdict`.
