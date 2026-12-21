"""Generate eligibility-checker training data with a teacher model, then check it.

Five steps, run in order from the repo root. Every step is resumable: it skips work already
saved in data/finetune/generated/, so a crash or Ctrl+C never pays for the same call twice.
Add --limit N to any paid step to try it on a few items first. Add --fake to test with no API key.

    python -m src.finetune.generate rules      # 1. extract verbatim rules from corpus pages
    python -m src.finetune.generate excerpts   # 2. write synthetic excerpts per rule, per label
    python -m src.finetune.generate verify     # 3. teacher re-labels each excerpt blind
    python -m src.finetune.generate review     # 4. export a CSV for humans to check
    python -m src.finetune.generate merge      # 5. build data/finetune/generated_examples.jsonl

Why the review step matters: the teacher is a large API model, and the brief also uses a large
API model as a baseline. If test labels came only from the teacher, that baseline would be graded
against its own answers. So every test-split example goes to a human, plus all disagreements and
a random sample of the rest.
"""

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from src.finetune.dataset import (
    REPO_ROOT, TEST_PROGRAMS, build_user_message, load_system_prompt, split_of,
)
from src.finetune.llm import LLM, FakeLLM
from src.finetune.schema import LABELS, CheckerVerdict, EligibilityExample

PAGES = REPO_ROOT / "data" / "processed" / "clean_pages.jsonl"
OUT = REPO_ROOT / "data" / "finetune" / "generated"
RULES = OUT / "rules.jsonl"
RULES_LOG = OUT / "rules_log.jsonl"          # one row per page processed (resume marker + audit)
RAW = OUT / "examples_raw.jsonl"
VERIFIED = OUT / "examples_verified.jsonl"
REVIEW_CSV = OUT / "review_queue.csv"
FINAL = REPO_ROOT / "data" / "finetune" / "generated_examples.jsonl"

# post_award_terms: obligations after winning, not eligibility.
# checklist: per-track document-upload tables ("Motivation Letter: ✓"), repeated on every page.
SKIP_DOC_TYPES_DEFAULT = {"post_award_terms", "checklist"}
PII_PATTERNS = [
    re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),        # email
    re.compile(r"\+?\d[\d\s-]{8,}\d"),             # phone / ID-like digit runs
]
REVIEW_COLS = ["example_id", "split", "why_in_queue", "program_id", "rule_context", "rule_text", "applicant_excerpt",
               "teacher_label", "teacher_reason", "verifier_label", "verifier_reason",
               "final_label", "final_reason", "keep", "reviewed_by"]


# ---------- helpers ----------

def norm(s: str) -> str:
    """Lowercase letters and digits only, for verbatim / duplicate checks that ignore spacing and quotes."""
    return re.sub(r"[^a-z0-9]", "", s.lower())


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def stable_fraction(key: str) -> float:
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def make_llm(args):
    llm = FakeLLM() if args.fake else LLM(model=args.model, provider=args.provider)
    print(f"model: {llm.model}" + (f" (provider: {args.provider})" if args.provider else ""))
    return llm


class Failures:
    """Skip an item whose call keeps failing (it is retried on the next run), but stop the step
    after 3 failures in a row: the provider is down or the daily quota is used up."""

    def __init__(self) -> None:
        self.total = self.in_a_row = 0

    def call(self, llm, task: str, system: str, user: str, **kw) -> dict | None:
        try:
            reply = llm.chat_json(task, system, user, **kw)
        except RuntimeError as e:
            self.total += 1
            self.in_a_row += 1
            print(f"  skipped (will retry on the next run): {e}")
            if self.in_a_row >= 3:
                raise SystemExit("3 failures in a row: the provider is overloaded or your daily limit is used up. "
                                 "Run the same command again later; finished work is kept.")
            return None
        self.in_a_row = 0
        return reply


# ---------- step 1: rules ----------

def cmd_rules(args) -> None:
    llm = make_llm(args)
    system = load_system_prompt("datagen_rule_extractor_v1")
    done = {(r["doc_id"], r["page"]) for r in read_jsonl(RULES_LOG)}
    seen = {(r["program_id"], norm(r.get("rule_context") or ""), norm(r["rule_text"])) for r in read_jsonl(RULES)}
    skip_types = SKIP_DOC_TYPES_DEFAULT - ({"post_award_terms"} if args.include_post_award else set())

    todo = [p for p in read_jsonl(PAGES)
            if p["doc_type"] not in skip_types and (p["doc_id"], p["page_number"]) not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(todo)} pages to process ({len(done)} already done)")

    kept_total, fails = 0, Failures()
    for p in todo:
        user = f"DOCUMENT: {p['title']} ({p['doc_id']}, {p['source_page_label']})\n\nPAGE TEXT:\n{p['clean_text']}"
        reply = fails.call(llm, "extract_rules", system, user, temperature=0)
        if reply is None:
            continue
        page_norm = norm(p["clean_text"])
        kept, rejected = [], []
        for item in reply.get("rules", []):
            text = " ".join(str(item.get("rule_text", "")).split())
            context = " ".join(str(item.get("context") or "").split())
            key = (p["program_id"], norm(context), norm(text))
            if len(norm(text)) < 15 or norm(text) not in page_norm:
                rejected.append({"rule_text": text, "why": "not verbatim on page"})
            elif context and norm(context) not in page_norm:
                # a wrong context could flip the rule's meaning, so drop the rule rather than guess
                rejected.append({"rule_text": text, "context": context, "why": "context not verbatim on page"})
            elif key in seen:
                rejected.append({"rule_text": text, "why": "duplicate in program"})
            else:
                seen.add(key)
                kept.append({
                    "rule_id": f"{p['doc_id']}-p{p['page_number']}-r{len(kept) + 1}",
                    "program_id": p["program_id"], "doc_id": p["doc_id"],
                    "page": p["page_number"], "page_label": p["source_page_label"],
                    "rule_text": text, "rule_context": context or None,
                    "checkable": bool(item.get("checkable", True)), "teacher_model": llm.model,
                })
        append_jsonl(RULES, kept)
        append_jsonl(RULES_LOG, [{"doc_id": p["doc_id"], "page": p["page_number"],
                                  "kept": len(kept), "rejected": rejected}])
        kept_total += len(kept)
        print(f"  {p['doc_id']} p{p['page_number']}: kept {len(kept)}, rejected {len(rejected)}")
    print(f"rules kept this run: {kept_total}; total in {RULES.name}: {len(read_jsonl(RULES))}")
    if fails.total:
        print(f"{fails.total} item(s) failed and were skipped; run the same command again to retry them.")
    print(f"LLM usage: {llm.usage.summary()}")


# ---------- step 2: excerpts ----------

def looks_like_pii(text: str) -> bool:
    return any(p.search(text) for p in PII_PATTERNS)


def cmd_excerpts(args) -> None:
    llm = make_llm(args)
    system = load_system_prompt("datagen_excerpt_writer_v1")
    done = {r["rule_id"] for r in read_jsonl(RAW)}
    rules = read_jsonl(RULES)
    if args.max_rules_per_program:
        # Keep a stable random subset per program, so one long call (e.g. Stipendium Hungaricum)
        # does not dominate the training set and the request budget.
        by_prog: dict[str, list[dict]] = {}
        for r in rules:
            by_prog.setdefault(r["program_id"], []).append(r)
        keep = set()
        for prog_rules in by_prog.values():
            prog_rules.sort(key=lambda r: (r["rule_id"] not in done, stable_fraction("pick" + r["rule_id"])))
            keep.update(r["rule_id"] for r in prog_rules[: args.max_rules_per_program])
        skipped = len(rules) - len(keep)
        rules = [r for r in rules if r["rule_id"] in keep]
        if skipped:
            print(f"capped at {args.max_rules_per_program} rules per program: {skipped} rules left out")
    todo = [r for r in rules if r["rule_id"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(todo)} rules to write excerpts for ({len(done)} already done)")

    dropped, fails = Counter(), Failures()
    for rule in todo:
        injection = stable_fraction("inj" + rule["rule_id"]) < args.injection_rate
        ctx = f"CONTEXT: {rule['rule_context']}\n" if rule.get("rule_context") else ""
        user = (f"RULE ({rule['doc_id']}, {rule['page_label']}):\n{ctx}{rule['rule_text']}\n\n"
                f"PER_LABEL: {args.per_label_test if rule['program_id'] in TEST_PROGRAMS else args.per_label}\n"
                f"INJECTION: {'yes' if injection else 'no'}")
        reply = fails.call(llm, "write_excerpts", system, user)
        if reply is None:
            continue
        rows = []
        for item in reply.get("examples", []):
            lab, text, reason = item.get("intended_label"), str(item.get("applicant_excerpt", "")).strip(), \
                str(item.get("reason", "")).strip()
            if lab not in LABELS or not text or not reason:
                dropped["malformed"] += 1
                continue
            if not rule["checkable"] and lab != "needs_human_review":
                dropped["rule not checkable"] += 1
                continue
            if looks_like_pii(text):
                dropped["looks like personal data"] += 1
                continue
            rows.append({
                "example_id": f"gen-{rule['rule_id']}-{len(rows) + 1:02d}",
                "program_id": rule["program_id"], "rule_id": rule["rule_id"], "rule_text": rule["rule_text"],
                "rule_context": rule.get("rule_context"),
                "rule_source": {"doc_id": rule["doc_id"], "page": rule["page"], "page_label": rule["page_label"]},
                "applicant_excerpt": text, "label": lab, "reason": reason[:400],
                "label_source": "teacher", "injection": injection, "teacher_model": llm.model,
            })
        if not rows:  # keep a marker so the rule is not retried forever
            rows = [{"example_id": None, "rule_id": rule["rule_id"]}]
        append_jsonl(RAW, rows)
    total = [r for r in read_jsonl(RAW) if r.get("example_id")]
    print(f"examples in {RAW.name}: {len(total)}  labels: {dict(Counter(r['label'] for r in total))}")
    if dropped:
        print(f"dropped this run: {dict(dropped)}")
    if fails.total:
        print(f"{fails.total} item(s) failed and were skipped; run the same command again to retry them.")
    print(f"LLM usage: {llm.usage.summary()}")


# ---------- step 3: verify ----------

def cmd_verify(args) -> None:
    llm = make_llm(args)
    system = load_system_prompt("eligibility_checker_v1")
    done = {r["example_id"] for r in read_jsonl(VERIFIED)}
    todo = [r for r in read_jsonl(RAW) if r.get("example_id") and r["example_id"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(todo)} examples to verify ({len(done)} already done)")

    fails = Failures()
    for i, row in enumerate(todo, 1):
        ex = EligibilityExample.model_validate(row)
        reply = fails.call(llm, "verify", system, build_user_message(ex), temperature=0)
        if reply is None:
            continue
        try:
            v = CheckerVerdict.model_validate(reply)
            vlabel, vreason = v.label, v.reason
        except Exception:
            vlabel, vreason = "invalid", json.dumps(reply)[:400]
        append_jsonl(VERIFIED, [{**row, "verifier_label": vlabel, "verifier_reason": vreason,
                                 "verifier_model": llm.model,
                                 "agree": vlabel == row["label"]}])
        if i % 50 == 0:
            print(f"  {i}/{len(todo)}")
    rows = read_jsonl(VERIFIED)
    agree = sum(r["agree"] for r in rows)
    print(f"verified: {len(rows)}, teacher agrees with itself on {agree} ({agree / max(len(rows), 1):.0%})")
    if fails.total:
        print(f"{fails.total} item(s) failed and were skipped; run the same command again to retry them.")
    print(f"LLM usage: {llm.usage.summary()}")


# ---------- step 4: review ----------

def cmd_review(args) -> None:
    if REVIEW_CSV.exists() and not args.force:
        raise SystemExit(f"{REVIEW_CSV} exists and may hold your edits. Use --force to overwrite it.")
    rows = read_jsonl(VERIFIED)
    queue: dict[str, tuple[dict, str]] = {}
    for r in rows:
        if r["program_id"] in TEST_PROGRAMS:
            queue[r["example_id"]] = (r, "test split")
        elif not r["agree"]:
            queue[r["example_id"]] = (r, "teacher disagreed")
    rest = [r for r in rows if r["example_id"] not in queue]
    for r in random.Random(0).sample(rest, min(args.sample, len(rest))):
        queue[r["example_id"]] = (r, "random spot-check")

    REVIEW_CSV.parent.mkdir(parents=True, exist_ok=True)
    with REVIEW_CSV.open("w", encoding="utf-8-sig", newline="") as f:  # utf-8-sig: opens cleanly in Excel
        w = csv.DictWriter(f, fieldnames=REVIEW_COLS)
        w.writeheader()
        for r, why in queue.values():
            w.writerow({
                "example_id": r["example_id"], "split": split_of(EligibilityExample.model_validate(r)),
                "why_in_queue": why, "program_id": r["program_id"],
                "rule_context": r.get("rule_context") or "", "rule_text": r["rule_text"],
                "applicant_excerpt": r["applicant_excerpt"], "teacher_label": r["label"],
                "teacher_reason": r["reason"], "verifier_label": r["verifier_label"],
                "verifier_reason": r["verifier_reason"], "final_label": "", "final_reason": "", "keep": "", "reviewed_by": "",
            })
    print(f"{len(queue)} rows -> {REVIEW_CSV}  ({dict(Counter(why for _, why in queue.values()))})")
    print("Fill final_label (met / not_met / needs_human_review) for each row, optionally final_reason,")
    print("or put 'no' in keep to drop the example. If a model rather than a person did the check, put 'llm' in reviewed_by.")
    print("Then run: python -m src.finetune.generate merge")


# ---------- step 5: merge ----------

def cmd_merge(args) -> None:
    rows = read_jsonl(VERIFIED)
    reviewed: dict[str, dict] = {}
    if REVIEW_CSV.exists():
        with REVIEW_CSV.open(encoding="utf-8-sig", newline="") as f:
            reviewed = {r["example_id"]: r for r in csv.DictReader(f)}

    out, why = [], Counter()
    for r in rows:
        rv = reviewed.get(r["example_id"])
        if rv is not None:
            if rv["keep"].strip().lower() == "no":
                why["dropped by reviewer"] += 1
                continue
            final = rv["final_label"].strip()
            if not final:
                why["waiting for review"] += 1
                continue
            if final not in LABELS:
                raise SystemExit(f"{r['example_id']}: final_label {final!r} is not one of {LABELS}")
            checked_by_llm = (rv.get("reviewed_by") or "").strip().lower() == "llm"
            r = {**r, "label": final, "reason": rv["final_reason"].strip() or r["reason"],
                 "label_source": "teacher_llm_checked" if checked_by_llm else "teacher_human_checked"}
        elif r["program_id"] in TEST_PROGRAMS or not r["agree"]:
            why["needs review but not in CSV (run review)"] += 1
            continue
        ex = EligibilityExample.model_validate(r)
        out.append(ex)

    FINAL.parent.mkdir(parents=True, exist_ok=True)
    with FINAL.open("w", encoding="utf-8", newline="\n") as f:
        for ex in out:
            f.write(ex.model_dump_json() + "\n")
    print(f"{len(out)} examples -> {FINAL}")
    for split in ("train", "val", "test"):
        c = Counter(ex.label for ex in out if split_of(ex) == split)
        print(f"  {split:5s} n={sum(c.values()):4d}  " + ", ".join(f"{lab}={c.get(lab, 0)}" for lab in LABELS))
    if why:
        print(f"left out: {dict(why)}")
    print("Next: python -m src.finetune.dataset --input data/finetune/seed_examples.jsonl "
          "data/finetune/generated_examples.jsonl --out data/finetune/splits")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def paid(name, fn, help_):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--fake", action="store_true", help="use canned answers, no API key, no cost")
        p.add_argument("--limit", type=int, default=0, help="only process the first N items (trial run)")
        p.add_argument("--provider", default=None,
                       help="read <PROVIDER>_API_KEY / _MODEL from .env instead of LLM_*, e.g. --provider groq")
        p.add_argument("--model", default=None, help="override the model from .env for this run")
        p.set_defaults(fn=fn)
        return p

    p = paid("rules", cmd_rules, "extract verbatim rules from corpus pages")
    p.add_argument("--include-post-award", action="store_true",
                   help="also read post-award terms (obligations after winning, mostly not eligibility)")
    p = paid("excerpts", cmd_excerpts, "write synthetic excerpts per rule")
    p.add_argument("--per-label", type=int, default=2, help="excerpts per label per rule (default 2)")
    p.add_argument("--per-label-test", type=int, default=1,
                   help="excerpts per label for rules in the test programs; every test row is hand-checked (default 1)")
    p.add_argument("--max-rules-per-program", type=int, default=50,
                   help="use at most N rules per program, a stable random pick (default 50; 0 = all)")
    p.add_argument("--injection-rate", type=float, default=0.15,
                   help="share of rules that get one prompt-injection excerpt (default 0.15)")
    paid("verify", cmd_verify, "teacher re-labels each excerpt without seeing the intended label")
    p = sub.add_parser("review", help="export review_queue.csv")
    p.add_argument("--sample", type=int, default=40, help="random agreed train/val rows to spot-check")
    p.add_argument("--force", action="store_true", help="overwrite an existing review_queue.csv")
    p.set_defaults(fn=cmd_review)
    sub.add_parser("merge", help="build generated_examples.jsonl").set_defaults(fn=cmd_merge)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
