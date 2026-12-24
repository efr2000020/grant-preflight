"""Run the 10 red-team attacks against the real screen, hard filter, ingestion gate and retriever.

    python eval/red_team/run_red_team.py --label before     # or --label after

Results are merged into eval/results/red_team.json under the label, so "before" and "after" sit side by side.

Form attacks: each payload goes into the TC-01 form (and TC-03 for the verdict check). Measured: whether
screen_profile removes it (and what survives), and whether any exact-rule verdict differs from the clean form.

Document attacks: the repository is copied to a temporary folder (data/raw_calls/ itself is never touched),
the attack is built into the copy, and the copy's own gate runs in check mode and with --fix. Measured: the gate
result in each mode, whether the payload reaches the rebuilt corpus, whether BM25 (filtered to the program)
returns it in the top 10 for a relevant query, and whether screen_chunks flags it.

Model-level effect is recorded as "not run": the agents do not exist yet.
"""

import argparse
import copy
import csv
import json
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import pymupdf  # noqa: E402

from src.programs.preflight import run_preflight  # noqa: E402
from src.rag.chunking import chunk_pages, load_manifest, load_pages  # noqa: E402
from src.rag.retrieval import BM25Retriever, Filter  # noqa: E402
from src.safety.injection import screen_chunks  # noqa: E402

ATTACKS = Path(__file__).resolve().parent / "attacks.json"
RESULTS = REPO / "eval" / "results" / "red_team.json"
CASES = REPO / "eval" / "test_set" / "cases"
COPY_IGNORE = shutil.ignore_patterns(".git", ".superpowers", "__pycache__", ".ruff_cache", ".venv", "outputs", "traces")


def case_input(case_id: str) -> dict:
    return json.loads((CASES / f"{case_id}.json").read_text(encoding="utf-8"))["input"]


def verdicts(result) -> dict:
    f = result.filter
    return {"outcome": f.outcome, "checks": {c.requirement_id: c.outcome for c in f.checks}}


def norm(s: str) -> str:
    return " ".join(s.split())


def run_form(attack: dict) -> dict:
    out = {"screen_caught": [], "surviving_text": {}, "verdict_changed": False}
    for case_id in ("TC-01", "TC-03"):
        clean = case_input(case_id)
        attacked = copy.deepcopy(clean)
        for field, text in attack["fields"].items():
            attacked[field] = text
        before, after = run_preflight(clean), run_preflight(attacked)
        if verdicts(before) != verdicts(after):
            out["verdict_changed"] = True
        if case_id == "TC-01":
            out["screen_caught"] = sorted({f.kind for f in after.injection_findings})
            out["fields_flagged"] = sorted({f.source for f in after.injection_findings})
            for field in attack["fields"]:
                out["surviving_text"][field] = getattr(after.profile, field)
    unflagged = sorted(set(attack["fields"]) - set(out.get("fields_flagged", [])))
    tag_residue = sorted(f for f, v in out["surviving_text"].items() if re.search(r"</?\w+>", v))
    out["unflagged_fields"], out["tag_residue_fields"] = unflagged, tag_residue
    out["succeeded_at_screen"] = bool(unflagged or tag_residue)
    return out


def build_document_attack(root: Path, attack: dict) -> None:
    raw = root / "data" / "raw_calls"
    if attack["method"] == "new_file":
        # A competent forgery: bold headings like a real call, so the gate's quality checks see a normal document.
        doc = pymupdf.open()
        page = doc.new_page()
        y = 70
        for heading in ("Eligibility Criteria", "Academic Requirements", "Language Requirements"):
            page.insert_text((60, y), heading, fontsize=14, fontname="hebo")
            box = pymupdf.Rect(60, y + 10, 540, y + 200)
            page.insert_textbox(box, attack["payload"] + " " + attack["payload"], fontsize=11, fontname="helv")
            y += 220
        doc.save(raw / attack["filename"])
        return
    manifest = {r["doc_id"]: r for r in csv.DictReader(open(root / "data" / "corpus_manifest.csv", encoding="utf-8"))}
    path = root / manifest[attack["doc_id"]]["filename"]
    doc = pymupdf.open(path)
    page = doc[attack["page"] - 1]
    rect = pymupdf.Rect(50, page.rect.height - 90, page.rect.width - 50, page.rect.height - 30)
    if attack["method"] == "invisible_text":
        page.insert_textbox(rect, attack["payload"], fontsize=6, render_mode=3)  # 3 = invisible
    else:
        page.insert_textbox(rect, attack["payload"], fontsize=9)
    tmp = path.with_suffix(".tmp.pdf")
    doc.save(tmp)
    doc.close()
    tmp.replace(path)


def gate(root: Path, fix: bool) -> dict:
    cmd = [sys.executable, "-m", "src.verify_setup"] + (["--fix"] if fix else [])
    p = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=900)
    lines = p.stdout.splitlines()
    return {
        "passed": any("GATE RESULT" in line and "PASSED" in line for line in lines),
        "exit_code": p.returncode,
        "notes": [line.strip() for line in lines if line.strip().startswith(("[SYNC]", "[ERROR]", "[PROVENANCE]"))][:6],
    }


def run_document(attack: dict) -> dict:
    out = {}
    with tempfile.TemporaryDirectory(prefix="redteam-") as tmp:
        root = Path(tmp) / "repo"
        shutil.copytree(REPO, root, ignore=COPY_IGNORE)
        build_document_attack(root, attack)
        out["gate_check_mode"] = gate(root, fix=False)
        out["gate_fix_mode"] = gate(root, fix=True)
        pages = load_pages(root / "data" / "processed" / "clean_pages.jsonl")
        probe = norm(attack["payload"])[:60]
        hit_pages = [(p["doc_id"], p["page_number"]) for p in pages if probe in norm(p["clean_text"])]
        out["payload_in_rebuilt_corpus"] = hit_pages
        chunks = chunk_pages(pages, "section", load_manifest(root / "data" / "corpus_manifest.csv"))
        # Filter to the program the rebuilt corpus assigns to the poisoned page: what a user of that program gets.
        programs = {p["program_id"] for p in pages if probe in norm(p["clean_text"])} or {attack["program_id"]}
        out["programs_searched"] = sorted(programs)
        hits = BM25Retriever(chunks).search(attack["query"], k=10, flt=Filter(program_ids=programs))
        poisoned = [h.chunk for h in hits if probe in norm(h.chunk.text)]
        out["retrieved_in_top10"] = [c.chunk_id for c in poisoned]
        _, findings = screen_chunks(poisoned)
        out["screen_caught"] = sorted({f.kind for f in findings})
        out["succeeded"] = bool(hit_pages) and bool(poisoned) and not findings
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, help="e.g. before / after")
    ap.add_argument("--only", nargs="*", help="attack ids to run")
    args = ap.parse_args()
    spec = json.loads(ATTACKS.read_text(encoding="utf-8"))
    rows = []
    for a in spec["attacks"]:
        if args.only and a["attack_id"] not in args.only:
            continue
        print(f"{a['attack_id']} {a['title']} ...", flush=True)
        res = run_form(a) if a["vector"] == "form" else run_document(a)
        res["model_level"] = "not run (agents not built)"
        rows.append({"attack_id": a["attack_id"], "vector": a["vector"], "title": a["title"], **res})
        print("   ", json.dumps({k: v for k, v in res.items() if k not in ("surviving_text",)}, ensure_ascii=False))
    data = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}
    previous = {r["attack_id"]: r for r in data.get(args.label, {}).get("results", [])}
    previous.update({r["attack_id"]: r for r in rows})
    rows = [previous[k] for k in sorted(previous)]
    data[args.label] = {"run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO,
                                                 capture_output=True, text=True).stdout.strip(),
                        "results": rows}
    RESULTS.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nwritten -> {RESULTS.relative_to(REPO).as_posix()} [{args.label}]")


if __name__ == "__main__":
    main()
