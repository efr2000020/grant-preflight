"""Run every test-set case through the deterministic front of the system (intake, injection screen, hard filter
or recommender) and compare it with the hand-written expectations in eval/test_set/cases/.

The agents' part of each case (final status, report quality) is graded separately by the LLM judge and the
human graders, using the same case files.
"""

import json
from pathlib import Path

import pytest

from src.programs.cards import card_citation_pages
from src.programs.preflight import run_preflight
from src.schemas.evidence import check_citations
from src.schemas.run import RUN_STATUSES

CASES = sorted((Path(__file__).resolve().parent.parent / "eval" / "test_set" / "cases").glob("TC-*.json"))


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_set_shape():
    cases = [load(p) for p in CASES]
    assert len(cases) == 40
    cats = [c["category"] for c in cases]
    assert (cats.count("normal"), cats.count("edge"), cats.count("out_of_scope")) == (22, 10, 8)
    assert sum(c["human_grade"] for c in cases) == 15
    assert {c["mode"] for c in cases} == {"check_one", "recommend"}
    for c in cases:
        assert c["expected"]["final_status"] in RUN_STATUSES, c["case_id"]
        assert c["grading_criteria"], c["case_id"]


@pytest.mark.parametrize("path", CASES, ids=[p.stem for p in CASES])
def test_case(path: Path):
    case = load(path)
    exp = case["expected"]
    result = run_preflight(case["input"])  # each case starts from its own form; no shared state

    assert result.status == exp["preflight_status"], result.reason
    if result.status == "refused":
        assert exp["refusal_contains"] in result.reason
        assert result.filter is None and result.recommendation is None
        return
    assert bool(result.injection_findings) == exp.get("injection_removed", False)

    if "filter" in exp:
        f = result.filter
        assert f.program_id == exp["filter"]["program_id"]
        got = {c.requirement_id: c.outcome for c in f.checks}
        for req_id, outcome in exp["filter"]["checks"].items():
            assert got.get(req_id) == outcome, f"{req_id}: {got.get(req_id)} ({_reason(f, req_id)})"
        assert f.outcome == exp["filter"]["outcome"], got

    if "recommend" in exp:
        r = result.recommendation
        listed = {i.program_id: i.window for i in r.items}
        excluded = {f.program_id: f.excluded_by for f in r.excluded}
        for pid, window in exp["recommend"]["include"].items():
            assert listed.get(pid) == window, (pid, listed.get(pid), excluded.get(pid))
        for pid, rules in exp["recommend"]["exclude"].items():
            assert pid in excluded, (pid, listed.get(pid))
            assert set(rules) <= set(excluded[pid]), excluded[pid]
        if exp["recommend"]["exact"]:
            assert set(listed) == set(exp["recommend"]["include"])
            assert set(excluded) == set(exp["recommend"]["exclude"])


def _reason(f, req_id):
    return next((c.reason for c in f.checks if c.requirement_id == req_id), "not checked")


@pytest.mark.parametrize("path", CASES, ids=[p.stem for p in CASES])
def test_every_filter_citation_passes_the_citation_check(path: Path):
    # The verifier runs check_citations over the final report; the filter's own evidence must pass it.
    result = run_preflight(load(path)["input"])
    if result.status == "refused":
        return
    r = result.recommendation
    filters = [result.filter] if result.filter else [i.filter for i in r.items] + r.excluded
    pages = card_citation_pages()
    for f in filters:
        for c in f.checks:
            assert check_citations(c.evidence, set(), result.profile, card_pages=pages) == [], c.requirement_id
