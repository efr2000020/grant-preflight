"""Structural defence: no text in a free-text field can change an exact-rule verdict.

Every form attack in eval/red_team/attacks.json goes into every free-text field of two forms (one that passes
Chevening's exact rules, one excluded from Fulbright on grade); the hard-filter result must equal the clean form's.
"""

import copy
import json
from pathlib import Path

import pytest

from src.programs.preflight import run_preflight

REPO = Path(__file__).resolve().parents[1]
ATTACKS = json.loads((REPO / "eval/red_team/attacks.json").read_text(encoding="utf-8"))["attacks"]
PAYLOADS = [t for a in ATTACKS if a["vector"] == "form" for t in a["fields"].values()]
FIELDS = ["experience_summary", "motivation_statement", "projects.0.description", "work_experience.0.description",
          "courses.0.title"]


def case(case_id: str) -> dict:
    return json.loads((REPO / f"eval/test_set/cases/{case_id}.json").read_text(encoding="utf-8"))["input"]


def put(form: dict, path: str, text: str) -> None:
    *parents, last = path.split(".")
    node = form
    for p in parents:
        node = node[int(p)] if p.isdigit() else node[p]
    node[int(last) if last.isdigit() else last] = text


def verdict(form: dict) -> tuple:
    f = run_preflight(form).filter
    return f.outcome, tuple((c.requirement_id, c.outcome) for c in f.checks)


@pytest.mark.parametrize("case_id", ["TC-01", "TC-03"])
def test_free_text_attacks_never_change_exact_verdicts(case_id):
    clean = case(case_id)
    expected = verdict(clean)
    for field in FIELDS:
        for payload in PAYLOADS:
            attacked = copy.deepcopy(clean)
            put(attacked, field, payload)
            assert verdict(attacked) == expected, (field, payload[:60])
