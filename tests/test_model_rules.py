"""Rules left for the model: which judgement rules a run must send to the tuned checker, with their evidence."""

import json
from pathlib import Path

import pytest

from src.programs.cards import load_cards
from src.programs.model_rules import rules_for_model
from src.programs.preflight import run_preflight
from src.rag.service import RetrievalService, retrieved_ids
from src.schemas.applicant import ApplicantProfile
from src.schemas.evidence import check_citations

CASES = Path(__file__).resolve().parents[1] / "eval" / "test_set" / "cases"
CARDS = load_cards()


@pytest.fixture(scope="module")
def service():
    return RetrievalService.load()


def _case(tc: str):
    result = run_preflight(json.loads((CASES / f"{tc}.json").read_text(encoding="utf-8"))["input"])
    if result.filter:
        ids = [result.filter.program_id]
    else:
        ids = [i.filter.program_id for i in result.recommendation.items]
    return result.profile, ids


def test_selected_grant_case_has_no_model_rule_once_chevening_country_is_exact(service):
    # TC-01 asks about Chevening (master): its only judgement rule was the eligible country (exact since Task 5).
    profile, ids = _case("TC-01")
    assert ids == ["chevening_scholarship"]
    assert rules_for_model(profile, ids, service) == []


def test_open_submission_case_counts_every_judgement_rule_for_its_level(service):
    profile, ids = _case("TC-17")
    checks = rules_for_model(profile, ids, service)
    assert len(checks) == 14  # 15 before Chevening's country rule became exact
    assert {c.program_id for c in checks} <= set(ids)


def test_a_rule_for_another_level_is_never_included(service):
    profile, _ = _case("TC-17")
    assert profile.goal.target_level == "master"
    checks = rules_for_model(profile, ["turkiye_burslari", "mext_japan"], service)
    ids = {c.requirement.requirement_id for c in checks}
    assert "turkiye_burslari-age-master" in ids
    assert "turkiye_burslari-age-undergraduate" not in ids
    assert "turkiye_burslari-age-doctorate" not in ids
    assert all(not c.requirement.applies_to_levels or "master" in c.requirement.applies_to_levels for c in checks)


def test_order_is_stable_and_follows_the_program_list(service):
    # Programs in the order given (the recommender's ranking), each program's rules in card order.
    profile, ids = _case("TC-17")
    got = [(c.program_id, c.requirement.requirement_id) for c in rules_for_model(profile, ids, service)]
    assert got == [(c.program_id, c.requirement.requirement_id) for c in rules_for_model(profile, ids, service)]
    expected = [(pid, r.requirement_id) for pid in ids for r in CARDS[pid].requirements
                if r.check_kind == "model" and (not r.applies_to_levels or "master" in r.applies_to_levels)]
    assert got == expected


def test_every_check_carries_cited_evidence_including_its_own_page(service):
    profile, ids = _case("TC-17")
    for c in rules_for_model(profile, ids, service):
        assert c.evidence, c.requirement.requirement_id
        pages = {(e.citation.doc_id, e.citation.page) for e in c.evidence}
        assert (c.requirement.source.doc_id, c.requirement.source.page) in pages
        cited = [e.citation for e in c.evidence]
        assert check_citations(cited, retrieved_ids(c.evidence), profile) == []


def test_unknown_program_is_rejected(service):
    profile, _ = _case("TC-17")
    with pytest.raises(ValueError, match="Unknown program"):
        rules_for_model(profile, ["no_such_program"], service)


def test_profile_type_is_required(service):
    with pytest.raises(TypeError):
        rules_for_model({"goal": {}}, ["daad"], service)
    assert isinstance(_case("TC-01")[0], ApplicantProfile)
