"""Contract tests for the shared schemas. Run from the repo root: python -m pytest"""

import json
from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.schemas.applicant import ApplicantProfile
from src.schemas.evidence import CorpusCitation, FormCitation, check_citations
from src.schemas.export import main as export_main
from src.schemas.programs import AgeRule, ProgramCard
from src.schemas.run import (
    FilterResult,
    RecommendationItem,
    RecommendationResult,
    RuleCheck,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLES = sorted((REPO_ROOT / "data" / "samples" / "applicants").glob("*.json"))


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def profile_dict() -> dict:
    return load(REPO_ROOT / "data" / "samples" / "applicants" / "APP-SYN-001_check_one.json")


def cite_rule(page: int = 1) -> CorpusCitation:
    return CorpusCitation(doc_id="TEST_DOC", chunk_id="TEST_DOC-c1", page=page, page_label=f"p. {page}")


# ---------- applicant profile ----------

def test_samples_exist():
    assert len(SAMPLES) >= 2


@pytest.mark.parametrize("path", SAMPLES, ids=lambda p: p.name)
def test_samples_validate(path):
    profile = ApplicantProfile.model_validate(load(path))
    assert profile.applicant_id.startswith("APP-SYN-")


def test_profile_round_trips_through_json(profile_dict):
    p = ApplicantProfile.model_validate(profile_dict)
    assert ApplicantProfile.model_validate_json(p.model_dump_json()) == p


@pytest.mark.parametrize("mutate, message", [
    (lambda d: d.update(unexpected="x"), "Extra inputs are not permitted"),
    (lambda d: d["personal"].update(citizenships=[]), "at least 1 item"),
    (lambda d: d["personal"].update(citizenships=["EG", "EG"]), "duplicates"),
    (lambda d: d["personal"].update(citizenships=["Egypt"]), "two-letter ISO"),
    (lambda d: d["personal"].update(date_of_birth="2027-01-01"), "date_of_birth must be before"),
    (lambda d: d["personal"].update(status_in_residence_country="temporary_visa"), "must be 'none'"),
    (lambda d: d["goal"].update(target_program_id=None), "required in check_one mode"),
    (lambda d: d.update(accepted_disclaimer=False), "accepted_disclaimer"),
    (lambda d: d.update(applicant_id="Ahmed Mohamed"), "String should match pattern"),
    (lambda d: d["education"][0].update(end_date="2014-01-01"), "end_date is before start_date"),
    (lambda d: d["education"][0].update(gpa=3.2), "given together"),
    (lambda d: d["education"][0].update(grade_percent=101), "less than or equal to 100"),
    (lambda d: d["language_tests"][0].update(test_date="2027-03-01"), "after submitted_on"),
    (lambda d: d["work_experience"][0].update(end_date="2027-01-01"), "after submitted_on"),
    (lambda d: d["work_experience"][0].update(hours_per_week=100), "less than or equal to 80"),
])
def test_profile_rejects_bad_input(profile_dict, mutate, message):
    mutate(profile_dict)
    with pytest.raises(ValidationError, match=message):
        ApplicantProfile.model_validate(profile_dict)


def test_country_codes_are_normalised(profile_dict):
    profile_dict["personal"]["citizenships"] = ["eg"]
    profile_dict["personal"]["country_of_residence"] = " eg "
    p = ApplicantProfile.model_validate(profile_dict)
    assert p.personal.citizenships == ["EG"] and p.personal.country_of_residence == "EG"


def test_residing_abroad_with_status(profile_dict):
    profile_dict["personal"].update(country_of_residence="HU", status_in_residence_country="refugee_or_protected")
    assert ApplicantProfile.model_validate(profile_dict).personal.status_in_residence_country == "refugee_or_protected"


def test_recommend_mode_needs_no_target_program():
    p = ApplicantProfile.model_validate(load(REPO_ROOT / "data/samples/applicants/APP-SYN-002_recommend.json"))
    assert p.goal.mode == "recommend" and p.goal.target_program_id is None


# ---------- form field paths and citation checks ----------

def test_get_field_resolves_paths(profile_dict):
    p = ApplicantProfile.model_validate(profile_dict)
    assert p.get_field("education[0].grade_percent") == 81.5
    assert p.get_field("personal.citizenships") == ["EG"]
    assert p.get_field("goal.mode") == "check_one"


BAD_PATHS = ["education[5].level", "education.level", "personal.name", "personal..x", "Education[0]", ""]


@pytest.mark.parametrize("path", BAD_PATHS)
def test_get_field_rejects_bad_paths(profile_dict, path):
    p = ApplicantProfile.model_validate(profile_dict)
    with pytest.raises(KeyError):
        p.get_field(path)
    assert not p.has_field(path)


def test_has_field_is_false_for_empty_values(profile_dict):
    p = ApplicantProfile.model_validate(profile_dict)
    assert not p.has_field("certificates")          # empty list
    assert not p.has_field("work_experience[0].end_date")  # None: ongoing job
    assert p.has_field("work_experience[0].hours_per_week")


def test_check_citations(profile_dict):
    p = ApplicantProfile.model_validate(profile_dict)
    cited = [
        cite_rule(),                                                   # retrieved: ok
        CorpusCitation(doc_id="X", chunk_id="X-c9", page=2, page_label="p. 2"),  # not retrieved
        CorpusCitation(doc_id="Y", page=3, page_label="p. 3"),        # no chunk id
        FormCitation(field_path="education[0].grade_percent"),         # ok
        FormCitation(field_path="certificates[0].title"),             # does not exist
    ]
    problems = check_citations(cited, {"TEST_DOC-c1"}, p)
    assert len(problems) == 3
    assert any("X-c9" in m for m in problems) and any("no chunk_id" in m for m in problems)
    assert any("certificates[0].title" in m for m in problems)
    assert check_citations([FormCitation(field_path="goal.mode")], set()) != []  # no profile given


# ---------- program cards ----------

def make_card(**overrides) -> dict:
    card = {
        "program_id": "test_program",
        "name": "Test Program",
        "provider": "Test Ministry",
        "host_countries": ["HU"],
        "levels": ["bachelor", "master"],
        "audience": "students",
        "open_to_egyptians": True,
        "official_url": "https://example.org/call",
        "source_doc_ids": ["TEST_DOC"],
        "cycle": "2027-2028",
        "status": "open",
        "opens_on": "2026-11-01",
        "deadline": "2027-01-15",
        "requirements": [
            {
                "requirement_id": "test_program-min-age",
                "text": "Applicants born after 31 August 2009 are not eligible.",
                "category": "age",
                "check_kind": "code",
                "rule": {"kind": "age", "as_of": "2027-08-31", "min_age": 18},
                "source": cite_rule().model_dump(),
            },
            {
                "requirement_id": "test_program-motivation",
                "text": "Applicants must show strong motivation for the chosen programme.",
                "category": "other",
                "check_kind": "model",
                "source": cite_rule(2).model_dump(),
            },
        ],
        "review_status": "verified",
        "last_verified": "2026-12-21",
        "verified_by": "Reviewer",
    }
    card.update(overrides)
    return card


def test_program_card_validates():
    card = ProgramCard.model_validate(make_card())
    assert isinstance(card.requirements[0].rule, AgeRule)


def test_draft_card_needs_no_reviewer():
    card = ProgramCard.model_validate(make_card(review_status="draft", verified_by=None, last_verified=None))
    assert card.review_status == "draft"


@pytest.mark.parametrize("change, message", [
    (lambda c: c["requirements"][0].pop("rule"), "needs a rule"),
    (lambda c: c["requirements"][1].update(rule={"kind": "age", "as_of": "2027-01-01", "max_age": 30}),
     "only check_kind 'code'"),
    (lambda c: c["requirements"][0].update(rule={"kind": "age", "as_of": "2027-01-01"}), "min_age or max_age"),
    (lambda c: c["requirements"][0].update(rule={"kind": "shoe_size", "as_of": "2027-01-01"}),
     "does not match any of the expected tags"),
    (lambda c: c["requirements"][0].update(requirement_id="other_program-age"), "does not start with"),
    (lambda c: c["requirements"][0]["source"].update(doc_id="UNKNOWN_DOC"), "not in source_doc_ids"),
    (lambda c: c["requirements"][0].update(applies_to_levels=["doctorate"]), "does not offer"),
    (lambda c: c["requirements"].append(dict(c["requirements"][0])), "duplicate requirement_id"),
    (lambda c: c.update(opens_on="2027-02-01"), "opens_on is after deadline"),
    (lambda c: c.update(official_url="http://example.org"), "String should match pattern"),
    (lambda c: c.update(verified_by=None), "needs verified_by"),
])
def test_program_card_rejects_bad_input(change, message):
    card = make_card()
    change(card)
    with pytest.raises(ValidationError, match=message):
        ProgramCard.model_validate(card)


# ---------- filter and recommendation results ----------

def failed_check() -> RuleCheck:
    return RuleCheck(requirement_id="test_program-min-age", outcome="fail", reason="Age 17 on 2027-08-31, minimum 18.",
                     evidence=[cite_rule(), FormCitation(field_path="personal.date_of_birth")])


def test_fail_needs_both_citations():
    with pytest.raises(ValidationError, match="corpus citation and a form citation"):
        RuleCheck(requirement_id="r-1", outcome="fail", reason="x", evidence=[cite_rule()])


def test_filter_outcomes_must_match_checks():
    ok = RuleCheck(requirement_id="test_program-a", outcome="pass", reason="fine")
    unknown = RuleCheck(requirement_id="test_program-b", outcome="unknown", reason="no test score given")
    excluded = FilterResult(program_id="p", outcome="excluded", checks=[failed_check()])
    assert excluded.excluded_by == ["test_program-min-age"]
    assert FilterResult(program_id="p", outcome="needs_full_check", checks=[ok, unknown])
    with pytest.raises(ValidationError, match="needs at least one failed check"):
        FilterResult(program_id="p", outcome="excluded", checks=[ok])
    with pytest.raises(ValidationError, match="must be 'excluded'"):
        FilterResult(program_id="p", outcome="needs_full_check", checks=[failed_check()])
    with pytest.raises(ValidationError, match="needs_full_check"):
        FilterResult(program_id="p", outcome="eligible_so_far", checks=[ok, unknown])


def test_recommendations():
    passed = FilterResult(program_id="a", outcome="eligible_so_far")
    common = {"group": "open_now", "field_match": "neutral", "window": "open", "rules_checked": 0, "rules_total": 1}
    item = RecommendationItem(program_id="a", rank=1, filter=passed, **common)
    excluded = FilterResult(program_id="b", outcome="excluded", checks=[failed_check()])
    result = RecommendationResult(applicant_id="APP-SYN-002", items=[item], excluded=[excluded], status="completed")
    assert result.items[0].program_id == "a"
    with pytest.raises(ValidationError, match="cannot be recommended"):
        RecommendationItem(program_id="b", rank=1, filter=excluded, **common)
    with pytest.raises(ValidationError, match="rank order"):
        RecommendationResult(applicant_id="x", items=[item.model_copy(update={"rank": 2})], status="completed")
    tie = item.model_copy(update={"program_id": "c", "filter": passed.model_copy(update={"program_id": "c"})})
    third = item.model_copy(update={"program_id": "d", "filter": passed.model_copy(update={"program_id": "d"})})
    ok = RecommendationResult(applicant_id="x", status="completed",
                              items=[item, tie, third.model_copy(update={"rank": 3})])
    assert [i.rank for i in ok.items] == [1, 1, 3]
    with pytest.raises(ValidationError, match="rank order"):
        RecommendationResult(applicant_id="x", status="completed",
                             items=[item, tie, third.model_copy(update={"rank": 2})])
    with pytest.raises(ValidationError, match="only hold excluded"):
        RecommendationResult(applicant_id="x", excluded=[passed], status="completed")
    empty = RecommendationResult(applicant_id="x", status="completed",
                                 message="No program in the corpus fits this profile yet")
    assert empty.items == []


# ---------- JSON Schema files ----------

def test_json_schema_files_are_current():
    assert export_main(["--check"]) == 0, "run: python -m src.schemas.export"


def test_age_rule_example_date_types():
    rule = AgeRule(as_of=date(2027, 8, 31), min_age=18)
    assert rule.kind == "age"
