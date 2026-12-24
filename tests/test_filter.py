"""Hard filter and recommender, on the real program cards and synthetic profiles."""

import copy
import json
from datetime import date
from pathlib import Path

import pytest

from src.programs.cards import get_card, load_cards
from src.programs.filter import age_on, check_requirement, filter_program
from src.programs.recommend import recommend, window_of
from src.schemas.applicant import ApplicantProfile
from src.schemas.evidence import check_citations
from src.schemas.programs import Requirement

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples" / "applicants"
BASE_CHECK = json.loads((SAMPLES / "APP-SYN-001_check_one.json").read_text(encoding="utf-8"))
BASE_RECO = json.loads((SAMPLES / "APP-SYN-002_recommend.json").read_text(encoding="utf-8"))


def profile(base=BASE_CHECK, **changes) -> ApplicantProfile:
    """Copy a sample and apply dotted-path changes, e.g. personal__citizenships=['EG', 'GB']."""
    d = copy.deepcopy(base)
    for key, value in changes.items():
        node, parts = d, key.split("__")
        for part in parts[:-1]:
            node = node[int(part)] if part.isdigit() else node[part]
        last = parts[-1]
        node[int(last) if last.isdigit() else last] = value
    return ApplicantProfile.model_validate(d)


def outcome(p: ApplicantProfile, program_id: str, requirement_id: str) -> str:
    result = filter_program(p, get_card(program_id))
    return next(c.outcome for c in result.checks if c.requirement_id == f"{program_id}-{requirement_id}")


# ---------- helpers ----------


@pytest.mark.parametrize(
    "born, on, expected",
    [
        (date(2009, 8, 31), date(2027, 8, 31), 18),
        (date(2009, 9, 1), date(2027, 8, 31), 17),
        (date(2000, 2, 29), date(2027, 2, 28), 26),
    ],
)
def test_age_on(born, on, expected):
    assert age_on(born, on) == expected


# ---------- Chevening (closed cycle) ----------


def test_sample_check_one_passes_chevening():
    result = filter_program(profile(), get_card("chevening_scholarship"))
    assert result.outcome == "eligible_so_far"
    assert {c.outcome for c in result.checks} == {"pass"}


def test_dual_british_citizen_is_excluded():
    p = profile(personal__citizenships=["EG", "GB"])
    result = filter_program(p, get_card("chevening_scholarship"))
    assert result.outcome == "excluded"
    assert result.excluded_by == ["chevening_scholarship-no-british-citizenship"]


def test_uk_resident_is_excluded():
    p = profile(personal__country_of_residence="GB", personal__status_in_residence_country="temporary_visa")
    assert outcome(p, "chevening_scholarship", "not-uk-resident") == "fail"


def test_past_cycle_dates_never_exclude():
    # Graduated in 2025: fails the closed 2027-2028 cycle's dates, but the next cycle's dates move.
    p = profile(education__0__end_date="2025-06-30", work_experience__0__start_date="2025-09-01")
    result = filter_program(p, get_card("chevening_scholarship"))
    assert result.outcome == "needs_full_check"
    reasons = [c.reason for c in result.checks if c.outcome == "unknown"]
    assert len(reasons) == 2 and all("closed cycle" in r for r in reasons)


# ---------- Stipendium Hungaricum (open cycle) ----------


def sh(**changes) -> ApplicantProfile:
    return profile(goal__target_program_id="stipendium_hungaricum", goal__target_level="bachelor", **changes)


def test_under_18_is_excluded_from_bachelor():
    assert outcome(sh(personal__date_of_birth="2009-09-01"), "stipendium_hungaricum", "min-age") == "fail"
    assert outcome(sh(personal__date_of_birth="2009-08-31"), "stipendium_hungaricum", "min-age") == "pass"


def test_dance_exception_makes_age_unknown():
    p = sh(personal__date_of_birth="2010-01-01", goal__target_fields=["Contemporary Dance"])
    assert outcome(p, "stipendium_hungaricum", "min-age") == "unknown"


def test_age_rule_skipped_for_doctorate():
    p = profile(
        goal__target_program_id="stipendium_hungaricum",
        goal__target_level="doctorate",
        personal__date_of_birth="2009-09-01",
    )
    ids = [c.requirement_id for c in filter_program(p, get_card("stipendium_hungaricum")).checks]
    assert "stipendium_hungaricum-min-age" not in ids


def test_hungarian_dual_citizen_and_refugee_in_hungary_are_excluded():
    assert (
        outcome(sh(personal__citizenships=["EG", "HU"]), "stipendium_hungaricum", "no-hungarian-citizenship") == "fail"
    )
    refugee = sh(personal__country_of_residence="HU", personal__status_in_residence_country="refugee_or_protected")
    assert outcome(refugee, "stipendium_hungaricum", "no-protected-status") == "fail"
    elsewhere = sh(personal__country_of_residence="DE", personal__status_in_residence_country="refugee_or_protected")
    assert outcome(elsewhere, "stipendium_hungaricum", "no-protected-status") == "pass"


# ---------- Fulbright and Erasmus ----------


def test_fulbright_needs_completed_phd_and_residence_in_egypt():
    p = profile(goal__target_program_id="fulbright_egypt", goal__target_level="postdoc")
    assert outcome(p, "fulbright_egypt", "phd") == "fail"
    abroad = profile(
        goal__target_program_id="fulbright_egypt",
        goal__target_level="postdoc",
        personal__country_of_residence="AE",
        personal__status_in_residence_country="temporary_visa",
    )
    assert outcome(abroad, "fulbright_egypt", "resides-in-egypt") == "fail"


def test_erasmus_excludes_residents_of_russia():
    p = profile(
        goal__target_program_id="erasmus_mundus",
        personal__country_of_residence="RU",
        personal__status_in_residence_country="temporary_visa",
    )
    assert outcome(p, "erasmus_mundus", "not-resident-in-russia") == "fail"


# ---------- missing data is never a failure ----------


def test_missing_data_is_unknown():
    p = profile(work_experience=[], education=[])
    result = filter_program(p, get_card("chevening_scholarship"))
    unknown = {c.requirement_id for c in result.checks if c.outcome == "unknown"}
    assert {"chevening_scholarship-work-experience", "chevening_scholarship-degree-two-years"} <= unknown
    assert result.outcome == "needs_full_check"


# ---------- rule kinds not yet used by a card ----------


def req(rule: dict) -> Requirement:
    return Requirement.model_validate(
        {
            "requirement_id": "test-rule",
            "text": "A rule quoted from a call document.",
            "category": "other",
            "check_kind": "code",
            "rule": rule,
            "source": {"doc_id": "TEST", "page": 1, "page_label": "p. 1"},
        }
    )


def test_language_rule():
    rule = {
        "kind": "language_min",
        "any_of": [{"test": "ielts_academic", "min_score": 6.5}, {"test": "toefl_ibt", "min_score": 80}],
    }
    assert check_requirement(profile(), req(rule)).outcome == "pass"  # IELTS 7.0
    low = profile(language_tests__0__overall_score=6.0)
    assert check_requirement(low, req(rule)).outcome == "fail"
    other = profile(language_tests__0__test="duolingo", language_tests__0__overall_score=120)
    assert check_requirement(other, req(rule)).outcome == "unknown"
    expired = {**rule, "as_of": "2029-01-01", "max_age_years": 2}
    assert check_requirement(profile(), req(expired)).outcome == "unknown"


def test_grade_and_recency_rules():
    grade = {"kind": "min_grade", "level": "bachelor", "min_percent": 75}
    assert check_requirement(profile(), req(grade)).outcome == "pass"  # 81.5%
    assert check_requirement(profile(education__0__grade_percent=70), req(grade)).outcome == "fail"
    by_class = {"kind": "min_grade", "level": "bachelor", "min_classification": "excellent"}
    assert check_requirement(profile(), req(by_class)).outcome == "fail"  # very_good
    recency = {"kind": "degree_recency", "level": "bachelor", "max_years": 6, "as_of": "2027-01-15"}
    assert check_requirement(profile(), req(recency)).outcome == "fail"  # 2019 -> 7.5 years
    assert check_requirement(profile(education__0__end_date="2022-06-30"), req(recency)).outcome == "pass"


# ---------- every failure is properly cited ----------


def test_failures_cite_rule_and_form():
    p = profile(personal__citizenships=["EG", "GB", "HU", "US"])
    for card in load_cards().values():
        for check in filter_program(p, card).checks:
            if check.outcome == "fail":
                assert check_citations([e for e in check.evidence if e.kind == "form"], set(), p) == []


# ---------- recommender ----------


def test_recommend_sample():
    result = recommend(ApplicantProfile.model_validate(BASE_RECO))
    ids = [i.program_id for i in result.items]
    # Both open; Eiffel lists its fields and Computer science fits "Mathematics and Digital Technology".
    assert ids[:2] == ["france_eiffel", "stipendium_hungaricum"]
    assert "chevening_scholarship" in ids  # closed cycle: never excluded on dates
    assert not {"fulbright_egypt", "chevening_fellowship"} & set(ids)  # no master's level
    assert result.status == "completed" and result.excluded == []
    eiffel = result.items[0]
    assert eiffel.field_match == "match" and eiffel.rules_checked == 0
    assert "Mathematics and Digital Technology" in eiffel.why[1]


def test_recommend_lists_exclusions_and_handles_no_match():
    p = ApplicantProfile.model_validate(
        {**BASE_RECO, "personal": {**BASE_RECO["personal"], "citizenships": ["EG", "HU"]}}
    )
    result = recommend(p)
    assert "stipendium_hungaricum" in [e.program_id for e in result.excluded]
    associate = ApplicantProfile.model_validate(
        {**BASE_RECO, "goal": {**BASE_RECO["goal"], "target_level": "associate"}}
    )
    gks = next(e for e in recommend(associate).excluded if e.program_id == "gks_korea")
    assert gks.excluded_by == ["gks_korea-no-bachelor-holders"]  # already holds a bachelor's degree
    nobody = ApplicantProfile.model_validate({**BASE_RECO, "goal": {**BASE_RECO["goal"], "target_level": "secondary"}})
    empty = recommend(nobody)
    assert empty.items == [] and empty.message


def test_new_program_rules():
    # MEXT research (Egypt embassy): under 35 on 1 April 2027, i.e. born on or after 2 April 1992.
    def mext(born):
        return profile(goal__target_program_id="mext_japan", personal__date_of_birth=born)

    assert outcome(mext("1992-04-02"), "mext_japan", "research-age") == "pass"
    assert outcome(mext("1992-04-01"), "mext_japan", "research-age") == "unknown"  # closed cycle: cannot exclude
    # Fulbright master's: IELTS 7.0 passes; 6.0 fails; classification 'pass' fails the 'Good' minimum.
    fb = profile(goal__target_program_id="fulbright_egypt_masters")
    assert outcome(fb, "fulbright_egypt_masters", "english") == "pass"
    low = profile(goal__target_program_id="fulbright_egypt_masters", language_tests__0__overall_score=6.0)
    assert outcome(low, "fulbright_egypt_masters", "english") == "fail"
    weak = profile(goal__target_program_id="fulbright_egypt_masters", education__0__egyptian_classification="pass")
    assert outcome(weak, "fulbright_egypt_masters", "grade-good") == "fail"
    # Türkiye: Turkish dual citizens are excluded; master's applicants need 75% in their bachelor's.
    tr = profile(goal__target_program_id="turkiye_burslari", personal__citizenships=["EG", "TR"])
    assert outcome(tr, "turkiye_burslari", "no-turkish-citizens") == "fail"
    assert outcome(profile(goal__target_program_id="turkiye_burslari"), "turkiye_burslari", "grade-master") == "pass"


def test_review_fixes_for_new_cards():
    # MEXT research: '75% / GPA 3 out of 4' - either one qualifies.
    gpa_ok = profile(
        goal__target_program_id="mext_japan",
        education__0__grade_percent=74,
        education__0__gpa=3.2,
        education__0__gpa_scale=4.0,
    )
    assert outcome(gpa_ok, "mext_japan", "research-grade") == "pass"
    both_low = profile(
        goal__target_program_id="mext_japan",
        education__0__grade_percent=70,
        education__0__gpa=2.6,
        education__0__gpa_scale=4.0,
    )
    assert outcome(both_low, "mext_japan", "research-grade") == "fail"
    # TOEFL iBT from 2026 uses a 1-6 scale: never compared with an old 0-120 minimum.
    new_scale = profile(
        goal__target_program_id="fulbright_egypt_masters",
        language_tests__0__test="toefl_ibt",
        language_tests__0__overall_score=5.0,
    )
    assert outcome(new_scale, "fulbright_egypt_masters", "english") == "unknown"
    # Italy: living abroad temporarily is not checked in code (permanent residence may still be Egypt).
    abroad = profile(
        goal__target_program_id="invest_your_talent_italy",
        personal__country_of_residence="DE",
        personal__status_in_residence_country="temporary_visa",
    )
    ids = [c.requirement_id for c in filter_program(abroad, get_card("invest_your_talent_italy")).checks]
    assert "invest_your_talent_italy-permanent-residence" not in ids


def test_window_labels():
    cards, today = load_cards(), date(2026, 12, 21)
    assert window_of(cards["stipendium_hungaricum"], today)[0] == "open"
    assert window_of(cards["stipendium_hungaricum"], date(2027, 2, 1))[0] == "closed_next_window"
    assert window_of(cards["chevening_scholarship"], today)[0] == "closed_next_window"
    assert window_of(cards["daad"], today)[0] == "varies"
    upcoming = window_of(cards["turkiye_burslari"], today)
    assert upcoming[0] == "closed_next_window" and "2027-01-10" in upcoming[1]
    assert window_of(cards["turkiye_burslari"], date(2027, 1, 15))[0] == "open"


@pytest.mark.parametrize(
    "fields, expected",
    [
        (["Guidance and counselling"], "fail"),
        (["Abundance economics"], "fail"),
        (["Computer science"], "fail"),
        (["Dance"], "unknown"),
        (["Contemporary dance"], "unknown"),
    ],
)
def test_except_fields_match_whole_words(fields, expected):
    # Stipendium Hungaricum: under 18 on 31 Aug 2027 is excluded, except for Dance programmes.
    p = profile(goal__target_program_id="stipendium_hungaricum", goal__target_level="bachelor",
                goal__target_fields=fields, personal__date_of_birth="2010-01-01")
    assert outcome(p, "stipendium_hungaricum", "min-age") == expected


# ---------- citizenship lists: complete vs only partly in the corpus (Task 5) ----------


def test_citizenship_missing_from_a_partial_list_is_unknown_not_fail():
    r = req({"kind": "required_citizenship", "any_of": ["EG"], "list_complete": False})
    assert check_requirement(profile(), r).outcome == "pass"
    assert check_requirement(profile(personal__citizenships=["JO"]), r).outcome == "unknown"


def test_citizenship_missing_from_a_complete_list_fails():
    r = req({"kind": "required_citizenship", "any_of": ["EG"]})
    assert check_requirement(profile(personal__citizenships=["JO"]), r).outcome == "fail"


def test_gks_designated_countries_are_checked_exactly():
    assert outcome(profile(), "gks_korea", "designated-country") == "pass"
    assert outcome(profile(personal__citizenships=["JO"]), "gks_korea", "designated-country") == "pass"
    # p. 8: the UIC program "is open to all countries around the world", so a country missing from the
    # Embassy-track table is unknown, never a fail.
    assert outcome(profile(personal__citizenships=["FR"]), "gks_korea", "designated-country") == "unknown"


def test_chevening_eligible_country_passes_egyptians_and_never_fails_others():
    assert outcome(profile(), "chevening_scholarship", "eligible-country") == "pass"
    assert outcome(profile(personal__citizenships=["JO"]), "chevening_scholarship", "eligible-country") == "unknown"


def test_a_long_partial_list_is_summarised_in_the_reason():
    r = req({"kind": "required_citizenship", "any_of": ["EG", "JO", "MA", "SA", "IQ", "YE"], "list_complete": False})
    reason = check_requirement(profile(personal__citizenships=["FR"]), r).reason
    assert "6 listed countries" in reason and len(reason) < 160
