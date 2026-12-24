"""Hard filter: run a program card's code rules against an applicant profile.

The filter only rules a program out when it is certain:
- `fail`: the form clearly breaks a cited code rule. It cites the rule's page and the form field.
- `unknown`: the form lacks the data, or the rule has an exception the form cannot settle.
- `pass`: the form meets the rule.

Model and human requirements are not checked here; the full check handles them. All dates are
judged against the rule's own `as_of` date and the profile's `submitted_on`, never the clock.
"""

import re
from datetime import date

from src.schemas.applicant import ApplicantProfile, Degree
from src.schemas.common import CLASSIFICATION_ORDER, DEGREE_ORDER
from src.schemas.evidence import FormCitation
from src.schemas.programs import (
    AgeRule,
    DegreeRecencyRule,
    ExcludedCitizenshipRule,
    ExcludedResidenceRule,
    ExcludedStatusRule,
    GradeRule,
    LanguageRule,
    MaxDegreeRule,
    MinDegreeRule,
    ProgramCard,
    RequiredCitizenshipRule,
    Requirement,
    ResidenceRule,
    WorkExperienceRule,
)
from src.schemas.run import FilterResult, RuleCheck

Outcome = tuple[str, str, list[str]]  # (pass | fail | unknown, reason, form field paths used)


def age_on(born: date, on: date) -> int:
    return on.year - born.year - ((on.month, on.day) < (born.month, born.day))


def years_between(start: date, end: date) -> float:
    return (end - start).days / 365.25


def _countries(codes: list[str]) -> str:
    return ", ".join(codes)


# ---------- one function per rule kind ----------


def _age(p: ApplicantProfile, r: AgeRule) -> Outcome:
    fields = ["personal.date_of_birth"]
    targets = " ".join(p.goal.target_fields).lower()
    # Whole words only: "Guidance" or "Abundance" must not count as "dance".
    hit = next((k for k in r.except_fields if re.search(rf"\b{re.escape(k.lower())}\b", targets)), None)
    if hit:
        return (
            "unknown",
            f"The age limit does not apply to '{hit}' programmes, which this applicant targets.",
            fields + ["goal.target_fields"],
        )
    age = age_on(p.personal.date_of_birth, r.as_of)
    if r.min_age is not None and age < r.min_age:
        return "fail", f"Age {age} on {r.as_of}; the minimum is {r.min_age}.", fields
    if r.max_age is not None and age > r.max_age:
        return "fail", f"Age {age} on {r.as_of}; the maximum is {r.max_age}.", fields
    return "pass", f"Age {age} on {r.as_of} is within the limit.", fields


def _required_citizenship(p: ApplicantProfile, r: RequiredCitizenshipRule) -> Outcome:
    held = set(p.personal.citizenships)
    if held & set(r.any_of):
        return "pass", f"Holds {_countries(sorted(held & set(r.any_of)))} citizenship.", ["personal.citizenships"]
    if not r.list_complete:
        return (
            "unknown",
            (f"The documents only confirm "
             f"{_countries(r.any_of) if len(r.any_of) <= 5 else f'{len(r.any_of)} listed countries'}; "
             f"{_countries(p.personal.citizenships)} is not "
             "listed in them, so check the official country list."),
            ["personal.citizenships"],
        )
    return (
        "fail",
        f"Needs citizenship of {_countries(r.any_of)}; holds {_countries(p.personal.citizenships)}.",
        ["personal.citizenships"],
    )


def _excluded_citizenship(p: ApplicantProfile, r: ExcludedCitizenshipRule) -> Outcome:
    bad = sorted(set(p.personal.citizenships) & set(r.countries))
    if bad:
        return (
            "fail",
            f"Holds {_countries(bad)} citizenship, which the call excludes (dual citizens included).",
            ["personal.citizenships"],
        )
    return "pass", f"Holds no {_countries(r.countries)} citizenship.", ["personal.citizenships"]


def _excluded_status(p: ApplicantProfile, r: ExcludedStatusRule) -> Outcome:
    fields = ["personal.status_in_residence_country", "personal.country_of_residence"]
    status, country = p.personal.status_in_residence_country, p.personal.country_of_residence
    in_scope = not r.in_countries or country in r.in_countries
    if status in r.statuses and in_scope:
        return "fail", f"Has '{status}' status in {country}, which the call excludes.", fields
    return "pass", "No excluded residence or protection status is recorded.", fields


def _residence(p: ApplicantProfile, r: ResidenceRule) -> Outcome:
    country = p.personal.country_of_residence
    if country in r.any_of:
        return "pass", f"Lives in {country}.", ["personal.country_of_residence"]
    return "fail", f"Must live in {_countries(r.any_of)}; lives in {country}.", ["personal.country_of_residence"]


def _excluded_residence(p: ApplicantProfile, r: ExcludedResidenceRule) -> Outcome:
    country = p.personal.country_of_residence
    if country in r.countries:
        return "fail", f"Lives in {country}, which the call excludes.", ["personal.country_of_residence"]
    return "pass", f"Does not live in {_countries(r.countries)}.", ["personal.country_of_residence"]


def _at_or_above(level: str, degrees: list[Degree]) -> list[tuple[int, Degree]]:
    return [(i, d) for i, d in enumerate(degrees) if DEGREE_ORDER[d.level] >= DEGREE_ORDER[level]]


def _min_degree(p: ApplicantProfile, r: MinDegreeRule) -> Outcome:
    if not p.education:
        return "unknown", "No education is listed on the form.", ["education"]
    candidates = _at_or_above(r.level, p.education)
    if r.completed_by is None:
        done = [(i, d) for i, d in candidates if d.completed]
        if done:
            i, d = done[0]
            return (
                "pass",
                f"Holds a completed {d.level} degree.",
                [f"education[{i}].level", f"education[{i}].completed"],
            )
        return (
            "fail",
            f"A completed {r.level} degree (or higher) is required; none is listed as completed.",
            ["education"],
        )
    in_time = [(i, d) for i, d in candidates if d.end_date <= r.completed_by]
    if in_time:
        i, d = in_time[0]
        state = "completed" if d.completed else "expected to complete"
        return (
            "pass",
            f"{d.level.capitalize()} {state} on {d.end_date}, by {r.completed_by}.",
            [f"education[{i}].level", f"education[{i}].end_date"],
        )
    return "fail", f"A {r.level} degree (or higher) finished by {r.completed_by} is required; none is.", ["education"]


def _max_degree(p: ApplicantProfile, r: MaxDegreeRule) -> Outcome:
    held = [(i, d) for i, d in _at_or_above(r.level, p.education) if d.completed]
    if held:
        i, d = held[0]
        return (
            "fail",
            f"Already holds a completed {d.level} degree; the call excludes {r.level} holders.",
            [
                f"education[{i}].level",
                f"education[{i}].completed",
            ],
        )
    if not p.education:
        return "unknown", "No education is listed on the form.", ["education"]
    return "pass", f"Holds no completed {r.level} degree (or higher).", ["education"]


def _degree_recency(p: ApplicantProfile, r: DegreeRecencyRule) -> Outcome:
    at_level = [(i, d) for i, d in enumerate(p.education) if d.level == r.level and d.completed]
    if not at_level:
        return "unknown", f"No completed {r.level} degree is listed.", ["education"]
    i, d = max(at_level, key=lambda x: x[1].end_date)
    yrs = years_between(d.end_date, r.as_of)
    path = [f"education[{i}].end_date"]
    if yrs > r.max_years:
        return (
            "fail",
            f"{d.level.capitalize()} completed {yrs:.1f} years before {r.as_of}; the limit is {r.max_years:g}.",
            path,
        )
    return "pass", f"{d.level.capitalize()} completed {yrs:.1f} years before {r.as_of}.", path


def _min_grade(p: ApplicantProfile, r: GradeRule) -> Outcome:
    at_level = [(i, d) for i, d in enumerate(p.education) if d.level == r.level and d.completed]
    if not at_level:
        return "unknown", f"No completed {r.level} degree is listed.", ["education"]
    i, d = max(at_level, key=lambda x: x[1].end_date)
    # Each threshold the rule gives is an alternative: meeting any one passes; failing needs every
    # threshold the form can be compared with to be missed.
    results: list[tuple[bool, str, str]] = []
    if r.min_percent is not None and d.grade_percent is not None:
        results.append(
            (
                d.grade_percent >= r.min_percent,
                f"grade {d.grade_percent:g}% (minimum {r.min_percent:g}%)",
                f"education[{i}].grade_percent",
            )
        )
    if r.min_gpa_4 is not None and d.gpa is not None:
        on_4 = d.gpa / d.gpa_scale * 4
        results.append(
            (
                on_4 >= r.min_gpa_4,
                f"GPA {d.gpa:g}/{d.gpa_scale:g} = {on_4:.2f}/4 (minimum {r.min_gpa_4:g}/4)",
                f"education[{i}].gpa",
            )
        )
    if r.min_classification is not None and d.egyptian_classification is not None:
        ok = CLASSIFICATION_ORDER[d.egyptian_classification] >= CLASSIFICATION_ORDER[r.min_classification]
        results.append(
            (
                ok,
                f"classification '{d.egyptian_classification}' (minimum '{r.min_classification}')",
                f"education[{i}].egyptian_classification",
            )
        )
    if not results:
        return "unknown", "The form does not give the grade in the form this rule uses.", [f"education[{i}]"]
    passed = [x for x in results if x[0]]
    if passed:
        return "pass", f"Meets the minimum: {passed[0][1]}.", [passed[0][2]]
    return "fail", "Below the minimum: " + "; ".join(x[1] for x in results) + ".", [x[2] for x in results]


def _new_toefl_scale(t) -> bool:
    """TOEFL iBT tests from 21 Jan 2026 report a 1-6 band score, not 0-120 (GKS-U 2027 guidelines, p. 20)."""
    return t.test == "toefl_ibt" and t.overall_score <= 6


def _language(p: ApplicantProfile, r: LanguageRule) -> Outcome:
    if not p.language_tests:
        return "unknown", "No language test is listed.", ["language_tests"]
    as_of = r.as_of or p.submitted_on
    valid = [
        (i, t)
        for i, t in enumerate(p.language_tests)
        if (r.max_age_years is None or years_between(t.test_date, as_of) <= r.max_age_years) and not _new_toefl_scale(t)
    ]
    for opt in r.any_of:
        for i, t in valid:
            if t.test == opt.test and t.overall_score >= opt.min_score:
                return (
                    "pass",
                    f"{t.test} {t.overall_score:g} meets the minimum of {opt.min_score:g}.",
                    [f"language_tests[{i}].overall_score"],
                )
    listed = {o.test for o in r.any_of}
    relevant = [(i, t) for i, t in valid if t.test in listed]
    if relevant:
        i, t = relevant[0]
        need = next(o.min_score for o in r.any_of if o.test == t.test)
        return (
            "fail",
            f"{t.test} {t.overall_score:g} is below the minimum of {need:g}.",
            [f"language_tests[{i}].overall_score"],
        )
    if any(_new_toefl_scale(t) for t in p.language_tests):
        return (
            "unknown",
            (
                "The TOEFL iBT score is on the new 1-6 scale; the call states a 0-120 score, so it must "
                "be converted before it can be compared."
            ),
            ["language_tests"],
        )
    return "unknown", "None of the listed tests is on the form (or still valid).", ["language_tests"]


def _work_hours(p: ApplicantProfile, r: WorkExperienceRule) -> Outcome:
    if not p.work_experience:
        return "unknown", "No work experience is listed.", ["work_experience"]
    start_floor = date.min
    if r.after_first_degree:
        done = [d.end_date for d in p.education if d.completed and DEGREE_ORDER[d.level] >= DEGREE_ORDER["bachelor"]]
        if not done:
            return (
                "unknown",
                "No completed first degree is listed, so qualifying work cannot be counted.",
                ["education"],
            )
        start_floor = min(done)

    def hours(project: bool) -> float:
        total = 0.0
        for w in p.work_experience:
            end = w.end_date or (r.as_of if project else p.submitted_on)
            lo, hi = max(w.start_date, start_floor), min(end, r.as_of)
            if hi > lo:
                total += (hi - lo).days / 7 * w.hours_per_week
        return total

    now, projected = hours(False), hours(True)
    fields = ["work_experience"]
    if now >= r.min_hours:
        return (
            "pass",
            f"About {now:,.0f} qualifying hours by {min(p.submitted_on, r.as_of)}; {r.min_hours:,.0f} needed.",
            fields,
        )
    if projected >= r.min_hours:
        return (
            "unknown",
            (
                f"About {now:,.0f} hours now; ongoing work would reach about {projected:,.0f} "
                f"by {r.as_of}, against {r.min_hours:,.0f} needed."
            ),
            fields,
        )
    return "fail", f"About {projected:,.0f} qualifying hours by {r.as_of}; {r.min_hours:,.0f} needed.", fields


CHECKS = {
    "age": _age,
    "required_citizenship": _required_citizenship,
    "excluded_citizenship": _excluded_citizenship,
    "excluded_status": _excluded_status,
    "residence": _residence,
    "excluded_residence": _excluded_residence,
    "min_degree": _min_degree,
    "max_degree": _max_degree,
    "degree_recency": _degree_recency,
    "min_grade": _min_grade,
    "language_min": _language,
    "work_experience_min": _work_hours,
}


# ---------- whole program ----------


def applies(req: Requirement, profile: ApplicantProfile) -> bool:
    return not req.applies_to_levels or profile.goal.target_level in req.applies_to_levels


# Rule kinds whose thresholds are tied to one application cycle's dates.
DATE_BOUND = {"age", "degree_recency", "work_experience_min"}


def is_date_bound(req: Requirement) -> bool:
    rule = req.rule
    return (
        rule.kind in DATE_BOUND
        or (rule.kind == "min_degree" and rule.completed_by is not None)
        or (rule.kind == "language_min" and rule.as_of is not None)
    )


def cycle_has_passed(card: ProgramCard, on: date) -> bool:
    """True when the card's dated rules belong to a cycle whose deadline is already behind us."""
    return card.status == "closed" or (card.deadline is not None and card.deadline < on)


def check_requirement(profile: ApplicantProfile, req: Requirement, past_cycle: bool = False) -> RuleCheck:
    outcome, reason, fields = CHECKS[req.rule.kind](profile, req.rule)
    if past_cycle and outcome == "fail" and is_date_bound(req):
        # The dates belong to a cycle that has closed; the next cycle's dates move, so this cannot exclude.
        outcome = "unknown"
        reason = f"Against the closed cycle's dates: {reason} The next cycle's dates will be later; recheck then."
    # Cite only fields that hold a value: a missing value is the reason for an 'unknown', not evidence.
    # (A 'fail' always rests on present data; RuleCheck rejects a fail left without a form citation.)
    evidence = [req.source] + [FormCitation(field_path=f) for f in fields if profile.has_field(f)]
    return RuleCheck(requirement_id=req.requirement_id, outcome=outcome, reason=reason, evidence=evidence)


def filter_program(profile: ApplicantProfile, card: ProgramCard) -> FilterResult:
    past = cycle_has_passed(card, profile.submitted_on)
    checks = [
        check_requirement(profile, r, past) for r in card.requirements if r.check_kind == "code" and applies(r, profile)
    ]
    outcomes = {c.outcome for c in checks}
    if "fail" in outcomes:
        outcome = "excluded"
    elif "unknown" in outcomes or not checks:
        # With no exact rule checked there is no evidence of eligibility yet: the full check decides.
        outcome = "needs_full_check"
    else:
        outcome = "eligible_so_far"
    return FilterResult(program_id=card.program_id, outcome=outcome, checks=checks)
