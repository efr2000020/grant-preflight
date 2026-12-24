"""Form to applicant text for the tuned eligibility checker (prompts/v1/eligibility_checker_v1.md).

The checker was trained on short applicant excerpts (median 30 words, longest 78) built around ONE rule. This
module writes the same kind of excerpt from a validated form: the target study line, then only the form fields
that the rule's category needs. Free text is screened first (src/safety/injection.py), a missing field is written
as "not given on the form" (never guessed), and the same input always gives the same text.

    excerpt = applicant_excerpt(profile, requirement)
    message = checker_user_message(requirement, excerpt)   # the user turn, exactly as in training
    outcome = to_rule_outcome(verdict["label"])            # met / not_met / needs_human_review -> pass / fail / unknown
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from src.safety.injection import screen_profile
from src.schemas.applicant import ApplicantProfile, Degree
from src.schemas.programs import Requirement

MAX_WORDS = 78
HEAD_MAX_WORDS = 25  # the study-goal line; the rest of the budget is for the facts the rule needs
NOT_GIVEN = "not given on the form"
REPO_ROOT = Path(__file__).resolve().parents[2]
HANDOFF = REPO_ROOT / "eval" / "checker_handoff" / "excerpts.jsonl"

LEVEL = {"secondary": "secondary school", "associate": "associate degree", "bachelor": "bachelor's",
         "master": "master's", "doctorate": "doctorate", "postdoc": "postdoc"}
CLASS = {"pass": "Pass", "good": "Good", "very_good": "Very Good", "excellent": "Excellent"}
TEST = {"ielts_academic": "IELTS Academic", "toefl_ibt": "TOEFL iBT"}
def _countries(codes: list[str]) -> str:
    """Country names as the training excerpts write them ("Egypt"); an unknown code stays as it is."""
    import pycountry

    names = []
    for code in codes:
        c = pycountry.countries.get(alpha_2=code)
        names.append(getattr(c, "common_name", None) or (c.name if c else code))
    return ", ".join(names)


OUTCOMES = {"met": "pass", "not_met": "fail", "needs_human_review": "unknown"}


def to_rule_outcome(label: str) -> Literal["pass", "fail", "unknown"]:
    """The checker's label as a rule outcome. Anything but the three trained labels is an error, never a guess."""
    if label not in OUTCOMES:
        raise ValueError(f"Unknown checker label: {label!r}")
    return OUTCOMES[label]


# ---------- one sentence per kind of information ----------


def _degree(d: Degree, grade: bool) -> str:
    state = "completed" if d.completed else "expected"
    text = f"{LEVEL[d.level]} in {d.field_of_study}, {d.institution} ({_countries([d.country])}), " \
           f"{d.start_date.isoformat()} to {d.end_date.isoformat()} ({state})"
    if grade:
        parts = []
        if d.grade_percent is not None:
            parts.append(f"{d.grade_percent:g}%")
        if d.gpa is not None and d.gpa_scale:
            parts.append(f"GPA {d.gpa:g} of {d.gpa_scale:g}")
        if d.egyptian_classification:
            parts.append(CLASS[d.egyptian_classification])
        text += f", grade {', '.join(parts) if parts else NOT_GIVEN}"
    return text


def _education(p: ApplicantProfile, grade: bool = False) -> list[str]:
    if not p.education:
        return [f"Education: {NOT_GIVEN}."]
    newest = sorted(p.education, key=lambda d: (d.end_date, d.level), reverse=True)
    return [f"Degree: {_degree(d, grade)}." for d in newest]


def _age(p: ApplicantProfile) -> list[str]:
    return [f"Born {p.personal.date_of_birth.isoformat()}; form submitted {p.submitted_on.isoformat()}."]


def _citizenship(p: ApplicantProfile) -> list[str]:
    return [f"Citizenship: {_countries(p.personal.citizenships)}."]


def _residence(p: ApplicantProfile) -> list[str]:
    status = p.personal.status_in_residence_country
    where = f"Lives in {_countries([p.personal.country_of_residence])}"
    where += " (a country of citizenship)." if status == "none" else f" (status there: {status.replace('_', ' ')})."
    return _citizenship(p) + [where]


def _language(p: ApplicantProfile) -> list[str]:
    tests = sorted(p.language_tests, key=lambda t: t.test_date, reverse=True)
    out = [f"{TEST.get(t.test, t.test.replace('_', ' '))} {t.overall_score:g}"
           + (f" ({t.level_label})" if t.level_label else "") + f", taken {t.test_date.isoformat()}." for t in tests]
    out = out or [f"Language tests: {NOT_GIVEN}."]
    titles = [c.title for c in p.certificates + p.courses]
    if titles:
        out.append("Certificates and courses: " + "; ".join(titles) + ".")
    return out


def _work(p: ApplicantProfile) -> list[str]:
    if not p.work_experience:
        return [f"Work experience: {NOT_GIVEN}."]
    jobs = sorted(p.work_experience, key=lambda w: w.start_date, reverse=True)
    return [
        f"Job: {w.role} at {w.organization} ({w.sector.replace('_', ' ')}, {w.position_type.replace('_', ' ')}, "
        f"{w.hours_per_week:g} h/week), {w.start_date.isoformat()} to "
        f"{w.end_date.isoformat() if w.end_date else 'now'}."
        for w in jobs
    ]


def _field(p: ApplicantProfile) -> list[str]:
    return [f"Studied: {'; '.join(d.field_of_study for d in p.education) or NOT_GIVEN}."]


# Which information each rule category needs. "other" rules are about current study or employment.
SECTIONS: dict[str, list[Callable[[ApplicantProfile], list[str]]]] = {
    "age": [_age],
    "citizenship": [_citizenship],
    "residence": [_residence],
    "degree_level": [_education],
    "degree_recency": [_education],
    "grade": [lambda p: _education(p, grade=True)],
    "language": [_language],
    "work_experience": [_work],
    "field": [_field],
    "other": [_education, _work],
}


def _head(p: ApplicantProfile) -> str:
    fields = ", ".join(p.goal.target_fields)
    text = f"Applicant {p.applicant_id} applies for {LEVEL[p.goal.target_level]} study"
    text += f" in {fields}" if fields else ""
    text += f", starting {p.goal.target_start_year}" if p.goal.target_start_year else ""
    words = text.split()
    if len(words) > HEAD_MAX_WORDS:  # the rule's own facts come first; the goal line gives way
        text = " ".join(words[: HEAD_MAX_WORDS - 1]) + " ..."
    return text + "."


def _fit(sentences: list[str], budget: int) -> list[str]:
    """Whole sentences in order while they fit; a sentence that does not fit is cut at a word boundary."""
    out, used = [], 0
    for s in sentences:
        words = s.split()
        if used + len(words) <= budget:
            out.append(s)
            used += len(words)
        else:
            room = budget - used
            if room >= 4:
                out.append(" ".join(words[: room - 1]) + " ...")
            break
    return out


def applicant_excerpt(profile: ApplicantProfile, requirement: Requirement) -> str:
    """At most MAX_WORDS words about the applicant, limited to what this rule's category needs."""
    profile, _ = screen_profile(profile)
    head = _head(profile)
    body = [s for section in SECTIONS.get(requirement.category, SECTIONS["other"]) for s in section(profile)]
    return " ".join([head] + _fit(body, MAX_WORDS - len(head.split())))


def checker_user_message(requirement: Requirement, excerpt: str) -> str:
    """The user turn in the exact format the checker was trained on (src/finetune/dataset.py)."""
    context = f"Context: {requirement.context}\n" if requirement.context else ""
    return (
        f"Rule {requirement.requirement_id} (from {requirement.source.doc_id}, {requirement.source.page_label}):\n"
        f"{context}{requirement.text}\n\n"
        f"Applicant excerpt:\n{excerpt}"
    )


# ---------- hand-off file for the checker's owner ----------


def export_handoff(path: Path = HANDOFF) -> int:
    """One chat-format line per (test case, judgement rule) the case would send to the checker. No labels."""
    from src.finetune.dataset import load_system_prompt
    from src.programs.model_rules import rules_for_model
    from src.programs.preflight import run_preflight

    class _NoEvidence:  # the checker sees only the rule and the excerpt; evidence is not needed here
        def evidence_for(self, requirement_id: str) -> list:
            return []

    system = load_system_prompt()
    rows = []
    for case in sorted((REPO_ROOT / "eval" / "test_set" / "cases").glob("TC-*.json")):
        result = run_preflight(json.loads(case.read_text(encoding="utf-8"))["input"])
        if result.status == "refused":
            continue
        ids = [result.filter.program_id] if result.filter else [i.filter.program_id for i in result.recommendation.items]
        for check in rules_for_model(result.profile, ids, _NoEvidence()):
            excerpt = applicant_excerpt(result.profile, check.requirement)
            rows.append({
                "case_id": case.stem,
                "program_id": check.program_id,
                "requirement_id": check.requirement.requirement_id,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": checker_user_message(check.requirement, excerpt)}],
            })
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return len(rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Write the checker hand-off file from the 40 test cases")
    ap.add_argument("--out", type=Path, default=HANDOFF)
    n = export_handoff(ap.parse_args(argv).out)
    print(f"wrote {n} lines")


if __name__ == "__main__":
    main()
