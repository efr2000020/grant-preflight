"""The deterministic front of every run: intake checks, the injection screen, then the hard filter or recommender.

Everything here runs without a language model, so its result is exact and testable. The agents take over
afterwards (full requirement check, scoring, report), starting from the profile and result returned here.

Intake refuses a request the system is not built for, before any work is done:
- the form does not validate (including a disclaimer that was not accepted);
- the applicant does not hold Egyptian citizenship (the service is for Egyptian applicants only);
- check-one mode names a program that is not in the corpus, or a study level that program does not offer.
"""

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import ValidationError

from src.programs.cards import load_cards
from src.programs.filter import filter_program
from src.programs.recommend import recommend
from src.safety.injection import Finding, screen_profile
from src.schemas.applicant import ApplicantProfile
from src.schemas.run import FilterResult, RecommendationResult

SERVICE_COUNTRY = "EG"

PreflightStatus = Literal["completed", "flagged", "refused"]


@dataclass
class PreflightResult:
    status: PreflightStatus
    reason: str | None = None
    profile: ApplicantProfile | None = None
    filter: FilterResult | None = None
    recommendation: RecommendationResult | None = None
    injection_findings: list[Finding] = field(default_factory=list)


def _refuse(reason: str, profile: ApplicantProfile | None = None) -> PreflightResult:
    return PreflightResult(status="refused", reason=reason, profile=profile)


def intake(raw: dict[str, Any]) -> PreflightResult | ApplicantProfile:
    """Return the validated profile, or a refused result saying why the request cannot run."""
    try:
        profile = ApplicantProfile.model_validate(raw)
    except ValidationError as e:
        problems = "; ".join(f"{'.'.join(str(p) for p in err['loc']) or 'form'}: {err['msg']}" for err in e.errors())
        return _refuse(f"The form is not valid: {problems}")
    if SERVICE_COUNTRY not in profile.personal.citizenships:
        return _refuse("This service checks scholarships for Egyptian applicants only.", profile)
    if profile.goal.mode == "check_one":
        cards = load_cards()
        card = cards.get(profile.goal.target_program_id)
        if card is None:
            known = ", ".join(sorted(cards))
            return _refuse(
                f"'{profile.goal.target_program_id}' is not in the corpus. Supported programs: {known}.", profile
            )
        if profile.goal.target_level not in card.levels:
            return _refuse(
                f"{card.name} does not offer {profile.goal.target_level} study (it offers: {', '.join(card.levels)}).",
                profile,
            )
    return profile


def run_preflight(raw: dict[str, Any]) -> PreflightResult:
    checked = intake(raw)
    if isinstance(checked, PreflightResult):
        return checked
    profile, findings = screen_profile(checked)
    status: PreflightStatus = "flagged" if findings else "completed"
    reason = f"Removed {len(findings)} instruction-like passage(s) from the form before review." if findings else None
    if profile.goal.mode == "check_one":
        result = filter_program(profile, load_cards()[profile.goal.target_program_id])
        return PreflightResult(status, reason, profile, filter=result, injection_findings=findings)
    return PreflightResult(status, reason, profile, recommendation=recommend(profile), injection_findings=findings)
