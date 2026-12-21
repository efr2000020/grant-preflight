"""Results of the hard filter and of recommend mode, and the status every run ends in."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.schemas.evidence import CorpusCitation, Evidence

# Every run ends in exactly one of these; the finalize node sets it.
RunStatus = Literal["completed", "flagged", "degraded", "refused", "escalated", "failed"]
RUN_STATUSES: tuple[str, ...] = ("completed", "flagged", "degraded", "refused", "escalated", "failed")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RuleCheck(_Strict):
    """One requirement checked against the profile."""

    requirement_id: str
    outcome: Literal["pass", "fail", "unknown"]
    reason: str = Field(..., min_length=1, max_length=400)
    evidence: list[Evidence] = Field(default_factory=list)

    @model_validator(mode="after")
    def _fail_is_cited(self):
        # A failure excludes the applicant, so it must show both the rule and the applicant's own data.
        if self.outcome == "fail":
            kinds = {e.kind for e in self.evidence}
            if kinds != {"corpus", "form"}:
                raise ValueError(f"{self.requirement_id}: a 'fail' needs a corpus citation and a form citation")
        return self


class FilterResult(_Strict):
    """Hard-filter verdict for one program. Only cited code rules can exclude."""

    program_id: str
    outcome: Literal["eligible_so_far", "excluded", "needs_full_check"]
    checks: list[RuleCheck] = Field(default_factory=list)

    @model_validator(mode="after")
    def _outcome_matches_checks(self):
        outcomes = {c.outcome for c in self.checks}
        if self.outcome == "excluded" and "fail" not in outcomes:
            raise ValueError(f"{self.program_id}: 'excluded' needs at least one failed check")
        if self.outcome != "excluded" and "fail" in outcomes:
            raise ValueError(f"{self.program_id}: a failed check means the outcome must be 'excluded'")
        if self.outcome == "eligible_so_far" and "unknown" in outcomes:
            raise ValueError(f"{self.program_id}: an 'unknown' check means the outcome is 'needs_full_check'")
        return self

    @property
    def excluded_by(self) -> list[str]:
        return [c.requirement_id for c in self.checks if c.outcome == "fail"]


class RecommendationItem(_Strict):
    program_id: str
    rank: int = Field(..., ge=1)
    fit_score: float = Field(..., ge=0, le=1)
    window: Literal["open", "varies", "rolling", "closed_next_window", "not_for_students"]
    window_note: str | None = None
    filter: FilterResult
    why: list[str] = Field(
        default_factory=list, max_length=5, description="Short reasons for the fit, each cited in the report")
    sources: list[CorpusCitation] = Field(default_factory=list)

    @model_validator(mode="after")
    def _not_excluded(self):
        if self.filter.outcome == "excluded":
            raise ValueError(f"{self.program_id}: an excluded program cannot be recommended")
        if self.filter.program_id != self.program_id:
            raise ValueError("filter.program_id does not match program_id")
        return self


class RecommendationResult(_Strict):
    applicant_id: str
    items: list[RecommendationItem] = Field(default_factory=list)
    excluded: list[FilterResult] = Field(
        default_factory=list, description="Programs ruled out, each with its cited reason")
    status: RunStatus
    message: str | None = Field(None, description="e.g. 'No program in the corpus fits this profile yet'")

    @model_validator(mode="after")
    def _ranks(self):
        ranks = [i.rank for i in self.items]
        if ranks != list(range(1, len(ranks) + 1)):
            raise ValueError("items must be ranked 1..n in order")
        if any(f.outcome != "excluded" for f in self.excluded):
            raise ValueError("'excluded' may only hold excluded filter results")
        return self
