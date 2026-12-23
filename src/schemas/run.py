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
    """One program still in play. Order comes from `group`, then `field_match`, then preferred countries;
    programs equal on all three share a rank. No single score: every step of the order has a stated reason."""

    program_id: str
    rank: int = Field(..., ge=1, description="Shared by programs that are equal on every ordering step")
    group: Literal["open_now", "dates_vary", "next_window"]
    field_match: Literal["match", "no_match", "neutral", "not_given"] = Field(
        ..., description="neutral: the documents state no field list; not_given: the form has no target field")
    window: Literal["open", "varies", "rolling", "closed_next_window", "not_for_students"]
    window_note: str | None = None
    filter: FilterResult
    rules_checked: int = Field(..., ge=0, description="Exact rules checked in code for this applicant's level")
    rules_total: int = Field(..., ge=0, description="All rules for this level: exact, model and human")
    why: list[str] = Field(
        default_factory=list, max_length=5,
        description="Short reasons, each ending with its source: (DOC, p. N), (program card) or (your form)")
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
        # Competition ranking: 1, 1, 3, ... (a tie shares the rank; the next rank skips the tied places).
        for n, item in enumerate(self.items):
            expected = 1 if n == 0 else (self.items[n - 1].rank if item.rank == self.items[n - 1].rank else n + 1)
            if item.rank != expected:
                raise ValueError("items must be in rank order, ties sharing a rank (1, 1, 3, ...)")
        if any(f.outcome != "excluded" for f in self.excluded):
            raise ValueError("'excluded' may only hold excluded filter results")
        return self
