"""Shared output schemas — the final deliverable and inter-agent messages.
Every agent output must validate against one of these before passing to the next stage.
"""

from pydantic import BaseModel, Field


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    section: str | None = None
    page: int | None = None
    page_label: str | None = None


class EligibilityCheck(BaseModel):
    rule_id: str
    met: bool
    explanation: str
    citations: list[Citation] = Field(default_factory=list)


class CriterionScore(BaseModel):
    criterion_id: str
    score: float
    max_score: float
    explanation: str
    citations: list[Citation] = Field(default_factory=list)


class ImprovementSuggestion(BaseModel):
    suggestion: str
    related_criterion_id: str | None = None


class ScoredReviewOutput(BaseModel):
    """The final structured deliverable for one (application, call) pair."""

    application_id: str
    call_id: str
    eligibility_checks: list[EligibilityCheck]
    criterion_scores: list[CriterionScore]
    total_score: float
    max_total_score: float
    improvement_suggestions: list[ImprovementSuggestion]
    needs_human_review: bool = False
    revision_rounds: int = 0


class VerifierVerdict(BaseModel):
    """Critic/Verifier's response — sent back to the Reviewer or forwards the output."""

    approved: bool
    issues: list[str] = Field(default_factory=list)
    schema_valid: bool
    all_citations_resolve: bool
    scores_match_rubric: bool
