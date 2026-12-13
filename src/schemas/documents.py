"""Shared input-document schemas. Owned jointly; changes need a PR all 5 modules review."""

from pydantic import BaseModel, Field


class Application(BaseModel):
    application_id: str = Field(..., description="Synthetic ID, never a real name")
    raw_text: str
    essay_text: str | None = None
    background: list[str] = Field(default_factory=list)
    budget_requested: float | None = None
    attachments: list[str] = Field(default_factory=list)


class EligibilityRule(BaseModel):
    rule_id: str
    description: str
    rule_type: str = Field(..., description="e.g. 'numeric_threshold', 'boolean', 'textual'")


class ScoringCriterion(BaseModel):
    criterion_id: str
    name: str
    weight_pct: float
    rubric_description: str


class CallForProposals(BaseModel):
    call_id: str
    title: str
    organization: str
    raw_text: str
    eligibility_rules: list[EligibilityRule] = Field(default_factory=list)
    scoring_criteria: list[ScoringCriterion] = Field(default_factory=list)
    program_id: str | None = Field(None, description="Matches program_id in data/corpus_manifest.csv")
    deadline: str | None = None
    publication_date: str | None = Field(None, description="ISO date; used for the 30%-fresh-corpus check")


class CorpusChunk(BaseModel):
    """One retrievable chunk. Metadata fields mirror data/processed/clean_pages.jsonl."""

    chunk_id: str
    doc_id: str
    text: str
    program_id: str | None = None
    doc_type: str | None = None
    title: str | None = None
    section: str | None = Field(None, description="Nearest detected heading")
    page: int | None = Field(None, description="page_number in the source PDF file")
    page_label: str | None = Field(None, description="source_page_label as printed, e.g. 'p. 291'")
    cycle_status: str | None = None
    deadline_date: str | None = None
    publication_date: str | None = None
    is_2026: bool | None = None
