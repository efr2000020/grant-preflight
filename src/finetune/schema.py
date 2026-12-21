"""Data contracts for the fine-tuned eligibility checker (M2).

The checker answers one question: given ONE eligibility rule from a call and
ONE excerpt from an application, is the rule met, not met, or does a human
need to decide? It returns only a label and a short reason; the calling agent
attaches citations, because it already knows where the rule came from.
"""

from typing import Literal

from pydantic import BaseModel, Field

Label = Literal["met", "not_met", "needs_human_review"]
LABELS: tuple[str, ...] = ("met", "not_met", "needs_human_review")


class RuleSource(BaseModel):
    """Where the rule text was taken from, so the agent can cite it."""

    doc_id: str = Field(..., description="doc_id from data/corpus_manifest.csv")
    page: int = Field(..., description="page_number in data/processed/clean_pages.jsonl")
    page_label: str = Field(..., description="source_page_label, e.g. 'p. 291'")


class CheckerVerdict(BaseModel):
    """What the model must output: JSON with exactly these two keys."""

    label: Label
    reason: str = Field(..., min_length=1, max_length=400)


class EligibilityExample(BaseModel):
    """One labelled example in data/finetune/*.jsonl."""

    example_id: str
    program_id: str = Field(..., description="Used to split train/val/test without leakage")
    rule_id: str
    rule_text: str = Field(..., description="Copied verbatim from the call document")
    rule_context: str | None = Field(
        None, description="Verbatim heading or lead-in the rule depends on, e.g. 'The following applicants are NOT eligible:'"
    )
    rule_source: RuleSource
    applicant_excerpt: str = Field(..., description="Synthetic text only, never real personal data")
    label: Label
    reason: str = Field(..., min_length=1, max_length=400)
    label_source: Literal["human", "teacher", "teacher_human_checked", "teacher_llm_checked"] = "human"

    def verdict(self) -> CheckerVerdict:
        return CheckerVerdict(label=self.label, reason=self.reason)
