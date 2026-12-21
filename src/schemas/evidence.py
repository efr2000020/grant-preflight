"""Citations in two namespaces: the scholarship corpus and the applicant's own form.

Every factual statement in a final report cites one of these. `check_citations` is the automatic
check the brief asks for: a corpus citation must point at a chunk that was actually retrieved, and a
form citation must point at a field the applicant actually filled in.
"""

from collections.abc import Collection
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field


class CorpusCitation(BaseModel):
    """A chunk of an official scholarship document."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["corpus"] = "corpus"
    doc_id: str = Field(..., description="doc_id from data/corpus_manifest.csv")
    chunk_id: str | None = Field(None, description="Retrieved chunk id; None only for hand-written program cards")
    page: int = Field(..., ge=0, description="page_number in data/processed/clean_pages.jsonl")
    page_label: str = Field(..., description="Page as printed, e.g. 'p. 291'")
    section: str | None = Field(None, description="Nearest heading")


class FormCitation(BaseModel):
    """A field of the applicant's form, addressed by a path such as 'education[0].grade_percent'."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["form"] = "form"
    field_path: str = Field(..., min_length=1)


Evidence = Annotated[Union[CorpusCitation, FormCitation], Field(discriminator="kind")]


def check_citations(
    cited: list[CorpusCitation | FormCitation],
    retrieved_chunk_ids: set[str],
    profile=None,
    *,
    card_pages: Collection[tuple[str, int]] = (),
) -> list[str]:
    """Return one problem per citation that does not resolve; an empty list means all resolve.

    `profile` is an ApplicantProfile; it is needed only when form citations are present.
    `card_pages` holds the (doc_id, page) pairs cited by verified program cards
    (src.programs.cards.card_citation_pages()); a corpus citation without a chunk_id resolves only if it is one.
    """
    problems = []
    for c in cited:
        if isinstance(c, CorpusCitation):
            if c.chunk_id is None:
                if (c.doc_id, c.page) not in card_pages:
                    problems.append(
                        f"corpus citation to {c.doc_id} {c.page_label} has no chunk_id "
                        "and is not a verified program-card page"
                    )
            elif c.chunk_id not in retrieved_chunk_ids:
                problems.append(f"chunk {c.chunk_id} ({c.doc_id} {c.page_label}) was not in the retrieved set")
        else:
            if profile is None:
                problems.append(f"form citation {c.field_path} cannot be checked without the applicant profile")
            elif not profile.has_field(c.field_path):
                problems.append(f"form field {c.field_path} is empty or does not exist")
    return problems
