"""ProgramCard and Requirement: the verified facts about each scholarship program.

A program card is written and checked by a person, with a page citation for every requirement. It
serves two purposes:
- the hard filter runs the requirements whose `check_kind` is "code" (exact thresholds only);
- it is the reference used to test what the requirements agent extracts through RAG.

Only requirements with an exact, cited threshold may be "code" rules. Anything that needs judgement
("relevant work experience", "leadership potential") is "model" or "human", and the filter never
excludes an applicant because of it.
"""

from datetime import date
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.schemas.applicant import LanguageTestType, StatusAbroad
from src.schemas.common import CountryCode, DegreeLevel, EgyptianClassification
from src.schemas.evidence import CorpusCitation


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


# ---------- machine-checkable rules ----------

class AgeRule(_Strict):
    """Age on `as_of`, in whole years. Either bound may be open."""

    kind: Literal["age"] = "age"
    as_of: date
    min_age: int | None = Field(None, ge=0, le=100)
    max_age: int | None = Field(None, ge=0, le=100, description="Inclusive: 35 means 'not over 35'")
    except_fields: list[str] = Field(
        default_factory=list,
        description="Lower-case keywords; if any target field contains one, the rule cannot exclude (e.g. 'dance')")

    @model_validator(mode="after")
    def _bounds(self):
        if self.min_age is None and self.max_age is None:
            raise ValueError("an age rule needs min_age or max_age")
        if self.min_age is not None and self.max_age is not None and self.min_age > self.max_age:
            raise ValueError("min_age is greater than max_age")
        return self


class RequiredCitizenshipRule(_Strict):
    """Holding any of these citizenships passes.

    `list_complete` False: the documents only show some of the eligible countries (Chevening: only the Egypt
    page is in the corpus), so a citizenship not listed is unknown, never a fail.
    """

    kind: Literal["required_citizenship"] = "required_citizenship"
    any_of: list[CountryCode] = Field(..., min_length=1)
    list_complete: bool = Field(True, description="False when the corpus shows only part of the eligible list")


class ExcludedCitizenshipRule(_Strict):
    """Holding any of these citizenships, even alongside another, excludes the applicant."""

    kind: Literal["excluded_citizenship"] = "excluded_citizenship"
    countries: list[CountryCode] = Field(..., min_length=1)


class ExcludedStatusRule(_Strict):
    kind: Literal["excluded_status"] = "excluded_status"
    statuses: list[StatusAbroad] = Field(..., min_length=1)
    in_countries: list[CountryCode] = Field(default_factory=list, description="Empty means in any country")


class ResidenceRule(_Strict):
    kind: Literal["residence"] = "residence"
    any_of: list[CountryCode] = Field(..., min_length=1)


class ExcludedResidenceRule(_Strict):
    """Living in any of these countries at the time of application excludes the applicant."""

    kind: Literal["excluded_residence"] = "excluded_residence"
    countries: list[CountryCode] = Field(..., min_length=1)


class MinDegreeRule(_Strict):
    """A degree at this level or higher.

    `completed_by` None: the degree must already be completed on the submission date.
    `completed_by` a date: a completed degree, or one whose expected end_date is on or before that date.
    """

    kind: Literal["min_degree"] = "min_degree"
    level: DegreeLevel
    completed_by: date | None = Field(None, description="Degree must be completed (or expected) by this date")


class MaxDegreeRule(_Strict):
    """Holding a completed degree at this level or higher excludes the applicant (e.g. GKS-U: no bachelor's holders)."""

    kind: Literal["max_degree"] = "max_degree"
    level: DegreeLevel


class DegreeRecencyRule(_Strict):
    """The most recent degree at `level` was completed at most `max_years` before `as_of`."""

    kind: Literal["degree_recency"] = "degree_recency"
    level: DegreeLevel
    max_years: float = Field(..., gt=0)
    as_of: date


class GradeRule(_Strict):
    kind: Literal["min_grade"] = "min_grade"
    level: DegreeLevel
    min_percent: float | None = Field(None, ge=0, le=100)
    min_classification: EgyptianClassification | None = None
    min_gpa_4: float | None = Field(
        None, gt=0, le=4, description="Alternative minimum on a 4.0 GPA scale ('75% / GPA 3')")

    @model_validator(mode="after")
    def _one_threshold(self):
        if self.min_percent is None and self.min_classification is None and self.min_gpa_4 is None:
            raise ValueError("a grade rule needs min_percent, min_classification or min_gpa_4")
        return self


class LanguageOption(_Strict):
    test: LanguageTestType
    min_score: float = Field(..., ge=0)


class LanguageRule(_Strict):
    """Any one of the listed tests at or above its minimum, taken within `max_age_years` of `as_of`."""

    kind: Literal["language_min"] = "language_min"
    any_of: list[LanguageOption] = Field(..., min_length=1)
    as_of: date | None = None
    max_age_years: float | None = Field(None, gt=0, description="Test validity window, e.g. 2 years")


class WorkExperienceRule(_Strict):
    kind: Literal["work_experience_min"] = "work_experience_min"
    min_hours: float = Field(..., gt=0, description="Total working hours, e.g. 2800 for Chevening")
    as_of: date
    after_first_degree: bool = Field(True, description="Only count work after the first degree was completed")


CodeRule = Annotated[
    Union[AgeRule, RequiredCitizenshipRule, ExcludedCitizenshipRule, ExcludedStatusRule, ResidenceRule,
          ExcludedResidenceRule, MinDegreeRule, MaxDegreeRule, DegreeRecencyRule, GradeRule, LanguageRule,
          WorkExperienceRule],
    Field(discriminator="kind"),
]


# ---------- requirements and program cards ----------

RequirementCategory = Literal[
    "citizenship", "residence", "status", "age", "degree_level", "degree_recency", "grade", "language",
    "work_experience", "field", "documents", "commitment", "other",
]


class Requirement(_Strict):
    requirement_id: str = Field(..., pattern=r"^[a-z0-9_]+-[A-Za-z0-9_.-]+$", description="'<program_id>-<short-name>'")
    text: str = Field(..., min_length=10, description="Copied word for word from the cited page")
    context: str | None = Field(
        None, description="Verbatim heading the text depends on, e.g. 'The following ... are NOT eligible:'")
    category: RequirementCategory
    applies_to_levels: list[DegreeLevel] = Field(
        default_factory=list, description="Empty means every level the program offers")
    check_kind: Literal["code", "model", "human"]
    rule: CodeRule | None = None
    source: CorpusCitation

    @model_validator(mode="after")
    def _rule_matches_kind(self):
        if self.check_kind == "code" and self.rule is None:
            raise ValueError(f"{self.requirement_id}: check_kind 'code' needs a rule")
        if self.check_kind != "code" and self.rule is not None:
            raise ValueError(f"{self.requirement_id}: only check_kind 'code' may carry a rule")
        return self


class ProgramCard(_Strict):
    program_id: str = Field(..., pattern=r"^[a-z0-9_]+$")
    name: str
    provider: str
    host_countries: list[CountryCode] = Field(..., min_length=1)
    levels: list[DegreeLevel] = Field(..., min_length=1, description="Levels a student can apply for")
    audience: Literal["students", "researchers", "faculty", "existing_holders", "post_award"]
    open_to_egyptians: bool
    official_url: str = Field(..., pattern=r"^https://")
    source_doc_ids: list[str] = Field(..., min_length=1)
    cycle: str = Field(..., description="e.g. '2027-2028'")
    status: Literal["open", "closed", "rolling", "varies"]
    opens_on: date | None = None
    deadline: date | None = None
    next_window_note: str | None = Field(None, description="For closed programs, e.g. 'usually opens in August'")
    requirements: list[Requirement] = Field(default_factory=list)
    review_status: Literal["draft", "verified"] = Field(
        "draft", description="'verified' only after a person has checked every citation against the PDF")
    last_verified: date | None = None
    verified_by: str | None = Field(None, min_length=2, description="Team member who checked every citation")

    @model_validator(mode="after")
    def _consistent(self):
        if self.review_status == "verified" and (not self.verified_by or not self.last_verified):
            raise ValueError(f"{self.program_id}: a verified card needs verified_by and last_verified")
        if self.opens_on and self.deadline and self.opens_on > self.deadline:
            raise ValueError(f"{self.program_id}: opens_on is after deadline")
        ids = [r.requirement_id for r in self.requirements]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{self.program_id}: duplicate requirement_id")
        for r in self.requirements:
            if not r.requirement_id.startswith(self.program_id + "-"):
                raise ValueError(f"{r.requirement_id} does not start with '{self.program_id}-'")
            if r.source.doc_id not in self.source_doc_ids:
                raise ValueError(f"{r.requirement_id} cites {r.source.doc_id}, which is not in source_doc_ids")
            stray = set(r.applies_to_levels) - set(self.levels)
            if stray:
                raise ValueError(f"{r.requirement_id} applies to levels the program does not offer: {sorted(stray)}")
        return self
