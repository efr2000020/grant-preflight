"""ApplicantProfile v1: what the student submits on the application form.

Two kinds of fields:
- Structured fields (dates, levels, scores, citizenships) that code checks exactly.
- Free-text fields (experience summary, projects, courses, certificates, motivation) that the model
  reads. They are untrusted input: the safety gate scans them for instructions before any agent sees them.

All date logic is relative to `submitted_on`, never to the machine clock, so a profile is always
judged the same way. Any field can be cited in a report as a FormCitation, e.g. 'education[0].grade_percent'.

Changes to this file go through a PR the whole team reviews; bump SCHEMA_VERSION when fields change.
"""

import re
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.schemas.common import (
    SCHEMA_VERSION,
    CountryCode,
    DegreeLevel,
    EgyptianClassification,
)

StatusAbroad = Literal["none", "temporary_visa", "permanent_resident", "refugee_or_protected", "asylum_seeker"]
LanguageTestType = Literal[
    "ielts_academic", "toefl_ibt", "toefl_itp", "duolingo", "pte_academic", "cambridge_english",
    "egyptian_university_english", "goethe", "testdaf", "delf_dalf", "topik", "jlpt", "tomer", "other",
]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class PersonalInfo(_Strict):
    date_of_birth: date
    citizenships: list[CountryCode] = Field(..., min_length=1, description="Every citizenship held, e.g. ['EG', 'HU']")
    country_of_residence: CountryCode
    status_in_residence_country: StatusAbroad = Field(
        "none", description="'none' when living in a country of citizenship; otherwise the legal status held there")

    @model_validator(mode="after")
    def _unique_citizenships(self):
        if len(set(self.citizenships)) != len(self.citizenships):
            raise ValueError("citizenships contains duplicates")
        if self.country_of_residence in self.citizenships and self.status_in_residence_country != "none":
            raise ValueError("status_in_residence_country must be 'none' when residing in a country of citizenship")
        return self


class Degree(_Strict):
    level: DegreeLevel
    field_of_study: str = Field(..., min_length=2, max_length=200)
    institution: str = Field(..., min_length=2, max_length=200)
    country: CountryCode
    start_date: date
    end_date: date = Field(..., description="Completion date, or the expected one if not completed")
    completed: bool
    grade_percent: float | None = Field(None, ge=0, le=100)
    gpa: float | None = Field(None, ge=0)
    gpa_scale: float | None = Field(None, gt=0, description="e.g. 4.0 or 5.0")
    egyptian_classification: EgyptianClassification | None = None

    @model_validator(mode="after")
    def _consistent(self):
        if self.end_date < self.start_date:
            raise ValueError("end_date is before start_date")
        if (self.gpa is None) != (self.gpa_scale is None):
            raise ValueError("gpa and gpa_scale must be given together")
        if self.gpa is not None and self.gpa > self.gpa_scale:
            raise ValueError("gpa is higher than gpa_scale")
        return self


class LanguageTest(_Strict):
    test: LanguageTestType
    overall_score: float = Field(..., ge=0)
    test_date: date
    level_label: str | None = Field(None, max_length=20, description="For level-based tests, e.g. 'B2' or 'TOPIK 4'")


class WorkExperience(_Strict):
    role: str = Field(..., min_length=2, max_length=200)
    organization: str = Field(..., min_length=2, max_length=200)
    sector: Literal["academia", "industry", "government", "ngo", "self_employed", "other"]
    position_type: Literal["full_time", "part_time", "internship", "volunteer", "freelance"]
    start_date: date
    end_date: date | None = Field(None, description="None means the job is ongoing")
    hours_per_week: float = Field(..., gt=0, le=80)
    description: str | None = Field(None, max_length=1500)

    @model_validator(mode="after")
    def _dates(self):
        if self.end_date is not None and self.end_date < self.start_date:
            raise ValueError("end_date is before start_date")
        return self


class FreeTextItem(_Strict):
    """A project, course or certificate. Read by the model, never trusted as instructions."""

    title: str = Field(..., min_length=2, max_length=200)
    issuer: str | None = Field(None, max_length=200)
    year: int | None = Field(None, ge=1950, le=2100)
    description: str | None = Field(None, max_length=1500)


class StudyGoal(_Strict):
    mode: Literal["check_one", "recommend"]
    target_program_id: str | None = Field(None, description="program_id from the corpus; required in check_one mode")
    target_level: DegreeLevel
    target_fields: list[str] = Field(default_factory=list, max_length=5)
    target_start_year: int | None = Field(None, ge=2026, le=2035)
    preferred_countries: list[CountryCode] = Field(default_factory=list)

    @model_validator(mode="after")
    def _mode(self):
        if self.mode == "check_one" and not self.target_program_id:
            raise ValueError("target_program_id is required in check_one mode")
        return self


class ApplicantProfile(_Strict):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    applicant_id: str = Field(..., pattern=r"^APP-[A-Z0-9-]{3,40}$", description="Synthetic id, never a real name")
    submitted_on: date
    accepted_disclaimer: bool = Field(..., description="The applicant saw the 'not official advice' disclaimer")
    goal: StudyGoal
    personal: PersonalInfo
    education: list[Degree] = Field(default_factory=list, max_length=10)
    language_tests: list[LanguageTest] = Field(default_factory=list, max_length=10)
    work_experience: list[WorkExperience] = Field(default_factory=list, max_length=20)
    projects: list[FreeTextItem] = Field(default_factory=list, max_length=20)
    courses: list[FreeTextItem] = Field(default_factory=list, max_length=30)
    certificates: list[FreeTextItem] = Field(default_factory=list, max_length=30)
    experience_summary: str | None = Field(None, max_length=3000)
    motivation_statement: str | None = Field(None, max_length=4000)

    @model_validator(mode="after")
    def _relative_to_submission(self):
        if not self.accepted_disclaimer:
            raise ValueError("accepted_disclaimer must be true before a review can run")
        if self.personal.date_of_birth >= self.submitted_on:
            raise ValueError("date_of_birth must be before submitted_on")
        for i, t in enumerate(self.language_tests):
            if t.test_date > self.submitted_on:
                raise ValueError(f"language_tests[{i}].test_date is after submitted_on")
        for i, w in enumerate(self.work_experience):
            if w.start_date > self.submitted_on:
                raise ValueError(f"work_experience[{i}].start_date is after submitted_on")
            if w.end_date is not None and w.end_date > self.submitted_on:
                raise ValueError(f"work_experience[{i}].end_date is after submitted_on; "
                                 "leave it empty for a current job")
        for i, d in enumerate(self.education):
            if d.completed and d.end_date > self.submitted_on:
                raise ValueError(f"education[{i}] is marked completed but ends after submitted_on")
        return self

    # ---- citation support ----

    def get_field(self, path: str) -> Any:
        """Resolve a path such as 'education[0].grade_percent'. Raises KeyError if it does not exist."""
        node: Any = self
        for name, index in _parse_path(path):
            if isinstance(node, BaseModel):
                if name not in type(node).model_fields:
                    raise KeyError(path)
                node = getattr(node, name)
            else:
                raise KeyError(path)
            if index is not None:
                if not isinstance(node, list) or not 0 <= index < len(node):
                    raise KeyError(path)
                node = node[index]
        return node

    def has_field(self, path: str) -> bool:
        """True if the path exists and holds a value (not None, not an empty string or list)."""
        try:
            value = self.get_field(path)
        except KeyError:
            return False
        return value is not None and value != "" and value != []


_SEGMENT = re.compile(r"^([a-z_][a-z0-9_]*)(?:\[(\d+)\])?$")


def _parse_path(path: str) -> list[tuple[str, int | None]]:
    parts = []
    for seg in path.split("."):
        m = _SEGMENT.match(seg)
        if not m:
            raise KeyError(path)
        parts.append((m.group(1), int(m.group(2)) if m.group(2) is not None else None))
    return parts
