"""Small shared types used by the applicant, program and run schemas."""

import re
from typing import Annotated, Literal

from pydantic import AfterValidator

SCHEMA_VERSION = "1.0"

DegreeLevel = Literal["secondary", "associate", "bachelor", "master", "doctorate", "postdoc"]
DEGREE_ORDER: dict[str, int] = {
    "secondary": 0, "associate": 1, "bachelor": 2, "master": 3, "doctorate": 4, "postdoc": 5,
}

# Egyptian university grade classifications, lowest to highest.
EgyptianClassification = Literal["pass", "good", "very_good", "excellent"]
CLASSIFICATION_ORDER: dict[str, int] = {"pass": 0, "good": 1, "very_good": 2, "excellent": 3}

_ISO2 = re.compile(r"^[A-Z]{2}$")


def _country(code: str) -> str:
    code = code.strip().upper()
    if not _ISO2.match(code):
        raise ValueError(f"country must be a two-letter ISO 3166-1 code such as 'EG', got {code!r}")
    return code


CountryCode = Annotated[str, AfterValidator(_country)]
