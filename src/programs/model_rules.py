"""Rules left for the model: the judgement rules (check_kind "model") a run sends to the tuned checker.

Exact rules are decided in code (src/programs/filter.py). Every other rule that applies to the applicant's target
level goes to the model, together with the evidence stored for it in advance (src/rag/index.py), so no search runs
at check time. Why each rule needs the model is written in data/model_reasons.json.

    from src.rag.service import RetrievalService
    checks = rules_for_model(profile, ["daad", "mext_japan"], RetrievalService.load())
"""

from __future__ import annotations

from dataclasses import dataclass

from src.programs.cards import load_cards
from src.programs.filter import applies
from src.rag.service import RetrievalService, Retrieved
from src.schemas.applicant import ApplicantProfile
from src.schemas.programs import Requirement


@dataclass(frozen=True)
class ModelCheck:
    program_id: str
    requirement: Requirement
    evidence: list[Retrieved]


def rules_for_model(
    profile: ApplicantProfile, program_ids: list[str], service: RetrievalService | None = None
) -> list[ModelCheck]:
    """Judgement rules for these programs at the applicant's target level.

    Order: programs as given (the recommender's ranking), each program's rules in card order.
    """
    if not isinstance(profile, ApplicantProfile):
        raise TypeError("profile must be an ApplicantProfile")
    cards = load_cards()
    unknown = [p for p in program_ids if p not in cards]
    if unknown:
        raise ValueError(f"Unknown program id(s): {unknown}")
    service = service or RetrievalService.load()
    out = []
    for pid in program_ids:
        for req in cards[pid].requirements:
            if req.check_kind == "model" and applies(req, profile):
                out.append(ModelCheck(pid, req, service.evidence_for(req.requirement_id)))
    return out
