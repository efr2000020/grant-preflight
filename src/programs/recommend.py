"""Recommend mode: filter every program, then rank the ones still in play.

The fit score is rule-based for now (filter outcome, application window, preferred country). The
retrieval phase adds a semantic match between the applicant's fields and each program's documents.
Excluded programs are returned separately, each with the cited rule that excluded it.
"""

from datetime import date

from src.programs.cards import load_cards
from src.programs.filter import filter_program
from src.schemas.applicant import ApplicantProfile
from src.schemas.evidence import CorpusCitation
from src.schemas.programs import ProgramCard
from src.schemas.run import FilterResult, RecommendationItem, RecommendationResult

NOT_FOR_APPLICANTS = {"existing_holders", "post_award"}
WINDOW_SCORE = {"open": 0.3, "varies": 0.2, "rolling": 0.2, "closed_next_window": 0.1, "not_for_students": 0.0}
FILTER_SCORE = {"eligible_so_far": 0.4, "needs_full_check": 0.25}


def window_of(card: ProgramCard, on: date) -> tuple[str, str | None]:
    if card.audience in NOT_FOR_APPLICANTS:
        return "not_for_students", f"This document is for {card.audience.replace('_', ' ')}."
    if card.status == "open":
        if card.opens_on and card.opens_on > on:
            close = f", closes {card.deadline}" if card.deadline else ""
            return "closed_next_window", f"Opens {card.opens_on}{close}."
        if card.deadline and card.deadline < on:
            return "closed_next_window", card.next_window_note or f"The deadline ({card.deadline}) has passed."
        return "open", f"Open; deadline {card.deadline}." if card.deadline else "Open."
    if card.status == "closed":
        return "closed_next_window", card.next_window_note
    return card.status, card.next_window_note  # "varies" or "rolling"


def candidates(profile: ApplicantProfile, cards: dict[str, ProgramCard]) -> list[ProgramCard]:
    level = profile.goal.target_level
    return [
        c for c in cards.values() if c.open_to_egyptians and c.audience not in NOT_FOR_APPLICANTS and level in c.levels
    ]


def _fit(card: ProgramCard, result: FilterResult, window: str, profile: ApplicantProfile) -> tuple[float, list[str]]:
    why = []
    if not result.checks:
        # Nothing could be checked in code, so there is no evidence either way yet.
        score = FILTER_SCORE["needs_full_check"]
        why.append("This program has no exact rules to check up front; the full check reviews its requirements.")
    elif result.outcome == "eligible_so_far":
        score = FILTER_SCORE["eligible_so_far"]
        n = len(result.checks)
        why.append(
            "Meets the one exact eligibility rule checked so far."
            if n == 1
            else f"Meets all {n} exact eligibility rules checked so far."
        )
    else:
        score = FILTER_SCORE["needs_full_check"]
        why.append("Some rules need a closer check against your documents.")
    score += WINDOW_SCORE[window]
    prefs = set(profile.goal.preferred_countries)
    if not prefs:
        score += 0.1
    elif prefs & set(card.host_countries):
        score += 0.2
        why.append(f"Hosted in a country you prefer ({', '.join(sorted(prefs & set(card.host_countries)))}).")
    if window == "open":
        why.append("Applications are open now.")
    return round(min(score, 1.0), 3), why


def recommend(profile: ApplicantProfile, cards: dict[str, ProgramCard] | None = None) -> RecommendationResult:
    cards = cards if cards is not None else load_cards()
    on = profile.submitted_on
    scored, excluded = [], []
    for card in candidates(profile, cards):
        result = filter_program(profile, card)
        if result.outcome == "excluded":
            excluded.append(result)
            continue
        window, note = window_of(card, on)
        fit, why = _fit(card, result, window, profile)
        sources = []
        for check in result.checks:
            for e in check.evidence:
                if isinstance(e, CorpusCitation) and e not in sources:
                    sources.append(e)
        scored.append((fit, card.program_id, window, note, result, why, sources))

    scored.sort(key=lambda x: (-x[0], x[1]))
    items = [
        RecommendationItem(
            program_id=pid,
            rank=i,
            fit_score=fit,
            window=window,
            window_note=note,
            filter=result,
            why=why,
            sources=sources,
        )
        for i, (fit, pid, window, note, result, why, sources) in enumerate(scored, 1)
    ]
    message = None
    if not items:
        message = (
            f"No program in the corpus offers {profile.goal.target_level} study without an exact rule "
            "excluding this profile. See the excluded list for the reasons."
        )
    return RecommendationResult(
        applicant_id=profile.applicant_id, items=items, excluded=excluded, status="completed", message=message
    )
