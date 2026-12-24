"""Recommend mode: filter every program, then order the ones still in play.

There is no score. Programs are ordered by three steps, each with a stated reason:
1. Group, from the application window: open now, dates vary, next window.
2. Field of study, only where a program's documents state its fields (data/program_fields.json): a target field
   that matches comes before a program that states nothing, which comes before one whose listed fields do not
   include it. Field data never excludes a program.
3. Preferred host countries, only if the applicant named some.
Programs equal on all three share a rank. How many rules could be checked in code, the filter outcome, program
ids and free text do not move a program: those would favour programs that are easier to code, not better fits.
Excluded programs are returned separately, each with the cited rule that excluded it.
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

from src.programs.cards import load_cards
from src.programs.filter import applies, filter_program
from src.schemas.applicant import ApplicantProfile
from src.schemas.evidence import CorpusCitation
from src.schemas.programs import ProgramCard
from src.schemas.run import RecommendationItem, RecommendationResult

NOT_FOR_APPLICANTS = {"existing_holders", "post_award"}
FIELDS_PATH = Path(__file__).resolve().parents[2] / "data" / "program_fields.json"
FIELD_DATA: dict[str, dict] = json.loads(FIELDS_PATH.read_text(encoding="utf-8"))["programs"]

GROUP_ORDER = ["open_now", "dates_vary", "next_window"]
GROUP_OF_WINDOW = {"open": "open_now", "varies": "dates_vary", "rolling": "dates_vary",
                   "closed_next_window": "next_window"}
FIELD_ORDER = {"match": 0, "neutral": 1, "not_given": 1, "no_match": 2}
DEEP_CHECK_N = 6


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


def _field_data(card: ProgramCard) -> dict:
    return FIELD_DATA.get(card.program_id, {"status": "not_stated"})


def _hits(terms: list[str], fields: list[str]) -> bool:
    """Whole-word match; a term ending in * matches any word that starts with it ("bio*" -> "biochemistry")."""
    text = " ".join(f.lower() for f in fields)
    for t in terms:
        stem = t.endswith("*")
        pattern = rf"\b{re.escape(t.rstrip('*'))}" + (r"\w*" if stem else r"\b")
        if re.search(pattern, text):
            return True
    return False


def field_match(card: ProgramCard, fields: list[str]) -> tuple[str, str | None, CorpusCitation | None]:
    """(match status, reason line, citation). Only 'listed' and 'all_fields_except' data can move a program."""
    data = _field_data(card)
    if not fields:
        return "not_given", None, None
    status = data["status"]
    if status not in ("listed", "all_fields_except"):
        return "neutral", None, None
    cite = CorpusCitation(doc_id=data["doc_id"], page=data["page"], page_label=data["page_label"])
    src = f"({data['doc_id']}, p. {data['page']})"
    your = ", ".join(fields)
    if status == "listed":
        hit = [a["name"] for a in data["areas"] if _hits(a["match_terms"], fields)]
        if hit:
            return "match", f"Your field ({your}) fits its listed area: {'; '.join(hit)} {src}", cite
        if _hits(data.get("outside_terms", []), fields):
            return "no_match", f"Your field ({your}) is not among its listed areas; the full check decides {src}", cite
        return "neutral", f"Your field ({your}) may fit its listed areas; the full check decides {src}", cite
    excluded = [a["name"] for a in data["areas"] if _hits(a["match_terms"], fields)]
    if excluded:
        return "no_match", f"Your field ({your}) belongs to {excluded[0]}; the full check decides {src}", cite
    return "neutral", None, None


def _country_step(card: ProgramCard, profile: ApplicantProfile) -> tuple[int, str | None]:
    prefs = set(profile.goal.preferred_countries)
    if not prefs:
        return 0, None
    hit = prefs & set(card.host_countries)
    if hit:
        return 0, f"Hosted in a country you prefer: {', '.join(sorted(hit))} (your form)"
    return 1, None


def _rules_total(card: ProgramCard, profile: ApplicantProfile) -> int:
    return sum(1 for r in card.requirements if applies(r, profile))


def recommend(profile: ApplicantProfile, cards: dict[str, ProgramCard] | None = None) -> RecommendationResult:
    cards = cards if cards is not None else load_cards()
    on = profile.submitted_on
    rows, excluded = [], []
    for card in candidates(profile, cards):
        result = filter_program(profile, card)
        if result.outcome == "excluded":
            excluded.append(result)
            continue
        window, note = window_of(card, on)
        group = GROUP_OF_WINDOW[window]
        fmatch, fline, fcite = field_match(card, profile.goal.target_fields)
        cstep, cline = _country_step(card, profile)

        why = [{"open_now": "Applications are open now (program card)",
                "dates_vary": "Dates vary by host; check the call (program card)",
                "next_window": "Closed now; listed for its next window (program card)"}[group]]
        if fline:
            why.append(fline)
        if cline:
            why.append(cline)
        n = len(result.checks)
        why.append(
            f"No exact rule rules you out; {n} of {_rules_total(card, profile)} rules checked in code (program card)"
        )

        sources = [fcite] if fcite else []
        for check in result.checks:
            for e in check.evidence:
                if isinstance(e, CorpusCitation) and e not in sources:
                    sources.append(e)
        key = (GROUP_ORDER.index(group), FIELD_ORDER[fmatch], cstep)
        # Display order inside a tie: sooner deadline first, then name. Neither changes the shared rank.
        fields = {
            "program_id": card.program_id, "group": group, "field_match": fmatch, "window": window,
            "window_note": note, "filter": result, "rules_checked": n,
            "rules_total": _rules_total(card, profile), "why": why[:5], "sources": sources,
        }
        rows.append((key, card.deadline or date.max, card.name, fields))

    rows.sort(key=lambda r: r[:3])
    items, prev_key, rank = [], None, 0
    for pos, (key, _, _, fields) in enumerate(rows, 1):
        if key != prev_key:
            rank, prev_key = pos, key
        items.append(RecommendationItem(rank=rank, **fields))
    message = None
    if not items:
        message = (
            f"No program in the corpus offers {profile.goal.target_level} study without an exact rule "
            "excluding this profile. See the excluded list for the reasons."
        )
    return RecommendationResult(
        applicant_id=profile.applicant_id, items=items, excluded=excluded, status="completed", message=message
    )


def top_for_deep_check(result: RecommendationResult, n: int = DEEP_CHECK_N) -> list[str]:
    """The first n programs for the full (model) check; the rest stay listed.

    A tie at the cut is kept whole, so which of two equal programs gets checked never depends on its name.
    """
    items = result.items
    if len(items) <= n:
        return [i.program_id for i in items]
    cut = n
    while cut < len(items) and items[cut].rank == items[n - 1].rank:
        cut += 1
    return [i.program_id for i in items[:cut]]
