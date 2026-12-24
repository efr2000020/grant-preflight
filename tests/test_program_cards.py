"""Every program card must validate and quote its call word for word on the cited page."""

import csv
import json
from pathlib import Path

import pytest

from src.programs.cards import load_cards

REPO_ROOT = Path(__file__).resolve().parents[1]
CARDS = load_cards()


def _norm(text: str) -> str:
    return " ".join(text.split())


with (REPO_ROOT / "data" / "processed" / "clean_pages.jsonl").open(encoding="utf-8") as _f:
    PAGES = {(r["doc_id"], r["page_number"]): r for r in map(json.loads, _f)}
with (REPO_ROOT / "data" / "corpus_manifest.csv").open(encoding="utf-8", newline="") as _f:
    MANIFEST = {r["doc_id"]: r for r in csv.DictReader(_f)}

REQUIREMENTS = [(c.program_id, r) for c in CARDS.values() for r in c.requirements]


def test_every_corpus_program_has_a_card():
    assert {r["program_id"] for r in MANIFEST.values()} <= set(CARDS)


@pytest.mark.parametrize("card", CARDS.values(), ids=lambda c: c.program_id)
def test_card_matches_manifest(card):
    for doc_id in card.source_doc_ids:
        assert doc_id in MANIFEST, f"{doc_id} not in manifest"
        assert MANIFEST[doc_id]["program_id"] == card.program_id
    assert card.official_url in {MANIFEST[d]["source_url"] for d in card.source_doc_ids}


@pytest.mark.parametrize("program_id, req", REQUIREMENTS, ids=lambda x: getattr(x, "requirement_id", x))
def test_requirement_quotes_its_page(program_id, req):
    page = PAGES.get((req.source.doc_id, req.source.page))
    assert page, f"{req.requirement_id}: cited page does not exist"
    assert page["source_page_label"] == req.source.page_label
    text = _norm(page["clean_text"])
    assert _norm(req.text) in text, f"{req.requirement_id}: text is not verbatim on the cited page"
    if req.context:
        assert _norm(req.context) in text, f"{req.requirement_id}: context is not verbatim on the cited page"


def test_code_rules_only_where_wording_is_absolute():
    # Hedged wording must stay with the model, never exclude in code.
    for _, req in REQUIREMENTS:
        if req.check_kind == "code":
            hedged = ("as a rule", "normally", "should", "desirable", "in principle")
            assert not any(w in req.text.lower() for w in hedged), req.requirement_id


# ---------- every judgement rule says why it needs the model (Task 5) ----------

REASONS_PATH = Path(__file__).resolve().parents[1] / "data" / "model_reasons.json"
# The plan's four kinds, plus "date_not_in_corpus": the rule is exact but the documents never say on which
# date it is measured (Türkiye's age limits, DAAD's "funding period begins").
REASON_KINDS = {"hedged_wording", "information_not_in_form", "needs_interpretation", "list_not_in_corpus",
                "date_not_in_corpus"}


def _reasons():
    return json.loads(REASONS_PATH.read_text(encoding="utf-8"))["reasons"]


def test_every_model_rule_has_a_reason():
    model_rules = {r.requirement_id for _, r in REQUIREMENTS if r.check_kind == "model"}
    reasons = _reasons()
    assert set(reasons) == model_rules, (sorted(model_rules - set(reasons)), sorted(set(reasons) - model_rules))
    for rid, entry in reasons.items():
        assert entry["reason"] in REASON_KINDS, rid
        assert len(entry["note"]) > 20, rid


def test_no_list_rule_when_the_list_is_in_the_corpus():
    # A rule may only blame a missing list if Egypt really is on no page of its program's documents.
    for rid, entry in _reasons().items():
        if entry["reason"] != "list_not_in_corpus":
            continue
        program_id = rid.split("-")[0]
        docs = set(CARDS[program_id].source_doc_ids)
        found = [k for k, page in PAGES.items() if k[0] in docs and "egypt" in page["clean_text"].lower()]
        assert not found, f"{rid}: Egypt is listed at {found}; make it an exact rule instead"
