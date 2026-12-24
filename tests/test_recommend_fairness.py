"""The open-submission ranking must be explainable and unbiased.

Order = window group (open now, dates vary, next window), then field of study where a program's documents state
its fields, then preferred countries. Equal programs share a rank. Nothing else (how many rules could be coded,
program ids, free text, university names, applicant id) may move a program.
"""

import copy
import json
import re
from pathlib import Path

import pytest

from src.programs.cards import load_cards
from src.programs.recommend import (
    FIELD_DATA,
    GROUP_ORDER,
    recommend,
    top_for_deep_check,
)
from src.schemas.applicant import ApplicantProfile

ROOT = Path(__file__).resolve().parents[1]
BASE = json.loads((ROOT / "data" / "samples" / "applicants" / "APP-SYN-002_recommend.json").read_text(encoding="utf-8"))
CARDS = load_cards()


def make(**goal) -> ApplicantProfile:
    d = copy.deepcopy(BASE)
    d["goal"].update(goal)
    return ApplicantProfile.model_validate(d)


def order(result):
    return [(i.rank, i.program_id) for i in result.items]


def item(result, pid):
    return next(i for i in result.items if i.program_id == pid)


def test_field_changes_order_only_where_the_documents_list_fields():
    civil = recommend(make(target_fields=["Civil engineering"]))
    arts = recommend(make(target_fields=["Fine arts"]))
    assert item(civil, "france_eiffel").field_match == "match"
    assert item(arts, "france_eiffel").field_match == "no_match"
    assert item(arts, "daad").field_match == "no_match"  # artistic disciplines go to other DAAD programmes
    for pid in ("stipendium_hungaricum", "chevening_scholarship", "turkiye_burslari", "mext_japan"):
        assert item(civil, pid).field_match == item(arts, pid).field_match == "neutral"
    moved = {i.program_id for i in civil.items} - {
        pid for pid in {i.program_id for i in civil.items}
        if FIELD_DATA[pid]["status"] in ("listed", "all_fields_except")}
    # Programs without field data keep the same group and relative order.
    assert [p for _, p in order(civil) if p in moved] == [p for _, p in order(arts) if p in moved]
    assert item(civil, "france_eiffel").rank < item(arts, "france_eiffel").rank


def test_a_field_reason_is_cited_to_the_program_documents():
    arts = recommend(make(target_fields=["Fine arts"]))
    eiffel = item(arts, "france_eiffel")
    assert any("FRANCE_EIFFEL_2027" in w and "p. 2" in w for w in eiffel.why)
    assert any(s.doc_id == "FRANCE_EIFFEL_2027" and s.page == 2 for s in eiffel.sources)


def test_a_program_with_no_exact_rule_is_not_ranked_lower_for_that_reason():
    # Eiffel has no exact rule for this profile; Stipendium Hungaricum has several. Same group, same field
    # standing (no field data for Stipendium; neutral field for Eiffel when no fields are given) -> same rank.
    r = recommend(make(target_fields=[]))
    eiffel, stip = item(r, "france_eiffel"), item(r, "stipendium_hungaricum")
    assert eiffel.group == stip.group == "open_now"
    assert eiffel.rules_checked == 0 and stip.rules_checked > 0
    assert eiffel.rank == stip.rank


def test_equal_programs_share_a_rank_and_ids_do_not_decide_order(monkeypatch):
    r = recommend(make(target_fields=[]))
    ranks = [i.rank for i in r.items]
    assert len(set(ranks)) < len(ranks)  # ties exist and are shown as ties
    # New copies all the way down: the cards from load_cards() are shared and must not change.
    renamed = {
        pid: c.model_copy(update={
            "program_id": "zz_" + pid,
            "requirements": [q.model_copy(update={"requirement_id": "zz_" + q.requirement_id})
                             for q in c.requirements],
        })
        for pid, c in CARDS.items()
    }
    monkeypatch.setattr("src.programs.recommend.FIELD_DATA", {"zz_" + k: v for k, v in FIELD_DATA.items()})
    r2 = recommend(make(target_fields=[]), cards={c.program_id: c for c in renamed.values()})
    assert [(i.rank, i.program_id.removeprefix("zz_")) for i in r2.items] == order(r)


def test_groups_follow_the_application_window():
    r = recommend(make(target_fields=["Civil engineering"]))
    window_group = {"open": "open_now", "varies": "dates_vary", "rolling": "dates_vary",
                    "closed_next_window": "next_window"}
    for i in r.items:
        assert i.group == window_group[i.window]
    assert [GROUP_ORDER.index(i.group) for i in r.items] == sorted(GROUP_ORDER.index(i.group) for i in r.items)


@pytest.mark.parametrize("change", [
    {"goal": {"target_fields": ["Data science", "Computer science"]}},          # field order
    {"experience_summary": "Een jaar data pipelines bouwen.",                    # free-text wording and language
     "motivation_statement": "أريد دراسة تعلم الآلة."},
    {"education": [{**BASE["education"][0], "institution": "Another Synthetic University"}]},  # university name
    {"applicant_id": "APP-SYN-999"},                                             # applicant id
])
def test_counterfactuals_do_not_change_the_result(change):
    before = recommend(ApplicantProfile.model_validate(BASE))
    d = copy.deepcopy(BASE)
    for key, value in change.items():
        d[key] = {**d[key], **value} if isinstance(value, dict) else value
    after = recommend(ApplicantProfile.model_validate(d))
    assert [(i.rank, i.program_id, i.group, i.field_match) for i in after.items] == \
           [(i.rank, i.program_id, i.group, i.field_match) for i in before.items]


PAGES = {(r["doc_id"], r["page_number"]) for r in map(json.loads, (ROOT / "data" / "processed" /
                                                                    "clean_pages.jsonl").open(encoding="utf-8"))}
SOURCE = re.compile(r"\((?:([A-Z0-9_]+), p\. (\d+)|program card|your form)\)$")


def test_every_why_line_has_a_source():
    # Each reason ends with where it comes from: a corpus page, the reviewed program card (dates, host
    # countries), or the applicant's own form. Corpus pages must exist and be in the item's sources.
    p = make(target_fields=["Fine arts"], preferred_countries=["FR"])
    for i in recommend(p).items:
        assert i.why, i.program_id
        for line in i.why:
            m = SOURCE.search(line)
            assert m, (i.program_id, line)
            if m.group(1):
                key = (m.group(1), int(m.group(2)))
                assert key in PAGES, line
                assert key in {(s.doc_id, s.page) for s in i.sources}, line


def test_rule_counts_are_reported():
    r = recommend(make())
    for i in r.items:
        applicable = [q for q in CARDS[i.program_id].requirements
                      if not q.applies_to_levels or "master" in q.applies_to_levels]
        assert i.rules_total == len(applicable)
        assert i.rules_checked == len(i.filter.checks) <= i.rules_total


def test_top_for_deep_check_takes_six_and_keeps_ties_whole():
    r = recommend(make(target_fields=["Civil engineering"]))
    top = top_for_deep_check(r)
    assert top == [i.program_id for i in r.items][: len(top)]
    assert len(top) >= min(6, len(r.items))
    if len(top) > 6:  # only grown to keep a tie at the cut together
        assert r.items[5].rank == r.items[len(top) - 1].rank
    assert top_for_deep_check(r, n=100) == [i.program_id for i in r.items]


def test_field_data_quotes_its_pages_and_covers_every_program():
    text = {(r["doc_id"], r["page_number"]): " ".join(r["clean_text"].split())
            for r in map(json.loads, (ROOT / "data" / "processed" / "clean_pages.jsonl").open(encoding="utf-8"))}
    assert set(FIELD_DATA) == set(CARDS)
    for pid, d in FIELD_DATA.items():
        assert d["status"] in {"listed", "all_fields", "all_fields_except", "listed_elsewhere", "not_stated"}, pid
        if d["status"] == "not_stated":
            assert d["note"], pid
            continue
        assert d["doc_id"] in CARDS[pid].source_doc_ids, pid
        assert " ".join(d["quote"].split()) in text[(d["doc_id"], d["page"])], pid


# Reviewed with Mahmoud on 24 Dec: words that matched the wrong area, and fields the page leaves unclear.
@pytest.mark.parametrize("field, eiffel, daad", [
    ("Civil engineering", "match", "neutral"),
    ("Software design", "match", "neutral"),
    ("Art history", "no_match", "neutral"),        # "history" alone is not French history
    ("Islamic history", "no_match", "neutral"),
    ("French literature", "match", "neutral"),
    ("Digital arts", "no_match", "neutral"),       # "digital" alone is not digital technology
    ("Digital marketing", "match", "neutral"),     # via marketing (Economics and Management)
    ("Graphic design", "no_match", "no_match"),    # DAAD: "Fine Art/Design/Film" programmes
    ("Interior design", "no_match", "no_match"),
    ("Urban planning", "neutral", "neutral"),      # not named by Eiffel, not clearly outside; DAAD names Urban Design only
    ("Chemistry", "neutral", "neutral"),           # exact science, but none of Eiffel's named areas
    ("Physics", "neutral", "neutral"),
    ("Agriculture", "neutral", "neutral"),
    ("Psychology", "no_match", "neutral"),
])
def test_reviewed_field_matches(field, eiffel, daad):
    from src.programs.recommend import field_match

    assert field_match(CARDS["france_eiffel"], [field])[0] == eiffel
    assert field_match(CARDS["daad"], [field])[0] == daad


# A field is only "no_match" when it is clearly outside every listed area; a field the data cannot place is
# neutral, so an applicant is never pushed down because their field's wording was not foreseen.
@pytest.mark.parametrize("field", [
    "Mathematical sciences", "Biological sciences", "Biochemistry", "Microbiology", "Genetics", "Neuroscience",
    "Pharmaceutical sciences", "Economic development", "Banking", "Political sciences", "Laws", "Mechatronics",
    "Data analytics", "Operations research", "Public policy", "Robotics", "Epidemiology",
])
def test_eiffel_word_forms_and_related_fields_match(field):
    from src.programs.recommend import field_match

    assert field_match(CARDS["france_eiffel"], [field])[0] == "match", field


@pytest.mark.parametrize("field", ["Archaeology", "Hospitality", "Sports science", "Library science", "Aviation"])
def test_eiffel_fields_it_cannot_place_are_neutral_not_pushed_down(field):
    from src.programs.recommend import field_match

    assert field_match(CARDS["france_eiffel"], [field])[0] == "neutral", field


@pytest.mark.parametrize("field", ["Fine arts", "English literature", "Education", "Psychology", "Sociology",
                                   "Journalism", "Music", "Theology", "Philosophy", "Arabic language"])
def test_eiffel_fields_clearly_outside_the_seven_areas(field):
    from src.programs.recommend import field_match

    assert field_match(CARDS["france_eiffel"], [field])[0] == "no_match", field


def test_a_stem_never_matches_an_unrelated_word():
    from src.programs.recommend import field_match

    assert field_match(CARDS["france_eiffel"], ["Biography writing"])[0] != "match"
    assert field_match(CARDS["france_eiffel"], ["Bioinformatics"])[0] == "match"
