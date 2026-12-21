# Shared contracts (v1)

The application form, the verified program facts and the filter results are Pydantic models in
`src/schemas/`. Every module reads and writes these, so they change only through a PR the team reviews.
Bump `SCHEMA_VERSION` in `src/schemas/common.py` when a field changes.

## How a request flows through them

1. The student fills in an `ApplicantProfile` (`applicant.py`). Its `goal.mode` is either
   `check_one` (with a `target_program_id`) or `recommend`.
2. Each program has a hand-verified `ProgramCard` (`programs.py`). Every `Requirement` quotes the call word
   for word and cites its page with a `CorpusCitation`.
3. The hard filter runs only requirements with `check_kind: "code"`. Each gives a `RuleCheck`
   (`pass`, `fail` or `unknown`), and together they give a `FilterResult` (`run.py`):
   - `excluded` only when a code rule fails. A failure must cite both the rule (corpus) and the applicant's
     own field (form), so the student sees exactly why.
   - `needs_full_check` when any rule is unknown, for example a missing test score.
   - `eligible_so_far` when every code rule passes. Judgement rules are still checked later.
4. In `recommend` mode the results become a ranked `RecommendationResult`. Excluded programs are listed
   separately with their reasons, and an empty result carries a message rather than an error.

## Design choices

- **Dates are relative to `submitted_on`**, never the machine clock, so a profile is judged the same way
  every time it is replayed in tests or evaluation.
- **No names.** `applicant_id` must look like `APP-...`; names, emails and ID numbers have no field.
- **Citizenship, not visa.** `personal.citizenships` lists every citizenship (programs exclude dual
  nationals of the host country), and `status_in_residence_country` records refugee, asylum or residence
  status for applicants living abroad.
- **Grades in their original form.** A degree keeps its percentage, its GPA with scale, and the Egyptian
  classification (`pass` to `excellent`) as given. Conversions are the calculator tool's job.
- **Strict parsing.** Unknown fields are rejected (`extra="forbid"`), so a model reply with a misspelled
  key fails validation and goes to the repair step instead of being silently dropped.
- **Two citation namespaces.** `CorpusCitation` points at a retrieved chunk; `FormCitation` points at a form
  field by path, such as `education[0].grade_percent`. `check_citations` reports any citation that does not
  resolve against the retrieved chunks or the submitted form. The hard filter cites program cards rather than
  retrieved chunks (no `chunk_id`); pass `card_pages=card_citation_pages()` so those resolve against the
  pages of verified cards. A form citation must point at a field that holds a value, so an `unknown` caused by
  missing data cites only the rule.

## Machine-checkable rules

| `kind` | Checks | Example |
|---|---|---|
| `age` | Whole years on `as_of`, with optional min and max; `except_fields` lists fields the rule does not cover | Stipendium Hungaricum: at least 18 on 31 Aug 2027, except Dance |
| `required_citizenship` | Holds one of the listed citizenships | MEXT via the Cairo embassy: `EG` |
| `excluded_citizenship` | Holds none of them, even as a dual citizen | Fulbright: `US` |
| `excluded_status` | Not refugee, asylum-seeker and so on, optionally only in some countries | Stipendium Hungaricum |
| `residence` | Lives in one of the listed countries | Fulbright Egyptian Student Program: `EG` |
| `excluded_residence` | Does not live in any listed country | Chevening: not resident in `GB` |
| `min_degree` | Has completed this level or higher; with `completed_by`, an expected degree ending by then also counts | Chevening: bachelor's finished by 6 Oct 2024 |
| `max_degree` | Holds no completed degree at this level or higher | GKS-U: no bachelor's holders |
| `degree_recency` | Latest degree at a level is at most N years old on `as_of` | DAAD Master's: 6 years |
| `min_grade` | Percentage or Egyptian classification at a level | MEXT research: 75% |
| `language_min` | Any one listed test at or above its score | Fulbright: TOEFL iBT 80 or IELTS 6.5 |
| `work_experience_min` | Total hours of work, optionally after the first degree | Chevening: 2,800 hours |

Anything that needs judgement (relevance of experience, quality of a study plan) is `check_kind: "model"`
or `"human"` and never excludes an applicant in the hard filter.

## Files

| File | Holds |
|---|---|
| `src/schemas/common.py` | `SCHEMA_VERSION`, degree levels, Egyptian grade classes, ISO country codes |
| `src/schemas/applicant.py` | `ApplicantProfile` and its parts; `get_field` / `has_field` for form citations |
| `src/schemas/programs.py` | `ProgramCard`, `Requirement`, the rule types above |
| `src/schemas/evidence.py` | `CorpusCitation`, `FormCitation`, `check_citations` |
| `src/schemas/run.py` | `RuleCheck`, `FilterResult`, `RecommendationItem`, `RecommendationResult`, `RunStatus` |
| `src/schemas/export.py` | Writes `schemas/json/*.json` |
| `data/samples/applicants/` | Two synthetic profiles, one per mode |

The older `documents.py` and `outputs.py` stay unchanged for now; the agents move to the new contracts
when the graph is built.

## Checking

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest                 # contract and smoke tests
python -m src.schemas.export     # after changing a schema, then commit schemas/json/
```
