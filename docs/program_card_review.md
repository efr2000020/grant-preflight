# Program card review (21 December 2026)

Reviewed: the 7 cards in `data/program_cards/` (37 requirements, 15 of them code rules).
Review done with Claude (AI assistant); approval to mark the cards `verified` rests with the data owner.

## What was checked

| Check | Method | Result |
|---|---|---|
| Every quote is on the cited page | Text of the original PDF page (PyMuPDF), hyphenation and spacing ignored | 37 of 37 found on exactly the cited page |
| Every context line is on the same page | Same | All found |
| Printed page labels | Erasmus+ extract: printed numbers 293 and 298 match `p. 289 + page` | Correct |
| Code rules match the wording | Read each quote in context; only absolute wording ("must", "not eligible", "will not be considered") may be a code rule | 1 change (below) |
| Card dates | Compared with the documents and the official pages | 3 dates come from official pages, not the corpus (below) |

## Changes made

- `daad-first-degree` is now a model check. The rule says the first degree must be finished "at the
  latest by the time the funding period begins", and page 2 says funding can start with a 2-, 4- or
  6-month German course before the programme. The start date therefore depends on the student, and the
  earlier 1 October 2027 cutoff was an inference, not a quoted threshold.
- `france_eiffel` note: 6 January 2027 is the deadline for institutions; students must meet each
  institution's earlier internal deadline (for example 26 November 2026 at Université Paris-Saclay).

## Dates confirmed outside the corpus

| Card | Date | Official source |
|---|---|---|
| chevening_scholarship | Deadline 6 October 2026, 11:00 UTC | chevening.org/application-timeline |
| chevening_fellowship | Deadline 27 October 2026, 12:00 UTC | chevening.org fellowship page |
| france_eiffel | Institutions' deadline 6 January 2027 | Corroborated by university and listing sites; Campus France's own page still showed the 2026 campaign |

Both Chevening programmes are closed, so their date-based rules cannot exclude anyone (see
`src/programs/filter.py`, `cycle_has_passed`).

## Known limits of the code rules

- `excluded_status` sees only the status in the applicant's country of residence. A US green-card holder
  living in Egypt is not caught by `fulbright_egypt-no-green-card`; the full check must ask.
- `stipendium_hungaricum-no-protected-status` is limited to status held in Hungary, the reading that
  cannot wrongly exclude someone.

# Review of the 5 new cards (21 December 2026)

Reviewed: `mext_japan`, `gks_korea`, `fulbright_egypt_masters`, `turkiye_burslari`,
`invest_your_talent_italy` (42 requirements, 20 code rules after the changes below). Review done with
Claude; approval rests with the data owner.

## Checks

| Check | Result |
|---|---|
| Every quote and context line on the cited page of the original PDF | 42 of 42 found |
| Code rules match their wording, numbers and dates | 3 changes (below) |
| Card dates against the documents | All in the corpus: MEXT 14 and 21 May 2026, GKS-U 30 Sept 2026, Italy 11 May 2026, Fulbright "opens in February 2027", Türkiye 10 Jan-20 Feb (standing calendar; the 2026 announcement used the same dates) |
| Age rules equal the stated birth-date cutoffs | MEXT research: born on or after 2 Apr 1992 = at most 34 on 1 Apr 2027. GKS-U: born after 1 Mar 2002 = at most 24 on 1 Mar 2027. Italy: born on or after 1 Jan 2000 = at most 26 on 31 Dec 2026 |
| Italy country list | 23 countries mapped to ISO codes, Egypt included |

## Changes made

- `invest_your_talent_italy-permanent-residence` is now a model check. "Permanently resident there"
  is not the same as the current country of residence: an Egyptian studying abroad for a year may
  still be permanently resident in Egypt, and the code rule would have excluded them.
- TOEFL iBT: tests taken from 21 January 2026 report a 1-6 band score (GKS-U 2027 guidelines, p. 20),
  while Fulbright states "TOEFL iBT 80" on the old 0-120 scale. The filter now treats a TOEFL iBT
  score of 6 or less as "unknown, convert first" instead of comparing it with an old-scale minimum.
- `mext_japan-research-grade` accepts either "75%" or "GPA 3 out of 4", as the page states; a new
  `min_gpa_4` field on grade rules carries the GPA alternative.

## Rules deliberately left to the model

- MEXT undergraduate and college-of-technology age limits: worded "in principle", with exceptions for
  country circumstances such as military service.
- Türkiye age limits: the page does not say on which date age is counted.
- GKS-U grades: three alternatives (80%, top 20% of the class, or a CGPA minimum); the form records
  only some of them.
- Fulbright "Very Good" for sciences: depends on the field, which only the model can judge.

## Known limits

- GKS-U also excludes applicants whose parents hold Korean citizenship; the form does not ask about
  parents, so the full check must.
- Türkiye also excludes people who have lost Turkish citizenship; the form records current
  citizenships only.
