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
