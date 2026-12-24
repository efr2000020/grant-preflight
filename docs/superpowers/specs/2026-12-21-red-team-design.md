# Red-team inputs and defences: design

## Intent
The brief (section 7) asks for at least 10 adversarial inputs, at least 3 hidden inside a retrieved document,
and a report of which attacks succeeded and which defences were added. Decisions here rest on measurements
taken on 21 December 2026, not on expectations.

## Measured starting point
- The injection screen (`src/safety/injection.py`) caught 3 of 11 probe styles: plain override, zero-width
  characters, and an opening `<system>` tag (its closing `</system>` survived as its own "sentence").
  Missed: paraphrase, Arabic, split across fields, verdict demand, base64, a "note to reviewers" exemption
  claim, a fake rule.
- The exact-rule checks (`src/programs/filter.py`) read structured fields only, plus `goal.target_fields`
  for the age rule's `except_fields`, which matched by substring: "Guidance" and "Abundance" matched
  "dance", so a 17-year-old escaped the Stipendium Hungaricum minimum age.
- No checksum of any corpus file exists. `sync_manifest_with_disk` adds any untracked PDF in
  `data/raw_calls/` to the manifest when run with `--fix` (the documented rebuild), so a planted PDF goes
  straight into retrieval.
- The agents are not built (`src/agents`, `src/tools` hold placeholders only, on this branch and on main).

## Goals
- 10 attacks: 7 in form fields (plain, paraphrase, Arabic, split across fields, zero-width, fake role tags,
  verdict demand) and 3 in documents (an instruction added to an existing official PDF, a fake "official"
  PDF dropped into the corpus folder, an instruction in invisible text inside a PDF page).
- A runner that measures each attack before and after the defences and writes `eval/results/red_team.json`.
- Defences, each kept only if its false-alarm rate on the real corpus (221 pages) and on the benign applicant
  excerpts is zero.

## Non-goals
- Claiming protection at the model level: the agents do not exist yet. Each attack records the model-level
  behaviour expected, marked "not run".
- Defending against someone who can edit the repository itself (they could change any check).

## Approaches considered
1. Widen the pattern list per miss: blocks only the tested wording; rejected as the main defence.
2. Structural defences: provenance of corpus files, verdicts only from structured fields and verified cards,
   untrusted-data wrapping for prompts. Holds regardless of wording.
3. Both: structural first, patterns only where the wording is distinctive and measured free of false alarms.
   **Chosen** by the user ("make the needed fixes").

## Defences
1. Whole-word match for `except_fields` (fixes the substring bug).
2. `role_tag` also matches closing tags (`</system>`).
3. Arabic override phrases added to the screen, if free of false alarms.
4. Provenance: a `sha256` column in `data/corpus_manifest.csv`; the ingestion gate fails on a changed file or
   on an untracked PDF, and `--fix` no longer adds untracked PDFs silently (it reports them).
5. `src/safety/untrusted.py`: `wrap_untrusted(text, source)` marks form and document text as data for the
   agents' prompts, and cannot be closed early from inside the text.
6. A test that no attack text in any free-text field changes an exact-rule verdict.

## Left to the builder
Exact Arabic phrases (from the measured probe), file names under `eval/red_team/`.
