# Checker hand-off (for the tuned eligibility checker)

`excerpts.jsonl`: one line per (test case, judgement rule) that the 40 test cases send to the model:
92 lines. Each line has `case_id`, `program_id`, `requirement_id` and `messages` (system prompt
`prompts/v1/eligibility_checker_v1.md` + user turn in the training format). There is no assistant turn
and no gold label: run the checker on it and map its label with `to_rule_outcome`
(met -> pass, not_met -> fail, needs_human_review -> unknown).

Regenerate after any card, form or prompt change:

    python -m src.programs.excerpt

How the applicant text is built (`src/programs/excerpt.py`): the study goal, then only the form fields the
rule's category needs (a grade rule never shows jobs), at most 78 words (the longest training excerpt),
free text screened for instructions first, and "not given on the form" for anything missing.
Measured on this file: median 26 words, longest 52, none cut.
