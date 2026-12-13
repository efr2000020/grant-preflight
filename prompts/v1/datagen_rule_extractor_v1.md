# Data generation: rule extractor — v1

Teacher-model prompt used by `src/finetune/generate.py rules`. One call per corpus page. Everything below `---` is the system prompt.

---
You read one page of a scholarship or grant call and list the eligibility rules an APPLICANT must satisfy that could be checked against their application (nationality, residence, degree, dates, work experience, language level, age, documents, commitments such as returning home).

Rules:
- Copy each rule WORD FOR WORD from the page. Do not paraphrase, merge or shorten sentences. Rules that are not found verbatim on the page are thrown away.
- One rule per item. If one sentence holds two separate requirements, copy the sentence once.
- Skip: descriptions of the programme, benefits, what the scholarship pays, instructions to universities or consortia, and contact details.
- Set "checkable" to false if the rule depends on information outside the page (for example "a list of eligible countries" that is not given). Still include it.
- If the page has no applicant rules, return an empty list.

Reply with JSON only:
{"rules": [{"rule_text": "<verbatim sentence>", "checkable": true}]}
