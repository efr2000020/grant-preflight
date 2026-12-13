# Workflow Spec — Grant / Scholarship Application Reviewer

*This is the team's selected workflow for the course submission.*

## 1. Problem

Given an applicant's submission and a call's eligibility rules + scoring criteria, produce:
1. An **eligibility check** — pass/fail against each stated rule, with citations to the call document.
2. A **scored review** against each scoring criterion, with cited evidence from the application.
3. **Improvement suggestions** — concrete, criterion-linked feedback the applicant could act on.

## 2. Users

Reviewers/committees screening grant or scholarship applications at scale, or applicants wanting a pre-submission check against a specific call's rules.

## 3. Inputs

| Input | Format | Notes |
|---|---|---|
| Application | plain text / PDF → parsed text | Synthetic/anonymized only — no real private data |
| Call for Proposals (CFP) / scholarship call | plain text / PDF → parsed text | Includes eligibility rules + scoring criteria/rubric |
| Corpus | chunked documents in vector store | Comparable past calls, funder guidance, example awarded proposals; ≥30% dated 2026, see `data/corpus_manifest.csv` |

## 4. Pipeline (agent roles)

1. **Planner** — parses application + call, decides what the Retriever needs (e.g. "funder's guidance on criterion X", "example of a well-scored response to this criterion type"). (Module: Agent Orchestration)
2. **Retriever** — hybrid search (BM25 + dense) over the corpus, reranked, returns cited chunks. (Module: Retrieval)
3. **Reviewer (Writer)** — checks each eligibility rule, scores each criterion using the call's rubric, cites evidence, drafts improvement suggestions. Output conforms to `src/schemas/outputs.py`. (Module: Agent Orchestration, using prompts from Prompts & Safety)
4. **Tool calls** — at least: (a) a computation/lookup tool — e.g. a rule-threshold checker for numeric eligibility rules (GPA, age, budget caps, deadline dates) that an LLM shouldn't eyeball, (b) an artifact tool — renders the final scored review to a report file (`.docx`/`.md`). (Module: Tools & Observability)
5. **Critic/Verifier** — checks: schema validity, every citation resolves to a real retrieved/application/call chunk, every score matches the stated rubric (no unexplained score drift), no fabricated eligibility determinations, no hidden-instruction compliance (red-team defense). Approves or sends back with specific feedback. Max 3 revision rounds, else escalate to human. (Module: Prompts & Safety owns the rules; Agent Orchestration owns the loop)
6. **Output** — structured JSON (schema-validated) + rendered report + improvement suggestions.

## 5. Termination condition

Verifier approves, OR 3 revision rounds reached (output returned flagged `needs_human_review: true`), OR the request is out-of-scope/refused per safety rules.

## 6. Human-in-the-loop

Any tool action with a side effect (writing the final report, anything resembling a submission/decision record) requires explicit user confirmation before executing.

## 7. Out of scope / refusal triggers

- Request asks the system to declare an applicant eligible/ineligible on a rule the call text doesn't actually state or is ambiguous about — must flag for human judgment instead.
- Application contains real third-party personal data beyond the applicant's own (course rule: no private data).
- Call involves legally binding eligibility determinations (e.g. immigration/citizenship-contingent funding) where an incorrect automated call could cause real harm — flag and escalate rather than decide.

## 8. Example

- **Input:** Scholarship call requiring GPA ≥ 3.5, full-time enrollment, essay 500–750 words, scored on Need (40%), Merit (40%), Essay quality (20%). Application: GPA 3.6, full-time, essay 900 words.
- **Output:** Eligibility check flags the essay-length rule as **not met** (cited to call §Submission Requirements); scores Need/Merit/Essay quality against the rubric with citations to the essay and application; improvement suggestion: "trim essay to 750 words before resubmitting."
