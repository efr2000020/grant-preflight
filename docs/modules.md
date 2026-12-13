# Team modules

5 members. Retrieval and agent orchestration are each big enough to be one person's module; the other 6 topics pair up into 3 modules.

| Module | Covers | Code lives in | Owner | Reviews |
|---|---|---|---|---|
| M1 — Retrieval | RAG + citations (chunking, hybrid search, reranking) | `src/rag/` | TBD | reviews M2 |
| M2 — Tuning & Evaluation | Fine-tuning/PEFT, eval harness + ablations | `src/finetune/`, `eval/` | TBD | reviews M3 |
| M3 — Agent Orchestration | Multi-agent loop, hand-offs, termination, trace logs | `src/agents/` | TBD | reviews M4 |
| M4 — Tools & Observability | Function-calling tools, token/latency/cost logging | `src/tools/`, `src/observability/`, `traces/` | TBD | reviews M5 |
| M5 — Prompts & Safety | Prompt design/structured outputs, red-teaming | `prompts/`, `src/safety/` | TBD | reviews M1 |

Each owner is responsible for their module's code and tests. The reviewer runs the module on a real test input and checks it meets the shared contracts in `src/schemas/`.

## Shared contracts

- `src/schemas/documents.py` — inputs: `Application`, `CallForProposals`, `EligibilityRule`, `ScoringCriterion`, `CorpusChunk`.
- `src/schemas/outputs.py` — `Citation`, `EligibilityCheck`, `CriterionScore`, `ScoredReviewOutput`, `VerifierVerdict`.
- Prompts are versioned files in `prompts/v1/`, `prompts/v2/`, … — never hard-coded in code.

Changes to `src/schemas/` affect every module, so they go through a PR that the whole team looks at.
