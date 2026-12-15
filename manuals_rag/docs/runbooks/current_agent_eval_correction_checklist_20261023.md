# Current Agent-Evaluation Correction Checklist

Date: 2026-10-23  
Scope: isolated LJ-S8000 corpus and the five-question UI-visible evaluation  
Owner: one integration owner; independent agents may review non-overlapping workstreams  
Status vocabulary: `successful`, `needs improvement`, `blocked`

## Governing rules

- Preserve the frozen benchmark and its original expected answers. Create a versioned candidate for corrections; never edit gold data to manufacture a pass.
- Use the actual local answer model for every live agent run. The default is `qwen3.5:9b`; record the exact model digest, runtime, GPU, prompt/config hash, and corpus identity.
- Use a separate local evaluator of at least 9B when model judgment is needed. The evaluator may explain failures and rank evidence, but deterministic source, citation, scope, and required-fact gates remain authoritative.
- All live ingestion, retrieval, question generation, and evaluation runs must be started through the RAG UI workflow with the `rag-ui-session` watcher and reconciled to a persisted artifact.
- No full-matrix run is valid until source contracts, corpus preflight, index parity, and question validity pass.

## Phase 0 — Freeze and reconcile the baseline

| ID | Work | Owner | Status | Acceptance evidence |
|---|---|---|---|---|
| 0.1 | Record current branch/source-tree hash, corpus/document/version/run IDs, model digests, GPU assignment, dataset hash, and UI workspace. | Integration | successful | Immutable launch record. |
| 0.2 | Preserve `agent-matrix-93d2456167c4` and its final artifact as the diagnostic baseline. | Integration | successful | `agent_evaluation_matrix_agent-matrix-93d2456167c4.json`. |
| 0.3 | Reconcile each of the five generated questions against source page, facet, expected facts, and answerability. | Question-contract agent | needs improvement | Per-question contract ledger; no unsupported answerable labels. Five-case review found two genuine retrieval/evidence misses and two source-contract adjudications still open. |
| 0.4 | Confirm the restored 500-page corpus remains unchanged and parity-valid before code changes. | Corpus-audit agent | successful | PostgreSQL/Qdrant/graph/page audit receipt. |

### Parallel work allowed after Phase 0.1

The following agents may work concurrently because they touch separate code/tests and do not launch model jobs:

- **Agent A — Question-contract validation:** validate source grounding, answerability, facets, expected facts, page scope, and acceptable equivalent evidence.
- **Agent B — Provenance/equivalence evaluator:** design strict equivalent-chunk matching and negative tests for wrong document, version, page, and contradiction.
- **Agent C — Controller/recovery review:** inspect sufficiency decisions, recovery scheduling, no-progress stopping, and hop budgets.
- **Agent D — Answer-completeness review:** design the required-fact ledger and targeted completion behavior.
- **Agent E — Cost/observability review:** inspect token, latency, event, watcher, artifact, and UI completion reporting.

Agents must return code/tests or review artifacts, not start overlapping live evaluations.

## Phase 1 — Repair the question/evidence contract first

| ID | Work | Owner | Status | Acceptance evidence |
|---|---|---|---|---|
| 1.1 | Define a versioned contract for every question: `question`, `answerability`, `facets`, `required_facts`, `source_document`, `document_version`, `source_pages`, `evidence_role`, and acceptable page/chunk equivalence. | Question-contract agent | successful | Added `source_claim_contract_v1` with typed subject/predicate/object/value/unit/scope/polarity validation. |
| 1.2 | Reject questions whose answer is not present in the cited source scope or whose expected facts are inferred rather than source-supported. | Question-contract agent | needs improvement | Positive and negative source-validation fixtures. |
| 1.3 | Replace raw keyword-only expected terms with typed required facts and relationships. Keep terms as supporting diagnostics, not the complete oracle. | Evaluation agent | needs improvement | Typed validator is implemented and tested; case serialization still needs to persist reviewer claim contracts end-to-end. |
| 1.4 | Preserve the original five-question dataset unchanged; write a separate corrected candidate dataset with a new hash and explicit rejection/revision reasons. | Integration | pending | Candidate manifest and provenance receipt. |
| 1.5 | Run offline contract validation on all five questions. Do not start agent evaluation if any answerable question lacks validated source support. | Integration | needs improvement | 201 evaluation-contract tests and 353 controller tests pass; five-case source-contract adjudication remains open. |

**Gate 1:** all evaluated questions are source-backed, answerable, and have complete evidence contracts.

## Phase 2 — Implement strict provenance and equivalent-evidence matching

| ID | Work | Owner | Status | Acceptance evidence |
|---|---|---|---|---|
| 2.1 | Match evidence using document/version/page/facet/source-role plus semantic support; do not require obsolete chunk-ID identity alone. | Provenance agent | needs improvement | Unit and integration tests. |
| 2.2 | Require citations to resolve to the actual retrieved chunk and source page. | Provenance agent | needs improvement | Invalid-citation and wrong-page rejection tests. |
| 2.3 | Reject equivalent evidence from another product, version, document, unrelated page, or contradictory table row. | Provenance agent | needs improvement | Cross-scope and contradiction fixtures. |
| 2.4 | Preserve exact chunk ID as diagnostic provenance while allowing only validated equivalence. | Provenance agent | needs improvement | Artifact includes exact and equivalent match explanations. |
| 2.5 | Re-run the five-question contract/preflight checks against the restored corpus without model calls. | Corpus-audit agent | pending | Clean preflight artifact. |

**Gate 2:** every expected fact has a valid source-binding rule and every invalid scope can be rejected.

## Phase 3 — Add the required-fact answer ledger

| ID | Work | Owner | Status | Acceptance evidence |
|---|---|---|---|---|
| 3.1 | Create a claim ledger with one row per required fact: fact, status, evidence IDs, citation, confidence, contradiction state, and unresolved reason. | Answer-completeness agent | needs improvement | Ledger schema and tests. |
| 3.2 | Require the answer model to fill every required fact before declaring completion. | Answering agent | needs improvement | Missing-fact completion tests. |
| 3.3 | Add targeted completion prompts containing only unresolved facts and their evidence, not the entire prior context. | Answering agent | needs improvement | Context-size and completion tests. |
| 3.4 | Add deterministic post-answer coverage checking for values, units, relations, negation, and citations. | Evaluation agent | needs improvement | Required-fact coverage regressions. |
| 3.5 | Permit a grounded abstention only when the ledger records exhausted search scope and a specific unresolved fact. | Controller agent | needs improvement | Correct-abstention and false-abstention tests. |

**Gate 3:** an answer cannot complete while required facts are missing, and a valid complete answer cannot be rejected merely for wording variation.

## Phase 4 — Correct controller recovery and cost behavior

| ID | Work | Owner | Status | Acceptance evidence |
|---|---|---|---|---|
| 4.1 | Separate `no_evidence`, `incomplete_evidence`, `sufficient_evidence`, and `answer_generation_incomplete`. | Controller agent | needs improvement | State-transition tests. |
| 4.2 | Require every recovery hop to name the missing facet, query purpose, and expected evidence gain. | Controller agent | needs improvement | Recovery trace assertions. |
| 4.3 | Prevent recovery when all required facets are already supported. | Controller agent | needs improvement | No-unnecessary-recovery regression. |
| 4.4 | Stop after bounded no-progress attempts; do not repeat equivalent query intent. | Controller agent | needs improvement | Repeated-query and no-progress tests. |
| 4.5 | Enforce per-hop and total budgets for retrieval calls, wall time, and measured model tokens. | Cost agent | needs improvement | Budget-stop tests and artifact metrics. |
| 4.6 | Compact rejected candidates and pass only claim-specific summaries between hops. | Context agent | needs improvement | Context-size and rejected-candidate leakage tests. |

**Gate 4:** recovery is purposeful, bounded, and cheaper than the current 203-second/30,444-token worst case.

## Phase 5 — Actual-model focused verification

Run only after Gates 1–4 pass.

| ID | Work | Owner | Status | Acceptance evidence |
|---|---|---|---|---|
| 5.1 | Start a fresh UI-visible five-question run against the isolated restored corpus. | Integration | needs improvement | Run `agent-matrix-8c1b6bb1af52` is UI-visible and watched; currently running with 0/5 completed, no error. |
| 5.2 | Use actual `qwen3.5:9b` for answer/controller execution and record digest, GPU, prompts/config hash, latency, and tokens. | Integration | pending | Launch and final artifacts. |
| 5.3 | Run both LangGraph and LlamaIndex backends with serialized case/backend concurrency. | Integration | pending | Complete matrix artifact. |
| 5.4 | Use a separate local 9B-or-larger evaluator for failure explanations and semantic answer review. | Evaluator agent | pending | Evaluator feedback artifact; no evaluator-only pass override. |
| 5.5 | Compare results to the diagnostic baseline by gate and by question. | Integration | pending | Side-by-side report. |

**Gate 5:** no infrastructure failures, no invalid question contracts, and every failure is classified as retrieval, evidence, answer, evaluator, or cost.

## Phase 6 — Expand the benchmark safely

Run only if the focused run passes its contract and corpus gates.

| ID | Work | Owner | Status | Acceptance evidence |
|---|---|---|---|---|
| 6.1 | Expand to 20 source-backed questions covering exact lookup, table lookup, paraphrase, multi-facet, protocol compatibility, ambiguity, and abstention. | Question-contract agent | pending | Dataset coverage report. |
| 6.2 | Add at least one question per major evidence type and document section represented in the target corpus. | Question-contract agent | pending | Coverage matrix. |
| 6.3 | Run the 20-question UI-visible evaluation with actual models and the larger evaluator. | Integration | pending | Watched artifact and failure ledger. |
| 6.4 | Fix only generalizable causes; add a regression for every confirmed defect. | Integration + agents | pending | Regression suite and change ledger. |
| 6.5 | Repeat until the 20-question set meets agreed gates without question-specific exceptions. | Integration | pending | Reconciled run history. |

## Phase 7 — Full evaluation and readiness decision

| ID | Work | Owner | Status | Acceptance evidence |
|---|---|---|---|---|
| 7.1 | Freeze the corrected candidate dataset and source/corpus manifest. | Integration | pending | Immutable hashes. |
| 7.2 | Run the full evaluation matrix through the UI and watcher. | Integration | pending | Full run artifact, UI completion, watcher completion. |
| 7.3 | Require separate reporting for candidate recall, evidence sufficiency, grounded answers, completeness, abstention, scope precision, latency, and token cost. | Evaluation agent | pending | Gate-level report. |
| 7.4 | Require the larger evaluator to explain every remaining failure and identify whether the issue is question, retrieval, evidence, answer, or infrastructure. | Evaluator agent | pending | Per-failure feedback artifact. |
| 7.5 | Production readiness remains blocked by any unsupported answer, invalid citation, missing required fact, unbounded recovery, or unresolved corpus/index mismatch. | Integration | pending | Signed readiness decision. |

## Parallel-agent coordination rules

- One integration owner controls corpus identity, run identity, candidate promotion, and live model jobs.
- Agents may work in parallel on offline code, fixtures, validators, and reviews only when their file and test scopes do not overlap.
- No agent may launch a duplicate ingestion or evaluation.
- All agents use the same candidate hash, corpus/document/version identity, model digest, and evaluator configuration.
- Every agent returns changed files, tests, evidence artifacts, and remaining uncertainty.
- The integration owner runs the UI-visible evaluations and reconciles final artifacts.

## Current starting status

The restored 500-page corpus and isolated infrastructure are validated. The five-question run is complete but fails the answer/evidence gates: LangGraph 0/5, LlamaIndex 0/5, candidate recall 2/5, grounded answers 0/5. The next executable work is Phase 0.3 through Phase 2, not another full evaluation.
