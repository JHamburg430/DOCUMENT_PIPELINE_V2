# RAG Metadata and Controller Interim TODO

This is the active worklist for improving metadata-driven evidence retrieval and controller verification before returning to the broader production-readiness checklist.

## Status meanings

- **Successful**: implemented and covered by meaningful tests.
- **Partial**: some implementation exists, but the production contract is incomplete or not proven across the corpus.
- **Needs improvement**: required capability is missing or currently relies on brittle behavior.
- **Blocked**: work requires corpus evidence, runtime access, or another prerequisite that has not yet been satisfied.

## 1. Evidence-oriented metadata

| Status | Item | Current setup | Required completion evidence |
|---|---|---|---|
| Partial | Document and version identity | Document/version IDs and source hashes exist in ingestion and evaluation records. | Every active chunk, graph node, BM25 row, vector payload, and citation must resolve to the same document/version identity. |
| Partial | Physical and printed page provenance | Page fields and source-page links exist, but page-coordinate conventions still have unresolved historical mismatches. | Regression coverage for physical vs. printed page numbering and the page-170/page-172 case. |
| Partial | Section hierarchy | `section_path` is present in metadata and replay artifacts. | Verify section paths survive parsing, chunking, graph enrichment, BM25 indexing, vector indexing, and citations. |
| Partial | Facet/entity classification | Metadata contains product, model, table, warning, procedure, and related fields, but facet coverage is uneven. | Corpus audit showing required facets are populated or explicitly marked unknown. |
| Partial | Table coordinates | Table row, column, headers, and cell metadata exist for many records. | Extensive regression suite proving row/column/header/value relationships remain correct across real tables. |
| Partial | Applicability scope | Hardware/software/version fields and applicability metadata exist, but historical version/applicability conflation has occurred. | Separate document revision from firmware/software applicability with regression cases for present, absent, and ambiguous values. |
| Needs improvement | Aliases and normalization | Some identifier and keyword normalization exists. | Generic aliases for model codes, punctuation, hyphens, units, spelling variants, and OCR variations without document-specific rules. |
| Needs improvement | Negation and conflict metadata | Conflict handling exists in evaluation contracts, but ingestion-level negation/conflict representation is incomplete. | Metadata records positive, negative, conflicting, and ambiguous claims with source coordinates. |
| Needs improvement | Extraction confidence and quality flags | Some parser and OCR flags exist. | Consistent per-field confidence, extraction method, table quality, OCR quality, and provenance completeness fields. |
| Needs improvement | Evidence graph completeness | Graph enrichment exists, but graph quality and facet bindings are not yet proven corpus-wide. | Deterministic metadata graph plus validated model-enriched relationships with source evidence for every edge. |

## 2. Layered retrieval

| Status | Item | Current setup | Required completion evidence |
|---|---|---|---|
| Partial | Metadata/entity filtering | Metadata filters and routing ledger logic exist. | Query-specific filters generated from the question and controller ledger, with no hardcoded document cases. |
| Partial | Full-text/BM25 retrieval | Sparse/native search and BM25 reconciliation work exists. | Frozen multi-document tests proving exact codes, names, spelling, units, and table values are recalled. |
| Partial | Semantic/vector retrieval | Qdrant/vector retrieval exists. | Tests proving paraphrases and related wording are recovered without losing exact identifiers. |
| Partial | Hybrid retrieval fusion | Multiple retrieval paths exist, but unified evidence ranking/selection is not fully proven. | Deterministic fusion policy with recall, precision, provenance, and conflict regressions. |
| Partial | Graph expansion | Knowledge-graph enrichment and graph retrieval components exist. | Proven graph traversal for model-to-setting, device-to-accessory, warning-to-procedure, and cross-document dependencies. |
| Partial | Page-aware retrieval | Page metadata is retained and the preflight now scans declared page scopes; facet-specific candidate mapping is implemented and tested, but the refreshed live candidate artifact is blocked by Docker access. | Regenerate the v2 candidate map in the API runtime and validate each facet against current content/source evidence. |
| Needs improvement | Candidate equivalence | Evaluation code supports some semantic equivalence, but corpus-wide equivalence is not established. | Explicit equivalence reasons require same scope, compatible document/version, page, facet, and content evidence. |
| Needs improvement | Retrieval exhaustion policy | The controller can stop or abstain, but the search strategy is not yet sufficiently adaptive. | Dynamic expansion through metadata, BM25, vector, graph, and page search before abstention. |

## 3. Query-specific controller ledger

| Status | Item | Current setup | Required completion evidence |
|---|---|---|---|
| Partial | Request decomposition | Controller and notebook/ledger concepts exist. | Every request is decomposed into independently verifiable facets without document-specific templates. |
| Partial | Evidence requirements | Evaluation contracts define expected evidence; runtime contracts are less complete. | Controller creates required entity, attribute, scope, document, page, and evidence-type requirements dynamically. |
| Partial | Facet-level progress | Ledger and structured controller updates exist in the UI. | Each facet has explicit states: pending, candidate-found, confirmed, conflicting, unsupported, or exhausted. |
| Successful | Controlled candidate selection | Candidate recall and retention are measured; the controller now preserves a bounded metadata-only rejection summary with scope, quote, conflict, and facet-miss reasons. | Keep regression coverage as retrieval policies evolve. |
| Partial | Context compaction | The controller retains bounded verified claims, unresolved facets, active candidates, rejection reasons, and a temporary evidence graph; broader context-budget tests remain. | Prove bounded context behavior across larger multi-facet requests. |
| Partial | Adaptive query rewriting | Dependent rewrites now fail closed if they drop scope-bearing identifiers, numeric values, units, or dependency anchors. | Add metadata/alias/graph-driven rewrite evidence without document-specific rules. |
| Successful | Stop/completion gate | Final completion now requires every required facet to have retained chunk IDs, source-bound quotes, document identity, page provenance, and no contradictions. | Preserve the gate while adding broader contract cases. |
| Needs improvement | Generic abstention logic | Abstention cases are represented in the benchmark. | Distinguish corpus-negative proof, conflicting evidence, insufficient scope, and search exhaustion without invented special cases. |

## 4. Evidence verification and answer formation

| Status | Item | Current setup | Required completion evidence |
|---|---|---|---|
| Partial | Evidence contract scoring | Frozen evaluation contracts and facet-aware review receipts now exist. | Runtime answer verification uses the same facet/document/version/page contract model. |
| Partial | Citation provenance | Citations and source pages are returned in many paths. | Every answer claim maps to verified source document, version, page, facet, and evidence digest. |
| Needs improvement | Claim-to-evidence matching | Matching exists in evaluation code but is not uniformly enforced in runtime answer generation. | No claim may be returned without direct or explicitly justified equivalent evidence. |
| Needs improvement | Wrong-document protection | Document selection and metadata checks exist, but stale/wrong-document cases remain. | Regression cases reject wrong document, wrong version, wrong model, and wrong facet evidence. |
| Needs improvement | Conflict presentation | Conflict detection exists in selected tests. | Answers clearly report conflicting values, scopes, and why a single answer was not selected. |
| Needs improvement | Answer quality evaluator | Local evaluator and structured answer checks exist. | Evaluator uses a 9B-or-larger model where configured and returns reasoned failure feedback tied to evidence facets. |

## 5. Evaluation and corpus gates

| Status | Item | Current setup | Required completion evidence |
|---|---|---|---|
| Partial | Facet review receipts | 11 cases have independent source/page/conflict receipts; 37 remain unresolved. | All 48 cases have independently reviewed facet receipts or explicit unresolved status with cause. |
| Partial | Source-page-to-chunk binding | The current-content audit completed provisionally with 10/10 chunk identity/content hashes matched. The facet reconciliation accepted 16/16 exact identity/page bindings, while semantic acceptance remains a separate gate. Facet-aware candidate tooling now keeps cross-document nodes separate and marks abstention scopes non-citable. | Regenerate the v2 facet candidate artifact in the API runtime, then attach independent semantic/source receipts for supported facets. |
| Needs improvement | Bounded current index audit | Read-only Compose audit completed for 9 documents, 9 versions, 36 requested chunks, and 9 ingestion IDs. PostgreSQL/Qdrant returned 12 requested chunk IDs; the broader active index contains many current points, but the bounded output does not yet bind all reviewed facets to exact current IDs. | Reconcile every source-supported facet to an exact active chunk/page/version identity, preserving unresolved cases. |
| Partial | Abstention/conflict proofs | Both conflict cases now have validated facet-scoped receipts; the invented-controller negative receipt remains incomplete. | Complete the bounded negative-corpus receipt for the invented-controller case. |
| Partial | Historical corpus reconciliation | Deterministic replay and source staging are available. | Resolve the 35 missing facet-page bindings and the page-170/page-172 provenance mismatch. |
| Needs improvement | Unseen-document testing | Current benchmark is heavily curated. | Add held-out documents and generated questions that do not encode answer-page clues. |
| Needs improvement | Ingestion-to-retrieval regression gate | Many focused parser/retrieval tests exist. | One reproducible gate validates extraction, metadata, graph, indexes, retrieval, citations, and answer contracts together. |
| Blocked | Full 48-case evaluation | Evaluation is intentionally paused. | Do not start until corpus/facet audit passes and all unresolved cases are classified with evidence. |

## 6. Active execution order

1. Materialize and validate the currently supported facet/conflict receipts.
2. CV-X conflict receipt completed: pages 104 and 146 are accepted as distinct facets within one document/version scope; same-page is not required.
3. Complete the bounded negative-corpus receipt for the invented-controller case.
4. Reconstruct facet-specific page bindings for the 35 cases that lack them; do not infer pages from top-level fields.
5. Resolve the page-170/page-172 historical provenance mismatch.
6. Validate all 48 contracts against the immutable fixture and versioned candidate.
7. Run offline ingestion, metadata, graph, index, and evidence-contract regressions.
8. Run the unchanged UI-visible 48-case evaluation only after the corpus gate passes.
9. Compare retrieval, evidence sufficiency, grounded answers, citations, latency, and token usage against the prior baseline.
10. Return to the broader production-readiness checklist.

## Current honest checkpoint

- Frozen fixture: unchanged; SHA-256 `1445a60a0245fe28327b465d86e880be76c1f22b73e241240369eda56a418f0b`.
- Facet contracts represented: 89 across 48 cases.
- Independently supported: 11.
- Proven unsupported: 0.
- Unresolved: 37, plus the 11 supported cases remain excluded from full-corpus acceptance until the complete receipt set is validated.
- Current bounded reconciliation: 16 exact source-page/active-chunk identity mappings recorded and accepted as identity/page bindings; semantic acceptance remains unproven.
- Current content audit: provisional completed report `current_chunk_content_audit_20261022_final_v3.json` retrieved and hashed 10/10 scoped chunks, with 10/10 identity bindings matched. It is not authoritative semantic acceptance.
- Candidate mapping correction: `audit_current_case_candidates.py` now emits one row per evidence-graph facet, preserves per-facet document/version/page/chunk scope, refuses to borrow a version across documents, and marks empty-node abstention/conflict scopes non-citable. Live artifact `current_case_candidate_map_20261022_v5.json` contains 91 rows: all 89 graph facets plus 2 bounded conflict scopes. It omits `agent-unanswerable-invented-controller` because that case has no document/page scope; this is explicitly a diagnostic coverage gap, not an accepted negative proof or a full-benchmark artifact.
- Reviewer claim reconciliation: 20 unique source-page-supported cases = 3 direct supports from the first report + 17 semantic supports from the second report; 0 current chunk bindings and 0 accepted cases. Five malformed source-hash fields in the second report were reconciled against the worksheet and flagged, not silently trusted.
- Full evaluation: blocked by the corpus/evidence gate.
- No model evaluation was started during this audit step.
