# RAG Production-Readiness Checklist

This checklist defines the gates required before the document pipeline is
trusted for employee-facing answers. Status is evidence-based:

- `successful` means the benchmark has been demonstrated with a reproducible artifact.
- `needs improvement` means work or proof remains; it is not a claim of failure in every case.

The full evaluation must not be treated as production evidence while an earlier
gate is `needs improvement`.

## 1. Corpus identity and reproducibility

| # | Gate | Benchmark / acceptance criterion | Evidence required | Status |
|---:|---|---|---|---|
| 1.1 | Current corpus identity | Every evaluation records corpus ID, ingestion run, parser version, metadata version, graph version, and source commit. | Reconciled run manifest with no unknown or stale identifiers. | needs improvement |
| 1.2 | Fixture reconciliation | Every expected document and chunk referenced by an evaluation exists in the active corpus or is explicitly remapped to a current equivalent with source evidence. | Pre-evaluation corpus audit; zero stale expected chunk IDs. | needs improvement |
| 1.3 | Duplicate/version control | Duplicate document revisions are distinguishable, and firmware/software applicability is not conflated with document revision. | Metadata audit across all active documents; no ambiguous production scope. | needs improvement |
| 1.4 | Reproducible run | Re-running the same commit, corpus snapshot, and dataset produces the same retrieval contract and comparable latency within an agreed tolerance. | Two reconciled repeat runs; deterministic configuration captured. | needs improvement |

## 2. Extraction and chunk materialization

| # | Gate | Benchmark / acceptance criterion | Evidence required | Status |
|---:|---|---|---|---|
| 2.1 | Text extraction | Text-bearing pages are extracted without silent page loss, corruption, or unexplained OCR gaps. | Page-level extraction audit across representative PDFs. | needs improvement |
| 2.2 | Answer-bearing chunks | Every curated claim is materialized as an atomic/table/spec/procedure/warning chunk, not only a broad parent section. | Corpus audit proves claim text exists in a bounded answer-bearing chunk. | needs improvement |
| 2.3 | Table extraction | Headers, row labels, cell values, merged cells, wrapped text, and page locations are preserved. | Regression fixtures for each table shape; zero critical field loss. | needs improvement |
| 2.4 | Page provenance | Every answer-bearing chunk has the correct PDF page range and source filename. | Automated page/source verification against rendered PDF pages. | needs improvement |
| 2.5 | Chunk quality | Chunks are sufficiently small for focused evidence review while retaining required local context. | Distribution report for chunk size, page span, parent linkage, and claim coverage. | needs improvement |
| 2.6 | Extraction regression suite | Parser tests cover OCR, multi-page tables, repeated headers, merged cells, malformed layouts, diagrams, and troubleshooting tables. | Focused suite passes; each historical parser defect has a regression case. | needs improvement |

## 3. Metadata and knowledge graph

| # | Gate | Benchmark / acceptance criterion | Evidence required | Status |
|---:|---|---|---|---|
| 3.1 | Product/model scope | Model aliases, families, part numbers, and document applicability resolve correctly without cross-product leakage. | Metadata precision audit on representative and adversarial documents. | needs improvement |
| 3.2 | Version applicability | Hardware, software, firmware, and document revision are separate typed fields with grounded values or explicit unknown state. | Present/absent/ambiguous regression cases; no invented values. | needs improvement |
| 3.3 | Graph grounding | Every graph node and edge links to source evidence, page, and document identity. | Graph audit: zero unsupported production edges. | needs improvement |
| 3.4 | Graph usefulness | Graph routing improves scope selection or multi-hop recall without increasing unsupported evidence. | A/B benchmark against graph-disabled retrieval on targeted cases. | needs improvement |
| 3.5 | Metadata completeness | Required routing fields are populated or explicitly marked unavailable; missing metadata does not silently become a broad match. | Completeness report and fail-closed routing tests. | needs improvement |

## 4. Retrieval and routing

| # | Gate | Benchmark / acceptance criterion | Evidence required | Status |
|---:|---|---|---|---|
| 4.1 | Exact retrieval | Exact model names, error codes, part numbers, and distinctive phrases are found by lexical/BM25-equivalent search. | Targeted exact-term recall at least 98% on the validated retrieval set. | needs improvement |
| 4.2 | Semantic retrieval | Paraphrased questions retrieve the correct evidence without relying on exact wording. | Semantic recall at least 95% on paraphrase cases. | needs improvement |
| 4.3 | Structured retrieval | Table and field questions retain the correct row/cell evidence, not only neighboring or parent records. | Structured evidence recall at least 98%. | needs improvement |
| 4.4 | Scope precision | Retrieved evidence is from the requested product/document scope. | At least 99% scope precision on adversarial cross-product cases. | needs improvement |
| 4.5 | Candidate preservation | Reranking cannot remove the only exact identifier or claim-bearing candidate when it meets scope and query alignment requirements. | Focused reranker regression suite passes. | needs improvement |
| 4.6 | Page-local expansion | When a lead is found, neighboring chunks are expanded only within the same document/page/section contract. | Page-local recovery tests; no unrelated-document promotion. | needs improvement |
| 4.7 | GPU enforcement | Production retrieval fails closed if required GPU reranking falls back to CPU. | Automated CPU-fallback stop test and runtime telemetry. | needs improvement |

## 5. Agent controller and evidence contract

| # | Gate | Benchmark / acceptance criterion | Evidence required | Status |
|---:|---|---|---|---|
| 5.1 | Claim decomposition | Compound questions are decomposed into independently verifiable claims/facets. | Multi-facet controller traces with all required claims represented. | successful |
| 5.2 | Evidence ledger | Each claim records candidates, accepted evidence, rejected evidence, missing details, and next search action. | UI-visible ledger snapshots for representative runs. | successful |
| 5.3 | Controlled recovery | The agent performs bounded additional searches when evidence is missing and records why each attempt was made. | Recovery traces with no-progress and termination reasons. | successful |
| 5.4 | Strict completion gate | The agent answers only when every required claim has verified source, scope, and evidence support. | False-positive and abstention regression suite. | successful |
| 5.5 | No unsupported equivalence | Broad parent chunks, related manuals, and semantically similar facts cannot satisfy a claim without local/source-grounded support. | Evaluator regressions for stale and false-equivalent evidence. | successful |
| 5.6 | Termination and cost | No-progress searches terminate within the configured hop/time budget; successful cases meet an agreed latency target. | Completed trace metrics and timeout tests. | needs improvement |
| 5.7 | Context control | The model receives compact claim-specific context rather than repeated full manuals or rejected candidates. | Context-size and claim-support audit across multi-hop traces. | needs improvement |

## 6. Answer quality

| # | Gate | Benchmark / acceptance criterion | Evidence required | Status |
|---:|---|---|---|---|
| 6.1 | Grounded answer | Every factual answer sentence is supported by cited evidence from the correct scope. | Grounded-answer pass rate at least 98% on validated answerable cases. | needs improvement |
| 6.2 | Complete answer | All requested facets are answered; omissions are explicitly identified. | Facet-completeness pass rate at least 98%. | needs improvement |
| 6.3 | Correct abstention | Unanswerable or ambiguous questions abstain with a useful explanation and next step. | Abstention precision and recall benchmark. | needs improvement |
| 6.4 | Citation usability | Citations identify document, page, section, and source content that a user can inspect. | Manual review of representative citations; no unresolved page links. | needs improvement |
| 6.5 | Model independence | The contract remains correct across the supported local evaluator/answer models. | Cross-model acceptance run using the configured 9B-or-larger evaluator. | needs improvement |

## 7. Evaluation and operations

| # | Gate | Benchmark / acceptance criterion | Evidence required | Status |
|---:|---|---|---|---|
| 7.1 | Preflight corpus gate | Evaluation refuses to start when source documents, expected chunks, metadata, or pages are missing. | UI-visible blocked run with actionable diagnostics. | needs improvement |
| 7.2 | UI live state | Ingestion, retrieval, controller stages, completion, failure, and exit state update in the UI without stale `running` status. | Watcher-backed completion and failure tests. | needs improvement |
| 7.3 | Evaluation coverage | The benchmark includes exact lookup, paraphrase, multi-hop, cross-document, ambiguity, unanswerable, table, page, and scope-conflict cases. | Versioned dataset coverage report. | needs improvement |
| 7.4 | Independent review | A separate evaluator reviews answer support and explains failures without replacing deterministic evidence gates. | Feedback artifact from the approved local 9B-or-larger evaluator. | needs improvement |
| 7.5 | Regression history | Every change records baseline, failure clusters, correction, test result, and remaining risk. | Central run ledger with linked artifacts. | needs improvement |
| 7.6 | Full-matrix benchmark | Full evaluation reaches at least 98% grounded, complete, scope-correct answers, with zero critical unsupported answers. | Reconciled full-matrix artifact on the current corpus and commit. | needs improvement |
| 7.7 | Production canary | A limited internal canary meets latency, reliability, abstention, and citation targets with rollback available. | Canary report and rollback verification. | needs improvement |

## Current priority order

1. Repair answer-bearing chunk materialization for the affected documents.
2. Add the extraction/table/page regression fixtures that reproduce the defect.
3. Rebuild or safely repair metadata and graph records for the corrected chunks.
4. Run the corpus preflight gate and reconcile stale evaluation fixtures.
5. Re-run the focused failing cases through the UI-visible workflow.
6. Expand to a targeted 10–20 question retrieval benchmark.
7. Run the full matrix only after the preceding gates are successful.

## Current evidence summary

The latest isolated case retained the correct source documents but retained
neither expected claim chunk. A corpus audit found that the expected chunk IDs
were absent from the active `retrieval_chunks` table and that the relevant
source text existed only inside broad parent sections. This is currently an
ingestion/chunk-materialization blocker, not evidence that the evaluator should
accept broad parent chunks or that a larger model alone will solve the issue.

### Workstream A update — 2026-10-21

Added a bounded chunking regression for ordinary troubleshooting claims and a
generic claim-signal emission rule so qualifying paragraph claims are preserved
as page-aware `atomic_text` chunks. The focused non-Docling chunking suite passes
(`12 passed, 1 deselected`); the existing Docling table fixture remains a
separate environment-sensitive failure (`2` table nodes produced versus the
fixture's expected `10`). The production gate remains **needs improvement**
until representative documents are rebuilt and the corpus audit proves that
their answer-bearing chunks exist.

## Verification update — 2026-10-21

| Workstream | Result | Evidence |
|---|---|---|
| Chunking claim-signal regression | successful | `12 passed` with the known Docling table-gap test deselected. |
| Docling table extraction | needs improvement | Existing fixture produces `2` tables where the test expects `10`. |
| Metadata and graph contracts | successful | `117 passed`. |
| Retrieval and Qdrant contracts | successful | `247 passed`, including six regressions found during verification. |
| Evaluation/preflight contracts | successful | `62 passed`. |
| UI/server state contracts | successful | `97 passed`. |
| Benchmark/policy contracts | successful | `10 passed`. |
| Live corpus validation | needs improvement | The active corpus has not yet been rebuilt and audited after the chunking correction. |
| Full retrieval benchmark | needs improvement | Must wait for corpus rebuild and preflight reconciliation. |

Verification also corrected two code-level issues found after the agents
reported completion: exact metadata-reference provenance was lost during graph
reranking, and Qdrant test doubles did not accept the timeout constructor.
Both now have passing regressions. These are code-level successes, not proof of
production retrieval accuracy until the rebuilt corpus is validated.

### Verification update — 2026-10-21 (continued)

| Workstream | Result | Evidence |
|---|---|---|
| PyMuPDF layout-table fallback | superseded by audit correction | The initial fallback passed `13` tests but was rejected during manual review because it synthesized row groups. It was replaced by the conservative detector-backed fallback documented below. |
| Corpus-preflight integration | successful at code level | Matrix runner now reads only benchmark-relevant active Qdrant payloads, emits a `corpus_preflight` UI event, and refuses to score a blocked corpus. Direct check classified the known case as `blocked` with both expected chunks missing. |
| UI-owned representative ingestion | completed, audit blocked | Run `bb05f9e6-3bf9-4fe2-8186-432f1d5308a8`; watcher state `test_reports/ui_watch_ingestion-bb05f9e6.json`; all ingestion steps completed, but the worker loaded the pre-fallback parser. |
| Focused regression suites after changes | successful | Metadata/graph `117 passed`; retrieval/Qdrant `247 passed`; evaluation/preflight/benchmark `69 passed`; UI `97 passed`. |
| Rebuilt corpus audit | needs improvement | Must wait for the active ingestion to finish, then verify persisted chunks, metadata, graph evidence, and page provenance. |
| Focused retrieval evaluation | needs improvement | Blocked until corpus preflight is ready against rebuilt evidence; the prior run correctly identified stale/missing expected chunks. |

The representative ingestion run `bb05f9e6-3bf9-4fe2-8186-432f1d5308a8`
finished successfully (upload, load, parse, normalize, metadata, chunk,
assets, persist, both indexes, and complete). Its persisted artifact contains
90 active chunks, 19 table records, 46 distinct page starts, and grounded
procedure-graph metadata on all 90 chunks. However, the long-running worker
had loaded the pre-fallback parser before the parser correction was applied;
the persisted table records therefore cover only the old two-table output.
The corrected parser itself passes the 14-test table regression and produces
10 detector-backed tables plus two generic text-classified table nodes in the
current source. Re-ingesting the two
benchmark documents in `manuals_vendor_keyence` is blocked until the shared
ingest worker is safely restarted/redeployed through the approved operational
path. No database shortcut or competing worker was used.

### Table-parser audit update — 2026-10-21

The first fallback implementation was not accepted as production-safe. It
contained manual-specific synthesis for `Repeatability` and `Z-axis` row
groups and produced sparse false table anchors on diagram pages. That code was
replaced with a conservative PyMuPDF `find_tables()` path. The fallback now
preserves only extracted text-layer cells, records detector provenance and
bounding boxes, marks generic row/column roles, applies an occupancy gate for
sparse false positives, and uses a table index in deterministic IDs. The
Docling path was left unchanged; fallback-only footnote spacing is isolated from
Docling normalization.

| Table-parser gate | Result | Evidence |
|---|---|---|
| Existing Docling/chunking regression | successful | `tests/unit/test_chunking.py`: `14 passed` |
| Fallback geometry/provenance regression | successful | New fallback audit regression: `1 passed` |
| Metadata/table/firmware consumers | successful | `tests/unit/test_metadata.py -k 'table or firmware'`: `23 passed` |
| Downstream grounded table answering | successful | `tests/unit/test_parser_and_answering.py -k 'table'`: `32 passed`, `282 deselected` |
| Representative visual source review | successful for reviewed pages | Rendered pages 32–36 and 44–46; conventional specification tables correspond to extracted grid regions, while sparse graphic-layout detections are gated from fallback table publication where occupancy is too low. |
| Persisted corpus using corrected fallback | needs improvement | Existing worker run loaded the old parser; no shared-worker restart was performed. |
| Production table-parser sign-off | needs improvement | A second verified manual and the corrected worker-produced artifact still need the same cell/page audit before full evaluation. |

The corrected source-level fallback audit found 10 detector-backed table
records on the representative PDF, plus two text-classified table nodes from
the existing generic block classifier. This is intentionally recorded as a
degraded-mode result, not as proof that fallback parsing equals Docling. The
shared ingestion worker must load this source before any corpus claim is made.

### Triple-check evidence — 2026-10-21

The representative LJ-X8000 values were checked three independent ways:

1. Text-layer containment: 617 nontrivial fallback cells were checked against
   their source page. The 39 non-exact compact matches were extraction
   normalization differences such as line-break/encoding artifacts, not values
   absent from the source; the key model, axis, and unit values were present.
2. Independent parser comparison: the corrected fallback produced 632 cells;
   available Docling output produced 632 comparable cells, with normalized
   exact overlap of `632/632`. Per-page counts matched on pages 34, 35, 36, 45,
   and 47.
3. Rendered-page review: pages 32–36 and 44–47 were rendered and inspected;
   the high-risk model/specification grids, including `LJ-X8080`, `0.5 μm
   0.000020"`, `LJ-X8900`, and `980 mm 38.58"`, visually agree with the
   extracted values and positions.

This raises confidence that the source-level table values are preserved. It
does not remove the operational blocker: the shared ingestion worker still
needs to reload the corrected parser and persist a new artifact before the
corpus or retrieval results can be declared current.

### Pre-ingestion test expansion — 2026-10-21

Before the next shared-worker ingestion, the ingestion pipeline is being
audited as six independent contracts using real PDFs and mocked boundaries
where external state would otherwise hide defects:

| Contract | Scope | Status |
|---|---|---|
| Parser/extraction | Real table values, page mapping, wrapped/merged cells, diagrams, fallback, low-information and encrypted PDFs | successful with 8 optional skips |
| Metadata | Identity, revision versus firmware/software applicability, grounded claims, ambiguity and cross-document leakage | successful (`12 passed`) |
| Normalize/chunk/graph | Answer-bearing materialization, structured chunks, deterministic IDs, page/source links and grounded graph edges | successful (`9 passed`) |
| Persist/index | Zero-chunk fail-closed, provenance validation, counts, metadata row, idempotency, Qdrant payload/index contracts | successful (`17 passed`) |
| UI/progress | Every ingestion step, terminal reconciliation, failure/exit state, SSE/poll fallback and stale-running prevention | successful (`8 passed`; existing UI suite also passed) |
| Pipeline health | Real-fixture stage health and explicit failure for documents that cannot produce retrieval chunks | successful (`140 passed`) |

The new worker guard `_validate_chunk_materialization` now fails closed when a
successful parse produces no retrieval chunks, empty/invalid-page chunks, or
chunks with neither logical-node nor section provenance. The CA-EN100U fixture
currently exercises this guard because its available text layer is
low-information and yields no answer-bearing chunks. It is now a negative
admission test, not a falsely healthy positive corpus fixture. The positive
pipeline-health fixture is the table-heavy LJ-X8000 manual, and its bounded
density is covered at 163 chunks on the densest page under the generic
200-chunk ceiling.

No shared ingestion or retrieval evaluation will start until these six suites
remain green and every low-information document is either repaired through
the approved OCR/source path or explicitly recorded as rejected with an
actionable failure state. The current suites are green, but the existing
persisted corpus still has not been rebuilt with the corrected parser/metadata
code.

### Final pre-ingestion safety gates — 2026-10-21

| Gate | Result | Evidence |
|---|---|---|
| Real-source admission and low-information rejection | successful | `5 passed`; valid, repairable, OCR-required, and password-protected source paths |
| Metadata isolation and applicability | successful | `22 passed` across the real-document and isolation suites |
| Persistence/index boundaries | successful at contract level | Qdrant persistence, worker, and payload contracts passed |
| Restart and UI terminal reconciliation | successful | `20 passed`; stopped runs now close the UI stream correctly |
| Page/evidence integrity | successful with 1 optional skip | `6 passed`; table, diagram, wrapped text, graph, quote, and page-range checks |
| Resource safety and artifact rollback | successful at contract level | `15 passed`; fallback, timeout, outage, hash, manifest, and rollback checks |

These are offline and boundary-level checks. The next required verification is
live: persist one corrected document through the real worker, reconcile
Postgres/Qdrant counts and payloads, then run the focused UI-visible retrieval
smoke set.

### Representative live-ingestion audit — 2026-10-22

Existing UI run `e07e51cc-d138-45c9-9f1e-0b616317f025` completed without being
duplicated. It produced 48 pages, 67 logical nodes, 806 retrieval chunks, 730
table chunks, 120 graph nodes, and 263 graph edges. The read-only
Postgres/Qdrant reconciliation passed with exact chunk-ID parity and one
metadata selector. Artifact SHA-256:
`d691764c673b472e66354d1e39f26c87a66c49de42f6b5a68c530f1b77850660`.

The audit also found that the persisted v8 metadata classified protocol
conformance values `CT16`/`CT17` as firmware applicability. The code-level
correction is covered by 60 metadata tests, and the metadata pipeline version
has been advanced to `evidence_source_native_verify_v9` so the stale persisted
artifact cannot be accepted as current. Retrieval evaluation is blocked until
the existing document version is repaired through the supported metadata/
ingestion recovery path and re-audited.

### v9 metadata repair and focused smoke — 2026-10-22

The exact existing LJ-X8000 document/version was repaired without creating a
new document or version. A compose-owned idle ingestion worker was reloaded
from the bind-mounted checkout, changing the loaded metadata pipeline from v8
to v9 while retaining the same image digest. A targeted rollback bundle was
created before mutation:

| Gate | Result | Evidence |
|---|---|---|
| Exact rollback receipt | successful | `ljx8000_metadata_rollback_pre_v9_20261022.json`, SHA-256 `b4e08ad0104749b437c23d806ec12e3037cac2c837b4420a08fa5e435813cb11`; 806 Postgres chunks, 806 Qdrant chunks, 1 selector |
| v9 metadata repair | successful | Backfill report `document_metadata_backfill_20261022_041834.json`; exact document `f4abba24-7eb8-47de-b75b-e413b71eb019`, version `b77adecc-4bdb-410c-9400-cbed206dabe5`, applied 1, failed 0 |
| Semantic applicability audit | successful | v9 persisted audit: 132 confirmed claims, firmware applicability `[]`, software applicability `[]`, 806 chunks, no failures |
| Metadata-only index refresh | successful | UI-visible run `e6a9e912-0f7c-417d-acf6-f806a698d2ac`, completed/indexed; 806 Postgres/Qdrant chunks and 1 selector, v9 parity passed |
| Full canary reconciliation | successful | `canary_reconciliation_e6a9e912.json`; identity, artifact checksum, pages 1–48, table provenance, graph (120 nodes/263 edges), Qdrant parity all passed |
| Frozen six-case UI smoke | needs improvement | UI run `agent-matrix-8637d523db3b`; LlamaIndex 6/6 retrieval and 5/6 full agent passes; LangGraph 6/6 retrieval and 4/6 full agent passes |

The zero v9 firmware/software applicability result is source-supported, not a
blanket suppression: pages 34–35 contain `CT16`/`CT17` only in EtherNet/IP
conformance-test statements. The v9 metadata retains those as grounded
mentioned product-model identifiers and does not promote them to firmware or
software versions. No legitimate firmware/software applicability statement is
present in the audited 48-page source.

The remaining smoke failures are agent/controller gates, not retrieval misses:
LangGraph over-plans and fails evidence sufficiency on the LJ-V sampling case;
both backends exceed the current token-cost gate on the intentionally
unanswerable firmware-procedure case despite abstaining correctly. The corpus
and metadata repair therefore pass, but production readiness does not: the
controller/latency contract and broader multi-document evaluation remain open.

### Controller correction and replacement frozen smoke — 2026-10-22

The controller fixes were implemented without changing frozen cases, expected
terms, citation requirements, latency limits, or the 12,000 measured-token
limit:

| Gate | Result | Evidence |
|---|---|---|
| Relational planning | successful | Related product identifiers remain one lossless structured hop; explicit comparisons remain multi-hop |
| Verifier promotion | successful | Immutable preliminary gate is preserved; an in-scope confirmed quote promotes without requiring a second chunk |
| No-progress recovery | successful | Both controllers permit one recovery, then stop repeated no-progress verifier packets; genuine novel evidence still resets progress |
| Focused regressions | successful | `350 passed` in `tests/unit/test_agentic_retrieval.py` |
| Replacement frozen UI smoke | successful | UI run `agent-matrix-89d7b5be9983`; report SHA-256 `5a1a2bcff3d62ee2196ea8715e2227f705f8c491a7f716f06385a38bb491ceff` |

The replacement smoke passed 6/6 matrix cases for both LangGraph and
LlamaIndex. Both backends achieved 6/6 retrieval, evidence-sufficiency,
grounded-answer, and latency/token-cost passes. The unanswerable firmware case
still abstained with no citations; it used one bounded recovery and measured
7,442 LangGraph / 7,498 LlamaIndex tokens. The sampling-rate case returned the
page-34 table evidence with the required values and citation. The run was
UI-visible and the in-container watcher exited normally after 6/6.

### Remaining production gates after controller correction

| Gate | Status | Required evidence |
|---|---|---|
| Corrected single-document smoke | successful | The replacement run above |
| Multi-document retrieval and answer coverage | needs improvement | A frozen, source-verified multi-document set with cross-document, wrong-document, and conflicting-evidence cases |
| Full-corpus evaluation | needs improvement | A clean UI-visible full matrix on the reconciled corpus, with per-case citations, abstentions, costs, and failure review |
| BM25 policy | needs improvement | Decide and document native Qdrant sparse as the production lexical lane, or separately reconcile/index true BM25; indexed BM25 remains disabled by default because prior recall tradeoffs were not accepted |
| Production readiness | blocked | Do not enable production traffic until multi-document/full-corpus gates and the lexical-lane decision are evidenced |

The attempted broader UI-visible run `agent-matrix-bde7cfecd840` stopped at
the corpus admission gate before model evaluation: 23/48 cases were ready,
25/48 had corpus mismatches, and 0/48 fixtures were invalid. No case result
should be counted from that run. The next corrective action is to reconcile
those 25 case document/version identities against the rebuilt corpus (or
explicitly admit the required document versions through the supported
ingestion path), then rerun the unchanged 48-case matrix.

The live canary also confirms the current lexical lane: native Qdrant sparse
vectors are reconciled with Postgres and dense vectors (806/806 chunk IDs),
while the indexed BM25 collection is intentionally absent and marked
`required: false`. Indexed BM25 remains an opt-in comparison, not a production
requirement, until its prior recall tradeoff is re-evaluated on the current
multi-document corpus. The production decision must be documented as either
native sparse lexical retrieval or a separately reconciled indexed BM25 lane;
it must not be silently inferred from a missing collection.

### 48-case corpus preflight diagnosis — 2026-10-22

The UI-visible run `agent-matrix-bde7cfecd840` was intentionally blocked before
model calls. Its watcher receipt records 23 ready cases, 25 corpus mismatches,
and 0 invalid fixtures. The local fixture is internally consistent and names
10 document versions across the expected Keyence source files; historical
manifests contain those same document/version identities, so there is no
evidence that the question bank itself was accidentally regenerated or renamed.

Exact per-case classification requires the active Postgres/Qdrant corpus
records; the preflight result was emitted to the child process and the UI only
retained the aggregate. The permitted Docker route subsequently returned
`permission denied` and was not retried. Therefore no ingestion, index repair,
or corpus mutation was performed, and no mismatch is being relabeled as a
retrieval failure. The next required read-only handoff is an authorized
application/API or compose-worker status route that exposes the active
document/version/chunk inventory without credentials. Then the 25 cases can be
classified exactly as missing records, wrong versions, missing chunks/pages,
or stale fixture references before any recovery.

### Preflight failure-report persistence — 2026-10-22

The matrix CLI now has an explicit `--preflight-only` mode. It writes the full
`corpus_preflight.cases` payload to the requested output artifact and exits
before any backend, model, or answer-evaluation call, whether admission is
ready (`0`) or blocked (`1`). The ordinary matrix path remains unchanged. This
keeps the 48-case criteria unchanged while preserving the exact per-case fields
needed to distinguish missing documents, chunks, pages, terms, provenance, and
ingestion identity. The artifact excludes retrieved text, prompts, model
responses, credentials, and environment values.

Offline verification completed:

- `py_compile` passed for the changed CLI, pure helper, and test modules.
- `git diff --check` passed.
- A separate project-local `.venv-cli` was created with wheel-only packages
  from public PyPI plus the declared official PyTorch CUDA index. Its pinned
  dependency closure passes `uv pip check` (`119` packages compatible).
- The complete offline CLI and preflight suites pass: `25 passed` (`17` CLI
  tests and `8` pure preflight tests). Coverage includes ready/blocked report
  persistence, the no-evaluation control gate, exit codes, and unchanged
  normal-path behavior.
- Runtime provenance: Python `3.13.13`; pytest `8.4.2`; psycopg and binary
  `3.3.3`; pydantic `2.12.5`; httpx `0.28.1`; qdrant-client `1.17.1`;
  LangGraph `0.4.7`; LlamaIndex Core `0.14.24`; torch `2.11.0+cu128`.
  The declared `requirements.txt` SHA-256 is
  `22be8d6ce609d9cf9d54068b0be10d4d85398538b2dcca383b6408aa17f55124`.

Operator instructions are in
`manuals_rag/docs/runbooks/corpus_preflight_export_20261022.md`. The export
must be run from an already-authorized application environment; it must finish
before any corpus repair or 48-case evaluation is attempted.
