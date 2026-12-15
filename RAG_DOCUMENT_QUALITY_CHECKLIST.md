# RAG Document Quality Checklist

This checklist governs document quality from source registration through
retrieval. `successful` requires a reproducible test or audit artifact;
`needs improvement` means proof or implementation remains. No item may be
marked successful from source inspection alone.

| ID | Area | Required check / benchmark | Status | Evidence / next action |
|---|---|---|---|---|
| DQ-01 | Source identity | Document/version IDs, source hash, size, page count, corpus and tenant are stable and recorded. | successful offline contract; live audit pending | `docs/checklists/dq-01-dq-07-source-quality.md`; run bounded active-corpus audit. |
| DQ-02 | Revision separation | Document revision is distinct from hardware, firmware, and software applicability. | successful offline contract; real-document audit pending | Metadata-scope and source-identity contracts preserve separate fields. |
| DQ-03 | Duplicate control | Exact and near-duplicate PDFs are detected without collapsing legitimate revisions. | successful offline contract; corpus artifact pending | Hash duplicates and advisory near-duplicate fingerprints are reported. |
| DQ-04 | Source recoverability | Every active source object can be retrieved and hash-verified. | successful offline contract; authorized object verification pending | Byte hash/size verification is covered without store access. |
| DQ-05 | Page accounting | Every PDF page is accounted for; missing, empty, rotated, and image-only pages are classified. | successful offline contract; persisted page audit pending | Physical-page coverage and image-only classification are checked. |
| DQ-06 | Text integrity | Encoding, reading order, OCR use, repeated headers, and replacement characters are checked. | successful offline contract; real-PDF audit pending | Corruption/control-character and repeated-text regressions are covered. |
| DQ-07 | Page provenance | Chunks retain physical page, printed label, source hash, page hash, section, and parser identity. | successful for 16 reviewed facets; corpus-wide pending | `current_chunk_content_audit_20261022_final_v3.json` retrieved 10/10 unique chunks and matched all 16 facet bindings; remaining 25 preflight cases are not covered. |
| DQ-08 | Table structure | Headers, rows, columns, merged/wrapped cells, units, footnotes, and continuation tables are preserved. | successful for offline saved-evidence audit; persisted corpus still pending | Re-run against the persisted active corpus after the current-content audit. |
| DQ-09 | Table locality | Table records and table images map to the correct table/page/bounding box. | successful for offline saved-evidence audit; persisted corpus still pending | Re-run against the persisted active corpus after the current-content audit. |
| DQ-10 | Table values | Extracted values match rendered source pages and independent parser comparison. | successful for offline saved-evidence audit; persisted corpus still pending | Re-run against the persisted active corpus and independent parser output. |
| DQ-11 | Product hierarchy | Corpus → document → version → family → model → section → page → chunk ownership is unambiguous. | needs improvement | Audit parent/child identity and inheritance. |
| DQ-12 | Scope inheritance | Parent context helps routing but cannot override explicit child model/version scope. | needs improvement | Add leakage and conflicting-parent tests. |
| DQ-13 | Metadata grounding | Product, model, part, protocol, setting, parameter, warning, and procedure claims link to evidence. | needs improvement | Verify persisted metadata and evidence hashes. |
| DQ-14 | Applicability states | Metadata supports present, absent, ambiguous, and unknown without inventing values. | needs improvement | Complete real-document applicability suite. |
| DQ-15 | Chunk boundaries | Chunks preserve complete claims, procedures, warnings, table rows, and local context. | successful for offline contract; persisted corpus still pending | `validate_chunk_boundaries` and negative boundary regressions pass. Audit answer-bearing chunks in active corpus. |
| DQ-16 | Chunk determinism | Same source/parser/settings produce stable chunk IDs and content hashes. | successful for offline contract; persisted repeat still pending | `compare_chunk_runs` detects content/identity drift. Run repeat-ingestion comparison. |
| DQ-17 | Chunk scope | No chunk crosses incompatible document, version, product, or page scope. | successful for offline contract; persisted corpus still pending | Scope, page, node, and source-boundary regressions pass. Audit active corpus. |
| DQ-18 | Graph grounding | Every node/edge has document/version/page/chunk evidence and relation provenance. | successful for offline contract; persisted graph still pending | Closed-edge, evidence-provenance, and page-bound regressions pass. Audit persisted graph records. |
| DQ-19 | Graph conflicts | Duplicate entities, unsupported edges, cycles, and contradictory applicability are detected. | successful for offline contract; persisted graph still pending | Duplicate, unsupported-edge, cycle, and applicability-conflict regressions pass. Audit persisted graph records. |
| DQ-20 | Index parity | Postgres, Qdrant, BM25, metadata, and graph records have matching active identities and counts. | successful offline contract; persisted audit pending | `manuals_rag_common.index_quality_contract.validate_index_parity` and mocked parity regressions pass; run against a read-only active-corpus export. |
| DQ-21 | Index idempotency | Re-indexing does not duplicate or orphan active chunks and vectors. | successful offline contract; persisted repeat pending | `manuals_rag_common.index_quality_contract.compare_index_snapshots` detects add/remove/metadata drift and duplicate identities without touching stores. |
| DQ-22 | Exact retrieval | Exact models, part numbers, codes, and phrases meet the agreed recall target. | successful offline contract; live retrieval pending | `quality_acceptance.validate_retrieval_result(..., dimension="exact")`; live frozen subset remains blocked by active-corpus preflight. |
| DQ-23 | Semantic retrieval | Paraphrased questions retrieve correct evidence without exact wording. | successful offline contract; live retrieval pending | Dimension contract is covered without model calls; live reviewed paraphrase subset remains pending. |
| DQ-24 | Structured retrieval | Table/cell/field questions retain the correct row and source coordinates. | successful offline contract; live retrieval pending | Structured-record and evidence-contract checks pass offline; persisted index verification remains pending. |
| DQ-25 | Scope precision | Retrieval does not return wrong product, document, or version evidence. | successful offline contract; live retrieval pending | Excluded document/version results are rejected offline; active-corpus adversarial run remains blocked. |
| DQ-26 | Citation integrity | Citation identity includes document/version/chunk/pages and page/PDF/hash checks pass. | successful offline contract; persisted citation audit pending | Version-aware identity, page range, source hash, and chunk containment checks pass offline. |
| DQ-27 | Reproducibility | Ingestion and retrieval repeat with matching source, parser, metadata, graph, and index hashes. | successful offline contract; controlled repeat pending | Component fingerprints detect parser/metadata/graph/index drift; no live repeat was run. |
| DQ-28 | Audit durability | Long audits use locks, atomic reports, partial progress, failure persistence, and immutable inputs. | successful for bounded live audit; full-corpus pending | Current-content audit completed with an immutable UI-readable report; full corpus still requires an authoritative content audit and mismatch reconciliation. |
| DQ-29 | Benchmark integrity | Fixture, manifest, expected answers, thresholds, and case order are hash-verified. | successful offline contract; frozen-bank reconciliation pending | Manifest contract hashes all four immutable inputs; fixture was not edited. |
| DQ-30 | Acceptance gate | Full evaluation is blocked until DQ-01–DQ-21 pass; results are UI-visible and versioned. | successful offline/UI gate; live acceptance blocked | UI shows preflight blocked, current-content collection complete, and 16-binding candidate complete/provisional. Full matrix remains correctly blocked by 25 active-corpus mismatches. |

## Execution order

1. DQ-01–DQ-07: source and page identity.
2. DQ-08–DQ-10: table extraction and persisted value audit.
3. DQ-11–DQ-19: hierarchy, metadata, chunks, and graph.
4. DQ-20–DQ-21: index parity and idempotency.
5. DQ-22–DQ-26: retrieval and citation acceptance.
6. DQ-27–DQ-30: reproducibility, benchmark integrity, and full evaluation.

The frozen 48-case fixture and active corpus must not be rewritten to make a
check pass. Any semantic rebinding must be a separately versioned candidate
with source/page/chunk evidence and rollback provenance.
