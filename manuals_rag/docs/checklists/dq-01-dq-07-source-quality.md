# DQ-01–DQ-07: source identity, pages, text, and provenance

The offline contract in
`manuals_rag_parsers.source_quality_contract` validates plain audit records and
does not access Docker, databases, models, or the corpus. It is a reusable
pre-persistence contract for live adapters.

| ID | Offline status | Evidence | Live status |
|---|---|---|---|
| DQ-01 | successful | Stable tenant/corpus/document/version identity, source hash, size, page count, and scoped object reference are validated. | needs improvement: active-corpus audit pending |
| DQ-02 | successful | Revision is represented independently from source identity; applicability remains handled by the metadata-scope contract. | needs improvement: real-document audit pending |
| DQ-03 | successful | Exact hash duplicates and advisory near-duplicate fingerprints are reported without collapsing versions. | needs improvement: corpus-wide artifact pending |
| DQ-04 | successful | Source bytes can be hash/size verified without persistence or text output. | needs improvement: authorized object-store verification pending |
| DQ-05 | successful | Physical page coverage, bounds, rotation, and image-only classification are checked. | needs improvement: persisted page audit pending |
| DQ-06 | successful | NUL, replacement, control-character, and all-pages-same-text hazards are detected. | needs improvement: real PDF audit pending |
| DQ-07 | successful | Chunk document/version/page range, source hash, page hash, and parser identity are required. | needs improvement: persisted chunk/citation audit pending |

Offline success does not authorize or imply live-corpus acceptance. A live
adapter must supply records from the authoritative active corpus and retain a
bounded report without emitting document text or secrets.
