# DQ-11–DQ-14: hierarchy and metadata applicability

This checklist is an offline contract for ingestion output. It does not alter
the frozen benchmark fixtures or approve a corpus. A failed item blocks
promotion of the affected metadata until its source evidence is reviewed.

| ID | Contract | Status |
|---|---|---|
| DQ-11 | Parent/product scope is explicit; primary products and accessories retain distinct relationships and parent identity. | successful (offline validator) |
| DQ-12 | Document revision is separate from firmware/software applicability; typed applicability claims require an applicability relation. | successful (offline validator) |
| DQ-13 | Applicability distinguishes absent, unknown, ambiguous, and confirmed states without inferring compatibility from absence or revision. | successful (offline validator) |
| DQ-14 | Claim and applicability provenance cannot cross document/version boundaries when identity is available. | successful (offline validator) |

Still required before corpus acceptance: run this contract against the active
Postgres/Qdrant corpus and verify source-page evidence, table scope, and chunk
provenance. Offline success is not live-corpus acceptance.
