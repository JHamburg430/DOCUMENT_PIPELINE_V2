# Benchmark quality contract

This document defines the benchmark dimensions required for production
readiness. It is deliberately separate from retrieval and ingestion code: a
benchmark may describe a needed gate even when the current bank has not yet
met it.

## Required dimensions

| Dimension | What it proves | Required evidence | Current bank status |
|---|---|---|---|
| Exact lookup | Identifiers, error codes, part numbers, and distinctive terms are searchable literally. | Exact anchors, expected chunk, document/version, page, and source quote. | Partial: represented by structured cases; exact-term recall is not yet proven. |
| Paraphrase | Natural user wording can retrieve the same claim without copying the source. | A paired paraphrase with the same evidence contract and a leakage review. | Needs improvement: not a separately labeled bank dimension. |
| Multi-hop | A later lookup uses a verified result from an earlier hop. | Ordered graph dependencies and per-hop evidence. | Present: dependent graphs are tested. |
| Cross-document | Each facet is tied to its own document and cannot inherit scope from another facet. | At least two expected document IDs and facet-level terms. | Present: cross-document cases are tested. |
| Ambiguous | Conflicting or under-specified requests abstain instead of selecting a convenient row. | Explicit insufficient outcome, conflict reason, and no required answer claims. | Present but small: two conflict cases. |
| Unanswerable | Missing or invented entities produce a safe abstention. | No source identity, empty required claims, and explicit abstention graph. | Present: one case; expand before production. |
| Table / structured | Row, column, cell value, and headers remain bound together. | Structured chunk type, source quote, page, and field-level terms. | Present: table/spec cases are checked. |
| Page provenance | A cited claim can be opened at the correct PDF page. | Positive page range and source identity for every answerable case. | Present as a schema check; rendered-page verification remains open. |
| Scope conflict | Same terms in a different model, revision, or document do not pass. | Wrong-scope negative result plus version/document exclusion. | Needs improvement: contract unit coverage exists; bank-level coverage needs expansion. |

## Acceptance rules

1. Every answerable case must have a non-empty expected evidence graph,
   document/version identity, positive page range, source terms, and source
   snippet.
2. Every multi-facet case must bind each facet to its own evidence node. A
   document-level match is not enough.
3. Ambiguous and unanswerable cases must expect `insufficient` and `abstain`;
   they are not counted as ordinary retrieval failures.
4. Paraphrase cases must be reviewed for leakage. The question may identify a
   product or operating context, but must not copy the answer, page, table
   coordinates, or a list of same-snippet facts.
5. Scope-conflict cases require a negative result from a wrong document,
   revision, model, or applicability scope.
6. A benchmark report must publish counts by dimension, not only one aggregate
   pass percentage.

## Honest current status

The frozen 48-case bank covers the major graph categories and has table,
cross-document, dependent, conflicting, and unanswerable examples. It does
not yet establish production readiness. In particular, paraphrase and
scope-conflict are not independently sized dimensions, the unanswerable bank
is too small, and page provenance has not been validated against rendered PDF
pages for the active corpus. These remain `needs improvement` in
`RAG_PRODUCTION_READINESS_CHECKLIST.md`.
