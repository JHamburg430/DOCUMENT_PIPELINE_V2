# Evaluation artifact policy

The retrieval evaluation directory contains a long-lived evidence trail, not a
single score. The active benchmark must always be identified by an explicit
catalog entry and source revision.

## Classes

- **Large baseline candidate**: a substantial dataset with its paired manifest,
  summary, and results. It is eligible for a current-version rerun, but its old
  score is not automatically a score for the current code.
- **Focused diagnostic**: a small run used to isolate a retrieval, citation, or
  answer-grounding defect. A one-question result such as `0/1` is always this
  class unless explicitly promoted by a reviewed catalog update.
- **Regression slice**: a curated set for a known failure mode. It remains
  required coverage but must not be merged into the large-benchmark denominator
  without deduplicating case IDs.
- **Pilot**: a small agent/backend comparison. Useful for plumbing validation,
  not production-readiness evidence.
- **Historical/superseded**: retained for auditability and comparison, but not
  shown as the active benchmark.

## Preservation and cleanup rules

1. Never delete a question or result to improve a metric.
2. Never overwrite an artifact from another run; use a new run identity.
3. Keep dataset, result, summary, and manifest names linked by the same run
   stamp when possible.
4. Reconcile by stable `case_id`, not by file count. Reruns are evidence, not
   additional questions.
5. The catalog is the only active pointer. Older files may remain top-level
   until a separately reviewed archival move is performed; their presence must
   not affect the active denominator.

## Current reconciliation

The repository currently contains a large persisted baseline candidate with
1,300 questions, many focused slices, and thousands of result rows. The
timestamp-newest `0/1` report is explicitly diagnostic and non-representative.
Run `scripts/maintenance/build_eval_catalog.py --output
test_reports/retrieval_eval_catalog.json` to refresh the non-destructive
inventory before selecting the next UI-backed evaluation.
