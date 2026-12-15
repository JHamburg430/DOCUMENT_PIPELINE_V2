# Benchmark workflow routing

Use one workflow for new retrieval-quality evidence:

1. Select or build a reviewed dataset by stable `case_id`.
2. Start the evaluation through the UI-connected job workflow.
3. Run `scripts/watch_ui_run.py` against the UI status endpoint.
4. Persist a dataset, result, summary, and manifest with one run identity.
5. Refresh `test_reports/retrieval_eval_catalog.json` and reconcile the final
   artifact against the UI state.

## Supported current runner

- `run_large_retrieval_eval.py`: canonical retrieval/evidence evaluator. It is
  the only runner that should produce a new acceptance candidate.
- `run_tmp_eval_suite.py`: orchestration over bounded slices for development;
  its output is diagnostic unless promoted in the catalog.
- `run_retrieval_debug_report.py`: investigation only; never an acceptance
  score.

## Preserved legacy utilities

- `run_smoke_eval.py`: legacy substring answer smoke test. It does not score
  retrieval, citation fidelity, groundedness, or abstention correctness.
- `compare_agentic_retrieval.py`, `compare_metadata_models.py`, and
  `stress_claim_relation_guard.py`: comparison/stress tools, not benchmark
  denominators.
- `build_agent_eval_bank.py`: historical bank builder. It references older
  curated slices and must not be used to replace the catalog or active bank.

These utilities remain in place for reproducibility. Their outputs must be
classified as diagnostic, pilot, regression slice, or historical in the catalog.
