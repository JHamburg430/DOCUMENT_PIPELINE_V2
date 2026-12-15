"""Pure helpers for model-free corpus preflight exports."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Mapping


def should_run_case_evaluation(*, preflight_only: bool) -> bool:
    """Return whether the matrix may enter retrieval/model evaluation."""
    return not preflight_only


def preflight_exit_code(*, passed: bool, preflight_only: bool) -> int:
    """Return the process code without changing ordinary matrix behavior."""
    if preflight_only and not passed:
        return 1
    return 0


def build_preflight_export_report(
    args: Any,
    preflight: Mapping[str, Any],
    *,
    completed_at: str | None = None,
) -> dict[str, Any]:
    """Build a detailed admission artifact with no retrieval/model fields."""
    passed = bool(preflight.get("passed"))
    report: dict[str, Any] = {
        "artifact_schema_version": "agentic-retrieval-matrix-v2",
        "run_id": str(args.run_id),
        "complete": passed,
        "status": str(preflight.get("status") or ("ready" if passed else "blocked")),
        "provenance": args.provenance,
        "dataset": str(args.dataset.resolve()),
        "corpus_ids": list(args.corpus_id),
        "offset": int(args.offset),
        "limit": int(args.limit),
        "max_hops": int(args.max_hops),
        "corpus_preflight": dict(preflight),
        "items": [],
        "started_at": str(args.started_at),
        "completed_at": completed_at or datetime.now(UTC).isoformat(),
        "process_exit_status": preflight_exit_code(passed=passed, preflight_only=True),
    }
    if not passed:
        report["failure"] = {
            "kind": "corpus_preflight_blocked",
            "message": (
                f"corpus preflight blocked: {preflight.get('corpus_mismatch_cases', 0)} "
                f"corpus mismatches, {preflight.get('invalid_fixture_cases', 0)} invalid fixtures"
            ),
        }
    return report
