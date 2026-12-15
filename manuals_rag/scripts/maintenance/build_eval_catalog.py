#!/usr/bin/env python3
"""Build a non-destructive catalog of persisted retrieval evaluation artifacts.

The catalog is intentionally derived from filenames and JSON payloads. It does
not delete, move, or rewrite any dataset/result artifact. A run is only a
benchmark candidate when it has a dataset, result, and summary/manifest pair;
focused one-row and diagnostic runs remain visible but are explicitly marked.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _rows(path: Path) -> int:
    return sum(1 for line in path.open(encoding="utf-8", errors="replace") if line.strip())


def _json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _stamp(path: Path) -> str:
    return path.name.removeprefix("retrieval_eval_").removesuffix(path.suffix)


def build(reports: Path) -> dict[str, Any]:
    datasets = sorted(reports.glob("retrieval_eval_dataset_*.jsonl"))
    results = sorted(reports.glob("retrieval_eval_results_*.jsonl"))
    summaries = sorted(reports.glob("retrieval_eval_summary_*.json"))
    manifests = sorted(reports.glob("retrieval_eval_manifest_*.json"))

    dataset_rows = sum(_rows(path) for path in datasets)
    result_rows = sum(_rows(path) for path in results)
    dataset_ids: set[str] = set()
    result_ids: set[str] = set()
    result_pass = Counter()
    for path in datasets:
        for line in path.open(encoding="utf-8", errors="replace"):
            if line.strip():
                case_id = _json_line(line).get("case_id")
                if case_id:
                    dataset_ids.add(str(case_id))
    for path in results:
        for line in path.open(encoding="utf-8", errors="replace"):
            if not line.strip():
                continue
            row = _json_line(line)
            case = row.get("case") or {}
            case_id = case.get("case_id") if isinstance(case, dict) else None
            if case_id:
                result_ids.add(str(case_id))
            evaluation = row.get("evaluation") or {}
            if isinstance(evaluation, dict):
                result_pass[str(evaluation.get("passed"))] += 1

    latest_summary = max(summaries, key=lambda path: path.name, default=None)
    latest_summary_payload = _json(latest_summary) if latest_summary else {}
    latest_summary_queries = latest_summary_payload.get("total_queries")
    latest_class = "focused_diagnostic" if latest_summary_queries == 1 else "historical_or_mixed"

    return {
        "schema": "manuals-rag-eval-catalog/v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "policy": {
            "historical_artifacts_preserved": True,
            "diagnostic_runs_are_not_benchmark_scores": True,
            "canonical_benchmark_requires_dataset_results_summary_and_manifest": True,
            "current_source_revision": "HEAD",
            "workflow_routing": "scripts/benchmark/README.md",
            "canonical_runner": "scripts/benchmark/run_large_retrieval_eval.py",
            "ui_workflow_required": True,
            "watcher_required": True,
            "inference_profile": {
                "backend": "local_ollama",
                "endpoint": "http://host.docker.internal:11437",
                "answer_model": "qwen3.5:9b",
                "retrieval_verifier_model": "qwen3.5:9b",
                "evaluator_model": "qwen3.5:27b",
                "embedding_model": "qwen3-embedding:0.6b",
                "gpu_allocation": "host-local; two RTX 3090 devices observed",
                "gateway_status": "unavailable; positive health check required before switching back",
            },
        },
        "inventory": {
            "dataset_files": len(datasets),
            "result_files": len(results),
            "summary_files": len(summaries),
            "manifest_files": len(manifests),
            "dataset_rows": dataset_rows,
            "result_rows": result_rows,
            "unique_dataset_case_ids": len(dataset_ids),
            "unique_result_case_ids": len(result_ids),
            "result_case_ids_matching_dataset": len(result_ids & dataset_ids),
            "dataset_case_ids_without_result": len(dataset_ids - result_ids),
            "result_rows_by_pass_flag": dict(result_pass),
        },
        "active_candidates": {
            "large_dataset_20260906_215604": {
                "classification": "large_baseline_candidate",
                "dataset": "retrieval_eval_dataset_20260906_215604.jsonl",
                "manifest": "retrieval_eval_manifest_20260906_215604.json",
                "summary": "retrieval_eval_summary_20260906_215604.json",
                "question_count": 1300,
                "status": "created_and_persisted; requires_current_version_rerun",
            },
            "latest_timestamped_run": {
                "classification": latest_class,
                "summary": latest_summary.name if latest_summary else None,
                "total_queries": latest_summary_queries,
                "status": "not_representative_when_total_queries_is_below_three",
            },
        },
        "question_bank_tracking": {
            "manifest": "retrieval_accuracy_question_bank_manifest.json",
            "recorded_exploratory_questions": _json(reports / "retrieval_accuracy_question_bank_manifest.json")
            .get("question_bank", {})
            .get("exploratory_questions"),
            "warning": "tracking manifest contains inconsistent total_questions/datasets fields; do not use it as the sole inventory",
        },
    }


def _json_line(line: str) -> dict[str, Any]:
    try:
        value = json.loads(line)
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports", type=Path, default=Path("test_reports"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    catalog = build(args.reports)
    rendered = json.dumps(catalog, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
