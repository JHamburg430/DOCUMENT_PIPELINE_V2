#!/usr/bin/env python3
"""Merge ordered partial and resumed agent-matrix reports without overwriting inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from collections import defaultdict
from statistics import mean


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
if str(ROOT / "apps") not in sys.path:
    sys.path.insert(0, str(ROOT / "apps"))
for package in ("answering", "common", "evals", "retrieval", "schemas"):
    package_src = ROOT / "packages" / package / "src"
    if str(package_src) not in sys.path:
        sys.path.insert(0, str(package_src))



def _summary(items: list[dict], backend: str) -> dict:
    backend_items = [item[backend] for item in items]
    passed = sum(1 for item in backend_items if item.get("evaluation", {}).get("passed"))
    sufficient = sum(1 for item in backend_items if item.get("sufficient"))
    layer_rates = {}
    if backend != "baseline" and backend_items:
        layer_names = list((backend_items[0].get("agent_evaluation") or {}).get("cells", {}))
        layer_rates = {
            layer: round(sum(1 for item in backend_items if ((item.get("agent_evaluation") or {}).get("cells", {}).get(layer) or {}).get("status") == "pass") / len(backend_items), 4)
            for layer in layer_names
        }
    recovery_attempts = sum(1 for item in backend_items for entry in (item.get("trace", {}).get("evidence_ledger") or {}).values() if entry.get("recovery_for"))
    successful_recoveries = sum(1 for item in backend_items for entry in (item.get("trace", {}).get("evidence_ledger") or {}).values() if entry.get("recovery_for") and entry.get("sufficient"))
    return {
        "cases": len(backend_items),
        "retrieval_passed": passed,
        "retrieval_rate": round(passed / len(backend_items), 4) if backend_items else 0.0,
        "agent_sufficient": sufficient,
        "agent_sufficiency_rate": round(sufficient / len(backend_items), 4) if backend_items else 0.0,
        "mean_elapsed_ms": round(mean(item.get("elapsed_ms", 0) for item in backend_items), 2) if backend_items else 0.0,
        "mean_completed_hops": round(mean(len(item.get("trace", {}).get("completed_hops", [])) for item in backend_items), 2) if backend_items else 0.0,
        "agent_matrix_passed": sum(1 for item in backend_items if (item.get("agent_evaluation") or {}).get("passed")),
        "layer_pass_rates": layer_rates,
        "recovery_attempts": recovery_attempts,
        "successful_recoveries": successful_recoveries,
        "recovery_success_rate": round(successful_recoveries / recovery_attempts, 4) if recovery_attempts else 0.0,
    }


def _category_summary(items: list[dict], backend: str) -> dict:
    grouped = defaultdict(list)
    for item in items:
        grouped[str(item.get("agent_case_category") or "unknown")].append(item)
    return {category: _summary(category_items, backend) for category, category_items in grouped.items()}


def _read(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        raise ValueError(f"Report does not contain an items list: {path}")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--second", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    first = _read(args.first)
    second = _read(args.second)
    items = [*first["items"], *second["items"]]
    expected = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    expected_keys = [str(item.get("case_id") or item.get("id") or "") for item in expected]
    actual_keys = [str(item.get("case_id") or item.get("id") or "") for item in items]
    if len(items) != len(expected_keys) or actual_keys != expected_keys or len(set(actual_keys)) != len(actual_keys):
        raise ValueError(f"Merged report is not a complete ordered dataset: expected {len(expected_keys)} cases, got {len(items)}")

    source_provenance = first.get("provenance") or second.get("provenance") or {}
    report = {
        "artifact_schema_version": first.get("artifact_schema_version") or second.get("artifact_schema_version"),
        "run_id": "agent-matrix-rl-ljs8000-all-20261027",
        "complete": True,
        "provenance": {
            **source_provenance,
            "run_id": "agent-matrix-rl-ljs8000-all-20261027",
            "dataset": {**(source_provenance.get("dataset") or {}), "ordered_case_keys": expected_keys},
            "segments": [str(args.first), str(args.second)],
        },
        "dataset": str(args.dataset),
        "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "case_count": len(items),
        "category_counts": {"all": len(items)},
        "offset": 0,
        "limit": len(items),
        "max_hops": first.get("max_hops") or second.get("max_hops") or 6,
        "planner": first.get("planner") or second.get("planner") or "ollama",
        "corpus_preflight": first.get("corpus_preflight") or second.get("corpus_preflight"),
        "summary": {backend: _summary(items, backend) for backend in ("baseline", "langgraph", "llamaindex")},
        "category_summary": {backend: _category_summary(items, backend) for backend in ("baseline", "langgraph", "llamaindex")},
        "items": items,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": "complete", "case_count": len(items), "output": str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
