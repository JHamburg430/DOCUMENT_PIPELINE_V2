#!/usr/bin/env python3
"""Verify every frozen-bank question against exported source evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from manuals_rag_evals.agent_eval_schema import build_expected_evidence_graph
from manuals_rag_evals.retrieval_eval import verify_question_with_model


def evidence_text(case: dict, oracle: dict) -> str:
    parts = []
    for row in oracle.get("evidence") or []:
        metadata = row.get("metadata_json") if isinstance(row.get("metadata_json"), dict) else {}
        context = {key: metadata.get(key) for key in ("manufacturer", "product_model", "product_family", "product_models", "product_families", "section_path") if metadata.get(key)}
        parts.append("Source record context: " + json.dumps({"title": row.get("title"), **context}, ensure_ascii=True) + "\nSerialized source record: " + str(row.get("content") or ""))
        if metadata.get("local_rerank_context"):
            parts.append("Authoritative neighboring source context for the same record:\n" + str(metadata["local_rerank_context"]))
    if not parts:
        parts.append(str(case.get("expected_snippet") or ""))
    source_metadata = case.get("source_metadata")
    adjudication = (
        source_metadata.get("agentic_adjudication") or {}
        if isinstance(source_metadata, dict)
        else {}
    )
    if adjudication.get("reason"):
        parts.append("Benchmark source adjudication: " + str(adjudication["reason"]))
    return "\n\n".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--oracle", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite question-verification artifact: {args.output}")
    dataset_sha = hashlib.sha256(args.dataset.read_bytes()).hexdigest()
    cases = [json.loads(line).get("case", json.loads(line)) for line in args.dataset.read_text().splitlines() if line.strip()]
    oracle_payload = json.loads(args.oracle.read_text())
    if oracle_payload.get("dataset_sha256") != dataset_sha:
        raise ValueError("oracle dataset hash mismatch")
    oracle_by_id = {str(item["case_id"]): item for item in oracle_payload["items"]}
    items = []
    for case in cases:
        graph = build_expected_evidence_graph(case)
        try:
            verification = verify_question_with_model(question=case["query"], evidence=evidence_text(case, oracle_by_id[case["case_id"]]), expected_outcome=graph.expected_outcome, model=args.model)
            error = None
        except Exception as exc:
            verification = {"checked": False, "passed": False}
            error = f"{type(exc).__name__}: {exc}"
        items.append({"case_id": case["case_id"], "query": case["query"], "category": graph.category, "expected_outcome": graph.expected_outcome, "verification": verification, "error": error})
        print(json.dumps({"completed": len(items), "total": len(cases), "case_id": case["case_id"], "passed": verification.get("passed"), "error": error}), flush=True)
    payload = {"schema_version": "manuals-rag-question-bank-verification-v1", "complete": True, "dataset_sha256": dataset_sha, "model": args.model, "total": len(items), "passed": sum(item["verification"].get("passed", False) for item in items), "unchecked": sum(not item["verification"].get("checked") for item in items), "items": items}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    return 0 if payload["unchecked"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
