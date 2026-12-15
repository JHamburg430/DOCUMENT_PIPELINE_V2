#!/usr/bin/env python3
"""Run the calibrated model answer verifier over every answer in an agent matrix."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from manuals_rag_evals.agent_eval_schema import build_expected_evidence_graph
from manuals_rag_evals.retrieval_eval import verify_question_answer_with_model


def _atomic_write(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _load_dataset(path: Path) -> tuple[str, list[dict]]:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        cases.append(record.get("case", record))
    return digest, cases


def _matrix_slice(matrix: dict, cases: list[dict]) -> tuple[int, int, list[dict]]:
    provenance_dataset = ((matrix.get("provenance") or {}).get("dataset") or {})
    offset = int(matrix.get("offset", provenance_dataset.get("offset", 0)))
    limit = int(matrix.get("limit", provenance_dataset.get("limit", len(cases) - offset)))
    if offset < 0 or limit < 1 or offset + limit > len(cases):
        raise ValueError(
            f"invalid matrix dataset slice: offset={offset} limit={limit} cases={len(cases)}"
        )
    selected = cases[offset : offset + limit]
    ordered_case_keys = provenance_dataset.get("ordered_case_keys") or []
    if ordered_case_keys:
        expected_keys = [
            f"{matrix.get('dataset_sha256')}:{case['case_id']}" for case in selected
        ]
        if ordered_case_keys != expected_keys:
            raise ValueError("matrix provenance ordered case keys do not match its dataset slice")
    return offset, limit, selected


def _evidence_text(case: dict, oracle_item: dict) -> str:
    parts = []
    for row in oracle_item.get("evidence") or []:
        metadata = row.get("metadata_json") if isinstance(row.get("metadata_json"), dict) else {}
        context = {
            key: metadata.get(key)
            for key in ("manufacturer", "product_model", "product_family", "product_models", "product_families", "section_path")
            if metadata.get(key)
        }
        parts.append(
            "Source record context: "
            + json.dumps({"title": row.get("title"), "pages": [row.get("page_from"), row.get("page_to")], **context}, ensure_ascii=True)
            + "\nSerialized source record: "
            + str(row.get("content") or "").strip()
        )
    if not parts:
        parts.append(str(case.get("expected_snippet") or "").strip())
    adjudication = (case.get("source_metadata") or {}).get("agentic_adjudication") or {}
    if adjudication.get("reason"):
        parts.append("Benchmark source adjudication: " + str(adjudication["reason"]))
    return "\n\n".join(part for part in parts if part)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--oracle", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--backend", action="append", choices=["langgraph", "llamaindex"])
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".partial.json").exists():
        raise FileExistsError(f"refusing to overwrite answer-verification artifact set: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    lock_path = args.output.with_suffix(".lock")
    with lock_path.open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        dataset_sha, cases = _load_dataset(args.dataset)
        matrix = json.loads(args.matrix.read_text(encoding="utf-8"))
        oracle = json.loads(args.oracle.read_text(encoding="utf-8"))
        matrix_sha = str(matrix.get("dataset_sha256") or ((matrix.get("provenance") or {}).get("dataset") or {}).get("sha256") or "")
        if matrix_sha != dataset_sha or oracle.get("dataset_sha256") != dataset_sha:
            raise ValueError(f"dataset hash mismatch: dataset={dataset_sha} matrix={matrix_sha} oracle={oracle.get('dataset_sha256')}")
        offset, limit, selected_cases = _matrix_slice(matrix, cases)
        matrix_by_id = {str(item["case_id"]): item for item in matrix.get("items") or []}
        oracle_by_id = {str(item["case_id"]): item for item in oracle.get("items") or []}
        expected_ids = [str(case["case_id"]) for case in selected_cases]
        full_expected_ids = [str(case["case_id"]) for case in cases]
        if list(matrix_by_id) != expected_ids:
            raise ValueError("matrix case order does not exactly match its frozen dataset slice")
        if list(oracle_by_id) != full_expected_ids:
            raise ValueError("oracle case order does not exactly match the frozen dataset")
        backends = args.backend or ["langgraph", "llamaindex"]
        expected_records = len(selected_cases) * len(backends)
        report = {
            "schema_version": "manuals-rag-agent-answer-verification-v1",
            "complete": False,
            "started_at": datetime.now(UTC).isoformat(),
            "model": args.model,
            "dataset_sha256": dataset_sha,
            "matrix": str(args.matrix),
            "matrix_run_id": matrix.get("run_id"),
            "dataset_offset": offset,
            "dataset_limit": limit,
            "ordered_case_ids": expected_ids,
            "expected_records": expected_records,
            "completed_records": 0,
            "items": [],
        }
        for case in selected_cases:
            case_id = str(case["case_id"])
            graph = build_expected_evidence_graph(case)
            evidence = _evidence_text(case, oracle_by_id[case_id])
            for backend in backends:
                backend_record = matrix_by_id[case_id].get(backend) or {}
                answer = backend_record.get("answer") or {}
                try:
                    verification = verify_question_answer_with_model(
                        question=str(case.get("query") or ""),
                        answer=str(answer.get("answer") or ""),
                        evidence=evidence,
                        expected_outcome=graph.expected_outcome,
                        model=args.model,
                    )
                    error = None
                except Exception as exc:
                    verification = {"checked": False, "passed": False}
                    error = f"{type(exc).__name__}: {exc}"
                item = {
                    "case_id": case_id,
                    "query": case.get("query"),
                    "category": graph.category,
                    "expected_outcome": graph.expected_outcome,
                    "backend": backend,
                    "retrieval_passed": bool((backend_record.get("evaluation") or {}).get("passed")),
                    "agent_matrix_passed": bool((backend_record.get("agent_evaluation") or {}).get("passed")),
                    "answer": answer,
                    "verification": verification,
                    "error": error,
                }
                report["items"].append(item)
                report["completed_records"] = len(report["items"])
                _atomic_write(args.output.with_suffix(".partial.json"), report)
                print(json.dumps({"event": "verified", "completed": report["completed_records"], "total": expected_records, "case_id": case_id, "backend": backend, "passed": verification.get("passed"), "error": error}), flush=True)
        report["complete"] = True
        report["completed_at"] = datetime.now(UTC).isoformat()
        report["summary"] = {
            backend: {
                "total": sum(item["backend"] == backend for item in report["items"]),
                "verified_passed": sum(item["backend"] == backend and item["verification"].get("passed") for item in report["items"]),
                "unchecked": sum(item["backend"] == backend and not item["verification"].get("checked") for item in report["items"]),
            }
            for backend in backends
        }
        _atomic_write(args.output, report)
        args.output.with_suffix(".partial.json").unlink()
        return 0 if all(item["verification"].get("checked") for item in report["items"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
