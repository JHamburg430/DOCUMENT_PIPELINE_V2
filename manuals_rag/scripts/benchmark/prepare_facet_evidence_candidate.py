#!/usr/bin/env python3
"""Build a separate 48-case candidate from validated facet receipts."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def prepare(fixture: Path, receipt_paths: list[Path], output: Path) -> dict[str, Any]:
    cases = _jsonl(fixture)
    receipt_rows: dict[str, dict[str, Any]] = {}
    receipt_hashes: dict[str, str] = {}
    for path in receipt_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        receipt_hashes[str(path)] = _sha(path)
        for row in payload.get("receipts") or []:
            case_id = str(row.get("case_id") or "")
            if case_id in receipt_rows:
                raise ValueError(f"duplicate receipt across artifacts: {case_id}")
            receipt_rows[case_id] = row
    candidate_cases = []
    for case in cases:
        case_id = str(case.get("case_id") or "")
        receipt = receipt_rows.get(case_id)
        status = str(receipt.get("review_status")) if receipt else "unresolved"
        candidate_cases.append({
            "case_id": case_id,
            "original_case_sha256": hashlib.sha256(
                (json.dumps(case, sort_keys=True, separators=(",", ":")) + "\n").encode()
            ).hexdigest(),
            "binding_status": status,
            "binding_receipt": receipt,
            "original_contract_preserved": True,
            "acceptance": "not_run; separate evidence candidate only",
        })
    result = {
        "schema": "facet-evidence-candidate-v1",
        "fixture_immutable": True,
        "fixture_sha256": _sha(fixture),
        "source_receipts": receipt_hashes,
        "case_count": len(candidate_cases),
        "binding_status_counts": {
            status: sum(row["binding_status"] == status for row in candidate_cases)
            for status in sorted({row["binding_status"] for row in candidate_cases})
        },
        "full_corpus_acceptance": False,
        "production_acceptance": "blocked; unresolved cases remain failures",
        "cases": candidate_cases,
    }
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    output.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(output, flags, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.fixture, args.receipt, args.output)
    print(json.dumps({"case_count": result["case_count"], "binding_status_counts": result["binding_status_counts"], "full_corpus_acceptance": False}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
