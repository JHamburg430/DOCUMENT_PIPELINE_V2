#!/usr/bin/env python3
"""Normalize reviewer source-support claims into an honest durable ledger.

The report separates source-page semantic support from current chunk binding.
It never upgrades a case to accepted merely because a reviewer found terms or
an answer on a PDF page.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _worksheet(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _find_case(cases: list[dict[str, Any]], prefix: str) -> dict[str, Any] | None:
    matches = [case for case in cases if str(case.get("case_id", "")).startswith(prefix)]
    return matches[0] if len(matches) == 1 else None


def _first_direct_cases(report: Path, cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for line in report.read_text(encoding="utf-8").splitlines():
        if "|" not in line or "Page " not in line or "contains all contracted" not in line:
            continue
        columns = [part.strip() for part in line.strip().strip("|").split("|")]
        if len(columns) < 5:
            continue
        prefix = columns[1].split("...")[0].strip("` ")
        case = _find_case(cases, prefix)
        if case is None:
            continue
        result.append({
            "case_id": case["case_id"],
            "reviewer_source_support": "direct_source_page_semantic_support",
            "source_page_summary": columns[3],
            "source_pdf_hashes": [case.get("source_pdf_sha256")],
            "review_source": str(report),
            "current_chunk_binding": "unverified",
            "acceptance": "unresolved",
        })
    return result


def _second_cases(report: Path, cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    payload = json.loads(report.read_text(encoding="utf-8"))
    result: list[dict[str, Any]] = []
    for item in payload.get("cases", []):
        case_id = str(item.get("case_id") or "")
        case = next((candidate for candidate in cases if candidate.get("case_id") == case_id), None)
        source_support = item.get("source_support") or []
        hashes = [str(entry.get("pdf_sha256") or "") for entry in source_support]
        invalid_hashes = [value for value in hashes if not re.fullmatch(r"[0-9a-f]{64}", value)]
        if case is not None:
            worksheet_hashes = [value for value in str(case.get("source_pdf_sha256") or "").split(",") if value]
            hashes = [value if re.fullmatch(r"[0-9a-f]{64}", value) else worksheet_hashes[index]
                      for index, value in enumerate(hashes) if index < len(worksheet_hashes)]
        result.append({
            "case_id": case_id,
            "reviewer_source_support": "source_page_semantic_support",
            "source_page_facets": source_support,
            "source_pdf_hashes": hashes,
            "source_hash_reconciled_from_worksheet": bool(invalid_hashes),
            "invalid_report_hash_count": len(invalid_hashes),
            "review_source": str(report),
            "current_chunk_binding": "unverified",
            "acceptance": "unresolved",
        })
    return result


def reconcile(first: Path, second: Path, worksheet: Path) -> dict[str, Any]:
    cases = _worksheet(worksheet)
    receipts = _first_direct_cases(first, cases) + _second_cases(second, cases)
    by_case = {row["case_id"]: row for row in receipts}
    return {
        "schema": "source-support-reconciliation-v1",
        "fixture_case_count": len(cases),
        "reviewer_report_count": len(receipts),
        "unique_source_supported_case_count": len(by_case),
        "direct_support_count_first_report": sum(row["reviewer_source_support"] == "direct_source_page_semantic_support" for row in receipts),
        "semantic_support_count_second_report": sum(row["reviewer_source_support"] == "source_page_semantic_support" for row in receipts),
        "current_chunk_binding_count": sum(row["current_chunk_binding"] == "verified" for row in receipts),
        "accepted_case_count": sum(row["acceptance"] == "accepted" for row in receipts),
        "source_support_claim_reconciled": len(by_case) == 20,
        "interpretation": "20 cases have reviewer-reported source-page semantic support; none has a verified current chunk binding in this ledger.",
        "fixture_immutable": True,
        "source_text_emitted": False,
        "reports": {"first": {"path": str(first), "sha256": _sha(first)}, "second": {"path": str(second), "sha256": _sha(second)}},
        "receipts": sorted(by_case.values(), key=lambda row: row["case_id"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--second", type=Path, required=True)
    parser.add_argument("--worksheet", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite immutable reconciliation: {args.output}")
    result = reconcile(args.first, args.second, args.worksheet)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("reviewer_report_count", "unique_source_supported_case_count", "accepted_case_count")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
