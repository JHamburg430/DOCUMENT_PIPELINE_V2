#!/usr/bin/env python3
"""Validate facet review receipts without contacting stores or running models.

This validator deliberately treats a receipt as evidence about a contract, not
as an evaluation result.  In particular, a top-level case page cannot satisfy
every facet of a multi-facet or cross-document case.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from validate_semantic_review_worksheet import _case_digest
from build_semantic_review_worksheet import _facet_contracts


HEX64 = re.compile(r"^[0-9a-f]{64}$")
RECEIPT_STATUSES = {"contract_supported", "contract_unsupported", "unresolved"}


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _facet_errors(case: dict[str, Any], receipt: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    expected = _facet_contracts(case)
    actual = receipt.get("facets")
    if not isinstance(actual, list) or len(actual) != len(expected):
        return ["facet count or shape does not match the frozen evidence graph"]
    for index, (want, got) in enumerate(zip(expected, actual)):
        prefix = f"facet[{index}]"
        for key in ("node_id", "expected_chunk_ids", "expected_terms", "expected_pages"):
            if got.get(key) != want.get(key):
                errors.append(f"{prefix} {key} differs from frozen facet contract")
        if sorted(got.get("expected_document_ids") or []) != sorted(want.get("expected_document_ids") or []):
            errors.append(f"{prefix} document scope differs from frozen facet contract")
    return errors


def _conflict_proof_valid(row: dict[str, Any]) -> bool:
    evidence = row.get("conflicting_evidence")
    if not isinstance(evidence, list) or len(evidence) < 2:
        return False
    scopes = []
    facets = set()
    relations = set()
    for item in evidence:
        if not isinstance(item, dict):
            return False
        required = ("chunk_id", "document_id", "version_id", "page", "evidence_hash", "relation")
        if any(not item.get(key) for key in required):
            return False
        if not isinstance(item["page"], int) or item["page"] < 1:
            return False
        # A conflict may be proved by distinct facet-specific pages.  The
        # bounded scope is still the same document/version; facet labels keep
        # unrelated page hits from being treated as two sides of one conflict.
        facet = str(item.get("facet") or item.get("facet_scope") or "").strip()
        if not facet:
            return False
        scopes.append((item["document_id"], item["version_id"]))
        facets.add(facet)
        relations.add(str(item["relation"]))
    # Both rows must be from the same bounded document/version scope, while
    # representing distinct facet-scoped claims.  Page equality is optional:
    # some contracts deliberately place the two sides on different pages.
    return len(set(scopes)) == 1 and len(facets) >= 2 and len(relations) >= 2


def _negative_proof_valid(row: dict[str, Any]) -> bool:
    scope = row.get("negative_scope")
    if not isinstance(scope, dict):
        return False
    required = ("scope_id", "corpus_snapshot_id", "bounded_queries", "search_channels", "report_sha256")
    if any(not scope.get(key) for key in required):
        return False
    if not isinstance(scope["bounded_queries"], list) or not scope["bounded_queries"]:
        return False
    if not isinstance(scope["search_channels"], list) or not scope["search_channels"]:
        return False
    return bool(HEX64.fullmatch(str(scope["report_sha256"]))) and int(scope.get("candidate_count", -1)) == 0


def classify_page_reconciliation(comparison: dict[str, Any]) -> dict[str, int]:
    """Summarize page matching without treating a coordinate mismatch as pass."""
    counts = {"same_page": 0, "coordinate_unresolved": 0, "content_unmatched": 0, "contract_only": 0}
    for occurrence in comparison.get("occurrences", []):
        variants = occurrence.get("variants") or []
        content = [item for item in variants if item.get("status") in {"content_hash_match", "content_hash_not_found_in_replay"}]
        if not content:
            counts["contract_only"] += 1
        elif any(item.get("status") == "content_hash_match" and item.get("page_match") for item in content):
            counts["same_page"] += 1
        elif any(item.get("status") == "content_hash_match" for item in content):
            counts["coordinate_unresolved"] += 1
        else:
            counts["content_unmatched"] += 1
    return counts


def validate(fixture: Path, receipts: Path, *, worksheet: Path | None = None,
             comparison: Path | None = None, expected_fixture_sha256: str | None = None) -> dict[str, Any]:
    cases = _jsonl(fixture)
    by_id = {str(case.get("case_id")): case for case in cases}
    payload = json.loads(receipts.read_text(encoding="utf-8"))
    errors: list[str] = []
    if payload.get("schema") != "facet-review-receipts-v1":
        errors.append("unsupported receipt schema")
    fixture_sha = _sha256(fixture)
    if expected_fixture_sha256 and fixture_sha != expected_fixture_sha256:
        errors.append("frozen fixture hash mismatch")
    receipt_rows = payload.get("receipts")
    if not isinstance(receipt_rows, list):
        errors.append("receipts must be a list")
        receipt_rows = []
    seen: set[str] = set()
    counts = {"contract_supported": 0, "contract_unsupported": 0, "unresolved": 0}
    for receipt in receipt_rows:
        case_id = str(receipt.get("case_id") or "")
        if case_id in seen:
            errors.append(f"duplicate receipt: {case_id}")
        seen.add(case_id)
        case = by_id.get(case_id)
        if case is None:
            errors.append(f"receipt references unknown case: {case_id}")
            continue
        status = receipt.get("review_status")
        if status not in RECEIPT_STATUSES:
            errors.append(f"invalid receipt status: {case_id}")
        else:
            counts[status] += 1
        if receipt.get("original_case_sha256") != _case_digest(case):
            errors.append(f"contract digest mismatch: {case_id}")
        if not receipt.get("reviewer") or not receipt.get("evidence_basis"):
            errors.append(f"missing reviewer/evidence basis: {case_id}")
        if receipt.get("source_text_emitted") is not False:
            errors.append(f"source text policy violation: {case_id}")
        if receipt.get("auto_approved") is True:
            errors.append(f"auto-approved receipt: {case_id}")
        errors.extend(f"{case_id}: {message}" for message in _facet_errors(case, receipt))
        abstention = (case.get("expected_evidence_graph") or {}).get("mode") == "abstain"
        if status == "contract_supported":
            if abstention:
                if not receipt.get("negative_contract_complete"):
                    errors.append(f"abstention receipt lacks completed negative/conflict contract: {case_id}")
                elif not (_negative_proof_valid(receipt) or _conflict_proof_valid(receipt)):
                    errors.append(f"abstention receipt lacks bounded negative or two-sided conflict proof: {case_id}")
            else:
                if not HEX64.fullmatch(str(receipt.get("source_pdf_sha256") or "")):
                    errors.append(f"supported receipt lacks one verified source hash: {case_id}")
                if not receipt.get("facets") or any(not facet.get("expected_pages") for facet in receipt["facets"]):
                    errors.append(f"supported receipt lacks facet-specific pages: {case_id}")
    if payload.get("full_corpus_acceptance") is not False:
        errors.append("receipt artifact must not claim full-corpus acceptance")
    result: dict[str, Any] = {
        "schema": "facet-review-receipt-validation-v1",
        "fixture_sha256": fixture_sha,
        "receipt_sha256": _sha256(receipts),
        "case_count": len(cases),
        "receipt_count": len(receipt_rows),
        "receipt_status_counts": counts,
        "unreceipted_case_count": len(set(by_id) - seen),
        "passed": not errors,
        "blockers": errors,
    }
    if worksheet:
        rows = _jsonl(worksheet)
        result["worksheet_status_counts"] = {
            status: sum(row.get("review_status") == status for row in rows)
            for status in ("reviewed-supported", "reviewed-unsupported", "not-yet-reviewed")
        }
    if comparison:
        result["page_reconciliation_counts"] = classify_page_reconciliation(
            json.loads(comparison.read_text(encoding="utf-8"))
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--receipts", type=Path, required=True)
    parser.add_argument("--worksheet", type=Path)
    parser.add_argument("--comparison", type=Path)
    parser.add_argument("--expected-fixture-sha256")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite validation report: {args.output}")
    report = validate(args.fixture, args.receipts, worksheet=args.worksheet, comparison=args.comparison,
                      expected_fixture_sha256=args.expected_fixture_sha256)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
