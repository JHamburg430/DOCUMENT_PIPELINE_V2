#!/usr/bin/env python3
"""Validate an independent, fail-closed review worksheet for the frozen bank."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


STATUSES = {"reviewed-supported", "reviewed-unsupported", "not-yet-reviewed"}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _case_digest(case: dict[str, Any]) -> str:
    preserved = {
        key: case.get(key)
        for key in (
            "case_id", "query", "expected_outcome", "expected_terms", "expected_snippet",
            "expected_evidence", "expected_evidence_graph", "source_chunk_id",
            "expected_source_chunk_ids", "source_document_id", "document_version_id",
            "page_from", "page_to", "section_path", "source_filename",
        )
    }
    return hashlib.sha256((json.dumps(preserved, sort_keys=True, separators=(",", ":")) + "\n").encode()).hexdigest()


def validate(fixture: Path, worksheet: Path, *, expected_fixture_sha256: str | None = None) -> dict[str, Any]:
    cases = _jsonl(fixture)
    rows = _jsonl(worksheet)
    fixture_sha = _sha256(fixture)
    blockers: list[str] = []
    if expected_fixture_sha256 and fixture_sha != expected_fixture_sha256:
        blockers.append("frozen fixture hash mismatch")
    by_id = {str(case.get("case_id")): case for case in cases}
    row_ids = [str(row.get("case_id") or "") for row in rows]
    if row_ids != [str(case.get("case_id")) for case in cases]:
        blockers.append("worksheet case order or coverage differs from frozen fixture")
    if len(row_ids) != len(set(row_ids)):
        blockers.append("worksheet contains duplicate case IDs")
    for row in rows:
        case_id = str(row.get("case_id") or "")
        case = by_id.get(case_id)
        if case is None:
            blockers.append(f"unknown case ID: {case_id}")
            continue
        if row.get("original_case_sha256") != _case_digest(case):
            blockers.append(f"original contract drift: {case_id}")
        status = row.get("review_status")
        if status not in STATUSES:
            blockers.append(f"invalid review status: {case_id}")
            continue
        if row.get("source_text_emitted") is True:
            blockers.append(f"source text emitted: {case_id}")
        abstention = str((case.get("expected_evidence_graph") or {}).get("mode")) == "abstain"
        bounded_negative = isinstance(row.get("negative_scope"), dict) and bool(row["negative_scope"].get("scope_id"))
        if not row.get("source_pdf_sha256") and not (abstention and bounded_negative):
            blockers.append(f"missing source PDF hash: {case_id}")
        if not row.get("review_basis"):
            blockers.append(f"missing review basis: {case_id}")
        facets = row.get("facet_contracts")
        expected_facets = (case.get("expected_evidence_graph") or {}).get("nodes") or []
        if not expected_facets and facets in (None, []):
            facets = []
        elif not isinstance(facets, list) or len(facets) != len(expected_facets):
            blockers.append(f"facet contract coverage mismatch: {case_id}")
        else:
            for facet, expected in zip(facets, expected_facets):
                if facet.get("node_id") != expected.get("node_id"):
                    blockers.append(f"facet identity drift: {case_id}")
                if expected.get("expected_chunk_ids") and not facet.get("expected_chunk_ids"):
                    blockers.append(f"facet missing chunk binding: {case_id}:{expected.get('node_id')}")
                if expected.get("expected_terms") and not facet.get("expected_terms"):
                    blockers.append(f"facet missing term contract: {case_id}:{expected.get('node_id')}")
        if status == "reviewed-supported":
            if not row.get("source_document_id") or not row.get("document_version_id"):
                blockers.append(f"supported case lacks document/version binding: {case_id}")
            if not row.get("verified_pages"):
                blockers.append(f"supported case lacks verified pages: {case_id}")
            if not row.get("facets_reviewed"):
                blockers.append(f"supported case lacks facet review: {case_id}")
            if row.get("auto_approved") is True:
                blockers.append(f"auto-approved case: {case_id}")
        if abstention:
            if row.get("negative_contract_complete") is not True:
                blockers.append(f"abstention contract incomplete: {case_id}")
            if bounded_negative and not row["negative_scope"].get("bounded_queries"):
                blockers.append(f"abstention negative scope lacks bounded queries: {case_id}")
            if int(row.get("conflicting_evidence_count") or 0) < 2 and row.get("review_status") == "reviewed-supported":
                blockers.append(f"abstention lacks two-sided evidence review: {case_id}")
    return {
        "schema": "semantic-review-worksheet-validation-v1",
        "fixture": str(fixture),
        "fixture_sha256": fixture_sha,
        "worksheet": str(worksheet),
        "case_count": len(cases),
        "reviewed_supported": sum(row.get("review_status") == "reviewed-supported" for row in rows),
        "reviewed_unsupported": sum(row.get("review_status") == "reviewed-unsupported" for row in rows),
        "not_yet_reviewed": sum(row.get("review_status") == "not-yet-reviewed" for row in rows),
        "passed": not blockers,
        "blockers": blockers,
        "acceptance": "blocked unless every case is independently reviewed and all evidence gates pass",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--worksheet", type=Path, required=True)
    parser.add_argument("--expected-fixture-sha256")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite validation report: {args.output}")
    report = validate(args.fixture, args.worksheet, expected_fixture_sha256=args.expected_fixture_sha256)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
