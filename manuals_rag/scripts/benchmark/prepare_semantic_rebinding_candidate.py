#!/usr/bin/env python3
"""Prepare a fail-closed semantic-rebinding candidate for the frozen 48 cases.

This does not change the frozen fixture or claim corpus acceptance.  It carries
every original case forward and admits only explicit replay evidence with the
same document, version, page, and content-hash match.  Missing evidence stays
unresolved and cannot become a pass by vocabulary overlap alone.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _expected_chunk_ids(case: dict[str, Any]) -> list[str]:
    values: list[str] = []
    for value in case.get("expected_source_chunk_ids") or []:
        if value:
            values.append(str(value))
    if case.get("source_chunk_id"):
        values.append(str(case["source_chunk_id"]))
    for item in case.get("expected_evidence") or []:
        if isinstance(item, dict) and item.get("chunk_id"):
            values.append(str(item["chunk_id"]))
    return list(dict.fromkeys(values))


def _pages(case: dict[str, Any]) -> set[int]:
    values = case.get("expected_pages") or []
    if values:
        return {int(value) for value in values}
    start, end = case.get("page_from"), case.get("page_to")
    return set(range(int(start), int(end) + 1)) if start is not None and end is not None else set()


def prepare(
    *,
    fixture: Path,
    evidence_ledger: Path,
    output: Path,
) -> dict[str, Any]:
    cases = _jsonl(fixture)
    ledger = json.loads(evidence_ledger.read_text(encoding="utf-8"))
    audited_by_case = {
        str(row.get("case_id")): row
        for row in ledger.get("cases", [])
        if row.get("case_id")
    }
    audited_by_chunk: dict[str, list[dict[str, Any]]] = {}
    for row in ledger.get("cases", []):
        for chunk_id in row.get("expected_chunk_ids") or []:
            audited_by_chunk.setdefault(str(chunk_id), []).append(row)

    rebound: list[dict[str, Any]] = []
    for case in cases:
        case_id = str(case.get("case_id") or "")
        expected_ids = _expected_chunk_ids(case)
        expected_pages = _pages(case)
        evidence: list[dict[str, Any]] = []
        unresolved_reasons: set[str] = set()
        for chunk_id in expected_ids:
            rows = audited_by_chunk.get(chunk_id, [])
            if not rows:
                unresolved_reasons.add("no_replay_evidence_for_historical_chunk")
                continue
            for row in rows:
                for match in row.get("content_hash_matches") or []:
                    for item in match.get("matches") or []:
                        replay_pages = {int(value) for value in item.get("replay_pages") or []}
                        same_page = bool(expected_pages.intersection(replay_pages))
                        if (
                            same_page
                            and row.get("source_document_id") == case.get("source_document_id")
                            and row.get("document_version_id") == case.get("document_version_id")
                            and item.get("page_match") is True
                        ):
                            evidence.append(
                                {
                                    "historical_chunk_id": chunk_id,
                                    "replay_chunk_id": item.get("replay_chunk_id"),
                                    "source_document_id": row.get("source_document_id"),
                                    "document_version_id": row.get("document_version_id"),
                                    "replay_pages": sorted(replay_pages),
                                    "evidence_basis": "content_hash_match_and_same_page",
                                }
                            )
                        else:
                            unresolved_reasons.add("content_match_without_verified_case_page")
                if row.get("classification") == "historical_contract_only_no_content":
                    unresolved_reasons.add("historical_contract_only_no_content")
                elif row.get("classification") == "historical_content_not_reproduced_by_replay":
                    unresolved_reasons.add("historical_content_not_reproduced_by_replay")
        status = "verified_equivalent" if evidence and not unresolved_reasons else "unresolved"
        rebound.append(
            {
                "case_id": case_id,
                "original_case_sha256": hashlib.sha256(
                    (json.dumps(case, sort_keys=True, separators=(",", ":")) + "\n").encode()
                ).hexdigest(),
                "expected_chunk_ids": expected_ids,
                "expected_pages": sorted(expected_pages),
                "binding_status": status,
                "binding_evidence": evidence,
                "unresolved_reasons": sorted(unresolved_reasons),
                "original_contract_preserved": True,
                "acceptance": "not_run; candidate is not a replacement for the frozen benchmark",
            }
        )
    return {
        "schema": "semantic-rebinding-candidate-v1",
        "fixture_immutable": True,
        "source_text_emitted": False,
        "offline_only": True,
        "fixture": str(fixture),
        "fixture_sha256": _sha256(fixture),
        "evidence_ledger": str(evidence_ledger),
        "evidence_ledger_sha256": _sha256(evidence_ledger),
        "case_count": len(rebound),
        "binding_status_counts": {
            status: sum(row["binding_status"] == status for row in rebound)
            for status in sorted({row["binding_status"] for row in rebound})
        },
        "production_acceptance": "blocked; unresolved cases are retained as failures",
        "cases": rebound,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--evidence-ledger", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite candidate: {args.output}")
    result = prepare(fixture=args.fixture, evidence_ledger=args.evidence_ledger, output=args.output)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"case_count": result["case_count"], "binding_status_counts": result["binding_status_counts"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
