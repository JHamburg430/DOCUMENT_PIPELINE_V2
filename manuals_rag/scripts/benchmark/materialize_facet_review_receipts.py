#!/usr/bin/env python3
"""Materialize bounded independent facet-review receipts without source text."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any


def _sha(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build(worksheet: Path, prefixes: list[str], reviewer: str, output: Path) -> dict[str, Any]:
    rows = _jsonl(worksheet)
    selected: list[dict[str, Any]] = []
    for prefix in prefixes:
        matches = [row for row in rows if str(row.get("case_id", "")).startswith(prefix)]
        if len(matches) != 1:
            raise ValueError(f"prefix {prefix!r} matched {len(matches)} cases")
        row = matches[0]
        if not row.get("source_pdf_sha256"):
            raise ValueError(f"supported receipt lacks source hash: {row['case_id']}")
        facets = row.get("facet_contracts") or []
        if not facets or any(not facet.get("node_id") or not facet.get("expected_pages") for facet in facets):
            raise ValueError(f"supported receipt lacks complete facet page scope: {row['case_id']}")
        selected.append({
            "case_id": row["case_id"],
            "original_case_sha256": row["original_case_sha256"],
            "reviewer": reviewer,
            "review_status": "contract_supported",
            "evidence_basis": "independent_source_page_semantic_review",
            "source_pdf_sha256": row["source_pdf_sha256"],
            "source_text_emitted": False,
            "facets": facets,
            "facet_scope_digest": _sha(facets),
            "contract_preserved": row.get("original_contract_preserved") is True,
            "auto_approved": False,
        })
    result = {
        "schema": "facet-review-receipts-v1",
        "reviewer": reviewer,
        "receipt_count": len(selected),
        "full_corpus_acceptance": False,
        "receipts": selected,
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
    parser.add_argument("--worksheet", type=Path, required=True)
    parser.add_argument("--case-prefix", action="append", required=True)
    parser.add_argument("--reviewer", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.worksheet, args.case_prefix, args.reviewer, args.output)
    print(json.dumps({"receipt_count": result["receipt_count"], "full_corpus_acceptance": False}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
