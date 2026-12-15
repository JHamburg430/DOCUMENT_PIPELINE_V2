#!/usr/bin/env python3
"""Create an immutable receipt revision after a validator defect is corrected.

This is deliberately narrow: it promotes only named conflict receipts whose
rows already prove one document/version scope and two facet-scoped relations.
It never creates evidence or changes the frozen fixture.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from validate_facet_review_receipts import _conflict_proof_valid


def promote(source: Path, output: Path, case_id: str) -> dict:
    payload = json.loads(source.read_text(encoding="utf-8"))
    rows = payload.get("receipts")
    if not isinstance(rows, list):
        raise ValueError("receipt payload has no receipts list")
    found = False
    for row in rows:
        if row.get("case_id") != case_id:
            continue
        found = True
        if not _conflict_proof_valid(row):
            raise ValueError(f"existing evidence is not a valid facet-scoped conflict: {case_id}")
        if row.get("review_status") != "unresolved":
            raise ValueError(f"refusing to revise non-unresolved receipt: {case_id}")
        row["review_status"] = "contract_supported"
        row["negative_contract_complete"] = True
        row["evidence_basis"] = (
            str(row.get("evidence_basis") or "")
            + " Validator revision accepts the frozen facet-specific pages as one document/version conflict scope."
        ).strip()
    if not found:
        raise ValueError(f"unknown receipt: {case_id}")
    payload["revision"] = "v2-validator-cross-page-facet-conflict"
    payload["source_receipt_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case-id", required=True)
    args = parser.parse_args()
    result = promote(args.source, args.output, args.case_id)
    print(json.dumps({"receipt_count": len(result["receipts"]), "output": str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
