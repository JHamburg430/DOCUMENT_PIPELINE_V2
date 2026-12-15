#!/usr/bin/env python3
"""Prepare (without executing) a bounded identity-audit scope from preflight evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from manuals_rag_evals.identity_audit_scope import build_identity_audit_scope


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--corpus-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"refusing to overwrite immutable scope: {args.output}")
    report = json.loads(args.report.read_text(encoding="utf-8"))
    cases = []
    for record in _read_jsonl(args.dataset):
        case = record.get("case") if isinstance(record.get("case"), dict) else record
        if isinstance(case, dict):
            cases.append(case)
    scope = build_identity_audit_scope(report, cases, corpus_id=args.corpus_id)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(scope, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: scope[k] for k in ("schema", "source_report_run_id", "corpus_id", "case_count", "document_ids", "document_version_ids", "chunk_ids", "required_ingestion_ids")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
