#!/usr/bin/env python3
"""Prepare a non-content, side-by-side preflight reconciliation candidate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _values(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return sorted({str(x) for x in value if str(x).strip()})
    return [str(value)] if str(value).strip() else []


def _case_ids(case: dict[str, Any]) -> dict[str, set[str]]:
    docs = set(_values(case.get("source_document_id"))) | set(_values(case.get("document_id")))
    versions = set(_values(case.get("document_version_id"))) | set(_values(case.get("expected_version_ids")))
    chunks = set(_values(case.get("source_chunk_id"))) | set(_values(case.get("expected_source_chunk_ids")))
    items = list(case.get("expected_evidence") or case.get("expected_facets") or [])
    graph = case.get("expected_evidence_graph")
    if isinstance(graph, dict):
        items.extend(graph.get("nodes") or [])
    for item in items:
        if not isinstance(item, dict):
            continue
        docs.update(_values(item.get("document_id")))
        docs.update(_values(item.get("source_document_id")))
        docs.update(_values(item.get("expected_document_ids")))
        versions.update(_values(item.get("document_version_id")))
        versions.update(_values(item.get("version_id")))
        versions.update(_values(item.get("expected_version_ids")))
        chunks.update(_values(item.get("chunk_id")))
        chunks.update(_values(item.get("expected_chunk_ids")))
        chunks.update(_values(item.get("expected_source_chunk_ids")))
    return {"documents": docs, "versions": versions, "chunks": chunks}


def _expected_pages(case: dict[str, Any], preflight_case: dict[str, Any]) -> list[int]:
    pages = preflight_case.get("expected_pages") or []
    if pages:
        return sorted({int(page) for page in pages})
    # The preflight report intentionally focuses on evidence-graph nodes. For
    # abstention/conflicting-evidence cases those nodes can be empty even though
    # the immutable fixture still records the source page contract.
    page_from = case.get("page_from")
    page_to = case.get("page_to", page_from)
    if page_from is None:
        return []
    return list(range(int(page_from), int(page_to if page_to is not None else page_from) + 1))


def build_candidate(report: dict[str, Any], cases: list[dict[str, Any]], audit: dict[str, Any]) -> dict[str, Any]:
    preflight = report.get("corpus_preflight", report)
    flagged = {str(c["case_id"]) for c in preflight.get("cases", []) if c.get("status") == "corpus_mismatch"}
    fixture = {str(c.get("case_id")): c for c in cases if str(c.get("case_id")) in flagged}
    audit_pg = audit.get("postgres", {})
    audit_q = audit.get("qdrant", {})
    current_docs = {str(row["id"]): row for row in audit_pg.get("documents", [])}
    current_versions = {str(row["id"]): row for row in audit_pg.get("versions", [])}
    current_chunks = {str(row["id"]): row for row in audit_pg.get("chunks", [])}
    q_chunks = {str(row.get("chunk_id")): row for row in audit_q.get("chunk_points", [])}
    report_cases = {str(c["case_id"]): c for c in preflight.get("cases", []) if str(c.get("case_id")) in flagged}
    rows = []
    for case_id in sorted(flagged):
        case = fixture.get(case_id, {})
        identity = _case_ids(case)
        pf = report_cases[case_id]
        rows.append(
            {
                "case_id": case_id,
                "source_filename": case.get("source_filename"),
                "source_checksum": "unavailable_in_frozen_fixture",
                "original_contract": {
                    "expected_pages": _expected_pages(case, pf),
                    "expected_terms": sorted(set(case.get("expected_terms") or [])),
                    "document_ids": sorted(identity["documents"]),
                    "document_version_ids": sorted(identity["versions"]),
                    "chunk_ids": sorted(identity["chunks"]),
                    "required_ingestion_identity": pf.get("required_ingestion_identity", []),
                },
                "source_scope": {
                    "source_filename": case.get("source_filename"),
                    "source_document_id": case.get("source_document_id"),
                    "document_version_id": case.get("document_version_id"),
                    "page_from": case.get("page_from"),
                    "page_to": case.get("page_to"),
                    "section_path": case.get("section_path"),
                    "retrieval_task": case.get("retrieval_task"),
                    "chunk_type": case.get("chunk_type"),
                    "expected_outcome": (case.get("expected_evidence_graph") or {}).get("expected_outcome"),
                    "expected_graph_mode": (case.get("expected_evidence_graph") or {}).get("mode"),
                    "product_model": (case.get("source_metadata") or {}).get("product_model"),
                    "version_label": (case.get("source_metadata") or {}).get("version_label"),
                    "table_row": (case.get("source_metadata") or {}).get("table_row"),
                    "table_column": (case.get("source_metadata") or {}).get("table_column"),
                },
                "current_evidence": {
                    "documents": [current_docs[d] for d in sorted(identity["documents"]) if d in current_docs],
                    "versions": [current_versions[v] for v in sorted(identity["versions"]) if v in current_versions],
                    "postgres_chunks": [current_chunks[c] for c in sorted(identity["chunks"]) if c in current_chunks],
                    "qdrant_chunks": [q_chunks[c] for c in sorted(identity["chunks"]) if c in q_chunks],
                },
                "preflight_findings": {
                    "status": pf.get("status"),
                    "warnings": pf.get("warnings", []),
                    "missing_chunks": pf.get("missing_chunks", []),
                    "missing_pages": pf.get("missing_pages", []),
                    "chunk_contract_failures": pf.get("chunk_contract_failures", []),
                },
                "review_status": "unresolved_requires_source_or_snapshot_review",
            }
        )
    return {
        "schema": "preflight-side-by-side-reconciliation-v1",
        "corpus_id": audit.get("corpus_id"),
        "source_report_run_id": report.get("run_id"),
        "audit_schema": audit.get("schema"),
        "fixture_immutable": True,
        "thresholds_immutable": True,
        "source_checksums_available": False,
        "case_count": len(rows),
        "cases": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"refusing to overwrite immutable candidate: {args.output}")
    report = json.loads(args.report.read_text(encoding="utf-8"))
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    cases = []
    for line in args.dataset.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            cases.append(record.get("case") if isinstance(record.get("case"), dict) else record)
    result = build_candidate(report, cases, audit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"schema": result["schema"], "case_count": result["case_count"], "source_checksums_available": False}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
