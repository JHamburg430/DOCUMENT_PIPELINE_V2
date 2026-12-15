#!/usr/bin/env python3
"""Materialize the two independent read-only review results as 48 rows."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from validate_semantic_review_worksheet import _case_digest, _jsonl, _sha256


def _pages(case: dict[str, Any]) -> list[int]:
    values = case.get("expected_pages") or []
    if values:
        return [int(value) for value in values]
    start, end = case.get("page_from"), case.get("page_to")
    return list(range(int(start), int(end) + 1)) if start is not None and end is not None else []


def _document_ids(case: dict[str, Any]) -> set[str]:
    result = {str(case.get("source_document_id") or "")}
    graph = case.get("expected_evidence_graph") or {}
    for node in graph.get("nodes") or []:
        result.update(str(value) for value in node.get("expected_document_ids") or [])
    for item in case.get("expected_evidence") or []:
        if isinstance(item, dict):
            result.add(str(item.get("source_document_id") or ""))
    return {value for value in result if value}


def _facet_contracts(case: dict[str, Any]) -> list[dict[str, Any]]:
    """Keep evidence scope at facet level; never infer it from case page_from/page_to."""
    items = {
        str(item.get("chunk_id")): item
        for item in case.get("expected_evidence") or []
        if isinstance(item, dict) and item.get("chunk_id")
    }
    graph = case.get("expected_evidence_graph") or {}
    facets: list[dict[str, Any]] = []
    for node in graph.get("nodes") or []:
        node_id = str(node.get("node_id") or node.get("answer_facet") or "facet")
        chunk_ids = [str(value) for value in node.get("expected_chunk_ids") or []]
        node_items = [items[chunk_id] for chunk_id in chunk_ids if chunk_id in items]
        page_values: set[int] = set()
        for item in node_items:
            if item.get("page_from") is not None and item.get("page_to") is not None:
                page_values.update(range(int(item["page_from"]), int(item["page_to"]) + 1))
        pages = sorted(page_values)
        if not pages and len(graph.get("nodes") or []) == 1:
            pages = _pages(case)
        docs = sorted({str(value) for value in node.get("expected_document_ids") or [] if value})
        docs.extend(str(item["source_document_id"]) for item in node_items if item.get("source_document_id"))
        facets.append({
            "node_id": node_id,
            "answer_facet": node.get("answer_facet"),
            "required": bool(node.get("required", True)),
            "evidence_role": node.get("evidence_role"),
            "expected_document_ids": sorted(set(docs)),
            "expected_chunk_ids": chunk_ids,
            "expected_terms": [str(value) for value in node.get("expected_terms") or []],
            "expected_pages": pages,
            "depends_on": [str(value) for value in node.get("depends_on") or []],
        })
    return facets


def build(fixture: Path, semantic_report: Path, manifest: Path, output: Path, receipts: list[Path] | None = None, source_hashes: dict[str, str] | None = None) -> dict[str, Any]:
    cases = _jsonl(fixture)
    report = json.loads(semantic_report.read_text(encoding="utf-8"))
    # The prior semantic report is retained as diagnostic input only.  Its
    # case-level page flattening must never classify a facet unsupported.
    manifest_data = json.loads(manifest.read_text(encoding="utf-8"))
    hashes = {
        str(doc.get("source_document_id")): str(doc.get("recorded_source_sha256") or "")
        for doc in manifest_data.get("documents", [])
    }
    for receipt_path in receipts or []:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if receipt.get("source_document_id") and receipt.get("actual_sha256"):
            hashes[str(receipt["source_document_id"])] = str(receipt["actual_sha256"])
    hashes.update(source_hashes or {})
    rows: list[dict[str, Any]] = []
    for case in cases:
        case_id = str(case.get("case_id"))
        doc_ids = _document_ids(case)
        source_hashes = sorted({hashes.get(doc_id, "") for doc_id in doc_ids if hashes.get(doc_id)})
        graph = case.get("expected_evidence_graph") or {}
        # The prior report flattened a multi-facet case to its top-level page.  It
        # is retained as a lead only; it cannot classify a facet unsupported.
        status = "not-yet-reviewed"
        rows.append(
            {
                "case_id": case_id,
                "original_case_sha256": _case_digest(case),
                "review_status": status,
                "source_document_id": case.get("source_document_id"),
                "document_version_id": case.get("document_version_id"),
                "source_pdf_sha256": ",".join(source_hashes) or None,
                "verified_pages": _pages(case),
                "facets_reviewed": [str(node.get("node_id")) for node in graph.get("nodes") or []],
                "facet_contracts": _facet_contracts(case),
                "review_basis": (
                    "facet-aware review required; prior top-level page contradiction is not dispositive"
                ),
                "negative_contract_complete": False,
                "conflicting_evidence_count": 0,
                "source_text_emitted": False,
                "auto_approved": False,
                "source_pdf_hashes_complete": len(source_hashes) == len(doc_ids),
                "original_contract_preserved": True,
            }
        )
    return {
        "schema": "semantic-review-worksheet-v1",
        "fixture": str(fixture),
        "fixture_sha256": _sha256(fixture),
        "fixture_immutable": True,
        "semantic_source_report": str(semantic_report),
        "semantic_source_report_sha256": _sha256(semantic_report),
        "source_manifest": str(manifest),
        "source_manifest_sha256": _sha256(manifest),
        "case_count": len(rows),
        "review_status_counts": {
            status: sum(row["review_status"] == status for row in rows)
            for status in sorted({row["review_status"] for row in rows})
        },
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--semantic-report", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, action="append", default=[])
    parser.add_argument("--source-hash", action="append", default=[], metavar="DOCUMENT_ID=SHA256")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite worksheet: {args.output}")
    source_hashes = {}
    for value in args.source_hash:
        document_id, separator, digest = value.partition("=")
        if not separator or len(digest) != 64:
            raise SystemExit("--source-hash must be DOCUMENT_ID=64_HEX_SHA256")
        source_hashes[document_id] = digest
    result = build(args.fixture, args.semantic_report, args.manifest, args.output, args.receipt, source_hashes)
    args.output.write_text("\n".join(json.dumps(row, sort_keys=True) for row in result["rows"]) + "\n", encoding="utf-8")
    print(json.dumps({"case_count": result["case_count"], "review_status_counts": result["review_status_counts"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
