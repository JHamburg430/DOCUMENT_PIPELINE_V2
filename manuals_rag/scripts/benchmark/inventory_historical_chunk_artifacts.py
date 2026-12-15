#!/usr/bin/env python3
"""Inventory historical persisted chunk evidence without emitting chunk text."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def _sha(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _walk_result_rows(payload: Any):
    if not isinstance(payload, dict):
        return
    case = payload.get("case") if isinstance(payload.get("case"), dict) else payload
    for result in payload.get("top_results") or []:
        if isinstance(result, dict):
            yield case, result


def inventory(root: Path, missing_ids: set[str]) -> dict[str, Any]:
    references: dict[str, list[dict[str, Any]]] = {chunk_id: [] for chunk_id in sorted(missing_ids)}
    for path in sorted(root.rglob("retrieval_eval_results_*.jsonl")):
        with path.open(encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                if not line.strip() or not any(chunk_id in line for chunk_id in missing_ids):
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                for case, result in _walk_result_rows(payload):
                    chunk_id = str(result.get("chunk_id") or "")
                    if chunk_id not in references:
                        continue
                    metadata = result.get("metadata") if isinstance(result.get("metadata"), dict) else {}
                    content = result.get("content")
                    references[chunk_id].append({
                        "evidence_kind": "retrieved_chunk_result",
                        "artifact": str(path),
                        "case_id": case.get("case_id"),
                        "source_document_id": result.get("source_document_id"),
                        "document_version_id": result.get("document_version_id"),
                        "pages": result.get("pages"),
                        "section_path": result.get("section_path"),
                        "ingest_run_id": metadata.get("ingest_run_id"),
                        "product_model": metadata.get("product_model"),
                        "product_family": metadata.get("product_family"),
                        "node_type": metadata.get("node_type"),
                        "table_row": metadata.get("table_row"),
                        "table_column": metadata.get("table_column"),
                        "metadata_section_path": metadata.get("section_path"),
                        "content_present": isinstance(content, str) and bool(content),
                        "content_chars": len(content) if isinstance(content, str) else 0,
                        "content_sha256": hashlib.sha256(content.encode()).hexdigest() if isinstance(content, str) else None,
                        "metadata_sha256": _sha(metadata) if metadata else None,
                        "metadata_keys": sorted(metadata),
                    })
    for path in sorted(root.rglob("retrieval_eval_dataset_*.jsonl")):
        with path.open(encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                if not line.strip() or not any(chunk_id in line for chunk_id in missing_ids):
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                case = payload.get("case") if isinstance(payload.get("case"), dict) else payload
                if not isinstance(case, dict):
                    continue
                candidates = [str(case.get("source_chunk_id") or "")]
                candidates.extend(str(value) for value in case.get("expected_source_chunk_ids") or [])
                metadata = case.get("source_metadata") if isinstance(case.get("source_metadata"), dict) else {}
                for chunk_id in set(candidates) & missing_ids:
                    snippet = case.get("expected_snippet")
                    references[chunk_id].append({
                        "evidence_kind": "frozen_dataset_contract",
                        "artifact": str(path),
                        "case_id": case.get("case_id"),
                        "source_document_id": case.get("source_document_id"),
                        "document_version_id": case.get("document_version_id"),
                        "pages": [case.get("page_from"), case.get("page_to")],
                        "section_path": case.get("section_path"),
                        "ingest_run_id": metadata.get("ingest_run_id"),
                        "product_model": metadata.get("product_model"),
                        "product_family": metadata.get("product_family"),
                        "node_type": metadata.get("node_type"),
                        "table_row": metadata.get("table_row"),
                        "table_column": metadata.get("table_column"),
                        "metadata_section_path": metadata.get("section_path"),
                        "expected_snippet_present": isinstance(snippet, str) and bool(snippet),
                        "expected_snippet_chars": len(snippet) if isinstance(snippet, str) else 0,
                        "expected_snippet_sha256": hashlib.sha256(snippet.encode()).hexdigest() if isinstance(snippet, str) else None,
                        "metadata_sha256": _sha(metadata) if metadata else None,
                        "metadata_keys": sorted(metadata),
                    })
    unique: dict[str, list[dict[str, Any]]] = {}
    for chunk_id, rows in references.items():
        seen: set[tuple[str, str | None, str | None]] = set()
        unique[chunk_id] = []
        for row in rows:
            key = (str(row.get("artifact")), row.get("content_sha256"), row.get("metadata_sha256"))
            if key not in seen:
                seen.add(key)
                unique[chunk_id].append(row)
    for rows in unique.values():
        identities = {
            (
                row.get("source_document_id"),
                row.get("document_version_id"),
                row.get("ingest_run_id"),
                tuple(row.get("pages") or []),
            )
            for row in rows
        }
        for row in rows:
            row["identity_variant_count"] = len(identities)
    return {
        "schema": "historical-chunk-artifact-inventory-v1",
        "source_text_emitted": False,
        "chunk_count": len(missing_ids),
        "chunks_with_historical_content": sum(any(row.get("content_present") for row in rows) for rows in unique.values()),
        "chunks_with_single_identity_variant": sum(
            bool(rows) and rows[0].get("identity_variant_count") == 1 for rows in unique.values()
        ),
        "chunks_with_historical_references": sum(bool(rows) for rows in unique.values()),
        "chunks": unique,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", type=Path, required=True)
    parser.add_argument("--identity-audit", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"refusing to overwrite immutable inventory: {args.output}")
    scope = json.loads(args.scope.read_text())
    audit = json.loads(args.identity_audit.read_text())
    present = {str(row["id"]) for row in audit.get("postgres", {}).get("chunks", [])}
    present.update(str(row["point_id"]) for row in audit.get("qdrant", {}).get("chunk_points", []))
    missing = set(str(value) for value in scope.get("chunk_ids", [])) - present
    result = inventory(args.root, missing)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("schema", "chunk_count", "chunks_with_historical_references", "chunks_with_historical_content")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
