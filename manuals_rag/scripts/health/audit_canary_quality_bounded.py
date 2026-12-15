"""Bounded read-only quality audit for one completed canary.

Unlike the legacy reconciliation command, this never loads the parser artifact,
chunk text, vectors, or all Qdrant payloads into memory. Exact content parity is
reported separately by audit_canary_index_parity.py.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from manuals_rag_common.config import settings
from manuals_rag_common.db import fetch_all, fetch_one
from manuals_rag_retrieval.qdrant_store import collection_name, document_metadata_collection_name
from qdrant_client import QdrantClient


def _count(query: str, params: tuple[Any, ...]) -> int:
    row = fetch_one(query, params) or {}
    return int(row.get("count") or 0)


def audit(version_id: str, document_id: str, corpus_id: str, tenant_id: str) -> dict[str, Any]:
    identity = fetch_one(
        """
        select dv.page_count, sd.current_version_id, sd.ingest_status,
               sd.tenant_id, sd.corpus_id
        from document_versions dv join source_documents sd on sd.id=dv.source_document_id
        where dv.id=%s and sd.id=%s
        """,
        (version_id, document_id),
    ) or {}
    page_count = int(identity.get("page_count") or 0)
    base = (version_id,)
    table_count = _count("select count(*) from retrieval_chunks where document_version_id=%s and chunk_type='table_record'", base)
    checks: list[dict[str, Any]] = []
    checks.append({
        "name": "document_identity",
        "passed": str(identity.get("current_version_id")) == version_id and identity.get("ingest_status") == "indexed" and str(identity.get("tenant_id")) == tenant_id and str(identity.get("corpus_id")) == corpus_id,
        "details": {"page_count": page_count, "ingest_status": identity.get("ingest_status"), "tenant_id": identity.get("tenant_id"), "corpus_id": identity.get("corpus_id")},
    })
    table_checks = {
        "table_records": table_count,
        "header_or_column_present": _count("select count(*) from retrieval_chunks where document_version_id=%s and chunk_type='table_record' and (jsonb_array_length(coalesce(metadata_json->'table_column_headers','[]'::jsonb))>0 or nullif(metadata_json->>'table_header','') is not null)", base),
        "row_or_row_header_present": _count("select count(*) from retrieval_chunks where document_version_id=%s and chunk_type='table_record' and (jsonb_array_length(coalesce(metadata_json->'table_row_headers','[]'::jsonb))>0 or nullif(metadata_json->>'table_row','') is not null)", base),
        "cell_or_key_value_present": _count("select count(*) from retrieval_chunks where document_version_id=%s and chunk_type='table_record' and ((metadata_json->>'table_cell')::boolean is true or nullif(metadata_json->>'table_key_value','') is not null)", base),
        "units_present": _count("select count(*) from retrieval_chunks where document_version_id=%s and chunk_type='table_record' and jsonb_array_length(coalesce(metadata_json->'unit_tokens','[]'::jsonb))>0", base),
        "valid_page_range": _count("select count(*) from retrieval_chunks where document_version_id=%s and chunk_type='table_record' and page_from>=1 and page_to>=page_from and page_to<=%s", (version_id, page_count)),
        "source_provenance_present": _count("select count(*) from retrieval_chunks where document_version_id=%s and chunk_type='table_record' and jsonb_typeof(metadata_json->'source_provenance')='object' and metadata_json->'source_provenance' <> '{}'::jsonb", base),
        "page_coordinates_present": _count("select count(*) from retrieval_chunks where document_version_id=%s and chunk_type='table_record' and (metadata_json->'source_provenance'->>'physical_page_from') is not null and (metadata_json->'source_provenance'->>'physical_page_to') is not null", base),
        "semantic_table_role_present": _count("select count(*) from retrieval_chunks where document_version_id=%s and chunk_type='table_record' and (nullif(metadata_json->>'table_summary','') is not null or nullif(metadata_json->>'table_row_group','') is not null or nullif(metadata_json->>'table_header','') is not null or jsonb_array_length(coalesce(metadata_json->'table_column_headers','[]'::jsonb))>0 or nullif(metadata_json->>'table_row','') is not null or jsonb_array_length(coalesce(metadata_json->'table_row_headers','[]'::jsonb))>0 or (metadata_json->>'table_cell')::boolean is true or nullif(metadata_json->>'table_key_value','') is not null)", base),
    }
    checks.append({"name": "table_record_provenance_and_fields", "passed": all(table_checks[key] == table_count for key in ("semantic_table_role_present", "valid_page_range", "source_provenance_present", "page_coordinates_present")), "details": table_checks})

    graph_sample = fetch_one(
        """
        select metadata_json->'procedure_evidence_graph' as graph
        from document_metadata_extractions
        where source_document_id=%s and document_version_id=%s
        order by extracted_at desc limit 1
        """,
        (document_id, version_id),
    ) or {}
    graph = graph_sample.get("graph") or {}
    graph_nodes = graph.get("nodes") if isinstance(graph, dict) else []
    graph_edges = graph.get("edges") if isinstance(graph, dict) else []
    graph_node_ids = {str(node.get("id")) for node in graph_nodes or [] if node.get("id")}
    chunk_ids = {str(row["id"]) for row in fetch_all("select id from retrieval_chunks where document_version_id=%s", base)}
    evidence_nodes = [node for node in graph_nodes or [] if node.get("type") == "evidence"]
    bad_edges = [edge for edge in graph_edges or [] if str(edge.get("from")) not in graph_node_ids or str(edge.get("to")) not in graph_node_ids]
    bad_evidence = [node for node in evidence_nodes if str(node.get("chunk_id")) not in chunk_ids]
    graph_details = {"document_metadata_graph": bool(graph), "schema": graph.get("schema"), "source_grounded": graph.get("source_grounded"), "nodes": len(graph_nodes or []), "edges": len(graph_edges or []), "bad_edge_endpoints": len(bad_edges), "bad_evidence_chunk_refs": len(bad_evidence)}
    checks.append({"name": "knowledge_graph_and_citation_provenance", "passed": bool(graph) and graph.get("schema") == "procedure-evidence-graph-v1" and graph.get("source_grounded") is True and not bad_edges and not bad_evidence, "details": graph_details})

    client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None, timeout=30)
    dense_name = collection_name(corpus_id)
    metadata_name = document_metadata_collection_name(corpus_id)
    dense_exists = client.collection_exists(dense_name)
    metadata_exists = client.collection_exists(metadata_name)
    checks.append({"name": "qdrant_collections_present", "passed": dense_exists and metadata_exists, "details": {"dense": dense_exists, "document_metadata": metadata_exists}})
    return {"schema": "bounded_canary_quality_audit_v1", "generated_at": datetime.now(UTC).isoformat(), "scope": {"tenant_id": tenant_id, "corpus_id": corpus_id, "document_id": document_id, "version_id": version_id}, "checks": checks, "overall_status": "pass" if all(check["passed"] for check in checks) else "fail", "note": "Exact chunk content parity is in canary_index_parity_20261022.json; this audit intentionally excludes text, vectors, and full parser artifact loading."}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version-id", required=True)
    parser.add_argument("--document-id", required=True)
    parser.add_argument("--corpus-id", required=True)
    parser.add_argument("--tenant-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")
    report = audit(args.version_id, args.document_id, args.corpus_id, args.tenant_id)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps({"output": str(args.output), "overall_status": report["overall_status"], "checks": [(c["name"], c["passed"]) for c in report["checks"]]}))
    return 0 if report["overall_status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
