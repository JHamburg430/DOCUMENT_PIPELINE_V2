#!/usr/bin/env python3
"""Reconcile one completed ingestion canary across durable stores.

This command is intentionally read-only.  It binds an ingestion run to one
document/version, verifies the persisted parser artifact, and compares the
PostgreSQL representation with the Qdrant dense/native-sparse, optional BM25,
and document-metadata representations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psycopg
from psycopg.rows import dict_row
from qdrant_client import QdrantClient, models

from manuals_rag_common.config import settings
from manuals_rag_common.storage import ObjectStore
from manuals_rag_retrieval.qdrant_store import (
    bm25_collection_name,
    collection_name,
    document_metadata_collection_name,
)


def _check(name: str, passed: bool, **details: Any) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "details": details}


def _vector_names(point: dict[str, Any]) -> set[str]:
    vectors = point.get("vector")
    return set(vectors) if isinstance(vectors, dict) else set()


def _normal_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def build_report(
    *,
    requested: dict[str, str],
    identity: dict[str, Any] | None,
    logical_nodes: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    metadata_rows: list[dict[str, Any]],
    qdrant_dense: list[dict[str, Any]],
    qdrant_metadata: list[dict[str, Any]],
    qdrant_bm25: list[dict[str, Any]] | None,
    artifact: dict[str, Any] | None,
    require_bm25: bool,
) -> dict[str, Any]:
    """Build a deterministic, JSON-serializable reconciliation report."""
    checks: list[dict[str, Any]] = []
    document_id = requested["document_id"]
    version_id = requested["version_id"]
    run_id = requested["run_id"]
    corpus_id = str((identity or {}).get("corpus_id") or "")
    page_count = int((identity or {}).get("page_count") or 0)

    identity_ok = bool(identity) and all(
        (
            str(identity.get("run_id")) == run_id,
            str(identity.get("source_document_id")) == document_id,
            str(identity.get("document_version_id")) == version_id,
            str(identity.get("current_version_id")) == version_id,
            identity.get("run_status") == "completed",
            identity.get("document_status") == "indexed",
            page_count > 0,
            bool(corpus_id),
        )
    )
    checks.append(
        _check(
            "run_document_version_identity",
            identity_ok,
            run_status=(identity or {}).get("run_status"),
            document_status=(identity or {}).get("document_status"),
            corpus_id=corpus_id,
            page_count=page_count,
        )
    )

    artifact_uri = str((identity or {}).get("docling_artifact_uri") or "")
    expected_artifact_sha = ""
    marker = "artifacts-sha256/"
    if marker in artifact_uri:
        expected_artifact_sha = artifact_uri.split(marker, 1)[1].rsplit(".json", 1)[0]
    artifact_sha = str((artifact or {}).get("sha256") or "")
    artifact_payload = (artifact or {}).get("payload")
    artifact_ok = bool(artifact_uri and artifact and (artifact or {}).get("exists"))
    artifact_ok = artifact_ok and isinstance(artifact_payload, (dict, list))
    artifact_ok = artifact_ok and bool((artifact or {}).get("size_bytes"))
    if expected_artifact_sha:
        artifact_ok = artifact_ok and artifact_sha == expected_artifact_sha
    checks.append(
        _check(
            "parser_artifact_manifest",
            artifact_ok,
            uri=artifact_uri,
            size_bytes=(artifact or {}).get("size_bytes"),
            sha256=artifact_sha or None,
            checksum_matches_uri=(artifact_sha == expected_artifact_sha) if expected_artifact_sha else None,
            top_level_keys=sorted(artifact_payload) if isinstance(artifact_payload, dict) else [],
        )
    )

    node_ids = {str(row.get("id")) for row in logical_nodes if row.get("id")}
    node_pages = {
        page
        for row in logical_nodes
        for page in range(int(row.get("page_from") or 0), int(row.get("page_to") or 0) + 1)
        if page > 0
    }
    invalid_nodes = [
        str(row.get("id"))
        for row in logical_nodes
        if str(row.get("document_version_id")) != version_id
        or int(row.get("page_from") or 0) < 1
        or int(row.get("page_to") or 0) < int(row.get("page_from") or 0)
        or int(row.get("page_to") or 0) > page_count
        or not str(row.get("text_normalized") or row.get("text_raw") or "").strip()
    ]
    duplicate_node_ids = len(node_ids) != len(logical_nodes)
    checks.append(
        _check(
            "postgres_logical_nodes",
            bool(logical_nodes) and not invalid_nodes and not duplicate_node_ids,
            count=len(logical_nodes),
            invalid_ids=invalid_nodes,
            duplicate_ids=duplicate_node_ids,
            distinct_pages=len(node_pages),
            node_types=dict(Counter(str(row.get("node_type")) for row in logical_nodes)),
        )
    )

    chunk_ids = {str(row.get("id")) for row in chunks if row.get("id")}
    invalid_chunks = [
        str(row.get("id"))
        for row in chunks
        if str(row.get("source_document_id")) != document_id
        or str(row.get("document_version_id")) != version_id
        or row.get("is_active") is not True
        or int(row.get("page_from") or 0) < 1
        or int(row.get("page_to") or 0) < int(row.get("page_from") or 0)
        or int(row.get("page_to") or 0) > page_count
        or not str(row.get("content") or "").strip()
    ]
    dangling_by_chunk = {
        str(row.get("id")): sorted(
            {str(value) for value in (row.get("logical_node_ids_json") or []) if str(value)} - node_ids
        )
        for row in chunks
        if {str(value) for value in (row.get("logical_node_ids_json") or []) if str(value)} - node_ids
    }
    unlinked = [
        str(row.get("id"))
        for row in chunks
        if not (row.get("logical_node_ids_json") or []) and not str(row.get("section_path_text") or "").strip()
    ]
    checks.append(
        _check(
            "postgres_chunks_and_node_provenance",
            bool(chunks)
            and len(chunk_ids) == len(chunks)
            and not invalid_chunks
            and not dangling_by_chunk
            and not unlinked,
            count=len(chunks),
            invalid_ids=invalid_chunks,
            dangling_references=dangling_by_chunk,
            unlinked_ids=unlinked,
            chunk_types=dict(Counter(str(row.get("chunk_type")) for row in chunks)),
        )
    )

    table_nodes = [row for row in logical_nodes if row.get("node_type") == "table"]
    table_chunks = [row for row in chunks if row.get("chunk_type") == "table_record"]
    invalid_table_nodes = [str(row.get("id")) for row in table_nodes if not row.get("table_json")]
    invalid_table_chunks = [
        str(row.get("id"))
        for row in table_chunks
        if not set(str(value) for value in (row.get("logical_node_ids_json") or [])) & node_ids
    ]
    chunk_pages = {
        page
        for row in chunks
        for page in range(int(row.get("page_from") or 0), int(row.get("page_to") or 0) + 1)
        if page > 0
    }
    checks.append(
        _check(
            "table_and_page_provenance",
            not invalid_table_nodes and not invalid_table_chunks and bool(chunk_pages),
            table_nodes=len(table_nodes),
            table_chunks=len(table_chunks),
            invalid_table_node_ids=invalid_table_nodes,
            invalid_table_chunk_ids=invalid_table_chunks,
            logical_node_pages=sorted(node_pages),
            retrieval_chunk_pages=sorted(chunk_pages),
            source_page_count=page_count,
        )
    )

    metadata_ok = len(metadata_rows) == 1
    if metadata_ok:
        metadata_ok = (
            str(metadata_rows[0].get("source_document_id")) == document_id
            and str(metadata_rows[0].get("document_version_id")) == version_id
            and bool(metadata_rows[0].get("metadata_json"))
        )
    checks.append(_check("postgres_document_metadata", metadata_ok, count=len(metadata_rows)))

    def point_failures(points: list[dict[str, Any]], *, vectors: set[str]) -> tuple[list[str], set[str]]:
        failures: list[str] = []
        ids: set[str] = set()
        for point in points:
            payload = point.get("payload") or {}
            chunk_id = str(payload.get("chunk_id") or "")
            if chunk_id:
                ids.add(chunk_id)
            if (
                not chunk_id
                or str(payload.get("source_document_id")) != document_id
                or str(payload.get("document_version_id")) != version_id
                or str(payload.get("corpus_id")) != corpus_id
                or payload.get("is_active") is not True
                or int(payload.get("page_from") or 0) < 1
                or int(payload.get("page_to") or 0) > page_count
                or not str(payload.get("content") or "").strip()
                or not vectors.issubset(_vector_names(point))
            ):
                failures.append(chunk_id or str(point.get("id")))
        return failures, ids

    dense_failures, dense_ids = point_failures(qdrant_dense, vectors={"dense", "sparse"})
    checks.append(
        _check(
            "qdrant_dense_and_native_sparse",
            not dense_failures and dense_ids == chunk_ids and len(qdrant_dense) == len(chunks),
            postgres_count=len(chunks),
            qdrant_count=len(qdrant_dense),
            missing_ids=sorted(chunk_ids - dense_ids),
            unexpected_ids=sorted(dense_ids - chunk_ids),
            invalid_point_ids=dense_failures,
        )
    )

    selector_ok = len(qdrant_metadata) == 1
    selector_payload = (qdrant_metadata[0].get("payload") or {}) if selector_ok else {}
    selector_ok = selector_ok and all(
        (
            str(selector_payload.get("source_document_id")) == document_id,
            str(selector_payload.get("document_version_id")) == version_id,
            str(selector_payload.get("corpus_id")) == corpus_id,
            {"dense", "sparse"}.issubset(_vector_names(qdrant_metadata[0])),
        )
    )
    checks.append(_check("qdrant_document_metadata", selector_ok, count=len(qdrant_metadata)))

    if qdrant_bm25 is None:
        bm25_ok = not require_bm25
        checks.append(_check("qdrant_indexed_bm25", bm25_ok, required=require_bm25, collection_exists=False))
    else:
        bm25_failures, bm25_ids = point_failures(qdrant_bm25, vectors={"bm25"})
        bm25_ok = not bm25_failures and bm25_ids == chunk_ids and len(qdrant_bm25) == len(chunks)
        checks.append(
            _check(
                "qdrant_indexed_bm25",
                bm25_ok,
                required=require_bm25,
                collection_exists=True,
                postgres_count=len(chunks),
                qdrant_count=len(qdrant_bm25),
                missing_ids=sorted(chunk_ids - bm25_ids),
                unexpected_ids=sorted(bm25_ids - chunk_ids),
                invalid_point_ids=bm25_failures,
            )
        )

    graphs = [
        (row.get("metadata_json") or {}).get("procedure_evidence_graph")
        for row in chunks
        if (row.get("metadata_json") or {}).get("procedure_evidence_graph") is not None
    ]
    distinct_graphs = {_normal_json(graph) for graph in graphs}
    graph = graphs[0] if graphs else {}
    graph_nodes = graph.get("nodes") or [] if isinstance(graph, dict) else []
    graph_edges = graph.get("edges") or [] if isinstance(graph, dict) else []
    graph_node_ids = {str(node.get("id")) for node in graph_nodes if node.get("id")}
    missing_edge_endpoints = [
        edge
        for edge in graph_edges
        if str(edge.get("from")) not in graph_node_ids or str(edge.get("to")) not in graph_node_ids
    ]
    evidence_nodes = [node for node in graph_nodes if node.get("type") == "evidence"]
    missing_evidence_chunks = sorted(
        {str(node.get("chunk_id")) for node in evidence_nodes if str(node.get("chunk_id")) not in chunk_ids}
    )
    invalid_evidence_pages = [
        str(node.get("id"))
        for node in evidence_nodes
        if not isinstance(node.get("pages"), list)
        or len(node.get("pages")) != 2
        or int(node["pages"][0] or 0) < 1
        or int(node["pages"][1] or 0) > page_count
    ]
    graph_ok = (
        len(graphs) == len(chunks)
        and len(distinct_graphs) == 1
        and graph.get("schema") == "procedure-evidence-graph-v1"
        and graph.get("source_grounded") is True
        and not missing_edge_endpoints
        and not missing_evidence_chunks
        and not invalid_evidence_pages
    )
    checks.append(
        _check(
            "procedure_evidence_graph",
            graph_ok,
            chunks_with_graph=len(graphs),
            distinct_graphs=len(distinct_graphs),
            nodes=len(graph_nodes),
            edges=len(graph_edges),
            missing_edge_endpoints=len(missing_edge_endpoints),
            missing_evidence_chunk_ids=missing_evidence_chunks,
            invalid_evidence_page_node_ids=invalid_evidence_pages,
        )
    )

    failures = [check["name"] for check in checks if not check["passed"]]
    return {
        "schema": "manuals_rag_ingestion_canary_reconciliation_v1",
        "generated_at": datetime.now(UTC).isoformat(),
        "requested": requested,
        "overall_status": "pass" if not failures else "fail",
        "checks_passed": not failures,
        "failures": failures,
        "checks": checks,
    }


def _fetch_all(connection: psycopg.Connection[Any], query: str, params: tuple[Any, ...]) -> list[dict[str, Any]]:
    with connection.cursor() as cursor:
        cursor.execute(query, params)
        return [dict(row) for row in cursor.fetchall()]


def _point_json(point: Any) -> dict[str, Any]:
    if hasattr(point, "model_dump"):
        return point.model_dump(mode="json")
    if hasattr(point, "dict"):
        return point.dict()
    raise TypeError(f"unsupported Qdrant point type: {type(point)!r}")


def _scroll(client: QdrantClient, collection: str, document_id: str) -> list[dict[str, Any]] | None:
    if not client.collection_exists(collection):
        return None
    points: list[dict[str, Any]] = []
    offset: Any | None = None
    query_filter = models.Filter(
        must=[models.FieldCondition(key="source_document_id", match=models.MatchValue(value=document_id))]
    )
    while True:
        page, offset = client.scroll(
            collection_name=collection,
            scroll_filter=query_filter,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=True,
        )
        points.extend(_point_json(point) for point in page)
        if offset is None:
            return points


def _load_artifact(uri: str) -> dict[str, Any] | None:
    if not uri.startswith("s3://"):
        return None
    try:
        bucket, object_name = uri[5:].split("/", 1)
    except ValueError:
        return {"exists": False, "error": "invalid S3 artifact URI"}
    store = ObjectStore()
    try:
        stat = store.client.stat_object(bucket, object_name)
        response = store.client.get_object(bucket, object_name)
        try:
            data = response.read()
        finally:
            response.close()
            response.release_conn()
    except Exception as exc:
        return {"exists": False, "error": str(exc)}
    try:
        payload = json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return {
            "exists": True,
            "size_bytes": int(stat.size),
            "etag": stat.etag,
            "sha256": hashlib.sha256(data).hexdigest(),
            "payload": None,
            "error": f"invalid JSON artifact: {exc}",
        }
    return {
        "exists": True,
        "size_bytes": int(stat.size),
        "etag": stat.etag,
        "sha256": hashlib.sha256(data).hexdigest(),
        "payload": payload,
    }


def collect_and_reconcile(
    *,
    run_id: str,
    document_id: str,
    version_id: str,
    postgres_dsn: str,
    qdrant_url: str,
    require_bm25: bool,
) -> dict[str, Any]:
    requested = {"run_id": run_id, "document_id": document_id, "version_id": version_id}
    with psycopg.connect(postgres_dsn, row_factory=dict_row) as connection:
        identities = _fetch_all(
            connection,
            """
            select ir.id as run_id, ir.source_document_id, ir.document_version_id,
                   ir.status as run_status, sd.current_version_id, sd.corpus_id,
                   sd.ingest_status as document_status, dv.page_count, dv.docling_artifact_uri
            from ingestion_runs ir
            join source_documents sd on sd.id = ir.source_document_id
            join document_versions dv on dv.id = ir.document_version_id
            where ir.id = %s and ir.source_document_id = %s and ir.document_version_id = %s
            """,
            (run_id, document_id, version_id),
        )
        identity = identities[0] if len(identities) == 1 else None
        logical_nodes = _fetch_all(
            connection,
            "select * from logical_nodes where document_version_id = %s order by ordinal, id",
            (version_id,),
        )
        chunks = _fetch_all(
            connection,
            "select * from retrieval_chunks where document_version_id = %s order by id",
            (version_id,),
        )
        metadata_rows = _fetch_all(
            connection,
            "select * from document_metadata_extractions where source_document_id = %s",
            (document_id,),
        )
    corpus_id = str((identity or {}).get("corpus_id") or "")
    client = QdrantClient(url=qdrant_url, api_key=settings.qdrant_api_key, timeout=60)
    dense = _scroll(client, collection_name(corpus_id), document_id) or []
    selectors = _scroll(client, document_metadata_collection_name(corpus_id), document_id) or []
    bm25 = _scroll(client, bm25_collection_name(corpus_id), document_id)
    artifact = _load_artifact(str((identity or {}).get("docling_artifact_uri") or ""))
    return build_report(
        requested=requested,
        identity=identity,
        logical_nodes=logical_nodes,
        chunks=chunks,
        metadata_rows=metadata_rows,
        qdrant_dense=dense,
        qdrant_metadata=selectors,
        qdrant_bm25=bm25,
        artifact=artifact,
        require_bm25=require_bm25,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--document-id", required=True)
    parser.add_argument("--version-id", required=True)
    parser.add_argument("--postgres-dsn", default=settings.postgres_dsn)
    parser.add_argument("--qdrant-url", default=settings.qdrant_url)
    parser.add_argument("--require-bm25", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"refusing to overwrite reconciliation artifact: {args.output}")
    report = collect_and_reconcile(
        run_id=args.run_id,
        document_id=args.document_id,
        version_id=args.version_id,
        postgres_dsn=args.postgres_dsn,
        qdrant_url=args.qdrant_url,
        require_bm25=args.require_bm25,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=str)
        handle.write("\n")
    print(json.dumps(report, indent=2, default=str))
    raise SystemExit(0 if report["checks_passed"] else 1)


if __name__ == "__main__":
    main()
