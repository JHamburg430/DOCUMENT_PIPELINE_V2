from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable

from qdrant_client import QdrantClient

from manuals_rag_common.config import settings
from manuals_rag_common.db import fetch_all
from manuals_rag_retrieval.qdrant_store import (
    QdrantStore,
    bm25_collection_name,
    collection_name,
)
from manuals_rag_schemas.documents import RetrievalChunk


PLAN_SCHEMA = "manuals-rag-bm25-reconciliation-plan-v2"
ARTIFACT_SCHEMA = "manuals-rag-bm25-reconciliation-run-v1"
ProgressCallback = Callable[[str, dict[str, Any]], None]


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _identity_sha256(values: set[str]) -> str:
    return _canonical_sha256(sorted(values))


def _enum_value(value: Any) -> str:
    raw = getattr(value, "value", value)
    return str(raw or "").strip().lower()


def _collection_contract(client: QdrantClient, name: str, *, kind: str) -> dict[str, Any]:
    """Inspect the named-vector contract without creating or changing a collection."""
    exists = bool(client.collection_exists(name))
    if not exists:
        return {
            "collection_exists": False,
            "collection_status": "missing",
            "schema_valid": False,
        }
    if not hasattr(client, "get_collection"):
        return {
            "collection_exists": True,
            "collection_status": "unknown",
            "schema_valid": False,
        }

    info = client.get_collection(name)
    status = _enum_value(getattr(info, "status", "unknown")) or "unknown"
    config = getattr(info, "config", None)
    params = getattr(config, "params", None)
    vectors = getattr(params, "vectors", None)
    sparse_vectors = getattr(params, "sparse_vectors", None)
    vector_names = set(vectors) if isinstance(vectors, dict) else set()
    sparse_names = set(sparse_vectors) if isinstance(sparse_vectors, dict) else set()
    if kind == "native":
        schema_valid = "dense" in vector_names and "sparse" in sparse_names
    elif kind == "bm25":
        bm25_config = sparse_vectors.get("bm25") if isinstance(sparse_vectors, dict) else None
        modifier = _enum_value(getattr(bm25_config, "modifier", ""))
        schema_valid = not vector_names and sparse_names == {"bm25"} and modifier == "idf"
    else:  # pragma: no cover - internal programming error
        raise ValueError(f"unsupported collection contract kind: {kind}")
    return {
        "collection_exists": True,
        "collection_status": status,
        "schema_valid": bool(schema_valid),
    }


def _contract_healthy(contract: dict[str, Any]) -> bool:
    return bool(
        contract.get("collection_exists")
        and contract.get("schema_valid")
        and contract.get("collection_status") not in {"red", "missing", "unknown"}
    )


def _identity_reconciled(section: dict[str, Any], postgres: dict[str, Any]) -> bool:
    return bool(
        section.get("collection_exists")
        and section.get("schema_valid")
        and section.get("collection_status") not in {"red", "missing", "unknown"}
        and int(section.get("count") or 0) == int(postgres.get("count") or 0)
        and section.get("identity_sha256") == postgres.get("identity_sha256")
        and all(
            int(section.get(key) or 0) == 0
            for key in ("missing_count", "extra_count", "payload_mismatch_count")
        )
    )


def _validate_plan_digest(plan: dict[str, Any]) -> None:
    recorded = str(plan.get("plan_sha256") or "")
    computed = _canonical_sha256({key: value for key, value in plan.items() if key != "plan_sha256"})
    if not recorded or recorded != computed:
        raise ValueError("accepted plan content does not match its SHA")


def _current_chunk_rows(corpus_id: str, document_ids: list[str] | None = None) -> list[dict[str, Any]]:
    params: list[Any] = [corpus_id]
    document_clause = ""
    if document_ids:
        document_clause = " and sd.id = any(%s::uuid[])"
        params.append(document_ids)
    return fetch_all(
        f"""
        select rc.*
          from retrieval_chunks rc
          join source_documents sd on sd.id = rc.source_document_id
         where sd.corpus_id = %s
           and rc.is_active = true
           and rc.document_version_id = sd.current_version_id
           {document_clause}
         order by rc.id
        """,
        tuple(params),
    )


def _source_documents(corpus_id: str) -> dict[str, dict[str, Any]]:
    rows = fetch_all(
        """
        select id, current_version_id, source_filename, ingest_status
          from source_documents
         where corpus_id = %s
         order by id
        """,
        (corpus_id,),
    )
    return {str(row["id"]): row for row in rows}


def _active_ingestion_run_ids(corpus_id: str) -> list[str]:
    return [
        str(row["id"])
        for row in fetch_all(
            """
            select ir.id
              from ingestion_runs ir
              join source_documents sd on sd.id = ir.source_document_id
             where sd.corpus_id = %s and ir.status in ('queued', 'running')
             order by ir.id
            """,
            (corpus_id,),
        )
    ]


def _scroll_identities(client: QdrantClient, name: str) -> dict[str, tuple[str, str, bool | None]]:
    if not client.collection_exists(name):
        return {}
    identities: dict[str, tuple[str, str, bool | None]] = {}
    offset: Any | None = None
    while True:
        points, offset = client.scroll(
            collection_name=name,
            limit=4096,
            offset=offset,
            with_payload=["source_document_id", "document_version_id", "is_active"],
            with_vectors=False,
        )
        for point in points:
            payload = point.payload or {}
            identities[str(point.id)] = (
                str(payload.get("source_document_id") or ""),
                str(payload.get("document_version_id") or ""),
                payload.get("is_active"),
            )
        if offset is None or not points:
            break
    return identities


def build_reconciliation_plan(corpus_id: str, *, client: QdrantClient | None = None) -> dict[str, Any]:
    """Build a deterministic, read-only identity plan for one corpus."""
    rows = _current_chunk_rows(corpus_id)
    documents = _source_documents(corpus_id)
    active_run_ids = _active_ingestion_run_ids(corpus_id)
    expected = {
        str(row["id"]): (
            str(row["source_document_id"]),
            str(row["document_version_id"]),
            bool(row["is_active"]),
        )
        for row in rows
    }
    options = {"api_key": settings.qdrant_api_key} if settings.qdrant_api_key else {}
    qdrant = client or QdrantClient(url=settings.qdrant_url, timeout=120, **options)
    dense_name = collection_name(corpus_id)
    bm25_name = bm25_collection_name(corpus_id)
    dense_contract = _collection_contract(qdrant, dense_name, kind="native")
    bm25_contract = _collection_contract(qdrant, bm25_name, kind="bm25")
    dense = _scroll_identities(qdrant, dense_name)
    bm25 = _scroll_identities(qdrant, bm25_name)
    expected_ids, dense_ids, bm25_ids = set(expected), set(dense), set(bm25)
    missing = expected_ids - bm25_ids
    extra = bm25_ids - expected_ids
    mismatched = {
        point_id
        for point_id in expected_ids & bm25_ids
        if bm25[point_id] != expected[point_id]
    }
    dense_mismatched = {
        point_id
        for point_id in expected_ids & dense_ids
        if dense[point_id] != expected[point_id]
    }

    expected_by_document: Counter[str] = Counter(value[0] for value in expected.values())
    missing_by_document: Counter[str] = Counter(expected[point_id][0] for point_id in missing)
    extra_by_document: Counter[str] = Counter(bm25[point_id][0] for point_id in extra)
    mismatch_by_document: Counter[str] = Counter(expected[point_id][0] for point_id in mismatched)
    affected_ids = sorted(set(missing_by_document) | set(extra_by_document) | set(mismatch_by_document))
    affected_documents = [
        {
            "document_id": document_id,
            "current_version_id": str((documents.get(document_id) or {}).get("current_version_id") or ""),
            "source_filename": str((documents.get(document_id) or {}).get("source_filename") or ""),
            "expected_count": expected_by_document[document_id],
            "missing_count": missing_by_document[document_id],
            "extra_count": extra_by_document[document_id],
            "payload_mismatch_count": mismatch_by_document[document_id],
        }
        for document_id in affected_ids
    ]
    postgres_summary = {"count": len(expected_ids), "identity_sha256": _identity_sha256(expected_ids)}
    dense_summary = {
        **dense_contract,
        "count": len(dense_ids),
        "identity_sha256": _identity_sha256(dense_ids),
        "missing_count": len(expected_ids - dense_ids),
        "extra_count": len(dense_ids - expected_ids),
        "payload_mismatch_count": len(dense_mismatched),
    }
    bm25_summary = {
        **bm25_contract,
        "count": len(bm25_ids),
        "identity_sha256": _identity_sha256(bm25_ids),
        "missing_count": len(missing),
        "missing_sha256": _identity_sha256(missing),
        "extra_count": len(extra),
        "extra_sha256": _identity_sha256(extra),
        "payload_mismatch_count": len(mismatched),
        "payload_mismatch_sha256": _identity_sha256(mismatched),
    }
    native_sparse_reconciled = _identity_reconciled(dense_summary, postgres_summary)
    indexed_bm25_reconciled = _identity_reconciled(bm25_summary, postgres_summary)
    indexed_query_enabled = bool(
        getattr(settings, "indexed_bm25_query_enabled", getattr(settings, "indexed_bm25_enabled", False))
    )
    configured_backend = "indexed_bm25" if indexed_query_enabled else "native_sparse"
    core = {
        "schema": PLAN_SCHEMA,
        "corpus_id": corpus_id,
        "dense_collection": dense_name,
        "bm25_collection": bm25_name,
        "postgres": postgres_summary,
        "dense": dense_summary,
        "bm25": bm25_summary,
        "retrieval_policy": {
            "configured_query_backend": configured_backend,
            "configured_query_ready": indexed_bm25_reconciled if indexed_query_enabled else native_sparse_reconciled,
            "native_sparse_reconciled": native_sparse_reconciled,
            "indexed_bm25_reconciled": indexed_bm25_reconciled,
            "indexed_bm25_query_activation_ready": indexed_bm25_reconciled,
        },
        "active_ingestion_run_ids": active_run_ids,
        "affected_documents": affected_documents,
        "safe_to_apply": not (
            (expected_ids - dense_ids)
            or (dense_ids - expected_ids)
            or dense_mismatched
            or mismatched
            or active_run_ids
            or any(document_id not in documents for document_id in affected_ids)
        ) and _contract_healthy(dense_contract) and (
            not bm25_contract["collection_exists"] or _contract_healthy(bm25_contract)
        ),
    }
    return {**core, "plan_sha256": _canonical_sha256(core)}


def _artifact_payload(*, run_id: str, mode: str, status: str, plan: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {
        "schema": ARTIFACT_SCHEMA,
        "run_id": run_id,
        "mode": mode,
        "status": status,
        "generated_at": datetime.now(UTC).isoformat(),
        "plan": plan,
        "plan_sha256": plan["plan_sha256"],
        **extra,
    }


def write_dry_run_artifact(
    *, run_id: str, corpus_id: str, output: Path, progress: ProgressCallback | None = None
) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite reconciliation artifact: {output}")
    if progress:
        progress("plan_started", {"corpus_id": corpus_id})
    plan = build_reconciliation_plan(corpus_id)
    artifact = _artifact_payload(run_id=run_id, mode="dry_run", status="completed", plan=plan)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(artifact, handle, indent=2, sort_keys=True)
        handle.write("\n")
    if progress:
        progress("plan_completed", {"plan_sha256": plan["plan_sha256"]})
    return artifact


def _parsed_chunk(row: dict[str, Any]) -> RetrievalChunk:
    return RetrievalChunk.model_validate({
        **row,
        "document_version_id": str(row["document_version_id"]),
        "source_document_id": str(row["source_document_id"]),
        "logical_node_ids_json": row["logical_node_ids_json"],
        "metadata_json": row["metadata_json"],
    })


def _assert_quiescent(corpus_id: str) -> None:
    active = fetch_all(
        """
        select ir.id
          from ingestion_runs ir
          join source_documents sd on sd.id = ir.source_document_id
         where sd.corpus_id = %s and ir.status in ('queued', 'running')
         limit 1
        """,
        (corpus_id,),
    )
    if active:
        raise RuntimeError("BM25_RECONCILIATION_REQUIRES_QUIESCENT_CORPUS")


def apply_accepted_plan(
    *,
    run_id: str,
    plan_artifact: Path,
    accepted_plan_sha256: str,
    snapshot_ref: str,
    output: Path,
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Apply one immutable plan; there is intentionally no unguarded apply path."""
    if not bool(
        getattr(settings, "indexed_bm25_maintenance_enabled", getattr(settings, "indexed_bm25_enabled", False))
    ):
        raise RuntimeError("INDEXED_BM25_MAINTENANCE_ENABLED is required for apply")
    if bool(
        getattr(settings, "indexed_bm25_query_enabled", getattr(settings, "indexed_bm25_enabled", False))
    ):
        raise RuntimeError("INDEXED_BM25_QUERY_ENABLED must remain false during reconciliation")
    if not snapshot_ref.strip():
        raise ValueError("snapshot_ref is required for apply")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite reconciliation artifact: {output}")
    accepted = json.loads(plan_artifact.read_text(encoding="utf-8"))
    if accepted.get("schema") != ARTIFACT_SCHEMA or accepted.get("mode") != "dry_run" or accepted.get("status") != "completed":
        raise ValueError("accepted plan artifact must be a completed dry run")
    plan = accepted.get("plan") or {}
    if accepted_plan_sha256 != accepted.get("plan_sha256") or accepted_plan_sha256 != plan.get("plan_sha256"):
        raise ValueError("accepted plan SHA does not match the dry-run artifact")
    _validate_plan_digest(plan)
    corpus_id = str(plan.get("corpus_id") or "")
    if not corpus_id or not plan.get("safe_to_apply"):
        raise ValueError("dry-run plan is not safe to apply")
    _assert_quiescent(corpus_id)
    current = build_reconciliation_plan(corpus_id)
    if current["plan_sha256"] != accepted_plan_sha256:
        raise RuntimeError("BM25_RECONCILIATION_PLAN_DRIFT")
    affected = [str(item["document_id"]) for item in current["affected_documents"]]
    store = QdrantStore(timeout=120)
    for position, document_id in enumerate(affected, start=1):
        store.delete_bm25_document_chunks(corpus_id, source_document_id=document_id)
        if progress:
            progress("document_cleared", {"document_id": document_id, "position": position, "total": len(affected)})
    rows = _current_chunk_rows(corpus_id, affected) if affected else []
    for start in range(0, len(rows), 256):
        chunks = [_parsed_chunk(row) for row in rows[start : start + 256]]
        store.upsert_bm25_chunks(corpus_id, chunks)
        if progress:
            progress("chunks_upserted", {"completed": min(start + len(chunks), len(rows)), "total": len(rows)})
    _assert_quiescent(corpus_id)
    verified = build_reconciliation_plan(corpus_id, client=store.client)
    if not verified["retrieval_policy"]["native_sparse_reconciled"]:
        raise RuntimeError("BM25_RECONCILIATION_NATIVE_SPARSE_VERIFICATION_FAILED")
    if not verified["retrieval_policy"]["indexed_bm25_reconciled"]:
        raise RuntimeError("BM25_RECONCILIATION_IDENTITY_VERIFICATION_FAILED")
    artifact = _artifact_payload(
        run_id=run_id,
        mode="apply",
        status="completed",
        plan=verified,
        accepted_plan_sha256=accepted_plan_sha256,
        accepted_plan_artifact=str(plan_artifact),
        snapshot_ref=snapshot_ref,
        affected_document_count=len(affected),
        chunks_upserted=len(rows),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(artifact, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return artifact
