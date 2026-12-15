#!/usr/bin/env python3
"""Run a bounded, read-only identity/provenance audit for a preflight scope.

This command is intentionally separate from evaluation and ingestion. It emits
IDs, statuses, page bounds, and ingestion identity only; never document text,
vectors, prompts, credentials, or Qdrant payloads outside the allowlist.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import psycopg
import psycopg.rows
from qdrant_client import QdrantClient, models

from manuals_rag_common.config import settings
from manuals_rag_retrieval.qdrant_store import collection_name


QDRANT_PROVENANCE_FIELDS = frozenset(
    {
        "chunk_id",
        "source_document_id",
        "document_version_id",
        "ingest_run_id",
        "ingestion_run_id",
        "ingestion_id",
        "corpus_revision",
        "page_from",
        "page_to",
        "page_numbers",
        "is_active",
    }
)
POSTGRES_ROW_CAP = 512
QDRANT_POINT_CAP = 512


class AuditInputError(ValueError):
    """The immutable scope is malformed or exceeds the bounded contract."""


def _nonempty_strings(value: Any, field: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) and item.strip() for item in value):
        raise AuditInputError(f"scope.{field} must be a list of non-empty strings")
    return sorted(set(value))


def validate_scope(scope: Mapping[str, Any], corpus_id: str) -> dict[str, Any]:
    if scope.get("schema") != "bounded-preflight-identity-audit-v1":
        raise AuditInputError("unsupported scope schema")
    if scope.get("corpus_id") != corpus_id:
        raise AuditInputError("scope corpus_id does not match --corpus-id")
    normalized = dict(scope)
    for field in ("case_ids", "document_ids", "document_version_ids", "chunk_ids", "required_ingestion_ids"):
        normalized[field] = _nonempty_strings(scope.get(field), field)
    if not normalized["case_ids"]:
        raise AuditInputError("scope.case_ids must not be empty")
    if len(normalized["case_ids"]) > 48:
        raise AuditInputError("scope.case_ids exceeds the frozen 48-case bound")
    if len(normalized["document_ids"]) > POSTGRES_ROW_CAP:
        raise AuditInputError("scope.document_ids exceeds the bounded audit cap")
    if len(normalized["chunk_ids"]) > QDRANT_POINT_CAP:
        raise AuditInputError("scope.chunk_ids exceeds the bounded audit cap")
    return normalized


def sanitize_qdrant_payload(payload: Mapping[str, Any], *, point_id: str) -> dict[str, Any]:
    """Keep only provenance fields, with no free-form content."""
    result = {"point_id": str(point_id)}
    for field in QDRANT_PROVENANCE_FIELDS:
        if field in payload:
            result[field] = payload[field]
    return result


def _bounded_params(values: list[str], cap: int) -> list[str]:
    return values[:cap]


def _postgres_audit(scope: Mapping[str, Any], *, timeout_ms: int, row_cap: int) -> dict[str, Any]:
    document_ids = _bounded_params(list(scope["document_ids"]), row_cap)
    version_ids = _bounded_params(list(scope["document_version_ids"]), row_cap)
    chunk_ids = _bounded_params(list(scope["chunk_ids"]), row_cap)
    ingest_ids = _bounded_params(list(scope["required_ingestion_ids"]), row_cap)
    with psycopg.connect(settings.postgres_dsn, row_factory=psycopg.rows.dict_row) as conn:
        with conn.transaction():
            conn.execute("SET TRANSACTION READ ONLY")
            conn.execute("SELECT set_config('statement_timeout', %s, true)", (f"{timeout_ms}ms",))
            documents = conn.execute(
                """
                select id::text, corpus_id, current_version_id::text
                from source_documents
                where corpus_id = %s and (id = any(%s::uuid[]) or current_version_id = any(%s::uuid[]))
                limit %s
                """,
                (scope["corpus_id"], document_ids, version_ids, row_cap),
            ).fetchall()
            versions = conn.execute(
                """
                select dv.id::text, dv.source_document_id::text, dv.version_label,
                       dv.status, dv.ingested_at, dv.page_count
                from document_versions dv
                join source_documents sd on sd.id = dv.source_document_id
                where sd.corpus_id = %s
                  and dv.id = any(%s::uuid[])
                limit %s
                """,
                (scope["corpus_id"], version_ids, row_cap),
            ).fetchall()
            ingestion_runs = conn.execute(
                """
                select ir.id::text, ir.source_document_id::text, ir.document_version_id::text,
                       ir.status, ir.updated_at
                from ingestion_runs ir
                join source_documents sd on sd.id = ir.source_document_id
                where sd.corpus_id = %s
                  and (ir.id = any(%s::uuid[]) or ir.document_version_id = any(%s::uuid[]))
                limit %s
                """,
                (scope["corpus_id"], ingest_ids, version_ids, row_cap),
            ).fetchall()
            chunks = conn.execute(
                """
                select rc.id::text, rc.source_document_id::text, rc.document_version_id::text,
                       rc.page_from, rc.page_to, rc.is_active
                from retrieval_chunks rc
                join source_documents sd on sd.id = rc.source_document_id
                where sd.corpus_id = %s
                  and rc.id = any(%s::text[])
                limit %s
                """,
                (scope["corpus_id"], chunk_ids, min(row_cap, len(chunk_ids))),
            ).fetchall()
    return {
        "documents": [dict(row) for row in documents],
        "versions": [dict(row) for row in versions],
        "ingestion_runs": [dict(row) for row in ingestion_runs],
        "chunks": [dict(row) for row in chunks],
    }


def _qdrant_audit(scope: Mapping[str, Any], *, point_cap: int) -> dict[str, Any]:
    client = QdrantClient(url=settings.qdrant_url, timeout=60)
    collection = collection_name(str(scope["corpus_id"]))
    points: list[dict[str, Any]] = []
    chunk_ids = list(scope["chunk_ids"])[:point_cap]
    if chunk_ids:
        for point in client.retrieve(
            collection_name=collection,
            ids=chunk_ids,
            with_payload=list(QDRANT_PROVENANCE_FIELDS),
            with_vectors=False,
        ):
            points.append(sanitize_qdrant_payload(point.payload or {}, point_id=str(point.id)))
    sampled_documents: list[dict[str, Any]] = []
    for document_id in list(scope["document_ids"]):
        if len(sampled_documents) >= point_cap:
            break
        batch, _ = client.scroll(
            collection_name=collection,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="source_document_id",
                        match=models.MatchValue(value=document_id),
                    ),
                    models.FieldCondition(key="is_active", match=models.MatchValue(value=True)),
                ]
            ),
            limit=1,
            with_payload=list(QDRANT_PROVENANCE_FIELDS),
            with_vectors=False,
        )
        sampled_documents.extend(
            sanitize_qdrant_payload(point.payload or {}, point_id=str(point.id)) for point in batch
        )
    return {"collection": collection, "chunk_points": points, "document_samples": sampled_documents}


def audit(scope: Mapping[str, Any], *, corpus_id: str, timeout_ms: int, row_cap: int, point_cap: int) -> dict[str, Any]:
    normalized = validate_scope(scope, corpus_id)
    return {
        "schema": "bounded-preflight-identity-audit-result-v1",
        "corpus_id": corpus_id,
        "source_report_run_id": normalized.get("source_report_run_id", ""),
        "scope_counts": {
            "cases": len(normalized["case_ids"]),
            "documents": len(normalized["document_ids"]),
            "versions": len(normalized["document_version_ids"]),
            "chunks": len(normalized["chunk_ids"]),
            "required_ingestion_ids": len(normalized["required_ingestion_ids"]),
        },
        "limits": {"statement_timeout_ms": timeout_ms, "postgres_rows": row_cap, "qdrant_points": point_cap},
        "postgres": _postgres_audit(normalized, timeout_ms=timeout_ms, row_cap=row_cap),
        "qdrant": _qdrant_audit(normalized, point_cap=point_cap),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", type=Path, required=True)
    parser.add_argument("--corpus-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--statement-timeout-ms", type=int, default=30_000)
    parser.add_argument("--postgres-row-cap", type=int, default=POSTGRES_ROW_CAP)
    parser.add_argument("--qdrant-point-cap", type=int, default=QDRANT_POINT_CAP)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"refusing to overwrite immutable audit: {args.output}")
    if not 1 <= args.statement_timeout_ms <= 120_000:
        parser.error("--statement-timeout-ms must be between 1 and 120000")
    if not 1 <= args.postgres_row_cap <= POSTGRES_ROW_CAP:
        parser.error(f"--postgres-row-cap must be between 1 and {POSTGRES_ROW_CAP}")
    if not 1 <= args.qdrant_point_cap <= QDRANT_POINT_CAP:
        parser.error(f"--qdrant-point-cap must be between 1 and {QDRANT_POINT_CAP}")
    scope = json.loads(args.scope.read_text(encoding="utf-8"))
    result = audit(
        scope,
        corpus_id=args.corpus_id,
        timeout_ms=args.statement_timeout_ms,
        row_cap=args.postgres_row_cap,
        point_cap=args.qdrant_point_cap,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"schema": result["schema"], "corpus_id": args.corpus_id, "scope_counts": result["scope_counts"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
