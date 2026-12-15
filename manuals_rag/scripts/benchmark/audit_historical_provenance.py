#!/usr/bin/env python3
"""Read-only provenance audit for the nine replayed source documents.

The audit is bounded to source documents named by the replay manifest. It
reports version/run/artifact identity and counts only; it never emits source
text, vectors, credentials, or artifact JSON contents.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import psycopg
import psycopg.rows

from manuals_rag_common.config import settings
from manuals_rag_common.storage import ObjectStore


def _redact(uri: str | None) -> str | None:
    if not uri:
        return None
    parsed = urlparse(str(uri))
    if parsed.scheme != "s3":
        return "<invalid-or-non-s3-uri>"
    return f"s3://{parsed.netloc}/{parsed.path.lstrip('/')}"


def _hash_object(store: ObjectStore, uri: str, *, remaining: int) -> dict[str, Any]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path:
        return {"found": False, "error": "invalid_artifact_uri"}
    object_name = parsed.path.lstrip("/")
    stat = store.client.stat_object(parsed.netloc, object_name)
    if int(stat.size) > remaining:
        return {"found": False, "error": "artifact_aggregate_bound_exceeded", "stat_size_bytes": int(stat.size)}
    response = store.client.get_object(parsed.netloc, object_name)
    digest = hashlib.sha256()
    size = 0
    try:
        while True:
            block = response.read(1024 * 1024)
            if not block:
                break
            size += len(block)
            if size > remaining:
                return {"found": False, "error": "artifact_aggregate_bound_exceeded", "stat_size_bytes": int(stat.size)}
            digest.update(block)
    finally:
        response.close()
        response.release_conn()
    return {"found": True, "size_bytes": size, "sha256": digest.hexdigest(), "stat_size_bytes": int(stat.size), "stat_size_matches": size == int(stat.size)}


def audit(manifest_path: Path, *, corpus_id: str, timeout_ms: int, max_artifact_bytes: int) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    document_ids = sorted({str(row["source_document_id"]) for row in manifest["documents"]})
    with psycopg.connect(settings.postgres_dsn, row_factory=psycopg.rows.dict_row) as conn:
        with conn.transaction():
            conn.execute("SET TRANSACTION READ ONLY")
            conn.execute("SELECT set_config('statement_timeout', %s, true)", (f"{timeout_ms}ms",))
            versions = [dict(row) for row in conn.execute(
                """
                select dv.id::text, dv.source_document_id::text, dv.version_label,
                       dv.status, dv.page_count, dv.parse_profile, dv.docling_artifact_uri,
                       dv.ocr_used, dv.table_extraction_used, dv.ingested_at, dv.quality_score,
                       (select count(*) from logical_nodes ln where ln.document_version_id = dv.id) as logical_node_count,
                       (select count(*) from retrieval_chunks rc where rc.document_version_id = dv.id) as retrieval_chunk_count
                from document_versions dv
                where dv.source_document_id = any(%s::uuid[])
                order by dv.source_document_id, dv.ingested_at nulls first, dv.id
                """, (document_ids,)).fetchall()]
            runs = [dict(row) for row in conn.execute(
                """
                select ir.id::text, ir.source_document_id::text, ir.document_version_id::text,
                       ir.status, ir.failure_class, ir.created_at, ir.updated_at
                from ingestion_runs ir
                where ir.source_document_id = any(%s::uuid[])
                order by ir.source_document_id, ir.created_at, ir.id
                """, (document_ids,)).fetchall()]
            steps = [dict(row) for row in conn.execute(
                """
                select irs.run_id::text, irs.step_key, irs.status, irs.started_at,
                       irs.completed_at, irs.duration_ms,
                       coalesce(irs.detail_json->>'logical_nodes', irs.detail_json->>'normalized_nodes') as logical_nodes,
                       irs.detail_json->>'chunk_count' as chunk_count,
                       irs.detail_json->>'page_count' as page_count
                from ingestion_run_steps irs
                join ingestion_runs ir on ir.id = irs.run_id
                where ir.source_document_id = any(%s::uuid[])
                order by irs.run_id, irs.sequence
                """, (document_ids,)).fetchall()]
    store = ObjectStore()
    remaining = max_artifact_bytes
    artifact_results = []
    for version in versions:
        uri = version.get("docling_artifact_uri")
        identity = {"document_version_id": version["id"], "recorded_artifact": _redact(uri)}
        if uri:
            checked = _hash_object(store, str(uri), remaining=remaining)
            if checked.get("found"):
                remaining -= int(checked["size_bytes"])
            identity["object"] = checked
        else:
            identity["object"] = {"found": False, "error": "missing_artifact_uri"}
        artifact_results.append(identity)
    return {
        "schema": "bounded-historical-provenance-audit-v1",
        "corpus_id": corpus_id,
        "source_document_count": len(document_ids),
        "source_document_ids": document_ids,
        "limits": {"statement_timeout_ms": timeout_ms, "max_artifact_bytes": max_artifact_bytes, "artifact_bytes_remaining": remaining},
        "privacy": {"source_text_emitted": False, "artifact_content_emitted": False, "credentials_emitted": False, "presigned_urls_emitted": False},
        "document_versions": versions,
        "ingestion_runs": runs,
        "ingestion_steps": steps,
        "artifact_objects": artifact_results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--corpus-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--statement-timeout-ms", type=int, default=30_000)
    parser.add_argument("--max-artifact-bytes", type=int, default=512 * 1024 * 1024)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite provenance audit: {args.output}")
    result = audit(args.manifest, corpus_id=args.corpus_id, timeout_ms=args.statement_timeout_ms, max_artifact_bytes=args.max_artifact_bytes)
    args.output.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"versions": len(result["document_versions"]), "runs": len(result["ingestion_runs"]), "steps": len(result["ingestion_steps"]), "artifacts": len(result["artifact_objects"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
