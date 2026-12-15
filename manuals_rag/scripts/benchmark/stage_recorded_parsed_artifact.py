#!/usr/bin/env python3
"""Stage one recorded parsed artifact for bounded provenance comparison.

The artifact URI is read from the authoritative document_versions row. The
object is streamed into a new immutable directory, hash-checked, and never
written back to the object store or active corpus.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlparse

import psycopg
import psycopg.rows

from manuals_rag_common.config import settings


def _write_exclusive(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", closefd=False) as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, default=str)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        os.close(fd)


def _version(version_id: str, timeout_ms: int) -> dict:
    with psycopg.connect(settings.postgres_dsn, row_factory=psycopg.rows.dict_row) as conn:
        with conn.transaction():
            conn.execute("SET TRANSACTION READ ONLY")
            conn.execute("SELECT set_config('statement_timeout', %s, true)", (f"{timeout_ms}ms",))
            row = conn.execute(
                """
                select id::text, source_document_id::text, version_label, status,
                       parse_profile, page_count, docling_artifact_uri,
                       (select count(*) from logical_nodes ln where ln.document_version_id = document_versions.id) as logical_node_count,
                       (select count(*) from retrieval_chunks rc where rc.document_version_id = document_versions.id) as retrieval_chunk_count
                from document_versions where id = %s::uuid
                """,
                (version_id,),
            ).fetchone()
    if row is None:
        raise ValueError(f"document version not found: {version_id}")
    return dict(row)


def stage(version_id: str, output_dir: Path, *, timeout_ms: int, max_bytes: int) -> dict:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to reuse non-empty staging directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    version = _version(version_id, timeout_ms)
    uri = str(version.get("docling_artifact_uri") or "")
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path:
        raise ValueError("recorded parsed artifact URI is invalid")
    from manuals_rag_common.storage import ObjectStore

    store = ObjectStore()
    bucket, object_name = parsed.netloc, parsed.path.lstrip("/")
    stat = store.client.stat_object(bucket, object_name)
    if int(stat.size) > max_bytes:
        raise ValueError("recorded parsed artifact exceeds bound")
    partial = output_dir / ".artifact.partial"
    response = store.client.get_object(bucket, object_name)
    digest = hashlib.sha256()
    size = 0
    try:
        fd = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb", closefd=False) as handle:
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                size += len(block)
                if size > max_bytes:
                    raise ValueError("parsed artifact exceeded bound")
                digest.update(block)
                handle.write(block)
            handle.flush()
            os.fsync(handle.fileno())
        os.close(fd)
    finally:
        response.close()
        response.release_conn()
    actual_sha = digest.hexdigest()
    if size != int(stat.size):
        raise ValueError("parsed artifact stream/stat size mismatch")
    final = output_dir / f"{actual_sha}.json"
    os.replace(partial, final)
    receipt = {
        "schema": "staged-recorded-parsed-artifact-receipt-v1",
        "document_version_id": version["id"],
        "source_document_id": version["source_document_id"],
        "status": version["status"],
        "parse_profile": version["parse_profile"],
        "page_count": version["page_count"],
        "logical_node_count": version["logical_node_count"],
        "retrieval_chunk_count": version["retrieval_chunk_count"],
        "recorded_artifact_uri": f"s3://{bucket}/{object_name}",
        "object_size_bytes": int(stat.size),
        "actual_size_bytes": size,
        "actual_sha256": actual_sha,
        "staged_relative_path": final.name,
        "source_content_emitted": False,
        "credentials_emitted": False,
    }
    _write_exclusive(output_dir / "receipt.json", receipt)
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--document-version-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--statement-timeout-ms", type=int, default=30_000)
    parser.add_argument("--max-bytes", type=int, default=512 * 1024 * 1024)
    args = parser.parse_args()
    result = stage(args.document_version_id, args.output_dir, timeout_ms=args.statement_timeout_ms, max_bytes=args.max_bytes)
    print(json.dumps({k: result[k] for k in ("document_version_id", "actual_sha256", "actual_size_bytes", "staged_relative_path")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
