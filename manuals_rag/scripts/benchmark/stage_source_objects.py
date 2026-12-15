#!/usr/bin/env python3
"""Stage recorded source PDFs into a new local replay directory.

The database read is read-only and the object-store operation is a streamed
read.  Files and receipts are content-addressed and created atomically; this
script never writes back to MinIO or the active corpus.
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


def _write_exclusive(path: Path, payload: dict[str, Any]) -> None:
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


def _load_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("offline_only") is not True or manifest.get("source_fetch") is not False:
        raise ValueError("manifest is not the frozen replay manifest")
    if not manifest.get("documents"):
        raise ValueError("manifest has no documents")
    return manifest


def _load_source_rows(document_ids: list[str], corpus_id: str, timeout_ms: int) -> list[dict[str, Any]]:
    with psycopg.connect(settings.postgres_dsn, row_factory=psycopg.rows.dict_row) as conn:
        with conn.transaction():
            conn.execute("SET TRANSACTION READ ONLY")
            conn.execute("SELECT set_config('statement_timeout', %s, true)", (f"{timeout_ms}ms",))
            rows = conn.execute(
                """
                select sd.id::text, sd.corpus_id, sd.source_filename, sd.storage_uri,
                       sd.sha256, sd.file_size_bytes, sd.current_version_id::text
                from source_documents sd
                where sd.corpus_id = %s and sd.id = any(%s::uuid[])
                order by sd.id
                """,
                (corpus_id, document_ids),
            ).fetchall()
    return [dict(row) for row in rows]


def _safe_object_name(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or parsed.netloc != settings.minio_bucket_originals:
        raise ValueError("recorded source URI is outside the originals bucket")
    object_name = parsed.path.lstrip("/")
    if not re.fullmatch(r"[^/]+/.+", object_name):
        raise ValueError("recorded source URI is outside the tenant object scope")
    return parsed.netloc, object_name


def stage(manifest_path: Path, output_dir: Path, *, corpus_id: str, timeout_ms: int, max_aggregate_bytes: int) -> dict[str, Any]:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to reuse non-empty staging directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    manifest = _load_manifest(manifest_path)
    document_ids = sorted({str(row["source_document_id"]) for row in manifest["documents"]})
    rows = _load_source_rows(document_ids, corpus_id, timeout_ms)
    by_id = {str(row["id"]): row for row in rows}
    declared_total = sum(int(by_id[doc_id]["file_size_bytes"] or 0) for doc_id in document_ids if doc_id in by_id)
    if declared_total <= 0 or declared_total > max_aggregate_bytes:
        raise ValueError(f"declared aggregate source size is outside bound: {declared_total}")
    # Keep the offline validation surface importable without the service's
    # MinIO client installed; only the admitted staging path needs it.
    from manuals_rag_common.storage import ObjectStore

    store = ObjectStore()
    receipts: list[dict[str, Any]] = []
    for document in manifest["documents"]:
        doc_id = str(document["source_document_id"])
        row = by_id.get(doc_id)
        if row is None:
            raise ValueError(f"manifest document is absent from read-only source inventory: {doc_id}")
        bucket, object_name = _safe_object_name(str(row["storage_uri"] or ""))
        stat = store.client.stat_object(bucket, object_name)
        expected_size = int(row["file_size_bytes"] or -1)
        if int(stat.size) != expected_size:
            raise ValueError(f"recorded/stat size mismatch for {doc_id}")
        temporary = output_dir / f".{doc_id}.partial"
        if temporary.exists():
            raise FileExistsError(f"refusing to reuse unverified partial: {temporary}")
        response = store.client.get_object(bucket, object_name)
        digest = hashlib.sha256()
        size = 0
        try:
            fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb", closefd=False) as handle:
                while True:
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    size += len(block)
                    if size > expected_size or size > max_aggregate_bytes:
                        raise ValueError(f"source exceeded bounded size for {doc_id}")
                    digest.update(block)
                    handle.write(block)
                handle.flush()
                os.fsync(handle.fileno())
            os.close(fd)
        finally:
            response.close()
            response.release_conn()
        actual_hash = digest.hexdigest()
        if size != expected_size or actual_hash != str(row["sha256"]):
            raise ValueError(f"recorded source identity mismatch for {doc_id}")
        final_path = output_dir / f"{actual_hash}.pdf"
        if final_path.exists():
            raise FileExistsError(f"refusing to overwrite existing staged source: {final_path}")
        os.replace(temporary, final_path)
        receipt = {
            "schema": "staged-source-object-receipt-v1",
            "source_document_id": doc_id,
            "document_version_id": document["document_version_id"],
            "source_filename": document["source_filename"],
            "recorded_sha256": str(row["sha256"]),
            "actual_sha256": actual_hash,
            "recorded_size_bytes": expected_size,
            "actual_size_bytes": size,
            "staged_relative_path": final_path.name,
            "storage_identity": f"s3://{bucket}/{object_name.split('?', 1)[0].split('#', 1)[0]}",
        }
        receipt_path = output_dir / f"{actual_hash}.receipt.json"
        _write_exclusive(receipt_path, receipt)
        receipts.append(receipt)
    summary = {
        "schema": "staged-source-object-summary-v1",
        "manifest": str(manifest_path),
        "corpus_id": corpus_id,
        "documents": len(receipts),
        "declared_total_bytes": declared_total,
        "max_aggregate_bytes": max_aggregate_bytes,
        "credentials_emitted": False,
        "presigned_urls_emitted": False,
        "receipts": receipts,
    }
    _write_exclusive(output_dir / "summary.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--corpus-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--statement-timeout-ms", type=int, default=30_000)
    parser.add_argument("--max-aggregate-bytes", type=int, default=2 * 1024 * 1024 * 1024)
    args = parser.parse_args()
    result = stage(args.manifest, args.output_dir, corpus_id=args.corpus_id, timeout_ms=args.statement_timeout_ms, max_aggregate_bytes=args.max_aggregate_bytes)
    print(json.dumps({"documents": result["documents"], "declared_total_bytes": result["declared_total_bytes"], "output_dir": str(args.output_dir)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
