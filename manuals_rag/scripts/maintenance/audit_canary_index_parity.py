"""Read-only exact parity audit for one persisted retrieval version.

The report contains identifiers, counts, hashes, and bounded mismatch samples;
it never writes to Postgres/Qdrant and never emits chunk text or vectors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from manuals_rag_common.db import fetch_all
from manuals_rag_common.config import settings
from manuals_rag_retrieval.qdrant_store import collection_name
from qdrant_client import QdrantClient


VERSION_ID = "58505267-e810-4b91-9e17-5bd2c11c1d9e"
DOCUMENT_ID = "e1f12274-afff-458c-a656-f45f5c8a55d2"
CORPUS_ID = "rag_canary_ljs8000_20261022"
TENANT_ID = "local-tenant"


def _sha(value: Any) -> str:
    return hashlib.sha256(str(value or "").encode("utf-8")).hexdigest()


def _canonical(version_id: str, document_id: str) -> dict[str, dict[str, Any]]:
    rows = fetch_all(
        """
        select id, source_document_id, document_version_id, page_from, page_to,
               is_active, content, metadata_json
        from retrieval_chunks
        where document_version_id = %s and source_document_id = %s
        order by id
        """,
        (version_id, document_id),
    )
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        metadata = dict(row.get("metadata_json") or {})
        chunk_id = str(row["id"])
        result[chunk_id] = {
            "content_sha256": _sha(row.get("content")),
            "document_version_id": str(row.get("document_version_id") or ""),
            "source_document_id": str(row.get("source_document_id") or ""),
            "page_from": row.get("page_from"),
            "page_to": row.get("page_to"),
            "is_active": bool(row.get("is_active")),
            "tenant_id": str(metadata.get("tenant_id") or ""),
            "corpus_id": str(metadata.get("corpus_id") or ""),
        }
    return result


def _qdrant(
    *,
    corpus_id: str,
    page_size: int,
    version_id: str,
    document_id: str,
    tenant_id: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, int], list[str]]:
    client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None, timeout=120)
    collection = collection_name(corpus_id)
    points: dict[str, dict[str, Any]] = {}
    scope_counts = {"in_scope": 0, "out_of_scope": 0, "version_document_scope": 0}
    mismatch_ids: list[str] = []
    offset: Any = None
    pages = 0
    while True:
        batch, offset = client.scroll(
            collection_name=collection,
            limit=page_size,
            offset=offset,
            with_payload=[
                "chunk_id", "document_version_id", "source_document_id", "page_from",
                "page_to", "is_active", "tenant_id", "corpus_id", "content",
            ],
            with_vectors=False,
        )
        pages += 1
        for point in batch:
            payload = dict(point.payload or {})
            chunk_id = str(payload.get("chunk_id") or point.id)
            row = {
                "content_sha256": _sha(payload.get("content")),
                "document_version_id": str(payload.get("document_version_id") or ""),
                "source_document_id": str(payload.get("source_document_id") or ""),
                "page_from": payload.get("page_from"),
                "page_to": payload.get("page_to"),
                "is_active": bool(payload.get("is_active")),
                "tenant_id": str(payload.get("tenant_id") or ""),
                "corpus_id": str(payload.get("corpus_id") or ""),
            }
            points[chunk_id] = row
            is_scope = (
                row["tenant_id"] == tenant_id
                and row["source_document_id"] == document_id
                and row["document_version_id"] == version_id
                and row["corpus_id"] == corpus_id
            )
            if is_scope:
                scope_counts["in_scope"] += 1
            else:
                scope_counts["out_of_scope"] += 1
            if row["source_document_id"] == document_id and row["document_version_id"] == version_id:
                scope_counts["version_document_scope"] += 1
        if offset is None:
            break
    scope_counts["total_points"] = len(points)
    scope_counts["pages_scrolled"] = pages
    return points, scope_counts, mismatch_ids


def audit(*, version_id: str, document_id: str, corpus_id: str, tenant_id: str, page_size: int) -> dict[str, Any]:
    canonical = _canonical(version_id, document_id)
    qdrant, counts, _ = _qdrant(
        corpus_id=corpus_id,
        page_size=page_size,
        version_id=version_id,
        document_id=document_id,
        tenant_id=tenant_id,
    )
    current_ids = set(canonical)
    indexed_ids = set(qdrant)
    missing = sorted(current_ids - indexed_ids)
    extra = sorted(indexed_ids - current_ids)
    mismatches: dict[str, list[str]] = {}
    for chunk_id in sorted(current_ids & indexed_ids):
        fields = [
            field for field in (
                "content_sha256", "document_version_id", "source_document_id",
                "page_from", "page_to", "is_active", "tenant_id", "corpus_id",
            ) if canonical[chunk_id][field] != qdrant[chunk_id][field]
        ]
        if fields:
            mismatches[chunk_id] = fields
    obsolete = [
        chunk_id for chunk_id in extra
        if qdrant[chunk_id]["tenant_id"] == tenant_id
        and qdrant[chunk_id]["source_document_id"] == document_id
        and qdrant[chunk_id]["document_version_id"] == version_id
        and qdrant[chunk_id]["corpus_id"] == corpus_id
    ]
    exact_match = not missing and not extra and not mismatches
    return {
        "audit": "readonly_exact_canary_index_parity_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "scope": {"tenant_id": tenant_id, "corpus_id": corpus_id, "source_document_id": document_id, "document_version_id": version_id},
        "canonical": {"chunk_count": len(canonical)},
        "qdrant": counts | {"collection": collection_name(corpus_id)},
        "parity": {
            "exact_match": exact_match,
            "missing_count": len(missing),
            "extra_count": len(extra),
            "obsolete_count": len(obsolete),
            "payload_mismatch_count": len(mismatches),
            "missing_ids": missing,
            "extra_ids": extra,
            "obsolete_ids": obsolete,
            "payload_mismatches": mismatches,
        },
        "historical_cleanup_outcome": "unknown; this read-only audit does not infer whether the prior timed-out delete was accepted",
        "writes_performed": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version-id", default=VERSION_ID)
    parser.add_argument("--document-id", default=DOCUMENT_ID)
    parser.add_argument("--corpus-id", default=CORPUS_ID)
    parser.add_argument("--tenant-id", default=TENANT_ID)
    parser.add_argument("--page-size", type=int, default=512)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.page_size <= 1000:
        parser.error("--page-size must be between 1 and 1000")
    report = audit(
        version_id=args.version_id,
        document_id=args.document_id,
        corpus_id=args.corpus_id,
        tenant_id=args.tenant_id,
        page_size=args.page_size,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "exact_match": report["parity"]["exact_match"], "counts": report["qdrant"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
