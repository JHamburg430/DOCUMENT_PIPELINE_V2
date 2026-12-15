#!/usr/bin/env python3
"""Plan, create, and verify tenant-aware Qdrant payload indexes."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Mapping
from time import monotonic, sleep

from qdrant_client import QdrantClient, models

from manuals_rag_retrieval.qdrant_store import (
    bm25_collection_name,
    collection_name,
    document_metadata_collection_name,
)


PLAN_SCHEMA = "manuals-rag-qdrant-payload-index-plan-v2"
ACCESS_INDEX_FIELDS = (
    "tenant_id",
    "corpus_id",
    "visibility_scope",
    "permissions_tags",
)
CHUNK_INDEX_FIELDS = ACCESS_INDEX_FIELDS + (
    # Every retrieval query applies this visibility filter.  Without an
    # index Qdrant falls back to a full scan of the chunk collection, which
    # can exceed the server's per-query timeout as the corpus grows.
    "is_active",
    "source_document_id",
    "chunk_type",
    "document_version_id",
    "version_signal",
    "keywords",
)
DOCUMENT_METADATA_INDEX_FIELDS = ACCESS_INDEX_FIELDS + (
    "is_active",
    "source_document_id",
    "document_version_id",
)
# Backwards-compatible name for callers that maintain a chunk collection.
INDEX_FIELDS = CHUNK_INDEX_FIELDS


def _collection_name(corpus_id: str) -> str:
    return collection_name(corpus_id)


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().casefold() in {"1", "true", "yes", "on"}


def indexed_bm25_query_enabled(environ: Mapping[str, str] = os.environ) -> bool:
    legacy = _as_bool(environ.get("INDEXED_BM25_ENABLED"), False)
    return _as_bool(environ.get("INDEXED_BM25_QUERY_ENABLED"), legacy)


def indexed_bm25_maintenance_enabled(
    environ: Mapping[str, str] = os.environ,
) -> bool:
    legacy = _as_bool(environ.get("INDEXED_BM25_ENABLED"), False)
    return _as_bool(environ.get("INDEXED_BM25_MAINTENANCE_ENABLED"), legacy)


def collection_specs(
    corpus_id: str,
    *,
    native_sparse_collection: str | None = None,
    include_indexed_bm25: bool = False,
) -> list[dict[str, object]]:
    dense_name = collection_name(corpus_id)
    sparse_name = (native_sparse_collection or "").strip() or dense_name
    candidates: list[tuple[str, str, tuple[str, ...]]] = [
        (dense_name, "dense", CHUNK_INDEX_FIELDS),
        (sparse_name, "native_sparse", CHUNK_INDEX_FIELDS),
        (
            document_metadata_collection_name(corpus_id),
            "document_metadata_selector",
            DOCUMENT_METADATA_INDEX_FIELDS,
        ),
    ]
    if include_indexed_bm25:
        candidates.append((bm25_collection_name(corpus_id), "indexed_bm25", CHUNK_INDEX_FIELDS))

    by_collection: dict[str, dict[str, object]] = {}
    for name, role, fields in candidates:
        spec = by_collection.setdefault(
            name,
            {
                "collection": name,
                "roles": [],
                "field_schema": "keyword",
                "required_fields": [],
            },
        )
        roles = spec["roles"]
        required_fields = spec["required_fields"]
        assert isinstance(roles, list) and isinstance(required_fields, list)
        if role not in roles:
            roles.append(role)
        for field_name in fields:
            if field_name not in required_fields:
                required_fields.append(field_name)
    return list(by_collection.values())


def _payload_schema_fields(collection_info: object) -> set[str]:
    payload_schema = getattr(collection_info, "payload_schema", None) or {}
    return {str(field_name) for field_name in payload_schema}


def ensure_indexes(
    client: QdrantClient,
    collection_name: str,
    *,
    timeout_seconds: float,
    index_fields: tuple[str, ...] = INDEX_FIELDS,
) -> dict[str, object]:
    before = _payload_schema_fields(client.get_collection(collection_name))
    created: list[str] = []
    for field_name in index_fields:
        if field_name in before:
            continue
        client.create_payload_index(
            collection_name=collection_name,
            field_name=field_name,
            field_schema=models.PayloadSchemaType.KEYWORD,
            wait=True,
        )
        created.append(field_name)

    deadline = monotonic() + timeout_seconds
    while True:
        info = client.get_collection(collection_name)
        indexed = _payload_schema_fields(info)
        missing = [field_name for field_name in index_fields if field_name not in indexed]
        status = str(getattr(info, "status", "")).casefold()
        optimizer_status = str(getattr(info, "optimizer_status", "")).casefold()
        healthy = status.endswith("green") and "error" not in optimizer_status
        if not missing and healthy:
            return {
                "collection": collection_name,
                "created": created,
                "already_present": sorted(before.intersection(index_fields)),
                "verified": list(index_fields),
                "status": status,
                "optimizer_status": optimizer_status,
            }
        if monotonic() >= deadline:
            raise TimeoutError(
                f"Qdrant index verification timed out: missing={missing}, "
                f"status={status}, optimizer_status={optimizer_status}"
            )
        sleep(1)


def plan_indexes(client: QdrantClient, specs: list[dict[str, object]]) -> list[dict[str, object]]:
    plan: list[dict[str, object]] = []
    for spec in specs:
        name = str(spec["collection"])
        required_fields = tuple(str(field) for field in spec["required_fields"])
        before = _payload_schema_fields(client.get_collection(name))
        plan.append(
            {
                **spec,
                "already_present": sorted(before.intersection(required_fields)),
                "missing": [field for field in required_fields if field not in before],
            }
        )
    return plan


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-id", required=True)
    parser.add_argument("--qdrant-url", default=os.getenv("QDRANT_URL", "http://127.0.0.1:6333"))
    parser.add_argument("--timeout-seconds", type=float, default=600.0)
    parser.add_argument(
        "--native-sparse-collection",
        default=os.getenv("QDRANT_NATIVE_SPARSE_COLLECTION") or None,
        help="Distinct native-sparse collection name; omit when sparse vectors are co-located with dense.",
    )
    parser.add_argument(
        "--include-indexed-bm25",
        action="store_true",
        help="Include the indexed-BM25 maintenance collection without enabling it for queries.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Create missing indexes. The default is an auditable read-only dry-run.",
    )
    args = parser.parse_args()
    if indexed_bm25_query_enabled():
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": "indexed BM25 query mode must remain disabled during payload-index maintenance",
                }
            ),
            file=sys.stderr,
        )
        return 1
    include_indexed_bm25 = bool(
        args.include_indexed_bm25 or indexed_bm25_maintenance_enabled()
    )
    specs = collection_specs(
        args.corpus_id,
        native_sparse_collection=args.native_sparse_collection,
        include_indexed_bm25=include_indexed_bm25,
    )
    client_options: dict[str, object] = {
        "url": args.qdrant_url,
        "timeout": args.timeout_seconds,
    }
    qdrant_api_key = os.getenv("QDRANT_API_KEY", "").strip()
    if qdrant_api_key:
        client_options["api_key"] = qdrant_api_key
    client = QdrantClient(**client_options)
    try:
        plan = plan_indexes(client, specs)
        results: list[dict[str, object]] = []
        if args.apply:
            for spec in specs:
                results.append(
                    {
                        "roles": spec["roles"],
                        **ensure_indexes(
                            client,
                            str(spec["collection"]),
                            timeout_seconds=args.timeout_seconds,
                            index_fields=tuple(str(field) for field in spec["required_fields"]),
                        ),
                    }
                )
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}), file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "schema": PLAN_SCHEMA,
                "ok": True,
                "mode": "apply" if args.apply else "dry-run",
                "corpus_id": args.corpus_id,
                "indexed_bm25_query_enabled": False,
                "indexed_bm25_maintenance_included": include_indexed_bm25,
                "changes_required": any(entry["missing"] for entry in plan),
                "collections": plan,
                "results": results,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
