#!/usr/bin/env python3
"""Hash exact current Qdrant chunk payloads without emitting document text.

The input is a bounded, authoritative target scope produced by source-page
reconciliation. Only exact chunk IDs are retrieved. Content is hashed in
memory and discarded; the report contains identity, page bounds, content
length, and SHA-256 only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

try:
    from manuals_rag_common.config import settings
    from manuals_rag_retrieval.qdrant_store import collection_name
    from qdrant_client import QdrantClient
except ModuleNotFoundError:  # offline unit tests do not need the store client
    settings = None
    collection_name = None
    QdrantClient = None


def _hash_text(value: Any) -> tuple[str | None, int]:
    if not isinstance(value, str) or not value:
        return None, 0
    encoded = value.encode("utf-8")
    return hashlib.sha256(encoded).hexdigest(), len(encoded)


_REQUIRED_TARGET_FIELDS = ("case_id", "node_id", "chunk_id", "source_document_id", "document_version_id", "page")
_MAX_TARGETS = 1000


def _normalise_targets(scope: Any, *, corpus_id: str) -> tuple[list[dict[str, Any]], str | None]:
    """Validate a target scope before making any store call.

    The authoritative form is an object with ``corpus_id`` and ``targets``.
    A bare list remains accepted for the CLI's existing bounded callers; in
    that form the CLI argument is the declared corpus.  Every row still must
    declare its document, version, page, and chunk binding.
    """
    declared_corpus: str | None = None
    if isinstance(scope, dict):
        declared_corpus = str(scope.get("corpus_id") or "").strip() or None
        targets = scope.get("targets")
        if not isinstance(targets, list):
            raise ValueError("target scope must contain a JSON list named targets")
        if declared_corpus is None:
            raise ValueError("target scope must declare corpus_id")
        if declared_corpus != corpus_id:
            raise ValueError("target scope corpus_id does not match --corpus-id")
    elif isinstance(scope, list):
        targets = scope
    else:
        raise ValueError("targets must be a JSON list or an object with corpus_id and targets")
    if not targets:
        raise ValueError("target scope must not be empty")
    if len(targets) > _MAX_TARGETS:
        raise ValueError(f"target scope exceeds maximum of {_MAX_TARGETS} rows")

    seen_keys: set[tuple[str, str]] = set()
    for index, row in enumerate(targets):
        if not isinstance(row, dict):
            raise ValueError(f"target[{index}] must be a JSON object")
        missing = [field for field in _REQUIRED_TARGET_FIELDS if not str(row.get(field) or "").strip()]
        if missing:
            raise ValueError(f"target[{index}] missing required binding fields: {', '.join(missing)}")
        if "corpus_id" in row and str(row["corpus_id"]).strip() != corpus_id:
            raise ValueError(f"target[{index}] corpus_id does not match declared corpus")
        page = row.get("page")
        if isinstance(page, bool) or not isinstance(page, (int, str)):
            raise ValueError(f"target[{index}] page must be a positive integer")
        try:
            page_number = int(page)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"target[{index}] page must be a positive integer") from exc
        if page_number < 1 or (isinstance(page, str) and str(page_number) != page.strip()):
            raise ValueError(f"target[{index}] page must be a positive integer")
        key = (str(row["case_id"]), str(row["node_id"]))
        if key in seen_keys:
            raise ValueError(f"target[{index}] duplicates case_id/node_id binding")
        seen_keys.add(key)
    return [dict(row) for row in targets], declared_corpus


def _write_atomic_no_replace(path: Path, payload: dict[str, Any]) -> None:
    """Write once, atomically, and refuse a pre-existing destination/race."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite immutable audit: {path}")
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary_path = Path(temporary)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary_path, path)
        except FileExistsError as exc:
            raise FileExistsError(f"refusing to overwrite immutable audit: {path}") from exc
        # The report contains only nonsecret provenance, lengths, and digests.
        # It is consumed by the UI process, which may run under a different
        # account from the audit container.  Make the immutable artifact
        # readable without making its directory or inputs writable.
        os.chmod(path, 0o644)
    finally:
        temporary_path.unlink(missing_ok=True)


def audit(scope: list[dict[str, Any]] | dict[str, Any], *, corpus_id: str) -> dict[str, Any]:
    targets, declared_corpus = _normalise_targets(scope, corpus_id=corpus_id)
    ids = list(dict.fromkeys(str(row["chunk_id"]) for row in targets))
    if QdrantClient is None or settings is None or collection_name is None:
        raise RuntimeError("Qdrant runtime dependencies are required for live content audit")
    client = QdrantClient(url=settings.qdrant_url, timeout=60)
    points = client.retrieve(
        collection_name=collection_name(corpus_id),
        ids=ids,
        with_payload=True,
        with_vectors=False,
    )
    by_id = {str(point.id): point for point in points}
    rows: list[dict[str, Any]] = []
    references_by_chunk: dict[str, list[dict[str, Any]]] = {chunk_id: [] for chunk_id in ids}
    for target in targets:
        references_by_chunk[str(target["chunk_id"])].append(
            {
                "case_id": target.get("case_id"),
                "node_id": target.get("node_id"),
                "source_document_id": target.get("source_document_id"),
                "document_version_id": target.get("document_version_id"),
                "page": int(target["page"]),
            }
        )
    for chunk_id in ids:
        point = by_id.get(chunk_id)
        payload = (point.payload or {}) if point else {}
        content_hash, content_bytes = _hash_text(payload.get("content"))
        expected = references_by_chunk[chunk_id]
        mismatches: list[str] = []
        for binding in expected:
            if payload.get("source_document_id") != binding["source_document_id"]:
                mismatches.append(f"{binding['case_id']}/{binding['node_id']}: source_document_id")
            if payload.get("document_version_id") != binding["document_version_id"]:
                mismatches.append(f"{binding['case_id']}/{binding['node_id']}: document_version_id")
            try:
                page_from = int(payload.get("page_from"))
                page_to = int(payload.get("page_to"))
            except (TypeError, ValueError):
                page_from = page_to = -1
            if not page_from <= binding["page"] <= page_to:
                mismatches.append(f"{binding['case_id']}/{binding['node_id']}: page")
        row = {
            "facet_references": expected,
            "chunk_id": chunk_id,
            "source_document_id": payload.get("source_document_id"),
            "document_version_id": payload.get("document_version_id"),
            "page_from": payload.get("page_from"),
            "page_to": payload.get("page_to"),
            "is_active": payload.get("is_active"),
            "content_sha256": content_hash,
            "content_bytes": content_bytes,
            "content_present": content_hash is not None,
            "retrieved": point is not None,
            "binding_matches": point is not None and not mismatches,
            "binding_rejections": mismatches,
        }
        rows.append(row)
    return {
        "schema": "bounded-current-chunk-content-audit-v1",
        "status": "completed",
        "complete": True,
        "verified": False,
        "authoritative": False,
        "corpus_id": corpus_id,
        "declared_corpus_id": declared_corpus or corpus_id,
        "facet_reference_count": len(targets),
        "unique_chunk_id_count": len(ids),
        "retrieved_count": sum(row["retrieved"] for row in rows),
        "content_hash_count": sum(row["content_present"] for row in rows),
        "binding_match_count": sum(row["binding_matches"] for row in rows),
        "source_text_emitted": False,
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--corpus-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite immutable audit: {args.output}")
    result = audit(json.loads(args.targets.read_text(encoding="utf-8")), corpus_id=args.corpus_id)
    _write_atomic_no_replace(args.output, result)
    print(json.dumps({key: result[key] for key in ("facet_reference_count", "unique_chunk_id_count", "retrieved_count", "content_hash_count")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
