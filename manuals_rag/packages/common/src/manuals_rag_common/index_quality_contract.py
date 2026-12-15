"""Offline contracts for index parity and re-index idempotency.

The functions in this module consume JSON-like audit snapshots.  They do not
open database/vector-store clients and deliberately keep the canonical
Postgres identity set separate from derived index payloads.  This makes the
same checks safe to run in unit tests and against a later read-only export.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from typing import Any, Iterable, Mapping


@dataclass(frozen=True)
class IndexQualityIssue:
    code: str
    store: str
    identity: str
    message: str


def _get(value: Any, key: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(key, default)
    return getattr(value, key, default)


def _text(value: Any) -> str:
    return str(value or "").strip()


def _identity(value: Any) -> str:
    """Extract the stable chunk identity used by every derived index."""
    return _text(
        _get(value, "chunk_id")
        or _get(value, "retrieval_chunk_id")
        or _get(value, "point_id")
        or _get(value, "id")
    )


def _scope(value: Any) -> tuple[str, str]:
    return (
        _text(_get(value, "source_document_id") or _get(value, "document_id")),
        _text(_get(value, "document_version_id") or _get(value, "version_id")),
    )


def _active(value: Any) -> bool:
    raw = _get(value, "is_active", True)
    return raw is not False


def _fingerprint(value: Any) -> str:
    """Hash only stable identity/scope/content metadata, never vector bytes."""
    payload = {
        "id": _identity(value),
        "scope": _scope(value),
        "active": _active(value),
        "content_hash": _text(_get(value, "content_hash") or _get(value, "text_hash")),
        "metadata_hash": _text(_get(value, "metadata_hash")),
        "page_from": _get(value, "page_from"),
        "page_to": _get(value, "page_to"),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _records(values: Iterable[Any], store: str, issues: list[IndexQualityIssue]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    counts: Counter[str] = Counter()
    for position, value in enumerate(values):
        identity = _identity(value)
        if not identity:
            issues.append(IndexQualityIssue("identity_missing", store, str(position), "record has no stable chunk identity"))
            continue
        counts[identity] += 1
        if counts[identity] > 1:
            issues.append(IndexQualityIssue("identity_duplicate", store, identity, "store contains duplicate active identity"))
        result.setdefault(identity, value)
        if not _active(value):
            issues.append(IndexQualityIssue("inactive_record", store, identity, "inactive record was included in the active audit scope"))
    return result


def validate_index_parity(
    postgres: Iterable[Any],
    qdrant: Iterable[Any],
    bm25: Iterable[Any] | None = None,
    *,
    metadata: Iterable[Any] | None = None,
    graph: Iterable[Any] | None = None,
    require_bm25: bool = True,
) -> list[IndexQualityIssue]:
    """Check active identity, scope, payload and count parity across stores.

    ``postgres`` is the canonical active chunk set.  Metadata and graph rows
    may be document-level or graph-level; when supplied, each row must expose
    a chunk identity and be a subset of the canonical set.  This explicit
    contract avoids treating a document-level metadata index as a chunk index
    by accident.
    """
    issues: list[IndexQualityIssue] = []
    canonical = _records(postgres, "postgres", issues)
    derived: dict[str, dict[str, Any]] = {
        "qdrant": _records(qdrant, "qdrant", issues),
    }
    if bm25 is not None:
        derived["bm25"] = _records(bm25, "bm25", issues)
    elif require_bm25:
        issues.append(IndexQualityIssue("store_missing", "bm25", "", "BM25 snapshot is required for parity"))

    for store, records in derived.items():
        expected, actual = set(canonical), set(records)
        for identity in sorted(expected - actual):
            issues.append(IndexQualityIssue("identity_missing", store, identity, "canonical active chunk is absent from derived index"))
        for identity in sorted(actual - expected):
            issues.append(IndexQualityIssue("identity_orphaned", store, identity, "derived index contains no canonical active chunk"))
        for identity in sorted(expected & actual):
            if _scope(canonical[identity]) != _scope(records[identity]):
                issues.append(IndexQualityIssue("scope_mismatch", store, identity, "document/version scope differs from Postgres"))
            if _fingerprint(canonical[identity]) != _fingerprint(records[identity]):
                issues.append(IndexQualityIssue("payload_mismatch", store, identity, "stable provenance/content metadata differs from Postgres"))

    for store, values in (("metadata", metadata), ("graph", graph)):
        if values is None:
            continue
        records = _records(values, store, issues)
        for identity in sorted(set(records) - set(canonical)):
            issues.append(IndexQualityIssue("identity_orphaned", store, identity, "derived record references no canonical active chunk"))
        if not records:
            issues.append(IndexQualityIssue("store_empty", store, "", "supplied derived store snapshot is empty"))

    return issues


def compare_index_snapshots(first: Mapping[str, Iterable[Any]], second: Mapping[str, Iterable[Any]]) -> list[IndexQualityIssue]:
    """Prove an unchanged re-index is idempotent across supplied stores."""
    issues: list[IndexQualityIssue] = []
    stores = set(first) | set(second)
    for store in sorted(stores):
        left = _records(first.get(store, ()), store, issues)
        right = _records(second.get(store, ()), store, issues)
        for identity in sorted(set(left) - set(right)):
            issues.append(IndexQualityIssue("identity_removed", store, identity, "repeat index removed an identity"))
        for identity in sorted(set(right) - set(left)):
            issues.append(IndexQualityIssue("identity_added", store, identity, "repeat index added an identity"))
        for identity in sorted(set(left) & set(right)):
            if _fingerprint(left[identity]) != _fingerprint(right[identity]):
                issues.append(IndexQualityIssue("payload_changed", store, identity, "repeat index changed stable record metadata"))
    return issues


__all__ = ["IndexQualityIssue", "compare_index_snapshots", "validate_index_parity"]
