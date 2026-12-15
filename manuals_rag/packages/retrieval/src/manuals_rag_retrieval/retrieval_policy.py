"""Generic retrieval-policy normalization and bounded fallback metadata."""

from __future__ import annotations

import os
from typing import Any


POLICY_VERSION = os.getenv("MANUALS_RAG_RETRIEVAL_POLICY_VERSION", "v2")

# Filters are hard by default.  A model must explicitly mark a filter as an
# inferred/soft hint before the bounded fallback is allowed to remove it.
HARD_FILTER_KEYS = frozenset({
    "corpus_id", "corpus_ids", "source_document_id", "document_version_id",
    "tenant_id", "is_active", "page_from", "page_to",
})


def normalize_filter_contract(filters: dict[str, object] | None) -> tuple[dict[str, object], dict[str, Any]]:
    values: dict[str, object] = {}
    entries: list[dict[str, Any]] = []
    for key, raw in (filters or {}).items():
        origin = "confirmed"
        confirmed = True
        value = raw
        if isinstance(raw, dict) and "value" in raw:
            value = raw.get("value")
            origin = str(raw.get("origin") or "model").lower()
            confirmed = bool(raw.get("confirmed", origin in {"confirmed", "user", "system"}))
        soft = (str(key) not in HARD_FILTER_KEYS) and not confirmed and origin in {"model", "inferred", "soft", "heuristic"}
        values[str(key)] = value
        entries.append({
            "key": str(key),
            "origin": origin,
            "confirmed": confirmed,
            "hard": not soft,
            "value_present": value not in (None, "", [], {}),
        })
    return values, {
        "policy_version": POLICY_VERSION,
        "filters": entries,
        "hard_filter_keys": sorted(key for key in values if key in HARD_FILTER_KEYS),
        "soft_filter_keys": sorted(entry["key"] for entry in entries if not entry["hard"]),
    }


def relaxed_filter_contract(values: dict[str, object], contract: dict[str, Any]) -> dict[str, object]:
    soft_keys = set(contract.get("soft_filter_keys") or [])
    return {key: value for key, value in values.items() if key not in soft_keys}


def cache_signature() -> tuple[str, ...]:
    return (
        POLICY_VERSION,
        os.getenv("MANUALS_RAG_CORPUS_VERSION", "unversioned"),
        os.getenv("MANUALS_RAG_METADATA_VERSION", "unversioned"),
        os.getenv("MANUALS_RAG_GRAPH_VERSION", "unversioned"),
        os.getenv("MANUALS_RAG_EMBEDDING_VERSION", "unversioned"),
        os.getenv("MANUALS_RAG_RERANKER_VERSION", "unversioned"),
    )


def annotate_results(results: list[Any], *, contract: dict[str, Any], attempt: str, attempt_count: int) -> list[Any]:
    for result in results:
        result.metadata.update({
            "retrieval_policy_version": POLICY_VERSION,
            "retrieval_attempt": attempt,
            "retrieval_attempt_count": attempt_count,
            "retrieval_filter_contract": contract,
            "retrieval_cache_signature": list(cache_signature()),
        })
    return results
