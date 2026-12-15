"""Build a bounded, non-content identity-audit scope from a preflight report."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any


def _values(value: Any) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, (list, tuple, set, frozenset)):
        return {str(item) for item in value if str(item).strip()}
    return {str(value)} if str(value).strip() else set()


def _case_identity(case: Mapping[str, Any]) -> dict[str, set[str]]:
    documents = _values(case.get("source_document_id")) | _values(case.get("document_id"))
    versions = (
        _values(case.get("document_version_id"))
        | _values(case.get("version_id"))
        | _values(case.get("expected_version_ids"))
    )
    chunks = _values(case.get("source_chunk_id")) | _values(case.get("source_chunk_ids"))
    chunks |= _values(case.get("expected_source_chunk_ids")) | _values(case.get("expected_chunk_ids"))
    items = case.get("expected_evidence") or case.get("expected_facets") or []
    graph = case.get("expected_evidence_graph")
    if isinstance(graph, Mapping):
        items = list(items) + [item for item in graph.get("nodes") or [] if isinstance(item, Mapping)]
    for item in items:
        if not isinstance(item, Mapping):
            continue
        documents |= _values(item.get("source_document_id")) | _values(item.get("document_id"))
        documents |= _values(item.get("expected_document_ids")) | _values(item.get("expected_source_document_ids"))
        versions |= _values(item.get("document_version_id")) | _values(item.get("version_id"))
        versions |= _values(item.get("expected_version_ids"))
        chunks |= _values(item.get("chunk_id")) | _values(item.get("source_chunk_id"))
        chunks |= _values(item.get("expected_chunk_ids")) | _values(item.get("expected_source_chunk_ids"))
    return {"documents": documents, "versions": versions, "chunks": chunks}


def build_identity_audit_scope(
    report: Mapping[str, Any],
    cases: Iterable[Mapping[str, Any]],
    *,
    corpus_id: str,
) -> dict[str, Any]:
    """Return IDs/counts only; never include document text or credentials."""
    preflight = report.get("corpus_preflight") if isinstance(report.get("corpus_preflight"), Mapping) else report
    flagged = {
        str(item.get("case_id"))
        for item in preflight.get("cases", [])
        if isinstance(item, Mapping) and item.get("status") == "corpus_mismatch"
    }
    case_map = {
        str(case.get("case_id")): case
        for case in cases
        if isinstance(case, Mapping) and str(case.get("case_id")) in flagged
    }
    documents: set[str] = set()
    versions: set[str] = set()
    chunks: set[str] = set()
    for case in case_map.values():
        identity = _case_identity(case)
        documents |= identity["documents"]
        versions |= identity["versions"]
        chunks |= identity["chunks"]
    required_ingest = {
        str(value)
        for item in preflight.get("cases", [])
        if isinstance(item, Mapping) and str(item.get("case_id")) in flagged
        for value in item.get("required_ingestion_identity", [])
    }
    return {
        "schema": "bounded-preflight-identity-audit-v1",
        "source_report_run_id": str(report.get("run_id") or ""),
        "corpus_id": corpus_id,
        "case_count": len(flagged),
        "case_ids": sorted(flagged),
        "document_ids": sorted(documents),
        "document_version_ids": sorted(versions),
        "chunk_ids": sorted(chunks),
        "required_ingestion_ids": sorted(required_ingest),
        "read_scope": {
            "postgres": [
                "source_documents.id, corpus_id, current_version_id",
                "document_versions.id, source_document_id, status, ingested_at, page_count",
                "ingestion_runs.id, source_document_id, document_version_id, status, updated_at",
                "retrieval_chunks.id, document_version_id, is_active, page_from, page_to",
            ],
            "qdrant": [
                "matching chunk point IDs and non-content provenance fields only",
                "source_document_id, document_version_id, ingest_run_id, page_from, page_to, is_active",
            ],
            "excluded": ["content", "text", "source_quote", "vectors", "credentials", "prompts"],
        },
        "expected_read_impact": {
            "postgres": "bounded indexed lookups by listed document/version/chunk/ingest IDs; no full-corpus scan",
            "qdrant": "one filtered scroll per listed document plus point retrieval for listed chunks; payload fields restricted by audit implementation",
        },
    }
