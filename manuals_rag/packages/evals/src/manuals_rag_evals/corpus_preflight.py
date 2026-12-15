"""Corpus-level gates for retrieval evaluation.

This module runs before retrieval scoring.  It answers a deliberately narrow
question: *is the evaluation case grounded in the corpus that is about to be
tested?*  It does not inspect ranking scores and therefore cannot turn a
retrieval miss into a pass.

The gate distinguishes three states:

``ready``
    The case's expected documents, chunks, pages, versions, and ingestion
    identity are present in the supplied corpus records.
``fixture_invalid``
    The case does not contain enough identity/evidence information to be a
    trustworthy benchmark case.
``corpus_mismatch``
    The case is well formed, but the active corpus does not contain the
    referenced evidence or does not match the requested ingestion identity.

Callers should only classify a failed retrieval as ``retrieval_failure`` when
the preflight result is ``ready``.  A missing expected chunk is a corpus gate
failure, not evidence that retrieval failed.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, is_dataclass
import re
from typing import Any, Iterable, Mapping


def _as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if hasattr(value, "to_dict"):
        converted = value.to_dict()
        return dict(converted) if isinstance(converted, Mapping) else {}
    if is_dataclass(value):
        return asdict(value)
    return {}


def _nested(item: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in item and item[key] not in (None, "", []):
            return item[key]
    metadata = item.get("metadata")
    if isinstance(metadata, Mapping):
        for key in keys:
            if key in metadata and metadata[key] not in (None, "", []):
                return metadata[key]
    payload = item.get("payload")
    if isinstance(payload, Mapping):
        for key in keys:
            if key in payload and payload[key] not in (None, "", []):
                return payload[key]
    return None


def _values(value: Any) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, (list, tuple, set, frozenset)):
        return {str(item) for item in value if str(item).strip()}
    return {str(value)} if str(value).strip() else set()


def _pages(item: Mapping[str, Any]) -> set[int]:
    values = _nested(item, "pages", "page_numbers")
    if values:
        try:
            return {int(value) for value in values}
        except (TypeError, ValueError):
            pass
    page_from = _nested(item, "page_from", "page_start")
    page_to = _nested(item, "page_to", "page_end")
    if page_from is None or page_to is None:
        return set()
    try:
        return set(range(int(page_from), int(page_to) + 1))
    except (TypeError, ValueError):
        return set()


def _terms(text: Any) -> set[str]:
    return {
        token.strip("./-")
        for token in re.findall(r"[a-z0-9][a-z0-9_./-]+", str(text or "").lower())
        if len(token.strip("./-")) > 1
    }


def _case_items(case: Mapping[str, Any]) -> list[dict[str, Any]]:
    items = [item for item in case.get("expected_evidence") or [] if isinstance(item, Mapping)]
    if items:
        return [dict(item) for item in items]
    graph = case.get("expected_evidence_graph")
    if isinstance(graph, Mapping):
        nodes = [item for item in graph.get("nodes") or [] if isinstance(item, Mapping)]
        if nodes:
            return [dict(item) for item in nodes]
    facets = [item for item in case.get("expected_facets") or [] if isinstance(item, Mapping)]
    return [dict(item) for item in facets]


def _expected(case: Mapping[str, Any]) -> dict[str, set[str] | set[int]]:
    items = _case_items(case)
    documents = _values(case.get("source_document_id"))
    versions = _values(case.get("document_version_id")) | _values(case.get("expected_version_ids"))
    chunks = _values(case.get("source_chunk_id")) | _values(case.get("expected_source_chunk_ids"))
    pages = _pages(case)
    terms = set(str(value).lower() for value in (case.get("expected_terms") or []) if str(value).strip())
    for item in items:
        documents |= _values(item.get("source_document_id")) | _values(item.get("document_id"))
        documents |= _values(item.get("expected_document_ids")) | _values(item.get("expected_source_document_ids"))
        versions |= _values(item.get("document_version_id")) | _values(item.get("version_id"))
        versions |= _values(item.get("expected_version_ids")) | _values(item.get("expected_document_version_ids"))
        chunks |= _values(item.get("chunk_id")) | _values(item.get("expected_chunk_ids"))
        pages |= _pages(item)
        terms |= {str(value).lower() for value in item.get("expected_terms") or [] if str(value).strip()}
    return {"documents": documents, "versions": versions, "chunks": chunks, "pages": pages, "terms": terms}


def _identity(case: Mapping[str, Any]) -> set[str]:
    metadata = case.get("source_metadata") if isinstance(case.get("source_metadata"), Mapping) else {}
    return (
        _values(case.get("ingest_run_id"))
        | _values(case.get("ingestion_run_id"))
        | _values(case.get("ingestion_id"))
        | _values(case.get("corpus_revision"))
        | _values(metadata.get("ingest_run_id"))
        | _values(metadata.get("ingestion_run_id"))
        | _values(metadata.get("ingestion_id"))
        | _values(metadata.get("corpus_revision"))
    )


def _record_text(record: Mapping[str, Any]) -> str:
    return " ".join(
        str(value)
        for value in (
            record.get("content"),
            record.get("text"),
            record.get("evidence_text"),
            _nested(record, "source_quote", "snippet"),
        )
        if value
    ).lower()


def preflight_case(
    case: Any,
    corpus_records: Iterable[Mapping[str, Any]],
    *,
    corpus_identity: str | Iterable[str] | None = None,
) -> dict[str, Any]:
    """Validate one benchmark case against the active corpus records."""
    normalized_case = _as_dict(case)
    expected = _expected(normalized_case)
    required_identity = _identity(normalized_case)
    graph = normalized_case.get("expected_evidence_graph")
    graph_outcome = str(graph.get("expected_outcome") or "") if isinstance(graph, Mapping) else ""
    expected_outcome = graph_outcome or str(normalized_case.get("retrieval_task") or "")
    expects_no_citation = expected_outcome == "insufficient" or str(
        normalized_case.get("retrieval_task") or ""
    ) == "unanswerable"
    if expects_no_citation:
        # Negative controls deliberately carry no expected source citation.
        # Their required corpus identity remains independently enforced below.
        expected = {
            "documents": set(),
            "versions": set(),
            "chunks": set(),
            "pages": set(),
            "terms": set(),
        }
    errors: list[str] = []
    warnings: list[str] = []
    if not normalized_case.get("case_id") or not normalized_case.get("query"):
        errors.append("missing_case_identity_or_query")
    if not expects_no_citation and not expected["documents"] and not expected["chunks"] and not expected["terms"]:
        errors.append("missing_expected_evidence_identity")
    if not expects_no_citation and not expected["documents"] and not expected["chunks"]:
        errors.append("answerable_case_has_no_expected_source")
    active_identity = _values(corpus_identity)
    identity_mismatch = bool(required_identity and (not active_identity or required_identity.isdisjoint(active_identity)))

    records = [_as_dict(record) for record in corpus_records]
    by_chunk = {str(_nested(record, "chunk_id", "id")): record for record in records if _nested(record, "chunk_id", "id")}
    by_document: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        document_id = _nested(record, "source_document_id", "document_id")
        if document_id:
            by_document[str(document_id)].append(record)
    found_documents = expected["documents"].intersection(by_document)
    found_chunks = expected["chunks"].intersection(by_chunk)
    missing_documents = sorted(expected["documents"] - set(by_document))
    missing_chunks = sorted(expected["chunks"] - set(by_chunk))
    chunk_contract_failures: list[dict[str, Any]] = []
    for chunk_id in sorted(found_chunks):
        record = by_chunk[chunk_id]
        record_document = str(_nested(record, "source_document_id", "document_id") or "")
        record_version = str(_nested(record, "document_version_id", "version_id") or "")
        record_pages = _pages(record)
        reasons: list[str] = []
        if expected["documents"] and record_document not in expected["documents"]:
            reasons.append("wrong_document")
        if expected["versions"] and record_version not in expected["versions"]:
            reasons.append("wrong_document_version")
        if expected["pages"] and expected["pages"].isdisjoint(record_pages):
            reasons.append("wrong_page")
        if reasons:
            chunk_contract_failures.append({"chunk_id": chunk_id, "reasons": reasons})
    missing_pages: list[int] = []
    if expected["pages"]:
        corpus_pages = set().union(*(_pages(record) for record in records)) if records else set()
        missing_pages = sorted(expected["pages"] - corpus_pages)

    term_hits: dict[str, int] = {}
    for term in sorted(expected["terms"]):
        token_set = _terms(term)
        term_hits[term] = sum(1 for record in records if token_set.issubset(_terms(_record_text(record))))
    missing_terms = sorted(term for term, count in term_hits.items() if count == 0)

    if missing_documents:
        warnings.append("expected_documents_not_in_active_corpus")
    if missing_chunks:
        warnings.append("expected_chunks_not_in_active_corpus")
    if missing_pages:
        warnings.append("expected_pages_not_in_active_corpus")
    if missing_terms and expected["chunks"]:
        warnings.append("expected_terms_not_found_in_active_corpus")
    if chunk_contract_failures:
        warnings.append("expected_chunk_provenance_mismatch")
    if identity_mismatch:
        warnings.append("ingestion_identity_mismatch")

    if errors:
        status = "fixture_invalid"
    elif (
        identity_mismatch
        or missing_documents
        or missing_chunks
        or missing_pages
        or missing_terms and expected["chunks"]
        or chunk_contract_failures
    ):
        status = "corpus_mismatch"
    else:
        status = "ready"
    return {
        "status": status,
        "case_id": str(normalized_case.get("case_id") or ""),
        "query": str(normalized_case.get("query") or ""),
        "errors": errors,
        "warnings": warnings,
        "expected_outcome": expected_outcome or "answerable",
        "required_ingestion_identity": sorted(required_identity),
        "active_ingestion_identity": sorted(active_identity),
        "expected_documents": sorted(expected["documents"]),
        "found_documents": sorted(found_documents),
        "missing_documents": missing_documents,
        "expected_chunks": sorted(expected["chunks"]),
        "found_chunks": sorted(found_chunks),
        "missing_chunks": missing_chunks,
        "chunk_contract_failures": chunk_contract_failures,
        "expected_pages": sorted(expected["pages"]),
        "missing_pages": missing_pages,
        "term_hits": term_hits,
        "missing_terms": missing_terms,
        "record_count": len(records),
    }


def preflight_cases(
    cases: Iterable[Any],
    corpus_records: Iterable[Mapping[str, Any]],
    *,
    corpus_identity: str | Iterable[str] | None = None,
) -> dict[str, Any]:
    """Run the gate for a bank and summarize whether retrieval may be scored."""
    records = list(corpus_records)
    results = [preflight_case(case, records, corpus_identity=corpus_identity) for case in cases]
    invalid = sum(result["status"] == "fixture_invalid" for result in results)
    mismatch = sum(result["status"] == "corpus_mismatch" for result in results)
    ready = sum(result["status"] == "ready" for result in results)
    return {
        "version": "corpus-preflight-v1",
        "passed": not invalid and not mismatch,
        "status": "ready" if not invalid and not mismatch else "blocked",
        "case_count": len(results),
        "ready_cases": ready,
        "invalid_fixture_cases": invalid,
        "corpus_mismatch_cases": mismatch,
        "cases": results,
    }


def classify_retrieval_result(preflight: Mapping[str, Any], retrieval_passed: bool) -> str:
    """Prevent preflight failures from being reported as retrieval failures."""
    status = str(preflight.get("status") or "")
    if status == "fixture_invalid":
        return "invalid_fixture"
    if status == "corpus_mismatch":
        return "corpus_mismatch"
    return "retrieval_pass" if retrieval_passed else "retrieval_failure"
