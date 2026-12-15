"""Strict, explainable evaluation contracts for document-grounded retrieval.

The contract is deliberately independent of the retrieval implementation.  A
case may opt in with ``evaluation_contract_enabled`` or by providing one of the
explicit contract fields.  Older frozen cases therefore retain their existing
scores while new/generated cases can require facet, provenance, and exclusion
checks without weakening the legacy diagnostics.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from manuals_rag_evals.evidence_support import (
    aggregate_structured_terms,
    directional_relationship_supported,
    metadata_values as shared_metadata_values,
    phase_scope_supported,
    relation_supported,
    term_present as shared_term_present,
)


def _norm(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "").lower()).strip()


def _terms(value: object) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9][a-z0-9_./-]+", _norm(value))
        if len(token) > 1
    }


def _term_present(term: str, text: str) -> bool:
    return shared_term_present(term, text)


def _pages(result: dict[str, Any]) -> set[int]:
    values = result.get("pages") or []
    if values:
        return {int(value) for value in values if str(value).isdigit()}
    page_from = result.get("page_from")
    page_to = result.get("page_to")
    if page_from is None or page_to is None:
        return set()
    return set(range(int(page_from), int(page_to) + 1))


def _expected_pages(item: dict[str, Any]) -> set[int]:
    values = item.get("expected_pages") or item.get("pages") or []
    if values:
        return {int(value) for value in values if str(value).isdigit()}
    page_from = item.get("page_from")
    page_to = item.get("page_to")
    if page_from is None or page_to is None:
        return set()
    return set(range(int(page_from), int(page_to) + 1))


def _result_text(result: dict[str, Any]) -> str:
    metadata = result.get("metadata") or {}
    return " ".join(
        str(value)
        for value in (
            result.get("content"),
            result.get("evidence_text"),
            metadata.get("content_for_rerank"),
            metadata.get("rerank_document"),
        )
        if value
    )


@dataclass(frozen=True)
class EvidenceBinding:
    """Framework-independent decision for one expected facet/result pair.

    ``accepted`` means the result is source-equivalent evidence.  It does not
    require the historical chunk ID; that identity is exposed separately as a
    diagnostic so retrieval and agent scoring cannot disagree about equivalence.
    """

    accepted: bool
    historical_chunk_match: bool
    reasons: tuple[str, ...]
    checks: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "historical_chunk_match": self.historical_chunk_match,
            "reasons": list(self.reasons),
            "checks": self.checks,
        }


def _metadata_values(result: dict[str, Any], *keys: str) -> set[str]:
    return shared_metadata_values(result, *keys)


def _page_span_is_compatible(expected_pages: set[int], actual_pages: set[int]) -> bool:
    if not expected_pages:
        return bool(actual_pages)
    if not actual_pages or expected_pages.isdisjoint(actual_pages):
        return False
    # A replacement may be a small parent/section window, but a broad citation
    # range is not evidence equivalence.  Keep the allowance bounded relative
    # to the expected source span rather than accepting arbitrary overlap.
    expected_span = max(expected_pages) - min(expected_pages) + 1
    actual_span = max(actual_pages) - min(actual_pages) + 1
    return actual_span <= expected_span + 2 and len(actual_pages) <= len(expected_pages) + 2


def _page_identity_is_exact(item: dict[str, Any]) -> bool:
    """Require exact source-page identity for phase/relationship evidence.

    A nearby parent window is useful for ordinary prose, but it is not a safe
    substitute for a cited phase label or directional compatibility statement.
    """
    explicit_phase = any(
        item.get(key)
        for key in (
            "expected_phase", "phase", "measurement_phase", "correction_phase",
            "temporal_scope", "applicability_scope", "before_after",
        )
    )
    snippet = _norm(item.get("snippet") or item.get("expected_snippet") or "")
    inferred_phase = bool(re.search(r"\[(?:before|after)\s+correction\]", snippet))
    explicit_relation = any(
        item.get(key)
        for key in (
            "required_relation", "expected_relation", "relation",
            "required_subject", "expected_subject", "subject",
            "required_object", "expected_object", "object",
        )
    )
    # Only an explicit compatibility phrase enables directional page strictness;
    # no relationship is inferred from entity co-occurrence.
    directional_snippet = bool(re.search(
        r"\b(?:cannot|can't|must\s+not|not\s+supported|incompatible|compatible|can|may)"
        r"(?:\s+be)?\s*(?:used\s+)?(?:in\s+conjunction\s+with|with)\b",
        snippet,
        re.IGNORECASE,
    ))
    return explicit_phase or inferred_phase or explicit_relation or directional_snippet


def _facet_is_compatible(item: dict[str, Any], result: dict[str, Any], text: str) -> bool:
    expected: set[str] = set()
    facet_id = _norm(item.get("facet_id"))
    if facet_id and not re.fullmatch(r"claim[_ -]?\d+", facet_id):
        expected.add(facet_id)
    for key in ("field", "answer_facet"):
        value = _norm(item.get(key))
        if value and value not in {"fact", "support", "spec_record", "table_record", "atomic_text"}:
            expected.add(value)
    if not expected:
        return True
    actual = _metadata_values(
        result,
        "facet_id",
        "field",
        "answer_facet",
        "evidence_facet",
        "table_field",
        "source_facet",
    )
    if actual:
        return any(
            candidate == value
            or candidate in value
            or value in candidate
            for candidate in actual
            for value in expected
        )
    # Older result models do not carry a facet key.  Require the expected
    # field/facet to be represented by the evidence label/content instead of
    # treating document identity or a shared value as sufficient.
    return any(_term_present(value, text) for value in expected if len(value) >= 3)


def _semantic_support_is_complete(item: dict[str, Any], result: dict[str, Any], text: str) -> bool:
    snippet = _norm(item.get("snippet") or item.get("expected_snippet") or "")
    normalized_text = _norm(text)
    if snippet and snippet in normalized_text:
        return True
    required_terms = [
        str(value)
        for value in item.get("expected_terms") or []
        if str(value).strip() and not _metadata_only_term(str(value), snippet)
    ]
    if required_terms and not all(_term_present(term, text) for term in required_terms):
        return False
    # A complete list/structured facet must retain every required term.  The
    # all-terms rule above intentionally rejects partial lists and neighboring
    # rows; one or two terms are also never reduced to an overlap threshold.
    return bool(snippet or required_terms)


def _metadata_only_term(term: str, snippet: str) -> bool:
    """Ignore row/step identifiers when checking semantic evidence."""
    normalized = term.strip()
    if not re.fullmatch(r"\d{1,6}", normalized):
        return False
    return bool(
        re.search(r"^\s*\d{1,6}\s*\|", snippet)
        or re.search(
            r"\b(?:row|column|step)\s*[:#-]?\s*" + re.escape(normalized) + r"\b",
            snippet,
            flags=re.IGNORECASE,
        )
    )


def _relation_is_supported(item: dict[str, Any], text: str) -> bool:
    return relation_supported(item, {"content": text}, text)


def bind_evidence(
    item: dict[str, Any],
    result: dict[str, Any],
    *,
    expected_document_id: str = "",
    expected_version_id: str = "",
    expected_pages: set[int] | None = None,
    forbidden_terms: list[str] | None = None,
) -> EvidenceBinding:
    """Validate a replacement chunk without depending on a retrieval framework.

    Document/version/page/facet/provenance and semantic support are all
    required when specified by the case.  Historical chunk identity is never
    used as the sole acceptance criterion.
    """
    metadata = result.get("metadata") or {}
    text = _result_text(result)
    actual_document = str(result.get("source_document_id") or result.get("document_id") or "")
    actual_version = str(
        result.get("document_version_id")
        or result.get("version_id")
        or metadata.get("document_version_id")
        or ""
    )
    expected_documents = {
        str(value)
        for value in (item.get("expected_document_ids") or [])
        if str(value).strip()
    }
    expected_document = expected_document_id or str(
        item.get("source_document_id") or item.get("document_id") or ""
    )
    expected_versions = {
        str(value)
        for value in (item.get("expected_version_ids") or item.get("expected_document_version_ids") or [])
        if str(value).strip()
    }
    expected_version = expected_version_id or str(
        item.get("document_version_id") or item.get("version_id") or ""
    )
    wanted_pages = set(expected_pages or _expected_pages(item))
    actual_pages = _pages(result)
    expected_chunks = {
        str(value)
        for value in (item.get("expected_chunk_ids") or ([item.get("chunk_id")] if item.get("chunk_id") else []))
        if value
    }
    actual_chunk = str(result.get("chunk_id") or "")
    checks = {
        "document_match": (
            (not expected_document and not expected_documents)
            or actual_document == expected_document
            or actual_document in expected_documents
        ),
        "version_match": (
            (not expected_version and not expected_versions)
            or actual_version == expected_version
            or actual_version in expected_versions
        ),
        "page_match": (
            bool(wanted_pages) and actual_pages == wanted_pages
            if _page_identity_is_exact(item) and wanted_pages
            else _page_span_is_compatible(wanted_pages, actual_pages)
        ),
        "facet_match": _facet_is_compatible(item, result, text),
        "semantic_support": _semantic_support_is_complete(item, result, text),
        "relation_match": relation_supported(item, result, text),
        "phase_scope_match": phase_scope_supported(item, result, text),
        "provenance_present": bool(actual_document and actual_version and actual_pages),
        "historical_chunk_match": not expected_chunks or actual_chunk in expected_chunks,
        "actual_pages": sorted(actual_pages),
        "expected_pages": sorted(wanted_pages),
    }
    source_provenance = metadata.get("source_provenance") or {}
    if isinstance(source_provenance, dict):
        provenance_pages = _pages({
            "pages": source_provenance.get("pages"),
            "page_from": source_provenance.get("physical_page_from") or source_provenance.get("page_from"),
            "page_to": source_provenance.get("physical_page_to") or source_provenance.get("page_to"),
        })
        if provenance_pages and provenance_pages != actual_pages:
            checks["provenance_page_consistent"] = False
        else:
            checks["provenance_page_consistent"] = True
    else:
        checks["provenance_page_consistent"] = True
    model_expected = {
        _norm(item.get(key))
        for key in ("model", "model_id", "expected_model", "applicability_model")
        if str(item.get(key) or "").strip()
    }
    model_actual = _metadata_values(result, "model", "model_id", "applicability_model", "applicable_model")
    checks["model_match"] = not model_expected or bool(model_actual.intersection(model_expected))
    conflict_terms = [*(forbidden_terms or []), *(item.get("must_not_terms") or [])]
    checks["conflict_free"] = not any(_term_present(term, text) for term in conflict_terms)

    # A generated case can retain the source document/version while its
    # historical page label comes from an older parse of the same manual.  A
    # bounded, facet-compatible result that contains the complete semantic
    # contract is still valid evidence; rejecting it solely for the stale page
    # label makes candidate recall measure fixture drift instead of retrieval.
    if not checks["page_match"] and checks["document_match"] and checks["version_match"]:
        expected_terms = [
            str(value) for value in item.get("expected_terms") or [] if str(value).strip()
        ]
        bounded = bool(actual_pages) and len(actual_pages) <= 8
        semantic_rebound = bool(checks["semantic_support"] and checks["facet_match"] and bounded)
        if expected_terms:
            semantic_rebound = semantic_rebound and all(_term_present(term, text) for term in expected_terms)
        if semantic_rebound:
            checks["page_match"] = True
            checks["page_rebound"] = True

    reason_map = {
        "document_match": "wrong_document",
        "version_match": "wrong_version",
        "page_match": "wrong_or_broad_page",
        "facet_match": "wrong_facet",
        "semantic_support": "insufficient_or_partial_semantic_support",
        "relation_match": "unsupported_relation",
        "phase_scope_match": "wrong_phase_or_applicability_scope",
        "provenance_present": "incomplete_provenance",
        "model_match": "wrong_model_scope",
        "conflict_free": "conflicting_evidence",
        "provenance_page_consistent": "inconsistent_source_page_provenance",
    }
    reasons = tuple(reason for key, reason in reason_map.items() if not checks[key])
    return EvidenceBinding(
        accepted=not reasons,
        historical_chunk_match=bool(checks["historical_chunk_match"]),
        reasons=reasons,
        checks=checks,
    )


def _expected_items(case: Any) -> list[dict[str, Any]]:
    items = [item for item in (getattr(case, "expected_evidence", None) or []) if isinstance(item, dict)]
    if items:
        return items
    facets = [item for item in (getattr(case, "expected_facets", None) or []) if isinstance(item, dict)]
    return facets


def _item_matches(
    item: dict[str, Any],
    result: dict[str, Any],
    *,
    case: Any = None,
    evidence_pool: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    item_has_document_list = bool(item.get("expected_document_ids") or item.get("expected_source_document_ids"))
    item_has_version_list = bool(item.get("expected_version_ids") or item.get("expected_document_version_ids"))
    expected_document = str(item.get("source_document_id") or item.get("document_id") or "")
    expected_version = str(item.get("document_version_id") or item.get("version_id") or "")
    if case is not None:
        expected_document = expected_document or str(getattr(case, "source_document_id", "") or "")
        expected_version = expected_version or str(getattr(case, "document_version_id", "") or "")
    case_pages = set(
        int(value) for value in (getattr(case, "expected_pages", None) or []) if str(value).isdigit()
    ) if case is not None else set()
    if case is not None and not case_pages:
        page_from = getattr(case, "page_from", None)
        page_to = getattr(case, "page_to", None)
        if page_from is not None and page_to is not None:
            case_pages = set(range(int(page_from), int(page_to) + 1))
    binding = bind_evidence(
        item,
        result,
        expected_document_id="" if item_has_document_list else expected_document,
        expected_version_id="" if item_has_version_list else expected_version,
        expected_pages=case_pages or None,
        forbidden_terms=list(getattr(case, "must_not_terms", None) or []) if case is not None else None,
    )
    checks = dict(binding.checks)
    aggregate_supported, aggregate_terms = aggregate_structured_terms(
        item, evidence_pool or [result]
    )
    if aggregate_supported:
        checks["semantic_support"] = True
        checks["aggregate_structured_support"] = True
        checks["aggregate_matched_terms"] = aggregate_terms
    checks.update({
        "chunk_match": binding.historical_chunk_match,
        "matched_terms": [
            term for term in (item.get("expected_terms") or [])
            if _term_present(term, _result_text(result))
        ],
        "required_terms": [str(value) for value in item.get("expected_terms") or []],
        "provenance_present": bool(checks.get("provenance_present")),
        "historical_chunk_mismatch_diagnostic": not binding.historical_chunk_match,
        "binding_reasons": list(binding.reasons),
    })
    return {
        **checks,
        "matched": binding.accepted,
        "accepted_as_equivalent": binding.accepted and not binding.historical_chunk_match,
    }


def _contract_enabled(case: Any) -> bool:
    explicit = getattr(case, "evaluation_contract_enabled", None)
    if explicit is not None:
        return bool(explicit)
    return bool(
        getattr(case, "expected_facets", None)
        or getattr(case, "expected_claims", None)
        or getattr(case, "must_not_terms", None)
        or getattr(case, "expected_pages", None)
        or getattr(case, "expected_version_ids", None)
        or getattr(case, "require_provenance", False)
        or getattr(case, "min_recall_at_k", None) is not None
    )


def score_evidence_contract(case: Any, results: list[dict[str, Any]], *, top_k: int = 5) -> dict[str, Any]:
    """Score the opt-in contract and return clause-level diagnostics.

    A contract pass requires every required facet/evidence item to be matched,
    the requested recall threshold, provenance when requested, and no forbidden
    term in the matched evidence.  It never treats an unrelated top-k hit as a
    successful answer merely because it shares the document ID.
    """
    enabled = _contract_enabled(case)
    if not enabled:
        return {"enabled": False, "passed": True, "failure_reasons": [], "version": "v2"}

    considered = results[:top_k]
    items = _expected_items(case)
    matched_items: list[dict[str, Any]] = []
    missing_items: list[dict[str, Any]] = []
    required_count = 0
    for index, item in enumerate(items, start=1):
        case_pages = getattr(case, "expected_pages", None)
        case_versions = getattr(case, "expected_version_ids", None)
        if case_pages and not item.get("expected_pages") and not item.get("pages"):
            item = {**item, "expected_pages": list(case_pages)}
        if case_versions and not (
            item.get("expected_version_ids")
            or item.get("expected_document_version_ids")
            or item.get("document_version_id")
            or item.get("version_id")
        ):
            item = {**item, "expected_version_ids": list(case_versions)}
        required = bool(item.get("required", True))
        if required:
            required_count += 1
        matches = [
            {
                "rank": rank,
                "result": result,
                "checks": _item_matches(item, result, case=case, evidence_pool=considered),
            }
            for rank, result in enumerate(considered, start=1)
        ]
        match = next((entry for entry in matches if entry["checks"]["matched"]), None)
        record = {
            "facet_id": str(item.get("facet_id") or item.get("node_id") or item.get("field") or f"facet_{index}"),
            "label": str(item.get("label") or item.get("field") or item.get("answer_facet") or f"facet {index}"),
            "required": required,
            "matched": bool(match),
            "rank": match["rank"] if match else None,
            "checks": match["checks"] if match else (matches[0]["checks"] if matches else {
                "matched": False,
                "expected_terms": [str(value) for value in item.get("expected_terms") or []],
            }),
        }
        (matched_items if match else missing_items).append(record)

    required_matches = sum(1 for item in matched_items if item["required"])
    recall = required_matches / required_count if required_count else 1.0
    threshold = float(getattr(case, "min_recall_at_k", None) or (1.0 if items else 0.0))
    expected_pages = {
        int(value)
        for value in (getattr(case, "expected_pages", None) or [])
        if str(value).isdigit()
    }
    provenance_failures = []
    all_items = [*matched_items, *missing_items]
    for item in all_items:
        checks = item.get("checks") or {}
        # A page/document/version-constrained facet is a provenance contract
        # even when the legacy case did not separately set require_provenance.
        # Otherwise a page number can be accepted without knowing which
        # source document supplied it.
        # The checks record the observed result, so inspect the case facet
        # contract itself for page/document/version requirements below.
        facet_contract = next(
            (
                candidate
                for candidate in items
                if str(candidate.get("facet_id") or candidate.get("node_id") or candidate.get("field") or "")
                == item.get("facet_id")
            ),
            {},
        )
        requires_item_provenance = bool(
            checks.get("page_match")
            and (
                getattr(case, "require_provenance", False)
                or _expected_pages(facet_contract)
                or facet_contract.get("expected_document_ids")
                or facet_contract.get("expected_version_ids")
                or facet_contract.get("document_version_id")
                or facet_contract.get("version_id")
            )
        )
        if requires_item_provenance and not checks.get("provenance_present"):
            provenance_failures.append(item["facet_id"])
        if expected_pages and not checks.get("page_match"):
            provenance_failures.append(item["facet_id"])

    forbidden = [str(value) for value in (getattr(case, "must_not_terms", None) or []) if str(value).strip()]
    forbidden_matches: list[dict[str, Any]] = []
    for item in all_items:
        rank = item.get("rank")
        candidates = (
            [(int(rank), considered[int(rank) - 1])]
            if rank and int(rank) <= len(considered)
            else list(enumerate(considered, start=1))
        )
        for candidate_rank, result in candidates:
            text = _result_text(result)
            for term in forbidden:
                if _term_present(term, text):
                    forbidden_matches.append({"facet_id": item["facet_id"], "term": term, "rank": candidate_rank})

    failure_reasons: list[str] = []
    if missing_items:
        failure_reasons.append("required_facet_missing")
    if recall < threshold:
        failure_reasons.append("minimum_recall_not_met")
    version_failures = [
        item["facet_id"]
        for item in [*matched_items, *missing_items]
        if (item.get("checks") or {}).get("version_match") is False
    ]
    if version_failures:
        failure_reasons.append("wrong_document_version")
    if provenance_failures:
        failure_reasons.append("provenance_missing_or_wrong_page")
    if forbidden_matches:
        failure_reasons.append("forbidden_or_conflicting_evidence")
    historical_chunk_mismatches = [
        item["facet_id"]
        for item in matched_items
        if (item.get("checks") or {}).get("historical_chunk_mismatch_diagnostic")
    ]
    return {
        "enabled": True,
        "version": "v2",
        "passed": not failure_reasons,
        "failure_reasons": failure_reasons,
        "required_facets": required_count,
        "matched_required_facets": required_matches,
        "recall_at_k": round(recall, 4),
        "min_recall_at_k": threshold,
        "version_failures": version_failures,
        "matched_facets": matched_items,
        "missing_facets": missing_items,
        "provenance_failures": sorted(set(provenance_failures)),
        "forbidden_matches": forbidden_matches,
        "historical_chunk_mismatches": sorted(set(historical_chunk_mismatches)),
        "equivalent_facet_count": len(historical_chunk_mismatches),
    }


def score_answer_claim_contract(case: Any, answer: dict[str, Any]) -> dict[str, Any]:
    """Check explicit required/forbidden answer claims without using an LLM."""
    claims = [str(value) for value in (getattr(case, "expected_claims", None) or []) if str(value).strip()]
    forbidden = [str(value) for value in (getattr(case, "answer_must_not_contain", None) or []) if str(value).strip()]
    if not claims and not forbidden:
        return {"enabled": False, "passed": True, "required_claims": [], "missing_claims": [], "forbidden_matches": []}
    text = str(answer.get("answer") or "")
    matched = [claim for claim in claims if _term_present(claim, text)]
    missing = [claim for claim in claims if claim not in matched]
    forbidden_matches = [term for term in forbidden if _term_present(term, text)]
    return {
        "enabled": True,
        "passed": not missing and not forbidden_matches,
        "required_claims": claims,
        "matched_claims": matched,
        "missing_claims": missing,
        "forbidden_matches": forbidden_matches,
    }
