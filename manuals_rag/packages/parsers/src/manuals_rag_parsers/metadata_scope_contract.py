"""Generic, fail-closed metadata scope and applicability contracts.

This module is intentionally independent of a database, model, or PDF parser.
It validates the boundaries that ingestion must preserve before metadata is
projected into retrieval indexes.  It does not decide whether a claim is true;
it checks that a claim is typed, scoped, and provenance-safe.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable


_APPLICABILITY_KINDS = {"firmware", "software"}
_APPLICABILITY_RELATIONS = {"applies_to", "compatible_with"}
_VERSION_KINDS = {"firmware_version", "software_version"}
_PRODUCT_KINDS = {"product_model", "product_family", "device"}
_VALID_TYPES = {"hardware", "software", "both"}
_KNOWN_STATES = {"confirmed", "unknown", "ambiguous", "absent"}


@dataclass(frozen=True)
class MetadataScopeIssue:
    code: str
    path: str
    message: str


def applicability_state(metadata: dict[str, Any], kind: str) -> str:
    """Return ``absent``, ``unknown``, ``ambiguous`` or ``confirmed``.

    Absence is different from an unknown claim: an empty list means the
    extractor found no applicable version claim, while an unresolved or
    conflicting record means evidence exists but cannot safely establish
    applicability.  No state is inferred from document revision metadata.
    """
    records = metadata.get(f"{kind}_applicability")
    if records in (None, [], ""):
        return "absent"
    if not isinstance(records, list) or not records:
        return "unknown"

    explicit = {str(item.get("state", "")).casefold() for item in records if isinstance(item, dict)}
    explicit.discard("")
    if explicit & {"ambiguous", "conflicting"} or len(explicit & _KNOWN_STATES) > 1:
        return "ambiguous"
    if "unknown" in explicit or "unresolved" in explicit:
        return "unknown"

    for item in records:
        if not isinstance(item, dict):
            return "unknown"
        if (item.get("verification_status") not in (None, "confirmed")
                or item.get("grounded") is False
                or not str(item.get("version") or "").strip()
                or item.get("relation") not in _APPLICABILITY_RELATIONS):
            return "unknown"
    return "confirmed"


def validate_metadata_scope(
    metadata: dict[str, Any],
    *,
    source_document_id: str | None = None,
    document_version_id: str | None = None,
    parent_product: str | None = None,
) -> list[MetadataScopeIssue]:
    """Validate generic parent/product, version, and provenance boundaries.

    ``source_document_id`` and ``document_version_id`` are optional because
    this contract is also used on pre-persistence extraction output.  When
    supplied, any embedded provenance must match exactly; missing provenance
    remains a separate ingestion completeness concern.
    """
    issues: list[MetadataScopeIssue] = []

    def issue(code: str, path: str, message: str) -> None:
        issues.append(MetadataScopeIssue(code, path, message))

    parent = metadata.get("parent_product")
    if parent is not None:
        if not isinstance(parent, dict):
            issue("parent_product_shape", "parent_product", "parent product scope must be an object")
        elif not any(str(parent.get(key) or "").strip() for key in ("family", "model", "value")):
            issue("parent_product_empty", "parent_product", "parent product scope has no identity")
        elif parent_product and str(parent.get("value") or parent.get("model") or parent.get("family")) != parent_product:
            issue("parent_product_mismatch", "parent_product", "parent product does not match the expected scope")

    claims = metadata.get("metadata_claims") or []
    if not isinstance(claims, list):
        issue("claims_shape", "metadata_claims", "metadata claims must be a list")
        claims = []

    for index, claim in enumerate(claims):
        path = f"metadata_claims[{index}]"
        if not isinstance(claim, dict):
            issue("claim_shape", path, "claim must be an object")
            continue
        kind = str(claim.get("kind") or "").casefold()
        relation = str(claim.get("relation") or "").casefold()
        claim_type = str(claim.get("type") or "").casefold()

        if kind == "document_revision":
            if claim_type in _VALID_TYPES or relation in _APPLICABILITY_RELATIONS or claim.get("claim_type") == "applicability":
                issue("revision_applicability_conflation", path, "document revision cannot be firmware/software applicability")
        if kind in _VERSION_KINDS:
            if claim_type not in _VALID_TYPES:
                issue("version_type_missing", path, "firmware/software version requires hardware, software, or both type")
            if relation not in _APPLICABILITY_RELATIONS:
                issue("version_relation_invalid", path, "firmware/software version requires an applicability relation")
        if relation == "accessory_for" and not str(claim.get("subject") or "").strip():
            issue("accessory_scope_missing", path, "accessory claim requires its parent product subject")
        if kind in _PRODUCT_KINDS and relation == "primary_product" and not str(claim.get("source_quote") or "").strip():
            issue("primary_product_ungrounded", path, "primary product claim requires source evidence")

        for field, expected in (("source_document_id", source_document_id), ("document_version_id", document_version_id)):
            actual = claim.get(field)
            if expected is not None and actual not in (None, "", expected):
                issue("cross_document_leakage", f"{path}.{field}", f"claim provenance does not match {field}")

    for kind in _APPLICABILITY_KINDS:
        records = metadata.get(f"{kind}_applicability") or []
        if not isinstance(records, list):
            issue("applicability_shape", f"{kind}_applicability", "applicability records must be a list")
            continue
        for index, record in enumerate(records):
            path = f"{kind}_applicability[{index}]"
            if not isinstance(record, dict):
                issue("applicability_record_shape", path, "applicability record must be an object")
                continue
            record_type = str(record.get("type") or "").casefold()
            if record_type not in _VALID_TYPES:
                issue("applicability_type_invalid", path, "applicability type must be hardware, software, or both")
            if record.get("state") not in (None, *(_KNOWN_STATES | {"conflicting", "unresolved"})):
                issue("applicability_state_invalid", f"{path}.state", "unsupported applicability state")
            for field, expected in (("source_document_id", source_document_id), ("document_version_id", document_version_id)):
                actual = record.get(field)
                if expected is not None and actual not in (None, "", expected):
                    issue("cross_document_leakage", f"{path}.{field}", f"record provenance does not match {field}")

    return issues


__all__ = ["MetadataScopeIssue", "applicability_state", "validate_metadata_scope"]
