"""Generic, deterministic evidence-support helpers.

These helpers operate on the metadata and text already returned by retrieval.
They deliberately do not infer missing facts: a relation, polarity, phase, or
multi-record value is accepted only when the contract or the evidence makes
that scope explicit.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any


def normalize_evidence_text(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "").casefold()).strip()


def evidence_terms(value: object) -> set[str]:
    return set(re.findall(r"[a-z0-9][a-z0-9_./-]+", normalize_evidence_text(value)))


def term_present(term: object, text: object) -> bool:
    needle = normalize_evidence_text(term)
    haystack = normalize_evidence_text(text)
    if not needle:
        return False
    phrase = re.escape(needle).replace(r"\ ", r"\s+")
    if bool(
        re.search(rf"(?<![a-z0-9]){phrase}(?![a-z0-9])", haystack)
        or evidence_terms(needle).issubset(evidence_terms(haystack))
    ):
        return True
    # Parsed manuals routinely switch between singular column labels and
    # plural fixture labels ("Message"/"Messages", "Profile"/"Profiles").
    # Treat a trailing plural marker as the same lexical field, but keep the
    # normal token-boundary requirement so this cannot create substring hits.
    if needle.endswith("s") and len(needle) > 3:
        singular = needle[:-1]
        singular_phrase = re.escape(singular).replace(r"\ ", r"\s+")
        return bool(
            re.search(rf"(?<![a-z0-9]){singular_phrase}(?![a-z0-9])", haystack)
            or evidence_terms(singular).issubset(evidence_terms(haystack))
        )
    return False


def metadata_values(result: Mapping[str, Any], *keys: str) -> set[str]:
    metadata = result.get("metadata") or {}
    values: set[str] = set()
    for key in keys:
        value = result.get(key)
        if value is None and isinstance(metadata, Mapping):
            value = metadata.get(key)
        if isinstance(value, (list, tuple, set)):
            values.update(normalize_evidence_text(item) for item in value if str(item).strip())
        elif value is not None and str(value).strip():
            values.add(normalize_evidence_text(value))
    return {value for value in values if value}


def _claim_mapping(result: Mapping[str, Any]) -> Mapping[str, Any]:
    metadata = result.get("metadata") or {}
    for key in ("source_claim", "claim_contract", "relationship", "relation_claim"):
        candidate = result.get(key)
        if candidate is None and isinstance(metadata, Mapping):
            candidate = metadata.get(key)
        if isinstance(candidate, Mapping):
            return candidate
    return {}


def _polarity_markers(polarity: str) -> tuple[str, ...]:
    canonical = normalize_evidence_text(polarity).replace("-", "_").replace(" ", "_")
    return {
        "positive": ("allowed", "supports", "compatible", "can be used", "may be used", "works with"),
        "negative": ("cannot", "can't", "not supported", "unsupported", "incompatible", "must not", "prohibited"),
        "conditional": ("only if", "provided that", "when", "unless", "conditional"),
        "unknown": (),
    }.get(canonical, (canonical,) if canonical else ())


_DIRECTIONAL_RELATION_RE = re.compile(
    r"(?P<left>.+?)\s+"
    r"(?P<polarity>cannot|can't|must\s+not|not\s+supported|unsupported|incompatible|"
    r"can|may|compatible)"
    r"(?:\s+be)?\s*(?:used\s+)?(?:in\s+conjunction\s+with|with)\s+"
    r"(?P<right>[^.;\n]+)",
    re.IGNORECASE,
)


def _directional_claim(text: object) -> tuple[frozenset[str], str, frozenset[str]] | None:
    """Extract a conservative subject/polarity/object compatibility claim.

    This intentionally recognizes only explicit compatibility wording. It does
    not infer relationships from co-occurrence or from a general knowledge
    graph mention list.
    """
    match = _DIRECTIONAL_RELATION_RE.search(str(text or ""))
    if not match:
        return None
    polarity = normalize_evidence_text(match.group("polarity"))
    polarity = "negative" if polarity in {"cannot", "can't", "must not", "not supported", "unsupported", "incompatible"} else "positive"

    def anchors(value: str) -> frozenset[str]:
        # Prefer identifier-like tokens.  This avoids treating connective
        # prose ("the", "link", etc.) as an entity while retaining protocol
        # spellings such as EtherNet/IP and PROFINET.
        tokens = re.findall(
            r"[A-Za-z][A-Za-z0-9]*(?:[/.-][A-Za-z0-9]+)+|[A-Z][A-Za-z0-9]+|[A-Z](?=\b)",
            value,
        )
        return frozenset(normalize_evidence_text(token) for token in tokens if len(token) > 1 or token.isupper())

    left = anchors(match.group("left"))
    right = anchors(match.group("right"))
    return (left, polarity, right) if left and right else None


def directional_relationship_supported(expected_text: object, actual_text: object) -> bool:
    """Require an explicit relationship to retain direction and polarity."""
    expected = _directional_claim(expected_text)
    actual = _directional_claim(actual_text)
    if not expected:
        return True
    if not actual:
        return False
    expected_left, expected_polarity, expected_right = expected
    actual_left, actual_polarity, actual_right = actual
    return (
        expected_polarity == actual_polarity
        and expected_left.issubset(actual_left)
        and expected_right.issubset(actual_right)
    )


def relation_supported(item: Mapping[str, Any], result: Mapping[str, Any], text: str) -> bool:
    """Require relation and polarity to be supported by one evidence unit."""
    claim = _claim_mapping(result)
    relation = str(
        item.get("required_relation") or item.get("relation") or item.get("expected_relation")
        or claim.get("predicate") or ""
    ).strip()
    polarity = str(item.get("required_polarity") or item.get("expected_polarity") or item.get("polarity") or "").strip()
    expected_subject = str(
        item.get("required_subject") or item.get("expected_subject") or item.get("subject") or ""
    ).strip()
    expected_object = str(
        item.get("required_object") or item.get("expected_object") or item.get("object") or ""
    ).strip()
    expected_text = item.get("snippet") or item.get("expected_snippet") or ""
    if expected_subject or expected_object:
        claim_subject = str(claim.get("subject") or "").strip()
        claim_object = str(claim.get("object") or "").strip()
        if claim:
            if expected_subject and normalize_evidence_text(claim_subject) != normalize_evidence_text(expected_subject):
                return False
            if expected_object and normalize_evidence_text(claim_object) != normalize_evidence_text(expected_object):
                return False
        else:
            # Without a structured claim, both endpoints and the relation must
            # occur in one sentence/line.  Co-occurrence in the full document
            # is intentionally insufficient.
            units = re.split(r"[.!?;\n]", text)
            if not any(
                (not expected_subject or term_present(expected_subject, unit))
                and (not expected_object or term_present(expected_object, unit))
                for unit in units if unit.strip()
            ):
                return False
    if not relation and not polarity and expected_text:
        return directional_relationship_supported(expected_text, text)
    if not relation and not polarity:
        return True
    if claim:
        expected_subject = str(item.get("expected_subject") or item.get("subject") or claim.get("subject") or "").strip()
        expected_object = str(item.get("expected_object") or item.get("object") or claim.get("object") or "").strip()
        observed_relation = normalize_evidence_text(claim.get("predicate") or claim.get("relation"))
        observed_polarity = normalize_evidence_text(claim.get("polarity"))
        if expected_subject and not term_present(expected_subject, str(claim.get("subject") or text)):
            return False
        if expected_object and not term_present(expected_object, str(claim.get("object") or text)):
            return False
        if relation and not (term_present(relation, observed_relation) or term_present(relation, text)):
            return False
        if polarity and observed_polarity and observed_polarity != normalize_evidence_text(polarity):
            return False
        if polarity and not observed_polarity:
            return any(term_present(marker, text) for marker in _polarity_markers(polarity))
        return True
    expected_subject = str(item.get("expected_subject") or item.get("subject") or "").strip()
    expected_object = str(item.get("expected_object") or item.get("object") or "").strip()
    relation_terms = [term for term in evidence_terms(relation) if len(term) >= 3]
    if relation_terms and not all(term_present(term, text) for term in relation_terms):
        return False
    markers = _polarity_markers(polarity)
    if not markers:
        return bool(relation_terms)
    # A relation and its polarity must occur in the same sentence/line.  This
    # prevents a nearby unrelated "not" from reversing a supported relation.
    units = re.split(r"[.!?;\n]", text)
    supported = any(
        (not relation_terms or all(term_present(term, unit) for term in relation_terms))
        and any(term_present(marker, unit) for marker in markers)
        for unit in units
        if unit.strip()
    )
    if not supported or not expected_subject or not expected_object:
        return supported
    # For explicit subject/object contracts, require the subject before the
    # polarity marker and the object in the relation target. This avoids
    # accepting a reversed relation from a sentence that merely mentions all
    # entities.
    for unit in units:
        lowered = normalize_evidence_text(unit)
        subject_match = re.search(re.escape(normalize_evidence_text(expected_subject)), lowered)
        marker = re.search(r"\b(?:cannot|can't|not|incompatible|unsupported|must not)\b", lowered)
        target = re.search(r"\b(?:with|in conjunction with)\s+([^,.;]+)", lowered[marker.end():]) if marker else None
        if subject_match and marker and subject_match.start() < marker.start() and target and term_present(expected_object, target.group(1)):
            return True
    return False


def phase_scope_supported(item: Mapping[str, Any], result: Mapping[str, Any], text: str) -> bool:
    """Match explicit temporal/applicability scope without guessing it."""
    expected = str(
        item.get("expected_phase") or item.get("phase") or item.get("measurement_phase")
        or item.get("correction_phase") or item.get("temporal_scope") or item.get("applicability_scope")
        or item.get("before_after") or ""
    ).strip()
    if not expected:
        snippet = normalize_evidence_text(item.get("snippet") or item.get("expected_snippet") or "")
        phase_match = re.search(r"\[(before|after)\s+correction\]", snippet)
        if phase_match:
            expected = f"{phase_match.group(1)}_correction"
    if not expected:
        return True
    actual = metadata_values(
        result,
        "phase", "measurement_phase", "correction_phase", "temporal_scope",
        "applicability_scope", "before_after", "evidence_phase",
    )
    normalized_expected = normalize_evidence_text(expected)
    if actual:
        return normalized_expected in actual or any(
            normalized_expected in value or value in normalized_expected for value in actual
        )
    # Text-only fallback is intentionally literal/near-literal, never semantic
    # inference from the answer value.
    aliases = {
        "before_correction": ("before correction", "prior to correction", "pre-correction"),
        "after_correction": ("after correction", "following correction", "post-correction"),
        "before": ("before", "prior to", "pre-"),
        "after": ("after", "following", "post-"),
    }
    candidates = aliases.get(normalized_expected, (normalized_expected.replace("_", " "),))
    return any(term_present(candidate, text) for candidate in candidates)


def evidence_scope_key(result: Mapping[str, Any]) -> tuple[str, str, str, tuple[str, ...]]:
    metadata = result.get("metadata") or {}
    document = str(result.get("source_document_id") or result.get("document_id") or "")
    version = str(result.get("document_version_id") or result.get("version_id") or metadata.get("document_version_id") or "")
    table = str(result.get("table_id") or metadata.get("table_id") or metadata.get("table_identifier") or "")
    pages = result.get("pages") or []
    return document, version, table, tuple(sorted(str(page) for page in pages))


def same_bounded_scope(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    ld, lv, lt, lp = evidence_scope_key(left)
    rd, rv, rt, rp = evidence_scope_key(right)
    if ld and rd and ld != rd or lv and rv and lv != rv:
        return False
    if lt and rt:
        return lt == rt
    return bool(set(lp).intersection(rp))


def aggregate_structured_terms(item: Mapping[str, Any], results: Iterable[Mapping[str, Any]]) -> tuple[bool, list[str]]:
    """Check a complete structured/list facet across a bounded same-scope set."""
    mode = normalize_evidence_text(item.get("evidence_mode") or item.get("support_mode") or "")
    chunk_type = normalize_evidence_text(item.get("chunk_type") or "")
    if mode not in {"set", "multi_record", "structured_list", "table"} and chunk_type not in {"table_record", "spec_record"}:
        return False, []
    required = [str(value) for value in item.get("expected_terms") or [] if str(value).strip()]
    candidates = [result for result in results if isinstance(result, Mapping)]
    for anchor in candidates:
        scoped = [result for result in candidates if same_bounded_scope(anchor, result)]
        if not scoped:
            continue
        combined = " ".join(str(result.get("content") or result.get("evidence_text") or "") for result in scoped)
        matched = [term for term in required if term_present(term, combined)]
        if len(matched) == len(required) and required:
            return True, matched
    return False, []
