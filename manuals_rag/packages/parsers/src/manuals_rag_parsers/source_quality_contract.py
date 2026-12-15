"""Offline source and page quality contracts for ingestion.

These functions deliberately accept plain mappings and bytes.  They are used
before persistence and in offline regressions, so importing this module never
opens a PDF, contacts an object store, or reads a database.  A live adapter
may collect the mappings, but the contract remains the same.
"""

from __future__ import annotations

from collections import defaultdict
from difflib import SequenceMatcher
import hashlib
import re
from typing import Any, Iterable, Mapping


_SHA256 = re.compile(r"^[0-9a-f]{64}$", re.IGNORECASE)
_SAFE_SOURCE_REF = re.compile(r"^(?:s3|https?)://[^\s]+$|^[^\s/]+/[^\s]+$")


def _text(value: Any) -> str:
    return str(value or "").strip()


def sha256_bytes(source: bytes) -> str:
    return hashlib.sha256(source).hexdigest()


def validate_source_identity(record: Mapping[str, Any]) -> list[str]:
    """Return deterministic issues for a registered source/version record."""
    issues: list[str] = []
    required = (
        "tenant_id", "corpus_id", "source_document_id", "document_version_id",
        "source_filename", "source_sha256", "file_size_bytes", "page_count",
    )
    for field in required:
        if not _text(record.get(field)) and record.get(field) != 0:
            issues.append(f"missing:{field}")
    for field in ("tenant_id", "corpus_id", "source_document_id", "document_version_id"):
        if record.get(field) is not None and not _text(record.get(field)):
            issues.append(f"blank:{field}")
    digest = _text(record.get("source_sha256")).lower()
    if digest and not _SHA256.fullmatch(digest):
        issues.append("invalid:source_sha256")
    for field in ("file_size_bytes", "page_count"):
        value = record.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            issues.append(f"invalid:{field}")
    if record.get("page_count") == 0:
        issues.append("invalid:page_count_zero")
    source_ref = _text(record.get("source_object_uri") or record.get("source_object_name"))
    if not source_ref:
        issues.append("missing:source_object_reference")
    elif not _SAFE_SOURCE_REF.match(source_ref):
        issues.append("invalid:source_object_reference")
    if record.get("tenant_id") and record.get("source_object_uri"):
        uri = _text(record["source_object_uri"])
        if uri.startswith("s3://") and f"/{record['tenant_id']}/" not in f"{uri}/":
            issues.append("scope:source_object_outside_tenant")
    return sorted(set(issues))


def verify_source_bytes(record: Mapping[str, Any], source: bytes) -> list[str]:
    """Verify bytes against identity metadata without persisting or exposing them."""
    issues = validate_source_identity(record)
    expected_hash = _text(record.get("source_sha256")).lower()
    expected_size = record.get("file_size_bytes")
    if expected_hash and sha256_bytes(source) != expected_hash:
        issues.append("mismatch:source_sha256")
    if isinstance(expected_size, int) and len(source) != expected_size:
        issues.append("mismatch:file_size_bytes")
    return sorted(set(issues))


def duplicate_groups(records: Iterable[Mapping[str, Any]], *, near_threshold: float = 0.995) -> dict[str, list[str]]:
    """Return exact and near duplicate groups without choosing a canonical revision.

    Groups are keyed by ``exact:<hash>`` or ``near:<stable pair hash>``.  Near
    duplicates are only advisory; callers must retain distinct versions until
    revision/applicability review proves they are equivalent.
    """
    rows = [record for record in records if _text(record.get("source_document_id"))]
    groups: dict[str, list[str]] = {}
    by_hash: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        digest = _text(row.get("source_sha256")).lower()
        if _SHA256.fullmatch(digest):
            by_hash[digest].append(_text(row["source_document_id"]))
    for digest, ids in sorted(by_hash.items()):
        if len(ids) > 1:
            groups[f"exact:{digest}"] = sorted(set(ids))

    # Compare supplied normalized fingerprints, never raw document text.
    fingerprinted = [
        row for row in rows
        if _text(row.get("normalized_fingerprint"))
    ]
    for index, left in enumerate(fingerprinted):
        for right in fingerprinted[index + 1 :]:
            if left.get("document_version_id") == right.get("document_version_id"):
                continue
            score = SequenceMatcher(
                None,
                _text(left["normalized_fingerprint"]).casefold(),
                _text(right["normalized_fingerprint"]).casefold(),
            ).ratio()
            if score >= near_threshold:
                pair = sorted((_text(left["source_document_id"]), _text(right["source_document_id"])))
                key = "near:" + hashlib.sha256("|".join(pair).encode()).hexdigest()[:16]
                groups[key] = pair
    return groups


def audit_pages(pages: Iterable[Mapping[str, Any]], *, page_count: int) -> list[str]:
    """Check one record per physical page and classify rather than drop odd pages."""
    issues: list[str] = []
    rows = list(pages)
    if not isinstance(page_count, int) or page_count < 1:
        return ["invalid:page_count"]
    numbers = [row.get("physical_page") for row in rows]
    if len(rows) != page_count:
        issues.append("missing:page_records")
    if any(not isinstance(number, int) for number in numbers):
        issues.append("invalid:physical_page")
    if len(set(numbers)) != len(numbers):
        issues.append("duplicate:physical_page")
    expected = set(range(1, page_count + 1))
    actual = {number for number in numbers if isinstance(number, int)}
    if actual != expected:
        issues.append("mismatch:physical_page_coverage")
    for row in rows:
        number = row.get("physical_page")
        if isinstance(number, int) and not 1 <= number <= page_count:
            issues.append("invalid:physical_page_bounds")
        rotation = row.get("rotation", 0)
        if isinstance(rotation, bool) or not isinstance(rotation, int) or rotation % 90:
            issues.append("invalid:rotation")
        if row.get("image_only") and not row.get("classification"):
            issues.append("missing:image_only_classification")
        if _text(row.get("text_sha256")) and not _SHA256.fullmatch(_text(row["text_sha256"])):
            issues.append("invalid:text_sha256")
    return sorted(set(issues))


def audit_text_integrity(pages: Iterable[Mapping[str, Any]]) -> list[str]:
    """Detect text hazards while preserving empty/image-only pages as records."""
    issues: list[str] = []
    texts = [_text(row.get("text")) for row in pages]
    for index, text in enumerate(texts, start=1):
        if "\x00" in text:
            issues.append(f"page:{index}:nul_character")
        if "\ufffd" in text:
            issues.append(f"page:{index}:replacement_character")
        if text and not text.isprintable() and sum(not char.isspace() for char in text) > 10:
            issues.append(f"page:{index}:control_character")
    nonempty = [text for text in texts if text]
    if len(nonempty) >= 3:
        repeated = max(nonempty.count(text) for text in set(nonempty))
        if repeated == len(nonempty):
            issues.append("suspicious:all_pages_same_text")
    return sorted(set(issues))


def validate_page_provenance(
    chunks: Iterable[Mapping[str, Any]],
    *,
    source_sha256: str,
    page_count: int,
    parser_identity: str,
) -> list[str]:
    """Validate citation-bearing chunk provenance without reading chunk text."""
    issues: list[str] = []
    if not _SHA256.fullmatch(_text(source_sha256)):
        return ["invalid:source_sha256"]
    if not _text(parser_identity):
        issues.append("missing:parser_identity")
    seen: set[str] = set()
    for chunk in chunks:
        chunk_id = _text(chunk.get("chunk_id") or chunk.get("id"))
        if not chunk_id:
            issues.append("missing:chunk_id")
        elif chunk_id in seen:
            issues.append("duplicate:chunk_id")
        seen.add(chunk_id)
        for field in ("source_document_id", "document_version_id", "page_from", "page_to", "page_text_sha256"):
            if chunk.get(field) in (None, ""):
                issues.append(f"missing:{field}")
        if _text(chunk.get("page_text_sha256")) and not _SHA256.fullmatch(_text(chunk["page_text_sha256"])):
            issues.append("invalid:page_text_sha256")
        if chunk.get("source_sha256") != source_sha256:
            issues.append("mismatch:chunk_source_sha256")
        start, end = chunk.get("page_from"), chunk.get("page_to")
        if not isinstance(start, int) or not isinstance(end, int) or not 1 <= start <= end <= page_count:
            issues.append("invalid:chunk_page_range")
        if chunk.get("parser_identity") != parser_identity:
            issues.append("mismatch:parser_identity")
    return sorted(set(issues))
