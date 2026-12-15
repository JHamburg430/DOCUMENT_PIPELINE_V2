from __future__ import annotations

import hashlib

from manuals_rag_parsers.source_quality_contract import (
    audit_pages,
    audit_text_integrity,
    duplicate_groups,
    validate_page_provenance,
    validate_source_identity,
    verify_source_bytes,
)


def _record(source: bytes = b"pdf-bytes", **overrides):
    record = {
        "tenant_id": "tenant-1",
        "corpus_id": "manuals",
        "source_document_id": "doc-1",
        "document_version_id": "version-1",
        "source_filename": "manual.pdf",
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "file_size_bytes": len(source),
        "page_count": 2,
        "source_object_uri": "s3://originals/tenant-1/manual.pdf",
    }
    record.update(overrides)
    return record


def test_source_identity_requires_stable_scope_and_reference():
    assert validate_source_identity(_record()) == []
    assert "missing:document_version_id" in validate_source_identity(_record(document_version_id=""))
    assert "scope:source_object_outside_tenant" in validate_source_identity(
        _record(source_object_uri="s3://originals/other-tenant/manual.pdf")
    )


def test_source_bytes_hash_and_size_are_verified():
    record = _record()
    assert verify_source_bytes(record, b"pdf-bytes") == []
    assert "mismatch:source_sha256" in verify_source_bytes(record, b"changed")
    assert "mismatch:file_size_bytes" in verify_source_bytes(record, b"changed")


def test_duplicate_audit_keeps_exact_and_near_versions_visible():
    records = [
        _record(source_document_id="doc-a", document_version_id="v1"),
        _record(source_document_id="doc-b", document_version_id="v2"),
        _record(source_document_id="doc-c", document_version_id="v3", source_sha256="f" * 64,
                normalized_fingerprint="manual page one product model warning"),
        _record(source_document_id="doc-d", document_version_id="v4", source_sha256="e" * 64,
                normalized_fingerprint="manual page one product model warning "),
    ]
    groups = duplicate_groups(records)
    assert any(key.startswith("exact:") for key in groups)
    assert any(key.startswith("near:") for key in groups)
    assert set(next(value for key, value in groups.items() if key.startswith("exact:"))) == {"doc-a", "doc-b"}


def test_page_audit_accounts_for_every_page_and_classifies_image_pages():
    pages = [
        {"physical_page": 1, "text_sha256": "a" * 64, "rotation": 0, "text": "intro"},
        {"physical_page": 2, "text_sha256": "b" * 64, "rotation": 90, "text": "", "image_only": True, "classification": "diagram"},
    ]
    assert audit_pages(pages, page_count=2) == []
    assert "mismatch:physical_page_coverage" in audit_pages([pages[0]], page_count=2)
    assert "missing:image_only_classification" in audit_pages([{**pages[1], "classification": ""}], page_count=2)


def test_text_audit_fails_closed_on_corruption_but_allows_empty_image_page():
    issues = audit_text_integrity([{"text": "valid"}, {"text": ""}, {"text": "bad\ufffd"}, {"text": "bad\x00"}])
    assert "page:3:replacement_character" in issues
    assert "page:4:nul_character" in issues


def test_page_provenance_requires_version_hash_and_parser_identity():
    source_hash = "c" * 64
    chunks = [{
        "id": "chunk-1", "source_document_id": "doc-1", "document_version_id": "v1",
        "page_from": 1, "page_to": 2, "page_text_sha256": "d" * 64,
        "source_sha256": source_hash, "parser_identity": "parser@abc123",
    }]
    assert validate_page_provenance(chunks, source_sha256=source_hash, page_count=2, parser_identity="parser@abc123") == []
    assert "mismatch:chunk_source_sha256" in validate_page_provenance(
        [{**chunks[0], "source_sha256": "e" * 64}], source_sha256=source_hash, page_count=2, parser_identity="parser@abc123"
    )

