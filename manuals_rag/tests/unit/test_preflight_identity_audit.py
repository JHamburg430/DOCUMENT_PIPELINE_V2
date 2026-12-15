import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


def _module():
    path = Path(__file__).resolve().parents[2] / "scripts/benchmark/audit_preflight_identity_scope.py"
    spec = importlib.util.spec_from_file_location("identity_audit_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _scope():
    return {
        "schema": "bounded-preflight-identity-audit-v1",
        "corpus_id": "manuals_vendor_keyence",
        "case_ids": ["case-1"],
        "document_ids": ["doc-1"],
        "document_version_ids": ["version-1"],
        "chunk_ids": ["chunk-1"],
        "required_ingestion_ids": ["ingest-1"],
    }


def test_scope_validation_enforces_corpus_and_bounds():
    module = _module()
    assert module.validate_scope(_scope(), "manuals_vendor_keyence")["chunk_ids"] == ["chunk-1"]
    with pytest.raises(module.AuditInputError, match="corpus_id"):
        module.validate_scope(_scope(), "other")
    oversized = _scope() | {"case_ids": [f"case-{i}" for i in range(49)]}
    with pytest.raises(module.AuditInputError, match="48-case"):
        module.validate_scope(oversized, "manuals_vendor_keyence")


def test_qdrant_payload_is_provenance_only():
    module = _module()
    payload = {
        "source_document_id": "doc-1",
        "document_version_id": "version-1",
        "page_from": 4,
        "page_to": 5,
        "content": "must not be emitted",
        "source_quote": "must not be emitted",
    }
    result = module.sanitize_qdrant_payload(payload, point_id="chunk-1")
    assert result == {
        "point_id": "chunk-1",
        "source_document_id": "doc-1",
        "document_version_id": "version-1",
        "page_from": 4,
        "page_to": 5,
    }


def test_audit_uses_bounded_read_helpers_and_keeps_output_noncontent(monkeypatch):
    module = _module()
    monkeypatch.setattr(module, "_postgres_audit", lambda *_args, **_kwargs: {"documents": [], "versions": [], "chunks": []})
    monkeypatch.setattr(module, "_qdrant_audit", lambda *_args, **_kwargs: {"collection": "manuals_vendor_keyence_chunks", "chunk_points": [], "document_samples": []})
    result = module.audit(_scope(), corpus_id="manuals_vendor_keyence", timeout_ms=1000, row_cap=8, point_cap=8)
    assert result["limits"] == {"statement_timeout_ms": 1000, "postgres_rows": 8, "qdrant_points": 8}
    assert "content" not in str(result)
    assert "source_quote" not in str(result)
