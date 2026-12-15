import json
from types import SimpleNamespace

import pytest

import scripts.benchmark.audit_current_chunk_content as audit_module


def _targets():
    return [{
        "case_id": f"case-{i}", "node_id": "claim-1", "chunk_id": f"chunk-{i % 3}",
        "source_document_id": "doc-1", "document_version_id": "ver-1", "page": 4,
    } for i in range(5)]


def test_exact_content_audit_hashes_payload_without_returning_text(monkeypatch):
    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def retrieve(self, **kwargs):
            return [SimpleNamespace(id="chunk-0", payload={
                "source_document_id": "doc-1", "document_version_id": "ver-1",
                "page_from": 4, "page_to": 4, "is_active": True,
                "content": "private source text",
            })]

    monkeypatch.setattr(audit_module, "QdrantClient", FakeClient)
    monkeypatch.setattr(audit_module, "settings", SimpleNamespace(qdrant_url="http://test"))
    monkeypatch.setattr(audit_module, "collection_name", lambda corpus: f"{corpus}-chunks")
    result = audit_module.audit(_targets(), corpus_id="manuals_vendor_keyence")
    assert result["facet_reference_count"] == 5
    assert result["unique_chunk_id_count"] == 3
    assert result["retrieved_count"] == 1
    assert result["content_hash_count"] == 1
    assert "private source text" not in str(result)
    assert result["rows"][0]["content_sha256"]
    assert len(result["rows"][0]["facet_references"]) == 2
    assert result["rows"][0]["binding_matches"] is True
    assert "content" not in result["rows"][0]


def test_content_audit_accepts_authoritative_variable_scope(monkeypatch):
    monkeypatch.setattr(audit_module, "QdrantClient", lambda **kwargs: SimpleNamespace(retrieve=lambda **kwargs: []))
    monkeypatch.setattr(audit_module, "settings", SimpleNamespace(qdrant_url="http://test"))
    monkeypatch.setattr(audit_module, "collection_name", lambda corpus: f"{corpus}-chunks")
    scope = {"schema": "bounded-current-chunk-content-targets-v1", "corpus_id": "c1", "targets": _targets()[:2]}
    result = audit_module.audit(scope, corpus_id="c1")
    assert result["facet_reference_count"] == 2
    assert result["unique_chunk_id_count"] == 2


def test_content_audit_rejects_mismatched_document_version_and_page(monkeypatch):
    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def retrieve(self, **kwargs):
            return [SimpleNamespace(id="chunk-0", payload={
                "source_document_id": "other-doc", "document_version_id": "other-ver",
                "page_from": 9, "page_to": 9, "content": "private",
            })]
    monkeypatch.setattr(audit_module, "QdrantClient", FakeClient)
    monkeypatch.setattr(audit_module, "settings", SimpleNamespace(qdrant_url="http://test"))
    monkeypatch.setattr(audit_module, "collection_name", lambda corpus: corpus)
    result = audit_module.audit(_targets()[:1], corpus_id="c1")
    assert result["rows"][0]["binding_matches"] is False
    assert {"source_document_id", "document_version_id", "page"} <= {
        item.rsplit(": ", 1)[-1] for item in result["rows"][0]["binding_rejections"]
    }


def test_content_audit_rejects_malformed_target_before_store_call(monkeypatch):
    called = False
    def unexpected(**kwargs):
        nonlocal called
        called = True
        return SimpleNamespace(retrieve=lambda **kwargs: [])
    monkeypatch.setattr(audit_module, "QdrantClient", unexpected)
    with pytest.raises(ValueError, match="missing required binding fields"):
        audit_module.audit([{"case_id": "case-1", "node_id": "claim-1", "chunk_id": "chunk-1"}], corpus_id="c1")
    assert called is False


def test_content_audit_rejects_scope_corpus_mismatch(monkeypatch):
    with pytest.raises(ValueError, match="corpus_id does not match"):
        audit_module.audit({"corpus_id": "wrong", "targets": _targets()[:1]}, corpus_id="c1")


def test_atomic_output_and_collision(tmp_path):
    output = tmp_path / "audit.json"
    payload = {"schema": "test", "source_text_emitted": False}
    audit_module._write_atomic_no_replace(output, payload)
    assert json.loads(output.read_text()) == payload
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        audit_module._write_atomic_no_replace(output, {"changed": True})
    assert json.loads(output.read_text()) == payload


def test_content_audit_rejects_duplicate_facet_binding(monkeypatch):
    with pytest.raises(ValueError, match="duplicates case_id/node_id"):
        audit_module.audit(_targets()[:1] * 2, corpus_id="c1")


def test_content_audit_rejects_duplicate_or_unbounded_targets():
    try:
        audit_module.audit([], corpus_id="manuals_vendor_keyence")
    except ValueError as exc:
        assert "must not be empty" in str(exc)
    else:
        raise AssertionError("bounded audit must reject an empty target list")
