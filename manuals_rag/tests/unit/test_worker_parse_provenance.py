from types import SimpleNamespace

from apps.worker_ingest.main import _parser_provenance


def test_parse_provenance_records_actual_parser_and_unknown_build_identity(monkeypatch):
    monkeypatch.setenv("DOCLING_ALLOW_FALLBACK", "false")
    result = SimpleNamespace(
        docling_artifact={"parser": "docling_batched", "ocr_used": False},
    )
    provenance = _parser_provenance(result)
    assert provenance["actual_parser"] == "docling_batched"
    assert provenance["fallback_used"] is False
    assert provenance["fallback_allowed"] is False
    assert provenance["build_identity"] is None
    assert provenance["build_identity_status"] == "unknown_not_recorded"


def test_parse_provenance_marks_explicit_fallback(monkeypatch):
    monkeypatch.setenv("DOCLING_ALLOW_FALLBACK", "true")
    result = SimpleNamespace(
        docling_artifact={"parser": "pymupdf_fallback"},
    )
    provenance = _parser_provenance(result)
    assert provenance["actual_parser"] == "pymupdf_fallback"
    assert provenance["fallback_used"] is True
    assert provenance["fallback_allowed"] is True
