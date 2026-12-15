import importlib.util
from pathlib import Path


def _module():
    path = Path(__file__).resolve().parents[2] / "scripts/benchmark/audit_preflight_source_artifacts.py"
    spec = importlib.util.spec_from_file_location("source_audit_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_uri_redaction_removes_query_and_invalid_values():
    module = _module()
    assert module._redact_uri("s3://bucket/path/file.pdf?X-Amz-Signature=secret") == "s3://bucket/path/file.pdf"
    assert module._redact_uri("not-a-uri") == "<invalid-or-non-s3-uri>"


def test_pdf_evidence_reports_hash_pages_and_terms_without_text(tmp_path):
    module = _module()
    fitz = __import__("pytest").importorskip("fitz")

    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "External trigger cross-section area documentation")
    data = pdf.tobytes()
    pdf.close()
    result = module._sha256_and_pdf_evidence(data, expected_pages={1, 3}, expected_terms=["external", "absent"])
    assert len(result["actual_sha256"]) == 64
    assert result["actual_file_size_bytes"] == len(data)
    assert result["actual_page_count"] == 1
    assert result["expected_pages_in_range"] == [1]
    assert result["expected_pages_missing_from_pdf_range"] == [3]
    assert result["term_page_matches"]["external"] == [1]
    assert result["term_page_matches"]["absent"] == []
    normalized = module._sha256_and_pdf_evidence(data, expected_pages={1}, expected_terms=["cross-sectionarea"])
    assert normalized["term_page_matches"]["cross-sectionarea"] == [1]
    assert normalized["term_match_modes"]["cross-sectionarea"] == "normalized_alphanumeric"
    assert "External trigger" not in str(result)
