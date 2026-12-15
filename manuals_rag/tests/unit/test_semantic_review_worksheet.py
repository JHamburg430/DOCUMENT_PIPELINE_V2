import json
from pathlib import Path

from scripts.benchmark.validate_semantic_review_worksheet import _case_digest, validate
from scripts.benchmark.build_semantic_review_worksheet import _facet_contracts


def test_facet_contracts_preserve_distinct_pages_for_dependent_lookup():
    case = {
        "page_from": 30, "page_to": 30,
        "expected_evidence": [
            {"chunk_id": "cable", "source_document_id": "doc", "page_from": 30, "page_to": 30},
            {"chunk_id": "description", "source_document_id": "doc", "page_from": 664, "page_to": 664},
        ],
        "expected_evidence_graph": {"nodes": [
            {"node_id": "claim_1", "expected_chunk_ids": ["cable"], "expected_terms": ["op-26487"]},
            {"node_id": "claim_2", "expected_chunk_ids": ["description"], "expected_terms": ["straight"]},
        ]},
    }
    facets = _facet_contracts(case)
    assert facets[0]["expected_pages"] == [30]
    assert facets[1]["expected_pages"] == [664]


def test_review_worksheet_rejects_missing_coverage_and_preserves_contract(tmp_path):
    fixture = tmp_path / "fixture.jsonl"
    case = {
        "case_id": "case-1",
        "query": "What is the value?",
        "expected_outcome": "answerable",
        "expected_terms": ["value"],
        "expected_snippet": "value: 1",
        "source_document_id": "doc-1",
        "document_version_id": "ver-1",
        "page_from": 4,
        "page_to": 4,
        "source_filename": "manual.pdf",
        "expected_evidence_graph": {"mode": "single", "expected_outcome": "answerable"},
    }
    fixture.write_text(json.dumps(case) + "\n", encoding="utf-8")
    worksheet = tmp_path / "worksheet.jsonl"
    worksheet.write_text(json.dumps({
        "case_id": "case-1",
        "original_case_sha256": _case_digest(case),
        "review_status": "reviewed-supported",
        "source_pdf_sha256": "a" * 64,
        "review_basis": "bounded source-page inspection",
        "source_document_id": "doc-1",
        "document_version_id": "ver-1",
        "verified_pages": [4],
        "facets_reviewed": ["value"],
        "source_text_emitted": False,
        "auto_approved": False,
    }) + "\n", encoding="utf-8")
    result = validate(fixture, worksheet, expected_fixture_sha256="b" * 64)
    assert result["passed"] is False
    assert "frozen fixture hash mismatch" in result["blockers"]


def test_review_worksheet_accepts_complete_non_abstention_row(tmp_path):
    fixture = tmp_path / "fixture.jsonl"
    case = {
        "case_id": "case-1", "query": "What is the value?", "expected_outcome": "answerable",
        "expected_terms": ["value"], "expected_snippet": "value: 1", "source_document_id": "doc-1",
        "document_version_id": "ver-1", "page_from": 4, "page_to": 4, "source_filename": "manual.pdf",
        "expected_evidence_graph": {"mode": "single", "expected_outcome": "answerable"},
    }
    fixture.write_text(json.dumps(case) + "\n", encoding="utf-8")
    worksheet = tmp_path / "worksheet.jsonl"
    worksheet.write_text(json.dumps({
        "case_id": "case-1", "original_case_sha256": _case_digest(case), "review_status": "reviewed-supported",
        "source_pdf_sha256": "a" * 64, "review_basis": "bounded source-page inspection",
        "source_document_id": "doc-1", "document_version_id": "ver-1", "verified_pages": [4],
        "facets_reviewed": ["value"], "source_text_emitted": False, "auto_approved": False,
    }) + "\n", encoding="utf-8")
    result = validate(fixture, worksheet)
    assert result["passed"] is True


def test_invented_controller_negative_scope_does_not_require_source_pdf(tmp_path):
    fixture = tmp_path / "fixture.jsonl"
    case = {
        "case_id": "invented", "query": "What is ZX-9999?", "expected_outcome": "insufficient",
        "expected_terms": [], "expected_snippet": "No evidence", "source_document_id": "",
        "document_version_id": "", "page_from": 0, "page_to": 0, "source_filename": "",
        "expected_evidence_graph": {"mode": "abstain", "expected_outcome": "insufficient", "nodes": []},
    }
    fixture.write_text(json.dumps(case) + "\n", encoding="utf-8")
    worksheet = tmp_path / "worksheet.jsonl"
    worksheet.write_text(json.dumps({
        "case_id": "invented", "original_case_sha256": _case_digest(case), "review_status": "reviewed-unsupported",
        "review_basis": "bounded negative corpus audit", "source_text_emitted": False, "auto_approved": False,
        "negative_contract_complete": True, "conflicting_evidence_count": 0,
        "negative_scope": {"scope_id": "manuals_vendor_keyence-active-v1", "bounded_queries": ["zx-9999", "quantum flux"]},
    }) + "\n", encoding="utf-8")
    result = validate(fixture, worksheet)
    assert result["passed"] is True
