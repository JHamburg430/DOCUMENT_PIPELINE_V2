import importlib.util
from pathlib import Path


def _module():
    path = Path(__file__).resolve().parents[2] / "scripts/benchmark/prepare_preflight_reconciliation.py"
    spec = importlib.util.spec_from_file_location("reconciliation_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_candidate_preserves_fixture_contract_and_marks_checksum_gap():
    module = _module()
    report = {
        "run_id": "preflight-1",
        "corpus_preflight": {
            "cases": [
                {
                    "case_id": "bad",
                    "status": "corpus_mismatch",
                    "expected_pages": [10],
                    "required_ingestion_identity": ["old-run"],
                    "missing_chunks": ["old-chunk"],
                    "warnings": ["expected_chunks_not_in_active_corpus"],
                },
                {"case_id": "ready", "status": "ready"},
            ]
        },
    }
    cases = [
        {
            "case_id": "bad",
            "source_filename": "manual.pdf",
            "source_document_id": "doc-1",
            "document_version_id": "version-1",
            "source_chunk_id": "old-chunk",
            "expected_terms": ["term"],
        }
    ]
    audit = {
        "schema": "bounded-preflight-identity-audit-result-v1",
        "corpus_id": "manuals_vendor_keyence",
        "postgres": {"documents": [], "versions": [], "chunks": []},
        "qdrant": {"chunk_points": []},
    }
    result = module.build_candidate(report, cases, audit)
    assert result["fixture_immutable"] is True
    assert result["thresholds_immutable"] is True
    assert result["source_checksums_available"] is False
    assert result["cases"][0]["source_checksum"] == "unavailable_in_frozen_fixture"
    assert result["cases"][0]["preflight_findings"]["missing_chunks"] == ["old-chunk"]


def test_candidate_preserves_fixture_page_and_scope_when_graph_has_no_nodes():
    module = _module()
    report = {"run_id": "preflight-1", "corpus_preflight": {"cases": [{"case_id": "case-1", "status": "corpus_mismatch"}]}}
    cases = [{
        "case_id": "case-1", "source_filename": "manual.pdf", "source_document_id": "doc-1",
        "document_version_id": "version-1", "page_from": 104, "page_to": 104,
        "expected_terms": ["contrast", "ng"], "retrieval_task": "conflicting_evidence",
        "expected_evidence_graph": {"mode": "abstain", "expected_outcome": "insufficient", "nodes": []},
        "source_metadata": {"product_model": "CV-X482", "version_label": "initial"},
    }]
    audit = {"schema": "audit", "corpus_id": "manuals_vendor_keyence", "postgres": {}, "qdrant": {}}
    result = module.build_candidate(report, cases, audit)
    assert result["cases"][0]["original_contract"]["expected_pages"] == [104]
    assert result["cases"][0]["source_scope"]["expected_graph_mode"] == "abstain"
    assert result["cases"][0]["source_scope"]["product_model"] == "CV-X482"
