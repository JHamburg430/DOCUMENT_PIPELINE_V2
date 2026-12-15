import importlib.util
from pathlib import Path


def _module():
    path = Path(__file__).resolve().parents[2] / "scripts/benchmark/reconcile_source_artifact_cases.py"
    spec = importlib.util.spec_from_file_location("source_case_reconcile_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_reconcile_classifies_page_and_term_contracts_without_text():
    module = _module()
    candidate = {
        "corpus_id": "corpus",
        "fixture_immutable": True,
        "thresholds_immutable": True,
        "cases": [{
            "case_id": "case-1",
            "source_filename": "m.pdf",
            "original_contract": {"document_ids": ["doc-1"], "expected_pages": [2], "expected_terms": ["term"]},
        }],
    }
    audit = {"schema": "bounded-preflight-source-artifact-audit-v1", "documents": [{
        "document_id": "doc-1", "source_object": {
            "recorded_sha256_matches": True, "recorded_size_matches": True,
            "stat_size_matches_download": True, "found": True, "actual_page_count": 2,
            "expected_pages_in_range": [2], "term_page_matches": {"term": [2]},
        },
    }]}
    result = module.reconcile(candidate, audit)
    assert result["classification_counts"] == {"source_page_term_cooccurrence_supported_facet_unverified": 1}
    assert "term" in result["cases"][0]["term_page_matches"]
    assert "documentation" not in str(result)


def test_reconcile_does_not_turn_missing_mapping_into_pass():
    module = _module()
    result = module.reconcile({"corpus_id": "c", "fixture_immutable": True, "cases": [{"case_id": "x", "original_contract": {"document_ids": ["missing"]}}]}, {"schema": "bounded-preflight-source-artifact-audit-v1", "documents": []})
    assert result["cases"][0]["classification"] == "missing_or_ambiguous_source_document_mapping"
