from types import SimpleNamespace

import pytest

from manuals_rag_evals.quality_acceptance import (
    acceptance_gate,
    build_benchmark_manifest,
    build_reproducibility_fingerprint,
    compare_reproducibility_fingerprints,
    validate_benchmark_manifest,
    validate_citation,
    validate_retrieval_result,
    write_durable_audit,
)


def _case():
    return SimpleNamespace(
        expected_evidence=[{"facet_id": "power", "expected_document_ids": ["doc"], "expected_version_ids": ["v1"], "expected_pages": [4], "expected_terms": ["24 VDC"]}],
        expected_facets=[], expected_pages=[4], expected_version_ids=["v1"], require_provenance=True,
        min_recall_at_k=1.0, must_not_terms=[], excluded_document_ids=[], excluded_version_ids=[],
    )


def _result(**extra):
    return {"chunk_id": "chunk", "source_document_id": "doc", "document_version_id": "v1", "pages": [4], "content": "Power supply voltage: 24 VDC", **extra}


def test_retrieval_contract_covers_exact_semantic_and_structured_and_scope():
    assert validate_retrieval_result(_case(), [_result(metadata={"chunk_type": "table_record"})], dimension="exact")["passed"]
    assert validate_retrieval_result(_case(), [_result(metadata={"chunk_type": "table_record"})], dimension="semantic")["passed"]
    assert validate_retrieval_result(_case(), [_result(metadata={"chunk_type": "table_record"})], dimension="structured")["passed"]
    case = _case(); case.excluded_version_ids = ["v0"]
    assert validate_retrieval_result(case, [_result()], dimension="scope")["passed"]
    case.excluded_version_ids = ["v1"]
    assert "excluded_scope_retrieved" in validate_retrieval_result(case, [_result()], dimension="scope")["failure_reasons"]


def test_citation_requires_versioned_identity_and_matching_pages():
    source = {"document_id": "doc", "document_version_id": "v1", "chunk_id": "chunk", "page_from": 4, "page_to": 4, "source_pdf_sha256": "a" * 64}
    assert validate_citation(source, source=source)["passed"]
    assert "document_version_id_mismatch" in validate_citation({**source, "document_version_id": "v2"}, source=source)["errors"]


def test_reproducibility_detects_component_drift():
    kwargs = {"source_hashes": {"doc": "a"}, "parser": {"version": "1"}, "metadata": {"v": 1}, "graph": {"e": 1}, "index": {"count": 2}}
    first = build_reproducibility_fingerprint(**kwargs)
    second = build_reproducibility_fingerprint(**{**kwargs, "parser": {"version": "2"}})
    assert not compare_reproducibility_fingerprints(first, second)["passed"]
    assert "parser" in compare_reproducibility_fingerprints(first, second)["changed_components"]


def test_durable_audit_is_atomic_resumable_and_collision_safe(tmp_path):
    path = tmp_path / "audit.json"
    payload = write_durable_audit(path, scope_hash="a" * 64, completed=[{"id": "1"}], failed=[], status="partial")
    assert payload["complete"] is False and path.exists()
    with pytest.raises(FileExistsError):
        write_durable_audit(path, scope_hash="b" * 64, completed=[], failed=[], status="completed")


def test_benchmark_manifest_freezes_fixture_answers_thresholds_and_order():
    values = dict(fixture_bytes=b"fixture", expected_answers={"a": "x"}, thresholds={"recall": 1}, case_order=["a"])
    manifest = build_benchmark_manifest(**values)
    assert validate_benchmark_manifest(manifest, **values)["passed"]
    assert "case_order_sha256" in validate_benchmark_manifest(manifest, **{**values, "case_order": ["b"]})["mismatches"]


def test_acceptance_gate_blocks_without_all_prior_quality_gates_and_ui_version():
    statuses = {f"DQ-{number:02d}": True for number in range(1, 22)}
    assert acceptance_gate(statuses, ui_visible=True, run_version="run-1")["passed"]
    statuses["DQ-20"] = False
    result = acceptance_gate(statuses, ui_visible=False, run_version=None)
    assert result["evaluation_allowed"] is False
    assert {"DQ-20", "ui_visible", "run_version"} <= set(result["missing"])
