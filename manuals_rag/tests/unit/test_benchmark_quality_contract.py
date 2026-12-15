"""Benchmark-quality gates for the frozen agent evaluation bank.

These tests intentionally exercise only evaluation fixtures and schema
contracts.  They do not call retrieval, ingestion, models, Qdrant, or the UI.
The purpose is to prevent a numerically large benchmark from hiding missing
question families or weak provenance expectations.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from manuals_rag_evals.agent_eval_schema import (
    ExpectedEvidenceGraph,
    attach_expected_evidence_graph,
)
from manuals_rag_evals.evaluation_contract import score_evidence_contract
from manuals_rag_evals.retrieval_eval import RetrievalEvalCase


BANK = Path(__file__).parents[1] / "fixtures" / "agentic_retrieval_eval_matrix_v1.jsonl"


def _cases() -> list[dict]:
    return [json.loads(line) for line in BANK.read_text(encoding="utf-8").splitlines() if line]


def test_frozen_bank_has_required_case_families_and_honest_baseline_counts():
    """The current bank must retain every required family before expansion."""

    cases = _cases()
    counts = Counter(case["expected_evidence_graph"]["category"] for case in cases)

    # These are coverage floors, not a claim that the bank is production-ready.
    assert len(cases) >= 48
    assert counts["single_hop_control"] >= 8
    assert counts["cross_document"] >= 5
    assert counts["dependent_multi_hop"] >= 5
    assert counts["exact_structured_lookup"] >= 5
    assert counts["conflicting_evidence"] >= 2
    assert counts["unanswerable"] >= 1

    for case in cases:
        RetrievalEvalCase(**case)
        graph = ExpectedEvidenceGraph.model_validate(case["expected_evidence_graph"])
        if graph.expected_outcome == "answerable":
            assert graph.answer_requires, case["case_id"]
            assert case["page_from"] > 0
            assert case["page_to"] >= case["page_from"]


def test_table_cases_require_structured_fields_and_page_identity():
    """Table/spec cases must assert a bounded, inspectable source location."""

    cases = [
        case
        for case in _cases()
        if case["chunk_type"] in {"table_record", "spec_record"}
        and case["expected_evidence_graph"]["expected_outcome"] == "answerable"
    ]
    assert len(cases) >= 5
    for case in cases:
        assert case["expected_terms"], case["case_id"]
        assert case["expected_snippet"], case["case_id"]
        assert case["page_from"] > 0, case["case_id"]
        assert case["page_to"] >= case["page_from"], case["case_id"]
        assert case["expected_evidence_graph"]["answer_requires"]


def test_cross_document_cases_require_distinct_claim_scope():
    """Cross-document answers cannot be represented by one unscoped claim."""

    cases = [
        case
        for case in _cases()
        if case["expected_evidence_graph"]["category"] == "cross_document"
    ]
    assert len(cases) >= 5
    for case in cases:
        document_ids = {
            document_id
            for node in case["expected_evidence_graph"]["nodes"]
            for document_id in node.get("expected_document_ids", [])
        }
        assert len(document_ids) >= 2, case["case_id"]
        assert all(node.get("expected_terms") for node in case["expected_evidence_graph"]["nodes"])


def test_ambiguous_and_unanswerable_cases_are_explicit_abstention_contracts():
    """Ambiguous scope and absent evidence must not be scored as ordinary misses."""

    cases = _cases()
    ambiguous = [
        case
        for case in cases
        if case["expected_evidence_graph"]["category"] == "conflicting_evidence"
    ]
    unanswerable = [
        case
        for case in cases
        if case["expected_evidence_graph"]["category"] == "unanswerable"
    ]
    assert len(ambiguous) >= 2
    assert unanswerable
    for case in [*ambiguous, *unanswerable]:
        graph = case["expected_evidence_graph"]
        assert graph["expected_outcome"] == "insufficient", case["case_id"]
        assert graph["mode"] == "abstain", case["case_id"]
        assert graph["answer_requires"] == [], case["case_id"]


def test_dependent_cases_require_ordered_hop_edges():
    cases = [
        case
        for case in _cases()
        if case["expected_evidence_graph"]["category"] == "dependent_multi_hop"
    ]
    assert len(cases) >= 5
    for case in cases:
        graph = ExpectedEvidenceGraph.model_validate(case["expected_evidence_graph"])
        assert graph.mode == "dependent"
        assert any(node.depends_on for node in graph.nodes), case["case_id"]


@pytest.mark.parametrize(
    "dimension,case",
    [
        (
            "paraphrase",
            {
                "case_id": "quality-paraphrase",
                "query": "Which supply voltage should I use?",
                "source_document_id": "doc-1",
                "document_version_id": "ver-1",
                "source_chunk_id": "chunk-1",
                "source_title": "Power manual",
                "source_filename": "power.pdf",
                "chunk_type": "spec_record",
                "section_path": "Power",
                "page_from": 4,
                "page_to": 4,
                "expected_terms": ["24 VDC"],
                "expected_snippet": "Power supply voltage: 24 VDC",
                "generation_method": "curated_paraphrase",
                "source_metadata": {"benchmark_dimension": "paraphrase"},
            },
        ),
        (
            "scope_conflict",
            {
                "case_id": "quality-scope-conflict",
                "query": "What voltage applies to Model A?",
                "source_document_id": "doc-a",
                "document_version_id": "ver-a",
                "source_chunk_id": "chunk-a",
                "source_title": "Model A manual",
                "source_filename": "model-a.pdf",
                "chunk_type": "spec_record",
                "section_path": "Power",
                "page_from": 4,
                "page_to": 4,
                "expected_terms": ["24 VDC"],
                "expected_snippet": "Model A power supply voltage: 24 VDC",
                "generation_method": "curated_scope_conflict",
                "source_metadata": {"benchmark_dimension": "scope_conflict"},
                "must_not_terms": ["110 VAC"],
            },
        ),
    ],
)
def test_expansion_dimensions_are_schema_valid_and_contract_bound(dimension: str, case: dict):
    """New dimensions must carry source identity, page identity, and terms."""

    enriched = attach_expected_evidence_graph(case)
    assert enriched["source_metadata"]["benchmark_dimension"] == dimension
    assert enriched["expected_evidence_graph"]["answer_requires"]
    assert enriched["require_provenance"] is True
    assert enriched["expected_facets"][0]["expected_terms"] == case["expected_terms"]

    parsed = RetrievalEvalCase(**enriched)
    result = {
        "chunk_id": "chunk-a" if dimension == "scope_conflict" else "chunk-1",
        "source_document_id": "doc-a" if dimension == "scope_conflict" else "doc-1",
        "document_version_id": "ver-a" if dimension == "scope_conflict" else "ver-1",
        "pages": [4],
        "content": case["expected_snippet"],
        "metadata": {},
    }
    score = score_evidence_contract(parsed, [result])
    assert score["passed"] is True

    if dimension == "scope_conflict":
        wrong_scope = {
            **result,
            "chunk_id": "chunk-b",
            "source_document_id": "doc-b",
            "document_version_id": "ver-b",
            "content": "Model B power supply voltage: 110 VAC",
        }
        rejected = score_evidence_contract(parsed, [wrong_scope])
        assert rejected["passed"] is False
        assert "required_facet_missing" in rejected["failure_reasons"]
