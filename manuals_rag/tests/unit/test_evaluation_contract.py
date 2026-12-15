from manuals_rag_evals.evaluation_contract import (
    bind_evidence,
    score_answer_claim_contract,
    score_evidence_contract,
)
from manuals_rag_evals.retrieval_eval import RetrievalEvalCase, score_search_results


def _case(**updates):
    values = {
        "case_id": "contract-1",
        "query": "What voltage is required?",
        "source_document_id": "doc-1",
        "document_version_id": "ver-1",
        "source_chunk_id": "chunk-1",
        "source_title": "Manual",
        "source_filename": "manual.pdf",
        "chunk_type": "spec_record",
        "section_path": "Power",
        "page_from": 4,
        "page_to": 4,
        "expected_terms": ["24 VDC"],
        "expected_snippet": "Voltage: 24 VDC",
        "generation_method": "unit",
        "source_metadata": {},
        "evaluation_contract_enabled": True,
        "expected_facets": [
            {
                "facet_id": "voltage",
                "label": "power voltage",
                "expected_chunk_ids": ["chunk-1"],
                "expected_document_ids": ["doc-1"],
                "expected_terms": ["24 VDC"],
                "required": True,
            }
        ],
        "require_provenance": True,
        "min_recall_at_k": 1.0,
    }
    values.update(updates)
    return RetrievalEvalCase(**values)


def _result(**updates):
    value = {
        "chunk_id": "chunk-1",
        "source_document_id": "doc-1",
        "document_version_id": "ver-1",
        "pages": [4],
        "content": "Power supply voltage: 24 VDC.",
        "metadata": {"chunk_type": "spec_record"},
    }
    value.update(updates)
    return value


def test_contract_requires_facet_provenance_and_page_identity():
    evaluation = score_evidence_contract(_case(), [_result()])

    assert evaluation["passed"] is True
    assert evaluation["recall_at_k"] == 1.0
    assert evaluation["matched_facets"][0]["checks"]["provenance_present"] is True


def test_contract_rejects_same_terms_from_wrong_document_or_page():
    evaluation = score_evidence_contract(
        _case(),
        [_result(chunk_id="other", source_document_id="doc-2", pages=[99])],
    )

    assert evaluation["passed"] is False
    assert "required_facet_missing" in evaluation["failure_reasons"]
    assert "minimum_recall_not_met" in evaluation["failure_reasons"]


def test_contract_rejects_same_chunk_from_wrong_document_version():
    evaluation = score_evidence_contract(
        _case(expected_version_ids=["ver-2"]),
        [_result(document_version_id="ver-1")],
    )

    assert evaluation["passed"] is False
    assert "wrong_document_version" in evaluation["failure_reasons"]
    assert evaluation["version_failures"] == ["voltage"]


def test_contract_rejects_forbidden_conflicting_evidence():
    evaluation = score_evidence_contract(
        _case(must_not_terms=["110 VAC"]),
        [_result(content="Power supply voltage: 24 VDC, not 110 VAC.")],
    )

    assert evaluation["passed"] is False
    assert "forbidden_or_conflicting_evidence" in evaluation["failure_reasons"]


def test_contract_term_matching_does_not_accept_short_token_inside_unrelated_word():
    evaluation = score_evidence_contract(
        _case(
            expected_facets=[
                {
                    "facet_id": "status",
                    "label": "status",
                    "expected_terms": ["ng"],
                    "required": True,
                }
            ]
        ),
        [_result(content="The engineering guide describes the setup.")],
    )

    assert evaluation["passed"] is False
    assert "required_facet_missing" in evaluation["failure_reasons"]


def test_page_constrained_facet_requires_document_provenance():
    case = _case(
        require_provenance=False,
        expected_facets=[
            {
                "facet_id": "voltage",
                "label": "power voltage",
                "expected_pages": [4],
                "expected_terms": ["24 VDC"],
                "required": True,
            }
        ],
    )
    result = _result(source_document_id="", document_version_id="", pages=[4])

    evaluation = score_evidence_contract(case, [result])

    assert evaluation["passed"] is False
    assert "provenance_missing_or_wrong_page" in evaluation["failure_reasons"]


def test_retrieval_score_exposes_contract_failure_without_hiding_legacy_diagnostics():
    evaluation = score_search_results(
        _case(),
        [_result(chunk_id="wrong", source_document_id="doc-2", pages=[4])],
    )

    assert evaluation["passed"] is False
    assert evaluation["failure_category"] == "evaluation_contract_failed"
    assert evaluation["evaluation_contract"]["enabled"] is True


def test_answer_claim_contract_is_deterministic():
    case = _case(expected_claims=["24 VDC"], answer_must_not_contain=["110 VAC"])

    passed = score_answer_claim_contract(case, {"answer": "Use 24 VDC."})
    failed = score_answer_claim_contract(case, {"answer": "Use 110 VAC."})

    assert passed["passed"] is True
    assert failed["passed"] is False
    assert failed["missing_claims"] == ["24 VDC"]


def test_evidence_binding_accepts_source_equivalent_chunk_but_reports_history_mismatch():
    item = {
        "chunk_id": "historical-chunk",
        "source_document_id": "doc-1",
        "document_version_id": "ver-1",
        "expected_pages": [4],
        "facet_id": "voltage",
        "expected_terms": ["24 VDC"],
        "snippet": "Power supply voltage: 24 VDC.",
    }
    binding = bind_evidence(
        item,
        {
            "chunk_id": "replacement-chunk",
            "source_document_id": "doc-1",
            "document_version_id": "ver-1",
            "pages": [4],
            "content": "Power supply voltage: 24 VDC.",
        },
    )

    assert binding.accepted is True
    assert binding.historical_chunk_match is False
    assert binding.checks["document_match"] is True

    evaluation = score_evidence_contract(_case(), [{
        "chunk_id": "replacement-chunk",
        "source_document_id": "doc-1",
        "document_version_id": "ver-1",
        "pages": [4],
        "content": "Power supply voltage: 24 VDC.",
        "metadata": {"chunk_type": "spec_record"},
    }])
    assert evaluation["passed"] is True
    assert evaluation["historical_chunk_mismatches"] == ["voltage"]


def test_evidence_binding_rejects_wrong_scope_page_facet_and_broad_citation():
    item = {
        "chunk_id": "expected",
        "source_document_id": "doc-1",
        "document_version_id": "ver-1",
        "expected_pages": [4],
        "facet_id": "voltage",
        "expected_terms": ["24 VDC"],
        "snippet": "Power supply voltage: 24 VDC.",
    }
    wrong = bind_evidence(
        item,
        {
            "chunk_id": "replacement",
            "source_document_id": "doc-2",
            "document_version_id": "ver-2",
            "pages": [4, 5, 6, 7],
            "content": "Power supply current: 24 VDC.",
            "metadata": {"facet_id": "current"},
        },
    )

    assert wrong.accepted is False
    assert {
        "wrong_document",
        "wrong_version",
        "wrong_or_broad_page",
        "wrong_facet",
    }.issubset(set(wrong.reasons))


def test_evidence_binding_rejects_partial_list_wrong_model_relation_and_conflict():
    item = {
        "chunk_id": "expected",
        "source_document_id": "doc-1",
        "document_version_id": "ver-1",
        "expected_pages": [12],
        "facet_id": "compatible_protocols",
        "expected_model": "MODEL-A",
        "required_relation": "cannot be used with EtherCAT",
        "expected_terms": ["EtherNet/IP", "PROFINET", "EtherCAT"],
        "snippet": "EtherNet/IP and PROFINET cannot be used with EtherCAT.",
        "must_not_terms": ["MODEL-B"],
    }
    result = bind_evidence(
        item,
        {
            "chunk_id": "replacement",
            "source_document_id": "doc-1",
            "document_version_id": "ver-1",
            "pages": [12],
            "content": "MODEL-B EtherNet/IP cannot be used with EtherCAT.",
            "metadata": {"facet_id": "compatible_protocols", "model": "MODEL-B"},
        },
    )

    assert result.accepted is False
    assert "wrong_model_scope" in result.reasons
    assert "insufficient_or_partial_semantic_support" in result.reasons
    assert "conflicting_evidence" in result.reasons


def test_phase_anchor_rejects_nearby_wrong_page_duplicate():
    item = {
        "source_document_id": "doc-1",
        "document_version_id": "ver-1",
        "expected_pages": [125],
        "facet_id": "before_correction_field",
        "expected_terms": ["current", "measurement", "before", "correction"],
        "expected_snippet": "enter the current measurement values in the [Before Correction] field.",
    }
    wrong_page = bind_evidence(
        item,
        {
            "source_document_id": "doc-1",
            "document_version_id": "ver-1",
            "pages": [124, 125, 126],
            "content": "enter the current measurement values in the [Before Correction] field.",
        },
    )
    assert wrong_page.accepted is False
    assert "wrong_or_broad_page" in wrong_page.reasons


def test_directional_relationship_requires_source_unit_direction_and_polarity():
    item = {
        "source_document_id": "doc-1",
        "document_version_id": "ver-1",
        "expected_pages": [12],
        "facet_id": "protocol_compatibility",
        "expected_snippet": "EtherNet/IP and EtherCAT cannot be used in conjunction with PROFINET.",
        "expected_terms": ["EtherNet/IP", "EtherCAT", "cannot", "PROFINET"],
    }
    reversed_result = bind_evidence(
        item,
        {
            "source_document_id": "doc-1",
            "document_version_id": "ver-1",
            "pages": [12],
            "content": "EtherNet/IP and PROFINET cannot be used in conjunction with EtherCAT.",
        },
    )
    positive_result = bind_evidence(
        item,
        {
            "source_document_id": "doc-1",
            "document_version_id": "ver-1",
            "pages": [12],
            "content": "EtherNet/IP and EtherCAT can be used with PROFINET.",
        },
    )
    assert reversed_result.accepted is False
    assert "unsupported_relation" in reversed_result.reasons
    assert positive_result.accepted is False
    assert "unsupported_relation" in positive_result.reasons
