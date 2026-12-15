from manuals_rag_evals.evidence_support import (
    aggregate_structured_terms,
    directional_relationship_supported,
    phase_scope_supported,
    relation_supported,
)


def _result(content: str, **metadata):
    return {
        "source_document_id": "doc-1",
        "document_version_id": "ver-1",
        "pages": [12],
        "content": content,
        "metadata": metadata,
    }


def test_relationship_requires_polarity_in_same_evidence_unit():
    item = {
        "required_relation": "cannot be used with",
        "required_polarity": "negative",
    }
    assert relation_supported(
        item, _result("EtherNet/IP cannot be used with PROFINET."),
        "EtherNet/IP cannot be used with PROFINET.",
    )
    assert not relation_supported(
        item, _result("EtherNet/IP and PROFINET are listed in this section."),
        "EtherNet/IP and PROFINET are listed in this section.",
    )


def test_directional_relationship_rejects_reversed_object_and_polarity():
    expected = "EtherNet/IP and EtherCAT cannot be used in conjunction with PROFINET."
    assert directional_relationship_supported(expected, expected)
    assert not directional_relationship_supported(
        expected,
        "EtherNet/IP and PROFINET cannot be used in conjunction with EtherCAT.",
    )
    assert not directional_relationship_supported(
        expected,
        "EtherNet/IP and EtherCAT can be used with PROFINET.",
    )


def test_snippet_relationship_requires_direction_inside_one_result():
    item = {
        "expected_snippet": "Controller A cannot be used in conjunction with Controller B.",
    }
    assert relation_supported(
        item,
        _result("Controller A cannot be used in conjunction with Controller B."),
        "Controller A cannot be used in conjunction with Controller B.",
    )
    assert not relation_supported(
        item,
        _result("Controller B cannot be used in conjunction with Controller A."),
        "Controller B cannot be used in conjunction with Controller A.",
    )


def test_structured_claim_metadata_is_checked_without_guessing_text_polarity():
    item = {"required_relation": "compatible with", "required_polarity": "positive"}
    result = _result(
        "EtherNet/IP and PROFINET.",
        source_claim={"predicate": "compatible with", "polarity": "positive"},
    )
    assert relation_supported(item, result, result["content"])

    wrong = {**result, "metadata": {"source_claim": {"predicate": "compatible with", "polarity": "negative"}}}
    assert not relation_supported(item, wrong, wrong["content"])


def test_phase_scope_prefers_explicit_metadata_and_rejects_after_correction():
    item = {"measurement_phase": "before_correction"}
    assert phase_scope_supported(item, _result("Value: 10 mm", measurement_phase="before_correction"), "Value: 10 mm")
    assert not phase_scope_supported(item, _result("Value: 10 mm", measurement_phase="after_correction"), "Value: 10 mm")
    assert phase_scope_supported(item, _result("Value before correction: 10 mm"), "Value before correction: 10 mm")


def test_phase_scope_can_be_derived_from_explicit_source_anchor_only():
    item = {"expected_snippet": "Enter the value in the [Before Correction] field."}
    assert phase_scope_supported(item, _result("Enter the value in the [Before Correction] field."), item["expected_snippet"])
    assert not phase_scope_supported(item, _result("Enter the value in the [After Correction] field."), "Enter the value in the [After Correction] field.")


def test_table_or_list_facet_can_combine_bounded_same_scope_records():
    item = {
        "evidence_mode": "structured_list",
        "chunk_type": "table_record",
        "expected_terms": ["MODEL-A", "24 VDC", "MODEL-B", "48 VDC"],
    }
    records = [
        _result("MODEL-A | 24 VDC", table_id="power-table"),
        _result("MODEL-B | 48 VDC", table_id="power-table"),
    ]
    supported, matched = aggregate_structured_terms(item, records)
    assert supported
    assert set(matched) == set(item["expected_terms"])


def test_table_or_list_facet_does_not_combine_documents():
    item = {
        "evidence_mode": "structured_list",
        "chunk_type": "table_record",
        "expected_terms": ["MODEL-A", "24 VDC"],
    }
    first = _result("MODEL-A", table_id="power-table")
    second = {**_result("24 VDC", table_id="power-table"), "source_document_id": "doc-2"}
    supported, _ = aggregate_structured_terms(item, [first, second])
    assert not supported
