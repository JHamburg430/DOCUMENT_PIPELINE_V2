from manuals_rag_evals.source_claim_contract import compare_claims, validate_source_claim


def test_source_claim_accepts_supported_typed_fact() -> None:
    result = validate_source_claim(
        {
            "subject": "wiring",
            "predicate": "use",
            "object": "80 C",
            "value": "80",
            "unit": "C",
            "scope": "LJ-S8000",
            "polarity": "positive",
        },
        "For LJ-S8000 wiring, use a wire with an 80 C or higher temperature rating.",
    )
    assert result["supported"] is True
    assert result["missing_fields"] == []


def test_source_claim_rejects_wrong_relation_or_scope() -> None:
    result = validate_source_claim(
        {"subject": "wiring", "predicate": "requires", "object": "80 C", "scope": "LJ-S8000"},
        "For LJ-S8000 wiring, use a wire with an 80 C or higher temperature rating.",
    )
    assert result["supported"] is False
    assert "predicate" in result["missing_fields"]


def test_source_claim_rejects_invalid_polarity_without_guessing() -> None:
    result = validate_source_claim(
        {"subject": "EtherCAT", "predicate": "allowed", "object": "PROFINET", "polarity": "maybe"},
        "EtherCAT cannot be used with PROFINET.",
    )
    assert result["supported"] is False
    assert "polarity_invalid" in result["missing_fields"]


def test_claim_comparison_does_not_equate_missing_relation() -> None:
    result = compare_claims(
        {"subject": "EtherCAT", "predicate": "cannot be used with", "object": "PROFINET"},
        {"subject": "EtherCAT", "object": "PROFINET"},
    )
    assert result["matched"] is False
    assert result["mismatches"]["predicate"]["observed"] == ""
