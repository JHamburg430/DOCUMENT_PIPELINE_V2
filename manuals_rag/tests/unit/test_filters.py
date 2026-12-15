from manuals_rag_retrieval.query_analysis import analyze_query
from manuals_rag_retrieval.retriever import build_filters


def test_build_filters_adds_active_default_without_query_identifier_filters():
    filters = build_filters("How do I set up KV-8000?", {})
    assert filters["is_active"] is True
    assert "product_models" not in filters
    assert "part_numbers" not in filters


def test_build_filters_does_not_add_document_selection_filters_from_query():
    filters = build_filters("LJ-X8080 z axis repeatability", {})
    assert filters == {"is_active": True}


def test_build_filters_preserves_explicit_request_filters():
    filters = build_filters("LJ-X8080 z axis repeatability", {"product_models": "LJ-X8080"})
    assert filters["product_models"] == "LJ-X8080"
    assert filters["is_active"] is True
    assert "part_numbers" not in filters


def test_query_analysis_identifies_requested_datasheet_kind_without_structured_term_routing():
    analysis = analyze_query("What is the voltage spec for CA-EN100U datasheet?")
    assert analysis.requested_doc_kind == "datasheet"
    assert "spec_lookup" not in analysis.query_types
    assert analysis.preferred_chunk_types == []


def test_query_analysis_keeps_value_query_terms_for_embedding_alignment():
    analysis = analyze_query("In LJ-S8000, what value is given for 1-line cross-section area?")
    assert "spec_lookup" not in analysis.query_types
    assert analysis.preferred_chunk_types == []
    assert "1-line" in analysis.normalized_terms


def test_query_analysis_keeps_axis_terms_for_alignment():
    analysis = analyze_query("LJ-X8080 z axis repeatability")
    assert analysis.query_types == ["general"]
    assert analysis.preferred_chunk_types == []
    assert "z" in analysis.normalized_terms
    assert "axis" in analysis.normalized_terms
    assert "repeatability" in analysis.normalized_terms


def test_query_analysis_does_not_attach_single_vendor_manufacturer_filters():
    analysis = analyze_query("keyence setup guide")
    assert not hasattr(analysis, "manufacturer")
    assert analysis.filter_strictness == "loose"


def test_query_analysis_does_not_treat_quantitative_how_as_procedure():
    analysis = analyze_query(
        "On IV4-G120, how many objects are counted at one time when the count value is 9?"
    )

    assert "how_to" not in analysis.query_types
    assert "procedure_record" not in analysis.preferred_chunk_types


def test_query_analysis_treats_contextual_compact_identifier_as_model_not_error_code():
    analysis = analyze_query("How do I fix the uuu error on the W500?")

    assert analysis.product_model == "W500"
    assert analysis.product_identifiers == ["W500"]
    assert analysis.error_code is None
    assert {"how_to", "structured_lookup", "troubleshooting"}.issubset(analysis.query_types)
    assert "table_record" in analysis.preferred_chunk_types


def test_query_analysis_treats_stop_symptom_wording_as_troubleshooting():
    analysis = analyze_query("How do I stop the W500 display from pulsing?")

    assert {"how_to", "structured_lookup", "troubleshooting"}.issubset(analysis.query_types)
    assert "table_record" in analysis.preferred_chunk_types


def test_query_analysis_normalizes_field_service_alarm_shorthand_without_changing_model():
    analysis = analyze_query("CV-X482 err 13302 fix")

    assert {"troubleshooting", "structured_lookup"}.issubset(analysis.query_types)
    assert "table_record" in analysis.preferred_chunk_types
    assert "error" in analysis.normalized_terms
    assert analysis.product_model == "CV-X482"


def test_query_analysis_routes_calibration_limits_and_compatibility_shorthand():
    calibration = analyze_query("LR-T calib steps")
    limits = analyze_query("CV-X482 temp max")
    compatibility = analyze_query("XG-H1XA win10 compat")

    assert "how_to" in calibration.query_types
    assert "procedure_record" in calibration.preferred_chunk_types
    assert {"spec_lookup", "table_record"}.issubset(set(limits.query_types) | set(limits.preferred_chunk_types))
    assert "compatibility" in compatibility.query_types
    assert "compatibility" in compatibility.normalized_terms


def test_query_analysis_preserves_unknown_or_mistyped_product_names():
    analysis = analyze_query("LJ-X800O cfg ethernet")

    assert analysis.product_model == "LJ-X800O"
    assert analysis.product_identifiers == ["LJ-X800O"]
    assert "configuration" in analysis.normalized_terms


def test_build_filters_does_not_add_family_or_part_number_filters_from_query():
    family_filters = build_filters("Show the LJ-X series communication setup", {})
    assert family_filters == {"is_active": True}

    part_filters = build_filters("Which manual covers OP-88310 wiring?", {})
    assert part_filters == {"is_active": True}


def test_build_filters_does_not_add_menu_label_filters_from_query():
    filters = build_filters("When Change the trigger settings, what related [Step 2/3 Trigger Settings] detail should be used?", {})
    assert filters == {"is_active": True}


def test_query_analysis_routes_named_mode_alternatives_to_structured_tables():
    for query in (
        "How does the W500 Auto detection mode select the optimal setting?",
        "Which detection modes does the W500 Auto setting choose between?",
    ):
        analysis = analyze_query(query)

        assert "structured_lookup" in analysis.query_types
        assert "table_record" in analysis.preferred_chunk_types
        assert analysis.product_model == "W500"
        assert analysis.error_code is None
