from manuals_rag_evals.agent_eval import (
    AGENT_EVALUATION_LAYERS,
    _equivalent_chunk_ids,
    _expected_term_matches_answer,
    _relation_grounding,
    _result_preserves_expected_evidence,
    score_agent_run,
)


def _strict_binding_case():
    return {
        "case_id": "strict-binding",
        "query": "What voltage does MODEL-A need?",
        "source_document_id": "doc-1",
        "document_version_id": "ver-1",
        "source_chunk_id": "historical",
        "page_from": 4,
        "page_to": 4,
        "expected_terms": ["24 VDC"],
        "expected_evidence": [{
            "chunk_id": "historical",
            "source_document_id": "doc-1",
            "document_version_id": "ver-1",
            "page_from": 4,
            "page_to": 4,
            "facet_id": "power_voltage",
            "expected_terms": ["24 VDC"],
            "snippet": "MODEL-A power supply voltage: 24 VDC.",
        }],
        "evaluation_contract_enabled": True,
    }


def _strict_binding_trace(chunk_id="replacement"):
    return {
        "sufficient": True,
        "plan": {"mode": "single", "hops": [{"hop_id": "one", "depends_on": []}]},
        "evidence_ledger": {"one": {
            "required": True,
            "sufficient": True,
            "strategy": "hybrid",
            "chunk_ids": [chunk_id],
        }},
        "cost": {},
    }


def test_agent_grounding_uses_strict_binding_for_equivalent_chunk():
    result = score_agent_run(
        _strict_binding_case(),
        trace=_strict_binding_trace(),
        results=[{
            "chunk_id": "replacement",
            "source_document_id": "doc-1",
            "document_version_id": "ver-1",
            "pages": [4],
            "content": "MODEL-A power supply voltage: 24 VDC.",
            "metadata": {"facet_id": "power_voltage"},
        }],
        answer={"answer": "MODEL-A power supply voltage is 24 VDC.", "citations": [{"chunk_id": "replacement"}]},
    )

    assert result["cells"]["candidate_recall"]["status"] == "pass"
    assert result["cells"]["grounded_answer"]["status"] == "pass"


def test_agent_grounding_rejects_strict_binding_from_wrong_document():
    result = score_agent_run(
        _strict_binding_case(),
        trace=_strict_binding_trace(),
        results=[{
            "chunk_id": "replacement",
            "source_document_id": "wrong-doc",
            "document_version_id": "ver-1",
            "pages": [4],
            "content": "MODEL-A power supply voltage: 24 VDC.",
            "metadata": {"facet_id": "power_voltage"},
        }],
        answer={"answer": "MODEL-A power supply voltage is 24 VDC.", "citations": [{"chunk_id": "replacement"}]},
    )

    assert result["cells"]["candidate_recall"]["status"] == "fail"
    assert result["cells"]["grounded_answer"]["status"] == "fail"


def test_agent_grounding_accepts_verified_support_for_logical_expected_chunk():
    case = {
        "case_id": "logical-expected-chunk",
        "query": "Where is the pre-correction value entered?",
        "source_document_id": "doc-1",
        "expected_evidence_graph": {
            "mode": "single",
            "category": "single_hop_control",
            "expected_outcome": "answerable",
            "nodes": [{
                "node_id": "claim_1",
                "claim": "Enter the current measurement in the Before Correction field.",
                "expected_chunk_ids": ["logical-case-id"],
                "expected_terms": ["current", "measurement", "before", "correction"],
                "required": True,
            }],
            "answer_requires": ["claim_1"],
        },
        "expected_terms": ["current", "measurement", "before", "correction"],
        "evaluation_contract_enabled": True,
    }
    actual_chunk = "verified-atomic-chunk"
    trace = {
        "sufficient": True,
        "plan": {"mode": "single", "hops": [{"hop_id": "one", "depends_on": []}]},
        "evidence_ledger": {"one": {
            "required": True,
            "sufficient": True,
            "chunk_ids": ["logical-case-id", actual_chunk],
            "verified_chunk_ids": [actual_chunk],
            "assessment": {"supporting_chunk_ids": [actual_chunk]},
        }},
        "cost": {},
    }
    result = score_agent_run(
        case,
        trace=trace,
        results=[{
            "chunk_id": actual_chunk,
            "source_document_id": "doc-1",
            "pages": [101],
            "content": "Enter the current measurement values in the Before Correction field.",
        }],
        answer={
            "answer": "Enter the current measurement values in the Before Correction field.",
            "citations": [{"chunk_id": actual_chunk}],
        },
    )

    assert result["cells"]["grounded_answer"]["status"] == "pass"


def test_equivalence_accepts_long_verbatim_passage_from_another_manual_edition():
    snippet = (
        "Install this product so that the path of the laser beam is not at the same "
        "height as that of human eye."
    )
    result = {
        "source_document_id": "user-manual-edition",
        "pages": [8],
        "content": f"Safety precautions. {snippet} Follow all local requirements.",
        "metadata": {"chunk_type": "atomic_text"},
    }

    assert _result_preserves_expected_evidence(
        result,
        source_document_id="instruction-manual-edition",
        expected_pages={2},
        snippet=snippet,
    )


def test_equivalence_rejects_short_cross_document_numeric_match():
    assert not _result_preserves_expected_evidence(
        {
            "source_document_id": "different-model-manual",
            "pages": [4],
            "content": "Operating ambient temperature: 0 to 40 degrees C",
            "metadata": {"chunk_type": "table_record"},
        },
        source_document_id="expected-model-manual",
        expected_pages={4},
        snippet="Operating ambient temperature: 0 to 40 degrees C",
    )


def test_equivalence_accepts_near_verbatim_same_document_spec_on_another_page():
    assert _result_preserves_expected_evidence(
        {
            "source_document_id": "lr-t-manual",
            "pages": [23],
            "content": "Sensor: to-controller cable (4-pin M12 connector type)",
            "metadata": {"chunk_type": "spec_record"},
        },
        source_document_id="lr-t-manual",
        expected_pages={15},
        snippet="Sensor-to-controller cable (4-pin M12 connector type models)",
        query="What connector type is used for the LR-T sensor-to-controller cable?",
    )


def test_equivalence_rejects_reordered_same_document_terms_on_another_page():
    assert not _result_preserves_expected_evidence(
        {
            "source_document_id": "lr-t-manual",
            "pages": [23],
            "content": "M12 models use a cable with a 4-pin controller connector.",
            "metadata": {"chunk_type": "spec_record"},
        },
        source_document_id="lr-t-manual",
        expected_pages={15},
        snippet="Sensor-to-controller cable (4-pin M12 connector type models)",
        query="What connector type is used for the LR-T sensor-to-controller cable?",
    )


def test_structured_equivalence_accepts_cross_page_duplicate_cell():
    expected = (
        "Column headers: Scaling Target; Row headers: Position X Minimum.Absolute Measured Value; "
        "Cell value: -; Row: 16; Column: 6"
    )
    result = {
        "source_document_id": "doc-a",
        "pages": [15],
        "content": expected.replace("Row: 16", "Row: 15"),
        "metadata": {"chunk_type": "table_record"},
    }

    assert _result_preserves_expected_evidence(
        result,
        source_document_id="doc-a",
        expected_pages={16},
        snippet=expected,
    )


def test_structured_equivalence_accepts_cross_page_exact_property_reference():
    expected = (
        'Image Enhance | Image Enhance | Input.ImageEnhancement | See "Image Enhance" '
        "Category: unrelated following row Input.Limit.Average.Max.Enable"
    )
    result = {
        "source_document_id": "doc-a",
        "pages": [1703],
        "content": (
            "Column headers: Options > Label; Row headers: Image Enhance > "
            'Input.ImageEnhancement; Cell value: Refer to "Image Enhance".; Row: 5; Column: 3'
        ),
        "metadata": {"chunk_type": "table_record"},
    }

    assert _result_preserves_expected_evidence(
        result,
        source_document_id="doc-a",
        expected_pages={1548},
        snippet=expected,
    )


def test_structured_equivalence_accepts_complete_mu_n11_analog_output_row():
    expected = "Current output [4 - 20mA] Voltage output [0 - 10V] (only for MU-N11)"
    result = {
        "source_document_id": "mu-n-doc",
        "pages": [1],
        "content": (
            "Model: Analog output I/O; MU-N11: Current output/Voltage output selectable, "
            "Current output: 4 to 20 mA, Voltage output: 0 to 10 V; MU-N12: -"
        ),
        "metadata": {"chunk_type": "table_record"},
    }

    assert _result_preserves_expected_evidence(
        result,
        source_document_id="mu-n-doc",
        expected_pages={4},
        snippet=expected,
        query="Which analog output type should I select for the MU-N11 model?",
    )


def test_structured_equivalence_rejects_cross_page_different_cell_value():
    result = {
        "source_document_id": "doc-a",
        "pages": [22],
        "content": (
            "Column headers: Lower Limit Value; Row headers: Display Settings > Green > "
            "Input.Graphic.Region.Mask.ColorFail.Green; Cell value: 1; Row: 5; Column: 5"
        ),
        "metadata": {"chunk_type": "table_record"},
    }

    assert not _result_preserves_expected_evidence(
        result,
        source_document_id="doc-a",
        expected_pages={11},
        snippet=(
            "Column headers: Lower Limit Value; Row headers: Display Settings > Green > "
            "Input.Graphic.Region.Mask.ColorFail.Green; Cell value: 0; Row: 5; Column: 5"
        ),
    )


def test_structured_equivalence_accepts_compact_row_group_and_normalized_cell():
    result = {
        "source_document_id": "doc-a",
        "pages": [3],
        "content": (
            "Column headers: LJ-S015; Row headers: Measurement range (Z); "
            "Cell value: ±4 mm (F.S. = 8 mm); Row: 2; Column: 2"
        ),
        "metadata": {"chunk_type": "table_record"},
    }

    assert _result_preserves_expected_evidence(
        result,
        source_document_id="doc-a",
        expected_pages={3},
        snippet="LJ-S015: ±4 mm (F.S. = 8 mm)",
    )


def test_structured_equivalence_rejects_compact_row_group_with_different_value():
    result = {
        "source_document_id": "doc-a",
        "pages": [3],
        "content": (
            "Column headers: LJ-S015; Row headers: Measurement range (Z); "
            "Cell value: ±9 mm (F.S. = 18 mm); Row: 2; Column: 2"
        ),
        "metadata": {"chunk_type": "table_record"},
    }

    assert not _result_preserves_expected_evidence(
        result,
        source_document_id="doc-a",
        expected_pages={3},
        snippet="LJ-S015: ±4 mm (F.S. = 8 mm)",
    )


def test_structured_equivalence_accepts_exact_value_for_nested_column_path():
    result = {
        "source_document_id": "doc-a",
        "pages": [45],
        "content": (
            "Column headers: CV-X472 > CV-X452; "
            "Row headers: Control input > External trigger input; "
            "Cell value: 4 points (2 of which support special function assignment) "
            "Input rating: 26.4 V max., 3 mAmin, can select from simultaneous/individual "
            "capture with up to 4 cameras.; Row: 1; Column: 3"
        ),
        "metadata": {"chunk_type": "table_record"},
    }

    assert _result_preserves_expected_evidence(
        result,
        source_document_id="doc-a",
        expected_pages={45},
        snippet=(
            "CV-X452: 4 points (2 of which support special function assignment) "
            "Input rating: 26.4 V max., 3 mAmin, can select from simultaneous/individual "
            "capture with up to 4 cameras."
        ),
    )


def test_structured_equivalence_accepts_pipe_row_group_and_normalized_cell():
    result = {
        "source_document_id": "doc-a",
        "pages": [1],
        "content": (
            "Column headers: CA-U5; Row headers: Input conditions > Rated input voltage; "
            "Cell value: 85 to 264 VAC 47 to 63 Hz, 110 to 370 VDC *1; Row: 1; Column: 2"
        ),
        "metadata": {"chunk_type": "table_record"},
    }

    assert _result_preserves_expected_evidence(
        result,
        source_document_id="doc-a",
        expected_pages={1},
        snippet=(
            "Input conditions | Rated input voltage | 85 to 264 VAC 47 to 63 Hz, "
            "110 to 370 VDC *1\n"
            "Input conditions | Rated input current | 3.9 A max."
        ),
    )


def test_structured_equivalence_rejects_pipe_row_group_neighboring_cell():
    result = {
        "source_document_id": "doc-a",
        "pages": [1],
        "content": (
            "Column headers: CA-U5; Row headers: Input conditions > Rated input current; "
            "Cell value: 3.9 A max.; Row: 3; Column: 2"
        ),
        "metadata": {"chunk_type": "table_record"},
    }

    assert not _result_preserves_expected_evidence(
        result,
        source_document_id="doc-a",
        expected_pages={1},
        snippet=(
            "Input conditions | Rated input voltage | 85 to 264 VAC 47 to 63 Hz, "
            "110 to 370 VDC *1"
        ),
    )


def test_structured_equivalence_accepts_lr_tb2000_detecting_range_atomic_cell():
    result = {
        "chunk_id": "normalized-range-cell",
        "source_document_id": "doc-lr-t",
        "pages": [7],
        "content": (
            "Column headers: LR-TB2000 > - > LR-TB2000C > LR-TB2000CL; "
            "Row headers: Detectable distance; "
            'Cell value: 60 to 2000 mm 2.36" to 78.74" *2; Row: 2; Column: 4'
        ),
        "metadata": {"chunk_type": "table_record"},
    }

    assert _result_preserves_expected_evidence(
        result,
        source_document_id="doc-lr-t",
        expected_pages={1},
        snippet='Detecting distance: 60 to 2000 mm2.36" to 78.74"',
        query="What detecting distance range do LR-TB2000 laser sensors cover?",
    )


def test_structured_equivalence_rejects_lr_tb2000_range_with_wrong_model_or_value():
    base = {
        "source_document_id": "doc-lr-t",
        "pages": [7],
        "metadata": {"chunk_type": "table_record"},
    }
    snippet = 'Detecting distance: 60 to 2000 mm2.36" to 78.74"'
    query = "What detecting distance range do LR-TB2000 laser sensors cover?"

    wrong_model = {
        **base,
        "content": (
            "Column headers: LR-TB5000C; Row headers: Detectable distance; "
            'Cell value: 60 to 2000 mm 2.36" to 78.74"; Row: 2; Column: 4'
        ),
    }
    wrong_value = {
        **base,
        "content": (
            "Column headers: LR-TB2000; Row headers: Detectable distance; "
            'Cell value: 60 to 1500 mm 2.36" to 59.06"; Row: 2; Column: 4'
        ),
    }

    assert not _result_preserves_expected_evidence(
        wrong_model,
        source_document_id="doc-lr-t",
        expected_pages={1},
        snippet=snippet,
        query=query,
    )
    assert not _result_preserves_expected_evidence(
        wrong_value,
        source_document_id="doc-lr-t",
        expected_pages={1},
        snippet=snippet,
        query=query,
    )


def test_structured_equivalence_accepts_query_qualified_matrix_cell():
    case = {
        "query": "How many protection zones does the SZ-V04 multi-function model support?",
        "source_document_id": "doc-a",
        "source_chunk_id": "matrix-row",
        "page_from": 20,
        "page_to": 20,
        "expected_snippet": (
            "Protection zone | ✓ 2 zones | ✓ 1 zone | ✓ 1 zone | "
            "✓ 2 zones | ✓ 2 zones"
        ),
    }
    results = [
        {
            "chunk_id": "sz-v04-cell",
            "source_document_id": "doc-a",
            "pages": [20],
            "content": (
                "Column headers: SZ-V04 (X) > Multi-function; "
                "Row headers: Protection zone; Cell value: ✓ 2 zones; "
                "Row: 2; Column: 2"
            ),
            "metadata": {"chunk_type": "table_record"},
        }
    ]

    assert _equivalent_chunk_ids(case, results)["matrix-row"] == {"sz-v04-cell"}


def test_structured_equivalence_rejects_neighboring_matrix_model():
    case = {
        "query": "How many protection zones does the SZ-V04 multi-function model support?",
        "source_document_id": "doc-a",
        "source_chunk_id": "matrix-row",
        "page_from": 20,
        "page_to": 20,
        "expected_snippet": (
            "Protection zone | ✓ 2 zones | ✓ 1 zone | ✓ 1 zone | "
            "✓ 2 zones | ✓ 2 zones"
        ),
    }
    results = [
        {
            "chunk_id": "sz-v32-cell",
            "source_document_id": "doc-a",
            "pages": [20],
            "content": (
                "Column headers: SZ-V32 (X) > Multi-bank; "
                "Row headers: Protection zone; Cell value: ✓ 1 zone; "
                "Row: 2; Column: 3"
            ),
            "metadata": {"chunk_type": "table_record"},
        }
    ]

    assert _equivalent_chunk_ids(case, results)["matrix-row"] == set()


def test_structured_equivalence_accepts_exact_query_scoped_value_only_cell():
    case = {
        "query": "What is the maximum relative humidity for the WM-6025 operating ambient conditions?",
        "source_document_id": "wm-doc",
        "source_chunk_id": "row-group",
        "page_from": 2,
        "page_to": 2,
        "expected_snippet": "Max. 80% RH (no condensation)",
    }
    results = [
        {
            "chunk_id": "humidity-cell",
            "source_document_id": "wm-doc",
            "pages": [1],
            "content": (
                "Column headers: WM-6025; Row headers: Camera unit > Environmental resistance > "
                "Operating ambient humidity; Cell value: Max. 80% RH (no condensation); "
                "Row: 15; Column: 4"
            ),
            "metadata": {"chunk_type": "table_record"},
        }
    ]

    assert _equivalent_chunk_ids(case, results)["row-group"] == {"humidity-cell"}


def test_structured_equivalence_rejects_value_only_cell_without_exact_query_scope():
    base_case = {
        "query": "What is the maximum relative humidity for the WM-6025 operating ambient conditions?",
        "source_document_id": "wm-doc",
        "source_chunk_id": "row-group",
        "page_from": 2,
        "page_to": 2,
        "expected_snippet": "Max. 80% RH (no condensation)",
    }
    result = {
        "chunk_id": "wrong-cell",
        "source_document_id": "wm-doc",
        "pages": [1],
        "content": (
            "Column headers: WM-9999; Row headers: Storage ambient humidity; "
            "Cell value: Max. 80% RH (no condensation); Row: 16; Column: 4"
        ),
        "metadata": {"chunk_type": "table_record"},
    }

    assert _equivalent_chunk_ids(base_case, [result])["row-group"] == set()


def test_cross_document_equivalence_does_not_inherit_first_document_pages():
    case = {
        "source_document_id": "first-doc",
        "page_from": 1963,
        "page_to": 1963,
        "expected_evidence": [
            {
                "chunk_id": "expected-cause",
                "source_document_id": "second-doc",
                "field": "cause",
                "expected_terms": ["memory", "error", "occurred", "sensor"],
                "snippet": "Column headers: Cause; Row headers: Sensor program damaged.",
            }
        ],
    }
    results = [
        {
            "chunk_id": "equivalent-cause",
            "source_document_id": "second-doc",
            "pages": [406],
            "content": (
                "Column headers: Cause; Row headers: Sensor internal memory reading has failed; "
                "Cell value: A memory read error occurred when the sensor started."
            ),
            "metadata": {"chunk_type": "table_record"},
        }
    ]

    assert _equivalent_chunk_ids(case, results)["expected-cause"] == {"equivalent-cause"}


def _case():
    return {
        "case_id": "dependent",
        "query": "Which cable, then what orientation?",
        "retrieval_task": "multi_step_retrieval",
        "source_document_id": "doc-a",
        "expected_source_chunk_ids": ["identify", "orientation"],
        "expected_terms": ["op-26487", "straight"],
        "expected_evidence": [
            {"chunk_id": "identify", "source_document_id": "doc-a"},
            {"chunk_id": "orientation", "source_document_id": "doc-a"},
        ],
    }


def test_agent_evaluation_scores_each_requested_layer():
    trace = {
        "sufficient": True,
        "duration_ms": 1200,
        "plan": {
            "mode": "dependent",
            "hops": [
                {"hop_id": "one", "depends_on": []},
                {"hop_id": "two", "depends_on": ["one"]},
            ],
        },
        "evidence_ledger": {
            "one": {"required": True, "sufficient": True, "strategy": "sparse", "chunk_ids": ["identify"]},
            "two": {"required": True, "sufficient": True, "strategy": "structural", "chunk_ids": ["orientation"]},
        },
        "cost": {"retrieval_calls": 2, "llm_token_estimate": 300},
    }
    evaluation = score_agent_run(
        _case(),
        trace=trace,
        results=[{"chunk_id": "orientation", "source_document_id": "doc-a"}],
        answer={
            "answer": "The cable is OP-26487 and it is straight.",
            "citations": [{"chunk_id": "identify"}, {"chunk_id": "orientation"}],
        },
    )

    assert tuple(evaluation["cells"]) == AGENT_EVALUATION_LAYERS
    assert evaluation["passed"] is True


def test_answerable_grounding_rejects_answer_or_trace_insufficient_marker():
    trace = {
        "sufficient": True,
        "plan": {
            "mode": "dependent",
            "hops": [
                {"hop_id": "one", "depends_on": []},
                {"hop_id": "two", "depends_on": ["one"]},
            ],
        },
        "evidence_ledger": {
            "one": {"required": True, "sufficient": True, "strategy": "sparse", "chunk_ids": ["identify"]},
            "two": {"required": True, "sufficient": True, "strategy": "structural", "chunk_ids": ["orientation"]},
        },
        "cost": {},
    }
    answer = {
        "answer": "The cable is OP-26487 and it is straight.",
        "citations": [{"chunk_id": "identify"}, {"chunk_id": "orientation"}],
        "insufficient_evidence": True,
    }

    answer_marked = score_agent_run(
        _case(),
        trace=trace,
        results=[{"chunk_id": "orientation", "source_document_id": "doc-a"}],
        answer=answer,
    )
    trace_marked = score_agent_run(
        _case(),
        trace={**trace, "insufficient_evidence": True},
        results=[{"chunk_id": "orientation", "source_document_id": "doc-a"}],
        answer={**answer, "insufficient_evidence": False},
    )

    assert answer_marked["cells"]["grounded_answer"]["status"] == "fail"
    assert trace_marked["cells"]["grounded_answer"]["status"] == "fail"
    assert trace_marked["cells"]["grounded_answer"]["metrics"]["trace_insufficient_evidence"] is True


def test_measured_tokens_do_not_inherit_legacy_estimate_cap():
    trace = {
        "sufficient": True,
        "plan": {
            "mode": "dependent",
            "hops": [
                {"hop_id": "one", "depends_on": []},
                {"hop_id": "two", "depends_on": ["one"]},
            ],
        },
        "evidence_ledger": {
            "one": {"required": True, "sufficient": True, "strategy": "sparse", "chunk_ids": ["identify"]},
            "two": {"required": True, "sufficient": True, "strategy": "structural", "chunk_ids": ["orientation"]},
        },
        "cost": {"measured": True, "total_tokens": 4_001, "llm_token_estimate": 200},
    }
    evaluation = score_agent_run(
        _case(),
        trace=trace,
        results=[{"chunk_id": "orientation", "source_document_id": "doc-a"}],
        answer={
            "answer": "The cable is OP-26487 and it is straight.",
            "citations": [{"chunk_id": "identify"}, {"chunk_id": "orientation"}],
        },
    )

    cost_cell = evaluation["cells"]["latency_token_cost"]
    assert cost_cell["status"] == "pass"
    assert cost_cell["metrics"]["max_token_estimate"] == 4_000
    assert cost_cell["metrics"]["max_total_tokens"] is None
    assert cost_cell["metrics"]["applied_token_limit"] is None
    assert cost_cell["metrics"]["applied_token_metric"] == "total_tokens"


def test_measured_and_estimated_token_caps_are_independent():
    case = _case()
    case["source_metadata"] = {
        "max_agent_token_estimate": 100,
        "max_agent_total_tokens": 500,
    }
    base_trace = {
        "sufficient": True,
        "plan": {
            "mode": "dependent",
            "hops": [
                {"hop_id": "one", "depends_on": []},
                {"hop_id": "two", "depends_on": ["one"]},
            ],
        },
        "evidence_ledger": {
            "one": {"required": True, "sufficient": True, "strategy": "sparse", "chunk_ids": ["identify"]},
            "two": {"required": True, "sufficient": True, "strategy": "structural", "chunk_ids": ["orientation"]},
        },
    }
    answer = {
        "answer": "The cable is OP-26487 and it is straight.",
        "citations": [{"chunk_id": "identify"}, {"chunk_id": "orientation"}],
    }

    measured = score_agent_run(
        case,
        trace={**base_trace, "cost": {"measured": True, "total_tokens": 501, "llm_token_estimate": 1}},
        results=[{"chunk_id": "orientation", "source_document_id": "doc-a"}],
        answer=answer,
    )
    estimated = score_agent_run(
        case,
        trace={**base_trace, "cost": {"measured": False, "total_tokens": 1, "llm_token_estimate": 101}},
        results=[{"chunk_id": "orientation", "source_document_id": "doc-a"}],
        answer=answer,
    )

    measured_cell = measured["cells"]["latency_token_cost"]
    estimated_cell = estimated["cells"]["latency_token_cost"]
    assert measured_cell["status"] == "fail"
    assert measured_cell["metrics"]["applied_token_limit"] == 500
    assert estimated_cell["status"] == "fail"
    assert estimated_cell["metrics"]["applied_token_limit"] == 100


def test_expected_insufficient_allows_rejected_candidates_but_not_false_positive_output():
    case = {
        "case_id": "invented-model",
        "query": "What is the range of the invented model?",
        "retrieval_task": "unanswerable",
        "expected_evidence_graph": {
            "mode": "abstain",
            "category": "unanswerable",
            "expected_outcome": "insufficient",
            "nodes": [],
            "answer_requires": [],
        },
    }
    rejected_trace = {
        "sufficient": False,
        "plan": {"mode": "single", "hops": [{"hop_id": "lookup", "depends_on": []}]},
        "evidence_ledger": {
            "lookup": {
                "required": True,
                "sufficient": False,
                "strategy": "hybrid",
                "chunk_ids": ["wrong-model"],
                "assessment": {
                    "verification": {
                        "invalid_citation_ids": ["wrong-model"],
                        "out_of_scope_chunk_ids": ["wrong-model"],
                    }
                },
            }
        },
        "cost": {},
    }
    abstention = {
        "answer": "There is insufficient manual evidence for that model.",
        "citations": [],
        "insufficient_evidence": True,
    }

    correct = score_agent_run(case, trace=rejected_trace, results=[], answer=abstention)
    false_sufficient = score_agent_run(
        case,
        trace={**rejected_trace, "sufficient": True},
        results=[],
        answer=abstention,
    )
    cited_abstention = score_agent_run(
        case,
        trace=rejected_trace,
        results=[],
        answer={**abstention, "citations": [{"chunk_id": "wrong-model"}]},
    )

    assert correct["cells"]["evidence_sufficiency"]["status"] == "pass"
    assert correct["cells"]["evidence_sufficiency"]["metrics"]["unsupported"] == ["lookup"]
    assert false_sufficient["cells"]["evidence_sufficiency"]["status"] == "fail"
    assert cited_abstention["cells"]["grounded_answer"]["status"] == "fail"


def test_agent_evaluation_fails_sufficiency_for_verifier_scope_or_citation_violations():
    for field in ("invalid_citation_ids", "out_of_scope_chunk_ids"):
        trace = {
            "sufficient": True,
            "duration_ms": 1200,
            "plan": {
                "mode": "dependent",
                "hops": [
                    {"hop_id": "one", "depends_on": []},
                    {"hop_id": "two", "depends_on": ["one"]},
                ],
            },
            "evidence_ledger": {
                "one": {
                    "required": True,
                    "sufficient": True,
                    "strategy": "sparse",
                    "chunk_ids": ["identify"],
                    "assessment": {
                        "verification": {
                            "invalid_citation_ids": [],
                            "out_of_scope_chunk_ids": [],
                        }
                    },
                },
                "two": {
                    "required": True,
                    "sufficient": True,
                    "strategy": "structural",
                    "chunk_ids": ["orientation"],
                    "assessment": {
                        "verification": {
                            "invalid_citation_ids": [],
                            "out_of_scope_chunk_ids": [],
                        }
                    },
                },
            },
            "cost": {"retrieval_calls": 2, "llm_token_estimate": 300},
        }
        trace["evidence_ledger"]["one"]["assessment"]["verification"][field] = [
            "wrong-scope"
        ]
        evaluation = score_agent_run(
            _case(),
            trace=trace,
            results=[{"chunk_id": "orientation", "source_document_id": "doc-a"}],
            answer={
                "answer": "The cable is OP-26487 and it is straight.",
                "citations": [{"chunk_id": "identify"}, {"chunk_id": "orientation"}],
            },
        )

        assert evaluation["passed"] is False
        assert evaluation["cells"]["evidence_sufficiency"]["status"] == "fail"
        metric = (
            "verifier_invalid_citation_ids"
            if field == "invalid_citation_ids"
            else "verifier_out_of_scope_chunk_ids"
        )
        assert evaluation["cells"]["evidence_sufficiency"]["metrics"][metric] == [
            "wrong-scope"
        ]


def test_agent_evaluation_separates_candidate_recall_from_final_context_retention():
    trace = {
        "sufficient": True,
        "plan": {"mode": "dependent", "hops": [{"hop_id": "one", "depends_on": []}, {"hop_id": "two", "depends_on": ["one"]}]},
        "evidence_ledger": {
            "one": {"required": True, "sufficient": True, "strategy": "sparse", "chunk_ids": ["identify"]},
            "two": {"required": True, "sufficient": True, "strategy": "structural", "chunk_ids": ["orientation"]},
        },
        "cost": {},
    }
    evaluation = score_agent_run(
        _case(),
        trace=trace,
        results=[{"chunk_id": "other", "source_document_id": "doc-b"}],
        answer={"answer": "OP-26487 is straight.", "citations": [{"chunk_id": "orientation"}]},
    )

    assert evaluation["cells"]["candidate_recall"]["status"] == "pass"
    assert evaluation["cells"]["document_retention"]["status"] == "fail"


def test_agent_evaluation_accepts_retained_long_verbatim_duplicate_edition():
    snippet = "Short: range zoom type for short-range or space-saving installation needs"
    case = {
        "case_id": "duplicate-edition",
        "query": "Which zoom type is intended for short-range or space-saving installation?",
        "retrieval_task": "single_step_retrieval",
        "source_document_id": "instruction-manual",
        "source_chunk_id": "expected-warning",
        "page_from": 2,
        "page_to": 2,
        "expected_snippet": snippet,
        "expected_terms": ["short", "range", "zoom", "space", "saving", "installation"],
    }
    trace = {
        "sufficient": True,
        "plan": {"mode": "single", "hops": [{"hop_id": "one", "depends_on": []}]},
        "evidence_ledger": {
            "one": {
                "required": True,
                "sufficient": True,
                "strategy": "hybrid",
                "chunk_ids": ["duplicate-warning"],
            }
        },
        "cost": {},
    }
    evaluation = score_agent_run(
        case,
        trace=trace,
        results=[
            {
                "chunk_id": "duplicate-warning",
                "source_document_id": "user-manual",
                "pages": [8],
                "content": snippet,
                "metadata": {"chunk_type": "atomic_text"},
            }
        ],
        answer={
            "answer": "Use the Short range zoom type for short-range or space-saving installation.",
            "citations": [{"chunk_id": "duplicate-warning"}],
        },
    )

    assert evaluation["passed"] is True
    assert evaluation["cells"]["document_retention"]["status"] == "pass"
    assert evaluation["cells"]["document_retention"]["metrics"][
        "verbatim_equivalent_documents"
    ] == ["instruction-manual"]


def test_agent_evaluation_accepts_baseline_proven_cross_document_semantic_evidence():
    snippet = "Environmental resistance Operating ambient temperature 0 to +50°C (No freezing)"
    case = {
        "case_id": "iv4-temperature-duplicate-manual",
        "query": "What operating ambient temperature range is allowed for the IV4 Series without freezing?",
        "retrieval_task": "single_step_retrieval",
        "source_document_id": "iv4-source-manual",
        "source_chunk_id": "expected-temperature",
        "document_version_id": "iv4-source-version",
        "source_title": "IV4 Source Manual",
        "source_filename": "iv4-source.pdf",
        "chunk_type": "table_record",
        "section_path": "Specifications",
        "page_from": 2,
        "page_to": 2,
        "expected_terms": ["environmental", "resistance", "operating", "ambient", "0", "50"],
        "expected_snippet": snippet,
        "generation_method": "unit",
        "source_metadata": {"product_family": "IV4 Series"},
    }
    trace = {
        "sufficient": True,
        "plan": {"mode": "single", "hops": [{"hop_id": "one", "depends_on": []}]},
        "evidence_ledger": {
            "one": {
                "required": True,
                "sufficient": True,
                "strategy": "hybrid",
                "chunk_ids": ["duplicate-temperature"],
            }
        },
        "cost": {},
    }
    evaluation = score_agent_run(
        case,
        trace=trace,
        results=[
            {
                "chunk_id": "duplicate-temperature",
                "source_document_id": "iv4-duplicate-manual",
                "section_path": ["Specifications"],
                "content": snippet,
                "metadata": {"chunk_type": "table_record", "product_family": "IV4 Series"},
            }
        ],
        answer={
            "answer": (
                "For environmental resistance, the operating ambient temperature is 0 to "
                "+50°C, with no freezing."
            ),
            "citations": [{"chunk_id": "duplicate-temperature"}],
        },
    )

    assert evaluation["passed"] is True
    assert evaluation["cells"]["candidate_recall"]["status"] == "pass"
    assert evaluation["cells"]["document_retention"]["status"] == "pass"
    assert evaluation["cells"]["grounded_answer"]["status"] == "pass"


def test_agent_evaluation_accepts_baseline_proven_same_document_equivalent_chunk():
    case = {
        "case_id": "lj-x8000-disconnect-equivalent",
        "query": "Which devices must be disconnected before connecting the LJ-X8000 to a PLC?",
        "retrieval_task": "single_step_retrieval",
        "source_document_id": "lj-x8000-guide",
        "source_chunk_id": "expected-disconnect",
        "document_version_id": "lj-x8000-version",
        "source_title": "LJ-X8000 EtherNet/IP Guide",
        "source_filename": "lj-x8000.pdf",
        "chunk_type": "datasheet_record",
        "section_path": "PLC",
        "page_from": 3,
        "page_to": 3,
        "expected_terms": ["disconnect", "devices", "other", "x8000"],
        "expected_snippet": (
            "Disconnect all devices other than the LJ-X8000 and the PLC before connecting."
        ),
        "generation_method": "unit",
        "source_metadata": {"product_family": "LJ-X8000"},
    }
    trace = {
        "sufficient": True,
        "plan": {"mode": "single", "hops": [{"hop_id": "one", "depends_on": []}]},
        "evidence_ledger": {
            "one": {
                "required": True,
                "sufficient": True,
                "strategy": "hybrid",
                "chunk_ids": ["equivalent-disconnect"],
            }
        },
        "cost": {},
    }
    evaluation = score_agent_run(
        case,
        trace=trace,
        results=[
            {
                "chunk_id": "equivalent-disconnect",
                "source_document_id": "lj-x8000-guide",
                "section_path": ["PLC"],
                "pages": [3],
                "content": (
                    "To give priority to checking the EtherNet/IP connection, disconnect all "
                    "devices other than the LJ-X and the PLC from the hub."
                ),
                "metadata": {"chunk_type": "atomic_text"},
            }
        ],
        answer={
            "answer": (
                "For LJ-X8000, disconnect all devices other than the LJ-X and the PLC from the hub."
            ),
            "citations": [{"chunk_id": "equivalent-disconnect"}],
        },
    )

    assert evaluation["passed"] is True
    assert evaluation["cells"]["candidate_recall"]["status"] == "pass"
    assert evaluation["cells"]["document_retention"]["status"] == "pass"


def test_agent_evaluation_accepts_baseline_proven_applicable_table_evidence():
    snippet = (
        "Protection circuit | Protection against reverse power connection, power "
        "supply surge, output overcurrent, output surge, and reverse output connection"
    )
    case = {
        "case_id": "lr-t-protection-duplicate",
        "query": "Which protection circuits safeguard the LR-T laser sensor against reverse power connection and output surges?",
        "retrieval_task": "single_step_retrieval",
        "source_document_id": "lr-t-source",
        "source_chunk_id": "expected-protection",
        "document_version_id": "lr-t-version",
        "source_title": "LR-T Laser Sensor",
        "source_filename": "lr-t.pdf",
        "chunk_type": "table_record",
        "section_path": "Specifications",
        "page_from": 17,
        "page_to": 17,
        "expected_terms": ["protection", "circuit", "against", "reverse"],
        "expected_snippet": snippet,
        "generation_method": "unit",
        "source_metadata": {
            "product_family": "Laser Sensor",
            "identifier_tokens": ["LR-T", "LR-TB2000", "LR-TB5000"],
        },
    }
    duplicate_chunk = "duplicate-protection"
    trace = {
        "sufficient": True,
        "plan": {"mode": "single", "hops": [{"hop_id": "one", "depends_on": []}]},
        "evidence_ledger": {
            "one": {
                "required": True,
                "sufficient": True,
                "strategy": "hybrid",
                "chunk_ids": [duplicate_chunk],
            }
        },
        "cost": {},
    }
    evaluation = score_agent_run(
        case,
        trace=trace,
        results=[
            {
                "chunk_id": duplicate_chunk,
                "source_document_id": "lr-t-duplicate",
                "section_path": ["Specifications"],
                "content": (
                    "Column headers: Model > LR-TB5000 > LR-TB2000; Cell value: "
                    "Protection circuit Protection against reverse power connection, "
                    "power supply surges, output overcurrent, reverse output connection, "
                    "and output surge; Row: 14; Column: 0"
                ),
                "metadata": {
                    "chunk_type": "table_record",
                    "product_family": "Laser Sensor",
                    "identifier_tokens": ["LR-T", "LR-TB2000", "LR-TB5000"],
                },
            }
        ],
        answer={
            "answer": "The protection circuit guards against reverse power connection and output surge.",
            "citations": [{"chunk_id": duplicate_chunk}],
        },
    )

    assert evaluation["passed"] is True
    assert evaluation["cells"]["candidate_recall"]["status"] == "pass"
    assert evaluation["cells"]["document_retention"]["status"] == "pass"
    assert evaluation["cells"]["grounded_answer"]["status"] == "pass"


def _quantity_case():
    return {
        "case_id": "quantity-bindings",
        "query": "What voltage and current should I set?",
        "retrieval_task": "single_step_retrieval",
        "source_document_id": "doc-controller",
        "source_chunk_id": "setup-values",
        "expected_terms": ["voltage", "5", "current", "10"],
        "expected_snippet": "Set voltage to 5 volts and current to 10 amps.",
        "expected_evidence": [
            {
                "chunk_id": "setup-values",
                "source_document_id": "doc-controller",
                "snippet": "Set voltage to 5 volts and current to 10 amps.",
                "expected_terms": ["voltage", "5", "current", "10"],
            }
        ],
    }


def _quantity_trace():
    return {
        "sufficient": True,
        "plan": {"mode": "single", "hops": [{"hop_id": "one", "depends_on": []}]},
        "evidence_ledger": {
            "one": {
                "required": True,
                "sufficient": True,
                "strategy": "structural",
                "chunk_ids": ["setup-values"],
            }
        },
        "cost": {},
    }


def test_agent_evaluation_rejects_swapped_quantity_role_bindings():
    evaluation = score_agent_run(
        _quantity_case(),
        trace=_quantity_trace(),
        results=[{"chunk_id": "setup-values", "source_document_id": "doc-controller"}],
        answer={
            "answer": "Set voltage to 10 amps and current to 5 volts.",
            "citations": [{"chunk_id": "setup-values"}],
        },
    )

    grounded = evaluation["cells"]["grounded_answer"]
    assert grounded["status"] == "fail"
    assert grounded["metrics"]["relation_grounding"]["checked"] is True
    assert grounded["metrics"]["relation_grounding"]["passed"] is False


def test_agent_evaluation_rejects_missing_required_quantity_role():
    evaluation = score_agent_run(
        _quantity_case(),
        trace=_quantity_trace(),
        results=[{"chunk_id": "setup-values", "source_document_id": "doc-controller"}],
        answer={"answer": "Set voltage to 5 volts.", "citations": [{"chunk_id": "setup-values"}]},
    )

    assert evaluation["cells"]["grounded_answer"]["status"] == "fail"


def test_agent_evaluation_accepts_relation_preserving_quantity_bindings():
    evaluation = score_agent_run(
        _quantity_case(),
        trace=_quantity_trace(),
        results=[{"chunk_id": "setup-values", "source_document_id": "doc-controller"}],
        answer={
            "answer": "Set voltage to 5 volts and current to 10 amps.",
            "citations": [{"chunk_id": "setup-values"}],
        },
    )

    assert evaluation["cells"]["grounded_answer"]["status"] == "pass"


def test_agent_evaluation_accepts_equivalent_quantity_unit_spelling():
    evaluation = score_agent_run(
        _quantity_case(),
        trace=_quantity_trace(),
        results=[{"chunk_id": "setup-values", "source_document_id": "doc-controller"}],
        answer={
            "answer": "Set voltage to 5 V and current to 10 A.",
            "citations": [{"chunk_id": "setup-values"}],
        },
    )

    assert evaluation["cells"]["grounded_answer"]["status"] == "pass"


def test_agent_evaluation_matches_compact_expected_quantity_units():
    case = _quantity_case()
    case["query"] = "Which analog output type should I select for the MU-N11 model?"
    case["expected_snippet"] = "Current output 4 to 20mA; Voltage output 0 to 10V."
    case["expected_terms"] = ["current", "20mA", "voltage", "10V", "4", "0"]
    case["expected_evidence"][0]["snippet"] = case["expected_snippet"]
    case["expected_evidence"][0]["expected_terms"] = case["expected_terms"]

    evaluation = score_agent_run(
        case,
        trace=_quantity_trace(),
        results=[{"chunk_id": "setup-values", "source_document_id": "doc-controller"}],
        answer={
            "answer": "Select current output at 4 to 20 mA or voltage output at 0 to 10 V.",
            "citations": [{"chunk_id": "setup-values"}],
        },
    )

    assert evaluation["cells"]["grounded_answer"]["status"] == "pass"
    assert {"20ma", "10v"}.issubset(
        evaluation["cells"]["grounded_answer"]["metrics"]["matched_terms"]
    )


def test_agent_evaluation_ignores_incidental_imperative_for_factual_value_lookup():
    case = _quantity_case()
    case["query"] = "What screw torque specification applies to the RS-422 terminals?"
    case["expected_snippet"] = (
        "Connect the included RS-422 cable to the terminal block "
        "(terminal block screw torque: 0.25 Nm or less)."
    )
    case["expected_terms"] = ["rs-422", "torque", "0.25"]
    case["expected_evidence"][0]["snippet"] = case["expected_snippet"]
    case["expected_evidence"][0]["expected_terms"] = case["expected_terms"]

    evaluation = score_agent_run(
        case,
        trace=_quantity_trace(),
        results=[{"chunk_id": "setup-values", "source_document_id": "doc-controller"}],
        answer={
            "answer": "The RS-422 terminal-block screw torque is 0.25 Nm or less.",
            "citations": [{"chunk_id": "setup-values"}],
        },
    )

    relation = evaluation["cells"]["grounded_answer"]["metrics"]["relation_grounding"]
    assert evaluation["cells"]["grounded_answer"]["status"] == "pass"
    assert relation["passed"] is True


def test_agent_evaluation_ignores_incidental_action_for_how_many_lookup():
    case = _quantity_case()
    case["query"] = "How many cameras can be connected across two input units?"
    case["expected_snippet"] = "Two lines support a maximum of 4 connected cameras."
    case["expected_terms"] = ["cameras", "connected", "4"]
    case["expected_evidence"][0]["snippet"] = case["expected_snippet"]
    case["expected_evidence"][0]["expected_terms"] = case["expected_terms"]

    evaluation = score_agent_run(
        case,
        trace=_quantity_trace(),
        results=[{"chunk_id": "setup-values", "source_document_id": "doc-controller"}],
        answer={
            "answer": (
                "A maximum of 4 cameras can be connected across the 2 lines; "
                "configure the initial language at first startup."
            ),
            "citations": [{"chunk_id": "setup-values"}],
        },
    )

    relation = evaluation["cells"]["grounded_answer"]["metrics"]["relation_grounding"]
    assert evaluation["cells"]["grounded_answer"]["status"] == "pass"
    assert relation["passed"] is True


def test_relation_grounding_ignores_incidental_actions_when_none_are_expected():
    relation = _relation_grounding(
        {
            "query": "Compare the sampling frequency and interval.",
            "expected_snippet": "Frequency: 16 kHz; interval: 63 us.",
        },
        (
            "Frequency is 16 kHz and the interval is 63 us. Use the table, "
            "configure the system, and perform the check as needed."
        ),
    )

    assert relation["checked"] is True
    assert relation["passed"] is True


def test_relation_grounding_does_not_treat_bracketed_ui_label_suffix_as_measurement():
    case = {
        "query": "Which field holds the measurement value before correction in the LJ-S8000?",
        "expected_evidence": [
            {
                "chunk_id": "chunk-1",
                "snippet": "enter the current measurement values in the [Before Correction] field of [Correction Value 1].",
                "required": True,
            }
        ],
    }

    relation = _relation_grounding(
        case,
        "Click [Input Meas. Value], then enter the current measurement values in the [Before Correction] field.",
    )

    assert relation["checked"] is False
    assert relation["passed"] is True


def test_relation_grounding_ignores_structured_cell_footnote_numbers():
    relation = _relation_grounding(
        {
            "query": "Compare the maximum sampling speed and trigger interval.",
            "expected_evidence": [
                {
                    "chunk_id": "speed-cell",
                    "snippet": (
                        "Column headers: LJ-X8000A; Row headers: Sampling cycle; "
                        "Cell value: maximum speed of 16 kHz (63 us) *1 maximum speed "
                        "of 64 kHz (16 us) *2 maximum speed of 8 kHz (125 us) *3; "
                        "Row: 2; Column: 2"
                    ),
                }
            ],
            "expected_source_chunk_ids": ["speed-cell"],
        },
        (
            "The maximum sampling speed is 16 kHz with a 63 us trigger interval; "
            "the maximum sampling speed is 64 kHz with a 16 us trigger interval; "
            "the maximum sampling speed is 8 kHz with a 125 us interval."
        ),
    )

    assert relation["checked"] is True
    assert relation["passed"] is True
    assert relation["expected"]["speed"] == [
        "125",
        "16",
        "16 khz",
        "63",
        "64 khz",
        "8 khz",
    ]


def test_relation_grounding_still_enforces_expected_action_polarity():
    relation = _relation_grounding(
        {
            "query": "What action should I take in a hazardous location?",
            "expected_snippet": "Do not use this product in a hazardous location.",
        },
        "Use this product in a hazardous location.",
    )

    assert relation["checked"] is True
    assert relation["passed"] is False
    assert relation["polarity_mismatch"] is True


def test_expected_term_matches_bounded_per_entity_inversion():
    assert _expected_term_matches_answer(
        "2 per ca e200lj",
        "each ca e200lj accepts 2 camera heads",
    )


def test_expected_term_rejects_per_entity_inversion_with_wrong_entity_or_count():
    assert not _expected_term_matches_answer(
        "2 per ca e200lj",
        "each ca e100lj accepts 2 camera heads",
    )
    assert not _expected_term_matches_answer(
        "2 per ca e200lj",
        "each ca e200lj accepts 3 camera heads",
    )


def test_expected_term_matches_camera_head_count_synonym():
    assert _expected_term_matches_answer(
        "4 cameras",
        "the controller supports a maximum of 4 heads",
    )


def test_expected_term_rejects_camera_head_synonym_with_wrong_count():
    assert not _expected_term_matches_answer(
        "4 cameras",
        "the controller supports a maximum of 3 heads",
    )


def test_agent_evaluation_treats_should_i_configure_values_as_factual_lookup():
    case = _quantity_case()
    case["query"] = (
        "What lower and upper limit values should I configure for the analog output "
        "on the LR-W70(C) Edition?"
    )
    case["expected_snippet"] = "Current output (4 to 20 mA)"
    case["expected_terms"] = ["current", "4", "20"]
    case["expected_evidence"][0]["snippet"] = case["expected_snippet"]
    case["expected_evidence"][0]["expected_terms"] = case["expected_terms"]

    evaluation = score_agent_run(
        case,
        trace=_quantity_trace(),
        results=[{"chunk_id": "setup-values", "source_document_id": "doc-controller"}],
        answer={
            "answer": (
                "Configure scaling settings if necessary. Current output is 4 to 20 mA."
            ),
            "citations": [{"chunk_id": "setup-values"}],
        },
    )

    relation = evaluation["cells"]["grounded_answer"]["metrics"]["relation_grounding"]
    assert evaluation["cells"]["grounded_answer"]["status"] == "pass"
    assert relation["passed"] is True


def test_agent_evaluation_ignores_incidental_fix_action_for_torque_range_lookup():
    case = _quantity_case()
    case["query"] = (
        "What tightening torque range should be used when fixing the bracket "
        "with a bolt on the IV4-400CA?"
    )
    case["expected_snippet"] = "Tightening torque: 0.5 to 0.7 N·m"
    case["expected_terms"] = ["tightening", "torque", "0.5", "0.7"]
    case["expected_evidence"][0]["snippet"] = case["expected_snippet"]
    case["expected_evidence"][0]["expected_terms"] = case["expected_terms"]

    evaluation = score_agent_run(
        case,
        trace=_quantity_trace(),
        results=[{"chunk_id": "setup-values", "source_document_id": "doc-controller"}],
        answer={
            "answer": (
                "Use a tightening torque of 0.5 to 0.7 N·m when fixing the bracket "
                "with its bolt."
            ),
            "citations": [{"chunk_id": "setup-values"}],
        },
    )

    relation = evaluation["cells"]["grounded_answer"]["metrics"]["relation_grounding"]
    assert evaluation["cells"]["grounded_answer"]["status"] == "pass"
    assert relation["passed"] is True


def test_agent_evaluation_rejects_unretrieved_irrelevant_citation():
    evaluation = score_agent_run(
        _quantity_case(),
        trace=_quantity_trace(),
        results=[{"chunk_id": "setup-values", "source_document_id": "doc-controller"}],
        answer={
            "answer": "Set voltage to 5 volts and current to 10 amps.",
            "citations": [{"chunk_id": "setup-values"}, {"chunk_id": "invented-neighbor"}],
        },
    )

    grounded = evaluation["cells"]["grounded_answer"]
    assert grounded["status"] == "fail"
    assert grounded["metrics"]["invalid_citation_chunks"] == ["invented-neighbor"]


def test_agent_evaluation_rejects_negated_action_against_affirmative_source():
    evaluation = score_agent_run(
        _quantity_case(),
        trace=_quantity_trace(),
        results=[{"chunk_id": "setup-values", "source_document_id": "doc-controller"}],
        answer={
            "answer": "Do not set voltage to 5 volts or current to 10 amps.",
            "citations": [{"chunk_id": "setup-values"}],
        },
    )

    relation = evaluation["cells"]["grounded_answer"]["metrics"]["relation_grounding"]
    assert evaluation["cells"]["grounded_answer"]["status"] == "fail"
    assert relation["polarity_mismatch"] is True


def test_agent_evaluation_accepts_answer_with_expected_action_and_extra_targets():
    case = _quantity_case()
    case["expected_snippet"] = "Do not use this product in a hazardous location."
    case["expected_terms"] = ["not", "use", "hazardous", "location"]
    case["expected_evidence"][0]["snippet"] = case["expected_snippet"]
    case["expected_evidence"][0]["expected_terms"] = case["expected_terms"]

    evaluation = score_agent_run(
        case,
        trace=_quantity_trace(),
        results=[{"chunk_id": "setup-values", "source_document_id": "doc-controller"}],
        answer={
            "answer": (
                "Do not use this product as explosion-proof equipment in a hazardous "
                "location or potentially explosive atmosphere."
            ),
            "citations": [{"chunk_id": "setup-values"}],
        },
    )

    relation = evaluation["cells"]["grounded_answer"]["metrics"]["relation_grounding"]
    assert relation["passed"] is True
    assert relation["action_target_superset_accepted"] is True


def test_agent_evaluation_ignores_relations_from_truncated_structured_cell():
    case = _quantity_case()
    case["expected_snippet"] = (
        "Column headers: Corrective Action; Row headers: Buffer full; "
        "Cell value: Change the RP"
    )
    case["expected_terms"] = ["change", "faster", "builds", "extend"]
    case["expected_evidence"] = [
        {
            "chunk_id": "setup-values",
            "source_document_id": "doc-controller",
            "field": "corrective action",
            "snippet": case["expected_snippet"],
            "expected_terms": case["expected_terms"],
        }
    ]
    evaluation = score_agent_run(
        case,
        trace=_quantity_trace(),
        results=[{"chunk_id": "setup-values", "source_document_id": "doc-controller"}],
        answer={
            "answer": (
                "Change the RPI settings so output is faster than it builds, "
                "or extend the time between triggers."
            ),
            "citations": [{"chunk_id": "setup-values"}],
        },
    )

    grounded = evaluation["cells"]["grounded_answer"]
    assert grounded["status"] == "pass"
    assert grounded["metrics"]["relation_grounding"]["checked"] is False


def test_agent_evaluation_ignores_truncated_structured_row_header_without_cell():
    case = _quantity_case()
    case["expected_terms"] = ["reduce", "camera", "image", "set"]
    case["expected_evidence"] = [
        {
            "chunk_id": "setup-values",
            "source_document_id": "doc-controller",
            "field": "corrective action",
            "snippet": (
                "Column headers: Corrective Action; Row headers: The inspection "
                "region must be less than 2432 pixels in width and 2050 pixels "
            ),
            "expected_terms": case["expected_terms"],
        }
    ]
    evaluation = score_agent_run(
        case,
        trace=_quantity_trace(),
        results=[{"chunk_id": "setup-values", "source_document_id": "doc-controller"}],
        answer={
            "answer": "Reduce the camera image area or set a smaller inspection region.",
            "citations": [{"chunk_id": "setup-values"}],
        },
    )

    grounded = evaluation["cells"]["grounded_answer"]
    assert grounded["status"] == "pass"
    assert grounded["metrics"]["relation_grounding"]["checked"] is False


def test_agent_evaluation_requires_both_bounds_of_a_role_bound_range():
    case = _quantity_case()
    case["expected_snippet"] = "Voltage is 5 V to 10 V and current is 2 amps."
    case["expected_terms"] = ["voltage", "5", "10", "current", "2"]
    case["expected_evidence"][0]["snippet"] = case["expected_snippet"]
    case["expected_evidence"][0]["expected_terms"] = case["expected_terms"]
    evaluation = score_agent_run(
        case,
        trace=_quantity_trace(),
        results=[{"chunk_id": "setup-values", "source_document_id": "doc-controller"}],
        answer={
            "answer": "Voltage is 5 V and current is 2 amps; the menu has 10 items.",
            "citations": [{"chunk_id": "setup-values"}],
        },
    )

    relation = evaluation["cells"]["grounded_answer"]["metrics"]["relation_grounding"]
    assert evaluation["cells"]["grounded_answer"]["status"] == "fail"
    assert relation["missing_or_mismatched"]["voltage"]["expected"] == ["10 v", "5 v"]


def _parent_equivalence_case():
    return {
        "case_id": "parent-equivalence",
        "query": "Is OP-42284 used with CA-DRx9?",
        "retrieval_task": "single_step_retrieval",
        "source_document_id": "doc-light",
        "source_chunk_id": "exact-row",
        "page_from": 13,
        "page_to": 13,
        "expected_terms": ["op-42284", "ca-drx9"],
        "expected_snippet": 'Part number: 19.69" OP-42284; Applicable light: CA-DRx9',
    }


def _parent_equivalence_trace():
    return {
        "sufficient": True,
        "plan": {"mode": "single", "hops": [{"hop_id": "one", "depends_on": []}]},
        "evidence_ledger": {
            "one": {
                "required": True,
                "sufficient": True,
                "strategy": "structural",
                "chunk_ids": ["parent-table"],
            }
        },
        "cost": {},
    }


def test_agent_evaluation_accepts_same_page_parent_with_values_bound_on_one_row():
    evaluation = score_agent_run(
        _parent_equivalence_case(),
        trace=_parent_equivalence_trace(),
        results=[{
            "chunk_id": "parent-table",
            "source_document_id": "doc-light",
            "pages": [13],
            "content": 'Part number | Applicable light\n19.69" OP-42284 | CA-DRx9',
        }],
        answer={
            "answer": "OP-42284 is used with CA-DRx9.",
            "citations": [{"chunk_id": "parent-table"}],
        },
    )

    assert evaluation["cells"]["candidate_recall"]["status"] == "pass"
    assert evaluation["cells"]["grounded_answer"]["status"] == "pass"


def test_agent_evaluation_accepts_same_document_equivalent_with_case_terms():
    case = {
        **_parent_equivalence_case(),
        "expected_terms": ["200", "including", "cable", "connector"],
        "expected_snippet": "Approx. 200 g including cable with connector.",
    }
    trace = _parent_equivalence_trace()
    trace["evidence_ledger"]["one"]["chunk_ids"] = ["equivalent-spec"]
    evaluation = score_agent_run(
        case,
        trace=trace,
        results=[{
            "chunk_id": "equivalent-spec",
            "source_document_id": "doc-light",
            "pages": [15],
            "content": "Weight: 200 g, including the cable and connector.",
            "metadata": {"chunk_type": "spec_record"},
        }],
        answer={
            "answer": "The weight is 200 g including the cable and connector.",
            "citations": [{"chunk_id": "equivalent-spec"}],
        },
    )

    assert evaluation["cells"]["candidate_recall"]["status"] == "pass"
    assert evaluation["cells"]["grounded_answer"]["status"] == "pass"


def test_agent_evaluation_rejects_parent_with_expected_values_scattered_across_rows():
    evaluation = score_agent_run(
        _parent_equivalence_case(),
        trace=_parent_equivalence_trace(),
        results=[{
            "chunk_id": "parent-table",
            "source_document_id": "doc-light",
            "pages": [13],
            "content": '19.69" OP-42284 | CA-DRx7\nOP-99999 | CA-DRx9',
        }],
        answer={
            "answer": "OP-42284 is used with CA-DRx9.",
            "citations": [{"chunk_id": "parent-table"}],
        },
    )

    assert evaluation["cells"]["candidate_recall"]["status"] == "fail"
    assert evaluation["cells"]["grounded_answer"]["status"] == "fail"


def test_agent_evaluation_rejects_exact_parent_row_on_wrong_page():
    evaluation = score_agent_run(
        _parent_equivalence_case(),
        trace=_parent_equivalence_trace(),
        results=[{
            "chunk_id": "parent-table",
            "source_document_id": "doc-light",
            "pages": [14],
            "content": '19.69" OP-42284 | CA-DRx9',
        }],
        answer={
            "answer": "OP-42284 is used with CA-DRx9.",
            "citations": [{"chunk_id": "parent-table"}],
        },
    )

    assert evaluation["cells"]["candidate_recall"]["status"] == "fail"


def test_agent_evaluation_accepts_exact_atomic_duplicate_on_another_page():
    case = _parent_equivalence_case()
    exact = case["expected_snippet"]
    trace = _parent_equivalence_trace()
    trace["evidence_ledger"]["one"]["chunk_ids"] = ["duplicate-atomic"]
    evaluation = score_agent_run(
        case,
        trace=trace,
        results=[{
            "chunk_id": "duplicate-atomic",
            "source_document_id": "doc-light",
            "pages": [14],
            "content": exact,
            "metadata": {"chunk_type": "atomic_text"},
        }],
        answer={
            "answer": "OP-42284 is used with CA-DRx9.",
            "citations": [{"chunk_id": "duplicate-atomic"}],
        },
    )

    assert evaluation["cells"]["candidate_recall"]["status"] == "pass"
    assert evaluation["cells"]["grounded_answer"]["status"] == "pass"


def test_agent_evaluation_accepts_section_window_with_exact_model_and_value_row():
    case = {
        "case_id": "section-window-equivalence",
        "query": "How long does image transfer take for VJ-H500CX in 5 megapixel mode?",
        "retrieval_task": "single_step_retrieval",
        "source_document_id": "doc-vj",
        "source_chunk_id": "atomic-transfer-time",
        "page_from": 1,
        "page_to": 1,
        "expected_terms": ["vj-h500cx", "megapixel", "29.2", "11.7"],
        "expected_snippet": (
            "VJ-H500CX: 5 megapixel mode: 29.2 ms "
            "2 megapixel mode: 11.7 ms"
        ),
    }
    trace = _parent_equivalence_trace()
    trace["evidence_ledger"]["one"]["chunk_ids"] = ["section-window"]
    evaluation = score_agent_run(
        case,
        trace=trace,
        results=[{
            "chunk_id": "section-window",
            "source_document_id": "doc-vj",
            "pages": [1],
            "content": (
                "Model | | VJ-H500CX\n"
                "Transfer time | | 5 megapixel mode: 29.2 ms "
                "2 megapixel mode: 11.7 ms\n"
                "Electronic shutter | | 0.017 msec to 100 msec"
            ),
            "metadata": {"chunk_type": "section_window"},
        }],
        answer={
            "answer": (
                "For VJ-H500CX, transfer time is 29.2 ms in 5 megapixel mode "
                "and 11.7 ms in 2 megapixel mode."
            ),
            "citations": [{"chunk_id": "section-window"}],
        },
    )

    assert evaluation["cells"]["candidate_recall"]["status"] == "pass"
    assert evaluation["cells"]["grounded_answer"]["status"] == "pass"


def test_agent_evaluation_accepts_complete_lj_x8000_cable_list_from_duplicate_manual():
    case = {
        "case_id": "lj-x8000-cables-equivalence",
        "query": "Which head connection extension cable models are listed for the LJ-X8000 Series?",
        "retrieval_task": "single_step_retrieval",
        "source_document_id": "installation-guide",
        "source_chunk_id": "expected-cable-list",
        "document_version_id": "installation-version",
        "source_title": "LJ-X8000 Installation Guide",
        "source_filename": "installation.pdf",
        "chunk_type": "spec_record",
        "section_path": "Dimensions",
        "page_from": 39,
        "page_to": 39,
        "expected_terms": ["cb-b5e", "cb-b10e", "cb-b20e"],
        "expected_snippet": "Head connection extension cable models: CB-B5E, CB-B10E, CB-B20E",
        "generation_method": "unit",
        "source_metadata": {"product_family": "X8000 Series"},
    }
    trace = _parent_equivalence_trace()
    trace["evidence_ledger"]["one"]["chunk_ids"] = ["duplicate-cable-list"]
    evaluation = score_agent_run(
        case,
        trace=trace,
        results=[{
            "chunk_id": "duplicate-cable-list",
            "source_document_id": "users-manual",
            "pages": [664],
            "content": (
                "Head extension cable CB-B5E 5 m CB-B10E 10 m "
                "CB-B20E 20 m"
            ),
            "metadata": {"chunk_type": "section_window", "product_models": ["LJ-X8000"]},
        }],
        answer={
            "answer": "The listed models are CB-B5E, CB-B10E, and CB-B20E.",
            "citations": [{"chunk_id": "duplicate-cable-list"}],
        },
    )

    assert evaluation["passed"] is True
    assert evaluation["cells"]["candidate_recall"]["status"] == "pass"
    assert evaluation["cells"]["document_retention"]["status"] == "pass"
    assert evaluation["cells"]["grounded_answer"]["status"] == "pass"
