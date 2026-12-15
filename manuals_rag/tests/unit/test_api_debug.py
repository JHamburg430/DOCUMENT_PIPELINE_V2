from fastapi.testclient import TestClient
from time import sleep

from apps.api.main import app
from apps.api import main
from apps.api import debug as api_debug
from manuals_rag_evals.retrieval_eval import RetrievalEvalCase
from manuals_rag_schemas.documents import AnswerResponse, SearchResult
from manuals_rag_permissions.auth import Principal


client = TestClient(app)
ADMIN_HEADERS = {"Authorization": "Bearer admin-token"}


def test_stream_table_summary_uses_direct_evidence_without_model(monkeypatch):
    result = SearchResult(
        chunk_id="cause-cell",
        score=0.9,
        title="XG-X Manual",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[10],
        section_path=["Troubleshooting"],
        content="Column headers: Cause; Cell value: The output buffer is full.",
        metadata={"chunk_type": "table_record"},
    )
    monkeypatch.setattr(
        api_debug,
        "_stream_llm_json",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("model summary should not run")),
    )

    summary = api_debug._stream_summarize_chunk("What causes the output error?", result, emit=lambda _event: None)

    assert summary["summary_source"] == "direct_evidence"
    assert "output buffer is full" in summary["summary"].lower()


def test_stream_answer_validation_receives_query(monkeypatch):
    query = "How many lines and overlap lines does the example use?"
    result = SearchResult(
        chunk_id="chunk-1",
        score=0.9,
        title="Manual",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[7],
        section_path=["Example"],
        content="The example uses 10 lines and two overlap lines.",
        metadata={"chunk_type": "procedure_record"},
    )
    generated = AnswerResponse(
        answer="The example uses 10 lines and two overlap lines.",
        confidence="high",
        used_documents=[],
        citations=[],
        warnings=[],
        followup_questions=[],
        insufficient_evidence=False,
    )
    seen_queries = []
    seen_prompt = []

    def fake_stream_llm_json(**kwargs):
        seen_prompt.append(kwargs["messages"][-1]["content"])
        return generated.model_dump(), "{}"

    monkeypatch.setattr(api_debug, "_stream_llm_json", fake_stream_llm_json)

    def fake_validate(answer, results, query=""):
        seen_queries.append(query)
        return answer

    monkeypatch.setattr(api_debug, "validate_answer", fake_validate)

    answer, _trace = api_debug._stream_generate_answer_with_trace(
        query,
        [result],
        prioritized_results=[result],
        summarized_evidence=[{"chunk_id": "chunk-1", "summary": result.content}],
        emit=lambda _event: None,
    )

    assert answer.answer == generated.answer
    assert seen_queries == [query]
    assert "Atomic source-faithful evidence facts" in seen_prompt[0]
    assert "Raw evidence excerpts for exact wording" in seen_prompt[0]


def test_stream_conditioned_measurement_uses_exact_limit_without_model(monkeypatch):
    query = "What case temperature limit applies to the IV4-G120 if ambient exceeds 40°C?"
    result = SearchResult(
        chunk_id="temperature-limit",
        score=0.9,
        title="IV4 Manual",
        document_version_id="v1",
        source_document_id="d1",
        pages=[447],
        section_path=["Specifications"],
        content=(
            "If the operating ambient temperature exceeds 40°C, confirm that the case "
            "temperature does not exceed the rated 65°C."
        ),
        metadata={"chunk_type": "atomic_text", "product_model": "IV4-G120"},
    )
    monkeypatch.setattr(
        api_debug,
        "_stream_llm_json",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("answer model should not run")),
    )

    answer, trace = api_debug._stream_generate_answer_with_trace(
        query,
        [result],
        prioritized_results=[result],
        summarized_evidence=[{"chunk_id": result.chunk_id, "summary": result.content}],
        emit=lambda _event: None,
    )

    assert "40°C" in answer.answer
    assert "65°C" in answer.answer
    assert trace["final_answer"]["answer_source"] == "deterministic_conditioned_measurement"


def test_stream_how_to_uses_exact_instruction_without_model(monkeypatch):
    query = "How do I set the CA-EN100U switch for the image processing system?"
    result = SearchResult(
        chunk_id="vision-system-switch",
        score=0.9,
        title="CA-EN100U",
        document_version_id="v1",
        source_document_id="d1",
        pages=[3],
        section_path=["Settings"],
        content=(
            '1 Set the switch on the RS-232C connector to "VISION SYSTEM" '
            '(this is the factory default setting), and connect the CA-EN100U to the image '
            'processing system controller.'
        ),
        metadata={"chunk_type": "atomic_text", "product_model": "CA-EN100U"},
    )
    monkeypatch.setattr(
        api_debug,
        "_stream_llm_json",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("answer model should not run")),
    )

    answer, trace = api_debug._stream_generate_answer_with_trace(
        query,
        [result],
        prioritized_results=[result],
        summarized_evidence=[{"chunk_id": result.chunk_id, "summary": result.content}],
        emit=lambda _event: None,
    )

    assert answer.answer.startswith('Set the switch on the RS-232C connector to "VISION SYSTEM"')
    assert trace["final_answer"]["answer_source"] == "deterministic_instruction"


def test_stream_temporal_effect_uses_exact_sentence_without_model(monkeypatch):
    query = "When does a new master calibration set value take effect on the LR-W70(C)?"
    result = SearchResult(
        chunk_id="calibration-effect",
        score=0.9,
        title="LR-W Manual",
        document_version_id="v1",
        source_document_id="d1",
        pages=[5],
        section_path=["Calibration"],
        content=(
            "Changing the master calibration set value after calibration does not affect the "
            "current setting value, only subsequent calibrations."
        ),
        metadata={"chunk_type": "atomic_text", "product_model": "LR-W70"},
    )
    monkeypatch.setattr(
        api_debug,
        "_stream_llm_json",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("answer model should not run")),
    )

    answer, trace = api_debug._stream_generate_answer_with_trace(
        query,
        [result],
        prioritized_results=[result],
        summarized_evidence=[{"chunk_id": result.chunk_id, "summary": result.content}],
        emit=lambda _event: None,
    )

    assert "only subsequent calibrations" in answer.answer
    assert trace["final_answer"]["answer_source"] == "deterministic_temporal_effect"


def test_stream_required_setting_uses_only_alignment_instruction_without_model(monkeypatch):
    query = "Which voltage setting must match the illumination unit for the CA-DC40E?"
    result = SearchResult(
        chunk_id="voltage-caution",
        score=0.9,
        title="CA-DC40E",
        document_version_id="v1",
        source_document_id="d1",
        pages=[719],
        section_path=["CAUTION"],
        content=(
            "Table summary: CAUTION | Make sure to set the setting voltage for the illumination unit "
            "of the CA-DC40E light controller correctly. Connecting a 12 V unit at 24 V may cause "
            "damage. The voltage will not be output from light 1 and light 2."
        ),
        metadata={"chunk_type": "table_record"},
    )
    monkeypatch.setattr(
        api_debug,
        "_stream_llm_json",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("answer model should not run")),
    )

    answer, trace = api_debug._stream_generate_answer_with_trace(
        query,
        [result],
        prioritized_results=[result],
        summarized_evidence=[{"chunk_id": result.chunk_id, "summary": result.content}],
        emit=lambda _event: None,
    )

    assert answer.answer == (
        "Make sure to set the setting voltage for the illumination unit of the CA-DC40E light "
        "controller correctly."
    )
    assert "light 1" not in answer.answer
    assert trace["final_answer"]["answer_source"] == "deterministic_required_setting"


def test_stream_enumerated_options_uses_complete_list_without_model(monkeypatch):
    query = "What thickness options are included in the OP-51612 close-up ring set?"
    result = SearchResult(
        chunk_id="ring-options",
        score=0.9,
        title="Camera manual",
        document_version_id="v1",
        source_document_id="d1",
        pages=[36],
        section_path=["OP-51612"],
        content=(
            'The set contains rings with five different thicknesses: 0.5 mm 0.02", 1 mm 0.04", '
            '5 mm 0.20", 10 mm 0.39", and 22 mm 0.87".'
        ),
        metadata={"chunk_type": "atomic_text"},
    )
    monkeypatch.setattr(
        api_debug,
        "_stream_llm_json",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("answer model should not run")),
    )

    answer, trace = api_debug._stream_generate_answer_with_trace(
        query,
        [result],
        prioritized_results=[result],
        summarized_evidence=[{"chunk_id": result.chunk_id, "summary": result.content}],
        emit=lambda _event: None,
    )

    assert "0.5 mm" in answer.answer and "22 mm" in answer.answer
    assert trace["final_answer"]["answer_source"] == "deterministic_enumerated_options"


def test_stream_physical_location_uses_spatial_sentence_without_model(monkeypatch):
    query = "Where is the close-up ring installed on a KV-CA1H camera setup?"
    result = SearchResult(
        chunk_id="ring-location",
        score=0.9,
        title="Camera manual",
        document_version_id="v1",
        source_document_id="d1",
        pages=[36],
        section_path=["Close-up ring"],
        content="The close-up ring is installed between the camera and the lens.",
        metadata={"chunk_type": "atomic_text"},
    )
    monkeypatch.setattr(
        api_debug,
        "_stream_llm_json",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("answer model should not run")),
    )

    answer, trace = api_debug._stream_generate_answer_with_trace(
        query,
        [result],
        prioritized_results=[result],
        summarized_evidence=[{"chunk_id": result.chunk_id, "summary": result.content}],
        emit=lambda _event: None,
    )

    assert answer.answer == "The close-up ring is installed between the camera and the lens."
    assert trace["final_answer"]["answer_source"] == "deterministic_physical_location"


def test_stream_alignment_components_excludes_neighboring_torque(monkeypatch):
    query = "What components should be aligned when attaching the IV4-G600CA lighting cable?"
    result = SearchResult(
        chunk_id="lighting-cable-alignment",
        score=0.9,
        title="IV4 Manual",
        document_version_id="v1",
        source_document_id="d1",
        pages=[43],
        section_path=["AI Lighting unit cable"],
        content="Tightening torque: 0.6 to 0.8 N·m Align the pins and pin connection\nNext section",
        metadata={"chunk_type": "section_window", "product_model": "IV4-G600CA"},
    )
    monkeypatch.setattr(
        api_debug,
        "_stream_llm_json",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("answer model should not run")),
    )

    answer, trace = api_debug._stream_generate_answer_with_trace(
        query,
        [result],
        prioritized_results=[result],
        summarized_evidence=[{"chunk_id": result.chunk_id, "summary": result.content}],
        emit=lambda _event: None,
    )

    assert answer.answer == "Align the pins and the pin connection."
    assert trace["final_answer"]["answer_source"] == "deterministic_alignment_components"


def test_stream_troubleshooting_answer_uses_structured_evidence_without_model(monkeypatch):
    query = "What causes the encoder timeout error, and how should it be corrected?"
    result = SearchResult(
        chunk_id="timeout-row",
        score=0.9,
        title="XG-X Manual",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[10],
        section_path=["Troubleshooting"],
        content=(
            "Error Message: Encoder timeout error.; Cause: Encoder input stopped.; "
            "Corrective Action: Check the encoder connection."
        ),
        metadata={"chunk_type": "table_record"},
    )
    monkeypatch.setattr(
        api_debug,
        "_stream_llm_json",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("model answer should not run")),
    )

    answer, trace = api_debug._stream_generate_answer_with_trace(
        query,
        [result],
        prioritized_results=[result],
        summarized_evidence=[{"chunk_id": result.chunk_id, "summary": result.content}],
        emit=lambda _event: None,
    )

    assert "Check the encoder connection" in answer.answer
    assert trace["final_answer"]["answer_source"] == "structured_evidence"
    assert trace["final_answer"]["used_fallback"] is False


def test_stream_troubleshooting_prioritization_does_not_call_model(monkeypatch):
    result = SearchResult(
        chunk_id="timeout-row",
        score=0.9,
        title="XG-X Manual",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[10],
        section_path=["Troubleshooting"],
        content="Error Message: Encoder timeout error.; Corrective Action: Check the encoder connection.",
        metadata={"chunk_type": "table_record"},
    )
    monkeypatch.setattr(
        api_debug,
        "_stream_llm_json",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("model relevance review should not run")),
    )

    prioritized = api_debug._stream_prioritize_results_for_answer(
        "How should the encoder timeout error be corrected?",
        [result],
        emit=lambda _event: None,
    )

    assert prioritized["prioritized_results"] == [result]
    assert prioritized["selection_source"] == "structured_troubleshooting"


def test_stream_answer_uses_direct_structured_fact_before_model(monkeypatch):
    result = SearchResult(
        chunk_id="username",
        score=0.9,
        title="IV4 Manual",
        document_version_id="v1",
        source_document_id="d1",
        pages=[283],
        section_path=["SFTP"],
        content=(
            "Input the user name (max: 48 characters) to log in to the FTP/SFTP server. "
            "(Default: Not set (blank))"
        ),
        metadata={"chunk_type": "spec_record", "product_model": "IV4-G600CA"},
    )
    monkeypatch.setattr(
        api_debug,
        "_stream_llm_json",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("model answer should not run")),
    )

    answer, trace = api_debug._stream_generate_answer_with_trace(
        "How do I configure the login name for the IV4-G600CA FTP server?",
        [result],
        prioritized_results=[result],
        summarized_evidence=[{"chunk_id": result.chunk_id, "summary": result.content}],
        emit=lambda _event: None,
    )

    assert "Default: Not set (blank)" in answer.answer
    assert answer.citations[0]["chunk_id"] == "username"
    assert trace["final_answer"]["prompt_kind"] == "structured_fact"


def test_stream_structured_fact_repairs_queried_model_split_by_source_colon(monkeypatch):
    result = SearchResult(
        chunk_id="display-cable-limit",
        score=1.0,
        title="IV4 Manual",
        document_version_id="v1",
        source_document_id="doc-iv4",
        pages=[7],
        section_path=["General precautions"],
        content=(
            "When using the display expansion unit (IV4: DU10), make sure the length of "
            "the cable used for connecting to the external device is less than 30 meters long."
        ),
        metadata={"chunk_type": "spec_record", "product_model": "IV4-G600CA"},
    )

    answer, trace = api_debug._stream_generate_answer_with_trace(
        "How long can the connection cable be when using the IV4-DU10?",
        [result],
        prioritized_results=[result],
        summarized_evidence=[],
        emit=lambda *_args, **_kwargs: None,
    )

    assert "IV4-DU10" in answer.answer
    assert "IV4: DU10" not in answer.answer
    assert "less than 30 meters" in answer.answer
    assert trace["final_answer"]["answer_source"] == "deterministic_structured_fact"


def test_stream_answer_uses_exact_input_terminal_table_cell_before_model(monkeypatch):
    result = SearchResult(
        chunk_id="input-count",
        score=0.9,
        title="IV4 Manual",
        document_version_id="v1",
        source_document_id="d1",
        pages=[446],
        section_path=["Specifications"],
        content=(
            "Column headers: IV4-G120 > Standard Mode, Sorting Mode, AI Through Count Mode; "
            "Row headers: Number of inputs; Cell value: 8 (IN1 to IN8); Row: 17; Column: 2"
        ),
        metadata={"chunk_type": "table_record", "product_model": "IV4-G120"},
    )
    monkeypatch.setattr(
        api_debug,
        "_stream_llm_json",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("model answer should not run")),
    )

    answer, trace = api_debug._stream_generate_answer_with_trace(
        "How many input terminals does the IV4-G120 provide?",
        [result],
        prioritized_results=[result],
        summarized_evidence=[{"chunk_id": result.chunk_id, "summary": result.content}],
        emit=lambda _event: None,
    )

    assert answer.answer == "The IV4-G120 provides 8 input terminals (IN1 to IN8)."
    assert answer.citations[0]["chunk_id"] == "input-count"
    assert trace["final_answer"]["prompt_kind"] == "structured_table"


def test_stream_answer_uses_exact_first_input_function_before_model(monkeypatch):
    result = SearchResult(
        chunk_id="input-function",
        score=0.9,
        title="IV4 Manual",
        document_version_id="v1",
        source_document_id="d1",
        pages=[446],
        section_path=["Specifications"],
        content=(
            "Column headers: IV4-G120; Row headers: Function; Cell value: "
            "IN1: External trigger, IN2 to IN8: Enable by assigning the optional functions; "
            "Row: 18; Column: 2"
        ),
        metadata={"chunk_type": "table_record", "product_model": "IV4-G120"},
    )
    monkeypatch.setattr(
        api_debug,
        "_stream_llm_json",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("model answer should not run")),
    )

    answer, trace = api_debug._stream_generate_answer_with_trace(
        "What function is assigned to the first input on the IV4-G120?",
        [result],
        prioritized_results=[result],
        summarized_evidence=[{"chunk_id": result.chunk_id, "summary": result.content}],
        emit=lambda _event: None,
    )

    assert answer.answer == "The first input (IN1) is assigned to External trigger."
    assert answer.citations[0]["chunk_id"] == "input-function"
    assert trace["final_answer"]["prompt_kind"] == "structured_table"


def test_stream_answer_uses_numbered_mode_requirement_before_model(monkeypatch):
    result = SearchResult(
        chunk_id="large-area-search",
        score=0.9,
        title="LJ-S8000 manual",
        document_version_id="v1",
        source_document_id="d1",
        pages=[132],
        section_path=["Pattern settings"],
        content=(
            "Setting item: Large Area Search Mode; Settings: Select this option when the pattern "
            "region is set to wide. • Mode 1: If the region size exceeds a width of 2,432 pixels "
            "and/or a height of 2,050 pixels, this mode must be selected. • Mode 2: If the region "
            "size exceeds 4096 pixels, this mode must be selected."
        ),
        metadata={"chunk_type": "table_record", "product_model": "LJ-S8000 Series"},
    )
    monkeypatch.setattr(
        api_debug,
        "_stream_llm_json",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("model answer should not run")),
    )

    answer, trace = api_debug._stream_generate_answer_with_trace(
        "When must I enable Large Area Search Mode 1 on the LJ-S8000 Series?",
        [result],
        prioritized_results=[result],
        summarized_evidence=[{"chunk_id": result.chunk_id, "summary": result.content}],
        emit=lambda _event: None,
    )

    assert "2,432 pixels" in answer.answer
    assert "2,050 pixels" in answer.answer
    assert "4096" not in answer.answer
    assert trace["final_answer"]["prompt_kind"] == "named_mode_requirement"


def test_stream_answer_uses_troubleshooting_cause_before_display_cell(monkeypatch):
    display_cell = SearchResult(
        chunk_id="display-cell",
        score=1.0,
        title="W500 manual",
        document_version_id="v1",
        source_document_id="d1",
        pages=[4],
        section_path=["Troubleshooting"],
        content=(
            "Column headers: Display; Row headers: Loc - (The bar pulses across the display.); "
            "Cell value: - (The bar pulses across the display.); Row: 7; Column: 0"
        ),
        metadata={"chunk_type": "table_record", "product_model": "W500"},
    )
    cause_row = SearchResult(
        chunk_id="pulsing-bar",
        score=0.9,
        title="W500 manual",
        document_version_id="v1",
        source_document_id="d1",
        pages=[4],
        section_path=["Troubleshooting"],
        content=(
            "Display: - (The bar pulses across the display.); "
            "Cause: The display selection is set to OFF.; "
            "Solution: Set the display selection to ON."
        ),
        metadata={"chunk_type": "table_record", "product_model": "W500"},
    )

    answer, trace = api_debug._stream_generate_answer_with_trace(
        "Why does the W500 display a pulsing bar?",
        [display_cell, cause_row],
        prioritized_results=[cause_row, display_cell],
        summarized_evidence=[],
        emit=lambda _event: None,
    )

    assert answer.answer == "Cause: The display selection is set to OFF."
    assert answer.citations[0]["chunk_id"] == "pulsing-bar"
    assert trace["final_answer"]["prompt_kind"] == "structured_troubleshooting"


def test_stream_response_light_action_uses_prioritized_atomic_evidence(monkeypatch):
    neighboring_result = SearchResult(
        chunk_id="neighboring-light-adjustment",
        score=1.0,
        title="LR-W70(C) manual",
        document_version_id="v1",
        source_document_id="doc-lrw70",
        pages=[6],
        section_path=["RUN"],
        content=(
            "In this situation, it may be possible to increase stability by adjusting "
            "the light intensity to the optimal value using the steps below."
        ),
        metadata={"chunk_type": "atomic_text", "product_model": "LR-W70(C) Edition"},
    )
    exact_result = neighboring_result.model_copy(
        update={
            "chunk_id": "response-light-condition",
            "pages": [7],
            "section_path": ["SET"],
            "content": (
                "When using the product with the [500 μ s] or [2.1 ms] response time, "
                "the indicators may be displayed if the light intensity is saturated or "
                "insufficient, respectively. It is beneficial to recalibrate the sensor, "
                "since the light intensity is automatically adjusted during calibration."
            ),
        }
    )

    answer, trace = api_debug._stream_generate_answer_with_trace(
        "What corrective action does the LR-W70(C) manual recommend when the "
        "saturation/insufficient-light indicators appear at 500 µs or 2.1 ms response time?",
        [neighboring_result],
        prioritized_results=[exact_result, neighboring_result],
        summarized_evidence=[],
        emit=lambda _event: None,
    )

    assert answer.answer == (
        "Recalibrate the LR-W70(C); calibration automatically adjusts the light intensity."
    )
    assert answer.citations[0]["chunk_id"] == "response-light-condition"
    assert trace["final_answer"]["answer_source"] == "deterministic_structured_fact"


def test_stream_event_action_uses_condition_leading_prioritized_evidence():
    release = SearchResult(
        chunk_id="release-too-early",
        score=1.0,
        title="W500 manual",
        document_version_id="v1",
        source_document_id="doc-w500",
        pages=[2],
        section_path=["SET"],
        content="Release the button when ' SEt ' flashes.",
        metadata={"chunk_type": "atomic_text", "product_model": "W500"},
    )
    exact = release.model_copy(
        update={
            "chunk_id": "continue-holding",
            "content": (
                "When ' SEt ' flashes, continue holding the [SET] button and pass the "
                "workpiece in front of the sensor."
            ),
        }
    )

    answer, trace = api_debug._stream_generate_answer_with_trace(
        "What should I do when the SET indicator flashes on the W500?",
        [release],
        prioritized_results=[release, exact],
        summarized_evidence=[],
        emit=lambda _event: None,
    )

    assert answer.answer.startswith("Continue holding the [SET] button")
    assert answer.citations[0]["chunk_id"] == "continue-holding"
    assert trace["final_answer"]["answer_source"] == "deterministic_event_action"


def _fake_eval_case() -> RetrievalEvalCase:
    return RetrievalEvalCase(
        case_id="case-1",
        query="voltage",
        source_document_id="doc-1",
        document_version_id="ver-1",
        source_chunk_id="chunk-1",
        source_title="Doc",
        source_filename="doc.pdf",
        chunk_type="spec_record",
        section_path="Specs",
        page_from=1,
        page_to=1,
        expected_terms=["24", "v"],
        expected_snippet="Voltage: 24 V",
        generation_method="unit",
        source_metadata={},
    )


def test_answer_term_check_matches_slash_terms_across_answer_text():
    evaluation = main._answer_contains_expected_terms(
        {"answer": "The LJ-X8000 Series supports a profile data count of 3200 points."},
        ["3200", "points/profile", "linearity", "significantly"],
    )

    assert evaluation["passed"] is True
    assert evaluation["matched_terms"] == ["3200", "points/profile"]


def test_stream_step_payload_includes_retrieval_samples():
    state = {
        "dense_results": [
            {
                "chunk_id": "chunk-1",
                "score": 0.91,
                "title": "Sensor Manual",
                "document_version_id": "ver-1",
                "source_document_id": "doc-1",
                "pages": [4],
                "section_path": ["Setup"],
                "content": "Use 24 VDC power and verify the status LED.",
                "metadata": {"chunk_type": "procedure_step", "retrieval_stage": "dense"},
            }
        ]
    }

    payload = api_debug._stream_step_payload("run_dense_search", state)

    assert payload["count"] == 1
    assert payload["samples"][0]["chunk_id"] == "chunk-1"
    assert payload["samples"][0]["content_preview"] == "Use 24 VDC power and verify the status LED."


def test_stream_step_payload_separates_full_candidate_manifest_from_preview():
    state = {
        "dense_results": [
            {
                "chunk_id": f"chunk-{index}",
                "score": 1.0 - index / 10,
                "source_document_id": "doc-1",
                "document_version_id": "ver-1",
                "pages": [index],
                "section_path": ["Setup"],
                "content": f"Evidence {index}",
                "metadata": {"retrieval_stage": "dense", "lane": "dense"},
            }
            for index in range(1, 5)
        ]
    }

    payload = api_debug._stream_step_payload("run_dense_search", state, sample_limit=2)

    assert payload["candidate_count"] == 4
    assert [item["rank"] for item in payload["candidate_manifest"]] == [1, 2, 3, 4]
    assert [item["chunk_id"] for item in payload["candidate_manifest"]] == [
        "chunk-1", "chunk-2", "chunk-3", "chunk-4"
    ]
    assert payload["preview_count"] == 2
    assert [item["chunk_id"] for item in payload["preview_samples"]] == ["chunk-1", "chunk-2"]
    assert payload["samples"] == payload["preview_samples"]
    assert payload["candidate_manifest"][0]["provenance"]["lane"] == "dense"


def test_explain_retrieval_exposes_corrective_trace(monkeypatch):
    trace = {
        "attempted": True,
        "accepted": True,
        "resolved_facets": ["location", "purpose"],
    }
    result = SearchResult(
        chunk_id="overlap-setting",
        score=0.93,
        title="XG-X Manual",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[42],
        section_path=["Capture Unit", "Line Camera Settings"],
        content="Set Overlapping lines under Continuous Capture Settings.",
        metadata={"corrective_retrieval": trace},
    )
    monkeypatch.setattr(main, "build_filters", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(main, "retrieve", lambda *_args, **_kwargs: [result])
    monkeypatch.setattr(
        main,
        "fetch_all",
        lambda *_args: [{"id": "manuals", "permissions_json": {"roles": ["admin"]}}],
    )

    response = client.post(
        "/explain-retrieval",
        headers=ADMIN_HEADERS,
        json={"query": "Where do I set overlapping lines?", "corpus_ids": ["manuals"]},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["corrective_retrieval"] == trace
    assert payload["reranked_top_results"][0]["chunk_id"] == "overlap-setting"


def test_assemble_stream_payload_preserves_complete_evidence_for_eval_scoring():
    content = "A" * 300 + " expected answer-bearing evidence"
    state = {
        "retrieval_results": [
            {
                "chunk_id": "chunk-1",
                "score": 0.91,
                "title": "Sensor Manual",
                "document_version_id": "ver-1",
                "source_document_id": "doc-1",
                "pages": [4],
                "section_path": ["Setup"],
                "content": content,
                "metadata": {
                    "chunk_type": "procedure_record",
                    "context_window": "neighboring evidence",
                    "parent_context": "setup procedure",
                },
            }
        ]
    }

    payload = api_debug._stream_step_payload("assemble_context", state)

    assert payload["samples"][0]["content"] == content
    assert payload["samples"][0]["context_window"] == "neighboring evidence"
    assert payload["samples"][0]["metadata"]["chunk_type"] == "procedure_record"


def test_stream_step_payload_includes_answer_step_details():
    result = {
        "chunk_id": "chunk-1",
        "score": 0.91,
        "title": "Sensor Manual",
        "document_version_id": "ver-1",
        "source_document_id": "doc-1",
        "pages": [4],
        "section_path": ["Setup"],
        "content": "Use 24 VDC power and verify the status LED.",
        "metadata": {"chunk_type": "procedure_step", "retrieval_stage": "dense"},
    }
    state = {
        "candidate_results": [result],
        "prioritized": {
            "judgments": [{"chunk_id": "chunk-1", "verdict": "relevant", "reason": "mentions voltage"}],
            "prioritized_results": [result],
        },
        "summaries": [{"chunk_id": "chunk-1", "title": "Sensor Manual", "pages": [4], "summary": "Use 24 VDC power."}],
        "answer": {"answer": "Use 24 VDC power.", "warnings": []},
        "answer_trace": {"final_answer": {"answer_source": "model"}},
    }

    judged = api_debug._stream_step_payload("judge_answer_inputs", state)
    summarized = api_debug._stream_step_payload("summarize_answer_inputs", state)
    generated = api_debug._stream_step_payload("generate_answer", state)

    assert judged["candidate_count"] == 1
    assert judged["samples"][0]["relevance_verdict"] == "relevant"
    assert summarized["summaries"][0]["summary"] == "Use 24 VDC power."
    assert generated["answer"]["answer"] == "Use 24 VDC power."
    assert generated["answer_generation_trace"]["final_answer"]["answer_source"] == "model"


def _install_fake_run_store(monkeypatch):
    runs = {}
    events = []

    def fake_execute(query, params=()):
        normalized = " ".join(query.split()).lower()
        if normalized.startswith("insert into app_runs"):
            run_id, tenant_id, run_type, request_json = params
            runs[run_id] = {
                "id": run_id,
                "tenant_id": tenant_id,
                "run_type": run_type,
                "status": "queued",
                "request_json": request_json,
                "progress_json": {},
                "result_json": None,
                "error": None,
                "updated_at": "now",
            }
            return
        if normalized.startswith("update app_runs set status = coalesce"):
            status, progress_json, result_json, error, run_id, tenant_id = params
            run = runs[run_id]
            assert run["tenant_id"] == tenant_id
            if status is not None:
                run["status"] = status
            if progress_json is not None:
                run["progress_json"] = main.json.loads(progress_json)
            if result_json is not None:
                run["result_json"] = main.json.loads(result_json)
            if error is not None:
                run["error"] = error
            return
        if normalized.startswith("insert into app_run_events"):
            run_id, tenant_id, event_index, event_json = params
            events.append({"run_id": run_id, "tenant_id": tenant_id, "event_index": event_index, "event_json": main.json.loads(event_json)})
            return
        if normalized.startswith("update app_runs set status = 'failed'"):
            for run in runs.values():
                if run["status"] == "running":
                    run["status"] = "failed"
                    run["error"] = run["error"] or "Run was left running without progress and was marked failed."
            return
        raise AssertionError(f"Unexpected execute query: {query}")

    def fake_fetch_one(query, params=()):
        normalized = " ".join(query.split()).lower()
        if normalized.startswith("select progress_json from app_runs"):
            return {"progress_json": runs[params[0]]["progress_json"]}
        if normalized.startswith("select status from app_runs"):
            run = runs.get(params[0])
            return {"status": run["status"]} if run else None
        if normalized.startswith("select * from app_runs"):
            return runs.get(params[0])
        if "from app_runs" in normalized and "where id = %s" in normalized:
            run = runs.get(params[0])
            if run and "null::jsonb as result_json" in normalized:
                row = dict(run)
                progress = row.get("progress_json") or {}
                summary = progress.get("summary") or (progress.get("result") or {}).get("summary")
                row["progress_json"] = {"summary": summary} if summary is not None else {}
                row["result_json"] = None
                return row
            return run
        raise AssertionError(f"Unexpected fetch_one query: {query}")

    def fake_fetch_all(query, params=()):
        normalized = " ".join(query.split()).lower()
        if "from corpora" in normalized:
            requested = params[1] if len(params) > 1 else ["manuals_vendor_keyence"]
            return [
                {"id": corpus_id, "permissions_json": {"roles": ["admin", "auditor", "operator"]}}
                for corpus_id in requested
            ]
        if "from app_runs" in normalized:
            rows = [dict(run) for run in runs.values()]
            if "null::jsonb as result_json" in normalized:
                for row in rows:
                    summary = (row.get("progress_json") or {}).get("summary")
                    row["progress_json"] = {"summary": summary} if summary is not None else {}
                    row["result_json"] = None
            return rows
        if "from app_run_events" in normalized:
            run_id = params[0]
            return [event for event in events if event["run_id"] == run_id]
        raise AssertionError(f"Unexpected fetch_all query: {query}")

    monkeypatch.setattr(main, "execute", fake_execute)
    monkeypatch.setattr(main, "fetch_one", fake_fetch_one)
    monkeypatch.setattr(main, "fetch_all", fake_fetch_all)
    return runs, events


class _FakeWorkflow:
    def invoke(self, _payload):
        return {
            "query": "What is the voltage?",
            "filters": {"source_document_id": "doc-1"},
            "analysis": {"query_types": ["spec_lookup"], "preferred_chunk_types": ["spec_record"]},
            "step_timings_ms": {
                "run_dense_search": 12.5,
                "run_sparse_search": 4.2,
                "run_special_search": 0.8,
                "fuse_results": 1.1,
                "rerank_results": 2.3,
                "assemble_context": 0.2,
            },
            "dense_results": [
                {
                    "chunk_id": "chunk-1",
                    "score": 0.91,
                    "title": "Doc",
                    "document_version_id": "ver-1",
                    "source_document_id": "doc-1",
                    "pages": [1],
                    "section_path": ["Specs"],
                    "content": "Voltage: 24 V",
                    "metadata": {"chunk_type": "spec_record", "retrieval_stage": "dense"},
                }
            ],
            "sparse_results": [],
            "special_results": [],
            "fused_results": [],
            "retrieval_results": [
                {
                    "chunk_id": "chunk-1",
                    "score": 0.93,
                    "title": "Doc",
                    "document_version_id": "ver-1",
                    "source_document_id": "doc-1",
                    "pages": [1],
                    "section_path": ["Specs"],
                    "content": "Voltage: 24 V",
                    "metadata": {
                        "chunk_type": "spec_record",
                        "retrieval_stage": "reranked",
                        "context_window": "Specs\n\nVoltage: 24 V",
                    },
                }
            ],
        }


def _fake_debug_snapshot():
    return {
        "analysis": {"query_types": ["spec_lookup"]},
        "step_timings_ms": {
            "run_dense_search": 12.5,
            "run_sparse_search": 4.2,
            "run_special_search": 0.8,
            "fuse_results": 1.1,
            "rerank_results": 2.3,
            "assemble_context": 0.2,
            "judge_answer_inputs": 5.0,
            "summarize_answer_inputs": 6.0,
            "generate_answer": 7.0,
        },
        "stages": [
            {"name": "dense_results", "count": 1, "samples": [{"chunk_type": "spec_record"}], "duration_ms": 12.5},
            {"name": "sparse_results", "count": 0, "samples": [], "duration_ms": 4.2},
            {"name": "special_results", "count": 0, "samples": [], "duration_ms": 0.8},
            {"name": "fused_results", "count": 1, "samples": [], "duration_ms": 1.1},
            {"name": "retrieval_results", "count": 1, "samples": [], "duration_ms": 2.5},
        ],
        "answer_generation_inputs": {
            "count": 1,
            "samples": [{"chunk_type": "spec_record", "relevance_verdict": "relevant"}],
            "duration_ms": 5.0,
        },
        "answer_summaries": {
            "count": 1,
            "samples": [{"summary": "Voltage is 24 V."}],
            "duration_ms": 6.0,
        },
        "answer": {"answer": "Voltage is 24 V."},
        "answer_generation_trace": {
            "relevance_review": {"provider": "ollama", "model": "qwen3.5:4b"},
            "summarization": {"provider": "ollama", "model": "qwen3.5:4b"},
            "final_answer": {
                "provider": "ollama",
                "model": "qwen3.5:9b",
                "used_fallback": False,
                "answer_source": "model",
                "summarized_evidence": [{"summary": "Voltage is 24 V."}],
            },
        },
        "progress": {
            "current_step": "generate_answer",
            "current_label": "Generating final answer",
            "completed_steps": ["classify_query", "build_filters", "run_dense_search", "run_sparse_search", "run_special_search", "fuse_results", "rerank_results", "assemble_context", "judge_answer_inputs", "summarize_answer_inputs", "generate_answer"],
            "total_steps": 11,
            "step_sequence": [],
        },
    }


def test_debug_query_endpoint_returns_pipeline_snapshot(monkeypatch):
    monkeypatch.setattr(main, "execute_query_debug_run", lambda request, sample_limit=10: _fake_debug_snapshot())

    response = client.post(
        "/debug/query?sample_limit=5",
        headers=ADMIN_HEADERS,
        json={
            "query": "What is the voltage?",
            "corpus_ids": ["manuals_vendor_keyence"],
            "filters": {"source_document_id": "doc-1"},
            "response_mode": "answer_with_citations",
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["analysis"]["query_types"] == ["spec_lookup"]
    assert [stage["name"] for stage in payload["stages"]] == [
        "dense_results",
        "sparse_results",
        "special_results",
        "fused_results",
        "retrieval_results",
    ]
    assert payload["answer_generation_inputs"]["samples"][0]["chunk_type"] == "spec_record"
    assert payload["answer_generation_inputs"]["samples"][0]["relevance_verdict"] == "relevant"
    assert payload["answer_summaries"]["samples"][0]["summary"] == "Voltage is 24 V."
    assert payload["answer"]["answer"] == "Voltage is 24 V."
    assert payload["answer_generation_trace"]["relevance_review"]["model"] == "qwen3.5:4b"
    assert payload["answer_generation_trace"]["final_answer"]["model"] == "qwen3.5:9b"
    assert payload["answer_generation_trace"]["final_answer"]["summarized_evidence"][0]["summary"] == "Voltage is 24 V."


def test_debug_query_run_endpoints_return_polled_progress(monkeypatch):
    _install_fake_run_store(monkeypatch)
    class ImmediateThread:
        def __init__(self, target=None, args=(), daemon=None):
            self.target = target
            self.args = args

        def start(self):
            self.target(*self.args)

    monkeypatch.setattr(main, "Thread", ImmediateThread)
    monkeypatch.setattr(main, "execute_query_debug_run", lambda request, sample_limit=10, progress_callback=None: _fake_debug_snapshot())
    main.debug_query_runs.clear()

    created = client.post(
        "/debug/query-runs?sample_limit=5",
        headers=ADMIN_HEADERS,
        json={
            "query": "What is the voltage?",
            "corpus_ids": ["manuals_vendor_keyence"],
            "filters": {"source_document_id": "doc-1"},
            "response_mode": "answer_with_citations",
        },
    )

    assert created.status_code == 200
    run_id = created.json()["run_id"]

    polled = client.get(f"/debug/query-runs/{run_id}", headers=ADMIN_HEADERS)
    assert polled.status_code == 200
    payload = polled.json()
    assert payload["status"] == "completed"
    assert payload["result"]["answer"]["answer"] == "Voltage is 24 V."
    assert payload["result"]["progress"]["current_step"] == "generate_answer"


def test_streaming_eval_persists_completion_and_progress_events(monkeypatch):
    runs, events = _install_fake_run_store(monkeypatch)
    monkeypatch.setattr(main, "_load_eval_cases", lambda payload, tenant_id: (["corpus"], None, [_fake_eval_case()], []))
    monkeypatch.setattr(main, "_eval_search_scope", lambda principal, corpus_ids, document_id: (corpus_ids, {}))
    monkeypatch.setattr(main, "score_search_results", lambda _case, _results: {"passed": True, "rank": 1})
    monkeypatch.setattr(main, "_score_answer", lambda _case, _answer, _retrieval: {"passed": True, "failure_reasons": []})
    monkeypatch.setattr(main, "_top_results_from_query_debug", lambda _result: [{"chunk_id": "chunk-1"}])

    def fake_stream_query_debug_events(_request, sample_limit=10):
        yield {
            "event": "run_started",
            "step_sequence": [{"name": "classify_query", "label": "Analyzing query", "model": None}],
        }
        yield {"event": "step_started", "step": "classify_query"}
        yield {"event": "step_completed", "step": "classify_query", "duration_ms": 1.2}
        yield {"event": "run_completed", "result": {"answer": {"answer": "Voltage is 24 V."}, "top_results": [{"chunk_id": "chunk-1"}]}}

    monkeypatch.setattr(main, "stream_query_debug_events", fake_stream_query_debug_events)

    with client.stream(
        "POST",
        "/eval/end-to-end-stream?sample_limit=5",
        headers=ADMIN_HEADERS,
        json={"corpus_ids": ["corpus"], "max_questions": 1, "use_llm_generation": False},
    ) as response:
        assert response.status_code == 200
        streamed = [main.json.loads(line) for line in response.iter_lines() if line]

    run_id = streamed[0]["run_id"]
    assert [event["event"] for event in streamed] == [
        "eval_queued",
        "eval_started",
        "eval_question_started",
        "eval_query_event",
        "eval_query_event",
        "eval_query_event",
        "eval_query_event",
        "eval_question_completed",
        "eval_completed",
    ]
    assert runs[run_id]["status"] == "completed"
    assert runs[run_id]["result_json"]["summary"]["total_questions"] == 1
    assert events[-1]["event_json"]["event"] == "eval_completed"


def test_async_eval_start_returns_run_id_and_persists_queued_event(monkeypatch):
    runs, events = _install_fake_run_store(monkeypatch)
    monkeypatch.setattr(main, "_load_eval_cases", lambda payload, tenant_id: (["corpus"], None, [], ["no cases"]))

    response = client.post(
        "/eval/end-to-end-run?sample_limit=5",
        headers=ADMIN_HEADERS,
        json={"corpus_ids": ["corpus"], "max_questions": 1, "use_llm_generation": False},
    )

    assert response.status_code == 200
    payload = response.json()
    run_id = payload["run_id"]
    assert payload["status"] == "queued"
    assert events[0]["event_json"]["event"] == "eval_queued"
    for _ in range(20):
        if runs[run_id]["status"] == "completed":
            break
        sleep(0.01)
    assert runs[run_id]["status"] == "completed"


def test_streaming_eval_fails_when_nested_query_stream_does_not_complete(monkeypatch):
    runs, events = _install_fake_run_store(monkeypatch)
    monkeypatch.setattr(main, "_load_eval_cases", lambda payload, tenant_id: (["corpus"], None, [_fake_eval_case()], []))
    monkeypatch.setattr(main, "_eval_search_scope", lambda principal, corpus_ids, document_id: (corpus_ids, {}))
    monkeypatch.setattr(main, "stream_query_debug_events", lambda _request, sample_limit=10: iter([{"event": "run_started", "step_sequence": []}]))

    response = client.post(
        "/eval/end-to-end-stream?sample_limit=5",
        headers=ADMIN_HEADERS,
        json={"corpus_ids": ["corpus"], "max_questions": 1, "use_llm_generation": False},
    )

    assert response.status_code == 200
    streamed = [main.json.loads(line) for line in response.text.splitlines() if line]
    run_id = streamed[0]["run_id"]
    assert streamed[0]["event"] == "eval_queued"
    assert streamed[-1]["event"] == "eval_failed"
    assert "ended without a completed result" in streamed[-1]["error"]
    assert runs[run_id]["status"] == "failed"
    assert "ended without a completed result" in runs[run_id]["error"]
    assert events[-1]["event_json"]["event"] == "eval_failed"


def test_run_history_marks_stale_running_runs_failed(monkeypatch):
    runs, _events = _install_fake_run_store(monkeypatch)
    runs["run-1"] = {
        "id": "run-1",
        "run_type": "end_to_end_eval",
        "status": "running",
        "request_json": {},
        "progress_json": {},
        "result_json": None,
        "error": None,
        "updated_at": "old",
    }

    response = client.get("/runs?run_type=end_to_end_eval", headers=ADMIN_HEADERS)

    assert response.status_code == 200
    assert response.json()[0]["status"] == "failed"
    assert "left running" in response.json()[0]["error"]


def test_run_history_can_omit_large_result_payloads(monkeypatch):
    runs, _events = _install_fake_run_store(monkeypatch)
    runs["run-1"] = {
        "id": "run-1",
        "run_type": "end_to_end_eval",
        "status": "completed",
        "request_json": {},
        "progress_json": {"summary": {"total_questions": 1}, "items": [{"large": "progress"}]},
        "result_json": {"items": [{"large": "payload"}]},
        "error": None,
        "updated_at": "now",
    }

    response = client.get("/runs?include_result=false", headers=ADMIN_HEADERS)

    assert response.status_code == 200
    assert response.json()[0]["status"] == "completed"
    assert response.json()[0]["progress_json"]["summary"]["total_questions"] == 1
    assert "items" not in response.json()[0]["progress_json"]
    assert response.json()[0]["result_json"] is None


def test_get_run_can_omit_large_result_payload(monkeypatch):
    runs, _events = _install_fake_run_store(monkeypatch)
    runs["run-1"] = {
        "id": "run-1",
        "run_type": "end_to_end_eval",
        "status": "completed",
        "request_json": {},
        "progress_json": {"result": {"summary": {"total_questions": 1}}, "items": [{"large": "progress"}]},
        "result_json": {"items": [{"large": "payload"}]},
        "error": None,
        "updated_at": "now",
    }

    response = client.get("/runs/run-1?include_result=false", headers=ADMIN_HEADERS)

    assert response.status_code == 200
    assert response.json()["status"] == "completed"
    assert response.json()["progress_json"]["summary"]["total_questions"] == 1
    assert "items" not in response.json()["progress_json"]
    assert response.json()["result_json"] is None


def test_debug_documents_endpoint_returns_recent_listing(monkeypatch):
    captured = {}

    def fake_list_recent_documents(*, limit, tenant_id):
        captured.update({"limit": limit, "tenant_id": tenant_id})
        return [{"document_id": "doc-1", "source_filename": "CA-EN100U_Datasheet.pdf"}]

    monkeypatch.setattr(main, "list_recent_documents", fake_list_recent_documents)

    response = client.get("/debug/documents?limit=5", headers=ADMIN_HEADERS)

    assert response.status_code == 200
    assert response.json()[0]["document_id"] == "doc-1"
    assert captured == {"limit": 5, "tenant_id": main.settings.default_tenant_id}


def test_debug_ingestion_status_aggregates_chunk_counts_once(monkeypatch):
    queries = []

    def fake_fetch_all(query, params=()):
        normalized = " ".join(query.split())
        queries.append(normalized)
        if "from source_documents where tenant_id = %s group by corpus_id" in normalized:
            return [{"corpus_id": "manuals", "ingest_status": "indexed", "count": 1}]
        if "from ingestion_runs ir join source_documents sd" in normalized and "group by status" in normalized:
            return [{"status": "completed", "count": 1}]
        if "from ingestion_runs ir" in normalized:
            return [{"run_id": "run-1", "document_id": "doc-1", "status": "completed"}]
        if "from source_documents sd" in normalized:
            return [{"document_id": "doc-1", "ingest_status": "indexed"}]
        if "from retrieval_chunks rc" in normalized and "group by source_document_id" in normalized:
            return [{"source_document_id": "doc-1", "chunk_count": 42}]
        if "from ingestion_run_steps" in normalized:
            return [{"run_id": "run-1", "step_key": "parse", "sequence": 1, "status": "completed"}]
        raise AssertionError(normalized)

    class FakeRedis:
        def llen(self, _queue):
            return 0

    monkeypatch.setattr(main, "ensure_ingestion_step_table", lambda: None)
    monkeypatch.setattr(main, "fetch_all", fake_fetch_all)
    monkeypatch.setattr(main, "redis_client", FakeRedis)

    response = client.get("/debug/ingestion-status?limit=200", headers=ADMIN_HEADERS)

    assert response.status_code == 200
    payload = response.json()
    assert payload["recent_runs"][0]["chunk_count"] == 42
    assert payload["recent_documents"][0]["chunk_count"] == 42
    assert payload["recent_runs"][0]["step_count"] == 1
    assert sum("from retrieval_chunks rc" in query and "group by source_document_id" in query for query in queries) == 1


def test_debug_document_snapshot_endpoint_returns_extraction_samples(monkeypatch):
    def fake_fetch_one(_query, _params):
            return {
                "document_id": "doc-1",
                "tenant_id": main.settings.default_tenant_id,
                "corpus_id": "manuals_vendor_keyence",
            "title": "CA-EN100U Datasheet",
            "source_filename": "CA-EN100U_Datasheet.pdf",
            "manufacturer": "Keyence",
            "product_family": "CA",
            "product_model": "CA-EN100U",
            "document_kind": "datasheet",
            "ingest_status": "parsed",
            "version_id": "ver-1",
            "page_count": 2,
            "parse_profile": "deep_manual",
            "quality_score": 0.92,
            "parse_warnings": [],
            "docling_artifact_uri": "s3://manuals-artifacts/test.json",
            "ingested_at": "2026-04-08T00:00:00",
        }

    def fake_fetch_all(query, params):
        if "from corpora" in query:
            return [
                {
                    "id": "manuals_vendor_keyence",
                    "permissions_json": {"roles": ["admin"]},
                }
            ]
        if "from logical_nodes" in query and "group by node_type" in query:
            return [{"node_type": "spec", "count": 3}, {"node_type": "paragraph", "count": 2}]
        if "from logical_nodes" in query:
            return [
                {
                    "id": "node-1",
                    "ordinal": 1,
                    "node_type": "spec",
                    "heading_text": None,
                    "section_path_json": ["Specs"],
                    "page_from": 1,
                    "page_to": 1,
                    "warning_level": None,
                    "procedure_step_number": None,
                    "spec_name": "Voltage",
                    "spec_value": "24",
                    "spec_unit": "V",
                    "keywords_json": ["24 V"],
                    "citability_score": 0.99,
                    "token_count": 3,
                    "table_json": None,
                    "text_raw": "Voltage: 24 V",
                    "text_normalized": "Voltage: 24 V",
                }
            ]
        if "from retrieval_chunks" in query and "group by chunk_type" in query:
            return [{"chunk_type": "spec_record", "count": 3}]
        if "from retrieval_chunks" in query:
            return [
                {
                    "id": "chunk-1",
                    "chunk_type": "spec_record",
                    "chunk_level": 1,
                    "title": "CA-EN100U Datasheet",
                    "section_path_text": "Specs",
                    "page_from": 1,
                    "page_to": 1,
                    "priority_score": 20.0,
                    "logical_node_ids_json": ["node-1"],
                    "content": "Voltage: 24 V",
                    "content_for_rerank": "Voltage: 24 V",
                    "metadata_json": {"chunk_type": "spec_record"},
                }
            ]
        raise AssertionError(f"Unexpected query: {query} {params}")

    monkeypatch.setattr(main, "fetch_one", fake_fetch_one)
    monkeypatch.setattr(main, "fetch_all", fake_fetch_all)
    monkeypatch.setattr("apps.api.debug.fetch_one", fake_fetch_one)
    monkeypatch.setattr("apps.api.debug.fetch_all", fake_fetch_all)

    response = client.get("/debug/documents/doc-1?sample_limit=5", headers=ADMIN_HEADERS)

    assert response.status_code == 200
    payload = response.json()
    assert payload["document"]["document_id"] == "doc-1"
    assert payload["logical_nodes"]["samples"][0]["spec_name"] == "Voltage"
    assert payload["retrieval_chunks"]["samples"][0]["chunk_type"] == "spec_record"


def test_debug_ingestion_search_returns_bounded_component_previews(monkeypatch):
    seen = {}
    def fake_fetch_all(query, params=()):
        seen["query"] = query
        seen["params"] = params
        return [{
            "document_id": "doc-1", "corpus_id": "manuals", "source_filename": "manual.pdf",
            "version_id": "ver-1", "page_count": 10, "component": "retrieval_chunk",
            "page_from": 4, "preview": "Voltage: 24 V", "updated_at": None,
        }]
    monkeypatch.setattr(main, "fetch_all", fake_fetch_all)
    rows = main.debug_ingestion_search(
        "24 V",
        limit=100,
        principal=Principal(subject="test", role="admin", tenant_id="local-tenant"),
    )
    assert rows[0]["component"] == "retrieval_chunk"
    assert "metadata_json" in seen["query"]
    assert seen["params"][-1] == 100


def test_debug_document_knowledge_graph_returns_persisted_graph(monkeypatch):
    monkeypatch.setattr(main, "fetch_one", lambda *_args: {
        "id": "doc-1", "tenant_id": "local-tenant", "corpus_id": "manuals",
        "source_filename": "manual.pdf", "current_version_id": "ver-1",
    })
    def fake_fetch_all(query, *_args):
        if "from corpora" in query:
            return [{"id": "manuals", "permissions_json": {"roles": ["admin"]}}]
        return [{
            "graph": {"schema": "procedure-evidence-graph-v1", "nodes": [{"id": "document"}], "edges": []}
        }]
    monkeypatch.setattr(main, "fetch_all", fake_fetch_all)
    payload = main.debug_document_knowledge_graph(
        "doc-1", principal=Principal(subject="test", role="admin", tenant_id="local-tenant")
    )
    assert payload["available"] is True
    assert payload["node_count"] == 1
