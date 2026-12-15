import logging
from threading import Barrier, BoundedSemaphore, Lock
from time import sleep
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from manuals_rag_retrieval.document_metadata import enrich_document_metadata_with_chunk_signals
from manuals_rag_retrieval.qdrant_store import QdrantStore
from manuals_rag_retrieval import retriever
from manuals_rag_retrieval.retriever import (
    _resolve_rerank_device,
    _exact_anchor_terms,
    _preserve_exact_anchor_candidates,
    _select_family_candidates,
    _preserve_query_aligned_evidence,
    expand_retrieval_query,
    build_sparse_query_variants,
    fuse_results,
    merge_retrieval_lanes,
    provenance_equivalent,
    provenance_safe_hybrid_fusion,
    rerank_results,
    run_dense_search,
    run_sparse_search,
    run_table_search,
)
from manuals_rag_retrieval.query_analysis import QueryAnalysis, analyze_query
from manuals_rag_schemas.documents import RetrievalChunk, SearchResult
from manuals_rag_schemas.enums import ChunkType
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.http.models import SparseVector


def _hybrid_result(
    chunk_id: str,
    content: str,
    *,
    score: float = 0.5,
    page: int = 10,
    model: str | None = "AX-100",
    stage: str = "dense",
) -> SearchResult:
    metadata = {"retrieval_stage": stage, "product_model": model} if model else {"retrieval_stage": stage}
    return SearchResult(
        chunk_id=chunk_id,
        score=score,
        title="AX manual",
        document_version_id="version-1",
        source_document_id="document-1",
        pages=[page],
        section_path=["Specifications"],
        content=content,
        metadata=metadata,
    )


def test_provenance_safe_hybrid_fusion_preserves_exact_term_recall_over_semantic_noise():
    exact = _hybrid_result(
        "exact-baud",
        "AX-100 baud rate: 9600 bps.",
        score=0.35,
        stage="exact_anchor",
    )
    semantic_noise = _hybrid_result(
        "semantic-noise",
        "The controller supports general communication settings.",
        score=0.98,
        model=None,
    )

    fused = provenance_safe_hybrid_fusion(
        [[semantic_noise], [exact]],
        "For AX-100, what baud rate is specified?",
    )

    assert fused[0].chunk_id == "exact-baud"
    assert fused[0].metadata["hybrid_exact_term_overlap"] >= 2


def test_provenance_safe_hybrid_fusion_rejects_explicit_wrong_model():
    wrong_model = _hybrid_result(
        "wrong-model",
        "AX-200 baud rate: 230400 bps.",
        score=1.0,
        model="AX-200",
    )
    correct_model = _hybrid_result(
        "correct-model",
        "AX-100 baud rate: 9600 bps.",
        score=0.2,
        stage="exact_anchor",
    )

    fused = provenance_safe_hybrid_fusion(
        [[wrong_model], [correct_model]],
        "For AX-100, what baud rate is specified?",
    )

    assert [item.chunk_id for item in fused] == ["correct-model"]


def test_exact_anchor_terms_preserve_manual_ui_labels_and_diagnostic_phrases():
    correction = _exact_anchor_terms(
        "Which menu item opens the input screen for Correction Value 1?",
        analyze_query("Which menu item opens the input screen for Correction Value 1?"),
    )
    plc = _exact_anchor_terms(
        "Does the LJ-S8000 automatically try to reconnect after a PLC link failure?",
        analyze_query("Does the LJ-S8000 automatically try to reconnect after a PLC link failure?"),
    )
    image = _exact_anchor_terms(
        "How do I select the full image range on the LJ-S8000?",
        analyze_query("How do I select the full image range on the LJ-S8000?"),
    )

    assert any("correction value 1" in term for term in correction)
    assert any("plc link failure" in term for term in plc)
    assert any("image range" in term or "full image range" in term for term in image)


def test_exact_anchor_terms_expand_raw_measurement_correction_field_query():
    query = "Where do I type the raw measurement for Correction Value 2?"
    terms = _exact_anchor_terms(query, analyze_query(query))
    expanded = expand_retrieval_query(query)

    assert any("input meas" in term for term in terms)
    assert any("before correction" in term for term in terms)
    assert "Before Correction" in expanded


def test_exact_anchor_terms_prioritize_source_labels_and_commands():
    baud = _exact_anchor_terms(
        "What baud rates are available for the LJ-S8000 RS-232C interface?",
        analyze_query("What baud rates are available for the LJ-S8000 RS-232C interface?"),
    )
    command = _exact_anchor_terms(
        "When should I use the EXW command to set the object number?",
        analyze_query("When should I use the EXW command to set the object number?"),
    )
    menu = _exact_anchor_terms(
        "Which menu item opens the input screen for Correction Value 1?",
        analyze_query("Which menu item opens the input screen for Correction Value 1?"),
    )

    assert any("rs 232c" in term or "rs-232c" in term for term in baud)
    assert any("exw" in term for term in command)
    assert any("correction value 1" in term for term in menu)
    assert menu.index(next(term for term in menu if "correction value 1" in term)) < len(menu)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (
            "Can I use EtherNet/IP with PROFINET on the LJ-S8000?",
            "cannot be used in conjunction with",
        ),
        (
            "Which measurement targets can I select on the LJ-S8000?",
            "Point/Auxiliary Target",
        ),
        (
            "Which field accepts the pre-correction measurement data on the LJ-S8000?",
            "Before Correction",
        ),
        (
            "Does the LJ-S8000 automatically try to reconnect after a PLC link failure?",
            "initialization process",
        ),
    ],
)
def test_shared_retrieval_query_expansion_adds_source_language_anchors(query, expected):
    assert expected.casefold() in expand_retrieval_query(query).casefold()


def test_merge_retrieval_lanes_deduplicates_and_records_query_variant_provenance():
    raw = _hybrid_result("shared", "RS-232C baud rate 9600", score=0.4).model_copy(
        update={"metadata": {"chunk_type": "spec_record"}}
    )
    expanded = raw.model_copy(update={"score": 0.7})
    expanded_only = _hybrid_result("expanded-only", "RS-232C interface settings", score=0.3)

    merged = merge_retrieval_lanes(
        [
            ("dense_raw", "original question", [raw]),
            ('dense_expanded', 'original question "RS-232C"', [expanded, expanded_only]),
        ],
        limit=4,
    )

    assert [item.chunk_id for item in merged] == ["shared", "expanded-only"]
    assert merged[0].score == 0.7
    assert merged[0].metadata["retrieval_lanes"] == ["dense_expanded", "dense_raw"]
    assert merged[0].metadata["retrieval_lane_ranks"] == {"dense_raw": 1, "dense_expanded": 1}
    assert len(merged[0].metadata["retrieval_query_variants"]) == 2


def test_special_search_keeps_bounded_unfiltered_fallback(monkeypatch):
    calls: list[dict[str, object]] = []

    class FakeStore:
        def search_dense(self, corpus_id, query, filters, limit=40):
            calls.append({"kind": "dense", "filters": filters, "limit": limit})
            return [_hybrid_result("dense-hit", "Voltage 24 V", score=0.5)]

        def search_sparse(self, corpus_id, query, filters, limit=40):
            calls.append({"kind": "sparse", "filters": filters, "limit": limit})
            return [_hybrid_result("sparse-hit", "Voltage 24 V", score=0.4)]

    analysis = analyze_query("What voltage applies to the AX-100?")
    results = retriever.run_special_search(
        FakeStore(),
        "What voltage applies to the AX-100?",
        ["manuals"],
        {"is_active": True},
        analysis,
        limit=12,
        fallback_limit=3,
    )

    assert results
    assert any(call["filters"] == {"is_active": True} and call["limit"] == 3 for call in calls)
    assert any("special_fallback" in lane for lane in results[0].metadata.get("retrieval_lanes", []))


def test_exact_anchor_preservation_covers_distinct_query_facets():
    query = "What baud rates are available for the AX-100 RS-232C interface?"
    analysis = analyze_query(query)
    baud = _hybrid_result(
        "baud-record",
        "AX-100 baud rates available: 9600, 19200, 38400 bps.",
        score=0.3,
        page=10,
    ).model_copy(update={"metadata": {"chunk_type": "spec_record", "exact_anchor": "baud rates"}})
    interface = _hybrid_result(
        "interface-record",
        "AX-100 RS-232C interface configuration and connector details.",
        score=0.2,
        page=11,
    ).model_copy(update={"metadata": {"chunk_type": "atomic_text", "exact_anchor": "rs-232c interface"}})

    preserved = _preserve_exact_anchor_candidates(
        [],
        [baud, interface],
        analysis,
        limit=4,
    )

    assert {item.chunk_id for item in preserved} == {"baud-record", "interface-record"}


def test_family_selection_keeps_exact_field_evidence_before_broad_context():
    query = "Which field accepts the pre-correction measurement data on the LJ-S8000?"
    broad = _hybrid_result(
        "broad-context",
        "A broad section describes correction procedures and measurement values.",
        score=4.0,
        page=101,
        model="LJ-S8000",
    ).model_copy(update={"metadata": {"chunk_type": "section_window", "product_model": "LJ-S8000"}})
    exact = _hybrid_result(
        "exact-field",
        "Input Meas. Value, then enter the current measurement values in the [Before Correction] field.",
        score=0.5,
        page=125,
        model="LJ-S8000",
    ).model_copy(update={"metadata": {"chunk_type": "atomic_text", "product_model": "LJ-S8000"}})

    selected = _select_family_candidates(
        [broad, exact],
        analyze_query(query),
        filters={},
        limit=6,
    )

    assert selected[0].chunk_id == "exact-field"


def test_query_aligned_evidence_restores_exact_relationship_after_rerank():
    query = "Does the LJ-S8000 automatically try to reconnect after a PLC link failure?"
    broad = _hybrid_result(
        "broad-context",
        "PLC communication settings and troubleshooting information.",
        score=5.0,
        page=352,
        model="LJ-S8000",
    ).model_copy(update={"metadata": {"chunk_type": "section_window", "product_model": "LJ-S8000"}})
    exact = _hybrid_result(
        "exact-reconnect",
        "The system failed to establish PLC: Link communication with the PLC, and the initialization process is occurring in order to reconnect.",
        score=0.4,
        page=304,
        model="LJ-S8000",
    ).model_copy(update={"metadata": {"chunk_type": "spec_record", "product_model": "LJ-S8000"}})

    preserved = _preserve_query_aligned_evidence(
        [broad],
        [exact],
        analyze_query(query),
        limit=4,
        retained_limit=2,
    )

    assert preserved[0].chunk_id == "exact-reconnect"


def test_exact_baud_spec_record_survives_broad_rerank_result():
    query = "What baud rates are available for the LJ-S8000 RS-232C interface?"
    broad = _hybrid_result(
        "broad-interface",
        "The RS-232C interface is described in the communication settings section.",
        score=5.0,
        page=377,
        model="LJ-S8000",
    ).model_copy(update={"metadata": {"chunk_type": "section_window", "product_model": "LJ-S8000"}})
    exact = _hybrid_result(
        "exact-baud",
        "Select the baud rate for the RS-232C interface from 9600, 19200, 38400, 57600, or 115200 bps.",
        score=0.2,
        page=249,
        model="LJ-S8000",
    ).model_copy(update={"metadata": {"chunk_type": "spec_record", "product_model": "LJ-S8000"}})

    preserved = _preserve_exact_anchor_candidates(
        [broad],
        [exact],
        analyze_query(query),
        limit=4,
        retained_limit=2,
    )

    assert preserved[0].chunk_id == "exact-baud"


def test_exact_evidence_is_reordered_when_already_present_below_top_window():
    query = "What baud rates are available for the LJ-S8000 RS-232C interface?"
    distractor = _hybrid_result(
        "broad-interface",
        "The RS-232C interface is described in the communication settings section.",
        score=5.0,
        page=377,
        model="LJ-S8000",
    ).model_copy(update={"metadata": {"chunk_type": "section_window"}})
    exact = _hybrid_result(
        "exact-baud",
        "Select the baud rate for the RS-232C interface from 9600, 19200, 38400, 57600, or 115200 bps.",
        score=0.2,
        page=249,
        model="LJ-S8000",
    ).model_copy(update={"metadata": {"chunk_type": "spec_record", "retrieval_stage": "exact_anchor"}})

    reordered = _preserve_exact_anchor_candidates(
        [distractor, exact],
        [exact],
        analyze_query(query),
        limit=4,
        retained_limit=2,
    )

    assert reordered[0].chunk_id == "exact-baud"


@pytest.mark.parametrize(
    ("query", "content", "chunk_type"),
    [
        (
            "What temperature rating is required for LJ-S8000 wiring?",
            "Use a wire with 80°C or higher temperature rating.",
            "atomic_text",
        ),
        (
            "When should I use the EXW command to set the object number?",
            "Start of program Specify the object number using the command [EXW].",
            "atomic_text",
        ),
        (
            "How do I select the full image range on the LJ-S8000?",
            "Image Region Generation Range: Select a generation range for the image region; Full image.",
            "atomic_text",
        ),
    ],
)
def test_query_evidence_anchor_score_covers_atomic_instruction_relationships(query, content, chunk_type):
    result = _hybrid_result("relationship", content).model_copy(
        update={"metadata": {"chunk_type": chunk_type, "retrieval_stage": "exact_anchor"}}
    )

    assert retriever._query_evidence_anchor_score(result, query) >= 2.0


def test_generic_holds_query_prefers_correction_value_one_duplicate():
    query = "Which field holds the measurement value before correction in the LJ-S8000?"
    correction_two = _hybrid_result(
        "correction-two",
        "Click [Correction Value 2] - [Input Meas. Value], then enter the current measurement values in the [Before Correction] field of [Correction Value 2].",
        page=101,
    ).model_copy(update={"metadata": {"chunk_type": "atomic_text"}})
    correction_one = _hybrid_result(
        "correction-one",
        "Click [Correction Value 1] - [Input Meas. Value], then enter the current measurement values in the [Before Correction] field of [Correction Value 1].",
        page=125,
    ).model_copy(update={"metadata": {"chunk_type": "atomic_text"}})

    assert retriever._query_evidence_anchor_score(correction_one, query) > retriever._query_evidence_anchor_score(correction_two, query)


def test_exact_anchor_terms_add_field_label_alias_for_pre_correction_data():
    query = "Which field accepts the pre-correction measurement data on the LJ-S8000?"
    anchors = _exact_anchor_terms(query, analyze_query(query))

    assert "before correction" in anchors
    assert "input meas value" in anchors


def test_targetless_pre_correction_promotion_prefers_direct_value_one_field_over_parent_context():
    broad_parent = _hybrid_result(
        "broad-parent",
        "Manual context for correction values and the [Before Correction] field.",
        page=101,
    ).model_copy(update={
        "metadata": {
            "retrieval_stage": "parent_section",
            "context_window": "Correction Value 1 is described elsewhere in this section.",
        }
    })
    direct_value_one = _hybrid_result(
        "direct-value-one",
        "3 Click [Correction Value 1] - [Input Meas. Value], then enter the current measurement values in the [Before Correction] field of [Correction Value 1].",
        page=125,
    )

    promoted = retriever._promote_targetless_pre_correction_candidates(
        [broad_parent, direct_value_one],
        [],
        "Which field holds the measurement value before correction in the LJ-S8000?",
    )

    assert promoted[0].chunk_id == "direct-value-one"


def test_provenance_equivalence_accepts_distinct_chunk_ids_without_claiming_history():
    lexical = _hybrid_result("current-id", "AX-100 baud rate: 9600 bps.", stage="exact_anchor")
    semantic = _hybrid_result("replacement-id", "AX-100 baud rate: 9600 bps.", stage="dense")

    assert provenance_equivalent(lexical, semantic)
    fused = provenance_safe_hybrid_fusion([[lexical], [semantic]], "For AX-100, what baud rate is specified?")

    assert len(fused) == 1
    assert fused[0].metadata["equivalent_chunk_ids"] == ["replacement-id"]
    assert fused[0].metadata["historical_identity"] == "not_asserted"


def test_provenance_equivalence_rejects_same_content_on_wrong_page():
    expected_page = _hybrid_result("page-10", "AX-100 baud rate: 9600 bps.", page=10)
    wrong_page = _hybrid_result("page-11", "AX-100 baud rate: 9600 bps.", page=11)

    assert not provenance_equivalent(expected_page, wrong_page)
    fused = provenance_safe_hybrid_fusion(
        [[expected_page], [wrong_page]],
        "For AX-100, what baud rate is specified?",
        filters={"page_from": 10, "page_to": 10},
    )
    assert [item.chunk_id for item in fused] == ["page-10"]


def test_stage_capture_persists_ranked_bounded_evidence():
    result = SearchResult(
        chunk_id="chunk-1",
        score=0.75,
        title="Manual",
        document_version_id="version-1",
        source_document_id="document-1",
        pages=[3],
        section_path=["Setup"],
        content="x" * 1300,
        metadata={"retrieval_stage": "dense", "stage_rank": 1},
    )

    with retriever.capture_retrieval_stages() as snapshots:
        retriever._record_stage_snapshot("dense", "setup query", [result])

    assert snapshots[0]["stage"] == "dense"
    assert snapshots[0]["results"][0]["rank"] == 1
    assert snapshots[0]["results"][0]["chunk_id"] == "chunk-1"
    assert len(snapshots[0]["results"][0]["evidence_text"]) == 1200
    assert snapshots[0]["results"][0]["evidence_truncated"] is True


def test_vs_model_prefix_is_not_treated_as_comparison_operator():
    analysis = analyze_query(
        "In the AS_145861 VS-C specification manual, what frame rate is listed "
        "for the VS-C160M/CX model?"
    )

    assert "comparison" not in analysis.query_types
    assert "VS-C160M" in analysis.product_identifiers


def test_vs_camera_procedure_is_not_treated_as_comparison():
    analysis = analyze_query("How do you setup a custom screen on the VS camera?")

    assert "how_to" in analysis.query_types
    assert "comparison" not in analysis.query_types
    assert "comparison_sides" not in retriever._requested_evidence_facets(
        analysis.raw_query, analysis
    )


def test_substage_timings_are_persisted_with_result_counts():
    with retriever.capture_retrieval_stages() as snapshots:
        result = retriever._measure_substage("metadata_selection", "setup query", lambda: [1, 2])

    assert result == [1, 2]
    assert snapshots[0]["stage"] == "timing"
    assert snapshots[0]["snapshot_type"] == "timing"
    assert snapshots[0]["substage"] == "metadata_selection"
    assert snapshots[0]["query"] == "setup query"
    assert snapshots[0]["duration_ms"] >= 0
    assert snapshots[0]["result_count"] == 2


def test_parallel_branches_execute_concurrently_and_publish_in_declared_order():
    rendezvous = Barrier(2)

    def branch(chunk_id: str):
        def run():
            rendezvous.wait(timeout=2)
            return [
                SearchResult(
                    chunk_id=chunk_id,
                    score=1.0,
                    title="Manual",
                    document_version_id="version-1",
                    source_document_id="document-1",
                    pages=[1],
                    section_path=["Setup"],
                    content=chunk_id,
                    metadata={},
                )
            ]

        return run

    with retriever.capture_retrieval_stages() as snapshots:
        results = retriever._run_parallel_branches(
            "setup query",
            [("dense", branch("dense-1")), ("sparse", branch("sparse-1"))],
            max_workers=2,
        )

    assert list(results) == ["dense", "sparse"]
    assert [results[name][0].chunk_id for name in results] == ["dense-1", "sparse-1"]
    assert [snapshot["substage"] for snapshot in snapshots] == ["dense", "sparse"]


def test_parallel_branches_isolate_one_branch_failure_and_capture_telemetry(caplog):
    expected = SearchResult(
        chunk_id="lexical-1",
        score=1.0,
        title="Manual",
        document_version_id="version-1",
        source_document_id="document-1",
        pages=[1],
        section_path=["Setup"],
        content="answer-bearing evidence",
        metadata={},
    )

    def timed_out():
        raise TimeoutError("timed out")

    with retriever.capture_retrieval_stages() as snapshots, caplog.at_level(logging.WARNING):
        results = retriever._run_parallel_branches(
            "setup query",
            [("special", timed_out), ("contextual_lexical", lambda: [expected])],
            max_workers=2,
        )

    assert results == {"special": [], "contextual_lexical": [expected]}
    assert [snapshot["substage"] for snapshot in snapshots] == ["special", "contextual_lexical"]
    assert snapshots[0]["failed"] is True
    assert snapshots[0]["error_type"] == "TimeoutError"
    assert snapshots[0]["result_count"] == 0
    assert "Retrieval branch special failed" in caplog.text


def test_parallel_branches_normalize_none_to_empty_result_set():
    results = retriever._run_parallel_branches(
        "setup query",
        [("optional", lambda: None), ("contextual_lexical", lambda: [])],
        max_workers=2,
    )

    assert results == {"optional": [], "contextual_lexical": []}


def test_qdrant_branch_concurrency_is_globally_bounded(monkeypatch):
    active = 0
    maximum_active = 0
    lock = Lock()
    monkeypatch.setattr(retriever, "_QDRANT_BRANCH_SEMAPHORE", BoundedSemaphore(1))

    def branch():
        def run():
            nonlocal active, maximum_active
            with lock:
                active += 1
                maximum_active = max(maximum_active, active)
            sleep(0.02)
            with lock:
                active -= 1
            return []

        return lambda: retriever._run_qdrant_branch(run)

    retriever._run_parallel_branches(
        "setup query",
        [("dense", branch()), ("sparse", branch())],
        max_workers=2,
    )

    assert maximum_active == 1


def test_qdrant_branch_normalizes_none_to_empty_result_set():
    assert retriever._run_qdrant_branch(lambda: None) == []


def test_metadata_selection_normalizes_none_search_results(monkeypatch):
    store = Mock()
    store.search_document_metadata_exact_references.return_value = None
    store.search_document_metadata.return_value = None
    monkeypatch.setattr(retriever, "_explicit_document_reference_tokens", lambda _query: ["CA-EN100U"])

    filters, hits = retriever.select_documents_from_metadata(
        store,
        "CA-EN100U power wiring",
        ["manuals_vendor_keyence"],
        {},
    )

    assert filters == {}
    assert hits == []


def test_metadata_selection_falls_back_to_chunk_lanes_when_embedding_is_unavailable():
    class OfflineMetadataStore:
        def search_document_metadata(self, **_kwargs):
            raise RuntimeError("embedding service unavailable")

    filters, hits = retriever.select_documents_from_metadata(
        OfflineMetadataStore(),
        "XG-X2802 CA-E100 camera count",
        ["manuals_vendor_keyence"],
        {"is_active": True},
    )

    assert filters == {"is_active": True}
    assert hits == []


def test_measurement_promotion_keeps_locally_bound_mode_value_after_rerank():
    generic = SearchResult(
        chunk_id="utility-cap-time",
        score=1.0,
        title="IV4 Manual",
        document_version_id="v1",
        source_document_id="doc-iv4",
        pages=[446],
        section_path=["Utility"],
        content=(
            "Operation information includes Cap. Time statistics. "
            + "x " * 220
            + "Utility includes High Speed program switching and Simulator 7."
        ),
        metadata={"chunk_type": "section_window"},
    )
    high_speed = SearchResult(
        chunk_id="high-speed-12ms",
        score=0.8,
        title="IV4 Manual",
        document_version_id="v1",
        source_document_id="doc-iv4",
        pages=[94],
        section_path=["Operation Mode"],
        content="Operation Mode: High Speed; Cap. Time: 12ms; Max. No. of Detections: 10",
        metadata={"chunk_type": "table_record"},
    )

    promoted = retriever._promote_measurement_candidates(
        [generic],
        [generic, high_speed],
        "What capture time does the High Speed mode use on the IV4-G120?",
        limit=12,
    )

    assert promoted[0].chunk_id == "high-speed-12ms"
    assert promoted[0].metadata["retrieval_stage"] == "measurement_promoted"


def test_initial_output_polarity_adds_manual_table_label_aliases():
    query = "Which output polarity does the W500 use out of the box?"
    analysis = analyze_query(query)

    terms = retriever._lexical_table_terms(query, analysis)

    assert {"selection", "initial", "npn", "pnp"}.issubset(terms)


def test_dependent_power_source_lookup_adds_structured_table_aliases():
    query = "How is that encoder head powered; constrain the lookup to CA-EN100H?"
    analysis = analyze_query(query)

    terms = retriever._lexical_table_terms(query, analysis)

    assert {"power", "supply", "powersupply"}.issubset(terms)
    assert retriever._structured_prompt_phrase(query) == "powersupply"


def test_xgx_xt_system_configuration_diagram_adds_answer_neutral_query_variant():
    query = (
        "Which XG-X controllers are shown in the system configuration diagram "
        "when connected to an XT controller?"
    )

    assert retriever._structured_configuration_query_variant(query) == (
        "System configuration diagram XG when connected to XT controller models"
    )


def test_structured_configuration_query_variant_rejects_partial_intents():
    assert retriever._structured_configuration_query_variant(
        "Which XG-X controllers support an XT camera?"
    ) is None
    assert retriever._structured_configuration_query_variant(
        "Which controllers are shown in the system configuration diagram?"
    ) is None


def test_ljx8000_ocr_output_character_count_adds_answer_neutral_query_variant():
    query = "How does the LJ-X8000 determine the number of characters output for EtherNet/IP?"

    assert retriever._ocr_output_character_count_query_variant(query) == (
        "LJ-X8000 EtherNet/IP output format number of characters character extraction OCR tool"
    )


def test_ocr_output_character_count_query_variant_rejects_partial_intents():
    assert retriever._ocr_output_character_count_query_variant(
        "How many characters can the LJ-X8000 output?"
    ) is None
    assert retriever._ocr_output_character_count_query_variant(
        "How is the EtherNet/IP output buffer formatted?"
    ) is None


def test_ocr_output_character_count_promotion_requires_exact_rule():
    exact = SearchResult(
        chunk_id="exact-ocr-rule",
        score=0.4,
        title="LJ-X8000 EtherNet/IP manual",
        document_version_id="v1",
        source_document_id="doc-1",
        pages=[28],
        section_path=["Output format"],
        content=(
            'The number of characters output is determined by the value set for the '
            '"number of characters for character extraction" for the OCR tool.'
        ),
        metadata={"chunk_type": "table_record"},
    )
    topical = exact.model_copy(
        update={
            "chunk_id": "topical-neighbor",
            "content": "EtherNet/IP output failed because the output buffer is full.",
        }
    )

    promoted = retriever._promote_ocr_output_character_count_candidates(
        [topical],
        [topical, exact],
        "How does the LJ-X8000 determine the number of characters output for EtherNet/IP?",
    )

    assert promoted[0].chunk_id == "exact-ocr-rule"
    assert promoted[0].metadata["retrieval_stage"] == "ocr_output_character_count_promoted"


def test_ocr_output_character_count_promotion_rejects_unscoped_query():
    result = SearchResult(
        chunk_id="exact-ocr-rule",
        score=1.0,
        title="Manual",
        document_version_id="v1",
        source_document_id="doc-1",
        pages=[1],
        section_path=["Output format"],
        content='number of characters for character extraction',
        metadata={"chunk_type": "table_record"},
    )

    assert retriever._promote_ocr_output_character_count_candidates(
        [result], [result], "How many characters can the OCR tool output?"
    ) == [result]


def test_default_spec_lookup_promotes_exact_structured_table_rows():
    generic = SearchResult(
        chunk_id="generic-output",
        score=1.0,
        title="LR-W500 instruction manual",
        document_version_id="v1",
        source_document_id="doc-w500",
        pages=[1],
        section_path=["Wiring"],
        content="The NPN or PNP output can be selected during initial setup.",
        metadata={"chunk_type": "atomic_text"},
    )
    exact = SearchResult(
        chunk_id="initial-polarity",
        score=0.8,
        title="LR-W500 instruction manual",
        document_version_id="v1",
        source_document_id="doc-w500",
        pages=[4],
        section_path=["Initial values"],
        content=(
            "Column headers: Initial value; Row headers: Item > NPN/PNP selection; "
            "Cell value: NPN"
        ),
        metadata={"chunk_type": "table_record", "table_column_headers": ["Initial value"]},
    )
    query = "Which output polarity does the W500 use out of the box?"

    promoted = retriever._promote_structured_table_candidates(
        [generic],
        [exact],
        analyze_query(query),
        limit=12,
    )

    assert promoted[0].chunk_id == "initial-polarity"
    assert promoted[0].metadata["retrieval_stage"] == "structured_table_promoted"


def test_measurement_promotion_prefers_requested_model_and_subject_terms():
    unrelated = SearchResult(
        chunk_id="other-temperature",
        score=1.0,
        title="Other light manual",
        document_version_id="v1",
        source_document_id="other-doc",
        pages=[1],
        section_path=["Ambient temperature"],
        content="CA-S2040 ambient temperature: 0 to 50°C.",
        metadata={"chunk_type": "table_record", "product_model": "CA-S2040"},
    )
    requested = SearchResult(
        chunk_id="dzw-temperature",
        score=0.8,
        title="Lighting guide",
        document_version_id="v1",
        source_document_id="dzw-doc",
        pages=[42],
        section_path=["Environmental resistance"],
        content=(
            "Environmental resistance of the CA-DZW50X light components: "
            "ambient temperature 0 to 40°C (32°F to 104°F)."
        ),
        metadata={"chunk_type": "atomic_text", "product_model": "CA-DZW50X"},
    )
    query = "What ambient temperature range supports the CA-DZW50X light components?"

    promoted = retriever._promote_measurement_candidates(
        [unrelated],
        [unrelated, requested],
        query,
        analysis=analyze_query(query),
        limit=12,
    )

    assert promoted[0].chunk_id == "dzw-temperature"


def test_measurement_promotion_restores_scoped_axis_range_from_routed_manual():
    generic = SearchResult(
        chunk_id="generic-range",
        score=1.0,
        title="LJ-S8000 user manual",
        document_version_id="v1",
        source_document_id="generic-doc",
        pages=[27],
        section_path=["Mounting"],
        content="Align the head using the LJ-S Series head measurement range.",
        metadata={"chunk_type": "atomic_text", "product_model": "LJ-S8000"},
    )
    exact = SearchResult(
        chunk_id="lj-s015-z-range",
        score=0.8,
        title="LJ-S8000 configuration guide",
        document_version_id="v2",
        source_document_id="routed-doc",
        pages=[3],
        section_path=["Specifications"],
        content=(
            "Model name: Measurement range (Z); LJ-S015: ±4 mm (F.S. = 8 mm); "
            "LJ-S025: ±9 mm (F.S. = 18 mm)"
        ),
        metadata={"chunk_type": "table_record", "product_model": "LJ-S8000"},
    )
    query = "What is the Z-axis measurement range for the LJ-S015 sensor?"

    promoted = retriever._promote_measurement_candidates(
        [generic],
        [generic, exact],
        query,
        analysis=analyze_query(query),
        limit=12,
    )

    assert promoted[0].chunk_id == "lj-s015-z-range"
    assert promoted[0].metadata["retrieval_stage"] == "measurement_promoted"


def test_measurement_range_promotion_prefers_bound_table_over_broad_window():
    broad = SearchResult(
        chunk_id="broad-window",
        score=1.0,
        title="LJ-S8000 user manual",
        document_version_id="v1",
        source_document_id="broad-doc",
        pages=[27],
        section_path=["Mounting"],
        content=(
            "LJ-S015 Z-axis measurement range is ±4 mm (F.S. = 8 mm). "
            + "General installation context. " * 200
        ),
        metadata={"chunk_type": "section_window", "product_model": "LJ-S8000"},
    )
    exact = SearchResult(
        chunk_id="bound-table",
        score=0.8,
        title="LJ-S8000 configuration guide",
        document_version_id="v2",
        source_document_id="routed-doc",
        pages=[3],
        section_path=["Specifications"],
        content="Model name: Measurement range (Z); LJ-S015: ±4 mm (F.S. = 8 mm)",
        metadata={"chunk_type": "table_record", "product_model": "LJ-S8000"},
    )
    query = "What is the Z-axis measurement range for the LJ-S015 sensor?"

    promoted = retriever._promote_measurement_candidates(
        [broad],
        [broad, exact],
        query,
        analysis=analyze_query(query),
        limit=12,
    )

    assert promoted[0].chunk_id == "bound-table"


def test_measurement_promotion_prefers_complete_option_set_over_warning():
    broad_section = SearchResult(
        chunk_id="broad-voltage-section",
        score=1.1,
        title="CV-X user manual",
        document_version_id="v1",
        source_document_id="doc-cvx",
        pages=list(range(715, 726)),
        section_path=["Light controller"],
        content=(
            "Select either 12V (Default) or 24V for the voltage supplied to the "
            "CA-DC40E light controller. " + "Other illumination controller settings. " * 200
        ),
        metadata={"chunk_type": "section_window"},
    )
    warning = SearchResult(
        chunk_id="voltage-warning",
        score=1.0,
        title="CV-X user manual",
        document_version_id="v1",
        source_document_id="doc-cvx",
        pages=[719],
        section_path=["Light controller"],
        content=(
            "Connecting a 12 V illumination unit when the CA-DC40E setting voltage is "
            "24 V may damage the controller."
        ),
        metadata={"chunk_type": "warning_record"},
    )
    option_set = SearchResult(
        chunk_id="voltage-options",
        score=0.8,
        title="CV-X user manual",
        document_version_id="v1",
        source_document_id="doc-cvx",
        pages=[719],
        section_path=["Light controller"],
        content=(
            "Select either 12V (Default) or 24V for the voltage supplied to the "
            "CA-DC40E light controller."
        ),
        metadata={"chunk_type": "atomic_text"},
    )
    query = (
        "Which voltage options can be selected for an illumination unit connected to "
        "the CA-DC40E light controller?"
    )

    promoted = retriever._promote_measurement_candidates(
        [warning],
        [warning, broad_section, option_set],
        query,
        analysis=analyze_query(query),
        limit=12,
    )

    assert promoted[0].chunk_id == "voltage-options"
    assert promoted[0].metadata["retrieval_stage"] == "measurement_promoted"


def test_measurement_promotion_prefers_complete_response_light_condition():
    generic = SearchResult(
        chunk_id="generic-response-time",
        score=1.0,
        title="LR-W70(C) manual",
        document_version_id="v1",
        source_document_id="doc-lrw70",
        pages=[1],
        section_path=["Specifications"],
        content="Response time: 500 µs/2.1 ms/21 ms/200 ms/1 s selectable.",
        metadata={"chunk_type": "table_record"},
    )
    complete = SearchResult(
        chunk_id="response-light-condition",
        score=0.8,
        title="LR-W70(C) manual",
        document_version_id="v1",
        source_document_id="doc-lrw70",
        pages=[7],
        section_path=["SET"],
        content=(
            "When using 500 μ s or 2.1 ms response time, the indicators may be displayed "
            "if light intensity is saturated or insufficient. Recalibrate the sensor."
        ),
        metadata={"chunk_type": "atomic_text"},
    )
    query = (
        "At the 500 µs or 2.1 ms response-time settings, what conditions can make the "
        "LR-W70(C) display the saturation or insufficient-light indicators?"
    )

    promoted = retriever._promote_measurement_candidates(
        [generic],
        [generic, complete],
        query,
        analysis=analyze_query(query),
        limit=12,
    )

    assert promoted[0].chunk_id == "response-light-condition"


def test_input_terminal_count_rejects_output_row_with_same_header():
    output_row = SearchResult(
        chunk_id="outputs",
        score=1.0,
        title="IV4 Manual",
        document_version_id="v1",
        source_document_id="doc-iv4",
        pages=[446],
        section_path=["Specifications"],
        content="Row headers: Number of inputs; Cell value: 8 (OUT1 to OUT8)",
        metadata={"chunk_type": "table_record", "product_model": "IV4-G120"},
    )
    input_row = SearchResult(
        chunk_id="inputs",
        score=0.8,
        title="IV4 Manual",
        document_version_id="v1",
        source_document_id="doc-iv4",
        pages=[446],
        section_path=["Specifications"],
        content="Row headers: Number of inputs; Cell value: 8 (IN1 to IN8)",
        metadata={"chunk_type": "table_record", "product_model": "IV4-G120"},
    )
    query = "How many input terminals does the IV4-G120 provide?"

    promoted = retriever._promote_measurement_candidates(
        [output_row],
        [output_row, input_row],
        query,
        analysis=analyze_query(query),
        limit=12,
    )

    assert promoted[0].chunk_id == "inputs"


def test_named_setting_promotion_keeps_exact_labeled_table_row():
    wrong = SearchResult(
        chunk_id="generic-tolerance",
        score=1.0,
        title="Tool manual",
        document_version_id="v1",
        source_document_id="wrong-doc",
        pages=[1],
        section_path=["Judgment"],
        content="Set upper and lower tolerance limits for measured values.",
        metadata={"chunk_type": "section_window"},
    )
    exact = SearchResult(
        chunk_id="distortion-setting",
        score=0.8,
        title="Pattern manual",
        document_version_id="v1",
        source_document_id="right-doc",
        pages=[247],
        section_path=["Pattern settings"],
        content=(
            "Setting item: Distortion Tolerance Range; Settings: Use a fine search when "
            "edge skew is within the specified pixel value."
        ),
        metadata={"chunk_type": "table_record"},
    )

    promoted = retriever._promote_named_setting_candidates(
        [wrong],
        [wrong, exact],
        "What does the Distortion Tolerance Range setting control?",
    )

    assert promoted[0].chunk_id == "distortion-setting"
    assert promoted[0].metadata["retrieval_stage"] == "named_setting_promoted"


def test_named_setting_promotion_keeps_explicit_multiword_parameter_row():
    wrong = SearchResult(
        chunk_id="course-image-reduction",
        score=1.0,
        title="LJ-X8000 manual",
        document_version_id="v1",
        source_document_id="doc-1",
        pages=[255],
        section_path=["Search"],
        content=(
            "Setting item: Course Search Image Reduction Rate; Settings: "
            "Image compression from 0 to 16."
        ),
        metadata={"chunk_type": "table_record"},
    )
    exact = SearchResult(
        chunk_id="rough-feature-reduction",
        score=0.8,
        title="LJ-X8000 manual",
        document_version_id="v1",
        source_document_id="doc-1",
        pages=[250],
        section_path=["Search"],
        content=(
            "Setting item: Rough Search Characteristic Reduction Rate; Settings: "
            "Feature compression from 0 to 10."
        ),
        metadata={"chunk_type": "table_record"},
    )

    promoted = retriever._promote_named_setting_candidates(
        [wrong],
        [wrong, exact],
        "How does the Rough Search Characteristic Reduction Rate affect feature compression?",
    )

    assert promoted[0].chunk_id == "rough-feature-reduction"
    assert promoted[0].metadata["retrieval_stage"] == "named_setting_promoted"


def test_named_setting_configuration_query_enables_exact_table_lexical_route():
    query = "For CV-X482, what does the Condition list setting control?"
    analysis = analyze_query(query)

    terms = retriever._lexical_table_terms(query, analysis)
    phrase = retriever._structured_prompt_phrase(query)

    assert "configuration" in analysis.query_types
    assert {"condition", "list", "cvx482"}.issubset(set(terms))
    assert phrase == "conditionlist"

    answer_row = {
        "content": (
            "Column headers: Settings; Row headers: Condition list; "
            "Cell value: A maximum of 16 reference conditions can be set."
        ),
        "metadata_json": {
            "table_cell": True,
            "table_row_headers": ["Condition list"],
            "table_column_headers": ["Settings"],
            "product_model": "CV-X482",
        },
        "priority_score": 13.0,
    }
    label_only_cell = {
        "content": "Column headers: Setting item; Cell value: Condition list",
        "metadata_json": {
            "table_cell": True,
            "table_row_headers": [],
            "table_column_headers": ["Setting item"],
            "product_model": "CV-X482",
        },
        "priority_score": 13.0,
    }

    assert retriever._table_lexical_score(answer_row, terms, phrase) > retriever._table_lexical_score(
        label_only_cell,
        terms,
        phrase,
    )


def test_named_setting_promotion_accepts_leading_product_scope():
    wrong = SearchResult(
        chunk_id="condition-label-only",
        score=1.0,
        title="CV-X Manual",
        document_version_id="v1",
        source_document_id="doc-1",
        pages=[459],
        section_path=["Settings"],
        content="Column headers: Setting item; Cell value: Condition list",
        metadata={"chunk_type": "table_record", "product_model": "CV-X482"},
    )
    exact = SearchResult(
        chunk_id="condition-list-value",
        score=0.8,
        title="CV-X Manual",
        document_version_id="v1",
        source_document_id="doc-1",
        pages=[459],
        section_path=["Settings"],
        content=(
            "Setting item: Condition list; Settings: A maximum of 16 reference "
            "conditions can be set."
        ),
        metadata={"chunk_type": "table_record", "product_model": "CV-X482"},
    )

    promoted = retriever._promote_named_setting_candidates(
        [wrong],
        [wrong, exact],
        "For CV-X482, what does the Condition list setting control?",
    )

    assert promoted[0].chunk_id == "condition-list-value"
    assert promoted[0].metadata["retrieval_stage"] == "named_setting_promoted"


def test_fuse_rrf_prefers_documents_present_in_multiple_result_sets():
    dense = [
        SearchResult(
            chunk_id="shared",
            score=0.1,
            title="Doc",
            document_version_id="ver-1",
            source_document_id="doc-1",
            pages=[1],
            section_path=["Section"],
            content="shared result",
            metadata={},
        ),
        SearchResult(
            chunk_id="dense-only",
            score=0.2,
            title="Doc",
            document_version_id="ver-1",
            source_document_id="doc-2",
            pages=[1],
            section_path=["Section"],
            content="dense result",
            metadata={},
        ),
    ]
    sparse = [
        SearchResult(
            chunk_id="shared",
            score=0.05,
            title="Doc",
            document_version_id="ver-1",
            source_document_id="doc-1",
            pages=[1],
            section_path=["Section"],
            content="shared result",
            metadata={},
        )
    ]
    fused = QdrantStore.fuse_rrf([dense, sparse], limit=2)
    assert fused[0].chunk_id == "shared"


def test_rerank_results_uses_haystack_ranker_order(monkeypatch):
    results = [
        SearchResult(
            chunk_id="first",
            score=0.09,
            title="Doc 1",
            document_version_id="ver-1",
            source_document_id="doc-1",
            pages=[1],
            section_path=["Section"],
            content="first",
            metadata={},
        ),
        SearchResult(
            chunk_id="second",
            score=0.08,
            title="Doc 2",
            document_version_id="ver-1",
            source_document_id="doc-2",
            pages=[1],
            section_path=["Section"],
            content="second",
            metadata={},
        ),
    ]

    class FakeRanker:
        def run(self, query: str, documents: list[object]) -> dict[str, list[object]]:
            assert query == "test query"
            assert [document.id for document in documents] == ["first", "second"]
            return {
                "documents": [
                    SimpleNamespace(id="second", score=0.91, meta={"chunk_id": "second"}),
                    SimpleNamespace(id="first", score=0.55, meta={"chunk_id": "first"}),
                ]
            }

    monkeypatch.setattr(retriever, "_to_rerank_documents", lambda items: [SimpleNamespace(id=item.chunk_id) for item in items])
    monkeypatch.setattr(retriever, "_get_reranker", lambda: FakeRanker())

    reranked = rerank_results(results, "test query", limit=2)
    assert [item.chunk_id for item in reranked] == ["second", "first"]
    assert reranked[0].metadata["rerank_score"] == 0.91
    assert reranked[0].score > reranked[1].score


def test_rerank_results_falls_back_to_fused_order_when_ranker_fails(monkeypatch):
    results = [
        SearchResult(
            chunk_id="first",
            score=0.09,
            title="Doc 1",
            document_version_id="ver-1",
            source_document_id="doc-1",
            pages=[1],
            section_path=["Section"],
            content="first",
            metadata={},
        ),
        SearchResult(
            chunk_id="second",
            score=0.08,
            title="Doc 2",
            document_version_id="ver-1",
            source_document_id="doc-2",
            pages=[1],
            section_path=["Section"],
            content="second",
            metadata={},
        ),
    ]

    monkeypatch.setattr(retriever, "_to_rerank_documents", lambda items: (_ for _ in ()).throw(RuntimeError("boom")))

    reranked = rerank_results(results, "test query", limit=2)
    assert [item.chunk_id for item in reranked] == ["first", "second"]


def test_resolve_rerank_device_prefers_cuda_when_available(monkeypatch):
    monkeypatch.setattr(retriever, "settings", SimpleNamespace(haystack_rerank_device="auto"))
    monkeypatch.setattr(retriever, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)))

    class FakeComponentDevice:
        @staticmethod
        def from_str(value: str) -> str:
            return value

    import sys

    monkeypatch.setitem(sys.modules, "haystack.utils", SimpleNamespace(ComponentDevice=FakeComponentDevice))
    assert _resolve_rerank_device() == "cuda:0"


def test_resolve_rerank_device_returns_cpu_when_cuda_unavailable(monkeypatch):
    monkeypatch.setattr(retriever, "settings", SimpleNamespace(haystack_rerank_device="auto", haystack_rerank_require_gpu=False))
    monkeypatch.setattr(retriever, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    assert _resolve_rerank_device() is None


def test_resolve_rerank_device_fails_closed_when_cuda_unavailable(monkeypatch):
    monkeypatch.setattr(retriever, "settings", SimpleNamespace(haystack_rerank_device="auto", haystack_rerank_require_gpu=True))
    monkeypatch.setattr(retriever, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    with pytest.raises(retriever.RerankerGpuRequiredError, match="stopping retrieval"):
        _resolve_rerank_device()


def test_query_analysis_prefers_section_windows_for_command_flow_queries():
    analysis = analyze_query("What does the manual say about command timing and handshake flags?")
    assert "operational_flow" in analysis.query_types
    assert "section_window" in analysis.preferred_chunk_types


def test_query_analysis_handles_revision_history_queries():
    analysis = analyze_query("What is the latest revision history for LJ-X8000?")
    assert "revision_history" in analysis.query_types
    assert analysis.preferred_metadata_filters["version_signal"] == "true"


def test_query_analysis_marks_applies_to_field_questions_as_structured_lookup():
    analysis = analyze_query("What address 1041 applies to Model-120?")
    assert "structured_lookup" in analysis.query_types
    assert "table_record" in analysis.preferred_chunk_types
    assert "spec_record" in analysis.preferred_chunk_types


def test_query_analysis_marks_detection_applies_questions_as_structured_lookup():
    analysis = analyze_query("What detection applies to IV4-G120?")

    assert "structured_lookup" in analysis.query_types
    assert analysis.product_model == "IV4-G120"
    assert "comparison" not in analysis.query_types


def test_query_analysis_marks_plural_values_apply_questions_as_structured_lookup():
    analysis = analyze_query("What address values apply for IV4-G120 and IV4-G600CA?")

    assert "structured_lookup" in analysis.query_types
    assert analysis.product_model == "IV4-G120"
    assert analysis.product_identifiers == ["IV4-G120", "IV4-G600CA"]


def test_query_analysis_marks_where_do_i_set_questions_as_configuration_how_to():
    analysis = analyze_query("Where do I set overlap distance for the scanner?")

    assert "configuration" in analysis.query_types
    assert "how_to" in analysis.query_types
    assert "procedure_record" in analysis.preferred_chunk_types
    assert "section_window" in analysis.preferred_chunk_types


def test_query_analysis_marks_compound_multi_product_specs_as_comparison_lookup():
    analysis = analyze_query(
        "For the controller, what enclosure rating is listed for MOD1-A manual, "
        "and what shock-resistance value is listed for MOD2-B documentation?"
    )

    assert "spec_lookup" in analysis.query_types
    assert "comparison" in analysis.query_types
    assert "table_record" in analysis.preferred_chunk_types
    assert analysis.requested_doc_kind == "manual"


def test_query_analysis_extracts_bare_product_names_in_comparisons():
    analysis = analyze_query(
        "Compare the XG-X corrective action for an unsupported SD card access failure "
        "with the CV-X482 corrective action."
    )

    assert "comparison" in analysis.query_types
    assert "XG-X" in analysis.product_identifiers
    assert "CV-X482" in analysis.product_identifiers


def test_query_analysis_extracts_short_letter_number_products_in_comparisons():
    analysis = analyze_query(
        "For SV2 and LJ-S8000 data tables, compare the details listed for symptom monitoring "
        "supported data types with the Index UINT entry."
    )

    assert "comparison" in analysis.query_types
    assert analysis.product_identifiers[:2] == ["SV2", "LJ-S8000"]


def test_query_analysis_does_not_extract_embedded_model_prefix_in_comparisons():
    analysis = analyze_query("Compare IV-HG500CA and IV4-G600CA memory read errors.")

    assert "comparison" in analysis.query_types
    assert "IV-HG500CA" in analysis.product_identifiers
    assert "IV4-G600CA" in analysis.product_identifiers
    assert "IV4" not in analysis.product_identifiers


def test_query_analysis_marks_data_number_applies_questions_as_structured_lookup():
    analysis = analyze_query("What 0068 data4 applies to VS Series Vision System with Built-in AI?")

    assert "structured_lookup" in analysis.query_types
    assert "table_record" in analysis.preferred_chunk_types
    assert "comparison" not in analysis.query_types


def test_query_analysis_marks_summary_applies_questions_as_structured_lookup():
    analysis = analyze_query("What summary average applies to XG-X Series?")

    assert "structured_lookup" in analysis.query_types
    assert "table_record" in analysis.preferred_chunk_types


def test_query_analysis_marks_listed_value_table_path_questions_as_structured_lookup():
    analysis = analyze_query(
        "What value is listed for LumiTrax Capture Settings Track Moving Object: "
        "Pattern Region: Height Number Format?"
    )

    assert "structured_lookup" in analysis.query_types
    assert "configuration" in analysis.query_types
    assert "table_record" in analysis.preferred_chunk_types


def test_query_analysis_marks_reverse_table_lookup_questions_as_structured_lookup():
    analysis = analyze_query("For X8000 Series, what Setting item for Settings selects width measure?")

    assert "structured_lookup" in analysis.query_types
    assert "table_record" in analysis.preferred_chunk_types


def test_query_analysis_marks_specified_for_model_questions_as_spec_lookup():
    analysis = analyze_query("What average density is specified for CV-X482?")

    assert "spec_lookup" in analysis.query_types
    assert analysis.product_model == "CV-X482"


def test_query_analysis_marks_natural_how_long_question_as_spec_lookup():
    analysis = analyze_query("How long is the cable on the CA-D3P model?")

    assert "spec_lookup" in analysis.query_types
    assert "table_record" in analysis.preferred_chunk_types
    terms = retriever._lexical_table_terms(analysis.raw_query, analysis)
    assert "cad3p" in terms
    assert "length" in terms


def test_query_analysis_does_not_treat_vs_series_as_comparison():
    analysis = analyze_query("What Display Settings value applies to VS Series Vision System?")

    assert "structured_lookup" in analysis.query_types
    assert "comparison" not in analysis.query_types
    assert analysis.product_family == "VS"


def test_query_analysis_marks_cause_and_correction_questions_as_structured_lookup():
    analysis = analyze_query("What causes EtherNet/IP output buffer is full, and how should it be corrected?")
    assert "structured_lookup" in analysis.query_types
    assert "troubleshooting" in analysis.query_types
    assert "table_record" in analysis.preferred_chunk_types

    cause_only = analyze_query("What causes the Image Stitching Height Image error for XG-X Series?")
    action_only = analyze_query("How should the Image Stitching Height Image issue be corrected for XG-X Series?")
    assert {"structured_lookup", "troubleshooting"}.issubset(cause_only.query_types)
    assert {"structured_lookup", "troubleshooting"}.issubset(action_only.query_types)


def test_display_code_meaning_routes_to_structured_troubleshooting():
    query = "What does the ErC display code indicate on the LR-W500?"
    analysis = analyze_query(query)

    assert {"structured_lookup", "troubleshooting"}.issubset(analysis.query_types)
    assert "table_record" in analysis.preferred_chunk_types
    assert retriever._troubleshooting_query_anchor(query) == "ErC"
    assert "erc" in retriever._lexical_table_terms(query, analysis)


def test_query_analysis_treats_letter_number_series_as_product_family_not_error_code():
    analysis = analyze_query("When controlling image capture timing for X8000 Series, what detail should be used?")

    assert analysis.product_family == "X8000"
    assert analysis.error_code is None


def test_query_analysis_tracks_multiple_series_identifiers():
    analysis = analyze_query("What description values apply for LJ: S8000 Series and LJ: X8000 Series?")

    assert "structured_lookup" in analysis.query_types
    assert analysis.product_family == "S8000"
    assert analysis.product_identifiers == ["S8000", "X8000"]


def test_query_analysis_recognizes_models_with_numbered_prefixes():
    analysis = analyze_query("What PDO Source Sub Index value applies to IV4-G600CA?")

    assert analysis.product_model == "IV4-G600CA"
    assert analysis.error_code is None


def test_query_analysis_does_not_extract_model_suffix_as_error_code():
    analysis = analyze_query("What warning applies to IV4-G120 when reading warning status?")

    assert analysis.product_model == "IV4-G120"
    assert analysis.error_code is None


def test_query_analysis_extracts_numeric_error_after_error_label():
    analysis = analyze_query("What causes error 14506 on the LJ-S8000 Series USB port?")

    assert analysis.error_code == "14506"
    assert analysis.product_model == "LJ-S8000"


def test_query_analysis_routes_connector_type_as_spec_lookup():
    analysis = analyze_query("What connector type does the IV2-CP50 use?")

    assert "spec_lookup" in analysis.query_types
    assert "table_record" in analysis.preferred_chunk_types


def test_query_analysis_does_not_treat_connector_standard_as_product_model():
    analysis = analyze_query(
        "What is the approximate weight of the laser sensor with an M12 connector?"
    )

    assert "M12" not in analysis.product_identifiers


def test_contextual_lexical_search_targets_exact_numeric_error_record(monkeypatch):
    analysis = analyze_query("What causes error 14506 on the LJ-S8000 Series USB port?")

    def fake_fetch_all(query, params):
        assert "table_record" in params[0]
        assert "%errornumber14506%" in params
        return [
            {
                "id": "error-14506",
                "document_version_id": "ver-1",
                "source_document_id": "doc-1",
                "title": "LJ-S8000 Manual",
                "section_path_text": "Error list",
                "page_from": 490,
                "page_to": 490,
                "content": (
                    "Error Number: 14506; Error Messages: Overcurrent was detected on the connected USB device.; "
                    "Cause: A device that consumes excessive current is connected.; Remedy: Disconnect the device."
                ),
                "chunk_type": "table_record",
                "metadata_json": {"product_model": "LJ-S8000", "product_family": "LJ-S8000"},
                "priority_score": 1.0,
            }
        ]

    monkeypatch.setattr(retriever, "fetch_all", fake_fetch_all)

    results = retriever.run_contextual_lexical_search(
        analysis.raw_query,
        ["manuals_vendor_keyence"],
        {"is_active": True},
        analysis,
    )

    assert results[0].chunk_id == "error-14506"


def test_more_than_one_quantity_query_uses_wide_contextual_pool():
    query = "Can I connect more than one communication expansion unit to the NEW LJ: S8000 Series?"

    assert retriever._contextual_lexical_limit(query) == 80


def test_contextual_lexical_search_does_not_treat_new_as_protocol_acronym(monkeypatch):
    query = "Can I connect more than one communication expansion unit to the NEW LJ: S8000 Series?"
    analysis = analyze_query(query)

    def fake_fetch_all(sql, params):
        assert "~*" not in sql
        assert not any(param == "(^|[^a-zA-Z0-9])new([^a-zA-Z0-9]|$)" for param in params)
        assert not any(param == "(^|[^a-zA-Z0-9])lj([^a-zA-Z0-9]|$)" for param in params)
        return [
            {
                "id": "expansion-limit",
                "document_version_id": "ver-1",
                "source_document_id": "doc-1",
                "title": "LJ-S8000 brochure",
                "section_path_text": "HDD",
                "page_from": 30,
                "page_to": 30,
                "content": (
                    "Only one communication expansion unit "
                    "(CB: NEC20E/NEP20E/NPN20EA) can be connected."
                ),
                "chunk_type": "spec_record",
                "metadata_json": {
                    "product_model": "NEW LJ: S8000 Series",
                    "product_family": "Laser Snapshot Sensor",
                },
                "priority_score": 1.0,
            }
        ]

    monkeypatch.setattr(retriever, "fetch_all", fake_fetch_all)

    results = retriever.run_contextual_lexical_search(
        query,
        ["manuals_vendor_keyence"],
        {"is_active": True},
        analysis,
        limit=80,
    )

    assert [result.chunk_id for result in results] == ["expansion-limit"]


def test_table_search_route_skips_safety_procedure_questions():
    analysis = analyze_query(
        "When installing the controller for LJ-X8000, what warning or caution about controller mounting should be followed?"
    )

    assert analysis.safety_intent is True
    assert retriever._should_run_table_search(analysis) is False


def test_table_search_route_keeps_structured_value_questions():
    analysis = analyze_query("What Display Settings Green Lower Limit Value value applies to VS Series Vision System?")

    assert "structured_lookup" in analysis.query_types
    assert retriever._should_run_table_search(analysis) is True


def test_special_routes_do_not_duplicate_how_to_route_for_safety_questions():
    analysis = analyze_query(
        "When installing the controller for LJ-X8000, what warning or caution about controller mounting should be followed?"
    )

    routes = retriever._special_route_filters({"is_active": True}, analysis)
    chunk_type_sets = [set(route["chunk_type"]) for route in routes if "chunk_type" in route]

    assert {"warning_record"} not in chunk_type_sets
    assert chunk_type_sets.count({"warning_record", "procedure_record"}) == 1
    assert {"procedure_record", "section_window"} not in chunk_type_sets


def test_special_routes_include_action_text_for_warning_applies_questions():
    analysis = analyze_query(
        "What warning or caution about warning status for IV4-G120 applies when the number of remaining buffers is checked?"
    )

    routes = retriever._special_route_filters({"is_active": True}, analysis)
    chunk_type_sets = [set(route["chunk_type"]) for route in routes if "chunk_type" in route]

    assert {"warning_record", "procedure_record", "atomic_text"} in chunk_type_sets


def test_structured_lookup_special_routes_stay_table_focused():
    analysis = analyze_query("What Display Settings Green Lower Limit Value value applies to VS Series Vision System?")

    routes = retriever._special_route_filters({"is_active": True}, analysis)
    chunk_type_sets = [set(route["chunk_type"]) for route in routes if "chunk_type" in route]

    assert {"table_record", "spec_record", "section_window"} in chunk_type_sets
    assert {"procedure_record", "section_window"} not in chunk_type_sets
    assert all("procedure_record" not in chunk_types for chunk_types in chunk_type_sets)


def test_structured_lookup_uses_focused_vector_route_instead_of_duplicate_broad_routes():
    analysis = analyze_query(
        "What Vibration resistance Compliant with JIS B 3502 and IEC 61131-2 KV-NC32T value applies to SV2 Series?"
    )

    assert "structured_lookup" in analysis.query_types
    assert retriever._should_run_broad_vector_search(analysis) is False
    assert retriever._should_run_extra_table_vector_search(analysis) is True
    assert retriever._should_run_table_lexical_search(analysis) is False


def test_structured_lookup_with_product_family_skips_table_lexical_search():
    analysis = analyze_query("What Paste target not found. Code 101. Error Detail value applies to XG-X Series?")

    assert "structured_lookup" in analysis.query_types
    assert analysis.product_family == "XG-X"
    assert retriever._should_run_extra_table_vector_search(analysis) is True
    assert retriever._should_run_table_lexical_search(analysis) is False


def test_structured_quantity_lookup_with_product_identifier_keeps_table_lexical_search():
    analysis = analyze_query(
        "How many color or monochrome cameras can one CA-E100 area-camera input unit connect in the XG-X2802 configuration?"
    )

    assert retriever._should_run_table_lexical_search(analysis) is True


def test_cause_or_remedy_lookup_with_product_family_keeps_exact_table_lexical_search():
    analysis = analyze_query(
        "How should Failed to connect to [Target IP Address] for VS Series be corrected?"
    )

    assert "structured_lookup" in analysis.query_types
    assert analysis.product_family == "VS"
    assert retriever._should_run_table_lexical_search(analysis) is True


def test_structured_lookup_without_explicit_identifier_keeps_table_lexical_search():
    analysis = analyze_query("What message profinetunit applies to User's Manual (3D mode)?")

    assert "structured_lookup" in analysis.query_types
    assert retriever._should_run_table_lexical_search(analysis) is True


def test_structured_lookup_skips_contextual_lexical_search_terms():
    analysis = analyze_query("What Display Settings Green Lower Limit Value value applies to VS Series Vision System?")

    assert retriever._lexical_context_terms(analysis.raw_query, analysis) == []


def test_structured_troubleshooting_keeps_contextual_lexical_search_terms():
    analysis = analyze_query(
        "How do I fix ambient light interference on the LR-ZH500C3P sensor?"
    )

    terms = retriever._lexical_context_terms(analysis.raw_query, analysis)

    assert "troubleshooting" in analysis.query_types
    assert "ambient" in terms
    assert "light" in terms
    assert "interference" in terms


def test_table_lexical_content_terms_ignore_generic_value_and_keep_only_strong_fields():
    terms = retriever._lexical_table_terms(
        "What data7 M_DATA7 M_DATA9 Scaling target value applies to LJ: S8000 Series?",
        analyze_query("What data7 M_DATA7 M_DATA9 Scaling target value applies to LJ: S8000 Series?"),
    )

    assert retriever._lexical_table_content_terms(terms) == ["scaling"]
    symbol_terms = retriever._lexical_table_symbol_terms(terms)
    assert "data7" in symbol_terms
    assert "mdata9" in symbol_terms


def test_dedupe_results_keeps_distinct_chunks_in_same_section():
    analysis = analyze_query("What does LJ-X8000 say about trigger timing?")
    first = SearchResult(
        chunk_id="chunk-1",
        score=0.8,
        title="Doc",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[1],
        section_path=["Timing"],
        content="First content",
        metadata={"chunk_type": "atomic_text"},
    )
    second = SearchResult(
        chunk_id="chunk-2",
        score=0.7,
        title="Doc",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[1],
        section_path=["Timing"],
        content="Second content",
        metadata={"chunk_type": "atomic_text"},
    )
    deduped = retriever._dedupe_results([first, second], analysis)
    assert [item.chunk_id for item in deduped] == ["chunk-1", "chunk-2"]


def test_family_scoring_promotes_spec_chunks_for_spec_queries():
    analysis = QueryAnalysis(raw_query="structured lookup", query_types=["spec_lookup"])
    atomic = SearchResult(
        chunk_id="atomic",
        score=0.5,
        title="Doc",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[1],
        section_path=["Specs"],
        content="Voltage",
        metadata={"chunk_type": "atomic_text"},
    )
    spec = SearchResult(
        chunk_id="spec",
        score=0.48,
        title="Doc",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[1],
        section_path=["Specs"],
        content="Voltage: 24 V",
        metadata={"chunk_type": "spec_record"},
    )
    rescored = retriever._apply_family_scoring([atomic, spec], analysis, stage="family_scored")
    assert [item.chunk_id for item in rescored][:1] == ["spec"]


def test_family_scoring_uses_scalar_product_family_identifier():
    analysis = analyze_query("VS Series capture settings value upper limit")
    generic = SearchResult(
        chunk_id="generic",
        score=0.5,
        title="Capture Settings",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[1],
        section_path=["Capture Settings"],
        content="Capture Settings Value Upper Limit: 100",
        metadata={"chunk_type": "table_record", "product_family": "CV-X Series"},
    )
    family_match = SearchResult(
        chunk_id="family-match",
        score=0.49,
        title="Capture Settings",
        document_version_id="ver-2",
        source_document_id="doc-2",
        pages=[1],
        section_path=["Capture Settings"],
        content="Capture Settings Value Upper Limit: 88",
        metadata={"chunk_type": "table_record", "product_family": "VS Series Vision System"},
    )

    rescored = retriever._apply_family_scoring([generic, family_match], analysis, stage="family_scored")

    assert rescored[0].chunk_id == "family-match"


def test_family_scoring_strongly_uses_letter_number_product_identifier():
    analysis = analyze_query("X8000 Series image capture timing detail")
    generic = SearchResult(
        chunk_id="generic",
        score=0.5,
        title="Image Capture",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[1],
        section_path=["Image Capture"],
        content="The image capture timing detail is configured here.",
        metadata={"chunk_type": "atomic_text", "product_family": "XG-X Series"},
    )
    family_match = SearchResult(
        chunk_id="family-match",
        score=0.4,
        title="Image Capture",
        document_version_id="ver-2",
        source_document_id="doc-2",
        pages=[1],
        section_path=["Image Capture"],
        content="The image capture timing detail is configured here.",
        metadata={"chunk_type": "atomic_text", "product_family": "X8000 Series - 3D", "product_models": ["LJ-X8000"]},
    )

    rescored = retriever._apply_family_scoring([generic, family_match], analysis, stage="family_scored")

    assert rescored[0].chunk_id == "family-match"


def test_contextual_lexical_search_scores_local_section_context(monkeypatch):
    analysis = analyze_query("When image capture timing for X8000 Series, what Ethernet/IP memory monitor detail should be used?")

    def fake_fetch_all(query, params):
        assert "local_rerank_context" in query
        assert "order by" in query.lower()
        assert params[0] == [
            "procedure_record",
            "atomic_text",
            "section_window",
            "spec_record",
            "datasheet_record",
        ]
        return [
            {
                "id": "procedure",
                "document_version_id": "ver-1",
                "source_document_id": "doc-1",
                "title": "Setup Guide",
                "section_path_text": "Checking the Connection",
                "page_from": 13,
                "page_to": 13,
                "content": "Procedure step 2: Controlling the Image Capture Timing",
                "chunk_type": "procedure_record",
                "metadata_json": {
                    "product_family": "X8000 Series - 3D",
                    "product_models": ["LJ-X8000"],
                    "local_rerank_context": "Use the EtherNet/IP memory monitor of the LJ-X8000 to check the connection.",
                },
                "priority_score": 1.0,
            },
            {
                "id": "generic",
                "document_version_id": "ver-2",
                "source_document_id": "doc-2",
                "title": "Manual",
                "section_path_text": "Capture",
                "page_from": 99,
                "page_to": 99,
                "content": "Image capture timing settings",
                "chunk_type": "atomic_text",
                "metadata_json": {"product_family": "XG-X Series"},
                "priority_score": 1.0,
            },
        ]

    monkeypatch.setattr(retriever, "fetch_all", fake_fetch_all)

    results = retriever.run_contextual_lexical_search(
        "When image capture timing for X8000 Series, what Ethernet/IP memory monitor detail should be used?",
        ["manuals_vendor_keyence"],
        {"is_active": True},
        analysis,
    )

    assert results[0].chunk_id == "procedure"


def test_contextual_lexical_search_promotes_product_family_context(monkeypatch):
    analysis = analyze_query(
        "When Controlling the Image Capture Timing for X8000 Series - 3D, what related operations performed speed detail should be used?"
    )

    def fake_fetch_all(query, params):
        assert "local_context_search_compact" in query
        assert "order by" in query.lower()
        assert "metadata_search_compact" in query
        assert "regexp_replace" not in query
        assert any(param == "%x8000%" for param in params)
        return [
            {
                "id": "expected-section",
                "document_version_id": "ver-1",
                "source_document_id": "doc-1",
                "title": "Setup Guide",
                "section_path_text": "1.2 Checking the Connection",
                "page_from": 10,
                "page_to": 11,
                "content": "Controlling the Image Capture Timing. Operations are performed at high speed with images.",
                "chunk_type": "section_window",
                "metadata_json": {
                    "product_family": "X8000 Series - 3D",
                    "product_models": ["LJ-X8000"],
                    "local_rerank_context": "Use discreet I/O on the terminal block to apply the triggers.",
                    "section_path": ["1.2 Checking the Connection"],
                },
                "priority_score": 0.0,
            },
            {
                "id": "generic-section",
                "document_version_id": "ver-2",
                "source_document_id": "doc-2",
                "title": "Manual",
                "section_path_text": "3D Capture",
                "page_from": 20,
                "page_to": 20,
                "content": "Controlling image capture timing operations are performed at high speed with images.",
                "chunk_type": "section_window",
                "metadata_json": {
                    "product_family": "XG-X Series",
                    "local_rerank_context": "Specify the shutter speed for the 3D image to be captured.",
                    "section_path": ["3D Capture"],
                },
                "priority_score": 0.0,
            },
        ]

    monkeypatch.setattr(retriever, "fetch_all", fake_fetch_all)

    results = retriever.run_contextual_lexical_search(analysis.raw_query, ["corpus-1"], {"is_active": True}, analysis)

    assert results[0].chunk_id == "expected-section"


def test_contextual_lexical_search_targets_default_error_terminal_record(monkeypatch):
    analysis = analyze_query("Which terminal on the IV-500C signals an error condition by default?")

    def fake_fetch_all(query, params):
        assert "table_record" in params[0]
        assert "%assigningdefaultvalueerror%" in params
        return [
            {
                "id": "out3-record",
                "document_version_id": "ver-1",
                "source_document_id": "doc-1",
                "title": "IV Manual",
                "section_path_text": "Wiring",
                "page_from": 6,
                "page_to": 6,
                "content": (
                    "Wiring color: Gray; Name: OUT3; Assigning default value: Error (N.O.); "
                    "Description: Judge result of each tool (Tool 1 to Tool 16)"
                ),
                "chunk_type": "table_record",
                "metadata_json": {"product_model": "IV-500C"},
                "priority_score": 1.0,
            }
        ]

    monkeypatch.setattr(retriever, "fetch_all", fake_fetch_all)

    results = retriever.run_contextual_lexical_search(
        analysis.raw_query,
        ["manuals_vendor_keyence"],
        {"is_active": True},
        analysis,
    )

    assert results[0].chunk_id == "out3-record"


def test_contextual_lexical_search_targets_physical_terminal_and_wire_color(monkeypatch):
    analysis = analyze_query("What function does the brown A1 terminal perform on the IV Series?")

    def fake_fetch_all(query, params):
        assert "table_record" in params[0]
        assert "%wiringcolorbrown%" in params
        assert "%terminalnoa1%" in params
        return [
            {
                "id": "a1-record",
                "document_version_id": "ver-1",
                "source_document_id": "doc-1",
                "title": "IV Manual",
                "section_path_text": "Specifications",
                "page_from": 26,
                "page_to": 26,
                "content": (
                    "Terminal No.: A1; Wiring color: Brown; Name: IN1; "
                    "Assigning default value: External trigger; Description: Set external trigger."
                ),
                "chunk_type": "table_record",
                "metadata_json": {"product_family": "IV Series"},
                "priority_score": 1.0,
            }
        ]

    monkeypatch.setattr(retriever, "fetch_all", fake_fetch_all)

    results = retriever.run_contextual_lexical_search(
        analysis.raw_query,
        ["manuals_vendor_keyence"],
        {"is_active": True},
        analysis,
    )

    assert results[0].chunk_id == "a1-record"


def test_contextual_lexical_search_targets_external_trigger_timing_record(monkeypatch):
    analysis = analyze_query("Which timing edges can be configured for the IV Series external trigger?")

    def fake_fetch_all(query, params):
        assert "table_record" in params[0]
        assert "%externaltrigger%" in params
        assert "%risingtiming%" in params
        assert "%fallingtiming%" in params
        return [
            {
                "id": "a1-record",
                "document_version_id": "ver-1",
                "source_document_id": "doc-1",
                "title": "IV Manual",
                "section_path_text": "Specifications",
                "page_from": 26,
                "page_to": 26,
                "content": (
                    "Terminal No.: A1; Wiring color: Brown; Name: IN1; Assigning default value: "
                    "External trigger; Description: Rising timing or falling timing can be set."
                ),
                "chunk_type": "table_record",
                "metadata_json": {"product_family": "IV Series"},
                "priority_score": 1.0,
            }
        ]

    monkeypatch.setattr(retriever, "fetch_all", fake_fetch_all)

    results = retriever.run_contextual_lexical_search(
        analysis.raw_query,
        ["manuals_vendor_keyence"],
        {"is_active": True},
        analysis,
    )

    assert results[0].chunk_id == "a1-record"


def test_family_scoring_demotes_spec_chunks_for_general_prose_queries():
    analysis = analyze_query("Where does the manual discuss command completion and successful execution?")
    prose = SearchResult(
        chunk_id="prose",
        score=0.5,
        title="Doc",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[1],
        section_path=["Command Execution"],
        content="When the command is successful, the completion flag remains off.",
        metadata={"chunk_type": "atomic_text"},
    )
    spec = SearchResult(
        chunk_id="spec",
        score=0.52,
        title="Doc",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[1],
        section_path=["Specifications"],
        content="Successful command bit: OFF",
        metadata={"chunk_type": "spec_record"},
    )
    rescored = retriever._apply_family_scoring([spec, prose], analysis, stage="family_scored")
    assert rescored[0].chunk_id == "prose"


def test_contextual_lexical_terms_cover_general_answer_seeking_queries():
    analysis = analyze_query("When does archiving start for the VS Series Vision System?")

    terms = retriever._lexical_context_terms(analysis.raw_query, analysis)

    assert "archiving" in terms
    assert "start" in terms
    assert "condition" in terms
    assert "enabled" in terms
    assert "trigger" in terms
    assert "vision" not in terms
    assert "system" not in terms


def test_contextual_lexical_terms_drop_generic_support_word_for_measurement_query():
    analysis = analyze_query("What profile capture rate does the LJ-X8000 Series support?")

    terms = retriever._lexical_context_terms(analysis.raw_query, analysis)

    assert "ljx8000" in terms
    assert "profile" in terms
    assert "capture" in terms
    assert "rate" in terms
    assert "support" not in terms


def test_contextual_lexical_terms_expand_verification_to_check():
    analysis = analyze_query("Which items require verification for RS-232C PLC-Link communication?")

    terms = retriever._lexical_context_terms(analysis.raw_query, analysis)

    assert "verification" not in terms
    assert "check" in terms


def test_query_analysis_treats_hyphenated_serial_standard_as_protocol_not_model():
    analysis = analyze_query(
        "What numeric value represents RS-232C communication for the OutputFilter devId parameter?"
    )

    assert analysis.product_identifiers == []
    assert analysis.product_model is None
    assert "spec_lookup" in analysis.query_types


def test_query_analysis_routes_range_tolerance_to_structured_spec_evidence():
    analysis = analyze_query("What is the Z range tolerance for model XT-024?")

    assert analysis.product_identifiers == ["XT-024"]
    assert "spec_lookup" in analysis.query_types
    assert {"spec_record", "table_record"}.issubset(analysis.preferred_chunk_types)


def test_table_lexical_range_tolerance_uses_source_field_label():
    terms = ["range", "tolerance", "model", "xt024"]

    assert retriever._lexical_table_content_terms(terms) == ["range"]


def test_contextual_lexical_devid_lookup_requires_function_and_parameter(monkeypatch):
    query = (
        "What numeric value represents RS-232C communication for the OutputFilter "
        "devId parameter?"
    )
    analysis = analyze_query(query)

    def fake_fetch_all(sql, params):
        assert "coalesce(content, '') ~*" not in sql
        assert "%outputfilter%" in params
        assert "%devid%" in params
        return []

    monkeypatch.setattr(retriever, "fetch_all", fake_fetch_all)

    assert retriever.run_contextual_lexical_search(
        query,
        ["manuals_vendor_keyence"],
        {},
        analysis,
    ) == []


def test_contextual_lexical_terms_expand_login_name_to_username():
    analysis = analyze_query("How do I configure the login name for an SFTP server?")

    terms = retriever._lexical_context_terms(analysis.raw_query, analysis)

    assert "username" in terms


def test_contextual_lexical_terms_expand_password_disable_polarity():
    analysis = analyze_query("How do I disable the password for the W500 Key Lock?")

    terms = retriever._lexical_context_terms(analysis.raw_query, analysis)

    assert "required" in terms
    assert "selected" in terms


def test_contextual_lexical_terms_expand_movement_distance_to_movable_range():
    analysis = analyze_query("How far can the cap bolt move on the S8000 Series laser sensor?")

    terms = retriever._lexical_context_terms(analysis.raw_query, analysis)

    assert "movable" in terms
    assert "range" in terms


def test_contextual_lexical_terms_preserve_short_uppercase_technical_acronyms():
    analysis = analyze_query("What is the valid STO pulse duration range for the CV-X482?")

    terms = retriever._lexical_context_terms(analysis.raw_query, analysis)

    assert "sto" in terms


def test_contextual_lexical_search_word_bounds_technical_acronym(monkeypatch):
    analysis = analyze_query("What is the valid STO pulse duration range for the CV-X482?")

    def fake_fetch_all(query, params):
        assert "~*" in query
        assert any("sto" in str(param) for param in params)
        return [
            {
                "id": "sto-duration",
                "document_version_id": "ver-1",
                "source_document_id": "doc-1",
                "title": "CV-X manual",
                "section_path_text": "STO/ACK/NACK Output Duration",
                "page_from": 865,
                "page_to": 865,
                "content": (
                    "Set the length of time from when the STO rises to when the STO falls "
                    "within the range of 1 to 999 (ms). (Default: 10 ms)"
                ),
                "chunk_type": "atomic_text",
                "metadata_json": {"product_model": "CV-X482"},
                "priority_score": 1.0,
            }
        ]

    monkeypatch.setattr(retriever, "fetch_all", fake_fetch_all)

    results = retriever.run_contextual_lexical_search(
        analysis.raw_query,
        ["manuals_vendor_keyence"],
        {},
        analysis,
    )

    assert [result.chunk_id for result in results] == ["sto-duration"]


def test_contextual_lexical_search_includes_answer_bearing_spec_records(monkeypatch):
    analysis = analyze_query("When does archiving start for the VS Series Vision System?")

    def fake_fetch_all(query, params):
        assert "spec_record" in params[0]
        return [
            {
                "id": "generic-atomic",
                "document_version_id": "ver-1",
                "source_document_id": "doc-1",
                "title": "User Manual",
                "section_path_text": "Archive Conditions",
                "page_from": 1,
                "page_to": 1,
                "content": "If no archive condition is enabled, archiving is disabled.",
                "chunk_type": "atomic_text",
                "metadata_json": {"product_family": "VS Series Vision System"},
                "priority_score": 0.9,
            },
            {
                "id": "trigger-spec",
                "document_version_id": "ver-1",
                "source_document_id": "doc-1",
                "title": "User Manual",
                "section_path_text": "Archive Target",
                "page_from": 2,
                "page_to": 2,
                "content": 'Archiving is performed when the cell selected in [Target] is "TRUE".',
                "chunk_type": "spec_record",
                "metadata_json": {"product_family": "VS Series Vision System"},
                "priority_score": 0.99,
            },
        ]

    monkeypatch.setattr(retriever, "fetch_all", fake_fetch_all)

    results = retriever.run_contextual_lexical_search(analysis.raw_query, ["corpus-1"], {}, analysis)

    assert {result.chunk_id for result in results} == {"generic-atomic", "trigger-spec"}


def test_contextual_lexical_search_includes_table_records_for_general_count_queries(monkeypatch):
    analysis = analyze_query("How many LEDs does the CA-DQP12X LumiTrax light source contain?")

    def fake_fetch_all(_query, params):
        assert "table_record" in params[0]
        return [
            {
                "id": "led-count",
                "document_version_id": "ver-1",
                "source_document_id": "doc-1",
                "title": "LumiTrax specifications",
                "section_path_text": "Specifications",
                "page_from": 31,
                "page_to": 31,
                "content": (
                    "Model: Number of LEDs; CA-DQP12X: 72; CA-DQP25X: 168"
                ),
                "chunk_type": "table_record",
                "metadata_json": {},
                "priority_score": 1.0,
            }
        ]

    monkeypatch.setattr(retriever, "fetch_all", fake_fetch_all)

    results = retriever.run_contextual_lexical_search(
        analysis.raw_query,
        ["corpus-1"],
        {},
        analysis,
    )

    assert [result.chunk_id for result in results] == ["led-count"]


def test_contextual_lexical_search_includes_table_records_for_explicit_model_fields(monkeypatch):
    analysis = analyze_query("What is the color output of the CA-DQP25X LumiTrax light source?")

    def fake_fetch_all(_query, params):
        assert "table_record" in params[0]
        return [
            {
                "id": "light-pattern",
                "document_version_id": "ver-1",
                "source_document_id": "doc-1",
                "title": "LumiTrax specifications",
                "section_path_text": "Specifications",
                "page_from": 31,
                "page_to": 31,
                "content": "Model: Pattern; CA-DQP12X: Color; CA-DQP25X: White",
                "chunk_type": "table_record",
                "metadata_json": {},
                "priority_score": 1.0,
            }
        ]

    monkeypatch.setattr(retriever, "fetch_all", fake_fetch_all)

    results = retriever.run_contextual_lexical_search(
        analysis.raw_query,
        ["corpus-1"],
        {},
        analysis,
    )

    assert [result.chunk_id for result in results] == ["light-pattern"]


def test_contextual_lexical_search_targets_explicit_multiword_setting_name(monkeypatch):
    analysis = analyze_query(
        "How does the Rough Search Characteristic Reduction Rate affect feature compression?"
    )

    def fake_fetch_all(_query, params):
        assert "table_record" in params[0]
        assert "%roughsearchcharacteristicreductionrate%" in params
        return [
            {
                "id": "rough-reduction",
                "document_version_id": "ver-1",
                "source_document_id": "doc-1",
                "title": "LJ-X8000 manual",
                "section_path_text": "Settings",
                "page_from": 250,
                "page_to": 250,
                "content": (
                    "Setting item: Rough Search Characteristic Reduction Rate; Settings: "
                    "Specify the degree of compression of features. 0 (small) to 10 (large)"
                ),
                "chunk_type": "table_record",
                "metadata_json": {},
                "priority_score": 1.0,
            }
        ]

    monkeypatch.setattr(retriever, "fetch_all", fake_fetch_all)

    results = retriever.run_contextual_lexical_search(
        analysis.raw_query,
        ["manuals_vendor_keyence"],
        {},
        analysis,
    )

    assert [result.chunk_id for result in results] == ["rough-reduction"]


def test_query_alignment_ignores_generic_manual_title_words():
    analysis = analyze_query("When does archiving start for the VS Series Vision System?")
    heading = SearchResult(
        chunk_id="heading",
        score=0.5,
        title="VS Series Vision System",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[1],
        section_path=["Overview"],
        content="Overview of the VS Series Vision System",
        metadata={"chunk_type": "atomic_text"},
    )
    evidence = SearchResult(
        chunk_id="evidence",
        score=0.49,
        title="VS Series Vision System",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[2],
        section_path=["Archive conditions"],
        content='Archiving starts when the referenced Vision Dashboard cell is "TRUE".',
        metadata={"chunk_type": "atomic_text"},
    )

    rescored = retriever._apply_query_alignment([heading, evidence], analysis, stage="query_aligned")

    assert rescored[0].chunk_id == "evidence"


def test_query_alignment_promotes_candidate_with_better_query_term_coverage():
    analysis = analyze_query("Where does the manual discuss command completion and successful execution?")
    partial = SearchResult(
        chunk_id="partial",
        score=0.5,
        title="Doc",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[1],
        section_path=["Command"],
        content="The command remains off.",
        metadata={"chunk_type": "atomic_text"},
    )
    aligned = SearchResult(
        chunk_id="aligned",
        score=0.49,
        title="Doc",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[1],
        section_path=["Command Execution"],
        content="When the command is successful, the completion signal remains off after execution.",
        metadata={"chunk_type": "atomic_text"},
    )
    rescored = retriever._apply_query_alignment([partial, aligned], analysis, stage="query_aligned")
    assert rescored[0].chunk_id == "aligned"


def test_query_alignment_normalizes_hyphenated_axis_terms():
    analysis = analyze_query("z axis repeatability")
    partial = SearchResult(
        chunk_id="partial",
        score=0.5,
        title="Doc",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[1],
        section_path=["Specs"],
        content="Z axis measurement range",
        metadata={"chunk_type": "atomic_text"},
    )
    aligned = SearchResult(
        chunk_id="aligned",
        score=0.49,
        title="Doc",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[1],
        section_path=["Specs"],
        content="Z-axis repeatability is listed in the precision table.",
        metadata={"chunk_type": "atomic_text"},
    )
    rescored = retriever._apply_query_alignment([partial, aligned], analysis, stage="query_aligned")
    assert rescored[0].chunk_id == "aligned"


def test_query_alignment_does_not_match_identifier_fragments():
    analysis = analyze_query("LJ-X8080 z axis repeatability")
    wrong_identifier = SearchResult(
        chunk_id="wrong",
        score=0.5,
        title="Doc",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[1],
        section_path=["Specs"],
        content="LJ-X8020 Z-axis repeatability is listed.",
        metadata={"chunk_type": "table_record"},
    )
    aligned = SearchResult(
        chunk_id="aligned",
        score=0.49,
        title="Doc",
        document_version_id="ver-1",
        source_document_id="doc-2",
        pages=[1],
        section_path=["Specs"],
        content="LJ-X8080 Z-axis repeatability is listed.",
        metadata={"chunk_type": "table_record"},
    )
    rescored = retriever._apply_query_alignment([wrong_identifier, aligned], analysis, stage="query_aligned")
    assert rescored[0].chunk_id == "aligned"


def test_query_alignment_promotes_generic_mixed_vendor_spec_lookup():
    analysis = analyze_query("AX-1200 pressure repeatability")
    wrong_document = SearchResult(
        chunk_id="wrong",
        score=0.5,
        title="QN-42A Pressure Sensor",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[1],
        section_path=["Specifications"],
        content="QN-42A pressure repeatability is listed as 0.04 kPa.",
        metadata={"chunk_type": "table_record"},
    )
    aligned = SearchResult(
        chunk_id="aligned",
        score=0.49,
        title="AX-1200 Pressure Controller",
        document_version_id="ver-2",
        source_document_id="doc-2",
        pages=[3],
        section_path=["Specifications"],
        content="AX-1200 pressure repeatability is listed as 0.02 kPa.",
        metadata={"chunk_type": "table_record"},
    )

    rescored = retriever._apply_query_alignment([wrong_document, aligned], analysis, stage="query_aligned")

    assert rescored[0].chunk_id == "aligned"


def test_query_alignment_promotes_structured_lookup_exact_subject():
    analysis = analyze_query("What message profinetunit applies to User's Manual (3D mode)?")
    generic_message = SearchResult(
        chunk_id="generic",
        score=0.5,
        title="Manual",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[1],
        section_path=["Errors"],
        content="Message: Failed to register the pattern. Cause: The pattern region extends beyond the image.",
        metadata={"chunk_type": "table_record"},
    )
    exact_subject = SearchResult(
        chunk_id="exact",
        score=0.45,
        title="Manual",
        document_version_id="ver-2",
        source_document_id="doc-2",
        pages=[2],
        section_path=["Errors"],
        content="Message: The PROFINETunit cannot be recognized. Cause: The PROFINET unit is not recognized.",
        metadata={"chunk_type": "table_record"},
    )

    rescored = retriever._apply_query_alignment([generic_message, exact_subject], analysis, stage="query_aligned")

    assert rescored[0].chunk_id == "exact"


def test_query_alignment_prefers_structured_lookup_field_with_subject():
    analysis = analyze_query("What message profinetunit applies to User's Manual (3D mode)?")
    subject_only = SearchResult(
        chunk_id="trigger-mode",
        score=0.5,
        title="Manual",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[1],
        section_path=["Trigger Mode"],
        content="Column headers: Trigger Mode; Row headers: PROFINET Unit; Cell value: cyclic communication trigger.",
        metadata={
            "chunk_type": "table_record",
            "rerank_document": "Column headers: Trigger Mode; Row headers: PROFINET Unit; Cell value: cyclic communication trigger.",
        },
    )
    message_row = SearchResult(
        chunk_id="message-row",
        score=0.48,
        title="Manual",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[2],
        section_path=["Error Messages"],
        content="Message: The PROFINETunit cannot be recognized. Cause: The PROFINET unit is not recognized.",
        metadata={
            "chunk_type": "table_record",
            "rerank_document": "Message: The PROFINETunit cannot be recognized. Cause: The PROFINET unit is not recognized.",
        },
    )

    rescored = retriever._apply_query_alignment([subject_only, message_row], analysis, stage="query_aligned")

    assert rescored[0].chunk_id == "message-row"


def test_query_alignment_keeps_generic_procedure_search_ahead_of_unrelated_spec_table():
    analysis = analyze_query("configure ethernet scanner steps")
    unrelated_spec = SearchResult(
        chunk_id="spec",
        score=0.5,
        title="Scanner Specifications",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[1],
        section_path=["Specifications"],
        content="Ethernet scanner supply voltage: 24 VDC.",
        metadata={"chunk_type": "table_record"},
    )
    procedure = SearchResult(
        chunk_id="procedure",
        score=0.49,
        title="Scanner Setup Guide",
        document_version_id="ver-2",
        source_document_id="doc-2",
        pages=[5],
        section_path=["Setup"],
        content="Configure the Ethernet scanner by opening network setup and following the steps.",
        metadata={"chunk_type": "procedure_record"},
    )

    rescored = retriever._apply_query_alignment([unrelated_spec, procedure], analysis, stage="query_aligned")

    assert rescored[0].chunk_id == "procedure"


def test_query_alignment_prefers_requested_capture_type_over_sibling_type():
    analysis = analyze_query("For Multi-Capture trigger input timing, what operation does the section describe?")
    sibling_type = SearchResult(
        chunk_id="asynchronous-trigger",
        score=0.6,
        title="Manual",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[1],
        section_path=["Timing chart"],
        content=(
            "Timing chart Control/data output via I/O terminals. "
            "Typical operations at trigger input (Capture Type: Asynchronous Trigger)."
        ),
        metadata={"chunk_type": "section_window"},
    )
    requested_type = SearchResult(
        chunk_id="multi-capture",
        score=0.5,
        title="Manual",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[2],
        section_path=["Timing chart"],
        content=(
            "Timing chart Control/data output via I/O terminals. "
            "Typical operations at trigger input (Capture Type: Multi-Capture). "
            "Performs multiple image captures at the same location and processes them as a single measurement."
        ),
        metadata={"chunk_type": "procedure_record"},
    )

    rescored = retriever._apply_query_alignment([sibling_type, requested_type], analysis, stage="query_aligned")

    assert rescored[0].chunk_id == "multi-capture"


def test_family_selection_keeps_preferred_family_for_general_queries():
    analysis = analyze_query("Where does the manual discuss command completion and successful execution?")
    candidates = [
        SearchResult(
            chunk_id="spec",
            score=0.9,
            title="Doc",
            document_version_id="ver-1",
            source_document_id="doc-1",
            pages=[1],
            section_path=["Specifications"],
            content="Completion output",
            metadata={"family_bucket": "spec", "chunk_type": "spec_record"},
        ),
        SearchResult(
            chunk_id="prose",
            score=0.7,
            title="Doc",
            document_version_id="ver-1",
            source_document_id="doc-1",
            pages=[1],
            section_path=["Command Execution"],
            content="When the command is successful, the completion signal remains off.",
            metadata={"family_bucket": "prose", "chunk_type": "atomic_text"},
        ),
    ]
    selected = retriever._select_family_candidates(candidates, analysis, limit=5)
    assert "prose" in [item.chunk_id for item in selected]


def test_dense_search_returns_empty_on_vector_dimension_mismatch(monkeypatch):
    store = QdrantStore()
    monkeypatch.setattr("manuals_rag_retrieval.qdrant_store.embed_dense", lambda texts: [[0.1, 0.2, 0.3, 0.4]])

    class FailingClient:
        def search(self, **_kwargs):
            raise UnexpectedResponse(status_code=400, reason_phrase="Bad Request", content=b"Vector dimension error: expected dim: 768, got 1024", headers={})

    store.client = FailingClient()
    results = store.search_dense("manuals_eval_legacy", "test query", {"is_active": True}, limit=5)
    assert results == []


def test_qdrant_vector_query_uses_query_points_for_current_client():
    captured: dict[str, object] = {}

    class CurrentClient:
        def query_points(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(points=[SimpleNamespace(id="point-1")])

    store = object.__new__(QdrantStore)
    store.client = CurrentClient()

    points = store._query_vector(
        collection_name="manuals_test",
        vector_name="dense",
        vector=[0.1, 0.2],
        query_filter={"must": []},
        limit=7,
    )

    assert [point.id for point in points] == ["point-1"]
    assert captured == {
        "collection_name": "manuals_test",
        "query": [0.1, 0.2],
        "using": "dense",
        "query_filter": {"must": []},
        "limit": 7,
        "with_payload": True,
    }


def test_qdrant_vector_query_keeps_legacy_search_fallback():
    captured: dict[str, object] = {}

    class LegacyClient:
        def search(self, **kwargs):
            captured.update(kwargs)
            return [SimpleNamespace(id="point-1")]

    store = object.__new__(QdrantStore)
    store.client = LegacyClient()
    vector = SparseVector(indices=[1], values=[1.0])

    points = store._query_vector(
        collection_name="manuals_test",
        vector_name="sparse",
        vector=vector,
        query_filter=None,
        limit=3,
    )

    assert [point.id for point in points] == ["point-1"]
    assert captured["collection_name"] == "manuals_test"
    assert captured["query_vector"].name == "sparse"
    assert captured["query_vector"].vector == vector
    assert captured["limit"] == 3


def test_qdrant_chunk_payload_preserves_logical_node_ids(monkeypatch):
    captured: list[object] = []

    class FakeClient:
        def upsert(self, target_collection: str, points: list[object]) -> None:
            assert target_collection == "manuals_manuals_corpus"
            captured.extend(points)

    store = object.__new__(QdrantStore)
    store.client = FakeClient()
    monkeypatch.setattr(store, "ensure_collection", lambda *_args: None)
    monkeypatch.setattr(
        "manuals_rag_retrieval.qdrant_store.embed_dense",
        lambda _texts: [[0.1, 0.2]],
    )
    monkeypatch.setattr(
        "manuals_rag_retrieval.qdrant_store.build_sparse_vector",
        lambda _text: ([1], [1.0]),
    )
    chunk = RetrievalChunk(
        id="chunk-1",
        document_version_id="version-1",
        source_document_id="document-1",
        logical_node_ids_json=["node-1", "node-2"],
        chunk_type=ChunkType.table_record,
        chunk_level=1,
        title="Table",
        section_path_text="Options",
        page_from=13,
        page_to=13,
        content="Part row",
        content_for_sparse="Part row",
        content_for_dense="Part row",
        content_for_rerank="Part row",
        metadata_json={"section_path": ["Options"]},
    )

    store.upsert_chunks("manuals_corpus", [chunk])

    assert captured[0].payload["logical_node_ids_json"] == ["node-1", "node-2"]


def test_search_bm25_uses_server_inference_and_preserves_filters(monkeypatch):
    captured = {}

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"result": {"points": [{
                "id": "chunk-1", "score": 2.5,
                "payload": {
                    "title": "VJ-3302", "document_version_id": "version-1",
                    "source_document_id": "document-1", "page_from": 1, "page_to": 1,
                    "section_path": [], "content": "VJ-3302 setup",
                },
            }]}}

    class FakeHttpClient:
        def __init__(self, **kwargs):
            captured["client"] = kwargs

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def post(self, path, json):
            captured["path"] = path
            captured["json"] = json
            return FakeResponse()

    store = object.__new__(QdrantStore)
    store.client = SimpleNamespace(collection_exists=lambda name: name == "manuals_corpus-1_bm25")
    monkeypatch.setattr("manuals_rag_retrieval.qdrant_store.httpx.Client", FakeHttpClient)

    results = store.search_bm25("corpus-1", "VJ-3302 setup", {"is_active": True}, limit=3)

    assert results[0].chunk_id == "chunk-1"
    assert captured["json"]["query"] == {"text": "VJ-3302 setup", "model": "qdrant/bm25"}
    assert captured["json"]["filter"] == {"must": [{"key": "is_active", "match": {"value": True}}]}


def test_upsert_bm25_chunks_sends_document_text_to_isolated_collection(monkeypatch):
    captured = []

    class FakeResponse:
        def raise_for_status(self):
            return None

    class FakeHttpClient:
        def __init__(self, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def put(self, path, params, json):
            captured.append((path, params, json))
            return FakeResponse()

    store = object.__new__(QdrantStore)
    monkeypatch.setattr(store, "ensure_bm25_collection", lambda _corpus_id: None)
    monkeypatch.setattr("manuals_rag_retrieval.qdrant_store.httpx.Client", FakeHttpClient)
    chunk = RetrievalChunk(
        id="chunk-1", document_version_id="version-1", source_document_id="document-1",
        logical_node_ids_json=[], chunk_type=ChunkType.table_record, chunk_level=1,
        title="VJ", section_path_text="Setup", page_from=1, page_to=1,
        content="VJ-3302 setup", content_for_sparse="VJ-3302 setup exact identifier",
        content_for_dense="VJ-3302 setup", content_for_rerank="VJ-3302 setup",
        metadata_json={"section_path": ["Setup"]},
    )

    store.upsert_bm25_chunks("corpus-1", [chunk])

    assert captured[0][0] == "/collections/manuals_corpus-1_bm25/points"
    assert captured[0][2]["points"][0]["vector"]["bm25"] == {
        "text": "VJ-3302 setup exact identifier", "model": "qdrant/bm25",
    }


def test_enrich_candidates_for_rerank_adds_grouped_procedure_context(monkeypatch):
    result = SearchResult(
        chunk_id="step-1",
        score=0.7,
        title="Doc",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[3],
        section_path=["Procedure"],
        content="Step 1: Connect cable",
        metadata={"chunk_type": "procedure_record", "content_for_rerank": "Step 1: Connect cable"},
    )
    monkeypatch.setattr(
        retriever,
        "fetch_all",
        lambda *_args, **_kwargs: [
            {
                "document_version_id": "ver-1",
                "section_path_text": "Procedure",
                "chunk_type": "procedure_record",
                "chunk_level": 2,
                "page_from": 3,
                "page_to": 4,
                "content": "Step 1: Connect cable\nStep 2: Enable power",
                "metadata_json": {"grouped_procedure": True},
            },
            {
                "document_version_id": "ver-1",
                "section_path_text": "Procedure",
                "chunk_type": "parent_section",
                "chunk_level": 3,
                "page_from": 3,
                "page_to": 5,
                "content": "Full procedure block",
                "metadata_json": {},
            },
        ],
    )
    enriched = retriever.enrich_candidates_for_rerank([result], analyze_query("How do I connect the cable?"), limit=5)
    rerank_document = enriched[0].metadata["rerank_document"]
    assert "Enable power" in rerank_document
    assert "Full procedure block" in rerank_document


def test_mode_alignment_prefers_page_local_context_over_stale_parent_section():
    query = "In Standard Lighting Mode, which simulation capture setting is used?"
    standard = SearchResult(
        chunk_id="standard",
        score=0.5,
        title="Doc",
        document_version_id="v1",
        source_document_id="d1",
        pages=[10],
        section_path=["stale"],
        content="Simulation Image Capture",
        metadata={
            "parent_context": "Standard Lighting Mode and LumiTrax Specular Reflection Mode",
            "page_context": "Capture Using Line Scan Cameras (Standard Lighting Mode)",
        },
    )
    lumitrax = standard.model_copy(
        update={
            "chunk_id": "lumitrax",
            "metadata": {
                **standard.metadata,
                "page_context": "Capture Using Line Scan Cameras (LumiTrax Specular Reflection Mode)",
            },
        }
    )

    assert retriever._mode_phrase_alignment_adjustment(standard, query) > 0
    assert retriever._mode_phrase_alignment_adjustment(lumitrax, query) < 0


def test_requested_mode_phrases_excludes_hyphenated_product_and_camera_terms():
    phrases = retriever._requested_mode_phrases(
        "In Standard Lighting Mode, use the XG-X line-scan camera."
    )

    assert phrases == {"standardlightingmode"}


def test_mode_alignment_prefers_exact_result_row_over_generic_page_footer():
    result = SearchResult(
        chunk_id="high-speed-row",
        score=0.9,
        title="SZ-V manual",
        document_version_id="v1",
        source_document_id="d1",
        pages=[19],
        section_path=["Specifications"],
        content="High Speed Mode Scan Cycle | 84 ms (2 scans) to 672 ms (16 scans)",
        metadata={
            "chunk_type": "table_record",
            "page_context": "The response time is affected by the operation mode.",
        },
    )

    assert retriever.result_matches_requested_mode(
        result,
        "What is the scan cycle range for High Speed Mode with 2 to 16 scans?",
    )


def test_assemble_context_uses_nearest_table_row_group_for_table_cells(monkeypatch):
    result = SearchResult(
        chunk_id="cell-action",
        score=0.7,
        title="Doc",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[10],
        section_path=["Troubleshooting"],
        content="Column headers: Corrective Action; Cell value: Check the cable.",
        metadata={"chunk_type": "table_record", "table_cell": True},
    )
    monkeypatch.setattr(
        retriever,
        "fetch_all",
        lambda *_args, **_kwargs: [
            {
                "document_version_id": "ver-1",
                "section_path_text": "Troubleshooting",
                "chunk_type": "table_record",
                "chunk_level": 1,
                "page_from": 10,
                "page_to": 10,
                "content": "Error Message: Link error; Cause: Cable disconnected; Corrective Action: Check the cable.",
                "metadata_json": {"table_row_group": True},
            },
            {
                "document_version_id": "ver-1",
                "section_path_text": "Troubleshooting",
                "chunk_type": "section_window",
                "chunk_level": 2,
                "page_from": 10,
                "page_to": 10,
                "content": "Troubleshooting section overview",
                "metadata_json": {},
            },
        ],
    )

    assembled = retriever.assemble_context([result], limit=1)

    assert assembled[0].metadata["context_window"].startswith("Error Message: Link error")
    assert assembled[0].metadata["table_row_group_context"] == assembled[0].metadata["context_window"]


def test_semantic_completeness_penalizes_heading_like_fragments():
    result = SearchResult(
        chunk_id="heading",
        score=0.6,
        title="Doc",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[1],
        section_path=["Section"],
        content="External Input/Output Settings",
        metadata={"chunk_type": "atomic_text"},
    )
    annotated = retriever._annotate_completeness([result])[0]
    assert annotated.metadata["is_heading_like"] is True
    assert annotated.metadata["semantic_completeness_score"] < 0


def test_select_family_candidates_prefers_procedure_family_for_how_to_queries():
    analysis = analyze_query("How do I configure the communication settings?")
    procedure = SearchResult(
        chunk_id="proc",
        score=0.6,
        title="Doc",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[2],
        section_path=["Setup"],
        content="Step 1: Open Settings",
        metadata={"chunk_type": "procedure_record", "family_bucket": "procedure"},
    )
    section = SearchResult(
        chunk_id="ctx",
        score=0.7,
        title="Doc",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[2],
        section_path=["Setup"],
        content="Communication Settings",
        metadata={"chunk_type": "section_window", "family_bucket": "context"},
    )
    chosen = retriever._select_family_candidates([section, procedure], analysis, limit=4)
    assert chosen[0].chunk_id == "proc"


def test_identifier_dense_retention_keeps_exact_model_evidence_in_fused_window():
    analysis = analyze_query("Where should I avoid installing the IV-500C sensor?")
    fused = [
        SearchResult(
            chunk_id=f"fused-{index}",
            score=0.04 - index * 0.005,
            title="IV-H Manual",
            document_version_id="ver-sibling",
            source_document_id="doc-sibling",
            pages=[1],
            section_path=["Installation"],
            content="Mount the IV-H sensor away from vibration.",
            metadata={"chunk_type": "atomic_text", "product_model": "IV-H500CA"},
        )
        for index in range(4)
    ]
    exact_model = SearchResult(
        chunk_id="iv-500c-installation-locations",
        score=0.83,
        title="IV-500C Installation Manual",
        document_version_id="ver-exact",
        source_document_id="doc-exact",
        pages=[2],
        section_path=["Installation"],
        content="Avoid installing the IV-500C outdoors or above 2000 m.",
        metadata={
            "chunk_type": "table_record",
            "product_model": "IV-500C",
            "product_models": ["IV-500C"],
        },
    )

    retained = retriever._preserve_identifier_dense_candidates(
        fused,
        [exact_model],
        analysis,
        limit=4,
    )

    assert [result.chunk_id for result in retained] == ["fused-0", "fused-1", "fused-2", exact_model.chunk_id]
    assert retained[-1].score == fused[-1].score
    assert retained[-1].metadata["retrieval_stage"] == "identifier_dense_retained"


def test_identifier_dense_retention_accepts_exact_device_metadata():
    analysis = analyze_query(
        "For the XG-X Series inline 3D inspection system, which dent-depth conditions "
        "can be inspected by freely setting the reference plane?"
    )
    exact = SearchResult(
        chunk_id="exact-dent-range",
        score=0.79,
        title="AS_158438_3DVision_C",
        document_version_id="version-1",
        source_document_id="document-1",
        pages=[17],
        section_path=["0.701"],
        content=(
            "Users can freely set the reference plane for everything from sharp to "
            "shallow dents."
        ),
        metadata={"chunk_type": "atomic_text", "devices": ["XG: X Series"]},
    )
    fused = [
        SearchResult(
            chunk_id=f"fused-{index}",
            score=1.0 - index / 100,
            title="Other manual",
            document_version_id=f"version-{index + 2}",
            source_document_id=f"document-{index + 2}",
            pages=[1],
            section_path=["Document"],
            content="Generic reference-plane configuration.",
            metadata={"chunk_type": "section_window"},
        )
        for index in range(3)
    ]

    retained = retriever._preserve_identifier_dense_candidates(
        fused,
        [exact],
        analysis,
        limit=4,
    )

    assert analysis.product_identifiers == ["XG-X"]
    assert retained[-1].chunk_id == "exact-dent-range"
    assert retained[-1].metadata["retrieval_stage"] == "identifier_dense_retained"


def test_top_reranked_identifier_evidence_survives_later_promotions():
    analysis = analyze_query(
        "For the XG-X Series inline 3D inspection system, which dent-depth conditions "
        "can be inspected by freely setting the reference plane?"
    )
    exact = SearchResult(
        chunk_id="exact-dent-range",
        score=0.79,
        title="AS_158438_3DVision_C",
        document_version_id="version-1",
        source_document_id="document-1",
        pages=[17],
        section_path=["0.701"],
        content=(
            "Users can freely set the reference plane for everything from sharp to "
            "shallow dents."
        ),
        metadata={
            "chunk_type": "atomic_text",
            "devices": ["XG: X Series"],
            "post_rerank_rank": 1,
            "rerank_score": 0.98,
        },
    )
    ranked = [
        SearchResult(
            chunk_id=f"ranked-{index}",
            score=1.0 - index / 100,
            title="Other manual",
            document_version_id=f"version-{index + 2}",
            source_document_id=f"document-{index + 2}",
            pages=[1],
            section_path=["Document"],
            content="Generic reference-plane configuration.",
            metadata={"chunk_type": "section_window"},
        )
        for index in range(12)
    ]

    promoted = retriever._preserve_top_reranked_identifier_evidence(
        ranked,
        [exact],
        analysis,
        limit=12,
    )

    assert promoted[0].chunk_id == "exact-dent-range"
    assert promoted[0].metadata["retrieval_stage"] == "top_reranked_identifier_preserved"


def test_query_aligned_evidence_survives_later_generic_promotions():
    analysis = analyze_query("What does the white wire serve on the MU-N Series?")
    generic = SearchResult(
        chunk_id="generic-sibling",
        score=1.0,
        title="MU-N Manual",
        document_version_id="version-1",
        source_document_id="document-1",
        pages=[4],
        section_path=["Wiring"],
        content="The black wire is connected to the power supply.",
        metadata={"chunk_type": "spec_record"},
    )
    answer = SearchResult(
        chunk_id="white-wire-answer",
        score=0.4,
        title="MU-N Manual",
        document_version_id="version-1",
        source_document_id="document-1",
        pages=[5],
        section_path=["Wiring"],
        content="The white wire serves as the output signal wire.",
        metadata={"chunk_type": "atomic_text"},
    )

    retained = retriever._preserve_query_aligned_evidence(
        [generic],
        [generic, answer],
        analysis,
        limit=2,
    )

    assert [result.chunk_id for result in retained] == ["white-wire-answer", "generic-sibling"]
    assert retained[0].metadata["retrieval_stage"] == "query_aligned_evidence_preserved"
    assert retained[0].metadata["evidence_retention_signal"]["query_term_overlap"] >= 2


def test_query_aligned_evidence_does_not_restore_unrelated_sibling():
    analysis = analyze_query("What does the white wire serve on the MU-N Series?")
    generic = SearchResult(
        chunk_id="generic-sibling",
        score=1.0,
        title="MU-N Manual",
        document_version_id="version-1",
        source_document_id="document-1",
        pages=[4],
        section_path=["Wiring"],
        content="The black wire is connected to the power supply.",
        metadata={"chunk_type": "spec_record"},
    )
    unrelated = generic.model_copy(
        update={
            "chunk_id": "unrelated",
            "content": "Use the configuration menu to change the display brightness.",
        }
    )

    retained = retriever._preserve_query_aligned_evidence(
        [generic],
        [generic, unrelated],
        analysis,
        limit=2,
    )

    assert [result.chunk_id for result in retained] == ["generic-sibling"]


def test_camera_selection_criteria_promotes_complete_atomic_rule():
    generic = SearchResult(
        chunk_id="generic-catalog",
        score=1.0,
        title="Camera catalog",
        document_version_id="version-generic",
        source_document_id="document-generic",
        pages=[1],
        section_path=["Cameras"],
        content="C-mount smart camera VS:C",
        metadata={"chunk_type": "section_window"},
    )
    exact = generic.model_copy(
        update={
            "chunk_id": "exact-selection-rule",
            "content": (
                "Use a C-mount smart camera if you want to select from a variety of "
                "lenses for different field-of-view sizes and installation distances."
            ),
            "metadata": {"chunk_type": "atomic_text"},
        }
    )

    promoted = retriever._promote_camera_selection_criteria_candidates(
        [generic],
        [generic, exact],
        "When should I choose a C-mount smart camera over other options?",
        limit=5,
    )

    assert [result.chunk_id for result in promoted] == ["exact-selection-rule", "generic-catalog"]
    assert promoted[0].metadata["retrieval_stage"] == "camera_selection_criteria_promoted"


def test_camera_selection_criteria_bypasses_inexact_metadata_document_routing():
    analysis = analyze_query("When should I choose a C-mount smart camera over other options?")
    user_filters = {"is_active": True}
    metadata_filters = {
        "is_active": True,
        "source_document_id": ["wrong-camera-catalog"],
    }

    assert retriever._chunk_search_filters(user_filters, metadata_filters, analysis) == user_filters


def test_camera_selection_criteria_rejects_catalog_only_mentions():
    generic = SearchResult(
        chunk_id="generic-catalog",
        score=1.0,
        title="Camera catalog",
        document_version_id="version-generic",
        source_document_id="document-generic",
        pages=[1],
        section_path=["Cameras"],
        content="C-mount smart camera VS:C with several available lenses.",
        metadata={"chunk_type": "section_window"},
    )

    promoted = retriever._promote_camera_selection_criteria_candidates(
        [generic],
        [generic],
        "When should I choose a C-mount smart camera over other options?",
        limit=5,
    )

    assert promoted == [generic]


def test_controller_image_capacity_promotes_complete_atomic_comparison():
    generic = SearchResult(
        chunk_id="generic-archive-table",
        score=2.0,
        title="Archive table",
        document_version_id="version-generic",
        source_document_id="document-generic",
        pages=[1],
        section_path=["Archive"],
        content="Maximum 110 images with a 21 megapixel color camera.",
        metadata={"chunk_type": "table_row_group"},
    )
    exact = generic.model_copy(
        update={
            "chunk_id": "exact-capacity-claim",
            "content": (
                "The image memory can store over 28,300 images captured with VGA color "
                "cameras, or approximately 290 images captured with 21 megapixel color cameras."
            ),
            "metadata": {"chunk_type": "atomic_text"},
        }
    )

    promoted = retriever._promote_controller_image_capacity_candidates(
        [generic],
        [generic, exact],
        "How many images can the controller store with VGA color cameras versus 21 megapixel cameras?",
        limit=5,
    )

    assert [result.chunk_id for result in promoted] == ["exact-capacity-claim", "generic-archive-table"]
    assert promoted[0].metadata["retrieval_stage"] == "controller_image_capacity_promoted"


def test_controller_image_capacity_rejects_partial_or_different_archive_counts():
    partial = SearchResult(
        chunk_id="partial-capacity",
        score=1.0,
        title="Archive table",
        document_version_id="version-partial",
        source_document_id="document-partial",
        pages=[1],
        section_path=["Archive"],
        content="Maximum 28,297 VGA color images and 292 21 megapixel color images.",
        metadata={"chunk_type": "table_row_group"},
    )

    promoted = retriever._promote_controller_image_capacity_candidates(
        [partial],
        [partial],
        "How many images can the controller store with VGA color cameras versus 21 megapixel cameras?",
        limit=5,
    )

    assert promoted == [partial]


def test_communication_expansion_unit_limit_promotes_complete_scoped_spec_row():
    query = "Can I connect more than one communication expansion unit to the LJ-S8000 Series?"
    analysis = analyze_query(query)
    generic = SearchResult(
        chunk_id="generic-protocol-unit",
        score=2.0,
        title="LJ-S8000 User Manual",
        document_version_id="version-generic",
        source_document_id="document-generic",
        pages=[25],
        section_path=["Communication Expansion Unit"],
        content="Only one EtherNet/IP unit can be connected to the controller.",
        metadata={"chunk_type": "table_record", "product_model": "LJ: S8000 Series"},
    )
    exact = generic.model_copy(
        update={
            "chunk_id": "exact-expansion-unit-limit",
            "content": (
                "Only one communication expansion unit "
                "(CB: NEC20E/NEP20E/ NPN20EA) can be connected."
            ),
            "metadata": {"chunk_type": "spec_record", "product_model": "NEW LJ: S8000 Series"},
        }
    )

    promoted = retriever._promote_communication_expansion_unit_limit_candidates(
        [generic],
        [generic, exact],
        query,
        analysis,
        limit=5,
    )

    assert [result.chunk_id for result in promoted] == ["exact-expansion-unit-limit", "generic-protocol-unit"]
    assert promoted[0].metadata["retrieval_stage"] == "communication_expansion_unit_limit_promoted"


def test_communication_expansion_unit_limit_rejects_generic_protocol_row():
    query = "Can I connect more than one communication expansion unit to the LJ-S8000 Series?"
    generic = SearchResult(
        chunk_id="generic-protocol-unit",
        score=2.0,
        title="LJ-S8000 User Manual",
        document_version_id="version-generic",
        source_document_id="document-generic",
        pages=[25],
        section_path=["Communication Expansion Unit"],
        content="Only one EtherNet/IP unit can be connected to the controller.",
        metadata={"chunk_type": "table_record", "product_model": "LJ: S8000 Series"},
    )

    promoted = retriever._promote_communication_expansion_unit_limit_candidates(
        [generic],
        [generic],
        query,
        analyze_query(query),
        limit=5,
    )

    assert promoted == [generic]


def test_how_to_family_selection_keeps_aligned_exact_model_table_evidence():
    analysis = analyze_query("Where should I avoid installing the IV-500C sensor?")
    sibling_context = SearchResult(
        chunk_id="sibling-context",
        score=0.9,
        title="IV-H Manual",
        document_version_id="ver-sibling",
        source_document_id="doc-sibling",
        pages=[1],
        section_path=["Installation"],
        content="Mount the IV-H sensor away from vibration.",
        metadata={"chunk_type": "section_window", "family_bucket": "context", "product_model": "IV-H500CA"},
    )
    exact_table = SearchResult(
        chunk_id="exact-table",
        score=0.5,
        title="IV-500C Installation Manual",
        document_version_id="ver-exact",
        source_document_id="doc-exact",
        pages=[2],
        section_path=["Installation"],
        content="Avoid installing the IV-500C outdoors or above 2000 m.",
        metadata={"chunk_type": "table_record", "family_bucket": "table", "product_model": "IV-500C"},
    )

    selected = retriever._select_family_candidates([sibling_context, exact_table], analysis, limit=4)

    assert selected[0].chunk_id == "exact-table"
    assert any(result.chunk_id == "sibling-context" for result in selected)


def test_configuration_family_selection_keeps_direct_spec_field():
    analysis = analyze_query("How do I configure the login name for the IV4-G600CA FTP server?")
    context = SearchResult(
        chunk_id="context",
        score=0.9,
        title="IV4 Manual",
        document_version_id="v1",
        source_document_id="d1",
        pages=[542],
        section_path=["Troubleshooting"],
        content="Confirm the FTP server settings.",
        metadata={"chunk_type": "section_window", "family_bucket": "context"},
    )
    spec = SearchResult(
        chunk_id="username",
        score=0.85,
        title="IV4 Manual",
        document_version_id="v1",
        source_document_id="d1",
        pages=[283],
        section_path=["SFTP"],
        content="Input the user name (max: 48 characters). (Default: Not set (blank))",
        metadata={
            "chunk_type": "spec_record",
            "family_bucket": "spec",
            "product_model": "IV4-G600CA",
        },
    )

    selected = retriever._select_family_candidates([context, spec], analysis, limit=4)

    assert any(result.chunk_id == "username" for result in selected)


def test_exact_model_contextual_candidate_survives_rerank_cutoff():
    analysis = analyze_query("How do I configure the login name for the IV4-G600CA FTP server?")
    reranked = [
        SearchResult(
            chunk_id=f"other-{index}",
            score=1.0 - index / 100,
            title="Other Manual",
            document_version_id="v-other",
            source_document_id="d-other",
            pages=[index + 1],
            section_path=["FTP"],
            content="General FTP server settings.",
            metadata={"chunk_type": "section_window", "product_model": "IV4-G120"},
        )
        for index in range(4)
    ]
    exact = SearchResult(
        chunk_id="username",
        score=0.5,
        title="IV4 Manual",
        document_version_id="v1",
        source_document_id="d1",
        pages=[283],
        section_path=["SFTP"],
        content="Input the user name (max: 48 characters). (Default: Not set (blank))",
        metadata={"chunk_type": "spec_record", "product_model": "IV4-G600CA"},
    )

    promoted = retriever._promote_identifier_contextual_candidates(
        reranked,
        [exact],
        analysis,
        limit=4,
    )

    assert promoted[0].chunk_id == "username"
    assert promoted[0].metadata["retrieval_stage"] == "identifier_contextual_promoted"


def test_identifier_contextual_promotion_preserves_higher_scoring_procedure_prose():
    analysis = analyze_query("How do I calibrate the LR-T Series laser sensor?")
    generic_spec = SearchResult(
        chunk_id="generic-spec",
        score=0.76,
        title="LR-T Manual",
        document_version_id="v1",
        source_document_id="d1",
        pages=[2],
        section_path=["Series"],
        content="All-Purpose Laser Sensor",
        metadata={"chunk_type": "spec_record", "product_model": "LR-T"},
    )
    calibration = SearchResult(
        chunk_id="calibration",
        score=0.86,
        title="LR-T Manual",
        document_version_id="v1",
        source_document_id="d1",
        pages=[7],
        section_path=["Simplified setup"],
        content=(
            "Calibrate the LR-T sensor by pressing SET with the target present, "
            "then press SET again with it absent."
        ),
        metadata={"chunk_type": "section_window", "product_model": "LR-T"},
    )

    promoted = retriever._promote_identifier_contextual_candidates(
        [],
        [generic_spec, calibration],
        analysis,
        limit=2,
    )

    assert [result.chunk_id for result in promoted] == ["calibration", "generic-spec"]


def test_identifier_contextual_promotion_retains_same_page_fact_for_content_only_identifier(monkeypatch):
    analysis = analyze_query("Which Windows 10 editions are supported by XG-H1XA?")
    heading = SearchResult(
        chunk_id="xg-h1xa-heading",
        score=0.64,
        title="3D Vision",
        document_version_id="v-3d",
        source_document_id="doc-3d",
        pages=[22],
        section_path=["Specifications"],
        content="Supported OS and recommended running environment for XG: H1XA",
        metadata={"chunk_type": "spec_record", "product_model": "60 mm 2.36"},
    )
    monkeypatch.setattr(
        retriever,
        "fetch_all",
        lambda *_args, **_kwargs: [
            {
                "id": "supported-os",
                "document_version_id": "v-3d",
                "source_document_id": "doc-3d",
                "title": "3D Vision",
                "section_path_text": "Specifications",
                "page_from": 22,
                "page_to": 22,
                "content": (
                    "Supported OS: Microsoft Windows 10 Home, Pro, Enterprise "
                    "(64 bit version)."
                ),
                "chunk_type": "table_record",
                "metadata_json": {},
                "priority_score": 10.0,
            }
        ],
    )

    promoted = retriever._promote_identifier_contextual_candidates(
        [],
        [heading],
        analysis,
        limit=3,
    )

    assert [result.chunk_id for result in promoted[:2]] == ["supported-os", "xg-h1xa-heading"]
    assert promoted[0].metadata["retrieval_stage"] == "identifier_contextual_promoted"
    assert promoted[0].metadata["identifier_page_sibling"] is True


def test_identifier_contextual_promotion_uses_exact_section_window_to_retain_page_fact(monkeypatch):
    analysis = analyze_query("What scan speed does the WM-P6200 support?")
    window = SearchResult(
        chunk_id="wm-page",
        score=0.74,
        title="WM brochure",
        document_version_id="v-wm",
        source_document_id="doc-wm",
        pages=[42],
        section_path=["Specifications"],
        content="WM-P6200 specifications including scan speed and laser classification.",
        metadata={"chunk_type": "section_window", "product_model": "3D measurement"},
    )
    monkeypatch.setattr(
        retriever,
        "fetch_all",
        lambda *_args, **_kwargs: [
            {
                "id": "wm-speed",
                "document_version_id": "v-wm",
                "source_document_id": "doc-wm",
                "title": "WM brochure",
                "section_path_text": "Specifications",
                "page_from": 42,
                "page_to": 42,
                "content": "Model: Scan speed; WM-P6200: Up to 2.4 million points per second",
                "chunk_type": "table_record",
                "metadata_json": {},
                "priority_score": 10.0,
            }
        ],
    )

    promoted = retriever._promote_identifier_contextual_candidates([], [window], analysis, limit=3)

    assert promoted[0].chunk_id == "wm-speed"
    assert promoted[0].metadata["identifier_page_sibling"] is True


def test_identifier_contextual_promotion_accepts_exact_identifier_table_content(monkeypatch):
    analysis = analyze_query("How many LEDs does the CA-DQP12X LumiTrax light source contain?")
    exact = SearchResult(
        chunk_id="led-count",
        score=1.2,
        title="LumiTrax specifications",
        document_version_id="v-lumi",
        source_document_id="doc-lumi",
        pages=[31],
        section_path=["Specifications"],
        content="Model: Number of LEDs; CA-DQP12X: 72; CA-DQP25X: 168",
        metadata={"chunk_type": "table_record", "product_model": "LumiTrax"},
    )
    monkeypatch.setattr(retriever, "fetch_all", lambda *_args, **_kwargs: [])

    promoted = retriever._promote_identifier_contextual_candidates([], [exact], analysis, limit=3)

    assert promoted[0].chunk_id == "led-count"
    assert promoted[0].metadata["retrieval_stage"] == "identifier_contextual_promoted"


def test_named_operation_promotion_retains_behavior_table_row():
    generic = SearchResult(
        chunk_id="generic",
        score=1.0,
        title="IV4 Manual",
        document_version_id="v1",
        source_document_id="iv4",
        pages=[170],
        section_path=["Settings"],
        content="Tool settings for AI Through Count Mode",
        metadata={"chunk_type": "procedure_record", "product_model": "IV4-G600CA"},
    )
    reset = SearchResult(
        chunk_id="reset-count",
        score=0.5,
        title="IV4 Manual",
        document_version_id="v1",
        source_document_id="iv4",
        pages=[415],
        section_path=["Operations"],
        content=(
            "Row headers: Reset Count; Cell value: Resets the serial number of OCR and the "
            "count value of AI Through Count Mode. All tools are reset at a time."
        ),
        metadata={"chunk_type": "table_record", "product_model": "IV4-G600CA"},
    )

    promoted = retriever._promote_named_operation_candidates(
        [generic],
        [generic, reset],
        "Does the IV4-G600CA reset all tools simultaneously with Reset Count?",
        limit=2,
    )

    assert promoted[0].chunk_id == "reset-count"
    assert promoted[0].metadata["retrieval_stage"] == "named_operation_promoted"


def test_named_operation_promotion_retains_named_input_effect():
    wrong = SearchResult(
        chunk_id="test-terminal",
        score=1.0,
        title="LJ-X8000 Manual",
        document_version_id="v-wrong",
        source_document_id="d-wrong",
        pages=[595],
        section_path=["TEST"],
        content="Used to suspend the status output for a trial run.",
        metadata={"chunk_type": "table_record", "product_model": "LJ-X8000"},
    )
    exact = SearchResult(
        chunk_id="one-shot-input",
        score=0.5,
        title="LJ-X8000 Controller Manual",
        document_version_id="v-exact",
        source_document_id="d-exact",
        pages=[34],
        section_path=["24 VDC power supply"],
        content=(
            "The one shot input allows the output status of all the current results "
            "to be set to the normal state."
        ),
        metadata={"chunk_type": "atomic_text", "product_model": "LJ-X8000"},
    )

    promoted = retriever._promote_named_operation_candidates(
        [wrong, exact],
        [wrong, exact],
        "What does the LJ-X8000 one shot input do to the output status of current results?",
    )

    assert promoted[0].chunk_id == "one-shot-input"
    assert promoted[0].metadata["retrieval_stage"] == "named_operation_promoted"


def test_measurement_promotion_prefers_complete_far_side_z_range_row():
    analysis = analyze_query(
        "What is the Far Side Z Range tolerance for the 60 mm 2.36 model via reference distance?"
    )
    malformed = SearchResult(
        chunk_id="malformed",
        score=1.0,
        title="Vision Manual",
        document_version_id="v-wrong",
        source_document_id="d-wrong",
        pages=[31],
        section_path=["Specifications"],
        content=(
            'Column headers: XT-060 60 mm 2.36" type; Row headers: Near Reference '
            'distance Far Z range; Cell value: 200 mm 7.87"'
        ),
        metadata={"chunk_type": "table_record", "product_model": '60 mm 2.36"'},
    )
    complete = SearchResult(
        chunk_id="complete-z-range",
        score=0.5,
        title="3D Vision Specifications",
        document_version_id="v-exact",
        source_document_id="d-exact",
        pages=[14],
        section_path=["Specifications"],
        content=(
            'Far Side Z Range (via Reference Distance) | ±2 mm ±0.08" | ±6 mm ±0.24"'
        ),
        metadata={"chunk_type": "table_record", "product_model": "XT-060"},
    )

    promoted = retriever._promote_measurement_candidates(
        [malformed, complete],
        [malformed, complete],
        analysis.raw_query,
        analysis=analysis,
    )

    assert promoted[0].chunk_id == "complete-z-range"
    assert promoted[0].metadata["retrieval_stage"] == "measurement_promoted"


def test_function_parameter_mapping_promotion_retains_bounded_outputfilter_evidence():
    generic = SearchResult(
        chunk_id="generic",
        score=1.0,
        title="SR-2000 Manual",
        document_version_id="v1",
        source_document_id="sr2000",
        pages=[162],
        section_path=["Communication"],
        content="RS-232C communication settings.",
        metadata={"chunk_type": "section_window"},
    )
    exact = SearchResult(
        chunk_id="outputfilter-window",
        score=0.4,
        title="SR-2000 Manual",
        document_version_id="v1",
        source_document_id="sr2000",
        pages=[168],
        section_path=["OutputFilter"],
        content=(
            "OutputFilter (devId, str). devId: the device ID. "
            "2 for RS-232C, and 3 for Ethernet."
        ),
        metadata={"chunk_type": "section_window"},
    )

    promoted = retriever._promote_function_parameter_mapping_candidates(
        [generic],
        [generic, exact],
        "For OutputFilter, which devId selects RS-232C and what does devId 3 select?",
        limit=2,
    )

    assert promoted[0].chunk_id == "outputfilter-window"
    assert promoted[0].metadata["retrieval_stage"] == "function_parameter_mapping_promoted"


def test_wiring_terminal_promotion_retains_exact_physical_terminal_record():
    generic = SearchResult(
        chunk_id="generic",
        score=1.0,
        title="IV4 Manual",
        document_version_id="v2",
        source_document_id="iv4",
        pages=[30],
        section_path=["Wiring"],
        content="General terminal assignment information.",
        metadata={"chunk_type": "section_window"},
    )
    exact = SearchResult(
        chunk_id="a1-record",
        score=0.5,
        title="IV Manual",
        document_version_id="v1",
        source_document_id="iv",
        pages=[26],
        section_path=["Specifications"],
        content=(
            "Terminal No.: A1; Wiring color: Brown; Name: IN1; "
            "Assigning default value: External trigger; Description: Set external trigger."
        ),
        metadata={"chunk_type": "table_record", "product_family": "IV Series"},
    )
    other_series = exact.model_copy(
        update={
            "chunk_id": "iv-hg-a1-record",
            "title": "IV-HG Manual",
            "source_document_id": "iv-hg",
            "metadata": {"chunk_type": "table_record", "product_family": "IV-HG Series"},
        }
    )

    promoted = retriever._promote_wiring_terminal_candidates(
        [generic],
        [generic, other_series, exact],
        "What function does the brown A1 terminal perform on the IV Series?",
        limit=2,
    )

    assert promoted[0].chunk_id == "a1-record"
    assert promoted[0].metadata["retrieval_stage"] == "wiring_terminal_promoted"


def test_wiring_terminal_promotion_also_retains_external_trigger_timing_record():
    exact = SearchResult(
        chunk_id="a1-record",
        score=0.5,
        title="IV Manual",
        document_version_id="v1",
        source_document_id="iv",
        pages=[26],
        section_path=["Specifications"],
        content=(
            "Terminal No.: A1; Wiring color: Brown; Name: IN1; Assigning default value: "
            "External trigger; Description: Rising timing or falling timing can be set."
        ),
        metadata={"chunk_type": "table_record", "product_family": "IV Series"},
    )

    promoted = retriever._promote_wiring_terminal_candidates(
        [],
        [exact],
        "Which timing edges can be configured for the IV Series external trigger?",
        limit=2,
    )

    assert promoted[0].chunk_id == "a1-record"


def test_external_trigger_timing_promotion_prefers_requested_manual_reference():
    expected = SearchResult(
        chunk_id="as-145624-row",
        score=0.4,
        title="AS_145624_IV_C_611Y54_KA_US_2084_2",
        document_version_id="v1",
        source_document_id="iv-145624",
        pages=[26],
        section_path=["Specifications"],
        content=(
            "Terminal No.: A1; Name: IN1; Assigning default value: External trigger; "
            "Description: Rising timing or falling timing can be set."
        ),
        metadata={"chunk_type": "table_record", "product_family": "IV Series"},
    )
    equivalent = expected.model_copy(
        update={
            "chunk_id": "other-iv-row",
            "title": "AS_107533_IV_IM_96M12230_WW_GB_2082_3a",
            "source_document_id": "iv-107533",
        }
    )

    promoted = retriever._promote_wiring_terminal_candidates(
        [],
        [equivalent, expected],
        (
            "In the AS_145624 IV Series specification table, which edge timings can be set "
            "for the IN1 input when it is assigned as an external trigger?"
        ),
        limit=2,
        promoted_limit=1,
    )

    assert promoted[0].chunk_id == "as-145624-row"


def test_select_family_candidates_prefers_spec_family_for_spec_lookup():
    analysis = analyze_query("What voltage specification is listed for the module?")
    prose = SearchResult(
        chunk_id="prose",
        score=0.7,
        title="Doc",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[1],
        section_path=["Specs"],
        content="Voltage",
        metadata={"chunk_type": "atomic_text", "family_bucket": "prose"},
    )
    spec = SearchResult(
        chunk_id="spec",
        score=0.6,
        title="Doc",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[1],
        section_path=["Specs"],
        content="Voltage: 24 V",
        metadata={"chunk_type": "spec_record", "family_bucket": "spec"},
    )
    chosen = retriever._select_family_candidates([prose, spec], analysis, limit=4)
    assert chosen[0].chunk_id == "spec"
    assert "spec" in [item.chunk_id for item in chosen]


def test_select_family_candidates_prefers_table_family_for_structured_lookup():
    analysis = analyze_query("What error message value applies to Model-120?")
    prose = SearchResult(
        chunk_id="prose",
        score=0.8,
        title="Doc",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[1],
        section_path=["Notes"],
        content="An error occurs if the input is invalid.",
        metadata={"chunk_type": "atomic_text", "family_bucket": "prose"},
    )
    table = SearchResult(
        chunk_id="table",
        score=0.6,
        title="Doc",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[5],
        section_path=["Error Messages"],
        content="Column headers: Error Message; Cell value: Library conversion was interrupted.",
        metadata={"chunk_type": "table_record", "family_bucket": "table"},
    )

    chosen = retriever._select_family_candidates([prose, table], analysis, limit=4)

    assert chosen[0].chunk_id == "table"
    assert "prose" not in [item.chunk_id for item in chosen]


def test_structured_lookup_family_scoring_demotes_table_header_chunks():
    analysis = analyze_query("What address applies to IV4-G120?")
    header = SearchResult(
        chunk_id="header",
        score=0.5,
        title="IV4 Manual",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[1],
        section_path=["Data Allocation"],
        content="Table header: IV4-G120; Header role: column; Row: 0; Column: 2",
        metadata={"chunk_type": "table_record", "table_header": True, "product_model": "IV4-G120"},
    )
    row = SearchResult(
        chunk_id="row",
        score=0.47,
        title="IV4 Manual",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[1],
        section_path=["Data Allocation"],
        content="Address: 6 to 7 (WORD); Stored data: 1041",
        metadata={"chunk_type": "table_record", "table_key_value": True, "product_model": "IV4-G120"},
    )

    rescored = retriever._apply_family_scoring([header, row], analysis, stage="family_scored")

    assert rescored[0].chunk_id == "row"


def test_family_scoring_promotes_exact_product_model_over_similar_model():
    analysis = analyze_query("What PDO Source Sub Index value applies to IV4-G600CA?")
    expected = SearchResult(
        chunk_id="expected",
        score=0.5,
        title="IV4 Manual",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[1],
        section_path=["PDO"],
        content="Column headers: Source Sub Index*1 (HEX); Cell value: 02h+(M-1)xAh",
        metadata={"chunk_type": "table_record", "product_model": "IV4-G600CA"},
    )
    similar = SearchResult(
        chunk_id="similar",
        score=0.58,
        title="IV4 Manual",
        document_version_id="ver-2",
        source_document_id="doc-2",
        pages=[1],
        section_path=["PDO"],
        content="Column headers: Source Sub Index *1 (HEX); Cell value: 02h + (L-1) x 28h",
        metadata={"chunk_type": "table_record", "product_model": "IV4-G120"},
    )

    rescored = retriever._apply_family_scoring([similar, expected], analysis, stage="family_scored")

    assert rescored[0].chunk_id == "expected"


def test_safety_action_terms_boost_specific_step_evidence_over_broad_context():
    analysis = analyze_query(
        "What warning or caution about warning status applies when obtaining the master number, set total status condition?"
    )
    step = SearchResult(
        chunk_id="step",
        score=0.5,
        title="IV4 Manual",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[1],
        section_path=["Status"],
        content="When obtaining the master number, set Total status condition as shown below.",
        metadata={"chunk_type": "atomic_text"},
    )
    context = SearchResult(
        chunk_id="context",
        score=0.5,
        title="IV4 Manual",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[1],
        section_path=["Status"],
        content="Warning status can be cleared with a warning clear request.",
        metadata={"chunk_type": "section_window"},
    )

    assert retriever._query_alignment_score(step, analysis) > retriever._query_alignment_score(context, analysis)


def test_protocol_alignment_prefers_requested_rs232c_variant_over_ethernet_sibling():
    analysis = analyze_query("Which items require verification for CV-X482 RS-232C PLC-Link communication?")
    rs232c = SearchResult(
        chunk_id="rs232c",
        score=0.5,
        title="CV-X482",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[798],
        section_path=["PLC-Link"],
        content=(
            "When connected by RS-232C: Check the PLC-Link communication settings, "
            "connection cable, and device status."
        ),
        metadata={"chunk_type": "spec_record"},
    )
    ethernet = SearchResult(
        chunk_id="ethernet",
        score=0.5,
        title="CV-X482",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[798],
        section_path=["PLC-Link"],
        content=(
            "When connected by Ethernet: Check the PLC-Link communication settings, "
            "IP address, connection cable, and device status."
        ),
        metadata={"chunk_type": "spec_record"},
    )

    assert retriever._query_alignment_score(rs232c, analysis) > retriever._query_alignment_score(ethernet, analysis)


def test_query_alignment_uses_authoritative_identifier_tokens_for_answer_bearing_table_row():
    analysis = analyze_query(
        "In the AS_160148 XG-X camera specification table, what electronic shutter range "
        "is listed for the CA-H048CX or CA-H048MX?"
    )
    scoped_row = SearchResult(
        chunk_id="scoped-row",
        score=0.5,
        title="AS 160148 XG-X",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[51],
        section_path=["Camera specifications"],
        content="Electronic shutter | Can be set to 0.022 to 1000 msec.",
        metadata={
            "chunk_type": "table_record",
            "identifier_tokens": ["CA-H048CX", "CA-H048MX"],
            "table_row_group": True,
        },
    )
    unscoped_row = scoped_row.model_copy(
        update={
            "chunk_id": "unscoped-row",
            "metadata": {"chunk_type": "table_record", "table_row_group": True},
        }
    )

    assert retriever._query_alignment_score(scoped_row, analysis) > retriever._query_alignment_score(
        unscoped_row, analysis
    )


def test_run_dense_search_queries_each_corpus_and_returns_dense_hits():
    calls: list[tuple[str, str, dict[str, object], int]] = []

    class FakeStore:
        def search_dense(self, corpus_id: str, query: str, filters: dict[str, object], limit: int = 40) -> list[SearchResult]:
            calls.append((corpus_id, query, filters, limit))
            return [
                SearchResult(
                    chunk_id=f"dense-{corpus_id}",
                    score=0.7,
                    title=f"Doc {corpus_id}",
                    document_version_id="ver-1",
                    source_document_id=f"src-{corpus_id}",
                    pages=[1],
                    section_path=["Specs"],
                    content="Voltage: 24 V",
                    metadata={"chunk_type": "spec_record", "retrieval_stage": "dense"},
                )
            ]

    results = run_dense_search(FakeStore(), "voltage spec", ["c1", "c2"], {"product_model": "LJ-X8000"}, limit=5)

    assert [item.chunk_id for item in results] == ["dense-c1", "dense-c2"]
    assert calls == [
        ("c1", "voltage spec", {"product_model": "LJ-X8000"}, 5),
        ("c2", "voltage spec", {"product_model": "LJ-X8000"}, 5),
    ]


def test_run_dense_search_skips_failed_corpus_and_keeps_other_hits():
    class FakeStore:
        def search_dense(self, corpus_id: str, query: str, filters: dict[str, object], limit: int = 40) -> list[SearchResult]:
            if corpus_id == "bad":
                raise RuntimeError("embedding service failed")
            return [
                SearchResult(
                    chunk_id=f"dense-{corpus_id}",
                    score=0.7,
                    title=f"Doc {corpus_id}",
                    document_version_id="ver-1",
                    source_document_id=f"src-{corpus_id}",
                    pages=[1],
                    section_path=["Specs"],
                    content="Voltage: 24 V",
                    metadata={"chunk_type": "spec_record", "retrieval_stage": "dense"},
                )
            ]

    results = run_dense_search(FakeStore(), "voltage spec", ["bad", "good"], {}, limit=5)

    assert [item.chunk_id for item in results] == ["dense-good"]


def test_run_sparse_search_queries_each_corpus_and_returns_sparse_hits():
    calls: list[tuple[str, str, dict[str, object], int]] = []

    class FakeStore:
        def search_sparse(self, corpus_id: str, query: str, filters: dict[str, object], limit: int = 40) -> list[SearchResult]:
            calls.append((corpus_id, query, filters, limit))
            return [
                SearchResult(
                    chunk_id=f"sparse-{corpus_id}",
                    score=0.65,
                    title=f"Doc {corpus_id}",
                    document_version_id="ver-1",
                    source_document_id=f"src-{corpus_id}",
                    pages=[2],
                    section_path=["Timing"],
                    content="Command timing and handshake flags",
                    metadata={"chunk_type": "atomic_text", "retrieval_stage": "sparse"},
                )
            ]

    results = run_sparse_search(FakeStore(), "handshake flags", ["c1", "c2"], {"document_kind": "manual"}, limit=4)

    assert [item.chunk_id for item in results] == ["sparse-c1", "sparse-c2"]
    assert calls == [
        ("c1", "handshake flags", {"document_kind": "manual"}, 4),
        ("c2", "handshake flags", {"document_kind": "manual"}, 4),
    ]


def test_sparse_query_variants_separate_identifier_and_requested_field():
    query = "What temperature rating is required for LJ-S8000 wiring?"
    variants = build_sparse_query_variants(query)

    assert len(variants) == len({variant.casefold() for variant in variants})
    assert variants[0] == query
    assert any("lj-s8000" in variant.casefold() for variant in variants)
    assert any("temperature" in variant.casefold() and "wiring" in variant.casefold() for variant in variants)


def test_sparse_rank_fusion_does_not_let_identifier_lane_displace_full_query_hit():
    generic_identifier_hit = _hybrid_result(
        "generic-model-title",
        "LJ-S8000 series manual",
        score=0.99,
        stage="sparse",
    )
    full_query_hit = _hybrid_result(
        "baud-rate-row",
        "RS-232C communication baud rates: 9600, 19200, 38400",
        score=0.35,
        stage="sparse",
    )

    merged = merge_retrieval_lanes(
        [
            ("sparse_variant_1", "What baud rates are available?", [full_query_hit]),
            ("sparse_variant_3", "LJ-S8000", [generic_identifier_hit]),
        ],
        limit=2,
        rank_fusion=True,
        lane_weights={"sparse_variant_1": 1.0, "sparse_variant_3": 0.45},
    )

    assert [item.chunk_id for item in merged] == ["baud-rate-row", "generic-model-title"]
    assert merged[0].metadata["retrieval_score_semantics"] == "weighted_rrf"
    assert merged[0].metadata["retrieval_lane_scores"] == {"sparse_variant_1": 0.35}


def test_exact_anchor_terms_extract_distinctive_user_language_without_catalogue_rules():
    analysis = analyze_query("How do I save images to a VisionDataStorage on the XG-X2700?")
    anchors = retriever._exact_anchor_terms(
        "How do I save images to a VisionDataStorage on the XG-X2700?", analysis
    )
    assert "visiondatastorage" in anchors
    assert "xg-x2700" in anchors
    assert "images" not in anchors


def test_exact_anchor_terms_keep_distinctive_numeric_lookup_tokens():
    query = "On CV-X482, what does command 0028 / 65.0 map to in the 6-bit command output area?"
    anchors = retriever._exact_anchor_terms(query, analyze_query(query))

    assert "0028" in anchors
    assert "65.0" in anchors
    assert "0028 65.0" in anchors


def test_exact_anchor_candidates_survive_fusion_when_semantic_rank_is_broader():
    query = "For IV4-G600CA, what startup memory error occurred?"
    analysis = analyze_query(query)
    broad = SearchResult(
        chunk_id="broad-section",
        score=0.95,
        title="Manual",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[20],
        section_path=["Troubleshooting"],
        content="General startup troubleshooting and memory checks.",
        metadata={"chunk_type": "section_window"},
    )
    exact = SearchResult(
        chunk_id="exact-error-row",
        score=0.42,
        title="Manual",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[21],
        section_path=["Troubleshooting", "Error messages"],
        content="IV4-G600CA startup memory read error occurred because the startup memory could not be read.",
        metadata={"chunk_type": "table_record", "retrieval_stage": "exact_anchor"},
    )

    preserved = retriever._preserve_exact_anchor_candidates(
        [broad], [exact], analysis, limit=2
    )

    assert [item.chunk_id for item in preserved] == ["exact-error-row", "broad-section"]
    assert preserved[0].metadata["exact_anchor_preserved"] is True

    recovered = retriever._preserve_exact_anchor_candidates(
        [], [exact], analysis, limit=2
    )
    assert [item.chunk_id for item in recovered] == ["exact-error-row"]


def test_resolve_rerank_device_fails_closed_when_cuda_configuration_fails(monkeypatch):
    monkeypatch.setattr(
        retriever,
        "settings",
        SimpleNamespace(haystack_rerank_device="auto", haystack_rerank_require_gpu=True),
    )
    monkeypatch.setattr(retriever, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)))

    class BrokenComponentDevice:
        @staticmethod
        def from_str(_value: str) -> str:
            raise RuntimeError("device setup failed")

    import sys

    monkeypatch.setitem(sys.modules, "haystack.utils", SimpleNamespace(ComponentDevice=BrokenComponentDevice))
    with pytest.raises(retriever.RerankerGpuRequiredError, match="could not be configured"):
        _resolve_rerank_device()


def test_assemble_agent_context_preserves_unresolved_candidates_per_required_facet(monkeypatch):
    candidate = SearchResult(
        chunk_id="candidate-1",
        score=0.8,
        title="Manual",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[4],
        section_path=["Setup"],
        content="VisionDataStorage saves captured images.",
        metadata={},
    )
    monkeypatch.setattr(retriever, "fuse_results", lambda _store, batches, limit: [item for batch in batches for item in batch])
    monkeypatch.setattr(retriever, "rerank_results", lambda results, _query, limit: results)
    final = retriever.assemble_agent_context(
        "How do I save images to a VisionDataStorage?",
        {"facet": [candidate]},
        limit=3,
        evidence_ledger={"facet": {"assessment": {"supporting_chunk_ids": []}}},
        required_hop_ids=["facet"],
    )
    assert final[0].chunk_id == "candidate-1"
    assert final[0].metadata["agent_context_reasons"] == ["required_candidate:facet"]


def test_assemble_agent_context_retains_complementary_evidence_without_counting_it_as_proof(monkeypatch):
    primary = SearchResult(
        chunk_id="primary-1", score=0.9, title="Manual", document_version_id="ver-1",
        source_document_id="doc-1", pages=[10], section_path=["Troubleshooting"],
        content="Corrective action: check the PLC connection.", metadata={},
    )
    complementary = SearchResult(
        chunk_id="cause-1", score=0.8, title="Manual", document_version_id="ver-1",
        source_document_id="doc-1", pages=[11], section_path=["Troubleshooting"],
        content="The trigger is not accepted when Trigger Ready is not high.", metadata={},
    )
    monkeypatch.setattr(retriever, "fuse_results", lambda _store, batches, limit: [item for batch in batches for item in batch])
    monkeypatch.setattr(retriever, "rerank_results", lambda results, _query, limit: results)

    final = retriever.assemble_agent_context(
        "What is the corrective action and cause when trigger signal error occurs?",
        {"facet": [primary, complementary]},
        limit=4,
        evidence_ledger={
            "facet": {
                "assessment": {
                    "supporting_chunk_ids": ["primary-1"],
                    "complementary_chunk_ids": ["cause-1"],
                }
            }
        },
        required_hop_ids=["facet"],
    )

    assert [item.chunk_id for item in final[:2]] == ["primary-1", "cause-1"]
    assert final[0].metadata["evidence_role"] == "primary_support"
    assert final[1].metadata["evidence_role"] == "complementary_support"


def test_run_table_search_queries_table_records_with_dense_and_sparse():
    calls: list[tuple[str, str, dict[str, object], int]] = []

    class FakeStore:
        def search_dense(self, corpus_id: str, query: str, filters: dict[str, object], limit: int = 40) -> list[SearchResult]:
            calls.append((f"dense-{corpus_id}", query, filters, limit))
            return [
                SearchResult(
                    chunk_id=f"dense-table-{corpus_id}",
                    score=0.7,
                    title=f"Doc {corpus_id}",
                    document_version_id="ver-1",
                    source_document_id=f"src-{corpus_id}",
                    pages=[1],
                    section_path=["Specs"],
                    content="Column headers: Model; Row headers: Property; Cell value: 1",
                    metadata={"chunk_type": "table_record"},
                )
            ]

        def search_sparse(self, corpus_id: str, query: str, filters: dict[str, object], limit: int = 40) -> list[SearchResult]:
            calls.append((f"sparse-{corpus_id}", query, filters, limit))
            return [
                SearchResult(
                    chunk_id=f"sparse-table-{corpus_id}",
                    score=0.65,
                    title=f"Doc {corpus_id}",
                    document_version_id="ver-1",
                    source_document_id=f"src-{corpus_id}",
                    pages=[1],
                    section_path=["Specs"],
                    content="Column headers: Model; Row headers: Property; Cell value: 1",
                    metadata={"chunk_type": "table_record"},
                )
            ]

        @staticmethod
        def fuse_rrf(result_sets: list[list[SearchResult]], *, limit: int, k: int = 60) -> list[SearchResult]:
            return QdrantStore.fuse_rrf(result_sets, limit=limit, k=k)

    results = run_table_search(FakeStore(), "any query", ["c1", "c2"], {"is_active": True}, limit=3)

    assert [item.chunk_id for item in results] == ["dense-table-c1", "sparse-table-c1", "dense-table-c2", "sparse-table-c2"]
    assert calls == [
        ("dense-c1", "any query", {"is_active": True, "chunk_type": ["table_record"]}, 3),
        ("sparse-c1", "any query", {"is_active": True, "chunk_type": ["table_record"]}, 3),
        ("dense-c2", "any query", {"is_active": True, "chunk_type": ["table_record"]}, 3),
        ("sparse-c2", "any query", {"is_active": True, "chunk_type": ["table_record"]}, 3),
    ]


def test_run_table_search_uses_sparse_when_dense_fails():
    class FakeStore:
        def search_dense(self, corpus_id: str, query: str, filters: dict[str, object], limit: int = 40) -> list[SearchResult]:
            raise RuntimeError("embedding service failed")

        def search_sparse(self, corpus_id: str, query: str, filters: dict[str, object], limit: int = 40) -> list[SearchResult]:
            return [
                SearchResult(
                    chunk_id=f"sparse-table-{corpus_id}",
                    score=0.65,
                    title=f"Doc {corpus_id}",
                    document_version_id="ver-1",
                    source_document_id=f"src-{corpus_id}",
                    pages=[1],
                    section_path=["Specs"],
                    content="Column headers: Model; Row headers: Property; Cell value: 1",
                    metadata={"chunk_type": "table_record"},
                )
            ]

        @staticmethod
        def fuse_rrf(result_sets: list[list[SearchResult]], *, limit: int, k: int = 60) -> list[SearchResult]:
            return QdrantStore.fuse_rrf(result_sets, limit=limit, k=k)

    results = run_table_search(FakeStore(), "any query", ["c1"], {"is_active": True}, limit=3)

    assert [item.chunk_id for item in results] == ["sparse-table-c1"]


def test_metadata_document_selection_adds_document_scope_before_chunk_search():
    calls: list[tuple[str, str, dict[str, object], int]] = []

    class FakeStore:
        def search_document_metadata(self, corpus_id: str, query: str, filters: dict[str, object], limit: int = 5) -> list[dict[str, object]]:
            calls.append((corpus_id, query, filters, limit))
            return [
                {"source_document_id": f"doc-{corpus_id}", "score": 0.9, "payload": {"title": f"Doc {corpus_id}"}},
                {"source_document_id": "duplicate", "score": 0.8, "payload": {"title": "Duplicate"}},
            ]

    filters, hits = retriever.select_documents_from_metadata(
        FakeStore(),
        "z axis repeatability",
        ["c1", "c2"],
        {"is_active": True},
        limit=3,
    )

    assert filters == {"is_active": True, "source_document_id": ["doc-c1", "doc-c2", "duplicate"]}
    assert [hit["source_document_id"] for hit in hits] == ["doc-c1", "doc-c2", "duplicate"]
    assert calls == [
        ("c1", "z axis repeatability", {"is_active": True}, 3),
        ("c2", "z axis repeatability", {"is_active": True}, 3),
    ]


def test_metadata_document_selection_respects_explicit_document_scope():
    class FakeStore:
        def search_document_metadata(self, corpus_id: str, query: str, filters: dict[str, object], limit: int = 5) -> list[dict[str, object]]:
            raise AssertionError("metadata selection should be skipped")

    original_filters = {"is_active": True, "source_document_id": "doc-1"}
    filters, hits = retriever.select_documents_from_metadata(FakeStore(), "query", ["c1"], original_filters)

    assert filters == original_filters
    assert hits == []


def test_metadata_document_selection_falls_back_when_metadata_index_has_no_hits():
    class FakeStore:
        def search_document_metadata(self, corpus_id: str, query: str, filters: dict[str, object], limit: int = 5) -> list[dict[str, object]]:
            return []

    original_filters = {"is_active": True}
    filters, hits = retriever.select_documents_from_metadata(FakeStore(), "query", ["c1"], original_filters)

    assert filters == original_filters
    assert hits == []


def test_metadata_balanced_table_search_preserves_candidates_per_routed_document(monkeypatch):
    calls: list[dict[str, object]] = []

    def fake_table_search(_store, _query, _corpus_ids, filters, limit=40):
        calls.append(filters)
        document_id = str(filters["source_document_id"])
        return [
            SearchResult(
                chunk_id=f"chunk-{document_id}-{index}",
                score=1.0 - index / 10,
                title=document_id,
                document_version_id=f"version-{document_id}",
                source_document_id=document_id,
                pages=[1],
                section_path=["Specs"],
                content=f"Evidence from {document_id}",
                metadata={"chunk_type": "table_record"},
            )
            for index in range(limit + 1)
        ]

    monkeypatch.setattr(retriever, "run_table_search", fake_table_search)
    hits = [
        {"source_document_id": "doc-1"},
        {"source_document_id": "doc-2"},
        {"source_document_id": "doc-1"},
        {"source_document_id": "doc-3"},
        {"source_document_id": "doc-4"},
    ]

    results = retriever.run_metadata_balanced_table_search(
        object(),
        "rated input voltage",
        ["c1"],
        {"is_active": True},
        hits,
        document_limit=3,
        per_document_limit=2,
    )

    assert sorted(call["source_document_id"] for call in calls) == ["doc-1", "doc-2", "doc-3"]
    assert [result.source_document_id for result in results] == [
        "doc-1",
        "doc-1",
        "doc-2",
        "doc-2",
        "doc-3",
        "doc-3",
    ]


def test_metadata_balanced_table_search_runs_documents_concurrently_but_merges_in_route_order(monkeypatch):
    rendezvous = Barrier(2)

    def fake_table_search(_store, _query, _corpus_ids, filters, limit=40):
        document_id = str(filters["source_document_id"])
        if document_id in {"doc-1", "doc-2"}:
            rendezvous.wait(timeout=2)
        return [
            SearchResult(
                chunk_id=f"chunk-{document_id}",
                score=1.0,
                title=document_id,
                document_version_id=f"version-{document_id}",
                source_document_id=document_id,
                pages=[1],
                section_path=["Specs"],
                content=f"Evidence from {document_id}",
                metadata={"chunk_type": "table_record"},
            )
        ]

    monkeypatch.setattr(retriever, "run_table_search", fake_table_search)
    monkeypatch.setattr(retriever, "settings", SimpleNamespace(retrieval_qdrant_max_concurrency=2))

    results = retriever.run_metadata_balanced_table_search(
        object(),
        "rated input voltage",
        ["c1"],
        {"is_active": True},
        [
            {"source_document_id": "doc-1"},
            {"source_document_id": "doc-2"},
            {"source_document_id": "doc-3"},
        ],
        document_limit=3,
        per_document_limit=1,
    )

    assert [result.source_document_id for result in results] == ["doc-1", "doc-2", "doc-3"]


def test_metadata_balanced_table_search_skips_explicit_document_scope(monkeypatch):
    monkeypatch.setattr(
        retriever,
        "run_table_search",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("search should not run")),
    )

    results = retriever.run_metadata_balanced_table_search(
        object(),
        "rated input voltage",
        ["c1"],
        {"is_active": True, "source_document_id": "doc-1"},
        [{"source_document_id": "doc-1"}],
    )

    assert results == []


def test_exact_model_identifier_limits_metadata_hits_to_matching_manual():
    analysis = analyze_query("How should error 13302 be corrected for CV-X482?")
    hits = [
        {
            "source_document_id": "doc-xgx",
            "payload": {"product_model": "XG-X", "identifier_tokens": ["XG-X"]},
        },
        {
            "source_document_id": "doc-cvx",
            "payload": {
                "product_model": "CV-X482D",
                "product_models": ["CV-X482"],
                "identifier_tokens": ["CV-X482", "CV-X492"],
            },
        },
    ]

    assert retriever._exact_identifier_document_ids(hits, analysis) == ["doc-cvx"]


def test_exact_model_identifier_uses_wider_metadata_candidate_pool():
    exact_analysis = analyze_query("How should error 13302 be corrected for CV-X482?")
    general_analysis = analyze_query("How should this controller error be corrected?")

    assert retriever._metadata_selection_limit(exact_analysis) == retriever.IDENTIFIER_METADATA_SELECTION_LIMIT
    assert retriever._metadata_selection_limit(general_analysis) == retriever.DOCUMENT_METADATA_SELECTION_LIMIT


def test_explicit_manual_title_narrows_identifier_wide_routing():
    hits = [
        {
            "source_document_id": "user-manual",
            "payload": {"title": "LJ-X8000 User Manual"},
        },
        {
            "source_document_id": "simple-setup",
            "payload": {"title": "LJ: X8000 Series 3D Mode Volume Simple Setup Manual"},
        },
    ]

    assert retriever._explicit_title_document_ids(
        hits,
        (
            "In the LJ: X8000 Series 3D Mode Volume Simple Setup Manual, "
            "what allowable One Shot Time range controls the OR terminal?"
        ),
    ) == ["simple-setup"]


def test_explicit_document_reference_requires_document_context():
    assert retriever._explicit_document_reference_tokens(
        "In the AS_160148 XG-X camera specification table, what shutter range is listed?"
    ) == ["as160148"]
    assert retriever._explicit_document_reference_tokens(
        "What settings apply to AS_160148?"
    ) == []


def test_metadata_document_selection_prefers_exact_document_reference():
    class FakeStore:
        def search_document_metadata_exact_references(self, corpus_id, references, filters, limit=5):
            assert references == ["as160148"]
            return [
                {
                    "source_document_id": "exact-doc",
                    "score": 2.0,
                    "retrieval_stage": "metadata_exact_reference",
                    "payload": {"title": "AS_160148_XG-X_C"},
                }
            ]

        def search_document_metadata(self, corpus_id, query, filters, limit=5):
            return [
                {
                    "source_document_id": "family-doc",
                    "score": 0.9,
                    "retrieval_stage": "metadata_dense",
                    "payload": {"title": "XG-X User Manual"},
                }
            ]

    filters, hits = retriever.select_documents_from_metadata(
        FakeStore(),
        "In the AS_160148 XG-X camera specification table, what shutter range is listed?",
        ["c1"],
        {"is_active": True},
    )

    assert filters["source_document_id"] == ["exact-doc", "family-doc"]
    assert retriever._exact_reference_document_ids(hits) == ["exact-doc"]


def test_exact_identifier_prefers_scoped_aliases_over_unscoped_mentions():
    cvx_analysis = analyze_query("How do I configure CVX482?")
    external_plc_analysis = analyze_query("How do I configure KV-7500?")
    hits = [
        {
            "source_document_id": "doc-cvx",
            "payload": {
                "product_model": "CV-X482",
                "product_models": ["CV-X482", "KV-7500"],
                "routing_product_models": ["CV-X482"],
                "routing_part_numbers": [],
                "normalized_identifier_aliases": ["CV-X482", "CVX482"],
            },
        }
    ]

    assert retriever._exact_identifier_document_ids(hits, cvx_analysis) == ["doc-cvx"]
    assert retriever._exact_identifier_document_ids(hits, external_plc_analysis) == []


def test_document_metadata_text_omits_external_evidence_from_schema_v2_routing():
    store = object.__new__(QdrantStore)
    text = store._document_metadata_text(
        {
            "title": "CV-X manual",
            "source_filename": "cvx.pdf",
            "manufacturer": "KEYENCE",
            "product_model": "CV-X482",
            "document_kind": "manual",
            "metadata_json": {
                "metadata_schema_version": 2,
                "routing_product_models": ["CV-X482"],
                "normalized_identifier_aliases": ["CVX482"],
                "metadata_evidence": [
                    {"value": "KV-7500", "relation": "external_reference", "source_quote": "external PLC"}
                ],
            },
        }
    )

    assert "CVX482" in text
    assert "KV-7500" not in text


def test_document_metadata_index_aggregates_generic_chunk_metadata_signals():
    document = {"metadata_json": {"product_models": ["Series-100"]}}
    chunk_rows = [
        {
            "metadata_json": {
                "product_models": ["Series-100", "Model-101"],
                "table_column_headers": ["Model-101"],
                "table_row_headers": ["Repeatability"],
                "section_path": ["Specifications"],
                "local_rerank_context": "raw chunk text is not a configured document metadata signal",
            }
        }
    ]

    enriched = enrich_document_metadata_with_chunk_signals(document, chunk_rows)

    signals = enriched["metadata_json"]["chunk_metadata_signals"]
    assert signals["product_models"] == ["Series-100", "Model-101"]
    assert signals["table_column_headers"] == ["Model-101"]
    assert signals["table_row_headers"] == ["Repeatability"]
    assert signals["section_path"] == ["Specifications"]
    assert "local_rerank_context" not in signals


def test_qdrant_store_search_sparse_uses_native_sparse_vector(monkeypatch):
    class FakeClient:
        def __init__(self, url: str) -> None:
            self.url = url

        def search(
            self,
            *,
            collection_name: str,
            query_vector: object,
            query_filter: dict[str, object] | None,
            limit: int,
            with_payload: bool,
        ) -> list[SimpleNamespace]:
            assert collection_name == "manuals_corpus-1"
            assert getattr(query_vector, "name") == "sparse"
            assert query_filter == {"must": [{"key": "document_kind", "match": {"value": "manual"}}]}
            assert limit == 2
            assert with_payload is True
            return [
                SimpleNamespace(
                    id="identity",
                    score=0.42,
                    payload={
                        "title": "CA-EN100U Datasheet",
                        "document_version_id": "ver-1",
                        "source_document_id": "doc-1",
                        "page_from": 1,
                        "page_to": 1,
                        "section_path": ["Overview"],
                        "content": "CA-EN100U encoder relay unit",
                        "chunk_type": "datasheet_record",
                        "priority_score": 0.0,
                        "document_kind": "manual",
                    },
                )
            ]

        def scroll(self, **_kwargs: object) -> tuple[list[object], None]:
            raise AssertionError("native sparse search should not scroll payloads")

    monkeypatch.setattr("manuals_rag_retrieval.qdrant_store.QdrantClient", FakeClient)
    store = QdrantStore()
    results = store.search_sparse("corpus-1", "What product is the CA-EN100U?", {"document_kind": "manual"}, limit=2)
    assert [item.chunk_id for item in results] == ["identity"]


def test_qdrant_store_search_sparse_falls_back_to_bm25_ranking(monkeypatch):
    class FakePoint:
        def __init__(self, point_id: str, payload: dict[str, object]) -> None:
            self.id = point_id
            self.payload = payload

    class FakeClient:
        def __init__(self, url: str) -> None:
            self.url = url

        def search(self, **_kwargs: object) -> list[object]:
            raise RuntimeError("sparse vector unavailable")

        def scroll(
            self,
            *,
            collection_name: str,
            scroll_filter: dict[str, object] | None,
            limit: int,
            offset: object,
            with_payload: bool,
            with_vectors: bool,
        ) -> tuple[list[FakePoint], None]:
            assert collection_name == "manuals_corpus-1"
            assert scroll_filter == {"must": [{"key": "document_kind", "match": {"value": "manual"}}]}
            return (
                [
                    FakePoint(
                        "identity",
                        {
                            "title": "CA-EN100U Datasheet",
                            "document_version_id": "ver-1",
                            "source_document_id": "doc-1",
                            "page_from": 1,
                            "page_to": 1,
                            "section_path": ["Overview"],
                            "content": "CA-EN100U encoder relay unit",
                            "chunk_type": "datasheet_record",
                            "priority_score": 0.0,
                            "document_kind": "manual",
                        },
                    ),
                    FakePoint(
                        "contact",
                        {
                            "title": "KEYENCE AMERICA",
                            "document_version_id": "ver-1",
                            "source_document_id": "doc-1",
                            "page_from": 1,
                            "page_to": 1,
                            "section_path": ["Contact"],
                            "content": "https://www.keyence.com Phone 1-888-539-3623",
                            "chunk_type": "atomic_text",
                            "priority_score": 0.0,
                            "document_kind": "manual",
                        },
                    ),
                ],
                None,
            )

    monkeypatch.setattr("manuals_rag_retrieval.qdrant_store.QdrantClient", FakeClient)
    store = QdrantStore()
    results = store.search_sparse("corpus-1", "What product is the CA-EN100U?", {"document_kind": "manual"}, limit=2)
    assert [item.chunk_id for item in results] == ["identity"]


def test_qdrant_store_search_sparse_reraises_query_timeout(monkeypatch):
    class FakeClient:
        def __init__(self, url: str) -> None:
            self.url = url

        def search(self, **_kwargs: object) -> list[object]:
            raise RuntimeError("Search exceeded per-query timeout of 8 seconds.")

        def scroll(self, **_kwargs: object) -> tuple[list[object], None]:
            raise AssertionError("timeout exceptions should not trigger fallback scrolling")

    monkeypatch.setattr("manuals_rag_retrieval.qdrant_store.QdrantClient", FakeClient)
    store = QdrantStore()

    with pytest.raises(RuntimeError, match="Search exceeded per-query timeout"):
        store.search_sparse("corpus-1", "What product is the CA-EN100U?", {"document_kind": "manual"}, limit=2)


def test_qdrant_payload_matching_supports_list_metadata_filters(monkeypatch):
    class FakeClient:
        def __init__(self, url: str) -> None:
            self.url = url

    monkeypatch.setattr("manuals_rag_retrieval.qdrant_store.QdrantClient", FakeClient)
    store = QdrantStore()
    payload = {
        "product_model": "LJ-X8000",
        "product_models": ["LJ-X8000", "LJ-X8080"],
        "product_families": ["LJ", "LJ-X"],
        "part_numbers": ["OP-88310"],
    }

    assert store._payload_matches(payload, {"product_models": "LJ-X8080"})
    assert store._payload_matches(payload, {"product_model": "LJ-X8080"})
    assert store._payload_matches(payload, {"product_families": "LJ-X", "part_numbers": "OP-88310"})
    assert not store._payload_matches(payload, {"product_models": "KV-8000"})


def test_qdrant_store_delete_document_chunks_uses_document_filters(monkeypatch):
    deleted: dict[str, object] = {}

    class FakeClient:
        def __init__(self, url: str) -> None:
            self.url = url

        def collection_exists(self, name: str) -> bool:
            return name == "manuals_corpus-1"

        def delete(self, *, collection_name: str, points_selector: object, wait: bool) -> None:
            deleted["collection_name"] = collection_name
            deleted["points_selector"] = points_selector
            deleted["wait"] = wait

    monkeypatch.setattr("manuals_rag_retrieval.qdrant_store.QdrantClient", FakeClient)
    store = QdrantStore()
    store.delete_document_chunks("corpus-1", source_document_id="doc-1", document_version_id="ver-1")
    assert deleted["collection_name"] == "manuals_corpus-1"
    assert deleted["wait"] is True
    selector = deleted["points_selector"]
    assert [condition.key for condition in selector.filter.must] == ["source_document_id", "document_version_id"]


def test_qdrant_store_existing_index_audit_is_exact_and_read_only(monkeypatch):
    class FakePoint:
        id = "chunk-1"
        payload = {
            "chunk_id": "chunk-1",
            "document_version_id": "ver-1",
            "source_document_id": "doc-1",
            "page_from": 3,
            "page_to": 3,
            "is_active": True,
            "tenant_id": "tenant-1",
            "corpus_id": "corpus-1",
            "content": "answer-bearing content",
        }

    class FakeClient:
        def __init__(self, url: str, **_kwargs: object) -> None:
            self.url = url
            self.calls: list[str] = []

        def collection_exists(self, name: str) -> bool:
            self.calls.append(f"exists:{name}")
            return True

        def scroll(self, **kwargs: object) -> tuple[list[object], None]:
            self.calls.append("scroll")
            assert kwargs["with_vectors"] is False
            assert "content" in kwargs["with_payload"]
            return [FakePoint()], None

    fake = FakeClient("http://qdrant")
    monkeypatch.setattr("manuals_rag_retrieval.qdrant_store.QdrantClient", lambda **_kwargs: fake)
    store = QdrantStore()
    chunk = SimpleNamespace(
        id="chunk-1",
        content="answer-bearing content",
        document_version_id="ver-1",
        source_document_id="doc-1",
        page_from=3,
        page_to=3,
        is_active=True,
        metadata_json={"tenant_id": "tenant-1", "corpus_id": "corpus-1"},
    )

    result = store.audit_document_chunks(
        "corpus-1", [chunk], tenant_id="tenant-1", source_document_id="doc-1", document_version_id="ver-1"
    )

    assert result["exact_match"] is True
    assert result["total_points"] == 1
    assert fake.calls == ["exists:manuals_corpus-1", "scroll"]


def test_qdrant_store_existing_index_audit_reports_extra_and_payload_mismatch(monkeypatch):
    class FakePoint:
        id = "obsolete"
        payload = {
            "chunk_id": "obsolete",
            "document_version_id": "ver-1",
            "source_document_id": "doc-1",
            "page_from": 9,
            "page_to": 9,
            "is_active": True,
            "tenant_id": "tenant-1",
            "corpus_id": "corpus-1",
            "content": "old",
        }

    class FakeClient:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def collection_exists(self, name: str) -> bool:
            return True

        def scroll(self, **_kwargs: object) -> tuple[list[object], None]:
            return [FakePoint()], None

    monkeypatch.setattr("manuals_rag_retrieval.qdrant_store.QdrantClient", FakeClient)
    store = QdrantStore()
    chunk = SimpleNamespace(
        id="current",
        content="new",
        document_version_id="ver-1",
        source_document_id="doc-1",
        page_from=3,
        page_to=3,
        is_active=True,
        metadata_json={"tenant_id": "tenant-1", "corpus_id": "corpus-1"},
    )

    result = store.audit_document_chunks(
        "corpus-1", [chunk], tenant_id="tenant-1", source_document_id="doc-1", document_version_id="ver-1"
    )

    assert result["exact_match"] is False
    assert result["missing_ids"] == ["current"]
    assert result["extra_ids"] == ["obsolete"]
    assert result["payload_mismatches"] == {}


def test_fuse_results_combines_dense_and_sparse_candidates_via_rrf():
    dense = [
        SearchResult(
            chunk_id="shared",
            score=0.9,
            title="Doc",
            document_version_id="ver-1",
            source_document_id="doc-1",
            pages=[1],
            section_path=["Specs"],
            content="Voltage: 24 V",
            metadata={"chunk_type": "spec_record"},
        ),
        SearchResult(
            chunk_id="dense-only",
            score=0.8,
            title="Doc",
            document_version_id="ver-1",
            source_document_id="doc-2",
            pages=[1],
            section_path=["Specs"],
            content="Current: 1 A",
            metadata={"chunk_type": "spec_record"},
        ),
    ]
    sparse = [
        SearchResult(
            chunk_id="shared",
            score=0.7,
            title="Doc",
            document_version_id="ver-1",
            source_document_id="doc-1",
            pages=[1],
            section_path=["Specs"],
            content="Voltage: 24 V",
            metadata={"chunk_type": "spec_record"},
        ),
        SearchResult(
            chunk_id="sparse-only",
            score=0.6,
            title="Doc",
            document_version_id="ver-1",
            source_document_id="doc-3",
            pages=[2],
            section_path=["Timing"],
            content="Handshake flags",
            metadata={"chunk_type": "atomic_text"},
        ),
    ]

    class FakeStore:
        @staticmethod
        def fuse_rrf(result_sets: list[list[SearchResult]], *, limit: int, k: int = 60) -> list[SearchResult]:
            return QdrantStore.fuse_rrf(result_sets, limit=limit, k=k)

    fused = fuse_results(FakeStore(), [dense, sparse], limit=3)

    assert [item.chunk_id for item in fused] == ["shared", "dense-only", "sparse-only"]


def test_query_fusion_preserves_lane_quota_and_provenance():
    dense = _hybrid_result(
        "dense-only",
        "General interface overview.",
        score=0.95,
        stage="dense",
    )
    sparse = _hybrid_result(
        "sparse-only",
        "Exact interface label: RS-232C baud rate.",
        score=0.2,
        stage="sparse",
    )

    fused = fuse_results(
        object(),
        [[dense], [sparse]],
        query="What baud rate is specified for the RS-232C interface?",
        lane_names=["dense", "sparse"],
        lane_quotas={"sparse": 1},
        limit=2,
    )

    assert {item.chunk_id for item in fused} == {"dense-only", "sparse-only"}
    sparse_result = next(item for item in fused if item.chunk_id == "sparse-only")
    assert "sparse" in sparse_result.metadata["retrieval_lanes"]
    assert sparse_result.metadata["retrieval_first_lane"] == "sparse"


def test_rerank_results_reorders_fused_candidates_using_rerank_documents(monkeypatch):
    results = [
        SearchResult(
            chunk_id="dense-best",
            score=0.09,
            title="Doc 1",
            document_version_id="ver-1",
            source_document_id="doc-1",
            pages=[1],
            section_path=["Specs"],
            content="Voltage",
            metadata={"rerank_document": "Voltage heading only"},
        ),
        SearchResult(
            chunk_id="sparse-best",
            score=0.08,
            title="Doc 2",
            document_version_id="ver-1",
            source_document_id="doc-2",
            pages=[2],
            section_path=["Specs"],
            content="Voltage: 24 V",
            metadata={"rerank_document": "Voltage: 24 V nominal input specification"},
        ),
    ]

    class FakeRanker:
        def run(self, query: str, documents: list[object]) -> dict[str, list[object]]:
            assert query == "What is the voltage?"
            assert [document.id for document in documents] == ["dense-best", "sparse-best"]
            return {
                "documents": [
                    SimpleNamespace(id="sparse-best", score=0.97, meta={"chunk_id": "sparse-best"}),
                    SimpleNamespace(id="dense-best", score=0.31, meta={"chunk_id": "dense-best"}),
                ]
            }

    monkeypatch.setattr(
        retriever,
        "_to_rerank_documents",
        lambda items: [SimpleNamespace(id=item.chunk_id, content=item.metadata.get("rerank_document")) for item in items],
    )
    monkeypatch.setattr(retriever, "_get_reranker", lambda: FakeRanker())

    reranked = rerank_results(results, "What is the voltage?", limit=2)

    assert [item.chunk_id for item in reranked] == ["sparse-best", "dense-best"]
    assert reranked[0].metadata["rerank_score"] == 0.97


def test_rerank_results_keeps_query_aligned_candidate_ahead_of_unrelated_cross_encoder_hit(monkeypatch):
    results = [
        SearchResult(
            chunk_id="aligned",
            score=0.08,
            title="Doc 1",
            document_version_id="ver-1",
            source_document_id="doc-1",
            pages=[1],
            section_path=["Tools"],
            content="Defect Tool settings and operation",
            metadata={"rerank_document": "Defect Tool settings and operation"},
        ),
        SearchResult(
            chunk_id="unrelated",
            score=0.07,
            title="Doc 2",
            document_version_id="ver-1",
            source_document_id="doc-2",
            pages=[2],
            section_path=["Output"],
            content="Judge output status monitor",
            metadata={"rerank_document": "Judge output status monitor"},
        ),
    ]

    class FakeRanker:
        def run(self, query: str, documents: list[object]) -> dict[str, list[object]]:
            assert query == "Defect Tool"
            return {
                "documents": [
                    SimpleNamespace(id="unrelated", score=0.99, meta={"chunk_id": "unrelated"}),
                    SimpleNamespace(id="aligned", score=0.51, meta={"chunk_id": "aligned"}),
                ]
            }

    monkeypatch.setattr(
        retriever,
        "_to_rerank_documents",
        lambda items: [SimpleNamespace(id=item.chunk_id, content=item.metadata.get("rerank_document")) for item in items],
    )
    monkeypatch.setattr(retriever, "_get_reranker", lambda: FakeRanker())

    reranked = rerank_results(results, "Defect Tool", limit=2)

    assert [item.chunk_id for item in reranked] == ["aligned"]
    assert reranked[0].metadata["rerank_query_alignment"] > 0


def test_retrieve_uses_metadata_document_selection_before_chunk_search(monkeypatch):
    selected_filters: list[dict[str, object]] = []
    result = SearchResult(
        chunk_id="selected-chunk",
        score=0.9,
        title="Selected Doc",
        document_version_id="ver-1",
        source_document_id="doc-selected",
        pages=[36],
        section_path=["Specs"],
        content="Column headers: Model-101; Row headers: Repeatability; Cell value: 0.5 um",
        metadata={"chunk_type": "table_record"},
    )

    class FakeStore:
        def search_document_metadata(self, corpus_id: str, query: str, filters: dict[str, object], limit: int = 5) -> list[dict[str, object]]:
            assert query == "Model-101 z axis repeatability"
            return [
                {
                    "source_document_id": "doc-selected",
                    "score": 0.9,
                    "retrieval_stage": "metadata_dense+metadata_sparse",
                    "payload": {"title": "Selected Doc", "source_filename": "selected.pdf"},
                }
            ]

        def search_dense(self, corpus_id: str, query: str, filters: dict[str, object], limit: int = 40) -> list[SearchResult]:
            selected_filters.append(filters)
            return [result]

        def search_sparse(self, corpus_id: str, query: str, filters: dict[str, object], limit: int = 40) -> list[SearchResult]:
            selected_filters.append(filters)
            return [result]

        @staticmethod
        def fuse_rrf(result_sets: list[list[SearchResult]], *, limit: int, k: int = 60) -> list[SearchResult]:
            return QdrantStore.fuse_rrf(result_sets, limit=limit, k=k)

    monkeypatch.setattr(retriever, "QdrantStore", FakeStore)
    monkeypatch.setattr(retriever, "run_special_search", lambda *args, **kwargs: [])
    monkeypatch.setattr(retriever, "enrich_candidates_for_rerank", lambda results, *_args, **_kwargs: results)
    monkeypatch.setattr(retriever, "rerank_results", lambda results, *_args, **_kwargs: results)
    monkeypatch.setattr(retriever, "assemble_context", lambda results, **_kwargs: results)

    results = retriever.retrieve("Model-101 z axis repeatability", ["corpus-1"], {"is_active": True}, limit=5)

    assert results[0].source_document_id == "doc-selected"
    assert all(filters["source_document_id"] in (["doc-selected"], "doc-selected") for filters in selected_filters)
    assert results[0].metadata["document_selection_stage"] == "metadata_embedding"
    assert results[0].metadata["selected_document_metadata_hits"][0]["source_document_id"] == "doc-selected"


def test_product_family_structured_lookup_does_not_hard_scope_chunk_search_to_metadata_selection(monkeypatch):
    selected_filters: list[dict[str, object]] = []
    result = SearchResult(
        chunk_id="table-row",
        score=0.9,
        title="LJ-X8000 Manual",
        document_version_id="ver-1",
        source_document_id="doc-expected",
        pages=[505],
        section_path=["PLC link"],
        content="Column headers: Link unit; Row headers: SYSMAC CPM2A; Cell value: CPM1-C1F01",
        metadata={"chunk_type": "table_record", "product_family": "LJ: X8000 Series"},
    )

    class FakeStore:
        def search_document_metadata(self, corpus_id: str, query: str, filters: dict[str, object], limit: int = 5) -> list[dict[str, object]]:
            return [
                {
                    "source_document_id": "doc-wrong",
                    "score": 0.9,
                    "retrieval_stage": "metadata_dense+metadata_sparse",
                    "payload": {"title": "X8000 Brochure", "source_filename": "brochure.pdf"},
                }
            ]

        def search_dense(self, corpus_id: str, query: str, filters: dict[str, object], limit: int = 40) -> list[SearchResult]:
            selected_filters.append(filters)
            return [result] if filters == {"is_active": True, "chunk_type": ["table_record"]} else []

        def search_sparse(self, corpus_id: str, query: str, filters: dict[str, object], limit: int = 40) -> list[SearchResult]:
            selected_filters.append(filters)
            return []

        @staticmethod
        def fuse_rrf(result_sets: list[list[SearchResult]], *, limit: int, k: int = 60) -> list[SearchResult]:
            return QdrantStore.fuse_rrf(result_sets, limit=limit, k=k)

    monkeypatch.setattr(retriever, "QdrantStore", FakeStore)
    monkeypatch.setattr(retriever, "run_contextual_lexical_search", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(retriever, "enrich_candidates_for_rerank", lambda results, *_args, **_kwargs: results)
    monkeypatch.setattr(retriever, "rerank_results", lambda results, *_args, **_kwargs: results)
    monkeypatch.setattr(retriever, "assemble_context", lambda results, **_kwargs: results)

    results = retriever.retrieve(
        "What cpm1-c1f01 SYSMAC CPM2A Link unit value applies to LJ: X8000 Series?",
        ["corpus-1"],
        {"is_active": True},
        limit=5,
    )

    assert [item.chunk_id for item in results] == ["table-row"]
    assert {"is_active": True, "chunk_type": ["table_record"]} in selected_filters
    assert all(filters.get("source_document_id") != ["doc-wrong"] for filters in selected_filters)
    assert results[0].metadata["selected_document_metadata_hits"][0]["source_document_id"] == "doc-wrong"


def test_multi_identifier_structured_lookup_does_not_hard_scope_chunk_search(monkeypatch):
    selected_filters: list[dict[str, object]] = []
    first = SearchResult(
        chunk_id="first-row",
        score=0.9,
        title="IV4 Manual",
        document_version_id="ver-1",
        source_document_id="doc-first",
        pages=[12],
        section_path=["Specifications"],
        content="Column headers: Address; Row headers: IV4-G120; Cell value: 1501",
        metadata={"chunk_type": "table_record", "product_model": "IV4-G120"},
    )
    second = SearchResult(
        chunk_id="second-row",
        score=0.88,
        title="IV4 Manual",
        document_version_id="ver-2",
        source_document_id="doc-second",
        pages=[14],
        section_path=["Specifications"],
        content="Column headers: Address; Row headers: IV4-G600CA; Cell value: 1502",
        metadata={"chunk_type": "table_record", "product_model": "IV4-G600CA"},
    )

    class FakeStore:
        def search_document_metadata(self, corpus_id: str, query: str, filters: dict[str, object], limit: int = 5) -> list[dict[str, object]]:
            return [
                {
                    "source_document_id": "doc-first",
                    "score": 0.9,
                    "retrieval_stage": "metadata_dense+metadata_sparse",
                    "payload": {"title": "IV4 Manual", "source_filename": "iv4.pdf"},
                }
            ]

        def search_dense(self, corpus_id: str, query: str, filters: dict[str, object], limit: int = 40) -> list[SearchResult]:
            selected_filters.append(filters)
            return [first, second] if filters == {"is_active": True, "chunk_type": ["table_record"]} else []

        def search_sparse(self, corpus_id: str, query: str, filters: dict[str, object], limit: int = 40) -> list[SearchResult]:
            selected_filters.append(filters)
            return []

        @staticmethod
        def fuse_rrf(result_sets: list[list[SearchResult]], *, limit: int, k: int = 60) -> list[SearchResult]:
            return QdrantStore.fuse_rrf(result_sets, limit=limit, k=k)

    monkeypatch.setattr(retriever, "QdrantStore", FakeStore)
    monkeypatch.setattr(retriever, "run_contextual_lexical_search", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(retriever, "enrich_candidates_for_rerank", lambda results, *_args, **_kwargs: results)
    monkeypatch.setattr(retriever, "rerank_results", lambda results, *_args, **_kwargs: results)
    monkeypatch.setattr(retriever, "assemble_context", lambda results, **_kwargs: results)

    results = retriever.retrieve("What address values apply for IV4-G120 and IV4-G600CA?", ["corpus-1"], {"is_active": True}, limit=5)

    assert [item.chunk_id for item in results] == ["first-row", "second-row"]
    assert {"is_active": True, "chunk_type": ["table_record"]} in selected_filters
    assert all(filters.get("source_document_id") != ["doc-first"] for filters in selected_filters)


def test_retrieve_keeps_table_chunks_available_for_safety_queries_without_table_only_route(monkeypatch):
    query = "When installing the controller for LJ-X8000, what warning or caution about controller mounting should be followed?"
    base_search_filters: list[dict[str, object]] = []
    table_backed_warning = SearchResult(
        chunk_id="table-backed-warning",
        score=0.9,
        title="LJ-X8000 Manual",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[12],
        section_path=["Mounting the controller"],
        content="Warning: install the controller in the orientation listed in the mounting precautions table.",
        metadata={"chunk_type": "table_record", "safety_flag": True},
    )

    class FakeStore:
        def search_document_metadata(self, corpus_id: str, query: str, filters: dict[str, object], limit: int = 5) -> list[dict[str, object]]:
            return []

        def search_dense(self, corpus_id: str, query: str, filters: dict[str, object], limit: int = 40) -> list[SearchResult]:
            base_search_filters.append(filters)
            assert "chunk_type" not in filters
            return [table_backed_warning]

        def search_sparse(self, corpus_id: str, query: str, filters: dict[str, object], limit: int = 40) -> list[SearchResult]:
            base_search_filters.append(filters)
            assert "chunk_type" not in filters
            return []

        @staticmethod
        def fuse_rrf(result_sets: list[list[SearchResult]], *, limit: int, k: int = 60) -> list[SearchResult]:
            return QdrantStore.fuse_rrf(result_sets, limit=limit, k=k)

    monkeypatch.setattr(retriever, "QdrantStore", FakeStore)
    monkeypatch.setattr(
        retriever,
        "run_table_search",
        lambda *_args, **_kwargs: pytest.fail("safety procedure queries should not run the extra table-only route"),
    )
    monkeypatch.setattr(retriever, "run_table_lexical_search", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(retriever, "run_contextual_lexical_search", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(retriever, "run_special_search", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(retriever, "_apply_family_scoring", lambda results, *_args, **_kwargs: results)
    monkeypatch.setattr(retriever, "_annotate_completeness", lambda results: results)
    monkeypatch.setattr(retriever, "_apply_query_alignment", lambda results, *_args, **_kwargs: results)
    monkeypatch.setattr(retriever, "_select_family_candidates", lambda results, *_args, **_kwargs: results)
    monkeypatch.setattr(retriever, "enrich_candidates_for_rerank", lambda results, *_args, **_kwargs: results)
    monkeypatch.setattr(retriever, "rerank_results", lambda results, *_args, **_kwargs: results)
    monkeypatch.setattr(retriever, "assemble_context", lambda results, **_kwargs: results)

    results = retriever.retrieve(query, ["manuals_vendor_keyence"], {"is_active": True}, limit=5)

    assert [result.chunk_id for result in results] == ["table-backed-warning"]
    # Sparse retrieval may fan out across multiple lexical variants; this
    # check is about keeping all branches on the unrestricted base filters,
    # not about freezing the number of query variants.
    assert len(base_search_filters) >= 4
    assert all(filters == {"is_active": True} for filters in base_search_filters)


def test_repeatability_query_keeps_table_candidate_after_family_selection():
    analysis = analyze_query("Model-101 z axis repeatability")
    assert analysis.query_types == ["general"]
    assert analysis.preferred_chunk_types == []
    table = SearchResult(
        chunk_id="table",
        score=0.38,
        title="Spec Sheet",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[36],
        section_path=["Specifications"],
        content="Column headers: Model-101; Row headers: Repeatability > Z-axis; Cell value: 0.5 um",
        metadata={
            "chunk_type": "table_record",
            "family_bucket": "table",
            "table_column_headers": ["Model-101"],
            "table_row_headers": ["Repeatability", "Z-axis"],
        },
    )
    prose = SearchResult(
        chunk_id="prose",
        score=0.32,
        title="Spec Sheet",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[34],
        section_path=["Notes"],
        content="For Model-101 connection, measurement range changes when binning is enabled.",
        metadata={"chunk_type": "atomic_text", "family_bucket": "prose"},
    )

    selected = retriever._select_family_candidates([table, prose], analysis, limit=5)

    assert selected[0].chunk_id == "table"


def test_structured_lookup_keeps_table_candidates_when_query_also_says_how():
    analysis = analyze_query(
        "What causes Failed to back up settings to VisionDatabase. for XG-X Series, and how should it be corrected?"
    )
    assert "structured_lookup" in analysis.query_types
    assert "how_to" in analysis.query_types
    table = SearchResult(
        chunk_id="table",
        score=0.8,
        title="Manual",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[10],
        section_path=["Errors"],
        content="Error Message: Failed to back up settings to VisionDatabase.; Cause: FTP output failed.; Corrective Action: Check disk space.",
        metadata={"chunk_type": "table_record", "family_bucket": "table"},
    )
    context = SearchResult(
        chunk_id="context",
        score=0.9,
        title="Manual",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[9],
        section_path=["Saving"],
        content="Use this screen to back up settings.",
        metadata={"chunk_type": "section_window", "family_bucket": "context"},
    )

    selected = retriever._select_family_candidates([context, table], analysis, limit=5)

    assert any(result.chunk_id == "table" for result in selected)
    assert selected[0].chunk_id == "table"


def test_safety_queries_keep_warning_records_as_primary_family():
    analysis = analyze_query(
        "What warning or caution about Warning status can be cleared with a warning clear request. "
        "for IV4-G120 applies when obtaining the master number?"
    )
    warning = SearchResult(
        chunk_id="warning",
        score=0.62,
        title="Manual",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[10],
        section_path=["Warnings"],
        content="Warning: Warning status can be cleared with a warning clear request.",
        metadata={"chunk_type": "warning_record", "family_bucket": "safety"},
    )
    action = SearchResult(
        chunk_id="action",
        score=0.9,
        title="Manual",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[11],
        section_path=["Status"],
        content="When obtaining the master number, set [Total status condition] as shown below.",
        metadata={"chunk_type": "atomic_text", "family_bucket": "prose"},
    )

    selected = retriever._select_family_candidates([action, warning], analysis, limit=5)

    assert selected[0].chunk_id == "warning"
    assert any(result.chunk_id == "action" for result in selected)


def test_safety_warning_phrase_alignment_boosts_exact_warning_record():
    analysis = analyze_query(
        "What warning or caution about Warning status can be cleared with a warning clear request. "
        "for IV4-G120 applies when obtaining the master number?"
    )
    warning = SearchResult(
        chunk_id="warning",
        score=0.4,
        title="Manual",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[10],
        section_path=["Warnings"],
        content="Warning: Warning status can be cleared with a warning clear request.",
        metadata={"chunk_type": "warning_record"},
    )
    generic = SearchResult(
        chunk_id="generic",
        score=0.4,
        title="Manual",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[10],
        section_path=["Warnings"],
        content="Warning: Check the controller status before clearing errors.",
        metadata={"chunk_type": "warning_record"},
    )

    rescored = retriever._apply_query_alignment([generic, warning], analysis, stage="query_aligned")

    assert rescored[0].chunk_id == "warning"
    assert rescored[0].score > rescored[1].score


def test_table_lexical_search_scores_structured_troubleshooting_row_groups(monkeypatch):
    captured: dict[str, object] = {}

    def fake_fetch_all(query: str, params: tuple[object, ...]) -> list[dict[str, object]]:
        captured["query"] = query
        captured["params"] = params
        return [
            {
                "id": "cell-1",
                "document_version_id": "ver-1",
                "source_document_id": "doc-1",
                "title": "Manual",
                "section_path_text": "A-1",
                "page_from": 12,
                "page_to": 12,
                "content": "Column headers: Error Message; Cell value: Failed to back up settings to VisionDatabase.",
                "metadata_json": {
                    "corpus_id": "corpus-1",
                    "chunk_type": "table_record",
                    "table_cell": True,
                    "product_family": "XG-X Series",
                    "section_path": ["A-1"],
                },
                "priority_score": 0.0,
            },
            {
                "id": "row-group-1",
                "document_version_id": "ver-1",
                "source_document_id": "doc-1",
                "title": "Manual",
                "section_path_text": "A-1",
                "page_from": 12,
                "page_to": 12,
                "content": (
                    "Error Message: Failed to back up settings to VisionDatabase.; "
                    "Cause: Failed to output the backup settings file to the VisionDatabase destination device.; "
                    "Corrective Action: Check the available disk space and connection condition."
                ),
                "metadata_json": {
                    "corpus_id": "corpus-1",
                    "chunk_type": "table_record",
                    "table_row_group": True,
                    "product_family": "XG-X Series",
                    "section_path": ["A-1"],
                },
                "priority_score": 0.0,
            },
        ]

    monkeypatch.setattr(retriever, "fetch_all", fake_fetch_all)

    analysis = analyze_query(
        "What causes Failed to back up settings to VisionDatabase. for XG-X Series, and how should it be corrected?"
    )
    results = retriever.run_table_lexical_search(
        analysis.raw_query,
        ["corpus-1"],
        {"source_document_id": ["doc-1"]},
        analysis,
        limit=2,
    )

    assert results[0].chunk_id == "row-group-1"
    assert results[0].metadata["table_row_group"] is True
    assert results[0].section_path == ["A-1"]
    assert "source_document_id = any" in str(captured["query"])
    assert "metadata_search_compact ilike" in str(captured["query"])
    assert "regexp_replace" not in str(captured["query"])
    assert "priority_score desc, id" in str(captured["query"])
    assert captured["params"][0] == ["corpus-1"]
    assert captured["params"][1] == ["doc-1"]


def test_table_lexical_terms_include_comparison_short_codes():
    analysis = analyze_query(
        "For LJ-S8000 and LJ-X8000, compare the measured-data format for the ERRC error code "
        "with the T1 Angle 1 MS/AB value."
    )

    terms = retriever._lexical_table_terms(analysis.raw_query, analysis)

    assert {"ljs8000", "ljx8000", "errc", "t1", "msab"}.issubset(set(terms))


def test_troubleshooting_anchor_keeps_full_symptom_when_it_contains_quoted_setting():
    query = (
        'What causes Calibration data generated under different conditions from the "Axes Configuration" '
        'of the stage setting. This calibration data cannot be edited for XG-X Series, and how should it be corrected?'
    )

    assert retriever._troubleshooting_query_anchor(query) == (
        'Calibration data generated under different conditions from the "Axes Configuration" '
        "of the stage setting. This calibration data cannot be edited"
    )


def test_troubleshooting_anchor_extracts_alarm_reported_in_quotes():
    query = 'When Model-1 reports "The output buffer is full", what should I do?'

    assert retriever._troubleshooting_query_anchor(query) == "The output buffer is full"


def test_troubleshooting_anchor_and_table_terms_keep_short_display_code():
    query = "How do I fix the uuu error on the W500?"
    analysis = analyze_query(query)

    assert retriever._troubleshooting_query_anchor(query) == "uuu"
    assert "uuu" in retriever._lexical_table_terms(query, analysis)


def test_short_troubleshooting_code_promotes_requested_model_solution():
    query = "How do I fix the uuu error on the W500?"
    analysis = analyze_query(query)
    wrong_model = SearchResult(
        chunk_id="wrong",
        score=0.7,
        title="Wrong model",
        document_version_id="ver-wrong",
        source_document_id="doc-wrong",
        pages=[1],
        section_path=["Troubleshooting"],
        content="Column headers: Solution; Row headers: uuu; Cell value: Change the LR-ZH500 setting.",
        metadata={
            "chunk_type": "table_record",
            "product_model": "LR-ZH500C3P",
            "table_column_headers": ["Solution"],
            "table_row_headers": ["uuu"],
        },
    )
    correct_model = SearchResult(
        chunk_id="correct",
        score=0.6,
        title="W500",
        document_version_id="ver-correct",
        source_document_id="doc-correct",
        pages=[4],
        section_path=["Troubleshooting"],
        content="Column headers: Solution; Row headers: uuu; Cell value: Adjust the sensor installation angle.",
        metadata={
            "chunk_type": "table_record",
            "product_model": "W500",
            "product_models": ["W500"],
            "table_column_headers": ["Solution"],
            "table_row_headers": ["uuu"],
        },
    )

    promoted = retriever._promote_troubleshooting_table_candidates(
        [],
        [wrong_model, correct_model],
        analysis,
    )

    assert [result.chunk_id for result in promoted] == ["correct"]


def test_symbol_font_display_code_promotes_exact_cause_cell():
    query = "What causes the ErH error on the LR-W70(C) Edition sensor?"
    analysis = analyze_query(query)
    assert retriever._troubleshooting_query_anchor(query) == "ErH"
    cause = SearchResult(
        chunk_id="erh-cause",
        score=0.6,
        title="LR-W70(C) Manual",
        document_version_id="ver-correct",
        source_document_id="doc-correct",
        pages=[12],
        section_path=["Troubleshooting"],
        content=(
            "Column headers: Cause; Row headers: \uf045\uf072\uf048; Cell value: "
            "The sensor cable is broken, or the sensor is disconnected."
        ),
        metadata={
            "chunk_type": "table_record",
            "product_model": "LR-W70(C) Edition",
            "product_models": ["LR-W70(C) Edition"],
            "table_column_headers": ["Cause"],
            "table_row_headers": ["\uf045\uf072\uf048"],
        },
    )

    promoted = retriever._promote_troubleshooting_table_candidates([], [cause], analysis)

    assert [result.chunk_id for result in promoted] == ["erh-cause"]


def test_symbol_font_troubleshooting_lookup_loads_exact_routed_row(monkeypatch):
    query = "What causes the ErH error on the LR-W70(C) Edition sensor?"
    analysis = analyze_query(query)
    captured: dict[str, object] = {}

    def fake_fetch_all(_query, params):
        captured["params"] = params
        return [
            {
                "id": "erh-cause",
                "document_version_id": "ver-correct",
                "source_document_id": "doc-correct",
                "title": "LR-W70(C) Manual",
                "section_path_text": "Troubleshooting",
                "page_from": 12,
                "page_to": 12,
                "content": (
                    "Column headers: Cause; Row headers: \uf045\uf072\uf048; Cell value: "
                    "The sensor cable is broken, or the sensor is disconnected."
                ),
                "metadata_json": {
                    "table_column_headers": ["Cause"],
                    "table_row_headers": ["\uf045\uf072\uf048"],
                    "product_model": "LR-W70(C) Edition",
                },
                "priority_score": 20.0,
            }
        ]

    monkeypatch.setattr(retriever, "fetch_all", fake_fetch_all)
    results = retriever._symbol_font_troubleshooting_table_results(
        [{"source_document_id": "doc-correct"}],
        analysis,
    )

    assert captured["params"] == (["doc-correct"], "%\uf045\uf072\uf048%")
    assert [result.chunk_id for result in results] == ["erh-cause"]
    assert results[0].metadata["retrieval_stage"] == "symbol_font_troubleshooting_exact"


def test_comparison_table_content_terms_include_failure_and_plural_variants():
    analysis = analyze_query("Compare IV-HG500CA memory read errors with XG-X unsupported SD card access failure.")
    terms = retriever._lexical_table_terms(analysis.raw_query, analysis)
    content_terms = retriever._comparison_table_content_terms(terms)

    assert "error" in content_terms
    assert "failed" in content_terms


def test_comparison_configuration_queries_keep_table_family_allowed():
    analysis = analyze_query(
        "For CV-X482 and LJ-X8000, compare what the Condition list and Standard Angle settings control."
    )

    assert "comparison" in analysis.query_types
    assert "configuration" in analysis.query_types
    assert retriever._preferred_family_order(analysis)[:2] == ["spec", "table"]
    assert "table" in retriever._allowed_families(analysis)
    assert retriever._comparison_setting_phrases(analysis.raw_query) == ["condition list", "standard angle"]


def test_comparison_table_lexical_prefilter_includes_symbol_terms(monkeypatch):
    captured: dict[str, object] = {}

    def fake_fetch_all(query: str, params: tuple[object, ...]) -> list[dict[str, object]]:
        captured["query"] = query
        captured["params"] = params
        return []

    monkeypatch.setattr(retriever, "fetch_all", fake_fetch_all)
    analysis = analyze_query(
        "For LJ-X8000 and LJ-S8000 measurement outputs, compare what PMSR DC2LAR and RTO2L represent."
    )

    results = retriever.run_table_lexical_search(analysis.raw_query, ["corpus-1"], {}, analysis)

    assert results == []
    assert "%rto2l%" in captured["params"]
    assert "%dc2lar%" in captured["params"]


def test_comparison_table_lexical_preserves_candidate_per_explicit_product(monkeypatch):
    def fake_fetch_all(_query: str, _params: tuple[object, ...]) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for index in range(3):
            rows.append(
                {
                    "id": f"cv-{index}",
                    "document_version_id": "ver-cv",
                    "source_document_id": "doc-cv",
                    "title": "CV Manual",
                    "section_path_text": "A",
                    "page_from": 1,
                    "page_to": 1,
                    "content": "Corrective action: edge detection point halfway through the region. Increase the Max. Segments.",
                    "metadata_json": {
                        "chunk_type": "table_record",
                        "table_column_headers": ["Corrective action"],
                        "product_model": "CV-X482",
                        "product_family": "CV-X Series",
                    },
                    "priority_score": 0.0,
                }
            )
        rows.append(
            {
                "id": "xgx",
                "document_version_id": "ver-xgx",
                "source_document_id": "doc-xgx",
                "title": "XG-X Manual",
                "section_path_text": "B",
                "page_from": 2,
                "page_to": 2,
                "content": "Corrective Action: KEYENCE does not guarantee operation with commercially available SD cards.",
                "metadata_json": {
                    "chunk_type": "table_record",
                    "table_column_headers": ["Corrective Action"],
                    "product_family": "XG-X Series",
                },
                "priority_score": 0.0,
            }
        )
        return rows

    monkeypatch.setattr(retriever, "fetch_all", fake_fetch_all)
    analysis = analyze_query(
        "Compare the XG-X corrective action for an unsupported SD card access failure "
        "with the CV-X482 corrective action when an edge detection point stops halfway through the region."
    )

    results = retriever.run_table_lexical_search(analysis.raw_query, ["corpus-1"], {}, analysis, limit=2)

    assert {result.chunk_id for result in results} == {"xgx", "cv-0"}


def test_comparison_table_score_prefers_exact_symbol_row_header():
    analysis = analyze_query(
        "For LJ-X8000 and LJ-S8000 measurement outputs, compare what PMSR DC2LAR and RTO2L represent."
    )
    terms = retriever._lexical_table_terms(analysis.raw_query, analysis)
    precise_cell = {
        "content": "Column headers: Description of measurement item selection; Row headers: RTO2L; Cell value: Equivalent Oval Aspect Ratio Min.",
        "metadata_json": {
            "chunk_type": "table_record",
            "table_column_headers": ["Description of measurement item selection"],
            "table_row_headers": ["RTO2L"],
            "product_family": "LJ-S8000 Series",
        },
        "priority_score": 13.0,
    }
    broad_group = {
        "content": "RTO2H | Equivalent Oval Aspect Ratio. RTO2L | Max. Equivalent Oval Aspect Ratio Min.",
        "metadata_json": {
            "chunk_type": "table_record",
            "product_family": "LJ: X8000 Series",
            "product_models": ["LJ-X8000"],
        },
        "priority_score": 10.0,
    }

    assert retriever._table_lexical_score(precise_cell, terms) > retriever._table_lexical_score(broad_group, terms)


def test_comparison_table_score_prefers_issue_specific_row_header():
    analysis = analyze_query(
        "Compare the XG-X corrective action for an unsupported SD card access failure "
        "with the CV-X482 corrective action when an edge detection point stops halfway through the region."
    )
    terms = retriever._lexical_table_terms(analysis.raw_query, analysis)
    precise_cell = {
        "content": (
            "Column headers: Corrective Action; Row headers: Failed to access SD Card 1. > "
            "An unsupported SD card is being used.; Cell value: KEYENCE does not guarantee operation "
            "with commercially available SD cards."
        ),
        "metadata_json": {
            "chunk_type": "table_record",
            "table_column_headers": ["Corrective Action"],
            "table_row_headers": ["Failed to access SD Card 1.", "An unsupported SD card is being used."],
            "product_family": "XG-X Series",
        },
        "priority_score": 13.0,
    }
    broad_sibling_group = {
        "content": (
            "Error Message: SD Card 1 is write-protected.; Corrective Action: Disable the write-protection switch. "
            "An unsupported SD card is being used. KEYENCE does not guarantee operation with commercially available SD cards."
        ),
        "metadata_json": {
            "chunk_type": "table_record",
            "product_family": "XG-X Series",
        },
        "priority_score": 10.0,
    }

    assert retriever._table_lexical_score(precise_cell, terms) > retriever._table_lexical_score(broad_sibling_group, terms)


def test_comparison_identifier_context_rejects_partial_sibling_condition():
    analysis = analyze_query(
        "Compare the corrective action for unstable gray-binary inspection on CV-X482 "
        "with the XG-X guidance for an unsupported SD card access failure."
    )
    context_terms = retriever._identifier_context_terms(analysis.raw_query, "CV-X482")
    wrong_sibling = SearchResult(
        chunk_id="wrong-sibling",
        score=0.9,
        title="CV-X Manual",
        document_version_id="v1",
        source_document_id="doc-cv",
        pages=[318],
        section_path=["Troubleshooting"],
        content=(
            "Status: The detection is unstable when Mode of Extract Colors is Gray.; "
            "Corrective action: Select Color to Grayscale in Mode of Extract Colors."
        ),
        metadata={
            "chunk_type": "table_record",
            "table_column_headers": ["Corrective action"],
            "product_model": "CV-X482",
            "product_family": "CV-X Series",
        },
    )
    precise_row = SearchResult(
        chunk_id="precise-row",
        score=0.8,
        title="CV-X Manual",
        document_version_id="v1",
        source_document_id="doc-cv",
        pages=[507],
        section_path=["Troubleshooting"],
        content=(
            "Column headers: Corrective action; Row headers: Inspection is not stable in gray binary.; "
            "Cell value: Select Color to Binary in Extract Colors and extract the desired colors."
        ),
        metadata={
            "chunk_type": "table_record",
            "table_column_headers": ["Corrective action"],
            "table_row_headers": ["Inspection is not stable in gray binary."],
            "product_model": "CV-X482",
            "product_family": "CV-X Series",
        },
    )

    assert {"gray", "binary", "inspection"}.issubset(context_terms)
    assert not retriever._comparison_result_satisfies_identifier_context(
        wrong_sibling,
        context_terms,
        {"correctiveaction", "remedy"},
    )
    assert retriever._comparison_result_satisfies_identifier_context(
        precise_row,
        context_terms,
        {"correctiveaction", "remedy"},
    )


def test_table_score_prefers_listed_value_exact_table_path():
    analysis = analyze_query(
        "What value is listed for LumiTrax Capture Settings Track Moving Object: "
        "Pattern Region: Height Number Format?"
    )
    terms = retriever._lexical_table_terms(analysis.raw_query, analysis)
    prompt_phrase = retriever._structured_prompt_phrase(analysis.raw_query)
    precise_cell = {
        "content": (
            "LumiTrax Capture Settings > Track Moving Object > Pattern Region: Height; "
            "Column headers: Number Format > Decimal Digits; Cell value: 0."
        ),
        "metadata_json": {
            "chunk_type": "table_record",
            "table_column_headers": ["Number Format", "Decimal Digits"],
            "table_row_headers": ["LumiTrax Capture Settings", "Track Moving Object", "Pattern Region: Height"],
            "table_cell": True,
        },
        "priority_score": 13.0,
    }
    sibling_cell = {
        "content": (
            "LumiTrax Capture Settings > Track Moving Object > Search Region: Height; "
            "Column headers: Number Format > Decimal Digits; Cell value: 0."
        ),
        "metadata_json": {
            "chunk_type": "table_record",
            "table_column_headers": ["Number Format", "Decimal Digits"],
            "table_row_headers": ["LumiTrax Capture Settings", "Track Moving Object", "Search Region: Height"],
            "table_cell": True,
        },
        "priority_score": 13.0,
    }

    assert terms
    assert prompt_phrase
    assert retriever._table_lexical_score(precise_cell, terms, prompt_phrase) > retriever._table_lexical_score(
        sibling_cell,
        terms,
        prompt_phrase,
    )


def test_structured_table_promotion_preserves_top_lexical_cell_after_rerank():
    analysis = analyze_query(
        "What value is listed for LumiTrax Capture Settings Track Moving Object: "
        "Pattern Region: Height Number Format?"
    )
    reranked = [
        SearchResult(
            chunk_id="wrong-cell",
            score=0.9,
            title="Manual",
            document_version_id="ver-1",
            source_document_id="doc-1",
            pages=[1535],
            section_path=["15-46"],
            content="Search Region: Height referenceable value.",
            metadata={
                "chunk_type": "table_record",
                "table_cell": True,
                "table_column_headers": ["Number Format", "Referenceable"],
                "table_row_headers": ["Search Region: Height"],
            },
        )
    ]
    lexical = [
        SearchResult(
            chunk_id="expected-cell",
            score=3.34,
            title="Manual",
            document_version_id="ver-1",
            source_document_id="doc-1",
            pages=[1535],
            section_path=["15-46"],
            content="Pattern Region: Height decimal digits value.",
            metadata={
                "chunk_type": "table_record",
                "table_cell": True,
                "table_column_headers": ["Number Format", "Decimal Digits"],
                "table_row_headers": ["Pattern Region: Height"],
            },
        )
    ]

    promoted = retriever._promote_structured_table_candidates(reranked, lexical, analysis, limit=12)

    assert promoted[0].chunk_id == "expected-cell"
    assert promoted[0].metadata["retrieval_stage"] == "structured_table_promoted"
    assert promoted[1].chunk_id == "wrong-cell"


def test_troubleshooting_table_promotion_restores_matching_cause_and_action_after_rerank():
    query = (
        "What causes Image Stitching unit is not available when using the Height Image, "
        "and how should it be corrected?"
    )
    analysis = analyze_query(query)
    reranked = [
        SearchResult(
            chunk_id="generic-height-section",
            score=0.9,
            title="Manual",
            document_version_id="ver-1",
            source_document_id="doc-1",
            pages=[8],
            section_path=["Height Image"],
            content="General Height Image setup instructions.",
            metadata={"chunk_type": "section_window"},
        )
    ]
    lexical = [
        SearchResult(
            chunk_id="cause-cell",
            score=0.8,
            title="Manual",
            document_version_id="ver-1",
            source_document_id="doc-1",
            pages=[10],
            section_path=["Troubleshooting"],
            content=(
                "Column headers: Cause; Row headers: Image Stitching unit is not available when using the Height Image.; "
                "Cell value: A multi-camera image variable was selected in 3D Capture Mode."
            ),
            metadata={"chunk_type": "table_record", "table_column_headers": ["Cause"]},
        ),
        SearchResult(
            chunk_id="action-cell",
            score=0.7,
            title="Manual",
            document_version_id="ver-1",
            source_document_id="doc-1",
            pages=[10],
            section_path=["Troubleshooting"],
            content=(
                "Column headers: Corrective Action; Row headers: Image Stitching unit is not available when using the Height Image.; "
                "Cell value: Use an image variable that is not the multi-camera type."
            ),
            metadata={"chunk_type": "table_record", "table_column_headers": ["Corrective Action"]},
        ),
    ]

    promoted = retriever._promote_troubleshooting_table_candidates(reranked, lexical, analysis, limit=12)

    assert [result.chunk_id for result in promoted[:2]] == ["cause-cell", "action-cell"]
    assert all(result.metadata["retrieval_stage"] == "troubleshooting_table_promoted" for result in promoted[:2])


def test_troubleshooting_table_siblings_restore_dropped_action_cell(monkeypatch):
    analysis = analyze_query("What causes the encoder error, and how should it be corrected?")
    cause = SearchResult(
        chunk_id="cause-cell",
        score=0.9,
        title="Manual",
        document_version_id="ver-1",
        source_document_id="doc-1",
        pages=[10],
        section_path=["Troubleshooting"],
        content="Column headers: Cause; Row headers: Encoder error; Cell value: The encoder is disconnected.",
        metadata={"chunk_type": "table_record", "table_row": 7},
    )
    monkeypatch.setattr(
        retriever,
        "fetch_all",
        lambda *_args, **_kwargs: [
            {
                "id": "action-cell",
                "document_version_id": "ver-1",
                "source_document_id": "doc-1",
                "title": "Manual",
                "section_path_text": "Troubleshooting",
                "page_from": 10,
                "page_to": 10,
                "content": "Column headers: Corrective Action; Row headers: Encoder error; Cell value: Connect the encoder.",
                "metadata_json": {"chunk_type": "table_record", "table_row": 7},
                "priority_score": 0.7,
            }
        ],
    )

    siblings = retriever._troubleshooting_table_siblings([cause], analysis)

    assert [item.chunk_id for item in siblings] == ["action-cell"]
    assert siblings[0].metadata["retrieval_stage"] == "troubleshooting_table_sibling"


def test_comparison_table_lexical_adds_bounded_row_key_supplement(monkeypatch):
    calls: list[tuple[str, tuple[object, ...]]] = []

    def fake_fetch_all(query: str, params: tuple[object, ...]) -> list[dict[str, object]]:
        calls.append((query, params))
        if len(calls) == 1:
            return []
        return [
            {
                "id": "rto2l",
                "document_version_id": "ver-s",
                "source_document_id": "doc-s",
                "title": "LJ-S8000 Manual",
                "section_path_text": "A",
                "page_from": 45,
                "page_to": 45,
                "content": (
                    "Column headers: Description of measurement item selection; Row headers: RTO2L; "
                    "Cell value: Equivalent Oval Aspect Ratio Min."
                ),
                "metadata_json": {
                    "chunk_type": "table_record",
                    "table_column_headers": ["Description of measurement item selection"],
                    "table_row_headers": ["RTO2L"],
                    "product_family": "LJ-S8000 Series",
                },
                "priority_score": 13.0,
            }
        ]

    monkeypatch.setattr(retriever, "fetch_all", fake_fetch_all)
    analysis = analyze_query(
        "For LJ-X8000 and LJ-S8000 measurement outputs, compare what PMSR DC2LAR and RTO2L represent."
    )

    results = retriever.run_table_lexical_search(analysis.raw_query, ["corpus-1"], {}, analysis, limit=5)

    assert [result.chunk_id for result in results] == ["rto2l"]
    assert len(calls) == 2
    assert "metadata_search_compact ilike" in calls[1][0]
    assert "regexp_replace" not in calls[1][0]
    assert "%rto2l%" in calls[1][1]
    assert "%ljs8000%" in calls[1][1]


def test_comparison_table_promotion_adds_named_product_table_cell():
    analysis = analyze_query(
        "For LJ-S8000 and LJ-X8000, compare the measured-data format for the ERRC error code "
        "with the T1 Angle 1 MS/AB value."
    )
    reranked = [
        SearchResult(
            chunk_id="s8000-result",
            score=3.0,
            title="Manual",
            document_version_id="ver-s",
            source_document_id="doc-s",
            pages=[10],
            section_path=["A"],
            content="Column headers: Form of measured data; Row headers: ERRC; Cell value: Integer 7 digits.",
            metadata={
                "chunk_type": "table_record",
                "table_column_headers": ["Form of measured data"],
                "product_family": "LJ-S8000 Series",
            },
        )
    ]
    supplemental = [
        SearchResult(
            chunk_id="x8000-result",
            score=1.5,
            title="Manual",
            document_version_id="ver-x",
            source_document_id="doc-x",
            pages=[20],
            section_path=["A"],
            content="Column headers: Form of measured data; Row headers: T1 > Angle 1 > MS,AB; Cell value: Sign, Integer 3 digits, 3 digits after the decimal point.",
            metadata={
                "chunk_type": "table_record",
                "table_column_headers": ["Form of measured data"],
                "product_family": "LJ: X8000 Series",
                "product_models": ["LJ-X8000"],
            },
        )
    ]

    promoted = retriever._promote_comparison_table_candidates(reranked, supplemental, analysis, limit=5)

    assert promoted[0].chunk_id == "x8000-result"
    assert promoted[0].metadata["retrieval_stage"] == "comparison_table_promoted"
    assert promoted[1].chunk_id == "s8000-result"


def test_comparison_table_promotion_requires_requested_row_code_for_product():
    analysis = analyze_query(
        "For LJ-X8000 and LJ-S8000 measurement outputs, compare what PMSR DC2LAR and RTO2L represent."
    )
    reranked = [
        SearchResult(
            chunk_id="x8000-pmsr",
            score=4.0,
            title="LJ-X8000 Manual",
            document_version_id="ver-x",
            source_document_id="doc-x",
            pages=[725],
            section_path=["A"],
            content=(
                "Column headers: Description of measurement item selection; Row headers: PMSR[].DC2LAR[]; "
                "Cell value: (Condition 2) Cross-sectionArea Surrounded by a Straight Line."
            ),
            metadata={
                "chunk_type": "table_record",
                "table_column_headers": ["Description of measurement item selection"],
                "table_row_headers": ["PMSR[].DC2LAR[]"],
                "product_family": "LJ: X8000 Series",
                "product_models": ["LJ-X8000"],
            },
        ),
        SearchResult(
            chunk_id="s8000-generic",
            score=3.5,
            title="LJ-S8000 Manual",
            document_version_id="ver-s",
            source_document_id="doc-s",
            pages=[10],
            section_path=["A"],
            content="Column headers: Position; Cell value: Select a method for specifying the measurement range.",
            metadata={
                "chunk_type": "table_record",
                "table_column_headers": ["Position"],
                "product_family": "LJ-S8000 Series",
            },
        ),
    ]
    supplemental = [
        SearchResult(
            chunk_id="s8000-rto2l",
            score=2.0,
            title="LJ-S8000 Manual",
            document_version_id="ver-s",
            source_document_id="doc-s",
            pages=[45],
            section_path=["A"],
            content=(
                "Column headers: Description of measurement item selection; Row headers: RTO2L; "
                "Cell value: Equivalent Oval Aspect Ratio Min."
            ),
            metadata={
                "chunk_type": "table_record",
                "table_column_headers": ["Description of measurement item selection"],
                "table_row_headers": ["RTO2L"],
                "product_family": "LJ-S8000 Series",
            },
        )
    ]

    promoted = retriever._promote_comparison_table_candidates(reranked, supplemental, analysis, limit=5)

    assert promoted[0].chunk_id == "s8000-rto2l"
    assert promoted[0].metadata["retrieval_stage"] == "comparison_table_promoted"
    assert promoted[1].chunk_id == "x8000-pmsr"
    assert promoted[2].chunk_id == "s8000-generic"


def test_comparison_table_promotion_does_not_treat_compatible_device_as_document_side():
    analysis = analyze_query(
        "For the controller, what enclosure rating is listed for MOD1-A manual, "
        "and what shock-resistance value is listed for MOD2-B documentation?"
    )
    reranked = [
        SearchResult(
            chunk_id="mod-a-enclosure",
            score=4.0,
            title="MOD1-A Manual",
            document_version_id="ver-a",
            source_document_id="doc-a",
            pages=[10],
            section_path=["Specs"],
            content="Column headers: Controller; Row headers: Enclosure rating; Cell value: IP67.",
            metadata={
                "chunk_type": "table_record",
                "table_column_headers": ["Controller"],
                "product_model": "MOD1-A",
                "devices": ["MOD1-A", "MOD2-B"],
            },
        )
    ]
    supplemental = [
        SearchResult(
            chunk_id="mod-b-shock",
            score=1.5,
            title="MOD2-B Manual",
            document_version_id="ver-b",
            source_document_id="doc-b",
            pages=[20],
            section_path=["Specs"],
            content=(
                "Column headers: Controller; Row headers: Shock resistance; "
                "Cell value: 500 m/s2, 6 directions, 3 times each."
            ),
            metadata={
                "chunk_type": "table_record",
                "table_column_headers": ["Controller"],
                "product_model": "MOD2-B",
            },
        )
    ]

    promoted = retriever._promote_comparison_table_candidates(reranked, supplemental, analysis, limit=5)

    assert [result.chunk_id for result in promoted[:2]] == ["mod-b-shock", "mod-a-enclosure"]
    assert promoted[0].metadata["retrieval_stage"] == "comparison_table_promoted"


def test_comparison_table_promotion_replaces_same_product_wrong_field():
    analysis = analyze_query(
        "For the controller, what enclosure rating is listed for MOD1-A manual, "
        "and what shock-resistance value is listed for MOD2-B documentation?"
    )
    reranked = [
        SearchResult(
            chunk_id="mod-a-enclosure",
            score=4.0,
            title="MOD1-A Manual",
            document_version_id="ver-a",
            source_document_id="doc-a",
            pages=[10],
            section_path=["Specs"],
            content="Column headers: Controller; Row headers: Enclosure rating; Cell value: IP67.",
            metadata={
                "chunk_type": "table_record",
                "table_column_headers": ["Controller"],
                "table_row_headers": ["Enclosure rating"],
                "product_model": "MOD1-A",
            },
        ),
        SearchResult(
            chunk_id="mod-b-enclosure",
            score=3.8,
            title="MOD2-B Manual",
            document_version_id="ver-b",
            source_document_id="doc-b",
            pages=[20],
            section_path=["Specs"],
            content="Column headers: Controller; Row headers: Enclosure rating; Cell value: IP40.",
            metadata={
                "chunk_type": "table_record",
                "table_column_headers": ["Controller"],
                "table_row_headers": ["Enclosure rating"],
                "product_model": "MOD2-B",
            },
        ),
    ]
    supplemental = [
        SearchResult(
            chunk_id="mod-b-shock",
            score=1.5,
            title="MOD2-B Manual",
            document_version_id="ver-b",
            source_document_id="doc-b",
            pages=[20],
            section_path=["Specs"],
            content=(
                "Column headers: Controller; Row headers: Shock resistance; "
                "Cell value: 500 m/s2, 6 directions, 3 times each."
            ),
            metadata={
                "chunk_type": "table_record",
                "table_column_headers": ["Controller"],
                "table_row_headers": ["Shock resistance"],
                "product_model": "MOD2-B",
            },
        )
    ]

    promoted = retriever._promote_comparison_table_candidates(reranked, supplemental, analysis, limit=5)

    assert promoted[0].chunk_id == "mod-b-shock"
    assert promoted[0].metadata["retrieval_stage"] == "comparison_table_promoted"
    assert promoted[1].chunk_id == "mod-a-enclosure"
    assert promoted[2].chunk_id == "mod-b-enclosure"


def test_comparison_table_promotion_replaces_same_product_wrong_requested_field():
    analysis = analyze_query(
        "Compare the cause for MOD1-A error 20503 with the MOD2-B cause for an advanced-program "
        "switching error at startup."
    )
    reranked = [
        SearchResult(
            chunk_id="mod-a-cause",
            score=4.0,
            title="MOD1-A Manual",
            document_version_id="ver-a",
            source_document_id="doc-a",
            pages=[10],
            section_path=["Errors"],
            content="Column headers: Cause; Row headers: 20503; Cell value: The pattern data file format is invalid.",
            metadata={
                "chunk_type": "table_record",
                "table_column_headers": ["Cause"],
                "table_row_headers": ["20503"],
                "product_model": "MOD1-A",
            },
        ),
        SearchResult(
            chunk_id="mod-b-remedy",
            score=3.8,
            title="MOD2-B Manual",
            document_version_id="ver-b",
            source_document_id="doc-b",
            pages=[20],
            section_path=["Errors"],
            content=(
                "Column headers: Remedy; Row headers: advanced program switching error at startup; "
                "Cell value: Clear the error and select a valid program."
            ),
            metadata={
                "chunk_type": "table_record",
                "table_column_headers": ["Remedy"],
                "table_row_headers": ["advanced program switching error at startup"],
                "product_model": "MOD2-B",
            },
        ),
    ]
    supplemental = [
        SearchResult(
            chunk_id="mod-b-cause",
            score=1.5,
            title="MOD2-B Manual",
            document_version_id="ver-b",
            source_document_id="doc-b",
            pages=[20],
            section_path=["Errors"],
            content=(
                "Column headers: Cause; Row headers: advanced program switching error at startup; "
                "Cell value: An error occurred in switching the advanced program at startup."
            ),
            metadata={
                "chunk_type": "table_record",
                "table_column_headers": ["Cause"],
                "table_row_headers": ["advanced program switching error at startup"],
                "product_model": "MOD2-B",
            },
        )
    ]

    promoted = retriever._promote_comparison_table_candidates(reranked, supplemental, analysis, limit=5)

    assert promoted[0].chunk_id == "mod-b-cause"
    assert promoted[0].metadata["retrieval_stage"] == "comparison_table_promoted"
    assert promoted[1].chunk_id == "mod-a-cause"
    assert promoted[2].chunk_id == "mod-b-remedy"


def test_comparison_table_promotion_replaces_same_product_wrong_setting():
    analysis = analyze_query("For MOD1-A and MOD2-B, compare what the Condition list and Standard Angle settings control.")
    reranked = [
        SearchResult(
            chunk_id="mod-a-angle-range",
            score=4.0,
            title="MOD1-A Manual",
            document_version_id="ver-a",
            source_document_id="doc-a",
            pages=[10],
            section_path=["Settings"],
            content="Setting item: Angle range; Settings: Specifies the allowed angle range.",
            metadata={
                "chunk_type": "table_record",
                "table_key_value": True,
                "product_model": "MOD1-A",
            },
        ),
        SearchResult(
            chunk_id="mod-b-label-order",
            score=3.8,
            title="MOD2-B Manual",
            document_version_id="ver-b",
            source_document_id="doc-b",
            pages=[20],
            section_path=["Settings"],
            content="Setting item: Label Order; Settings: Specifies sorting order.",
            metadata={
                "chunk_type": "table_record",
                "table_key_value": True,
                "product_model": "MOD2-B",
            },
        ),
    ]
    supplemental = [
        SearchResult(
            chunk_id="mod-a-condition-list",
            score=1.5,
            title="MOD1-A Manual",
            document_version_id="ver-a",
            source_document_id="doc-a",
            pages=[11],
            section_path=["Settings"],
            content="Setting item: Condition list; Settings: A maximum of 16 reference conditions can be set.",
            metadata={
                "chunk_type": "table_record",
                "table_key_value": True,
                "product_model": "MOD1-A",
            },
        ),
        SearchResult(
            chunk_id="mod-b-standard-angle",
            score=1.4,
            title="MOD2-B Manual",
            document_version_id="ver-b",
            source_document_id="doc-b",
            pages=[21],
            section_path=["Settings"],
            content='Setting item: Standard Angle; Settings: Specifies the start angle for numbering when label order is "clockwise".',
            metadata={
                "chunk_type": "table_record",
                "table_key_value": True,
                "product_model": "MOD2-B",
            },
        ),
    ]

    promoted = retriever._promote_comparison_table_candidates(reranked, supplemental, analysis, limit=6)

    assert [result.chunk_id for result in promoted[:2]] == ["mod-a-condition-list", "mod-b-standard-angle"]
    assert promoted[0].metadata["retrieval_stage"] == "comparison_table_promoted"
    assert promoted[1].metadata["retrieval_stage"] == "comparison_table_promoted"


def test_comparison_table_promotion_replaces_weaker_same_side_context_match():
    analysis = analyze_query(
        "Compare the corrective action for unstable gray-binary inspection on MOD1-A "
        "with the MOD2-B guidance for an unsupported SD card access failure."
    )
    reranked = [
        SearchResult(
            chunk_id="mod1-weaker-gray",
            score=4.0,
            title="MOD1-A Manual",
            document_version_id="ver-a",
            source_document_id="doc-a",
            pages=[10],
            section_path=["Troubleshooting"],
            content=(
                "Status: The detection is unstable when Mode of Extract Colors is Gray.; "
                "Corrective action: Select Color to Grayscale in Mode of Extract Colors."
            ),
            metadata={
                "chunk_type": "table_record",
                "table_column_headers": ["Corrective action"],
                "table_row_headers": ["The detection is unstable when Mode of Extract Colors is Gray."],
                "product_model": "MOD1-A",
            },
        ),
        SearchResult(
            chunk_id="mod2-card",
            score=3.0,
            title="MOD2-B Manual",
            document_version_id="ver-b",
            source_document_id="doc-b",
            pages=[20],
            section_path=["Troubleshooting"],
            content=(
                "Column headers: Corrective Action; Row headers: unsupported SD card access failure; "
                "Cell value: Use an industrial rated card."
            ),
            metadata={
                "chunk_type": "table_record",
                "table_column_headers": ["Corrective Action"],
                "table_row_headers": ["unsupported SD card access failure"],
                "product_model": "MOD2-B",
            },
        ),
    ]
    supplemental = [
        SearchResult(
            chunk_id="mod1-gray-binary",
            score=3.5,
            title="MOD1-A Manual",
            document_version_id="ver-a",
            source_document_id="doc-a",
            pages=[11],
            section_path=["Troubleshooting"],
            content=(
                "Column headers: Corrective action; Row headers: Inspection is not stable in gray binary.; "
                "Cell value: Select Color to Binary in Extract Colors."
            ),
            metadata={
                "chunk_type": "table_record",
                "table_column_headers": ["Corrective action"],
                "table_row_headers": ["Inspection is not stable in gray binary."],
                "product_model": "MOD1-A",
            },
        )
    ]

    promoted = retriever._promote_comparison_table_candidates(reranked, supplemental, analysis, limit=5)

    assert promoted[0].chunk_id == "mod1-gray-binary"
    assert promoted[0].metadata["retrieval_stage"] == "comparison_table_promoted"
    assert promoted[1].chunk_id == "mod1-weaker-gray"


def test_comparison_table_lexical_promotes_two_side_setting_matches(monkeypatch):
    def fake_fetch_all(_query: str, _params: tuple[object, ...]) -> list[dict[str, object]]:
        return [
            {
                "id": "mod1-alpha",
                "document_version_id": "ver-a",
                "source_document_id": "doc-a",
                "title": "MOD1-A Manual",
                "section_path_text": "Settings",
                "page_from": 10,
                "page_to": 10,
                "content": "Setting item: Alpha Mode; Settings: Controls gain for MOD1-A.",
                "metadata_json": {
                    "chunk_type": "table_record",
                    "table_key_value": True,
                    "product_model": "MOD1-A",
                },
                "priority_score": 0.0,
            },
            {
                "id": "mod2-beta",
                "document_version_id": "ver-b",
                "source_document_id": "doc-b",
                "title": "MOD2-B Manual",
                "section_path_text": "Settings",
                "page_from": 20,
                "page_to": 20,
                "content": "Setting item: Beta Mode; Settings: Controls timing for MOD2-B.",
                "metadata_json": {
                    "chunk_type": "table_record",
                    "table_key_value": True,
                    "product_model": "MOD2-B",
                },
                "priority_score": 0.0,
            },
        ]

    monkeypatch.setattr(retriever, "fetch_all", fake_fetch_all)
    analysis = analyze_query("For MOD1-A and MOD2-B, compare what the Alpha Mode and Beta Mode settings control.")

    results = retriever.run_table_lexical_search(analysis.raw_query, ["corpus-1"], {}, analysis, limit=5)

    assert [result.chunk_id for result in results[:2]] == ["mod1-alpha", "mod2-beta"]


def test_comparison_table_lexical_does_not_promote_wrong_setting_for_missing_side(monkeypatch):
    def fake_fetch_all(_query: str, _params: tuple[object, ...]) -> list[dict[str, object]]:
        return [
            {
                "id": "mod1-alpha",
                "document_version_id": "ver-a",
                "source_document_id": "doc-a",
                "title": "MOD1-A Manual",
                "section_path_text": "Settings",
                "page_from": 10,
                "page_to": 10,
                "content": "Setting item: Alpha Mode; Settings: Controls gain for MOD1-A.",
                "metadata_json": {
                    "chunk_type": "table_record",
                    "table_key_value": True,
                    "product_model": "MOD1-A",
                },
                "priority_score": 0.0,
            },
            {
                "id": "mod2-alpha",
                "document_version_id": "ver-b",
                "source_document_id": "doc-b",
                "title": "MOD2-B Manual",
                "section_path_text": "Settings",
                "page_from": 20,
                "page_to": 20,
                "content": "Setting item: Alpha Mode; Settings: Controls gain for MOD2-B.",
                "metadata_json": {
                    "chunk_type": "table_record",
                    "table_key_value": True,
                    "product_model": "MOD2-B",
                },
                "priority_score": 0.0,
            },
        ]

    monkeypatch.setattr(retriever, "fetch_all", fake_fetch_all)
    analysis = analyze_query("For MOD1-A and MOD2-B, compare what the Alpha Mode and Beta Mode settings control.")

    results = retriever.run_table_lexical_search(analysis.raw_query, ["corpus-1"], {}, analysis, limit=5)

    assert [result.chunk_id for result in results] == ["mod1-alpha"]
    assert retriever._comparison_setting_phrase_score(results[0], ["alpha mode"]) > 0


def test_comparison_table_lexical_promotes_side_specific_entry_phrases(monkeypatch):
    def fake_fetch_all(_query: str, _params: tuple[object, ...]) -> list[dict[str, object]]:
        return [
            {
                "id": "lj-summary",
                "document_version_id": "ver-lj",
                "source_document_id": "doc-lj",
                "title": "LJ-S8000 Manual",
                "section_path_text": "Data Tables",
                "page_from": 346,
                "page_to": 346,
                "content": "Table summary: Name | Data type | Details",
                "metadata_json": {
                    "chunk_type": "table_record",
                    "table_summary": True,
                    "product_model": "LJ: S8000 Series",
                    "product_family": "LJ-S8000 Series",
                },
                "priority_score": 10.0,
            },
            {
                "id": "lj-index-uint",
                "document_version_id": "ver-lj",
                "source_document_id": "doc-lj",
                "title": "LJ-S8000 Manual",
                "section_path_text": "Data Tables",
                "page_from": 347,
                "page_to": 347,
                "content": (
                    "Column headers: Details; Row headers: Index > UINT; Cell value: "
                    "When Direction is 0 (receiving side), 1 is Fixed byte data area, "
                    "and 2 is CommandParam area."
                ),
                "metadata_json": {
                    "chunk_type": "table_record",
                    "table_cell": True,
                    "table_column_headers": ["Details"],
                    "table_row_headers": ["Index", "UINT"],
                    "product_model": "LJ: S8000 Series",
                    "product_family": "LJ-S8000 Series",
                },
                "priority_score": 13.0,
            },
            {
                "id": "sv2-supported-types",
                "document_version_id": "ver-sv",
                "source_document_id": "doc-sv",
                "title": "SV2 Manual",
                "section_path_text": "Data Tables",
                "page_from": 37,
                "page_to": 37,
                "content": (
                    "Column headers: Details; Row headers: Symptom monitoring (word) > "
                    "Supported data types; Cell value: UINT, INT, UDINT, DINT."
                ),
                "metadata_json": {
                    "chunk_type": "table_record",
                    "table_cell": True,
                    "table_column_headers": ["Details"],
                    "table_row_headers": ["Symptom monitoring (word)", "Supported data types"],
                    "product_family": "SV2 Series",
                },
                "priority_score": 13.0,
            },
        ]

    monkeypatch.setattr(retriever, "fetch_all", fake_fetch_all)
    analysis = analyze_query(
        "For SV2 and LJ-S8000 data tables, compare the details listed for symptom monitoring "
        "supported data types with the Index UINT entry."
    )

    results = retriever.run_table_lexical_search(analysis.raw_query, ["corpus-1"], {}, analysis, limit=5)

    assert [result.chunk_id for result in results[:2]] == ["sv2-supported-types", "lj-index-uint"]
    assert retriever._comparison_side_context_terms(analysis.raw_query, analysis.product_identifiers, "LJ-S8000") == {
        "index",
        "uint",
    }


def test_comparison_requested_field_terms_ignore_ordinary_correct_usage():
    assert retriever._comparison_requested_field_terms("Compare the correct specifications for MOD1-A and MOD2-B") == set()
    assert retriever._comparison_requested_field_terms("Which model is correct for MOD1-A operation?") == set()
    assert retriever._comparison_requested_field_terms("Compare the correct option for MOD1-A and MOD2-B") == set()
    assert retriever._comparison_requested_field_terms("Is MOD1-A correct for 24 V operation?") == set()


def test_comparison_requested_field_terms_keep_troubleshooting_fields():
    assert retriever._comparison_requested_field_terms("Compare the cause for MOD1-A and MOD2-B") == {"cause"}
    assert retriever._comparison_requested_field_terms("Compare the corrective action for MOD1-A and MOD2-B") == {
        "remedy",
        "correctiveaction",
    }
    assert retriever._comparison_requested_field_terms("How is the MOD1-A error corrected compared with MOD2-B?") == {
        "remedy",
        "correctiveaction",
    }
    assert retriever._comparison_requested_field_terms("Compare the remedy for MOD1-A and MOD2-B") == {
        "remedy",
        "correctiveaction",
    }
    assert retriever._comparison_requested_field_terms("Compare error code for MOD1-A and MOD2-B") == {"errorcode"}
    assert retriever._comparison_requested_field_terms("Compare message for MOD1-A and MOD2-B") == {"message"}


def test_table_requested_field_metadata_allows_row_group_context():
    assert retriever._table_result_matches_requested_field_metadata(
        {"table_row_group": "Error, cause, and corrective action"},
        {"cause"},
    )


def test_comparison_table_promotion_ignores_bare_correct_as_context_term():
    analysis = analyze_query("Compare the correct specifications for MOD1-A and MOD2-B operation.")
    assert retriever._identifier_context_terms(analysis.raw_query, "MOD2-B") == set()
    reranked = [
        SearchResult(
            chunk_id="mod-a-spec",
            score=4.0,
            title="MOD1-A Manual",
            document_version_id="ver-a",
            source_document_id="doc-a",
            pages=[10],
            section_path=["Specifications"],
            content="Column headers: Model; Row headers: Supply voltage; Cell value: 24 VDC.",
            metadata={
                "chunk_type": "table_record",
                "table_column_headers": ["Model"],
                "table_row_headers": ["Supply voltage"],
                "product_model": "MOD1-A",
            },
        ),
    ]
    supplemental = [
        SearchResult(
            chunk_id="mod-b-remedy",
            score=1.5,
            title="MOD2-B Manual",
            document_version_id="ver-b",
            source_document_id="doc-b",
            pages=[30],
            section_path=["Errors"],
            content=(
                "Column headers: Remedy; Row headers: program switching error; "
                "Cell value: Select a correct advanced program."
            ),
            metadata={
                "chunk_type": "table_record",
                "table_column_headers": ["Remedy"],
                "table_row_headers": ["program switching error"],
                "product_model": "MOD2-B",
            },
        )
    ]

    promoted = retriever._promote_comparison_table_candidates(reranked, supplemental, analysis, limit=5)

    assert [result.chunk_id for result in promoted] == ["mod-a-spec"]


def test_table_lexical_search_skips_unstructured_general_queries(monkeypatch):
    monkeypatch.setattr(retriever, "fetch_all", lambda *_args, **_kwargs: pytest.fail("fetch_all should not run"))

    results = retriever.run_table_lexical_search(
        "Tell me about the software",
        ["corpus-1"],
        {},
        analyze_query("Tell me about the software"),
    )

    assert results == []


def _corrective_result(
    chunk_id: str,
    content: str,
    *,
    section_path: list[str] | None = None,
) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        score=1.0,
        title="XG-X1000 User Manual",
        document_version_id="version-xgx",
        source_document_id="document-xgx",
        pages=[42],
        section_path=section_path or ["Line Camera Settings"],
        content=content,
        metadata={"chunk_type": "procedure_record", "product_model": "XG-X1000"},
    )


def test_evidence_sufficiency_rejects_topically_related_but_incomplete_location_evidence():
    assessment = retriever.assess_evidence_sufficiency(
        "Where do I set overlapping lines for the XG-X1000 line scan camera, and what is it for?",
        [_corrective_result("related", "Set the line scan interval for the XG-X1000 camera.")],
    )

    assert assessment.sufficient is False
    assert "location" in assessment.missing_facets
    assert "purpose" in assessment.missing_facets


def test_evidence_sufficiency_accepts_complete_configuration_path_and_purpose():
    assessment = retriever.assess_evidence_sufficiency(
        "Where do I set overlapping lines for the XG-X1000 line scan camera, and what is it for?",
        [
            _corrective_result(
                "complete",
                "In the Capture Unit, select Line Camera Settings > Image Area > Continuous Capture Settings > "
                "Overlapping lines. This setting controls the number of lines shared between adjacent captures "
                "so that the images can be joined continuously.",
                section_path=["Capture Unit", "Line Camera Settings", "Image Area", "Continuous Capture Settings"],
            )
        ],
    )

    assert assessment.sufficient is True
    assert assessment.missing_facets == ()


def test_evidence_sufficiency_does_not_treat_insufficient_capacity_as_numeric_request():
    assessment = retriever.assess_evidence_sufficiency(
        "What happens to the output when the SD card capacity is insufficient?",
        [
            _corrective_result(
                "related-error",
                "Error Number 12005: There is not enough free space on SD card 2.",
            )
        ],
    )

    assert "quantified_value" not in assessment.required_facets
    assert assessment.sufficient is False


def test_retrieve_skips_corrective_pass_when_primary_evidence_is_sufficient(monkeypatch):
    calls: list[bool] = []
    complete = _corrective_result(
        "complete",
        "Select Settings > Output and set the voltage to 24 V for the XG-X1000.",
        section_path=["Settings", "Output"],
    )

    def fake_retrieve_once(*_args, force_broad=False, **_kwargs):
        calls.append(force_broad)
        return [complete]

    monkeypatch.setattr(retriever, "_retrieve_once", fake_retrieve_once)

    results = retriever.retrieve("Where do I set the XG-X1000 output voltage?", ["manuals"], {})

    assert calls == [False]
    assert results[0].metadata["corrective_retrieval"]["attempted"] is False


def test_early_spec_candidate_does_not_short_circuit_when_facets_are_incomplete(monkeypatch):
    early = _corrective_result("early", "Specifications and range overview for the controller.")
    primary = _corrective_result(
        "primary",
        "Image Region Generation Range: Full image.",
        section_path=["Image Region Generation Settings"],
    )

    monkeypatch.setattr(retriever, "_early_exact_troubleshooting_results", lambda *args, **kwargs: [])
    monkeypatch.setattr(retriever, "_early_exact_spec_results", lambda *args, **kwargs: [early])
    monkeypatch.setattr(retriever, "_retrieve_once", lambda *args, **kwargs: [primary])
    monkeypatch.setattr(retriever, "rank_by_applicability", lambda _query, results: results)
    monkeypatch.setattr(retriever, "fuse_results", lambda _store, result_sets, limit: [item for group in result_sets for item in group])
    monkeypatch.setattr(retriever, "enrich_candidates_for_rerank", lambda results, *_args, **_kwargs: results)
    monkeypatch.setattr(retriever, "rerank_results", lambda results, *_args, **_kwargs: results)
    monkeypatch.setattr(retriever, "assemble_context", lambda results, **_kwargs: results)
    monkeypatch.setattr(retriever, "QdrantStore", lambda: SimpleNamespace())

    results = retriever._retrieve_legacy(
        "How do I select the full image range on the LJ-S8000?",
        ["manuals"],
        {},
        limit=4,
    )

    assert results[0].chunk_id == "primary"


def test_retrieve_runs_one_broad_corrective_pass_and_fuses_provenance(monkeypatch):
    calls: list[bool] = []
    related = _corrective_result("related", "The XG-X1000 supports line scan cameras.")
    complete = _corrective_result(
        "complete",
        "In the Capture Unit, select Line Camera Settings > Image Area > Continuous Capture Settings > "
        "Overlapping lines. This setting controls the lines shared between adjacent captures.",
        section_path=["Capture Unit", "Line Camera Settings", "Image Area", "Continuous Capture Settings"],
    )

    def fake_retrieve_once(*_args, force_broad=False, **_kwargs):
        calls.append(force_broad)
        return [complete] if force_broad else [related]

    class FakeStore:
        fuse_rrf = staticmethod(QdrantStore.fuse_rrf)

    monkeypatch.setattr(retriever, "_retrieve_once", fake_retrieve_once)
    monkeypatch.setattr(retriever, "QdrantStore", FakeStore)
    monkeypatch.setattr(retriever, "enrich_candidates_for_rerank", lambda results, *_args, **_kwargs: results)
    monkeypatch.setattr(retriever, "rerank_results", lambda results, *_args, **_kwargs: results)
    monkeypatch.setattr(retriever, "assemble_context", lambda results, **_kwargs: results)

    results = retriever.retrieve(
        "Where do I set overlapping lines for the XG-X1000 line scan camera?",
        ["manuals"],
        {},
    )

    assert calls == [False, True]
    trace = results[0].metadata["corrective_retrieval"]
    assert trace["attempted"] is True
    assert trace["accepted"] is True
    assert trace["final_assessment"]["sufficient"] is True
    assert "location" in trace["resolved_facets"]
    complete_result = next(result for result in results if result.chunk_id == "complete")
    assert complete_result.metadata["retrieval_strategy_sources"] == ["broad_corrective"]


def test_retrieve_keeps_primary_order_when_corrective_candidate_does_not_improve_evidence(monkeypatch):
    primary = _corrective_result("primary", "The XG-X1000 supports line scan cameras.")
    unrelated = _corrective_result("unrelated", "The XG-X1000 camera has configurable lighting.")

    def fake_retrieve_once(*_args, force_broad=False, **_kwargs):
        return [unrelated] if force_broad else [primary]

    class FakeStore:
        fuse_rrf = staticmethod(QdrantStore.fuse_rrf)

    monkeypatch.setattr(retriever, "_retrieve_once", fake_retrieve_once)
    monkeypatch.setattr(retriever, "QdrantStore", FakeStore)
    monkeypatch.setattr(retriever, "enrich_candidates_for_rerank", lambda results, *_args, **_kwargs: results)
    monkeypatch.setattr(retriever, "rerank_results", lambda results, *_args, **_kwargs: list(reversed(results)))
    monkeypatch.setattr(retriever, "assemble_context", lambda results, **_kwargs: results)

    results = retriever.retrieve(
        "Where do I set overlapping lines for the XG-X1000 line scan camera?",
        ["manuals"],
        {},
    )

    assert [result.chunk_id for result in results] == ["primary"]
    trace = results[0].metadata["corrective_retrieval"]
    assert trace["attempted"] is True
    assert trace["accepted"] is False
    assert trace["final_assessment"] == trace["primary_assessment"]


def test_qdrant_access_filter_requires_tenant_scope_and_empty_or_matching_tags():
    store = object.__new__(QdrantStore)
    filters = {
        "tenant_id": "tenant-a",
        "visibility_scope": ["internal", "public"],
        "_allowed_permissions_tags": ["role:operator", "subject:alice"],
        "_enforce_access_policy": True,
    }

    built = store._build_filter(filters)

    assert {"key": "tenant_id", "match": {"value": "tenant-a"}} in built["must"]
    assert {"key": "visibility_scope", "match": {"any": ["internal", "public"]}} in built["must"]
    assert {"is_empty": {"key": "permissions_tags"}} in built["should"]
    assert store._payload_matches(
        {"tenant_id": "tenant-a", "visibility_scope": "internal", "permissions_tags": []},
        filters,
    )
    assert not store._payload_matches(
        {"tenant_id": "tenant-b", "visibility_scope": "internal", "permissions_tags": []},
        filters,
    )
    assert not store._payload_matches(
        {"tenant_id": "tenant-a", "visibility_scope": "internal", "permissions_tags": ["role:admin"]},
        filters,
    )
