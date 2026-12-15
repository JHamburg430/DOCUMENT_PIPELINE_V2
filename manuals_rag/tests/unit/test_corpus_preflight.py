from manuals_rag_evals.corpus_preflight import (
    classify_retrieval_result,
    preflight_case,
    preflight_cases,
)


def _case(**overrides):
    case = {
        "case_id": "case-1",
        "query": "What error is reported for the controller?",
        "source_document_id": "doc-1",
        "document_version_id": "version-1",
        "source_chunk_id": "chunk-1",
        "page_from": 12,
        "page_to": 12,
        "expected_terms": ["error", "controller"],
        "ingestion_run_id": "ingest-1",
    }
    case.update(overrides)
    return case


def _record(**overrides):
    record = {
        "id": "chunk-1",
        "source_document_id": "doc-1",
        "document_version_id": "version-1",
        "page_from": 12,
        "page_to": 12,
        "content": "The controller error is displayed when initialization fails.",
        "ingestion_run_id": "ingest-1",
    }
    record.update(overrides)
    return record


def test_preflight_ready_requires_current_identity_and_source_contract():
    result = preflight_case(_case(), [_record()], corpus_identity="ingest-1")

    assert result["status"] == "ready"
    assert result["missing_documents"] == []
    assert result["missing_chunks"] == []
    assert result["missing_pages"] == []
    assert result["missing_terms"] == []


def test_preflight_marks_stale_chunk_fixture_as_corpus_mismatch_not_retrieval_failure():
    result = preflight_case(
        _case(source_chunk_id="chunk-from-previous-ingestion"),
        [_record()],
        corpus_identity="ingest-1",
    )

    assert result["status"] == "corpus_mismatch"
    assert "chunk-from-previous-ingestion" in result["missing_chunks"]
    assert classify_retrieval_result(result, retrieval_passed=False) == "corpus_mismatch"


def test_preflight_rejects_missing_case_contract_as_invalid_fixture():
    result = preflight_case(
        {"case_id": "incomplete", "query": "Where is it?"},
        [],
    )

    assert result["status"] == "fixture_invalid"
    assert "missing_expected_evidence_identity" in result["errors"]
    assert classify_retrieval_result(result, retrieval_passed=False) == "invalid_fixture"


def test_preflight_rejects_ingestion_identity_mismatch_even_when_chunk_exists():
    result = preflight_case(
        _case(ingestion_run_id="ingest-new"),
        [_record()],
        corpus_identity="ingest-old",
    )

    assert result["status"] == "corpus_mismatch"
    assert "ingestion_identity_mismatch" in result["warnings"]


def test_preflight_reads_dataset_ingest_run_id_from_source_metadata():
    case = _case(ingestion_run_id=None, source_metadata={"ingest_run_id": "ingest-new"})

    result = preflight_case(case, [_record()], corpus_identity="ingest-old")

    assert result["status"] == "corpus_mismatch"
    assert result["required_ingestion_identity"] == ["ingest-new"]
    assert "ingestion_identity_mismatch" in result["warnings"]


def test_preflight_accepts_explicit_insufficient_case_without_expected_citations():
    case = {
        "case_id": "needs-clarification",
        "query": "Will this controller run at the maximum rate?",
        "source_metadata": {"ingest_run_id": "ingest-current"},
        "retrieval_task": "conflicting_evidence",
        "expected_evidence": [],
        "expected_source_chunk_ids": [],
        "expected_evidence_graph": {
            "mode": "abstain",
            "category": "conflicting_evidence",
            "expected_outcome": "insufficient",
            "nodes": [],
            "answer_requires": [],
        },
    }

    result = preflight_case(case, [], corpus_identity="ingest-current")

    assert result["status"] == "ready"
    assert result["expected_outcome"] == "insufficient"
    assert result["expected_chunks"] == []
    assert result["expected_documents"] == []
    assert result["expected_pages"] == []


def test_preflight_terms_strip_sentence_punctuation():
    case = _case(expected_terms=["blind spot", "dead zone"])
    record = _record(content="The return light has a blind spot. This is a dead zone.")

    result = preflight_case(case, [record], corpus_identity="ingest-1")

    assert result["status"] == "ready"
    assert result["missing_terms"] == []
    assert result["term_hits"] == {"blind spot": 1, "dead zone": 1}


def test_preflight_rejects_chunk_with_wrong_version_or_page_as_corpus_mismatch():
    result = preflight_case(
        _case(),
        [_record(document_version_id="version-old", page_from=99, page_to=99)],
        corpus_identity="ingest-1",
    )

    assert result["status"] == "corpus_mismatch"
    assert result["chunk_contract_failures"] == [
        {"chunk_id": "chunk-1", "reasons": ["wrong_document_version", "wrong_page"]}
    ]


def test_preflight_reads_graph_nodes_and_preserves_strict_retrieval_classification():
    case = {
        "case_id": "graph-case",
        "query": "Compare both causes.",
        "expected_evidence_graph": {
            "nodes": [
                {
                    "node_id": "claim-1",
                    "expected_document_ids": ["doc-a"],
                    "expected_chunk_ids": ["chunk-a"],
                    "expected_terms": ["sensor"],
                },
                {
                    "node_id": "claim-2",
                    "expected_document_ids": ["doc-b"],
                    "expected_chunk_ids": ["chunk-b"],
                    "expected_terms": ["memory"],
                },
            ]
        },
    }
    records = [
        _record(id="chunk-a", source_document_id="doc-a", content="sensor cause", page_from=2, page_to=2),
        _record(id="chunk-b", source_document_id="doc-b", content="memory cause", page_from=3, page_to=3),
    ]

    result = preflight_case(case, records)

    assert result["status"] == "ready"
    assert result["expected_chunks"] == ["chunk-a", "chunk-b"]
    assert classify_retrieval_result(result, retrieval_passed=False) == "retrieval_failure"


def test_preflight_bank_summary_counts_blocking_case_types():
    report = preflight_cases(
        [_case(), _case(case_id="stale", source_chunk_id="old-chunk"), {"case_id": "bad", "query": "?"}],
        [_record()],
        corpus_identity="ingest-1",
    )

    assert report["status"] == "blocked"
    assert report["case_count"] == 3
    assert report["ready_cases"] == 1
    assert report["corpus_mismatch_cases"] == 1
    assert report["invalid_fixture_cases"] == 1
