from manuals_rag_answering.context_manager import (
    approximate_token_count,
    build_fact_ledger,
    build_raw_evidence_excerpts,
    build_result_evidence_items,
    pack_answer_context,
)
from manuals_rag_answering.generator import _summarize_chunk, generate_answer_with_trace
from manuals_rag_schemas.documents import SearchResult


def test_fact_ledger_keeps_each_fact_bound_to_original_chunk():
    items = [
        {
            "chunk_id": "chunk-a",
            "title": "Manual",
            "pages": [12],
            "section_path": ["Specifications"],
            "source_document_id": "doc-a",
            "document_version_id": "version-a",
            "facts": ["The input range is 0 to 10 V.", "The default is 5 V."],
        },
        {
            "chunk_id": "chunk-b",
            "title": "Manual",
            "pages": [13],
            "section_path": ["Specifications"],
            "source_document_id": "doc-a",
            "document_version_id": "version-a",
            "facts": ["The input range is 0 to 10 V."],
        },
    ]

    ledger = build_fact_ledger(items)

    assert [item["fact"] for item in ledger] == [
        "The input range is 0 to 10 V.",
        "The default is 5 V.",
        "The input range is 0 to 10 V.",
    ]
    assert [item["chunk_id"] for item in ledger] == ["chunk-a", "chunk-a", "chunk-b"]
    assert ledger[0]["pages"] == [12]


def test_context_packer_keeps_facts_and_raw_excerpts_under_budget():
    facts = [
        {"fact": "A" * 80, "chunk_id": "a"},
        {"fact": "B" * 80, "chunk_id": "b"},
    ]
    raw = [
        {"chunk_id": "a", "content": "C" * 120},
        {"chunk_id": "b", "content": "D" * 120},
    ]

    packed = pack_answer_context(facts=facts, raw_evidence=raw, token_budget=70)

    assert packed["estimated_tokens"] <= 70
    assert packed["facts"]
    assert packed["facts_dropped"] + len(packed["facts"]) == len(facts)
    assert packed["raw_evidence_dropped"] + len(packed["raw_evidence"]) == len(raw)


def test_context_packer_reserves_space_for_exact_raw_evidence():
    facts = [{"fact": "A" * 240, "chunk_id": "fact-source"}]
    raw = [{"chunk_id": "raw-source", "content": "Exact manual wording."}]

    packed = pack_answer_context(facts=facts, raw_evidence=raw, token_budget=160)

    assert packed["facts"]
    assert packed["raw_evidence"]
    assert packed["estimated_tokens"] <= 160


def test_result_evidence_items_retain_ledger_quote_and_passage_identity():
    results = [
        {
            "retrieval_trace": {
                "evidence_ledger": {
                    "lookup": {
                        "assessment": {
                            "verification": {
                                "supporting_chunk_ids": ["chunk-1"],
                                "confirmed_value": "24 VDC",
                                "verbatim_support_quotes": {"chunk-1": "Power supply: 24 VDC."},
                            }
                        }
                    }
                }
            },
            "evidence_results": [
                {
                    "chunk_id": "chunk-1",
                    "source_document_id": "doc-1",
                    "document_version_id": "v1",
                    "title": "Manual",
                    "pages": [4],
                    "content": "Power supply: 24 VDC.",
                }
            ],
        }
    ]

    items = build_result_evidence_items(results)
    ledger = build_fact_ledger(items)

    assert items[0]["chunk_id"] == "chunk-1"
    assert ledger[0]["fact"] == "Power supply: 24 VDC."
    assert ledger[0]["quote_span"] == "Power supply: 24 VDC."


def test_raw_excerpt_retains_table_context_without_rewriting_source():
    result = SearchResult(
        chunk_id="table-cell",
        score=1.0,
        title="Manual",
        document_version_id="v1",
        source_document_id="d1",
        pages=[42],
        section_path=["Settings"],
        content="Cell value: 950",
        metadata={"table_row_group_context": "Default setting: 950"},
    )

    excerpts = build_raw_evidence_excerpts([result])

    assert excerpts[0]["content"] == "Cell value: 950\nContext: Default setting: 950"
    assert approximate_token_count(excerpts[0]) > 0


def test_model_extracted_facts_are_source_attributed(monkeypatch):
    result = SearchResult(
        chunk_id="fact-source",
        score=1.0,
        title="Manual",
        document_version_id="v1",
        source_document_id="d1",
        pages=[8],
        section_path=["Settings"],
        content="The default value is 950. The range is 0 to 999.",
        metadata={"chunk_type": "atomic_text"},
    )

    monkeypatch.setattr(
        "manuals_rag_answering.generator.chat_json",
        lambda **_kwargs: (
            {
                "summary": "The setting has a default and a bounded range.",
                "facts": [
                    "The default value is 950.",
                    "The range is 0 to 999.",
                ],
            },
            '{"summary":"The setting has a default and a bounded range.",'
            '"facts":["The default value is 950.","The range is 0 to 999."]}',
        ),
    )

    item = _summarize_chunk("What is the default value and range?", result)

    assert [fact["fact"] for fact in item["facts"]] == [
        "The default value is 950.",
        "The range is 0 to 999.",
    ]
    assert all(fact["chunk_id"] == "fact-source" for fact in item["facts"])


def test_final_answer_prompt_receives_facts_and_raw_evidence(monkeypatch):
    result = SearchResult(
        chunk_id="answer-source",
        score=1.0,
        title="Manual",
        document_version_id="v1",
        source_document_id="d1",
        pages=[9],
        section_path=["Calibration"],
        content="Run the master calibration, then verify the displayed value.",
        metadata={"chunk_type": "atomic_text"},
    )
    calls = []

    def fake_chat_json(**kwargs):
        calls.append(kwargs)
        if kwargs["purpose"] == "final_answer":
            prompt = kwargs["messages"][-1]["content"]
            assert "Atomic source-faithful evidence facts" in prompt
            assert "The displayed value must be verified." in prompt
            assert "Raw evidence excerpts" in prompt
            return (
                {
                    "answer": "Run the master calibration, then verify the displayed value.",
                    "confidence": "high",
                    "used_documents": [],
                    "citations": [],
                    "warnings": [],
                    "followup_questions": [],
                    "insufficient_evidence": False,
                },
                "{}",
            )
        return (
            {"items": [{"chunk_id": "answer-source", "verdict": "relevant", "reason": "Direct."}]},
            "{}",
        )

    monkeypatch.setattr("manuals_rag_answering.generator.chat_json", fake_chat_json)
    answer, trace = generate_answer_with_trace(
        "Explain the calibration workflow.",
        [result],
        prioritized_results=[result],
        summarized_evidence=[
            {
                "chunk_id": "answer-source",
                "title": "Manual",
                "pages": [9],
                "section_path": ["Calibration"],
                "summary": "Calibration workflow.",
                "facts": [
                    {
                        "fact": "The displayed value must be verified.",
                        "chunk_id": "answer-source",
                        "source_document_id": "d1",
                        "document_version_id": "v1",
                        "pages": [9],
                        "section_path": ["Calibration"],
                    }
                ],
                "source_document_id": "d1",
                "document_version_id": "v1",
            }
        ],
    )

    assert answer.answer
    assert trace["final_answer"]["context_management"]["facts_included"] == 1
    assert [call["purpose"] for call in calls] == ["final_answer"]
