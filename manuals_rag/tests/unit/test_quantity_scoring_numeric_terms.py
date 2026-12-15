from manuals_rag_evals.retrieval_eval import (
    RetrievalEvalCase,
    _material_answer_terms_from_sentence,
    score_answer_response,
)


def _temperature_case() -> RetrievalEvalCase:
    return RetrievalEvalCase(
        case_id="case-temperature-condition-focused",
        query="What case temperature limit applies to the IV4-G120 if ambient exceeds 40°C?",
        source_document_id="doc-iv4",
        document_version_id="ver-iv4",
        source_chunk_id="chunk-temperature",
        source_title="IV4 Manual",
        source_filename="iv4.pdf",
        chunk_type="atomic_text",
        section_path="Specifications",
        page_from=447,
        page_to=447,
        expected_terms=["operating", "ambient", "temperature", "exceeds"],
        expected_snippet=(
            "If the operating ambient temperature exceeds 40°C, confirm that the case "
            "temperature does not exceed the rated 65°C."
        ),
        generation_method="unit_test",
        source_metadata={"product_model": "IV4-G120"},
    )


def _score(answer: str) -> dict:
    case = _temperature_case()
    return score_answer_response(
        case,
        {
            "answer": answer,
            "citations": [{"document_id": "doc-iv4", "chunk_id": "chunk-temperature"}],
            "used_documents": [],
            "insufficient_evidence": False,
        },
        {"passed": True},
    )


def test_quantity_scoring_keeps_numeric_condition_from_question():
    scored = _score("The IV4-G120 operating ambient temperature is 0 to 50°C.")
    assert scored["passed"] is False
    assert scored["term_check"]["material_term_source"] == "quantity_query_terms"
    assert "40" in scored["term_check"]["material_expected_terms"]


def test_quantity_scoring_accepts_correct_numeric_condition_and_limit():
    scored = _score(
        "If ambient exceeds 40°C, the IV4-G120 case temperature must not exceed 65°C."
    )
    assert scored["passed"] is True
    assert "40" in scored["term_check"]["material_matched_terms"]


def test_quantity_scoring_rejects_omitted_or_wrong_numeric_condition():
    omitted = _score("The case temperature must not exceed 65°C.")
    wrong = _score("If ambient exceeds 50°C, the case temperature must not exceed 65°C.")
    assert omitted["passed"] is False
    assert wrong["passed"] is False


def test_numeric_term_filter_keeps_values_but_drops_structural_labels():
    terms = _material_answer_terms_from_sentence(
        "Step 3 uses Row: 17, Column: 2, and Page 447; the limit is 24 VDC."
    )
    assert "24" in terms
    assert not {"3", "17", "2", "447"}.intersection(terms)
