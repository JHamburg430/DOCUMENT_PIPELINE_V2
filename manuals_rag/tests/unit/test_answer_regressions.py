from manuals_rag_answering.generator import (
    _concise_allowed_character_answer,
    _concise_correction_field_answer,
)
from manuals_rag_schemas.documents import SearchResult


def _result(content: str, *, chunk_id: str, page: int, chunk_type: str = "atomic_text") -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        score=0.9,
        title="LJ-S8000 manual",
        document_version_id="version-1",
        source_document_id="document-1",
        pages=[page],
        section_path=["Operation"],
        content=content,
        metadata={"chunk_type": chunk_type},
    )


def test_raw_measurement_question_selects_direct_correction_field_passage():
    result = _result(
        "Click [Correction Value 2] - [Input Meas. Value], then enter the current "
        "measurement values in the [Before Correction] field of [Correction Value 2].",
        chunk_id="expected-correction-2",
        page=101,
    )

    answer, evidence = _concise_correction_field_answer(
        "Where do I type the raw measurement for Correction Value 2?",
        [result],
    )

    assert "Before Correction" in answer
    assert evidence == [result]


def test_allowed_character_question_keeps_exact_source_sentence():
    result = _result(
        "Cell value: The PROFINET device name can use only [a] to [z] (lower case alphabet), "
        "[0] to [9] (number), [-] (hyphen) and [.](period).",
        chunk_id="expected-profinet-name",
        page=492,
        chunk_type="table_record",
    )

    answer, evidence = _concise_allowed_character_answer(
        "Which characters are allowed in a PROFINET device name?",
        [result],
    )

    assert "PROFINET device name can use only" in answer
    assert "hyphen" in answer
    assert evidence == [result]
