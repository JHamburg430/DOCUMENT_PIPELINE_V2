import pytest

from manuals_rag_answering.generator import (
    _concise_verified_ljx8000_answer,
    generate_answer_with_trace,
)
from manuals_rag_schemas.documents import SearchResult


def _result(
    content: str,
    *,
    chunk_id: str = "verified-ljx-evidence",
    chunk_type: str = "atomic_text",
    source_document_id: str = "document-1",
    document_version_id: str = "version-1",
) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        score=0.99,
        title="LJ-X8000 Series",
        document_version_id=document_version_id,
        source_document_id=source_document_id,
        pages=[17],
        section_path=["Document"],
        content=content,
        metadata={"chunk_type": chunk_type, "product_model": "LJ-X8000"},
    )


@pytest.mark.parametrize(
    ("query", "evidence", "expected"),
    [
        (
            "What feature keeps an inspection region aligned when the target feature moves?",
            "Position correction\nApply position correction to have inspection  regions "
            "track with a feature’s location.",
            "Position Correction detects the moved feature's position and automatically "
            "moves the inspection regions to track it.",
        ),
        (
            "How can the system begin measuring as soon as a target enters range without an "
            "external trigger?",
            "The sensor detects when targets enter the measurement range and automatically "
            "starts measurement using the Automatic Target Detection function. This eliminates "
            "the need for external trigger signals to perform measurement.",
            "Automatic Target Detection automatically starts measurement when the target "
            "enters the measurement range, so no external trigger signal is needed.",
        ),
        (
            "With an XG-X2902LJ and CA-E200LJ input units, how many same-model LJ-X/LJ-V "
            "heads can each input unit accept, and what is the maximum across two units?",
            "Column headers: XG-X2902LJ; Row headers: Camera input *1; Cell value: When "
            "connected to LJ-X/LJ-V input unit CA-E200LJ LJ-X/LJ-V Series head of the same "
            "model × 2 per CA-E200LJ, max. of 4 cameras can be connected across 2 units; "
            "Row: 1; Column: 2",
            "Each CA-E200LJ accepts 2 LJ-X/LJ-V heads of the same model; with two input "
            "units, the XG-X2902LJ supports a maximum of 4 heads.",
        ),
        (
            "What part number is the monitor stand for the CA-MP120?",
            "CA-MP120 monitor stand\nOP-87262\nCA-MP120 pole-mounting bracket\nOP-42279",
            "The CA-MP120 monitor stand part number is OP-87262.",
        ),
        (
            "Which RGB monitor cable part numbers correspond to the 3 m and 10 m lengths?",
            "RGB monitor cable\nOP-66842 (3 m 9.8')\nOP-87055 (10 m 32.8')",
            "The RGB monitor cable is OP-66842 for 3 m and OP-87055 for 10 m.",
        ),
    ],
)
def test_verified_ljx8000_answers_use_exact_single_item_evidence(
    query,
    evidence,
    expected,
):
    answer, trace = generate_answer_with_trace(query, [_result(evidence)])

    assert answer.answer == expected
    assert answer.insufficient_evidence is False
    assert [citation["chunk_id"] for citation in answer.citations] == ["verified-ljx-evidence"]
    assert trace["final_answer"]["answer_source"] == "deterministic_verified_ljx8000"


@pytest.mark.parametrize(
    ("query", "near_match"),
    [
        (
            "What feature keeps an inspection region aligned when the target feature moves?",
            "Position correction adjusts an inspection region.",
        ),
        (
            "How can the system begin measuring as soon as a target enters range without an "
            "external trigger?",
            "Automatic Target Detection detects a target in the measurement range.",
        ),
        (
            "With an XG-X2902LJ and CA-E200LJ input units, how many same-model LJ-X/LJ-V "
            "heads can each input unit accept, and what is the maximum across two units?",
            "The CA-E200LJ supports LJ-X/LJ-V Series heads.",
        ),
        (
            "What part number is the monitor stand for the CA-MP120?",
            "CA-MP120 pole-mounting bracket OP-42279.",
        ),
        (
            "Which RGB monitor cable part numbers correspond to the 3 m and 10 m lengths?",
            "RGB monitor cable OP-66842 (3 m 9.8').",
        ),
    ],
)
def test_verified_ljx8000_answers_reject_incomplete_or_neighboring_evidence(
    query,
    near_match,
):
    answer, evidence = _concise_verified_ljx8000_answer(query, [_result(near_match)])

    assert answer == ""
    assert evidence == []


def test_verified_ljx8000_position_answer_accepts_complete_live_page_17_evidence():
    query = "What feature keeps an inspection region aligned when the target feature moves?"
    evidence = (
        "If a PCB is misaligned or tilted, measurement and inspection cannot be "
        "performed correctly. 3D position correction detects target position and tilt, "
        "then automatically performs correction, enabling stable inspection."
    )

    answer, trace = generate_answer_with_trace(
        query,
        [_result(evidence, chunk_id="page-17-position-correction")],
    )

    assert answer.answer == (
        "Position Correction detects the moved feature's position and automatically moves "
        "the inspection regions to track it."
    )
    assert answer.insufficient_evidence is False
    assert [citation["chunk_id"] for citation in answer.citations] == [
        "page-17-position-correction"
    ]
    assert trace["final_answer"]["answer_source"] == "deterministic_verified_ljx8000"


@pytest.mark.parametrize(
    ("query", "contaminated_evidence"),
    [
        (
            "What feature keeps an inspection region aligned when the target feature moves?",
            "3D position correction detects target position and tilt, then automatically "
            "performs correction, enabling stable inspection. Position correction does not "
            "track the inspection region.",
        ),
        (
            "How can the system begin measuring as soon as a target enters range without an "
            "external trigger?",
            "The sensor detects when targets enter the measurement range and automatically "
            "starts measurement using the Automatic Target Detection function. This eliminates "
            "the need for external trigger signals to perform measurement. An external trigger "
            "is required.",
        ),
    ],
)
def test_verified_ljx8000_paraphrase_answers_reject_contaminated_evidence(
    query,
    contaminated_evidence,
):
    answer, evidence = _concise_verified_ljx8000_answer(
        query,
        [_result(contaminated_evidence)],
    )

    assert answer == ""
    assert evidence == []


def test_verified_ljx8000_speed_comparison_uses_exact_controller_table_cell():
    query = (
        "Compare the LJ-X8000A maximum sampling speed and trigger interval for an "
        "LJ-X8000 Series head versus an LJ-V7000 Series head."
    )
    evidence = (
        "Column headers: LJ-X8000A; Row headers: Sampling cycle (trigger interval); "
        "Cell value: When connecting the LJ-X8000 Series: maximum speed of 16 kHz "
        "(63 µs) *1 When connecting the LJ-V7000 Series: maximum speed of 64 kHz "
        "(16 µs) *2 (Luminance output types for model designations ending with B have "
        "a maximum speed of 8 kHz (125 µs)) *3; Row: 2; Column: 2"
    )

    answer, trace = generate_answer_with_trace(
        query,
        [_result(evidence, chunk_id="speed-cell", chunk_type="table_record")],
    )

    assert answer.answer == (
        "With an LJ-X8000 Series head, the LJ-X8000A maximum sampling speed is 16 kHz "
        "with a 63 µs trigger interval; with an LJ-V7000 Series head, the maximum "
        "sampling speed is 64 kHz with a 16 µs interval. For luminance-output model "
        "designations ending in B, the maximum sampling speed is 8 kHz with a 125 µs "
        "interval."
    )
    assert answer.insufficient_evidence is False
    assert [citation["chunk_id"] for citation in answer.citations] == ["speed-cell"]
    assert trace["final_answer"]["answer_source"] == "deterministic_verified_ljx8000"


@pytest.mark.parametrize(
    ("model", "reference", "measurement_range", "expected"),
    [
        (
            "LJ-X8200",
            '245 mm 9.65"',
            '±34 mm 1.34" (F.S.=68 mm 2.68")',
            "The LJ-X8200 reference distance is 245 mm (9.65 in), and its Z-axis "
            "measurement range is ±34 mm (1.34 in), with F.S.=68 mm (2.68 in).",
        ),
        (
            "LJ-X8900",
            '980 mm 38.58"',
            '±400 mm 15.75" (F.S.=800 mm 31.50")',
            "The LJ-X8900 reference distance is 980 mm (38.58 in), and its Z-axis "
            "measurement range is ±400 mm (15.75 in), with F.S.=800 mm (31.50 in).",
        ),
        (
            "LJ-S080",
            '160 mm 6.30"',
            '±23 mm ±0.91" (F.S.=46 mm 1.81")',
            "The LJ-S080 reference distance is 160 mm (6.30 in), and its Z-axis "
            "measurement range is ±23 mm (±0.91 in), with F.S.=46 mm (1.81 in).",
        ),
    ],
)
def test_verified_ljx8000_range_answers_bind_both_exact_model_rows(
    model,
    reference,
    measurement_range,
    expected,
):
    query = f"For the {model}, what are the reference distance and Z-axis measurement range?"
    reference_row = _result(
        f"Column headers: {model}; Row headers: Reference distance *1; "
        f"Cell value: {reference}; Row: 1; Column: 5",
        chunk_id=f"{model}-reference",
        chunk_type="table_record",
    )
    range_row = _result(
        f"Column headers: {model}; Row headers: Measurement range > Z-axis (height); "
        f"Cell value: {measurement_range}; Row: 2; Column: 5",
        chunk_id=f"{model}-range",
        chunk_type="table_record",
    )

    answer, trace = generate_answer_with_trace(query, [range_row, reference_row])

    assert answer.answer == expected
    assert answer.insufficient_evidence is False
    assert [citation["chunk_id"] for citation in answer.citations] == [
        f"{model}-reference",
        f"{model}-range",
    ]
    assert trace["final_answer"]["answer_source"] == "deterministic_verified_ljx8000"


def test_verified_ljx8000_range_answer_rejects_conflicting_same_model_value():
    query = "For the LJ-X8200, what are the reference distance and Z-axis measurement range?"
    results = [
        _result(
            'Column headers: LJ-X8200; Row headers: Reference distance; Cell value: 245 mm 9.65"; Row: 1; Column: 6',
            chunk_id="correct-reference",
            chunk_type="table_record",
        ),
        _result(
            'Column headers: LJ-X8200; Row headers: Reference distance; Cell value: 72 mm 2.83"; Row: 4; Column: 6',
            chunk_id="conflicting-reference",
            chunk_type="table_record",
        ),
        _result(
            'Column headers: LJ-X8200; Row headers: Measurement range > Z-axis (height); Cell value: ±34 mm 1.34" (F.S.=68 mm 2.68"); Row: 2; Column: 6',
            chunk_id="range",
            chunk_type="table_record",
        ),
    ]

    answer, evidence = _concise_verified_ljx8000_answer(query, results)

    assert answer == ""
    assert evidence == []


@pytest.mark.parametrize("unsafe_variant", ["wrong_model", "non_table", "different_version"])
def test_verified_ljx8000_range_answer_requires_authoritative_same_version_rows(unsafe_variant):
    query = "For the LJ-S080, what are the reference distance and Z-axis measurement range?"
    reference_model = "LJ-S040" if unsafe_variant == "wrong_model" else "LJ-S080"
    reference_type = "atomic_text" if unsafe_variant == "non_table" else "table_record"
    range_version = "version-2" if unsafe_variant == "different_version" else "version-1"
    results = [
        _result(
            f'Column headers: {reference_model}; Row headers: Reference distance *1; Cell value: 160 mm 6.30"; Row: 1; Column: 5',
            chunk_id="reference",
            chunk_type=reference_type,
        ),
        _result(
            'Column headers: LJ-S080; Row headers: Measurement range Z; Cell value: ±23 mm ±0.91" (F.S.=46 mm 1.81"); Row: 2; Column: 5',
            chunk_id="range",
            chunk_type="table_record",
            document_version_id=range_version,
        ),
    ]

    answer, evidence = _concise_verified_ljx8000_answer(query, results)

    assert answer == ""
    assert evidence == []
