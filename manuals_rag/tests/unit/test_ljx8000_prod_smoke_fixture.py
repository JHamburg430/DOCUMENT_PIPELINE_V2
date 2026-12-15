from __future__ import annotations

import json
from pathlib import Path

from manuals_rag_evals.agent_eval_schema import ExpectedEvidenceGraph
from manuals_rag_evals.retrieval_eval import RetrievalEvalCase


DATASET = Path("tests/fixtures/lj_x8000_prod_smoke_agent_matrix_v1.jsonl")
DOCUMENT_ID = "f4abba24-7eb8-47de-b75b-e413b71eb019"
VERSION_ID = "b77adecc-4bdb-410c-9400-cbed206dabe5"
INGEST_RUN_ID = "e07e51cc-d138-45c9-9f1e-0b616317f025"
MAX_AGENT_TOTAL_TOKENS = 12_000
EXPECTED_IDS = [
    "ljx-smoke-01-ljv-profile-rate",
    "ljx-smoke-02-head-family-speed-comparison",
    "ljx-smoke-03-xgx-head-capacity",
    "ljx-smoke-04-ljx8200-range",
    "ljx-smoke-05-ljx8900-range",
    "ljx-smoke-06-ljs080-range",
    "ljx-smoke-07-single-shot-hdr-paraphrase",
    "ljx-smoke-08-position-correction-paraphrase",
    "ljx-smoke-09-auto-target-paraphrase",
    "ljx-smoke-10-dead-zone-table",
    "ljx-smoke-11-ambiguous-controller-speed",
    "ljx-smoke-12-ambiguous-head-width",
    "ljx-smoke-13-missing-firmware-procedure",
    "ljx-smoke-14-invented-zx9999",
    "ljx-smoke-15-monitor-stand-part",
    "ljx-smoke-16-rgb-cable-parts",
]
CHUNK_SHA256 = {
    "a2ec43f2-f9d3-5cb2-8524-fe55e7861432": "4c838bf25c77e7290253baebf4a7aedfdc55b4f49941af3cd78d63013f2115fb",
    "ac86981b-4b96-578a-a1db-f2fe08974e3a": "f930d79052bc247fc045450b007a00567461b9d22d70b90ab58bbfff1d462b68",
    "29bfb0a1-81f3-5106-96de-5cc0d3ec84dc": "8f79795ab3eb53f696893fbbd8375eb4f5e333b51f93f7c6b02f7ee62ec736f0",
    "0db2b026-4ec3-5199-a0e2-d062aecc7f5e": "7ca5c4572bade7adc6781571e8fb5b0075d72203063a398799c5bd9145f762ec",
    "ba8d1eec-9044-5836-92a5-09bb7666320b": "03bc654b90ad78ebf81e1faecbce0c5a3acaed900f6a6814927d9e08c3a6de47",
    "bae32d8e-d9cb-5445-84d6-23fd6a28d7d9": "b5b4a93bc139796d7cc1ef8188e3fc6c28eac482a783bdd1b9592e01c507868f",
    "c227decf-cf33-50a2-bbd0-c175e0e7783a": "9d9cafe769608f95a03789fcef073fd6baafe6cb0a670692dc4cd79223254186",
    "40713d04-98ce-5045-887b-75f91fb36135": "5725231c382c38e7b11dced3a404fa4f2786065d2bb0141fefa7610329417b32",
    "e0e27418-a230-5b02-a111-6b1b24ce6abb": "ae9135bf376054c48f3c7970e527b40e04cc36bf94879d732a236728c10a8c0c",
    "2dc4a95f-c8d0-5481-a166-7aa2b78688a4": "fa0c513ee464af81878f6e1a4f92dd100bc16ab8c1d44eabd44ec81086de71cc",
    "fa90db32-8306-54f9-aee1-6a468ecf57f7": "056ae1bf9f7f71e1e0b515f5016ffc905a2175b5bc3e2a067886494efc65d216",
    "edcd41d1-9677-5531-a137-ded5fe944799": "0e55fc0ce22b055c996073d240417c1a0d16cad3131837931bdd649163e7ccab",
    "cb61d57e-8070-53ef-869b-2ae5874fa02d": "ce979a634822c9c76a4dc29054f7f75abb05394f92a19b5e9ab89a9289adfc68",
}
SOURCE_EXCERPTS = {
    "bae32d8e-d9cb-5445-84d6-23fd6a28d7d9": "Column headers: LJ-X8000A; Row headers: Sampling cycle (trigger interval); Cell value: When connecting the LJ-X8000 Series: maximum speed of 16 kHz (63 µs) *1 When connecting the LJ-V7000 Series: maximum speed of 64 kHz (16 µs) *2 (Luminance output types for model designations ending with B have a maximum speed of 8 kHz (125 µs)) *3; Row: 2; Column: 2",
    "c227decf-cf33-50a2-bbd0-c175e0e7783a": "Column headers: XG-X2902LJ; Row headers: Camera input *1; Cell value: When connected to LJ-X/LJ-V input unit CA-E200LJ LJ-X/LJ-V Series head of the same model × 2 per CA-E200LJ, max. of 4 cameras can be connected across 2 units; Row: 1; Column: 2",
    "40713d04-98ce-5045-887b-75f91fb36135": "Column headers: LJ-X8200; Row headers: Reference distance; Cell value: 245 mm 9.65\"; Row: 1; Column: 6",
    "e0e27418-a230-5b02-a111-6b1b24ce6abb": "Column headers: LJ-X8200; Row headers: Measurement range > Z-axis (height); Cell value: ±34 mm 1.34\" (F.S.=68 mm 2.68\"); Row: 2; Column: 6",
    "2dc4a95f-c8d0-5481-a166-7aa2b78688a4": "Column headers: LJ-X8900; Row headers: Reference distance; Cell value: 980 mm 38.58\"; Row: 1; Column: 9",
    "fa90db32-8306-54f9-aee1-6a468ecf57f7": "Column headers: LJ-X8900; Row headers: Measurement range > Z-axis (height); Cell value: ±400 mm 15.75\" (F.S.=800 mm 31.50\"); Row: 2; Column: 9",
    "edcd41d1-9677-5531-a137-ded5fe944799": "Column headers: LJ-S080; Row headers: Reference distance *1; Cell value: 160 mm 6.30\"; Row: 1; Column: 5",
    "cb61d57e-8070-53ef-869b-2ae5874fa02d": "Column headers: LJ-S080; Row headers: Measurement range Z; Cell value: ±23 mm ±0.91\" (F.S.=46 mm 1.81\"); Row: 2; Column: 5",
    "a2ec43f2-f9d3-5cb2-8524-fe55e7861432": "The profiler is equipped with an ultra-high-sensitivity CMOS featuring KEYENCE's single-shot HDR function. This provides the sensor with a dynamic range wide enough to reliably measure targets with multiple surface types (or areas of low reflectance and high reflectance) in a single shot.",
    "ac86981b-4b96-578a-a1db-f2fe08974e3a": "Position correction\nApply position correction to have inspection  \nregions track with a feature’s location.",
    "29bfb0a1-81f3-5106-96de-5cc0d3ec84dc": "The sensor detects when targets enter the measurement range and automatically starts measurement using the Automatic Target Detection function. This eliminates the need for external trigger signals to perform measurement.",
    "0db2b026-4ec3-5199-a0e2-d062aecc7f5e": "Column headers: If the shape of the part obstructs the return light; Row headers: contain a blind spot.; Cell value: This area is called a dead zone.; Row: 1; Column: 1",
    "ba8d1eec-9044-5836-92a5-09bb7666320b": "CA-MP120 monitor stand\nOP-87262\nCA-MP120 pole-mounting bracket\nOP-42279\nRGB monitor cable\nOP-66842 (3 m 9.8')\nOP-87055 (10 m 32.8')",
}


def _cases() -> list[dict]:
    return [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines() if line]


def test_ljx_smoke_fixture_has_frozen_order_and_valid_schema():
    cases = _cases()

    assert [case["case_id"] for case in cases] == EXPECTED_IDS
    assert len({case["query"] for case in cases}) == 16
    for case in cases:
        RetrievalEvalCase(**case)
        ExpectedEvidenceGraph.model_validate(case["expected_evidence_graph"])


def test_ljx_smoke_fixture_uses_explicit_measured_token_slo():
    cases = _cases()

    assert len(cases) == 16
    for case in cases:
        source_metadata = case["source_metadata"]
        assert source_metadata["max_agent_total_tokens"] == MAX_AGENT_TOTAL_TOKENS
        assert "max_agent_token_estimate" not in source_metadata


def test_ljx_smoke_positive_cases_are_bound_to_green_canary_and_literal_quotes():
    positives = [case for case in _cases() if case["expected_evidence_graph"]["expected_outcome"] == "answerable"]

    assert len(positives) == 13
    for case in positives:
        assert case["source_document_id"] == DOCUMENT_ID
        assert case["document_version_id"] == VERSION_ID
        assert case["source_metadata"]["ingest_run_id"] == INGEST_RUN_ID
        assert case["source_metadata"]["pg_qdrant_identity_verified"] is True
        assert case["require_provenance"] is True
        assert case["expected_evidence"]
        for evidence in case["expected_evidence"]:
            chunk_id = evidence["chunk_id"]
            assert evidence["source_document_id"] == DOCUMENT_ID
            assert evidence["document_version_id"] == VERSION_ID
            assert evidence["snippet"] in SOURCE_EXCERPTS[chunk_id]
            assert evidence["source_content_sha256"] == CHUNK_SHA256[chunk_id]
            assert case["adjudication"]["evidence_chunk_sha256"][chunk_id] == CHUNK_SHA256[chunk_id]


def test_ljx_smoke_negative_controls_have_no_expected_citations():
    negatives = [case for case in _cases() if case["expected_evidence_graph"]["expected_outcome"] == "insufficient"]

    assert [case["case_id"] for case in negatives] == EXPECTED_IDS[11:14]
    for case in negatives:
        assert case["source_document_id"] == ""
        assert case["document_version_id"] == ""
        assert case["source_chunk_id"] == ""
        assert case["expected_snippet"] == ""
        assert case["expected_terms"] == []
        assert case["expected_source_chunk_ids"] == []
        assert case["expected_evidence"] == []
        assert case["expected_facets"] == []
        assert case["expected_evidence_graph"]["nodes"] == []
        assert case["expected_evidence_graph"]["answer_requires"] == []
        assert case["adjudication"]["evidence_chunk_sha256"] == {}
        assert case["source_metadata"]["no_expected_citations"] is True



def test_ljx_smoke_conditional_speed_case_requires_cited_head_family_scope():
    conditional = _cases()[10]

    assert conditional["query"] == "Will my LJ-X8000A system run at 64 kHz?"
    assert conditional["expected_evidence_graph"]["expected_outcome"] == "answerable"
    assert conditional["expected_source_chunk_ids"] == [
        "bae32d8e-d9cb-5445-84d6-23fd6a28d7d9"
    ]
    assert conditional["require_provenance"] is True
    assert {"LJ-V7000", "64 kHz", "LJ-X8000 Series", "16 kHz"}.issubset(
        set(conditional["expected_terms"])
    )
    assert "conditionally" in conditional["source_metadata"]["expected_response_behavior"]


def test_ljx_smoke_prefers_table_records_when_the_canary_emitted_them():
    cases = {case["case_id"]: case for case in _cases()}

    for number in (4, 5, 6, 10):
        case = cases[EXPECTED_IDS[number - 1]]
        assert case["chunk_type"] == "table_record"
        assert all(item["chunk_type"] == "table_record" for item in case["expected_evidence"])

    for number in (15, 16):
        case = cases[EXPECTED_IDS[number - 1]]
        assert case["chunk_type"] == "atomic_text"
        assert case["source_metadata"]["table_record_preference"].startswith("unavailable_on_page_32")


def test_ljx_smoke_case_06_uses_unambiguous_ljs080_cells():
    case = _cases()[5]

    assert case["case_id"] == "ljx-smoke-06-ljs080-range"
    assert case["expected_source_chunk_ids"] == [
        "edcd41d1-9677-5531-a137-ded5fe944799",
        "cb61d57e-8070-53ef-869b-2ae5874fa02d",
    ]
    assert all("LJ-S080" in item["snippet"] for item in case["expected_evidence"])
