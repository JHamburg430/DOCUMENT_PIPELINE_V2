"""Read-only metadata audit contracts over representative real PDFs.

These tests intentionally stay at the parser/metadata boundary. They do not
call Ollama, start services, write databases, or run ingestion jobs. Model
responses are represented only where needed to test the grounded reconciliation
contract; source text and page locations come from the real PDF fixtures.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pytest

from manuals_rag_parsers.docling_parser import parse_document
from manuals_rag_parsers.metadata import (
    MetadataSourceSegment,
    ScopedMetadataExtraction,
    _deterministic_version_evidence,
    _ground_scoped_candidates,
    _source_native_identifier_evidence,
    harvest_metadata_candidates,
)
from tests.helpers import fixture_pdf_path, tmp_eval_small_pdf_path


REAL_DOCUMENTS = (
    ("CA-EN100U_Datasheet.pdf", fixture_pdf_path, "CA-EN100U"),
    (
        "AS_151019_LJ-X8000_C_689092_KA_US_2055_2.pdf",
        tmp_eval_small_pdf_path,
        "LJ-X8000",
    ),
)


@lru_cache(maxsize=None)
def _real_segments(path: str) -> tuple[MetadataSourceSegment, ...]:
    pdf_path = Path(path)
    parsed = parse_document(f"metadata-audit::{pdf_path.name}", pdf_path.name, pdf_path.read_bytes())
    return tuple(
        MetadataSourceSegment(
            text=node.text_normalized,
            page_from=node.page_from,
            page_to=node.page_to,
            section_path=tuple(node.section_path_json),
        )
        for node in parsed.logical_nodes
        if node.text_normalized.strip()
    )


def _segments_for(name: str, resolver) -> tuple[MetadataSourceSegment, ...]:
    return _real_segments(str(resolver(name)))


@pytest.mark.parametrize("filename,resolver,expected_model", REAL_DOCUMENTS)
def test_real_documents_produce_grounded_identity_candidates_with_pages(filename, resolver, expected_model):
    segments = _segments_for(filename, resolver)

    candidates = harvest_metadata_candidates(list(segments))
    assert any(item["value"].casefold() == expected_model.casefold() for item in candidates)

    native = _source_native_identifier_evidence(list(segments))
    matching = [item for item in native if item["value"].casefold() == expected_model.casefold()]
    assert matching
    for claim in matching:
        assert claim["grounded"] is True
        assert claim["page_from"] is not None
        assert claim["page_to"] == claim["page_from"]
        assert claim["source_quote"]
        assert any(claim["source_quote"] in segment.text for segment in segments)


def test_real_lj_document_preserves_family_models_and_part_number_candidates():
    segments = _segments_for(REAL_DOCUMENTS[1][0], REAL_DOCUMENTS[1][1])
    candidates = harvest_metadata_candidates(list(segments))
    values = {item["value"].casefold() for item in candidates}

    assert "lj-x" in values
    assert {"lj-x8000", "lj-x8080"}.issubset(values)

    accessories = next(segment for segment in segments if segment.page_from == 33)
    assert "OP-66844" in accessories.text
    assert "CA-EN100U" in accessories.text
    grounded = _ground_scoped_candidates(
        ScopedMetadataExtraction.model_validate(
            {
                "entities": [
                    {
                        "value": "OP-66844",
                        "kind": "part_number",
                        "relation": "accessory_for",
                        "subject": "CA-EN100U",
                        "source_quote": accessories.text,
                    }
                ]
            }
        ),
        [accessories],
    )
    assert any(item["value"] == "OP-66844" and item["page_from"] == 33 for item in grounded)


def test_real_lj_software_versions_are_typed_and_page_grounded():
    segments = _segments_for(REAL_DOCUMENTS[1][0], REAL_DOCUMENTS[1][1])
    evidence = _deterministic_version_evidence(list(segments), {"software_version"})

    values = {item["value"] for item in evidence}
    assert {"1.10", "2.00", "2.1.0.2"}.issubset(values)
    assert all(item["kind"] == "software_version" for item in evidence)
    assert all(item["type"] == "software" for item in evidence)
    assert all(item["page_from"] == 35 for item in evidence)
    assert all(item["source_quote"] in next(segment.text for segment in segments if segment.page_from == 35) for item in evidence)


def test_real_documents_do_not_promote_numeric_content_to_firmware():
    for filename, resolver, _expected_model in REAL_DOCUMENTS:
        segments = _segments_for(filename, resolver)
        evidence = _deterministic_version_evidence(
            list(segments), {"firmware_version", "software_version"}
        )
        assert all(item["kind"] != "firmware_version" for item in evidence), filename


@pytest.mark.parametrize(
    ("text", "expected_kind", "expected_value"),
    (
        ("CV-X482 firmware version 6.0 or later is required.", "firmware_version", "6.0"),
        ("VisionEditor software version 5.1.0020 is supported.", "software_version", "5.1.0020"),
        ("Firmware version is displayed on the status screen.", None, None),
        ("The controller firmware must be updated before service.", None, None),
    ),
)
def test_version_applicability_present_absent_and_ambiguous_is_fail_closed(text, expected_kind, expected_value):
    segment = MetadataSourceSegment(text, page_from=7, page_to=7, section_path=("Compatibility",))
    evidence = _deterministic_version_evidence(
        [segment], {"firmware_version", "software_version"}
    )

    if expected_kind is None:
        assert evidence == []
    else:
        matching = [item for item in evidence if item["kind"] == expected_kind]
        assert [item["value"] for item in matching] == [expected_value]
        assert matching[0]["page_from"] == 7
        assert matching[0]["source_quote"] == text


def test_generic_conformance_version_is_not_promoted_to_firmware():
    segment = MetadataSourceSegment(
        "EtherNet/IP unit CB-NEP20E complies with Version.CT17 conformance test.",
        page_from=34,
        page_to=34,
        section_path=("Communication",),
    )
    extraction = ScopedMetadataExtraction.model_validate(
        {
            "entities": [
                {
                    "value": "CT17",
                    "kind": "firmware_version",
                    "type": "hardware",
                    "relation": "applies_to",
                    "subject": "CB-NEP20E",
                    "source_quote": segment.text,
                }
            ]
        }
    )
    assert _ground_scoped_candidates(extraction, [segment]) == []


def test_revision_and_applicability_remain_distinct_grounded_claims():
    segment = MetadataSourceSegment(
        "Document revision Rev. 3.2. CV-X482 firmware version 6.0 applies to the controller.",
        page_from=12,
        page_to=12,
        section_path=("Document control", "Compatibility"),
    )
    extraction = ScopedMetadataExtraction.model_validate(
        {
            "entities": [
                {
                    "value": "3.2",
                    "kind": "document_revision",
                    "relation": "document_revision",
                    "source_quote": "Document revision Rev. 3.2.",
                },
                {
                    "value": "6.0",
                    "kind": "firmware_version",
                    "type": "hardware",
                    "relation": "applies_to",
                    "subject": "CV-X482",
                    "source_quote": "CV-X482 firmware version 6.0 applies to the controller.",
                },
            ]
        }
    )

    grounded = _ground_scoped_candidates(extraction, [segment])
    by_kind = {item["kind"]: item for item in grounded}
    assert set(by_kind) == {"document_revision", "firmware_version"}
    assert by_kind["document_revision"]["value"] == "3.2"
    assert by_kind["firmware_version"]["value"] == "6.0"
    assert by_kind["firmware_version"]["type"] == "hardware"
    assert all(item["page_from"] == 12 for item in grounded)


def test_grounding_rejects_cross_document_quote_leakage():
    ca_segments = _segments_for(REAL_DOCUMENTS[0][0], REAL_DOCUMENTS[0][1])
    lj_segments = _segments_for(REAL_DOCUMENTS[1][0], REAL_DOCUMENTS[1][1])
    extraction = ScopedMetadataExtraction.model_validate(
        {
            "entities": [
                {
                    "value": "CA-EN100U",
                    "kind": "product_model",
                    "relation": "primary_product",
                    "source_quote": "CA-EN100U",
                }
            ]
        }
    )

    assert _ground_scoped_candidates(extraction, list(ca_segments))
    assert _ground_scoped_candidates(extraction, list(lj_segments)) == []


def test_grounding_rejects_unquoted_identity_and_missing_page_provenance():
    extraction = ScopedMetadataExtraction.model_validate(
        {
            "entities": [
                {
                    "value": "CV-X999",
                    "kind": "product_model",
                    "relation": "primary_product",
                    "source_quote": "CV-X999 appears in another manual.",
                }
            ]
        }
    )
    segment = MetadataSourceSegment("CV-X482 vision controller", page_from=None, page_to=None)

    assert _ground_scoped_candidates(extraction, [segment]) == []
