"""Real-document metadata isolation contracts.

These tests deliberately use parsed source segments from the CA-EN100U and
LJ-X8000 PDFs.  They exercise the evidence boundary only: no model calls,
database writes, index updates, or ingestion jobs are involved.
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
)
from tests.helpers import fixture_pdf_path, tmp_eval_small_pdf_path


@lru_cache(maxsize=None)
def _segments(path: str) -> tuple[MetadataSourceSegment, ...]:
    pdf_path = Path(path)
    parsed = parse_document(
        f"metadata-isolation::{pdf_path.name}",
        pdf_path.name,
        pdf_path.read_bytes(),
    )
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


def _ca() -> tuple[MetadataSourceSegment, ...]:
    return _segments(str(fixture_pdf_path("CA-EN100U_Datasheet.pdf")))


def _lj() -> tuple[MetadataSourceSegment, ...]:
    return _segments(
        str(tmp_eval_small_pdf_path("AS_151019_LJ-X8000_C_689092_KA_US_2055_2.pdf"))
    )


def _claim(**values: object) -> ScopedMetadataExtraction:
    return ScopedMetadataExtraction.model_validate({"entities": [values]})


def _segment_containing(segments: tuple[MetadataSourceSegment, ...], needle: str) -> MetadataSourceSegment:
    return next(segment for segment in segments if needle.casefold() in segment.text.casefold())


def test_ca_primary_identity_is_grounded_in_its_own_real_source():
    segments = _ca()
    source = _segment_containing(segments, "CA-EN100U")

    grounded = _ground_scoped_candidates(
        _claim(
            value="CA-EN100U",
            kind="product_model",
            relation="primary_product",
            source_quote="CA-EN100U",
        ),
        list(segments),
    )

    assert grounded
    assert grounded[0]["value"] == "CA-EN100U"
    assert grounded[0]["page_from"] == source.page_from
    assert grounded[0]["relation"] == "primary_product"


def test_lj_primary_identity_is_not_replaced_by_accessory_mentions():
    segments = _lj()
    source = _segment_containing(segments, "LJ-X8000")

    grounded = _ground_scoped_candidates(
        _claim(
            value="LJ-X8000",
            kind="product_model",
            relation="primary_product",
            source_quote="LJ-X8000",
        ),
        list(segments),
    )

    assert grounded
    assert grounded[0]["relation"] == "primary_product"
    assert grounded[0]["page_from"] == source.page_from


def test_lj_accessory_table_does_not_promote_ca_model_to_primary_identity():
    segments = _lj()
    accessory = _segment_containing(segments, "CA-EN100U")
    assert accessory.page_from == 33

    primary = _ground_scoped_candidates(
        _claim(
            value="CA-EN100U",
            kind="product_model",
            relation="primary_product",
            source_quote="CA-EN100U",
        ),
        list(segments),
    )

    assert primary == []


def test_lj_accessory_table_keeps_explicit_accessory_relationship_evidence():
    segments = _lj()
    accessory = _segment_containing(segments, "OP-66844")

    grounded = _ground_scoped_candidates(
        _claim(
            value="OP-66844",
            kind="part_number",
            relation="accessory_for",
            subject="CA-EN100U",
            source_quote=accessory.text,
        ),
        list(segments),
    )

    assert grounded
    assert grounded[0]["relation"] == "accessory_for"
    assert grounded[0]["subject"] == "CA-EN100U"
    assert grounded[0]["page_from"] == 33


def test_real_lj_version_table_cannot_be_relabelled_as_document_revision():
    segments = _lj()
    version_segment = _segment_containing(segments, "2.00")
    assert version_segment.page_from == 35

    forged_revision = _ground_scoped_candidates(
        _claim(
            value="2.00",
            kind="document_revision",
            relation="document_revision",
            source_quote=version_segment.text,
        ),
        list(segments),
    )

    assert forged_revision == []


def test_real_lj_version_evidence_retains_software_scope_and_page():
    evidence = _deterministic_version_evidence(list(_lj()), {"software_version"})
    by_value = {item["value"]: item for item in evidence}

    assert {"1.10", "2.00", "2.1.0.2"}.issubset(by_value)
    assert all(item["kind"] == "software_version" for item in by_value.values())
    assert all(item["type"] == "software" for item in by_value.values())
    assert all(item["page_from"] == 35 for item in by_value.values())


@pytest.mark.parametrize("wrong_document", ("CA-EN100U", "LJ-X8000"))
def test_primary_identity_claims_do_not_cross_documents(wrong_document: str):
    ca = _ca()
    lj = _lj()
    if wrong_document == "CA-EN100U":
        target, foreign = ca, lj
    else:
        target, foreign = lj, ca
    target_segment = _segment_containing(target, wrong_document)
    foreign_quote = target_segment.text

    assert _ground_scoped_candidates(
        _claim(
            value=wrong_document,
            kind="product_model",
            relation="primary_product",
            source_quote=foreign_quote,
        ),
        list(foreign),
    ) == []


def test_ambiguous_bare_version_statement_is_not_applicability_evidence():
    # The source page is the real LJ-X8000 version table page; the ambiguous
    # sentence is intentionally a separate excerpt on that same real page.
    real_lj_version_page = _segment_containing(_lj(), "2.00")
    ambiguous = MetadataSourceSegment(
        text="Firmware version is displayed on the status screen.",
        page_from=real_lj_version_page.page_from,
        page_to=real_lj_version_page.page_to,
        section_path=real_lj_version_page.section_path,
    )

    evidence = _deterministic_version_evidence([ambiguous], {"firmware_version", "software_version"})

    assert evidence == []


def test_missing_or_unquoted_page_evidence_cannot_create_identity():
    segments = _lj()
    assert _ground_scoped_candidates(
        _claim(
            value="LJ-X8000",
            kind="product_model",
            relation="primary_product",
            source_quote="LJ-X8000 appears in a different manual.",
        ),
        list(segments),
    ) == []

