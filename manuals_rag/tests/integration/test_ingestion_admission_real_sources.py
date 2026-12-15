"""Admission gates for real source-repair, OCR, and encrypted-PDF cases.

These tests intentionally stop before the worker, Postgres, Qdrant, Ollama,
and the UI.  They use source PDFs that are already present on this checkout
and exercise the same parse -> normalize -> chunk -> admission path used by
ingestion.  A source is never admitted merely because a PDF can be opened:
it must produce grounded, page-addressable retrieval chunks.
"""

from __future__ import annotations

import os
from itertools import permutations
from pathlib import Path

import pytest

fitz = pytest.importorskip("fitz")

from apps.worker_ingest.main import _metadata_source_segments, _validate_chunk_materialization
from manuals_rag_chunking.hierarchical import build_chunks
from manuals_rag_evals.pipeline_health import (
    check_materialization_stage,
    classify_fixture_information,
)
from manuals_rag_normalizers.normalize import normalize_nodes
from manuals_rag_parsers.docling_parser import _fallback_parse, parse_document
from manuals_rag_parsers.metadata import (
    _dedupe_evidence,
    _filename_grounded_identifier_evidence,
    _focused_model_column_claims,
    _literal_deterministic_model_column_claim_is_confirmed,
    _values_for_routing,
    reconcile_metadata_claims,
    verify_metadata_claims,
)
from tests.helpers import fixture_pdf_path, tmp_eval_small_pdf_path


CHECKOUT_ROOT = Path(__file__).resolve().parents[3]
CA_DATASHEET = fixture_pdf_path("CA-EN100U_Datasheet.pdf")
LJ_MANUAL = tmp_eval_small_pdf_path("AS_151019_LJ-X8000_C_689092_KA_US_2055_2.pdf")


def _real_corpus_root() -> Path | None:
    configured = os.environ.get("RAG_REAL_PDF_ROOT")
    candidates = [
        Path(configured) if configured else None,
        CHECKOUT_ROOT.parent / "Document_Pipeline_V2" / "Technical_Documents" / "Keyence",
        CHECKOUT_ROOT / "Technical_Documents" / "Keyence",
    ]
    return next(
        (
            candidate
            for candidate in candidates
            if candidate and candidate.is_dir() and any(candidate.glob("*.pdf"))
        ),
        None,
    )


def _metadata(path: Path) -> dict[str, object]:
    model = "LJ-X8000" if "LJ-X8000" in path.name else "CA-EN100U"
    family = "LJ-X" if model == "LJ-X8000" else "CA"
    return {
        "tenant_id": "admission-test-tenant",
        "corpus_id": "admission-test-corpus",
        "title": path.stem,
        "source_filename": path.name,
        "document_kind": "manual",
        "manufacturer": "Keyence",
        "product_family": family,
        "product_families": [family],
        "product_model": model,
        "product_models": [model],
        "part_numbers": [],
        "protocol_terms": [],
        "settings": [],
        "parameters": [],
        "document_topics": ["specifications"],
        "language": "en",
        "visibility_scope": "internal",
        "permissions_tags": [],
        "version_label": "admission-test",
        "revision_date": None,
        "ingest_run_id": "admission-test",
        "parse_profile": "standard_manual",
        "ocr_used": False,
        "is_active": True,
    }


def _materialize(path: Path, *, version_id: str) -> tuple[object, list[object], list[object]]:
    parsed = parse_document(f"admission-{path.stem}", path.name, path.read_bytes())
    normalized = normalize_nodes(parsed.logical_nodes)
    chunks = build_chunks(
        source_document_id=f"source-{path.stem}",
        document_version_id=version_id,
        title=path.stem,
        nodes=normalized,
        metadata=_metadata(path),
    )
    return parsed, normalized, chunks


def _make_authenticated_encrypted_copy(source: Path, target: Path) -> None:
    """Create a disposable encrypted copy without changing the real source."""
    document = fitz.open(stream=source.read_bytes(), filetype="pdf")
    try:
        document.save(
            str(target),
            encryption=fitz.PDF_ENCRYPT_AES_256,
            owner_pw="admission-owner-only",
            user_pw="admission-user",
            garbage=4,
            deflate=True,
        )
    finally:
        document.close()


def _repair_authenticated_copy(source: Path, target: Path) -> None:
    """Repair only the disposable copy by authenticating and removing encryption."""
    encrypted = fitz.open(str(source))
    try:
        assert encrypted.is_encrypted
        assert encrypted.authenticate("admission-user")
        encrypted.save(str(target), encryption=fitz.PDF_ENCRYPT_NONE, garbage=4, deflate=True)
    finally:
        encrypted.close()


def test_recoverable_real_manual_passes_admission_with_grounded_chunks():
    parsed, normalized, chunks = _materialize(LJ_MANUAL, version_id="recoverable-real")
    classification = classify_fixture_information(LJ_MANUAL, parsed)
    result = check_materialization_stage(LJ_MANUAL, parsed, normalized, chunks)

    assert classification["classification"] == "valid"
    assert classification["encrypted"] is False
    assert classification["low_information"] is False
    assert result.status == "pass", result.error
    assert result.details["admitted_to_retrieval"] is True
    assert result.details["chunk_count"] == len(chunks) > 0
    _validate_chunk_materialization(chunks=chunks, normalized_nodes=normalized, page_count=parsed.page_count)


def test_lj_x8000_67_node_fallback_preserves_identity_and_model_table_evidence(monkeypatch):
    parsed = _fallback_parse("metadata-fallback-contract", LJ_MANUAL.read_bytes())
    normalized = normalize_nodes(parsed.logical_nodes)
    segments = _metadata_source_segments(normalized)

    assert len(parsed.logical_nodes) == len(normalized) == 67
    assert any(
        segment.page_from == 48
        and "Copyright © 2025 KEYENCE CORPORATION. All rights reserved." in segment.text
        for segment in segments
    )
    expected_models = {
        "CA-E200LJ",
        "LJ-S015",
        "LJ-S025",
        "LJ-S040",
        "LJ-S080",
        "LJ-S160",
        "LJ-S320",
        "LJ-S640",
        "LJ-V7020",
        "LJ-V7020B",
        "LJ-V7020K",
        "LJ-V7020KB",
        "LJ-V7060",
        "LJ-V7060B",
        "LJ-V7060K",
        "LJ-V7060KB",
        "LJ-V7080",
        "LJ-V7080B",
        "LJ-V7200",
        "LJ-V7200B",
        "LJ-V7300",
        "LJ-V7300B",
        "LJ-X8000A",
        "LJ-X8000E",
        "LJ-X8002",
        "LJ-X8020",
        "LJ-X8060",
        "LJ-X8080",
        "LJ-X8200",
        "LJ-X8300",
        "LJ-X8400",
        "LJ-X8900",
        "XG-X2902LJ",
    }
    structural_claims = _focused_model_column_claims(LJ_MANUAL.name, segments)
    assert {str(item["value"]) for item in structural_claims} == expected_models
    assert len(expected_models) == 33
    assert {item["relation"] for item in structural_claims} == {"mentioned"}
    assert all(
        _literal_deterministic_model_column_claim_is_confirmed(item)
        for item in structural_claims
    )

    # Reproduce the live CA-E200LJ collision: a model emits both a primary and
    # external role before the deterministic table claim is merged. Structural
    # provenance must survive first-seen dedupe and must not become conflicting.
    ca_structural = next(item for item in structural_claims if item["value"] == "CA-E200LJ")
    upload_identity = _filename_grounded_identifier_evidence(LJ_MANUAL.name, segments)
    assert {item["value"] for item in upload_identity} == {"LJ-X8000"}
    model_primary = {
        **ca_structural,
        "relation": "primary_product",
        "source_quote": "CA-E200LJ",
        "source_method": "page_aware_model_extraction",
        "confidence": 0.95,
    }
    model_external = {
        **ca_structural,
        "relation": "external_reference",
        "source_quote": "When connected to a CA-E200LJ",
        "source_method": "page_aware_model_extraction",
        "confidence": 0.95,
    }
    monkeypatch.setattr(
        "manuals_rag_parsers.metadata.chat_json",
        lambda **kwargs: ({"entities": []}, "{}"),
    )
    non_ca_structural = [item for item in structural_claims if item is not ca_structural]
    for collision_order in permutations([model_primary, model_external, ca_structural]):
        claims = reconcile_metadata_claims(
            _dedupe_evidence([*collision_order, *non_ca_structural, *upload_identity])
        )
        verified = verify_metadata_claims(LJ_MANUAL.name, claims, segments)
        confirmed_ledger = {
            str(item["value"])
            for item in verified
            if item["kind"] == "product_model"
            and item["relation"] == "mentioned"
            and item["verification_status"] == "confirmed"
            and item["source_method"] == "deterministic_model_column"
        }
        confirmed_primary = {
            str(item["value"])
            for item in verified
            if item["kind"] == "product_model"
            and item["relation"] == "primary_product"
            and item["verification_status"] == "confirmed"
        }
        assert confirmed_ledger == expected_models
        assert confirmed_primary == set()
        assert _values_for_routing(verified, "product_model") == ["LJ-X8000"]


def test_repaired_copy_of_real_manual_passes_after_encryption_is_removed(tmp_path: Path):
    encrypted_path = tmp_path / "lj-x8000.encrypted.pdf"
    repaired_path = tmp_path / "lj-x8000.repaired.pdf"
    _make_authenticated_encrypted_copy(LJ_MANUAL, encrypted_path)
    _repair_authenticated_copy(encrypted_path, repaired_path)

    encrypted_info = fitz.open(str(encrypted_path))
    try:
        assert encrypted_info.is_encrypted
    finally:
        encrypted_info.close()

    parsed, normalized, chunks = _materialize(repaired_path, version_id="repaired-real")
    result = check_materialization_stage(repaired_path, parsed, normalized, chunks)
    assert classify_fixture_information(repaired_path, parsed)["classification"] == "valid"
    assert result.status == "pass", result.error
    assert result.details["admitted_to_retrieval"] is True
    assert chunks


def test_unrecoverable_low_information_source_fails_closed_with_diagnostics():
    parsed, normalized, chunks = _materialize(CA_DATASHEET, version_id="unrecoverable-ca")
    classification = classify_fixture_information(CA_DATASHEET, parsed)
    result = check_materialization_stage(CA_DATASHEET, parsed, normalized, chunks)

    assert classification["low_information"] is True
    assert classification["classification"] in {"low_information", "encrypted_low_information"}
    assert result.status == "fail"
    assert result.details["admitted_to_retrieval"] is False
    assert result.details["extracted_chars"] < 1000
    assert result.details["logical_node_count"] > 0
    assert "INGESTION_NO_RETRIEVAL_CHUNKS" in (result.error or "")
    assert "source produced no answer-bearing retrieval chunks" in (result.error or "")
    with pytest.raises(ValueError, match="INGESTION_NO_RETRIEVAL_CHUNKS"):
        _validate_chunk_materialization(chunks=chunks, normalized_nodes=normalized, page_count=parsed.page_count)


def test_ocr_required_real_source_is_not_admitted_without_recovered_text():
    candidates = [CA_DATASHEET]
    root = _real_corpus_root()
    if root:
        candidates.extend(sorted(root.glob("*.pdf")))

    ocr_candidate = None
    for path in candidates:
        if not path.exists():
            continue
        try:
            with fitz.open(str(path)) as document:
                text_chars = sum(len(page.get_text("text").strip()) for page in document)
                image_count = sum(len(page.get_images(full=True)) for page in document)
        except Exception:
            continue
        if text_chars < 1000 and image_count > 0:
            ocr_candidate = path
            break
    if ocr_candidate is None:
        pytest.skip("no real image-heavy, low-text PDF is available for OCR admission coverage")

    parsed, normalized, chunks = _materialize(ocr_candidate, version_id="ocr-required")
    classification = classify_fixture_information(ocr_candidate, parsed)
    result = check_materialization_stage(ocr_candidate, parsed, normalized, chunks)

    assert classification["low_information"] is True
    assert result.status == "fail"
    assert result.details["admitted_to_retrieval"] is False
    assert "INGESTION_NO_RETRIEVAL_CHUNKS" in (result.error or "")
    # The diagnostic must tell the operator what evidence is missing rather
    # than silently treating the image-only source as a valid manual.
    assert "answer-bearing retrieval chunks" in (result.error or "")


def test_encrypted_source_without_successful_repair_remains_closed(tmp_path: Path):
    encrypted_path = tmp_path / "ca-en100u.encrypted.pdf"
    _make_authenticated_encrypted_copy(CA_DATASHEET, encrypted_path)
    with fitz.open(str(encrypted_path)) as document:
        assert document.is_encrypted
        assert document.needs_pass

    # The parser has no password channel.  It must reject the source before
    # creating logical nodes/chunks rather than indexing a partial result.
    with pytest.raises(Exception) as exc_info:
        parse_document("encrypted-unrepaired", encrypted_path.name, encrypted_path.read_bytes())
    diagnostic = str(exc_info.value).casefold()
    assert any(term in diagnostic for term in ("password", "encrypted", "not valid", "closed"))
