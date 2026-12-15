"""Offline ingestion contracts for the stages that must agree before persistence.

These tests intentionally stop before Postgres, object storage, Ollama, and
Qdrant. They exercise the deterministic source-to-chunk contract on real PDFs,
so a parser or chunking change cannot be hidden behind a successful worker run.
"""

from __future__ import annotations

from collections import Counter

import pytest

from apps.worker_ingest.main import _build_procedure_evidence_graph, _validate_chunk_materialization
from manuals_rag_chunking.hierarchical import build_chunks
from manuals_rag_evals.pipeline_health import (
    check_chunk_quality_stage,
    check_materialization_stage,
    check_page_provenance_stage,
    classify_fixture_information,
)
from manuals_rag_normalizers.normalize import normalize_nodes
from manuals_rag_parsers.docling_parser import parse_document
from manuals_rag_schemas.enums import NodeType
from tests.helpers import fixture_pdf_path, tmp_eval_small_pdf_path


REAL_PDFS = (tmp_eval_small_pdf_path("AS_151019_LJ-X8000_C_689092_KA_US_2055_2.pdf"),)
LOW_INFORMATION_PDFS = (fixture_pdf_path("CA-EN100U_Datasheet.pdf"),)


def _metadata(pdf_path):
    return {
        "tenant_id": "contract-tenant",
        "corpus_id": "contract-corpus",
        "title": pdf_path.stem,
        "source_filename": pdf_path.name,
        "document_kind": "manual",
        "manufacturer": "Keyence",
        "product_family": "LJ-X" if "LJ-X" in pdf_path.name else "CA",
        "product_model": "LJ-X8000" if "LJ-X" in pdf_path.name else "CA-EN100U",
        "product_models": ["LJ-X8000"] if "LJ-X" in pdf_path.name else ["CA-EN100U"],
        "product_families": ["LJ-X"] if "LJ-X" in pdf_path.name else ["CA"],
        "part_numbers": [],
        "protocol_terms": [],
        "settings": [],
        "parameters": [],
        "document_topics": ["specifications"],
        "language": "en",
        "visibility_scope": "internal",
        "permissions_tags": [],
        "version_label": "contract",
        "revision_date": None,
        "ingest_run_id": "ingestion-contract",
        "parse_profile": "standard_manual",
        "ocr_used": False,
        "is_active": True,
    }


@pytest.mark.parametrize("pdf_path", REAL_PDFS, ids=lambda path: path.name)
def test_real_pdf_ingestion_stages_preserve_identity_pages_and_structured_source(pdf_path):
    parsed = parse_document(f"contract-{pdf_path.stem}", pdf_path.name, pdf_path.read_bytes())
    assert parsed.page_count > 0
    assert parsed.logical_nodes
    assert len({node.id for node in parsed.logical_nodes}) == len(parsed.logical_nodes)

    provenance = check_page_provenance_stage(parsed)
    assert provenance.status == "pass", provenance.error
    assert all(1 <= node.page_from <= parsed.page_count for node in parsed.logical_nodes)
    assert all(node.page_to >= node.page_from for node in parsed.logical_nodes)
    assert all((node.text_normalized or node.text_raw).strip() for node in parsed.logical_nodes)

    table_nodes = [node for node in parsed.logical_nodes if node.node_type == NodeType.table and node.table_json]
    if "LJ-X8000" in pdf_path.name:
        assert table_nodes, "Table-bearing representative lost all structured table nodes"
        assert all(node.table_json.get("headers") or node.table_json.get("cells") for node in table_nodes)


@pytest.mark.parametrize("pdf_path", REAL_PDFS, ids=lambda path: path.name)
def test_real_pdf_ingestion_materializes_answer_bearing_chunks_and_grounded_graph(pdf_path):
    parsed = parse_document(f"contract-{pdf_path.stem}", pdf_path.name, pdf_path.read_bytes())
    normalized = normalize_nodes(parsed.logical_nodes)
    metadata = _metadata(pdf_path)
    chunks = build_chunks(
        source_document_id=f"source-{pdf_path.stem}",
        document_version_id=f"version-{pdf_path.stem}",
        title=pdf_path.stem,
        nodes=normalized,
        metadata=metadata,
    )
    assert chunks
    assert len({chunk.id for chunk in chunks}) == len(chunks)
    assert all(chunk.content.strip() for chunk in chunks)
    assert all(1 <= chunk.page_from <= parsed.page_count for chunk in chunks)
    assert all(chunk.page_to >= chunk.page_from for chunk in chunks)

    structured_nodes = [
        node for node in normalized
        if node.node_type in {NodeType.table, NodeType.spec, NodeType.procedure_step, NodeType.warning}
    ]
    linked_node_ids = {node_id for chunk in chunks for node_id in chunk.logical_node_ids_json}
    assert structured_nodes
    assert {node.id for node in structured_nodes} <= linked_node_ids
    _validate_chunk_materialization(chunks=chunks, normalized_nodes=normalized, page_count=parsed.page_count)

    graph = _build_procedure_evidence_graph(chunks=chunks, metadata=metadata)
    graph_nodes = {str(node["id"]): node for node in graph["nodes"]}
    assert graph.get("source_grounded") is True
    assert all(edge["from"] in graph_nodes and edge["to"] in graph_nodes for edge in graph["edges"])
    assert all(
        int(node["pages"][0]) >= 1 and int(node["pages"][1]) <= parsed.page_count
        for node in graph["nodes"]
        if node.get("type") == "evidence" and node.get("pages")
    )

    quality = check_chunk_quality_stage(chunks)
    assert quality.status == "pass", quality.error
    assert quality.details["chunk_count"] == len(chunks)
    materialization = check_materialization_stage(pdf_path, parsed, normalized, chunks)
    assert materialization.status == "pass", materialization.error
    assert materialization.details["classification"] == "valid"


def test_ingestion_contract_has_bounded_chunk_density_and_multiple_pages():
    pdf_path = REAL_PDFS[0]
    parsed = parse_document("contract-density", pdf_path.name, pdf_path.read_bytes())
    normalized = normalize_nodes(parsed.logical_nodes)
    chunks = build_chunks(
        source_document_id="density-source",
        document_version_id="density-version",
        title=pdf_path.stem,
        nodes=normalized,
        metadata=_metadata(pdf_path),
    )
    per_page = Counter(chunk.page_from for chunk in chunks)
    assert len(per_page) >= 5
    assert max(per_page.values()) < 200


@pytest.mark.parametrize("pdf_path", LOW_INFORMATION_PDFS, ids=lambda path: path.name)
def test_low_information_or_encrypted_pdf_is_distinguished_and_fails_closed(pdf_path):
    parsed = parse_document("contract-low-information", pdf_path.name, pdf_path.read_bytes())
    normalized = normalize_nodes(parsed.logical_nodes)
    chunks = build_chunks(
        source_document_id="low-information-source",
        document_version_id="low-information-version",
        title=pdf_path.stem,
        nodes=normalized,
        metadata=_metadata(pdf_path),
    )
    classification = classify_fixture_information(pdf_path, parsed)
    # This fixture is intentionally low-information.  Its encryption flag is
    # environment/parser dependent, so the admission contract must key off the
    # observed extraction quality rather than assume encryption.
    assert classification["encrypted"] in {True, False}
    assert classification["low_information"] is True
    assert classification["classification"] in {"low_information", "encrypted_low_information"}
    assert chunks == []
    materialization = check_materialization_stage(pdf_path, parsed, normalized, chunks)
    assert materialization.status == "fail"
    assert materialization.details["admitted_to_retrieval"] is False
    assert "INGESTION_NO_RETRIEVAL_CHUNKS" in materialization.error
    with pytest.raises(ValueError, match="INGESTION_NO_RETRIEVAL_CHUNKS"):
        _validate_chunk_materialization(chunks=chunks, normalized_nodes=normalized, page_count=parsed.page_count)


def test_empty_chunk_quality_cannot_pass():
    result = check_chunk_quality_stage([])
    assert result.status == "fail"
    assert "INGESTION_NO_RETRIEVAL_CHUNKS" in (result.error or "")
