"""Offline real-source parser-to-graph regressions.

The module is skipped when the existing environment lacks PyMuPDF; it never
installs the dependency or substitutes a synthetic parser result.
"""

from __future__ import annotations

from pathlib import Path

import pytest

fitz = pytest.importorskip("fitz")

from apps.worker_ingest.main import _build_procedure_evidence_graph
from manuals_rag_chunking.hierarchical import build_chunks
from manuals_rag_normalizers.normalize import normalize_nodes
from manuals_rag_parsers.docling_parser import parse_document
from tests.helpers import fixture_pdf_path, tmp_eval_small_pdf_path


def _metadata(path: Path) -> dict[str, object]:
    model = path.stem
    return {
        "title": model,
        "source_filename": path.name,
        "document_kind": "manual",
        "product_family": "audit-fixture",
        "product_families": ["audit-fixture"],
        "product_model": model,
        "product_models": [model],
        "part_numbers": [],
        "protocol_terms": [],
        "settings": [],
    }


def test_real_source_provenance_survives_parser_normalizer_chunker_and_graph():
    source = tmp_eval_small_pdf_path("AS_151019_LJ-X8000_C_689092_KA_US_2055_2.pdf")
    parsed = parse_document("checklist-source", source.name, source.read_bytes())
    normalized = normalize_nodes(parsed.logical_nodes)
    metadata = _metadata(source)
    chunks = build_chunks(
        source_document_id="checklist-document",
        document_version_id="checklist-version",
        title=source.stem,
        nodes=normalized,
        metadata=metadata,
    )
    graph = _build_procedure_evidence_graph(chunks=chunks, metadata=metadata)

    assert parsed.page_count > 1
    assert normalized and chunks
    node_by_id = {node.id: node for node in normalized}
    for chunk in chunks:
        assert chunk.document_version_id == "checklist-version"
        assert 1 <= chunk.page_from <= chunk.page_to <= parsed.page_count
        assert chunk.logical_node_ids_json
        linked = [node_by_id[node_id] for node_id in chunk.logical_node_ids_json if node_id in node_by_id]
        assert linked
        assert all(node.page_from <= chunk.page_to and chunk.page_from <= node.page_to for node in linked)
        assert chunk.section_path_text or any(node.section_path_json for node in linked)

    graph_nodes = {str(node["id"]): node for node in graph["nodes"]}
    evidence_nodes = [node for node in graph_nodes.values() if node.get("type") == "evidence"]
    assert graph.get("source_grounded") is True
    assert evidence_nodes
    assert all(node["chunk_id"] in {chunk.id for chunk in chunks} for node in evidence_nodes)
    assert all(
        isinstance(node.get("pages"), list)
        and len(node["pages"]) == 2
        and 1 <= int(node["pages"][0]) <= int(node["pages"][1]) <= parsed.page_count
        for node in evidence_nodes
    )
    assert all(edge["from"] in graph_nodes and edge["to"] in graph_nodes for edge in graph["edges"])


def test_real_low_information_source_stays_closed_before_graph_admission():
    source = fixture_pdf_path("CA-EN100U_Datasheet.pdf")
    parsed = parse_document("checklist-low-information", source.name, source.read_bytes())
    normalized = normalize_nodes(parsed.logical_nodes)
    metadata = _metadata(source)
    chunks = build_chunks(
        source_document_id="checklist-document",
        document_version_id="checklist-version",
        title=source.stem,
        nodes=normalized,
        metadata=metadata,
    )
    graph = _build_procedure_evidence_graph(chunks=chunks, metadata=metadata)

    assert parsed.page_count == 1
    assert normalized
    assert chunks == []
    assert graph["nodes"] == []
    assert graph["edges"] == []
