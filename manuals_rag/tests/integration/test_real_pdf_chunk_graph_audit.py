"""Real-PDF audit for the normalize -> chunk -> deterministic-graph contract.

This file is intentionally disjoint from the ingestion worker and persistence
tests.  It stops after deterministic graph construction and never contacts
Postgres, Qdrant, object storage, Ollama, or a live evaluation endpoint.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from apps.worker_ingest.main import _build_procedure_evidence_graph
from manuals_rag_chunking.hierarchical import build_chunks
from manuals_rag_normalizers.normalize import normalize_nodes
from manuals_rag_parsers.docling_parser import parse_document
from manuals_rag_schemas.enums import NodeType
from tests.helpers import fixture_pdf_path, tmp_eval_small_pdf_path


REAL_PDFS = (
    tmp_eval_small_pdf_path("AS_151019_LJ-X8000_C_689092_KA_US_2055_2.pdf"),
)

LOW_INFORMATION_PDFS = (fixture_pdf_path("CA-EN100U_Datasheet.pdf"),)


def _metadata(pdf_path: Path) -> dict[str, object]:
    model = pdf_path.stem
    return {
        "title": model,
        "source_filename": pdf_path.name,
        "document_kind": "manual",
        "product_family": "audit-fixture",
        "product_families": ["audit-fixture"],
        "product_model": model,
        "product_models": [model],
        "part_numbers": [],
        "protocol_terms": [],
        "settings": [],
    }


def _pipeline(pdf_path: Path, *, version_id: str = "version-a"):
    parsed = parse_document(f"audit-{pdf_path.stem}-{version_id}", pdf_path.name, pdf_path.read_bytes())
    normalized = normalize_nodes(parsed.logical_nodes)
    chunks = build_chunks(
        source_document_id=f"source-{pdf_path.stem}",
        document_version_id=version_id,
        title=pdf_path.stem,
        nodes=normalized,
        metadata=_metadata(pdf_path),
    )
    graph = _build_procedure_evidence_graph(chunks=chunks, metadata=_metadata(pdf_path))
    return parsed, normalized, chunks, graph


@pytest.mark.parametrize("pdf_path", REAL_PDFS, ids=lambda path: path.name)
def test_real_pdf_chunks_have_answer_bearing_provenance_and_bounded_density(pdf_path: Path):
    parsed, normalized, chunks, graph = _pipeline(pdf_path)

    assert parsed.page_count > 0
    assert normalized
    assert chunks, f"{pdf_path.name} produced no retrieval chunks"
    assert len({chunk.id for chunk in chunks}) == len(chunks)
    assert all(chunk.content.strip() for chunk in chunks)
    assert all(1 <= chunk.page_from <= chunk.page_to <= parsed.page_count for chunk in chunks)
    assert all(chunk.document_version_id == "version-a" for chunk in chunks)
    assert all(chunk.logical_node_ids_json for chunk in chunks)

    per_page = Counter(chunk.page_from for chunk in chunks)
    assert max(per_page.values()) <= 200
    if parsed.page_count > 1:
        assert len(per_page) >= 5

    graph_nodes = {str(node["id"]): node for node in graph["nodes"]}
    chunk_ids = {chunk.id for chunk in chunks}
    assert graph.get("source_grounded") is True
    assert all(edge["from"] in graph_nodes and edge["to"] in graph_nodes for edge in graph["edges"])
    for node in graph_nodes.values():
        if node.get("type") != "evidence":
            continue
        assert node["source"] == "indexed_chunk"
        assert node["chunk_id"] in chunk_ids
        assert 1 <= int(node["pages"][0]) <= int(node["pages"][1]) <= parsed.page_count


def test_real_pdf_structured_answer_bearing_coverage_is_preserved():
    inventories = []
    for pdf_path in REAL_PDFS:
        _parsed, normalized, chunks, _graph = _pipeline(pdf_path)
        node_by_id = {node.id: node for node in normalized}
        inventories.append(
            {
                "nodes": {node.node_type for node in normalized},
                "chunks": {chunk.chunk_type.value for chunk in chunks},
                "linked": {
                    node_by_id[node_id].node_type
                    for chunk in chunks
                    for node_id in chunk.logical_node_ids_json
                    if node_id in node_by_id
                },
            }
        )

    all_chunk_types = set().union(*(item["chunks"] for item in inventories))
    all_node_types = set().union(*(item["nodes"] for item in inventories))
    linked_types = set().union(*(item["linked"] for item in inventories))

    # The real corpus must currently provide an answer-bearing table lane.
    assert "table_record" in all_chunk_types
    assert NodeType.table in all_node_types
    assert NodeType.table in linked_types

    # Do not claim that a PDF contains a structure it does not contain.  If a
    # parser produces a spec/procedure node, its answer-bearing chunk family
    # must be present and linked; this catches silent loss during chunking.
    expected_chunk_type = {
        NodeType.table: "table_record",
        NodeType.spec: "spec_record",
        NodeType.procedure_step: "procedure_record",
    }
    for node_type, chunk_type in expected_chunk_type.items():
        if node_type in all_node_types:
            assert chunk_type in all_chunk_types
            assert node_type in linked_types


@pytest.mark.parametrize("pdf_path", REAL_PDFS, ids=lambda path: path.name)
def test_real_pdf_ids_are_deterministic_and_versions_do_not_collide(pdf_path: Path):
    _parsed_a, _normalized_a, chunks_a, graph_a = _pipeline(pdf_path, version_id="version-a")
    _parsed_b, _normalized_b, chunks_b, graph_b = _pipeline(pdf_path, version_id="version-a")
    _parsed_c, _normalized_c, chunks_c, graph_c = _pipeline(pdf_path, version_id="version-b")

    assert [chunk.id for chunk in chunks_a] == [chunk.id for chunk in chunks_b]
    assert [node["id"] for node in graph_a["nodes"]] == [node["id"] for node in graph_b["nodes"]]

    ids_a = {chunk.id for chunk in chunks_a}
    ids_c = {chunk.id for chunk in chunks_c}
    assert ids_a.isdisjoint(ids_c)
    evidence_a = {node["id"] for node in graph_a["nodes"] if node.get("type") == "evidence"}
    evidence_c = {node["id"] for node in graph_c["nodes"] if node.get("type") == "evidence"}
    assert evidence_a.isdisjoint(evidence_c)
    assert [node["id"] for node in graph_a["nodes"]] != [node["id"] for node in graph_c["nodes"]]


@pytest.mark.parametrize("pdf_path", LOW_INFORMATION_PDFS, ids=lambda path: path.name)
def test_low_information_real_pdf_is_rejected_before_graph_admission(pdf_path: Path):
    parsed, normalized, chunks, graph = _pipeline(pdf_path)
    assert parsed.page_count > 0
    assert normalized
    assert chunks == []
    assert graph["nodes"] == []
    assert graph["edges"] == []
