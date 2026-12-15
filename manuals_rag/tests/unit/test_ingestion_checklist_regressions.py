"""Offline cross-stage contract tests that do not require a PDF runtime."""

from __future__ import annotations

from types import SimpleNamespace

from manuals_rag_chunking.hierarchical import build_chunks
from manuals_rag_retrieval.graph_enrichment import enrich_graph_with_model
from manuals_rag_schemas.documents import LogicalNode
from manuals_rag_schemas.enums import ChunkType, NodeType


def test_table_cell_context_preserves_multilevel_headers_and_spans():
    """Synthetic geometry covers a case not represented by flat-row tests."""
    node = LogicalNode(
        id="table-with-spans",
        document_version_id="version-a",
        node_type=NodeType.table,
        ordinal=1,
        depth=2,
        page_from=42,
        page_to=42,
        text_raw="Model | Settings | Value",
        text_normalized="Model | Settings | Value",
        section_path_json=["Configuration", "Communication"],
        table_json={
            "cells": [
                {"row": 0, "column": 0, "text": "Model", "column_header": True, "row_span": 2},
                {"row": 0, "column": 1, "text": "Settings", "column_header": True, "col_span": 2},
                {"row": 1, "column": 1, "text": "Parameter", "column_header": True},
                {"row": 1, "column": 2, "text": "Value", "column_header": True},
                {"row": 2, "column": 0, "text": "LJ-X8080", "row_header": True},
                {"row": 2, "column": 1, "text": "Sampling rate"},
                {"row": 2, "column": 2, "text": "40 kHz"},
            ],
            "headers": ["Model", "Parameter", "Value"],
            "rows": [["LJ-X8080", "Sampling rate", "40 kHz"]],
        },
        token_count=8,
    )
    chunks = build_chunks(
        source_document_id="table-document",
        document_version_id="version-a",
        title="LJ-X8000 manual",
        nodes=[node],
        metadata={"manufacturer": "Keyence", "product_model": "LJ-X8000"},
    )

    cells = [
        chunk
        for chunk in chunks
        if chunk.chunk_type == ChunkType.table_record and chunk.metadata_json.get("table_cell")
    ]
    value = next(chunk for chunk in cells if "40 kHz" in chunk.content)
    assert value.metadata_json["table_row"] == 2
    assert value.metadata_json["table_column"] == 2
    assert value.metadata_json["table_column_headers"] == ["Settings", "Value"]
    assert value.metadata_json["table_row_headers"] == ["LJ-X8080", "Sampling rate"]
    assert "Sampling rate" in value.content
    assert "40 kHz" in value.content_for_sparse
    assert value.page_from == value.page_to == 42


def test_model_graph_enrichment_keeps_page_bound_source_quote():
    """A model edge must retain the deterministic evidence node's pages."""
    chunk = SimpleNamespace(
        id="c1",
        content="The controller requires a shielded cable.",
        source_document_id="document-1",
        document_version_id="version-1",
    )
    graph = {
        "nodes": [
            {"id": "document", "type": "document"},
            {"id": "evidence:c1", "type": "evidence", "chunk_id": "c1", "pages": [7, 8]},
        ],
        "edges": [],
    }

    result = enrich_graph_with_model(
        graph=graph,
        chunks=[chunk],
        model="qwen3.5:9b",
        call=lambda **_: (
            {
                "edges": [
                    {
                        "from": "document",
                        "to": "evidence:c1",
                        "relation": "requires",
                        "evidence_id": "evidence:c1",
                        "quote": "The controller requires a shielded cable.",
                    }
                ]
            },
            "{}",
        ),
    )

    edge = result["edges"][-1]
    assert edge["source"] == "model_verified_quote"
    assert edge["pages"] == [7, 8]
    assert edge["evidence_id"] == "evidence:c1"

