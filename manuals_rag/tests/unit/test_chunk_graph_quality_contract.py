from types import SimpleNamespace

from manuals_rag_common.chunk_graph_contract import (
    compare_chunk_runs,
    validate_chunk_boundaries,
    validate_evidence_graph,
)


def chunk(**overrides):
    data = {
        "id": "chunk-1",
        "source_document_id": "doc-1",
        "document_version_id": "version-1",
        "logical_node_ids_json": ["node-1"],
        "chunk_type": "procedure_record",
        "page_from": 4,
        "page_to": 4,
        "content": "Step 1: Press setup.",
        "metadata_json": {"boundary_complete": True},
    }
    data.update(overrides)
    return SimpleNamespace(**data)


def evidence_graph(**overrides):
    graph = {
        "nodes": [
            {"id": "document", "type": "document"},
            {
                "id": "evidence:chunk-1", "type": "evidence", "chunk_id": "chunk-1",
                "source_document_id": "doc-1", "document_version_id": "version-1",
                "pages": [4, 4], "evidence_digest": "a" * 64,
            },
            {"id": "facet:setup", "type": "facet", "value": "setup"},
        ],
        "edges": [
            {"from": "facet:setup", "to": "evidence:chunk-1", "relation": "supported_by", "evidence_id": "evidence:chunk-1"},
        ],
    }
    graph.update(overrides)
    return graph


def test_complete_answer_bearing_chunk_is_accepted():
    nodes = [SimpleNamespace(id="node-1", document_version_id="version-1", page_from=4, page_to=4)]
    assert not validate_chunk_boundaries([chunk()], nodes=nodes, source_document_id="doc-1", document_version_id="version-1", page_count=10)


def test_boundary_and_scope_failures_are_explicit():
    issues = validate_chunk_boundaries([
        chunk(metadata_json={"answer_bearing": True, "boundary_complete": False}, source_document_id="doc-2", page_to=11),
    ], source_document_id="doc-1", document_version_id="version-1", page_count=10)
    assert {issue.code for issue in issues} >= {"answer_boundary_incomplete", "chunk_document_scope_mismatch", "chunk_page_out_of_bounds"}


def test_repeat_run_detects_content_or_identity_drift():
    assert not compare_chunk_runs([chunk()], [chunk()])
    issues = compare_chunk_runs([chunk()], [chunk(content="Step 1: Release setup.")])
    assert any(issue.code == "chunk_content_changed" for issue in issues)


def test_graph_evidence_is_closed_and_provenanced():
    assert not validate_evidence_graph(evidence_graph(), chunks=[chunk()], source_document_id="doc-1", document_version_id="version-1", page_count=10)


def test_graph_rejects_unsupported_edge_and_duplicate_entity():
    graph = evidence_graph(nodes=[
        {"id": "document", "type": "document"},
        {"id": "evidence:chunk-1", "type": "evidence", "chunk_id": "chunk-1", "source_document_id": "doc-1", "document_version_id": "version-1", "pages": [4, 4], "evidence_digest": "a" * 64},
        {"id": "entity-a", "type": "product_model", "value": "CV-X"},
        {"id": "entity-b", "type": "product_model", "value": "CV-X"},
    ], edges=[{"from": "entity-a", "to": "entity-b", "relation": "depends_on"}])
    codes = {issue.code for issue in validate_evidence_graph(graph, chunks=[chunk()])}
    assert {"graph_duplicate_entity", "graph_edge_evidence_missing"} <= codes


def test_graph_rejects_semantic_cycle_and_contradictory_applicability():
    graph = evidence_graph()
    graph["nodes"].extend([
        {"id": "a", "type": "entity", "value": "A"},
        {"id": "b", "type": "entity", "value": "B"},
    ])
    graph["edges"].extend([
        {"from": "a", "to": "b", "relation": "depends_on", "evidence_id": "evidence:chunk-1"},
        {"from": "b", "to": "a", "relation": "depends_on", "evidence_id": "evidence:chunk-1"},
        {"from": "a", "to": "b", "relation": "applies_to", "evidence_id": "evidence:chunk-1"},
        {"from": "a", "to": "b", "relation": "incompatible_with", "evidence_id": "evidence:chunk-1"},
    ])
    codes = {issue.code for issue in validate_evidence_graph(graph, chunks=[chunk()])}
    assert {"graph_semantic_cycle", "graph_applicability_conflict"} <= codes
