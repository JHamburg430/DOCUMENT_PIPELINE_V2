"""Offline contracts for artifact-replay recovery.

These tests intentionally do not implement recovery and do not connect to a
database, object store, Qdrant, Redis, model server, or live service.  They
freeze the evidence that a future artifact-replay writer must provide before
it is allowed to write:

* immutable document/version/tenant/corpus identity;
* parse, node, chunk, table, and graph provenance;
* canonical Postgres-to-derived-index parity; and
* repeat/idempotency and stage-order guarantees.

The tests use the existing offline parity contract and source inspection only.
They are deliberately independent of worker implementation changes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from manuals_rag_common.index_quality_contract import (
    compare_index_snapshots,
    validate_index_parity,
)


ROOT = Path(__file__).resolve().parents[2]
INGEST_WORKER = ROOT / "apps" / "worker_ingest" / "main.py"
EMBED_WORKER = ROOT / "apps" / "worker_embed" / "main.py"
QUALITY_AUDIT = ROOT / "scripts" / "health" / "audit_canary_quality_bounded.py"
MIGRATION = ROOT / "infra" / "migrations" / "init.sql"

IDENTITY = {
    "tenant_id": "tenant-1",
    "corpus_id": "corpus-replay-v1",
    "source_document_id": "doc-1",
    "document_version_id": "version-1",
}


def _artifact_receipt() -> dict[str, Any]:
    return {
        "artifact_sha256": "a" * 64,
        "source_sha256": "b" * 64,
        "parser_provenance": {
            "actual_parser": "docling_batched",
            "fallback_used": False,
            "fallback_allowed": False,
            "docling_package_version": "2.84.0",
            "build_identity_status": "unknown_not_recorded",
        },
        "parse_receipt": {
            "page_count": 2,
            "logical_nodes": 2,
            "batch_count": 1,
        },
        "identity": dict(IDENTITY),
    }


def _node(node_id: str = "node-1", *, page: int = 1, node_type: str = "table") -> dict[str, Any]:
    return {
        "id": node_id,
        **IDENTITY,
        "node_type": node_type,
        "page_from": page,
        "page_to": page,
        "text_normalized": "Model | Value",
        "table_json": {"headers": ["Model", "Value"], "rows": [["MODEL-7", "24 VDC"]]},
    }


def _chunk(chunk_id: str = "chunk-1", *, node_id: str = "node-1", page: int = 1) -> dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        **IDENTITY,
        "logical_node_ids_json": [node_id],
        "chunk_type": "table_record",
        "page_from": page,
        "page_to": page,
        "content_hash": "c" * 64,
        "metadata_hash": "d" * 64,
        "is_active": True,
        "table_column_headers": ["Model", "Value"],
        "table_row_headers": ["MODEL-7"],
        "unit_tokens": ["VDC"],
        "source_provenance": {
            "physical_page_from": page,
            "physical_page_to": page,
            "source_sha256": "b" * 64,
        },
    }


def _graph(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    evidence = [
        {
            "id": f"evidence:{row['chunk_id']}",
            "type": "evidence",
            "chunk_id": row["chunk_id"],
            "pages": [row["page_from"], row["page_to"]],
        }
        for row in chunks
    ]
    nodes = [{"id": "document", "type": "document"}, *evidence]
    edges = [
        {"from": row["id"], "to": "document", "relation": "from_document"}
        for row in evidence
    ]
    return {
        "schema": "procedure-evidence-graph-v1",
        "source_grounded": True,
        "nodes": nodes,
        "edges": edges,
    }


def _index_row(chunk: dict[str, Any]) -> dict[str, Any]:
    return {
        "chunk_id": chunk["chunk_id"],
        "source_document_id": chunk["source_document_id"],
        "document_version_id": chunk["document_version_id"],
        "content_hash": chunk["content_hash"],
        "metadata_hash": chunk["metadata_hash"],
        "page_from": chunk["page_from"],
        "page_to": chunk["page_to"],
        "is_active": chunk["is_active"],
    }


def test_artifact_receipt_has_replay_identity_and_parser_provenance() -> None:
    receipt = _artifact_receipt()

    assert set(receipt["identity"]) == set(IDENTITY)
    assert len(receipt["source_sha256"]) == 64
    assert len(receipt["artifact_sha256"]) == 64
    assert receipt["parser_provenance"]["actual_parser"]
    assert receipt["parser_provenance"]["fallback_used"] is False
    assert receipt["parse_receipt"]["page_count"] > 0
    assert receipt["parse_receipt"]["logical_nodes"] > 0


def test_replay_rows_must_preserve_one_immutable_scope() -> None:
    nodes = [_node()]
    chunks = [_chunk()]

    for row in [*nodes, *chunks]:
        assert {key: row[key] for key in IDENTITY} == IDENTITY

    bad = dict(chunks[0], document_version_id="other-version")
    assert {key: bad[key] for key in IDENTITY} != IDENTITY


def test_replay_chunks_require_resolvable_nodes_pages_and_table_provenance() -> None:
    nodes = [_node()]
    chunks = [_chunk()]
    node_ids = {node["id"] for node in nodes}

    assert all(set(chunk["logical_node_ids_json"]) <= node_ids for chunk in chunks)
    assert all(1 <= chunk["page_from"] <= chunk["page_to"] <= 2 for chunk in chunks)
    assert all(chunk["source_provenance"]["source_sha256"] == "b" * 64 for chunk in chunks)
    assert all(chunk["table_column_headers"] for chunk in chunks)
    assert all(chunk["table_row_headers"] for chunk in chunks)
    assert all(chunk["unit_tokens"] for chunk in chunks)

    dangling = dict(chunks[0], logical_node_ids_json=["missing-node"])
    assert not set(dangling["logical_node_ids_json"]) <= node_ids


def test_graph_must_be_source_grounded_and_closed_over_replayed_chunks() -> None:
    chunks = [_chunk()]
    graph = _graph(chunks)
    node_ids = {node["id"] for node in graph["nodes"]}
    chunk_ids = {chunk["chunk_id"] for chunk in chunks}

    assert graph["schema"] == "procedure-evidence-graph-v1"
    assert graph["source_grounded"] is True
    assert all(edge["from"] in node_ids and edge["to"] in node_ids for edge in graph["edges"])
    assert all(node["chunk_id"] in chunk_ids for node in graph["nodes"] if node.get("type") == "evidence")

    graph["edges"].append({"from": "missing", "to": "document", "relation": "invalid"})
    assert not all(edge["from"] in node_ids and edge["to"] in node_ids for edge in graph["edges"])


def test_canonical_and_dense_sparse_metadata_graph_snapshots_require_exact_parity() -> None:
    chunks = [_chunk()]
    canonical = [_index_row(chunk) for chunk in chunks]
    graph_rows = [_index_row(chunk) for chunk in chunks]

    assert not validate_index_parity(
        canonical,
        list(canonical),
        list(canonical),
        metadata=list(canonical),
        graph=graph_rows,
    )

    wrong_page = [dict(canonical[0], page_from=2)]
    issues = validate_index_parity(canonical, wrong_page, list(canonical), metadata=list(canonical), graph=graph_rows)
    assert any(issue.store == "qdrant" and issue.code == "payload_mismatch" for issue in issues)


def test_repeat_replay_is_idempotent_and_detects_drift() -> None:
    chunk = _chunk()
    first = {"postgres": [_index_row(chunk)], "qdrant": [_index_row(chunk)], "bm25": [_index_row(chunk)]}
    assert not compare_index_snapshots(first, {key: list(value) for key, value in first.items()})

    second = {"postgres": [_index_row(chunk)], "qdrant": [dict(_index_row(chunk), content_hash="e" * 64)], "bm25": []}
    issues = compare_index_snapshots(first, second)
    assert {("qdrant", "payload_changed"), ("bm25", "identity_removed")} <= {
        (issue.store, issue.code) for issue in issues
    }


def test_required_write_stages_are_explicit_and_ordered() -> None:
    source = INGEST_WORKER.read_text(encoding="utf-8")
    positions = [source.index(f'current_step = "{stage}"') for stage in ("parse", "normalize", "metadata", "chunk", "assets", "persist")]
    assert positions == sorted(positions)
    for marker in (
        "insert into logical_nodes",
        "insert into retrieval_chunks",
        "update document_versions",
        "insert into document_metadata_extractions",
        "update source_documents",
        'enqueue(\n            "embed_jobs"',
    ):
        assert marker in source


def test_indexing_contract_requires_exact_parity_before_recovery_metadata_writes() -> None:
    source = EMBED_WORKER.read_text(encoding="utf-8")
    resume_pos = source.index("if job.get(\"resume_existing_index\")")
    parity_pos = source.index("_require_exact_existing_index(", resume_pos)
    metadata_write_pos = source.index("store.upsert_document_metadata(", resume_pos)

    assert parity_pos < metadata_write_pos
    assert "EMBED_EXISTING_INDEX_PARITY_FAILED" in source
    assert "if not chunk_count:" in source
    assert 'raise ValueError("No chunks available; preserving existing index.")' in source


def test_quality_audit_contract_covers_table_graph_and_index_gates() -> None:
    source = QUALITY_AUDIT.read_text(encoding="utf-8")
    for marker in (
        "table_record_provenance_and_fields",
        "knowledge_graph_and_citation_provenance",
        "qdrant_collections_present",
        "source_provenance",
        "page_coordinates_present",
    ):
        assert marker in source


def test_schema_preserves_artifact_version_nodes_chunks_metadata_and_run_history() -> None:
    source = MIGRATION.read_text(encoding="utf-8")
    for marker in (
        "docling_artifact_uri",
        "create table if not exists logical_nodes",
        "create table if not exists retrieval_chunks",
        "create table if not exists document_metadata_extractions",
        "create table if not exists ingestion_runs",
        "create table if not exists ingestion_run_steps",
    ):
        assert marker in source


@pytest.mark.xfail(reason="Artifact-only replay writer is not implemented; current recovery requires persisted retrieval_chunks")
def test_artifact_only_replay_can_recover_without_existing_chunks() -> None:
    """Acceptance placeholder for the missing recovery capability.

    This is intentionally an expected failure, not a production pass.  The
    current embed recovery path rejects zero chunks, so a retained parse
    artifact cannot yet reach metadata/index/finalization without a new
    artifact-to-node/chunk writer.
    """
    raise AssertionError("artifact-only recovery contract is not implemented")
