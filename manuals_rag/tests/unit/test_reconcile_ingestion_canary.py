from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "health" / "reconcile_ingestion_canary.py"
SPEC = importlib.util.spec_from_file_location("reconcile_ingestion_canary", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _fixture() -> dict[str, object]:
    document_id = "00000000-0000-4000-8000-000000000001"
    version_id = "00000000-0000-4000-8000-000000000002"
    run_id = "00000000-0000-4000-8000-000000000003"
    node_id = "node-1"
    chunk_id = "chunk-1"
    graph = {
        "schema": "procedure-evidence-graph-v1",
        "source_grounded": True,
        "nodes": [
            {"id": "document", "type": "document"},
            {"id": "evidence:chunk-1", "type": "evidence", "chunk_id": chunk_id, "pages": [1, 1]},
        ],
        "edges": [{"from": "evidence:chunk-1", "to": "document", "relation": "from_document"}],
    }
    payload = {
        "chunk_id": chunk_id,
        "source_document_id": document_id,
        "document_version_id": version_id,
        "corpus_id": "canary",
        "is_active": True,
        "page_from": 1,
        "page_to": 1,
        "content": "Model LJ-X8000",
    }
    artifact_bytes = b'{"pages": [{"page": 1}]}'
    artifact_sha = hashlib.sha256(artifact_bytes).hexdigest()
    return {
        "requested": {"run_id": run_id, "document_id": document_id, "version_id": version_id},
        "identity": {
            "run_id": run_id,
            "source_document_id": document_id,
            "document_version_id": version_id,
            "current_version_id": version_id,
            "run_status": "completed",
            "document_status": "indexed",
            "corpus_id": "canary",
            "page_count": 1,
            "docling_artifact_uri": f"s3://manuals-artifacts/artifacts-sha256/{artifact_sha}.json",
        },
        "logical_nodes": [{
            "id": node_id,
            "document_version_id": version_id,
            "node_type": "table",
            "page_from": 1,
            "page_to": 1,
            "text_normalized": "Model LJ-X8000",
            "table_json": {"rows": [["Model", "LJ-X8000"]]},
        }],
        "chunks": [{
            "id": chunk_id,
            "source_document_id": document_id,
            "document_version_id": version_id,
            "logical_node_ids_json": [node_id],
            "chunk_type": "table_record",
            "section_path_text": "Specifications",
            "page_from": 1,
            "page_to": 1,
            "content": "Model LJ-X8000",
            "is_active": True,
            "metadata_json": {"procedure_evidence_graph": graph},
        }],
        "metadata_rows": [{
            "source_document_id": document_id,
            "document_version_id": version_id,
            "metadata_json": {"product_model": "LJ-X8000"},
        }],
        "qdrant_dense": [{"id": chunk_id, "payload": payload, "vector": {"dense": [0.1], "sparse": {"indices": [1], "values": [1.0]}}}],
        "qdrant_metadata": [{
            "id": document_id,
            "payload": {"source_document_id": document_id, "document_version_id": version_id, "corpus_id": "canary"},
            "vector": {"dense": [0.1], "sparse": {"indices": [1], "values": [1.0]}},
        }],
        "qdrant_bm25": [{"id": chunk_id, "payload": payload, "vector": {"bm25": {"indices": [1], "values": [1.0]}}}],
        "artifact": {"exists": True, "size_bytes": len(artifact_bytes), "sha256": artifact_sha, "payload": {"pages": [{"page": 1}]}},
        "require_bm25": True,
    }


def test_complete_reconciliation_passes() -> None:
    report = MODULE.build_report(**_fixture())
    assert report["checks_passed"] is True
    assert report["failures"] == []


def test_partial_dangling_node_reference_fails_closed() -> None:
    fixture = _fixture()
    fixture["chunks"][0]["logical_node_ids_json"] = ["node-1", "synthetic-node"]

    report = MODULE.build_report(**fixture)

    assert report["checks_passed"] is False
    assert "postgres_chunks_and_node_provenance" in report["failures"]
    check = next(item for item in report["checks"] if item["name"] == "postgres_chunks_and_node_provenance")
    assert check["details"]["dangling_references"] == {"chunk-1": ["synthetic-node"]}


def test_qdrant_native_sparse_and_graph_closure_are_required() -> None:
    fixture = _fixture()
    fixture["qdrant_dense"][0]["vector"].pop("sparse")
    fixture["chunks"][0]["metadata_json"]["procedure_evidence_graph"]["edges"].append(
        {"from": "missing", "to": "document", "relation": "invalid"}
    )

    report = MODULE.build_report(**fixture)

    assert "qdrant_dense_and_native_sparse" in report["failures"]
    assert "procedure_evidence_graph" in report["failures"]


def test_missing_optional_bm25_is_reported_but_not_failed() -> None:
    fixture = _fixture()
    fixture["qdrant_bm25"] = None
    fixture["require_bm25"] = False

    report = MODULE.build_report(**fixture)

    check = next(item for item in report["checks"] if item["name"] == "qdrant_indexed_bm25")
    assert check["passed"] is True
    assert check["details"] == {"required": False, "collection_exists": False}


def test_missing_required_bm25_fails() -> None:
    fixture = _fixture()
    fixture["qdrant_bm25"] = None

    report = MODULE.build_report(**fixture)

    assert "qdrant_indexed_bm25" in report["failures"]
