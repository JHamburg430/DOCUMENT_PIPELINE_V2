"""Mocked worker persistence/index contracts.

This file deliberately has no database, object-store, Qdrant, model, or
service dependency.  It verifies the boundary calls made by the embed worker
and the deterministic ingest guards so persistence regressions are caught
before a real job is launched.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import apps.worker_embed.main as embed_worker
import apps.worker_ingest.main as ingest_worker
from apps.worker_ingest.main import (
    _build_procedure_evidence_graph,
    _mark_document_failed_unless_active_corpus,
    _metadata_source_segments,
    _validate_chunk_materialization,
)

EMBED_JOB = {
    "run_id": "run-1",
    "document_id": "document-1",
    "version_id": "version-active",
    "tenant_id": "tenant-1",
    "corpus_id": "manuals",
}


def _chunk(chunk_id: str, *, page: int = 3) -> dict[str, object]:
    return {
        "id": chunk_id,
        "document_version_id": "version-active",
        "source_document_id": "document-1",
        "logical_node_ids_json": [f"node-{chunk_id}"],
        "metadata_json": {
            "tenant_id": "tenant-1",
            "corpus_id": "manuals",
            "product_model": "MODEL-7",
            "metadata_pipeline_version": "metadata-v2",
            "firmware_applicability": [],
        },
        "content": f"MODEL-7 answer-bearing content {chunk_id}",
        "page_from": page,
        "page_to": page,
    }


def _patch_embed_worker(
    monkeypatch,
    *,
    events: list,
    chunks: list[dict[str, object]],
    new_collections: bool = False,
    exact_existing_index: bool | None = None,
):
    def fetch_all(query: str, params: tuple[object, ...]):
        events.append(("fetch", query, params))
        if "count(*)" in query:
            return [{"count": len(chunks)}]
        if "select corpus_id" in query:
            return [{"corpus_id": "manuals"}]
        if "select * from retrieval_chunks" in query:
            return chunks
        return []

    monkeypatch.setattr(embed_worker, "fetch_all", fetch_all)
    monkeypatch.setattr(
        embed_worker,
        "fetch_one",
        lambda _query, _params: {
            "source_document_id": "document-1",
            "document_version_id": "version-active",
            "current_version_id": "version-active",
            "corpus_id": "manuals",
            "tenant_id": "tenant-1",
            "run_tenant_id": "tenant-1",
        },
    )
    monkeypatch.setattr(
        embed_worker,
        "_fetch_document_metadata_record",
        lambda document_id, version_id: {
            "source_document_id": document_id,
            "document_version_id": "version-active",
            "metadata_json": {
                "product_model": "MODEL-7",
                "metadata_pipeline_version": "metadata-v2",
                "routing_product_models": ["MODEL-7"],
                "firmware_applicability": [],
            },
        },
    )
    monkeypatch.setattr(
        embed_worker,
        "RetrievalChunk",
        SimpleNamespace(model_validate=lambda value: SimpleNamespace(id=value["id"])),
    )
    monkeypatch.setattr(embed_worker, "settings", SimpleNamespace(indexed_bm25_enabled=True))
    monkeypatch.setattr(embed_worker, "start_ingestion_step", lambda *args, **kwargs: events.append(("start", args, kwargs)))
    monkeypatch.setattr(embed_worker, "update_ingestion_step", lambda *args, **kwargs: events.append(("update", args, kwargs)))
    monkeypatch.setattr(embed_worker, "complete_ingestion_step", lambda *args, **kwargs: events.append(("complete", args, kwargs)))
    monkeypatch.setattr(embed_worker, "fail_ingestion_step", lambda *args, **kwargs: events.append(("fail", args, kwargs)))
    monkeypatch.setattr(embed_worker, "execute", lambda *args: events.append(("execute", args)))

    class FakeStore:
        def __init__(self, **kwargs):
            events.append(("store", kwargs))

        def upsert_chunks(self, corpus_id, parsed_chunks):
            events.append(("dense_upsert", corpus_id, [chunk.id for chunk in parsed_chunks]))
            return new_collections

        def audit_document_chunks(self, corpus_id, parsed_chunks, **kwargs):
            events.append(("parity_audit", corpus_id, kwargs))
            return {
                "exact_match": exact_existing_index if exact_existing_index is not None else True,
                "total_points": len(parsed_chunks),
                "missing_ids": [] if exact_existing_index else [parsed_chunks[0].id],
                "extra_ids": [],
                "payload_mismatches": {},
            }

        def upsert_bm25_chunks(self, corpus_id, parsed_chunks):
            events.append(("bm25_upsert", corpus_id, [chunk.id for chunk in parsed_chunks]))
            return new_collections

        def refresh_document_chunk_payload(self, corpus_id, **kwargs):
            events.append(("payload_refresh", corpus_id, kwargs))

        def delete_document_chunks(self, corpus_id, **kwargs):
            events.append(("dense_prune", corpus_id, kwargs))

        def delete_bm25_document_chunks(self, corpus_id, **kwargs):
            events.append(("bm25_prune", corpus_id, kwargs))

        def upsert_document_metadata(self, corpus_id, records):
            events.append(("metadata_upsert", corpus_id, records))

    monkeypatch.setattr(embed_worker, "QdrantStore", FakeStore)
    return chunks


def test_zero_chunk_worker_fails_closed_before_index_access(monkeypatch):
    events: list[object] = []
    _patch_embed_worker(monkeypatch, events=events, chunks=[])

    with pytest.raises(ValueError, match="No chunks available"):
        embed_worker.process_job(EMBED_JOB)

    assert not any(event[0] == "store" for event in events)
    assert any(event[0] == "fail" for event in events)


def test_invalid_chunk_provenance_is_rejected_before_persistence():
    invalid = SimpleNamespace(
        id="bad-page",
        content="evidence",
        page_from=0,
        page_to=4,
        logical_node_ids_json=["node-1"],
        section_path_text="Power",
    )
    node = SimpleNamespace(id="node-1")

    with pytest.raises(ValueError, match="INGESTION_INVALID_RETRIEVAL_CHUNKS"):
        _validate_chunk_materialization(chunks=[invalid], normalized_nodes=[node], page_count=4)


def test_partial_dangling_node_references_are_rejected_before_persistence():
    invalid = SimpleNamespace(
        id="partially-linked",
        content="evidence",
        page_from=1,
        page_to=1,
        logical_node_ids_json=["node-1", "synthetic-node-never-persisted"],
        section_path_text="Specifications",
    )

    with pytest.raises(ValueError, match="INGESTION_DANGLING_NODE_REFERENCES"):
        _validate_chunk_materialization(
            chunks=[invalid],
            normalized_nodes=[SimpleNamespace(id="node-1")],
            page_count=1,
        )


def test_metadata_source_segments_prefer_literal_raw_text_over_table_normalization():
    segments = _metadata_source_segments(
        [
            SimpleNamespace(
                text_raw="Copyright © 2025 KEYENCE CORPORATION. All rights reserved.",
                text_normalized="CALL TOLL FREE | KA-US | 2055-2 | 689092",
                page_from=48,
                page_to=48,
                section_path_json=[],
            )
        ]
    )

    assert len(segments) == 1
    assert segments[0].text == "Copyright © 2025 KEYENCE CORPORATION. All rights reserved."
    assert segments[0].page_from == 48


def test_failed_reingest_preserves_an_intact_active_corpus_status(monkeypatch):
    calls: list[tuple[str, tuple[object, ...]]] = []
    monkeypatch.setattr(
        ingest_worker,
        "execute",
        lambda query, params: calls.append((query, params)),
    )

    _mark_document_failed_unless_active_corpus("document-1")

    assert len(calls) == 1
    query, params = calls[0]
    assert params == ("document-1",)
    assert "rc.document_version_id = sd.current_version_id" in query
    assert "rc.is_active = true" in query
    assert "prior_run.document_version_id = sd.current_version_id" in query
    assert "prior_run.status = 'completed'" in query
    assert "then 'indexed'" in query
    assert "then 'parsed'" in query
    assert "else 'failed'" in query


def test_successful_persistence_records_counts_metadata_active_version_and_indexes(monkeypatch):
    events: list[object] = []
    chunks = _patch_embed_worker(monkeypatch, events=events, chunks=[_chunk("chunk-1"), _chunk("chunk-2", page=4)])

    embed_worker.process_job(EMBED_JOB)

    assert ("dense_upsert", "manuals", ["chunk-1", "chunk-2"]) in events
    assert ("bm25_upsert", "manuals", ["chunk-1", "chunk-2"]) in events
    assert any(event[0] == "metadata_upsert" and event[1] == "manuals" for event in events)
    assert any(
        event[0] == "complete"
        and event[2].get("details", {}).get("chunks_indexed") == 2
        for event in events
    )
    assert any("version-active" in event[2] for event in events if event[0] == "fetch")
    assert any("ingest_status = 'indexed'" in event[1][0] for event in events if event[0] == "execute")
    assert any("status = 'completed'" in event[1][0] for event in events if event[0] == "execute")
    assert len(chunks) == 2


def test_new_collections_skip_obsolete_point_cleanup(monkeypatch):
    events: list[object] = []
    _patch_embed_worker(
        monkeypatch,
        events=events,
        chunks=[_chunk("chunk-1")],
        new_collections=True,
    )

    embed_worker.process_job(EMBED_JOB)

    assert not any(event[0] in {"dense_prune", "bm25_prune"} for event in events)
    assert any(event[0] == "metadata_upsert" for event in events)


def test_resume_exact_existing_index_skips_embedding_upsert_and_cleanup(monkeypatch):
    events: list[object] = []
    _patch_embed_worker(
        monkeypatch,
        events=events,
        chunks=[_chunk("chunk-1"), _chunk("chunk-2", page=4)],
        exact_existing_index=True,
    )
    monkeypatch.setattr(embed_worker, "settings", SimpleNamespace(indexed_bm25_enabled=False))

    embed_worker.process_job({**EMBED_JOB, "resume_existing_index": True})

    assert any(event[0] == "parity_audit" for event in events)
    assert not any(event[0] in {"dense_upsert", "bm25_upsert", "dense_prune", "bm25_prune"} for event in events)
    assert any(event[0] == "metadata_upsert" for event in events)
    assert any(event[0] == "complete" and event[2].get("details", {}).get("chunks_indexed") == 2 for event in events)


def test_resume_existing_index_fails_closed_before_any_write_on_parity_mismatch(monkeypatch):
    events: list[object] = []
    _patch_embed_worker(
        monkeypatch,
        events=events,
        chunks=[_chunk("chunk-1"), _chunk("chunk-2", page=4)],
        exact_existing_index=False,
    )
    monkeypatch.setattr(embed_worker, "settings", SimpleNamespace(indexed_bm25_enabled=False))

    with pytest.raises(ValueError, match="EMBED_EXISTING_INDEX_PARITY_FAILED"):
        embed_worker.process_job({**EMBED_JOB, "resume_existing_index": True})

    assert any(event[0] == "parity_audit" for event in events)
    assert not any(event[0] in {"dense_upsert", "bm25_upsert", "dense_prune", "bm25_prune", "metadata_upsert"} for event in events)


def test_bm25_query_can_remain_disabled_while_worker_maintains_index(monkeypatch):
    events: list[object] = []
    _patch_embed_worker(monkeypatch, events=events, chunks=[_chunk("chunk-1")])
    monkeypatch.setattr(
        embed_worker,
        "settings",
        SimpleNamespace(
            indexed_bm25_enabled=False,
            indexed_bm25_query_enabled=False,
            indexed_bm25_maintenance_enabled=True,
        ),
    )

    embed_worker.process_job(EMBED_JOB)

    assert ("bm25_upsert", "manuals", ["chunk-1"]) in events
    assert any(event[0] == "bm25_prune" for event in events)


def test_rerun_is_idempotent_by_stable_chunk_ids_and_replacement_pruning(monkeypatch):
    events: list[object] = []
    _patch_embed_worker(monkeypatch, events=events, chunks=[_chunk("chunk-1"), _chunk("chunk-2", page=4)])
    job = dict(EMBED_JOB)

    embed_worker.process_job(job)
    embed_worker.process_job(job)

    dense_upserts = [event for event in events if event[0] == "dense_upsert"]
    bm25_upserts = [event for event in events if event[0] == "bm25_upsert"]
    dense_prunes = [event for event in events if event[0] == "dense_prune"]
    assert len(dense_upserts) == len(bm25_upserts) == len(dense_prunes) == 2
    assert all(event[2]["exclude_chunk_ids"] == ["chunk-1", "chunk-2"] for event in dense_prunes)


def test_metadata_payload_contract_contains_routing_and_version_fields(monkeypatch):
    events: list[object] = []
    _patch_embed_worker(monkeypatch, events=events, chunks=[_chunk("chunk-1")])

    embed_worker.process_job(
        {**EMBED_JOB, "metadata_only": True}
    )

    metadata_event = next(event for event in events if event[0] == "metadata_upsert")
    record = metadata_event[2][0]
    assert record["metadata_json"]["metadata_pipeline_version"] == "metadata-v2"
    assert record["metadata_json"]["routing_product_models"] == ["MODEL-7"]
    payload = embed_worker._chunk_metadata_payload(record["metadata_json"])
    assert payload["product_model"] == "MODEL-7"
    assert payload["routing_product_models"] == ["MODEL-7"]
    assert payload["firmware_applicability"] == []


def test_graph_persistence_contract_is_source_grounded_and_chunk_linked():
    chunks = [
        SimpleNamespace(
            id="chunk-1",
            content="Press the setup button and wait for successful completion.",
            content_for_rerank="",
            chunk_type=SimpleNamespace(value="procedure_record"),
            page_from=12,
            page_to=12,
            section_path_text="Setup",
        )
    ]
    metadata = {
        "title": "Manual",
        "source_filename": "manual.pdf",
        "product_model": "MODEL-7",
        "product_models": ["MODEL-7"],
        "product_family": "MODEL",
        "product_families": ["MODEL"],
        "part_numbers": [],
        "protocol_terms": [],
        "settings": [],
    }

    graph = _build_procedure_evidence_graph(chunks=chunks, metadata=metadata)
    nodes = {str(node["id"]): node for node in graph["nodes"]}
    evidence_nodes = [node for node in nodes.values() if node.get("type") == "evidence"]

    assert graph["schema"] == "procedure-evidence-graph-v1"
    assert graph["source_grounded"] is True
    assert graph["model_edges_allowed"] is False
    assert evidence_nodes and evidence_nodes[0]["chunk_id"] == "chunk-1"
    assert evidence_nodes[0]["pages"] == [12, 12]
    assert all(edge["from"] in nodes and edge["to"] in nodes for edge in graph["edges"])
