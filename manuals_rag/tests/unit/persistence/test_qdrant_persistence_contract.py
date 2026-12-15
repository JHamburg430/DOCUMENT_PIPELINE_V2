"""Offline contracts for the concrete Postgres/Qdrant persistence boundary.

These tests use the real ``QdrantStore`` implementation with in-memory client
doubles.  They intentionally never connect to Qdrant, Postgres, Ollama, or an
HTTP endpoint.  The assertions are about the durable identity and provenance
contract: stable point IDs, complete payloads, exact counts, safe scoping, and
repeatable replacement behavior.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest

from manuals_rag_retrieval import qdrant_store
from manuals_rag_schemas.documents import RetrievalChunk
from manuals_rag_schemas.enums import ChunkType


def _chunk(index: int, *, source_document_id: str = "doc-1", version: str = "v-1") -> RetrievalChunk:
    chunk_id = f"chunk-{index:03d}"
    return RetrievalChunk(
        id=chunk_id,
        document_version_id=version,
        source_document_id=source_document_id,
        logical_node_ids_json=[f"node-{index:03d}"],
        chunk_type=ChunkType.procedure_record,
        chunk_level=1,
        title="MODEL-7 service manual",
        section_path_text="Setup / Calibration",
        page_from=(index % 8) + 1,
        page_to=(index % 8) + 1,
        content=f"MODEL-7 step {index}: press SET and verify the ready indicator.",
        content_for_sparse=f"MODEL-7 step {index} press SET ready indicator",
        content_for_dense=f"MODEL-7 step {index} press SET ready indicator",
        content_for_rerank=f"MODEL-7 step {index} press SET ready indicator",
        metadata_json={
            "product_model": "MODEL-7",
            "routing_product_models": ["MODEL-7"],
            "metadata_pipeline_version": "metadata-v2",
            "section_path": ["Setup", "Calibration"],
            "firmware_applicability": [],
        },
        priority_score=0.75,
    )


@dataclass
class _CapturedClient:
    existing: set[str]

    def __post_init__(self) -> None:
        self.created: list[dict] = []
        self.upserts: list[tuple[str, list]] = []
        self.deletes: list[dict] = []
        self.payload_updates: list[dict] = []

    def collection_exists(self, name: str) -> bool:
        return name in self.existing

    def create_collection(self, **kwargs) -> None:
        self.created.append(kwargs)
        self.existing.add(kwargs["collection_name"])

    def upsert(self, collection_name: str, points: list, **kwargs) -> None:
        self.upserts.append((collection_name, list(points)))

    def delete(self, **kwargs) -> None:
        self.deletes.append(kwargs)

    def set_payload(self, **kwargs) -> None:
        self.payload_updates.append(kwargs)


def _store(monkeypatch, client: _CapturedClient) -> qdrant_store.QdrantStore:
    monkeypatch.setattr(qdrant_store, "embed_dense", lambda texts: [[0.1, 0.2] for _ in texts])
    store = object.__new__(qdrant_store.QdrantStore)
    store.client = client
    return store


def test_dense_upsert_preserves_identity_provenance_and_exact_count(monkeypatch):
    client = _CapturedClient(existing=set())
    store = _store(monkeypatch, client)
    chunks = [_chunk(index) for index in range(65)]

    store.upsert_chunks("manuals_test", chunks)

    assert [len(batch) for _, batch in client.upserts] == [64, 1]
    points = [point for _, batch in client.upserts for point in batch]
    assert len(points) == len(chunks)
    assert [point.id for point in points] == [chunk.id for chunk in chunks]
    for point, chunk in zip(points, chunks, strict=True):
        assert point.payload["chunk_id"] == chunk.id
        assert point.payload["source_document_id"] == "doc-1"
        assert point.payload["document_version_id"] == "v-1"
        assert point.payload["logical_node_ids_json"] == chunk.logical_node_ids_json
        assert point.payload["page_from"] == chunk.page_from
        assert point.payload["page_to"] == chunk.page_to
        assert point.payload["section_path"] == ["Setup", "Calibration"]
        assert point.payload["metadata_pipeline_version"] == "metadata-v2"
        assert point.payload["is_active"] is True


def test_repeated_dense_upsert_has_stable_ids_and_payloads(monkeypatch):
    client = _CapturedClient(existing={qdrant_store.collection_name("manuals_test")})
    store = _store(monkeypatch, client)
    chunks = [_chunk(1), _chunk(2)]

    store.upsert_chunks("manuals_test", chunks)
    first = [(point.id, point.payload) for _, batch in client.upserts for point in batch]
    store.upsert_chunks("manuals_test", chunks)
    second = [(point.id, point.payload) for _, batch in client.upserts[1:] for point in batch]

    assert first == second
    assert len({point_id for point_id, _ in first}) == len(chunks)


def test_document_metadata_upsert_uses_document_identity_as_point_id(monkeypatch):
    client = _CapturedClient(existing=set())
    store = _store(monkeypatch, client)
    documents = [
        {
            "source_document_id": "doc-1",
            "document_version_id": "v-7",
            "tenant_id": "tenant-1",
            "corpus_id": "manuals_test",
            "visibility_scope": "internal",
            "permissions_tags": ["role:maintainer"],
            "title": "MODEL-7 service manual",
            "source_filename": "model-7.pdf",
            "manufacturer": "Example",
            "product_family": "MODEL",
            "product_model": "MODEL-7",
            "document_kind": "manual",
            "is_active": True,
            "metadata_json": {
                "routing_product_models": ["MODEL-7"],
                "metadata_pipeline_version": "metadata-v2",
                "firmware_applicability": [],
            },
        }
    ]

    store.upsert_document_metadata("manuals_test", documents)

    points = [point for _, batch in client.upserts for point in batch]
    assert len(points) == 1
    point = points[0]
    assert point.id == "doc-1"
    assert point.payload["source_document_id"] == "doc-1"
    assert point.payload["document_version_id"] == "v-7"
    assert point.payload["tenant_id"] == "tenant-1"
    assert point.payload["corpus_id"] == "manuals_test"
    assert point.payload["visibility_scope"] == "internal"
    assert point.payload["permissions_tags"] == ["role:maintainer"]
    assert point.payload["source_filename"] == "model-7.pdf"
    assert point.payload["routing_product_models"] == ["MODEL-7"]
    assert point.payload["metadata_pipeline_version"] == "metadata-v2"
    assert point.payload["is_active"] is True
    assert point.payload["metadata_text"]


def test_bm25_upsert_sends_same_ids_payloads_and_exact_count(monkeypatch):
    client = _CapturedClient(existing={qdrant_store.bm25_collection_name("manuals_test")})
    store = _store(monkeypatch, client)
    requests: list[dict] = []

    class _Response:
        def raise_for_status(self) -> None:
            return None

    class _HttpClient:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def put(self, path, **kwargs):
            requests.append({"path": path, **kwargs})
            return _Response()

    monkeypatch.setattr(qdrant_store.httpx, "Client", _HttpClient)
    chunks = [_chunk(index) for index in range(65)]

    store.upsert_bm25_chunks("manuals_test", chunks)

    assert [len(request["json"]["points"]) for request in requests] == [64, 1]
    points = [point for request in requests for point in request["json"]["points"]]
    assert [point["id"] for point in points] == [chunk.id for chunk in chunks]
    assert all(point["vector"]["bm25"]["model"] == "qdrant/bm25" for point in points)
    assert all(point["payload"]["source_document_id"] == "doc-1" for point in points)
    assert all(point["payload"]["document_version_id"] == "v-1" for point in points)


def test_delete_is_scoped_to_document_version_and_never_unfiltered(monkeypatch):
    client = _CapturedClient(
        existing={
            qdrant_store.collection_name("manuals_test"),
            qdrant_store.bm25_collection_name("manuals_test"),
            qdrant_store.document_metadata_collection_name("manuals_test"),
        }
    )
    store = _store(monkeypatch, client)

    store.delete_document_chunks(
        "manuals_test",
        source_document_id="doc-1",
        document_version_id="v-1",
        exclude_chunk_ids=["chunk-001"],
    )
    store.delete_bm25_document_chunks(
        "manuals_test",
        source_document_id="doc-1",
        document_version_id="v-1",
        exclude_chunk_ids=["chunk-001"],
    )
    store.delete_document_metadata("manuals_test", source_document_id="doc-1", document_version_id="v-1")
    store.delete_document_chunks("manuals_test")
    store.delete_document_metadata("manuals_test")

    assert len(client.deletes) == 3
    for call in client.deletes:
        filter_object = call["points_selector"].filter
        assert filter_object.must
        assert any(condition.key in {"source_document_id", "document_version_id", "chunk_id"} for condition in filter_object.must)


def test_payload_refresh_updates_dense_and_bm25_collections_with_document_scope(monkeypatch):
    client = _CapturedClient(
        existing={
            qdrant_store.collection_name("manuals_test"),
            qdrant_store.bm25_collection_name("manuals_test"),
        }
    )
    store = _store(monkeypatch, client)
    monkeypatch.setattr(
        qdrant_store,
        "settings",
        replace(
            qdrant_store.settings,
            indexed_bm25_enabled=True,
            indexed_bm25_maintenance_enabled=True,
        ),
    )

    store.refresh_document_chunk_payload(
        "manuals_test",
        source_document_id="doc-1",
        payload={"is_active": False, "metadata_pipeline_version": "metadata-v3"},
    )

    assert [call["collection_name"] for call in client.payload_updates] == [
        qdrant_store.collection_name("manuals_test"),
        qdrant_store.bm25_collection_name("manuals_test"),
    ]
    for call in client.payload_updates:
        assert call["payload"] == {"is_active": False, "metadata_pipeline_version": "metadata-v3"}
        assert call["wait"] is True
        assert call["points"].must[0].key == "source_document_id"
