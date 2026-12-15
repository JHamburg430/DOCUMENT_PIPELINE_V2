from __future__ import annotations

from types import SimpleNamespace

import pytest

from manuals_rag_retrieval.qdrant_store import QdrantStore, bm25_collection_name
from scripts.maintenance import dedupe_source_documents as dedupe


class _Client:
    def __init__(self, counts: dict[str, int]) -> None:
        self.counts = counts

    def collection_exists(self, name: str) -> bool:
        return name in self.counts

    def count(self, *, collection_name, count_filter, exact):
        assert exact is True
        assert count_filter.must[0].key == "source_document_id"
        return SimpleNamespace(count=self.counts[collection_name])


class _Store:
    def __init__(self, counts: dict[str, int] | None = None) -> None:
        self.client = _Client(counts or {})
        self.calls: list[tuple[str, str, dict]] = []

    def delete_document_chunks(self, corpus_id: str, **kwargs) -> None:
        self.calls.append(("dense", corpus_id, kwargs))

    def delete_bm25_document_chunks(self, corpus_id: str, **kwargs) -> None:
        self.calls.append(("bm25", corpus_id, kwargs))

    def delete_document_metadata(self, corpus_id: str, **kwargs) -> None:
        self.calls.append(("document_metadata", corpus_id, kwargs))


def _document() -> dict[str, str]:
    return {
        "id": "doc-duplicate",
        "corpus_id": "manuals_smoke",
        "current_version_id": "version-old",
    }


def test_duplicate_delete_removes_and_verifies_every_qdrant_lane_before_postgres(
    monkeypatch,
):
    counts = {
        dedupe.collection_name("manuals_smoke"): 0,
        dedupe.bm25_collection_name("manuals_smoke"): 0,
        dedupe.document_metadata_collection_name("manuals_smoke"): 0,
    }
    store = _Store(counts)
    postgres_calls: list[tuple[str, tuple[str]]] = []
    monkeypatch.setattr(dedupe, "execute", lambda query, params: postgres_calls.append((query, params)))

    remaining = dedupe._delete_duplicate_document(store, _document())

    assert [call[0] for call in store.calls] == ["dense", "bm25", "document_metadata"]
    assert all(call[2] == {"source_document_id": "doc-duplicate"} for call in store.calls)
    assert remaining == {"dense": 0, "bm25": 0, "document_metadata": 0}
    assert postgres_calls == [("delete from source_documents where id = %s", ("doc-duplicate",))]


def test_duplicate_delete_refuses_postgres_when_any_qdrant_lane_remains(monkeypatch):
    counts = {
        dedupe.collection_name("manuals_smoke"): 0,
        dedupe.bm25_collection_name("manuals_smoke"): 2,
        dedupe.document_metadata_collection_name("manuals_smoke"): 0,
    }
    store = _Store(counts)
    monkeypatch.setattr(
        dedupe,
        "execute",
        lambda *_args: pytest.fail("PostgreSQL must not be mutated while Qdrant orphans remain"),
    )

    with pytest.raises(RuntimeError, match="'bm25': 2"):
        dedupe._delete_duplicate_document(store, _document())


def test_main_defaults_to_dry_run(monkeypatch, tmp_path):
    plan = {
        "group_count": 1,
        "duplicate_document_count": 1,
        "groups": [{"duplicates": [_document()]}],
    }
    monkeypatch.setattr(dedupe, "_build_plan", lambda: plan)
    monkeypatch.setattr(dedupe, "_write_report", lambda *_args, **_kwargs: tmp_path / "plan.json")
    monkeypatch.setattr(
        dedupe,
        "QdrantStore",
        lambda: pytest.fail("dry-run must not connect to or mutate Qdrant"),
    )
    monkeypatch.setattr(
        dedupe,
        "execute",
        lambda *_args: pytest.fail("dry-run must not mutate PostgreSQL"),
    )

    dedupe.main([])


def test_bm25_delete_supports_document_wide_cleanup_and_rejects_unfiltered_delete():
    class Client:
        def __init__(self) -> None:
            self.deletes = []

        def collection_exists(self, name: str) -> bool:
            assert name == bm25_collection_name("manuals_smoke")
            return True

        def delete(self, **kwargs) -> None:
            self.deletes.append(kwargs)

    store = object.__new__(QdrantStore)
    store.client = Client()

    store.delete_bm25_document_chunks(
        "manuals_smoke",
        source_document_id="doc-duplicate",
    )
    store.delete_bm25_document_chunks("manuals_smoke")

    assert len(store.client.deletes) == 1
    deletion_filter = store.client.deletes[0]["points_selector"].filter
    assert [(condition.key, condition.match.value) for condition in deletion_filter.must] == [
        ("source_document_id", "doc-duplicate")
    ]
    assert not deletion_filter.must_not
