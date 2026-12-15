from __future__ import annotations

import json
import sys
from dataclasses import dataclass

import scripts.maintenance.ensure_qdrant_payload_indexes as payload_indexes
from scripts.maintenance.ensure_qdrant_payload_indexes import (
    ACCESS_INDEX_FIELDS,
    DOCUMENT_METADATA_INDEX_FIELDS,
    INDEX_FIELDS,
    collection_specs,
    ensure_indexes,
    plan_indexes,
)


@dataclass
class _Info:
    payload_schema: dict[str, object]
    status: str = "green"
    optimizer_status: str = "ok"


class _FakeClient:
    def __init__(self, fields: set[str]) -> None:
        self.info = _Info({field: object() for field in fields})
        self.created: list[str] = []

    def get_collection(self, _name: str) -> _Info:
        return self.info

    def create_payload_index(self, *, collection_name: str, field_name: str, field_schema: object, wait: bool) -> None:
        assert collection_name == "manuals_test"
        assert wait is True
        self.created.append(field_name)
        self.info.payload_schema[field_name] = field_schema


def test_visibility_filter_is_part_of_payload_index_contract() -> None:
    assert ACCESS_INDEX_FIELDS == (
        "tenant_id",
        "corpus_id",
        "visibility_scope",
        "permissions_tags",
    )
    assert all(field in INDEX_FIELDS for field in ACCESS_INDEX_FIELDS)
    client = _FakeClient(set(INDEX_FIELDS) - {"tenant_id"})

    result = ensure_indexes(client, "manuals_test", timeout_seconds=1)

    assert client.created == ["tenant_id"]
    assert result["verified"] == list(INDEX_FIELDS)


def test_collection_plan_covers_every_relevant_role_and_deduplicates_colocated_sparse() -> None:
    colocated = collection_specs("test", include_indexed_bm25=True)

    assert colocated[0]["collection"] == "manuals_test"
    assert colocated[0]["roles"] == ["dense", "native_sparse"]
    assert all(field in colocated[0]["required_fields"] for field in ACCESS_INDEX_FIELDS)
    assert any(spec["roles"] == ["document_metadata_selector"] for spec in colocated)
    assert any(spec["roles"] == ["indexed_bm25"] for spec in colocated)
    metadata = next(spec for spec in colocated if spec["roles"] == ["document_metadata_selector"])
    assert metadata["required_fields"] == list(DOCUMENT_METADATA_INDEX_FIELDS)

    distinct = collection_specs(
        "test",
        native_sparse_collection="manuals_test_native_sparse",
    )
    assert any(
        spec["collection"] == "manuals_test_native_sparse" and spec["roles"] == ["native_sparse"]
        for spec in distinct
    )


class _DryRunClient:
    created: list[object] = []

    def __init__(self, **_kwargs: object) -> None:
        self.created = []

    def get_collection(self, _name: str) -> _Info:
        return _Info({"tenant_id": object()})

    def create_payload_index(self, **kwargs: object) -> None:
        self.created.append(kwargs)
        raise AssertionError("dry-run must not create payload indexes")


def test_plan_is_auditable_and_does_not_create_indexes() -> None:
    specs = collection_specs("test", include_indexed_bm25=True)
    client = _DryRunClient()

    plan = plan_indexes(client, specs)

    assert client.created == []
    assert [entry["roles"] for entry in plan] == [
        ["dense", "native_sparse"],
        ["document_metadata_selector"],
        ["indexed_bm25"],
    ]
    assert all(entry["already_present"] == ["tenant_id"] for entry in plan)
    assert all("corpus_id" in entry["missing"] for entry in plan)


def test_cli_defaults_to_dry_run_includes_maintenance_bm25_and_reports_query_disabled(
    monkeypatch,
    capsys,
) -> None:
    client = _DryRunClient()
    monkeypatch.setattr(payload_indexes, "QdrantClient", lambda **_kwargs: client)
    monkeypatch.setenv("INDEXED_BM25_QUERY_ENABLED", "false")
    monkeypatch.setenv("INDEXED_BM25_MAINTENANCE_ENABLED", "true")
    monkeypatch.setattr(sys, "argv", ["ensure_qdrant_payload_indexes.py", "--corpus-id", "test"])

    assert payload_indexes.main() == 0
    report = json.loads(capsys.readouterr().out)

    assert report["schema"] == payload_indexes.PLAN_SCHEMA
    assert report["mode"] == "dry-run"
    assert report["indexed_bm25_query_enabled"] is False
    assert report["indexed_bm25_maintenance_included"] is True
    assert report["changes_required"] is True
    assert report["results"] == []
    assert any(entry["roles"] == ["indexed_bm25"] for entry in report["collections"])
    assert client.created == []


def test_cli_refuses_to_run_while_indexed_bm25_queries_are_enabled(monkeypatch, capsys) -> None:
    monkeypatch.setenv("INDEXED_BM25_QUERY_ENABLED", "true")
    monkeypatch.setattr(
        payload_indexes,
        "QdrantClient",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("must fail before connecting")),
    )
    monkeypatch.setattr(sys, "argv", ["ensure_qdrant_payload_indexes.py", "--corpus-id", "test"])

    assert payload_indexes.main() == 1
    error = json.loads(capsys.readouterr().err)
    assert "must remain disabled" in error["error"]
