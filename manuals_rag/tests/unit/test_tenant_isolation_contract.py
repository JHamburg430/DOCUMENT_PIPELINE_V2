from pathlib import Path

import pytest

from apps.api import main
from apps.worker_reindex import main as reindex_worker
from manuals_rag_permissions.auth import Principal
from manuals_rag_retrieval import retriever


TENANT_A = Principal(subject="alice", role="operator", tenant_id="tenant-a")


def test_migration_backfills_and_constrains_operational_tenant_columns():
    migration = (
        Path(__file__).parents[2] / "infra" / "migrations" / "20261022_tenant_isolation.sql"
    ).read_text(encoding="utf-8")

    for table in ("ingestion_runs", "ingestion_run_steps", "app_runs", "app_run_events", "feedback"):
        assert f"alter table {table} add column if not exists tenant_id text" in migration
        assert f"alter table {table} alter column tenant_id set not null" in migration
    assert "source_documents_tenant_corpus_fk" in migration
    assert "app_run_events_tenant_run_fk" in migration
    assert "ingestion_run_steps_tenant_run_fk" in migration
    assert "update app_runs set tenant_id = 'local-tenant'" in migration
    assert "update feedback set tenant_id = 'local-tenant'" in migration


def test_run_listing_is_always_tenant_scoped(monkeypatch):
    captured = {}
    monkeypatch.setattr(main, "_fail_stale_running_runs", lambda tenant_id: None)

    def fake_fetch_all(query, params):
        captured.update(query=" ".join(query.split()), params=params)
        return []

    monkeypatch.setattr(main, "fetch_all", fake_fetch_all)

    assert main.list_app_runs(principal=TENANT_A) == []
    assert "where tenant_id = %s" in captured["query"]
    assert captured["params"][0] == "tenant-a"


def test_stale_run_cleanup_cannot_mutate_another_tenant(monkeypatch):
    captured = {}

    def fake_execute(query, params):
        captured.update(query=" ".join(query.split()), params=params)

    monkeypatch.setattr(main, "execute", fake_execute)

    main._fail_stale_running_runs("tenant-a")

    assert "and tenant_id = %s" in captured["query"]
    assert captured["params"] == ("tenant-a",)


def test_cross_tenant_document_and_tagged_document_fail_closed(monkeypatch):
    with pytest.raises(main.HTTPException, match="Requested corpus is not authorized"):
        main._authorize_document_scope(
            TENANT_A,
            {
                "tenant_id": "tenant-b",
                "corpus_id": "manuals",
                "visibility_scope": "internal",
                "permissions_tags": [],
            },
        )

    monkeypatch.setattr(
        main,
        "fetch_all",
        lambda *_args: [{"id": "manuals", "permissions_json": {"roles": ["operator"]}}],
    )
    with pytest.raises(main.HTTPException, match="Requested document is not authorized"):
        main._authorize_document_scope(
            TENANT_A,
            {
                "tenant_id": "tenant-a",
                "corpus_id": "manuals",
                "visibility_scope": "internal",
                "permissions_tags": ["role:admin"],
            },
        )


def test_postgres_lexical_lanes_receive_tenant_and_permission_predicates():
    where = []
    params = []

    retriever._append_tenant_access_predicates(
        where,
        params,
        {
            "tenant_id": "tenant-a",
            "visibility_scope": ["internal", "public"],
            "_allowed_permissions_tags": ["subject:alice"],
            "_enforce_access_policy": True,
        },
    )

    assert "metadata_json->>'tenant_id' = %s" in where
    assert "metadata_json->>'visibility_scope' = any(%s)" in where
    assert any("permissions_tags" in predicate and "?|" in predicate for predicate in where)
    assert params == ["tenant-a", ["internal", "public"], ["subject:alice"]]


def test_reindex_handoff_is_enriched_from_persisted_tenant_identity(monkeypatch):
    monkeypatch.setattr(
        reindex_worker,
        "fetch_one",
        lambda *_args: {
            "tenant_id": "tenant-a",
            "corpus_id": "manuals",
            "source_document_id": "doc-1",
            "document_version_id": "ver-1",
        },
    )

    enriched = reindex_worker._tenant_bound_ingest_job(
        {"run_id": "run-1", "document_id": "doc-1", "version_id": "ver-1"}
    )

    assert enriched["tenant_id"] == "tenant-a"
    assert enriched["corpus_id"] == "manuals"


def test_reindex_handoff_rejects_forged_tenant(monkeypatch):
    monkeypatch.setattr(
        reindex_worker,
        "fetch_one",
        lambda *_args: {
            "tenant_id": "tenant-a",
            "corpus_id": "manuals",
            "source_document_id": "doc-1",
            "document_version_id": "ver-1",
        },
    )

    with pytest.raises(ValueError, match="REINDEX_TENANT_IDENTITY_MISMATCH"):
        reindex_worker._tenant_bound_ingest_job(
            {
                "run_id": "run-1",
                "document_id": "doc-1",
                "version_id": "ver-1",
                "tenant_id": "tenant-b",
            }
        )
