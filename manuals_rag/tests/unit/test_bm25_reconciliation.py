from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from manuals_rag_retrieval import bm25_reconciliation as reconciliation


class _Point:
    def __init__(self, point_id: str, document_id: str, version_id: str) -> None:
        self.id = point_id
        self.payload = {
            "source_document_id": document_id,
            "document_version_id": version_id,
            "is_active": True,
        }


class _Client:
    def __init__(self) -> None:
        self.collections = {
            "manuals_corpus": [_Point("chunk-1", "doc-1", "version-1")],
            "manuals_corpus_bm25": [_Point("old-chunk", "doc-1", "version-1")],
        }

    def collection_exists(self, name: str) -> bool:
        return name in self.collections

    def get_collection(self, name: str):
        sparse_vectors = (
            {"bm25": SimpleNamespace(modifier=SimpleNamespace(value="idf"))}
            if name.endswith("_bm25")
            else {"sparse": SimpleNamespace(modifier=None)}
        )
        vectors = {} if name.endswith("_bm25") else {"dense": SimpleNamespace(size=1024)}
        return SimpleNamespace(
            status=SimpleNamespace(value="green"),
            config=SimpleNamespace(
                params=SimpleNamespace(vectors=vectors, sparse_vectors=sparse_vectors),
            ),
        )

    def scroll(self, *, collection_name: str, offset=None, **_kwargs):
        if offset is not None:
            return [], None
        return self.collections[collection_name], None


def _patch_sources(monkeypatch) -> None:
    monkeypatch.setattr(reconciliation, "_active_ingestion_run_ids", lambda _corpus_id: [])
    monkeypatch.setattr(
        reconciliation,
        "_current_chunk_rows",
        lambda _corpus_id, document_ids=None: [{
            "id": "chunk-1",
            "source_document_id": "doc-1",
            "document_version_id": "version-1",
            "is_active": True,
        }],
    )
    monkeypatch.setattr(
        reconciliation,
        "_source_documents",
        lambda _corpus_id: {"doc-1": {
            "id": "doc-1",
            "current_version_id": "version-1",
            "source_filename": "manual.pdf",
        }},
    )


def test_plan_is_deterministic_and_captures_bidirectional_divergence(monkeypatch):
    _patch_sources(monkeypatch)

    first = reconciliation.build_reconciliation_plan("corpus", client=_Client())
    second = reconciliation.build_reconciliation_plan("corpus", client=_Client())

    assert first == second
    assert first["plan_sha256"] == second["plan_sha256"]
    assert first["dense"]["missing_count"] == 0
    assert first["dense"]["extra_count"] == 0
    assert first["retrieval_policy"]["native_sparse_reconciled"] is True
    assert first["retrieval_policy"]["configured_query_backend"] == "native_sparse"
    assert first["retrieval_policy"]["configured_query_ready"] is True
    assert first["bm25"]["missing_count"] == 1
    assert first["bm25"]["extra_count"] == 1
    assert first["retrieval_policy"]["indexed_bm25_query_activation_ready"] is False
    assert first["affected_documents"] == [{
        "document_id": "doc-1",
        "current_version_id": "version-1",
        "source_filename": "manual.pdf",
        "expected_count": 1,
        "missing_count": 1,
        "extra_count": 1,
        "payload_mismatch_count": 0,
    }]
    assert first["safe_to_apply"] is True


def test_plan_rejects_an_existing_bm25_collection_with_the_wrong_vector_contract(monkeypatch):
    _patch_sources(monkeypatch)

    class InvalidBm25Client(_Client):
        def get_collection(self, name: str):
            info = super().get_collection(name)
            if name.endswith("_bm25"):
                info.config.params.sparse_vectors = {"sparse": SimpleNamespace(modifier=None)}
            return info

    plan = reconciliation.build_reconciliation_plan("corpus", client=InvalidBm25Client())

    assert plan["bm25"]["collection_exists"] is True
    assert plan["bm25"]["schema_valid"] is False
    assert plan["safe_to_apply"] is False


def test_missing_bm25_collection_is_repairable_but_not_query_ready(monkeypatch):
    _patch_sources(monkeypatch)
    client = _Client()
    client.collections.pop("manuals_corpus_bm25")

    plan = reconciliation.build_reconciliation_plan("corpus", client=client)

    assert plan["bm25"]["collection_exists"] is False
    assert plan["retrieval_policy"]["native_sparse_reconciled"] is True
    assert plan["retrieval_policy"]["indexed_bm25_reconciled"] is False
    assert plan["safe_to_apply"] is True


def test_dry_run_artifact_is_immutable(monkeypatch, tmp_path):
    _patch_sources(monkeypatch)
    monkeypatch.setattr(reconciliation, "QdrantClient", lambda **_kwargs: _Client())
    output = tmp_path / "plan.json"

    artifact = reconciliation.write_dry_run_artifact(
        run_id="bm25-reconcile-000000000001",
        corpus_id="corpus",
        output=output,
    )

    assert artifact["mode"] == "dry_run"
    assert artifact["plan_sha256"] == artifact["plan"]["plan_sha256"]
    assert json.loads(output.read_text(encoding="utf-8"))["plan_sha256"] == artifact["plan_sha256"]
    with pytest.raises(FileExistsError):
        reconciliation.write_dry_run_artifact(
            run_id="bm25-reconcile-000000000001",
            corpus_id="corpus",
            output=output,
        )


def test_apply_requires_maintenance_enablement_before_any_mutation(monkeypatch, tmp_path):
    plan_path = tmp_path / "plan.json"
    plan_path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        reconciliation,
        "settings",
        SimpleNamespace(indexed_bm25_enabled=False, indexed_bm25_maintenance_enabled=False),
    )

    with pytest.raises(RuntimeError, match="MAINTENANCE_ENABLED"):
        reconciliation.apply_accepted_plan(
            run_id="bm25-reconcile-000000000002",
            plan_artifact=plan_path,
            accepted_plan_sha256="a" * 64,
            snapshot_ref="snapshot",
            output=tmp_path / "apply.json",
        )


def test_apply_rejects_unaccepted_plan_sha_before_store_access(monkeypatch, tmp_path):
    _patch_sources(monkeypatch)
    plan = reconciliation.build_reconciliation_plan("corpus", client=_Client())
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps({
        "schema": reconciliation.ARTIFACT_SCHEMA,
        "mode": "dry_run",
        "status": "completed",
        "plan": plan,
        "plan_sha256": plan["plan_sha256"],
    }), encoding="utf-8")
    monkeypatch.setattr(
        reconciliation,
        "settings",
        SimpleNamespace(indexed_bm25_enabled=False, indexed_bm25_maintenance_enabled=True),
    )
    monkeypatch.setattr(
        reconciliation,
        "QdrantStore",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("store must not be opened")),
    )

    with pytest.raises(ValueError, match="SHA"):
        reconciliation.apply_accepted_plan(
            run_id="bm25-reconcile-000000000002",
            plan_artifact=plan_path,
            accepted_plan_sha256="f" * 64,
            snapshot_ref="snapshot",
            output=tmp_path / "apply.json",
        )


def test_apply_rejects_tampered_plan_content_even_when_recorded_sha_is_unchanged(monkeypatch, tmp_path):
    _patch_sources(monkeypatch)
    plan = reconciliation.build_reconciliation_plan("corpus", client=_Client())
    plan["corpus_id"] = "other-corpus"
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps({
        "schema": reconciliation.ARTIFACT_SCHEMA,
        "mode": "dry_run",
        "status": "completed",
        "plan": plan,
        "plan_sha256": plan["plan_sha256"],
    }), encoding="utf-8")
    monkeypatch.setattr(
        reconciliation,
        "settings",
        SimpleNamespace(
            indexed_bm25_enabled=False,
            indexed_bm25_query_enabled=False,
            indexed_bm25_maintenance_enabled=True,
        ),
    )

    with pytest.raises(ValueError, match="content does not match"):
        reconciliation.apply_accepted_plan(
            run_id="bm25-reconcile-000000000002",
            plan_artifact=plan_path,
            accepted_plan_sha256=plan["plan_sha256"],
            snapshot_ref="snapshot",
            output=tmp_path / "apply.json",
        )


def test_apply_requires_query_adoption_to_remain_disabled(monkeypatch, tmp_path):
    plan_path = tmp_path / "plan.json"
    plan_path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        reconciliation,
        "settings",
        SimpleNamespace(
            indexed_bm25_enabled=False,
            indexed_bm25_query_enabled=True,
            indexed_bm25_maintenance_enabled=True,
        ),
    )

    with pytest.raises(RuntimeError, match="QUERY_ENABLED must remain false"):
        reconciliation.apply_accepted_plan(
            run_id="bm25-reconcile-000000000002",
            plan_artifact=plan_path,
            accepted_plan_sha256="a" * 64,
            snapshot_ref="snapshot",
            output=tmp_path / "apply.json",
        )


def test_apply_uses_document_scoped_delete_current_upsert_and_final_identity_check(monkeypatch, tmp_path):
    _patch_sources(monkeypatch)
    accepted_plan = reconciliation.build_reconciliation_plan("corpus", client=_Client())
    verified_plan = {
        **accepted_plan,
        "bm25": {
            **accepted_plan["bm25"],
            "count": 1,
            "missing_count": 0,
            "extra_count": 0,
            "payload_mismatch_count": 0,
        },
        "retrieval_policy": {
            **accepted_plan["retrieval_policy"],
            "indexed_bm25_reconciled": True,
            "indexed_bm25_query_activation_ready": True,
        },
        "affected_documents": [],
        "safe_to_apply": True,
    }
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps({
        "schema": reconciliation.ARTIFACT_SCHEMA,
        "mode": "dry_run",
        "status": "completed",
        "plan": accepted_plan,
        "plan_sha256": accepted_plan["plan_sha256"],
    }), encoding="utf-8")
    monkeypatch.setattr(
        reconciliation,
        "settings",
        SimpleNamespace(indexed_bm25_enabled=False, indexed_bm25_maintenance_enabled=True),
    )
    monkeypatch.setattr(reconciliation, "_assert_quiescent", lambda _corpus_id: None)
    plans = iter([accepted_plan, verified_plan])
    monkeypatch.setattr(reconciliation, "build_reconciliation_plan", lambda *_args, **_kwargs: next(plans))
    monkeypatch.setattr(reconciliation, "_parsed_chunk", lambda row: SimpleNamespace(id=row["id"]))
    calls = []

    class Store:
        client = object()

        def __init__(self, **_kwargs):
            pass

        def delete_bm25_document_chunks(self, corpus_id, **kwargs):
            calls.append(("delete", corpus_id, kwargs))

        def upsert_bm25_chunks(self, corpus_id, chunks):
            calls.append(("upsert", corpus_id, [chunk.id for chunk in chunks]))

    monkeypatch.setattr(reconciliation, "QdrantStore", Store)
    output = tmp_path / "apply.json"

    artifact = reconciliation.apply_accepted_plan(
        run_id="bm25-reconcile-000000000002",
        plan_artifact=plan_path,
        accepted_plan_sha256=accepted_plan["plan_sha256"],
        snapshot_ref="snapshot-1",
        output=output,
    )

    assert calls == [
        ("delete", "corpus", {"source_document_id": "doc-1"}),
        ("upsert", "corpus", ["chunk-1"]),
    ]
    assert artifact["accepted_plan_sha256"] == accepted_plan["plan_sha256"]
    assert artifact["snapshot_ref"] == "snapshot-1"
    assert json.loads(output.read_text(encoding="utf-8"))["status"] == "completed"
