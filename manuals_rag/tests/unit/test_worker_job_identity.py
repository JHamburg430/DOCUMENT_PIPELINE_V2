"""Fail-closed identity contracts for queued ingestion and embed work."""

from __future__ import annotations

import pytest

import apps.worker_embed.main as embed_worker
import apps.worker_ingest.main as ingest_worker


JOB = {
    "run_id": "run-1",
    "document_id": "document-1",
    "version_id": "version-1",
    "tenant_id": "tenant-1",
    "corpus_id": "manuals",
}


def _ingest_row(**updates: object) -> dict[str, object]:
    row: dict[str, object] = {
        "id": "document-1",
        "current_version_id": "version-1",
        "version_id": "version-1",
        "version_label": "initial",
        "run_source_document_id": "document-1",
        "run_document_version_id": "version-1",
        "tenant_id": "tenant-1",
        "run_tenant_id": "tenant-1",
        "corpus_id": "manuals",
        "storage_uri": "s3://manuals-originals/manual.pdf",
    }
    row.update(updates)
    return row


def _embed_row(**updates: object) -> dict[str, object]:
    row: dict[str, object] = {
        "source_document_id": "document-1",
        "document_version_id": "version-1",
        "current_version_id": "version-1",
        "corpus_id": "manuals",
        "tenant_id": "tenant-1",
        "run_tenant_id": "tenant-1",
    }
    row.update(updates)
    return row


def test_ingest_rejects_current_version_change_after_queue(monkeypatch):
    monkeypatch.setattr(
        ingest_worker,
        "fetch_one",
        lambda _query, _params: _ingest_row(current_version_id="version-2"),
    )

    with pytest.raises(ValueError, match="INGESTION_NON_CURRENT_VERSION_UNSUPPORTED"):
        ingest_worker._validated_ingestion_document(JOB)


@pytest.mark.parametrize(
    "updates",
    [
        {"run_source_document_id": "document-forged"},
        {"run_document_version_id": "version-forged"},
    ],
)
def test_ingest_rejects_forged_run_document_version_triple(monkeypatch, updates):
    monkeypatch.setattr(ingest_worker, "fetch_one", lambda _query, _params: _ingest_row(**updates))

    with pytest.raises(ValueError, match="INGESTION_RUN_IDENTITY_MISMATCH"):
        ingest_worker._validated_ingestion_document(JOB)


def test_embed_rejects_current_version_change_after_queue(monkeypatch):
    monkeypatch.setattr(
        embed_worker,
        "fetch_one",
        lambda _query, _params: _embed_row(current_version_id="version-2"),
    )

    with pytest.raises(ValueError, match="EMBED_NON_CURRENT_VERSION_UNSUPPORTED"):
        embed_worker._validated_embed_job_identity(JOB)


@pytest.mark.parametrize(
    "updates",
    [
        {"source_document_id": "document-forged"},
        {"document_version_id": "version-forged"},
    ],
)
def test_embed_rejects_forged_run_document_version_triple(monkeypatch, updates):
    monkeypatch.setattr(embed_worker, "fetch_one", lambda _query, _params: _embed_row(**updates))

    with pytest.raises(ValueError, match="EMBED_RUN_IDENTITY_MISMATCH"):
        embed_worker._validated_embed_job_identity(JOB)


def test_matching_worker_identities_are_accepted(monkeypatch):
    monkeypatch.setattr(ingest_worker, "fetch_one", lambda _query, _params: _ingest_row())
    monkeypatch.setattr(embed_worker, "fetch_one", lambda _query, _params: _embed_row())

    assert ingest_worker._validated_ingestion_document(JOB)["version_id"] == "version-1"
    assert embed_worker._validated_embed_job_identity(JOB)["corpus_id"] == "manuals"


@pytest.mark.parametrize("worker,row", [(ingest_worker, _ingest_row), (embed_worker, _embed_row)])
def test_worker_rejects_cross_tenant_queue_handoff(monkeypatch, worker, row):
    monkeypatch.setattr(worker, "fetch_one", lambda _query, _params: row())
    forged = {**JOB, "tenant_id": "tenant-2"}

    with pytest.raises(ValueError, match="TENANT_IDENTITY_MISMATCH"):
        (
            worker._validated_ingestion_document(forged)
            if worker is ingest_worker
            else worker._validated_embed_job_identity(forged)
        )
