from __future__ import annotations

from manuals_rag_common.db import fetch_one
from manuals_rag_common.logging import configure_logging
from manuals_rag_common.queue import dequeue, enqueue


def _tenant_bound_ingest_job(job: dict[str, str]) -> dict[str, str]:
    identity = fetch_one(
        """
        select ir.tenant_id, sd.corpus_id, ir.source_document_id, ir.document_version_id
        from ingestion_runs ir
        join source_documents sd on sd.id = ir.source_document_id
        where ir.id = %s
        """,
        (job.get("run_id"),),
    )
    if not identity:
        raise ValueError("REINDEX_RUN_IDENTITY_MISMATCH: ingestion run was not found.")
    if (
        str(identity["source_document_id"]) != str(job.get("document_id") or "")
        or str(identity["document_version_id"]) != str(job.get("version_id") or "")
    ):
        raise ValueError("REINDEX_RUN_IDENTITY_MISMATCH: queued document/version does not match the run.")
    for key in ("tenant_id", "corpus_id"):
        supplied = str(job.get(key) or "")
        if supplied and supplied != str(identity[key]):
            raise ValueError("REINDEX_TENANT_IDENTITY_MISMATCH: queued tenant/corpus does not match the run.")
    return {
        **job,
        "tenant_id": str(identity["tenant_id"]),
        "corpus_id": str(identity["corpus_id"]),
    }


def main() -> None:
    configure_logging()
    while True:
        job = dequeue("reindex_jobs", timeout=5)
        if not job:
            continue
        enqueue("ingest_jobs", _tenant_bound_ingest_job(job))


if __name__ == "__main__":
    main()
