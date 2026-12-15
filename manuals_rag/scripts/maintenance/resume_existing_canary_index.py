"""One-shot guarded continuation for the isolated LJ-S8000 canary.

This is intentionally exact-scope and is invoked only after the read-only
parity artifact exists. It preserves the prior failed run/steps and delegates
the final parity check to the worker before metadata/finalization writes.
"""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import redis

from manuals_rag_common.db import fetch_all, fetch_one
from apps.worker_embed.main import process_job


RUN_ID = "1bdfde21-2ee4-44a3-9bd7-5ea46b29bd62"
DOCUMENT_ID = "e1f12274-afff-458c-a656-f45f5c8a55d2"
VERSION_ID = "58505267-e810-4b91-9e17-5bd2c11c1d9e"
TENANT_ID = "local-tenant"
CORPUS_ID = "rag_canary_ljs8000_20261022"


def main() -> int:
    run = fetch_one(
        """
        select ir.id, ir.status, ir.failure_class, ir.failure_reason,
               ir.source_document_id, ir.document_version_id,
               sd.tenant_id, sd.corpus_id, sd.current_version_id, sd.ingest_status
        from ingestion_runs ir join source_documents sd on sd.id = ir.source_document_id
        where ir.id = %s
        """,
        (RUN_ID,),
    )
    if not run or str(run["source_document_id"]) != DOCUMENT_ID or str(run["document_version_id"]) != VERSION_ID:
        raise RuntimeError("recovery identity mismatch")
    if str(run["status"]) != "failed" or str(run.get("failure_class") or "") != "EMBED_FAILED":
        raise RuntimeError("recovery requires the preserved failed embed run")
    if str(run["tenant_id"]) != TENANT_ID or str(run["corpus_id"]) != CORPUS_ID:
        raise RuntimeError("recovery tenant/corpus mismatch")
    if str(run["current_version_id"]) != VERSION_ID:
        raise RuntimeError("recovery version is not current")
    active = fetch_all(
        """
        select id, status from ingestion_runs
        where source_document_id = %s and document_version_id = %s
          and status in ('running', 'processing', 'parsed')
        """,
        (DOCUMENT_ID, VERSION_ID),
    )
    if active:
        raise RuntimeError(f"competing active run exists: {active}")
    queued = fetch_all(
        """
        select id, status from ingestion_runs
        where source_document_id = %s and document_version_id = %s and status = 'queued'
        """,
        (DOCUMENT_ID, VERSION_ID),
    )
    queue = redis.Redis.from_url("redis://redis:6379/0", decode_responses=True)
    queued_payloads = [
        item for item in queue.lrange("embed_jobs", 0, -1)
        if DOCUMENT_ID in item or VERSION_ID in item
    ]
    if queued_payloads:
        raise RuntimeError("matching embed payload is already queued")
    steps = fetch_all(
        "select step_key, status, error, detail_json, started_at, completed_at from ingestion_run_steps where run_id = %s order by sequence",
        (RUN_ID,),
    )
    if not any(str(step["step_key"]) == "index_chunks" and str(step["status"]) == "failed" for step in steps):
        raise RuntimeError("preserved index_chunks failure step is missing")
    attempt_id = str(uuid4())
    receipt = {
        "receipt": "existing_index_resume_attempt_v1",
        "attempt_id": attempt_id,
        "run": run,
        "prior_steps": steps,
        "other_queued_records": queued,
        "matching_redis_payloads": len(queued_payloads),
        "writes_allowed": ["document_metadata_index", "ingestion_step_progress", "finalization_status"],
        "writes_forbidden": ["dense_upsert", "embedding", "bm25_upsert", "delete", "reingest", "new_run"],
        "parity_rechecked_by_worker": True,
    }
    path = Path("/workspace/manuals_rag/test_reports") / f"existing_index_resume_{attempt_id}.json"
    path.write_text(json.dumps(receipt, indent=2, default=str) + "\n", encoding="utf-8")
    process_job({
        "run_id": RUN_ID,
        "document_id": DOCUMENT_ID,
        "version_id": VERSION_ID,
        "tenant_id": TENANT_ID,
        "corpus_id": CORPUS_ID,
        "resume_existing_index": True,
        "recovery_attempt_id": attempt_id,
    })
    print(json.dumps({"attempt_id": attempt_id, "run_id": RUN_ID, "receipt": str(path), "status": "completed"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
