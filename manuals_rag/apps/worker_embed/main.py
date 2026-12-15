from __future__ import annotations

import logging
from collections.abc import Iterator

from manuals_rag_common.db import execute, fetch_all, fetch_one
from manuals_rag_common.config import settings
from manuals_rag_common.logging import configure_logging
from manuals_rag_common.ingestion_progress import (
    complete_ingestion_step,
    fail_ingestion_step,
    start_ingestion_step,
    update_ingestion_step,
)
from manuals_rag_common.queue import dequeue
from manuals_rag_retrieval.document_metadata import (
    DOCUMENT_METADATA_SIGNAL_KEYS,
    enrich_document_metadata_with_chunk_signals,
)
from manuals_rag_retrieval.qdrant_store import QdrantStore
from manuals_rag_schemas.documents import RetrievalChunk

log = logging.getLogger(__name__)

DOCUMENT_METADATA_PAYLOAD_FIELDS = (
    "document_kind", "manufacturer", "companies", "product_family", "product_model",
    "product_families", "product_models", "devices", "part_numbers", "protocol_terms",
    "settings", "parameters", "menu_labels", "document_topics", "revision_date",
    "metadata_schema_version", "metadata_pipeline_version", "normalized_identifier_aliases",
    "routing_product_models", "routing_part_numbers", "routing_protocol_terms",
    "firmware_applicability", "software_applicability",
)


def _bm25_maintenance_enabled() -> bool:
    return bool(
        getattr(settings, "indexed_bm25_maintenance_enabled", getattr(settings, "indexed_bm25_enabled", False))
    )


def _chunk_metadata_payload(metadata: dict[str, object]) -> dict[str, object]:
    payload: dict[str, object] = {}
    for field in DOCUMENT_METADATA_PAYLOAD_FIELDS:
        key = (
            "document_protocol_terms" if field == "protocol_terms"
            else "document_menu_labels" if field == "menu_labels"
            else field
        )
        payload[key] = metadata.get(field)
    return payload


def _validated_embed_job_identity(job: dict[str, str]) -> dict[str, object]:
    identity = fetch_one(
        """
        select ir.source_document_id, ir.document_version_id,
               sd.tenant_id as run_tenant_id,
               sd.current_version_id, sd.corpus_id, sd.tenant_id
        from ingestion_runs ir
        join source_documents sd on sd.id = ir.source_document_id
        join document_versions dv
          on dv.id = ir.document_version_id
         and dv.source_document_id = ir.source_document_id
        where ir.id = %s
        """,
        (job["run_id"],),
    )
    if not identity:
        raise ValueError("EMBED_RUN_IDENTITY_MISMATCH: run/document/version identity was not found.")
    run_document_id = str(identity["source_document_id"])
    run_version_id = str(identity["document_version_id"])
    if run_document_id != str(job["document_id"]) or run_version_id != str(job["version_id"]):
        raise ValueError(
            "EMBED_RUN_IDENTITY_MISMATCH: queued document/version does not match the recorded ingestion run."
        )
    queued_tenant = str(job.get("tenant_id") or "")
    queued_corpus = str(job.get("corpus_id") or "")
    if (
        not queued_tenant
        or not queued_corpus
        or queued_tenant != str(identity["tenant_id"])
        or queued_tenant != str(identity["run_tenant_id"])
        or queued_corpus != str(identity["corpus_id"])
    ):
        raise ValueError(
            "EMBED_TENANT_IDENTITY_MISMATCH: queued tenant/corpus does not match the recorded ingestion run."
        )
    if str(identity["current_version_id"]) != run_version_id:
        raise ValueError(
            "EMBED_NON_CURRENT_VERSION_UNSUPPORTED: refusing to index a version that is no longer current."
        )
    return identity


def _fetch_document_metadata_record(document_id: str, version_id: str) -> dict[str, object] | None:
    rows = fetch_all(
        """
        select
            sd.id as source_document_id,
            sd.current_version_id as document_version_id,
            sd.tenant_id,
            sd.corpus_id,
            sd.visibility_scope,
            sd.permissions_tags,
            sd.title,
            sd.source_filename,
            sd.manufacturer,
            sd.product_family,
            sd.product_model,
            sd.document_kind,
            coalesce(dme.metadata_json, '{}'::jsonb) as metadata_json,
            true as is_active
        from source_documents sd
        left join document_metadata_extractions dme
          on dme.source_document_id = sd.id
         and dme.document_version_id = %s
        where sd.id = %s and sd.current_version_id = %s
        order by dme.extracted_at desc nulls last
        limit 1
        """,
        (version_id, document_id, version_id),
    )
    if not rows:
        return None
    metadata_record = rows[0]
    signal_pairs = ", ".join(
        f"%s::text, metadata_json -> %s::text" for _ in DOCUMENT_METADATA_SIGNAL_KEYS
    )
    signal_params = tuple(value for key in DOCUMENT_METADATA_SIGNAL_KEYS for value in (key, key))
    last_id: str | None = None
    while True:
        if last_id is None:
            chunk_rows = fetch_all(
                f"""
                select id, jsonb_strip_nulls(jsonb_build_object({signal_pairs})) as metadata_json
                from retrieval_chunks
                where source_document_id = %s and document_version_id = %s
                order by id limit %s
                """,
                (*signal_params, document_id, version_id, 1000),
            )
        else:
            chunk_rows = fetch_all(
                f"""
                select id, jsonb_strip_nulls(jsonb_build_object({signal_pairs})) as metadata_json
                from retrieval_chunks
                where source_document_id = %s and document_version_id = %s and id > %s
                order by id limit %s
                """,
                (*signal_params, document_id, version_id, last_id, 1000),
            )
        if not chunk_rows:
            break
        metadata_record = enrich_document_metadata_with_chunk_signals(metadata_record, chunk_rows)
        last_id = str(chunk_rows[-1]["id"])
        if len(chunk_rows) < 1000:
            break
    return metadata_record


def _iter_chunk_batches(version_id: str, *, batch_size: int = 512) -> Iterator[list[dict[str, object]]]:
    """Yield bounded retrieval-chunk pages without materializing the document."""
    if not 1 <= batch_size <= 2000:
        raise ValueError("batch_size must be between 1 and 2000")
    last_id: str | None = None
    while True:
        if last_id is None:
            rows = fetch_all(
                """
                select * from retrieval_chunks
                where document_version_id = %s
                order by id limit %s
                """,
                (version_id, batch_size),
            )
        else:
            rows = fetch_all(
                """
                select * from retrieval_chunks
                where document_version_id = %s and id > %s
                order by id limit %s
                """,
                (version_id, last_id, batch_size),
            )
        if not rows:
            return
        yield rows
        last_id = str(rows[-1]["id"])
        if len(rows) < batch_size:
            return


def _parse_chunk(row: dict[str, object], *, tenant_id: str, corpus_id: str) -> RetrievalChunk:
    metadata = dict(row.get("metadata_json") or {})
    if (
        str(metadata.get("tenant_id") or "") != tenant_id
        or str(metadata.get("corpus_id") or "") != corpus_id
    ):
        raise ValueError(
            "EMBED_CHUNK_TENANT_IDENTITY_MISMATCH: persisted chunk metadata is outside the queued tenant/corpus."
        )
    return RetrievalChunk.model_validate(
        {
            **row,
            "document_version_id": str(row["document_version_id"]),
            "source_document_id": str(row["source_document_id"]),
            "logical_node_ids_json": row["logical_node_ids_json"],
            "metadata_json": row["metadata_json"],
        }
    )


def _require_exact_existing_index(
    store: QdrantStore,
    *,
    corpus_id: str,
    tenant_id: str,
    source_document_id: str,
    document_version_id: str,
    chunks: list[RetrievalChunk],
) -> dict[str, object]:
    """Allow a resume only after a closed-world, read-only parity check."""
    audit = store.audit_document_chunks(
        corpus_id,
        chunks,
        tenant_id=tenant_id,
        source_document_id=source_document_id,
        document_version_id=document_version_id,
    )
    if not bool(audit.get("exact_match")):
        raise ValueError(
            "EMBED_EXISTING_INDEX_PARITY_FAILED: refusing continuation before exact index parity; "
            f"missing={len(audit.get('missing_ids', []))} "
            f"extra={len(audit.get('extra_ids', []))} "
            f"payload_mismatches={len(audit.get('payload_mismatches', {}))}"
        )
    return audit


def process_job(job: dict[str, str]) -> None:
    log.info(
        "worker_embed processing run_id=%s document_id=%s version_id=%s",
        job["run_id"],
        job["document_id"],
        job["version_id"],
    )
    identity = _validated_embed_job_identity(job)
    current_step = "index_chunks"
    try:
        if job.get("resume_existing_index"):
            # Keep the original failed step/error receipt intact while making
            # the guarded continuation visible to the UI as active work.
            execute(
                "update ingestion_runs set status = 'running', updated_at = now() where id = %s and status = 'failed'",
                (job["run_id"],),
            )
        else:
            execute(
                "update ingestion_runs set status = 'running', failure_class = null, failure_reason = null, updated_at = now() where id = %s and status in ('failed', 'parsed', 'running')",
                (job["run_id"],),
            )
        execute(
            """
            update ingestion_run_steps
            set status = 'queued', started_at = null, completed_at = null,
                duration_ms = null, detail_json = '{}'::jsonb, error = null
            where run_id = %s and step_key in ('index_metadata', 'complete')
              and status in ('queued', 'skipped', 'failed')
            """,
            (job["run_id"],),
        )
        start_ingestion_step(job["run_id"], current_step)
        count_rows = fetch_all(
            "select count(*)::int as count from retrieval_chunks where document_version_id = %s",
            (job["version_id"],),
        )
        chunk_count = int(count_rows[0]["count"]) if count_rows else 0
        if not chunk_count:
            raise ValueError("No chunks available; preserving existing index.")
        corpus_id = str(identity["corpus_id"])
        tenant_id = str(identity["tenant_id"])
        store = QdrantStore(timeout=30)
        metadata_record = _fetch_document_metadata_record(job["document_id"], job["version_id"])
        if job.get("metadata_only"):
            if metadata_record is None:
                raise ValueError("Document metadata missing for metadata-only refresh.")
            store.refresh_document_chunk_payload(
                corpus_id,
                tenant_id=tenant_id,
                source_document_id=job["document_id"],
                payload={
                    **_chunk_metadata_payload(dict(metadata_record.get("metadata_json") or {})),
                    "tenant_id": tenant_id,
                    "corpus_id": corpus_id,
                    "visibility_scope": str(metadata_record.get("visibility_scope") or "internal"),
                    "permissions_tags": list(metadata_record.get("permissions_tags") or []),
                },
            )
        else:
            if job.get("resume_existing_index"):
                chunks = [row for batch in _iter_chunk_batches(job["version_id"]) for row in batch]
                parsed_chunks = [_parse_chunk(row, tenant_id=tenant_id, corpus_id=corpus_id) for row in chunks]
                if _bm25_maintenance_enabled():
                    raise ValueError(
                        "EMBED_EXISTING_INDEX_BM25_UNVERIFIED: resume requires a separately audited BM25 index."
                    )
                parity = _require_exact_existing_index(
                    store,
                    corpus_id=corpus_id,
                    tenant_id=tenant_id,
                    source_document_id=job["document_id"],
                    document_version_id=job["version_id"],
                    chunks=parsed_chunks,
                )
                dense_collection_created = False
                bm25_collection_created = False
                log.info(
                    "worker_embed resumed exact existing index run_id=%s points=%s",
                    job["run_id"],
                    parity.get("total_points"),
                )
            else:
                dense_collection_created = False
                bm25_collection_created = False
                indexed_ids: list[str] = []
                batches = 0
                update_ingestion_step(
                    job["run_id"], current_step,
                    details={"chunks_total": chunk_count, "chunks_indexed": 0, "batch_size": 512},
                )
                for rows in _iter_chunk_batches(job["version_id"]):
                    parsed_chunks = [_parse_chunk(row, tenant_id=tenant_id, corpus_id=corpus_id) for row in rows]
                    indexed_ids.extend(chunk.id for chunk in parsed_chunks)
                    dense_collection_created = store.upsert_chunks(corpus_id, parsed_chunks) or dense_collection_created
                    if _bm25_maintenance_enabled():
                        bm25_collection_created = store.upsert_bm25_chunks(corpus_id, parsed_chunks) or bm25_collection_created
                    batches += 1
                    log.info(
                        "worker_embed indexed batch run_id=%s batch=%s chunks=%s total=%s/%s",
                        job["run_id"], batches, len(parsed_chunks), len(indexed_ids), chunk_count,
                    )
                    update_ingestion_step(
                        job["run_id"], current_step,
                        details={
                            "chunks_total": chunk_count,
                            "chunks_indexed": len(indexed_ids),
                            "batches_completed": batches,
                            "batch_size": 512,
                        },
                    )
                parsed_chunks = []
            # Preserve the working index if embedding/upsert fails. Remove only
            # obsolete IDs after replacement points have been accepted. A newly
            # created collection cannot contain obsolete points, and sending a
            # huge must-not list for it can turn a no-op into a Qdrant timeout.
            if not job.get("resume_existing_index") and not dense_collection_created:
                store.delete_document_chunks(
                    corpus_id,
                    tenant_id=tenant_id,
                    source_document_id=job["document_id"],
                    document_version_id=job["version_id"],
                    exclude_chunk_ids=indexed_ids,
                )
            if not job.get("resume_existing_index") and _bm25_maintenance_enabled() and not bm25_collection_created:
                store.delete_bm25_document_chunks(
                    corpus_id,
                    tenant_id=tenant_id,
                    source_document_id=job["document_id"],
                    document_version_id=job["version_id"],
                    exclude_chunk_ids=indexed_ids,
                )
        complete_ingestion_step(
            job["run_id"],
            current_step,
            details={
                "corpus_id": corpus_id,
                "chunks_indexed": chunk_count,
                "metadata_only": bool(job.get("metadata_only")),
                "resume_existing_index": bool(job.get("resume_existing_index")),
                "recovery_attempt_id": job.get("recovery_attempt_id"),
            },
        )

        current_step = "index_metadata"
        start_ingestion_step(job["run_id"], current_step)
        if metadata_record:
            store.upsert_document_metadata(corpus_id, [metadata_record])
        complete_ingestion_step(
            job["run_id"],
            current_step,
            details={"metadata_record_indexed": bool(metadata_record)},
        )

        current_step = "complete"
        start_ingestion_step(job["run_id"], current_step)
        # Completion is authoritative. Clear stale failure metadata left by a
        # prior worker attempt so a successfully indexed run is not displayed
        # as an embed failure.
        execute(
            """
            update ingestion_runs
            set status = 'completed', failure_class = null, failure_reason = null, updated_at = now()
            where id = %s
            """,
            (job["run_id"],),
        )
        execute("update source_documents set ingest_status = 'indexed', updated_at = now() where id = %s", (job["document_id"],))
        complete_ingestion_step(
            job["run_id"],
            current_step,
            details={"document_status": "indexed", "run_status": "completed"},
        )
        log.info(
            "worker_embed completed run_id=%s document_id=%s version_id=%s chunks=%s",
            job["run_id"],
            job["document_id"],
            job["version_id"],
            chunk_count,
        )
    except Exception as exc:
        fail_ingestion_step(job["run_id"], current_step, str(exc))
        raise


def main() -> None:
    configure_logging()
    log.info("worker_embed started")
    while True:
        job = dequeue("embed_jobs", timeout=5)
        if not job:
            continue
        try:
            process_job(job)
        except Exception:
            log.exception(
                "worker_embed failed run_id=%s document_id=%s version_id=%s",
                job.get("run_id"),
                job.get("document_id"),
                job.get("version_id"),
            )
            execute(
                """
                update ingestion_runs
                set status = 'failed', failure_class = 'EMBED_FAILED', failure_reason = %s, updated_at = now()
                where id = %s
                """,
                ("embed worker failure; check worker logs", job.get("run_id")),
            )
            execute(
                "update source_documents set ingest_status = 'failed', updated_at = now() where id = %s",
                (job.get("document_id"),),
            )


if __name__ == "__main__":
    main()
