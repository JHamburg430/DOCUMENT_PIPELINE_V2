from __future__ import annotations

import logging

from manuals_rag_common.db import execute, fetch_all
from manuals_rag_common.config import settings
from manuals_rag_common.logging import configure_logging
from manuals_rag_common.ingestion_progress import complete_ingestion_step, fail_ingestion_step, start_ingestion_step
from manuals_rag_common.queue import dequeue
from manuals_rag_retrieval.document_metadata import enrich_document_metadata_with_chunk_signals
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


def _fetch_document_metadata_record(document_id: str) -> dict[str, object] | None:
    rows = fetch_all(
        """
        select
            sd.id as source_document_id,
            sd.current_version_id as document_version_id,
            sd.corpus_id,
            sd.title,
            sd.source_filename,
            sd.manufacturer,
            sd.product_family,
            sd.product_model,
            sd.document_kind,
            coalesce(dme.metadata_json, '{}'::jsonb) as metadata_json,
            true as is_active
        from source_documents sd
        left join document_metadata_extractions dme on dme.source_document_id = sd.id
        where sd.id = %s
        order by dme.extracted_at desc nulls last
        limit 1
        """,
        (document_id,),
    )
    if not rows:
        return None
    chunk_rows = fetch_all(
        "select metadata_json from retrieval_chunks where source_document_id = %s",
        (document_id,),
    )
    return enrich_document_metadata_with_chunk_signals(rows[0], chunk_rows)


def process_job(job: dict[str, str]) -> None:
    log.info(
        "worker_embed processing run_id=%s document_id=%s version_id=%s",
        job["run_id"],
        job["document_id"],
        job["version_id"],
    )
    current_step = "index_chunks"
    try:
        start_ingestion_step(job["run_id"], current_step)
        count_rows = fetch_all(
            "select count(*)::int as count from retrieval_chunks where document_version_id = %s",
            (job["version_id"],),
        )
        chunk_count = int(count_rows[0]["count"]) if count_rows else 0
        if not chunk_count:
            raise ValueError("No chunks available; preserving existing index.")
        document = fetch_all("select corpus_id from source_documents where id = %s", (job["document_id"],))
        if not document:
            raise ValueError("Document missing for embed job.")
        store = QdrantStore(timeout=30)
        metadata_record = _fetch_document_metadata_record(job["document_id"])
        if job.get("metadata_only"):
            if metadata_record is None:
                raise ValueError("Document metadata missing for metadata-only refresh.")
            store.refresh_document_chunk_payload(
                document[0]["corpus_id"],
                source_document_id=job["document_id"],
                payload=_chunk_metadata_payload(dict(metadata_record.get("metadata_json") or {})),
            )
        else:
            chunks = fetch_all("select * from retrieval_chunks where document_version_id = %s", (job["version_id"],))
            parsed_chunks = [
                RetrievalChunk.model_validate(
                    {
                        **chunk,
                        "document_version_id": str(chunk["document_version_id"]),
                        "source_document_id": str(chunk["source_document_id"]),
                        "logical_node_ids_json": chunk["logical_node_ids_json"],
                        "metadata_json": chunk["metadata_json"],
                    }
                )
                for chunk in chunks
            ]
            store.upsert_chunks(document[0]["corpus_id"], parsed_chunks)
            if settings.indexed_bm25_enabled:
                store.upsert_bm25_chunks(document[0]["corpus_id"], parsed_chunks)
            # Preserve the working index if embedding/upsert fails. Remove only
            # obsolete IDs after the replacement points have been accepted.
            store.delete_document_chunks(
                document[0]["corpus_id"],
                source_document_id=job["document_id"],
                document_version_id=job["version_id"],
                exclude_chunk_ids=[chunk.id for chunk in parsed_chunks],
            )
            if settings.indexed_bm25_enabled:
                store.delete_bm25_document_chunks(
                    document[0]["corpus_id"],
                    source_document_id=job["document_id"],
                    document_version_id=job["version_id"],
                    exclude_chunk_ids=[chunk.id for chunk in parsed_chunks],
                )
        complete_ingestion_step(
            job["run_id"],
            current_step,
            details={
                "corpus_id": document[0]["corpus_id"],
                "chunks_indexed": chunk_count,
                "metadata_only": bool(job.get("metadata_only")),
            },
        )

        current_step = "index_metadata"
        start_ingestion_step(job["run_id"], current_step)
        if metadata_record:
            store.upsert_document_metadata(document[0]["corpus_id"], [metadata_record])
        complete_ingestion_step(
            job["run_id"],
            current_step,
            details={"metadata_record_indexed": bool(metadata_record)},
        )

        current_step = "complete"
        start_ingestion_step(job["run_id"], current_step)
        # Completion is authoritative.  Clear any stale failure classification
        # left by an earlier worker attempt so a successful indexed run cannot
        # remain displayed as an embed failure.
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
