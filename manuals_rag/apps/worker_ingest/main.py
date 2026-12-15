from __future__ import annotations

import json
import logging
import os
import re
from importlib.metadata import PackageNotFoundError, version as package_version
from urllib.parse import urlparse

import fitz

from manuals_rag_chunking.hierarchical import build_chunks
from manuals_rag_common.config import settings
from manuals_rag_common.db import execute, execute_many, fetch_all, fetch_one, json_dumps
from manuals_rag_common.ids import sha256_bytes
from manuals_rag_common.ingestion_progress import complete_ingestion_step, fail_ingestion_step, start_ingestion_step
from manuals_rag_common.logging import configure_logging
from manuals_rag_common.queue import dequeue, enqueue
from manuals_rag_common.storage import ObjectStore
from manuals_rag_normalizers.normalize import normalize_nodes
from manuals_rag_observability.metrics import INGEST_DURATION, PARSE_FAILURES
from manuals_rag_parsers.admission import (
    DocumentAdmissionError,
    admission_policy_from_settings,
    safe_failure_text,
    validate_pdf_admission,
)
from manuals_rag_parsers.isolated import isolation_policy_from_settings, parse_document_isolated
from manuals_rag_parsers.docling_parser import replay_docling_artifact
from manuals_rag_parsers.metadata import DocumentMetadata, MetadataSourceSegment, infer_document_metadata_from_segments
from manuals_rag_retrieval.graph_enrichment import enrich_graph_with_model
from manuals_rag_schemas.enums import DocumentKind, NodeType

log = logging.getLogger(__name__)
PAGE_IMAGE_SCALE = 1.5
TABLE_IMAGE_SCALE = 2.0


def _read_minio_uri(uri: str, *, tenant_id: str, max_bytes: int) -> bytes:
    parsed = urlparse(uri)
    object_name = parsed.path.lstrip("/")
    if (
        parsed.scheme != "s3"
        or parsed.netloc != settings.minio_bucket_originals
        or not object_name.startswith(f"{tenant_id}/")
    ):
        raise DocumentAdmissionError(
            "DOCUMENT_STORAGE_SCOPE_INVALID",
            "Stored document location is outside the tenant originals scope.",
        )
    store = ObjectStore()
    response = store.client.get_object(parsed.netloc, object_name)
    try:
        data = response.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise DocumentAdmissionError(
                "DOCUMENT_TOO_LARGE",
                "Document exceeds the configured byte limit.",
                http_status=413,
            )
        return data
    finally:
        response.close()
        response.release_conn()


def _artifact_object_name(tenant_id: str, artifact_bytes: bytes) -> str:
    return f"{tenant_id}/artifacts-sha256/{sha256_bytes(artifact_bytes)}.json"


def _parser_provenance(result: object) -> dict[str, object]:
    """Build nonsecret parse provenance before later metadata work can fail."""
    artifact = getattr(result, "docling_artifact", {}) or {}
    try:
        docling_version = package_version("docling")
    except PackageNotFoundError:
        docling_version = None
    return {
        "actual_parser": artifact.get("parser"),
        "fallback_used": artifact.get("parser") == "pymupdf_fallback",
        "fallback_allowed": os.getenv("DOCLING_ALLOW_FALLBACK", "false").lower() not in {"0", "false", "no"},
        "gpu_required": bool(settings.docling_require_gpu),
        "requested_device": settings.docling_device,
        "docling_package_version": docling_version,
        "build_identity": None,
        "build_identity_status": "unknown_not_recorded",
    }


def _persist_parse_receipt(document: dict[str, object], result: object) -> str:
    """Persist the parse artifact immediately, before metadata extraction."""
    artifact = json.loads(json.dumps(getattr(result, "docling_artifact", {}) or {}))
    artifact["parser_provenance"] = _parser_provenance(result)
    artifact["parse_receipt"] = {
        "page_count": int(getattr(result, "page_count", 0)),
        "logical_nodes": len(getattr(result, "logical_nodes", []) or []),
        "warnings": list(getattr(result, "parse_warnings", []) or []),
        "quality_score": float(getattr(result, "quality_score", 0.0)),
    }
    artifact_bytes = json.dumps(artifact, sort_keys=True).encode("utf-8")
    store = ObjectStore()
    object_name = _artifact_object_name(str(document["tenant_id"]), artifact_bytes)
    artifact_uri = (
        store.put_bytes("manuals-artifacts", object_name, artifact_bytes, "application/json")
        if not store.object_exists("manuals-artifacts", object_name)
        else f"s3://manuals-artifacts/{object_name}"
    )
    execute(
        """
        update document_versions
        set status = 'parse_completed', docling_artifact_uri = %s,
            page_count = %s, parse_profile = %s, ocr_used = %s,
            parse_warnings = %s::jsonb, quality_score = %s
        where id = %s
        """,
        (
            artifact_uri,
            int(getattr(result, "page_count", 0)),
            getattr(getattr(result, "profile", None), "value", None),
            bool(artifact.get("ocr_used")),
            json.dumps(list(getattr(result, "parse_warnings", []) or [])),
            float(getattr(result, "quality_score", 0.0)),
            document["version_id"],
        ),
    )
    return artifact_uri


def _asset_object_prefix(tenant_id: str, source_document_id: str, version_id: str) -> str:
    return f"{tenant_id}/document-assets/{source_document_id}/{version_id}"


def _validated_ingestion_document(job: dict[str, str]) -> dict[str, object]:
    """Bind queued work to the immutable identity recorded on its run.

    Source bytes still live on ``source_documents`` rather than
    ``document_versions``.  Until version-specific byte storage exists, a run
    for a version that is no longer current must fail closed instead of
    silently parsing the replacement bytes.
    """
    document = fetch_one(
        """
        select sd.*, dv.id as version_id, dv.version_label,
               ir.source_document_id as run_source_document_id,
               ir.document_version_id as run_document_version_id,
               sd.tenant_id as run_tenant_id
        from ingestion_runs ir
        join source_documents sd on sd.id = ir.source_document_id
        join document_versions dv
          on dv.id = ir.document_version_id
         and dv.source_document_id = ir.source_document_id
        where ir.id = %s
        """,
        (job["run_id"],),
    )
    if not document:
        raise ValueError("INGESTION_RUN_IDENTITY_MISMATCH: run/document/version identity was not found.")
    run_document_id = str(document["run_source_document_id"])
    run_version_id = str(document["run_document_version_id"])
    if run_document_id != str(job["document_id"]) or run_version_id != str(job["version_id"]):
        raise ValueError(
            "INGESTION_RUN_IDENTITY_MISMATCH: queued document/version does not match the recorded ingestion run."
        )
    queued_tenant = str(job.get("tenant_id") or "")
    queued_corpus = str(job.get("corpus_id") or "")
    if (
        not queued_tenant
        or not queued_corpus
        or queued_tenant != str(document["tenant_id"])
        or queued_tenant != str(document["run_tenant_id"])
        or queued_corpus != str(document["corpus_id"])
    ):
        raise ValueError(
            "INGESTION_TENANT_IDENTITY_MISMATCH: queued tenant/corpus does not match the recorded ingestion run."
        )
    if str(document["current_version_id"]) != run_version_id:
        raise ValueError(
            "INGESTION_NON_CURRENT_VERSION_UNSUPPORTED: source bytes are not version-scoped; refusing to parse "
            "a version that is no longer current."
        )
    return document


def _metadata_extraction_payload(metadata: object) -> dict[str, object]:
    return {
        "manufacturer": getattr(metadata, "manufacturer"),
        "companies": getattr(metadata, "companies"),
        "product_family": getattr(metadata, "product_family"),
        "product_model": getattr(metadata, "product_model"),
        "product_families": getattr(metadata, "product_families"),
        "product_models": getattr(metadata, "product_models"),
        "devices": getattr(metadata, "devices"),
        "part_numbers": getattr(metadata, "part_numbers"),
        "protocol_terms": getattr(metadata, "protocol_terms"),
        "settings": getattr(metadata, "settings"),
        "parameters": getattr(metadata, "parameters"),
        "menu_labels": getattr(metadata, "menu_labels"),
        "document_topics": getattr(metadata, "document_topics"),
        "title": getattr(metadata, "title"),
        "document_kind": getattr(metadata, "document_kind").value,
        "revision_date": getattr(metadata, "revision_date").isoformat() if getattr(metadata, "revision_date") else None,
        "effective_date": getattr(metadata, "effective_date").isoformat() if getattr(metadata, "effective_date") else None,
        "metadata_schema_version": getattr(metadata, "metadata_schema_version"),
        "metadata_evidence": getattr(metadata, "metadata_evidence"),
        "normalized_identifier_aliases": getattr(metadata, "normalized_identifier_aliases"),
        "routing_product_models": getattr(metadata, "routing_product_models"),
        "routing_part_numbers": getattr(metadata, "routing_part_numbers"),
        "routing_protocol_terms": getattr(metadata, "routing_protocol_terms"),
        "firmware_applicability": getattr(metadata, "firmware_applicability"),
        "software_applicability": getattr(metadata, "software_applicability"),
        "metadata_claims": getattr(metadata, "metadata_claims"),
        "metadata_pipeline_version": getattr(metadata, "metadata_pipeline_version"),
    }


def _metadata_source_segments(nodes: list[object]) -> list[MetadataSourceSegment]:
    return [
        MetadataSourceSegment(
            # Metadata identity must see literal source evidence that a retrieval-
            # oriented table normalization may intentionally omit. For example,
            # a contact/footer page can normalize to table cells while its raw
            # text still contains the publication's copyright-owner statement.
            text=str(getattr(node, "text_raw", "") or getattr(node, "text_normalized", "")),
            page_from=getattr(node, "page_from", None),
            page_to=getattr(node, "page_to", None),
            section_path=tuple(getattr(node, "section_path_json", []) or []),
            table_json=getattr(node, "table_json", None),
        )
        for node in nodes
        if str(getattr(node, "text_raw", "") or getattr(node, "text_normalized", "")).strip()
    ]


def _build_procedure_evidence_graph(
    *,
    chunks: list[object],
    metadata: dict[str, object],
) -> dict[str, object]:
    """Build a bounded, source-grounded procedure graph during ingestion.

    This graph is metadata context, not an answer cache. Every procedure/facet
    edge points to an indexed chunk and carries its page/section provenance.
    No model-generated relationship is persisted as a fact.
    """
    first_chunk = next(iter(chunks), None)
    graph_source_document_id = str(
        getattr(first_chunk, "source_document_id", "")
        or metadata.get("source_document_id")
        or ""
    )
    graph_document_version_id = str(
        getattr(first_chunk, "document_version_id", "")
        or metadata.get("document_version_id")
        or ""
    )
    nodes: list[dict[str, object]] = [{
        "id": "document",
        "type": "document",
        "title": metadata.get("title"),
        "source_filename": metadata.get("source_filename"),
        "product_model": metadata.get("product_model"),
        "source_document_id": graph_source_document_id,
        "document_version_id": graph_document_version_id,
    }]
    edges: list[dict[str, object]] = []
    seen_sections: set[str] = set()
    facet_patterns = (
        ("prerequisite", r"position a workpiece|before|prerequisite|starting"),
        ("entry", r"menu|setup|setting screen|button for 3 seconds|hold.*seconds"),
        ("action", r"press|hold|scan|sampling|registration"),
        ("release", r"release|scan is complete"),
        ("success", r"successful|flashes|completion|green light"),
        ("result", r"setting value|references are added|registered"),
    )
    # These identity nodes let retrieval expand from a model/accessory/settings
    # hit to the source document without relying on a generated relationship.
    for kind, values in (
        ("product_model", metadata.get("product_models") or [metadata.get("product_model")]),
        ("product_family", metadata.get("product_families") or [metadata.get("product_family")]),
        ("part_number", metadata.get("part_numbers")),
        ("protocol", metadata.get("protocol_terms")),
        ("setting", metadata.get("settings")),
    ):
        for value in values or []:
            if not value:
                continue
            entity_id = f"entity:{kind}:{re.sub(r'[^a-z0-9]+', '-', str(value).lower()).strip('-')}"
            nodes.append({
                "id": entity_id,
                "type": kind,
                "value": str(value),
                "source": "document_metadata",
                "source_document_id": graph_source_document_id,
                "document_version_id": graph_document_version_id,
            })
            edges.append({"from": "document", "to": entity_id, "relation": "identifies"})
    for index, chunk in enumerate(chunks):
        content = " ".join((
            str(getattr(chunk, "content", "") or ""),
            str(getattr(chunk, "content_for_rerank", "") or ""),
        ))
        chunk_type = getattr(chunk, "chunk_type", None)
        chunk_type = getattr(chunk_type, "value", chunk_type)
        is_structural = chunk_type in {"table_record", "procedure_record", "spec_record"}
        is_procedure = re.search(r"master\s+addition\s+calibration|added\s+registration", content, flags=re.I)
        if not (is_structural or is_procedure):
            continue
        chunk_id = str(getattr(chunk, "id", "") or f"chunk-{index}")
        section = " > ".join(str(value) for value in (getattr(chunk, "section_path_text", "") or "").split(" > ") if value) or "unknown"
        section_id = f"section:{section}"
        if section_id not in seen_sections:
            nodes.append({"id": section_id, "type": "section", "section": section, "source": "indexed_section_path"})
            edges.append({"from": "document", "to": section_id, "relation": "contains"})
            seen_sections.add(section_id)
        evidence_id = f"evidence:{chunk_id}"
        nodes.append({
            "id": evidence_id,
            "type": "evidence",
            "chunk_id": chunk_id,
            "pages": [getattr(chunk, "page_from", None), getattr(chunk, "page_to", None)],
            "section": section,
            "source": "indexed_chunk",
            "source_document_id": str(getattr(chunk, "source_document_id", "") or graph_source_document_id),
            "document_version_id": str(getattr(chunk, "document_version_id", "") or graph_document_version_id),
            "evidence_digest": sha256_bytes(
                f"{chunk_id}|{str(getattr(chunk, 'content', '') or '')}".encode("utf-8")
            ),
        })
        edges.extend([
            {"from": section_id, "to": evidence_id, "relation": "contains_evidence"},
            {"from": evidence_id, "to": "document", "relation": "from_document"},
        ])
        for kind, values in (
            ("product_model", metadata.get("product_models") or [metadata.get("product_model")]),
            ("product_family", metadata.get("product_families") or [metadata.get("product_family")]),
        ):
            for value in values or []:
                if value:
                    entity_id = f"entity:{kind}:{re.sub(r'[^a-z0-9]+', '-', str(value).lower()).strip('-')}"
                    edges.append({
                        "from": entity_id,
                        "to": evidence_id,
                        "relation": "has_evidence",
                        "evidence_id": evidence_id,
                    })
        for facet_id, pattern in facet_patterns:
            if re.search(pattern, content, flags=re.I):
                facet_node = f"facet:{facet_id}"
                if not any(node["id"] == facet_node for node in nodes):
                    nodes.append({"id": facet_node, "type": "facet", "facet_id": facet_id, "source": "source_text_pattern"})
                edges.append({
                    "from": facet_node,
                    "to": evidence_id,
                    "relation": "supported_by",
                    "evidence_id": evidence_id,
                })
    if not any(node["type"] == "facet" for node in nodes):
        return {"schema": "procedure-evidence-graph-v1", "scope": "document", "nodes": [], "edges": [], "source_grounded": True}
    return {
        "schema": "procedure-evidence-graph-v1",
        "scope": "document",
        "source_grounded": True,
        "model_edges_allowed": False,
        "nodes": nodes[:120],
        "edges": edges[:240],
    }


def _deferred_document_metadata(filename: str) -> DocumentMetadata:
    """Represent a successful parse whose authoritative metadata is intentionally deferred."""
    return DocumentMetadata(
        manufacturer="",
        companies=[],
        product_family=None,
        product_model=None,
        product_families=[],
        product_models=[],
        devices=[],
        part_numbers=[],
        protocol_terms=[],
        settings=[],
        parameters=[],
        menu_labels=[],
        document_topics=[],
        title=filename.rsplit(".", 1)[0],
        document_kind=DocumentKind.manual,
        revision_date=None,
        effective_date=None,
        metadata_pipeline_version="deferred_ocr_repair",
    )


def _validate_chunk_materialization(*, chunks: list[object], normalized_nodes: list[object], page_count: int) -> None:
    """Fail closed when parsing produced no answer-bearing retrieval corpus."""
    if not chunks:
        raise ValueError(
            "INGESTION_NO_RETRIEVAL_CHUNKS: parsing completed but produced no answer-bearing retrieval chunks; "
            "repair text/OCR extraction before marking the document indexed."
        )
    invalid = [
        str(getattr(chunk, "id", ""))
        for chunk in chunks
        if not str(getattr(chunk, "content", "") or "").strip()
        or int(getattr(chunk, "page_from", 0) or 0) < 1
        or int(getattr(chunk, "page_to", 0) or 0) < int(getattr(chunk, "page_from", 0) or 0)
        or int(getattr(chunk, "page_to", 0) or 0) > page_count
    ]
    if invalid:
        raise ValueError(
            f"INGESTION_INVALID_RETRIEVAL_CHUNKS: {len(invalid)} chunks have empty content or invalid page provenance."
        )
    node_ids = {str(getattr(node, "id", "")) for node in normalized_nodes}
    dangling = [
        str(getattr(chunk, "id", ""))
        for chunk in chunks
        if {
            str(value)
            for value in (getattr(chunk, "logical_node_ids_json", []) or [])
            if str(value)
        }
        - node_ids
    ]
    if dangling:
        raise ValueError(
            f"INGESTION_DANGLING_NODE_REFERENCES: {len(dangling)} chunks reference logical nodes that will not be persisted."
        )
    unlinked = [
        str(getattr(chunk, "id", ""))
        for chunk in chunks
        if not ({str(value) for value in (getattr(chunk, "logical_node_ids_json", []) or [])} & node_ids)
        and not str(getattr(chunk, "section_path_text", "") or "").strip()
    ]
    if unlinked:
        raise ValueError(f"INGESTION_UNLINKED_RETRIEVAL_CHUNKS: {len(unlinked)} chunks have no logical-node provenance.")


def _mark_document_failed_unless_active_corpus(source_document_id: str) -> None:
    """Keep a previously usable corpus usable when a replacement parse fails."""
    execute(
        """
        update source_documents sd
        set ingest_status = case
                when exists (
                    select 1
                    from retrieval_chunks rc
                    where rc.source_document_id = sd.id
                      and rc.document_version_id = sd.current_version_id
                      and rc.is_active = true
                 )
                 and (
                    sd.ingest_status = 'indexed'
                    or exists (
                        select 1
                        from ingestion_runs prior_run
                        where prior_run.source_document_id = sd.id
                          and prior_run.document_version_id = sd.current_version_id
                          and prior_run.status = 'completed'
                    )
                 )
                then 'indexed'
                when sd.ingest_status = 'parsed'
                 and exists (
                    select 1
                    from retrieval_chunks rc
                    where rc.source_document_id = sd.id
                      and rc.document_version_id = sd.current_version_id
                      and rc.is_active = true
                 )
                then 'parsed'
                else 'failed'
            end,
            updated_at = now()
        where sd.id = %s
        """,
        (source_document_id,),
    )


def _put_once(store: ObjectStore, bucket: str, object_name: str, data: bytes, content_type: str) -> str:
    if not store.object_exists(bucket, object_name):
        return store.put_bytes(bucket, object_name, data, content_type)
    return f"s3://{bucket}/{object_name}"


def _read_scoped_object_uri(uri: str, *, bucket: str, tenant_id: str, max_bytes: int) -> bytes:
    """Read one already-recorded tenant-scoped object without exposing it."""
    parsed = urlparse(uri)
    object_name = parsed.path.lstrip("/")
    if parsed.scheme != "s3" or parsed.netloc != bucket or not object_name.startswith(f"{tenant_id}/"):
        raise DocumentAdmissionError("DOCUMENT_STORAGE_SCOPE_INVALID", "Stored artifact location is outside the tenant scope.")
    store = ObjectStore()
    response = store.client.get_object(parsed.netloc, object_name)
    try:
        data = response.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise DocumentAdmissionError("ARTIFACT_TOO_LARGE", "Retained parse artifact exceeds the configured limit.", http_status=413)
        return data
    finally:
        response.close()
        response.release_conn()


def _replay_retained_artifact_job(job: dict[str, str]) -> None:
    """Complete a failed metadata run from its verified retained Docling artifact.

    This path is deliberately insert-only: it refuses any pre-existing nodes or
    chunks, performs no parser inference, and leaves the original failed run
    untouched. Indexing is handed to the normal embed worker after persistence.
    """
    run_id = str(job["run_id"])
    document = _validated_ingestion_document(job)
    current_step = "load_source"
    try:
        execute(
            "update ingestion_runs set status='running', failure_class=null, failure_reason=null, updated_at=now() where id=%s",
            (run_id,),
        )
        start_ingestion_step(run_id, current_step, details={"replay": True, "source_run_id": job.get("source_run_id")})
        raw = _read_minio_uri(
            str(document["storage_uri"]),
            tenant_id=str(document["tenant_id"]),
            max_bytes=admission_policy_from_settings(settings).max_file_bytes,
        )
        if sha256_bytes(raw) != str(document["sha256"]):
            raise DocumentAdmissionError("DOCUMENT_INTEGRITY_MISMATCH", "Replay source bytes do not match the admitted hash.")
        complete_ingestion_step(run_id, current_step, details={"replay": True, "bytes_loaded": len(raw)})

        artifact_uri = str(job.get("artifact_uri") or "")
        artifact_raw = _read_scoped_object_uri(
            artifact_uri,
            bucket=settings.minio_bucket_artifacts,
            tenant_id=str(document["tenant_id"]),
            max_bytes=512 * 1024 * 1024,
        )
        artifact = json.loads(artifact_raw)
        receipt = dict(artifact.get("parse_receipt") or {})
        current_step = "parse"
        start_ingestion_step(run_id, current_step, details={"replay": True, "artifact_uri": artifact_uri, "inference_performed": False})
        result = replay_docling_artifact(
            str(document["version_id"]),
            str(document["source_filename"]),
            raw,
            artifact,
            expected_source_sha256=str(document["sha256"]),
            expected_page_count=int(receipt.get("page_count") or 0),
            expected_logical_node_count=int(receipt.get("logical_nodes") or 0),
        )
        replay_artifact_bytes = json.dumps(result.docling_artifact, sort_keys=True).encode("utf-8")
        replay_artifact_uri = _put_once(
            ObjectStore(),
            "manuals-artifacts",
            _artifact_object_name(str(document["tenant_id"]), replay_artifact_bytes),
            replay_artifact_bytes,
            "application/json",
        )
        complete_ingestion_step(run_id, current_step, details={
            "replay": True,
            "artifact_uri": replay_artifact_uri,
            "page_count": result.page_count,
            "logical_nodes": len(result.logical_nodes),
            "parser_provenance": _parser_provenance(result),
        })

        current_step = "normalize"
        start_ingestion_step(run_id, current_step, details={"replay": True, "input_nodes": len(result.logical_nodes)})
        normalized = normalize_nodes(result.logical_nodes)
        complete_ingestion_step(run_id, current_step, details={"replay": True, "normalized_nodes": len(normalized)})

        metadata_row = fetch_one(
            "select metadata_json from document_metadata_extractions where source_document_id = %s and document_version_id = %s order by extracted_at desc limit 1",
            (document["id"], document["version_id"]),
        )
        metadata = dict(metadata_row.get("metadata_json") or {}) if metadata_row else {}
        if not metadata:
            raise ValueError("REPLAY_METADATA_MISSING: retained metadata recovery is required before artifact replay.")
        metadata.update({
            "tenant_id": document["tenant_id"], "corpus_id": document["corpus_id"],
            "title": document["title"], "source_filename": document["source_filename"],
            "language": document["language"], "visibility_scope": document["visibility_scope"],
            "permissions_tags": document["permissions_tags"] or [], "version_label": document["version_label"],
            "ingest_run_id": run_id, "parse_profile": result.profile.value,
            "ocr_used": bool(result.docling_artifact.get("ocr_used")), "is_active": True,
        })
        current_step = "metadata"
        start_ingestion_step(run_id, current_step, details={"replay": True, "metadata_reused": True, "metadata_pipeline_version": metadata.get("metadata_pipeline_version")})
        complete_ingestion_step(run_id, current_step, details={"replay": True, "metadata_reused": True, "metadata_claim_count": len(metadata.get("metadata_claims") or [])})

        current_step = "chunk"
        start_ingestion_step(run_id, current_step, details={"replay": True, "normalized_nodes": len(normalized)})
        chunk_metadata = dict(metadata)
        # The full graph is document-scoped.  Do not copy it into every chunk
        # during retained-artifact replay; chunks carry a validated reference.
        chunk_metadata.pop("procedure_evidence_graph", None)
        chunks = build_chunks(
            source_document_id=document["id"], document_version_id=document["version_id"],
            title=document["title"], nodes=normalized, metadata=chunk_metadata,
        )
        _validate_chunk_materialization(chunks=chunks, normalized_nodes=normalized, page_count=result.page_count)
        graph = _build_procedure_evidence_graph(chunks=chunks, metadata=metadata)
        if settings.metadata_graph_enrichment_enabled and graph.get("nodes") and not job.get("artifact_replay"):
            try:
                graph = enrich_graph_with_model(graph=graph, chunks=chunks, model=settings.ollama_metadata_model, timeout=settings.metadata_graph_enrichment_timeout_seconds)
            except Exception as exc:
                # Deterministic graph evidence remains valid; model enrichment
                # is optional and must never strand the ingestion worker.
                graph = {
                    **graph,
                    "model_edges_allowed": False,
                    "model_enrichment": {
                        "status": "timed_out" if exc.__class__.__name__.lower().endswith("timeout") else "failed",
                        "accepted": 0,
                        "rejected": 0,
                        "model": settings.ollama_metadata_model,
                        "error_type": exc.__class__.__name__,
                    },
                }
        elif job.get("artifact_replay"):
            graph = {
                **graph,
                "model_edges_allowed": False,
                "model_enrichment": {
                    "status": "skipped_replay_deterministic_only",
                    "accepted": 0,
                    "rejected": 0,
                    "model": settings.ollama_metadata_model,
                },
            }
        metadata["procedure_evidence_graph"] = graph
        for chunk in chunks:
            chunk.metadata_json["procedure_evidence_graph_ref"] = {
                "scope": "document_metadata_extractions",
                "document_version_id": str(document["version_id"]),
                "node_count": len(graph.get("nodes") or []),
                "edge_count": len(graph.get("edges") or []),
            }
        complete_ingestion_step(run_id, current_step, details={"replay": True, "chunk_count": len(chunks), "graph_nodes": len(graph.get("nodes") or []), "graph_edges": len(graph.get("edges") or [])})

        current_step = "assets"
        start_ingestion_step(run_id, current_step, details={"replay": True, "page_count": result.page_count})
        assets = _store_document_images(
            store=ObjectStore(), raw_pdf=raw, artifact=result.docling_artifact,
            tenant_id=str(document["tenant_id"]), source_document_id=str(document["id"]), version_id=str(document["version_id"]),
        )
        result.docling_artifact["image_assets"] = assets
        complete_ingestion_step(run_id, current_step, details={"replay": True, "page_images": len(assets.get("page_images", [])), "table_images": len(assets.get("table_images", []))})

        current_step = "persist"
        start_ingestion_step(run_id, current_step, details={"replay": True, "insert_only": True, "nodes": len(normalized), "chunks": len(chunks)})
        existing = fetch_one(
            "select (select count(*) from logical_nodes where document_version_id = %s)::int as nodes, (select count(*) from retrieval_chunks where document_version_id = %s)::int as chunks",
            (document["version_id"], document["version_id"]),
        )
        existing_nodes = int(existing["nodes"] or 0)
        existing_chunks = int(existing["chunks"] or 0)
        if existing_nodes not in (0, len(normalized)):
            raise ValueError(
                f"REPLAY_TARGET_PARTIAL_NODES: expected {len(normalized)}, found {existing_nodes}; refusing ambiguous resume."
            )
        if existing_chunks > len(chunks):
            raise ValueError(
                f"REPLAY_TARGET_INVALID_CHUNKS: expected at most {len(chunks)}, found {existing_chunks}."
            )

        # Keep each transaction bounded.  A single 22k/34k-row executemany
        # materializes too much text/JSON and can OOM the worker.  Committed
        # node batches are safe to reuse on retry; chunk IDs are filtered so a
        # retry cannot duplicate a partially persisted chunk set.
        if existing_nodes == 0:
            node_query = """insert into logical_nodes (id, document_version_id, node_type, ordinal, depth, heading_text, section_path_json, page_from, page_to, text_raw, text_normalized, table_json, caption_text, warning_level, procedure_step_number, spec_name, spec_value, spec_unit, keywords_json, citability_score, token_count) values (%s,%s,%s,%s,%s,%s,%s::jsonb,%s,%s,%s,%s,%s::jsonb,%s,%s,%s,%s,%s,%s,%s::jsonb,%s,%s)"""
            for offset in range(0, len(normalized), 1000):
                node_batch = [
                    (n.id, n.document_version_id, n.node_type.value, n.ordinal, n.depth, n.heading_text, json_dumps(n.section_path_json), n.page_from, n.page_to, n.text_raw, n.text_normalized, json_dumps(n.table_json), n.caption_text, n.warning_level, n.procedure_step_number, n.spec_name, n.spec_value, n.spec_unit, json_dumps(n.keywords_json), n.citability_score, n.token_count)
                    for n in normalized[offset : offset + 1000]
                ]
                execute_many(node_query, node_batch)

        existing_chunk_ids = {
            str(row["id"])
            for row in fetch_all(
                "select id from retrieval_chunks where document_version_id = %s",
                (document["version_id"],),
            )
        }
        chunk_query = """insert into retrieval_chunks (id, document_version_id, source_document_id, logical_node_ids_json, chunk_type, chunk_level, title, section_path_text, page_from, page_to, content, content_for_sparse, content_for_dense, content_for_rerank, metadata_json, is_active, priority_score) values (%s,%s,%s,%s::jsonb,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s,%s)"""
        for offset in range(0, len(chunks), 1000):
            chunk_batch = [
                (c.id, c.document_version_id, c.source_document_id, json_dumps(c.logical_node_ids_json), c.chunk_type.value, c.chunk_level, c.title, c.section_path_text, c.page_from, c.page_to, c.content, c.content_for_sparse, c.content_for_dense, c.content_for_rerank, json_dumps(c.metadata_json), c.is_active, c.priority_score)
                for c in chunks[offset : offset + 1000]
                if str(c.id) not in existing_chunk_ids
            ]
            execute_many(chunk_query, chunk_batch)
        execute("update document_versions set status='parsed', docling_artifact_uri=%s, page_count=%s, parse_profile=%s, ocr_used=%s, parse_warnings=%s::jsonb, quality_score=%s, ingested_at=now() where id=%s", (replay_artifact_uri, result.page_count, result.profile.value, bool(result.docling_artifact.get("ocr_used")), json.dumps(result.parse_warnings), result.quality_score, document["version_id"]))
        execute(
            "update document_metadata_extractions set metadata_json = metadata_json || %s::jsonb, extracted_at = now() where source_document_id = %s and document_version_id = %s",
            (json_dumps({"procedure_evidence_graph": graph}), document["id"], document["version_id"]),
        )
        execute("update source_documents set ingest_status='parsed', updated_at=now() where id=%s and current_version_id=%s", (document["id"], document["version_id"]))
        complete_ingestion_step(run_id, current_step, details={"replay": True, "insert_only": True, "nodes_persisted": len(normalized), "chunks_persisted": len(chunks), "artifact_uri": replay_artifact_uri})
        execute("update ingestion_runs set status='parsed', updated_at=now() where id=%s", (run_id,))
        enqueue("embed_jobs", {"run_id": run_id, "document_id": document["id"], "version_id": document["version_id"], "tenant_id": document["tenant_id"], "corpus_id": document["corpus_id"], "artifact_replay": True})
    except Exception as exc:
        failure_text = safe_failure_text(exc)
        fail_ingestion_step(run_id, current_step, failure_text)
        execute("update ingestion_runs set status='failed', failure_class='PARSE_FAILED', failure_reason=%s, updated_at=now() where id=%s", (failure_text, run_id))
        _mark_document_failed_unless_active_corpus(str(document["id"]))
        raise


def _render_page_image(page: fitz.Page, *, scale: float = PAGE_IMAGE_SCALE, clip: fitz.Rect | None = None) -> bytes:
    pixmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False, clip=clip)
    return pixmap.tobytes("png")


def _docling_page_no(raw_page_no: int, *, batch_start: int, batch_end: int) -> int:
    batch_size = batch_end - batch_start + 1
    if batch_start > 1 and 1 <= raw_page_no <= batch_size:
        return batch_start + raw_page_no - 1
    return raw_page_no


def _table_bbox_rect(page: fitz.Page, bbox: dict[str, object]) -> fitz.Rect | None:
    try:
        left = float(bbox.get("l", bbox.get("x0")))
        right = float(bbox.get("r", bbox.get("x1")))
        top = float(bbox.get("t", bbox.get("y0")))
        bottom = float(bbox.get("b", bbox.get("y1")))
    except (TypeError, ValueError):
        return None
    origin = str(bbox.get("coord_origin") or "").lower()
    if "bottom" in origin:
        y0 = page.rect.height - top
        y1 = page.rect.height - bottom
    else:
        y0 = top
        y1 = bottom
    x0, x1 = sorted((left, right))
    y0, y1 = sorted((y0, y1))
    rect = fitz.Rect(x0, y0, x1, y1) + (-4, -4, 4, 4)
    rect = rect & page.rect
    if rect.is_empty or rect.width <= 1 or rect.height <= 1:
        return None
    return rect


def _docling_table_specs(artifact: dict[str, object]) -> list[dict[str, object]]:
    specs: list[dict[str, object]] = []
    for batch in artifact.get("batches", []):
        if not isinstance(batch, dict):
            continue
        batch_start, batch_end = batch.get("page_range", [1, 1])
        document = batch.get("document") or {}
        if not isinstance(document, dict):
            continue
        for table_index, table in enumerate(document.get("tables", []) or [], start=1):
            if not isinstance(table, dict):
                continue
            prov = table.get("prov") or []
            if not prov or not isinstance(prov[0], dict):
                continue
            raw_page_no = int(prov[0].get("page_no") or batch_start)
            bbox = prov[0].get("bbox")
            if not isinstance(bbox, dict):
                continue
            specs.append(
                {
                    "table_index": len(specs) + 1,
                    "batch_table_index": table_index,
                    "page": _docling_page_no(raw_page_no, batch_start=int(batch_start), batch_end=int(batch_end)),
                    "bbox": bbox,
                }
            )
    return specs


def _store_document_images(
    *,
    store: ObjectStore,
    raw_pdf: bytes,
    artifact: dict[str, object],
    tenant_id: str,
    source_document_id: str,
    version_id: str,
) -> dict[str, list[dict[str, object]]]:
    bucket = "manuals-artifacts"
    prefix = _asset_object_prefix(tenant_id, source_document_id, version_id)
    page_images: list[dict[str, object]] = []
    table_images: list[dict[str, object]] = []
    table_specs_by_page: dict[int, list[dict[str, object]]] = {}
    for spec in _docling_table_specs(artifact):
        table_specs_by_page.setdefault(int(spec["page"]), []).append(spec)

    pdf = fitz.open(stream=raw_pdf, filetype="pdf")
    try:
        for page_index in range(pdf.page_count):
            page_number = page_index + 1
            page = pdf.load_page(page_index)
            page_object_name = f"{prefix}/page-images/page-{page_number:04d}.png"
            page_uri = _put_once(store, bucket, page_object_name, _render_page_image(page), "image/png")
            page_images.append({"page": page_number, "uri": page_uri})

            for spec in table_specs_by_page.get(page_number, []):
                rect = _table_bbox_rect(page, spec["bbox"])
                if rect is None:
                    continue
                table_object_name = f"{prefix}/table-images/table-{int(spec['table_index']):04d}-page-{page_number:04d}.png"
                table_uri = _put_once(
                    store,
                    bucket,
                    table_object_name,
                    _render_page_image(page, scale=TABLE_IMAGE_SCALE, clip=rect),
                    "image/png",
                )
                table_images.append(
                    {
                        "table_index": int(spec["table_index"]),
                        "page": page_number,
                        "uri": table_uri,
                        "bbox": spec["bbox"],
                    }
                )
    finally:
        pdf.close()
    return {"page_images": page_images, "table_images": table_images}


def process_job(job: dict[str, str]) -> None:
    if job.get("artifact_replay"):
        _replay_retained_artifact_job(job)
        return
    run_id = job["run_id"]
    document = _validated_ingestion_document(job)
    execute("update ingestion_runs set status = 'running', updated_at = now() where id = %s", (run_id,))
    current_step = "load_source"
    try:
        start_ingestion_step(run_id, current_step, details={"storage_uri": document["storage_uri"]})
        admission_policy = admission_policy_from_settings(settings)
        raw = _read_minio_uri(
            str(document["storage_uri"]),
            tenant_id=str(document["tenant_id"]),
            max_bytes=admission_policy.max_file_bytes,
        )
        if int(document.get("file_size_bytes") or -1) != len(raw) or str(document.get("sha256") or "") != sha256_bytes(raw):
            raise DocumentAdmissionError(
                "DOCUMENT_INTEGRITY_MISMATCH",
                "Stored document bytes do not match the admitted document identity.",
            )
        admission = validate_pdf_admission(
            str(document["source_filename"]),
            str(document.get("mime_type") or "application/octet-stream"),
            raw,
            policy=admission_policy,
        )
        complete_ingestion_step(
            run_id,
            current_step,
            details={
                "bytes_loaded": len(raw),
                "page_count": admission.page_count,
                "pdf_objects": admission.pdf_objects,
                "image_references": admission.image_references,
            },
        )

        current_step = "parse"
        start_ingestion_step(run_id, current_step, details={"filename": document["source_filename"]})
        with INGEST_DURATION.labels("parse").time():
            result = parse_document_isolated(
                str(document["version_id"]),
                str(document["source_filename"]),
                raw,
                policy=isolation_policy_from_settings(settings),
            )
        parse_artifact_uri = _persist_parse_receipt(document, result)
        complete_ingestion_step(
            run_id,
            current_step,
            details={
                "page_count": result.page_count,
                "parse_profile": result.profile.value,
                "quality_score": result.quality_score,
                "warning_count": len(result.parse_warnings),
                "warnings": result.parse_warnings,
                "logical_nodes": len(result.logical_nodes),
                "artifact_uri": parse_artifact_uri,
                "parser_provenance": _parser_provenance(result),
            },
        )

        current_step = "normalize"
        start_ingestion_step(run_id, current_step, details={"input_nodes": len(result.logical_nodes)})
        normalized = normalize_nodes(result.logical_nodes)
        complete_ingestion_step(run_id, current_step, details={"normalized_nodes": len(normalized)})

        current_step = "metadata"
        start_ingestion_step(run_id, current_step)
        table_extraction_used = any(node.node_type == NodeType.table for node in normalized)
        defer_metadata = job.get("defer_metadata") is True
        inferred_metadata = (
            _deferred_document_metadata(document["source_filename"])
            if defer_metadata
            else infer_document_metadata_from_segments(
                document["source_filename"],
                _metadata_source_segments(normalized),
                max_segment_chars=settings.metadata_segment_chars,
            )
        )
        metadata_model = "deferred_ocr_repair" if defer_metadata else settings.ollama_metadata_model
        metadata = {
            "tenant_id": document["tenant_id"],
            "corpus_id": document["corpus_id"],
            "title": document["title"],
            "source_filename": document["source_filename"],
            "document_kind": inferred_metadata.document_kind.value,
            # Schema-v2 identity is a verified projection. Never refill an unresolved
            # value from upload-time/legacy metadata, which may itself be an example
            # entity extracted from the document body.
            "manufacturer": inferred_metadata.manufacturer,
            "companies": inferred_metadata.companies,
            "product_family": inferred_metadata.product_family,
            "product_model": inferred_metadata.product_model,
            "product_families": inferred_metadata.product_families,
            "product_models": inferred_metadata.product_models,
            "devices": inferred_metadata.devices,
            "part_numbers": inferred_metadata.part_numbers,
            "document_protocol_terms": inferred_metadata.protocol_terms,
            "settings": inferred_metadata.settings,
            "parameters": inferred_metadata.parameters,
            "document_menu_labels": inferred_metadata.menu_labels,
            "document_topics": inferred_metadata.document_topics,
            "metadata_schema_version": inferred_metadata.metadata_schema_version,
            "metadata_pipeline_version": inferred_metadata.metadata_pipeline_version,
            "normalized_identifier_aliases": inferred_metadata.normalized_identifier_aliases,
            "routing_product_models": inferred_metadata.routing_product_models,
            "routing_part_numbers": inferred_metadata.routing_part_numbers,
            "routing_protocol_terms": inferred_metadata.routing_protocol_terms,
            "firmware_applicability": inferred_metadata.firmware_applicability,
            "software_applicability": inferred_metadata.software_applicability,
            "language": document["language"],
            "visibility_scope": document["visibility_scope"],
            "permissions_tags": document["permissions_tags"] or [],
            "version_label": document["version_label"],
            "revision_date": inferred_metadata.revision_date.isoformat() if inferred_metadata.revision_date else None,
            "ingest_run_id": run_id,
            "parse_profile": result.profile.value,
            "ocr_used": bool(result.docling_artifact.get("ocr_used")),
            "is_active": True,
        }
        complete_ingestion_step(
            run_id,
            current_step,
            details={
                "title": inferred_metadata.title,
                "manufacturer": metadata["manufacturer"],
                "product_family": metadata["product_family"],
                "product_model": metadata["product_model"],
                "document_kind": metadata["document_kind"],
                "part_numbers": inferred_metadata.part_numbers,
                "topics": inferred_metadata.document_topics,
                "deferred": defer_metadata,
            },
        )

        current_step = "chunk"
        start_ingestion_step(run_id, current_step, details={"normalized_nodes": len(normalized)})
        chunks = build_chunks(
            source_document_id=document["id"],
            document_version_id=document["version_id"],
            title=document["title"],
            nodes=normalized,
            metadata=metadata,
        )
        _validate_chunk_materialization(chunks=chunks, normalized_nodes=normalized, page_count=result.page_count)
        procedure_graph = _build_procedure_evidence_graph(chunks=chunks, metadata=metadata)
        if settings.metadata_graph_enrichment_enabled and procedure_graph.get("nodes"):
            procedure_graph = enrich_graph_with_model(
                graph=procedure_graph,
                chunks=chunks,
                model=settings.ollama_metadata_model,
                timeout=settings.metadata_graph_enrichment_timeout_seconds,
            )
        metadata["procedure_evidence_graph"] = procedure_graph
        for chunk in chunks:
            chunk.metadata_json["procedure_evidence_graph"] = procedure_graph
        chunk_types: dict[str, int] = {}
        for chunk in chunks:
            chunk_types[chunk.chunk_type.value] = chunk_types.get(chunk.chunk_type.value, 0) + 1
        complete_ingestion_step(run_id, current_step, details={"chunk_count": len(chunks), "chunk_types": chunk_types})

        current_step = "assets"
        start_ingestion_step(run_id, current_step, details={"page_count": result.page_count})
        store = ObjectStore()
        result.docling_artifact["image_assets"] = _store_document_images(
            store=store,
            raw_pdf=raw,
            artifact=result.docling_artifact,
            tenant_id=str(document["tenant_id"]),
            source_document_id=str(document["id"]),
            version_id=str(document["version_id"]),
        )
        image_assets = result.docling_artifact["image_assets"]
        complete_ingestion_step(
            run_id,
            current_step,
            details={
                "page_images": len(image_assets.get("page_images", [])),
                "table_images": len(image_assets.get("table_images", [])),
            },
        )

        current_step = "persist"
        start_ingestion_step(run_id, current_step, details={"nodes": len(normalized), "chunks": len(chunks)})
        artifact_bytes = json.dumps(result.docling_artifact, sort_keys=True).encode("utf-8")
        artifact_object_name = _artifact_object_name(str(document["tenant_id"]), artifact_bytes)
        artifact_uri = (
            store.put_bytes(
                "manuals-artifacts",
                artifact_object_name,
                artifact_bytes,
                "application/json",
            )
            if not store.object_exists("manuals-artifacts", artifact_object_name)
            else f"s3://manuals-artifacts/{artifact_object_name}"
        )
        execute("delete from logical_nodes where document_version_id = %s", (document["version_id"],))
        execute("delete from retrieval_chunks where document_version_id = %s", (document["version_id"],))
        execute_many(
            """
            insert into logical_nodes (
                id, document_version_id, node_type, ordinal, depth, heading_text, section_path_json,
                page_from, page_to, text_raw, text_normalized, table_json, caption_text, warning_level,
                procedure_step_number, spec_name, spec_value, spec_unit, keywords_json, citability_score, token_count
            ) values (
                %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s
            )
            """,
            [
                (
                    node.id,
                    node.document_version_id,
                    node.node_type.value,
                    node.ordinal,
                    node.depth,
                    node.heading_text,
                    json_dumps(node.section_path_json),
                    node.page_from,
                    node.page_to,
                    node.text_raw,
                    node.text_normalized,
                    json_dumps(node.table_json),
                    node.caption_text,
                    node.warning_level,
                    node.procedure_step_number,
                    node.spec_name,
                    node.spec_value,
                    node.spec_unit,
                    json_dumps(node.keywords_json),
                    node.citability_score,
                    node.token_count,
                )
                for node in normalized
            ],
        )
        execute_many(
            """
            insert into retrieval_chunks (
                id, document_version_id, source_document_id, logical_node_ids_json, chunk_type, chunk_level,
                title, section_path_text, page_from, page_to, content, content_for_sparse, content_for_dense,
                content_for_rerank, metadata_json, is_active, priority_score
            ) values (
                %s, %s, %s, %s::jsonb, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s
            )
            """,
            [
                (
                    chunk.id,
                    chunk.document_version_id,
                    chunk.source_document_id,
                    json_dumps(chunk.logical_node_ids_json),
                    chunk.chunk_type.value,
                    chunk.chunk_level,
                    chunk.title,
                    chunk.section_path_text,
                    chunk.page_from,
                    chunk.page_to,
                    chunk.content,
                    chunk.content_for_sparse,
                    chunk.content_for_dense,
                    chunk.content_for_rerank,
                    json_dumps(chunk.metadata_json),
                    chunk.is_active,
                    chunk.priority_score,
                )
                for chunk in chunks
            ],
        )
        execute(
            """
            update document_versions
            set status = 'parsed',
                docling_artifact_uri = %s,
                page_count = %s,
                parse_profile = %s,
                revision_date = %s,
                effective_date = %s,
                ocr_used = %s,
                table_extraction_used = %s,
                parse_warnings = %s::jsonb,
                quality_score = %s,
                ingested_at = now()
            where id = %s
            """,
            (
                artifact_uri,
                result.page_count,
                result.profile.value,
                inferred_metadata.revision_date,
                inferred_metadata.effective_date,
                bool(result.docling_artifact.get("ocr_used")),
                table_extraction_used,
                json.dumps(result.parse_warnings),
                result.quality_score,
                document["version_id"],
            ),
        )
        execute(
            """
            insert into document_metadata_extractions (
                source_document_id, document_version_id, model, metadata_json, extracted_at
            ) values (%s, %s, %s, %s::jsonb, now())
            on conflict (source_document_id) do update
            set document_version_id = excluded.document_version_id,
                model = excluded.model,
                metadata_json = excluded.metadata_json,
                extracted_at = excluded.extracted_at
            """,
            (
                document["id"],
                document["version_id"],
                metadata_model,
                json_dumps(_metadata_extraction_payload(inferred_metadata)),
            ),
        )
        execute(
            """
            update source_documents
            set ingest_status = 'parsed',
                manufacturer = %s,
                product_family = %s,
                product_model = %s,
                document_kind = %s,
                title = %s,
                updated_at = now()
            where id = %s
            """,
            (
                metadata["manufacturer"],
                metadata["product_family"],
                metadata["product_model"],
                metadata["document_kind"],
                inferred_metadata.title,
                document["id"],
            ),
        )
        execute("update ingestion_runs set status = 'parsed', updated_at = now() where id = %s", (run_id,))
        complete_ingestion_step(
            run_id,
            current_step,
            details={
                "nodes_persisted": len(normalized),
                "chunks_persisted": len(chunks),
                "artifact_uri": artifact_uri,
                "table_extraction_used": table_extraction_used,
            },
        )
        enqueue(
            "embed_jobs",
            {
                "run_id": run_id,
                "document_id": document["id"],
                "version_id": document["version_id"],
                "tenant_id": document["tenant_id"],
                "corpus_id": document["corpus_id"],
            },
        )
    except Exception as exc:
        failure_text = safe_failure_text(exc)
        log.error(
            "ingestion failed run_id=%s step=%s failure=%s",
            run_id,
            current_step,
            failure_text,
        )
        PARSE_FAILURES.labels("PARSE_FAILED").inc()
        fail_ingestion_step(run_id, current_step, failure_text)
        execute(
            "update ingestion_runs set status = 'failed', failure_class = 'PARSE_FAILED', failure_reason = %s, updated_at = now() where id = %s",
            (failure_text, run_id),
        )
        _mark_document_failed_unless_active_corpus(str(document["id"]))
        raise


def main() -> None:
    configure_logging()
    log.info("worker_ingest started")
    while True:
        job = dequeue("ingest_jobs", timeout=5)
        if not job:
            continue
        try:
            process_job(job)
        except Exception:
            # Each job persists its own terminal failure. Keep the worker alive
            # so one malformed/timeout-bound document cannot strand the queue.
            log.exception("ingestion job failed run_id=%s", job.get("run_id"))


if __name__ == "__main__":
    main()
