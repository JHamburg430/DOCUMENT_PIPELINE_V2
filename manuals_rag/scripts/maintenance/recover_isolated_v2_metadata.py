"""Guarded metadata-only recovery for the failed isolated LJ-S8000 v2 canary.

This module is deliberately narrower than ``backfill_document_metadata``.  It
does not parse, enqueue, embed, index, delete, or update an older corpus.  A
caller supplies a read-only target snapshot and the retained parse artifact;
the optional store adapter is the only place where the two metadata writes
can occur.  Keeping the policy and writes behind a small protocol makes the
recovery auditable and straightforward to test without a live database.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol

from manuals_rag_parsers.metadata import MetadataSourceSegment, infer_document_metadata_from_segments


TENANT_ID = "local-tenant"
CORPUS_ID = "rag_canary_ljs8000_docling_20261022_v2"
DOCUMENT_ID = "0cc31aa2-f237-4749-9619-7d2d0fabdb28"
VERSION_ID = "30c7b0c9-6e4d-446c-af1f-ec9c19974f39"
FAILED_RUN_ID = "21c25e2e-3821-4121-a0dc-298e69ba897c"
SOURCE_FILENAME = "rag_canary_ljs8000_20261022.pdf"
SOURCE_SHA256 = "b1c6ab38fec3124fec6dcd3f82bc5fc9dcead8f595f02e06bc033b9c2dc01b53"
ARTIFACT_SHA256 = "a0d3593454993c40c42bf96ccac65b50e2599c36ce06807506eaea9966d44c91"
EXPECTED_PAGES = 500
EXPECTED_LOGICAL_NODES = 21_961
EXPECTED_PARSER = "docling_batched"


class RecoveryRefused(ValueError):
    """Raised when the target is not the exact isolated recovery target."""


class RecoveryStore(Protocol):
    """Minimal adapter; implementations must make the two writes atomic."""

    def apply_metadata_only(self, *, target: Mapping[str, Any], metadata: Mapping[str, Any], receipt: Mapping[str, Any]) -> None: ...


class PostgresRecoveryStore:
    """Production adapter for the already-validated exact target.

    Imports are delayed until apply time so offline planning/tests cannot open
    a connection accidentally. The transaction deliberately has no queue,
    chunk, index, delete, or ingestion-run statements.
    """

    def apply_metadata_only(self, *, target: Mapping[str, Any], metadata: Mapping[str, Any], receipt: Mapping[str, Any]) -> None:
        from manuals_rag_common.db import get_db, json_dumps
        from manuals_rag_common.config import settings

        with get_db() as conn, conn.cursor() as cur:
            cur.execute(
                """
                select sd.id::text as document_id, sd.tenant_id, sd.corpus_id,
                       sd.source_filename, sd.sha256 as source_sha256,
                       sd.current_version_id::text as current_version_id,
                       dv.id::text as version_id,
                       exists(select 1 from document_metadata_extractions dme
                              where dme.source_document_id = sd.id) as metadata_exists,
                       (select count(*) from logical_nodes ln where ln.document_version_id = dv.id) as logical_node_count,
                       (select count(*) from retrieval_chunks rc where rc.document_version_id = dv.id) as retrieval_chunk_count
                from source_documents sd
                join document_versions dv on dv.id = sd.current_version_id
                where sd.id = %s and dv.id = %s
                for update of sd, dv
                """,
                (DOCUMENT_ID, VERSION_ID),
            )
            row = cur.fetchone()
            current = dict(row) if row else None
            _require(current is not None, "exact target disappeared before apply")
            _require(current["tenant_id"] == TENANT_ID and current["corpus_id"] == CORPUS_ID, "live target scope mismatch")
            _require(current["source_sha256"] == SOURCE_SHA256, "live source hash mismatch")
            _require(current["current_version_id"] == VERSION_ID and current["version_id"] == VERSION_ID, "live version mismatch")
            _require(not current["metadata_exists"], "metadata appeared before apply")
            _require(int(current["logical_node_count"]) == 0 and int(current["retrieval_chunk_count"]) == 0, "records appeared before apply")
            cur.execute(
                """
                insert into document_metadata_extractions
                    (source_document_id, document_version_id, model, metadata_json, extracted_at)
                values (%s, %s, %s, %s::jsonb, now())
                """,
                (DOCUMENT_ID, VERSION_ID, settings.ollama_metadata_model, json_dumps(metadata)),
            )
            cur.execute(
                """
                update source_documents
                set manufacturer = %s, product_family = %s, product_model = %s,
                    document_kind = %s, title = coalesce(nullif(%s, ''), title), updated_at = now()
                where id = %s and tenant_id = %s and corpus_id = %s and current_version_id = %s
                """,
                (
                    metadata.get("manufacturer"), metadata.get("product_family"), metadata.get("product_model"),
                    metadata.get("document_kind", "manual"), metadata.get("title", ""),
                    DOCUMENT_ID, TENANT_ID, CORPUS_ID, VERSION_ID,
                ),
            )
            _require(cur.rowcount == 1, "exact source document update did not affect one row")
            cur.execute(
                "update document_versions set status = %s where id = %s and source_document_id = %s",
                ("metadata_recovered", VERSION_ID, DOCUMENT_ID),
            )
            _require(cur.rowcount == 1, "exact document version update did not affect one row")
            conn.commit()


@dataclass(frozen=True)
class RecoveryPlan:
    target: dict[str, Any]
    metadata: dict[str, Any]
    receipt: dict[str, Any]


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def _metadata_payload(value: Any) -> dict[str, Any]:
    """Convert the dataclass result to the JSON shape used by the DB."""
    payload = dict(value.__dict__) if hasattr(value, "__dict__") else dict(value)
    kind = payload.get("document_kind")
    if hasattr(kind, "value"):
        payload["document_kind"] = kind.value
    for key in ("revision_date", "effective_date"):
        if isinstance(payload.get(key), date):
            payload[key] = payload[key].isoformat()
    return payload


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RecoveryRefused(message)


def validate_target(target: Mapping[str, Any], artifact: Mapping[str, Any]) -> None:
    """Reject every identity or state that could broaden the recovery scope."""
    exact = {
        "tenant_id": TENANT_ID,
        "corpus_id": CORPUS_ID,
        "document_id": DOCUMENT_ID,
        "version_id": VERSION_ID,
        "failed_run_id": FAILED_RUN_ID,
        "source_filename": SOURCE_FILENAME,
        "source_sha256": SOURCE_SHA256,
    }
    for key, expected in exact.items():
        _require(str(target.get(key) or "") == expected, f"identity mismatch: {key}")
    _require(target.get("target_intent") == "isolated_canary", "target is not explicitly isolated")
    _require(target.get("current_version_id") == VERSION_ID, "target version is not current")
    _require(target.get("run_status") == "failed", "preserved failed run is required")
    _require(target.get("failure_class") == "PARSE_FAILED", "wrong failed-run failure class")
    _require(target.get("failure_step") == "metadata", "failed run was not stopped in metadata")
    _require(
        "Source-native metadata ledger is missing grounded" in str(target.get("failure_reason") or ""),
        "failed metadata reason is not the verified source-native grounding failure",
    )
    _require(bool(target.get("failed_history_preserved")), "failed run history is not preserved")
    _require(not target.get("active_run"), "an active run exists for the target")
    _require(not target.get("queued_job"), "a queued job exists for the target")
    _require(int(target.get("logical_node_count", 0)) == 0, "recovery refuses existing logical nodes")
    _require(int(target.get("retrieval_chunk_count", 0)) == 0, "recovery refuses existing retrieval chunks")
    _require(not target.get("metadata_exists"), "recovery refuses existing metadata")
    _require(not target.get("prior_corpus_write"), "recovery refuses prior corpus writes")
    _require(artifact.get("parser") == EXPECTED_PARSER, "retained artifact is not Docling output")
    _require(not bool((artifact.get("parser_provenance") or {}).get("fallback_used")), "fallback artifact refused")
    _require(artifact.get("source_sha256") == SOURCE_SHA256, "artifact source hash mismatch")
    _require(artifact.get("artifact_sha256") == ARTIFACT_SHA256, "artifact hash mismatch")
    receipt = artifact.get("parse_receipt") or {}
    _require(int(receipt.get("page_count", 0)) == EXPECTED_PAGES, "artifact page count mismatch")
    _require(int(receipt.get("logical_nodes", 0)) == EXPECTED_LOGICAL_NODES, "artifact node count mismatch")


def _artifact_segments(artifact: Mapping[str, Any]) -> list[MetadataSourceSegment]:
    """Extract bounded source segments from retained Docling exports.

    This intentionally accepts only text and page provenance from the retained
    artifact.  It never invents a page, version, or applicability value.
    """
    segments: list[MetadataSourceSegment] = []

    def visit(value: Any, page: int | None = None) -> None:
        if isinstance(value, list):
            for item in value:
                visit(item, page)
            return
        if not isinstance(value, dict):
            return
        provenance = value.get("prov") or value.get("provenance") or []
        local_page = page
        if provenance and isinstance(provenance, list) and isinstance(provenance[0], dict):
            candidate = provenance[0].get("page_no") or provenance[0].get("page")
            if candidate is not None:
                local_page = int(candidate)
        text = value.get("text") or value.get("text_raw") or value.get("content")
        if isinstance(text, str) and text.strip():
            _require(local_page is not None and local_page >= 1, "retained artifact segment lacks valid physical page provenance")
            segments.append(MetadataSourceSegment(text=text, page_from=local_page, page_to=local_page))
        for key, child in value.items():
            if key not in {"text", "text_raw", "content"}:
                visit(child, local_page)

    for batch in artifact.get("batches", []) or []:
        if isinstance(batch, Mapping):
            visit(batch.get("document") or batch)
    _require(bool(segments), "retained artifact contains no reusable source segments")
    return segments


def build_plan(
    target: Mapping[str, Any],
    artifact: Mapping[str, Any],
    *,
    metadata: Mapping[str, Any] | None = None,
    extractor: Callable[[str, list[MetadataSourceSegment]], Any] = infer_document_metadata_from_segments,
) -> RecoveryPlan:
    validate_target(target, artifact)
    if metadata is None:
        extracted = extractor(SOURCE_FILENAME, _artifact_segments(artifact))
        metadata = _metadata_payload(extracted)
    payload = dict(metadata)
    _require(payload.get("metadata_pipeline_version") is not None, "metadata pipeline version is missing")
    _require(bool(payload.get("metadata_evidence") or payload.get("metadata_claims")), "metadata evidence is missing")
    receipt = {
        "schema": "isolated-v2-metadata-recovery-v1",
        "mode": "metadata_only",
        "target": {key: target[key] for key in ("tenant_id", "corpus_id", "document_id", "version_id", "failed_run_id")},
        "source_sha256": SOURCE_SHA256,
        "artifact_sha256": ARTIFACT_SHA256,
        "metadata_sha256": _sha256_json(payload),
        "writes_allowed": ["document_metadata_extractions", "source_documents_metadata", "document_version_status"],
        "writes_forbidden": ["logical_nodes", "retrieval_chunks", "qdrant", "bm25", "embeddings", "queues", "delete", "overwrite_prior_corpus", "new_run"],
        "failed_run_preserved": True,
    }
    return RecoveryPlan(dict(target), payload, receipt)


def execute_plan(plan: RecoveryPlan, *, store: RecoveryStore, dry_run: bool = True) -> dict[str, Any]:
    """Apply only through an injected atomic adapter; default behavior is dry-run."""
    if not dry_run:
        store.apply_metadata_only(target=plan.target, metadata=plan.metadata, receipt=plan.receipt)
    return {"status": "dry_run" if dry_run else "applied", "receipt": plan.receipt}


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-json", type=Path, required=True)
    parser.add_argument("--artifact-json", type=Path, required=True)
    parser.add_argument("--metadata-json", type=Path, help="Offline extracted metadata payload; avoids a model call")
    parser.add_argument("--apply", action="store_true", help="Apply the guarded metadata-only transaction to the exact target")
    args = parser.parse_args(argv)
    plan = build_plan(_load_json(args.target_json), _load_json(args.artifact_json), metadata=_load_json(args.metadata_json) if args.metadata_json else None)
    if args.apply:
        result = execute_plan(plan, store=PostgresRecoveryStore(), dry_run=False)
    else:
        result = execute_plan(plan, store=None, dry_run=True)
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
