"""Offline acceptance contracts for retrieval and evaluation artifacts.

These helpers intentionally do not call a retriever, model, database, or
index.  They validate saved results and manifests before a live evaluation is
allowed to run.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Mapping

from manuals_rag_evals.evaluation_contract import score_evidence_contract


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str).encode()


def sha256_json(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _scope(result: Mapping[str, Any]) -> tuple[str, str]:
    metadata = result.get("metadata") or {}
    return (
        str(result.get("source_document_id") or result.get("document_id") or metadata.get("source_document_id") or ""),
        str(result.get("document_version_id") or result.get("version_id") or metadata.get("document_version_id") or ""),
    )


def validate_retrieval_result(case: Any, results: Iterable[Mapping[str, Any]], *, dimension: str) -> dict[str, Any]:
    """Apply the frozen evidence contract plus dimension-specific safety checks."""
    rows = [dict(row) for row in results]
    if dimension not in {"exact", "semantic", "structured", "scope"}:
        raise ValueError("unsupported retrieval dimension")
    score = score_evidence_contract(case, rows)
    excluded_documents = {str(v) for v in getattr(case, "excluded_document_ids", []) or []}
    excluded_versions = {str(v) for v in getattr(case, "excluded_version_ids", []) or []}
    forbidden_scope_hits = []
    for rank, row in enumerate(rows, 1):
        document_id, version_id = _scope(row)
        if document_id in excluded_documents or version_id in excluded_versions:
            forbidden_scope_hits.append({"rank": rank, "document_id": document_id, "version_id": version_id})
    failures = list(score.get("failure_reasons") or [])
    if forbidden_scope_hits:
        failures.append("excluded_scope_retrieved")
    if dimension == "structured" and not any(
        str((row.get("metadata") or {}).get("chunk_type") or row.get("chunk_type") or "") in
        {"table_record", "spec_record", "datasheet_record"} for row in rows
    ):
        failures.append("structured_record_missing")
    return {
        "dimension": dimension,
        "passed": not failures,
        "failure_reasons": sorted(set(failures)),
        "evidence_score": score,
        "considered_count": len(rows),
        "forbidden_scope_hits": forbidden_scope_hits,
    }


def validate_citation(citation: Mapping[str, Any], *, source: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Validate a citation's complete version-aware identity and page range."""
    required = ("document_id", "document_version_id", "chunk_id", "page_from", "page_to")
    missing = [key for key in required if citation.get(key) in (None, "")]
    errors: list[str] = [f"missing_{key}" for key in missing]
    try:
        page_from, page_to = int(citation.get("page_from")), int(citation.get("page_to"))
        if page_from < 1 or page_to < page_from:
            errors.append("invalid_page_range")
    except (TypeError, ValueError):
        errors.append("invalid_page_range")
    if citation.get("source_pdf_sha256") and len(str(citation["source_pdf_sha256"])) != 64:
        errors.append("invalid_source_pdf_hash")
    if source is not None:
        for citation_key, source_key in (("document_id", "document_id"), ("document_version_id", "document_version_id"), ("chunk_id", "chunk_id")):
            if citation.get(citation_key) != source.get(source_key):
                errors.append(f"{citation_key}_mismatch")
        if citation.get("source_pdf_sha256") and citation.get("source_pdf_sha256") != source.get("source_pdf_sha256"):
            errors.append("source_pdf_hash_mismatch")
        if citation.get("page_from") is not None and citation.get("page_to") is not None:
            if int(citation["page_to"]) < int(source.get("page_from", citation["page_from"])) or int(citation["page_from"]) > int(source.get("page_to", citation["page_to"])):
                errors.append("citation_pages_outside_chunk")
    return {"passed": not errors, "errors": sorted(set(errors))}


def build_reproducibility_fingerprint(*, source_hashes: Mapping[str, str], parser: Mapping[str, Any], metadata: Mapping[str, Any], graph: Mapping[str, Any], index: Mapping[str, Any]) -> dict[str, Any]:
    payload = {"source_hashes": dict(source_hashes), "parser": dict(parser), "metadata": dict(metadata), "graph": dict(graph), "index": dict(index)}
    return {"schema": "rag-reproducibility-v1", "fingerprint": sha256_json(payload), "components": {key: sha256_json(value) for key, value in payload.items()}}


def compare_reproducibility_fingerprints(first: Mapping[str, Any], second: Mapping[str, Any]) -> dict[str, Any]:
    left, right = first.get("components", {}), second.get("components", {})
    changed = sorted(key for key in set(left) | set(right) if left.get(key) != right.get(key))
    return {"passed": not changed and first.get("fingerprint") == second.get("fingerprint"), "changed_components": changed}


@contextmanager
def audit_lock(path: str | Path):
    """Create an exclusive lock without mutating an existing audit."""
    lock = Path(path)
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        os.write(fd, b"locked")
        yield lock
    finally:
        os.close(fd)
        lock.unlink(missing_ok=True)


def write_durable_audit(path: str | Path, *, scope_hash: str, completed: list[Mapping[str, Any]], failed: list[Mapping[str, Any]], status: str) -> dict[str, Any]:
    """Persist resumable progress atomically and refuse accidental overwrite."""
    destination = Path(path)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite audit: {destination}")
    payload = {"schema": "rag-durable-audit-v1", "scope_sha256": scope_hash, "status": status, "completed": list(completed), "failed": list(failed), "complete": status == "completed"}
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, sort_keys=True, separators=(",", ":"))
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, destination)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return payload


def build_benchmark_manifest(*, fixture_bytes: bytes, expected_answers: Any, thresholds: Mapping[str, Any], case_order: list[str]) -> dict[str, Any]:
    return {"schema": "rag-benchmark-manifest-v1", "fixture_sha256": hashlib.sha256(fixture_bytes).hexdigest(), "expected_answers_sha256": sha256_json(expected_answers), "thresholds_sha256": sha256_json(thresholds), "case_order_sha256": sha256_json(case_order), "case_count": len(case_order)}


def validate_benchmark_manifest(manifest: Mapping[str, Any], *, fixture_bytes: bytes, expected_answers: Any, thresholds: Mapping[str, Any], case_order: list[str]) -> dict[str, Any]:
    expected = build_benchmark_manifest(fixture_bytes=fixture_bytes, expected_answers=expected_answers, thresholds=thresholds, case_order=case_order)
    mismatches = sorted(key for key in expected if manifest.get(key) != expected[key])
    return {"passed": not mismatches, "mismatches": mismatches, "expected": expected}


def acceptance_gate(statuses: Mapping[str, bool], *, ui_visible: bool, run_version: str | None) -> dict[str, Any]:
    required = [f"DQ-{number:02d}" for number in range(1, 22)]
    missing = [key for key in required if statuses.get(key) is not True]
    if not ui_visible:
        missing.append("ui_visible")
    if not run_version:
        missing.append("run_version")
    return {"passed": not missing, "missing": missing, "evaluation_allowed": not missing}
