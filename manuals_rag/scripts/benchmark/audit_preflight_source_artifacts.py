#!/usr/bin/env python3
"""Bounded, read-only verification of recorded source PDF artifacts.

The audit verifies the source object referenced by the active database record
without emitting its URI query string, bytes, text, or credentials.  It is
intentionally separate from the identity audit and from ingestion/evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Mapping

import psycopg
import psycopg.rows

from manuals_rag_common.config import settings


class SourceAuditInputError(ValueError):
    """The immutable scope or case contract is malformed."""


def _redact_uri(uri: str) -> str:
    """Keep only a stable bucket/key identity; never emit credentials/query."""
    match = re.fullmatch(r"s3://([^/]+)/(.+)", uri.strip())
    if not match:
        return "<invalid-or-non-s3-uri>"
    bucket, key = match.groups()
    key = key.split("?", 1)[0].split("#", 1)[0]
    return f"s3://{bucket}/{key}"


def _sha256_and_pdf_evidence(
    data: bytes,
    *,
    expected_pages: set[int],
    expected_terms: list[str],
) -> dict[str, Any]:
    # Keep identity-only/offline validation usable in the CLI environment; the
    # application image supplies PyMuPDF for the live artifact check.
    import fitz

    digest = hashlib.sha256(data).hexdigest()
    pdf = fitz.open(stream=data, filetype="pdf")
    try:
        page_count = pdf.page_count
        valid_pages = sorted(page for page in expected_pages if 1 <= page <= page_count)
        term_pages: dict[str, list[int]] = {}
        term_match_modes: dict[str, str] = {}
        page_texts = [pdf.load_page(page_number - 1).get_text().casefold() for page_number in range(1, page_count + 1)]
        lowered_terms = [(term, term.casefold()) for term in expected_terms if term.strip()]
        for term, lowered in lowered_terms:
            pages = [page_number for page_number, text in enumerate(page_texts, start=1) if lowered in text]
            if pages:
                term_match_modes[term] = "literal"
            else:
                # The frozen benchmark stores some extracted terms in a compact
                # form (for example ``cross-sectionarea``), while the PDF text
                # retains punctuation/spacing. Preserve the exact requested
                # term but allow a deterministic punctuation/space-normalized
                # comparison; no semantic expansion or model judgment occurs.
                compact = "".join(character for character in lowered if character.isalnum())
                pages = [
                    page_number
                    for page_number, text in enumerate(page_texts, start=1)
                    if compact and compact in "".join(character for character in text if character.isalnum())
                ]
                if pages:
                    term_match_modes[term] = "normalized_alphanumeric"
            term_pages[term] = pages
        return {
            "actual_sha256": digest,
            "actual_file_size_bytes": len(data),
            "actual_page_count": page_count,
            "expected_pages_in_range": valid_pages,
            "expected_pages_missing_from_pdf_range": sorted(expected_pages - set(valid_pages)),
            "term_page_matches": term_pages,
            "term_match_modes": term_match_modes,
        }
    finally:
        pdf.close()


def _load_cases(path: Path, *, corpus_id: str) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("corpus_id") != corpus_id or payload.get("fixture_immutable") is not True:
        raise SourceAuditInputError("case candidate must be the immutable matching corpus candidate")
    cases = payload.get("cases")
    if not isinstance(cases, list) or len(cases) > 48:
        raise SourceAuditInputError("case candidate must contain at most 48 cases")
    return [case for case in cases if isinstance(case, Mapping)]


def _load_documents(document_ids: list[str], *, corpus_id: str, timeout_ms: int, row_cap: int) -> list[dict[str, Any]]:
    if len(document_ids) > row_cap:
        raise SourceAuditInputError("document scope exceeds row cap")
    with psycopg.connect(settings.postgres_dsn, row_factory=psycopg.rows.dict_row) as conn:
        with conn.transaction():
            conn.execute("SET TRANSACTION READ ONLY")
            conn.execute("SELECT set_config('statement_timeout', %s, true)", (f"{timeout_ms}ms",))
            rows = conn.execute(
                """
                select sd.id::text, sd.corpus_id, sd.source_filename, sd.storage_uri,
                       sd.sha256, sd.file_size_bytes, sd.current_version_id::text,
                       dv.page_count, dv.version_label, dv.status,
                       dv.docling_artifact_uri
                from source_documents sd
                left join document_versions dv on dv.id = sd.current_version_id
                where sd.corpus_id = %s and sd.id = any(%s::uuid[])
                limit %s
                """,
                (corpus_id, document_ids, row_cap),
            ).fetchall()
    return [dict(row) for row in rows]


def audit(
    scope: Mapping[str, Any],
    candidate: Path,
    *,
    corpus_id: str,
    timeout_ms: int = 30_000,
    row_cap: int = 512,
    max_document_bytes: int = 250 * 1024 * 1024,
) -> dict[str, Any]:
    document_ids = sorted(set(str(value) for value in scope.get("document_ids", [])))
    if not document_ids:
        raise SourceAuditInputError("scope.document_ids must not be empty")
    cases = _load_cases(candidate, corpus_id=corpus_id)
    documents = _load_documents(document_ids, corpus_id=corpus_id, timeout_ms=timeout_ms, row_cap=row_cap)
    cases_by_document: dict[str, dict[str, set[Any]]] = {}
    for case in cases:
        contract = case.get("original_contract") or {}
        for document_id in contract.get("document_ids", []):
            bucket = cases_by_document.setdefault(str(document_id), {"pages": set(), "terms": set()})
            bucket["pages"].update(int(page) for page in contract.get("expected_pages", []) if str(page).isdigit())
            bucket["terms"].update(str(term) for term in contract.get("expected_terms", []) if str(term).strip())

    from manuals_rag_common.storage import ObjectStore

    store = ObjectStore()
    total_bytes = 0
    results: list[dict[str, Any]] = []
    for document in documents:
        document_id = str(document["id"])
        uri = str(document.get("storage_uri") or "")
        row: dict[str, Any] = {
            "document_id": document_id,
            "source_filename": document.get("source_filename"),
            "recorded_storage_object": _redact_uri(uri),
            "recorded_sha256": str(document.get("sha256") or ""),
            "recorded_file_size_bytes": document.get("file_size_bytes"),
            "current_version_id": document.get("current_version_id"),
            "recorded_page_count": document.get("page_count"),
            "version_label": document.get("version_label"),
            "version_status": document.get("status"),
            "source_object": {"found": False},
        }
        if not uri:
            row["source_object"]["error"] = "missing_storage_uri"
            results.append(row)
            continue
        match = re.fullmatch(r"s3://([^/]+)/(.+)", uri)
        if not match:
            row["source_object"]["error"] = "invalid_storage_uri"
            results.append(row)
            continue
        bucket, object_name = match.groups()
        object_name = object_name.split("?", 1)[0].split("#", 1)[0]
        stat = store.client.stat_object(bucket, object_name)
        size = int(stat.size)
        total_bytes += size
        if total_bytes > max_document_bytes:
            raise SourceAuditInputError("bounded source-audit byte cap exceeded")
        response = store.client.get_object(bucket, object_name)
        try:
            data = response.read()
        finally:
            response.close()
            response.release_conn()
        evidence = _sha256_and_pdf_evidence(
            data,
            expected_pages=set(cases_by_document.get(document_id, {}).get("pages", set())),
            expected_terms=sorted(cases_by_document.get(document_id, {}).get("terms", set())),
        )
        row["source_object"] = {
            "found": True,
            "stat_size_bytes": size,
            "stat_etag_present": bool(getattr(stat, "etag", None)),
            **evidence,
            "recorded_sha256_matches": bool(row["recorded_sha256"] and row["recorded_sha256"].lower() == evidence["actual_sha256"]),
            "recorded_size_matches": row["recorded_file_size_bytes"] in (None, evidence["actual_file_size_bytes"]),
            "stat_size_matches_download": size == evidence["actual_file_size_bytes"],
        }
        results.append(row)
    return {
        "schema": "bounded-preflight-source-artifact-audit-v1",
        "corpus_id": corpus_id,
        "scope_counts": {"documents": len(document_ids), "cases": len(cases)},
        "limits": {"statement_timeout_ms": timeout_ms, "postgres_rows": row_cap, "max_document_bytes": max_document_bytes},
        "privacy": {"source_text_emitted": False, "credentials_emitted": False, "presigned_urls_emitted": False},
        "documents_found_in_postgres": len(documents),
        "documents": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--corpus-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--statement-timeout-ms", type=int, default=30_000)
    parser.add_argument("--postgres-row-cap", type=int, default=512)
    parser.add_argument("--max-document-bytes", type=int, default=250 * 1024 * 1024)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"refusing to overwrite immutable audit: {args.output}")
    scope = json.loads(args.scope.read_text(encoding="utf-8"))
    result = audit(scope, args.candidate, corpus_id=args.corpus_id, timeout_ms=args.statement_timeout_ms,
                   row_cap=args.postgres_row_cap, max_document_bytes=args.max_document_bytes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"schema": result["schema"], "documents": len(result["documents"]), "found": sum(1 for row in result["documents"] if row["source_object"].get("found"))}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
