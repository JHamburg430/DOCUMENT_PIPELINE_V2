#!/usr/bin/env python3
"""Reconcile bounded source-page facet references to the current active audit.

This is deliberately fail-closed. A document/version/page and active chunk ID
are useful provenance, but they are not semantic proof unless a chunk content
hash (or an equivalent persisted chunk-level semantic receipt) is available.
The report therefore records the exact mapping and leaves such rows rejected.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _page_sha(pdf: Path, page: int) -> str:
    proc = subprocess.run(
        ["pdftotext", "-f", str(page), "-l", str(page), str(pdf), "-"],
        check=True,
        capture_output=True,
        text=False,
    )
    return hashlib.sha256(proc.stdout).hexdigest()


def reconcile(
    audit: dict[str, Any],
    targets: list[dict[str, Any]],
    pdf_dir: Path,
    *,
    current_content_audit: dict[str, Any] | None = None,
    source_scan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    chunks = {str(row["id"]): row for row in audit.get("postgres", {}).get("chunks", [])}
    current_rows = {
        str(row.get("chunk_id")): row
        for row in (current_content_audit or {}).get("rows", [])
        if row.get("chunk_id")
    }
    scan_rows = {
        (str(row.get("case_id")), str(row.get("node_id"))): row
        for row in (source_scan or {}).get("rows", [])
        if row.get("case_id") and row.get("node_id")
    }
    rows: list[dict[str, Any]] = []
    for target in targets:
        chunk_id = str(target["chunk_id"])
        chunk = chunks.get(chunk_id)
        row = dict(target)
        row["source_pdf_sha256"] = str(target["source_pdf_sha256"])
        pdf = pdf_dir / f"{row['source_pdf_sha256']}.pdf"
        row["source_pdf_present"] = pdf.is_file() and _sha(pdf) == row["source_pdf_sha256"]
        scan_row = scan_rows.get((str(target.get("case_id")), str(target.get("node_id"))))
        scanned_page = next(
            (
                page for page in (scan_row or {}).get("candidate_pages", [])
                if int(page.get("page", -1)) == int(row["page"])
            ),
            None,
        )
        if scanned_page and scanned_page.get("page_text_sha256"):
            row["page_text_sha256"] = scanned_page["page_text_sha256"]
        elif source_scan is not None:
            # A supplied scan is authoritative for this mode. Do not silently
            # fall back to an unverified parser or require a system utility in
            # the API image; missing scan coverage remains rejected.
            row["page_text_sha256"] = None
        else:
            row["page_text_sha256"] = _page_sha(pdf, int(row["page"])) if row["source_pdf_present"] else None
        row["active_audit_chunk"] = chunk is not None and bool(chunk.get("is_active"))
        row["active_chunk_document_version_match"] = bool(
            chunk
            and chunk.get("source_document_id") == row["source_document_id"]
            and chunk.get("document_version_id") == row["document_version_id"]
            and int(chunk.get("page_from", -1)) <= int(row["page"]) <= int(chunk.get("page_to", -1))
        )
        row["chunk_content_sha256_available"] = bool(target.get("chunk_content_sha256"))
        live_content = current_rows.get(chunk_id)
        live_content_match = bool(live_content and live_content.get("binding_matches") and live_content.get("content_sha256"))
        candidate_pages = {
            int(page.get("page")): page
            for page in (scan_row or {}).get("candidate_pages", [])
            if str(page.get("page") or "").isdigit()
        }
        source_page_verified = bool(
            row["source_pdf_present"]
            and scan_row
            and candidate_pages.get(int(row["page"]))
            and candidate_pages[int(row["page"])].get("page_text_sha256") == row["page_text_sha256"]
        )
        row["current_content_audit_match"] = live_content_match
        row["source_page_scan_match"] = source_page_verified
        if live_content_match:
            row["chunk_content_sha256"] = live_content["content_sha256"]
            row["chunk_content_sha256_available"] = True
        row["semantic_binding_status"] = (
            "accepted"
            if row["source_pdf_present"]
            and row["active_audit_chunk"]
            and row["active_chunk_document_version_match"]
            and (
                row["chunk_content_sha256_available"]
                or (live_content_match and source_page_verified)
            )
            else "rejected_unproven_chunk_semantics"
        )
        if row["semantic_binding_status"] != "accepted":
            row["rejection_reason"] = (
                "active identity is insufficient: require verified source PDF/page provenance plus "
                "a persisted chunk content hash or equivalent chunk-level semantic receipt"
            )
        rows.append(row)
    return {
        "schema": "current-facet-binding-reconciliation-v1",
        "status": "completed",
        "complete": True,
        "verified": False,
        "authoritative": False,
        "offline_only": True,
        "source_text_emitted": False,
        "audit_scope": audit.get("scope_counts"),
        "audit_schema": audit.get("schema"),
        "target_count": len(rows),
        "accepted_count": sum(row["semantic_binding_status"] == "accepted" for row in rows),
        "rejected_count": sum(row["semantic_binding_status"] != "accepted" for row in rows),
        "full_corpus_acceptance": False,
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--pdf-dir", type=Path, required=True)
    parser.add_argument("--current-content-audit", type=Path)
    parser.add_argument("--source-scan", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite validation report: {args.output}")
    result = reconcile(
        json.loads(args.audit.read_text()),
        json.loads(args.targets.read_text()),
        args.pdf_dir,
        current_content_audit=json.loads(args.current_content_audit.read_text()) if args.current_content_audit else None,
        source_scan=json.loads(args.source_scan.read_text()) if args.source_scan else None,
    )
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("target_count", "accepted_count", "rejected_count", "full_corpus_acceptance")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
