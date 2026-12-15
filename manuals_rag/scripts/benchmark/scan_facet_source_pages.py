#!/usr/bin/env python3
"""Scan staged PDFs for facet terms, emitting provenance-only page evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scan(worksheet: Path, manifest: Path, staging_dir: Path, output: Path) -> dict[str, Any]:
    import fitz

    manifest_data = json.loads(manifest.read_text(encoding="utf-8"))
    source_paths = {
        str(doc["source_document_id"]): staging_dir / f"{doc['recorded_source_sha256']}.pdf"
        for doc in manifest_data.get("documents", [])
    }
    pages_by_doc: dict[str, list[dict[str, Any]]] = {}
    for doc_id, path in source_paths.items():
        if not path.exists():
            continue
        pdf = fitz.open(path)
        pages_by_doc[doc_id] = []
        for one_based in range(1, pdf.page_count + 1):
            text = pdf[one_based - 1].get_text("text")
            pages_by_doc[doc_id].append({
                "page": one_based,
                "text": text.casefold(),
                "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            })
        pdf.close()
    rows: list[dict[str, Any]] = []
    for case in _jsonl(worksheet):
        for facet in case.get("facet_contracts") or []:
            terms = [str(term).casefold() for term in facet.get("expected_terms") or [] if str(term).strip()]
            doc_ids = facet.get("expected_document_ids") or [case.get("source_document_id")]
            for doc_id in doc_ids:
                pages = pages_by_doc.get(str(doc_id), [])
                matching = []
                for page in pages:
                    normalized = re.sub(r"[^a-z0-9]+", "", page["text"])
                    present = {term: (term in page["text"] or re.sub(r"[^a-z0-9]+", "", term) in normalized) for term in terms}
                    if terms and all(present.values()):
                        matching.append({"page": page["page"], "page_text_sha256": page["text_sha256"], "term_presence": present})
                rows.append({
                    "case_id": case.get("case_id"),
                    "node_id": facet.get("node_id"),
                    "source_document_id": doc_id,
                    "document_version_id": case.get("document_version_id"),
                    "expected_chunk_ids": facet.get("expected_chunk_ids") or [],
                    "expected_terms": facet.get("expected_terms") or [],
                    "source_pdf_sha256": _sha(source_paths[str(doc_id)]) if str(doc_id) in source_paths and source_paths[str(doc_id)].exists() else None,
                    "candidate_pages": matching,
                    "page_provenance_complete": False,
                    "chunk_binding_verified": False,
                })
    result = {
        "schema": "facet-source-page-scan-v1",
        "privacy": {"source_text_emitted": False},
        "case_count": len(_jsonl(worksheet)),
        "facet_count": len(rows),
        "rows": rows,
        "supported_count": 0,
        "note": "Page term co-occurrence is diagnostic only; no case is accepted without chunk/facet binding review.",
    }
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    output.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(output, flags, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worksheet", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--staging-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = scan(args.worksheet, args.manifest, args.staging_dir, args.output)
    print(json.dumps({"case_count": result["case_count"], "facet_count": result["facet_count"], "supported_count": 0}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
