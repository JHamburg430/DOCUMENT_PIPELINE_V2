#!/usr/bin/env python3
"""Validate source-page-to-replay-chunk facet bindings without model/store calls.

The source scan supplies page provenance only. Acceptance additionally requires
an explicit semantic review assertion and an exact replay chunk metadata match;
term co-occurrence cannot satisfy this contract.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from build_semantic_review_worksheet import _facet_contracts


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _facet_map(fixture: Path) -> dict[tuple[str, str], dict[str, Any]]:
    result = {}
    for case in _jsonl(fixture):
        for facet in _facet_contracts(case):
            result[(str(case.get("case_id")), str(facet.get("node_id")))] = facet
    return result


def _scan_map(scan: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    return {(str(row.get("case_id")), str(row.get("node_id"))): row for row in scan.get("rows") or []}


def _replay_chunks(replay_dir: Path) -> dict[str, dict[str, Any]]:
    chunks: dict[str, dict[str, Any]] = {}
    for path in sorted(replay_dir.glob("document_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for chunk in payload.get("produced_chunks") or []:
            chunk_id = str(chunk.get("chunk_id") or "")
            if chunk_id:
                if chunk_id in chunks and chunks[chunk_id] != chunk:
                    raise ValueError(f"duplicate chunk id with conflicting metadata: {chunk_id}")
                chunks[chunk_id] = chunk
    return chunks


def validate(fixture: Path, scan_path: Path, replay_dir: Path, bindings: Path) -> dict[str, Any]:
    facets = _facet_map(fixture)
    scan = _scan_map(json.loads(scan_path.read_text(encoding="utf-8")))
    chunks = _replay_chunks(replay_dir)
    rows = json.loads(bindings.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("bindings must be a JSON list")
    errors: list[str] = []
    accepted = 0
    seen: set[tuple[str, str]] = set()
    for index, row in enumerate(rows):
        prefix = f"binding[{index}]"
        key = (str(row.get("case_id") or ""), str(row.get("node_id") or ""))
        if key in seen:
            errors.append(f"{prefix}: duplicate binding")
        seen.add(key)
        facet = facets.get(key)
        if facet is None:
            errors.append(f"{prefix}: facet is not in frozen fixture")
            continue
        scan_row = scan.get(key)
        if scan_row is None:
            errors.append(f"{prefix}: no source-page scan row")
            continue
        required = ("source_pdf_sha256", "source_document_id", "document_version_id", "page",
                    "page_text_sha256", "chunk_id", "chunk_content_sha256", "semantic_assertion")
        if any(not row.get(field) for field in required):
            errors.append(f"{prefix}: missing binding provenance or semantic assertion")
            continue
        if row["source_pdf_sha256"] != scan_row.get("source_pdf_sha256"):
            errors.append(f"{prefix}: source PDF hash differs from scan")
        if row["source_document_id"] not in (facet.get("expected_document_ids") or []):
            errors.append(f"{prefix}: document is outside frozen facet scope")
        allowed_pages = facet.get("expected_pages") or row.get("reviewed_page_scope") or []
        if not allowed_pages:
            errors.append(f"{prefix}: no frozen or independently reviewed page scope")
        elif int(row["page"]) not in allowed_pages:
            errors.append(f"{prefix}: page is outside frozen/reviewed facet scope")
        candidates = {int(x.get("page")): x for x in scan_row.get("candidate_pages") or []}
        page = candidates.get(int(row["page"]))
        if page is None or page.get("page_text_sha256") != row["page_text_sha256"]:
            errors.append(f"{prefix}: page digest is not a verified scan candidate")
        chunk = chunks.get(str(row["chunk_id"]))
        if chunk is None:
            errors.append(f"{prefix}: replay chunk metadata not found")
        else:
            for field, expected in (("document_version_id", row["document_version_id"]),
                                    ("source_document_id", row["source_document_id"]),
                                    ("content_sha256", row["chunk_content_sha256"])):
                if chunk.get(field) != expected:
                    errors.append(f"{prefix}: replay chunk {field} mismatch")
            if not (int(chunk.get("page_from", 0)) <= int(row["page"]) <= int(chunk.get("page_to", 0))):
                errors.append(f"{prefix}: replay chunk does not cover bound page")
        if row.get("source_text_emitted") is not False:
            errors.append(f"{prefix}: source text policy violation")
        if not row.get("review_source"):
            errors.append(f"{prefix}: saved reviewer receipt/report is not identified")
        if not isinstance(row["semantic_assertion"], str) or len(row["semantic_assertion"].strip()) < 20:
            errors.append(f"{prefix}: semantic assertion is too weak")
        if not any(error.startswith(prefix + ":") for error in errors):
            accepted += 1
    return {
        "schema": "facet-binding-validation-v1",
        "fixture_sha256": _sha(fixture),
        "scan_sha256": _sha(scan_path),
        "binding_count": len(rows),
        "accepted_count": accepted,
        "passed": not errors,
        "errors": errors,
        "term_cooccurrence_only_is_accepted": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--scan", type=Path, required=True)
    parser.add_argument("--replay-dir", type=Path, required=True)
    parser.add_argument("--bindings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.fixture, args.scan, args.replay_dir, args.bindings)
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite validation report: {args.output}")
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"accepted_count": result["accepted_count"], "passed": result["passed"]}))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
