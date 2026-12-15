#!/usr/bin/env python3
"""Prepare an immutable, offline parser/chunker replay manifest.

This stage only reads the frozen reconciliation candidate and historical
artifact inventory.  It does not read or write Postgres/Qdrant, fetch source
objects, call models, or alter the frozen benchmark.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_exclusive(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(path, flags, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", closefd=False) as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        os.close(fd)


def prepare(candidate_path: Path, inventory_path: Path, source_root: Path | None) -> dict[str, Any]:
    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    if candidate.get("fixture_immutable") is not True or candidate.get("thresholds_immutable") is not True:
        raise ValueError("candidate must declare immutable fixture and thresholds")
    cases = candidate.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("candidate has no cases")
    historical = inventory.get("chunks")
    if not isinstance(historical, dict):
        raise ValueError("historical inventory has no chunks map")

    grouped: dict[tuple[str, str, str], dict[str, Any]] = {}
    for case in cases:
        scope = case.get("source_scope") or {}
        contract = case.get("original_contract") or {}
        key = (
            str(scope.get("source_document_id") or (contract.get("document_ids") or [""])[0]),
            str(scope.get("document_version_id") or (contract.get("document_version_ids") or [""])[0]),
            str(case.get("source_filename") or scope.get("source_filename") or ""),
        )
        row = grouped.setdefault(key, {
            "source_document_id": key[0],
            "document_version_id": key[1],
            "source_filename": key[2],
            "source_path": str((source_root / key[2]).resolve()) if source_root else None,
            "recorded_source_sha256": case.get("source_checksum"),
            "cases": [],
            "expected_chunk_ids": set(),
            "replay_target_chunk_ids": set(),
            "historical_variants": {},
        })
        row["cases"].append({
            "case_id": case.get("case_id"),
            "expected_pages": (contract.get("expected_pages") or []),
            "expected_terms": (contract.get("expected_terms") or []),
            "expected_chunk_ids": (contract.get("chunk_ids") or []),
            "expected_outcome": scope.get("expected_outcome"),
            "expected_graph_mode": scope.get("expected_graph_mode"),
            "section_path": scope.get("section_path"),
        })
        row["expected_chunk_ids"].update(str(value) for value in contract.get("chunk_ids") or [])

    for row in grouped.values():
        for chunk_id in sorted(row["expected_chunk_ids"]):
            variants = historical.get(chunk_id) or []
            row["historical_variants"][chunk_id] = variants
            if chunk_id in historical:
                row["replay_target_chunk_ids"].add(chunk_id)
        row["expected_chunk_ids"] = sorted(row["expected_chunk_ids"])
        row["replay_target_chunk_ids"] = sorted(row["replay_target_chunk_ids"])

    repo_root = Path(__file__).resolve().parents[2]
    identity_files = [
        repo_root / "packages/parsers/src/manuals_rag_parsers/isolated.py",
        repo_root / "packages/parsers/src/manuals_rag_parsers/docling_parser.py",
        repo_root / "packages/normalizers/src/manuals_rag_normalizers/normalize.py",
        repo_root / "packages/chunking/src/manuals_rag_chunking/hierarchical.py",
    ]
    return {
        "schema": "deterministic-parser-chunker-replay-manifest-v1",
        "offline_only": True,
        "corpus_id": candidate.get("corpus_id"),
        "candidate_path": str(candidate_path),
        "candidate_sha256": _sha256(candidate_path),
        "inventory_path": str(inventory_path),
        "inventory_sha256": _sha256(inventory_path),
        "fixture_immutable": True,
        "thresholds_immutable": True,
        "source_fetch": False,
        "model_calls": False,
        "store_writes": False,
        "identity_files": {str(path): _sha256(path) for path in identity_files},
        "document_count": len(grouped),
        "historical_expected_chunk_count": sum(len(row["replay_target_chunk_ids"]) for row in grouped.values()),
        "documents": sorted(grouped.values(), key=lambda row: (row["source_filename"], row["document_version_id"])),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite existing manifest: {args.output}")
    result = prepare(args.candidate, args.inventory, args.source_root)
    _write_exclusive(args.output, result)
    print(json.dumps({"documents": result["document_count"], "expected_chunks": result["historical_expected_chunk_count"], "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
