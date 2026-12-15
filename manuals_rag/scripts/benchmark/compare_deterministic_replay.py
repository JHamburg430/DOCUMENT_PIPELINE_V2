#!/usr/bin/env python3
"""Compare deterministic replay chunk identity against all historical variants.

Comparison is content-hash based because historical chunk IDs may have been
generated under a different document-version/chunker identity.  No source
text is emitted and no variant is selected as authoritative.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _exclusive(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite comparison: {path}")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", closefd=False) as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, default=str)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        os.close(fd)


def _pages(value: Any) -> tuple[int, ...]:
    if not isinstance(value, list):
        return ()
    return tuple(int(item) for item in value if isinstance(item, int) or str(item).isdigit())


def compare(manifest_path: Path, replay_dir: Path, output: Path) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("authoritative_source_hashes_bound") is not True:
        raise ValueError("comparison requires the staged authoritative manifest")
    produced_by_scope: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for path in sorted(replay_dir.glob("document_*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("status") != "completed":
            raise ValueError(f"replay result is not completed: {path}")
        scope = (str(row["source_document_id"]), str(row["document_version_id"]))
        produced_by_scope[scope] = {item["content_sha256"]: item for item in row.get("produced_chunks") or []}

    occurrences: list[dict[str, Any]] = []
    unique_ids: set[str] = set()
    unique_id_content: dict[str, set[tuple[Any, ...]]] = {}
    unique_id_contract: dict[str, set[tuple[Any, ...]]] = {}
    for document in manifest["documents"]:
        scope = (str(document["source_document_id"]), str(document["document_version_id"]))
        produced = produced_by_scope.get(scope, {})
        for chunk_id in document.get("replay_target_chunk_ids") or []:
            unique_ids.add(str(chunk_id))
            variants = document.get("historical_variants", {}).get(str(chunk_id), [])
            unique_id_content.setdefault(str(chunk_id), set())
            unique_id_contract.setdefault(str(chunk_id), set())
            variant_rows = []
            for variant in variants:
                if not variant.get("content_present"):
                    unique_id_contract[str(chunk_id)].add((variant.get("evidence_kind"), variant.get("artifact"), variant.get("case_id"), variant.get("expected_snippet_sha256"), tuple(variant.get("pages") or [])))
                    variant_rows.append({"evidence_kind": variant.get("evidence_kind"), "status": "contract_only_no_content_hash"})
                    continue
                content_hash = str(variant.get("content_sha256") or "")
                unique_id_content[str(chunk_id)].add((variant.get("evidence_kind"), variant.get("artifact"), variant.get("case_id"), content_hash, variant.get("document_version_id"), tuple(variant.get("pages") or [])))
                match = produced.get(content_hash)
                if match is None:
                    variant_rows.append({"evidence_kind": variant.get("evidence_kind"), "status": "content_hash_not_found_in_replay", "historical_pages": variant.get("pages")})
                    continue
                historical_pages = _pages(variant.get("pages"))
                replay_pages = tuple(range(int(match["page_from"]), int(match["page_to"]) + 1))
                variant_rows.append({
                    "evidence_kind": variant.get("evidence_kind"),
                    "status": "content_hash_match",
                    "historical_pages": list(historical_pages),
                    "replay_pages": list(replay_pages),
                    "page_match": historical_pages == replay_pages,
                    "replay_chunk_id": match["chunk_id"],
                    "document_version_match": match["document_version_id"] == scope[1],
                    "ingest_identity_comparable": False,
                })
            occurrences.append({
                "source_document_id": scope[0],
                "document_version_id": scope[1],
                "chunk_id": str(chunk_id),
                "historical_variant_count": len(variants),
                "variants": variant_rows,
            })

    matches = [variant for occurrence in occurrences for variant in occurrence["variants"] if variant["status"] == "content_hash_match"]
    page_matches = [variant for variant in matches if variant["page_match"]]
    result = {
        "schema": "deterministic-replay-comparison-v1",
        "manifest": str(manifest_path),
        "manifest_sha256": _sha(manifest_path),
        "replay_dir": str(replay_dir),
        "source_text_emitted": False,
        "variant_selection": "none",
        "unique_historical_chunk_ids": len(unique_ids),
        "document_scoped_references": len(occurrences),
        "historical_variant_occurrences": sum(item["historical_variant_count"] for item in occurrences),
        "unique_ids_with_historical_content": sum(1 for values in unique_id_content.values() if values),
        "unique_ids_contract_only": sum(1 for chunk_id, values in unique_id_content.items() if not values and unique_id_contract.get(chunk_id)),
        "unique_content_variant_fingerprints": sum(len(values) for values in unique_id_content.values()),
        "unique_contract_variant_fingerprints": sum(len(values) for values in unique_id_contract.values()),
        "content_hash_matches": len(matches),
        "same_page_matches": len(page_matches),
        "document_version_matches": sum(1 for item in matches if item["document_version_match"]),
        "ingest_identity_comparison": "not_comparable_in_parser_chunk_replay",
        "contract_only_variants": sum(1 for occurrence in occurrences for variant in occurrence["variants"] if variant["status"] == "contract_only_no_content_hash"),
        "unmatched_content_variants": sum(1 for occurrence in occurrences for variant in occurrence["variants"] if variant["status"] == "content_hash_not_found_in_replay"),
        "occurrences": occurrences,
    }
    _exclusive(output, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--replay-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.manifest, args.replay_dir, args.output)
    print(json.dumps({key: result[key] for key in ("unique_historical_chunk_ids", "document_scoped_references", "content_hash_matches", "same_page_matches", "contract_only_variants", "unmatched_content_variants")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
