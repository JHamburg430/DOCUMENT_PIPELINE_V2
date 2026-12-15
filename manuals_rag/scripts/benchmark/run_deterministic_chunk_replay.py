#!/usr/bin/env python3
"""Replay parser/chunker output against a frozen manifest, without stores/models.

Every document gets an exclusive immutable result and a durable progress sidecar.
Missing local PDFs are recorded as blocked; this tool never fetches them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from manuals_rag_chunking.hierarchical import build_chunks
from manuals_rag_normalizers.normalize import normalize_nodes
from manuals_rag_parsers.isolated import ParserIsolationPolicy, parse_document_isolated


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_exclusive(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", closefd=False) as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, default=str)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        os.close(fd)


def _write_progress(progress: Path, payload: dict[str, Any]) -> None:
    temporary = progress.with_suffix(progress.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    os.replace(temporary, progress)


def _chunk_summary(chunk: Any) -> dict[str, Any]:
    return {
        "chunk_id": str(chunk.id),
        "content_sha256": _sha_bytes(str(chunk.content).encode()),
        "content_chars": len(str(chunk.content)),
        "document_version_id": str(chunk.document_version_id),
        "source_document_id": str(chunk.source_document_id),
        "page_from": int(chunk.page_from),
        "page_to": int(chunk.page_to),
        "chunk_type": str(chunk.chunk_type),
        "chunk_level": int(chunk.chunk_level),
        "logical_node_ids": [str(value) for value in chunk.logical_node_ids_json],
        "metadata_sha256": _sha_bytes(json.dumps(chunk.metadata_json, sort_keys=True, default=str).encode()),
    }


def replay_document(document: dict[str, Any], output_dir: Path, *, timeout_seconds: float) -> dict[str, Any]:
    name_hash = hashlib.sha256((document["source_document_id"] + document["document_version_id"]).encode()).hexdigest()[:16]
    result_path = output_dir / f"document_{name_hash}.json"
    if result_path.exists():
        raise FileExistsError(f"refusing to overwrite existing document result: {result_path}")
    result: dict[str, Any] = {
        "schema": "deterministic-parser-chunker-replay-document-v1",
        "source_document_id": document["source_document_id"],
        "document_version_id": document["document_version_id"],
        "source_filename": document["source_filename"],
        "source_path": document.get("source_path"),
        "expected_chunk_ids": document["expected_chunk_ids"],
        "replay_target_chunk_ids": document.get("replay_target_chunk_ids", []),
        "historical_variant_counts": {key: len(value) for key, value in document["historical_variants"].items()},
        "historical_content_chunk_count": sum(1 for values in document["historical_variants"].values() if any(item.get("content_present") for item in values)),
        "status": "blocked",
        "reason": None,
    }
    source_path = Path(document["source_path"]) if document.get("source_path") else None
    if source_path is None or not source_path.is_file():
        result["reason"] = "LOCAL_SOURCE_PDF_UNAVAILABLE_NO_FETCH_PERMITTED"
        _write_exclusive(result_path, result)
        return result

    data = source_path.read_bytes()
    recorded = document.get("recorded_source_sha256")
    if recorded and recorded not in {"unavailable_in_frozen_fixture", "None"} and recorded != _sha_bytes(data):
        result["reason"] = "SOURCE_SHA256_MISMATCH"
        result["actual_source_sha256"] = _sha_bytes(data)
        _write_exclusive(result_path, result)
        return result

    policy = ParserIsolationPolicy(timeout_seconds=timeout_seconds, deny_python_network=True)
    parsed = parse_document_isolated(document["document_version_id"], document["source_filename"], data, policy=policy)
    normalized = normalize_nodes(parsed.logical_nodes)
    metadata = {
        "corpus_id": "replay_only",
        "source_document_id": document["source_document_id"],
        "document_version_id": document["document_version_id"],
        "source_filename": document["source_filename"],
        "document_kind": "manual",
        "version_label": "replay",
    }
    chunks = build_chunks(
        source_document_id=document["source_document_id"],
        document_version_id=document["document_version_id"],
        title=document["source_filename"],
        nodes=normalized,
        metadata=metadata,
    )
    produced = {_chunk_summary(chunk)["chunk_id"]: _chunk_summary(chunk) for chunk in chunks}
    expected = set(document.get("replay_target_chunk_ids", document["expected_chunk_ids"]))
    result.update({
        "status": "completed",
        "reason": None,
        "actual_source_sha256": _sha_bytes(data),
        "page_count": parsed.page_count,
        "parser_profile": str(parsed.profile),
        "parser_quality_score": parsed.quality_score,
        "logical_node_count": len(parsed.logical_nodes),
        "normalized_node_count": len(normalized),
        "produced_chunk_count": len(produced),
        "expected_ids_found": sorted(expected & produced.keys()),
        "expected_ids_missing": sorted(expected - produced.keys()),
        "produced_chunks": sorted(produced.values(), key=lambda item: item["chunk_id"]),
    })
    _write_exclusive(result_path, result)
    return result


def run(manifest_path: Path, output_dir: Path, *, timeout_seconds: float) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("offline_only") is not True or manifest.get("source_fetch") is not False or manifest.get("store_writes") is not False:
        raise ValueError("manifest does not declare offline-only replay")
    output_dir.mkdir(parents=True, exist_ok=True)
    progress = output_dir / "progress.json"
    if progress.exists():
        raise FileExistsError(f"refusing to reuse replay output directory: {output_dir}")
    progress_payload = {"schema": "deterministic-replay-progress-v1", "status": "running", "completed": [], "blocked": [], "failed": []}
    _write_progress(progress, progress_payload)
    results = []
    for document in manifest["documents"]:
        try:
            result = replay_document(document, output_dir, timeout_seconds=timeout_seconds)
        except Exception as exc:  # persist the failure before continuing to the next document
            name_hash = hashlib.sha256((document["source_document_id"] + document["document_version_id"]).encode()).hexdigest()[:16]
            result = {
                "schema": "deterministic-parser-chunker-replay-document-v1",
                "source_document_id": document["source_document_id"],
                "document_version_id": document["document_version_id"],
                "source_filename": document["source_filename"],
                "status": "failed",
                "reason": type(exc).__name__,
                "error": str(exc)[:1000],
            }
            _write_exclusive(output_dir / f"document_{name_hash}.json", result)
        results.append(result)
        progress_payload["completed" if result["status"] == "completed" else "blocked" if result["status"] == "blocked" else "failed"].append(document["source_filename"])
        _write_progress(progress, progress_payload)
    summary = {"schema": "deterministic-parser-chunker-replay-v1", "manifest": str(manifest_path), "documents": len(results), "completed": sum(item["status"] == "completed" for item in results), "blocked": sum(item["status"] == "blocked" for item in results), "failed": sum(item["status"] == "failed" for item in results), "results": results}
    _write_exclusive(output_dir / "summary.json", summary)
    progress_payload["status"] = "completed"
    _write_progress(progress, progress_payload)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=float, default=900.0)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit(f"refusing to reuse non-empty replay directory: {args.output_dir}")
    summary = run(args.manifest, args.output_dir, timeout_seconds=args.timeout_seconds)
    print(json.dumps({key: summary[key] for key in ("documents", "completed", "blocked", "failed")}, indent=2))
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
