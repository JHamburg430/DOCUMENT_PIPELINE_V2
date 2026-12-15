#!/usr/bin/env python3
"""Bind verified staged-source receipts to a new replay manifest."""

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
        raise FileExistsError(f"refusing to overwrite bound manifest: {path}")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", closefd=False) as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        os.close(fd)


def bind(manifest_path: Path, staged_dir: Path, output: Path) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    summary = json.loads((staged_dir / "summary.json").read_text(encoding="utf-8"))
    receipts = summary.get("receipts") or []
    by_id = {str(row["source_document_id"]): row for row in receipts}
    if len(receipts) != len(manifest["documents"]):
        raise ValueError("staged receipt count does not match manifest documents")
    bound = json.loads(json.dumps(manifest))
    for document in bound["documents"]:
        receipt = by_id.get(str(document["source_document_id"]))
        if receipt is None or receipt["document_version_id"] != document["document_version_id"]:
            raise ValueError("staged receipt identity does not match manifest")
        source_path = (staged_dir / str(receipt["staged_relative_path"])).resolve()
        if not source_path.is_file() or _sha(source_path) != receipt["actual_sha256"]:
            raise ValueError("staged source hash verification failed")
        document["source_path"] = str(source_path)
        document["recorded_source_sha256"] = receipt["actual_sha256"]
        document["recorded_source_size_bytes"] = receipt["actual_size_bytes"]
    bound.update({
        "schema": "deterministic-parser-chunker-replay-manifest-v2",
        "staged_source_summary": str((staged_dir / "summary.json").resolve()),
        "staged_source_summary_sha256": _sha(staged_dir / "summary.json"),
        "authoritative_source_hashes_bound": True,
        "source_fetch": False,
        "store_writes": False,
        "model_calls": False,
    })
    _exclusive(output, bound)
    return bound


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--staged-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = bind(args.manifest, args.staged_dir, args.output)
    print(json.dumps({"schema": result["schema"], "documents": result["document_count"], "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
