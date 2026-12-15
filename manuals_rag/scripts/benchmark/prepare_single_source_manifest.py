#!/usr/bin/env python3
"""Create a one-document view of an existing immutable replay manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-document-id", required=True)
    parser.add_argument("--document-version-id")
    parser.add_argument("--source-filename")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite existing manifest: {args.output}")
    source = json.loads(args.manifest.read_text(encoding="utf-8"))
    docs = [doc for doc in source.get("documents", []) if str(doc.get("source_document_id")) == args.source_document_id]
    if len(docs) == 0 and args.document_version_id and args.source_filename:
        docs = [{
            "source_document_id": args.source_document_id,
            "document_version_id": args.document_version_id,
            "source_filename": args.source_filename,
            "recorded_source_sha256": None,
            "recorded_source_size_bytes": None,
            "cases": [], "expected_chunk_ids": [], "replay_target_chunk_ids": [], "historical_variants": {},
        }]
    if len(docs) != 1:
        raise SystemExit(f"expected exactly one matching document in manifest or explicit identity, found {len(docs)}")
    result = dict(source)
    result["documents"] = docs
    result["document_count"] = 1
    result["historical_expected_chunk_count"] = len(docs[0].get("replay_target_chunk_ids") or [])
    result["source_fetch"] = False
    result["store_writes"] = False
    result["selected_source_document_id"] = args.source_document_id
    result["parent_manifest_sha256"] = _sha256(args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    fd = os.open(args.output, flags, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps({"documents": 1, "source_document_id": args.source_document_id, "output": str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
