#!/usr/bin/env python3
"""Dry-run or delete expired local telemetry with optional tenant/run scope."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime, timedelta
import json
from pathlib import Path

try:
    from apps.ui.durable_journal import SQLiteEventJournal
except ImportError:  # container PYTHONPATH exposes ``apps`` as the import root
    from ui.durable_journal import SQLiteEventJournal
from manuals_rag_common.config import settings
from manuals_rag_common.telemetry_privacy import prune_jsonl_telemetry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--jsonl", type=Path, help="Ollama telemetry JSONL path")
    source.add_argument("--sqlite", type=Path, help="UI activity journal path")
    parser.add_argument(
        "--retention-hours",
        type=int,
        default=settings.telemetry_retention_hours,
        help="Delete rows older than this age (default: TELEMETRY_RETENTION_HOURS)",
    )
    parser.add_argument("--run-id", help="Limit deletion to one run")
    parser.add_argument("--tenant-id", help="Limit deletion to one tenant")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Perform deletion; without this flag the command is a dry run",
    )
    args = parser.parse_args()
    if args.retention_hours < 1:
        parser.error("--retention-hours must be positive")
    cutoff = datetime.now(UTC) - timedelta(hours=args.retention_hours)
    if args.jsonl:
        matched = prune_jsonl_telemetry(
            args.jsonl,
            created_before=cutoff,
            run_id=args.run_id,
            tenant_id=args.tenant_id,
            dry_run=not args.execute,
        )
        source_path = args.jsonl
        source_kind = "jsonl"
    else:
        if not args.sqlite.exists():
            parser.error(f"SQLite journal does not exist: {args.sqlite}")
        journal = SQLiteEventJournal(args.sqlite)
        try:
            matched = journal.prune(
                created_before=cutoff,
                run_id=args.run_id,
                tenant_id=args.tenant_id,
                dry_run=not args.execute,
            )
        finally:
            journal.close()
        source_path = args.sqlite
        source_kind = "sqlite"
    print(
        json.dumps(
            {
                "source": source_kind,
                "path": str(source_path),
                "cutoff": cutoff.isoformat(),
                "run_id": args.run_id,
                "tenant_id": args.tenant_id,
                "matched": matched,
                "deleted": matched if args.execute else 0,
                "dry_run": not args.execute,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
