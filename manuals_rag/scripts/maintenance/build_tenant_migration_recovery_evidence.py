#!/usr/bin/env python3
"""Build checksum-bound tenant-migration recovery evidence from a completed rehearsal.

This command is offline. It validates the complete capture/restore/reconciliation
chain and refuses to emit evidence unless that chain can unlock the migration
runner without weakening any of its checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

try:
    from .run_tenant_isolation_migration import (
        RECOVERY_SCHEMA,
        MigrationSafetyError,
        validate_recovery_evidence,
    )
except ImportError:  # Direct execution from scripts/maintenance.
    from run_tenant_isolation_migration import (  # type: ignore[no-redef]
        RECOVERY_SCHEMA,
        MigrationSafetyError,
        validate_recovery_evidence,
    )


POST_COMMIT_DECISION = "restore_snapshot_not_down_migration"
DEFAULT_RUNBOOK = "docs/runbooks/tenant_isolation_migration.md#rollback-and-restore-decision"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_object(path: Path, label: str) -> dict[str, object]:
    if path.is_symlink() or not path.is_file():
        raise MigrationSafetyError(f"{label} must be a regular, non-symlink file")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MigrationSafetyError(f"invalid {label} JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise MigrationSafetyError(f"{label} must contain a JSON object")
    return value


def _reference(path: Path) -> dict[str, str]:
    resolved = path.resolve()
    return {"path": str(resolved), "sha256": _sha256(resolved)}


def build_payload(args: argparse.Namespace) -> dict[str, object]:
    manifest = _load_object(args.backup_manifest, "backup manifest")
    reconciliation = _load_object(args.reconciliation, "reconciliation artifact")
    stores = manifest.get("stores")
    postgres = stores.get("postgres") if isinstance(stores, dict) else None
    database = postgres.get("database") if isinstance(postgres, dict) else None
    captured_at = manifest.get("created_at")
    restore_tested_at = reconciliation.get("generated_at")
    if not all(isinstance(value, str) and value for value in (database, captured_at, restore_tested_at)):
        raise MigrationSafetyError("manifest/reconciliation omit database or evidence timestamps")
    return {
        "schema": RECOVERY_SCHEMA,
        "database": database,
        "captured_at": captured_at,
        "restore_tested_at": restore_tested_at,
        "restore_runbook": args.restore_runbook,
        "post_commit_decision": POST_COMMIT_DECISION,
        "artifacts": {
            "backup_manifest": _reference(args.backup_manifest),
            "capture_complete": _reference(args.capture_complete),
            "restore_plan": _reference(args.restore_plan),
            "target_attestation": _reference(args.target_attestation),
            "executable_plan": _reference(args.executable_plan),
            "operation_ledger": _reference(args.operation_ledger),
            "reconciliation": _reference(args.reconciliation),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backup-manifest", type=Path, required=True)
    parser.add_argument("--capture-complete", type=Path, required=True)
    parser.add_argument("--restore-plan", type=Path, required=True)
    parser.add_argument("--target-attestation", type=Path, required=True)
    parser.add_argument("--executable-plan", type=Path, required=True)
    parser.add_argument("--operation-ledger", type=Path, required=True)
    parser.add_argument("--reconciliation", type=Path, required=True)
    parser.add_argument("--restore-runbook", default=DEFAULT_RUNBOOK)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists() or args.output.is_symlink():
        parser.error(f"refusing to overwrite recovery evidence: {args.output}")
    try:
        payload = build_payload(args)
        encoded = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fd, raw_temp_path = tempfile.mkstemp(
            dir=args.output.parent,
            prefix=f".{args.output.name}.",
            suffix=".tmp",
        )
        temp_path = Path(raw_temp_path)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            evidence_sha256 = hashlib.sha256(encoded).hexdigest()
            validate_recovery_evidence(temp_path, evidence_sha256)
            with args.output.open("xb") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
        finally:
            temp_path.unlink(missing_ok=True)
    except (OSError, MigrationSafetyError) as exc:
        parser.error(str(exc))
    print(json.dumps({"output": str(args.output), "sha256": evidence_sha256}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
