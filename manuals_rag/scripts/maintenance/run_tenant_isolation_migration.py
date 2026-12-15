#!/usr/bin/env python3
"""Fail-closed launcher for the 2026-10-22 tenant-isolation migration.

The launcher never puts a PostgreSQL password in argv. ``preflight`` is read
only. ``apply`` requires checksum-bound recovery evidence and runs preflight,
two migration passes, row-count invariants, and postflight in one psql
``--single-transaction`` transaction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    from .canary_backup_manifest import (
        ManifestValidationError,
        payload_sha256,
        validate_backup_manifest,
    )
    from .capture_canary_backup import COMPLETION_SCHEMA
    from .execute_canary_restore_rehearsal import (
        ATTESTATION_SCHEMA,
        LEDGER_SCHEMA,
        validate_executable_plan,
        validate_target_attestation,
    )
    from .plan_canary_restore import validate_restore_plan
except ImportError:  # Direct execution from scripts/maintenance.
    from canary_backup_manifest import (  # type: ignore[no-redef]
        ManifestValidationError,
        payload_sha256,
        validate_backup_manifest,
    )
    from capture_canary_backup import COMPLETION_SCHEMA  # type: ignore[no-redef]
    from execute_canary_restore_rehearsal import (  # type: ignore[no-redef]
        ATTESTATION_SCHEMA,
        LEDGER_SCHEMA,
        validate_executable_plan,
        validate_target_attestation,
    )
    from plan_canary_restore import validate_restore_plan  # type: ignore[no-redef]


SCRIPT_ROOT = Path(__file__).resolve().parents[2]
MIGRATION_DIR = SCRIPT_ROOT / "infra" / "migrations"
MIGRATION_PATH = MIGRATION_DIR / "20261022_tenant_isolation.sql"
CHECKSUM_PATH = MIGRATION_DIR / "20261022_tenant_isolation.sql.sha256"
PREFLIGHT_PATH = MIGRATION_DIR / "20261022_tenant_isolation_preflight_only.sql"
APPLY_PATH = MIGRATION_DIR / "20261022_tenant_isolation_apply.sql"
APPLY_ACKNOWLEDGEMENT = "APPLY TENANT ISOLATION WITH RESTORE SNAPSHOT"
RECOVERY_SCHEMA = "manuals_rag_pre_migration_recovery_evidence_v2"
REPORT_SCHEMA = "manuals_rag_tenant_migration_execution_v1"
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
RECONCILIATION_SCHEMA = "manuals_rag_ingestion_canary_reconciliation_v1"
REQUIRED_RECONCILIATION_CHECKS = {
    "run_document_version_identity",
    "parser_artifact_manifest",
    "postgres_logical_nodes",
    "postgres_chunks_and_node_provenance",
    "table_and_page_provenance",
    "postgres_document_metadata",
    "qdrant_dense_and_native_sparse",
    "qdrant_document_metadata",
    "qdrant_indexed_bm25",
    "procedure_evidence_graph",
}


class MigrationSafetyError(RuntimeError):
    """The migration could not be proven safe enough to start or commit."""


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str
    stderr: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def expected_migration_sha256(checksum_path: Path = CHECKSUM_PATH) -> str:
    try:
        line = checksum_path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise MigrationSafetyError(f"cannot read migration checksum: {exc}") from exc
    parts = line.split()
    if len(parts) != 2 or parts[1].lstrip("*") != MIGRATION_PATH.name:
        raise MigrationSafetyError("migration checksum file has an invalid format or filename")
    expected = parts[0].lower()
    if not SHA256_PATTERN.fullmatch(expected):
        raise MigrationSafetyError("migration checksum file does not contain a SHA-256")
    return expected


def verify_migration_checksum(
    migration_path: Path = MIGRATION_PATH,
    checksum_path: Path = CHECKSUM_PATH,
) -> str:
    expected = expected_migration_sha256(checksum_path)
    observed = sha256_file(migration_path)
    if observed != expected:
        raise MigrationSafetyError(
            f"migration checksum mismatch: expected {expected}, observed {observed}"
        )
    return observed


def _required_nonempty(payload: Mapping[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise MigrationSafetyError(f"recovery evidence requires non-empty {key}")
    return value.strip()


def _require_utc_timestamp(payload: Mapping[str, Any], key: str) -> str:
    value = _required_nonempty(payload, key)
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise MigrationSafetyError(f"recovery evidence {key} is not ISO-8601") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != datetime.now(UTC).utcoffset():
        raise MigrationSafetyError(f"recovery evidence {key} must be a UTC timestamp")
    return value


def _load_json_artifact(
    evidence_path: Path,
    reference: Any,
    label: str,
) -> tuple[Path, str, Any]:
    if not isinstance(reference, Mapping) or set(reference) != {"path", "sha256"}:
        raise MigrationSafetyError(f"recovery evidence {label} must contain only path and sha256")
    raw_path = _required_nonempty(reference, "path")
    expected = _required_nonempty(reference, "sha256").lower()
    if not SHA256_PATTERN.fullmatch(expected):
        raise MigrationSafetyError(f"recovery evidence {label}.sha256 is not a SHA-256")
    artifact_path = Path(raw_path)
    if not artifact_path.is_absolute():
        artifact_path = evidence_path.parent / artifact_path
    if artifact_path.is_symlink() or not artifact_path.is_file():
        raise MigrationSafetyError(f"{label} must be a regular, non-symlink file")
    observed = sha256_file(artifact_path)
    if observed != expected:
        raise MigrationSafetyError(
            f"{label} checksum mismatch: expected {expected}, observed {observed}"
        )
    try:
        value = json.loads(artifact_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MigrationSafetyError(f"invalid {label} JSON: {exc}") from exc
    return artifact_path.resolve(), observed, value


def _validate_capture_complete(
    completion: Any,
    *,
    manifest_sha256: str,
    manifest_file_sha256: str,
) -> None:
    if not isinstance(completion, Mapping) or completion.get("schema") != COMPLETION_SCHEMA:
        raise MigrationSafetyError("unsupported capture-complete schema")
    if completion.get("status") != "complete":
        raise MigrationSafetyError("capture-complete status must be complete")
    _require_utc_timestamp(completion, "completed_at")
    if completion.get("manifest_sha256") != manifest_sha256:
        raise MigrationSafetyError("capture-complete manifest identity mismatch")
    if completion.get("manifest_file_sha256") != manifest_file_sha256:
        raise MigrationSafetyError("capture-complete manifest file checksum mismatch")


def _validate_ledger(
    path: Path,
    *,
    manifest_sha256: str,
    restore_plan_sha256: str,
    executable_plan_sha256: str,
    isolation_id: str,
    operation_ids: list[str],
    reconciliation_sha256: str,
) -> str:
    previous = "0" * 64
    records: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise MigrationSafetyError(f"cannot read operation ledger: {exc}") from exc
    if not lines:
        raise MigrationSafetyError("operation ledger is empty")
    for sequence, line in enumerate(lines):
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise MigrationSafetyError(f"operation ledger line {sequence + 1} is invalid JSON") from exc
        if not isinstance(record, dict) or record.get("schema") != LEDGER_SCHEMA:
            raise MigrationSafetyError("operation ledger schema mismatch")
        recorded = str(record.get("record_sha256") or "").lower()
        unsigned = dict(record)
        unsigned.pop("record_sha256", None)
        if (
            not SHA256_PATTERN.fullmatch(recorded)
            or payload_sha256(unsigned) != recorded
            or record.get("sequence") != sequence
            or record.get("previous_sha256") != previous
        ):
            raise MigrationSafetyError("operation ledger checksum chain is invalid")
        if not isinstance(record.get("event"), dict):
            raise MigrationSafetyError("operation ledger event must be an object")
        records.append(record)
        previous = recorded

    events = [record["event"] for record in records]
    started = events[0]
    if started != {
        "type": "rehearsal_started",
        "executable_plan_sha256": executable_plan_sha256,
        "restore_plan_sha256": restore_plan_sha256,
        "manifest_sha256": manifest_sha256,
        "isolation_id": isolation_id,
    }:
        raise MigrationSafetyError("operation ledger rehearsal identity mismatch")
    if any(event.get("type") in {"operation_failed", "operation_skipped", "rehearsal_failed"} for event in events):
        raise MigrationSafetyError("operation ledger contains a failed or skipped operation")

    expected_events: list[tuple[str, str]] = []
    for operation_id in operation_ids:
        expected_events.extend((("operation_started", operation_id), ("operation_succeeded", operation_id)))
    observed_events = [
        (str(event.get("type") or ""), str(event.get("operation_id") or ""))
        for event in events[1:-1]
    ]
    if observed_events != expected_events:
        raise MigrationSafetyError("operation ledger does not show every required operation succeeding in order")
    terminal = events[-1]
    if terminal != {
        "type": "rehearsal_succeeded",
        "operations_completed": len(operation_ids),
        "reconciliation_sha256": reconciliation_sha256,
    }:
        raise MigrationSafetyError("operation ledger lacks the exact terminal rehearsal success event")
    reconciliation_events = [
        event
        for event in events
        if event.get("type") == "operation_succeeded"
        and event.get("operation_id") == "reconcile-restored-canary"
    ]
    if len(reconciliation_events) != 1 or reconciliation_events[0].get(
        "reconciliation_sha256"
    ) != reconciliation_sha256:
        raise MigrationSafetyError("operation ledger is not bound to the reconciliation artifact")
    return previous


def _validate_reconciliation(report: Any, *, manifest: Mapping[str, Any]) -> str:
    scope = manifest["scope"]
    if not isinstance(report, Mapping) or report.get("schema") != RECONCILIATION_SCHEMA:
        raise MigrationSafetyError("unsupported reconciliation artifact schema")
    _require_utc_timestamp(report, "generated_at")
    expected_requested = {
        "run_id": scope["run_id"],
        "document_id": scope["document_id"],
        "version_id": scope["version_id"],
    }
    if report.get("requested") != expected_requested:
        raise MigrationSafetyError("reconciliation artifact does not identify the manifest canary")
    if (
        report.get("overall_status") != "pass"
        or report.get("checks_passed") is not True
        or report.get("failures") != []
    ):
        raise MigrationSafetyError("reconciliation artifact is not an exact PASS")
    checks = report.get("checks")
    if not isinstance(checks, list):
        raise MigrationSafetyError("reconciliation checks must be an array")
    names = [item.get("name") for item in checks if isinstance(item, Mapping)]
    if len(names) != len(checks) or set(names) != REQUIRED_RECONCILIATION_CHECKS or len(names) != len(set(names)):
        raise MigrationSafetyError("reconciliation artifact does not contain the exact required check set")
    if any(item.get("passed") is not True for item in checks):
        raise MigrationSafetyError("reconciliation artifact contains a non-passing check")
    checks_by_name = {item["name"]: item for item in checks}
    identity_details = checks_by_name["run_document_version_identity"].get("details")
    if not isinstance(identity_details, Mapping) or identity_details.get("corpus_id") != scope["corpus_id"]:
        raise MigrationSafetyError("reconciliation corpus identity does not match the backup manifest")
    bm25_details = checks_by_name["qdrant_indexed_bm25"].get("details")
    if not isinstance(bm25_details, Mapping) or bm25_details.get("required") is not manifest["stores"][
        "qdrant"
    ]["bm25_enabled"]:
        raise MigrationSafetyError("reconciliation BM25 requirement does not match the backup manifest")
    return payload_sha256(report)


def validate_recovery_evidence(path: Path, expected_sha256: str) -> dict[str, Any]:
    if not SHA256_PATTERN.fullmatch(expected_sha256.lower()):
        raise MigrationSafetyError("--recovery-evidence-sha256 must be a lowercase SHA-256")
    if path.is_symlink() or not path.is_file():
        raise MigrationSafetyError("recovery evidence must be a regular, non-symlink JSON file")
    observed_evidence_sha = sha256_file(path)
    if observed_evidence_sha != expected_sha256.lower():
        raise MigrationSafetyError(
            "recovery evidence checksum mismatch: "
            f"expected {expected_sha256.lower()}, observed {observed_evidence_sha}"
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MigrationSafetyError(f"invalid recovery evidence JSON: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("schema") != RECOVERY_SCHEMA:
        raise MigrationSafetyError(f"recovery evidence schema must be {RECOVERY_SCHEMA}")
    for key in ("database", "restore_runbook", "post_commit_decision"):
        _required_nonempty(payload, key)
    _require_utc_timestamp(payload, "captured_at")
    _require_utc_timestamp(payload, "restore_tested_at")
    if payload["post_commit_decision"] != "restore_snapshot_not_down_migration":
        raise MigrationSafetyError(
            "post_commit_decision must be restore_snapshot_not_down_migration"
        )
    required_artifacts = {
        "backup_manifest",
        "capture_complete",
        "restore_plan",
        "target_attestation",
        "executable_plan",
        "operation_ledger",
        "reconciliation",
    }
    artifacts = payload.get("artifacts")
    if not isinstance(artifacts, Mapping) or set(artifacts) != required_artifacts:
        raise MigrationSafetyError("recovery evidence must name the exact required artifact set")
    loaded: dict[str, tuple[Path, str, Any]] = {
        label: _load_json_artifact(path, artifacts[label], label.replace("_", " "))
        for label in sorted(required_artifacts - {"operation_ledger"})
    }
    ledger_reference = artifacts["operation_ledger"]
    if not isinstance(ledger_reference, Mapping) or set(ledger_reference) != {"path", "sha256"}:
        raise MigrationSafetyError("recovery evidence operation_ledger must contain only path and sha256")
    ledger_path_raw = Path(_required_nonempty(ledger_reference, "path"))
    ledger_path = ledger_path_raw if ledger_path_raw.is_absolute() else path.parent / ledger_path_raw
    ledger_expected_sha = _required_nonempty(ledger_reference, "sha256").lower()
    if not SHA256_PATTERN.fullmatch(ledger_expected_sha):
        raise MigrationSafetyError("recovery evidence operation_ledger.sha256 is not a SHA-256")
    if ledger_path.is_symlink() or not ledger_path.is_file():
        raise MigrationSafetyError("operation ledger must be a regular, non-symlink file")
    ledger_file_sha = sha256_file(ledger_path)
    if ledger_file_sha != ledger_expected_sha:
        raise MigrationSafetyError("operation ledger file checksum mismatch")
    ledger_path = ledger_path.resolve()
    artifact_paths = [item[0] for item in loaded.values()] + [ledger_path]
    if len(set(artifact_paths)) != len(artifact_paths):
        raise MigrationSafetyError("recovery evidence artifacts must be distinct files")

    manifest_path, manifest_file_sha, raw_manifest = loaded["backup_manifest"]
    completion_path = loaded["capture_complete"][0]
    if (
        manifest_path.name != "backup-manifest.json"
        or completion_path.name != "capture-complete.json"
        or completion_path.parent != manifest_path.parent
    ):
        raise MigrationSafetyError("capture-complete must be the canonical sibling of the backup manifest")
    if (manifest_path.parent / "capture-failure.json").exists():
        raise MigrationSafetyError("backup root contains capture-failure.json")
    try:
        manifest = validate_backup_manifest(raw_manifest)
        restore_plan = validate_restore_plan(loaded["restore_plan"][2], manifest)
        executable_plan = validate_executable_plan(loaded["executable_plan"][2], manifest)
        attestation = validate_target_attestation(
            loaded["target_attestation"][2],
            expected_target=restore_plan["target"],
        )
    except ManifestValidationError as exc:
        raise MigrationSafetyError(f"invalid restore evidence: {exc}") from exc
    _validate_capture_complete(
        loaded["capture_complete"][2],
        manifest_sha256=manifest["manifest_sha256"],
        manifest_file_sha256=manifest_file_sha,
    )
    if payload["database"] != manifest["stores"]["postgres"]["database"]:
        raise MigrationSafetyError("recovery evidence database does not match backup manifest")
    if payload["captured_at"] != manifest["created_at"]:
        raise MigrationSafetyError("recovery evidence captured_at does not match backup manifest")
    if executable_plan["restore_plan"] != restore_plan:
        raise MigrationSafetyError("executable plan embeds a different restore plan")
    if executable_plan["target_attestation_sha256"] != attestation["attestation_sha256"]:
        raise MigrationSafetyError("executable plan target-attestation checksum mismatch")
    if executable_plan["isolation_id"] != attestation["isolation_id"]:
        raise MigrationSafetyError("restore isolation identity mismatch")

    reconciliation = loaded["reconciliation"][2]
    reconciliation_sha = _validate_reconciliation(reconciliation, manifest=manifest)
    if payload["restore_tested_at"] != reconciliation["generated_at"]:
        raise MigrationSafetyError("restore_tested_at does not match reconciliation generation time")
    captured = datetime.fromisoformat(payload["captured_at"].replace("Z", "+00:00"))
    restored = datetime.fromisoformat(payload["restore_tested_at"].replace("Z", "+00:00"))
    if restored < captured:
        raise MigrationSafetyError("restore rehearsal predates the captured backup")
    if loaded["reconciliation"][1] != artifacts["reconciliation"]["sha256"]:
        raise MigrationSafetyError("reconciliation file checksum binding changed")
    terminal_ledger_sha = _validate_ledger(
        ledger_path,
        manifest_sha256=manifest["manifest_sha256"],
        restore_plan_sha256=restore_plan["plan_sha256"],
        executable_plan_sha256=executable_plan["executable_plan_sha256"],
        isolation_id=attestation["isolation_id"],
        operation_ids=[operation["id"] for operation in executable_plan["operations"]],
        reconciliation_sha256=reconciliation_sha,
    )
    return {
        "evidence_path": str(path.resolve()),
        "evidence_sha256": observed_evidence_sha,
        "database": payload["database"],
        "captured_at": payload["captured_at"],
        "backup_manifest_path": str(manifest_path),
        "backup_manifest_sha256": manifest["manifest_sha256"],
        "backup_manifest_file_sha256": manifest_file_sha,
        "restore_plan_sha256": restore_plan["plan_sha256"],
        "executable_plan_sha256": executable_plan["executable_plan_sha256"],
        "target_attestation_sha256": attestation["attestation_sha256"],
        "isolation_id": attestation["isolation_id"],
        "operation_ledger_path": str(ledger_path),
        "operation_ledger_sha256": ledger_file_sha,
        "operation_ledger_terminal_sha256": terminal_ledger_sha,
        "reconciliation_sha256": reconciliation_sha,
        "restore_runbook": payload["restore_runbook"],
        "restore_tested_at": payload["restore_tested_at"],
        "post_commit_decision": payload["post_commit_decision"],
    }


def build_psql_command(
    *,
    sql_path: Path,
    expected_database: str,
    expected_app_run_events: int,
    minimum_database_bytes: int,
    lock_timeout: str,
    statement_timeout: str,
    idle_timeout: str,
) -> list[str]:
    return [
        "psql",
        "-X",
        "--no-password",
        "--echo-errors",
        "--set=ON_ERROR_STOP=1",
        f"--set=expected_database={expected_database}",
        f"--set=expected_app_run_events={expected_app_run_events}",
        f"--set=minimum_database_bytes={minimum_database_bytes}",
        f"--set=lock_timeout={lock_timeout}",
        f"--set=statement_timeout={statement_timeout}",
        f"--set=idle_timeout={idle_timeout}",
        "--single-transaction",
        f"--file={sql_path}",
    ]


def run_psql(argv: Sequence[str], *, dsn: str) -> CommandResult:
    environment = os.environ.copy()
    # libpq accepts a connection string in PGDATABASE. This avoids exposing a
    # password through the process argument list or a generated file.
    environment["PGDATABASE"] = dsn
    environment.setdefault("PGCONNECT_TIMEOUT", "10")
    completed = subprocess.run(
        list(argv),
        check=False,
        capture_output=True,
        text=True,
        shell=False,
        env=environment,
    )
    return CommandResult(completed.returncode, completed.stdout, completed.stderr)


def _write_new_report(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("preflight", "apply"):
        child = subparsers.add_parser(command)
        child.add_argument("--dsn-env", default="POSTGRES_DSN")
        child.add_argument("--expected-database", required=True)
        child.add_argument("--expected-app-run-events", type=int, default=-1)
        child.add_argument("--minimum-database-bytes", type=int, default=0)
        child.add_argument("--report", type=Path, required=True)
        child.add_argument("--lock-timeout", default="5s")
        child.add_argument("--statement-timeout", default="45min")
        child.add_argument("--idle-timeout", default="60s")
    apply = subparsers.choices["apply"]
    apply.add_argument("--acknowledge", required=True)
    apply.add_argument("--recovery-evidence", type=Path, required=True)
    apply.add_argument("--recovery-evidence-sha256", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    migration_sha = verify_migration_checksum()
    dsn = os.getenv(args.dsn_env, "").strip()
    if not dsn:
        raise MigrationSafetyError(f"{args.dsn_env} is not set")

    recovery: dict[str, Any] | None = None
    sql_path = PREFLIGHT_PATH
    if args.command == "apply":
        if args.expected_app_run_events < 0:
            raise MigrationSafetyError("apply requires --expected-app-run-events from preflight")
        if args.minimum_database_bytes <= 0:
            raise MigrationSafetyError("apply requires a positive --minimum-database-bytes")
        if args.acknowledge != APPLY_ACKNOWLEDGEMENT:
            raise MigrationSafetyError(
                f"--acknowledge must exactly equal {APPLY_ACKNOWLEDGEMENT!r}"
            )
        recovery = validate_recovery_evidence(
            args.recovery_evidence, args.recovery_evidence_sha256
        )
        if recovery["database"] != args.expected_database:
            raise MigrationSafetyError(
                "recovery evidence database does not match --expected-database"
            )
        sql_path = APPLY_PATH

    command = build_psql_command(
        sql_path=sql_path,
        expected_database=args.expected_database,
        expected_app_run_events=args.expected_app_run_events,
        minimum_database_bytes=args.minimum_database_bytes,
        lock_timeout=args.lock_timeout,
        statement_timeout=args.statement_timeout,
        idle_timeout=args.idle_timeout,
    )
    started_at = datetime.now(UTC).isoformat()
    result = run_psql(command, dsn=dsn)
    finished_at = datetime.now(UTC).isoformat()
    report = {
        "schema": REPORT_SCHEMA,
        "action": args.command,
        "status": "passed" if result.returncode == 0 else "failed",
        "expected_database": args.expected_database,
        "migration_path": str(MIGRATION_PATH),
        "migration_sha256": migration_sha,
        "sql_wrapper": str(sql_path),
        "timeouts": {
            "lock": args.lock_timeout,
            "statement": args.statement_timeout,
            "idle_in_transaction": args.idle_timeout,
        },
        "recovery": recovery,
        "started_at": started_at,
        "finished_at": finished_at,
        "psql_returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
    }
    _write_new_report(args.report, report)
    if result.returncode != 0:
        raise MigrationSafetyError(
            f"psql failed with exit code {result.returncode}; transaction was rolled back"
        )
    print(json.dumps({key: report[key] for key in ("status", "action", "migration_sha256")}))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except MigrationSafetyError as exc:
        raise SystemExit(f"tenant migration blocked: {exc}") from exc
