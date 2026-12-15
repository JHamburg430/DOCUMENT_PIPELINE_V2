#!/usr/bin/env python3
"""Execute a checksummed canary restore contract against an isolated target.

The ordinary restore plan is intentionally non-executable.  This module only
executes a separately generated contract bound to that plan, a backup
manifest, and a short-lived disposable-target attestation.  Dry-run is the
default and performs no command, HTTP, ledger, or service mutation.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Protocol
from urllib.parse import urlsplit

try:
    from .canary_backup_manifest import (
        ManifestValidationError,
        _require_mapping,
        _write_new_json,
        canonical_json_bytes,
        payload_sha256,
        validate_backup_manifest,
    )
    from .plan_canary_restore import validate_restore_plan, validate_restore_target
    from .restore_store_adapters import (
        AuthenticatedMinioRestoreAdapter,
        AuthenticatedQdrantSnapshotAdapter,
        RestoreAdapterError,
    )
except ImportError:  # Direct execution from scripts/maintenance.
    from canary_backup_manifest import (  # type: ignore[no-redef]
        ManifestValidationError,
        _require_mapping,
        _write_new_json,
        canonical_json_bytes,
        payload_sha256,
        validate_backup_manifest,
    )
    from plan_canary_restore import validate_restore_plan, validate_restore_target  # type: ignore[no-redef]
    from restore_store_adapters import (  # type: ignore[no-redef]
        AuthenticatedMinioRestoreAdapter,
        AuthenticatedQdrantSnapshotAdapter,
        RestoreAdapterError,
    )


SCHEMA = "manuals_rag_canary_restore_executable_plan_v1"
ATTESTATION_SCHEMA = "manuals_rag_disposable_restore_target_attestation_v1"
LEDGER_SCHEMA = "manuals_rag_restore_operation_ledger_v1"
DEFAULT_SERVICE_PORTS = {5432, 6333, 6379, 9000}


class RehearsalExecutionError(RuntimeError):
    """The rehearsal contract or an operation failed closed."""


class CommandRunner(Protocol):
    def __call__(self, argv: list[str]) -> "CommandResult": ...


class QdrantRestoreAdapter(Protocol):
    def preflight(self) -> None: ...
    def restore(self, operation: dict[str, Any], snapshot_path: Path) -> dict[str, Any]: ...


class MinioRestoreAdapter(Protocol):
    def preflight(self) -> None: ...
    def restore(self, operation: dict[str, Any], source_root: Path) -> dict[str, Any]: ...


class TargetProbe(Protocol):
    def __call__(self) -> dict[str, Any]: ...


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str = ""
    stderr: str = ""


def _parse_utc(value: Any, label: str) -> datetime:
    raw = str(value or "")
    if not raw.endswith("Z"):
        raise ManifestValidationError(f"{label} must be an explicit UTC timestamp ending in Z")
    try:
        parsed = datetime.fromisoformat(raw.removesuffix("Z") + "+00:00")
    except ValueError as exc:
        raise ManifestValidationError(f"{label} is not a valid timestamp") from exc
    return parsed.astimezone(UTC)


def validate_target_attestation(
    value: Any,
    *,
    expected_target: dict[str, Any],
    now: datetime | None = None,
) -> dict[str, Any]:
    attestation = copy.deepcopy(_require_mapping(value, "target attestation"))
    if attestation.get("schema") != ATTESTATION_SCHEMA:
        raise ManifestValidationError("unsupported disposable-target attestation schema")
    recorded = str(attestation.pop("attestation_sha256", "")).lower()
    if len(recorded) != 64 or payload_sha256(attestation) != recorded:
        raise ManifestValidationError("target attestation checksum mismatch")
    target = _require_mapping(attestation.get("target"), "attested target")
    if target != expected_target:
        raise ManifestValidationError("attestation target does not exactly match restore target")
    required_true = (
        "confirmed_disposable",
        "ephemeral",
        "endpoint_bindings_verified",
        "volume_labels_verified",
        "redis_empty",
    )
    for key in required_true:
        if attestation.get(key) is not True:
            raise ManifestValidationError(f"target attestation requires {key}=true")
    if attestation.get("source_network_attached") is not False:
        raise ManifestValidationError("rehearsal target must not be attached to the source network")
    if attestation.get("production_data_present") is not False:
        raise ManifestValidationError("rehearsal target must attest that production data is absent")
    isolation_id = str(attestation.get("isolation_id") or "")
    if len(isolation_id) < 16:
        raise ManifestValidationError("target attestation requires a high-entropy isolation_id")
    issued = _parse_utc(attestation.get("issued_at"), "target attestation issued_at")
    expires = _parse_utc(attestation.get("expires_at"), "target attestation expires_at")
    if expires <= issued:
        raise ManifestValidationError("target attestation expiry must follow issuance")
    if expires - issued > timedelta(hours=1):
        raise ManifestValidationError("target attestation lifetime cannot exceed one hour")
    if now is not None and not (issued <= now.astimezone(UTC) < expires):
        raise ManifestValidationError("target attestation is not currently valid")
    endpoint_ports: list[int] = []
    for role, endpoint in expected_target["endpoints"].items():
        parsed = urlsplit(endpoint)
        if parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ManifestValidationError(f"executable target {role} must be bound to loopback")
        if parsed.port is None or parsed.port in DEFAULT_SERVICE_PORTS:
            raise ManifestValidationError(f"executable target {role} must use an explicit non-default port")
        endpoint_ports.append(parsed.port)
    if len(endpoint_ports) != len(set(endpoint_ports)):
        raise ManifestValidationError("each executable target service must use a distinct loopback port")
    labels = _require_mapping(attestation.get("volume_labels"), "target attestation volume_labels")
    for role, volume in expected_target["volumes"].items():
        role_labels = _require_mapping(labels.get(role), f"volume labels for {role}")
        if role_labels.get("volume") != volume:
            raise ManifestValidationError(f"attested {role} volume does not match target")
        if role_labels.get("manuals_rag.disposable") != "true":
            raise ManifestValidationError(f"attested {role} volume is not labelled disposable")
        if role_labels.get("manuals_rag.isolation_id") != isolation_id:
            raise ManifestValidationError(f"attested {role} volume has the wrong isolation_id")
    attestation["attestation_sha256"] = recorded
    return attestation


def build_executable_plan(manifest: Any, restore_plan: Any, attestation: Any) -> dict[str, Any]:
    manifest = validate_backup_manifest(manifest)
    restore_plan = validate_restore_plan(restore_plan, manifest)
    target = validate_restore_target(
        restore_plan["target"], source_environment=manifest["runtime"]["source_environment"]
    )
    attestation = validate_target_attestation(attestation, expected_target=target, now=datetime.now(UTC))
    operations: list[dict[str, Any]] = []
    for item in restore_plan["command_plan"]:
        operation = copy.deepcopy(item)
        kind = operation.get("kind")
        if kind == "gate":
            operation["executor"] = "target-gate"
        elif kind == "compose-plan":
            # Provisioning is deliberately external.  The executor verifies the
            # attested pre-provisioned target; it never creates/reuses volumes.
            operation["executor"] = "target-gate"
        elif kind == "command-plan":
            argv = operation.get("argv")
            if not isinstance(argv, list) or not argv or not all(isinstance(part, str) and part for part in argv):
                raise ManifestValidationError(f"operation {operation.get('id')} has invalid argv")
            if operation["id"] == "restore-postgres":
                operation["argv"] = [
                    target["endpoints"]["postgres"] if part == "${RESTORE_POSTGRES_DSN}" else part
                    for part in argv
                ]
                database_index = operation["argv"].index("--dbname")
                operation["argv"][database_index:database_index] = ["--username", "postgres"]
                operation.pop("required_env", None)
                operation["executor"] = "command"
            elif operation["id"].startswith("restore-minio-"):
                role = operation["id"].removeprefix("restore-minio-")
                bucket_spec = next(
                    item for item in manifest["stores"]["minio"]["buckets"] if item["role"] == role
                )
                operation.pop("argv", None)
                operation["executor"] = "authenticated-minio"
                operation["bucket"] = bucket_spec["name"]
                operation["objects"] = copy.deepcopy(bucket_spec["objects"])
            else:
                operation["executor"] = "command"
        elif kind == "http-plan":
            role = operation["id"].removeprefix("restore-qdrant-")
            collection = next(
                item for item in manifest["stores"]["qdrant"]["collections"] if item["role"] == role
            )
            operation["executor"] = "authenticated-qdrant-upload"
            operation["collection"] = collection["name"]
            operation.pop("method", None)
            operation.pop("endpoint", None)
            operation.pop("path", None)
        elif kind == "verification-plan":
            operation["executor"] = "reconcile"
            operation["argv"] = [
                "python3",
                operation["script"],
                "--run-id", operation["scope"]["run_id"],
                "--document-id", operation["scope"]["document_id"],
                "--version-id", operation["scope"]["version_id"],
                "--postgres-dsn", target["endpoints"]["postgres"],
                "--qdrant-url", target["endpoints"]["qdrant"],
                "--output", "test_reports/isolated_restore_reconciliation.json",
            ] + (["--require-bm25"] if operation["require_bm25"] else [])
        else:
            raise ManifestValidationError(f"operation {operation.get('id')} has unsupported kind {kind!r}")
        if operation.get("id") == "restore-redis":
            raise ManifestValidationError("Redis restoration is forbidden")
        operations.append(operation)
    executable: dict[str, Any] = {
        "schema": SCHEMA,
        "dry_run_default": True,
        "execution_supported": True,
        "source_manifest_sha256": manifest["manifest_sha256"],
        "source_restore_plan_sha256": restore_plan["plan_sha256"],
        "target_attestation_sha256": attestation["attestation_sha256"],
        "isolation_id": attestation["isolation_id"],
        "restore_plan": restore_plan,
        "target": target,
        "operations": operations,
    }
    executable["executable_plan_sha256"] = payload_sha256(executable)
    return executable


def validate_executable_plan(value: Any, manifest: Any) -> dict[str, Any]:
    candidate = copy.deepcopy(_require_mapping(value, "executable plan"))
    if candidate.get("schema") != SCHEMA or candidate.get("execution_supported") is not True:
        raise ManifestValidationError("a separately generated executable-plan contract is required")
    recorded = str(candidate.pop("executable_plan_sha256", "")).lower()
    if len(recorded) != 64 or payload_sha256(candidate) != recorded:
        raise ManifestValidationError("executable plan checksum mismatch")
    candidate["executable_plan_sha256"] = recorded
    normalized_manifest = validate_backup_manifest(manifest)
    restore_plan = validate_restore_plan(candidate.get("restore_plan"), normalized_manifest)
    if candidate.get("dry_run_default") is not True:
        raise ManifestValidationError("executable plan must default to dry-run")
    if candidate.get("target") != restore_plan["target"]:
        raise ManifestValidationError("executable target does not match the restore plan")
    if len(str(candidate.get("isolation_id") or "")) < 16:
        raise ManifestValidationError("executable plan is missing its isolation identity")
    if len(str(candidate.get("target_attestation_sha256") or "")) != 64:
        raise ManifestValidationError("executable plan is missing its target-attestation checksum")
    if candidate.get("source_manifest_sha256") != normalized_manifest["manifest_sha256"]:
        raise ManifestValidationError("executable plan is not bound to the supplied manifest")
    if candidate.get("source_restore_plan_sha256") != restore_plan["plan_sha256"]:
        raise ManifestValidationError("executable plan is not bound to its restore plan")
    expected_operations = build_executable_plan(
        normalized_manifest,
        restore_plan,
        _attestation_stub_from_plan(candidate),
    )["operations"]
    if candidate.get("operations") != expected_operations:
        raise ManifestValidationError("executable operations were modified")
    return candidate


def _attestation_stub_from_plan(plan: dict[str, Any]) -> dict[str, Any]:
    """Build a checksum-valid structural attestation solely for operation regeneration.

    Runtime execution still requires the original, fresh external attestation
    through a target probe.  This stub cannot authorize execution.
    """
    target = plan["target"]
    isolation_id = plan["isolation_id"]
    issued = datetime.now(UTC).replace(microsecond=0)
    value: dict[str, Any] = {
        "schema": ATTESTATION_SCHEMA,
        "isolation_id": isolation_id,
        "issued_at": issued.isoformat().replace("+00:00", "Z"),
        "expires_at": (issued + timedelta(minutes=30)).isoformat().replace("+00:00", "Z"),
        "target": target,
        "confirmed_disposable": True,
        "ephemeral": True,
        "endpoint_bindings_verified": True,
        "volume_labels_verified": True,
        "redis_empty": True,
        "source_network_attached": False,
        "production_data_present": False,
        "volume_labels": {
            role: {
                "volume": volume,
                "manuals_rag.disposable": "true",
                "manuals_rag.isolation_id": isolation_id,
            }
            for role, volume in target["volumes"].items()
        },
    }
    value["attestation_sha256"] = payload_sha256(value)
    return value


def _iter_manifest_artifacts(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    stores = manifest["stores"]
    artifacts = [stores["postgres"]["dump"], stores["postgres"]["inventory"], manifest["runtime"]["compose_config"]]
    for collection in stores["qdrant"]["collections"]:
        artifacts.extend((collection["snapshot"], collection["inventory"]))
    for bucket in stores["minio"]["buckets"]:
        for obj in bucket["objects"]:
            artifacts.append({**obj, "path": f"minio/{bucket['role']}/{obj['key']}"})
    return artifacts


def verify_backup_artifacts(manifest: dict[str, Any], backup_root: Path) -> None:
    root = backup_root.resolve()
    for artifact in _iter_manifest_artifacts(manifest):
        path = (root / artifact["path"]).resolve()
        if path != root and root not in path.parents:
            raise RehearsalExecutionError(f"artifact escapes backup root: {artifact['path']}")
        try:
            content = path.read_bytes()
        except OSError as exc:
            raise RehearsalExecutionError(f"cannot read backup artifact {artifact['path']}: {exc}") from exc
        if len(content) != artifact["size_bytes"] or hashlib.sha256(content).hexdigest() != artifact["sha256"]:
            raise RehearsalExecutionError(f"backup artifact checksum mismatch: {artifact['path']}")


class ChecksummedLedger:
    def __init__(self, path: Path) -> None:
        if path.exists():
            raise RehearsalExecutionError(f"refusing to reuse operation ledger: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND, 0o600)
        self._sequence = 0
        self._previous = "0" * 64

    def append(self, event: dict[str, Any]) -> str:
        record = {
            "schema": LEDGER_SCHEMA,
            "sequence": self._sequence,
            "previous_sha256": self._previous,
            "event": event,
        }
        digest = payload_sha256(record)
        record["record_sha256"] = digest
        os.write(self._fd, canonical_json_bytes(record) + b"\n")
        os.fsync(self._fd)
        self._sequence += 1
        self._previous = digest
        return digest

    def close(self) -> None:
        os.close(self._fd)


def subprocess_runner(argv: list[str]) -> CommandResult:
    completed = subprocess.run(argv, shell=False, check=False, text=True, capture_output=True)
    return CommandResult(completed.returncode, completed.stdout, completed.stderr)


def _revalidate(
    manifest: dict[str, Any],
    executable_plan: dict[str, Any],
    target_probe: TargetProbe,
    backup_root: Path,
    artifact_verifier: Callable[[dict[str, Any], Path], None],
) -> None:
    validate_backup_manifest(manifest)
    validated = validate_executable_plan(executable_plan, manifest)
    attestation = validate_target_attestation(
        target_probe(), expected_target=validated["target"], now=datetime.now(UTC)
    )
    if attestation["attestation_sha256"] != validated["target_attestation_sha256"]:
        raise RehearsalExecutionError("live target attestation checksum changed")
    artifact_verifier(manifest, backup_root)


def _resolve_command_argv(operation: dict[str, Any], backup_root: Path) -> list[str]:
    root = backup_root.resolve()
    resolved: list[str] = []
    for part in operation["argv"]:
        prefix = "${BACKUP_ROOT}/"
        if part.startswith(prefix):
            path = (root / part.removeprefix(prefix)).resolve()
            if root not in path.parents:
                raise RehearsalExecutionError(f"command path escapes backup root: {part}")
            resolved.append(str(path))
        elif "${" in part:
            raise RehearsalExecutionError(f"unresolved command placeholder in operation {operation['id']}")
        else:
            resolved.append(part)
    return resolved


def _resolve_backup_path(backup_root: Path, relative: str, label: str) -> Path:
    root = backup_root.resolve()
    path = (root / relative).resolve()
    if root not in path.parents:
        raise RehearsalExecutionError(f"{label} escapes backup root: {relative}")
    return path


def execute_rehearsal(
    manifest: Any,
    executable_plan: Any,
    *,
    apply: bool = False,
    accepted_plan_sha256: str | None = None,
    backup_root: Path = Path("."),
    ledger_path: Path | None = None,
    target_probe: TargetProbe | None = None,
    command_runner: CommandRunner = subprocess_runner,
    qdrant_adapter: QdrantRestoreAdapter | None = None,
    minio_adapter: MinioRestoreAdapter | None = None,
    artifact_verifier: Callable[[dict[str, Any], Path], None] = verify_backup_artifacts,
    skip_operation_ids: set[str] | None = None,
) -> dict[str, Any]:
    normalized_manifest = validate_backup_manifest(manifest)
    plan = validate_executable_plan(executable_plan, normalized_manifest)
    if not apply:
        return {
            "status": "dry-run",
            "mutation_attempted": False,
            "executable_plan_sha256": plan["executable_plan_sha256"],
            "operation_ids": [item["id"] for item in plan["operations"]],
        }
    if accepted_plan_sha256 != plan["executable_plan_sha256"]:
        raise RehearsalExecutionError("--apply requires the exact --accepted-plan-sha256")
    if target_probe is None or ledger_path is None:
        raise RehearsalExecutionError("apply requires a fresh target probe and a new operation ledger")
    if any(item["executor"] == "authenticated-qdrant-upload" for item in plan["operations"]):
        if qdrant_adapter is None:
            raise RehearsalExecutionError("apply requires an authenticated Qdrant snapshot adapter")
    if any(item["executor"] == "authenticated-minio" for item in plan["operations"]):
        if minio_adapter is None:
            raise RehearsalExecutionError("apply requires an authenticated MinIO restore adapter")

    # Prove the exact target, every artifact, and both credentialed data-plane
    # connections before PostgreSQL (the first mutating operation) is touched.
    _revalidate(normalized_manifest, plan, target_probe, backup_root, artifact_verifier)
    assert qdrant_adapter is not None
    assert minio_adapter is not None
    qdrant_adapter.preflight()
    minio_adapter.preflight()

    ledger = ChecksummedLedger(ledger_path)
    completed = 0
    skipped = set(skip_operation_ids or set())
    reconciliation_sha256: str | None = None
    try:
        ledger.append(
            {
                "type": "rehearsal_started",
                "executable_plan_sha256": plan["executable_plan_sha256"],
                "restore_plan_sha256": plan["source_restore_plan_sha256"],
                "manifest_sha256": plan["source_manifest_sha256"],
                "isolation_id": plan["isolation_id"],
            }
        )
        for operation in plan["operations"]:
            operation_id = operation["id"]
            if operation_id in skipped:
                ledger.append({"type": "operation_resumed_as_succeeded", "operation_id": operation_id})
                completed += 1
                continue
            ledger.append({"type": "operation_started", "operation_id": operation_id})
            try:
                _revalidate(normalized_manifest, plan, target_probe, backup_root, artifact_verifier)
                executor = operation["executor"]
                if executor == "target-gate":
                    result_summary: dict[str, Any] = {"validated": True}
                elif executor == "command":
                    result = command_runner(_resolve_command_argv(operation, backup_root))
                    if result.returncode != 0:
                        raise RehearsalExecutionError(
                            f"operation {operation_id} exited {result.returncode}: {result.stderr.strip()}"
                        )
                    result_summary = {"returncode": result.returncode}
                elif executor == "authenticated-qdrant-upload":
                    assert qdrant_adapter is not None  # Checked before the first mutation.
                    snapshot = _resolve_backup_path(
                        backup_root, str(operation["snapshot"]), "Qdrant snapshot"
                    )
                    result_summary = qdrant_adapter.restore(operation, snapshot)
                elif executor == "authenticated-minio":
                    assert minio_adapter is not None  # Checked before the first mutation.
                    role = operation_id.removeprefix("restore-minio-")
                    source_root = _resolve_backup_path(backup_root, f"minio/{role}", "MinIO backup")
                    result_summary = minio_adapter.restore(operation, source_root)
                elif executor == "reconcile":
                    result = command_runner(_resolve_command_argv(operation, backup_root))
                    if result.returncode != 0:
                        raise RehearsalExecutionError(f"final reconciliation command exited {result.returncode}")
                    try:
                        report = json.loads(result.stdout)
                    except json.JSONDecodeError as exc:
                        raise RehearsalExecutionError("final reconciliation did not emit a JSON report") from exc
                    if report.get("overall_status") != "pass" or report.get("checks_passed") is not True:
                        raise RehearsalExecutionError("final reconciliation result is not PASS")
                    reconciliation_sha256 = payload_sha256(report)
                    result_summary = {
                        "overall_status": "pass",
                        "checks_passed": True,
                        "reconciliation_sha256": reconciliation_sha256,
                    }
                else:  # pragma: no cover - validated plans cannot reach this branch.
                    raise RehearsalExecutionError(f"unsupported executor: {executor}")
                ledger.append({"type": "operation_succeeded", "operation_id": operation_id, **result_summary})
                completed += 1
            except Exception as exc:
                ledger.append({"type": "operation_failed", "operation_id": operation_id, "error": str(exc)})
                raise
        if reconciliation_sha256 is None:
            raise RehearsalExecutionError("rehearsal completed without a reconciliation artifact")
        ledger.append(
            {
                "type": "rehearsal_succeeded",
                "operations_completed": completed,
                "reconciliation_sha256": reconciliation_sha256,
            }
        )
        return {"status": "pass", "operations_completed": completed, "ledger": str(ledger_path)}
    finally:
        ledger.close()


class FileTargetProbe:
    """Re-read an externally produced target attestation before every operation."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def __call__(self) -> dict[str, Any]:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RehearsalExecutionError(f"cannot re-read target attestation: {exc}") from exc


class SubprocessTargetProbe:
    """Invoke a site-owned live target verifier via argv, never a shell.

    The verifier must inspect the endpoint/container bindings, disposable
    volume labels, source-network isolation, and empty Redis state, then emit
    the same checksummed attestation JSON used to generate the contract.
    """

    def __init__(self, argv: list[str], runner: CommandRunner = subprocess_runner) -> None:
        if not argv or not all(isinstance(part, str) and part for part in argv):
            raise RehearsalExecutionError("target probe command must be a non-empty argv")
        self.argv = list(argv)
        self.runner = runner

    def __call__(self) -> dict[str, Any]:
        result = self.runner(self.argv)
        if result.returncode != 0:
            raise RehearsalExecutionError(
                f"live target probe exited {result.returncode}: {result.stderr.strip()}"
            )
        try:
            return json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise RehearsalExecutionError("live target probe did not emit JSON") from exc


def _load_resume_operations(path: Path, executable_plan_sha256: str, isolation_id: str) -> set[str]:
    """Load only successful operations from a prior failed ledger."""
    try:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, json.JSONDecodeError) as exc:
        raise RehearsalExecutionError(f"cannot read resume ledger: {exc}") from exc
    if not rows or rows[0].get("event", {}).get("type") != "rehearsal_started":
        raise RehearsalExecutionError("resume ledger has no rehearsal_started record")
    started = rows[0]["event"]
    if started.get("executable_plan_sha256") != executable_plan_sha256 or started.get("isolation_id") != isolation_id:
        raise RehearsalExecutionError("resume ledger is bound to a different executable plan or isolation target")
    succeeded = {
        str(row.get("event", {}).get("operation_id"))
        for row in rows
        if row.get("event", {}).get("type") == "operation_succeeded"
    }
    if not succeeded:
        raise RehearsalExecutionError("resume ledger contains no successful operations")
    return succeeded


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--executable-plan", type=Path)
    parser.add_argument("--restore-plan", type=Path)
    parser.add_argument("--target-attestation", type=Path)
    parser.add_argument(
        "--target-probe-command",
        nargs="+",
        help="site-owned live verifier argv; required for apply and invoked before every operation",
    )
    parser.add_argument("--output-executable-plan", type=Path)
    parser.add_argument("--backup-root", type=Path, default=Path("."))
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--resume-succeeded-ledger", type=Path)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--accepted-plan-sha256")
    parser.add_argument(
        "--qdrant-api-key-env",
        default="RESTORE_QDRANT_API_KEY",
        help="name of the environment variable containing the isolated target Qdrant API key",
    )
    parser.add_argument(
        "--minio-access-key-env",
        default="RESTORE_MINIO_ACCESS_KEY",
        help="name of the environment variable containing the isolated target MinIO access key",
    )
    parser.add_argument(
        "--minio-secret-key-env",
        default="RESTORE_MINIO_SECRET_KEY",
        help="name of the environment variable containing the isolated target MinIO secret key",
    )
    args = parser.parse_args(argv)
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        if args.output_executable_plan:
            if not args.restore_plan or not args.target_attestation or args.executable_plan:
                raise ManifestValidationError(
                    "contract generation requires --restore-plan and --target-attestation only"
                )
            restore_plan = json.loads(args.restore_plan.read_text(encoding="utf-8"))
            attestation = json.loads(args.target_attestation.read_text(encoding="utf-8"))
            plan = build_executable_plan(manifest, restore_plan, attestation)
            _write_new_json(args.output_executable_plan, plan)
            print(
                json.dumps(
                    {
                        "output": str(args.output_executable_plan),
                        "executable_plan_sha256": plan["executable_plan_sha256"],
                    },
                    indent=2,
                )
            )
            return 0
        if not args.executable_plan:
            raise ManifestValidationError("--executable-plan is required for validation or execution")
        plan = json.loads(args.executable_plan.read_text(encoding="utf-8"))
        if args.apply and not args.target_probe_command:
            raise ManifestValidationError("--apply requires --target-probe-command for live endpoint/volume checks")
        probe = SubprocessTargetProbe(args.target_probe_command) if args.target_probe_command else None
        resume_operations: set[str] = set()
        if args.resume_succeeded_ledger:
            validated_for_resume = validate_executable_plan(plan, manifest)
            resume_operations = _load_resume_operations(
                args.resume_succeeded_ledger,
                str(validated_for_resume["executable_plan_sha256"]),
                str(validated_for_resume["isolation_id"]),
            )
        qdrant_adapter = None
        minio_adapter = None
        if args.apply:
            validated_plan = validate_executable_plan(plan, manifest)
            target = validated_plan["target"]
            qdrant_adapter = AuthenticatedQdrantSnapshotAdapter(
                endpoint=target["endpoints"]["qdrant"],
                api_key=os.environ.get(args.qdrant_api_key_env, ""),
            )
            minio_adapter = AuthenticatedMinioRestoreAdapter(
                endpoint=target["endpoints"]["minio"],
                access_key=os.environ.get(args.minio_access_key_env, ""),
                secret_key=os.environ.get(args.minio_secret_key_env, ""),
            )
        result = execute_rehearsal(
            manifest,
            plan,
            apply=args.apply,
            accepted_plan_sha256=args.accepted_plan_sha256,
            backup_root=args.backup_root,
            ledger_path=args.ledger,
            target_probe=probe,
            qdrant_adapter=qdrant_adapter,
            minio_adapter=minio_adapter,
            skip_operation_ids=resume_operations,
        )
    except (
        OSError,
        json.JSONDecodeError,
        ManifestValidationError,
        RehearsalExecutionError,
        RestoreAdapterError,
    ) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
