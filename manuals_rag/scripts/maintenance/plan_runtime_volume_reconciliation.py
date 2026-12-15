#!/usr/bin/env python3
"""Fail-closed, read-only planner for persistent runtime-volume reconciliation.

The planner inspects Docker metadata and verifies operator-captured persistence
evidence. It never starts/stops containers, creates/removes volumes, or copies
data. Its output is an inert, checksum-bound plan for separate review.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
from typing import Any, Callable


REQUEST_SCHEMA = "manuals_rag_runtime_volume_reconciliation_request_v1"
PLAN_SCHEMA = "manuals_rag_runtime_volume_reconciliation_plan_v1"
SERVICE_POLICY = {
    "redis": {"mount_target": "/data", "environment": "MANUALS_REDIS_VOLUME_NAME"},
    "prometheus": {
        "mount_target": "/prometheus",
        "environment": "MANUALS_PROMETHEUS_VOLUME_NAME",
    },
    "grafana": {
        "mount_target": "/var/lib/grafana",
        "environment": "MANUALS_GRAFANA_VOLUME_NAME",
    },
}
QUEUE_NAMES = ("ingest", "embed", "reindex")
ACTIVE_JOB_FIELDS = ("active_ingest_jobs", "active_embed_jobs", "active_reindex_jobs")
_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_OPERATION_ID = re.compile(r"^[a-z0-9][a-z0-9-]{7,79}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_DIGEST_IMAGE = re.compile(r"^[^\s@]+@sha256:[0-9a-f]{64}$")
CommandRunner = Callable[[list[str]], str]


class ReconciliationError(ValueError):
    """The request or observed runtime failed a safety gate."""


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ReconciliationError(f"{label} must be an object")
    return value


def _exact_keys(value: dict[str, Any], expected: set[str], label: str) -> None:
    actual = set(value)
    if actual != expected:
        raise ReconciliationError(
            f"{label} keys must be exactly {sorted(expected)}; got {sorted(actual)}"
        )


def _identifier(value: Any, label: str) -> str:
    result = str(value or "")
    if not _IDENTIFIER.fullmatch(result):
        raise ReconciliationError(f"{label} is not a safe Docker identifier")
    return result


def _parse_utc(value: Any, label: str) -> datetime:
    raw = str(value or "")
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ReconciliationError(f"{label} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise ReconciliationError(f"{label} must include a timezone")
    return parsed.astimezone(UTC)


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _run(command: list[str]) -> str:
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip() or "command failed"
        raise ReconciliationError(f"read-only Docker inspection failed: {detail}")
    return completed.stdout


def _docker_json(runner: CommandRunner, command: list[str], label: str) -> dict[str, Any]:
    try:
        decoded = json.loads(runner(command))
    except json.JSONDecodeError as exc:
        raise ReconciliationError(f"{label} returned invalid JSON") from exc
    if not isinstance(decoded, list) or len(decoded) != 1 or not isinstance(decoded[0], dict):
        raise ReconciliationError(f"{label} must resolve exactly one object")
    return decoded[0]


def _inspect_volume(runner: CommandRunner, docker: str, name: str) -> dict[str, Any]:
    observed = _docker_json(runner, [docker, "volume", "inspect", name], f"volume {name}")
    if observed.get("Name") != name:
        raise ReconciliationError(f"volume identity mismatch for {name}")
    if observed.get("Scope") != "local":
        raise ReconciliationError(f"volume {name} must have local scope")
    driver = str(observed.get("Driver") or "")
    if not driver:
        raise ReconciliationError(f"volume {name} has no driver identity")
    identity = {
        "name": name,
        "driver": driver,
        "scope": "local",
        "labels": observed.get("Labels") or {},
        "options": observed.get("Options") or {},
        "mountpoint": str(observed.get("Mountpoint") or ""),
        "created_at": str(observed.get("CreatedAt") or ""),
    }
    identity["identity_sha256"] = _canonical_sha256(identity)
    return identity


def _inspect_stopped_source_container(
    runner: CommandRunner,
    docker: str,
    container: str,
    source_volume: str | None,
    mount_target: str,
) -> dict[str, Any]:
    observed = _docker_json(
        runner, [docker, "container", "inspect", container], f"container {container}"
    )
    state = _mapping(observed.get("State"), f"container {container} state")
    if state.get("Running") is not False or state.get("Restarting") is True:
        raise ReconciliationError(f"container {container} must be stopped and not restarting")
    matches = [
        mount
        for mount in observed.get("Mounts", [])
        if isinstance(mount, dict) and mount.get("Destination") == mount_target
    ]
    if source_volume is None and matches:
        raise ReconciliationError(
            f"container {container} unexpectedly has a mount at {mount_target}"
        )
    if source_volume is not None and len(matches) != 1:
        raise ReconciliationError(
            f"container {container} must have exactly one mount at {mount_target}"
        )
    if source_volume is not None:
        mount = matches[0]
        if mount.get("Type") != "volume" or mount.get("Name") != source_volume:
            raise ReconciliationError(
                f"container {container} does not mount source volume {source_volume} at {mount_target}"
            )
    result = {
        "name": container,
        "id": str(observed.get("Id") or ""),
        "running": False,
        "restart_policy": _mapping(
            _mapping(observed.get("HostConfig"), f"container {container} host config").get(
                "RestartPolicy"
            ),
            f"container {container} restart policy",
        ).get("Name", ""),
    }
    result["source_mount"] = (
        {"volume": source_volume, "target": mount_target}
        if source_volume is not None
        else None
    )
    return result


def _require_destination_unattached(
    runner: CommandRunner, docker: str, destination: str
) -> None:
    attached = [
        item.strip()
        for item in runner(
            [docker, "container", "ls", "--all", "--quiet", "--filter", f"volume={destination}"]
        ).splitlines()
        if item.strip()
    ]
    if attached:
        raise ReconciliationError(
            f"destination volume {destination} is attached to container(s): {', '.join(attached)}"
        )


def _validate_artifact(value: Any, label: str) -> dict[str, Any]:
    artifact = _mapping(value, label)
    _exact_keys(artifact, {"path", "size_bytes", "sha256"}, label)
    path = Path(str(artifact.get("path") or ""))
    if not path.is_absolute():
        raise ReconciliationError(f"{label} path must be absolute")
    if not path.is_file() or path.is_symlink():
        raise ReconciliationError(f"{label} must be an existing regular, non-symlink file")
    expected_size = artifact.get("size_bytes")
    if not isinstance(expected_size, int) or expected_size <= 0:
        raise ReconciliationError(f"{label} size_bytes must be positive")
    if path.stat().st_size != expected_size:
        raise ReconciliationError(f"{label} size mismatch")
    expected_hash = str(artifact.get("sha256") or "").lower()
    if not _SHA256.fullmatch(expected_hash) or _file_sha256(path) != expected_hash:
        raise ReconciliationError(f"{label} SHA-256 mismatch")
    return {"path": str(path), "size_bytes": expected_size, "sha256": expected_hash}


def _validate_redis_evidence(value: Any) -> dict[str, Any]:
    evidence = _mapping(value, "redis evidence")
    save = _mapping(evidence.get("save"), "redis save evidence")
    required_save = {
        "rdb_last_bgsave_status": "ok",
        "rdb_changes_since_last_save": 0,
    }
    for field, expected in required_save.items():
        if save.get(field) != expected:
            raise ReconciliationError(f"redis save evidence requires {field}={expected!r}")
    if not isinstance(save.get("rdb_last_save_time"), int) or save["rdb_last_save_time"] <= 0:
        raise ReconciliationError("redis save evidence requires a positive rdb_last_save_time")
    if not isinstance(save.get("aof_enabled"), bool):
        raise ReconciliationError("redis save evidence requires boolean aof_enabled")
    required_aof_status = "ok" if save["aof_enabled"] else "not-applicable"
    if save.get("aof_last_write_status") != required_aof_status:
        raise ReconciliationError(
            f"redis save evidence requires aof_last_write_status={required_aof_status!r}"
        )
    data_inventory = _mapping(evidence.get("data_inventory"), "redis data inventory")
    if not isinstance(data_inventory.get("file_count"), int) or data_inventory["file_count"] <= 0:
        raise ReconciliationError("redis data inventory must contain files")
    if not isinstance(data_inventory.get("total_bytes"), int) or data_inventory["total_bytes"] <= 0:
        raise ReconciliationError("redis data inventory must contain bytes")
    data_inventory_hash = str(data_inventory.get("sha256") or "").lower()
    if not _SHA256.fullmatch(data_inventory_hash):
        raise ReconciliationError("redis data inventory SHA-256 is invalid")

    queues = _mapping(evidence.get("queues"), "redis queue evidence")
    _exact_keys(queues, set(QUEUE_NAMES), "redis queue evidence")
    if any(queues[name] != 0 for name in QUEUE_NAMES):
        raise ReconciliationError("all Redis queues must be empty before reconciliation")
    active_jobs = _mapping(evidence.get("active_jobs"), "active job evidence")
    _exact_keys(active_jobs, set(ACTIVE_JOB_FIELDS), "active job evidence")
    if any(active_jobs[field] != 0 for field in ACTIVE_JOB_FIELDS):
        raise ReconciliationError("all active job counts must be zero before reconciliation")

    accounting = _mapping(evidence.get("accounting"), "queue accounting evidence")
    if accounting.get("matched") is not True or accounting.get("outstanding_count") != 0:
        raise ReconciliationError("Redis/Postgres queue accounting must match at zero outstanding jobs")
    redis_hash = str(accounting.get("redis_outstanding_ids_sha256") or "").lower()
    postgres_hash = str(accounting.get("postgres_outstanding_ids_sha256") or "").lower()
    if not _SHA256.fullmatch(redis_hash) or redis_hash != postgres_hash:
        raise ReconciliationError("Redis/Postgres outstanding-job identity hashes must match")
    return {
        "save": {
            **required_save,
            "rdb_last_save_time": save["rdb_last_save_time"],
            "aof_enabled": save["aof_enabled"],
            "aof_last_write_status": required_aof_status,
        },
        "data_inventory": {
            "file_count": data_inventory["file_count"],
            "total_bytes": data_inventory["total_bytes"],
            "sha256": data_inventory_hash,
        },
        "queues": {name: 0 for name in QUEUE_NAMES},
        "active_jobs": {field: 0 for field in ACTIVE_JOB_FIELDS},
        "accounting": {
            "matched": True,
            "outstanding_count": 0,
            "redis_outstanding_ids_sha256": redis_hash,
            "postgres_outstanding_ids_sha256": postgres_hash,
        },
    }


def _validate_preservation(value: Any) -> dict[str, Any]:
    preservation = _mapping(value, "preservation evidence")
    _exact_keys(preservation, {"prometheus", "grafana"}, "preservation evidence")
    normalized: dict[str, Any] = {}
    methods = {
        "prometheus": {"prometheus-tsdb-snapshot", "stopped-prometheus-tsdb-archive"},
        "grafana": {"grafana-database-backup"},
    }
    for service, allowed_methods in methods.items():
        item = _mapping(preservation[service], f"{service} preservation evidence")
        if item.get("method") not in allowed_methods:
            raise ReconciliationError(
                f"{service} preservation method must be one of {sorted(allowed_methods)!r}"
            )
        inventory = _mapping(item.get("source_inventory"), f"{service} source inventory")
        if not isinstance(inventory.get("file_count"), int) or inventory["file_count"] <= 0:
            raise ReconciliationError(f"{service} source inventory must contain files")
        if not isinstance(inventory.get("total_bytes"), int) or inventory["total_bytes"] <= 0:
            raise ReconciliationError(f"{service} source inventory must contain bytes")
        inventory_hash = str(inventory.get("sha256") or "").lower()
        if not _SHA256.fullmatch(inventory_hash):
            raise ReconciliationError(f"{service} source inventory SHA-256 is invalid")
        if item.get("restore_verification_required") is not True:
            raise ReconciliationError(f"{service} must require post-copy restore verification")
        normalized[service] = {
            "method": item["method"],
            "backup_artifact": _validate_artifact(
                item.get("backup_artifact"), f"{service} backup artifact"
            ),
            "source_inventory": {
                "file_count": inventory["file_count"],
                "total_bytes": inventory["total_bytes"],
                "sha256": inventory_hash,
            },
            "restore_verification_required": True,
        }
    return normalized


def build_reconciliation_plan(
    request: Any,
    *,
    runner: CommandRunner = _run,
    now: datetime | None = None,
    max_evidence_age_seconds: int = 900,
    docker_binary: str = "docker",
) -> dict[str, Any]:
    candidate = _mapping(request, "request")
    if candidate.get("schema") != REQUEST_SCHEMA:
        raise ReconciliationError(f"unsupported request schema: {candidate.get('schema')!r}")
    operation_id = str(candidate.get("operation_id") or "")
    if not _OPERATION_ID.fullmatch(operation_id):
        raise ReconciliationError("operation_id must be a lowercase, hyphenated stable identifier")
    compose_project = _identifier(candidate.get("compose_project"), "compose_project")
    captured_at = _parse_utc(candidate.get("captured_at"), "captured_at")
    observed_now = (now or datetime.now(UTC)).astimezone(UTC)
    age = (observed_now - captured_at).total_seconds()
    if age < 0 or age > max_evidence_age_seconds:
        raise ReconciliationError("persistence evidence is future-dated or stale")

    services = _mapping(candidate.get("services"), "services")
    _exact_keys(services, set(SERVICE_POLICY), "services")
    normalized_services: dict[str, Any] = {}
    copy_required = False
    for service, policy in SERVICE_POLICY.items():
        item = _mapping(services[service], f"{service} service")
        container = _identifier(item.get("container"), f"{service} container")
        source_kind = str(item.get("source_kind") or "")
        if source_kind not in {"volume", "container-layer"}:
            raise ReconciliationError(
                f"{service} source_kind must be 'volume' or 'container-layer'"
            )
        if source_kind == "container-layer" and service != "grafana":
            raise ReconciliationError("container-layer recovery is allowed only for Grafana")
        source = (
            _identifier(item.get("source_volume"), f"{service} source volume")
            if source_kind == "volume"
            else None
        )
        if source_kind == "container-layer" and item.get("source_volume") not in {None, ""}:
            raise ReconciliationError("Grafana container-layer source must not claim a volume")
        destination = _identifier(
            item.get("destination_volume"), f"{service} destination volume"
        )
        if item.get("mount_target") != policy["mount_target"]:
            raise ReconciliationError(
                f"{service} mount target must be {policy['mount_target']}"
            )
        source_identity = (
            _inspect_volume(runner, docker_binary, source) if source is not None else None
        )
        destination_identity = (
            source_identity
            if source is not None and source == destination
            else _inspect_volume(runner, docker_binary, destination)
        )
        container_identity = _inspect_stopped_source_container(
            runner, docker_binary, container, source, policy["mount_target"]
        )
        if source is None:
            source_identity = {
                "kind": "container-layer",
                "container_id": container_identity["id"],
                "path": policy["mount_target"],
            }
            source_identity["identity_sha256"] = _canonical_sha256(source_identity)
        if source is None or source != destination:
            copy_required = True
            _require_destination_unattached(runner, docker_binary, destination)
        normalized_services[service] = {
            "container": container_identity,
            "source_volume": source_identity,
            "destination_volume": destination_identity,
            "mount_target": policy["mount_target"],
            "mode": (
                "restore-verified-backup-to-existing-empty"
                if source is None
                else "reuse-existing"
                if source == destination
                else "copy-to-existing-empty"
            ),
            "compose_environment": policy["environment"],
        }

    copy_image = str(candidate.get("copy_image") or "")
    if copy_required and not _DIGEST_IMAGE.fullmatch(copy_image):
        raise ReconciliationError(
            "copy_image must be an immutable name@sha256:<64-hex> reference when copying"
        )
    redis_evidence = _validate_redis_evidence(candidate.get("redis_evidence"))
    preservation = _validate_preservation(candidate.get("preservation_evidence"))

    compose_environment = {
        policy["environment"]: normalized_services[service]["destination_volume"]["name"]
        for service, policy in SERVICE_POLICY.items()
    }
    operations: list[dict[str, Any]] = []
    for service in SERVICE_POLICY:
        item = normalized_services[service]
        source = item["source_volume"].get("name")
        destination = item["destination_volume"]["name"]
        if source == destination:
            operations.append(
                {
                    "service": service,
                    "action": "bind-existing-volume",
                    "volume": source,
                    "environment": item["compose_environment"],
                }
            )
            continue
        if source is None:
            backup = preservation[service]["backup_artifact"]
            operations.append(
                {
                    "service": service,
                    "action": "reviewed-backup-restore-required",
                    "source_container_path": item["source_volume"],
                    "source_backup": backup,
                    "destination_volume": destination,
                    "mount_target": item["mount_target"],
                    "argv": [
                        docker_binary,
                        "run",
                        "--rm",
                        "--network=none",
                        "--read-only",
                        "--cap-drop=ALL",
                        "--security-opt=no-new-privileges:true",
                        "--mount",
                        f"type=bind,src={backup['path']},dst=/backup/source,readonly",
                        "--mount",
                        f"type=volume,src={destination},dst=/destination",
                        copy_image,
                        "--restore-backup=/backup/source",
                        "--destination=/destination",
                        "--require-empty-destination",
                        "--preserve-ownership",
                    ],
                    "post_copy_verification": {
                        "require_exact_inventory_sha256": preservation[service][
                            "source_inventory"
                        ]["sha256"],
                        "require_service_specific_restore_check": True,
                    },
                }
            )
            continue
        operations.append(
            {
                "service": service,
                "action": "reviewed-copy-required",
                "source_volume": source,
                "destination_volume": destination,
                "mount_target": item["mount_target"],
                "argv": [
                    docker_binary,
                    "run",
                    "--rm",
                    "--network=none",
                    "--read-only",
                    "--cap-drop=ALL",
                    "--security-opt=no-new-privileges:true",
                    "--mount",
                    f"type=volume,src={source},dst=/source,readonly",
                    "--mount",
                    f"type=volume,src={destination},dst=/destination",
                    copy_image,
                    "--source=/source",
                    "--destination=/destination",
                    "--require-empty-destination",
                    "--preserve-ownership",
                ],
                "post_copy_verification": {
                    "require_exact_inventory_sha256": (
                        redis_evidence["data_inventory"]["sha256"]
                        if service == "redis"
                        else preservation[service]["source_inventory"]["sha256"]
                    ),
                    "require_service_specific_restore_check": service in preservation,
                },
            }
        )

    plan: dict[str, Any] = {
        "schema": PLAN_SCHEMA,
        "operation_id": operation_id,
        "compose_project": compose_project,
        "generated_at": observed_now.isoformat().replace("+00:00", "Z"),
        "evidence_captured_at": captured_at.isoformat().replace("+00:00", "Z"),
        "dry_run": True,
        "execution_supported": False,
        "prohibited_automatic_actions": [
            "container-start",
            "container-stop",
            "compose-down",
            "volume-create",
            "volume-remove",
            "volume-prune",
            "service-recreate",
            "data-copy",
        ],
        "compose_environment": compose_environment,
        "services": normalized_services,
        "redis_evidence": redis_evidence,
        "preservation_evidence": preservation,
        "operations": operations,
        "operator_next_gate": (
            "review plan checksum, independently re-run this preflight immediately before any "
            "separately authorized copy or Compose change"
        ),
    }
    plan["plan_sha256"] = _canonical_sha256(plan)
    return plan


def _write_new_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--docker-binary", default="docker")
    parser.add_argument("--max-evidence-age-seconds", type=int, default=900)
    args = parser.parse_args(argv)
    try:
        request = json.loads(args.request.read_text(encoding="utf-8"))
        plan = build_reconciliation_plan(
            request,
            max_evidence_age_seconds=args.max_evidence_age_seconds,
            docker_binary=args.docker_binary,
        )
        _write_new_json(args.output, plan)
    except (OSError, json.JSONDecodeError, ReconciliationError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {
                "output": str(args.output),
                "dry_run": True,
                "execution_supported": False,
                "plan_sha256": plan["plan_sha256"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
