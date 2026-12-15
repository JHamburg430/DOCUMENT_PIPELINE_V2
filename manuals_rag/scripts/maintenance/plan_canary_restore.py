#!/usr/bin/env python3
"""Create a dry-run-only isolated restore plan from a canary backup manifest."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

try:
    from .canary_backup_manifest import (
        ManifestValidationError,
        _require_list,
        _require_mapping,
        _sanitized_endpoint,
        _write_new_json,
        payload_sha256,
        validate_backup_manifest,
    )
except ImportError:  # Direct execution from scripts/maintenance.
    from canary_backup_manifest import (  # type: ignore[no-redef]
        ManifestValidationError,
        _require_list,
        _require_mapping,
        _sanitized_endpoint,
        _write_new_json,
        payload_sha256,
        validate_backup_manifest,
    )


SCHEMA = "manuals_rag_canary_restore_plan_v1"
DISPOSABLE_MARKERS = ("restore", "rehearsal", "drill", "isolated", "disposable", "test")
PRODUCTION_PROJECT_NAMES = {"compose", "manuals-rag", "manuals_rag", "production", "prod"}
PRODUCTION_SERVICE_HOSTS = {"postgres", "qdrant", "minio"}


def _has_disposable_marker(value: str) -> bool:
    normalized = value.lower()
    return any(marker in normalized for marker in DISPOSABLE_MARKERS)


def _endpoint_identity(value: str) -> tuple[str, int | None, str]:
    parsed = urlsplit(value if "://" in value else f"http://{value}")
    return (str(parsed.hostname or "").lower(), parsed.port, parsed.path.rstrip("/"))


def validate_restore_target(value: Any, *, source_environment: dict[str, Any]) -> dict[str, Any]:
    target = copy.deepcopy(_require_mapping(value, "restore target"))
    project = str(target.get("compose_project") or "")
    source_project = str(source_environment.get("compose_project") or "")
    if not project or project == source_project or project.lower() in PRODUCTION_PROJECT_NAMES:
        raise ManifestValidationError("restore Compose project is missing or identifies the source/production project")
    if not _has_disposable_marker(project):
        raise ManifestValidationError("restore Compose project must contain a disposable marker")
    if target.get("confirmed_disposable") is not True:
        raise ManifestValidationError("restore target must explicitly set confirmed_disposable=true")

    source_endpoints = _require_mapping(source_environment.get("endpoints"), "source endpoints")
    raw_endpoints = _require_mapping(target.get("endpoints"), "restore target endpoints")
    endpoints: dict[str, str] = {}
    for role in ("postgres", "qdrant", "minio", "redis"):
        endpoint = _sanitized_endpoint(raw_endpoints.get(role), f"restore {role} endpoint")
        if role in source_endpoints:
            source_endpoint = _sanitized_endpoint(source_endpoints[role], f"source {role} endpoint")
            if endpoint == source_endpoint or _endpoint_identity(endpoint) == _endpoint_identity(source_endpoint):
                raise ManifestValidationError(f"restore {role} endpoint resolves to the source endpoint")
        host, _port, _path = _endpoint_identity(endpoint)
        if host in PRODUCTION_SERVICE_HOSTS:
            raise ManifestValidationError(f"restore {role} endpoint uses a production service hostname: {host}")
        if host not in {"127.0.0.1", "localhost", "::1"} and not _has_disposable_marker(host):
            raise ManifestValidationError(
                f"restore {role} endpoint host must be loopback or contain a disposable marker"
            )
        endpoints[role] = endpoint

    postgres_database = str(target.get("postgres_database") or "")
    if not postgres_database or not _has_disposable_marker(postgres_database):
        raise ManifestValidationError("restore PostgreSQL database must contain a disposable marker")

    raw_volumes = _require_mapping(target.get("volumes"), "restore target volumes")
    if "redis" in raw_volumes:
        raise ManifestValidationError("Redis must not have a restored or persistent backup volume")
    volumes: dict[str, str] = {}
    source_volumes = set(str(item) for item in _require_list(source_environment.get("volumes"), "source volumes"))
    for role in ("postgres", "qdrant", "minio"):
        volume = str(raw_volumes.get(role) or "")
        if not volume or volume in source_volumes:
            raise ManifestValidationError(f"restore {role} volume is missing or reuses a source volume")
        if not _has_disposable_marker(volume):
            raise ManifestValidationError(f"restore {role} volume must contain a disposable marker")
        volumes[role] = volume

    redis = _require_mapping(target.get("redis"), "restore target redis policy")
    if redis.get("restore") is not False or redis.get("initial_state") != "empty":
        raise ManifestValidationError("Redis restore is forbidden; isolated Redis must start empty")
    forbidden = {"snapshot", "snapshot_path", "dump", "artifact", "volume"} & set(redis)
    if forbidden:
        raise ManifestValidationError("restore target includes forbidden Redis persistence fields")
    return {
        "compose_project": project,
        "confirmed_disposable": True,
        "endpoints": endpoints,
        "postgres_database": postgres_database,
        "volumes": volumes,
        "redis": {"restore": False, "initial_state": "empty"},
    }


def build_restore_command_plan(manifest: dict[str, Any], target: dict[str, Any]) -> list[dict[str, Any]]:
    stores = manifest["stores"]
    operations: list[dict[str, Any]] = [
        {
            "id": "refuse-live-targets",
            "kind": "gate",
            "source_compose_project": manifest["runtime"]["source_environment"]["compose_project"],
            "restore_compose_project": target["compose_project"],
            "confirmed_disposable": True,
        },
        {
            "id": "create-empty-targets",
            "kind": "compose-plan",
            "project": target["compose_project"],
            "volumes": target["volumes"],
            "redis": "new empty, non-persistent queue; do not restore or replay jobs",
        },
        {
            "id": "restore-postgres",
            "kind": "command-plan",
            "argv": [
                "pg_restore",
                "--exit-on-error",
                "--single-transaction",
                "--no-owner",
                "--dbname",
                "${RESTORE_POSTGRES_DSN}",
                stores["postgres"]["dump"]["path"],
            ],
            "required_env": ["RESTORE_POSTGRES_DSN"],
            "target_database": target["postgres_database"],
        },
    ]
    for collection in stores["qdrant"]["collections"]:
        operations.append(
            {
                "id": f"restore-qdrant-{collection['role']}",
                "kind": "http-plan",
                "method": "PUT",
                "endpoint": target["endpoints"]["qdrant"],
                "path": f"/collections/{collection['name']}/snapshots/recover?wait=true",
                "snapshot": collection["snapshot"]["path"],
                "expected_snapshot_sha256": collection["snapshot"]["sha256"],
            }
        )
    for bucket in stores["minio"]["buckets"]:
        operations.append(
            {
                "id": f"restore-minio-{bucket['role']}",
                "kind": "command-plan",
                "argv": [
                    "mc",
                    "mirror",
                    "--preserve",
                    f"minio/{bucket['role']}",
                    f"restore/{bucket['name']}",
                ],
                "expected_object_count": len(bucket["objects"]),
                "verification": "exact key, size, and SHA-256 inventory equality",
            }
        )
    operations.extend(
        [
            {
                "id": "verify-empty-redis",
                "kind": "gate",
                "endpoint": target["endpoints"]["redis"],
                "required_queue_depths": {"ingest": 0, "embed": 0},
                "restore": False,
            },
            {
                "id": "reconcile-restored-canary",
                "kind": "verification-plan",
                "script": "scripts/health/reconcile_ingestion_canary.py",
                "scope": manifest["scope"],
                "require_bm25": stores["qdrant"]["bm25_enabled"],
                "expected_manifest_sha256": manifest["manifest_sha256"],
            },
        ]
    )
    return operations


def build_restore_plan(manifest: Any, target: Any) -> dict[str, Any]:
    manifest = validate_backup_manifest(manifest)
    normalized_target = validate_restore_target(
        target,
        source_environment=manifest["runtime"]["source_environment"],
    )
    if manifest["stores"]["redis"] != {
        "included": False,
        "restore": False,
        "initial_state": "empty",
        "reason": "queues are transient and stale jobs must never be replayed",
    }:
        raise ManifestValidationError("backup manifest violates the Redis non-restore policy")
    plan: dict[str, Any] = {
        "schema": SCHEMA,
        "dry_run": True,
        "execution_supported": False,
        "source_manifest_sha256": manifest["manifest_sha256"],
        "scope": manifest["scope"],
        "target": normalized_target,
        "command_plan": build_restore_command_plan(manifest, normalized_target),
    }
    plan["plan_sha256"] = payload_sha256(plan)
    return plan


def validate_restore_plan(plan: Any, manifest: Any) -> dict[str, Any]:
    """Validate a restore plan against its immutable source manifest.

    Restore plans deliberately remain inert.  Code which executes a rehearsal
    must consume a separately generated executable-plan contract rather than
    weakening ``execution_supported`` on this object.
    """
    normalized_manifest = validate_backup_manifest(manifest)
    candidate = copy.deepcopy(_require_mapping(plan, "restore plan"))
    if candidate.get("schema") != SCHEMA:
        raise ManifestValidationError(f"unsupported restore plan schema: {candidate.get('schema')!r}")
    recorded = str(candidate.get("plan_sha256") or "").lower()
    checksum_payload = copy.deepcopy(candidate)
    checksum_payload.pop("plan_sha256", None)
    if len(recorded) != 64 or payload_sha256(checksum_payload) != recorded:
        raise ManifestValidationError("restore plan checksum mismatch")
    if candidate.get("dry_run") is not True or candidate.get("execution_supported") is not False:
        raise ManifestValidationError("restore plan must remain dry-run-only and non-executable")
    if candidate.get("source_manifest_sha256") != normalized_manifest["manifest_sha256"]:
        raise ManifestValidationError("restore plan is not bound to the supplied backup manifest")
    expected = build_restore_plan(normalized_manifest, candidate.get("target"))
    if candidate != expected:
        raise ManifestValidationError("restore plan does not match the manifest and target")
    return candidate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True, help="disposable target JSON")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        target = json.loads(args.target.read_text(encoding="utf-8"))
        plan = build_restore_plan(manifest, target)
        _write_new_json(args.output, plan)
    except (OSError, json.JSONDecodeError, ManifestValidationError) as exc:
        parser.error(str(exc))
    print(json.dumps({"output": str(args.output), "dry_run": True, "plan_sha256": plan["plan_sha256"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
