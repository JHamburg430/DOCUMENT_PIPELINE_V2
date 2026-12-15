#!/usr/bin/env python3
"""Provision, attest, probe, and explicitly remove an isolated restore target.

Provisioning is opt-in.  The provision command refuses to reuse any Compose
project or named volume, starts only digest-pinned images, and writes an
attestation only after checking the live containers, loopback bindings,
network, volume labels, PostgreSQL readiness, Qdrant/MinIO readiness, and an
empty non-persistent Redis.  Probe re-runs those checks and emits the original
checksummed attestation, which is the contract consumed by
``execute_canary_restore_rehearsal.py``.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import secrets
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit

try:
    from .canary_backup_manifest import (
        ManifestValidationError,
        _write_new_json,
        payload_sha256,
        validate_backup_manifest,
    )
    from .execute_canary_restore_rehearsal import (
        ATTESTATION_SCHEMA,
        CommandResult,
        RehearsalExecutionError,
        subprocess_runner,
        validate_target_attestation,
    )
    from .plan_canary_restore import validate_restore_target
except ImportError:  # Direct execution from scripts/maintenance.
    from canary_backup_manifest import (  # type: ignore[no-redef]
        ManifestValidationError,
        _write_new_json,
        payload_sha256,
        validate_backup_manifest,
    )
    from execute_canary_restore_rehearsal import (  # type: ignore[no-redef]
        ATTESTATION_SCHEMA,
        CommandResult,
        RehearsalExecutionError,
        subprocess_runner,
        validate_target_attestation,
    )
    from plan_canary_restore import validate_restore_target  # type: ignore[no-redef]


DEFAULT_COMPOSE_FILE = Path(__file__).with_name("isolated_restore_target.compose.yaml")
DEFAULT_SERVICE_PORTS = {5432, 6333, 6379, 9000}
SERVICE_ROLES = ("postgres", "qdrant", "minio", "redis")
PERSISTENT_ROLES = ("postgres", "qdrant", "minio")
CONTAINER_PORTS = {"postgres": 5432, "qdrant": 6333, "minio": 9000, "redis": 6379}
SHA256_IMAGE_RE = re.compile(r"^.+@sha256:[0-9a-f]{64}$")


class Runner(Protocol):
    def __call__(self, argv: list[str]) -> CommandResult: ...


class EndpointChecker(Protocol):
    def __call__(self, role: str, endpoint: str, qdrant_api_key: str) -> None: ...


def _utc_z(value: datetime) -> str:
    return value.astimezone(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _require_isolation_id(value: str) -> str:
    isolation_id = value.strip()
    if len(isolation_id) < 16 or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]+", isolation_id):
        raise ManifestValidationError("isolation_id must be at least 16 safe characters")
    return isolation_id


def _validate_ports(ports: dict[str, int]) -> dict[str, int]:
    if set(ports) != set(SERVICE_ROLES):
        raise ManifestValidationError("ports must specify postgres, qdrant, minio, and redis")
    normalized = {role: int(ports[role]) for role in SERVICE_ROLES}
    if any(port < 1024 or port > 65535 for port in normalized.values()):
        raise ManifestValidationError("restore ports must be unprivileged valid TCP ports")
    if any(port in DEFAULT_SERVICE_PORTS for port in normalized.values()):
        raise ManifestValidationError("restore ports must be non-default")
    if len(set(normalized.values())) != len(normalized):
        raise ManifestValidationError("restore ports must be distinct")
    return normalized


def build_target(manifest: Any, isolation_id: str, ports: dict[str, int]) -> dict[str, Any]:
    normalized_manifest = validate_backup_manifest(manifest)
    isolation_id = _require_isolation_id(isolation_id)
    ports = _validate_ports(ports)
    token = hashlib.sha256(isolation_id.encode("utf-8")).hexdigest()[:16]
    project = f"manuals-rag-isolated-restore-{token}"
    target = {
        "compose_project": project,
        "confirmed_disposable": True,
        "endpoints": {
            "postgres": f"postgresql://127.0.0.1:{ports['postgres']}/manuals_rag_restore_{token}",
            "qdrant": f"http://127.0.0.1:{ports['qdrant']}",
            "minio": f"http://127.0.0.1:{ports['minio']}",
            "redis": f"redis://127.0.0.1:{ports['redis']}",
        },
        "postgres_database": f"manuals_rag_restore_{token}",
        "volumes": {
            role: f"{project}-{role}-disposable" for role in PERSISTENT_ROLES
        },
        "redis": {"restore": False, "initial_state": "empty"},
    }
    return validate_restore_target(
        target, source_environment=normalized_manifest["runtime"]["source_environment"]
    )


def _pinned_images(manifest: dict[str, Any], redis_image: str) -> dict[str, str]:
    images: dict[str, str] = {}
    for item in manifest["runtime"]["images"]:
        service = str(item["service"])
        if service not in PERSISTENT_ROLES:
            continue
        reference = str(item["reference"]).split("@", 1)[0]
        digest = str(item["digest"])
        value = f"{reference}@{digest}"
        if not SHA256_IMAGE_RE.fullmatch(value):
            raise ManifestValidationError(f"{service} image is not bound to a sha256 digest")
        images[service] = value
    if set(images) != set(PERSISTENT_ROLES):
        raise ManifestValidationError("manifest must pin postgres, qdrant, and minio images")
    if not SHA256_IMAGE_RE.fullmatch(redis_image):
        raise ManifestValidationError("Redis image must be explicitly pinned with @sha256:<64 hex>")
    images["redis"] = redis_image
    return images


def _environment_values(
    manifest: dict[str, Any], target: dict[str, Any], isolation_id: str, redis_image: str
) -> dict[str, str]:
    images = _pinned_images(manifest, redis_image)
    minio_password = secrets.token_urlsafe(48)
    qdrant_api_key = secrets.token_urlsafe(48)
    values = {
        "RESTORE_PROJECT": target["compose_project"],
        "RESTORE_ISOLATION_ID": isolation_id,
        "RESTORE_NETWORK": f"{target['compose_project']}-network",
        "RESTORE_POSTGRES_IMAGE": images["postgres"],
        "RESTORE_QDRANT_IMAGE": images["qdrant"],
        "RESTORE_MINIO_IMAGE": images["minio"],
        "RESTORE_REDIS_IMAGE": images["redis"],
        "RESTORE_POSTGRES_PORT": str(urlsplit(target["endpoints"]["postgres"]).port),
        "RESTORE_QDRANT_PORT": str(urlsplit(target["endpoints"]["qdrant"]).port),
        "RESTORE_MINIO_PORT": str(urlsplit(target["endpoints"]["minio"]).port),
        "RESTORE_REDIS_PORT": str(urlsplit(target["endpoints"]["redis"]).port),
        "RESTORE_POSTGRES_DB": target["postgres_database"],
        "RESTORE_POSTGRES_VOLUME": target["volumes"]["postgres"],
        "RESTORE_QDRANT_VOLUME": target["volumes"]["qdrant"],
        "RESTORE_MINIO_VOLUME": target["volumes"]["minio"],
        "RESTORE_MINIO_ROOT_USER": "restoreadmin",
        "RESTORE_MINIO_ROOT_PASSWORD": minio_password,
        "RESTORE_QDRANT_API_KEY": qdrant_api_key,
    }
    if any("\n" in value or "\r" in value for value in values.values()):
        raise ManifestValidationError("generated environment contains a newline")
    return values


def _env_text(values: dict[str, str]) -> str:
    return "".join(f"{key}={value}\n" for key, value in sorted(values.items()))


def _read_qdrant_api_key(env_path: Path) -> str:
    try:
        mode = env_path.stat().st_mode & 0o777
        text = env_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RehearsalExecutionError(f"cannot read protected provisioning environment: {exc}") from exc
    if mode & 0o077:
        raise RehearsalExecutionError("protected provisioning environment must not be group/world accessible")
    matches = [
        line.removeprefix("RESTORE_QDRANT_API_KEY=")
        for line in text.splitlines()
        if line.startswith("RESTORE_QDRANT_API_KEY=")
    ]
    if len(matches) != 1 or len(matches[0]) < 32 or not re.fullmatch(r"[A-Za-z0-9_-]+", matches[0]):
        raise RehearsalExecutionError("protected provisioning environment has no valid Qdrant API key")
    return matches[0]


def _run_ok(runner: Runner, argv: list[str], label: str) -> CommandResult:
    result = runner(argv)
    if result.returncode != 0:
        raise RehearsalExecutionError(f"{label} failed ({result.returncode}): {result.stderr.strip()}")
    return result


def _json_output(result: CommandResult, label: str) -> Any:
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RehearsalExecutionError(f"{label} did not emit JSON") from exc


def _ensure_resources_absent(runner: Runner, target: dict[str, Any]) -> None:
    project = target["compose_project"]
    result = _run_ok(
        runner,
        ["docker", "ps", "--all", "--filter", f"label=com.docker.compose.project={project}", "--format", "{{.ID}}"],
        "Compose project collision check",
    )
    if result.stdout.strip():
        raise RehearsalExecutionError("refusing to reuse an existing Compose project")
    network = f"{project}-network"
    result = runner(["docker", "network", "inspect", network])
    if result.returncode == 0:
        raise RehearsalExecutionError(f"refusing to reuse existing network: {network}")
    if result.returncode not in {1}:
        raise RehearsalExecutionError(f"cannot prove network is absent: {network}")
    for volume in target["volumes"].values():
        result = runner(["docker", "volume", "inspect", volume])
        if result.returncode == 0:
            raise RehearsalExecutionError(f"refusing to reuse existing volume: {volume}")
        if result.returncode not in {1}:
            raise RehearsalExecutionError(f"cannot prove volume is absent: {volume}")


def default_endpoint_checker(role: str, endpoint: str, qdrant_api_key: str) -> None:
    paths = {
        "qdrant": "/readyz",
        "qdrant-empty": "/collections",
        "minio": "/minio/health/live",
    }
    if role not in paths:
        return
    if role.startswith("qdrant"):
        if len(qdrant_api_key) < 32:
            raise RehearsalExecutionError("Qdrant readiness requires a valid rehearsal API key")
        unauthenticated = urllib.request.Request(
            endpoint.rstrip("/") + "/collections", method="GET"
        )
        deadline = time.monotonic() + 30.0
        while True:
            try:
                with urllib.request.urlopen(unauthenticated, timeout=5):  # noqa: S310 - validated loopback.
                    raise RehearsalExecutionError(
                        "Qdrant target accepted an unauthenticated collections request"
                    )
            except urllib.error.HTTPError as exc:
                if exc.code not in {401, 403}:
                    raise RehearsalExecutionError(
                        f"Qdrant authentication enforcement probe returned HTTP {exc.code}"
                    ) from exc
                break
            except OSError as exc:
                if time.monotonic() >= deadline:
                    raise RehearsalExecutionError(
                        f"Qdrant authentication enforcement probe failed: {exc}"
                    ) from exc
                time.sleep(0.5)
    headers = {"api-key": qdrant_api_key} if role.startswith("qdrant") else {}
    request = urllib.request.Request(
        endpoint.rstrip("/") + paths[role], headers=headers, method="GET"
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as response:  # noqa: S310 - validated loopback.
            if not 200 <= int(response.status) < 300:
                raise RehearsalExecutionError(f"{role} readiness returned HTTP {response.status}")
            body = response.read()
            if role == "qdrant-empty":
                try:
                    collections = json.loads(body).get("result", {}).get("collections")
                except (json.JSONDecodeError, AttributeError) as exc:
                    raise RehearsalExecutionError("Qdrant collection inventory is invalid") from exc
                if collections != []:
                    raise RehearsalExecutionError("fresh Qdrant target is not empty")
    except OSError as exc:
        raise RehearsalExecutionError(f"{role} readiness failed: {exc}") from exc


def _inspect_live(
    manifest: dict[str, Any],
    target: dict[str, Any],
    isolation_id: str,
    *,
    runner: Runner,
    endpoint_checker: EndpointChecker,
    qdrant_api_key: str,
    require_empty_persistent_stores: bool = False,
) -> dict[str, Any]:
    if len(qdrant_api_key) < 32:
        raise RehearsalExecutionError("live target inspection requires a valid Qdrant API key")
    source_volumes = set(manifest["runtime"]["source_environment"]["volumes"])
    project = target["compose_project"]
    ids_result = _run_ok(
        runner,
        ["docker", "ps", "--filter", f"label=com.docker.compose.project={project}", "--format", "{{.ID}}"],
        "running container discovery",
    )
    container_ids = [line.strip() for line in ids_result.stdout.splitlines() if line.strip()]
    if len(container_ids) != len(SERVICE_ROLES) or len(set(container_ids)) != len(container_ids):
        raise RehearsalExecutionError("isolated target must have exactly four distinct running containers")
    inspections = _json_output(
        _run_ok(runner, ["docker", "inspect", *container_ids], "container inspection"),
        "container inspection",
    )
    if not isinstance(inspections, list) or len(inspections) != len(SERVICE_ROLES):
        raise RehearsalExecutionError("container inspection result is incomplete")
    by_role: dict[str, dict[str, Any]] = {}
    network_ids: dict[str, str] = {}
    for item in inspections:
        labels = item.get("Config", {}).get("Labels") or {}
        role = labels.get("com.docker.compose.service")
        if role not in SERVICE_ROLES or role in by_role:
            raise RehearsalExecutionError("container service labels are missing, duplicate, or unexpected")
        if labels.get("com.docker.compose.project") != project:
            raise RehearsalExecutionError(f"{role} has the wrong Compose project label")
        if labels.get("manuals_rag.disposable") != "true" or labels.get("manuals_rag.isolation_id") != isolation_id:
            raise RehearsalExecutionError(f"{role} disposable identity labels do not match")
        config = item.get("Config", {}) or {}
        command_parts = [
            str(part)
            for part in [*(config.get("Entrypoint") or []), *(config.get("Cmd") or [])]
        ]
        if any(secrets.compare_digest(part, qdrant_api_key) for part in command_parts):
            raise RehearsalExecutionError("Qdrant API key must not appear in container argv")
        if role == "qdrant":
            qdrant_key_entries = [
                str(value).removeprefix("QDRANT__SERVICE__API_KEY=")
                for value in (config.get("Env") or [])
                if str(value).startswith("QDRANT__SERVICE__API_KEY=")
            ]
            if len(qdrant_key_entries) != 1 or not secrets.compare_digest(
                qdrant_key_entries[0], qdrant_api_key
            ):
                raise RehearsalExecutionError(
                    "Qdrant container does not enforce the protected rehearsal API key"
                )
        state = item.get("State") or {}
        health = state.get("Health")
        if state.get("Running") is not True or (health and health.get("Status") != "healthy"):
            raise RehearsalExecutionError(f"{role} is not running and healthy")
        networks = item.get("NetworkSettings", {}).get("Networks") or {}
        if len(networks) != 1:
            raise RehearsalExecutionError(f"{role} is not attached to exactly one isolated network")
        network_name, network_value = next(iter(networks.items()))
        network_ids[network_name] = str(network_value.get("NetworkID") or "")
        expected_port = urlsplit(target["endpoints"][role]).port
        # Docker Engine may report the effective published ports in
        # HostConfig.PortBindings while NetworkSettings.Ports still contains a
        # null entry until a later network refresh.  Verify both views without
        # treating the null NetworkSettings representation as an unbound port.
        network_ports = item.get("NetworkSettings", {}).get("Ports") or {}
        host_bindings = item.get("HostConfig", {}).get("PortBindings") or {}
        effective_ports = (
            network_ports
            if any(value for value in network_ports.values())
            else host_bindings
        )
        binding = network_ports.get(f"{CONTAINER_PORTS[role]}/tcp")
        if binding is None:
            binding = host_bindings.get(f"{CONTAINER_PORTS[role]}/tcp")
        published = [value for value in effective_ports.values() if value]
        if binding != [{"HostIp": "127.0.0.1", "HostPort": str(expected_port)}] or len(published) != 1:
            raise RehearsalExecutionError(f"{role} is not exclusively bound to the expected loopback port")
        mounts = item.get("Mounts") or []
        named_mounts = [mount for mount in mounts if mount.get("Type") == "volume"]
        if role == "redis":
            if named_mounts:
                raise RehearsalExecutionError("Redis must not have a persistent volume")
            cmd = [str(part) for part in (item.get("Config", {}).get("Cmd") or [])]
            if "--appendonly" not in cmd or "no" not in cmd or "--save" not in cmd:
                raise RehearsalExecutionError("Redis persistence-disable command cannot be proven")
        else:
            expected_volume = target["volumes"][role]
            if len(named_mounts) != 1 or named_mounts[0].get("Name") != expected_volume:
                raise RehearsalExecutionError(f"{role} is not mounted from its exact disposable volume")
            if named_mounts[0].get("Name") in source_volumes:
                raise RehearsalExecutionError(f"{role} mounts a source volume")
        by_role[role] = item
    if set(by_role) != set(SERVICE_ROLES) or len(network_ids) != 1 or not next(iter(network_ids.values())):
        raise RehearsalExecutionError("isolated network identity is inconsistent")
    network_name, network_id = next(iter(network_ids.items()))
    network_info = _json_output(
        _run_ok(runner, ["docker", "network", "inspect", network_name], "network inspection"),
        "network inspection",
    )
    if not isinstance(network_info, list) or len(network_info) != 1:
        raise RehearsalExecutionError("network inspection result is incomplete")
    network_labels = network_info[0].get("Labels") or {}
    if (
        str(network_info[0].get("Id") or "") != network_id
        or network_labels.get("manuals_rag.disposable") != "true"
        or network_labels.get("manuals_rag.isolation_id") != isolation_id
        or network_labels.get("com.docker.compose.project") != project
    ):
        raise RehearsalExecutionError("network identity or disposable labels do not match")
    volume_labels: dict[str, dict[str, str]] = {}
    for role, volume in target["volumes"].items():
        info = _json_output(
            _run_ok(runner, ["docker", "volume", "inspect", volume], f"{role} volume inspection"),
            f"{role} volume inspection",
        )
        if not isinstance(info, list) or len(info) != 1 or info[0].get("Name") != volume:
            raise RehearsalExecutionError(f"{role} volume identity does not match")
        labels = info[0].get("Labels") or {}
        if (
            labels.get("manuals_rag.disposable") != "true"
            or labels.get("manuals_rag.isolation_id") != isolation_id
            or labels.get("com.docker.compose.project") != project
        ):
            raise RehearsalExecutionError(f"{role} volume labels do not match")
        volume_labels[role] = {
            "volume": volume,
            "manuals_rag.disposable": "true",
            "manuals_rag.isolation_id": isolation_id,
        }
    postgres_id = str(by_role["postgres"]["Id"])
    redis_id = str(by_role["redis"]["Id"])
    _run_ok(
        runner,
        ["docker", "exec", postgres_id, "pg_isready", "-U", "postgres", "-d", target["postgres_database"]],
        "PostgreSQL readiness",
    )
    redis_result = _run_ok(
        runner, ["docker", "exec", redis_id, "redis-cli", "DBSIZE"], "Redis emptiness check"
    )
    if redis_result.stdout.strip() != "0":
        raise RehearsalExecutionError("Redis is not empty")
    endpoint_checker("qdrant", target["endpoints"]["qdrant"], qdrant_api_key)
    endpoint_checker("minio", target["endpoints"]["minio"], qdrant_api_key)
    if require_empty_persistent_stores:
        postgres_empty = _run_ok(
            runner,
            [
                "docker", "exec", postgres_id, "psql", "-U", "postgres", "-d",
                target["postgres_database"], "-Atqc",
                "SELECT count(*) FROM pg_catalog.pg_tables WHERE schemaname NOT IN ('pg_catalog','information_schema')",
            ],
            "fresh PostgreSQL emptiness check",
        )
        if postgres_empty.stdout.strip() != "0":
            raise RehearsalExecutionError("fresh PostgreSQL target contains user tables")
        endpoint_checker("qdrant-empty", target["endpoints"]["qdrant"], qdrant_api_key)
        minio_empty = _run_ok(
            runner,
            ["docker", "exec", str(by_role["minio"]["Id"]), "ls", "-A", "/data"],
            "fresh MinIO emptiness check",
        )
        unexpected = [line for line in minio_empty.stdout.splitlines() if line.strip() != ".minio.sys"]
        if unexpected:
            raise RehearsalExecutionError("fresh MinIO target contains user buckets")
    return {
        "container_ids": {role: str(by_role[role]["Id"]) for role in SERVICE_ROLES},
        "network": {"name": network_name, "id": network_id},
        "volume_labels": volume_labels,
    }


def build_live_attestation(
    manifest: Any,
    target: Any,
    isolation_id: str,
    *,
    runner: Runner = subprocess_runner,
    endpoint_checker: EndpointChecker = default_endpoint_checker,
    qdrant_api_key: str,
    now: datetime | None = None,
    fresh_resources_verified: bool = False,
    provisioning_assets: dict[str, str] | None = None,
) -> dict[str, Any]:
    normalized_manifest = validate_backup_manifest(manifest)
    isolation_id = _require_isolation_id(isolation_id)
    normalized_target = validate_restore_target(
        target, source_environment=normalized_manifest["runtime"]["source_environment"]
    )
    if fresh_resources_verified is not True:
        raise RehearsalExecutionError(
            "initial attestation requires provisioner proof that all resources were freshly created"
        )
    if (
        not isinstance(provisioning_assets, dict)
        or set(provisioning_assets) != {"compose_sha256", "env_sha256"}
        or any(not re.fullmatch(r"[0-9a-f]{64}", value) for value in provisioning_assets.values())
    ):
        raise RehearsalExecutionError("initial attestation requires exact provisioning asset checksums")
    identity = _inspect_live(
        normalized_manifest,
        normalized_target,
        isolation_id,
        runner=runner,
        endpoint_checker=endpoint_checker,
        qdrant_api_key=qdrant_api_key,
        require_empty_persistent_stores=True,
    )
    issued = (now or datetime.now(UTC)).astimezone(UTC).replace(microsecond=0)
    attestation: dict[str, Any] = {
        "schema": ATTESTATION_SCHEMA,
        "isolation_id": isolation_id,
        "issued_at": _utc_z(issued),
        "expires_at": _utc_z(issued + timedelta(minutes=30)),
        "target": normalized_target,
        "confirmed_disposable": True,
        "ephemeral": True,
        "endpoint_bindings_verified": True,
        "volume_labels_verified": True,
        "redis_empty": True,
        "source_network_attached": False,
        "production_data_present": False,
        "fresh_resources_verified": True,
        "qdrant_authentication_verified": True,
        "provisioning_assets": dict(provisioning_assets),
        "live_identity": {
            "container_ids": identity["container_ids"],
            "network": identity["network"],
        },
        "volume_labels": identity["volume_labels"],
    }
    attestation["attestation_sha256"] = payload_sha256(attestation)
    return validate_target_attestation(attestation, expected_target=normalized_target, now=issued)


def probe_reference_attestation(
    manifest: Any,
    reference: Any,
    *,
    runner: Runner = subprocess_runner,
    endpoint_checker: EndpointChecker = default_endpoint_checker,
    qdrant_api_key: str,
    require_current: bool = True,
) -> dict[str, Any]:
    normalized_manifest = validate_backup_manifest(manifest)
    target = copy.deepcopy(reference.get("target") if isinstance(reference, dict) else None)
    normalized_target = validate_restore_target(
        target, source_environment=normalized_manifest["runtime"]["source_environment"]
    )
    validated = validate_target_attestation(
        reference, expected_target=normalized_target, now=datetime.now(UTC) if require_current else None
    )
    if validated.get("fresh_resources_verified") is not True:
        raise RehearsalExecutionError("reference attestation lacks fresh-resource proof")
    if validated.get("qdrant_authentication_verified") is not True:
        raise RehearsalExecutionError("reference attestation lacks Qdrant authentication proof")
    assets = validated.get("provisioning_assets")
    if (
        not isinstance(assets, dict)
        or set(assets) != {"compose_sha256", "env_sha256"}
        or any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value) for value in assets.values())
    ):
        raise RehearsalExecutionError("reference attestation lacks provisioning asset checksums")
    identity = _inspect_live(
        normalized_manifest,
        normalized_target,
        validated["isolation_id"],
        runner=runner,
        endpoint_checker=endpoint_checker,
        qdrant_api_key=qdrant_api_key,
    )
    expected_identity = {
        "container_ids": identity["container_ids"],
        "network": identity["network"],
    }
    if validated.get("live_identity") != expected_identity:
        raise RehearsalExecutionError("live target identity changed since attestation")
    if validated.get("volume_labels") != identity["volume_labels"]:
        raise RehearsalExecutionError("live volume identity changed since attestation")
    return validated


def _compose_argv(state_dir: Path, target: dict[str, Any], compose_file: Path) -> list[str]:
    return [
        "docker", "compose", "--project-name", target["compose_project"], "--file", str(compose_file),
        "--env-file", str(state_dir / "target.env"),
    ]


def _state_asset_hashes(state_dir: Path) -> dict[str, str]:
    try:
        return {
            "compose_sha256": hashlib.sha256((state_dir / "compose.yaml").read_bytes()).hexdigest(),
            "env_sha256": hashlib.sha256((state_dir / "target.env").read_bytes()).hexdigest(),
        }
    except OSError as exc:
        raise RehearsalExecutionError(f"cannot verify provisioning state assets: {exc}") from exc


def _verify_state_assets(reference: dict[str, Any], state_dir: Path) -> None:
    if reference.get("provisioning_assets") != _state_asset_hashes(state_dir):
        raise RehearsalExecutionError("provisioning state assets changed since attestation")


def provision(
    manifest: Any,
    isolation_id: str,
    ports: dict[str, int],
    redis_image: str,
    state_dir: Path,
    *,
    compose_file: Path = DEFAULT_COMPOSE_FILE,
    runner: Runner = subprocess_runner,
    endpoint_checker: EndpointChecker = default_endpoint_checker,
) -> dict[str, Any]:
    if not state_dir.is_absolute():
        raise RehearsalExecutionError("state directory must be an absolute path")
    normalized_manifest = validate_backup_manifest(manifest)
    target = build_target(normalized_manifest, isolation_id, ports)
    if not compose_file.is_file():
        raise RehearsalExecutionError(f"isolated Compose template is missing: {compose_file}")
    _ensure_resources_absent(runner, target)
    try:
        state_dir.mkdir(mode=0o700, parents=False, exist_ok=False)
    except OSError as exc:
        raise RehearsalExecutionError(f"refusing to reuse or create state directory {state_dir}: {exc}") from exc
    _write_new_json(state_dir / "target.json", target)
    environment_values = _environment_values(
        normalized_manifest, target, isolation_id, redis_image
    )
    qdrant_api_key = environment_values["RESTORE_QDRANT_API_KEY"]
    env_path = state_dir / "target.env"
    fd = os.open(env_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, _env_text(environment_values).encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)
    compose_copy = state_dir / "compose.yaml"
    compose_copy.write_bytes(compose_file.read_bytes())
    compose_copy.chmod(0o600)
    _run_ok(
        runner,
        [*_compose_argv(state_dir, target, compose_copy), "up", "--detach", "--wait", "--pull", "never"],
        "isolated target provisioning",
    )
    attestation = build_live_attestation(
        normalized_manifest,
        target,
        isolation_id,
        runner=runner,
        endpoint_checker=endpoint_checker,
        qdrant_api_key=qdrant_api_key,
        fresh_resources_verified=True,
        provisioning_assets=_state_asset_hashes(state_dir),
    )
    _write_new_json(state_dir / "attestation.json", attestation)
    return attestation


def cleanup(
    manifest: Any,
    reference: Any,
    state_dir: Path,
    *,
    accepted_isolation_id: str,
    accepted_attestation_sha256: str,
    runner: Runner = subprocess_runner,
    endpoint_checker: EndpointChecker = default_endpoint_checker,
) -> dict[str, Any]:
    if not state_dir.is_absolute():
        raise RehearsalExecutionError("state directory must be an absolute path")
    _verify_state_assets(reference, state_dir)
    qdrant_api_key = _read_qdrant_api_key(state_dir / "target.env")
    validated = probe_reference_attestation(
        manifest,
        reference,
        runner=runner,
        endpoint_checker=endpoint_checker,
        qdrant_api_key=qdrant_api_key,
        require_current=False,
    )
    if accepted_isolation_id != validated["isolation_id"]:
        raise RehearsalExecutionError("cleanup requires the exact --accepted-isolation-id")
    if accepted_attestation_sha256 != validated["attestation_sha256"]:
        raise RehearsalExecutionError("cleanup requires the exact --accepted-attestation-sha256")
    compose_file = state_dir / "compose.yaml"
    if not compose_file.is_file() or not (state_dir / "target.env").is_file():
        raise RehearsalExecutionError("cleanup state files are incomplete")
    _run_ok(
        runner,
        [
            *_compose_argv(state_dir, validated["target"], compose_file),
            "down", "--volumes", "--remove-orphans",
        ],
        "isolated target cleanup",
    )
    return {
        "status": "removed",
        "isolation_id": validated["isolation_id"],
        "state_directory_retained": str(state_dir),
    }


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    provision_parser = subparsers.add_parser("provision", help="create and attest a fresh isolated target")
    provision_parser.add_argument("--manifest", type=Path, required=True)
    provision_parser.add_argument("--isolation-id", required=True)
    provision_parser.add_argument("--postgres-port", type=int, required=True)
    provision_parser.add_argument("--qdrant-port", type=int, required=True)
    provision_parser.add_argument("--minio-port", type=int, required=True)
    provision_parser.add_argument("--redis-port", type=int, required=True)
    provision_parser.add_argument("--redis-image", required=True)
    provision_parser.add_argument("--state-dir", type=Path, required=True)
    provision_parser.add_argument("--compose-file", type=Path, default=DEFAULT_COMPOSE_FILE)
    probe_parser = subparsers.add_parser("probe", help="re-verify and re-emit an existing attestation")
    probe_parser.add_argument("--manifest", type=Path, required=True)
    probe_parser.add_argument("--state-dir", type=Path, required=True)
    cleanup_parser = subparsers.add_parser("cleanup", help="explicitly remove an exactly identified target")
    cleanup_parser.add_argument("--manifest", type=Path, required=True)
    cleanup_parser.add_argument("--state-dir", type=Path, required=True)
    cleanup_parser.add_argument("--accepted-isolation-id", required=True)
    cleanup_parser.add_argument("--accepted-attestation-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        if not args.state_dir.is_absolute():
            raise RehearsalExecutionError("state directory must be an absolute path")
        manifest = _load_json(args.manifest)
        if args.command == "provision":
            result = provision(
                manifest,
                args.isolation_id,
                {
                    "postgres": args.postgres_port,
                    "qdrant": args.qdrant_port,
                    "minio": args.minio_port,
                    "redis": args.redis_port,
                },
                args.redis_image,
                args.state_dir,
                compose_file=args.compose_file,
            )
        else:
            reference = _load_json(args.state_dir / "attestation.json")
            _verify_state_assets(reference, args.state_dir)
            if args.command == "probe":
                result = probe_reference_attestation(
                    manifest,
                    reference,
                    qdrant_api_key=_read_qdrant_api_key(args.state_dir / "target.env"),
                )
            else:
                result = cleanup(
                    manifest,
                    reference,
                    args.state_dir,
                    accepted_isolation_id=args.accepted_isolation_id,
                    accepted_attestation_sha256=args.accepted_attestation_sha256,
                )
    except (OSError, json.JSONDecodeError, ManifestValidationError, RehearsalExecutionError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
