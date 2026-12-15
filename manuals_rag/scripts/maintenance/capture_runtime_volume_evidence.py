#!/usr/bin/env python3
"""Capture checksummed runtime-persistence evidence under explicit apply gates.

Dry-run is the default. The tool never stops, starts, or recreates a service,
and never creates or deletes a Docker volume. Apply mode may issue one explicit
Redis SAVE (the only source-volume write), copy the resulting RDB, archive a
stopped Prometheus volume through an audited helper image, and copy/archive
stopped Grafana container data.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sqlite3
import stat
import subprocess
import tarfile
from typing import Any, Protocol

try:
    from . import plan_runtime_volume_reconciliation as reconciliation
except ImportError:  # Direct execution from scripts/maintenance.
    import plan_runtime_volume_reconciliation as reconciliation  # type: ignore[no-redef]


SPEC_SCHEMA = "manuals_rag_runtime_volume_evidence_capture_spec_v1"
CAPTURE_PLAN_SCHEMA = "manuals_rag_runtime_volume_evidence_capture_plan_v1"
MANIFEST_SCHEMA = "manuals_rag_runtime_volume_evidence_manifest_v1"
_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_OPERATION_ID = re.compile(r"^[a-z0-9][a-z0-9-]{7,79}$")
_DIGEST_IMAGE = re.compile(r"^[^\s@]+@sha256:[0-9a-f]{64}$")
QUEUE_KEYS = {"ingest": "ingest_jobs", "embed": "embed_jobs", "reindex": "reindex_jobs"}
ACTIVE_JOB_FIELDS = ("active_ingest_jobs", "active_embed_jobs", "active_reindex_jobs")


class CaptureError(ValueError):
    """A capture precondition or evidence integrity gate failed."""


class RuntimeAdapter(Protocol):
    def inspect_image(self, reference: str) -> dict[str, Any]: ...
    def inspect_volume(self, name: str) -> dict[str, Any]: ...
    def inspect_container(self, name: str) -> dict[str, Any]: ...
    def attached_containers(self, volume: str) -> list[str]: ...
    def redis_command(self, container: str, password: str, command: list[str], *, tls: bool) -> str: ...
    def copy_from_container(self, container: str, source: str, destination: Path) -> None: ...
    def archive_volume(self, volume: str, destination: Path, image: str) -> None: ...
    def verify_volume_empty(self, volume: str, image: str) -> None: ...


class DatabaseAdapter(Protocol):
    def active_job_evidence(self) -> dict[str, Any]: ...


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise CaptureError(f"{label} must be an object")
    return value


def _identifier(value: Any, label: str) -> str:
    result = str(value or "")
    if not _IDENTIFIER.fullmatch(result):
        raise CaptureError(f"{label} is not a safe Docker identifier")
    return result


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _artifact(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink() or path.stat().st_size <= 0:
        raise CaptureError(f"capture artifact is missing, empty, or symlinked: {path}")
    return {
        "path": str(path.resolve()),
        "size_bytes": path.stat().st_size,
        "sha256": _file_sha256(path),
    }


def _safe_archive_inventory(path: Path) -> dict[str, Any]:
    files: list[dict[str, Any]] = []
    total_bytes = 0
    try:
        with tarfile.open(path, "r:*") as archive:
            for member in archive.getmembers():
                pure = PurePosixPath(member.name)
                if pure.is_absolute() or ".." in pure.parts:
                    raise CaptureError(f"archive contains unsafe path: {member.name}")
                if member.issym() or member.islnk() or member.isdev():
                    raise CaptureError(f"archive contains unsupported entry: {member.name}")
                if not member.isfile():
                    continue
                extracted = archive.extractfile(member)
                if extracted is None:
                    raise CaptureError(f"archive member cannot be read: {member.name}")
                digest = hashlib.sha256()
                size = 0
                for block in iter(lambda: extracted.read(1024 * 1024), b""):
                    digest.update(block)
                    size += len(block)
                if size != member.size:
                    raise CaptureError(f"archive member size mismatch: {member.name}")
                files.append({"path": pure.as_posix(), "size_bytes": size, "sha256": digest.hexdigest()})
                total_bytes += size
    except (tarfile.TarError, OSError) as exc:
        raise CaptureError(f"invalid capture archive: {path.name}") from exc
    if not files or total_bytes <= 0:
        raise CaptureError(f"capture archive contains no file data: {path.name}")
    files.sort(key=lambda item: item["path"])
    return {
        "file_count": len(files),
        "total_bytes": total_bytes,
        "sha256": _canonical_sha256(files),
    }


def _archive_tree(source: Path, destination: Path) -> None:
    entries = sorted(source.rglob("*"), key=lambda item: item.relative_to(source).as_posix())
    if any(item.is_symlink() for item in entries):
        raise CaptureError("Grafana capture contains a symlink")
    with tarfile.open(destination, "w:gz", format=tarfile.PAX_FORMAT) as archive:
        for item in entries:
            archive.add(item, arcname=item.relative_to(source).as_posix(), recursive=False)


def _sqlite_integrity(database: Path) -> dict[str, Any]:
    if not database.is_file() or database.is_symlink():
        raise CaptureError("stopped Grafana capture is missing grafana.db")
    uri = f"{database.resolve().as_uri()}?mode=ro&immutable=1"
    try:
        connection = sqlite3.connect(uri, uri=True)
        try:
            rows = [str(row[0]) for row in connection.execute("pragma integrity_check").fetchall()]
            page_count = int(connection.execute("pragma page_count").fetchone()[0])
            user_version = int(connection.execute("pragma user_version").fetchone()[0])
        finally:
            connection.close()
    except sqlite3.Error as exc:
        raise CaptureError("Grafana SQLite integrity check could not run") from exc
    if rows != ["ok"] or page_count <= 0:
        raise CaptureError(f"Grafana SQLite integrity check failed: {rows}")
    return {"integrity_check": "ok", "page_count": page_count, "user_version": user_version}


def _stopped_sqlite_sidecar_evidence(database: Path) -> dict[str, int]:
    sidecars: dict[str, int] = {}
    for suffix in ("-journal", "-wal", "-shm"):
        candidate = database.with_name(database.name + suffix)
        if not candidate.exists():
            continue
        if not candidate.is_file() or candidate.is_symlink():
            raise CaptureError(f"Grafana SQLite sidecar is unsafe: {candidate.name}")
        size = candidate.stat().st_size
        sidecars[candidate.name] = size
        if suffix in {"-journal", "-wal"} and size:
            raise CaptureError(
                f"stopped Grafana SQLite has nonempty {candidate.name}; use a supported "
                "checkpoint/backup procedure before capture"
            )
    return sidecars


class DockerRuntime:
    """Docker adapter whose mutating methods are called only after apply gates."""

    _REDIS_SCRIPT = (
        'IFS= read -r REDISCLI_AUTH; export REDISCLI_AUTH; '
        'exec redis-cli --raw "$@"'
    )

    def __init__(self, docker_binary: str = "docker") -> None:
        self.docker = docker_binary

    def _run(
        self,
        argv: list[str],
        *,
        input_text: str | None = None,
        capture_output: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        completed = subprocess.run(
            argv,
            input=input_text,
            capture_output=capture_output,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "Docker command failed").strip()
            raise CaptureError(detail)
        return completed

    def _inspect(self, kind: str, name: str) -> dict[str, Any]:
        result = self._run([self.docker, kind, "inspect", name])
        try:
            decoded = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise CaptureError(f"Docker returned invalid {kind} inspection JSON") from exc
        if not isinstance(decoded, list) or len(decoded) != 1 or not isinstance(decoded[0], dict):
            raise CaptureError(f"Docker {kind} inspection did not resolve exactly one object")
        return decoded[0]

    def inspect_volume(self, name: str) -> dict[str, Any]:
        return self._inspect("volume", name)

    def inspect_image(self, reference: str) -> dict[str, Any]:
        return self._inspect("image", reference)

    def inspect_container(self, name: str) -> dict[str, Any]:
        return self._inspect("container", name)

    def attached_containers(self, volume: str) -> list[str]:
        result = self._run(
            [self.docker, "container", "ls", "--all", "--quiet", "--filter", f"volume={volume}"]
        )
        return [line.strip() for line in result.stdout.splitlines() if line.strip()]

    def redis_command(self, container: str, password: str, command: list[str], *, tls: bool) -> str:
        redis_args = ["--tls", "--cacert", "/run/tls/ca.crt"] if tls else []
        argv = [
            self.docker,
            "exec",
            "-i",
            container,
            "/bin/sh",
            "-eu",
            "-c",
            self._REDIS_SCRIPT,
            "redis-auth-wrapper",
            *redis_args,
            *command,
        ]
        # The password exists only in the child stdin/environment, never argv.
        result = self._run(argv, input_text=password + "\n")
        return result.stdout

    def copy_from_container(self, container: str, source: str, destination: Path) -> None:
        self._run([self.docker, "cp", f"{container}:{source}", str(destination)])

    def archive_volume(self, volume: str, destination: Path, image: str) -> None:
        argv = [
            self.docker,
            "run",
            "--rm",
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--cap-add=DAC_READ_SEARCH",
            "--security-opt=no-new-privileges:true",
            "--mount",
            f"type=volume,src={volume},dst=/source,readonly",
            image,
            "/bin/sh",
            "-eu",
            "-c",
            "cd /source && tar -czf - .",
        ]
        with destination.open("xb") as handle:
            completed = subprocess.run(argv, check=False, stdout=handle, stderr=subprocess.PIPE)
        if completed.returncode != 0:
            detail = completed.stderr.decode(errors="replace").strip() or "volume archive failed"
            raise CaptureError(detail)

    def verify_volume_empty(self, volume: str, image: str) -> None:
        self._run(
            [
                self.docker,
                "run",
                "--rm",
                "--network=none",
                "--read-only",
                "--cap-drop=ALL",
                "--cap-add=DAC_READ_SEARCH",
                "--security-opt=no-new-privileges:true",
                "--mount",
                f"type=volume,src={volume},dst=/destination,readonly",
                image,
                "/bin/sh",
                "-eu",
                "-c",
                'test -z "$(find /destination -mindepth 1 -print -quit)"',
            ]
        )


class PsycopgDatabase:
    def __init__(self, dsn_file: Path) -> None:
        self.dsn_file = dsn_file

    def active_job_evidence(self) -> dict[str, Any]:
        if not self.dsn_file.is_file() or self.dsn_file.is_symlink():
            raise CaptureError("PostgreSQL DSN file is missing or symlinked")
        dsn = self.dsn_file.read_text(encoding="utf-8").strip()
        if not dsn:
            raise CaptureError("PostgreSQL DSN file is empty")
        try:
            import psycopg
        except ImportError as exc:  # pragma: no cover - deployment integration
            raise CaptureError("psycopg is required for PostgreSQL evidence capture") from exc
        try:
            with psycopg.connect(dsn, autocommit=False) as connection:
                with connection.transaction():
                    connection.execute("set transaction read only")
                    rows = connection.execute(
                        """
                        select id::text, status
                        from ingestion_runs
                        where status in ('queued', 'running', 'parsed')
                        order by id::text
                        """
                    ).fetchall()
        except Exception as exc:
            raise CaptureError("PostgreSQL active-job evidence query failed") from exc
        ids = sorted(str(row[0]) for row in rows)
        statuses = [str(row[1]) for row in rows]
        return {
            "active_ingest_jobs": sum(status in {"queued", "running"} for status in statuses),
            "active_embed_jobs": sum(status == "parsed" for status in statuses),
            "active_reindex_jobs": 0,
            "outstanding_ids": ids,
        }


def _validate_volume(runtime: RuntimeAdapter, name: str) -> dict[str, Any]:
    value = runtime.inspect_volume(name)
    if value.get("Name") != name or value.get("Scope") != "local" or not value.get("Driver"):
        raise CaptureError(f"volume identity mismatch: {name}")
    identity = {
        "name": name,
        "driver": str(value["Driver"]),
        "scope": "local",
        "mountpoint": str(value.get("Mountpoint") or ""),
        "labels": value.get("Labels") or {},
        "options": value.get("Options") or {},
        "created_at": str(value.get("CreatedAt") or ""),
    }
    identity["identity_sha256"] = _canonical_sha256(identity)
    return identity


def _validate_container(
    runtime: RuntimeAdapter,
    *,
    name: str,
    expected_running: bool,
    source_volume: str | None,
    target: str,
) -> dict[str, Any]:
    value = runtime.inspect_container(name)
    state = _mapping(value.get("State"), f"container {name} state")
    if state.get("Running") is not expected_running or state.get("Restarting") is True:
        required = "running" if expected_running else "stopped"
        raise CaptureError(f"container {name} must be {required} and not restarting")
    mounts = [
        item
        for item in value.get("Mounts", [])
        if isinstance(item, dict) and item.get("Destination") == target
    ]
    if source_volume is None:
        if mounts:
            raise CaptureError(f"container {name} unexpectedly has a mount at {target}")
    elif len(mounts) != 1 or mounts[0].get("Type") != "volume" or mounts[0].get("Name") != source_volume:
        raise CaptureError(f"container {name} source mount identity mismatch at {target}")
    return {
        "name": name,
        "id": str(value.get("Id") or ""),
        "running": expected_running,
        "source_volume": source_volume,
        "mount_target": target,
    }


def build_capture_plan(
    spec: Any,
    *,
    runtime: RuntimeAdapter,
    now: datetime | None = None,
) -> dict[str, Any]:
    candidate = _mapping(spec, "capture spec")
    if candidate.get("schema") != SPEC_SCHEMA:
        raise CaptureError(f"unsupported capture spec schema: {candidate.get('schema')!r}")
    operation_id = str(candidate.get("operation_id") or "")
    if not _OPERATION_ID.fullmatch(operation_id):
        raise CaptureError("operation_id must be a stable lowercase hyphenated identifier")
    compose_project = _identifier(candidate.get("compose_project"), "compose project")
    capture_image = str(candidate.get("capture_image") or "")
    copy_image = str(candidate.get("copy_image") or "")
    if not _DIGEST_IMAGE.fullmatch(capture_image):
        raise CaptureError("capture_image must be digest pinned")
    if not _DIGEST_IMAGE.fullmatch(copy_image):
        raise CaptureError("copy_image must be digest pinned")
    images: dict[str, Any] = {}
    for role, reference in (("capture", capture_image), ("copy", copy_image)):
        image = runtime.inspect_image(reference)
        image_id = str(image.get("Id") or "")
        repo_digests = sorted(str(item) for item in image.get("RepoDigests") or [])
        if not image_id.startswith("sha256:"):
            raise CaptureError(f"{role} image did not resolve to an immutable local image ID")
        if reference not in repo_digests:
            raise CaptureError(f"{role} image digest is not present in the local image identity")
        images[role] = {
            "reference": reference,
            "id": image_id,
            "repo_digests": repo_digests,
        }
    services = _mapping(candidate.get("services"), "services")
    if set(services) != set(reconciliation.SERVICE_POLICY):
        raise CaptureError("services must be exactly redis, prometheus, and grafana")

    normalized: dict[str, Any] = {}
    expected_source_kinds = {"redis": "volume", "prometheus": "volume", "grafana": "container-layer"}
    expected_running = {"redis": True, "prometheus": False, "grafana": False}
    for service, policy in reconciliation.SERVICE_POLICY.items():
        item = _mapping(services[service], f"{service} service")
        if item.get("source_kind") != expected_source_kinds[service]:
            raise CaptureError(f"{service} source_kind must be {expected_source_kinds[service]!r}")
        if item.get("mount_target") != policy["mount_target"]:
            raise CaptureError(f"{service} mount target must be {policy['mount_target']}")
        container = _identifier(item.get("container"), f"{service} container")
        source = (
            _identifier(item.get("source_volume"), f"{service} source volume")
            if service != "grafana"
            else None
        )
        if service == "grafana" and item.get("source_volume") not in {None, ""}:
            raise CaptureError("Grafana container-layer source must not claim a volume")
        destination = _identifier(item.get("destination_volume"), f"{service} destination volume")
        source_identity = _validate_volume(runtime, source) if source else None
        destination_identity = (
            source_identity if source == destination else _validate_volume(runtime, destination)
        )
        if source != destination:
            attachments = runtime.attached_containers(destination)
            if attachments:
                raise CaptureError(f"destination volume {destination} is already attached")
        container_identity = _validate_container(
            runtime,
            name=container,
            expected_running=expected_running[service],
            source_volume=source,
            target=policy["mount_target"],
        )
        normalized[service] = {
            "container": container_identity,
            "source_kind": expected_source_kinds[service],
            "source_volume": source_identity,
            "destination_volume": destination_identity,
            "mount_target": policy["mount_target"],
        }

    plan: dict[str, Any] = {
        "schema": CAPTURE_PLAN_SCHEMA,
        "operation_id": operation_id,
        "compose_project": compose_project,
        "generated_at": (now or datetime.now(UTC)).astimezone(UTC).isoformat().replace("+00:00", "Z"),
        "dry_run": True,
        "apply_required": True,
        "capture_image": capture_image,
        "copy_image": copy_image,
        "images": images,
        "redis_tls": candidate.get("redis_tls") is True,
        "services": normalized,
        "operations": [
            "verify-distinct-destination-volumes-empty-read-only",
            "redis-save-and-read-only-evidence",
            "copy-redis-rdb",
            "archive-stopped-prometheus-volume-read-only",
            "copy-and-archive-stopped-grafana-container-layer",
            "grafana-sqlite-read-only-integrity-check",
        ],
        "forbidden_operations": [
            "container-stop",
            "container-start",
            "container-restart",
            "compose-down",
            "service-recreate",
            "volume-create",
            "volume-remove",
            "volume-prune",
            "direct-volume-write-outside-redis-save",
            "grafana-restore",
        ],
    }
    # generated_at is informational. Excluding it lets an operator accept the
    # exact same inspected identities in a later --apply invocation; apply
    # still rebuilds and rechecks every runtime identity and state.
    plan["capture_plan_sha256"] = _canonical_sha256(
        {key: value for key, value in plan.items() if key != "generated_at"}
    )
    return plan


def _parse_info(raw: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in raw.splitlines():
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, value = line.split(":", 1)
        result[key.strip()] = value.strip()
    return result


def _queue_ids(runtime: RuntimeAdapter, plan: dict[str, Any], password: str) -> tuple[dict[str, int], list[str]]:
    container = plan["services"]["redis"]["container"]["name"]
    tls = plan["redis_tls"]
    depths: dict[str, int] = {}
    ids: list[str] = []
    for normalized, actual in QUEUE_KEYS.items():
        raw_depth = runtime.redis_command(container, password, ["LLEN", actual], tls=tls).strip()
        try:
            depth = int(raw_depth)
        except ValueError as exc:
            raise CaptureError(f"Redis returned an invalid depth for {actual}") from exc
        if depth < 0:
            raise CaptureError(f"Redis returned a negative depth for {actual}")
        depths[normalized] = depth
        if depth:
            payloads = runtime.redis_command(container, password, ["LRANGE", actual, "0", "-1"], tls=tls)
            for raw in payloads.splitlines():
                try:
                    payload = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise CaptureError(f"Redis queue {actual} contains malformed JSON") from exc
                run_id = str(payload.get("run_id") or "") if isinstance(payload, dict) else ""
                if not run_id:
                    raise CaptureError(f"Redis queue {actual} contains a job without run_id")
                ids.append(run_id)
    return depths, sorted(set(ids))


def _write_json_new(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def capture_evidence(
    spec: Any,
    plan: dict[str, Any],
    *,
    runtime: RuntimeAdapter,
    database: DatabaseAdapter,
    redis_password: str,
    output_dir: Path,
    accepted_plan_sha256: str,
    now: datetime | None = None,
) -> dict[str, Any]:
    if accepted_plan_sha256 != plan.get("capture_plan_sha256"):
        raise CaptureError("accepted capture-plan SHA-256 does not match the inspected plan")
    if not redis_password or "\n" in redis_password or "\r" in redis_password:
        raise CaptureError("Redis password material is empty or malformed")
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise CaptureError("output directory already exists")
    parent = output_dir.parent
    if not parent.is_dir() or parent.is_symlink():
        raise CaptureError("output parent must be an existing real directory")
    staging = parent / f".{output_dir.name}.{plan['operation_id']}.partial"
    if staging.exists():
        raise CaptureError("capture staging directory already exists")
    staging.mkdir(mode=0o700)
    try:
        redis_dir = staging / "redis"
        prometheus_dir = staging / "prometheus"
        grafana_dir = staging / "grafana"
        redis_dir.mkdir(mode=0o700)
        prometheus_dir.mkdir(mode=0o700)
        grafana_dir.mkdir(mode=0o700)

        for item in plan["services"].values():
            source_name = (item.get("source_volume") or {}).get("name")
            destination_name = item["destination_volume"]["name"]
            if source_name != destination_name:
                runtime.verify_volume_empty(destination_name, plan["capture_image"])

        redis_container = plan["services"]["redis"]["container"]["name"]
        if runtime.redis_command(redis_container, redis_password, ["SAVE"], tls=plan["redis_tls"]).strip() != "OK":
            raise CaptureError("Redis SAVE did not return OK")
        info = _parse_info(
            runtime.redis_command(redis_container, redis_password, ["INFO", "persistence"], tls=plan["redis_tls"])
        )
        queues, redis_ids = _queue_ids(runtime, plan, redis_password)
        db = database.active_job_evidence()
        try:
            active_jobs = {field: int(db.get(field, -1)) for field in ACTIVE_JOB_FIELDS}
        except (TypeError, ValueError) as exc:
            raise CaptureError("PostgreSQL active-job counts are invalid") from exc
        if any(value < 0 for value in active_jobs.values()):
            raise CaptureError("PostgreSQL active-job counts are invalid")
        postgres_ids = sorted(set(str(item) for item in db.get("outstanding_ids", [])))
        if any(queues.values()) or any(active_jobs.values()):
            raise CaptureError("queue or active-job evidence is not quiescent")
        redis_ids_hash = _canonical_sha256(redis_ids)
        postgres_ids_hash = _canonical_sha256(postgres_ids)
        if redis_ids != postgres_ids:
            raise CaptureError("Redis/PostgreSQL outstanding job identities do not match")

        rdb_path = redis_dir / "dump.rdb"
        runtime.copy_from_container(redis_container, "/data/dump.rdb", rdb_path)
        rdb_artifact = _artifact(rdb_path)
        rdb_artifact["path"] = str(output_dir / "redis" / "dump.rdb")
        redis_inventory = {
            "file_count": 1,
            "total_bytes": rdb_artifact["size_bytes"],
            "sha256": _canonical_sha256(
                [{"path": "dump.rdb", "size_bytes": rdb_artifact["size_bytes"], "sha256": rdb_artifact["sha256"]}]
            ),
        }

        prometheus_archive = prometheus_dir / "prometheus-tsdb.tar.gz"
        runtime.archive_volume(
            plan["services"]["prometheus"]["source_volume"]["name"],
            prometheus_archive,
            plan["capture_image"],
        )
        prometheus_artifact = _artifact(prometheus_archive)
        prometheus_artifact["path"] = str(
            output_dir / "prometheus" / "prometheus-tsdb.tar.gz"
        )
        prometheus_inventory = _safe_archive_inventory(prometheus_archive)

        grafana_tree = grafana_dir / "tree"
        grafana_tree.mkdir(mode=0o700)
        grafana_container = plan["services"]["grafana"]["container"]["name"]
        runtime.copy_from_container(grafana_container, "/var/lib/grafana/.", grafana_tree)
        sqlite_evidence = _sqlite_integrity(grafana_tree / "grafana.db")
        sqlite_evidence["sidecars"] = _stopped_sqlite_sidecar_evidence(
            grafana_tree / "grafana.db"
        )
        grafana_archive = grafana_dir / "grafana-data.tar.gz"
        _archive_tree(grafana_tree, grafana_archive)
        grafana_artifact = _artifact(grafana_archive)
        grafana_artifact["path"] = str(output_dir / "grafana" / "grafana-data.tar.gz")
        grafana_inventory = _safe_archive_inventory(grafana_archive)
        shutil.rmtree(grafana_tree)

        # Recheck source identity/state after capture to close obvious races.
        rebuilt = build_capture_plan(spec, runtime=runtime, now=now)
        if rebuilt["services"] != plan["services"]:
            raise CaptureError("runtime identities or states changed during capture")

        captured_at = (now or datetime.now(UTC)).astimezone(UTC).isoformat().replace("+00:00", "Z")
        aof_enabled = info.get("aof_enabled") == "1"
        try:
            save_evidence = {
                "rdb_last_bgsave_status": info.get("rdb_last_bgsave_status"),
                "rdb_changes_since_last_save": int(
                    info.get("rdb_changes_since_last_save", "-1")
                ),
                "rdb_last_save_time": int(info.get("rdb_last_save_time", "0")),
                "aof_enabled": aof_enabled,
                "aof_last_write_status": (
                    info.get("aof_last_write_status", "ok")
                    if aof_enabled
                    else "not-applicable"
                ),
            }
        except ValueError as exc:
            raise CaptureError("Redis persistence evidence contains invalid counters") from exc
        if save_evidence["rdb_last_bgsave_status"] != "ok" or save_evidence["rdb_changes_since_last_save"] != 0:
            raise CaptureError("Redis persistence evidence is not clean after SAVE")
        if save_evidence["rdb_last_save_time"] <= 0:
            raise CaptureError("Redis last-save timestamp is invalid")
        if aof_enabled and save_evidence["aof_last_write_status"] != "ok":
            raise CaptureError("Redis AOF write status is not healthy")

        services_request: dict[str, Any] = {}
        for service, item in _mapping(spec, "spec")["services"].items():
            services_request[service] = {
                "container": item["container"],
                "source_kind": item["source_kind"],
                "source_volume": item.get("source_volume"),
                "destination_volume": item["destination_volume"],
                "mount_target": item["mount_target"],
            }
        request: dict[str, Any] = {
            "schema": reconciliation.REQUEST_SCHEMA,
            "operation_id": plan["operation_id"],
            "compose_project": plan["compose_project"],
            "captured_at": captured_at,
            "copy_image": plan["copy_image"],
            "services": services_request,
            "redis_evidence": {
                "save": save_evidence,
                "data_inventory": redis_inventory,
                "queues": queues,
                "active_jobs": active_jobs,
                "accounting": {
                    "matched": True,
                    "outstanding_count": len(redis_ids),
                    "redis_outstanding_ids_sha256": redis_ids_hash,
                    "postgres_outstanding_ids_sha256": postgres_ids_hash,
                },
            },
            "preservation_evidence": {
                "prometheus": {
                    "method": "stopped-prometheus-tsdb-archive",
                    "backup_artifact": prometheus_artifact,
                    "source_inventory": prometheus_inventory,
                    "restore_verification_required": True,
                },
                "grafana": {
                    "method": "grafana-database-backup",
                    "backup_artifact": grafana_artifact,
                    "source_inventory": grafana_inventory,
                    "restore_verification_required": True,
                },
            },
        }
        request["request_sha256"] = _canonical_sha256(request)
        request_path = staging / "runtime-volume-reconciliation-request.json"
        _write_json_new(request_path, request)
        request_artifact = _artifact(request_path)
        request_artifact["path"] = str(
            output_dir / "runtime-volume-reconciliation-request.json"
        )

        manifest: dict[str, Any] = {
            "schema": MANIFEST_SCHEMA,
            "operation_id": plan["operation_id"],
            "captured_at": captured_at,
            "capture_plan_sha256": plan["capture_plan_sha256"],
            "runtime_identities": plan["services"],
            "request": request_artifact,
            "request_sha256": request["request_sha256"],
            "artifacts": {
                "redis_rdb": rdb_artifact,
                "prometheus_tsdb": prometheus_artifact,
                "grafana_data": grafana_artifact,
            },
            "grafana_sqlite": sqlite_evidence,
            "grafana_restore": {
                "execution_supported": False,
                "instruction": (
                    "Use the checksum-bound reconciliation planner output and a separately authorized, "
                    "digest-pinned restore into the already inspected empty destination volume; then rerun "
                    "SQLite integrity and exact inventory verification before service startup."
                ),
            },
            "live_services_changed": ["redis:SAVE"],
            "source_containers_stopped_or_started": False,
            "source_volume_writes": ["redis:/data/dump.rdb via authenticated SAVE"],
            "destination_volumes_verified_empty": sorted(
                item["destination_volume"]["name"]
                for item in plan["services"].values()
                if (item.get("source_volume") or {}).get("name")
                != item["destination_volume"]["name"]
            ),
        }
        manifest["manifest_sha256"] = _canonical_sha256(manifest)
        _write_json_new(staging / "manifest.json", manifest)
        for item in staging.rglob("*"):
            os.chmod(item, 0o500 if item.is_dir() else 0o400)
        os.chmod(staging, 0o500)
        staging.rename(output_dir)
        return manifest
    except Exception:
        # Retain the mode-0700 partial directory for forensic review. Never
        # delete a possibly useful backup after an interrupted capture.
        raise


def _read_secret_file(environment_name: str) -> tuple[Path, str]:
    raw_path = os.environ.get(environment_name, "").strip()
    if not raw_path:
        raise CaptureError(f"{environment_name} must name a credential file")
    path = Path(raw_path)
    if not path.is_file() or path.is_symlink():
        raise CaptureError(f"{environment_name} is missing or symlinked")
    if stat.S_IMODE(path.stat().st_mode) & 0o077:
        raise CaptureError(f"{environment_name} must use mode 0600 or stricter")
    value = path.read_text(encoding="utf-8").strip()
    if not value:
        raise CaptureError(f"{environment_name} is empty")
    return path, value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--accept-plan-sha256")
    parser.add_argument("--docker-binary", default="docker")
    args = parser.parse_args(argv)
    try:
        spec = json.loads(args.spec.read_text(encoding="utf-8"))
        runtime = DockerRuntime(args.docker_binary)
        plan = build_capture_plan(spec, runtime=runtime)
        if not args.apply:
            print(json.dumps(plan, indent=2, sort_keys=True))
            return 0
        if args.output_dir is None:
            raise CaptureError("--output-dir is required with --apply")
        if not args.accept_plan_sha256:
            raise CaptureError("--accept-plan-sha256 is required with --apply")
        redis_password_path, redis_password = _read_secret_file(
            "MANUALS_RAG_REDIS_PASSWORD_FILE"
        )
        postgres_dsn_path, _unused_dsn = _read_secret_file("MANUALS_RAG_POSTGRES_DSN_FILE")
        del redis_password_path, _unused_dsn
        manifest = capture_evidence(
            spec,
            plan,
            runtime=runtime,
            database=PsycopgDatabase(postgres_dsn_path),
            redis_password=redis_password,
            output_dir=args.output_dir,
            accepted_plan_sha256=args.accept_plan_sha256,
        )
    except (OSError, json.JSONDecodeError, CaptureError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "manifest_sha256": manifest["manifest_sha256"],
                "live_services_changed": manifest["live_services_changed"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
