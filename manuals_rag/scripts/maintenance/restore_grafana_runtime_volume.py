#!/usr/bin/env python3
"""Fail-closed Grafana runtime-volume restore executor.

Dry-run is the default. Apply requires an accepted restore-plan checksum and
consumes both the immutable capture manifest and reconciliation plan. The tool
never starts/stops/recreates services or creates/deletes volumes.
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
import subprocess
import tarfile
from typing import Any, Protocol

try:
    from . import capture_runtime_volume_evidence as capture
    from . import plan_runtime_volume_reconciliation as reconciliation
except ImportError:  # Direct execution from scripts/maintenance.
    import capture_runtime_volume_evidence as capture  # type: ignore[no-redef]
    import plan_runtime_volume_reconciliation as reconciliation  # type: ignore[no-redef]


RESTORE_PLAN_SCHEMA = "manuals_rag_grafana_volume_restore_plan_v1"
RESTORE_EVIDENCE_SCHEMA = "manuals_rag_grafana_volume_restore_evidence_v1"
GRAFANA_UID = 472
GRAFANA_GID = 472
_DIGEST_IMAGE = re.compile(r"^[^\s@]+@sha256:[0-9a-f]{64}$")


class RestoreError(ValueError):
    """A restore contract or runtime safety gate failed."""


class RestoreRuntime(Protocol):
    def inspect_image(self, reference: str) -> dict[str, Any]: ...
    def inspect_volume(self, name: str) -> dict[str, Any]: ...
    def inspect_container(self, name: str) -> dict[str, Any]: ...
    def attached_containers(self, volume: str) -> list[str]: ...
    def verify_volume_empty(self, volume: str, image: str) -> None: ...
    def restore_archive(self, archive: Path, volume: str, image: str) -> None: ...
    def archive_volume(self, volume: str, destination: Path, image: str) -> None: ...


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise RestoreError(f"{label} must be an object")
    return value


def _load_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise RestoreError(f"{label} must be a regular non-symlink file")
    try:
        return _mapping(json.loads(path.read_text(encoding="utf-8")), label)
    except (OSError, json.JSONDecodeError) as exc:
        raise RestoreError(f"{label} is unreadable or invalid JSON") from exc


def _validate_artifact(value: Any, label: str) -> dict[str, Any]:
    artifact = _mapping(value, label)
    path = Path(str(artifact.get("path") or ""))
    if not path.is_absolute() or not path.is_file() or path.is_symlink():
        raise RestoreError(f"{label} path must be an existing absolute regular file")
    size = artifact.get("size_bytes")
    digest = str(artifact.get("sha256") or "").lower()
    if not isinstance(size, int) or size <= 0 or path.stat().st_size != size:
        raise RestoreError(f"{label} size mismatch")
    if len(digest) != 64 or _file_sha256(path) != digest:
        raise RestoreError(f"{label} SHA-256 mismatch")
    return {"path": str(path), "size_bytes": size, "sha256": digest}


def _validate_checksum(value: dict[str, Any], field: str, label: str) -> None:
    recorded = str(value.get(field) or "").lower()
    payload = {key: item for key, item in value.items() if key != field}
    if len(recorded) != 64 or _canonical_sha256(payload) != recorded:
        raise RestoreError(f"{label} checksum mismatch")


def _validate_archive(path: Path) -> dict[str, Any]:
    try:
        inventory = capture._safe_archive_inventory(path)
        with tarfile.open(path, "r:*") as archive:
            normalized_paths: list[str] = []
            seen_paths: set[str] = set()
            for member in archive.getmembers():
                pure = PurePosixPath(member.name)
                normalized = pure.as_posix().removeprefix("./")
                if not normalized or normalized == ".":
                    continue
                if pure.is_absolute() or ".." in pure.parts:
                    raise RestoreError(f"Grafana archive contains unsafe path: {member.name}")
                if member.issym() or member.islnk() or member.isdev():
                    raise RestoreError(f"Grafana archive contains unsafe entry: {member.name}")
                if not member.isfile() and not member.isdir():
                    raise RestoreError(f"Grafana archive contains unsupported entry: {member.name}")
                if normalized in seen_paths:
                    raise RestoreError(f"Grafana archive contains a duplicate path: {member.name}")
                seen_paths.add(normalized)
                normalized_paths.append(normalized)
    except capture.CaptureError as exc:
        raise RestoreError(str(exc)) from exc
    if normalized_paths.count("grafana.db") != 1:
        raise RestoreError("Grafana archive must contain exactly one root grafana.db")
    return inventory


def _validate_restored_archive(path: Path, expected_inventory: dict[str, Any]) -> dict[str, Any]:
    inventory = _validate_archive(path)
    if inventory != expected_inventory:
        raise RestoreError("restored Grafana content inventory does not match the source archive")
    try:
        with tarfile.open(path, "r:*") as archive:
            for member in archive.getmembers():
                if member.uid != GRAFANA_UID or member.gid != GRAFANA_GID:
                    raise RestoreError(
                        f"restored entry ownership is not {GRAFANA_UID}:{GRAFANA_GID}: {member.name}"
                    )
                if member.mode & 0o7077:
                    raise RestoreError(f"restored entry has unsafe permissions: {member.name}")
    except tarfile.TarError as exc:
        raise RestoreError("restored Grafana archive is invalid") from exc
    return inventory


def _extract_sqlite_for_verification(archive_path: Path, destination: Path) -> None:
    with tarfile.open(archive_path, "r:*") as archive:
        matches = [
            member
            for member in archive.getmembers()
            if PurePosixPath(member.name).as_posix().removeprefix("./") == "grafana.db"
            and member.isfile()
        ]
        if len(matches) != 1:
            raise RestoreError("restored archive does not contain exactly one grafana.db")
        source = archive.extractfile(matches[0])
        if source is None:
            raise RestoreError("restored grafana.db cannot be read")
        with destination.open("xb") as handle:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                handle.write(block)


def _stage_source_archive(
    source_artifact: dict[str, Any],
    destination: Path,
    expected_inventory: dict[str, Any],
) -> dict[str, Any]:
    source = Path(str(source_artifact["path"]))
    with source.open("rb") as input_handle, destination.open("xb") as output_handle:
        shutil.copyfileobj(input_handle, output_handle, length=1024 * 1024)
        output_handle.flush()
        os.fsync(output_handle.fileno())
    os.chmod(destination, 0o400)
    staged = _validate_artifact(
        {
            "path": str(destination),
            "size_bytes": destination.stat().st_size,
            "sha256": _file_sha256(destination),
        },
        "staged Grafana source archive",
    )
    if (
        staged["size_bytes"] != source_artifact["size_bytes"]
        or staged["sha256"] != source_artifact["sha256"]
        or _validate_archive(destination) != expected_inventory
    ):
        raise RestoreError("Grafana source archive changed while it was staged")
    return staged


class DockerRestoreRuntime:
    _RESTORE_SCRIPT = """
test -z "$(find /destination -mindepth 1 -print -quit)"
tar -xzf /backup/grafana-data.tar.gz -C /destination --no-same-owner --no-same-permissions
chown -R 472:472 /destination
chmod -R u+rwX,go-rwx /destination
""".strip()

    def __init__(self, docker_binary: str = "docker") -> None:
        self.docker = docker_binary

    def _run(self, argv: list[str]) -> str:
        completed = subprocess.run(argv, check=False, capture_output=True, text=True)
        if completed.returncode != 0:
            detail = completed.stderr.strip() or completed.stdout.strip() or "Docker command failed"
            raise RestoreError(detail)
        return completed.stdout

    def _inspect(self, kind: str, name: str) -> dict[str, Any]:
        try:
            decoded = json.loads(self._run([self.docker, kind, "inspect", name]))
        except json.JSONDecodeError as exc:
            raise RestoreError(f"Docker returned invalid {kind} inspection JSON") from exc
        if not isinstance(decoded, list) or len(decoded) != 1 or not isinstance(decoded[0], dict):
            raise RestoreError(f"Docker {kind} inspection did not resolve exactly one object")
        return decoded[0]

    def inspect_volume(self, name: str) -> dict[str, Any]:
        return self._inspect("volume", name)

    def inspect_image(self, reference: str) -> dict[str, Any]:
        return self._inspect("image", reference)

    def inspect_container(self, name: str) -> dict[str, Any]:
        return self._inspect("container", name)

    def attached_containers(self, volume: str) -> list[str]:
        output = self._run(
            [self.docker, "container", "ls", "--all", "--quiet", "--filter", f"volume={volume}"]
        )
        return [line.strip() for line in output.splitlines() if line.strip()]

    def _base_helper(self, image: str) -> list[str]:
        return [
            self.docker,
            "run",
            "--rm",
            "--network=none",
            "--read-only",
            "--security-opt=no-new-privileges:true",
            "--cap-drop=ALL",
        ]

    def verify_volume_empty(self, volume: str, image: str) -> None:
        self._run(
            [
                *self._base_helper(image),
                "--cap-add=DAC_READ_SEARCH",
                "--mount",
                f"type=volume,src={volume},dst=/destination,readonly",
                image,
                "/bin/sh",
                "-eu",
                "-c",
                'test -z "$(find /destination -mindepth 1 -print -quit)"',
            ]
        )

    def restore_archive(self, archive: Path, volume: str, image: str) -> None:
        self._run(
            [
                *self._base_helper(image),
                "--cap-add=CHOWN",
                "--cap-add=DAC_OVERRIDE",
                "--cap-add=FOWNER",
                "--mount",
                f"type=bind,src={archive.resolve()},dst=/backup/grafana-data.tar.gz,readonly",
                "--mount",
                f"type=volume,src={volume},dst=/destination",
                image,
                "/bin/sh",
                "-eu",
                "-c",
                self._RESTORE_SCRIPT,
            ]
        )

    def archive_volume(self, volume: str, destination: Path, image: str) -> None:
        argv = [
            *self._base_helper(image),
            "--cap-add=DAC_READ_SEARCH",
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
            detail = completed.stderr.decode(errors="replace").strip() or "verification archive failed"
            raise RestoreError(detail)


def load_restore_contract(
    manifest_path: Path, reconciliation_plan_path: Path
) -> dict[str, Any]:
    manifest = _load_json(manifest_path, "capture manifest")
    if manifest.get("schema") != capture.MANIFEST_SCHEMA:
        raise RestoreError("unsupported capture manifest schema")
    _validate_checksum(manifest, "manifest_sha256", "capture manifest")

    request_artifact = _validate_artifact(manifest.get("request"), "reconciliation request")
    request = _load_json(Path(request_artifact["path"]), "reconciliation request")
    if request.get("schema") != reconciliation.REQUEST_SCHEMA:
        raise RestoreError("unsupported reconciliation request schema")
    _validate_checksum(request, "request_sha256", "reconciliation request")
    if manifest.get("request_sha256") != request.get("request_sha256"):
        raise RestoreError("capture manifest/request checksum binding mismatch")

    grafana_artifact = _validate_artifact(
        _mapping(manifest.get("artifacts"), "capture artifacts").get("grafana_data"),
        "Grafana archive",
    )
    request_grafana_artifact = _mapping(
        _mapping(request.get("preservation_evidence"), "preservation evidence").get("grafana"),
        "Grafana preservation evidence",
    ).get("backup_artifact")
    if grafana_artifact != request_grafana_artifact:
        raise RestoreError("manifest/request Grafana archive binding mismatch")
    source_inventory = _validate_archive(Path(grafana_artifact["path"]))
    expected_inventory = _mapping(request["preservation_evidence"]["grafana"], "Grafana evidence").get(
        "source_inventory"
    )
    if source_inventory != expected_inventory:
        raise RestoreError("Grafana archive inventory does not match captured evidence")
    if _mapping(manifest.get("grafana_sqlite"), "Grafana SQLite evidence").get(
        "integrity_check"
    ) != "ok":
        raise RestoreError("captured Grafana SQLite evidence is not healthy")

    reconciliation_plan = _load_json(reconciliation_plan_path, "reconciliation plan")
    if reconciliation_plan.get("schema") != reconciliation.PLAN_SCHEMA:
        raise RestoreError("unsupported reconciliation plan schema")
    _validate_checksum(reconciliation_plan, "plan_sha256", "reconciliation plan")
    if reconciliation_plan.get("dry_run") is not True or reconciliation_plan.get(
        "execution_supported"
    ) is not False:
        raise RestoreError("reconciliation plan must be checksum-bound and inert")
    if reconciliation_plan.get("operation_id") != request.get("operation_id"):
        raise RestoreError("reconciliation plan operation identity mismatch")

    services = _mapping(request.get("services"), "request services")
    grafana_request = _mapping(services.get("grafana"), "Grafana request")
    runtime_identities = _mapping(manifest.get("runtime_identities"), "runtime identities")
    captured_grafana = _mapping(runtime_identities.get("grafana"), "captured Grafana identity")
    source_container = _mapping(captured_grafana.get("container"), "captured Grafana container")
    planned_grafana = _mapping(
        _mapping(reconciliation_plan.get("services"), "reconciliation services").get("grafana"),
        "planned Grafana service",
    )
    planned_destination = _mapping(
        planned_grafana.get("destination_volume"), "planned Grafana destination"
    )
    captured_destination = _mapping(
        captured_grafana.get("destination_volume"), "captured Grafana destination"
    )
    if (
        planned_destination != captured_destination
        or planned_destination.get("name") != grafana_request.get("destination_volume")
    ):
        raise RestoreError("Grafana destination is not bound across capture and reconciliation")
    if planned_grafana.get("container") != source_container:
        raise RestoreError("Grafana source container is not bound across capture and reconciliation")
    operation = next(
        (
            item
            for item in reconciliation_plan.get("operations", [])
            if isinstance(item, dict) and item.get("service") == "grafana"
        ),
        None,
    )
    if not operation or operation.get("action") != "reviewed-backup-restore-required":
        raise RestoreError("reconciliation plan lacks the inert Grafana restore operation")
    copy_image = str(request.get("copy_image") or "")
    if not _DIGEST_IMAGE.fullmatch(copy_image) or copy_image not in operation.get("argv", []):
        raise RestoreError("Grafana restore image is not digest-bound across contracts")
    if operation.get("source_backup") != grafana_artifact:
        raise RestoreError("reconciliation plan Grafana backup binding mismatch")
    return {
        "manifest": manifest,
        "request": request,
        "reconciliation_plan": reconciliation_plan,
        "source_container": source_container,
        "grafana_request": grafana_request,
        "grafana_archive": grafana_artifact,
        "source_inventory": source_inventory,
        "copy_image": copy_image,
        "planned_destination": planned_destination,
    }


def build_restore_plan(
    contract: dict[str, Any], *, runtime: RestoreRuntime, now: datetime | None = None
) -> dict[str, Any]:
    container_name = str(contract["grafana_request"].get("container") or "")
    destination = str(contract["grafana_request"].get("destination_volume") or "")
    observed_image = runtime.inspect_image(contract["copy_image"])
    image_id = str(observed_image.get("Id") or "")
    repo_digests = sorted(str(item) for item in observed_image.get("RepoDigests") or [])
    if not image_id.startswith("sha256:"):
        raise RestoreError("Grafana restore image is not present with an immutable local image ID")
    if contract["copy_image"] not in repo_digests:
        raise RestoreError("Grafana restore digest is not bound to the local image identity")
    if container_name != contract["source_container"].get("name"):
        raise RestoreError("Grafana source container name changed after capture")
    observed_container = runtime.inspect_container(container_name)
    state = _mapping(observed_container.get("State"), "Grafana container state")
    if state.get("Running") is not False or state.get("Restarting") is True:
        raise RestoreError("Grafana source container must remain stopped and not restarting")
    if observed_container.get("Id") != contract["source_container"].get("id"):
        raise RestoreError("Grafana source container identity changed after capture")
    target = str(contract["grafana_request"].get("mount_target") or "")
    if any(
        isinstance(item, dict) and item.get("Destination") == target
        for item in observed_container.get("Mounts", [])
    ):
        raise RestoreError("Grafana source container unexpectedly has a destination mount")

    observed_volume = runtime.inspect_volume(destination)
    if (
        observed_volume.get("Name") != destination
        or observed_volume.get("Scope") != "local"
        or not observed_volume.get("Driver")
    ):
        raise RestoreError("Grafana destination volume identity mismatch")
    attached = runtime.attached_containers(destination)
    if attached:
        raise RestoreError(f"Grafana destination volume is attached: {', '.join(attached)}")
    destination_identity = {
        "name": destination,
        "driver": str(observed_volume["Driver"]),
        "scope": "local",
        "mountpoint": str(observed_volume.get("Mountpoint") or ""),
        "labels": observed_volume.get("Labels") or {},
        "options": observed_volume.get("Options") or {},
        "created_at": str(observed_volume.get("CreatedAt") or ""),
    }
    destination_identity["identity_sha256"] = _canonical_sha256(destination_identity)
    if destination_identity != contract["planned_destination"]:
        raise RestoreError("live Grafana destination identity differs from the reconciled identity")
    plan: dict[str, Any] = {
        "schema": RESTORE_PLAN_SCHEMA,
        "operation_id": contract["request"]["operation_id"],
        "generated_at": (now or datetime.now(UTC)).astimezone(UTC).isoformat().replace("+00:00", "Z"),
        "dry_run": True,
        "apply_required": True,
        "source_manifest_sha256": contract["manifest"]["manifest_sha256"],
        "reconciliation_plan_sha256": contract["reconciliation_plan"]["plan_sha256"],
        "source_container": contract["source_container"],
        "source_archive": contract["grafana_archive"],
        "source_inventory": contract["source_inventory"],
        "destination_volume": destination_identity,
        "restore_image": contract["copy_image"],
        "restore_image_identity": {
            "reference": contract["copy_image"],
            "id": image_id,
            "repo_digests": repo_digests,
        },
        "grafana_identity": {"uid": GRAFANA_UID, "gid": GRAFANA_GID},
        "operations": [
            "verify-destination-empty-read-only",
            "restore-prevalidated-archive-with-safe-owner-and-modes",
            "remount-destination-read-only",
            "verify-exact-content-inventory",
            "verify-numeric-ownership-and-safe-modes",
            "verify-sqlite-integrity-immutable-read-only",
        ],
        "forbidden_operations": [
            "source-container-start",
            "source-container-stop",
            "service-recreate",
            "compose-down",
            "volume-create",
            "volume-delete",
            "volume-prune",
        ],
    }
    plan["restore_plan_sha256"] = _canonical_sha256(
        {key: value for key, value in plan.items() if key != "generated_at"}
    )
    return plan


def execute_restore(
    contract: dict[str, Any],
    plan: dict[str, Any],
    *,
    runtime: RestoreRuntime,
    output_dir: Path,
    accepted_plan_sha256: str,
    now: datetime | None = None,
) -> dict[str, Any]:
    if accepted_plan_sha256 != plan.get("restore_plan_sha256"):
        raise RestoreError("accepted restore-plan SHA-256 does not match")
    rebuilt = build_restore_plan(contract, runtime=runtime, now=now)
    if rebuilt["restore_plan_sha256"] != plan["restore_plan_sha256"]:
        raise RestoreError("runtime restore plan changed before apply")
    output_dir = output_dir.resolve()
    if output_dir.exists() or not output_dir.parent.is_dir() or output_dir.parent.is_symlink():
        raise RestoreError("restore evidence output must be new under an existing real directory")
    staging = output_dir.parent / f".{output_dir.name}.{plan['operation_id']}.partial"
    if staging.exists():
        raise RestoreError("restore evidence staging directory already exists")

    actual_archive = _validate_artifact(plan["source_archive"], "Grafana source archive")
    if actual_archive != plan["source_archive"] or _validate_archive(
        Path(actual_archive["path"])
    ) != plan["source_inventory"]:
        raise RestoreError("Grafana source archive changed before apply")
    destination = plan["destination_volume"]["name"]
    image = plan["restore_image"]
    runtime.verify_volume_empty(destination, image)
    if runtime.attached_containers(destination):
        raise RestoreError("Grafana destination became attached before restore")
    staging.mkdir(mode=0o700)
    try:
        plan_path = staging / "restore-plan.json"
        with plan_path.open("x", encoding="utf-8") as handle:
            json.dump(plan, handle, indent=2, sort_keys=True)
            handle.write("\n")
        staged_source_path = staging / "source-grafana-data.tar.gz"
        staged_source_artifact = _stage_source_archive(
            plan["source_archive"], staged_source_path, plan["source_inventory"]
        )
        runtime.restore_archive(staged_source_path, destination, image)
        if (
            _validate_artifact(staged_source_artifact, "staged Grafana source archive")
            != staged_source_artifact
            or _validate_archive(staged_source_path) != plan["source_inventory"]
        ):
            raise RestoreError("Grafana source archive changed during restore")

        post_plan = build_restore_plan(contract, runtime=runtime, now=now)
        if post_plan["destination_volume"] != plan["destination_volume"]:
            raise RestoreError("destination identity changed during restore")
        verified_archive = staging / "restored-grafana.tar.gz"
        runtime.archive_volume(destination, verified_archive, image)
        verified_artifact = _validate_artifact(
            {
                "path": str(verified_archive),
                "size_bytes": verified_archive.stat().st_size,
                "sha256": _file_sha256(verified_archive),
            },
            "restored Grafana verification archive",
        )
        verified_artifact["path"] = str(output_dir / "restored-grafana.tar.gz")
        verified_inventory = _validate_restored_archive(
            verified_archive, plan["source_inventory"]
        )
        sqlite_path = staging / "restored-grafana.db"
        _extract_sqlite_for_verification(verified_archive, sqlite_path)
        sqlite_evidence = capture._sqlite_integrity(sqlite_path)
        sqlite_artifact = _validate_artifact(
            {
                "path": str(sqlite_path),
                "size_bytes": sqlite_path.stat().st_size,
                "sha256": _file_sha256(sqlite_path),
            },
            "restored Grafana SQLite evidence",
        )
        sqlite_artifact["path"] = str(output_dir / "restored-grafana.db")
        evidence: dict[str, Any] = {
            "schema": RESTORE_EVIDENCE_SCHEMA,
            "operation_id": plan["operation_id"],
            "completed_at": (now or datetime.now(UTC)).astimezone(UTC).isoformat().replace(
                "+00:00", "Z"
            ),
            "restore_plan_sha256": plan["restore_plan_sha256"],
            "source_manifest_sha256": plan["source_manifest_sha256"],
            "reconciliation_plan_sha256": plan["reconciliation_plan_sha256"],
            "staged_source_archive": {
                **staged_source_artifact,
                "path": str(output_dir / "source-grafana-data.tar.gz"),
            },
            "destination_volume": plan["destination_volume"],
            "restore_image": image,
            "verified_inventory": verified_inventory,
            "verified_archive": verified_artifact,
            "sqlite": {**sqlite_evidence, "artifact": sqlite_artifact},
            "ownership": {"uid": GRAFANA_UID, "gid": GRAFANA_GID, "verified": True},
            "source_containers_stopped_or_started": False,
            "services_recreated": False,
            "volumes_created_or_deleted": False,
            "destination_volume_written": True,
        }
        evidence["restore_evidence_sha256"] = _canonical_sha256(evidence)
        evidence_path = staging / "restore-evidence.json"
        with evidence_path.open("x", encoding="utf-8") as handle:
            json.dump(evidence, handle, indent=2, sort_keys=True)
            handle.write("\n")
        for item in staging.rglob("*"):
            os.chmod(item, 0o500 if item.is_dir() else 0o400)
        os.chmod(staging, 0o500)
        staging.rename(output_dir)
        return evidence
    except Exception:
        # A partial destination must never be auto-cleaned or retried. Preserve
        # evidence and require a newly reviewed empty destination volume.
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--reconciliation-plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--accept-plan-sha256")
    parser.add_argument("--docker-binary", default="docker")
    args = parser.parse_args(argv)
    try:
        contract = load_restore_contract(args.manifest, args.reconciliation_plan)
        runtime = DockerRestoreRuntime(args.docker_binary)
        plan = build_restore_plan(contract, runtime=runtime)
        if not args.apply:
            print(json.dumps(plan, indent=2, sort_keys=True))
            return 0
        if args.output_dir is None or not args.accept_plan_sha256:
            raise RestoreError("--output-dir and --accept-plan-sha256 are required with --apply")
        evidence = execute_restore(
            contract,
            plan,
            runtime=runtime,
            output_dir=args.output_dir,
            accepted_plan_sha256=args.accept_plan_sha256,
        )
    except (OSError, RestoreError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "restore_evidence_sha256": evidence["restore_evidence_sha256"],
                "destination_volume": evidence["destination_volume"]["name"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
