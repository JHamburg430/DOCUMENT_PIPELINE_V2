from __future__ import annotations

from datetime import UTC, datetime
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import tarfile

import pytest

from scripts.maintenance import capture_runtime_volume_evidence as capture
from scripts.maintenance import plan_runtime_volume_reconciliation as reconciliation
from scripts.maintenance import restore_grafana_runtime_volume as restore


NOW = datetime(2026, 10, 22, 18, 0, tzinfo=UTC)
IMAGE = "registry.example/copier@sha256:" + "a" * 64


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _artifact(path: Path) -> dict[str, object]:
    return {"path": str(path.resolve()), "size_bytes": path.stat().st_size, "sha256": _sha(path)}


def _source_archive(tmp_path: Path) -> Path:
    database = tmp_path / "grafana.db"
    connection = sqlite3.connect(database)
    connection.execute("create table dashboard(id integer primary key, title text)")
    connection.execute("insert into dashboard(title) values ('fixture')")
    connection.commit()
    connection.close()
    plugin = tmp_path / "plugin.bin"
    plugin.write_bytes(b"plugin")
    archive_path = tmp_path / "grafana-data.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        archive.add(database, arcname="grafana.db")
        archive.add(plugin, arcname="plugins/plugin.bin")
    return archive_path


def _contract_files(tmp_path: Path) -> tuple[Path, Path, Path]:
    archive_path = _source_archive(tmp_path)
    archive_artifact = _artifact(archive_path)
    inventory = capture._safe_archive_inventory(archive_path)
    request: dict[str, object] = {
        "schema": reconciliation.REQUEST_SCHEMA,
        "operation_id": "runtime-volume-capture-20261022",
        "compose_project": "compose",
        "captured_at": "2026-10-22T18:00:00Z",
        "copy_image": IMAGE,
        "services": {
            "grafana": {
                "container": "compose-grafana-1",
                "source_kind": "container-layer",
                "source_volume": None,
                "destination_volume": "grafana-destination",
                "mount_target": "/var/lib/grafana",
            }
        },
        "preservation_evidence": {
            "grafana": {
                "method": "grafana-database-backup",
                "backup_artifact": archive_artifact,
                "source_inventory": inventory,
                "restore_verification_required": True,
            }
        },
    }
    request["request_sha256"] = restore._canonical_sha256(request)
    request_path = tmp_path / "request.json"
    request_path.write_text(json.dumps(request), encoding="utf-8")
    request_artifact = _artifact(request_path)
    source_container = {
        "name": "compose-grafana-1",
        "id": "sha256:grafana-source",
        "running": False,
        "source_volume": None,
        "mount_target": "/var/lib/grafana",
    }
    destination_identity = {
        "name": "grafana-destination",
        "driver": "local",
        "scope": "local",
        "mountpoint": "/var/lib/docker/volumes/grafana-destination/_data",
        "labels": {},
        "options": {},
        "created_at": "",
    }
    destination_identity["identity_sha256"] = restore._canonical_sha256(destination_identity)
    manifest: dict[str, object] = {
        "schema": capture.MANIFEST_SCHEMA,
        "operation_id": request["operation_id"],
        "captured_at": request["captured_at"],
        "capture_plan_sha256": "b" * 64,
        "runtime_identities": {
            "grafana": {
                "container": source_container,
                "source_kind": "container-layer",
                "source_volume": None,
                "destination_volume": destination_identity,
                "mount_target": "/var/lib/grafana",
            }
        },
        "request": request_artifact,
        "request_sha256": request["request_sha256"],
        "artifacts": {"grafana_data": archive_artifact},
        "grafana_sqlite": {"integrity_check": "ok", "page_count": 2, "user_version": 0},
        "grafana_restore": {"execution_supported": False},
        "live_services_changed": ["redis:SAVE"],
        "source_containers_stopped_or_started": False,
        "source_volume_writes": ["redis:/data/dump.rdb via authenticated SAVE"],
        "destination_volumes_verified_empty": ["grafana-destination"],
    }
    manifest["manifest_sha256"] = restore._canonical_sha256(manifest)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    operation = {
        "service": "grafana",
        "action": "reviewed-backup-restore-required",
        "source_backup": archive_artifact,
        "destination_volume": "grafana-destination",
        "argv": ["docker", "run", IMAGE],
    }
    recon_plan: dict[str, object] = {
        "schema": reconciliation.PLAN_SCHEMA,
        "operation_id": request["operation_id"],
        "generated_at": "2026-10-22T18:01:00Z",
        "dry_run": True,
        "execution_supported": False,
        "services": {
            "grafana": {
                "container": source_container,
                "source_volume": {
                    "kind": "container-layer",
                    "container_id": "sha256:grafana-source",
                    "path": "/var/lib/grafana",
                },
                "destination_volume": destination_identity,
            }
        },
        "operations": [operation],
    }
    recon_plan["plan_sha256"] = restore._canonical_sha256(recon_plan)
    recon_path = tmp_path / "reconciliation-plan.json"
    recon_path.write_text(json.dumps(recon_plan), encoding="utf-8")
    return manifest_path, recon_path, archive_path


class RuntimeFixture:
    def __init__(
        self,
        *,
        running: bool = False,
        nonempty: bool = False,
        image_repo_digests: list[str] | None = None,
    ) -> None:
        self.running = running
        self.nonempty = nonempty
        self.image_repo_digests = image_repo_digests if image_repo_digests is not None else [IMAGE]
        self.calls: list[tuple[object, ...]] = []
        self.source_archive: Path | None = None

    def inspect_image(self, reference: str) -> dict[str, object]:
        return {"Id": "sha256:" + "f" * 64, "RepoDigests": self.image_repo_digests}

    def inspect_container(self, name: str) -> dict[str, object]:
        return {
            "Id": "sha256:grafana-source",
            "State": {"Running": self.running, "Restarting": False},
            "Mounts": [],
        }

    def inspect_volume(self, name: str) -> dict[str, object]:
        return {
            "Name": name,
            "Scope": "local",
            "Driver": "local",
            "Mountpoint": f"/var/lib/docker/volumes/{name}/_data",
            "Labels": {},
            "Options": None,
        }

    def attached_containers(self, volume: str) -> list[str]:
        return []

    def verify_volume_empty(self, volume: str, image: str) -> None:
        self.calls.append(("verify-empty", volume, image))
        if self.nonempty:
            raise restore.RestoreError("destination is not empty")

    def restore_archive(self, archive: Path, volume: str, image: str) -> None:
        self.calls.append(("restore", str(archive), volume, image))
        self.source_archive = archive

    def archive_volume(self, volume: str, destination: Path, image: str) -> None:
        self.calls.append(("archive", volume, str(destination), image))
        assert self.source_archive is not None
        with tarfile.open(self.source_archive, "r:*") as source, tarfile.open(
            destination, "w:gz"
        ) as target:
            for member in source.getmembers():
                if member.isdir():
                    data = None
                    mode = 0o700
                else:
                    extracted = source.extractfile(member)
                    data = extracted.read() if extracted else b""
                    mode = 0o700 if member.name.endswith("plugin.bin") else 0o600
                copied = tarfile.TarInfo(member.name)
                copied.type = member.type
                copied.size = len(data or b"")
                copied.uid = restore.GRAFANA_UID
                copied.gid = restore.GRAFANA_GID
                copied.mode = mode
                target.addfile(copied, io.BytesIO(data) if data is not None else None)


def test_restore_dry_run_binds_capture_reconciliation_and_runtime(tmp_path: Path) -> None:
    manifest, reconciliation_plan, _archive = _contract_files(tmp_path)
    contract = restore.load_restore_contract(manifest, reconciliation_plan)
    runtime = RuntimeFixture()

    plan = restore.build_restore_plan(contract, runtime=runtime, now=NOW)

    assert plan["dry_run"] is True
    assert plan["apply_required"] is True
    assert plan["destination_volume"]["name"] == "grafana-destination"
    assert plan["restore_image"] == IMAGE
    assert plan["grafana_identity"] == {"uid": 472, "gid": 472}
    assert runtime.calls == []


def test_apply_requires_checksum_then_verifies_inventory_ownership_and_sqlite(
    tmp_path: Path,
) -> None:
    manifest, reconciliation_plan, _archive = _contract_files(tmp_path)
    contract = restore.load_restore_contract(manifest, reconciliation_plan)
    runtime = RuntimeFixture()
    plan = restore.build_restore_plan(contract, runtime=runtime, now=NOW)

    with pytest.raises(restore.RestoreError, match="does not match"):
        restore.execute_restore(
            contract,
            plan,
            runtime=runtime,
            output_dir=tmp_path / "bad-output",
            accepted_plan_sha256="0" * 64,
            now=NOW,
        )
    assert runtime.calls == []

    output = tmp_path / "restore-evidence"
    evidence = restore.execute_restore(
        contract,
        plan,
        runtime=runtime,
        output_dir=output,
        accepted_plan_sha256=plan["restore_plan_sha256"],
        now=NOW,
    )

    assert evidence["ownership"] == {"uid": 472, "gid": 472, "verified": True}
    assert evidence["sqlite"]["integrity_check"] == "ok"
    assert evidence["verified_inventory"] == plan["source_inventory"]
    assert evidence["destination_volume_written"] is True
    assert evidence["staged_source_archive"]["sha256"] == plan["source_archive"]["sha256"]
    assert evidence["source_containers_stopped_or_started"] is False
    assert (output / "restore-evidence.json").is_file()
    assert (output.stat().st_mode & 0o777) == 0o500


def test_nonempty_destination_or_running_source_fails_closed(tmp_path: Path) -> None:
    manifest, reconciliation_plan, _archive = _contract_files(tmp_path)
    contract = restore.load_restore_contract(manifest, reconciliation_plan)
    with pytest.raises(restore.RestoreError, match="must remain stopped"):
        restore.build_restore_plan(contract, runtime=RuntimeFixture(running=True), now=NOW)

    runtime = RuntimeFixture(nonempty=True)
    plan = restore.build_restore_plan(contract, runtime=runtime, now=NOW)
    with pytest.raises(restore.RestoreError, match="not empty"):
        restore.execute_restore(
            contract,
            plan,
            runtime=runtime,
            output_dir=tmp_path / "restore-evidence",
            accepted_plan_sha256=plan["restore_plan_sha256"],
            now=NOW,
        )
    assert not any(call[0] == "restore" for call in runtime.calls)


def test_unsafe_archive_and_tampered_contract_are_rejected(tmp_path: Path) -> None:
    manifest_path, reconciliation_plan, archive_path = _contract_files(tmp_path)
    with tarfile.open(archive_path, "w:gz") as archive:
        link = tarfile.TarInfo("unsafe-link")
        link.type = tarfile.SYMTYPE
        link.linkname = "/etc/passwd"
        archive.addfile(link)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["artifacts"]["grafana_data"] = _artifact(archive_path)
    manifest["manifest_sha256"] = restore._canonical_sha256(
        {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    )
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(restore.RestoreError):
        restore.load_restore_contract(manifest_path, reconciliation_plan)


def test_duplicate_archive_paths_and_unbound_local_digest_are_rejected(tmp_path: Path) -> None:
    duplicate = tmp_path / "duplicate.tar.gz"
    payload = b"not a database"
    with tarfile.open(duplicate, "w:gz") as archive:
        for _ in range(2):
            member = tarfile.TarInfo("grafana.db")
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))
    with pytest.raises(restore.RestoreError, match="duplicate path"):
        restore._validate_archive(duplicate)

    contract_dir = tmp_path / "contract"
    contract_dir.mkdir()
    manifest, reconciliation_plan, _archive = _contract_files(contract_dir)
    contract = restore.load_restore_contract(manifest, reconciliation_plan)
    with pytest.raises(restore.RestoreError, match="not bound"):
        restore.build_restore_plan(
            contract,
            runtime=RuntimeFixture(image_repo_digests=[]),
            now=NOW,
        )


def test_restore_helper_is_digest_bound_network_disabled_and_minimally_capable() -> None:
    runtime = restore.DockerRestoreRuntime("docker")
    observed: list[list[str]] = []
    runtime._run = lambda argv: observed.append(argv) or ""  # type: ignore[method-assign]

    runtime.restore_archive(Path("/secure/grafana.tar.gz"), "grafana-destination", IMAGE)

    argv = observed[0]
    assert "--network=none" in argv
    assert "--read-only" in argv
    assert "--cap-drop=ALL" in argv
    assert "--cap-add=CHOWN" in argv
    assert IMAGE in argv
    assert "grafana-destination" in " ".join(argv)
