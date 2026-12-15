from __future__ import annotations

from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import tarfile

import pytest

from scripts.maintenance import capture_runtime_volume_evidence as capture
from scripts.maintenance import plan_runtime_volume_reconciliation as reconciliation


NOW = datetime(2026, 10, 22, 16, 0, tzinfo=UTC)


def _spec() -> dict[str, object]:
    return {
        "schema": capture.SPEC_SCHEMA,
        "operation_id": "runtime-volume-capture-20261022",
        "compose_project": "compose",
        "capture_image": "registry.example/capture@sha256:" + "a" * 64,
        "copy_image": "registry.example/copier@sha256:" + "b" * 64,
        "redis_tls": False,
        "services": {
            "redis": {
                "container": "compose-redis-1",
                "source_kind": "volume",
                "source_volume": "redis-source",
                "destination_volume": "redis-source",
                "mount_target": "/data",
            },
            "prometheus": {
                "container": "compose-prometheus-1",
                "source_kind": "volume",
                "source_volume": "prometheus-source",
                "destination_volume": "prometheus-source",
                "mount_target": "/prometheus",
            },
            "grafana": {
                "container": "compose-grafana-1",
                "source_kind": "container-layer",
                "source_volume": None,
                "destination_volume": "grafana-destination",
                "mount_target": "/var/lib/grafana",
            },
        },
    }


class RuntimeFixture:
    def __init__(
        self,
        *,
        corrupt_grafana: bool = False,
        prometheus_running: bool = False,
        nonempty_grafana_wal: bool = False,
    ) -> None:
        self.corrupt_grafana = corrupt_grafana
        self.prometheus_running = prometheus_running
        self.nonempty_grafana_wal = nonempty_grafana_wal
        self.mutations: list[tuple[object, ...]] = []
        self.inspections: list[tuple[str, str]] = []

    def inspect_image(self, reference: str) -> dict[str, object]:
        self.inspections.append(("image", reference))
        return {"Id": "sha256:" + "f" * 64, "RepoDigests": [reference]}

    def inspect_volume(self, name: str) -> dict[str, object]:
        self.inspections.append(("volume", name))
        return {
            "Name": name,
            "Scope": "local",
            "Driver": "local",
            "Mountpoint": f"/var/lib/docker/volumes/{name}/_data",
            "Labels": {},
            "Options": None,
        }

    def inspect_container(self, name: str) -> dict[str, object]:
        self.inspections.append(("container", name))
        running = name == "compose-redis-1" or (
            name == "compose-prometheus-1" and self.prometheus_running
        )
        mounts: list[dict[str, str]] = []
        if name == "compose-redis-1":
            mounts = [{"Type": "volume", "Name": "redis-source", "Destination": "/data"}]
        elif name == "compose-prometheus-1":
            mounts = [
                {
                    "Type": "volume",
                    "Name": "prometheus-source",
                    "Destination": "/prometheus",
                }
            ]
        return {
            "Id": f"sha256:{name}",
            "State": {"Running": running, "Restarting": False},
            "Mounts": mounts,
        }

    def attached_containers(self, volume: str) -> list[str]:
        self.inspections.append(("attachments", volume))
        return []

    def redis_command(
        self, container: str, password: str, command: list[str], *, tls: bool
    ) -> str:
        self.mutations.append(("redis", container, tuple(command), tls, password))
        if command == ["SAVE"]:
            return "OK\n"
        if command == ["INFO", "persistence"]:
            return (
                "# Persistence\n"
                "rdb_changes_since_last_save:0\n"
                "rdb_last_bgsave_status:ok\n"
                "rdb_last_save_time:1792684800\n"
                "aof_enabled:0\n"
            )
        if command[0] == "LLEN":
            return "0\n"
        raise AssertionError(command)

    def copy_from_container(self, container: str, source: str, destination: Path) -> None:
        self.mutations.append(("copy", container, source, str(destination)))
        if source == "/data/dump.rdb":
            destination.write_bytes(b"REDIS0011-fixture")
            return
        if source == "/var/lib/grafana/.":
            database = destination / "grafana.db"
            if self.corrupt_grafana:
                database.write_bytes(b"not-sqlite")
                return
            connection = sqlite3.connect(database)
            connection.execute("create table dashboard(id integer primary key, title text)")
            connection.execute("insert into dashboard(title) values ('fixture')")
            connection.commit()
            connection.close()
            if self.nonempty_grafana_wal:
                (destination / "grafana.db-wal").write_bytes(b"uncheckpointed")
            (destination / "plugins").mkdir()
            (destination / "plugins" / "manifest.txt").write_text("fixture\n", encoding="utf-8")
            return
        raise AssertionError(source)

    def archive_volume(self, volume: str, destination: Path, image: str) -> None:
        self.mutations.append(("archive", volume, str(destination), image))
        source = destination.parent / "fixture-tsdb"
        source.mkdir()
        (source / "chunks").mkdir()
        (source / "chunks" / "000001").write_bytes(b"prometheus-block")
        with tarfile.open(destination, "w:gz") as archive:
            archive.add(source / "chunks" / "000001", arcname="chunks/000001")

    def verify_volume_empty(self, volume: str, image: str) -> None:
        self.mutations.append(("verify-empty", volume, image))


class DatabaseFixture:
    def active_job_evidence(self) -> dict[str, object]:
        return {
            "active_ingest_jobs": 0,
            "active_embed_jobs": 0,
            "active_reindex_jobs": 0,
            "outstanding_ids": [],
        }


def test_dry_run_inspects_exact_identities_without_operational_mutation() -> None:
    runtime = RuntimeFixture()

    plan = capture.build_capture_plan(_spec(), runtime=runtime, now=NOW)

    assert plan["dry_run"] is True
    assert plan["apply_required"] is True
    assert plan["services"]["redis"]["source_volume"]["name"] == "redis-source"
    assert plan["services"]["grafana"]["source_kind"] == "container-layer"
    assert "grafana-restore" in plan["forbidden_operations"]
    assert runtime.mutations == []


def test_capture_requires_exact_accepted_plan_hash_before_save(tmp_path: Path) -> None:
    runtime = RuntimeFixture()
    spec = _spec()
    plan = capture.build_capture_plan(spec, runtime=runtime, now=NOW)

    with pytest.raises(capture.CaptureError, match="does not match"):
        capture.capture_evidence(
            spec,
            plan,
            runtime=runtime,
            database=DatabaseFixture(),
            redis_password="fixture-secret",
            output_dir=tmp_path / "capture",
            accepted_plan_sha256="0" * 64,
            now=NOW,
        )

    assert runtime.mutations == []


def test_apply_captures_checksummed_artifacts_and_inert_restore_instructions(
    tmp_path: Path,
) -> None:
    runtime = RuntimeFixture()
    spec = _spec()
    plan = capture.build_capture_plan(spec, runtime=runtime, now=NOW)
    output = tmp_path / "capture"

    manifest = capture.capture_evidence(
        spec,
        plan,
        runtime=runtime,
        database=DatabaseFixture(),
        redis_password="fixture-secret",
        output_dir=output,
        accepted_plan_sha256=plan["capture_plan_sha256"],
        now=NOW,
    )

    assert manifest["live_services_changed"] == ["redis:SAVE"]
    assert manifest["runtime_identities"]["grafana"]["container"]["id"] == (
        "sha256:compose-grafana-1"
    )
    assert manifest["source_containers_stopped_or_started"] is False
    assert manifest["source_volume_writes"] == [
        "redis:/data/dump.rdb via authenticated SAVE"
    ]
    assert manifest["destination_volumes_verified_empty"] == ["grafana-destination"]
    assert manifest["grafana_sqlite"]["integrity_check"] == "ok"
    assert manifest["grafana_sqlite"]["sidecars"] == {}
    assert manifest["grafana_restore"]["execution_supported"] is False
    assert len(manifest["manifest_sha256"]) == 64
    assert (output / "redis" / "dump.rdb").is_file()
    assert (output / "prometheus" / "prometheus-tsdb.tar.gz").is_file()
    assert (output / "grafana" / "grafana-data.tar.gz").is_file()
    request_path = output / "runtime-volume-reconciliation-request.json"
    request = json.loads(request_path.read_text(encoding="utf-8"))
    assert request["redis_evidence"]["queues"] == {"ingest": 0, "embed": 0, "reindex": 0}
    assert request["redis_evidence"]["accounting"]["redis_outstanding_ids_sha256"] == hashlib.sha256(
        b"[]"
    ).hexdigest()
    assert request["preservation_evidence"]["grafana"]["backup_artifact"]["path"].startswith(
        str(output)
    )
    assert reconciliation._validate_redis_evidence(request["redis_evidence"])["queues"] == {
        "ingest": 0,
        "embed": 0,
        "reindex": 0,
    }
    assert set(
        reconciliation._validate_preservation(request["preservation_evidence"])
    ) == {"prometheus", "grafana"}
    assert (output.stat().st_mode & 0o777) == 0o500
    assert (request_path.stat().st_mode & 0o777) == 0o400


def test_stopped_state_and_sqlite_integrity_fail_closed(tmp_path: Path) -> None:
    with pytest.raises(capture.CaptureError, match="must be stopped"):
        capture.build_capture_plan(_spec(), runtime=RuntimeFixture(prometheus_running=True), now=NOW)

    runtime = RuntimeFixture(corrupt_grafana=True)
    spec = _spec()
    plan = capture.build_capture_plan(spec, runtime=runtime, now=NOW)
    with pytest.raises(capture.CaptureError, match="SQLite integrity"):
        capture.capture_evidence(
            spec,
            plan,
            runtime=runtime,
            database=DatabaseFixture(),
            redis_password="fixture-secret",
            output_dir=tmp_path / "capture",
            accepted_plan_sha256=plan["capture_plan_sha256"],
            now=NOW,
        )

    runtime = RuntimeFixture(nonempty_grafana_wal=True)
    plan = capture.build_capture_plan(spec, runtime=runtime, now=NOW)
    with pytest.raises(capture.CaptureError, match="nonempty grafana.db-wal"):
        capture.capture_evidence(
            spec,
            plan,
            runtime=runtime,
            database=DatabaseFixture(),
            redis_password="fixture-secret",
            output_dir=tmp_path / "wal-capture",
            accepted_plan_sha256=plan["capture_plan_sha256"],
            now=NOW,
        )


def test_capture_plan_checksum_is_stable_across_dry_run_and_apply_times() -> None:
    first = capture.build_capture_plan(_spec(), runtime=RuntimeFixture(), now=NOW)
    second = capture.build_capture_plan(
        _spec(),
        runtime=RuntimeFixture(),
        now=NOW.replace(minute=NOW.minute + 1),
    )

    assert first["generated_at"] != second["generated_at"]
    assert first["capture_plan_sha256"] == second["capture_plan_sha256"]


def test_redis_password_is_sent_only_via_stdin(monkeypatch: pytest.MonkeyPatch) -> None:
    observed: dict[str, object] = {}

    def fake_run(argv, **kwargs):
        observed["argv"] = argv
        observed["input"] = kwargs.get("input")
        return subprocess.CompletedProcess(argv, 0, stdout="OK\n", stderr="")

    monkeypatch.setattr(capture.subprocess, "run", fake_run)
    runtime = capture.DockerRuntime("docker")

    assert runtime.redis_command("compose-redis-1", "super-secret", ["PING"], tls=False) == "OK\n"
    assert "super-secret" not in " ".join(observed["argv"])
    assert observed["input"] == "super-secret\n"
