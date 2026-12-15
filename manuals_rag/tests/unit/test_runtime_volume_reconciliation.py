from __future__ import annotations

import copy
from datetime import UTC, datetime, timedelta
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from scripts.maintenance import plan_runtime_volume_reconciliation as planner


ROOT = Path(__file__).resolve().parents[2]
LOCAL_COMPOSE = ROOT / "infra" / "compose" / "docker-compose.yml"
PRODUCTION_COMPOSE = ROOT / "infra" / "compose" / "docker-compose.production.yml"
NOW = datetime(2026, 10, 22, 12, 0, tzinfo=UTC)
EMPTY_IDS_SHA256 = hashlib.sha256(b"[]").hexdigest()


def _artifact(tmp_path: Path, name: str, contents: bytes) -> dict[str, object]:
    path = tmp_path / name
    path.write_bytes(contents)
    return {
        "path": str(path),
        "size_bytes": len(contents),
        "sha256": hashlib.sha256(contents).hexdigest(),
    }


def _request(tmp_path: Path, *, copy_volumes: bool = False) -> dict[str, object]:
    services: dict[str, object] = {}
    for service, policy in planner.SERVICE_POLICY.items():
        source = f"manuals-live-{service}"
        services[service] = {
            "container": f"manuals-{service}-1",
            "source_kind": "volume",
            "source_volume": source,
            "destination_volume": f"manuals-target-{service}" if copy_volumes else source,
            "mount_target": policy["mount_target"],
        }
    return {
        "schema": planner.REQUEST_SCHEMA,
        "operation_id": "runtime-volume-reconcile-20261022",
        "compose_project": "manuals-rag",
        "captured_at": (NOW - timedelta(minutes=1)).isoformat().replace("+00:00", "Z"),
        "copy_image": (
            "registry.example/manuals-volume-copier@sha256:" + "a" * 64
            if copy_volumes
            else ""
        ),
        "services": services,
        "redis_evidence": {
            "save": {
                "rdb_last_bgsave_status": "ok",
                "rdb_changes_since_last_save": 0,
                "rdb_last_save_time": 1792666740,
                "aof_enabled": True,
                "aof_last_write_status": "ok",
            },
            "data_inventory": {
                "file_count": 2,
                "total_bytes": 4096,
                "sha256": "b" * 64,
            },
            "queues": {"ingest": 0, "embed": 0, "reindex": 0},
            "active_jobs": {
                "active_ingest_jobs": 0,
                "active_embed_jobs": 0,
                "active_reindex_jobs": 0,
            },
            "accounting": {
                "matched": True,
                "outstanding_count": 0,
                "redis_outstanding_ids_sha256": EMPTY_IDS_SHA256,
                "postgres_outstanding_ids_sha256": EMPTY_IDS_SHA256,
            },
        },
        "preservation_evidence": {
            "prometheus": {
                "method": "prometheus-tsdb-snapshot",
                "backup_artifact": _artifact(tmp_path, "prometheus-snapshot.tar", b"prom-data"),
                "source_inventory": {
                    "file_count": 4,
                    "total_bytes": 8192,
                    "sha256": "c" * 64,
                },
                "restore_verification_required": True,
            },
            "grafana": {
                "method": "grafana-database-backup",
                "backup_artifact": _artifact(tmp_path, "grafana.db", b"grafana-data"),
                "source_inventory": {
                    "file_count": 2,
                    "total_bytes": 2048,
                    "sha256": "d" * 64,
                },
                "restore_verification_required": True,
            },
        },
    }


class DockerFixture:
    def __init__(self, request: dict[str, object], *, running_service: str | None = None) -> None:
        self.request = request
        self.running_service = running_service
        self.calls: list[list[str]] = []

    def __call__(self, command: list[str]) -> str:
        self.calls.append(command)
        services = self.request["services"]
        if command[1:3] == ["volume", "inspect"]:
            name = command[3]
            return json.dumps(
                [
                    {
                        "Name": name,
                        "Driver": "local",
                        "Scope": "local",
                        "Mountpoint": f"/var/lib/docker/volumes/{name}/_data",
                        "CreatedAt": "2026-10-01T00:00:00Z",
                        "Labels": {"manuals-rag.test": "fixture"},
                        "Options": None,
                    }
                ]
            )
        if command[1:3] == ["container", "inspect"]:
            container = command[3]
            service = next(
                name for name, item in services.items() if item["container"] == container
            )
            item = services[service]
            mounts = []
            if item["source_kind"] == "volume":
                mounts.append(
                    {
                        "Type": "volume",
                        "Name": item["source_volume"],
                        "Destination": item["mount_target"],
                    }
                )
            return json.dumps(
                [
                    {
                        "Id": f"sha256:{service}",
                        "State": {
                            "Running": service == self.running_service,
                            "Restarting": False,
                        },
                        "HostConfig": {"RestartPolicy": {"Name": "unless-stopped"}},
                        "Mounts": mounts,
                    }
                ]
            )
        if command[1:4] == ["container", "ls", "--all"]:
            return ""
        raise AssertionError(f"unexpected command: {command}")


def test_compose_persists_runtime_state_and_production_uses_external_identities() -> None:
    local = yaml.safe_load(LOCAL_COMPOSE.read_text(encoding="utf-8"))
    production = yaml.safe_load(PRODUCTION_COMPOSE.read_text(encoding="utf-8"))
    expected = {
        "redis": ("manuals_redis", "/data"),
        "prometheus": ("manuals_prometheus", "/prometheus"),
        "grafana": ("manuals_grafana", "/var/lib/grafana"),
    }
    for service, (volume, target) in expected.items():
        assert f"{volume}:{target}" in local["services"][service]["volumes"]
        assert f"{volume}:{target}" in production["services"][service]["volumes"]
        assert "name" in local["volumes"][volume]
        assert production["volumes"][volume]["external"] is True
        assert "${MANUALS_" in production["volumes"][volume]["name"]
    assert "--save" in local["services"]["redis"]["command"]
    assert "--dbfilename" in local["services"]["redis"]["command"]
    assert "--save 60 1" in production["services"]["redis"]["command"][0]
    assert "--appendonly yes" not in production["services"]["redis"]["command"][0]


def test_reuse_plan_is_inert_and_emits_exact_compose_environment(tmp_path: Path) -> None:
    request = _request(tmp_path)
    docker = DockerFixture(request)

    plan = planner.build_reconciliation_plan(request, runner=docker, now=NOW)

    assert plan["dry_run"] is True
    assert plan["execution_supported"] is False
    assert set(plan["compose_environment"]) == {
        "MANUALS_REDIS_VOLUME_NAME",
        "MANUALS_PROMETHEUS_VOLUME_NAME",
        "MANUALS_GRAFANA_VOLUME_NAME",
    }
    assert all(item["action"] == "bind-existing-volume" for item in plan["operations"])
    assert "data-copy" in plan["prohibited_automatic_actions"]
    assert len(plan["plan_sha256"]) == 64
    assert not any(command[1:3] == ["container", "ls"] for command in docker.calls)


def test_copy_plan_requires_existing_unattached_destinations_and_pinned_copier(
    tmp_path: Path,
) -> None:
    request = _request(tmp_path, copy_volumes=True)
    docker = DockerFixture(request)

    plan = planner.build_reconciliation_plan(request, runner=docker, now=NOW)

    assert all(item["action"] == "reviewed-copy-required" for item in plan["operations"])
    for operation in plan["operations"]:
        argv = operation["argv"]
        assert "--network=none" in argv
        assert "--read-only" in argv
        assert "--cap-drop=ALL" in argv
        assert "--require-empty-destination" in argv
        assert "@sha256:" in " ".join(argv)
        assert operation["post_copy_verification"]["require_exact_inventory_sha256"]

    unsafe = copy.deepcopy(request)
    unsafe["copy_image"] = "alpine:latest"
    with pytest.raises(planner.ReconciliationError, match="immutable"):
        planner.build_reconciliation_plan(unsafe, runner=DockerFixture(unsafe), now=NOW)


def test_grafana_container_layer_requires_verified_backup_restore_plan(tmp_path: Path) -> None:
    request = _request(tmp_path, copy_volumes=True)
    request["services"]["grafana"]["source_kind"] = "container-layer"
    request["services"]["grafana"]["source_volume"] = None
    docker = DockerFixture(request)

    plan = planner.build_reconciliation_plan(request, runner=docker, now=NOW)

    grafana = next(item for item in plan["operations"] if item["service"] == "grafana")
    assert grafana["action"] == "reviewed-backup-restore-required"
    assert grafana["source_container_path"]["path"] == "/var/lib/grafana"
    assert "--restore-backup=/backup/source" in grafana["argv"]


def test_running_container_or_nonempty_queue_fails_closed(tmp_path: Path) -> None:
    request = _request(tmp_path)
    with pytest.raises(planner.ReconciliationError, match="must be stopped"):
        planner.build_reconciliation_plan(
            request, runner=DockerFixture(request, running_service="redis"), now=NOW
        )

    request = _request(tmp_path)
    request["redis_evidence"]["queues"]["ingest"] = 1
    with pytest.raises(planner.ReconciliationError, match="queues must be empty"):
        planner.build_reconciliation_plan(request, runner=DockerFixture(request), now=NOW)


def test_clean_rdb_evidence_allows_preexisting_non_aof_redis(tmp_path: Path) -> None:
    request = _request(tmp_path)
    request["redis_evidence"]["save"]["aof_enabled"] = False
    request["redis_evidence"]["save"]["aof_last_write_status"] = "not-applicable"

    plan = planner.build_reconciliation_plan(request, runner=DockerFixture(request), now=NOW)

    assert plan["redis_evidence"]["save"]["aof_enabled"] is False
    assert plan["redis_evidence"]["save"]["rdb_changes_since_last_save"] == 0


def test_stale_or_tampered_preservation_evidence_fails_closed(tmp_path: Path) -> None:
    request = _request(tmp_path)
    request["captured_at"] = (NOW - timedelta(hours=1)).isoformat()
    with pytest.raises(planner.ReconciliationError, match="stale"):
        planner.build_reconciliation_plan(request, runner=DockerFixture(request), now=NOW)

    request = _request(tmp_path)
    request["preservation_evidence"]["grafana"]["backup_artifact"]["sha256"] = "f" * 64
    with pytest.raises(planner.ReconciliationError, match="SHA-256 mismatch"):
        planner.build_reconciliation_plan(request, runner=DockerFixture(request), now=NOW)
