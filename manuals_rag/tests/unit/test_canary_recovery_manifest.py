from __future__ import annotations

import copy
import json
import urllib.error
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from scripts.maintenance import canary_backup_manifest as backup
from scripts.maintenance import execute_canary_restore_rehearsal as executor
from scripts.maintenance import plan_canary_restore as restore
from scripts.maintenance import provision_isolated_restore_target as isolated


RUN_ID = "229a9a0f-6082-4d84-b0b1-853bcbe401ec"
DOCUMENT_ID = "f4abba24-7eb8-47de-b75b-e413b71eb019"
VERSION_ID = "b77adecc-4bdb-410c-9400-cbed206dabe5"
PROVISIONING_ASSETS = {"compose_sha256": "a" * 64, "env_sha256": "b" * 64}
QDRANT_API_KEY = "fixture-qdrant-key-" + ("q" * 48)


def _artifact(path: str, marker: str) -> dict[str, object]:
    return {"path": path, "size_bytes": 10, "sha256": marker * 64}


def _spec() -> dict[str, object]:
    corpus = "manuals_prod_smoke"
    base = f"manuals_{corpus}"
    source_sha = "1" * 64
    artifact_sha = "2" * 64
    return {
        "scope": {
            "run_id": RUN_ID,
            "document_id": DOCUMENT_ID,
            "version_id": VERSION_ID,
            "corpus_id": corpus,
        },
        "gates": {
            "canary_status": "completed",
            "run_document_version_verified": True,
            "workers_quiesced": True,
            "active_ingest_jobs": 0,
            "active_embed_jobs": 0,
            "active_reindex_jobs": 0,
            "ingest_queue_depth": 0,
            "embed_queue_depth": 0,
            "reindex_queue_depth": 0,
            "captured_at": "2026-10-22T01:02:03Z",
        },
        "stores": {
            "postgres": {
                "database": "manuals_rag",
                "dump_format": "custom",
                "dump": _artifact("postgres/postgres.dump", "3"),
                "inventory": _artifact("postgres/inventory.json", "4"),
                "row_counts": {table: index + 1 for index, table in enumerate(backup.REQUIRED_POSTGRES_TABLES)},
            },
            "qdrant": {
                "bm25_enabled": True,
                "collections": [
                    {
                        "role": role,
                        "name": name,
                        "exists": True,
                        "point_count": index + 1,
                        "snapshot": _artifact(f"qdrant/{role}.snapshot", str(5 + index)),
                        "inventory": _artifact(f"qdrant/{role}.json", ("8", "9", "a")[index]),
                    }
                    for index, (role, name) in enumerate(
                        [
                            ("dense", base),
                            ("document_metadata", f"{base}_document_metadata"),
                            ("bm25", f"{base}_bm25"),
                        ]
                    )
                ],
            },
            "minio": {
                "buckets": [
                    {
                        "role": "source",
                        "name": "manuals-originals",
                        "objects": [{"key": "sha256/source.pdf", "size_bytes": 20, "sha256": source_sha}],
                    },
                    {
                        "role": "artifact",
                        "name": "manuals-artifacts",
                        "objects": [{"key": "artifacts-sha256/doc.json", "size_bytes": 30, "sha256": artifact_sha}],
                    },
                ],
                "references": [
                    {"role": "source", "key": "sha256/source.pdf", "sha256": source_sha},
                    {"role": "artifact", "key": "artifacts-sha256/doc.json", "sha256": artifact_sha},
                ],
            },
            "redis": {"included": False, "restore": False},
        },
        "runtime": {
            "source_revision": "a03c001b3a0abcf184cb6a7ccc67b57ece4cd075",
            "source_tree_sha256": "b" * 64,
            "compose_config": _artifact("runtime/compose-config.yaml", "c"),
            "source_environment": {
                "compose_project": "compose",
                "endpoints": {
                    "postgres": "postgresql://postgres:5432/manuals_rag",
                    "qdrant": "http://qdrant:6333",
                    "minio": "http://minio:9000",
                },
                "volumes": ["compose_manuals_pgdata", "compose_manuals_qdrant", "compose_manuals_minio"],
            },
            "images": [
                {"service": "postgres", "reference": "postgres:16-alpine", "digest": f"sha256:{'d' * 64}"},
                {"service": "qdrant", "reference": "qdrant/qdrant", "digest": f"sha256:{'e' * 64}"},
                {"service": "minio", "reference": "minio/minio", "digest": f"sha256:{'f' * 64}"},
            ],
            "models": [{"name": "embedding", "digest": "model-sha256:fixture"}],
        },
    }


def _target() -> dict[str, object]:
    return {
        "compose_project": "manuals-rollback-drill-20261022",
        "confirmed_disposable": True,
        "endpoints": {
            "postgres": "postgresql://127.0.0.1:25433/manuals_rag_restore_drill",
            "qdrant": "http://127.0.0.1:26333",
            "minio": "http://127.0.0.1:29000",
            "redis": "redis://127.0.0.1:26379",
        },
        "postgres_database": "manuals_rag_restore_drill",
        "volumes": {
            "postgres": "rollback_drill_pgdata",
            "qdrant": "rollback_drill_qdrant",
            "minio": "rollback_drill_minio",
        },
        "redis": {"restore": False, "initial_state": "empty"},
    }


def _attestation(target: dict[str, object]) -> dict[str, object]:
    isolation_id = "isolation-4d189849-53a9-46b6-8617-29025f7d252a"
    issued = datetime.now(UTC).replace(microsecond=0) - timedelta(minutes=1)
    value: dict[str, object] = {
        "schema": executor.ATTESTATION_SCHEMA,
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
    value["attestation_sha256"] = backup.payload_sha256(value)
    return value


def _executable_fixture() -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    manifest = backup.build_backup_manifest(_spec())
    restore_plan = restore.build_restore_plan(manifest, _target())
    attestation = _attestation(restore_plan["target"])
    return manifest, executor.build_executable_plan(manifest, restore_plan, attestation), attestation


class _RestoreAdapterFixture:
    def __init__(self, adapter: str) -> None:
        self.adapter = adapter
        self.calls: list[tuple[dict[str, object], object]] = []
        self.preflights = 0

    def preflight(self) -> None:
        self.preflights += 1

    def restore(self, operation: dict[str, object], source: object) -> dict[str, object]:
        self.calls.append((operation, source))
        return {"adapter": self.adapter, "verified": True}


def test_scope_validation_requires_exact_distinct_uuids() -> None:
    spec = _spec()
    spec["scope"]["version_id"] = DOCUMENT_ID

    with pytest.raises(backup.ManifestValidationError, match="must be distinct"):
        backup.build_backup_manifest(spec)

    spec = _spec()
    spec["scope"]["run_id"] = "not-a-uuid"
    with pytest.raises(backup.ManifestValidationError, match="run_id must be a UUID"):
        backup.build_backup_manifest(spec)


def test_manifest_is_deterministic_and_tamper_evident() -> None:
    first_spec = _spec()
    second_spec = _spec()
    second_spec["stores"]["qdrant"]["collections"].reverse()
    second_spec["stores"]["minio"]["buckets"].reverse()
    second_spec["runtime"]["images"].reverse()

    first = backup.build_backup_manifest(first_spec)
    second = backup.build_backup_manifest(second_spec)

    assert first == second
    assert backup.validate_backup_manifest(first)["manifest_sha256"] == first["manifest_sha256"]

    tampered = copy.deepcopy(first)
    tampered["stores"]["postgres"]["row_counts"]["retrieval_chunks"] += 1
    with pytest.raises(backup.ManifestValidationError, match="checksum mismatch"):
        backup.validate_backup_manifest(tampered)


def test_missing_enabled_bm25_and_missing_minio_reference_fail_closed() -> None:
    missing_bm25 = _spec()
    missing_bm25["stores"]["qdrant"]["collections"] = [
        item for item in missing_bm25["stores"]["qdrant"]["collections"] if item["role"] != "bm25"
    ]
    with pytest.raises(backup.ManifestValidationError, match="missing: bm25"):
        backup.build_backup_manifest(missing_bm25)

    missing_reference = _spec()
    missing_reference["stores"]["minio"]["buckets"][1]["objects"] = []
    with pytest.raises(backup.ManifestValidationError, match="referenced MinIO object is missing"):
        backup.build_backup_manifest(missing_reference)


@pytest.mark.parametrize("unsafe_kind", ["project", "endpoint", "volume"])
def test_restore_refuses_source_or_production_targets(unsafe_kind: str) -> None:
    manifest = backup.build_backup_manifest(_spec())
    target = _target()
    if unsafe_kind == "project":
        target["compose_project"] = "compose"
    elif unsafe_kind == "endpoint":
        target["endpoints"]["qdrant"] = "http://qdrant:6333"
    else:
        target["volumes"]["postgres"] = "compose_manuals_pgdata"

    with pytest.raises(backup.ManifestValidationError):
        restore.build_restore_plan(manifest, target)


def test_restore_plan_is_dry_run_only_and_never_restores_redis() -> None:
    plan = restore.build_restore_plan(backup.build_backup_manifest(_spec()), _target())

    assert plan["dry_run"] is True
    assert plan["execution_supported"] is False
    postgres_step = next(item for item in plan["command_plan"] if item["id"] == "restore-postgres")
    assert "--no-owner" in postgres_step["argv"]
    redis_step = next(item for item in plan["command_plan"] if item["id"] == "verify-empty-redis")
    assert redis_step["restore"] is False
    assert not any("redis" in str(item.get("id")) and "restore-redis" == item.get("id") for item in plan["command_plan"])

    target = _target()
    target["redis"] = {"restore": True, "initial_state": "empty", "snapshot_path": "redis/dump.rdb"}
    with pytest.raises(backup.ManifestValidationError, match="Redis restore is forbidden"):
        restore.build_restore_plan(backup.build_backup_manifest(_spec()), target)


def test_nonzero_queue_or_active_job_blocks_backup_manifest() -> None:
    spec = _spec()
    spec["gates"]["reindex_queue_depth"] = 1
    with pytest.raises(backup.ManifestValidationError, match="reindex_queue_depth must be zero"):
        backup.build_backup_manifest(spec)


def test_restore_plan_validator_rejects_tampering_and_execution_flip() -> None:
    manifest = backup.build_backup_manifest(_spec())
    plan = restore.build_restore_plan(manifest, _target())
    assert restore.validate_restore_plan(plan, manifest) == plan

    tampered = copy.deepcopy(plan)
    tampered["execution_supported"] = True
    tampered["plan_sha256"] = backup.payload_sha256(
        {key: value for key, value in tampered.items() if key != "plan_sha256"}
    )
    with pytest.raises(backup.ManifestValidationError, match="dry-run-only"):
        restore.validate_restore_plan(tampered, manifest)


def test_old_dry_run_plan_can_never_be_executed_directly(tmp_path) -> None:
    manifest = backup.build_backup_manifest(_spec())
    plan = restore.build_restore_plan(manifest, _target())

    with pytest.raises(backup.ManifestValidationError, match="separately generated executable-plan"):
        executor.execute_rehearsal(
            manifest,
            plan,
            apply=True,
            accepted_plan_sha256=plan["plan_sha256"],
            ledger_path=tmp_path / "ledger.jsonl",
            target_probe=lambda: {},
        )


def test_executable_contract_is_bound_and_dry_run_never_calls_adapters(tmp_path) -> None:
    manifest, plan, _attested = _executable_fixture()
    calls: list[str] = []

    qdrant_operations = [
        item for item in plan["operations"] if item["executor"] == "authenticated-qdrant-upload"
    ]
    minio_operations = [
        item for item in plan["operations"] if item["executor"] == "authenticated-minio"
    ]
    assert qdrant_operations
    assert minio_operations
    assert all("payload" not in item and "file://" not in str(item) for item in qdrant_operations)
    assert all("argv" not in item and item["objects"] for item in minio_operations)

    result = executor.execute_rehearsal(
        manifest,
        plan,
        command_runner=lambda argv: calls.append("command"),  # type: ignore[arg-type,return-value]
        qdrant_adapter=_RestoreAdapterFixture("qdrant"),
        minio_adapter=_RestoreAdapterFixture("minio"),
        artifact_verifier=lambda manifest, root: calls.append("artifact"),
    )

    assert result["status"] == "dry-run"
    assert result["mutation_attempted"] is False
    assert calls == []
    assert not (tmp_path / "ledger.jsonl").exists()

    tampered = copy.deepcopy(plan)
    tampered["operations"][2]["argv"] = ["sh", "-c", "unsafe"]
    tampered["executable_plan_sha256"] = backup.payload_sha256(
        {key: value for key, value in tampered.items() if key != "executable_plan_sha256"}
    )
    with pytest.raises(backup.ManifestValidationError, match="operations were modified"):
        executor.validate_executable_plan(tampered, manifest)


def test_apply_requires_both_authenticated_store_adapters_before_ledger(tmp_path) -> None:
    manifest, plan, attested = _executable_fixture()
    ledger = tmp_path / "ledger.jsonl"
    with pytest.raises(executor.RehearsalExecutionError, match="authenticated Qdrant"):
        executor.execute_rehearsal(
            manifest,
            plan,
            apply=True,
            accepted_plan_sha256=plan["executable_plan_sha256"],
            ledger_path=ledger,
            target_probe=lambda: attested,
        )
    assert not ledger.exists()

    with pytest.raises(executor.RehearsalExecutionError, match="authenticated MinIO"):
        executor.execute_rehearsal(
            manifest,
            plan,
            apply=True,
            accepted_plan_sha256=plan["executable_plan_sha256"],
            ledger_path=ledger,
            target_probe=lambda: attested,
            qdrant_adapter=_RestoreAdapterFixture("qdrant"),
        )
    assert not ledger.exists()


def test_real_command_adapter_uses_argv_without_a_shell(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class Completed:
        returncode = 0
        stdout = "ok"
        stderr = ""

    def fake_run(argv, **kwargs):
        captured["argv"] = argv
        captured.update(kwargs)
        return Completed()

    monkeypatch.setattr(executor.subprocess, "run", fake_run)
    result = executor.subprocess_runner(["pg_restore", "--version"])

    assert result.returncode == 0
    assert captured["argv"] == ["pg_restore", "--version"]
    assert captured["shell"] is False


def test_apply_requires_exact_accepted_executable_plan_sha(tmp_path) -> None:
    manifest, plan, attested = _executable_fixture()
    with pytest.raises(executor.RehearsalExecutionError, match="exact --accepted-plan-sha256"):
        executor.execute_rehearsal(
            manifest,
            plan,
            apply=True,
            accepted_plan_sha256=plan["source_restore_plan_sha256"],
            ledger_path=tmp_path / "ledger.jsonl",
            target_probe=lambda: attested,
        )


def test_apply_revalidates_every_operation_and_writes_chained_ledger(tmp_path) -> None:
    manifest, plan, attested = _executable_fixture()
    probes: list[int] = []
    artifact_checks: list[int] = []
    command_argv: list[list[str]] = []
    qdrant = _RestoreAdapterFixture("qdrant")
    minio = _RestoreAdapterFixture("minio")

    def command_runner(argv: list[str]) -> executor.CommandResult:
        command_argv.append(argv)
        if "reconcile_ingestion_canary.py" in " ".join(argv):
            return executor.CommandResult(0, json.dumps({"overall_status": "pass", "checks_passed": True}))
        return executor.CommandResult(0)

    result = executor.execute_rehearsal(
        manifest,
        plan,
        apply=True,
        accepted_plan_sha256=plan["executable_plan_sha256"],
        backup_root=tmp_path,
        ledger_path=tmp_path / "ledger.jsonl",
        target_probe=lambda: probes.append(1) or copy.deepcopy(attested),
        command_runner=command_runner,
        qdrant_adapter=qdrant,
        minio_adapter=minio,
        artifact_verifier=lambda checked_manifest, root: artifact_checks.append(1),
    )

    assert result["status"] == "pass"
    assert len(probes) == len(plan["operations"]) + 1
    assert len(artifact_checks) == len(plan["operations"]) + 1
    assert qdrant.preflights == 1
    assert minio.preflights == 1
    assert command_argv and qdrant.calls and minio.calls
    records = [json.loads(line) for line in (tmp_path / "ledger.jsonl").read_text().splitlines()]
    assert records[-1]["event"]["type"] == "rehearsal_succeeded"
    expected_reconciliation_sha = backup.payload_sha256(
        {"overall_status": "pass", "checks_passed": True}
    )
    assert records[-1]["event"]["reconciliation_sha256"] == expected_reconciliation_sha
    reconciliation_success = next(
        record["event"]
        for record in records
        if record["event"].get("operation_id") == "reconcile-restored-canary"
        and record["event"]["type"] == "operation_succeeded"
    )
    assert reconciliation_success["reconciliation_sha256"] == expected_reconciliation_sha
    previous = "0" * 64
    for sequence, record in enumerate(records):
        digest = record.pop("record_sha256")
        assert record["sequence"] == sequence
        assert record["previous_sha256"] == previous
        assert backup.payload_sha256(record) == digest
        previous = digest


def test_apply_stops_on_first_failure_and_never_reaches_reconcile(tmp_path) -> None:
    manifest, plan, attested = _executable_fixture()
    commands: list[list[str]] = []

    def failing_runner(argv: list[str]) -> executor.CommandResult:
        commands.append(argv)
        return executor.CommandResult(9, stderr="injected failure")

    with pytest.raises(executor.RehearsalExecutionError, match="exited 9"):
        executor.execute_rehearsal(
            manifest,
            plan,
            apply=True,
            accepted_plan_sha256=plan["executable_plan_sha256"],
            backup_root=tmp_path,
            ledger_path=tmp_path / "failed-ledger.jsonl",
            target_probe=lambda: copy.deepcopy(attested),
            command_runner=failing_runner,
            qdrant_adapter=_RestoreAdapterFixture("qdrant"),
            minio_adapter=_RestoreAdapterFixture("minio"),
            artifact_verifier=lambda checked_manifest, root: None,
        )

    assert len(commands) == 1
    assert "pg_restore" == commands[0][0]
    events = [
        json.loads(line)["event"]["type"]
        for line in (tmp_path / "failed-ledger.jsonl").read_text().splitlines()
    ]
    assert events[-1] == "operation_failed"
    assert "rehearsal_succeeded" not in events


def test_changed_target_attestation_stops_before_next_operation(tmp_path) -> None:
    manifest, plan, attested = _executable_fixture()
    probes = 0

    def changing_probe() -> dict[str, object]:
        nonlocal probes
        probes += 1
        value = copy.deepcopy(attested)
        if probes == 3:
            value["redis_empty"] = False
            value["attestation_sha256"] = backup.payload_sha256(
                {key: item for key, item in value.items() if key != "attestation_sha256"}
            )
        return value

    with pytest.raises(backup.ManifestValidationError, match="redis_empty=true"):
        executor.execute_rehearsal(
            manifest,
            plan,
            apply=True,
            accepted_plan_sha256=plan["executable_plan_sha256"],
            backup_root=tmp_path,
            ledger_path=tmp_path / "changed-target.jsonl",
            target_probe=changing_probe,
            qdrant_adapter=_RestoreAdapterFixture("qdrant"),
            minio_adapter=_RestoreAdapterFixture("minio"),
            artifact_verifier=lambda checked_manifest, root: None,
        )

    assert probes == 3
    events = [json.loads(line)["event"] for line in (tmp_path / "changed-target.jsonl").read_text().splitlines()]
    assert events[-1]["type"] == "operation_failed"
    assert events[-1]["operation_id"] == plan["operations"][1]["id"]


def test_final_reconcile_must_explicitly_pass(tmp_path) -> None:
    manifest, plan, attested = _executable_fixture()

    def runner(argv: list[str]) -> executor.CommandResult:
        if "reconcile_ingestion_canary.py" in " ".join(argv):
            return executor.CommandResult(0, json.dumps({"overall_status": "fail", "checks_passed": False}))
        return executor.CommandResult(0)

    with pytest.raises(executor.RehearsalExecutionError, match="not PASS"):
        executor.execute_rehearsal(
            manifest,
            plan,
            apply=True,
            accepted_plan_sha256=plan["executable_plan_sha256"],
            backup_root=tmp_path,
            ledger_path=tmp_path / "reconcile-failed.jsonl",
            target_probe=lambda: copy.deepcopy(attested),
            command_runner=runner,
            qdrant_adapter=_RestoreAdapterFixture("qdrant"),
            minio_adapter=_RestoreAdapterFixture("minio"),
            artifact_verifier=lambda checked_manifest, root: None,
        )


def test_attestation_rejects_default_ports_and_redis_restore() -> None:
    manifest = backup.build_backup_manifest(_spec())
    unsafe_target = _target()
    unsafe_target["endpoints"]["qdrant"] = "http://127.0.0.1:6333"
    restore_plan = restore.build_restore_plan(manifest, unsafe_target)
    with pytest.raises(backup.ManifestValidationError, match="non-default port"):
        executor.build_executable_plan(manifest, restore_plan, _attestation(restore_plan["target"]))

    target = _target()
    restore_plan = restore.build_restore_plan(manifest, target)
    attestation = _attestation(restore_plan["target"])
    attestation["redis_empty"] = False
    attestation["attestation_sha256"] = backup.payload_sha256(
        {key: value for key, value in attestation.items() if key != "attestation_sha256"}
    )
    with pytest.raises(backup.ManifestValidationError, match="redis_empty=true"):
        executor.build_executable_plan(manifest, restore_plan, attestation)


class _IsolatedDockerFixture:
    def __init__(
        self,
        target: dict[str, object],
        isolation_id: str,
        *,
        wrong_binding: bool = False,
        source_volume: str | None = None,
    ) -> None:
        self.target = target
        self.isolation_id = isolation_id
        self.wrong_binding = wrong_binding
        self.source_volume = source_volume
        self.provisioned = True
        self.calls: list[list[str]] = []
        self.network_name = f"{target['compose_project']}-network"
        self.network_id = "network-identity-123"
        self.ids = {role: f"container-{role}" for role in isolated.SERVICE_ROLES}
        self.qdrant_api_key = QDRANT_API_KEY

    def _container(self, role: str) -> dict[str, object]:
        port = str(urlsplit(self.target["endpoints"][role]).port)
        if self.wrong_binding and role == "qdrant":
            port = "6333"
        mounts: list[dict[str, str]] = []
        if role != "redis":
            volume = self.target["volumes"][role]
            if role == "postgres" and self.source_volume:
                volume = self.source_volume
            mounts.append({"Type": "volume", "Name": volume})
        return {
            "Id": self.ids[role],
            "Config": {
                "Labels": {
                    "com.docker.compose.project": self.target["compose_project"],
                    "com.docker.compose.service": role,
                    "manuals_rag.disposable": "true",
                    "manuals_rag.isolation_id": self.isolation_id,
                },
                "Cmd": ["redis-server", "--save", "", "--appendonly", "no"] if role == "redis" else [],
                "Env": (
                    [f"QDRANT__SERVICE__API_KEY={self.qdrant_api_key}"]
                    if role == "qdrant"
                    else []
                ),
            },
            "State": {"Running": True, "Health": {"Status": "healthy"}},
            "NetworkSettings": {
                "Networks": {self.network_name: {"NetworkID": self.network_id}},
                "Ports": {
                    f"{isolated.CONTAINER_PORTS[role]}/tcp": [
                        {"HostIp": "127.0.0.1", "HostPort": port}
                    ]
                },
            },
            "Mounts": mounts,
        }

    def __call__(self, argv: list[str]) -> executor.CommandResult:
        self.calls.append(argv)
        if argv[:2] == ["docker", "ps"]:
            if "--all" in argv and not self.provisioned:
                return executor.CommandResult(0, "")
            return executor.CommandResult(0, "\n".join(self.ids.values()) + "\n")
        if argv[:2] == ["docker", "inspect"]:
            return executor.CommandResult(
                0, json.dumps([self._container(role) for role in isolated.SERVICE_ROLES])
            )
        if argv[:3] == ["docker", "network", "inspect"]:
            if not self.provisioned:
                return executor.CommandResult(1, stderr="not found")
            return executor.CommandResult(
                0,
                json.dumps(
                    [
                        {
                            "Id": self.network_id,
                            "Labels": {
                                "com.docker.compose.project": self.target["compose_project"],
                                "manuals_rag.disposable": "true",
                                "manuals_rag.isolation_id": self.isolation_id,
                            },
                        }
                    ]
                ),
            )
        if argv[:3] == ["docker", "volume", "inspect"]:
            if not self.provisioned:
                return executor.CommandResult(1, stderr="not found")
            volume = argv[3]
            return executor.CommandResult(
                0,
                json.dumps(
                    [
                        {
                            "Name": volume,
                            "Labels": {
                                "com.docker.compose.project": self.target["compose_project"],
                                "manuals_rag.disposable": "true",
                                "manuals_rag.isolation_id": self.isolation_id,
                            },
                        }
                    ]
                ),
            )
        if argv[:2] == ["docker", "exec"]:
            if "redis-cli" in argv:
                return executor.CommandResult(0, "0\n")
            if "psql" in argv:
                return executor.CommandResult(0, "0\n")
            if "ls" in argv:
                return executor.CommandResult(0, ".minio.sys\n")
            return executor.CommandResult(0, "accepting connections\n")
        if argv[:2] == ["docker", "compose"]:
            if "up" in argv:
                env_path = argv[argv.index("--env-file") + 1]
                self.qdrant_api_key = isolated._read_qdrant_api_key(Path(env_path))
                self.provisioned = True
            return executor.CommandResult(0)
        raise AssertionError(f"unexpected command: {argv}")


def _isolated_fixture() -> tuple[dict[str, object], dict[str, object], str, _IsolatedDockerFixture]:
    manifest = backup.build_backup_manifest(_spec())
    isolation_id = "isolation-fixture-4d18984953a946b6"
    target = isolated.build_target(
        manifest,
        isolation_id,
        {"postgres": 25433, "qdrant": 26333, "minio": 29000, "redis": 26379},
    )
    return manifest, target, isolation_id, _IsolatedDockerFixture(target, isolation_id)


def test_live_isolated_target_attestation_is_checksummed_and_reprobed() -> None:
    manifest, target, isolation_id, docker = _isolated_fixture()
    checked_endpoints: list[tuple[str, str]] = []
    with pytest.raises(executor.RehearsalExecutionError, match="freshly created"):
        isolated.build_live_attestation(
            manifest,
            target,
            isolation_id,
            runner=docker,
            endpoint_checker=lambda role, endpoint, api_key: None,
            qdrant_api_key=QDRANT_API_KEY,
            provisioning_assets=PROVISIONING_ASSETS,
        )
    attestation = isolated.build_live_attestation(
        manifest,
        target,
        isolation_id,
        runner=docker,
        endpoint_checker=lambda role, endpoint, api_key: checked_endpoints.append((role, endpoint)),
        qdrant_api_key=QDRANT_API_KEY,
        fresh_resources_verified=True,
        provisioning_assets=PROVISIONING_ASSETS,
    )

    assert attestation["fresh_resources_verified"] is True
    assert attestation["source_network_attached"] is False
    assert attestation["redis_empty"] is True
    assert attestation["qdrant_authentication_verified"] is True
    assert {item[0] for item in checked_endpoints} == {"qdrant", "qdrant-empty", "minio"}
    assert backup.payload_sha256(
        {key: value for key, value in attestation.items() if key != "attestation_sha256"}
    ) == attestation["attestation_sha256"]

    reprobed = isolated.probe_reference_attestation(
        manifest,
        attestation,
        runner=docker,
        endpoint_checker=lambda role, endpoint, api_key: None,
        qdrant_api_key=QDRANT_API_KEY,
    )
    assert reprobed == attestation


def test_default_qdrant_probes_require_auth_and_send_the_protected_key(monkeypatch) -> None:
    requests: list[object] = []

    class Response:
        status = 200

        def __init__(self, body: bytes = b"{}") -> None:
            self.body = body

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self) -> bytes:
            return self.body

    def urlopen(request, timeout):
        requests.append(request)
        headers = {key.lower(): value for key, value in request.header_items()}
        if request.full_url.endswith("/collections") and "api-key" not in headers:
            raise urllib.error.HTTPError(request.full_url, 401, "unauthorized", {}, None)
        body = b'{"result":{"collections":[]}}' if request.full_url.endswith("/collections") else b"{}"
        return Response(body)

    monkeypatch.setattr(isolated.urllib.request, "urlopen", urlopen)
    isolated.default_endpoint_checker("qdrant", "http://127.0.0.1:26333", QDRANT_API_KEY)
    isolated.default_endpoint_checker("qdrant-empty", "http://127.0.0.1:26333", QDRANT_API_KEY)

    authenticated = [
        request
        for request in requests
        if any(key.lower() == "api-key" for key, _value in request.header_items())
    ]
    assert len(authenticated) == 2
    assert all(
        dict((key.lower(), value) for key, value in request.header_items())["api-key"]
        == QDRANT_API_KEY
        for request in authenticated
    )


def test_default_qdrant_probe_rejects_target_without_auth_enforcement(monkeypatch) -> None:
    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(isolated.urllib.request, "urlopen", lambda request, timeout: Response())
    with pytest.raises(executor.RehearsalExecutionError, match="accepted an unauthenticated"):
        isolated.default_endpoint_checker("qdrant", "http://127.0.0.1:26333", QDRANT_API_KEY)


def test_qdrant_key_reader_requires_one_private_high_entropy_value(tmp_path) -> None:
    env_path = tmp_path / "target.env"
    env_path.write_text(f"RESTORE_QDRANT_API_KEY={QDRANT_API_KEY}\n")
    env_path.chmod(0o640)
    with pytest.raises(executor.RehearsalExecutionError, match="group/world"):
        isolated._read_qdrant_api_key(env_path)

    env_path.chmod(0o600)
    env_path.write_text("RESTORE_QDRANT_API_KEY=short\n")
    with pytest.raises(executor.RehearsalExecutionError, match="no valid Qdrant"):
        isolated._read_qdrant_api_key(env_path)

    env_path.write_text(f"RESTORE_QDRANT_API_KEY={QDRANT_API_KEY}\n")
    assert isolated._read_qdrant_api_key(env_path) == QDRANT_API_KEY


def test_live_probe_fails_closed_on_binding_or_source_volume() -> None:
    manifest, target, isolation_id, _docker = _isolated_fixture()
    wrong_binding = _IsolatedDockerFixture(target, isolation_id, wrong_binding=True)
    with pytest.raises(executor.RehearsalExecutionError, match="loopback port"):
        isolated.build_live_attestation(
            manifest,
            target,
            isolation_id,
            runner=wrong_binding,
            endpoint_checker=lambda role, endpoint, api_key: None,
            qdrant_api_key=QDRANT_API_KEY,
            fresh_resources_verified=True,
            provisioning_assets=PROVISIONING_ASSETS,
        )

    wrong_key = _IsolatedDockerFixture(target, isolation_id)
    wrong_key.qdrant_api_key = "wrong-container-key-" + ("w" * 48)
    with pytest.raises(executor.RehearsalExecutionError, match="protected rehearsal API key"):
        isolated.build_live_attestation(
            manifest,
            target,
            isolation_id,
            runner=wrong_key,
            endpoint_checker=lambda role, endpoint, api_key: None,
            qdrant_api_key=QDRANT_API_KEY,
            fresh_resources_verified=True,
            provisioning_assets=PROVISIONING_ASSETS,
        )

    source_volume = manifest["runtime"]["source_environment"]["volumes"][0]
    source_mount = _IsolatedDockerFixture(target, isolation_id, source_volume=source_volume)
    with pytest.raises(executor.RehearsalExecutionError, match="exact disposable volume"):
        isolated.build_live_attestation(
            manifest,
            target,
            isolation_id,
            runner=source_mount,
            endpoint_checker=lambda role, endpoint, api_key: None,
            qdrant_api_key=QDRANT_API_KEY,
            fresh_resources_verified=True,
            provisioning_assets=PROVISIONING_ASSETS,
        )


def test_provision_requires_fresh_resources_and_only_attests_after_live_checks(tmp_path) -> None:
    manifest, target, isolation_id, docker = _isolated_fixture()
    docker.provisioned = False
    state_dir = tmp_path / "isolated-state"
    attestation = isolated.provision(
        manifest,
        isolation_id,
        {"postgres": 25433, "qdrant": 26333, "minio": 29000, "redis": 26379},
        f"redis:7-alpine@sha256:{'a' * 64}",
        state_dir,
        runner=docker,
        endpoint_checker=lambda role, endpoint, api_key: None,
    )

    assert json.loads((state_dir / "attestation.json").read_text()) == attestation
    assert (state_dir / "target.env").stat().st_mode & 0o777 == 0o600
    qdrant_api_key = isolated._read_qdrant_api_key(state_dir / "target.env")
    assert qdrant_api_key not in json.dumps(attestation)
    up_call = next(call for call in docker.calls if call[:2] == ["docker", "compose"])
    assert up_call[-5:] == ["up", "--detach", "--wait", "--pull", "never"]
    assert qdrant_api_key not in json.dumps(up_call)
    assert all(isinstance(call, list) for call in docker.calls)
    assert target == attestation["target"]


def test_cleanup_requires_exact_identity_and_is_never_automatic(tmp_path) -> None:
    manifest, target, isolation_id, docker = _isolated_fixture()
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    (state_dir / "compose.yaml").write_text("services: {}\n")
    protected_env = f"RESTORE_QDRANT_API_KEY={QDRANT_API_KEY}\n"
    (state_dir / "target.env").write_text(protected_env)
    (state_dir / "target.env").chmod(0o600)
    attestation = isolated.build_live_attestation(
        manifest,
        target,
        isolation_id,
        runner=docker,
        endpoint_checker=lambda role, endpoint, api_key: None,
        qdrant_api_key=QDRANT_API_KEY,
        fresh_resources_verified=True,
        provisioning_assets=isolated._state_asset_hashes(state_dir),
    )

    with pytest.raises(executor.RehearsalExecutionError, match="exact --accepted-isolation-id"):
        isolated.cleanup(
            manifest,
            attestation,
            state_dir,
            accepted_isolation_id="wrong-isolation-identity",
            accepted_attestation_sha256=attestation["attestation_sha256"],
            runner=docker,
            endpoint_checker=lambda role, endpoint, api_key: None,
        )
    assert not any("down" in call for call in docker.calls)

    (state_dir / "target.env").write_text("RESTORE_POSTGRES_VOLUME=source-volume\n")
    with pytest.raises(executor.RehearsalExecutionError, match="state assets changed"):
        isolated.cleanup(
            manifest,
            attestation,
            state_dir,
            accepted_isolation_id=isolation_id,
            accepted_attestation_sha256=attestation["attestation_sha256"],
            runner=docker,
            endpoint_checker=lambda role, endpoint, api_key: None,
        )
    assert not any("down" in call for call in docker.calls)
    (state_dir / "target.env").write_text(protected_env)

    result = isolated.cleanup(
        manifest,
        attestation,
        state_dir,
        accepted_isolation_id=isolation_id,
        accepted_attestation_sha256=attestation["attestation_sha256"],
        runner=docker,
        endpoint_checker=lambda role, endpoint, api_key: None,
    )
    assert result["status"] == "removed"
    down_call = next(call for call in docker.calls if "down" in call)
    assert down_call[-3:] == ["down", "--volumes", "--remove-orphans"]
    assert state_dir.exists()
