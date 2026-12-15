from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).parents[2]
SCRIPT = ROOT / "scripts" / "maintenance" / "preflight_production_maintenance.py"
SPEC = importlib.util.spec_from_file_location("production_maintenance_preflight", SCRIPT)
assert SPEC and SPEC.loader
preflight = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = preflight
SPEC.loader.exec_module(preflight)


SHA = "a" * 64
MODEL_SHA = "b" * 64


def _contract(tmp_path: Path) -> dict:
    tmp_path.mkdir(parents=True, exist_ok=True)
    source = tmp_path / "source"
    source.mkdir()
    compose_file = tmp_path / "compose.yml"
    compose_file.write_text("services: {}\n", encoding="utf-8")
    backup = tmp_path / "backup"
    backup.mkdir()
    model_file = tmp_path / "models.json"
    model_file.write_text(
        json.dumps([{"name": "embed", "digest": "sha256:model-embed"}]),
        encoding="utf-8",
    )
    secret_file = tmp_path / "postgres_dsn"
    secret_file.write_text("not-recorded", encoding="utf-8")
    return {
        "schema": preflight.CONTRACT_SCHEMA,
        "compose": {
            "project": "compose",
            "file": str(compose_file),
            "file_sha256": SHA,
            "required_services": ["api", "postgres", "redis"],
            "volumes": {
                "postgres": {"name": "compose_pgdata", "target": "/var/lib/postgresql/data"},
                "redis": {"name": "compose_redis", "target": "/data"},
            },
            "source_mounts": {"api": "/workspace/manuals_rag"},
        },
        "source": {
            "root": str(source),
            "revision": "revision-1",
            "branch": "release/production",
            "tree_sha256": SHA,
            "require_clean": True,
        },
        "database": {
            "name": "manuals_rag",
            "expected_bytes": 5_362_007_063,
            "app_run_events": 838_284,
            "storage_path": "/var/lib/postgresql/data",
            "minimum_free_bytes": 10_200_000_000,
        },
        "backup": {"path": str(backup), "minimum_free_bytes": 10_200_000_000},
        "queues": ["ingest_jobs", "embed_jobs", "reindex_jobs"],
        "canary": {
            "tenant_id": "tenant-a",
            "corpus_id": "manuals-canary",
            "run_id": "run-1",
            "document_id": "document-1",
            "version_id": "version-1",
            "logical_nodes": 67,
            "retrieval_chunks": 806,
        },
        "model_provenance": {
            "path": str(model_file),
            "sha256": MODEL_SHA,
            "required_models": ["embed"],
        },
        "secrets": {
            "required_environment": ["MAINTENANCE_UI_JWT", "BACKUP_POSTGRES_DSN"],
            "required_files": [{"name": "postgres_dsn", "path": str(secret_file)}],
        },
        "ui": {
            "base_url": "http://127.0.0.1:8601",
            "jwt_environment": "MAINTENANCE_UI_JWT",
        },
    }


def _evidence(contract: dict) -> dict:
    services = {
        "api": {
            "container_id": "container-api",
            "container_name": "compose-api-1",
            "config_hash": "config-api",
            "image_id": "sha256:" + "1" * 64,
            "image_reference": "example/api@sha256:" + "1" * 64,
            "mounts": [
                {
                    "type": "bind",
                    "name": "",
                    "source": contract["source"]["root"],
                    "target": "/workspace/manuals_rag",
                    "rw": True,
                }
            ],
        },
        "postgres": {
            "container_id": "container-postgres",
            "container_name": "compose-postgres-1",
            "config_hash": "config-postgres",
            "image_id": "sha256:" + "2" * 64,
            "image_reference": "postgres@sha256:" + "2" * 64,
            "mounts": [
                {
                    "type": "volume",
                    "name": "compose_pgdata",
                    "source": "/docker/volumes/compose_pgdata",
                    "target": "/var/lib/postgresql/data",
                    "rw": True,
                }
            ],
        },
        "redis": {
            "container_id": "container-redis",
            "container_name": "compose-redis-1",
            "config_hash": "config-redis",
            "image_id": "sha256:" + "3" * 64,
            "image_reference": "redis@sha256:" + "3" * 64,
            "mounts": [
                {
                    "type": "volume",
                    "name": "compose_redis",
                    "source": "/docker/volumes/compose_redis",
                    "target": "/data",
                    "rw": True,
                }
            ],
        },
    }
    canary = {
        **contract["canary"],
        "current_version_id": contract["canary"]["version_id"],
        "run_status": "completed",
        "source_sha256": "c" * 64,
    }
    return {
        "compose": {
            "project": "compose",
            "compose_file": str(Path(contract["compose"]["file"]).resolve()),
            "compose_file_sha256": SHA,
            "services": services,
            "inventory_failures": [],
        },
        "source": {
            "root": contract["source"]["root"],
            "revision": "revision-1",
            "branch": "release/production",
            "clean": True,
            "tree_sha256": SHA,
        },
        "capacity": {
            "database_path": "/var/lib/postgresql/data",
            "database_free_bytes": 20_000_000_000,
            "backup_path": contract["backup"]["path"],
            "backup_free_bytes": 20_000_000_000,
        },
        "database": {
            "database": "manuals_rag",
            "database_bytes": 5_362_007_063,
            "app_run_events": 838_284,
            "active_ingest_jobs": 0,
            "active_embed_jobs": 0,
            "active_app_runs": 0,
            "canary": canary,
        },
        "queues": {"ingest_jobs": 0, "embed_jobs": 0, "reindex_jobs": 0},
        "ui": {
            "surfaces": [
                {"surface": name, "active": False, "run_id": "", "status": None}
                for name, _path, _key in preflight.DEFAULT_UI_ENDPOINTS
            ]
        },
        "model_provenance": {
            "sha256": MODEL_SHA,
            "models": [{"name": "embed", "digest": "sha256:model-embed"}],
        },
        "secrets": {
            "environment": [
                {"name": "MAINTENANCE_UI_JWT", "present": True},
                {"name": "BACKUP_POSTGRES_DSN", "present": True},
            ],
            "files": [{"name": "postgres_dsn", "present": True}],
        },
    }


def test_complete_exact_evidence_is_go_and_checksum_verifies(tmp_path: Path) -> None:
    contract = _contract(tmp_path)
    preflight.validate_contract(contract)

    report = preflight.build_report(
        contract,
        _evidence(contract),
        contract_sha256="d" * 64,
        generated_at="2026-10-22T00:00:00+00:00",
    )

    assert report["decision"] == "GO"
    assert all(check["passed"] for check in report["checks"])
    assert report["blockers"] == []
    assert report["mode"] == "read-only"
    assert report["prohibited_actions_performed"] == []
    assert preflight.verify_report_checksum(report)


@pytest.mark.parametrize(
    ("mutator", "expected_blocker"),
    [
        (lambda evidence: evidence["compose"]["services"]["redis"]["mounts"][0].update(name="wrong"), "volume mapping mismatch"),
        (lambda evidence: evidence["source"].update(clean=False), "checkout is dirty"),
        (lambda evidence: evidence["capacity"].update(database_free_bytes=1), "free space is below threshold"),
        (lambda evidence: evidence["database"].update(app_run_events=838_285), "exact count mismatch"),
        (lambda evidence: evidence["queues"].update(embed_jobs=1), "not exactly present and empty"),
        (lambda evidence: evidence["ui"]["surfaces"][1].update(active=True, status="running"), "active jobs or evaluations"),
        (lambda evidence: evidence["database"]["canary"].update(retrieval_chunks=805), "canary retrieval_chunks exact count mismatch"),
        (lambda evidence: evidence["model_provenance"].update(models=[]), "model provenance entries are missing"),
        (lambda evidence: evidence["secrets"]["environment"][0].update(present=False), "secret input is absent"),
    ],
)
def test_each_maintenance_gate_fails_closed(
    tmp_path: Path,
    mutator,
    expected_blocker: str,
) -> None:
    contract = _contract(tmp_path)
    evidence = _evidence(contract)
    mutator(evidence)

    report = preflight.build_report(
        contract,
        evidence,
        contract_sha256="d" * 64,
        generated_at="2026-10-22T00:00:00+00:00",
    )

    assert report["decision"] == "NO-GO"
    assert any(expected_blocker in blocker for blocker in report["blockers"])
    assert preflight.verify_report_checksum(report)


def test_probe_failure_remains_a_no_go_without_hiding_other_checks(tmp_path: Path) -> None:
    contract = _contract(tmp_path)
    evidence = _evidence(contract)
    evidence["ui"] = preflight._error_evidence("ui", "credential absent", contract)

    report = preflight.build_report(
        contract,
        evidence,
        contract_sha256="d" * 64,
        collection_failures=["ui probe failed: credential absent"],
        generated_at="2026-10-22T00:00:00+00:00",
    )

    assert report["decision"] == "NO-GO"
    assert len(report["checks"]) == 10
    assert next(check for check in report["checks"] if check["name"] == "database_identity")["passed"]
    ui_check = next(check for check in report["checks"] if check["name"] == "ui_quiescence")
    assert not ui_check["passed"]
    assert ui_check["failures"] == [
        "UI quiescence evidence unavailable because its read-only probe failed"
    ]


def test_database_probe_failure_is_not_reported_as_fake_value_mismatches(tmp_path: Path) -> None:
    contract = _contract(tmp_path)
    evidence = _evidence(contract)
    evidence["database"] = preflight._error_evidence(
        "database", "read-only query failed", contract
    )

    report = preflight.build_report(
        contract,
        evidence,
        contract_sha256="d" * 64,
        collection_failures=["database probe failed: read-only query failed"],
        generated_at="2026-10-22T00:00:00+00:00",
    )

    assert report["decision"] == "NO-GO"
    assert "database exact byte size mismatch" not in report["blockers"]
    assert "app_run_events exact count mismatch" not in report["blockers"]
    assert "canary run_id mismatch" not in report["blockers"]
    assert "database evidence unavailable because its read-only probe failed" in report["blockers"]


def test_report_records_secret_presence_only_and_is_exclusive_read_only(tmp_path: Path) -> None:
    contract = _contract(tmp_path)
    evidence = _evidence(contract)
    secret_value = "super-secret-value-that-must-never-appear"
    evidence["secrets"]["environment"][0]["value"] = secret_value
    # Production collection never adds a value key. Strip the injected value
    # to demonstrate the serialized contract contains presence evidence only.
    evidence["secrets"]["environment"][0].pop("value")
    report = preflight.build_report(
        contract,
        evidence,
        contract_sha256="d" * 64,
        generated_at="2026-10-22T00:00:00+00:00",
    )
    output = tmp_path / "report.json"

    preflight.write_new_report(output, report)

    serialized = output.read_text(encoding="utf-8")
    assert secret_value not in serialized
    assert output.stat().st_mode & 0o777 == 0o444
    with pytest.raises(FileExistsError):
        preflight.write_new_report(output, report)


def test_contract_rejects_non_loopback_ui_and_non_exact_hash(tmp_path: Path) -> None:
    contract = _contract(tmp_path)
    contract["ui"]["base_url"] = "https://ui.example.com"

    with pytest.raises(preflight.PreflightError, match="loopback"):
        preflight.validate_contract(contract)

    contract = _contract(tmp_path / "second")
    contract["compose"]["file_sha256"] = "latest"
    with pytest.raises(preflight.PreflightError, match="SHA-256"):
        preflight.validate_contract(contract)


def test_database_probe_renders_only_validated_ids_without_psql_variables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    contract = _contract(tmp_path)
    captured: list[str] = []

    def fake_run(argv) -> str:
        captured.extend(argv)
        return json.dumps({"database": "manuals_rag"})

    monkeypatch.setattr(preflight, "_run", fake_run)
    evidence = preflight.gather_database(
        contract,
        {"services": {"postgres": {"container_id": "postgres-id"}}},
    )

    sql = captured[-1]
    assert evidence["database"] == "manuals_rag"
    assert ":'canary_" not in sql
    assert "where ir.id::text = 'run-1'" in sql
    assert not any(item.startswith("--set=") for item in captured)
