from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest


ROOT = Path(__file__).parents[2]
SCRIPT = ROOT / "scripts" / "maintenance" / "run_tenant_isolation_migration.py"

from scripts.maintenance import build_tenant_migration_recovery_evidence as evidence_builder
from scripts.maintenance import execute_canary_restore_rehearsal as executor
from scripts.maintenance import run_tenant_isolation_migration as migration_safety
from tests.unit import test_canary_recovery_manifest as canary_fixture


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_checked_in_migration_matches_bound_checksum() -> None:
    observed = migration_safety.verify_migration_checksum()
    assert observed == "014d32676f9eff56049b5c15adc9c9bcc8d0d2fec14b14b8f9c1d67575d02262"


def test_checksum_verification_fails_closed_on_changed_sql(tmp_path: Path) -> None:
    migration = tmp_path / "migration.sql"
    migration.write_text("select 1;\n", encoding="utf-8")
    checksum = tmp_path / "migration.sha256"
    checksum.write_text(
        "0" * 64 + "  20261022_tenant_isolation.sql\n", encoding="utf-8"
    )
    with pytest.raises(migration_safety.MigrationSafetyError, match="checksum mismatch"):
        migration_safety.verify_migration_checksum(migration, checksum)


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _reconciliation(scope: dict[str, str]) -> dict[str, object]:
    return {
        "schema": migration_safety.RECONCILIATION_SCHEMA,
        "generated_at": "2026-10-22T03:04:05Z",
        "requested": {
            "run_id": scope["run_id"],
            "document_id": scope["document_id"],
            "version_id": scope["version_id"],
        },
        "overall_status": "pass",
        "checks_passed": True,
        "failures": [],
        "checks": [
            {
                "name": name,
                "passed": True,
                "details": (
                    {"corpus_id": scope["corpus_id"]}
                    if name == "run_document_version_identity"
                    else {"required": True}
                    if name == "qdrant_indexed_bm25"
                    else {}
                ),
            }
            for name in sorted(migration_safety.REQUIRED_RECONCILIATION_CHECKS)
        ],
    }


def _recovery_chain(tmp_path: Path) -> tuple[Path, dict[str, Path], dict[str, object]]:
    manifest, executable_plan, attestation = canary_fixture._executable_fixture()
    restore_plan = executable_plan["restore_plan"]
    paths = {
        "backup_manifest": tmp_path / "backup-manifest.json",
        "capture_complete": tmp_path / "capture-complete.json",
        "restore_plan": tmp_path / "restore-plan.json",
        "target_attestation": tmp_path / "attestation.json",
        "executable_plan": tmp_path / "executable-plan.json",
        "operation_ledger": tmp_path / "ledger.jsonl",
        "reconciliation": tmp_path / "reconciliation.json",
    }
    _write_json(paths["backup_manifest"], manifest)
    _write_json(
        paths["capture_complete"],
        {
            "schema": migration_safety.COMPLETION_SCHEMA,
            "completed_at": "2026-10-22T01:03:00Z",
            "manifest_sha256": manifest["manifest_sha256"],
            "manifest_file_sha256": _sha(paths["backup_manifest"]),
            "status": "complete",
        },
    )
    _write_json(paths["restore_plan"], restore_plan)
    _write_json(paths["target_attestation"], attestation)
    _write_json(paths["executable_plan"], executable_plan)
    reconciliation = _reconciliation(manifest["scope"])
    _write_json(paths["reconciliation"], reconciliation)
    reconciliation_sha = migration_safety.payload_sha256(reconciliation)
    ledger = executor.ChecksummedLedger(paths["operation_ledger"])
    ledger.append(
        {
            "type": "rehearsal_started",
            "executable_plan_sha256": executable_plan["executable_plan_sha256"],
            "restore_plan_sha256": restore_plan["plan_sha256"],
            "manifest_sha256": manifest["manifest_sha256"],
            "isolation_id": executable_plan["isolation_id"],
        }
    )
    for operation in executable_plan["operations"]:
        ledger.append({"type": "operation_started", "operation_id": operation["id"]})
        event = {"type": "operation_succeeded", "operation_id": operation["id"]}
        if operation["id"] == "reconcile-restored-canary":
            event.update(
                overall_status="pass",
                checks_passed=True,
                reconciliation_sha256=reconciliation_sha,
            )
        ledger.append(event)
    ledger.append(
        {
            "type": "rehearsal_succeeded",
            "operations_completed": len(executable_plan["operations"]),
            "reconciliation_sha256": reconciliation_sha,
        }
    )
    ledger.close()
    evidence = tmp_path / "recovery.json"
    payload = {
        "schema": migration_safety.RECOVERY_SCHEMA,
        "database": manifest["stores"]["postgres"]["database"],
        "captured_at": manifest["created_at"],
        "restore_tested_at": reconciliation["generated_at"],
        "restore_runbook": "docs/runbooks/tenant_isolation_migration.md",
        "post_commit_decision": "restore_snapshot_not_down_migration",
        "artifacts": {
            name: {"path": str(artifact), "sha256": _sha(artifact)}
            for name, artifact in paths.items()
        },
    }
    _write_json(evidence, payload)
    return evidence, paths, payload


def test_recovery_evidence_validates_complete_successful_rehearsal(tmp_path: Path) -> None:
    evidence, _paths, _payload = _recovery_chain(tmp_path)

    validated = migration_safety.validate_recovery_evidence(evidence, _sha(evidence))

    assert validated["database"] == "manuals_rag"
    assert validated["post_commit_decision"] == "restore_snapshot_not_down_migration"
    assert validated["isolation_id"].startswith("isolation-")
    assert re.fullmatch(r"[0-9a-f]{64}", validated["operation_ledger_terminal_sha256"])


def test_legacy_handwritten_recovery_json_cannot_unlock_apply(tmp_path: Path) -> None:
    manifest = tmp_path / "backup.manifest"
    manifest.write_text("named but not validated\n", encoding="utf-8")
    evidence = tmp_path / "recovery.json"
    _write_json(
        evidence,
        {
            "schema": "manuals_rag_pre_migration_recovery_evidence_v1",
            "database": "manuals_rag",
            "captured_at": "2026-10-22T01:00:00Z",
            "backup_manifest_path": manifest.name,
            "backup_manifest_sha256": _sha(manifest),
            "restore_runbook": "restore.md",
            "restore_tested_at": "2026-10-22T02:00:00Z",
            "post_commit_decision": "restore_snapshot_not_down_migration",
        },
    )
    with pytest.raises(migration_safety.MigrationSafetyError, match="schema"):
        migration_safety.validate_recovery_evidence(evidence, _sha(evidence))


def test_recovery_evidence_rejects_manifest_tampering(tmp_path: Path) -> None:
    evidence, paths, _payload = _recovery_chain(tmp_path)
    evidence_sha = _sha(evidence)
    paths["backup_manifest"].write_text("after\n", encoding="utf-8")

    with pytest.raises(migration_safety.MigrationSafetyError, match="backup manifest checksum"):
        migration_safety.validate_recovery_evidence(evidence, evidence_sha)


def test_recovery_evidence_rejects_nonpassing_reconciliation(tmp_path: Path) -> None:
    evidence, paths, payload = _recovery_chain(tmp_path)
    report = json.loads(paths["reconciliation"].read_text(encoding="utf-8"))
    report["checks"][0]["passed"] = False
    _write_json(paths["reconciliation"], report)
    payload["artifacts"]["reconciliation"]["sha256"] = _sha(paths["reconciliation"])
    _write_json(evidence, payload)

    with pytest.raises(migration_safety.MigrationSafetyError, match="non-passing check"):
        migration_safety.validate_recovery_evidence(evidence, _sha(evidence))


def test_recovery_evidence_rejects_ledger_missing_required_success(tmp_path: Path) -> None:
    evidence, paths, payload = _recovery_chain(tmp_path)
    lines = paths["operation_ledger"].read_text(encoding="utf-8").splitlines()
    paths["operation_ledger"].write_text("\n".join(lines[:-2]) + "\n", encoding="utf-8")
    payload["artifacts"]["operation_ledger"]["sha256"] = _sha(paths["operation_ledger"])
    _write_json(evidence, payload)

    with pytest.raises(migration_safety.MigrationSafetyError, match="every required operation"):
        migration_safety.validate_recovery_evidence(evidence, _sha(evidence))


def test_recovery_evidence_builder_emits_only_a_validated_contract(tmp_path: Path) -> None:
    _evidence, paths, _payload = _recovery_chain(tmp_path)
    output = tmp_path / "built-recovery.json"
    result = evidence_builder.main(
        [
            "--backup-manifest", str(paths["backup_manifest"]),
            "--capture-complete", str(paths["capture_complete"]),
            "--restore-plan", str(paths["restore_plan"]),
            "--target-attestation", str(paths["target_attestation"]),
            "--executable-plan", str(paths["executable_plan"]),
            "--operation-ledger", str(paths["operation_ledger"]),
            "--reconciliation", str(paths["reconciliation"]),
            "--output", str(output),
        ]
    )

    assert result == 0
    migration_safety.validate_recovery_evidence(output, _sha(output))


def test_recovery_evidence_builder_leaves_no_output_for_invalid_chain(tmp_path: Path) -> None:
    _evidence, paths, _payload = _recovery_chain(tmp_path)
    report = json.loads(paths["reconciliation"].read_text(encoding="utf-8"))
    report["requested"]["run_id"] = "00000000-0000-0000-0000-000000000001"
    _write_json(paths["reconciliation"], report)
    output = tmp_path / "must-not-exist.json"

    with pytest.raises(SystemExit):
        evidence_builder.main(
            [
                "--backup-manifest", str(paths["backup_manifest"]),
                "--capture-complete", str(paths["capture_complete"]),
                "--restore-plan", str(paths["restore_plan"]),
                "--target-attestation", str(paths["target_attestation"]),
                "--executable-plan", str(paths["executable_plan"]),
                "--operation-ledger", str(paths["operation_ledger"]),
                "--reconciliation", str(paths["reconciliation"]),
                "--output", str(output),
            ]
        )

    assert not output.exists()


def test_psql_command_is_transactional_noninteractive_and_secret_free() -> None:
    command = migration_safety.build_psql_command(
        sql_path=migration_safety.APPLY_PATH,
        expected_database="manuals_rag",
        expected_app_run_events=838_000,
        minimum_database_bytes=5_000_000_000,
        lock_timeout="5s",
        statement_timeout="45min",
        idle_timeout="60s",
    )

    assert "--single-transaction" in command
    assert "--no-password" in command
    assert "--set=ON_ERROR_STOP=1" in command
    assert "--set=expected_database=manuals_rag" in command
    assert "--set=expected_app_run_events=838000" in command
    assert "--set=minimum_database_bytes=5000000000" in command
    assert not any("postgresql://" in argument for argument in command)


def test_apply_wrapper_proves_idempotency_and_row_invariants() -> None:
    wrapper = migration_safety.APPLY_PATH.read_text(encoding="utf-8")
    migration_include = "\\ir 20261022_tenant_isolation.sql"

    assert wrapper.count(migration_include) == 2
    assert "pg_try_advisory_xact_lock(764332, 20261022)" in wrapper
    assert "tenant_migration_row_counts" in wrapper
    assert "TENANT_MIGRATION_ROW_COUNT_CHANGED" in wrapper
    assert "20261022_tenant_isolation_preflight.sql" in wrapper
    assert "20261022_tenant_isolation_postflight.sql" in wrapper


def test_preflight_catalog_pair_loop_uses_query_for_not_array_foreach() -> None:
    preflight = (
        ROOT / "infra" / "migrations" / "20261022_tenant_isolation_preflight.sql"
    ).read_text(encoding="utf-8")

    assert not re.search(
        r"\bforeach\s+\w+\s*,\s*\w+\s+in\s+select\b",
        preflight,
        flags=re.IGNORECASE,
    )
    assert re.search(
        r"\bfor\s+candidate_table\s*,\s*candidate_column\s+in\s+"
        r"select\s+\*\s+from\s*\(values",
        preflight,
        flags=re.IGNORECASE,
    )


def test_postflight_validates_every_expected_index_and_constraint() -> None:
    postflight = (
        ROOT / "infra" / "migrations" / "20261022_tenant_isolation_postflight.sql"
    ).read_text(encoding="utf-8")
    for object_name in (
        "corpora_tenant_id_id_uidx",
        "source_documents_tenant_id_id_uidx",
        "ingestion_runs_tenant_updated_idx",
        "ingestion_runs_tenant_id_id_uidx",
        "ingestion_run_steps_tenant_run_idx",
        "app_runs_tenant_id_id_uidx",
        "app_runs_tenant_updated_idx",
        "app_run_events_tenant_run_event_idx",
        "feedback_tenant_created_idx",
        "source_documents_tenant_corpus_fk",
        "ingestion_runs_tenant_document_fk",
        "ingestion_run_steps_tenant_run_fk",
        "app_run_events_tenant_run_fk",
    ):
        assert object_name in postflight
    assert "indisvalid" in postflight
    assert "indisready" in postflight
    assert "convalidated" in postflight


def test_migration_constraint_detection_is_table_scoped() -> None:
    migration = migration_safety.MIGRATION_PATH.read_text(encoding="utf-8")
    assert migration.count("where conrelid = 'public.") == 4
    assert "select 1 from pg_constraint where conname" not in migration
