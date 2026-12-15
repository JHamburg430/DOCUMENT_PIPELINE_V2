import importlib.util
import json
from pathlib import Path
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "maintenance" / "recover_isolated_v2_metadata.py"
SPEC = importlib.util.spec_from_file_location("recover_isolated_v2_metadata", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def target(**overrides):
    value = {
        "tenant_id": MODULE.TENANT_ID,
        "corpus_id": MODULE.CORPUS_ID,
        "document_id": MODULE.DOCUMENT_ID,
        "version_id": MODULE.VERSION_ID,
        "failed_run_id": MODULE.FAILED_RUN_ID,
        "source_filename": MODULE.SOURCE_FILENAME,
        "source_sha256": MODULE.SOURCE_SHA256,
        "target_intent": "isolated_canary",
        "current_version_id": MODULE.VERSION_ID,
        "run_status": "failed",
        "failure_class": "PARSE_FAILED",
        "failure_step": "metadata",
        "failure_reason": "Source-native metadata ledger is missing grounded ['software_version'] evidence for rag_canary_ljs8000_20261022.pdf",
        "failed_history_preserved": True,
        "active_run": False,
        "queued_job": False,
        "logical_node_count": 0,
        "retrieval_chunk_count": 0,
        "metadata_exists": False,
        "prior_corpus_write": False,
    }
    value.update(overrides)
    return value


def artifact(**overrides):
    value = {
        "parser": MODULE.EXPECTED_PARSER,
        "source_sha256": MODULE.SOURCE_SHA256,
        "artifact_sha256": MODULE.ARTIFACT_SHA256,
        "parser_provenance": {"fallback_used": False},
        "parse_receipt": {"page_count": 500, "logical_nodes": 21961},
        "batches": [{"document": {"texts": [{"text": "Version update notes Ver. 2.2.0000", "prov": [{"page_no": 9}]}]}}],
    }
    value.update(overrides)
    return value


def metadata():
    return {"metadata_pipeline_version": "metadata-v9", "metadata_evidence": [{"kind": "software_version", "value": "2.2.0000"}]}


@pytest.mark.parametrize("field", ["tenant_id", "corpus_id", "document_id", "version_id", "failed_run_id", "source_sha256"])
def test_exact_identity_is_required(field):
    value = target(**{field: "wrong"})
    with pytest.raises(MODULE.RecoveryRefused, match="identity mismatch"):
        MODULE.validate_target(value, artifact())


@pytest.mark.parametrize("field,value", [("target_intent", "existing_document_reingest"), ("logical_node_count", 1), ("retrieval_chunk_count", 1), ("metadata_exists", True), ("prior_corpus_write", True)])
def test_nonisolated_or_existing_targets_are_refused(field, value):
    with pytest.raises(MODULE.RecoveryRefused):
        MODULE.validate_target(target(**{field: value}), artifact())


def test_artifact_must_be_actual_docling_and_exact_source():
    with pytest.raises(MODULE.RecoveryRefused, match="Docling"):
        MODULE.validate_target(target(), artifact(parser="pymupdf_fallback"))
    with pytest.raises(MODULE.RecoveryRefused, match="source hash"):
        MODULE.validate_target(target(), artifact(source_sha256="0" * 64))


def test_artifact_segments_preserve_page_provenance():
    segments = MODULE._artifact_segments(artifact())
    assert [(segment.text, segment.page_from, segment.page_to) for segment in segments] == [
        ("Version update notes Ver. 2.2.0000", 9, 9)
    ]


def test_plan_is_metadata_only_and_dry_run_does_not_call_store():
    plan = MODULE.build_plan(target(), artifact(), metadata=metadata())

    class Store:
        def apply_metadata_only(self, **_kwargs):
            raise AssertionError("store must not be called by dry-run")

    result = MODULE.execute_plan(plan, store=Store(), dry_run=True)
    assert result["status"] == "dry_run"
    assert "retrieval_chunks" in plan.receipt["writes_forbidden"]
    assert plan.receipt["failed_run_preserved"] is True


def test_apply_uses_only_injected_adapter_and_preserves_receipt():
    plan = MODULE.build_plan(target(), artifact(), metadata=metadata())
    calls = []

    class Store:
        def apply_metadata_only(self, **kwargs):
            calls.append(kwargs)

    result = MODULE.execute_plan(plan, store=Store(), dry_run=False)
    assert result["status"] == "applied"
    assert len(calls) == 1
    assert calls[0]["receipt"]["failed_run_preserved"] is True


def test_cli_dry_run_is_offline_and_apply_is_explicit(tmp_path, capsys, monkeypatch):
    target_path = tmp_path / "target.json"
    artifact_path = tmp_path / "artifact.json"
    metadata_path = tmp_path / "metadata.json"
    target_path.write_text(json.dumps(target()))
    artifact_path.write_text(json.dumps(artifact()))
    metadata_path.write_text(json.dumps(metadata()))
    assert MODULE.main(["--target-json", str(target_path), "--artifact-json", str(artifact_path), "--metadata-json", str(metadata_path)]) == 0
    assert '"status": "dry_run"' in capsys.readouterr().out
    calls = []

    class Store:
        def apply_metadata_only(self, **kwargs):
            calls.append(kwargs)

    monkeypatch.setattr(MODULE, "PostgresRecoveryStore", lambda: Store())
    assert MODULE.main(["--target-json", str(target_path), "--artifact-json", str(artifact_path), "--metadata-json", str(metadata_path), "--apply"]) == 0
    assert calls
