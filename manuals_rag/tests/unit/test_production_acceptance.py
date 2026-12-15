import importlib.util
import copy
import json
from pathlib import Path
import sys


_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "benchmark" / "check_production_acceptance.py"
_SPEC = importlib.util.spec_from_file_location("check_production_acceptance", _SCRIPT)
assert _SPEC and _SPEC.loader
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)


def _case():
    return {
        "case_id": "case-1",
        "source_document_id": "held-out-document",
        "evaluation_split": "held_out",
        "adjudication": {"status": "source_verified"},
        "expected_evidence_graph": {
            "category": "single_hop_control",
            "expected_outcome": "answerable",
        },
    }


def _record():
    cells = {name: {"status": "pass", "metrics": {}} for name in _MODULE.REQUIRED_CELLS}
    cells["grounded_answer"]["metrics"] = {
        "claim_grounding": {"claim-1": {"terms": True, "citation": True}},
        "invalid_citation_chunks": [],
        "insufficient_evidence": False,
    }
    return {"elapsed_ms": 100.0, "agent_evaluation": {"cells": cells}}


def _configuration():
    return {
        "corpus_ids": ["corpus"],
        "backends": ["baseline", "langgraph", "llamaindex"],
        "max_hops": 4,
        "planner": "ollama",
        "ollama_url": "http://ollama",
        "ollama_embed_url": "http://embed",
        "ollama_embed_model": "embed",
        "ollama_fast_model": "fast",
        "ollama_retrieval_verifier_model": "verify",
        "ollama_answer_model": "answer",
        "qdrant_url": "http://qdrant",
        "rerank_model": "reranker",
        "rerank_device": "cpu",
        "result_limit": 10,
        "retrieval_branch_max_workers": 2,
        "retrieval_qdrant_max_concurrency": 2,
        "case_concurrency": 1,
    }


def _artifact(case, *, dataset_hash="hash"):
    item = {
        **case,
        "agent_case_category": "single_hop_control",
        "langgraph": _record(),
        "llamaindex": _record(),
    }
    return {
        "artifact_schema_version": _MODULE.ARTIFACT_SCHEMA_VERSION,
        "run_id": "run-1",
        "complete": True,
        "process_exit_status": 0,
        "dataset_sha256": dataset_hash,
        "case_count": 1,
        "items": [item],
        "provenance": {
            "run_id": "run-1",
            "provenance_complete": True,
            "source": {"revision": "release-commit", "dirty": False},
            "dataset": {
                "sha256": dataset_hash,
                "ordered_case_keys": [f"{dataset_hash}:{case['case_id']}"],
            },
            "configuration": _configuration(),
        },
    }


def _policy(*, reproducibility_required=False):
    return {
        "schema_version": _MODULE.COVERAGE_POLICY_SCHEMA_VERSION,
        "minimum_case_count": 1,
        "required_categories": {"single_hop_control": 1},
        "reproducibility": {
            "required": reproducibility_required,
            "max_latency_delta_ms": 25,
            "max_latency_relative_delta": 0.1,
        },
    }


def _evaluate(
    artifact,
    cases,
    *,
    tuning_ids=None,
    tuning_sha256="a" * 64,
    manifest_sha256=None,
    **kwargs,
):
    return _MODULE.evaluate(
        artifact,
        cases,
        dataset_sha256="hash",
        coverage_policy=kwargs.pop("coverage_policy", _policy()),
        tuning_datasets=[{
            "sha256": tuning_sha256,
            "document_ids": tuning_ids if tuning_ids is not None else {"different-document"},
        }],
        tuning_manifest={
            "schema_version": _MODULE.TUNING_MANIFEST_SCHEMA_VERSION,
            "datasets": [{"sha256": manifest_sha256 or tuning_sha256}],
        },
        max_p95_latency_ms=1000,
        **kwargs,
    )


def test_accepts_complete_disjoint_source_verified_case():
    case = _case()
    artifact = _artifact(case)

    report = _evaluate(artifact, [case], expected_source_revision="release-commit")

    assert report["accepted"] is True


def test_rejects_tuned_unadjudicated_and_failed_cases():
    case = _case()
    case.pop("evaluation_split")
    case.pop("adjudication")
    failed = _record()
    failed["agent_evaluation"]["cells"]["grounded_answer"]["status"] = "fail"
    artifact = _artifact(case)
    artifact["items"][0]["langgraph"] = failed
    artifact["items"][0]["llamaindex"] = failed

    report = _evaluate(artifact, [case], tuning_ids={"held-out-document"})

    assert report["accepted"] is False
    assert any("evaluation_split=held_out" in blocker for blocker in report["blockers"])
    assert any("document overlap" in blocker for blocker in report["blockers"])
    assert any("required cells" in blocker for blocker in report["blockers"])


def test_rejects_malformed_or_unverifiable_launch_contract():
    case = _case()
    artifact = _artifact(case)
    artifact["artifact_schema_version"] = "unknown"
    artifact["run_id"] = "different-run"
    artifact["provenance"]["dataset"]["ordered_case_keys"] = ["synthetic-pass"]
    artifact["provenance"]["configuration"].pop("ollama_answer_model")

    report = _evaluate(artifact, [case], expected_source_revision="release-commit")

    assert report["accepted"] is False
    assert any("artifact_schema_version" in blocker for blocker in report["blockers"])
    assert any("run_id" in blocker for blocker in report["blockers"])
    assert any("ordered case keys" in blocker for blocker in report["blockers"])
    assert any("configuration" in blocker for blocker in report["blockers"])


def test_rejects_nested_tuning_document_overlap_and_stale_revision():
    case = _case()
    case["expected_evidence_graph"]["nodes"] = [
        {"expected_document_ids": ["nested-tuning-document"]}
    ]
    artifact = _artifact(case)

    report = _evaluate(
        artifact,
        [case],
        tuning_ids={"nested-tuning-document"},
        expected_source_revision="newer-release",
    )

    assert report["accepted"] is False
    assert any("document overlap" in blocker for blocker in report["blockers"])
    assert any("release revision" in blocker for blocker in report["blockers"])


def test_ignores_diagnostic_metadata_document_hits_for_disjointness():
    case = _case()
    case["source_metadata"] = {
        "selected_document_metadata_hits": [
            {"source_document_id": "tuning-document", "score": 0.01}
        ]
    }
    artifact = _artifact(case)

    report = _evaluate(
        artifact,
        [case],
        tuning_ids={"tuning-document"},
        expected_source_revision="release-commit",
    )

    assert report["accepted"] is True


def test_rejects_duplicate_dataset_case_ids():
    case = _case()
    artifact = _artifact(case)
    artifact["case_count"] = 2
    artifact["items"] = [artifact["items"][0], artifact["items"][0]]
    artifact["provenance"]["dataset"]["ordered_case_keys"] *= 2

    report = _evaluate(artifact, [case, case], expected_source_revision="release-commit")

    assert report["accepted"] is False
    assert any("duplicate case_id" in blocker for blocker in report["blockers"])


def test_rejects_missing_graph_outcome_category_and_artifact_category_mismatch():
    missing_graph = _case()
    missing_graph["expected_evidence_graph"] = None
    artifact = _artifact(missing_graph)

    report = _evaluate(artifact, [missing_graph])

    assert report["accepted"] is False
    assert report["dataset"]["missing_expected_evidence_graph_case_ids"] == ["case-1"]
    assert report["dataset"]["missing_expected_outcome_case_ids"] == ["case-1"]
    assert report["dataset"]["missing_category_case_ids"] == ["case-1"]
    assert any("artifact categories do not match" in blocker for blocker in report["blockers"])

    missing_outcome = _case()
    missing_outcome["expected_evidence_graph"].pop("expected_outcome")
    report = _evaluate(_artifact(missing_outcome), [missing_outcome])
    assert any("lack explicit expected_outcome" in blocker for blocker in report["blockers"])


def test_reports_missing_underfilled_and_unexpected_coverage_categories():
    case = _case()
    policy = _policy()
    policy["required_categories"] = {"single_hop_control": 2, "cross_document": 1}

    report = _evaluate(_artifact(case), [case], coverage_policy=policy)

    assert report["accepted"] is False
    assert report["dataset"]["missing_categories"] == ["cross_document"]
    assert report["dataset"]["underfilled_categories"] == {
        "cross_document": {"actual": 0, "required": 1},
        "single_hop_control": {"actual": 1, "required": 2},
    }

    case["expected_evidence_graph"]["category"] = "undeclared"
    artifact = _artifact(case)
    artifact["items"][0]["agent_case_category"] = "undeclared"
    report = _evaluate(artifact, [case], coverage_policy=_policy())
    assert report["dataset"]["unexpected_categories"] == ["undeclared"]


def test_reports_underfilled_graph_modes_and_expected_outcomes():
    case = _case()
    policy = _policy()
    policy["required_graph_modes"] = {"single": 1, "dependent": 1}
    policy["required_outcomes"] = {"answerable": 1, "insufficient": 1}

    report = _evaluate(_artifact(case), [case], coverage_policy=policy)

    assert report["accepted"] is False
    assert report["dataset"]["graph_mode_counts"] == {}
    assert report["dataset"]["underfilled_graph_modes"] == {
        "dependent": {"actual": 0, "required": 1},
        "single": {"actual": 0, "required": 1},
    }
    assert report["dataset"]["expected_outcome_counts"] == {"answerable": 1}
    assert report["dataset"]["underfilled_outcomes"] == {
        "insufficient": {"actual": 0, "required": 1}
    }


def test_rejects_tuning_hash_not_pinned_by_manifest():
    case = _case()
    report = _evaluate(
        _artifact(case),
        [case],
        tuning_sha256="a" * 64,
        manifest_sha256="b" * 64,
    )

    assert report["accepted"] is False
    assert any("hashes do not exactly match" in blocker for blocker in report["blockers"])
    assert report["dataset"]["tuning_dataset_sha256"] == ["a" * 64]


def test_reports_source_verified_human_review_and_reanchor_state():
    case = _case()
    case["adjudication"]["human_reviewed"] = True
    case["adjudication"]["source_snippet_reanchored"] = True

    report = _evaluate(
        _artifact(case),
        [case],
        dataset_manifest={
            "output_sha256": "hash",
            "ordered_case_ids": ["case-1"],
            "source_snippets_reanchored": True,
        },
    )

    assert report["accepted"] is True
    assert report["dataset"]["adjudication_status_counts"] == {"source_verified": 1}
    assert report["dataset"]["human_reviewed_case_count"] == 1
    assert report["dataset"]["source_snippet_reanchor"] == {
        "manifest_status": True,
        "case_true_count": 1,
        "case_false_count": 0,
        "case_reported_count": 1,
    }


def test_policy_can_require_human_review_reanchoring_and_explicit_case_budgets():
    case = _case()
    policy = _policy()
    policy["review_requirements"] = {
        "require_human_reviewed": True,
        "require_source_snippet_reanchored": True,
    }
    policy["case_budget_requirements"] = {
        "require_explicit": True,
        "max_agent_latency_ms": 120_000,
        "max_agent_total_tokens": 12_000,
    }

    blocked = _evaluate(
        _artifact(case),
        [case],
        coverage_policy=policy,
        dataset_manifest={"output_sha256": "hash", "ordered_case_ids": ["case-1"]},
    )
    assert blocked["accepted"] is False
    assert any("requires human review" in blocker for blocker in blocked["blockers"])
    assert any("requires every source snippet" in blocker for blocker in blocked["blockers"])
    assert any("explicit budgets" in blocker for blocker in blocked["blockers"])

    case["adjudication"].update({
        "human_reviewed": True,
        "source_snippet_reanchored": True,
    })
    case["source_metadata"] = {
        "max_agent_latency_ms": 120_000,
        "max_agent_total_tokens": 12_000,
    }
    accepted = _evaluate(
        _artifact(case),
        [case],
        coverage_policy=policy,
        dataset_manifest={
            "output_sha256": "hash",
            "ordered_case_ids": ["case-1"],
            "source_snippets_reanchored": True,
        },
    )
    assert accepted["accepted"] is True
    assert accepted["dataset"]["case_budget_requirements"]["invalid_case_ids"] == []


def test_policy_required_reproducibility_accepts_matching_independent_run():
    case = _case()
    first = _artifact(case)
    second = copy.deepcopy(first)
    second["run_id"] = "run-2"
    second["provenance"]["run_id"] = "run-2"

    report = _evaluate(
        first,
        [case],
        coverage_policy=_policy(reproducibility_required=True),
        second_artifact=second,
    )

    assert report["accepted"] is True
    assert report["reproducibility"]["passed"] is True


def test_policy_required_reproducibility_fails_closed_and_reports_differences():
    case = _case()
    first = _artifact(case)

    missing = _evaluate(
        first,
        [case],
        coverage_policy=_policy(reproducibility_required=True),
    )
    assert missing["accepted"] is False
    assert any("requires a second artifact" in blocker for blocker in missing["blockers"])

    second = copy.deepcopy(first)
    second["run_id"] = "run-2"
    second["provenance"]["run_id"] = "run-2"
    second["provenance"]["configuration"]["result_limit"] = 20
    second["items"][0]["agent_case_category"] = "wrong-category"
    second["items"][0]["langgraph"]["agent_evaluation"]["cells"]["tool_selection"]["status"] = "fail"
    second["items"][0]["llamaindex"]["elapsed_ms"] = 1000

    report = _evaluate(
        first,
        [case],
        coverage_policy=_policy(reproducibility_required=True),
        second_artifact=second,
    )
    assert report["accepted"] is False
    assert "configuration" in report["reproducibility"]["identity_mismatches"]
    assert report["reproducibility"]["category_mismatches"] == ["case-1"]
    assert len(report["reproducibility"]["cell_mismatches"]) == 1
    assert len(report["reproducibility"]["latency_violations"]) == 1

    malformed_policy = _policy()
    malformed_policy["reproducibility"]["required"] = "yes"
    malformed = _evaluate(first, [case], coverage_policy=malformed_policy)
    assert malformed["accepted"] is False
    assert any("required must be boolean" in blocker for blocker in malformed["blockers"])


def test_cli_valid_input_without_frozen_policy_or_tuning_manifest_fails_closed(tmp_path, monkeypatch):
    case = _case()
    artifact = tmp_path / "artifact.json"
    dataset = tmp_path / "dataset.jsonl"
    output = tmp_path / "acceptance.json"
    artifact.write_text(json.dumps(_artifact(case)), encoding="utf-8")
    dataset.write_text(json.dumps(case) + "\n", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_production_acceptance.py",
            "--artifact", str(artifact),
            "--dataset", str(dataset),
            "--expected-source-revision", "release-commit",
            "--output", str(output),
        ],
    )

    assert _MODULE.main() == 1
    report = json.loads(output.read_text(encoding="utf-8"))
    assert any("coverage policy" in blocker for blocker in report["blockers"])
    assert any("tuning manifest" in blocker for blocker in report["blockers"])


def test_cli_accepts_byte_pinned_policy_dataset_and_tuning_inputs(tmp_path, monkeypatch):
    case = _case()
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(json.dumps(case) + "\n", encoding="utf-8")
    dataset_hash = _MODULE._sha256(dataset)
    artifact = tmp_path / "artifact.json"
    artifact.write_text(json.dumps(_artifact(case, dataset_hash=dataset_hash)), encoding="utf-8")
    policy = tmp_path / "coverage-policy.json"
    policy.write_text(json.dumps(_policy()), encoding="utf-8")
    tuning_case = _case()
    tuning_case["source_document_id"] = "different-document"
    tuning = tmp_path / "tuning.jsonl"
    tuning.write_text(json.dumps(tuning_case) + "\n", encoding="utf-8")
    tuning_manifest = tmp_path / "tuning-manifest.json"
    tuning_manifest.write_text(json.dumps({
        "schema_version": _MODULE.TUNING_MANIFEST_SCHEMA_VERSION,
        "datasets": [{"sha256": _MODULE._sha256(tuning)}],
    }), encoding="utf-8")
    output = tmp_path / "acceptance.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_production_acceptance.py",
            "--artifact", str(artifact),
            "--dataset", str(dataset),
            "--coverage-policy", str(policy),
            "--tuning-dataset", str(tuning),
            "--tuning-manifest", str(tuning_manifest),
            "--expected-source-revision", "release-commit",
            "--output", str(output),
        ],
    )

    assert _MODULE.main() == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["accepted"] is True
    assert report["coverage_policy"]["sha256"] == _MODULE._sha256(policy)
    assert report["dataset"]["tuning_manifest_sha256"] == _MODULE._sha256(tuning_manifest)


def test_cli_writes_blocked_report_for_malformed_real_schema_input(tmp_path, monkeypatch):
    artifact = tmp_path / "artifact.json"
    dataset = tmp_path / "dataset.jsonl"
    output = tmp_path / "acceptance.json"
    artifact.write_text("{malformed", encoding="utf-8")
    dataset.write_text(json.dumps(_case()) + "\n", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_production_acceptance.py",
            "--artifact",
            str(artifact),
            "--dataset",
            str(dataset),
            "--expected-source-revision",
            "release-commit",
            "--output",
            str(output),
        ],
    )

    assert _MODULE.main() == 1
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["accepted"] is False
    assert report["blockers"][0].startswith("unverifiable input: JSONDecodeError:")
