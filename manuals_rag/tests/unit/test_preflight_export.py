from types import SimpleNamespace

import pytest

from manuals_rag_evals.preflight_export import (
    build_preflight_export_report,
    preflight_exit_code,
    should_run_case_evaluation,
)


def _args(tmp_path):
    dataset = tmp_path / "input.jsonl"
    dataset.write_text('{"case_id":"case-1"}\n')
    return SimpleNamespace(
        run_id="preflight-offline-test",
        provenance={"source": {"revision": "offline-test"}},
        dataset=dataset,
        corpus_id=["manuals_vendor_keyence"],
        offset=0,
        limit=48,
        max_hops=6,
        started_at="2026-10-22T00:00:00+00:00",
    )


@pytest.mark.parametrize(
    "passed,status,exit_status",
    [(True, "ready", 0), (False, "blocked", 1)],
)
def test_preflight_export_is_detailed_and_model_free(tmp_path, passed, status, exit_status):
    preflight = {
        "version": "corpus-preflight-v1",
        "passed": passed,
        "status": status,
        "case_count": 1,
        "ready_cases": 1 if passed else 0,
        "invalid_fixture_cases": 0,
        "corpus_mismatch_cases": 0 if passed else 1,
        "cases": [{"case_id": "case-1", "status": status}],
    }

    report = build_preflight_export_report(
        _args(tmp_path), preflight, completed_at="2026-10-22T00:01:00+00:00"
    )

    assert report["complete"] is passed
    assert report["status"] == status
    assert report["process_exit_status"] == exit_status
    assert report["corpus_preflight"] == preflight
    assert report["items"] == []
    assert "answer" not in report and "prompt" not in report
    assert ("failure" in report) is (not passed)


@pytest.mark.parametrize("preflight_only,expected", [(True, False), (False, True)])
def test_preflight_control_gate_is_explicit(preflight_only, expected):
    assert should_run_case_evaluation(preflight_only=preflight_only) is expected


@pytest.mark.parametrize(
    "passed,preflight_only,expected",
    [(True, True, 0), (False, True, 1), (True, False, 0), (False, False, 0)],
)
def test_preflight_exit_code_preserves_normal_cli_behavior(passed, preflight_only, expected):
    assert preflight_exit_code(passed=passed, preflight_only=preflight_only) == expected
