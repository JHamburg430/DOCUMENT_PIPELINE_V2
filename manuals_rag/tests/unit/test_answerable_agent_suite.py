from __future__ import annotations

import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "benchmark" / "validate_answerable_agent_suite.py"
SPEC = importlib.util.spec_from_file_location("validate_answerable_agent_suite", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


MANIFEST = ROOT / "tests" / "fixtures" / "ljs8000_docling_v2_answerable_agent_eval_v1.json"
CASES = ROOT / "tests" / "fixtures" / "ljs8000_docling_v2_answerable_agent_eval_v1.jsonl"


def test_ljs8000_answerable_suite_is_source_scoped_and_valid():
    report = MODULE.validate_suite(MANIFEST, CASES)
    assert report["valid"] is True
    assert report["case_count"] == 2
    assert report["answerable_cases"] == 2


def test_answerable_suite_rejects_terms_not_present_in_reviewed_source(tmp_path: Path):
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    case = json.loads(CASES.read_text(encoding="utf-8").splitlines()[0])
    case["expected_evidence"][0]["expected_terms"].append("unsupported invented value")
    manifest_path = tmp_path / "manifest.json"
    cases_path = tmp_path / "cases.jsonl"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    cases_path.write_text(json.dumps(case) + "\n", encoding="utf-8")
    report = MODULE.validate_suite(manifest_path, cases_path)
    assert report["valid"] is False
    assert any("term_not_in_source_snippet" in failure for failure in report["failures"][0]["failures"])


def test_answerable_suite_rejects_unscoped_evidence(tmp_path: Path):
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    case = json.loads(CASES.read_text(encoding="utf-8").splitlines()[0])
    case["expected_evidence"][0].pop("document_version_id")
    manifest_path = tmp_path / "manifest.json"
    cases_path = tmp_path / "cases.jsonl"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    cases_path.write_text(json.dumps(case) + "\n", encoding="utf-8")
    report = MODULE.validate_suite(manifest_path, cases_path)
    assert report["valid"] is False
    assert any("version_scope_mismatch" in failure for failure in report["failures"][0]["failures"])
