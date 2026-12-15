from __future__ import annotations

import json
import importlib.util
from pathlib import Path


def _load_module():
    path = Path(__file__).parents[2] / "scripts" / "maintenance" / "build_eval_catalog.py"
    spec = importlib.util.spec_from_file_location("build_eval_catalog", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_catalog_reconciles_duplicate_cases_and_marks_one_row_latest_run(tmp_path):
    module = _load_module()
    (tmp_path / "retrieval_eval_dataset_20260906_215604.jsonl").write_text(
        json.dumps({"case_id": "case-a"}) + "\n" + json.dumps({"case_id": "case-b"}) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "retrieval_eval_results_20260906_215604.jsonl").write_text(
        json.dumps({"case": {"case_id": "case-a"}, "evaluation": {"passed": True}})
        + "\n",
        encoding="utf-8",
    )
    (tmp_path / "retrieval_eval_summary_20260906_215604.json").write_text(
        json.dumps({"total_queries": 2}), encoding="utf-8"
    )
    (tmp_path / "retrieval_eval_summary_20260907_222934.json").write_text(
        json.dumps({"total_queries": 1}), encoding="utf-8"
    )
    (tmp_path / "retrieval_eval_manifest_20260906_215604.json").write_text(
        json.dumps({"dataset_path": "retrieval_eval_dataset_20260906_215604.jsonl"}),
        encoding="utf-8",
    )
    (tmp_path / "retrieval_accuracy_question_bank_manifest.json").write_text(
        json.dumps({"question_bank": {"exploratory_questions": 208}}),
        encoding="utf-8",
    )

    catalog = module.build(tmp_path)

    assert catalog["inventory"]["dataset_rows"] == 2
    assert catalog["inventory"]["result_rows"] == 1
    assert catalog["inventory"]["unique_dataset_case_ids"] == 2
    assert catalog["inventory"]["dataset_case_ids_without_result"] == 1
    assert catalog["inventory"]["result_rows_by_pass_flag"] == {"True": 1}
    assert catalog["active_candidates"]["latest_timestamped_run"]["classification"] == (
        "focused_diagnostic"
    )
    assert catalog["question_bank_tracking"]["recorded_exploratory_questions"] == 208
