from __future__ import annotations

import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/benchmark/compare_deterministic_replay.py"
spec = importlib.util.spec_from_file_location("compare_deterministic_replay", SCRIPT)
assert spec and spec.loader
compare_tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare_tool)


def test_comparison_retains_content_contract_split_and_page_mismatch() -> None:
    manifest = ROOT / "test_reports/deterministic_replay_manifest_20261022_staged_v1.json"
    replay = ROOT / "test_reports/deterministic_replay_20261022_staged_v1/replay"
    output = ROOT / "test_reports/deterministic_replay_comparison_test_tmp.json"
    if output.exists():
        output.unlink()
    result = compare_tool.compare(manifest, replay, output)
    try:
        assert result["unique_historical_chunk_ids"] == 24
        assert result["document_scoped_references"] == 25
        assert result["unique_ids_with_historical_content"] == 16
        assert result["unique_ids_contract_only"] == 8
        assert result["content_hash_matches"] == 2
        assert result["same_page_matches"] == 1
        assert result["variant_selection"] == "none"
    finally:
        output.unlink(missing_ok=True)
