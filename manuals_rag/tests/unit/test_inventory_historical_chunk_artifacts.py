import importlib.util
from pathlib import Path


def _module():
    path = Path(__file__).resolve().parents[2] / "scripts/benchmark/inventory_historical_chunk_artifacts.py"
    spec = importlib.util.spec_from_file_location("historical_chunk_inventory_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_inventory_hashes_content_without_emitting_it(tmp_path):
    module = _module()
    p = tmp_path / "retrieval_eval_results_test.jsonl"
    p.write_text('{"case":{"case_id":"case-1"},"top_results":[{"chunk_id":"chunk-1","content":"private source text","metadata":{"ingest_run_id":"run-1"},"pages":[4]}]}\n')
    result = module.inventory(tmp_path, {"chunk-1"})
    row = result["chunks"]["chunk-1"][0]
    assert result["chunks_with_historical_content"] == 1
    assert row["content_chars"] == len("private source text")
    assert "private source text" not in str(result)
