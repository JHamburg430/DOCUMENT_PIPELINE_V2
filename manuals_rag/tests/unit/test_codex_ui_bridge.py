from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[2] / "scripts" / "codex_ui_bridge.py"
SPEC = spec_from_file_location("codex_ui_bridge", MODULE_PATH)
BRIDGE = module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(BRIDGE)


def test_codex_options_contract_is_bounded_and_validated():
    parsed = BRIDGE.parse_codex_options(
        '{"message":"Verified the failure cluster.","options":['
        '{"id":"inspect_recall","label":"Inspect recall","description":"Review representative misses."},'
        '{"id":"generate_tests","label":"Generate tests","description":"Create durable regressions."}'
        '],"recommended_option_id":"inspect_recall"}'
    )
    assert parsed["message"] == "Verified the failure cluster."
    assert [item["id"] for item in parsed["options"]] == ["inspect_recall", "generate_tests"]
    assert parsed["recommended_option_id"] == "inspect_recall"


def test_codex_options_contract_rejects_non_json_or_empty_options():
    assert BRIDGE.parse_codex_options("not structured") == {}
    assert BRIDGE.parse_codex_options('{"message":"no buttons","options":[]}') == {}
