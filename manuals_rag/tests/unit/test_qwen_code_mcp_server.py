from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


MODULE_PATH = Path(__file__).parents[2] / "scripts" / "qwen_code_mcp_server.py"


@pytest.fixture
def bridge(monkeypatch):
    # Importing the real bridge requires the optional MCP dependency. Test the
    # pure contract helpers with a tiny shim instead of making core CI install it.
    source = MODULE_PATH.read_text()
    namespace = {
        "Any": object,
        "ALLOWED_ORCHESTRATORS": {"baseline", "langgraph_agent", "llamaindex_agent"},
    }
    # The contract helper is intentionally small; execute only its definition.
    helper = source.split("def _payload(", 1)[1].split("def _post(", 1)[0]
    exec("def _payload(" + helper, namespace)
    return namespace


def test_payload_preserves_existing_agent_contract(bridge):
    payload = bridge["_payload"]("sensor alarm", ["baseline"], None, "langgraph_agent", 4, 30.0)
    assert payload["response_mode"] == "answer_with_citations"
    assert payload["retrieval_orchestrator"] == "langgraph_agent"
    assert payload["max_retrieval_hops"] == 4


def test_payload_rejects_unsafe_or_ambiguous_inputs(bridge):
    with pytest.raises(ValueError, match="corpus_ids"):
        bridge["_payload"]("question", [], None, "langgraph_agent", 4, None)
    with pytest.raises(ValueError, match="unsupported"):
        bridge["_payload"]("question", ["c"], None, "new_controller", 4, None)


def test_payload_rejects_blank_query(bridge):
    with pytest.raises(ValueError, match="empty"):
        bridge["_payload"]("  ", ["c"], None, "baseline", 1, None)
