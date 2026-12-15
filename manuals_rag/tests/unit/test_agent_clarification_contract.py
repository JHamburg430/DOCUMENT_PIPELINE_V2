"""Staged clarification contract tests for the agent controller.

These tests model a real conversation boundary: the initial request is
intentionally underspecified, the harness may inject context only after the
agent asks for it, and the second turn must use that context to reach a
grounded answer.  The optional live test runs the same contract against the
configured local model when explicitly enabled.
"""

from __future__ import annotations

import os
from dataclasses import replace

import pytest

from manuals_rag_answering import react_agent


CORPUS_A = "manuals_vendor_keyence"
CORPUS_B = "rag_canary_ljs8000_docling_20261022_v2"
ENRICHED_QUERY = (
    "What should I check when a trigger signal error occurs? "
    "The user clarified: LJ-S8000, Error Number 13301."
)


def _grounded_answer(query: str) -> dict:
    return {
        "answer": (
            "For LJ-S8000 Error Number 13301, check the PLC connection and PLC settings. "
            "If PLC-Link is not used, select Disable PLC-Link. After a trigger input, "
            "check that the data-memory destination is within the PLC format range."
        ),
        "confidence": "high",
        "used_documents": [{
            "document_id": "lj-s8000-document",
            "version": "lj-s8000-version",
            "title": "LJ-S8000 Series User's Manual",
        }],
        "citations": [{
            "chunk_id": "lj-s8000-error-13301",
            "document_id": "lj-s8000-document",
            "pages": [487],
        }],
        "warnings": [],
        "followup_questions": [],
        "insufficient_evidence": False,
        "retrieval_trace": {
            "sufficient": True,
            "stop_reason": "sufficient",
            "verification_facets": [{
                "facet_id": "trigger_corrective_action",
                "required": True,
                "status": "confirmed",
                "evidence_chunk_ids": ["lj-s8000-error-13301"],
            }],
        },
    }


def _run_staged_contract(monkeypatch, *, live_model: bool = False) -> dict:
    """Run the two-turn contract and fail if the first turn skips clarification."""
    settings = replace(react_agent.settings, agent_evidence_gate_enabled=False)
    monkeypatch.setattr(react_agent, "settings", settings)
    events: list[dict] = []
    search_calls: list[str] = []
    successful_model_calls = 0

    if not live_model:
        model_outputs = iter([
            ({
                "decision": "clarify",
                "question": "Which product and error number are you seeing?",
                "missing_context": "product_or_scope",
                "rationale": "Two manuals are selected and the product/error discriminator is missing.",
            }, ""),
            ({
                "decision": "proceed",
                "question": "",
                "missing_context": "",
                "rationale": "The clarified product and error number are sufficient.",
            }, ""),
            ({
                "action": "manuals_rag",
                "query": ENRICHED_QUERY,
                "rationale": "Search the clarified product and error number.",
            }, ""),
        ])
        monkeypatch.setattr(react_agent, "chat_json", lambda **_kwargs: next(model_outputs))
    else:
        real_chat_json = react_agent.chat_json

        def counted_chat_json(**kwargs):
            nonlocal successful_model_calls
            result = real_chat_json(**kwargs)
            successful_model_calls += 1
            return result

        monkeypatch.setattr(react_agent, "chat_json", counted_chat_json)

    partial = "What should I check when a trigger signal error occurs?"
    first = react_agent.run_react_agent(
        query=partial,
        backend="langgraph_agent",
        rag_tool=lambda *_args: (_ for _ in ()).throw(AssertionError("must clarify before search")),
        corpus_context={"corpus_ids": [CORPUS_A, CORPUS_B]},
        max_tool_calls=2,
        event_callback=events.append,
    )

    question = (first.get("followup_questions") or [""])[0]
    assert question, "The model/controller must request missing details before searching."
    assert first["insufficient_evidence"] is True
    assert not any(event.get("event") == "tool_call_started" for event in events)

    # The harness supplies the requested detail only after a real clarification
    # was emitted.  A missing or empty question therefore fails the test above.
    second = react_agent.run_react_agent(
        query=ENRICHED_QUERY,
        backend="langgraph_agent",
        rag_tool=lambda query, _backend, _relay: (
            search_calls.append(query) or _grounded_answer(query)
        ),
        corpus_context={"corpus_ids": [CORPUS_B]},
        max_tool_calls=1,
        event_callback=events.append,
    )

    assert search_calls == [ENRICHED_QUERY]
    assert second["insufficient_evidence"] is False
    assert second["citations"] == [{
        "chunk_id": "lj-s8000-error-13301",
        "document_id": "lj-s8000-document",
        "pages": [487],
    }]
    assert "PLC" in second["answer"]
    assert "Disable PLC-Link" in second["answer"]
    if live_model:
        assert successful_model_calls >= 2, "The live contract must receive real model responses on both turns."
    return {
        "clarification": question,
        "first": first,
        "second": second,
        "events": events,
        "successful_model_calls": successful_model_calls,
    }


def test_partial_information_must_be_clarified_then_injected_before_grounded_answer(monkeypatch):
    result = _run_staged_contract(monkeypatch)

    assert "product" in result["clarification"].lower()
    assert "error" in result["clarification"].lower()
    assert result["second"]["retrieval_trace"]["stop_reason"] == "sufficient"


def test_live_model_partial_information_clarification_contract(monkeypatch):
    """Run the staged contract against the configured model when requested."""
    if os.getenv("RUN_LIVE_AGENT_CONTRACT_TESTS", "").lower() not in {"1", "true", "yes"}:
        pytest.skip("Set RUN_LIVE_AGENT_CONTRACT_TESTS=1 to enable local-model calls")
    result = _run_staged_contract(monkeypatch, live_model=True)
    assert result["clarification"].strip()
    assert result["second"]["insufficient_evidence"] is False
    assert result["second"]["citations"]

