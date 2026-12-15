from manuals_rag_answering import react_agent
from manuals_rag_answering import evidence_gate
from manuals_rag_answering import agentic_retrieval
from manuals_rag_answering.generator import SYSTEM_PROMPT
from dataclasses import replace


def _rag_answer(answer: str, chunk_id: str) -> dict:
    return {
        "answer": answer,
        "confidence": "high",
        "used_documents": [{"document_id": "doc", "version": "v1", "title": "Manual"}],
        "citations": [{"chunk_id": chunk_id, "document_id": "doc", "pages": [1]}],
        "warnings": [],
        "followup_questions": [],
        "insufficient_evidence": False,
    }


def test_react_agent_uses_rag_first_and_can_call_it_multiple_times(monkeypatch):
    # This test isolates controller sequencing with synthetic citations; the
    # production default is fail-closed and requires passage-bound evidence.
    monkeypatch.setattr(
        react_agent,
        "settings",
        replace(react_agent.settings, agent_evidence_gate_enabled=False),
    )
    model_outputs = iter(
        [
            ({"action": "manuals_rag", "query": "find voltage", "rationale": "first fact"}, ""),
            ({"action": "manuals_rag", "query": "find current", "rationale": "second fact"}, ""),
            ({"action": "finish", "query": "", "rationale": "complete"}, ""),
            (
                {
                    "answer": "Voltage and current are both grounded.",
                    "confidence": "high",
                    "citation_indices": [1, 2],
                    "insufficient_evidence": False,
                    "followup_questions": [],
                    "memory_updates": ["User is working with model CA-U5."],
                },
                "",
            ),
        ]
    )
    monkeypatch.setattr(react_agent, "chat_json", lambda **_kwargs: next(model_outputs))
    calls = []
    events = []

    def rag_tool(query, backend, relay):
        calls.append((query, backend))
        relay({"event": "plan_completed", "plan": {"hops": []}})
        return _rag_answer(f"Answer for {query}", f"chunk-{len(calls)}")

    result = react_agent.run_react_agent(
        query="What are the voltage and current?",
        backend="langgraph_agent",
        rag_tool=rag_tool,
        history=[{"role": "user", "content": "We are discussing CA-U5."}],
        memory=["Current product is CA-U5."],
        max_tool_calls=4,
        event_callback=events.append,
    )

    assert calls == [("What are the voltage and current?", "langgraph_agent"), ("find current", "langgraph_agent")]
    assert result["agent_trace"]["rag_call_count"] == 2
    assert [citation["chunk_id"] for citation in result["citations"]] == ["chunk-1", "chunk-2"]
    assert result["memory_updates"] == ["User is working with model CA-U5."]
    assert result["debug_final_decision_context"]["request"] == "What are the voltage and current?"
    assert result["debug_final_decision_context"]["finalization"] == "model_finalizer"
    assert len(result["debug_final_decision_context"]["tool_observations"]) == 2
    assert events[1]["event"] == "tool_call_started"
    assert events[1]["tool"] == "manuals_rag"


def test_rag_adapter_receives_parent_remaining_budget():
    calls = []

    def budget_aware_rag(query, backend, relay, *, max_seconds):
        calls.append((query, backend, max_seconds))
        return _rag_answer("Budget-aware result.", "chunk-budget")

    result = react_agent._call_rag_tool(
        budget_aware_rag,
        "find the setting",
        "langgraph_agent",
        lambda _event: None,
        max_seconds=17.25,
    )

    assert result["answer"] == "Budget-aware result."
    assert calls == [("find the setting", "langgraph_agent", 17.25)]


def test_finalizer_can_combine_primary_and_complementary_evidence(monkeypatch):
    captured = []
    monkeypatch.setattr(
        react_agent,
        "chat_json",
        lambda **kwargs: (
            captured.append(kwargs["messages"]) or ({
                "answer": "Check Trigger Ready first, then check PLC connection and settings.",
                "confidence": "high",
                "citation_indices": [1, 2],
                "insufficient_evidence": False,
                "followup_questions": [],
                "memory_updates": [],
            }, "")
        ),
    )
    result = {
        "answer": "Check PLC connection and settings.",
        "confidence": "high",
        "used_documents": [{"document_id": "doc", "version": "v1", "title": "Manual"}],
        "citations": [{"chunk_id": "plc-action", "document_id": "doc", "pages": [487]}],
        "evidence_results": [
            {"chunk_id": "plc-action", "source_document_id": "doc", "pages": [487], "content": "Check PLC connection and settings."},
            {"chunk_id": "trigger-cause", "source_document_id": "doc", "pages": [266], "content": "Trigger input is not accepted when Trigger Ready is not high."},
        ],
        "evidence_roles": {"plc-action": "primary_support", "trigger-cause": "complementary_support"},
        "complementary_chunk_ids": ["trigger-cause"],
        "related_evidence": [{
            "chunk_id": "trigger-setting",
            "source_document_id": "doc",
            "pages": [303],
            "content_excerpt": "Disable PLC-Link when it is not used.",
            "evidence_role": "complementary_support",
            "proof_status": "context_only",
        }],
        "insufficient_evidence": False,
        "warnings": [],
        "followup_questions": [],
        "retrieval_trace": {"sufficient": True},
    }
    observations = [{"tool": "manuals_rag", "input": "trigger signal error", "status": "ok", "result": result}]

    finalized = react_agent._finalize(query="What should I check?", history=[], memory=[], observations=observations)

    assert [item["chunk_id"] for item in finalized["citations"]] == ["plc-action", "trigger-cause"]
    assert "complementary_support" in captured[0][1]["content"]
    assert "Trigger input is not accepted" in captured[0][1]["content"]
    assert "Source-faithful fact ledger" in captured[0][1]["content"]
    assert "Bounded raw evidence excerpts" in captured[0][1]["content"]
    assert finalized["related_evidence"][0]["chunk_id"] == "trigger-setting"


def test_verified_controller_answer_preserves_exact_value_and_matching_context():
    chunk_id = "exw-confirmed"
    result = {
        **_rag_answer("model finalizer omitted the start-of-program instruction.", chunk_id),
        "used_documents": [{"document_id": "doc", "version": "v1", "title": "Manual"}],
        "evidence_results": [{
            "chunk_id": chunk_id,
            "source_document_id": "doc",
            "pages": [192],
            "content": "During inspection, use the EXW command to change the object type.",
            "metadata": {
                "local_rerank_context": (
                    "During inspection, use the EXW command to change the object type.\n"
                    "Start of program Specify the object number using the command [EXW]."
                )
            },
        }],
        "retrieval_trace": {
            "verification_facets": [{
                "required": True,
                "status": "confirmed",
                "evidence_chunk_ids": [chunk_id],
                "confirmed_value": "During inspection, use the EXW command to change the object type.",
                "evidence": [{"chunk_id": chunk_id, "quote": "During inspection, use the EXW command to change the object type."}],
            }]
        },
    }
    verified = react_agent._verified_controller_answer(
        "When should I use the EXW command to set the object number?",
        [{"tool": "manuals_rag", "result": result}],
    )

    assert verified is not None
    assert "During inspection, use the EXW command" in verified["answer"]
    assert "Start of program Specify the object number" not in verified["answer"]


def test_verified_controller_answer_does_not_promote_adjacent_setting_context():
    chunk_id = "min-match-confirmed"
    result = {
        **_rag_answer(
            "When the value is lowered too much, the number of erroneous detections increases.",
            chunk_id,
        ),
        "evidence_results": [{
            "chunk_id": chunk_id,
            "source_document_id": "doc",
            "pages": [138],
            "content": "When the value is lowered too much, the number of erroneous detections increases.",
            "metadata": {
                "context_window": (
                    "Current chunk: When the value is lowered too much, the number of erroneous detections increases.\n"
                    "Next chunk: Match% Ascend: Sort by correlation values in ascending order."
                )
            },
        }],
        "retrieval_trace": {
            "verification_facets": [{
                "required": True,
                "status": "confirmed",
                "evidence_chunk_ids": [chunk_id],
                "confirmed_value": "When the value is lowered too much, the number of erroneous detections increases.",
                "evidence": [{
                    "chunk_id": chunk_id,
                    "quote": "When the value is lowered too much, the number of erroneous detections increases.",
                }],
            }]
        },
    }

    verified = react_agent._verified_controller_answer(
        "How does lowering the Min. Match% value affect detection errors?",
        [{"tool": "manuals_rag", "result": result}],
    )

    assert verified is not None
    assert "erroneous detections increases" in verified["answer"]
    assert "Match% Ascend" not in verified["answer"]


def test_verified_controller_answer_rejects_adjacent_context_with_shared_query_terms():
    chunk_id = "min-match-confirmed"
    result = {
        **_rag_answer(
            "A degree of correlation lower than the lower limit is excluded from measurement candidates.",
            chunk_id,
        ),
        "evidence_results": [{
            "chunk_id": chunk_id,
            "source_document_id": "doc",
            "pages": [138],
            "content": "A degree of correlation lower than the lower limit is excluded from measurement candidates.",
            "metadata": {
                "context_window": (
                    "Current chunk: A degree of correlation lower than the lower limit is excluded from measurement candidates.\n"
                    "Next chunk: Match% Ascend: Sort by correlation values in ascending order."
                )
            },
        }],
        "retrieval_trace": {
            "verification_facets": [{
                "required": True,
                "status": "confirmed",
                "evidence_chunk_ids": [chunk_id],
                "confirmed_value": "A degree of correlation lower than the lower limit is excluded from measurement candidates.",
                "evidence": [{
                    "chunk_id": chunk_id,
                    "quote": "A degree of correlation lower than the lower limit is excluded from measurement candidates.",
                }],
            }]
        },
    }

    verified = react_agent._verified_controller_answer(
        "What does the Min. Match% value do?",
        [{"tool": "manuals_rag", "result": result}],
    )

    assert verified is not None
    assert "excluded from measurement candidates" in verified["answer"]
    assert "Match% Ascend" not in verified["answer"]


def test_verified_controller_answer_prefers_recovery_procedure_over_later_table_summary():
    procedure = {
        **_rag_answer(
            "During inspection, change the currently valid execute number to the next object type with EXW.",
            "procedure",
        ),
        "retrieval_trace": {
            "verification_facets": [{
                "required": True,
                "status": "confirmed",
                "evidence_chunk_ids": ["procedure"],
                "confirmed_value": "During inspection, change the currently valid execute number to the next object type with EXW.",
                "evidence": [{"chunk_id": "procedure", "quote": "During inspection, change the currently valid execute number to the next object type with EXW."}],
            }]
        },
    }
    table = {
        **_rag_answer("Write execute condition > EXW — Number-specified command No.: 41", "table"),
        "retrieval_trace": {
            "verification_facets": [{
                "required": True,
                "status": "confirmed",
                "evidence_chunk_ids": ["table"],
                "confirmed_value": "Write execute condition > EXW — Number-specified command No.: 41",
                "evidence": [{"chunk_id": "table", "quote": "Write execute condition > EXW — Number-specified command No.: 41"}],
            }]
        },
    }

    verified = react_agent._verified_controller_answer(
        "When should I use the EXW command to set the object number?",
        [
            {"tool": "manuals_rag", "result": procedure},
            {"tool": "manuals_rag", "result": table},
        ],
    )

    assert verified is not None
    assert "During inspection" in verified["answer"]
    assert verified["citations"][0]["chunk_id"] == "procedure"


def test_react_agent_forces_rag_as_first_tool(monkeypatch):
    outputs = iter(
        [
            ({"action": "finish", "query": "", "rationale": "incorrect early finish"}, ""),
            ({"action": "finish", "query": "", "rationale": "done"}, ""),
            (
                {
                    "answer": "Grounded answer.",
                    "confidence": "high",
                    "citation_indices": [1],
                    "insufficient_evidence": False,
                    "followup_questions": [],
                    "memory_updates": [],
                },
                "",
            ),
        ]
    )
    monkeypatch.setattr(react_agent, "chat_json", lambda **_kwargs: next(outputs))
    calls = []

    def rag_tool(query, _backend, _relay):
        calls.append(query)
        return _rag_answer("Grounded answer.", "chunk-1")

    result = react_agent.run_react_agent(
        query="What is the rating?",
        backend="llamaindex_agent",
        rag_tool=rag_tool,
        max_tool_calls=2,
    )

    assert calls == ["What is the rating?"]
    assert result["agent_trace"]["tool_calls"][0]["action"] == "manuals_rag"


def test_react_agent_can_ask_clarification_before_first_search(monkeypatch):
    events = []
    monkeypatch.setattr(
        react_agent,
        "_pre_search_decision",
        lambda **_kwargs: {
            "decision": "clarify",
            "rationale": "The request lacks a product or error discriminator.",
            "question": "Which product/model and error code are you referring to?",
        },
    )
    monkeypatch.setattr(
        react_agent,
        "chat_json",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("planner must not run before clarification")),
    )
    calls = []

    def rag_tool(query, _backend, _relay):
        calls.append(query)
        return _rag_answer("This search must not run.", "unexpected")

    result = react_agent.run_react_agent(
        query="What should I check when a trigger signal error occurs?",
        backend="langgraph_agent",
        rag_tool=rag_tool,
        corpus_context={"corpus_ids": ["rag_canary_ljs8000_docling_20261022_v2"]},
        max_tool_calls=4,
        event_callback=events.append,
    )

    assert calls == []
    assert result["followup_questions"] == ["Which product/model and error code are you referring to?"]
    assert result["answer"] == "I need one clarification before searching the manuals."
    assert result["agent_trace"]["finalization"] == "answerability_terminal"
    terminal = next(event for event in events if event["event"] == "answerability_terminal")
    assert terminal["step"] == 0
    assert terminal["question"] == "Which product/model and error code are you referring to?"


def test_single_selected_corpus_satisfies_product_scope_before_search(monkeypatch):
    events = []
    monkeypatch.setattr(
        react_agent,
        "settings",
        replace(react_agent.settings, agent_evidence_gate_enabled=False),
    )
    monkeypatch.setattr(
        react_agent,
        "_pre_search_decision",
        lambda **_kwargs: {
            "decision": "clarify",
            "missing_context": "product_or_scope",
            "rationale": "The request lacks a product discriminator.",
            "question": "Which product or device are you using?",
        },
    )
    monkeypatch.setattr(
        react_agent,
        "_plan_action",
        lambda **_kwargs: {
            "action": "manuals_rag",
            "query": "find the trigger signal procedure",
            "rationale": "Search the selected manual scope.",
            "finish_reason": "",
            "clarifying_question": "",
        },
    )
    calls = []

    def rag_tool(query, _backend, _relay):
        calls.append(query)
        return {
            **_rag_answer("Check the PLC connection and settings.", "chunk-1"),
            "retrieval_trace": {"sufficient": True, "stop_reason": "sufficient"},
        }

    result = react_agent.run_react_agent(
        query="What should I check when a trigger signal error occurs?",
        backend="langgraph_agent",
        rag_tool=rag_tool,
        corpus_context={"corpus_ids": ["rag_canary_ljs8000_docling_20261022_v2"]},
        max_tool_calls=1,
        event_callback=events.append,
    )

    assert calls == ["What should I check when a trigger signal error occurs?"]
    assert result["answer"] == "Check the PLC connection and settings."
    assert result["agent_trace"]["rag_call_count"] == 1
    scope_event = next(event for event in events if event["event"] == "pre_search_scope_satisfied")
    assert scope_event["reason"] == "single_selected_corpus"
    assert not any(event["event"] == "answerability_terminal" for event in events)


def test_multiple_corpora_return_selectable_scope_options_on_clarification(monkeypatch):
    events = []
    monkeypatch.setattr(
        react_agent,
        "_pre_search_decision",
        lambda **_kwargs: {
            "decision": "clarify",
            "missing_context": "product_or_scope",
            "rationale": "The request could match more than one manual.",
            "question": "Which product are you using?",
        },
    )
    result = react_agent.run_react_agent(
        query="How do I configure the trigger?",
        backend="langgraph_agent",
        rag_tool=lambda *_args: (_ for _ in ()).throw(AssertionError("search must wait for scope selection")),
        corpus_context={
            "corpus_ids": ["corpus-a", "corpus-b"],
            "corpus_catalog": [
                {"corpus_id": "corpus-a", "product_model": "LJ-S8000", "title": "LJ-S8000 Manual"},
                {"corpus_id": "corpus-b", "product_model": "CA-U5", "title": "CA-U5 Manual"},
            ],
        },
        event_callback=events.append,
    )

    assert result["followup_questions"] == ["Which product are you using?"]
    assert [item["corpus_id"] for item in result["corpus_options"]] == ["corpus-a", "corpus-b"]
    assert result["corpus_options"][0]["label"] == "LJ-S8000 / LJ-S8000 Manual"
    assert result["agent_trace"]["finalization"] == "answerability_terminal"


def test_operation_clarification_does_not_return_a_manual_chooser(monkeypatch):
    """A request-detail clarification must not masquerade as scope ambiguity."""
    monkeypatch.setattr(
        react_agent,
        "_pre_search_decision",
        lambda **_kwargs: {
            "decision": "clarify",
            "missing_context": "operation_or_detail",
            "rationale": "The manual is known, but the operation is ambiguous.",
            "question": "Which operation or context do you mean?",
        },
    )

    result = react_agent.run_react_agent(
        query="How do I select the full image range on the LJ-S8000?",
        backend="langgraph_agent",
        rag_tool=lambda *_args: (_ for _ in ()).throw(AssertionError("search must wait for clarification")),
        corpus_context={
            "corpus_ids": ["rag-canary-ljs8000"],
            "corpus_catalog": [
                {"corpus_id": "rag-canary-ljs8000", "product_model": "LJ-S8000", "title": "LJ-S8000 Manual"},
            ],
        },
    )

    assert result["followup_questions"] == ["Which operation or context do you mean?"]
    assert result["corpus_options"] == []


def test_model_specific_fact_requires_exact_model_before_search(monkeypatch):
    monkeypatch.setattr(
        react_agent,
        "chat_json",
        lambda **_kwargs: ({
            "decision": "proceed",
            "question": "",
            "missing_context": "",
            "rationale": "This is a settings lookup.",
            "model_scope": "specific_model",
            "model_identifiers": [],
        }, ""),
    )

    result = react_agent._pre_search_decision(
        query="What baud rates are available for the interface?",
        history=[],
        memory=[],
        corpus_context={
            "corpus_ids": ["manuals"],
            "corpus_catalog": [
                {"corpus_id": "manuals", "product_models": ["LJ-S8000", "CA-U5"]},
            ],
        },
    )

    assert result["decision"] == "clarify"
    assert result["missing_context"] == "model_or_variant"
    assert "exact model" in result["question"].lower()
    assert "all models" in result["question"].lower()
    assert result["model_scope"] == "specific_model"


def test_user_without_specific_model_selects_all_model_contract(monkeypatch):
    monkeypatch.setattr(
        react_agent,
        "chat_json",
        lambda **_kwargs: ({
            "decision": "proceed",
            "question": "",
            "missing_context": "",
            "rationale": "Compare the available manuals.",
            "model_scope": "all_models",
            "model_identifiers": [],
        }, ""),
    )

    result = react_agent._pre_search_decision(
        query="I don't have a specific model. What baud rates are available for all models?",
        history=[],
        memory=[],
        corpus_context={
            "corpus_ids": ["manuals"],
            "corpus_catalog": [
                {"corpus_id": "manuals", "product_models": ["LJ-S8000", "CA-U5"]},
            ],
        },
    )

    assert result["decision"] == "proceed"
    assert result["model_scope"] == "all_models"
    assert result["model_identifiers"] == ["LJ-S8000", "CA-U5"]


def test_reply_that_says_the_model_is_unavailable_switches_to_all_models(monkeypatch):
    monkeypatch.setattr(
        react_agent,
        "chat_json",
        lambda **_kwargs: ({
            "decision": "proceed",
            "question": "",
            "missing_context": "",
            "rationale": "The user replied to the model clarification.",
            "model_scope": "specific_model",
            "model_identifiers": [],
        }, ""),
    )

    result = react_agent._pre_search_decision(
        query="I don't have it. What baud rates are available?",
        history=[{"role": "assistant", "content": "Which exact model or model variant are you using?"}],
        memory=[],
        corpus_context={
            "corpus_ids": ["manuals"],
            "corpus_catalog": [
                {"corpus_id": "manuals", "product_models": ["LJ-S8000", "CA-U5"]},
            ],
        },
    )

    assert result["decision"] == "proceed"
    assert result["model_scope"] == "all_models"
    assert result["model_identifiers"] == ["LJ-S8000", "CA-U5"]


def test_all_model_search_is_labelled_and_finalized_as_comparison(monkeypatch):
    monkeypatch.setattr(
        react_agent,
        "settings",
        replace(react_agent.settings, agent_evidence_gate_enabled=False),
    )
    monkeypatch.setattr(
        react_agent,
        "_pre_search_decision",
        lambda **_kwargs: {
            "decision": "proceed",
            "question": "",
            "missing_context": "",
            "rationale": "The user requested all models.",
            "model_scope": "all_models",
            "model_identifiers": ["LJ-S8000", "CA-U5"],
        },
    )
    monkeypatch.setattr(
        react_agent,
        "_plan_action",
        lambda **_kwargs: {
            "action": "manuals_rag",
            "query": "find the baud rates",
            "rationale": "Search each model separately.",
            "search_profile": "structural",
            "finish_reason": "",
            "clarifying_question": "",
            "missing_context": "",
        },
    )
    finalizer_messages = []
    monkeypatch.setattr(
        react_agent,
        "chat_json",
        lambda **kwargs: (
            finalizer_messages.append(kwargs["messages"]) or ({
                "answer": "LJ-S8000: 9,600 baud. CA-U5: 19,200 baud.",
                "confidence": "high",
                "citation_indices": [1],
                "insufficient_evidence": False,
                "followup_questions": [],
                "memory_updates": [],
            }, "")
        ),
    )
    calls = []

    def rag_tool(query, _backend, _relay, **_kwargs):
        calls.append(query)
        return {
            **_rag_answer("Evidence for LJ-S8000 and CA-U5.", "chunk-all-models"),
            "retrieval_trace": {"sufficient": True},
        }

    result = react_agent.run_react_agent(
        query="I don't have a specific model. What baud rates are available for all models?",
        backend="langgraph_agent",
        rag_tool=rag_tool,
        corpus_context={
            "corpus_ids": ["manuals"],
            "corpus_catalog": [
                {"corpus_id": "manuals", "product_models": ["LJ-S8000", "CA-U5"]},
            ],
        },
        max_tool_calls=1,
    )

    assert len(calls) == 1
    assert "LJ-S8000" in calls[0] and "CA-U5" in calls[0]
    assert result["model_scope"]["mode"] == "all_models"
    assert "LJ-S8000" in result["answer"] and "CA-U5" in result["answer"]
    assert finalizer_messages
    assert "Keep every factual claim" in finalizer_messages[0][0]["content"]


def test_planner_cannot_repeat_product_clarification_for_single_selected_corpus(monkeypatch):
    monkeypatch.setattr(
        react_agent,
        "settings",
        replace(react_agent.settings, agent_evidence_gate_enabled=False),
    )
    monkeypatch.setattr(
        react_agent,
        "_pre_search_decision",
        lambda **_kwargs: {
            "decision": "proceed",
            "missing_context": "",
            "rationale": "The selected scope is usable.",
            "question": "",
        },
    )
    monkeypatch.setattr(
        react_agent,
        "_plan_action",
        lambda **_kwargs: {
            "action": "finish",
            "query": "",
            "rationale": "The product is not named.",
            "finish_reason": "needs_clarification",
            "clarifying_question": "Which product are you using?",
            "missing_context": "product_or_scope",
        },
    )
    calls = []

    def rag_tool(query, _backend, _relay):
        calls.append(query)
        return {
            **_rag_answer("The manual describes the trigger configuration.", "chunk-1"),
            "retrieval_trace": {"sufficient": True, "stop_reason": "sufficient"},
        }

    result = react_agent.run_react_agent(
        query="How do I configure the trigger?",
        backend="langgraph_agent",
        rag_tool=rag_tool,
        corpus_context={"corpus_ids": ["rag-canary-lj"]},
        max_tool_calls=1,
    )

    assert calls == ["How do I configure the trigger?"]
    assert result["answer"] == "The manual describes the trigger configuration."
    assert result["agent_trace"]["rag_call_count"] == 1


def test_react_agent_preserves_sufficient_recovery_result(monkeypatch):
    """A successful bounded recovery must not be replaced by a weaker finalizer."""
    monkeypatch.setattr(
        react_agent,
        "settings",
        replace(react_agent.settings, agent_evidence_gate_enabled=False),
    )
    monkeypatch.setattr(
        react_agent,
        "chat_json",
        lambda **_kwargs: ({"action": "manuals_rag", "query": "recover", "rationale": "verify"}, ""),
    )

    def rag_tool(query, _backend, _relay):
        return {
            **_rag_answer("Verified procedure.", "chunk-verified"),
            "retrieval_trace": {"sufficient": True, "stop_reason": "sufficient"},
        }

    result = react_agent.run_react_agent(
        query="How do I perform the procedure?",
        backend="langgraph_agent",
        rag_tool=rag_tool,
        max_tool_calls=1,
    )

    assert result["answer"] == "Verified procedure."
    assert result["citations"][0]["chunk_id"] == "chunk-verified"
    assert result["agent_trace"]["finalization"] == "rag_verified_result"


def test_controller_gate_blocks_unresolved_facet_even_when_result_claims_sufficient():
    result = {
        "sufficient": True,
        "retrieval_trace": {
            "sufficient": True,
            "verification_facets": [
                {"facet_id": "trigger_action", "required": True, "status": "unresolved", "evidence_chunk_ids": []},
            ],
        },
    }
    assert react_agent.controller_gate_open(result) is False


def test_answerability_decision_continues_when_required_facet_is_unresolved():
    result = {
        "insufficient_evidence": True,
        "retrieval_trace": {
            "verification_facets": [
                {"facet_id": "corrective_action", "required": True, "status": "unconfirmed", "evidence_chunk_ids": []},
            ],
        },
    }
    decision = react_agent._answerability_decision(
        "What should I check?", result, corpus_context={"corpus_ids": ["isolated-lj"]}
    )
    assert decision["decision"] == "continue_search"
    assert "corrective_action" in decision["missing_facets"][0]


def test_answerability_decision_answers_only_after_controller_and_citation_gate():
    result = {
        "insufficient_evidence": False,
        "citations": [{"chunk_id": "c1"}],
        "retrieval_trace": {
            "sufficient": True,
            "verification_facets": [
                {"facet_id": "answer", "required": True, "status": "confirmed", "evidence_chunk_ids": ["c1"]},
            ],
        },
    }
    assert react_agent._answerability_decision("What is the answer?", result)["decision"] == "answer_ready"


def test_answerability_does_not_call_empty_first_result_outside_corpus():
    decision = react_agent._answerability_decision(
        "What is the setting?",
        {"insufficient_evidence": True, "retrieval_trace": {}},
        corpus_context={"corpus_ids": ["isolated-lj"]},
    )
    assert decision["decision"] == "continue_search"


def test_react_agent_abstains_when_controller_leaves_required_facet_unresolved(monkeypatch):
    monkeypatch.setattr(
        react_agent,
        "settings",
        replace(react_agent.settings, agent_evidence_gate_enabled=False),
    )
    monkeypatch.setattr(
        react_agent,
        "chat_json",
        lambda **_kwargs: ({"action": "manuals_rag", "query": "check trigger error", "rationale": "find evidence"}, ""),
    )

    def rag_tool(_query, _backend, _relay):
        return {
            **_rag_answer("Unsupported candidate answer", "candidate-1"),
            "sufficient": True,
            "retrieval_trace": {
                "sufficient": True,
                "verification_facets": [
                    {"facet_id": "trigger_action", "required": True, "status": "unresolved", "evidence_chunk_ids": []},
                ],
            },
        }

    result = react_agent.run_react_agent(
        query="What should I check when a trigger signal error occurs?",
        backend="langgraph_agent",
        rag_tool=rag_tool,
        max_tool_calls=1,
    )

    assert result["insufficient_evidence"] is True
    assert result["agent_trace"]["finalization"] == "controller_gate_blocked"


def test_calculator_rejects_code_execution():
    assert react_agent._safe_calculate("(12 * 5) / 3") == 20
    try:
        react_agent._safe_calculate("__import__('os').system('id')")
    except ValueError as error:
        assert "arithmetic" in str(error)
    else:
        raise AssertionError("Unsafe calculator input was accepted")


def test_react_insufficient_operation_query_requests_targeted_recovery():
    observations = [{
        "tool": "manuals_rag",
        "input": "How do I add and setup a graph on the VS camera custom screen?",
        "result": {"insufficient_evidence": True},
    }]

    assert react_agent._requires_followup(
        "How do I add and setup a graph as well?", observations
    ) == (True, ["missing_claim", "operation_object", "evidence_terminology"])


def test_react_recovery_preserves_contextual_query_and_authoring_terms():
    contextual_query = "How do I add and setup a graph on the VS camera custom screen?"
    observations = [{
        "tool": "manuals_rag",
        "input": contextual_query,
        "result": {"insufficient_evidence": True},
    }]

    query, strategy = react_agent._deterministic_reformulation(
        original_query="How do I add and setup a graph as well?",
        observations=observations,
        attempted_queries={contextual_query.lower()},
        attempt=2,
        extra_strategy=["missing_claim", "operation_object", "evidence_terminology"],
    )

    assert contextual_query in query
    assert all(term in query for term in ("Adding Parts", "Properties", "Results", "Data List"))
    assert "context_anchored" in strategy


def test_evidence_gap_explains_missing_facets_and_retrieval_limits():
    gap = react_agent._evidence_gap_summary(
        "What should I check?",
        [{
            "input": "trigger error",
            "answer": "Related passages were found.",
            "citations": [],
            "evidence_results": [{"chunk_id": "candidate-1"}],
            "retrieval_trace": {
                "missing_facets": ["product_model", "corrective_action"],
                "retrieval_error": "TimeoutError: bounded search budget",
            },
        }],
        [],
    )
    assert gap["status"] == "insufficient"
    assert gap["missing_facets"] == ["corrective_action", "product_model"]
    assert gap["candidate_passage_count"] == 1
    assert gap["citation_count"] == 0
    assert "bounded search budget" in gap["retrieval_errors"][0]
    assert "product/model" in gap["next_step"]


def test_evidence_gate_rejection_preserves_actual_reason():
    result = evidence_gate._reject(
        {"answer": "A claim", "citations": [{"chunk_id": "c1"}], "warnings": []},
        "claim relation is absent from cited passages",
        verifier={"status": "rejected", "reason": "The corrective action was not quoted."},
    )
    assert result["evidence_gap"]["gate_reason"] == "claim relation is absent from cited passages"
    assert "corrective action was not quoted" in result["evidence_gap"]["verifier"]["reason"]
    assert "claim relation is absent" in result["answer"]


def test_context_snapshot_separates_verified_leads_and_rejected_text():
    observations = [{
        "tool": "manuals_rag",
        "input": "trigger ready corrective action",
        "status": "insufficient",
        "summary": "This summary must not become a recovery instruction.",
        "result": {
            "insufficient_evidence": True,
            "missing_claims": ["corrective_action"],
            "warnings": ["The corrective action facet remains unresolved."],
            "retrieval_trace": {"unresolved_facets": ["corrective_action"]},
            "evidence_roles": {
                "verified-1": "primary_support",
                "lead-1": "candidate",
                "reject-1": "conflict",
            },
            "evidence_results": [
                {
                    "chunk_id": "verified-1",
                    "source_document_id": "doc-v1",
                    "pages": [12],
                    "content": "Trigger Ready must be high before the input is accepted.",
                },
                {
                    "chunk_id": "lead-1",
                    "source_document_id": "doc-v1",
                    "pages": [13],
                    "content": "A lead passage is not proof and must not be copied into recovery.",
                },
                {
                    "chunk_id": "reject-1",
                    "source_document_id": "wrong-doc",
                    "pages": [99],
                    "content": "REJECTED SECRET PASSAGE THAT MUST NEVER ENTER THE NEXT PROMPT.",
                    "rejection_reason": "Conflicting model/version scope.",
                },
            ],
        },
    }]

    snapshot = react_agent.build_agent_context_snapshot(
        query="What should I check?",
        observations=observations,
        step=2,
        status="recovery_ready",
        next_action={"action": "manuals_rag", "query": "Trigger Ready status corrective action"},
    )

    assert snapshot["schema"] == react_agent.AGENT_CONTEXT_SCHEMA
    assert snapshot["verified_evidence"][0]["chunk_id"] == "verified-1"
    assert snapshot["verified_evidence"][0]["excerpt"].startswith("Trigger Ready")
    assert snapshot["candidate_leads"][0]["chunk_id"] == "lead-1"
    assert snapshot["candidate_leads"][0].get("excerpt") is None
    assert snapshot["rejected_evidence"][0]["reason"] == "Conflicting model/version scope."
    serialized = react_agent._observation_text(observations)
    assert "REJECTED SECRET PASSAGE" not in serialized
    assert "wrong-doc" in serialized
    assert "corrective_action" in serialized


def test_context_checkpoint_round_trip_is_bounded_and_schema_checked():
    snapshot = react_agent.build_agent_context_snapshot(
        query="A" * 2000,
        observations=[],
        step=4,
        status="paused",
        next_action={"action": "manuals_rag", "query": "find the missing facet"},
    )
    restored = react_agent.restore_agent_checkpoint(snapshot)
    assert restored["schema"] == react_agent.AGENT_CONTEXT_SCHEMA
    assert restored["step"] == 4
    assert len(restored["request"]) <= 1200
    try:
        react_agent.restore_agent_checkpoint({"schema": "wrong"})
    except ValueError as error:
        assert "schema" in str(error)
    else:
        raise AssertionError("Invalid agent checkpoint schema was accepted")


def test_react_events_and_final_context_include_checkpoint(monkeypatch):
    monkeypatch.setattr(
        react_agent,
        "settings",
        replace(react_agent.settings, agent_evidence_gate_enabled=False),
    )
    monkeypatch.setattr(
        react_agent,
        "chat_json",
        lambda **_kwargs: ({"action": "manuals_rag", "query": "find the fact", "rationale": "search"}, ""),
    )
    events = []

    def rag_tool(_query, _backend, _relay):
        return {
            **_rag_answer("Grounded fact.", "chunk-1"),
            "retrieval_trace": {"sufficient": True, "stop_reason": "sufficient"},
        }

    result = react_agent.run_react_agent(
        query="What is the fact?",
        backend="langgraph_agent",
        rag_tool=rag_tool,
        max_tool_calls=1,
        event_callback=events.append,
    )

    started = next(event for event in events if event["event"] == "react_started")
    completed = next(event for event in events if event["event"] == "tool_call_completed")
    terminal = next(event for event in events if event["event"] == "react_completed")
    assert started["context_snapshot"]["schema"] == react_agent.AGENT_CONTEXT_SCHEMA
    assert completed["context_snapshot"]["status"] == "tool_completed"
    assert terminal["context_snapshot"]["status"] == "completed"
    assert result["agent_trace"]["context_schema"] == react_agent.AGENT_CONTEXT_SCHEMA
    assert result["debug_final_decision_context"]["context_snapshot"]["status"] == "completed"


def test_react_can_select_a_profile_aware_retrieval_tool_without_breaking_legacy_adapters(monkeypatch):
    monkeypatch.setattr(
        react_agent,
        "settings",
        replace(react_agent.settings, agent_evidence_gate_enabled=False),
    )
    monkeypatch.setattr(
        react_agent,
        "chat_json",
        lambda **_kwargs: ({
            "action": "manuals_rag",
            "query": "find the wiring table",
            "rationale": "A structural lookup is appropriate for a table.",
            "search_profile": "structural",
        }, ""),
    )
    calls = []

    def profile_aware_rag(query, backend, relay, *, search_profile="auto"):
        calls.append((query, backend, search_profile))
        return {
            **_rag_answer("Grounded table answer.", "chunk-structural"),
            "retrieval_trace": {"sufficient": True, "stop_reason": "sufficient"},
        }

    result = react_agent.run_react_agent(
        query="Find the wiring table.",
        backend="langgraph_agent",
        rag_tool=profile_aware_rag,
        max_tool_calls=1,
    )

    assert calls == [("Find the wiring table.", "langgraph_agent", "structural")]
    assert result["agent_trace"]["tool_calls"][0]["search_profile"] == "structural"


def test_profile_selection_falls_back_to_legacy_three_argument_tool(monkeypatch):
    monkeypatch.setattr(
        react_agent,
        "settings",
        replace(react_agent.settings, agent_evidence_gate_enabled=False),
    )
    monkeypatch.setattr(
        react_agent,
        "chat_json",
        lambda **_kwargs: ({
            "action": "manuals_rag",
            "query": "find the exact identifier",
            "rationale": "Use exact terminology.",
            "search_profile": "exact",
        }, ""),
    )
    calls = []

    def legacy_rag(query, backend, relay):
        calls.append((query, backend))
        return {
            **_rag_answer("Grounded identifier.", "chunk-exact"),
            "retrieval_trace": {"sufficient": True, "stop_reason": "sufficient"},
        }

    result = react_agent.run_react_agent(
        query="Find the exact identifier.",
        backend="langgraph_agent",
        rag_tool=legacy_rag,
        max_tool_calls=1,
    )

    assert calls == [("Find the exact identifier.", "langgraph_agent")]
    assert result["citations"][0]["chunk_id"] == "chunk-exact"


def test_agent_prompts_allow_compositional_manual_evidence_without_unsupported_inference():
    assert "distributed across the manual rather than stated" in agentic_retrieval.PLANNER_PROMPT
    assert "distributed across the manual" in agentic_retrieval.PLANNER_PROMPT
    assert "transparent composition of documented facts" in agentic_retrieval.EVIDENCE_VERIFIER_PROMPT
    assert "never bridge an unsupported step" in agentic_retrieval.EVIDENCE_VERIFIER_PROMPT
    assert "multiple supplied passages" in SYSTEM_PROMPT
    assert "unstated link" in SYSTEM_PROMPT


def test_coverage_review_can_request_a_targeted_followup_search(monkeypatch):
    captured = []
    monkeypatch.setattr(
        react_agent,
        "chat_json",
        lambda **kwargs: (
            captured.append(kwargs["messages"])
            or ({
                "decision": "continue_search",
                "rationale": "The error condition is covered, but the setting and corrective action are not.",
                "covered_aspects": ["trigger condition"],
                "missing_facets": ["trigger setting", "corrective action"],
                "next_query": "LJ-S8000 trigger ready setting corrective action PLC link",
                "search_profile": "structural",
            }, "")
        ),
    )
    result = react_agent._review_retrieval_coverage(
        query="What should I check when a trigger signal error occurs?",
        result={
            "retrieval_trace": {"verification_facets": [{"facet_id": "trigger", "status": "confirmed"}]},
            "evidence_roles": {"cause": "primary_support", "setting": "candidate"},
            "evidence_results": [
                {"chunk_id": "cause", "source_document_id": "doc", "pages": [266], "content": "Trigger input is not accepted when Trigger Ready is not high."},
                {"chunk_id": "setting", "source_document_id": "doc", "pages": [303], "content": "Trigger Ready setting and PLC-Link conditions."},
            ],
        },
        observations=[],
        corpus_context={"corpus_ids": ["manuals_vendor_keyence"]},
    )

    assert result["decision"] == "continue_search"
    assert result["next_query"].startswith("LJ-S8000 trigger ready")
    assert result["search_profile"] == "structural"
    assert "trigger setting" in result["missing_facets"]
    assert "What should I check when a trigger signal error occurs?" in captured[0][1]["content"]
    assert "Trigger input is not accepted" in captured[0][1]["content"]


def test_context_snapshot_retains_related_evidence_as_context_only():
    snapshot = react_agent.build_agent_context_snapshot(
        query="What should I check for a trigger signal error?",
        observations=[{
            "tool": "manuals_rag",
            "input": "trigger signal error",
            "status": "ok",
            "result": {
                "evidence_results": [],
                "related_evidence": [{
                    "chunk_id": "trigger-setting",
                    "source_document_id": "doc",
                    "pages": [303],
                    "evidence_role": "complementary_support",
                    "proof_status": "context_only",
                    "content_excerpt": "Disable PLC-Link when it is not used.",
                }],
            },
        }],
    )

    assert snapshot["related_evidence"] == [{
        "chunk_id": "trigger-setting",
        "document_id": "doc",
        "pages": [303],
        "role": "complementary_support",
        "proof_status": "context_only",
        "excerpt": "Disable PLC-Link when it is not used.",
    }]


def test_coverage_answer_ready_cannot_close_unresolved_controller_facet():
    assert react_agent._controller_requires_coverage_followup({
        "retrieval_trace": {
            "controlled_ledger_view": {
                "unresolved_facets": [{"facet_id": "trigger", "status": "unconfirmed"}],
            },
        },
    }) is True
    assert react_agent._controller_requires_coverage_followup({
        "retrieval_trace": {
            "controlled_ledger_view": {"unresolved_facets": []},
            "verification_facets": [{"required": True, "status": "confirmed"}],
        },
    }) is False


def test_reformulation_uses_retained_evidence_terminology():
    query, strategy = react_agent._deterministic_reformulation(
        original_query="What should I check for a trigger signal error?",
        observations=[{
            "tool": "manuals_rag",
            "result": {
                "related_evidence": [{
                    "content_excerpt": "Error Number 13301: check the PLC connection and PLC-Link settings.",
                }],
            },
        }],
        attempted_queries={"what should i check for a trigger signal error?"},
        attempt=2,
        extra_strategy=["controller_unresolved"],
    )

    assert "Error Number 13301" in query
    assert "retained_evidence_terminology" in strategy


def test_react_uses_coverage_followup_and_synthesizes_all_verified_results(monkeypatch):
    monkeypatch.setattr(
        react_agent,
        "settings",
        replace(react_agent.settings, agent_evidence_gate_enabled=False),
    )
    planner_outputs = iter([
        ({"action": "manuals_rag", "query": "trigger error", "rationale": "Find the condition."}, ""),
        ({
            "answer": "Combine the trigger condition with the corrective action.",
            "confidence": "high",
            "citation_indices": [1, 2],
            "insufficient_evidence": False,
            "followup_questions": [],
            "memory_updates": [],
        }, ""),
    ])
    monkeypatch.setattr(react_agent, "chat_json", lambda **_kwargs: next(planner_outputs))
    coverage_reviews = iter([
        {
            "decision": "continue_search",
            "rationale": "The first result has the trigger condition but not the corrective setting/action.",
            "covered_aspects": ["trigger condition"],
            "missing_facets": ["corrective action"],
            "next_query": "trigger ready PLC-Link corrective action settings",
            "search_profile": "structural",
        },
        {
            "decision": "answer_ready",
            "rationale": "The condition, setting, and corrective action are now covered.",
            "covered_aspects": ["trigger condition", "setting", "corrective action"],
            "missing_facets": [],
            "next_query": "",
            "search_profile": "auto",
        },
    ])
    monkeypatch.setattr(react_agent, "_review_retrieval_coverage", lambda **_kwargs: next(coverage_reviews))
    calls = []

    def rag_tool(query, _backend, _relay, *, search_profile="auto"):
        calls.append((query, search_profile))
        index = len(calls)
        return {
            **_rag_answer(
                "Trigger condition evidence." if index == 1 else "Corrective action and setting evidence.",
                f"chunk-{index}",
            ),
            "retrieval_trace": {"sufficient": True, "stop_reason": "sufficient"},
            "evidence_results": [{
                "chunk_id": f"chunk-{index}",
                "source_document_id": "doc",
                "pages": [266 if index == 1 else 487],
                "content": "Trigger condition." if index == 1 else "Corrective action and setting.",
            }],
        }

    events = []
    result = react_agent.run_react_agent(
        query="What should I check when a trigger signal error occurs?",
        backend="langgraph_agent",
        rag_tool=rag_tool,
        max_tool_calls=3,
        event_callback=events.append,
    )

    assert calls == [
        ("What should I check when a trigger signal error occurs?", "auto"),
        ("trigger ready PLC-Link corrective action settings", "structural"),
    ]
    assert result["agent_trace"]["finalization"] == "multi_rag_evidence_synthesis"
    assert result["citations"] == [
        {"chunk_id": "chunk-1", "document_id": "doc", "pages": [1]},
        {"chunk_id": "chunk-2", "document_id": "doc", "pages": [1]},
    ]
    assert [event["event"] for event in events].count("coverage_review") == 2
    assert any(event["event"] == "coverage_followup_selected" for event in events)


def test_singleton_corpus_resolves_model_specific_fact_without_user_clarification():
    scope, identifiers, resolved = react_agent._resolve_single_corpus_model_scope(
        model_scope="specific_model",
        model_identifiers=[],
        query="When should I use the EXW command to set the object number?",
        corpus_ids=["ljs8000"],
        catalog=[{"corpus_id": "ljs8000", "product_model": "LJ-S8000"}],
    )

    assert (scope, identifiers, resolved) == ("specific_model", ["LJ-S8000"], True)


def test_singleton_corpus_does_not_turn_ordinary_query_into_all_model_comparison():
    scope, identifiers, resolved = react_agent._resolve_single_corpus_model_scope(
        model_scope="all_models",
        model_identifiers=["LJ-S8000"],
        query="How does lowering the Min. Match% value affect detection errors?",
        corpus_ids=["ljs8000"],
        catalog=[{"corpus_id": "ljs8000", "product_model": "LJ-S8000"}],
    )

    assert (scope, identifiers, resolved) == ("specific_model", ["LJ-S8000"], True)


def test_singleton_corpus_without_model_metadata_still_keeps_scope_bound():
    scope, identifiers, resolved = react_agent._resolve_single_corpus_model_scope(
        model_scope="specific_model",
        model_identifiers=[],
        query="Where do I enter the pre-correction measurement for Correction Value 2?",
        corpus_ids=["ljs8000"],
        catalog=[{"corpus_id": "ljs8000", "title": "Selected manual"}],
    )

    assert (scope, identifiers, resolved) == ("not_model_specific", [], True)


def test_singleton_corpus_rejects_unavailable_model_variant_from_pre_search():
    scope, identifiers, resolved = react_agent._resolve_single_corpus_model_scope(
        model_scope="specific_model",
        model_identifiers=["LJ-S8000A", "LJ-S8000B"],
        query="Which menu item opens the input screen for Correction Value 1?",
        corpus_ids=["ljs8000"],
        catalog=[{"corpus_id": "ljs8000", "product_model": "LJ-S8000"}],
    )

    assert (scope, identifiers, resolved) == ("specific_model", ["LJ-S8000"], True)


def test_setting_selection_does_not_require_unrequested_full_procedure():
    contract = agentic_retrieval._intent_contract("How do I select the full image range on the LJ-S8000?")

    assert contract["requested_answer_detail"] == "direct_fact"
