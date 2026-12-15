from manuals_rag_answering import react_agent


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

    assert calls == [("find voltage", "langgraph_agent"), ("find current", "langgraph_agent")]
    assert result["agent_trace"]["rag_call_count"] == 2
    assert [citation["chunk_id"] for citation in result["citations"]] == ["chunk-1", "chunk-2"]
    assert result["memory_updates"] == ["User is working with model CA-U5."]
    assert next(event for event in events if event["event"] == "tool_call_started")["tool"] == "manuals_rag"


def test_react_agent_gives_model_a_blank_checklist_and_persists_updates(monkeypatch):
    outputs = iter([
        ({
            "action": "manuals_rag", "query": "find the setup procedure", "rationale": "missing setup detail",
            "checklist_updates": [{
                "operation": "add", "id": "setup-procedure", "title": "Find the setup procedure",
                "status": "in_progress", "search_query": "find the setup procedure",
            }],
        }, ""),
        ({
            "action": "finish", "query": "", "rationale": "supported",
            "checklist_updates": [{
                "operation": "update", "id": "setup-procedure", "title": "Find the setup procedure",
                "status": "completed", "search_query": "find the setup procedure",
            }],
        }, ""),
        ({
            "answer": "Use the setup procedure.", "confidence": "high", "citation_indices": [1],
            "insufficient_evidence": False, "followup_questions": [], "memory_updates": [],
        }, ""),
    ])
    prompts = []
    monkeypatch.setattr(react_agent, "chat_json", lambda **kwargs: (prompts.append(kwargs["messages"]) or next(outputs)))

    def rag_tool(_query, _backend, _relay):
        return _rag_answer("Setup procedure found.", "chunk-1")

    events = []
    result = react_agent.run_react_agent(
        query="How do I set it up?", backend="langgraph_agent", rag_tool=rag_tool,
        max_tool_calls=2, event_callback=events.append,
    )

    checklist_events = [event for event in events if event["event"] == "checklist_updated"]
    assert checklist_events[0]["items"] == []
    assert checklist_events[-1]["items"][0]["status"] == "completed"
    assert "Working lookup checklist" in prompts[1][1]["content"]
    assert "setup-procedure" in prompts[1][1]["content"]
    assert result["answer"] == "Use the setup procedure."


def test_checklist_ignores_duplicate_or_empty_lookup_updates():
    checklist = []
    assert react_agent._apply_checklist_updates(checklist, [{
        "operation": "add", "id": "setup", "title": "Find setup",
        "status": "pending", "search_query": "setup procedure",
    }])
    assert not react_agent._apply_checklist_updates(checklist, [
        {
            "operation": "add", "id": "setup-copy", "title": "Find setup",
            "status": "pending", "search_query": "different wording",
        },
        {
            "operation": "add", "id": "empty", "title": "Another task",
            "status": "pending", "search_query": "",
        },
    ])
    assert [item["id"] for item in checklist] == ["setup"]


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
