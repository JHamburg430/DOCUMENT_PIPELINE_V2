from __future__ import annotations

import ast
import json
import operator
from time import monotonic
from typing import Any, Callable

from manuals_rag_common.config import settings
from manuals_rag_common.ollama import chat_json
from manuals_rag_answering.evidence_gate import gate_agent_answer


EventCallback = Callable[[dict[str, Any]], None]
RagTool = Callable[[str, str, EventCallback], dict[str, Any]]


class AgentWaitBudgetExceeded(TimeoutError):
    """The user-selected outer wait budget expired."""


ACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["manuals_rag", "calculator", "finish"]},
        "query": {"type": "string"},
        "rationale": {"type": "string"},
        "checklist_updates": {
            "type": "array",
            "maxItems": 4,
            "items": {
                "type": "object",
                "properties": {
                    "operation": {"type": "string", "enum": ["add", "update"]},
                    "id": {"type": "string"},
                    "title": {"type": "string"},
                    "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]},
                    "search_query": {"type": "string"},
                },
                "required": ["operation", "id", "title", "status", "search_query"],
            },
        },
    },
    "required": ["action", "query", "rationale"],
}

FINAL_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
        "citation_indices": {"type": "array", "items": {"type": "integer"}},
        "insufficient_evidence": {"type": "boolean"},
        "followup_questions": {"type": "array", "items": {"type": "string"}},
        "memory_updates": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "answer",
        "confidence",
        "citation_indices",
        "insufficient_evidence",
        "followup_questions",
        "memory_updates",
    ],
}


_ARITHMETIC_OPERATORS: dict[type[ast.AST], Callable[..., float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_calculate(expression: str) -> float:
    """Evaluate bounded arithmetic without names, calls, attributes, or indexing."""
    if len(expression) > 160:
        raise ValueError("Calculator expression is too long.")
    tree = ast.parse(expression, mode="eval")

    def evaluate(node: ast.AST, depth: int = 0) -> float:
        if depth > 12:
            raise ValueError("Calculator expression is too deeply nested.")
        if isinstance(node, ast.Expression):
            return evaluate(node.body, depth + 1)
        if isinstance(node, ast.Constant) and type(node.value) in {int, float}:
            value = float(node.value)
            if abs(value) > 1e12:
                raise ValueError("Calculator operand is outside the allowed range.")
            return value
        if isinstance(node, ast.BinOp) and type(node.op) in _ARITHMETIC_OPERATORS:
            value = _ARITHMETIC_OPERATORS[type(node.op)](
                evaluate(node.left, depth + 1), evaluate(node.right, depth + 1)
            )
            if abs(value) > 1e15:
                raise ValueError("Calculator result is outside the allowed range.")
            return float(value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ARITHMETIC_OPERATORS:
            return float(_ARITHMETIC_OPERATORS[type(node.op)](evaluate(node.operand, depth + 1)))
        raise ValueError("Calculator supports arithmetic expressions only.")

    return evaluate(tree)


def _compact_history(history: list[dict[str, str]], limit: int = 8) -> str:
    rows = []
    for item in history[-limit:]:
        role = str(item.get("role") or "").strip().lower()
        content = str(item.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            rows.append(f"{role}: {content[:1600]}")
    return "\n".join(rows) or "(none)"


def _compact_memory(memory: list[str], limit: int = 12) -> str:
    return "\n".join(f"- {str(item)[:500]}" for item in memory[-limit:] if str(item).strip()) or "(none)"


def _observation_text(observations: list[dict[str, Any]]) -> str:
    if not observations:
        return "(none)"
    rows = []
    for index, item in enumerate(observations, start=1):
        result = item.get("result") or {}
        structured = {
            key: result.get(key)
            for key in (
                "satisfied_claims",
                "missing_claims",
                "headings",
                "discovered_terms",
                "suggested_queries",
                "warnings",
            )
            if result.get(key)
        }
        if result.get("retrieval_trace"):
            structured["retrieval_trace"] = result.get("retrieval_trace")
        rows.append(
            f"Observation {index} | tool={item['tool']} | input={item['input']}\n"
            f"status={item.get('status')}\n{str(item.get('summary') or '')[:5000]}\n"
            f"structured_evidence={json.dumps(structured, ensure_ascii=False)[:5000]}"
        )
    return "\n\n".join(rows)


def _checklist_text(checklist: list[dict[str, str]]) -> str:
    if not checklist:
        return "(blank — add only a concrete missing lookup or verification task)"
    return "\n".join(
        f"- {item['id']} [{item['status']}] {item['title']}"
        + (f" | search: {item['search_query']}" if item.get("search_query") else "")
        for item in checklist
    )


def _apply_checklist_updates(checklist: list[dict[str, str]], updates: Any) -> bool:
    """Apply bounded model scratchpad updates with stable item IDs."""
    if not isinstance(updates, list):
        return False
    changed = False
    for raw in updates[:4]:
        if not isinstance(raw, dict):
            continue
        operation = str(raw.get("operation") or "").strip().lower()
        item_id = " ".join(str(raw.get("id") or "").split())[:80]
        title = " ".join(str(raw.get("title") or "").split())[:180]
        status = str(raw.get("status") or "pending").strip().lower()
        search_query = " ".join(str(raw.get("search_query") or "").split())[:300]
        if not item_id or not title or status not in {"pending", "in_progress", "completed"}:
            continue
        existing = next((item for item in checklist if item["id"] == item_id), None)
        title_key = title.casefold()
        query_key = search_query.casefold()
        duplicate = any(
            item is not existing
            and (str(item.get("title") or "").casefold() == title_key
                 or (query_key and str(item.get("search_query") or "").casefold() == query_key))
            for item in checklist
        )
        if duplicate:
            continue
        if operation == "add" and existing is None and search_query and len(checklist) < 12:
            checklist.append({"id": item_id, "title": title, "status": status, "search_query": search_query})
            changed = True
        elif operation == "update" and existing is not None:
            replacement = {"id": item_id, "title": title, "status": status, "search_query": search_query}
            if replacement != existing:
                existing.update(replacement)
                changed = True
    return changed


def _deterministic_reformulation(
    *,
    original_query: str,
    observations: list[dict[str, Any]],
    attempted_queries: set[str],
    attempt: int,
    extra_strategy: list[str] | None = None,
) -> tuple[str, str]:
    """Create a bounded recovery query when the planner repeats itself.

    A duplicate proposal is a planner error, not evidence that research is
    complete. Prefer missing claims and terminology returned by the RAG
    verifier, then fall back to an explicit operation-oriented search.
    Include the first manuals_rag observation input when it differs from
    original_query so context-resolved anchors survive deterministic retries.
    """
    first_manuals_input = next(
        (item.get("input") or "" for item in observations if item.get("tool") == "manuals_rag"),
        "",
    )
    result = next(
        (item.get("result") or {} for item in reversed(observations) if item.get("tool") == "manuals_rag"),
        {},
    )
    missing = [str(value).replace("_", " ") for value in result.get("missing_claims", []) if str(value).strip()]
    terms = [str(value) for value in (result.get("discovered_terms") or result.get("headings") or []) if str(value).strip()]
    parts = [original_query]
    strategy = list(extra_strategy or [])
    if "duplicate_recovery" not in strategy:
        strategy.append("duplicate_recovery")
    if first_manuals_input and first_manuals_input != original_query:
        parts.insert(0, first_manuals_input)
        if "context_anchored" not in strategy:
            strategy.append("context_anchored")
    if missing:
        parts.extend(missing)
        strategy.append("missing_claim")
    if terms:
        parts.extend(terms[:4])
        strategy.append("evidence_terminology")
    elif "evidence_terminology" in strategy:
        # When the first answer is a viewer/display hit, use the corpus's
        # authoring vocabulary explicitly instead of asking the planner to
        # repeat a broad semantic query.
        parts.extend(["Adding Parts", "Properties", "Results", "Data List"])
    if not missing and not terms:
        parts.extend(["setup", "create", "configure", "detailed procedure"])
        for tag in ("entity_expanded", "deterministic_reformulation"):
            if tag not in strategy:
                strategy.append(tag)
    parts.append(f"recovery search {attempt}")
    candidate = " ".join(dict.fromkeys(" ".join(parts).split()))
    if " ".join(candidate.lower().split()) in attempted_queries:
        candidate = f"{candidate} alternate operation"
        if "deterministic_reformulation" not in strategy:
            strategy.append("deterministic_reformulation")
    return candidate, " ".join(strategy)


def _requires_followup(
    query: str,
    observations: list[dict[str, Any]],
    history: list[dict[str, str]] | None = None,
) -> tuple[bool, list[str]]:
    """Detect an apparently complete result that cannot satisfy the request."""
    result = next(
        (item.get("result") or {} for item in reversed(observations) if item.get("tool") == "manuals_rag"),
        {},
    )
    if not result:
        return False, []
    query_lower = query.lower()
    answer_lower = str(result.get("answer") or "").lower()
    operation_terms = ("setup", "set up", "create", "add", "configure", "install", "replace", "adjust")
    viewer_terms = ("viewer", "view", "display only", "open the")
    if result.get("insufficient_evidence") or result.get("missing_claims"):
        strategy = ["missing_claim"]
        if any(term in query_lower for term in operation_terms):
            strategy.extend(["operation_object", "evidence_terminology"])
        return True, strategy
    if any(term in query_lower for term in operation_terms) and any(term in answer_lower for term in viewer_terms):
        return True, ["operation_object", "evidence_terminology"]
    context_text = " ".join(
        str(item.get("content") or "") for item in (history or [])
    ).lower()
    correction_terms = ("that is how you view", "not how", "how do you set", "how do i set")
    if any(term in query_lower or term in context_text for term in correction_terms):
        return True, ["session_entity", "operation_object", "evidence_terminology"]
    return False, []


def _plan_action(
    *,
    query: str,
    history: list[dict[str, str]],
    memory: list[str],
    observations: list[dict[str, Any]],
    checklist: list[dict[str, str]],
    first_step: bool,
    timeout: float = 60.0,
) -> dict[str, Any]:
    allowed = "manuals_rag" if first_step else "manuals_rag, calculator, or finish"
    payload, _raw = chat_json(
        model=settings.ollama_answer_model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are the bounded ReAct controller for a technical-manuals assistant. "
                    "The manuals_rag tool is the primary and authoritative tool. It runs the existing "
                    "grounded multi-hop RAG agent and returns citations. The first tool call MUST be "
                    "manuals_rag. Use multiple manuals_rag calls when the request is compound, when the "
                    "first result is incomplete or ambiguous, or when a follow-up needs a different search "
                    "formulation. Use calculator only after manual evidence supplies the relevant numbers. "
                    "Every retrieval query must preserve the original product, model, symptom, and operation "
                    "anchors. Do not branch into adjacent products, generic background topics, or unrelated "
                    "research. Session memory may resolve an explicit pronoun or omitted product, but it must "
                    "not introduce a new topic. Stop once the requested claims are supported; do not keep "
                    "searching merely to improve wording. Never answer a manual fact from memory or "
                    "conversation history alone. Use the checklist as a scratchpad: it starts blank. Add a task "
                    "only when the request or new evidence identifies a specific missing lookup or verification "
                    "step; if nothing is missing, return no updates. Mark tasks in_progress when pursuing them "
                    "and completed only when evidence supports them. Do not add generic phase/status tasks, "
                    "duplicates, or tasks for facts already supported. The next search query should directly "
                    "pursue the highest-priority pending task. Choose exactly "
                    f"one next action: {allowed}. Keep rationale concise. If finishing, leave query empty."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Current request:\n{query}\n\nRecent conversation:\n{_compact_history(history)}\n\n"
                    f"Session memory (context only, not evidence):\n{_compact_memory(memory)}\n\n"
                    f"Working lookup checklist:\n{_checklist_text(checklist)}\n\n"
                    f"Tool observations:\n{_observation_text(observations)}"
                ),
            },
        ],
        json_schema=ACTION_SCHEMA,
        think=False,
        timeout=max(1.0, timeout),
        num_predict=350,
        purpose="react_agent.plan_action",
    )
    action = str(payload.get("action") or "").strip()
    if first_step:
        action = "manuals_rag"
    return {
        "action": action,
        "query": str(payload.get("query") or query).strip(),
        "rationale": str(payload.get("rationale") or "").strip(),
        "checklist_updates": payload.get("checklist_updates") or [],
    }


def _dedupe_records(records: list[dict[str, Any]], keys: tuple[str, ...]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    seen: set[tuple[str, ...]] = set()
    for record in records:
        identity = tuple(str(record.get(key) or "") for key in keys)
        if identity in seen:
            continue
        seen.add(identity)
        output.append(record)
    return output


def _finalize(
    *,
    query: str,
    history: list[dict[str, str]],
    memory: list[str],
    observations: list[dict[str, Any]],
    timeout: float = 90.0,
) -> dict[str, Any]:
    rag_results = [item["result"] for item in observations if item["tool"] == "manuals_rag" and item.get("result")]
    citations = _dedupe_records(
        [citation for result in rag_results for citation in result.get("citations", [])],
        ("chunk_id", "document_id"),
    )
    used_documents = _dedupe_records(
        [document for result in rag_results for document in result.get("used_documents", [])],
        ("document_id", "version"),
    )
    warnings = list(dict.fromkeys(str(warning) for result in rag_results for warning in result.get("warnings", [])))
    retrieval_traces = [result.get("retrieval_trace") for result in rag_results if result.get("retrieval_trace")]
    missing_claims = list(dict.fromkeys(
        str(claim) for result in rag_results for claim in result.get("missing_claims", [])
    ))
    discovered_terms = list(dict.fromkeys(
        str(term) for result in rag_results for term in result.get("discovered_terms", [])
    ))
    sufficient = [result for result in rag_results if not result.get("insufficient_evidence")]
    evidence_rows = []
    for result_index, result in enumerate(rag_results, start=1):
        result_citations = result.get("citations", [])
        citation_indices = []
        for citation in result_citations:
            try:
                citation_indices.append(citations.index(citation) + 1)
            except ValueError:
                continue
        evidence_rows.append(
            f"RAG call {result_index}:\nanswer={str(result.get('answer') or '')[:6000]}\n"
            f"insufficient={bool(result.get('insufficient_evidence'))}\n"
            f"available_citation_indices={citation_indices}"
        )
    calculation_rows = [
        f"Calculator: {item['input']} = {item.get('summary')}"
        for item in observations
        if item["tool"] == "calculator" and item.get("status") == "ok"
    ]
    if not sufficient:
        answer = next((str(result.get("answer") or "") for result in reversed(rag_results) if result.get("answer")), "")
        return {
            "answer": answer or "I could not find enough grounded manual evidence to answer that request.",
            "confidence": "low",
            "used_documents": [],
            "citations": [],
            "warnings": warnings,
            "followup_questions": [],
            "insufficient_evidence": True,
            "memory_updates": [],
            "retrieval_trace": retrieval_traces[-1] if retrieval_traces else {},
            "missing_claims": missing_claims,
            "discovered_terms": discovered_terms,
        }
    try:
        payload, _raw = chat_json(
            model=settings.ollama_answer_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Produce the final answer using only the supplied grounded RAG answers and calculator "
                        "results. Calculator results may transform numbers supplied by RAG, but they are not "
                        "independent evidence. Combine multiple calls when needed, but do not add unsupported "
                        "facts. citation_indices must "
                        "contain only indices explicitly available for the claims used. Session memory and "
                        "conversation history may resolve references but are not evidence. memory_updates may "
                        "contain only durable user context such as the product/model currently being discussed; "
                        "never store retrieved specifications, secrets, or speculative conclusions."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Request:\n{query}\n\nConversation:\n{_compact_history(history)}\n\n"
                        f"Session memory:\n{_compact_memory(memory)}\n\nGrounded tool answers:\n"
                        + "\n\n".join(evidence_rows)
                        + "\n\nCalculator results:\n"
                        + ("\n".join(calculation_rows) or "(none)")
                    ),
                },
            ],
            json_schema=FINAL_SCHEMA,
            think=False,
            timeout=max(1.0, timeout),
            num_predict=max(600, settings.ollama_answer_num_predict),
            purpose="react_agent.finalize",
        )
        selected = [
            citations[index - 1]
            for index in payload.get("citation_indices", [])
            if isinstance(index, int) and 1 <= index <= len(citations)
        ]
        if not selected and not settings.agent_evidence_gate_enabled:
            selected = citations
        return {
            "answer": str(payload.get("answer") or "").strip(),
            "confidence": str(payload.get("confidence") or "medium"),
            "used_documents": used_documents,
            "citations": _dedupe_records(selected, ("chunk_id", "document_id")),
            "warnings": warnings,
            "followup_questions": [str(item) for item in payload.get("followup_questions", [])[:3]],
            "insufficient_evidence": bool(payload.get("insufficient_evidence")),
            "memory_updates": [str(item).strip() for item in payload.get("memory_updates", [])[:4] if str(item).strip()],
            "retrieval_trace": retrieval_traces[-1] if retrieval_traces else {},
            "missing_claims": missing_claims,
            "discovered_terms": discovered_terms,
        }
    except Exception:
        return {
            "answer": "\n\n".join(str(result.get("answer") or "").strip() for result in sufficient),
            "confidence": min((str(result.get("confidence") or "medium") for result in sufficient), default="medium"),
            "used_documents": used_documents,
            "citations": citations,
            "warnings": warnings,
            "followup_questions": [],
            "insufficient_evidence": False,
            "memory_updates": [],
            "retrieval_trace": retrieval_traces[-1] if retrieval_traces else {},
            "missing_claims": missing_claims,
            "discovered_terms": discovered_terms,
        }


def run_react_agent(
    *,
    query: str,
    backend: str,
    rag_tool: RagTool,
    history: list[dict[str, str]] | None = None,
    memory: list[str] | None = None,
    max_tool_calls: int = 4,
    max_wait_seconds: int = 300,
    event_callback: EventCallback | None = None,
) -> dict[str, Any]:
    """Run a bounded ReAct loop whose first and primary tool is the existing RAG agent."""
    emit = event_callback or (lambda _event: None)
    history = list(history or [])[-12:]
    memory = list(memory or [])[-20:]
    max_tool_calls = max(1, min(6, int(max_tool_calls)))
    deadline = monotonic() + max(15, min(900, int(max_wait_seconds)))
    observations: list[dict[str, Any]] = []
    tool_trace: list[dict[str, Any]] = []
    checklist: list[dict[str, str]] = []
    seen_rag_queries: set[str] = set()
    emit({"event": "react_started", "backend": backend, "max_tool_calls": max_tool_calls})
    emit({"event": "checklist_updated", "items": []})

    def remaining() -> float:
        return deadline - monotonic()

    def ensure_time() -> float:
        budget = remaining()
        if budget <= 0:
            raise AgentWaitBudgetExceeded("The selected wait budget expired before an answer was ready.")
        return budget

    def timeout_result() -> dict[str, Any]:
        last = next((item.get("result") for item in reversed(observations) if item.get("result")), None) or {}
        return {
            "answer": str(last.get("answer") or "I ran out of the selected wait time before I could verify a complete answer."),
            "confidence": "low",
            "used_documents": list(last.get("used_documents") or []),
            "citations": list(last.get("citations") or []),
            "warnings": ["The selected wait budget expired before verification completed."],
            "followup_questions": [], "insufficient_evidence": True, "memory_updates": [],
            "timed_out": True, "retrieval_trace": last.get("retrieval_trace", {}),
        }

    for step in range(1, max_tool_calls + 1):
        try:
            planner_timeout = min(60.0, ensure_time())
            action = _plan_action(
                query=query,
                history=history,
                memory=memory,
                observations=observations,
                checklist=checklist,
                first_step=step == 1,
                timeout=planner_timeout,
            )
        except Exception:
            if remaining() <= 0:
                final = timeout_result()
                emit({"event": "run_timed_out", "reason": "planner_timeout", "step": step, "result": final})
                return final
            action = {
                "action": "manuals_rag" if step == 1 else "finish",
                "query": query,
                "rationale": "Planner fallback",
                "checklist_updates": [],
            }
        if _apply_checklist_updates(checklist, action.get("checklist_updates")):
            emit({"event": "checklist_updated", "items": [dict(item) for item in checklist], "step": step})
        if action["action"] == "finish" and observations:
            needs_followup, followup_strategy = _requires_followup(query, observations, history)
            if needs_followup and step < max_tool_calls:
                recovery_query, recovery_strategy = _deterministic_reformulation(
                    original_query=query,
                    observations=observations,
                    attempted_queries=seen_rag_queries,
                    attempt=step,
                    extra_strategy=followup_strategy,
                )
                if history or memory:
                    recovery_strategy = f"session_entity {recovery_strategy}"
                action = {
                    "action": "manuals_rag",
                    "query": recovery_query,
                    "rationale": f"{recovery_strategy}: planner finish vetoed until evidence gap is resolved",
                }
                emit(
                    {
                        "event": "react_followup_required",
                        "step": step,
                        "strategy": recovery_strategy,
                        "query": recovery_query,
                        "reason": "result was insufficient or did not align with the requested operation",
                    }
                )
            else:
                emit({"event": "react_finish_selected", "step": step, "rationale": action["rationale"]})
                break
        if action["action"] == "calculator":
            emit({"event": "tool_call_started", "tool": "calculator", "step": step, "input": action["query"]})
            emit(
                {
                    "event": "react_plan_step",
                    "step": step,
                    "action": action["action"],
                    "query": action["query"],
                    "rationale": action["rationale"],
                    "status": "selected",
                }
            )
            try:
                value = _safe_calculate(action["query"])
                observation = {"tool": "calculator", "input": action["query"], "status": "ok", "summary": str(value)}
            except Exception as error:
                observation = {"tool": "calculator", "input": action["query"], "status": "error", "summary": str(error)}
            observations.append(observation)
            tool_trace.append({**action, "step": step, "status": observation["status"]})
            emit({"event": "tool_call_completed", "tool": "calculator", "step": step, "observation": observation["summary"]})
            continue

        rag_query = action["query"] or query
        normalized = " ".join(rag_query.lower().split())
        if normalized in seen_rag_queries and observations:
            recovery_query, recovery_strategy = _deterministic_reformulation(
                original_query=query,
                observations=observations,
                attempted_queries=seen_rag_queries,
                attempt=step,
            )
            recovery_normalized = " ".join(recovery_query.lower().split())
            emit(
                {
                    "event": "rag_query_reformulated",
                    "step": step,
                    "from_query": rag_query,
                    "to_query": recovery_query,
                    "strategy": recovery_strategy,
                    "reason": "duplicate planner proposal; continue with a distinct evidence-led search",
                }
            )
            action = {
                **action,
                "query": recovery_query,
                "rationale": f"{action.get('rationale') or ''} {recovery_strategy}".strip(),
            }
            rag_query = recovery_query
            normalized = recovery_normalized
            # A defensive final suffix guarantees progress even if a malformed
            # planner proposal exactly repeats the deterministic fallback.
            if normalized in seen_rag_queries:
                rag_query = f"{recovery_query} recovery alternative {step}"
                normalized = " ".join(rag_query.lower().split())
        seen_rag_queries.add(normalized)
        emit({"event": "tool_call_started", "tool": "manuals_rag", "step": step, "input": rag_query})
        emit(
            {
                "event": "react_plan_step",
                "step": step,
                "action": action["action"],
                "query": action["query"],
                "rationale": action["rationale"],
                "status": "selected",
            }
        )

        def relay(event: dict[str, Any]) -> None:
            emit({"event": "rag_tool_event", "tool": "manuals_rag", "step": step, "source": event})

        try:
            ensure_time()
            result = rag_tool(rag_query, backend, relay)
        except Exception as error:
            if remaining() <= 0:
                final = timeout_result()
                emit({"event": "run_timed_out", "reason": "tool_timeout", "step": step, "result": final})
                return final
            observation = {
                "tool": "manuals_rag",
                "input": rag_query,
                "status": "error",
                "summary": f"RAG tool error: {error}",
            }
            observations.append(observation)
            tool_trace.append({**action, "step": step, "status": "error"})
            emit(
                {
                    "event": "tool_call_completed",
                    "tool": "manuals_rag",
                    "step": step,
                    "status": "error",
                    "error": str(error),
                }
            )
            continue
        observation = {
            "tool": "manuals_rag",
            "input": rag_query,
            "status": "insufficient" if result.get("insufficient_evidence") else "ok",
            "summary": str(result.get("answer") or ""),
            "result": result,
        }
        observations.append(observation)
        tool_trace.append({**action, "step": step, "status": observation["status"]})
        emit(
            {
                "event": "tool_call_completed",
                "tool": "manuals_rag",
                "step": step,
                "status": observation["status"],
                "citation_count": len(result.get("citations", [])),
            }
        )

    emit(
        {
            "event": "answer_formulation_started",
            "evidence_count": len([item for item in observations if item.get("result")]),
            "search_count": len(tool_trace),
        }
    )
    try:
        final = _finalize(query=query, history=history, memory=memory, observations=observations, timeout=min(90.0, ensure_time()))
        if settings.agent_evidence_gate_enabled:
            final = gate_agent_answer(query, final, observations, timeout=min(45.0, ensure_time()))
        if remaining() <= 0:
            final = timeout_result()
            emit({"event": "run_timed_out", "reason": "finalization_timeout", "result": final})
    except AgentWaitBudgetExceeded:
        final = timeout_result()
        emit({"event": "run_timed_out", "reason": "finalization_timeout", "result": final})
    final["agent_trace"] = {
        "mode": "react",
        "backend": backend,
        "tool_calls": tool_trace,
        "tool_call_count": len(tool_trace),
        "rag_call_count": sum(1 for item in tool_trace if item["action"] == "manuals_rag"),
        "available_tools": ["manuals_rag", "calculator", "session_memory"],
    }
    emit(
        {
            "event": "answer_formulation_completed",
            "citation_count": len(final.get("citations") or []),
            "insufficient_evidence": bool(final.get("insufficient_evidence")),
            "timed_out": bool(final.get("timed_out")),
        }
    )
    emit({"event": "react_completed", "result": final, "trace": final["agent_trace"]})
    return final
