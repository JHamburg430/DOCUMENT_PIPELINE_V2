"""Runtime prompt catalog helpers used by the RAG console.

The catalog deliberately stores prompt templates, not populated prompt bodies.
That keeps retrieved evidence and document text out of the Prompt Analysis view
while still showing the inputs that each inference boundary accepts.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from typing import Any


_VARIABLES: dict[str, list[dict[str, Any]]] = {
    "query": [{"name": "query", "label": "User question", "type": "text"}],
    "evidence": [{"name": "evidence", "label": "Retrieved evidence items", "type": "list"}],
    "summaries": [{"name": "summaries", "label": "Evidence summaries", "type": "list"}],
    "source_text": [{"name": "source_text", "label": "Source excerpt", "type": "text"}],
    "filename": [{"name": "filename", "label": "Source filename", "type": "text"}],
    "field_name": [{"name": "field_name", "label": "Metadata field", "type": "text"}],
    "allowed_actions": [{
        "name": "allowed_actions",
        "label": "Allowed actions",
        "type": "list",
        "options": ["manuals_rag", "calculator", "finish"],
    }],
    "strict": [{"name": "strict", "label": "Strict completeness retry", "type": "boolean", "options": ["false", "true"]}],
    "mode": [{
        "name": "mode",
        "label": "Retrieval mode",
        "type": "enum",
        "options": ["dense", "sparse", "structural", "hybrid", "broad"],
    }],
    "verdict": [{
        "name": "verdict",
        "label": "Evidence verdict options",
        "type": "enum",
        "options": ["confirmed", "probable", "unresolved", "conflicting", "rejected"],
    }],
    "runtime_input": [{"name": "runtime_input", "label": "Runtime input", "type": "structured"}],
}


_SPECS: dict[str, dict[str, Any]] = {
    "metadata_extraction": {
        "label": "Metadata extraction",
        "category": "Ingestion",
        "chain": "ingestion",
        "template": "FILENAME: {{filename}}\\n\\nTEXT: {{source_text}}\\n\\nClassify title, document_kind, manufacturer, primary product_family, primary product_model, revision_date, and effective_date.",
        "variables": ["filename", "source_text"],
    },
    "metadata_extraction.document_title": {
        "label": "Document title extraction",
        "category": "Ingestion",
        "chain": "ingestion",
        "parent": "metadata_extraction",
        "template": "OPENING PAGES: {{source_text}}\\n\\nReturn the printed publication title.",
        "variables": ["source_text"],
    },
    "metadata_extraction.scoped_entities": {
        "label": "Scoped entity extraction",
        "category": "Ingestion",
        "chain": "ingestion",
        "parent": "metadata_extraction",
        "template": "FILENAME: {{filename}}\\n\\nHARVESTED CANDIDATES: {{candidate_entities}}\\n\\nPAGE-AWARE EXCERPT: {{source_text}}",
        "variables": ["filename", "candidate_entities", "source_text"],
    },
    "metadata_extraction.claim_verification": {
        "label": "Metadata claim verification",
        "category": "Ingestion",
        "chain": "ingestion",
        "parent": "metadata_extraction.scoped_entities",
        "template": "FILENAME: {{filename}}\\n\\nSOURCE EVIDENCE: {{source_evidence}}\\n\\nCLAIMS TO VERIFY: {{claims}}",
        "variables": ["filename", "source_evidence", "claims"],
    },
    "metadata_extraction.version_applicability": {
        "label": "Version applicability extraction",
        "category": "Ingestion",
        "chain": "ingestion",
        "parent": "metadata_extraction",
        "template": "FILENAME: {{filename}}\\n\\nTEXT: {{source_text}}\\n\\nLexical signals: {{expected_version_kinds}}",
        "variables": ["filename", "source_text", "expected_version_kinds"],
    },
    "relevance_review": {
        "label": "Evidence relevance review",
        "category": "Retrieval & evidence",
        "chain": "answering",
        "template": "Question: {{query}}\\nEvidence: {{evidence}}\\nOptional completeness constraints: {{strict}}",
        "variables": ["query", "evidence", "strict"],
    },
    "chunk_summary": {
        "label": "Evidence item summary",
        "category": "Retrieval & evidence",
        "chain": "answering",
        "parent": "relevance_review",
        "template": "Question: {{query}}\\nEvidence item: {{evidence_item}}",
        "variables": ["query", "evidence_item"],
    },
    "recursive_summary": {
        "label": "Recursive evidence summary",
        "category": "Retrieval & evidence",
        "chain": "answering",
        "parent": "chunk_summary",
        "template": "Question: {{query}}\\nSummaries: {{summaries}}",
        "variables": ["query", "summaries"],
    },
    "final_answer": {
        "label": "Final grounded answer",
        "category": "Answering",
        "chain": "answering",
        "parent": "recursive_summary",
        "template": "Question: {{query}}\\nRouting and evidence ledger: {{routing_context}}\\nEvidence summaries: {{summaries}}",
        "variables": ["query", "routing_context", "summaries"],
    },
    "agentic_retrieval_plan": {
        "label": "Agentic retrieval plan",
        "category": "Routing",
        "chain": "routing",
        "template": "User question: {{query}}\\nPrior notebook/context: {{prior_context}}",
        "variables": ["query", "prior_context"],
    },
    "agentic_retrieval_refine": {
        "label": "Agentic retrieval plan refinement",
        "category": "Routing",
        "chain": "routing",
        "parent": "agentic_retrieval_plan",
        "template": "Original question: {{query}}\\nCurrent plan: {{plan}}\\nNew evidence or constraints: {{context}}",
        "variables": ["query", "plan", "context"],
    },
    "llamaindex_subquestion_plan": {
        "label": "Research subquestion plan",
        "category": "Routing",
        "chain": "routing",
        "parent": "agentic_retrieval_plan",
        "template": "Original question: {{query}}\\nResearch context: {{context}}",
        "variables": ["query", "context"],
    },
    "llamaindex_query_transform": {
        "label": "Query transformation",
        "category": "Retrieval",
        "chain": "routing",
        "parent": "llamaindex_subquestion_plan",
        "template": "Original question: {{query}}\\nSubquestion or hop: {{subquestion}}\\nKnown anchors: {{anchors}}",
        "variables": ["query", "subquestion", "anchors"],
    },
    "agentic_retrieval.verify_claim": {
        "label": "Evidence claim verification",
        "category": "Evidence evaluation",
        "chain": "evidence",
        "parent": "agentic_retrieval_plan",
        "template": "User intent contract: {{intent_contract}}\\nRetrieval question: {{query}}\\nCandidate evidence: {{evidence}}\\nPrior notebook entries: {{prior_entries}}",
        "variables": ["intent_contract", "query", "evidence", "prior_entries"],
    },
    "agentic_retrieval.reduce_claim_answer": {
        "label": "Verified claim answer",
        "category": "Answering",
        "chain": "evidence",
        "parent": "agentic_retrieval.verify_claim",
        "template": "Claim: {{claim}}\\nVerified evidence: {{evidence}}",
        "variables": ["claim", "evidence"],
    },
    "react_agent.plan_action": {
        "label": "Agent route / tool selection",
        "category": "Routing",
        "chain": "agent",
        "template": "User request: {{query}}\\nPrior observations: {{observations}}\\nAllowed actions: {{allowed_actions}}",
        "variables": ["query", "observations", "allowed_actions"],
    },
    "react_agent.finalize": {
        "label": "Agent answer synthesis",
        "category": "Answering",
        "chain": "agent",
        "parent": "react_agent.plan_action",
        "template": "User request: {{query}}\\nGrounded tool results: {{tool_results}}\\nCitation candidates: {{citations}}",
        "variables": ["query", "tool_results", "citations"],
    },
    "react_agent.evidence_gate": {
        "label": "Agent evidence gate",
        "category": "Evidence evaluation",
        "chain": "agent",
        "parent": "react_agent.finalize",
        "template": "User request: {{query}}\\nProposed answer: {{answer}}\\nCited passages: {{citations}}",
        "variables": ["query", "answer", "citations"],
    },
    "eval_answer_required_information": {
        "label": "Answer required-information judge",
        "category": "Evaluation",
        "chain": "evaluation",
        "parent": "final_answer",
        "template": "Question: {{query}}\\nExpected evidence: {{expected_evidence}}\\nAnswer under review: {{answer}}",
        "variables": ["query", "expected_evidence", "answer"],
    },
    "model_prompt_test": {
        "label": "Ad hoc model prompt test",
        "category": "Diagnostics",
        "chain": "diagnostics",
        "template": "System prompt: {{system_prompt}}\\nUser prompt: {{user_prompt}}",
        "variables": ["system_prompt", "user_prompt"],
    },
    "ingestion_graph_enrichment": {
        "label": "Ingestion graph enrichment",
        "category": "Ingestion",
        "chain": "ingestion",
        "template": "Existing node IDs: {{node_ids}}\\nEvidence: {{evidence}}",
        "variables": ["node_ids", "evidence"],
    },
    "question_generation_model_stream": {
        "label": "Evaluation question generation",
        "category": "Evaluation",
        "chain": "evaluation",
        "template": "Generation instructions: {{generation_instructions}}\\nFew-shot examples: {{examples}}\\nCurrent evaluation input: {{evaluation_input}}",
        "variables": ["generation_instructions", "examples", "evaluation_input"],
    },
    "question_review_stream": {
        "label": "Evaluation question review",
        "category": "Evaluation",
        "chain": "evaluation",
        "template": "Review instructions: {{review_instructions}}\\nReview input: {{review_input}}",
        "variables": ["review_instructions", "review_input"],
    },
}


def _spec_for(purpose: str | None) -> tuple[str, dict[str, Any]]:
    name = str(purpose or "unspecified").strip() or "unspecified"
    if name in _SPECS:
        return name, _SPECS[name]
    for prefix in ("metadata_extraction", "agentic_retrieval", "react_agent"):
        if name.startswith(prefix):
            base = _SPECS.get(prefix)
            if base:
                return name, {**base, "label": name.replace(".", " · ").replace("_", " ").title()}
    return name, {
        "label": name.replace(".", " · ").replace("_", " ").title(),
        "category": "Other inference",
        "chain": "other",
        "template": "Runtime input: {{runtime_input}}",
        "variables": ["runtime_input"],
    }


def _variable_specs(names: list[str]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for name in names:
        if name in _VARIABLES:
            result.extend(_VARIABLES[name])
        else:
            result.append({"name": name, "label": name.replace("_", " ").title(), "type": "structured"})
    return result


def _runtime_values(
    purpose: str | None,
    messages: list[dict[str, Any]] | None,
    prompt: str | None = None,
) -> dict[str, Any]:
    """Extract bounded, labeled runtime inputs for the explicit latest-run view."""
    name, spec = _spec_for(purpose)
    system = "\n".join(str(message.get("content") or "") for message in messages or [] if message.get("role") == "system").strip()
    user = "\n".join(str(message.get("content") or "") for message in messages or [] if message.get("role") != "system").strip()
    if prompt is not None and not user:
        user = str(prompt).strip()
    values: dict[str, Any] = {}
    if name == "model_prompt_test":
        if system:
            values["system_prompt"] = system
        if user:
            values["user_prompt"] = user
        return values

    aliases = {
        "query": ("Question", "User request", "Current request", "Original question", "Retrieval question", "User query", "Claim", "Claim objective", "Objective", "Request"),
        "source_text": ("TEXT", "OPENING PAGES", "PAGE-AWARE EXCERPT"),
        "filename": ("FILENAME",),
        "evidence": ("Evidence", "Candidate evidence", "Verified evidence", "Confirmed evidence", "SOURCE EVIDENCE", "Passages", "Evidence item"),
        "summaries": ("Summaries", "Evidence summaries"),
        "answer": ("Answer", "Answer under review", "Proposed answer"),
        "allowed_actions": ("Allowed actions",),
        "strict": ("Strict", "Strict completeness", "Optional completeness constraints"),
        "observations": ("Prior observations", "Tool observations"),
        "tool_results": ("Grounded tool results", "Grounded tool answers"),
        "citations": ("Citation candidates", "Available citation indices"),
        "routing_context": ("Routing and evidence ledger",),
        "prior_context": ("Prior notebook/context", "Research context"),
        "intent_contract": ("User intent contract",),
        "prior_entries": ("Prior notebook entries",),
        "context": ("New evidence or constraints", "Dependency evidence", "Research context", "Context"),
        "plan": ("Current plan",),
        "subquestion": ("Subquestion or hop", "Subquestion"),
        "anchors": ("Known anchors",),
        "claims": ("CLAIMS TO VERIFY",),
        "source_evidence": ("SOURCE EVIDENCE",),
        "candidate_entities": ("HARVESTED CANDIDATES",),
        "expected_version_kinds": ("The source has lexical signals for",),
    }
    combined = "\n".join(part for part in (system, user) if part).strip()

    structured: dict[str, Any] = {}
    for candidate in (user, system):
        candidate = candidate.strip()
        if not candidate:
            continue
        for raw in (candidate, candidate[candidate.find("{") : candidate.rfind("}") + 1] if "{" in candidate and "}" in candidate else ""):
            if not raw:
                continue
            try:
                parsed = json.loads(raw)
            except (TypeError, json.JSONDecodeError):
                continue
            if isinstance(parsed, dict):
                structured.update(parsed)
                break

    def structured_value(variable: str) -> Any:
        aliases_for_variable = [variable, *aliases.get(variable, ())]
        normalized = {re.sub(r"[^a-z0-9]+", "", str(key).casefold()): value for key, value in structured.items()}
        for label in aliases_for_variable:
            value = normalized.get(re.sub(r"[^a-z0-9]+", "", str(label).casefold()))
            if value is not None and value != "":
                return value
        return None

    for variable in spec.get("variables") or []:
        key = str(variable)
        value = structured_value(key)
        if value is not None:
            values[key] = value if isinstance(value, (str, int, float, bool, list, dict)) else str(value)
            continue
        labels = aliases.get(key, (key.replace("_", " "),))
        captured = ""
        for label in labels:
            match = re.search(
                rf"(?ims)^{re.escape(label)}\s*:\s*(.*?)(?=^\s*[A-Z][A-Z _-]{{1,40}}:|\Z)",
                combined,
            )
            if match:
                captured = match.group(1).strip()
                break
        if captured:
            values[key] = captured[:12000]
    if not values and user:
        values["runtime_input"] = user[:12000]
    return values


def build_prompt_record(
    *,
    purpose: str | None,
    model: str,
    messages: list[dict[str, Any]] | None = None,
    json_mode: bool = False,
    transport: str | None = None,
    observed_at: str | None = None,
    request_id: str | None = None,
    include_runtime_values: bool = True,
    prompt: str | None = None,
) -> dict[str, Any]:
    name, spec = _spec_for(purpose)
    stable = f"{name}|{spec['template']}|{json_mode}"
    system_prompt = next(
        (str(message.get("content") or "").strip() for message in messages or [] if message.get("role") == "system"),
        "",
    )
    variables = _variable_specs(list(spec.get("variables") or []))
    return {
        "id": hashlib.sha256(stable.encode("utf-8")).hexdigest()[:16],
        "purpose": name,
        "label": spec["label"],
        "category": spec["category"],
        "chain": spec["chain"],
        "parent": spec.get("parent"),
        "template": spec["template"],
        "system_prompt": system_prompt,
        "variables": variables,
        "json_mode": bool(json_mode),
        "model": model,
        "transport": transport or "ollama",
        "observed_at": observed_at,
        "observed_count": 1,
        "request_id": request_id or "-",
        "runtime_values": _runtime_values(purpose, messages, prompt) if include_runtime_values else {},
    }


def merge_prompt_records(
    events: list[dict[str, Any]],
    *,
    include_values: bool = False,
    latest_request_id: str | None = None,
) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for event in events:
        if event.get("kind") != "chat_request" and event.get("kind") != "generate_request":
            continue
        record = dict(event.get("prompt_record") or {})
        if not record:
            continue
        key = str(record.get("id") or record.get("purpose"))
        if key not in merged:
            merged[key] = record
            merged[key]["observed_count"] = 0
            merged[key]["models"] = []
            if not include_values:
                merged[key]["runtime_values"] = {}
        current = merged[key]
        current["observed_count"] = int(current.get("observed_count") or 0) + 1
        current["observed_at"] = event.get("ts") or current.get("observed_at")
        if include_values and (latest_request_id is None or record.get("request_id") == latest_request_id):
            # A retry or transport wrapper may record the same prompt without
            # extractable labels. Do not erase values captured by a richer
            # message from the same latest run.
            current.setdefault("runtime_values", {}).update(dict(record.get("runtime_values") or {}))
        model = str(event.get("model") or record.get("model") or "")
        if model and model not in current["models"]:
            current["models"].append(model)
        if not current.get("system_prompt") and record.get("system_prompt"):
            current["system_prompt"] = record["system_prompt"]
    return sorted(merged.values(), key=lambda item: (item.get("chain", ""), item.get("category", ""), item.get("label", "")))


def known_prompt_records() -> list[dict[str, Any]]:
    return [
        {**build_prompt_record(purpose=name, model="", messages=[]), "observed_count": 0, "models": []}
        for name in _SPECS
    ]


def prompt_catalog(
    events: list[dict[str, Any]],
    *,
    include_unobserved: bool = True,
    include_values: bool = False,
) -> list[dict[str, Any]]:
    prompt_events = [event for event in events if event.get("kind") in {"chat_request", "generate_request"} and event.get("prompt_record")]
    latest_request_id = None
    if include_values and prompt_events:
        latest = max(prompt_events, key=lambda event: str(event.get("ts") or ""))
        latest_request_id = str((latest.get("prompt_record") or {}).get("request_id") or "-")
    observed = {
        item["purpose"]: item
        for item in merge_prompt_records(
            prompt_events,
            include_values=include_values,
            latest_request_id=latest_request_id,
        )
    }
    if not include_unobserved:
        return list(observed.values())
    for record in known_prompt_records():
        observed.setdefault(record["purpose"], record)
    return sorted(observed.values(), key=lambda item: (item.get("chain", ""), item.get("category", ""), item.get("label", "")))


def prompt_flow(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    nodes = {str(record.get("purpose")): record for record in records}
    roots: list[dict[str, Any]] = []
    children: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        parent = str(record.get("parent") or "")
        if parent and parent in nodes:
            children[parent].append(record)
        else:
            roots.append(record)
    def branch(record: dict[str, Any]) -> dict[str, Any]:
        return {**record, "children": [branch(child) for child in children.get(str(record.get("purpose")), [])]}
    return [branch(root) for root in roots]


def infer_template_from_generate(purpose: str | None, prompt: str) -> list[dict[str, str]]:
    """Return a role-shaped message list without returning the populated input."""
    name, spec = _spec_for(purpose)
    return [{"role": "user", "content": spec["template"]}]

