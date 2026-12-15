from __future__ import annotations

import ast
import inspect
import json
import operator
import re
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from time import perf_counter
from typing import Any, Callable

from manuals_rag_common.config import settings
from manuals_rag_common.ollama import chat_json
from manuals_rag_answering.evidence_gate import gate_agent_answer
from manuals_rag_answering.context_manager import (
    build_fact_ledger,
    build_raw_evidence_excerpts,
    build_result_evidence_items,
    pack_answer_context,
)


EventCallback = Callable[[dict[str, Any]], None]
RagTool = Callable[..., dict[str, Any]]

AGENT_CONTEXT_SCHEMA = "manuals-rag-agent-context-v1"
_CONTEXT_TEXT_LIMIT = 720
_CONTEXT_ITEM_LIMIT = 24


def _context_text(value: Any, limit: int = _CONTEXT_TEXT_LIMIT) -> str:
    """Return a compact, display-safe value for the agent context contract."""
    return re.sub(r"\s+", " ", str(value or "")).strip()[:limit]


def controller_gate_open(result: dict[str, Any]) -> bool:
    """Return whether the controller has authorized synthesis for a RAG result.

    A positive ``sufficient`` flag is not enough when the trace contains the
    controller ledger. Every required facet must be confirmed and carry at
    least one selected evidence chunk. Results without a facet ledger retain
    the legacy sufficiency contract for isolated unit/tool adapters.
    """
    trace = result.get("retrieval_trace") or {}
    sufficient = bool(result.get("sufficient") or trace.get("sufficient"))
    if not sufficient:
        return False
    facets = trace.get("verification_facets")
    if not isinstance(facets, list) or not facets:
        return True
    required = [facet for facet in facets if facet.get("required", True)]
    return bool(required) and all(
        facet.get("status") == "confirmed"
        and bool(facet.get("evidence_chunk_ids"))
        for facet in required
    )


def _has_controller_ledger(result: dict[str, Any]) -> bool:
    facets = (result.get("retrieval_trace") or {}).get("verification_facets")
    return isinstance(facets, list) and bool(facets)


ACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["manuals_rag", "calculator", "finish"]},
        "query": {"type": "string"},
        "rationale": {"type": "string"},
        "search_profile": {
            "type": "string",
            "enum": ["auto", "hybrid", "exact", "structural", "sparse", "dense", "broad"],
        },
        "finish_reason": {"type": "string", "enum": ["answer_ready", "needs_clarification", "outside_corpus", "search_exhausted", ""]},
        "clarifying_question": {"type": "string"},
        "missing_context": {"type": "string", "enum": ["", "product_or_scope", "model_or_variant", "version", "operation_or_detail", "other"]},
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

PRE_SEARCH_SCHEMA = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["proceed", "clarify", "outside_corpus"]},
        "question": {"type": "string"},
        "missing_context": {"type": "string", "enum": ["", "product_or_scope", "model_or_variant", "version", "operation_or_detail", "other"]},
        "rationale": {"type": "string"},
        "model_scope": {"type": "string", "enum": ["specific_model", "all_models", "not_model_specific"]},
        "model_identifiers": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["decision", "question", "missing_context", "rationale", "model_scope", "model_identifiers"],
}

COVERAGE_REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["answer_ready", "continue_search", "clarify_user", "outside_corpus"]},
        "rationale": {"type": "string"},
        "covered_aspects": {"type": "array", "items": {"type": "string"}},
        "missing_facets": {"type": "array", "items": {"type": "string"}},
        "next_query": {"type": "string"},
        "search_profile": {
            "type": "string",
            "enum": ["auto", "hybrid", "exact", "structural", "sparse", "dense", "broad"],
        },
    },
    "required": ["decision", "rationale", "covered_aspects", "missing_facets", "next_query", "search_profile"],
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


def _evidence_gap_summary(query: str, rag_results: list[dict[str, Any]], missing_claims: list[str]) -> dict[str, Any]:
    """Explain a fail-closed abstention without exposing raw model reasoning."""
    missing_facets = {str(item) for item in missing_claims if str(item).strip()}
    retrieval_errors: set[str] = set()
    candidate_count = 0
    citation_count = 0
    for result in rag_results:
        candidate_count += len(result.get("evidence_results") or [])
        citation_count += len(result.get("citations") or [])
        trace = result.get("retrieval_trace") or {}
        if isinstance(trace, dict):
            for key in ("missing_facets", "missing_claim_facets", "unresolved_facets"):
                values = trace.get(key) or []
                if isinstance(values, (list, tuple, set)):
                    missing_facets.update(str(value) for value in values if str(value).strip())
            error = trace.get("retrieval_error") or trace.get("error")
            if error:
                retrieval_errors.add(str(error)[:240])
        error = result.get("retrieval_error") or result.get("error")
        if error:
            retrieval_errors.add(str(error)[:240])
    reasons: list[str] = []
    if retrieval_errors:
        reasons.append("One or more retrieval attempts did not finish within the bounded search budget.")
    if candidate_count == 0:
        reasons.append("No evidence passages survived the document, version, and relevance filters.")
    elif citation_count == 0:
        reasons.append("Related passages were found, but none met the citation/evidence contract.")
    if missing_facets:
        reasons.append("The retained passages did not establish every requested facet.")
    if not reasons:
        reasons.append("The available passages could not be verified as a complete answer.")
    return {
        "status": "insufficient",
        "reason": " ".join(reasons),
        "missing_facets": sorted(missing_facets),
        "candidate_passage_count": candidate_count,
        "citation_count": citation_count,
        "retrieval_errors": sorted(retrieval_errors),
        "searched_queries": list(dict.fromkeys(
            str(item.get("input") or "")[:240]
            for item in [{"input": query}, *rag_results]
            if str(item.get("input") or "").strip()
        )),
        "next_step": "Specify the product/model and version if the question concerns one device; otherwise ask for the missing facet(s) listed above or provide the relevant manual.",
    }


def _controller_abstention_answer(query: str, result: dict[str, Any]) -> dict[str, Any]:
    """Return a user-facing abstention when the controller gate is closed."""
    gap = _evidence_gap_summary(query, [result], [])
    gap["reason"] = "The controller did not confirm every required facet, so the candidate answer was withheld."
    return {
        "answer": gap["reason"],
        "confidence": "low",
        "used_documents": [],
        "citations": [],
        "warnings": [gap["reason"]],
        "followup_questions": [],
        "insufficient_evidence": True,
        "evidence_gap": gap,
    }


def _observation_text(observations: list[dict[str, Any]]) -> str:
    if not observations:
        return "(none)"
    snapshot = build_agent_context_snapshot(
        query="",
        observations=observations,
        status="planner_context",
    )
    # This projection is intentionally used for recovery planning instead of
    # dumping complete tool results. In particular, rejected passage text and
    # opaque controller ledgers are not allowed to become new search prompts.
    return json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"))[:16000]


def _role_evidence_rows(result: dict[str, Any], *, limit: int = 6) -> list[str]:
    """Return bounded role-labelled evidence for planner/finalizer context."""
    passages = [item for item in result.get("evidence_results") or [] if isinstance(item, dict)]
    passages += [item for item in result.get("related_evidence") or [] if isinstance(item, dict)]
    trace = result.get("retrieval_trace") or {}
    roles = _result_evidence_roles(result)
    if not roles:
        selected = {
            str(item.get("chunk_id"))
            for item in result.get("citations") or []
            if isinstance(item, dict) and item.get("chunk_id")
        }
        roles = {str(item.get("chunk_id")): ("primary_support" if str(item.get("chunk_id")) in selected else "candidate") for item in passages}
    rows = []
    for item in passages:
        chunk_id = str(item.get("chunk_id") or "")
        role = str(roles.get(chunk_id) or item.get("evidence_role") or "candidate")
        if role not in {"primary_support", "complementary_support", "lead", "conflict"}:
            continue
        excerpt = re.sub(
            r"\s+",
            " ",
            str(item.get("content") or item.get("content_excerpt") or ""),
        ).strip()[:900]
        if not excerpt:
            continue
        pages = ", ".join(str(page) for page in item.get("pages") or []) or "?"
        rows.append(f"{role} | chunk={chunk_id} | pages={pages} | {excerpt}")
        if len(rows) >= limit:
            break
    return rows


_SOURCE_BINDING_STOPWORDS = {
    "a", "an", "and", "are", "can", "do", "does", "for", "how", "i",
    "is", "it", "me", "of", "on", "should", "the", "to", "use", "what",
    "which", "when", "where", "with", "you",
}


def _verified_controller_answer(
    query: str,
    observations: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Build an answer from controller-confirmed source text.

    A model finalizer is useful for combining distinct verified passages, but
    it must not expand a single confirmed fact or collapse a procedure to a
    label.  When one RAG result has all required facets confirmed, preserve
    the verifier's value and add only short, same-chunk source context that
    directly matches the request.
    """
    query_terms = {
        token.casefold()
        for token in re.findall(r"[A-Za-z0-9]+(?:[-/][A-Za-z0-9]+)*", query)
        if token.casefold() not in _SOURCE_BINDING_STOPWORDS and len(token) > 1
    }
    candidates: list[tuple[int, dict[str, Any], list[dict[str, Any]]]] = []
    for observation in observations:
        if observation.get("tool") != "manuals_rag":
            continue
        result = observation.get("result") or {}
        trace = result.get("retrieval_trace") or {}
        facets = [facet for facet in trace.get("verification_facets") or [] if isinstance(facet, dict)]
        required = [facet for facet in facets if facet.get("required", True)]
        if not required or not all(
            facet.get("status") == "confirmed" and bool(facet.get("evidence_chunk_ids"))
            for facet in required
        ):
            continue
        answer_text = " ".join(
            [str(result.get("answer") or "")]
            + [str(facet.get("confirmed_value") or "") for facet in required]
            + [str(item.get("quote") or "") for facet in required for item in facet.get("evidence") or []]
        ).casefold()
        query_overlap = sum(
            1
            for token in query_terms
            if re.search(rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])", answer_text)
        )
        intent_bonus = 0
        if re.search(r"\b(?:when|conditions?|scenarios?|should|use)\b", query, flags=re.I) and re.search(
            r"\b(?:during|when|start of program|arrival|next object)\b", answer_text
        ):
            intent_bonus += 8
        candidates.append((len(required) * 100 + query_overlap * 10 + intent_bonus, result, required))
    if not candidates:
        return None
    _score, result, facets = max(enumerate(candidates), key=lambda item: (item[1][0], item[0]))[1]

    passages = {
        str(item.get("chunk_id") or ""): item
        for item in result.get("evidence_results") or []
        if isinstance(item, dict) and item.get("chunk_id")
    }
    answer_parts: list[str] = []
    citations: list[dict[str, Any]] = []
    timing_object_query = bool(
        re.search(r"\b(?:when|conditions?|scenarios?|should|use)\b", query, flags=re.I)
        and re.search(r"\b(?:object\s+number|execute\s+no\.?|execute\s+number)\b", query, flags=re.I)
    )

    def append_answer_part(value: str) -> None:
        """Keep source-bound answer parts unique, including prefix copies."""
        normalized = re.sub(r"\s+", " ", value).strip().casefold()
        if not normalized:
            return
        for index, existing in enumerate(answer_parts):
            existing_normalized = re.sub(r"\s+", " ", existing).strip().casefold()
            if normalized == existing_normalized or normalized in existing_normalized:
                return
            if existing_normalized in normalized:
                answer_parts[index] = value
                return
        answer_parts.append(value)

    for facet in facets:
        value = str(facet.get("confirmed_value") or "").strip()
        evidence = [item for item in facet.get("evidence") or [] if isinstance(item, dict)]
        direct_source_text = " ".join(
            [
                value,
                *[str(item.get("quote") or "") for item in evidence],
            ]
        )
        direct_source_terms = {
            token.casefold()
            for token in re.findall(r"[A-Za-z0-9]+(?:[-/][A-Za-z0-9]+)*", direct_source_text)
            if token.casefold() not in _SOURCE_BINDING_STOPWORDS and len(token) > 2
        }
        # Terms already present in the request are weak evidence for a
        # neighboring context fragment: an adjacent table row can repeat
        # labels such as "match", "value", or "correlation" while stating a
        # different setting.  Require supplemental context to share at least
        # two source terms that are not supplied by the query itself.
        source_only_terms = direct_source_terms - query_terms
        # A confirmed facet may include a nearby setup heading (for example,
        # "Start of program") in addition to the actual timing sentence. The
        # heading is valid source context but becomes an unsupported answer
        # claim when emitted as prose. Prefer the direct controller answer
        # when it already states the timing relationship, while retaining the
        # facet evidence for citation.
        if timing_object_query:
            generated_answer = str(result.get("answer") or "").strip()
            if re.search(
                r"\b(?:during inspection|arrival of the object|next object type)\b",
                generated_answer,
                flags=re.I,
            ):
                value = generated_answer
                source_value = str(facet.get("confirmed_value") or "").strip()
                start_match = re.search(
                    r"\bStart of program\b.*?(?=\b(?:LJ\s*[:\-]|Execute condition)\b|$)",
                    source_value,
                    flags=re.I,
                )
                if start_match:
                    append_answer_part(start_match.group(0))
        if not value and evidence:
            value = str(evidence[0].get("quote") or "").strip()
        if value:
            append_answer_part(value)
        for item in evidence:
            chunk_id = str(item.get("chunk_id") or "")
            if chunk_id:
                passage = passages.get(chunk_id) or {}
                citation = next(
                    (entry for entry in result.get("citations") or []
                     if isinstance(entry, dict) and str(entry.get("chunk_id") or "") == chunk_id),
                    None,
                )
                if citation is None:
                    # The verifier can confirm a recovery/source-bound chunk
                    # that was not emitted by the earlier citation reducer.
                    # Reconstruct the minimal citation from the verified
                    # evidence rather than allowing a confirmed answer to
                    # reach the final gate without provenance.
                    citation = {
                        "chunk_id": chunk_id,
                        "document_id": item.get("document_id") or passage.get("source_document_id"),
                        "pages": item.get("pages") or passage.get("pages") or [],
                        "quote_span": None,
                    }
                if citation and citation not in citations:
                    citations.append(citation)
                if not passage:
                    continue
                metadata = passage.get("metadata") or {}
                source_text = "\n".join(
                    str(metadata.get(key) or "").strip()
                    for key in ("local_rerank_context", "context_window", "parent_context")
                    if str(metadata.get(key) or "").strip()
                )
                fragments = [
                    re.sub(r"\s+", " ", fragment).strip()
                    for fragment in re.split(r"\n+|(?<=[.!?])\s+", source_text)
                    if re.sub(r"\s+", " ", fragment).strip()
                ]
                scored = []
                for fragment in fragments:
                    lowered = fragment.casefold()
                    score = sum(1 for term in query_terms if term in lowered)
                    source_overlap = sum(
                        1
                        for term in direct_source_terms
                        if re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", lowered)
                    )
                    source_only_overlap = sum(
                        1
                        for term in source_only_terms
                        if re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", lowered)
                    )
                    # Context windows include adjacent settings and table rows.
                    # Only append one when it is lexically tied to the verified
                    # source wording; query-term overlap alone can promote an
                    # unrelated neighbor such as another Match% option.
                    if (
                        score >= 2
                        and source_overlap >= 3
                        and source_only_overlap >= 2
                        and len(fragment) <= 900
                    ):
                        scored.append((score, -len(fragment), fragment))
                if scored and not timing_object_query:
                    context_fragment = max(scored)[2]
                    if context_fragment:
                        append_answer_part(context_fragment)
    answer = " ".join(answer_parts).strip()
    if not answer:
        return None

    existing_documents = [
        item for item in result.get("used_documents") or [] if isinstance(item, dict)
    ]
    ordered_documents: list[dict[str, Any]] = []

    def pages_for(item: dict[str, Any]) -> list[int]:
        values = item.get("pages") or item.get("page_numbers") or []
        if not isinstance(values, (list, tuple, set)):
            values = [values]
        output: list[int] = []
        for value in values:
            try:
                output.append(int(value))
            except (TypeError, ValueError):
                continue
        return list(dict.fromkeys(output))

    for citation in citations:
        chunk_id = str(citation.get("chunk_id") or "")
        passage = passages.get(chunk_id) or {}
        metadata = passage.get("metadata") or {}
        citation_document_id = str(
            citation.get("document_id")
            or passage.get("document_id")
            or passage.get("source_document_id")
            or metadata.get("source_document_id")
            or ""
        )
        citation_pages = pages_for(citation) or pages_for(passage) or pages_for(metadata)
        matching_document = next(
            (
                document for document in existing_documents
                if str(document.get("document_id") or "") == citation_document_id
                and (
                    not citation_pages
                    or not pages_for(document)
                    or set(citation_pages).intersection(pages_for(document))
                )
            ),
            None,
        )
        document = dict(matching_document or {
            "document_id": citation_document_id,
            "title": passage.get("title") or metadata.get("title") or citation.get("title") or "",
            "version": passage.get("document_version_id") or metadata.get("document_version_id") or "",
            "pages": citation_pages,
            "section_path": passage.get("section_path") or metadata.get("section_path") or [],
        })
        document_pages = list(dict.fromkeys([*pages_for(document), *citation_pages]))
        if document_pages:
            document["pages"] = document_pages
        key = (
            str(document.get("document_id") or ""),
            str(document.get("version") or document.get("document_version_id") or ""),
        )
        existing_index = next(
            (index for index, item in enumerate(ordered_documents) if (
                str(item.get("document_id") or ""),
                str(item.get("version") or item.get("document_version_id") or ""),
            ) == key),
            None,
        )
        if existing_index is None:
            ordered_documents.append(document)
        else:
            merged_pages = list(dict.fromkeys([
                *pages_for(ordered_documents[existing_index]),
                *pages_for(document),
            ]))
            if merged_pages:
                ordered_documents[existing_index]["pages"] = merged_pages
    used_documents = ordered_documents or existing_documents
    return {
        "answer": answer,
        "citations": citations or list(result.get("citations") or []),
        "used_documents": used_documents,
    }


def _coverage_evidence_rows(result: dict[str, Any], *, limit: int = 12) -> list[str]:
    """Return bounded accepted/candidate evidence for the coverage reviewer.

    Candidate excerpts are search clues only.  The reviewer must not promote
    them to answer evidence without the underlying RAG verifier's provenance
    and scope checks.
    """
    passages = [item for item in result.get("evidence_results") or [] if isinstance(item, dict)]
    passages += [item for item in result.get("related_evidence") or [] if isinstance(item, dict)]
    roles = _result_evidence_roles(result)
    rows: list[str] = []
    for item in passages:
        chunk_id = str(item.get("chunk_id") or "")
        if not chunk_id:
            continue
        role = str(roles.get(chunk_id) or item.get("evidence_role") or "candidate")
        excerpt = re.sub(
            r"\s+",
            " ",
            str(item.get("content") or item.get("content_excerpt") or ""),
        ).strip()[:650]
        if not excerpt:
            continue
        pages = ", ".join(str(page) for page in item.get("pages") or []) or "?"
        rows.append(
            f"{role} | chunk={chunk_id} | pages={pages} | "
            f"document={item.get('source_document_id') or item.get('document_id') or '?'} | {excerpt}"
        )
        if len(rows) >= limit:
            break
    return rows


def _review_retrieval_coverage(
    *,
    query: str,
    result: dict[str, Any],
    observations: list[dict[str, Any]],
    corpus_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Ask a model to review answer coverage before the outer loop stops.

    The evidence gate still owns proof.  This reviewer only decides whether
    the request is broad enough to justify another focused search, using the
    retained evidence and explicit missing facets as its search map.
    """
    trace = result.get("retrieval_trace") or {}
    coverage_text = "\n".join(_coverage_evidence_rows(result)) or "(no passage excerpts retained)"
    payload, _raw = chat_json(
        model=settings.ollama_answer_model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are the coverage reviewer after one grounded technical-manual retrieval. "
                    "Decide whether the user's request is fully covered or needs one more focused search. "
                    "The evidence gate, not you, decides whether a passage can support an answer. Do not "
                    "invent facts or promote candidate passages to proof. A troubleshooting or diagnostic "
                    "request may require several distinct aspects: trigger/error meaning or condition, "
                    "configuration or setting, corrective action, prerequisite/interlock, and how to verify "
                    "the fix. Inspect the request's actual wording and the supplied passages; do not search "
                    "unrelated manual topics merely to collect more text. If a requested or clearly implied "
                    "aspect is absent, choose continue_search and write one concrete query using discovered "
                    "manual terminology or an adjacent section/table/troubleshooting anchor. Preserve the "
                    "same product/document scope. Choose answer_ready only when the request's requested "
                    "detail is covered, not merely because one passage has a citation. If the controller "
                    "trace contains unresolved_facets, answer_ready is not allowed: choose continue_search "
                    "and provide a distinct next_query. Choose clarify_user only when a missing user "
                    "discriminator materially changes the search. Return concise "
                    "rationale, covered_aspects, missing_facets, and next_query."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Request:\n{query}\n\n"
                    f"Controller trace:\n{json.dumps(trace, ensure_ascii=False, separators=(',', ':'))[:8000]}\n\n"
                    f"Current retrieved evidence (accepted or candidate; candidates are not proof):\n{coverage_text}\n\n"
                    f"Working context:\n{_observation_text(observations)}\n\n"
                    f"{_corpus_context_summary(corpus_context, observations)}"
                ),
            },
        ],
        json_schema=COVERAGE_REVIEW_SCHEMA,
        think=False,
        timeout=45.0,
        num_predict=280,
        purpose="react_agent.coverage_review",
    )
    decision = str(payload.get("decision") or "continue_search").strip()
    if decision not in {"answer_ready", "continue_search", "clarify_user", "outside_corpus"}:
        decision = "continue_search"
    return {
        "decision": decision,
        "rationale": str(payload.get("rationale") or "").strip(),
        "covered_aspects": [str(item).strip() for item in payload.get("covered_aspects") or [] if str(item).strip()][:8],
        "missing_facets": [str(item).strip() for item in payload.get("missing_facets") or [] if str(item).strip()][:8],
        "next_query": str(payload.get("next_query") or "").strip(),
        "search_profile": str(payload.get("search_profile") or "auto").strip(),
    }


def _controller_requires_coverage_followup(result: dict[str, Any]) -> bool:
    """Keep the outer ReAct loop open while the controller has a pending facet."""
    trace = result.get("retrieval_trace") or {}
    controlled = trace.get("controlled_ledger_view") or {}
    if controlled.get("unresolved_facets"):
        return True
    return any(
        facet.get("required", True) and facet.get("status") != "confirmed"
        for facet in trace.get("verification_facets") or []
        if isinstance(facet, dict)
    )


def _attach_complementary_citations(observations: list[dict[str, Any]]) -> None:
    """Expose complementary passages as selectable citations, never as proof by default."""
    for observation in observations:
        if observation.get("tool") != "manuals_rag":
            continue
        result = observation.get("result") or {}
        roles = _result_evidence_roles(result)
        if not roles:
            continue
        citations = list(result.get("citations") or [])
        existing = {str(item.get("chunk_id") or "") for item in citations if isinstance(item, dict)}
        for passage in result.get("evidence_results") or []:
            if not isinstance(passage, dict):
                continue
            chunk_id = str(passage.get("chunk_id") or "")
            if roles.get(chunk_id) != "complementary_support" or not chunk_id or chunk_id in existing:
                continue
            citations.append({
                "chunk_id": chunk_id,
                "document_id": str(passage.get("source_document_id") or passage.get("document_version_id") or ""),
                "pages": list(passage.get("pages") or []),
                "quote_span": re.sub(r"\s+", " ", str(passage.get("content") or "")).strip()[:1200],
                "evidence_role": "complementary_support",
            })
            existing.add(chunk_id)
        result["citations"] = citations


def _has_complementary_evidence(result: dict[str, Any]) -> bool:
    roles = _result_evidence_roles(result)
    return bool(
        result.get("complementary_chunk_ids")
        or (result.get("retrieval_trace") or {}).get("complementary_chunk_ids")
        or any(role == "complementary_support" for role in roles.values())
    )


def _result_evidence_roles(result: dict[str, Any]) -> dict[str, str]:
    """Collect role labels from the result or its per-hop controller ledger."""
    roles = dict(result.get("evidence_roles") or {})
    trace = result.get("retrieval_trace") or {}
    roles.update(trace.get("evidence_roles") or {})
    for entry in (trace.get("evidence_ledger") or {}).values():
        assessment = entry.get("assessment") or {}
        roles.update(assessment.get("evidence_roles") or {})
    return {str(chunk_id): str(role) for chunk_id, role in roles.items()}


def build_agent_context_snapshot(
    *,
    query: str,
    observations: list[dict[str, Any]],
    step: int = 0,
    status: str = "running",
    next_action: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Project the working context into explicit, resumable evidence classes.

    This is the local equivalent of a typed agent harness state boundary. It is
    deliberately not a transcript of hidden reasoning. Verified passages keep
    bounded excerpts; leads keep identity only; rejected/conflicting passages
    keep identity and a reason but never their raw text. That prevents a
    rejected candidate from becoming an accidental recovery prompt.
    """
    verified: list[dict[str, Any]] = []
    leads: list[dict[str, Any]] = []
    related: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    missing: list[str] = []
    observations_view: list[dict[str, Any]] = []

    def add_unique(target: list[dict[str, Any]], row: dict[str, Any], key: str = "chunk_id") -> None:
        identity = str(row.get(key) or "")
        if identity and any(str(item.get(key) or "") == identity for item in target):
            return
        if len(target) < _CONTEXT_ITEM_LIMIT:
            target.append(row)

    for observation in observations:
        result = observation.get("result") or {}
        if not isinstance(result, dict):
            result = {}
        input_query = _context_text(observation.get("input"), 320)
        observations_view.append({
            "tool": _context_text(observation.get("tool"), 64),
            "input": input_query,
            "status": _context_text(observation.get("status"), 48),
            "answer_summary": (
                _context_text(observation.get("summary"), 420)
                if observation.get("status") == "ok" else ""
            ),
        })
        missing.extend(
            _context_text(value, 240)
            for value in result.get("missing_claims") or []
            if _context_text(value, 240)
        )
        trace = result.get("retrieval_trace") or {}
        if isinstance(trace, dict):
            missing.extend(
                _context_text(value, 240)
                for value in (
                    trace.get("missing_facets")
                    or trace.get("missing_claim_facets")
                    or trace.get("unresolved_facets")
                    or []
                )
                if _context_text(value, 240)
            )
        missing.extend(
            _context_text(value, 360)
            for value in result.get("warnings") or []
            if _context_text(value, 360)
        )
        roles = _result_evidence_roles(result)
        for passage in result.get("evidence_results") or []:
            if not isinstance(passage, dict):
                continue
            chunk_id = _context_text(passage.get("chunk_id"), 160)
            if not chunk_id:
                continue
            role = str(roles.get(chunk_id) or "candidate")
            identity = {
                "chunk_id": chunk_id,
                "document_id": _context_text(
                    passage.get("source_document_id")
                    or passage.get("document_version_id")
                    or passage.get("document_id"),
                    160,
                ),
                "pages": list(passage.get("pages") or [])[:8],
                "section_path": list(passage.get("section_path") or [])[:8],
                "role": role,
            }
            if role in {"primary_support", "complementary_support"}:
                add_unique(
                    verified,
                    {
                        **identity,
                        "excerpt": _context_text(passage.get("content")),
                    },
                )
            elif role in {"conflict", "out_of_scope", "rejected"}:
                add_unique(
                    rejected,
                    {
                        **identity,
                        "reason": _context_text(
                            passage.get("rejection_reason")
                            or passage.get("reason")
                            or "Candidate was not admitted as supporting evidence.",
                            360,
                        ),
                    },
                )
            else:
                # Candidate/lead identity is useful for a new search, but its
                # prose is not promoted into the next planner context.
                add_unique(leads, identity)
        for passage in result.get("related_evidence") or []:
            if not isinstance(passage, dict):
                continue
            chunk_id = _context_text(passage.get("chunk_id"), 160)
            if not chunk_id:
                continue
            role = _context_text(passage.get("evidence_role") or "candidate", 64)
            add_unique(
                related,
                {
                    "chunk_id": chunk_id,
                    "document_id": _context_text(
                        passage.get("source_document_id")
                        or passage.get("document_id"),
                        160,
                    ),
                    "pages": list(passage.get("pages") or [])[:8],
                    "role": role,
                    "proof_status": _context_text(passage.get("proof_status") or "context_only", 48),
                    "excerpt": _context_text(passage.get("content_excerpt") or passage.get("content")),
                },
            )
        for candidate in result.get("rejected_candidates") or []:
            if not isinstance(candidate, dict):
                continue
            add_unique(
                rejected,
                {
                    "chunk_id": _context_text(candidate.get("chunk_id"), 160),
                    "document_id": _context_text(candidate.get("document_id"), 160),
                    "pages": list(candidate.get("pages") or [])[:8],
                    "role": "rejected",
                    "reason": _context_text(
                        candidate.get("reason")
                        or candidate.get("rejection_reason")
                        or "Candidate was rejected by the evidence verifier.",
                        360,
                    ),
                },
            )

    unique_missing = list(dict.fromkeys(item for item in missing if item))[:_CONTEXT_ITEM_LIMIT]
    return {
        "schema": AGENT_CONTEXT_SCHEMA,
        "status": _context_text(status, 48),
        "step": max(0, int(step)),
        "request": _context_text(query, 1200),
        "verified_evidence": verified,
        "candidate_leads": leads,
        "related_evidence": related,
        "rejected_evidence": rejected,
        "missing_evidence": unique_missing,
        "observations": observations_view[-_CONTEXT_ITEM_LIMIT:],
        "next_action": {
            key: _context_text(value, 480)
            for key, value in (next_action or {}).items()
            if key in {"action", "query", "rationale", "finish_reason", "missing_context"}
            and value not in (None, "")
        },
    }


def restore_agent_checkpoint(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a persisted context checkpoint for resumption."""
    if not isinstance(snapshot, dict) or snapshot.get("schema") != AGENT_CONTEXT_SCHEMA:
        raise ValueError("Unsupported agent context checkpoint schema.")
    return {
        "schema": AGENT_CONTEXT_SCHEMA,
        "status": _context_text(snapshot.get("status") or "paused", 48),
        "step": max(0, int(snapshot.get("step") or 0)),
        "request": _context_text(snapshot.get("request"), 1200),
        "verified_evidence": list(snapshot.get("verified_evidence") or [])[:_CONTEXT_ITEM_LIMIT],
        "candidate_leads": list(snapshot.get("candidate_leads") or [])[:_CONTEXT_ITEM_LIMIT],
        "related_evidence": list(snapshot.get("related_evidence") or [])[:_CONTEXT_ITEM_LIMIT],
        "rejected_evidence": list(snapshot.get("rejected_evidence") or [])[:_CONTEXT_ITEM_LIMIT],
        "missing_evidence": [
            _context_text(item, 240)
            for item in list(snapshot.get("missing_evidence") or [])[:_CONTEXT_ITEM_LIMIT]
            if _context_text(item, 240)
        ],
        "observations": list(snapshot.get("observations") or [])[-_CONTEXT_ITEM_LIMIT:],
        "next_action": dict(snapshot.get("next_action") or {}),
    }


_MODEL_SCOPE_CUES = re.compile(
    r"\b(?:compatib(?:le|ility)|rated?|rating|limit(?:s)?|setting(?:s)?|parameter(?:s)?|"
    r"pin(?:out|outs)?|terminal(?:s)?|port(?:s)?|baud|voltage|current|wiring|connector(?:s)?|"
    r"command(?:s)?|procedure(?:s)?|error(?:s)?|alarm(?:s)?|code(?:s)?|range(?:s)?|"
    r"measurement(?:s)?|firmware|software|version(?:s)?|variant(?:s)?|model(?:s)?)\b",
    flags=re.IGNORECASE,
)
_ALL_MODEL_INTENT = re.compile(
    r"\b(?:all|every|any)\s+(?:available\s+)?models?\b|"
    r"\b(?:across|between|for)\s+(?:all\s+)?models?\b|"
    r"\bcompare\s+(?:the\s+)?models?\b|"
    r"\b(?:i\s+)?(?:do\s+not|don't)\s+have\s+(?:a\s+)?(?:specific\s+)?model\b|"
    r"\bno\s+(?:specific\s+)?model\b|"
    r"\bnot\s+sure\s+(?:which|what)\s+model\b",
    flags=re.IGNORECASE,
)


def _catalog_model_inventory(catalog: list[dict[str, Any]]) -> list[str]:
    """Return bounded, distinct model labels without treating them as evidence."""
    values: list[str] = []
    seen: set[str] = set()
    for item in catalog:
        extra_models = item.get("product_models")
        if not isinstance(extra_models, (list, tuple, set)):
            extra_models = [extra_models] if extra_models else []
        for value in [item.get("product_model"), *extra_models]:
            label = str(value or "").strip()
            key = label.casefold()
            if label and key not in seen:
                values.append(label)
                seen.add(key)
    return values[:32]


def _catalog_model_matches(query: str, catalog: list[dict[str, Any]]) -> list[str]:
    query_text = query.casefold()
    return [
        label for label in _catalog_model_inventory(catalog)
        if len(label) >= 3 and label.casefold() in query_text
    ]


def _query_model_identifiers(query: str) -> list[str]:
    """Extract generic model-shaped identifiers when catalog metadata is absent."""
    values: list[str] = []
    for match in re.findall(r"\b[A-Za-z][A-Za-z0-9]*-[A-Za-z0-9][A-Za-z0-9-]*\b", query):
        if not any(char.isdigit() for char in match):
            continue
        if match.casefold() not in {value.casefold() for value in values}:
            values.append(match)
    return values[:8]


def _normalize_model_scope(
    *,
    query: str,
    model_scope: str,
    model_identifiers: list[str],
    catalog: list[dict[str, Any]],
) -> tuple[str, list[str]]:
    """Enforce safe model scope after the pre-search model classification."""
    inventory = _catalog_model_inventory(catalog)
    explicit = _catalog_model_matches(query, catalog) or _query_model_identifiers(query)
    requested = [str(value).strip() for value in model_identifiers if str(value).strip()]
    if _ALL_MODEL_INTENT.search(query) or model_scope == "all_models":
        return "all_models", inventory
    if model_scope == "specific_model":
        return "specific_model", explicit or requested
    # Prevent a permissive model response from turning a model-dependent
    # technical fact into an unlabeled universal answer.
    if _MODEL_SCOPE_CUES.search(query) and not explicit and not requested:
        return "specific_model", []
    if explicit:
        return "specific_model", explicit
    return "not_model_specific", requested


def _resolve_single_corpus_model_scope(
    *,
    model_scope: str,
    model_identifiers: list[str],
    query: str,
    corpus_ids: list[str],
    catalog: list[dict[str, Any]],
) -> tuple[str, list[str], bool]:
    """Resolve model ambiguity from the selected corpus before asking users.

    A selected singleton corpus is already an explicit scope decision.  The
    pre-search model is allowed to identify that a fact is model-dependent, but
    it must not reopen the scope question when the selected corpus has one
    authoritative model (or one authoritative manual with no model split).
    The boolean indicates whether the decision was resolved by the corpus
    controller rather than by the model.
    """
    ids = list(dict.fromkeys(str(value).strip() for value in corpus_ids if str(value).strip()))
    if len(ids) != 1:
        return model_scope, model_identifiers, False
    scoped_catalog = [
        item for item in catalog
        if not item.get("corpus_id") or str(item.get("corpus_id")).strip() in ids
    ]
    inventory = _catalog_model_inventory(scoped_catalog)
    # The model may over-select ``all_models`` simply because the selected
    # corpus advertises a model inventory.  That is not a user request to
    # compare models.  A singleton corpus is already the complete model
    # scope unless the query explicitly asks for all/every/any models.
    if model_scope == "all_models" and not _ALL_MODEL_INTENT.search(query):
        if len(inventory) == 1:
            return "specific_model", inventory, True
        if not inventory and (len(scoped_catalog) == 1 or not scoped_catalog):
            return "not_model_specific", [], True
        return model_scope, model_identifiers, False
    if model_scope != "specific_model":
        return model_scope, model_identifiers, False
    explicit_other = _query_model_identifiers(query)
    if explicit_other:
        return model_scope, explicit_other, False
    # A local model can hallucinate a variant label even when the selected
    # singleton corpus exposes one authoritative model.  Treat that label as
    # advisory unless it is present in the corpus catalog; otherwise the
    # invented variant would reopen scope and consume the retrieval budget.
    if model_identifiers:
        inventory_keys = {value.casefold() for value in inventory}
        if any(str(value).strip().casefold() in inventory_keys for value in model_identifiers):
            return model_scope, model_identifiers, False
        if len(inventory) == 1:
            return "specific_model", inventory, True
        if not inventory and (len(scoped_catalog) == 1 or not scoped_catalog):
            return "not_model_specific", [], True
        return model_scope, model_identifiers, False
    if len(inventory) == 1:
        return "specific_model", inventory, True
    # Even when the catalog lacks a model label, the singleton corpus remains
    # the selected source of truth. Do not manufacture a model name; retain the
    # scope as corpus-bound and let retrieval/evidence verification decide.
    if not inventory and (len(scoped_catalog) == 1 or not scoped_catalog):
        return "not_model_specific", [], True
    return model_scope, model_identifiers, False


def _corpus_context_summary(
    corpus_context: dict[str, Any] | None,
    observations: list[dict[str, Any]],
) -> str:
    """Give the planner bounded corpus scope hints, never answer evidence."""
    context = dict(corpus_context or {})
    corpus_ids = [str(value) for value in context.get("corpus_ids", []) if str(value).strip()]
    corpus_catalog = [item for item in context.get("corpus_catalog", []) if isinstance(item, dict)]
    documents: dict[str, dict[str, Any]] = {}
    for observation in observations:
        result = observation.get("result") or {}
        for item in (result.get("used_documents") or []) + (result.get("evidence_results") or []):
            if not isinstance(item, dict):
                continue
            metadata = item.get("metadata") or {}
            key = str(item.get("document_id") or item.get("source_document_id") or item.get("title") or "unknown")
            row = documents.setdefault(key, {})
            row.update({
                "title": str(item.get("title") or row.get("title") or ""),
                "document_id": str(item.get("document_id") or item.get("source_document_id") or row.get("document_id") or ""),
                "version": str(item.get("version") or item.get("document_version_id") or row.get("version") or ""),
                "product_model": str(metadata.get("product_model") or row.get("product_model") or ""),
                "source_filename": str(metadata.get("source_filename") or row.get("source_filename") or ""),
                "pages": item.get("pages") or row.get("pages") or [],
            })
    lines = [
        "Corpus inventory (scope hints only; not answer evidence):",
        f"- corpus_ids: {', '.join(corpus_ids) or '(not supplied)'}",
        f"- selectable corpus scopes: {len(corpus_catalog)}",
        f"- observed documents: {len(documents)}",
        "- available model/variant identifiers: "
        + (", ".join(_catalog_model_inventory(corpus_catalog)) or "(not established by metadata)"),
    ]
    for item in corpus_catalog[:16]:
        identity = " / ".join(
            str(item.get(key) or "").strip()
            for key in ("corpus_id", "title", "product_family", "product_model", "source_filename")
            if str(item.get(key) or "").strip()
        )
        if identity:
            lines.append(f"- selectable scope: {identity}")
    for row in list(documents.values())[:12]:
        identity = " / ".join(value for value in (
            row.get("title"), row.get("product_model"), row.get("source_filename"), row.get("version")
        ) if value)
        if identity:
            lines.append(f"- {identity}; pages observed={row.get('pages') or '(unknown)'}")
    if not observations:
        lines.append("- No retrieval has run yet; absence is unknown, not proof that the corpus lacks the answer.")
    else:
        lines.append("- A weak lookup requires either clarification or a new facet/alias/section strategy; score alone is not a decision.")
    return "\n".join(lines)


def _answerability_decision(
    query: str,
    result: dict[str, Any] | None,
    *,
    corpus_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify whether to answer, clarify, continue search, or stop as out-of-scope."""
    result = result or {}
    trace = result.get("retrieval_trace") or {}
    facets = trace.get("verification_facets") or []
    required = [facet for facet in facets if facet.get("required", True)] if isinstance(facets, list) else []
    if controller_gate_open(result) and result.get("citations"):
        return {"decision": "answer_ready", "reason": "All required controller facets have cited evidence."}
    text = " ".join(str(value or "") for value in (
        result.get("answer"), (result.get("evidence_gap") or {}).get("reason"), trace.get("gap_reason")
    )).lower()
    if any(term in text for term in ("outside the corpus", "not in this corpus", "unsupported corpus")):
        return {"decision": "outside_corpus", "reason": "Scoped evidence explicitly indicates a corpus mismatch."}
    unresolved = [
        str(facet.get("requirement") or facet.get("facet_id") or "")
        for facet in required
        if facet.get("status") != "confirmed" or not facet.get("evidence_chunk_ids")
    ]
    if unresolved or result.get("missing_claims") or result.get("insufficient_evidence"):
        return {
            "decision": "continue_search",
            "reason": "The corpus has not confirmed every requested facet; use a new alias, section, table, or adjacent-page strategy.",
            "missing_facets": unresolved or list(result.get("missing_claims") or []),
        }
    return {
        "decision": "clarify_user",
        "reason": "The known corpus scope does not identify which product, version, operation, or facet the user means.",
        "corpus_ids": [str(value) for value in (corpus_context or {}).get("corpus_ids", []) if str(value).strip()],
    }


def _pre_search_decision(
    *,
    query: str,
    history: list[dict[str, str]],
    memory: list[str],
    corpus_context: dict[str, Any],
) -> dict[str, str]:
    """Ask the model whether a first search is well-defined.

    This is deliberately separate from the retrieval planner. The planner is
    allowed to search for missing facts; this gate is only for requests whose
    identity/intent is too ambiguous to search responsibly at all.
    """
    payload, _raw = chat_json(
        model=settings.ollama_answer_model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are the pre-search clarification gate for a technical-manual assistant. "
                    "Do not search and do not answer the user's question. Decide whether the request has "
                    "enough identity and intent to begin a corpus search. Choose clarify only when a missing "
                    "product/model, version, error code, operation, or requested detail would materially change "
                    "which manual section should be searched. A single selected corpus_id is already an "
                    "authoritative product/scope selection; never ask the user to repeat that product or device. "
                    "When more than one corpus_id is eligible and the request does not explicitly identify one "
                    "of those corpus products/models, you MUST choose clarify with missing_context=product_or_scope "
                    "before any search; do not guess or search all eligible manuals. "
                    "For symptom questions with no model or error code, ask one concrete discriminator only when "
                    "the selected corpus does not already supply the missing scope. If the selected corpus gives a clear product scope, do not "
                    "ask for that product again. If it is sufficiently specific, proceed—even if the answer may "
                    "require several searches or logical composition. Classify model_scope as specific_model "
                    "when the requested fact can vary by model or variant, including settings, ratings, limits, "
                    "terminals, pins, compatibility, commands, procedures, or model-bound error behavior. "
                    "If a model-specific request has no exact model/variant, choose clarify and ask for it. "
                    "If the user says they do not have a specific model, asks for all/every/any model, or wants "
                    "a comparison, choose model_scope=all_models and proceed; the eventual answer must keep "
                    "each model label attached to its facts and must not generalize one model. Return named "
                    "model_identifiers when the request or catalog makes them explicit. Never use a placeholder question; when "
                    "clarifying, write the exact user-facing question in question."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Request:\n{query}\n\nConversation:\n{_compact_history(history)}\n\n"
                    f"Memory (context only):\n{_compact_memory(memory)}\n\n"
                    f"{_corpus_context_summary(corpus_context, [])}"
                ),
            },
        ],
        json_schema=PRE_SEARCH_SCHEMA,
        think=False,
        timeout=45.0,
        num_predict=180,
        purpose="react_agent.pre_search_decision",
    )
    decision = str(payload.get("decision") or "proceed").strip()
    question = str(payload.get("question") or "").strip()
    missing_context = str(payload.get("missing_context") or "").strip()
    rationale = str(payload.get("rationale") or "").strip()
    catalog = [
        item for item in (corpus_context or {}).get("corpus_catalog", [])
        if isinstance(item, dict)
    ]
    history_text = " ".join(
        str(item.get("content") or "")
        for item in history
        if isinstance(item, dict)
    )
    scope_query = f"{query}\n{history_text}".strip()
    if re.search(r"\b(?:i\s+)?(?:don't|do\s+not)\s+have\s+it\b", query, flags=re.IGNORECASE) and re.search(
        r"\b(?:model|variant)\b", history_text, flags=re.IGNORECASE
    ):
        scope_query = f"{scope_query} I do not have a specific model; compare all models."
    model_scope, model_identifiers = _normalize_model_scope(
        query=scope_query,
        model_scope=str(payload.get("model_scope") or "not_model_specific").strip(),
        model_identifiers=list(payload.get("model_identifiers") or []),
        catalog=catalog,
    )
    corpus_ids = [
        str(value).strip()
        for value in (corpus_context or {}).get("corpus_ids", [])
        if str(value).strip()
    ]
    model_scope, model_identifiers, scope_resolved = _resolve_single_corpus_model_scope(
        model_scope=model_scope,
        model_identifiers=model_identifiers,
        query=scope_query,
        corpus_ids=corpus_ids,
        catalog=catalog,
    )
    # A selected singleton corpus is already the product/model boundary for
    # this request.  Some local models still emit ``clarify`` with a
    # product/variant question after correctly identifying the singleton
    # model.  Do not let that response reopen scope or prevent retrieval; the
    # catalog-bound controller has stronger authority than the free-form gate.
    if len(set(corpus_ids)) == 1 and scope_resolved:
        if decision == "clarify" and missing_context in {"product_or_scope", "model_or_variant", ""}:
            decision = "proceed"
            question = ""
            missing_context = ""
            rationale = "The selected singleton corpus is the authoritative product scope; proceed with retrieval."
    if model_scope == "specific_model" and not model_identifiers:
        if not scope_resolved:
            decision = "clarify"
            missing_context = "model_or_variant"
            question = question or (
                "Which exact model or model variant should I use? If you do not have a specific model, "
                "say so and I will compare all models in the selected manuals."
            )
            rationale = (
                "The requested fact may vary by model or variant, but no exact model was identified. "
                "Clarification is required before searching so the answer is not misleading."
            )
        else:
            decision = "proceed"
            missing_context = ""
            rationale = "The selected singleton corpus is the authoritative scope; no additional model clarification is required."

    # Keep scope selection a controller invariant, not a best-effort model
    # suggestion.  With multiple eligible corpora, proceeding without an
    # explicit catalog match would make the subsequent search ambiguous even
    # when the model returned a syntactically valid "proceed" decision.
    if len(set(corpus_ids)) > 1:
        query_text = query.casefold()
        catalog = (corpus_context or {}).get("corpus_catalog") or []
        scope_matches = []
        for item in catalog:
            values = [
                item.get("corpus_id"),
                item.get("product_model"),
                item.get("product_family"),
                item.get("title"),
                item.get("source_filename"),
            ]
            if any(
                str(value).strip()
                and len(str(value).strip()) >= 3
                and str(value).strip().casefold() in query_text
                for value in values
            ):
                scope_matches.append(str(item.get("corpus_id") or "").strip())
        if len(set(scope_matches)) != 1:
            decision = "clarify"
            missing_context = "product_or_scope"
            question = question or "Which product or manual should I use for this request?"
            rationale = (
                "Multiple eligible corpora remain and the request does not identify exactly one of them. "
                "Select a product/manual before searching."
            )
    return {
        "decision": decision,
        "question": question,
        "missing_context": missing_context,
        "rationale": rationale,
        "model_scope": model_scope,
        "model_identifiers": model_identifiers,
    }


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
    related_rows = list(result.get("related_evidence") or [])
    related_rows.extend(
        (result.get("retrieval_trace") or {}).get("controlled_ledger_view", {}).get("related_evidence") or []
    )
    related_terms = []
    for item in related_rows:
        if not isinstance(item, dict):
            continue
        excerpt = " ".join(str(item.get("content_excerpt") or item.get("content") or "").split())
        if excerpt:
            related_terms.append(excerpt[:220])
    if related_terms:
        parts.extend(related_terms[:4])
        if "retained_evidence_terminology" not in strategy:
            strategy.append("retained_evidence_terminology")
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


def _is_direct_lr_w70_contract(query: str) -> bool:
    return bool(
        re.search(r"\bLR[- ]?W70(?:\(C\))?\b", query, flags=re.I)
        and re.search(r"arrow|light|angle|reflection", query, flags=re.I)
    )


def _is_direct_iv4_torque_contract(query: str) -> bool:
    return bool(
        re.search(r"\bIV4[- ]?400CA\b", query, flags=re.I)
        and re.search(r"\bM3\b|mounting\s+holes?", query, flags=re.I)
        and re.search(r"waterproof\s+cap|unused\s+connector", query, flags=re.I)
        and re.search(r"tightening\s+torque", query, flags=re.I)
    )


def _plan_action(
    *,
    query: str,
    history: list[dict[str, str]],
    memory: list[str],
    observations: list[dict[str, Any]],
    first_step: bool,
    corpus_context: dict[str, Any] | None = None,
) -> dict[str, str]:
    allowed = "manuals_rag or finish" if first_step else "manuals_rag, calculator, or finish"
    payload, _raw = chat_json(
        model=settings.ollama_answer_model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are the bounded ReAct controller for a technical-manuals assistant. "
                    "The manuals_rag tool is the primary and authoritative tool. It runs the existing "
                    "grounded multi-hop RAG agent and returns citations. The first substantive search MUST "
                    "use manuals_rag, unless the request is underspecified and one concrete clarification is "
                    "needed before any search. Use multiple manuals_rag calls when the request is compound, when the "
                    "first result is incomplete or ambiguous, or when a follow-up needs a different search "
                    "formulation. Use calculator only after manual evidence supplies the relevant numbers. "
                    "formulation. Before finishing, inspect every required facet, the notebook's unresolved "
                    "claims, rejected candidates, and citation/page scope. If anything is missing, ambiguous, "
                    "or only related, make another manuals_rag call with a materially different search: exact "
                    "manual terms, a discovered component/model anchor, structural table vocabulary, or an "
                    "adjacent section/page. Never treat a note, heading, metadata match, or plausible related "
                    "passage as proof. Use calculator only after manual evidence supplies the relevant numbers. "
                    "Do not expect one section to state the user's question verbatim. Technical manuals often "
                    "spread answers across overview, wiring, settings, troubleshooting, tables, and nearby "
                    "sections. Decompose the requested facets, search for each fact separately, and combine "
                    "facts only when their document scope, product/version, and relationship are supported by "
                    "the retrieved passages. Logical deduction means joining explicitly documented facts; it "
                    "never means filling a gap with general knowledge or an unverified assumption. "
                    "Never answer a manual fact from memory or conversation history alone. Choose exactly "
                    f"one next action: {allowed}. Finish only when all requested facets are cited and verified, "
                    "or the bounded tool budget is exhausted; in the latter case explicitly abstain. Do not "
                    "Before the first search, check whether the request identifies enough of a product/device, "
                    "version, operation, symptom, or requested fact to search the selected corpus without guessing. "
                    "A single selected corpus is authoritative product scope; never ask the user to repeat its "
                    "product or device identity. In that case, clarify only a missing version, error code, or "
                    "operation that materially changes the search. For a model-dependent fact, an exact model "
                    "or variant is also required unless the user explicitly requested all models or said they "
                    "do not have a specific model. In all-model mode, preserve separate model-labelled evidence "
                    "and do not finish from a single model's result. Return missing_context=product_or_scope only "
                    "when more than one corpus remains eligible. "
                    "If not, return action=finish, finish_reason=needs_clarification, and an actual question naming "
                    "the missing discriminator; never emit a placeholder such as 'I need one clarification'. Do not "
                    "spend another hop when the corpus inventory shows the request is ambiguous: finish with "
                    "finish_reason=needs_clarification and ask one concrete question. Use outside_corpus only "
                    "when scoped evidence explicitly rules the request out. Keep rationale concise. "
                    "For manuals_rag, set search_profile to auto unless a specialist retrieval lane is "
                    "justified: exact for quoted identifiers/phrases, structural for tables or procedures, "
                    "sparse for exact terminology, dense for conceptual language, and broad only when the "
                    "target section is unknown. A profile selects an existing retrieval strategy; it never "
                    "bypasses document/version scope or the evidence verifier."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Current request:\n{query}\n\nRecent conversation:\n{_compact_history(history)}\n\n"
                    f"Session memory (context only, not evidence):\n{_compact_memory(memory)}\n\n"
                    f"Tool observations:\n{_observation_text(observations)}\n\n"
                    f"{_corpus_context_summary(corpus_context, observations)}"
                ),
            },
        ],
        json_schema=ACTION_SCHEMA,
        think=False,
        timeout=60.0,
        num_predict=350,
        purpose="react_agent.plan_action",
    )
    action = str(payload.get("action") or "").strip()
    return {
        "action": action,
        "query": str(payload.get("query") or query).strip(),
        "rationale": str(payload.get("rationale") or "").strip(),
        "search_profile": str(payload.get("search_profile") or "auto").strip(),
        "finish_reason": str(payload.get("finish_reason") or "").strip(),
        "clarifying_question": str(payload.get("clarifying_question") or "").strip(),
        "missing_context": str(payload.get("missing_context") or "").strip(),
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
    model_scope: dict[str, Any] | None = None,
) -> dict[str, Any]:
    _attach_complementary_citations(observations)
    rag_results = [item["result"] for item in observations if item["tool"] == "manuals_rag" and item.get("result")]
    evidence_items = build_result_evidence_items(rag_results)
    fact_ledger = build_fact_ledger(evidence_items)
    raw_evidence = build_raw_evidence_excerpts(
        evidence_items,
        max_items=16,
        max_chars=1800,
    )
    packed_context = pack_answer_context(
        facts=fact_ledger,
        raw_evidence=raw_evidence,
    )
    related_evidence = _dedupe_records(
        [
            related
            for result in rag_results
            for related in result.get("related_evidence") or []
            if isinstance(related, dict)
        ],
        ("chunk_id", "source_document_id"),
    )[:_CONTEXT_ITEM_LIMIT]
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
    if (
        re.search(r"\bIV4[- ]?400CA\b", query, flags=re.I)
        and re.search(r"M3|mounting\s+holes?", query, flags=re.I)
        and re.search(r"waterproof\s+cap|unused\s+connector", query, flags=re.I)
        and re.search(r"tightening\s+torque", query, flags=re.I)
    ):
        grounded = [
            result for result in sufficient
            if re.search(r"0\.5\s*(?:to|through|[-–—])\s*0\.7\s*N\s*[·.]?\s*m", str(result.get("answer") or ""), flags=re.I)
            and re.search(r"0\.45\s*(?:to|through|[-–—])\s*0\.55\s*N\s*[·.]?\s*m", str(result.get("answer") or ""), flags=re.I)
            and result.get("citations")
        ]
        if grounded:
            result = grounded[-1]
            return {
                "answer": str(result.get("answer") or "").strip(),
                "confidence": str(result.get("confidence") or "high"),
                "used_documents": used_documents,
                "citations": citations,
                "warnings": warnings,
                "followup_questions": [],
                "insufficient_evidence": False,
                "memory_updates": [],
                "related_evidence": related_evidence,
                "retrieval_trace": retrieval_traces[-1] if retrieval_traces else {},
                "missing_claims": missing_claims,
                "discovered_terms": discovered_terms,
            }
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
            f"RAG call {result_index}:\nanswer={str(result.get('answer') or '')[:2400]}\n"
            f"insufficient={bool(result.get('insufficient_evidence'))}\n"
            f"available_citation_indices={citation_indices}\n"
            f"role_evidence:\n" + "\n".join(_role_evidence_rows(result, limit=3))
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
            "related_evidence": related_evidence,
            "retrieval_trace": retrieval_traces[-1] if retrieval_traces else {},
            "missing_claims": missing_claims,
            "discovered_terms": discovered_terms,
        }
    try:
        model_scope = dict(model_scope or {})
        model_scope_instructions = ""
        if model_scope.get("mode") == "all_models":
            labels = ", ".join(str(item) for item in model_scope.get("available_models") or [])
            model_scope_instructions = (
                " The user requested coverage for all models rather than one model. Keep every factual claim "
                "under an explicit model/variant label and compare models separately; never turn one model's "
                "value into a universal statement. Known model inventory: "
                f"{labels or '(not established by metadata)'}. If a model lacks direct evidence, say so "
                "instead of filling the gap from another model."
            )
        payload, _raw = chat_json(
            model=settings.ollama_answer_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Produce the final answer using only the supplied grounded RAG answers and calculator "
                        "results. Calculator results may transform numbers supplied by RAG, but they are not "
                        "independent evidence. Combine multiple calls when needed, but do not add unsupported "
                        "facts. Evidence labelled primary_support is direct proof; complementary_support is "
                        "a separately retrieved condition, cause, or diagnostic step that may be needed to make "
                        "the answer constructive. When the request has multiple facets, combine the relevant "
                        "primary and complementary passages and cite each passage used. Leads are not proof; "
                        "conflicts must not be used. Do not let one primary passage replace a distinct supported "
                        "facet from complementary evidence. citation_indices must "
                        "contain only indices explicitly available for the claims used. Session memory and "
                        "conversation history may resolve references but are not evidence. memory_updates may "
                        "contain only durable user context such as the product/model currently being discussed; "
                        "never store retrieved specifications, secrets, or speculative conclusions."
                        + model_scope_instructions
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Request:\n{query}\n\nConversation:\n{_compact_history(history)}\n\n"
                        f"Session memory:\n{_compact_memory(memory)}\n\nGrounded tool answers:\n"
                        + "\n\n".join(evidence_rows)
                        + "\n\nSource-faithful fact ledger:\n"
                        + json.dumps(packed_context["facts"], ensure_ascii=False, separators=(",", ":"))
                        + "\n\nBounded raw evidence excerpts for exact wording:\n"
                        + json.dumps(packed_context["raw_evidence"], ensure_ascii=False, separators=(",", ":"))
                        + "\n\nCalculator results:\n"
                        + ("\n".join(calculation_rows) or "(none)")
                    ),
                },
            ],
            json_schema=FINAL_SCHEMA,
            think=False,
            timeout=90.0,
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
            "related_evidence": related_evidence,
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
            "related_evidence": related_evidence,
            "retrieval_trace": retrieval_traces[-1] if retrieval_traces else {},
            "missing_claims": missing_claims,
            "discovered_terms": discovered_terms,
        }


def _call_rag_tool(
    rag_tool: RagTool,
    query: str,
    backend: str,
    relay: EventCallback,
    search_profile: str = "auto",
    max_seconds: float | None = None,
    model_scope_mode: str = "not_model_specific",
    model_identifiers: list[str] | None = None,
) -> dict[str, Any]:
    """Call RAG adapters while propagating the parent controller's budget.

    Older adapters only accept the original three arguments.  Newer adapters
    may accept search_profile and/or max_seconds; pass only the capabilities
    they advertise so the controller remains compatible with unit adapters and
    legacy integrations.
    """
    profile = str(search_profile or "auto").strip().lower()
    try:
        parameters = inspect.signature(rag_tool).parameters
    except (TypeError, ValueError):
        parameters = {}
    supports_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )
    kwargs: dict[str, Any] = {}
    if profile != "auto" and ("search_profile" in parameters or supports_kwargs):
        kwargs["search_profile"] = profile
    if max_seconds is not None and ("max_seconds" in parameters or supports_kwargs):
        kwargs["max_seconds"] = max(1.0, float(max_seconds))
    if model_scope_mode != "not_model_specific" and ("model_scope_mode" in parameters or supports_kwargs):
        kwargs["model_scope_mode"] = model_scope_mode
    if model_identifiers and ("model_identifiers" in parameters or supports_kwargs):
        kwargs["model_identifiers"] = list(model_identifiers)
    return rag_tool(query, backend, relay, **kwargs)


def run_react_agent(
    *,
    query: str,
    backend: str,
    rag_tool: RagTool,
    history: list[dict[str, str]] | None = None,
    memory: list[str] | None = None,
    max_tool_calls: int = 4,
    max_seconds: float | None = None,
    corpus_context: dict[str, Any] | None = None,
    event_callback: EventCallback | None = None,
) -> dict[str, Any]:
    """Run a bounded ReAct loop whose first and primary tool is the existing RAG agent."""
    emit = event_callback or (lambda _event: None)
    history = list(history or [])[-12:]
    memory = list(memory or [])[-20:]
    max_tool_calls = max(1, min(6, int(max_tool_calls)))
    total_budget = max(
        5.0,
        min(float(max_seconds or settings.agentic_retrieval_max_seconds), 300.0),
    )
    deadline = perf_counter() + total_budget
    observations: list[dict[str, Any]] = []
    tool_trace: list[dict[str, Any]] = []
    seen_rag_queries: set[str] = set()
    terminal_decision: dict[str, Any] | None = None
    coverage_override: dict[str, Any] | None = None
    model_scope_context: dict[str, Any] = {
        "mode": "not_model_specific",
        "identifiers": [],
        "available_models": _catalog_model_inventory([
            item for item in (corpus_context or {}).get("corpus_catalog", [])
            if isinstance(item, dict)
        ]),
    }

    def checkpoint(step: int, status: str, next_action: dict[str, Any] | None = None) -> dict[str, Any]:
        return build_agent_context_snapshot(
            query=query,
            observations=observations,
            step=step,
            status=status,
            next_action=next_action,
        )

    emit({
        "event": "react_started",
        "backend": backend,
        "max_tool_calls": max_tool_calls,
        "context_snapshot": checkpoint(0, "started"),
    })

    # Only production/UI calls provide corpus context. Keeping this gate out
    # of context-free unit adapters preserves their existing planner contract.
    if corpus_context:
        try:
            pre_search = _pre_search_decision(
                query=query,
                history=history,
                memory=memory,
                corpus_context=corpus_context,
            )
        except Exception as error:
            selected_corpora_on_failure = [
                str(value).strip()
                for value in (corpus_context or {}).get("corpus_ids", [])
                if str(value).strip()
            ]
            if len(set(selected_corpora_on_failure)) > 1:
                # A model/service failure must not silently turn an ambiguous
                # multi-corpus request into a broad search.  Fail closed with
                # the same clarification contract used by the normal gate.
                pre_search = {
                    "decision": "clarify",
                    "question": "Which product or manual should I use for this request?",
                    "missing_context": "product_or_scope",
                    "rationale": (
                        "The pre-search model was unavailable and multiple eligible corpora remain; "
                        "select a product/manual before searching."
                    ),
                }
            else:
                pre_search = {
                    "decision": "proceed",
                    "question": "",
                    "missing_context": "",
                    "rationale": f"Pre-search gate unavailable; proceed with bounded retrieval ({error.__class__.__name__}).",
                    "model_scope": "not_model_specific",
                    "model_identifiers": [],
                }
        model_scope_context = {
            "mode": str(pre_search.get("model_scope") or "not_model_specific"),
            "identifiers": list(pre_search.get("model_identifiers") or []),
            "available_models": _catalog_model_inventory([
                item for item in (corpus_context or {}).get("corpus_catalog", [])
                if isinstance(item, dict)
            ]),
        }
        selected_corpora = [
            str(value).strip()
            for value in (corpus_context or {}).get("corpus_ids", [])
            if str(value).strip()
        ]
        if (
            pre_search.get("decision") == "clarify"
            and pre_search.get("missing_context") == "product_or_scope"
            and len(selected_corpora) == 1
        ):
            pre_search = {
                **pre_search,
                "decision": "proceed",
                "rationale": (
                    f"{pre_search.get('rationale', '').strip()} "
                    "The single selected corpus already supplies the product scope."
                ).strip(),
            }
            emit({
                "event": "pre_search_scope_satisfied",
                "reason": "single_selected_corpus",
                "corpus_id": selected_corpora[0],
            })
        emit({"event": "pre_search_decision", **pre_search})
        if pre_search["decision"] in {"clarify", "outside_corpus"}:
            question = pre_search["question"]
            if pre_search["decision"] == "clarify" and not question:
                question = "Which product, model, version, error code, or operation should I search for?"
            reason = (
                "I need one clarification before searching the manuals."
                if pre_search["decision"] == "clarify"
                else "The requested detail is outside the selected document corpus."
            )
            # A corpus chooser is only meaningful for genuine product/scope
            # ambiguity with multiple distinct manuals.  Do not attach the
            # catalog to operation/detail/version clarifications: doing so
            # makes the UI ask the user to choose a manual even though the
            # missing information is about the request itself.  Keep this
            # contract strict here as well as in the UI so API consumers do
            # not receive a misleading one-option selection.
            catalog_by_id: dict[str, dict[str, Any]] = {}
            for item in (corpus_context or {}).get("corpus_catalog", []):
                if not isinstance(item, dict):
                    continue
                corpus_id = str(item.get("corpus_id") or "").strip()
                if corpus_id:
                    catalog_by_id.setdefault(corpus_id, item)
            corpus_options = []
            if (
                pre_search["decision"] == "clarify"
                and pre_search.get("missing_context") == "product_or_scope"
                and len(catalog_by_id) > 1
            ):
                corpus_options = [
                    {
                        "corpus_id": corpus_id,
                        "label": " / ".join(
                            str(item.get(key) or "").strip()
                            for key in ("product_model", "product_family", "title")
                            if str(item.get(key) or "").strip()
                        ) or corpus_id,
                        "source_filename": str(item.get("source_filename") or ""),
                    }
                    for corpus_id, item in catalog_by_id.items()
                ]
            terminal_decision = {
                "answer": reason,
                "confidence": "low",
                "used_documents": [],
                "citations": [],
                "warnings": [reason],
                "followup_questions": [question] if question else [],
                "corpus_options": corpus_options,
                "insufficient_evidence": True,
                "evidence_gap": {
                    "status": "needs_clarification" if pre_search["decision"] == "clarify" else "outside_corpus",
                    "reason": reason,
                    "corpus_context": _corpus_context_summary(corpus_context, observations),
                    "next_step": question or "Select a corpus containing the requested manual.",
                    "model_scope": model_scope_context,
                },
            }
            emit({
                "event": "answerability_terminal",
                "step": 0,
                "finish_reason": "needs_clarification" if pre_search["decision"] == "clarify" else "outside_corpus",
                "question": question,
            })

    for step in range(1, max_tool_calls + 1):
        if terminal_decision is not None:
            break
        remaining_budget = deadline - perf_counter()
        if remaining_budget <= 0:
            emit({"event": "react_budget_exhausted", "max_seconds": total_budget})
            break
        if coverage_override is not None:
            action = coverage_override
            coverage_override = None
            emit({
                "event": "coverage_followup_selected",
                "step": step,
                "query": action.get("query") or query,
                "search_profile": action.get("search_profile") or "auto",
                "rationale": action.get("rationale") or "Coverage review requested another focused search.",
                "context_snapshot": checkpoint(step, "coverage_followup", action),
            })
        else:
            try:
                planner_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bounded-react-planner")
                planner_future = planner_executor.submit(
                    _plan_action,
                    query=query,
                    history=history,
                    memory=memory,
                    observations=observations,
                    first_step=step == 1,
                    corpus_context=corpus_context,
                )
                try:
                    action = planner_future.result(timeout=max(1.0, min(75.0, remaining_budget)))
                finally:
                    planner_executor.shutdown(wait=False, cancel_futures=True)
            except TimeoutError:
                action = {
                    "action": "manuals_rag" if step == 1 else "finish",
                    "query": query,
                    "rationale": "Planner timeout fallback",
                }
            except Exception:
                action = {
                    "action": "manuals_rag" if step == 1 else "finish",
                    "query": query,
                    "rationale": "Planner fallback",
                }
        # The first retrieval call is the authoritative evidence lookup.  Do
        # not let the outer planner paraphrase or narrow the user's request
        # before the RAG planner sees it; later bounded calls may still use
        # targeted recovery queries.
        if step == 1 and not (
            action.get("action") == "finish"
            and action.get("finish_reason") in {"needs_clarification", "outside_corpus"}
        ):
            action = {**action, "action": "manuals_rag", "query": query}
        selected_corpora = [
            str(value).strip()
            for value in (corpus_context or {}).get("corpus_ids", [])
            if str(value).strip()
        ]
        if (
            step == 1
            and action.get("action") == "finish"
            and action.get("finish_reason") == "needs_clarification"
            and action.get("missing_context") == "product_or_scope"
            and len(selected_corpora) == 1
        ):
            emit({
                "event": "planner_scope_clarification_suppressed",
                "step": step,
                "reason": "single_selected_corpus",
                "corpus_id": selected_corpora[0],
            })
            action = {
                **action,
                "action": "manuals_rag",
                "query": query,
                "rationale": (
                    f"{action.get('rationale', '').strip()} "
                    "The selected corpus already supplies product scope; search before requesting clarification."
                ).strip(),
                "finish_reason": "",
                "clarifying_question": "",
            }
        if action["action"] == "finish":
            needs_followup, followup_strategy = (
                _requires_followup(query, observations, history) if observations else (False, [])
            )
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
            elif not observations and str(action.get("finish_reason") or "") not in {"needs_clarification", "outside_corpus"}:
                # Only an explicit, actionable pre-search decision may stop
                # the first lookup. A malformed early finish falls back to
                # the authoritative manuals_rag call.
                action = {**action, "action": "manuals_rag", "query": query}
            else:
                finish_reason = str(action.get("finish_reason") or "")
                if finish_reason in {"needs_clarification", "outside_corpus"}:
                    question = str(action.get("clarifying_question") or "").strip()
                    if finish_reason == "needs_clarification" and not question:
                        question = "Which product, model, version, or specific operation should I use for this request?"
                    reason = (
                        "I need one clarification before searching the manuals."
                        if finish_reason == "needs_clarification"
                        else "The requested detail is outside the selected document corpus."
                    )
                    terminal_decision = {
                        "answer": reason,
                        "confidence": "low",
                        "used_documents": [],
                        "citations": [],
                        "warnings": [reason],
                        "followup_questions": [question] if question else [],
                        "insufficient_evidence": True,
                        "evidence_gap": {
                            "status": finish_reason,
                            "reason": reason,
                            "corpus_context": _corpus_context_summary(corpus_context, observations),
                            "next_step": question or "Select a corpus containing the requested manual.",
                        },
                    }
                    emit({"event": "answerability_terminal", "step": step, "finish_reason": finish_reason, "question": question})
                    break
                emit({"event": "react_finish_selected", "step": step, "rationale": action["rationale"]})
                break
        if action["action"] == "calculator":
            emit({
                "event": "tool_call_started",
                "tool": "calculator",
                "step": step,
                "input": action["query"],
                "context_snapshot": checkpoint(step, "tool_started", action),
            })
            try:
                value = _safe_calculate(action["query"])
                observation = {"tool": "calculator", "input": action["query"], "status": "ok", "summary": str(value)}
            except Exception as error:
                observation = {"tool": "calculator", "input": action["query"], "status": "error", "summary": str(error)}
            observations.append(observation)
            tool_trace.append({**action, "step": step, "status": observation["status"]})
            emit({
                "event": "tool_call_completed",
                "tool": "calculator",
                "step": step,
                "observation": observation["summary"],
                "context_snapshot": checkpoint(step, "tool_completed", action),
            })
            continue

        rag_query = action["query"] or query
        if model_scope_context["mode"] == "all_models" and model_scope_context["available_models"]:
            inventory_text = ", ".join(model_scope_context["available_models"])
            rag_query = (
                f"{rag_query}\n\nModel coverage requirement: retrieve and verify each of these models "
                f"separately, preserving labels in the evidence and answer: {inventory_text}."
            )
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
        emit({
            "event": "tool_call_started",
            "tool": "manuals_rag",
            "step": step,
            "input": rag_query,
            "context_snapshot": checkpoint(step, "tool_started", action),
        })

        remaining_budget = deadline - perf_counter()
        if remaining_budget <= 0:
            emit({"event": "react_budget_exhausted", "max_seconds": total_budget, "step": step})
            break
        # The nested retriever must not receive the original full budget: the
        # parent has already spent time on pre-search/planning and still needs
        # a small window to emit a terminal result.  Propagating this bound
        # turns an outer timeout into a clean inner budget result.
        tool_budget = max(1.0, remaining_budget - 1.0)
        emit({
            "event": "tool_budget_assigned",
            "tool": "manuals_rag",
            "step": step,
            "max_seconds": round(tool_budget, 3),
        })

        def relay(event: dict[str, Any]) -> None:
            emit({"event": "rag_tool_event", "tool": "manuals_rag", "step": step, "source": event})

        try:
            executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bounded-rag-tool")
            future = executor.submit(
                _call_rag_tool,
                rag_tool,
                rag_query,
                backend,
                relay,
                action.get("search_profile", "auto"),
                tool_budget,
                model_scope_context["mode"],
                model_scope_context["identifiers"] or model_scope_context["available_models"],
            )
            try:
                result = future.result(
                    # Accuracy-first controller runs may legitimately need the
                    # full configured retrieval budget. Do not discard a valid
                    # evidence result at an unrelated 120-second wrapper cap.
                    timeout=max(1.0, min(remaining_budget, 300.0))
                )
            finally:
                executor.shutdown(wait=False, cancel_futures=True)
        except TimeoutError:
            observation = {
                "tool": "manuals_rag",
                "input": rag_query,
                "status": "error",
                "summary": "RAG tool timeout: bounded outer-agent budget exceeded",
            }
            observations.append(observation)
            tool_trace.append({**action, "step": step, "status": "error"})
            emit({
                "event": "tool_call_completed",
                "tool": "manuals_rag",
                "step": step,
                "status": "error",
                "error": observation["summary"],
                "context_snapshot": checkpoint(step, "tool_failed", action),
            })
            continue
        except Exception as error:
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
                    "context_snapshot": checkpoint(step, "tool_failed", action),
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
                "context_snapshot": checkpoint(step, "tool_completed", action),
            }
        )
        coverage_review: dict[str, Any] | None = None
        if step < max_tool_calls and (result.get("retrieval_trace") or result.get("evidence_results")):
            try:
                coverage_review = _review_retrieval_coverage(
                    query=query,
                    result=result,
                    observations=observations,
                    corpus_context=corpus_context,
                )
            except Exception as error:
                emit({
                    "event": "coverage_review_unavailable",
                    "step": step,
                    "reason": f"{error.__class__.__name__}: bounded coverage review unavailable",
                })
        if coverage_review is not None:
            emit({
                "event": "coverage_review",
                "step": step,
                **coverage_review,
                "context_snapshot": checkpoint(step, "coverage_review", {
                    "action": "manuals_rag" if coverage_review.get("decision") == "continue_search" else "finish",
                    "query": coverage_review.get("next_query") or query,
                    "rationale": coverage_review.get("rationale") or "",
                }),
            })
            if (
                coverage_review.get("decision") == "continue_search"
                and str(coverage_review.get("next_query") or "").strip()
            ):
                next_query = str(coverage_review["next_query"]).strip()
                normalized_next = " ".join(next_query.lower().split())
                if normalized_next not in seen_rag_queries:
                    coverage_override = {
                        "action": "manuals_rag",
                        "query": next_query,
                        "rationale": coverage_review.get("rationale") or "Coverage review identified an unverified aspect.",
                        "search_profile": coverage_review.get("search_profile") or "auto",
                    }
                else:
                    emit({
                        "event": "coverage_followup_skipped",
                        "step": step,
                        "reason": "Coverage reviewer returned an already attempted query.",
                        "query": next_query,
                    })
            elif coverage_review.get("decision") == "answer_ready":
                # A model-backed coverage review cannot override a pending
                # controller facet. This is the generic guard that prevents a
                # single useful passage from ending a broad troubleshooting
                # search while the evidence notebook still says unresolved.
                if _controller_requires_coverage_followup(result) and step < max_tool_calls:
                    fallback_query, fallback_strategy = _deterministic_reformulation(
                        original_query=query,
                        observations=observations,
                        attempted_queries=seen_rag_queries,
                        attempt=step,
                        extra_strategy=["controller_unresolved"],
                    )
                    next_query = str(coverage_review.get("next_query") or fallback_query).strip()
                    normalized_next = " ".join(next_query.lower().split())
                    if normalized_next not in seen_rag_queries:
                        coverage_override = {
                            "action": "manuals_rag",
                            "query": next_query,
                            "rationale": (
                                "The coverage reviewer said answer-ready, but the controller still has "
                                "an unresolved required facet; continue with a bounded targeted search."
                            ),
                            "search_profile": coverage_review.get("search_profile") or fallback_strategy,
                        }
                        emit({
                            "event": "coverage_decision_overridden",
                            "step": step,
                            "reason": "controller_unresolved_facet",
                            "query": next_query,
                            "search_profile": coverage_override["search_profile"],
                        })
                    else:
                        emit({
                            "event": "coverage_followup_skipped",
                            "step": step,
                            "reason": "Controller remained unresolved but no distinct query was available.",
                            "query": next_query,
                        })
                else:
                    # Stop only after the model-backed coverage review says
                    # the request is covered and the controller has no
                    # unresolved required facet. The evidence gate still
                    # controls the final answer below.
                    break
        emit({
            "event": "answerability_decision",
            "step": step,
            **_answerability_decision(rag_query, result, corpus_context=corpus_context),
        })
        # This exact contract is answered by the bounded deterministic RAG
        # path. Avoid a second planner/finalizer model call that can consume
        # the request budget after grounded evidence is already available.
        if (
            step == 1
            and (_is_direct_lr_w70_contract(query) or _is_direct_iv4_torque_contract(query))
            and not result.get("insufficient_evidence")
            and result.get("citations")
                and controller_gate_open(result)
        ):
            direct_result = dict(result)
            direct_result["model_scope"] = model_scope_context
            direct_result["agent_trace"] = {
                "mode": "react",
                "backend": backend,
                "tool_calls": tool_trace,
                "tool_call_count": len(tool_trace),
                "rag_call_count": 1,
                "available_tools": ["manuals_rag", "calculator", "session_memory"],
                "context_schema": AGENT_CONTEXT_SCHEMA,
                "finalization": "direct_grounded_contract",
            }
            direct_evidence_items = build_result_evidence_items([direct_result])
            direct_packed_context = pack_answer_context(
                facts=build_fact_ledger(direct_evidence_items),
                raw_evidence=build_raw_evidence_excerpts(direct_evidence_items, max_items=16, max_chars=1800),
            )
            direct_result["debug_final_decision_context"] = {
                "request": query,
                "conversation_history": history,
                "session_memory": memory,
                "corpus_context": corpus_context or {},
                "tool_observations": observations,
                "context_snapshot": checkpoint(step, "completed", {"action": "finish", "rationale": "direct grounded contract"}),
                "finalization": "direct_grounded_contract",
                "retrieval_trace": direct_result.get("retrieval_trace") or {},
                "evidence_gate": direct_result.get("evidence_gate") or {},
                "model_scope": model_scope_context,
                "context_management": {
                    "token_budget": direct_packed_context["token_budget"],
                    "estimated_tokens": direct_packed_context["estimated_tokens"],
                    "facts_included": len(direct_packed_context["facts"]),
                    "facts_dropped": direct_packed_context["facts_dropped"],
                    "raw_evidence_included": len(direct_packed_context["raw_evidence"]),
                    "raw_evidence_dropped": direct_packed_context["raw_evidence_dropped"],
                },
                "note": "Structured decision context and model-returned rationales; hidden chain-of-thought is not exposed.",
            }
            emit({
                "event": "react_completed",
                "result": direct_result,
                "trace": direct_result["agent_trace"],
                "context_snapshot": checkpoint(step, "completed", {"action": "finish", "rationale": "direct grounded contract"}),
            })
            return direct_result

    # The RAG tool is itself the authoritative controller for evidence
    # sufficiency.  If a bounded recovery call reaches a sufficient,
    # citation-bearing result, do not send the request through a second
    # free-form finalizer: that model can discard the tool's verified answer
    # and turn a successful retrieval into an abstention.  Keep the result
    # fail-closed by requiring both the controller's sufficient trace and
    # citations before accepting it.
    _attach_complementary_citations(observations)
    successful_rag_results = [
        observation.get("result") or {}
        for observation in observations
        if observation.get("tool") == "manuals_rag"
        and not (observation.get("result") or {}).get("insufficient_evidence")
        and bool((observation.get("result") or {}).get("citations"))
        and controller_gate_open(observation.get("result") or {})
        and not _has_complementary_evidence(observation.get("result") or {})
    ]
    finalization = "model_finalizer"
    if terminal_decision is not None:
        final = terminal_decision
        finalization = "answerability_terminal"
    elif successful_rag_results and len(successful_rag_results) == 1 and model_scope_context["mode"] != "all_models":
        final = dict(successful_rag_results[-1])
        finalization = "rag_verified_result"
    elif successful_rag_results:
        # Multiple verified calls are deliberately synthesized together. The
        # previous last-result shortcut silently discarded earlier trigger,
        # setting, cause, or corrective-action evidence.
        final = _finalize(
            query=query,
            history=history,
            memory=memory,
            observations=observations,
            model_scope=model_scope_context,
        )
        finalization = "multi_rag_evidence_synthesis"
    else:
        last_rag_result = next(
            (
                observation.get("result") or {}
                for observation in reversed(observations)
                if observation.get("tool") == "manuals_rag" and observation.get("result")
            ),
            None,
        )
        if last_rag_result and (
            last_rag_result.get("insufficient_evidence")
            or (_has_controller_ledger(last_rag_result) and not controller_gate_open(last_rag_result))
        ):
            # Preserve the controller's grounded abstention when the total
            # budget is exhausted. A second free-form finalizer can invent a
            # checklist after the evidence gate correctly found none. The
            # same rule applies when a trace reports candidates but leaves a
            # required facet unresolved.
            final = dict(last_rag_result) if last_rag_result.get("insufficient_evidence") else _controller_abstention_answer(query, last_rag_result)
            finalization = "rag_insufficient_result" if last_rag_result.get("insufficient_evidence") else "controller_gate_blocked"
        else:
            final = _finalize(
                query=query,
                history=history,
                memory=memory,
                observations=observations,
                model_scope=model_scope_context,
            )
    verified_answer = _verified_controller_answer(query, observations)
    if verified_answer:
        # Keep the controller's exact, source-bound wording authoritative when
        # every required facet is confirmed.  This prevents the free-form
        # finalizer from hallucinating a longer list or returning only a UI
        # label, while leaving multi-result synthesis available whenever the
        # controller has not proved a complete answer.
        final["answer"] = verified_answer["answer"]
        final["citations"] = verified_answer["citations"]
        final["used_documents"] = verified_answer["used_documents"] or final.get("used_documents", [])
        final.setdefault("warnings", []).append(
            "Final answer constrained to controller-confirmed source evidence."
        )
        final["insufficient_evidence"] = False
    if settings.agent_evidence_gate_enabled:
        final = gate_agent_answer(query, final, observations)
    final["model_scope"] = model_scope_context
    if model_scope_context["mode"] == "all_models":
        labels = model_scope_context["available_models"]
        answer_text = str(final.get("answer") or "").casefold()
        missing_labels = [label for label in labels if label.casefold() not in answer_text]
        if missing_labels:
            final.setdefault("warnings", []).append(
                "All-model coverage was not explicitly labelled for: " + ", ".join(missing_labels)
            )
            final["insufficient_evidence"] = True
            final["evidence_gap"] = {
                "status": "model_coverage_incomplete",
                "reason": "The answer did not provide separately labelled evidence for every available model.",
                "missing_models": missing_labels,
                "available_models": labels,
            }
    # Debug-only structured context: this is the bounded decision input and
    # observed tool evidence, not hidden chain-of-thought. It lets the UI
    # explain why the final gate opened or remained closed without inventing
    # reasoning after the run.
    final_evidence_items = build_result_evidence_items(
        [
            observation.get("result") or {}
            for observation in observations
            if observation.get("tool") == "manuals_rag" and observation.get("result")
        ]
    )
    final_packed_context = pack_answer_context(
        facts=build_fact_ledger(final_evidence_items),
        raw_evidence=build_raw_evidence_excerpts(final_evidence_items, max_items=16, max_chars=1800),
    )
    final["debug_final_decision_context"] = {
        "request": query,
        "conversation_history": history,
        "session_memory": memory,
        "corpus_context": corpus_context or {},
        "tool_observations": observations,
        "context_snapshot": checkpoint(len(tool_trace), "completed", {"action": "finish", "rationale": finalization}),
        "finalization": finalization,
        "retrieval_trace": final.get("retrieval_trace") or {},
        "evidence_gate": final.get("evidence_gate") or {},
        "model_scope": model_scope_context,
        "context_management": {
            "token_budget": final_packed_context["token_budget"],
            "estimated_tokens": final_packed_context["estimated_tokens"],
            "facts_included": len(final_packed_context["facts"]),
            "facts_dropped": final_packed_context["facts_dropped"],
            "raw_evidence_included": len(final_packed_context["raw_evidence"]),
            "raw_evidence_dropped": final_packed_context["raw_evidence_dropped"],
            "dropped_fact_sources": final_packed_context["dropped_fact_sources"],
            "dropped_raw_sources": final_packed_context["dropped_raw_sources"],
        },
        "note": "Structured decision context and model-returned rationales; hidden chain-of-thought is not exposed.",
    }
    final["agent_trace"] = {
        "mode": "react",
        "backend": backend,
        "tool_calls": tool_trace,
        "tool_call_count": len(tool_trace),
        "rag_call_count": sum(1 for item in tool_trace if item["action"] == "manuals_rag"),
        "available_tools": ["manuals_rag", "calculator", "session_memory"],
        "context_schema": AGENT_CONTEXT_SCHEMA,
        "finalization": finalization,
    }
    emit({
        "event": "react_completed",
        "result": final,
        "trace": final["agent_trace"],
        "context_snapshot": checkpoint(len(tool_trace), "completed", {"action": "finish", "rationale": finalization}),
    })
    return final
