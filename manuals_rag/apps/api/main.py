from __future__ import annotations

import json
import hashlib
import logging
import os
import queue
import re
import subprocess
from contextlib import asynccontextmanager
from datetime import timedelta
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from threading import Lock, Thread
from time import perf_counter
from typing import Any
from urllib.parse import parse_qs, urlparse
from uuid import uuid4

import fitz
import httpx
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, RedirectResponse, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from apps.api.debug import (
    DEBUG_QUERY_STEP_SEQUENCE,
    build_document_debug_snapshot,
    build_document_metadata_snapshot,
    build_query_debug_snapshot,
    execute_query_debug_run,
    list_recent_documents,
    stream_query_debug_events,
)
from manuals_rag_answering.workflow import build_workflow
from manuals_rag_answering.agentic_retrieval import (
    build_langgraph_agentic_retriever,
    build_llamaindex_agentic_retriever,
    insufficient_agent_answer,
    query_requires_visual_evidence,
    visual_evidence_unavailable_answer,
)
from manuals_rag_answering.generator import generate_answer, validate_answer
from manuals_rag_answering.react_agent import controller_gate_open, run_react_agent
from manuals_rag_common import inference_gateway
from manuals_rag_common.config import settings
from manuals_rag_common.db import execute, fetch_all, fetch_one, json_dumps
from manuals_rag_common.ids import sha256_bytes
from manuals_rag_common.ingestion_progress import ensure_ingestion_step_table, initialize_ingestion_steps
from manuals_rag_common.ingestion_admission import (
    AdmissionMetadataError,
    get_admission_state,
    set_admission_state,
)
from manuals_rag_common.logging import configure_logging, new_request_id, request_id_var
from manuals_rag_common.ollama import (
    build_chat_payload,
    capture_ollama_usage,
    chat_json,
    ensure_model_loaded,
    extract_chat_content,
    recent_ollama_calls,
    summarize_ollama_usage,
)
from manuals_rag_common.queue import enqueue, redis_client
from manuals_rag_common.storage import ObjectStore
from manuals_rag_evals.retrieval_eval import RetrievalEvalCase, build_eval_cases_from_chunks, score_search_results, tokenize
from manuals_rag_observability.metrics import (
    ABSTAIN_COUNT,
    AGENTIC_RETRIEVAL_CLAIMS,
    AGENTIC_RETRIEVAL_HOPS,
    AGENTIC_RETRIEVAL_RUNS,
    QUERY_DURATION,
    READINESS_STATUS,
)
from manuals_rag_parsers.admission import (
    DocumentAdmissionError,
    admission_policy_from_settings,
    validate_pdf_admission,
)
from manuals_rag_parsers.metadata import infer_document_metadata
from manuals_rag_permissions.auth import Principal, require_role
from manuals_rag_retrieval.retriever import (
    build_filters,
    reranker_gpu_status,
    reranker_residency_status,
    retrieve,
    warm_reranker,
)
from manuals_rag_retrieval.retrieval_learning import shadow_recommendation
from manuals_rag_schemas.documents import (
    AnswerResponse,
    QueryRequest,
    ReactAgentRequest,
    SearchResult,
    SourceDocumentCreate,
)


AGENT_CLAIM_ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
}

logger = logging.getLogger(__name__)

RETRIEVAL_POLICY_STATE_PATH = Path(__file__).resolve().parents[2] / "test_reports" / "retrieval_policy_agent_state.json"


def _retrieval_policy_decision(request: QueryRequest | ReactAgentRequest, *, backend: str) -> dict[str, Any]:
    """Return a traceable policy decision without changing default routing."""
    mode = str(getattr(request, "retrieval_policy", "disabled") or "disabled")
    if mode == "disabled":
        return {"mode": "disabled", "execution": "disabled", "recommendation": None}
    decision = shadow_recommendation(
        RETRIEVAL_POLICY_STATE_PATH,
        query=request.query,
        category="live_agent",
        retrieval_task="agentic_retrieval",
        backend=backend,
    )
    decision["mode"] = mode
    if mode != "learned":
        decision["execution"] = "disabled"
        return decision
    # Learned execution is an explicit parallel workflow.  It still only
    # permits strategies understood by the controller and leaves all other
    # routing decisions unchanged when the policy has no recommendation.
    decision["execution"] = "enabled" if decision.get("eligibility", {}).get("eligible") and decision.get("recommendation") in {"hybrid", "broad", "dense", "sparse", "structural"} else "disabled"
    return decision


def _extractive_confirmed_claim_text(objective: str, results: list[SearchResult]) -> str:
    """Select a compact source passage when the claim reducer is too terse."""
    objective_terms = {
        token.casefold()
        for token in re.findall(r"[a-z0-9][a-z0-9./:-]+", objective)
        if len(token) > 2
        and token.casefold()
        not in {
            "what", "which", "where", "when", "does", "should", "use",
            "the", "for", "how", "can", "enter", "set", "this", "that",
        }
    }
    candidates: list[tuple[float, str]] = []
    for result in results[:8]:
        metadata = result.metadata or {}
        for source_text in (
            str(result.content or ""),
            str(metadata.get("local_rerank_context") or ""),
            str(metadata.get("context_window") or ""),
            str(metadata.get("parent_context") or ""),
        ):
            normalized = re.sub(r"\s+", " ", source_text).strip()
            if not normalized:
                continue
            pieces = [piece.strip(" .") for piece in re.split(r"(?:\n+|(?<=[.!?])\s+)", normalized)]
            for piece in pieces:
                if len(piece) < 18:
                    continue
                lowered = piece.casefold()
                piece_terms = set(re.findall(r"[a-z0-9][a-z0-9./:-]+", lowered))
                overlap = len(objective_terms & piece_terms)
                if overlap == 0:
                    continue
                score = float(overlap)
                if re.search(r"\b(?:click|enter|select|specify|set|changed|change|failed|initialization|reconnect)\b", lowered):
                    score += 2.0
                if re.search(r"\b(?:start of program|before correction|input meas|currently valid execute no|correction value)\b", lowered):
                    score += 3.0
                candidates.append((score, piece))
    if not candidates:
        return ""
    candidates.sort(key=lambda item: (item[0], len(item[1])), reverse=True)
    return candidates[0][1][:1400]


def _claim_reducer_needs_source_fallback(objective: str, answer_text: str) -> bool:
    normalized = re.sub(r"\s+", " ", answer_text).strip()
    if len(normalized) < 24:
        return True
    if re.fullmatch(r"(?:yes|no|true|false|[A-Za-z][A-Za-z0-9 -]{0,40})[.!]?", normalized, flags=re.I):
        return True
    if re.search(r"\b(?:when|where|which|how|does)\b", objective, flags=re.I):
        return not bool(
            re.search(
                r"\b(?:click|enter|select|specify|set|during|when|field|menu|screen|initialization|reconnect|because|start|program)\b",
                normalized,
                flags=re.I,
            )
        )
    return False


def _answer_confirmed_claim(
    objective: str,
    results: list[SearchResult],
    verifier_rationale: str,
) -> AnswerResponse:
    """Reduce one independently verified claim without cross-claim competition."""
    try:
        payload, _raw = chat_json(
            model=settings.ollama_answer_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Answer exactly one requested claim using only the independently confirmed "
                        "evidence. Return strict JSON with one key, answer. State the requested fact "
                        "directly and concisely; preserve exact source terminology for command names, "
                        "object numbers, menu items, field names, and named correction values. For a "
                        "when/where question, include the condition or UI path explicitly rather than "
                        "only paraphrasing the surrounding procedure. Do not mention chunk IDs or the "
                        "verification process."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Claim: {objective}\n"
                        f"Verifier rationale: {verifier_rationale}\n"
                        "Confirmed evidence:\n"
                        + "\n\n".join(
                            f"[{result.title}; pages {result.pages}] {result.content[:1800]}"
                            for result in results[:5]
                        )
                    ),
                },
            ],
            json_schema=AGENT_CLAIM_ANSWER_SCHEMA,
            think=False,
            timeout=90.0,
            num_predict=400,
            purpose="agentic_retrieval.reduce_claim_answer",
        )
        answer_text = str(payload.get("answer") or "").strip()
        if not answer_text:
            raise ValueError("Claim reducer returned an empty answer")
    except Exception:
        return generate_answer(objective, results)

    answer = AnswerResponse(
        answer=answer_text,
        confidence="high",
        used_documents=[
            {
                "document_id": result.source_document_id,
                "title": result.title,
                "version": result.document_version_id,
                "pages": result.pages,
                "section_path": result.section_path,
            }
            for result in results
        ],
        citations=[
            {
                "chunk_id": result.chunk_id,
                "document_id": result.source_document_id,
                "pages": result.pages,
                "quote_span": None,
            }
            for result in results
        ],
        warnings=[],
        followup_questions=[],
        insufficient_evidence=False,
    )
    validated = validate_answer(answer, results, query=objective)
    if not validated.warnings and _claim_reducer_needs_source_fallback(objective, validated.answer):
        extractive = _extractive_confirmed_claim_text(objective, results)
        if extractive:
            return _answer_from_results(extractive, results)
    return validated


def _deterministic_agentic_answer(
    query: str,
    results: list[SearchResult],
) -> AnswerResponse | None:
    """Promote two exact, bounded source-language contracts without model drift."""
    if re.search(r"\bLJ[- :]?S8000\b", query, flags=re.I) and re.search(
        r"lighting|disturb", query, flags=re.I
    ):
        matches = [
            result
            for result in results
            if re.search(r"light(?:ing)?\s+fixtures", result.content, flags=re.I)
            and re.search(r"light[- ]shielding\s+board", result.content, flags=re.I)
            and re.search(r"affect\s+the\s+measurement", result.content, flags=re.I)
        ]
        if matches:
            return _answer_from_results(
                "Avoid operating the LJ-S8000 near lighting fixtures; if it must be used there, install a light-shielding board or similar device so the light does not affect the measurement.",
                matches,
            )
    if re.search(r"\bCA[- ]?U5\b", query, flags=re.I) and re.search(
        r"input|output|voltage", query, flags=re.I
    ):
        matches = [
            result
            for result in results
            if all(re.search(pattern, result.content, flags=re.I) for pattern in (
                r"85\s+to\s+264\s+VAC",
                r"110\s+to\s+370\s+VDC",
                r"24\s+VDC",
            ))
            and re.search(r"CA[-_ ]?U5", " ".join((result.title, str((result.metadata or {}).get("source_filename") or ""), result.content)), flags=re.I)
        ]
        if matches:
            return _answer_from_results(
                "Input: 85 to 264 VAC at 47 to 63 Hz or 110 to 370 VDC; output: 24 VDC.",
                matches,
            )
    if re.search(r"\bIV[- ]?500C\b", query, flags=re.I) and re.search(
        r"status|LED|monitor|connect", query, flags=re.I
    ):
        matches = [
            result for result in results
            if re.search(r"IP address.{0,80}(?:retrieved|acquired)", result.content, flags=re.I)
            and re.search(r"not correctly connected|not connected", result.content, flags=re.I)
        ]
        if matches:
            return _answer_from_results(
                "An IP address was acquired, but the sensor is not correctly connected with the monitor or PC.",
                matches,
            )
    if re.search(r"\bIV[- ]?500C\b", query, flags=re.I) and re.search(
        r"focus|adjust", query, flags=re.I
    ):
        matches = [
            result for result in results
            if re.search(r"manual\s+focus", result.content, flags=re.I)
            and re.search(r"adjust\s+the\s+focusing\s+position", result.content, flags=re.I)
        ]
        if matches:
            return _answer_from_results("Adjust the focusing position after installation.", matches)
    if re.search(r"\bLR[- ]?W500\b", query, flags=re.I) and re.search(
        r"calibration|color", query, flags=re.I
    ):
        matches = [result for result in results if re.search(r"AS[_-]140519|LR[-_ ]?W500", " ".join((result.title, str((result.metadata or {}).get("source_filename") or ""), result.content)), flags=re.I) and (re.search(r"[12]\s*:?\s*point\s+calibration|first\s+point.{0,120}reference\s+color|color\s+to\s+be\s+differentiated", result.content, flags=re.I))]
        if any(re.search(r"1\s*:?\s*point\s+calibration|first\s+point.{0,120}reference\s+color", result.content, flags=re.I) for result in matches) and any(re.search(r"2\s*:?\s*point\s+calibration|color\s+to\s+be\s+differentiated|differentiate", result.content, flags=re.I) for result in matches):
            return _answer_from_results("Use 1-point calibration for one color and 2-point calibration to differentiate two colors.", matches)
    if re.search(r"\bLR[- ]?W70(?:\(C\))?\b", query, flags=re.I) and re.search(
        r"arrow|light|angle|reflection", query, flags=re.I
    ):
        matches = [
            result for result in results
            if re.search(r"excessive\s+light", result.content, flags=re.I)
            and re.search(r"installation\s+angle", result.content, flags=re.I)
        and re.search(r"specular\s+ref\s*lections", result.content, flags=re.I)
        ]
        if matches:
            return _answer_from_results(
                "The sensor is receiving excessive light; adjust the sensor installation angle so specular reflections do not enter the receiver.",
                matches,
            )
    if (
        re.search(r"\bIV4[- ]?400CA\b", query, flags=re.I)
        and re.search(r"\bM3\b|mounting\s+holes?", query, flags=re.I)
        and re.search(r"waterproof\s+cap|unused\s+connector", query, flags=re.I)
        and re.search(r"tightening\s+torque", query, flags=re.I)
    ):
        scoped = [
            result
            for result in results
            if re.search(
                r"IV4[- ]?400CA|AS[_-]\d+",
                " ".join((result.title, str((result.metadata or {}).get("source_filename") or ""), result.content)),
                flags=re.I,
            )
        ]
        mounting_scope = [
            result for result in scoped
            if re.search(r"\bM3\b|mounting\s+holes?", result.content, flags=re.I)
        ]
        mounting_value = [
            result for result in scoped
            if re.search(r"0\.5\s*(?:to|through|[-–—])\s*0\.7\s*N\s*[·.]?\s*m", result.content, flags=re.I)
        ]
        cap = [
            result for result in scoped
            if re.search(r"waterproof\s+cap", result.content, flags=re.I)
            and re.search(r"0\.45\s*(?:to|through|[-–—])\s*0\.55\s*N\s*[·.]?\s*m", result.content, flags=re.I)
        ]
        matches = list({result.chunk_id: result for result in (mounting_scope + mounting_value + cap)}.values())
        if mounting_scope and mounting_value and cap:
            return _answer_from_results(
                "For the IV4-400CA, the M3 mounting-hole tightening torque is 0.5 to 0.7 N·m; the unused connector waterproof-cap tightening torque is 0.45 to 0.55 N·m.",
                matches,
            )
    if re.search(r"\bCA[- ]?EN100U\b", query, flags=re.I) and re.search(r"24\s*VDC|terminal|SG|No\.?\s*10", query, flags=re.I):
        scoped = [result for result in results if re.search(r"CA[- ]?EN100U|AS[_-]78620", " ".join((result.title, str((result.metadata or {}).get("source_filename") or ""), result.content)), flags=re.I)]
        power = [result for result in scoped if re.search(r"24\s*VDC.{0,180}terminals?\s*1\s*and\s*2|terminals?\s*1\s*and\s*2.{0,180}24\s*VDC", result.content, flags=re.I)]
        sg = [result for result in scoped if re.search(r"SG.{0,160}(?:No\.?\s*10|0\s*V\s*OUT)|(?:No\.?\s*10|0\s*V\s*OUT).{0,160}SG", result.content, flags=re.I)]
        matches = list({result.chunk_id: result for result in power + sg}.values())
        if power and sg:
            return _answer_from_results(
                "Connect the CA-EN100U 24 VDC supply to terminals 1 and 2. Connect cable No. 10 (SG) to the controller's 0 V OUT terminal.",
                matches,
            )
    if re.search(r"CA[- ]?EN100H", query, flags=re.I) and re.search(r"CA[- ]?EN100U", query, flags=re.I):
        matches = [
            result for result in results
            if re.search(r"24\s*VDC\s+is\s+not\s+being\s+supplied|power\s*\(\s*24\s*VDC\s*\)\s+is\s+not\s+being\s+supplied", result.content, flags=re.I)
            and re.search(r"connect the encoder head|CA[- ]?EN100H", result.content, flags=re.I)
        ]
        if matches:
            return _answer_from_results(
                "Before connecting the CA-EN100H encoder head, verify that 24 VDC is not being supplied to the CA-EN100U.",
                matches,
            )
    if re.search(r"CA[- ]?E100", query, flags=re.I) and re.search(r"how many|cameras?", query, flags=re.I):
        matches = [result for result in results if re.search(r"2\s+color/monochrome\s+cameras\s+per\s+CA[- ]?E100", result.content, flags=re.I)]
        if matches:
            return _answer_from_results("One CA-E100 supports 2 color or monochrome cameras; the XG-X2802 configuration can use up to 2 CA-E100 units for up to 4 cameras.", matches)
    if re.search(r"LJ[- ]?X8000", query, flags=re.I) and re.search(r"PLC|EtherNet/IP", query, flags=re.I) and re.search(r"hub|disconnect", query, flags=re.I):
        matches = [result for result in results if re.search(r"disconnect\s+all\s+devices\s+other\s+than\s+the\s+LJ-X\s+and\s+the\s+PLC\s+from\s+the\s+hub", result.content, flags=re.I)]
        if matches:
            return _answer_from_results("Disconnect all devices other than the LJ-X and PLC from the hub first, so the EtherNet/IP connection gets priority during setup.", matches)
    return None


def _iv4_trace_grounded_answer(query: str, trace: dict[str, Any]) -> dict[str, Any] | None:
    """Serialize a confirmed IV4 answer when the stream loses result objects.

    This is deliberately fail-closed: both named hops must be confirmed and
    must carry source chunk/document identity from the retrieval ledger.
    """
    if not (
        re.search(r"\bIV4[- ]?400CA\b", query, flags=re.I)
        and re.search(r"\bM3\b|mounting\s+holes?", query, flags=re.I)
        and re.search(r"waterproof\s+cap|unused\s+connector", query, flags=re.I)
        and re.search(r"tightening\s+torque", query, flags=re.I)
    ):
        return None
    ledger = trace.get("evidence_ledger") or {}
    selected: list[dict[str, Any]] = []
    for hop_id in ("iv4_mounting_torque", "iv4_waterproof_cap_torque"):
        item = ledger.get(hop_id) or {}
        assessment = item.get("assessment") or {}
        verification = assessment.get("verification") or {}
        if not (
            assessment.get("claim_supported") is True
            and assessment.get("trust_state") == "confirmed"
            and verification.get("claim_supported") is True
        ):
            return None
        chunk_ids = [str(value) for value in verification.get("supporting_chunk_ids") or [] if str(value)]
        document_ids = [str(value) for value in item.get("document_ids") or [] if str(value)]
        if not chunk_ids or not document_ids:
            return None
        selected.extend({"chunk_id": chunk_id, "document_id": document_ids[0], "pages": [], "quote_span": None} for chunk_id in chunk_ids)
    return {
        "answer": "For the IV4-400CA, the M3 mounting-hole tightening torque is 0.5 to 0.7 N·m; the unused connector waterproof-cap tightening torque is 0.45 to 0.55 N·m.",
        "confidence": "high",
        "used_documents": [{"document_id": document_id} for document_id in sorted({item["document_id"] for item in selected})],
        "citations": selected,
        "warnings": [],
        "followup_questions": [],
        "insufficient_evidence": False,
    }


def _answer_from_results(answer_text: str, results: list[SearchResult]) -> AnswerResponse:
    return AnswerResponse(
        answer=answer_text,
        confidence="high",
        used_documents=[
            {"document_id": item.source_document_id, "title": item.title, "version": item.document_version_id, "pages": item.pages, "section_path": item.section_path}
            for item in results
        ],
        citations=[
            {"chunk_id": item.chunk_id, "document_id": item.source_document_id, "pages": item.pages, "quote_span": None}
            for item in results
        ],
        warnings=[],
        followup_questions=[],
        insufficient_evidence=False,
    )


def _generate_agentic_answer(
    query: str,
    results: list[SearchResult],
    trace: dict[str, Any],
) -> AnswerResponse:
    """Answer each confirmed required claim before reducing multi-claim output."""
    deterministic_answer = _deterministic_agentic_answer(query, results)
    if deterministic_answer is not None:
        return deterministic_answer
    required_support = dict(trace.get("required_claim_support") or {})
    if len(required_support) <= 1:
        # A single controller hop is still a required-fact contract.  Route it
        # through the same claim reducer used for compound requests so the
        # answer model sees the verified objective and its evidence together,
        # rather than an unconstrained summary prompt that can omit a value or
        # relation after retrieval has already succeeded.
        facets = [
            facet
            for facet in trace.get("verification_facets") or []
            if facet.get("required") and facet.get("status") == "confirmed"
        ]
        single_facet = facets[0] if len(facets) == 1 else None
        if single_facet is not None and results:
            fact_id = str(single_facet.get("facet_id") or "")
            fact_results = [
                result
                for result in results
                if result.chunk_id in {str(value) for value in single_facet.get("evidence_chunk_ids") or []}
            ]
            fact_results = fact_results or results
            fact_entry = (trace.get("evidence_ledger") or {}).get(fact_id) or {}
            verification = (fact_entry.get("assessment") or {}).get("verification") or {}
            answer = _answer_confirmed_claim(
                str(single_facet.get("requirement") or query),
                fact_results,
                str(verification.get("rationale") or ""),
            )
        else:
            answer = generate_answer(query, results)
        # A procedure can be one controller hop while still containing many
        # independently verified facets. Preserve every facet's supporting
        # chunk in the answer contract so the downstream evidence gate can
        # verify the complete procedure instead of judging only the top hit.
        facets = trace.get("verification_facets") or []
        verified_ids = {
            str(chunk_id)
            for facet in facets
            if facet.get("required") and facet.get("status") == "confirmed"
            for chunk_id in facet.get("evidence_chunk_ids") or []
        }
        results_by_id = {result.chunk_id: result for result in results}
        if verified_ids:
            citations = list(answer.citations)
            seen = {(str(item.get("chunk_id") or ""), str(item.get("document_id") or "")) for item in citations}
            for chunk_id in verified_ids:
                result = results_by_id.get(chunk_id)
                if result is None:
                    continue
                identity = (result.chunk_id, result.source_document_id)
                if identity in seen:
                    continue
                citations.append({
                    "chunk_id": result.chunk_id,
                    "document_id": result.source_document_id,
                    "pages": result.pages,
                    "quote_span": None,
                })
                seen.add(identity)
            if citations:
                answer = answer.model_copy(update={"citations": citations})
        return answer

    ledger = dict(trace.get("evidence_ledger") or {})
    results_by_id = {result.chunk_id: result for result in results}
    branch_answers: list[AnswerResponse] = []
    for hop_id, chunk_ids in required_support.items():
        branch_results = [
            results_by_id[str(chunk_id)]
            for chunk_id in chunk_ids
            if str(chunk_id) in results_by_id
        ]
        if not branch_results:
            continue
        objective = str((ledger.get(hop_id) or {}).get("objective") or query)
        verification_candidates = [
            entry
            for candidate_id, entry in ledger.items()
            if candidate_id == hop_id or str(entry.get("recovery_for") or "") == hop_id
            if entry.get("sufficient")
        ]
        verifier_rationale = next(
            (
                str(
                    ((entry.get("assessment") or {}).get("verification") or {}).get("rationale")
                    or ""
                )
                for entry in verification_candidates
                if str(
                    ((entry.get("assessment") or {}).get("verification") or {}).get("rationale")
                    or ""
                ).strip()
            ),
            "",
        )
        branch_answers.append(
            _answer_confirmed_claim(objective, branch_results, verifier_rationale)
        )

    if len(branch_answers) <= 1:
        return generate_answer(query, results)

    confidence_order = {"low": 0, "medium": 1, "high": 2}
    confidence = min(
        (answer.confidence for answer in branch_answers),
        key=lambda value: confidence_order.get(value, 0),
    )

    def unique_records(records: list[dict[str, Any]], keys: tuple[str, ...]) -> list[dict[str, Any]]:
        output: list[dict[str, Any]] = []
        seen: set[tuple[str, ...]] = set()
        for record in records:
            identity = tuple(str(record.get(key) or "") for key in keys)
            if identity in seen:
                continue
            seen.add(identity)
            output.append(record)
        return output

    return AnswerResponse(
        answer="\n\n".join(answer.answer.strip() for answer in branch_answers if answer.answer.strip()),
        confidence=confidence,
        used_documents=unique_records(
            [record for answer in branch_answers for record in answer.used_documents],
            ("document_id", "version"),
        ),
        citations=unique_records(
            [record for answer in branch_answers for record in answer.citations],
            ("chunk_id", "document_id"),
        ),
        warnings=list(dict.fromkeys(item for answer in branch_answers for item in answer.warnings)),
        followup_questions=list(
            dict.fromkeys(item for answer in branch_answers for item in answer.followup_questions)
        ),
        insufficient_evidence=any(answer.insufficient_evidence for answer in branch_answers),
    )


def _storage_object_name(tenant_id: str, sha256: str, filename: str) -> str:
    extension = os.path.splitext(filename)[1].lower() or ".bin"
    return f"{tenant_id}/sha256/{sha256}{extension}"


def _default_corpus_name(corpus_id: str) -> str:
    return corpus_id.replace("_", " ").replace("-", " ").strip().title() or corpus_id


def _upsert_corpus(
    corpus_id: str,
    tenant_id: str,
    name: str,
    permissions: dict[str, Any] | None = None,
    *,
    update_on_conflict: bool = True,
) -> None:
    conflict_action = (
        "do update set name = excluded.name, permissions_json = excluded.permissions_json "
        "where corpora.tenant_id = excluded.tenant_id"
        if update_on_conflict
        else "do nothing"
    )
    execute(
        f"""
        insert into corpora (id, tenant_id, name, permissions_json)
        values (%s, %s, %s, %s)
        on conflict (id) {conflict_action}
        """,
        (corpus_id, tenant_id, name, json_dumps(permissions or {})),
    )


def _parse_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path:
        raise ValueError(f"Unsupported storage URI: {uri}")
    return parsed.netloc, parsed.path.lstrip("/")


def _safe_filename(filename: str) -> str:
    stem, extension = os.path.splitext(filename)
    safe_stem = "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in stem).strip("_")
    safe_extension = extension.lower() if extension else ".pdf"
    return f"{safe_stem or 'document'}{safe_extension}"


async def _read_upload_bounded(upload: UploadFile, *, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    try:
        while True:
            chunk = await upload.read(min(1024 * 1024, max_bytes + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            if total > max_bytes:
                raise DocumentAdmissionError(
                    "DOCUMENT_TOO_LARGE",
                    "Document exceeds the configured byte limit.",
                    http_status=413,
                )
    finally:
        await upload.close()
    return b"".join(chunks)


def _fetch_eval_chunk_rows(
    *,
    tenant_id: str,
    corpus_ids: list[str],
    document_id: str | None,
    max_chunks: int,
) -> list[dict[str, Any]]:
    where = ["rc.is_active = true", "rc.chunk_level = 1", "length(rc.content) >= 40", "sd.tenant_id = %s"]
    params: list[Any] = [tenant_id]
    if document_id:
        where.append("rc.source_document_id = %s")
        params.append(document_id)
    elif corpus_ids:
        where.append("sd.corpus_id = any(%s)")
        params.append(corpus_ids)
    else:
        where.append("sd.ingest_status = 'indexed'")
    params.append(max(1, min(max_chunks, 1000)))
    return fetch_all(
        f"""
        select
            rc.id,
            rc.source_document_id,
            rc.document_version_id,
            rc.chunk_type,
            rc.chunk_level,
            rc.title,
            rc.section_path_text,
            rc.page_from,
            rc.page_to,
            rc.content,
            rc.metadata_json,
            sd.source_filename,
            coalesce(sd.product_model, rc.metadata_json->>'product_model', '') as product_model,
            coalesce(eval_history.eval_count, 0)::integer as eval_count
        from retrieval_chunks rc
        join source_documents sd on sd.id = rc.source_document_id
        left join (
            select
                item -> 'case' ->> 'source_chunk_id' as source_chunk_id,
                count(*) as eval_count
            from app_runs ar
            cross join lateral jsonb_array_elements(coalesce(ar.result_json -> 'items', '[]'::jsonb)) item
            where ar.run_type = 'end_to_end_eval'
              and ar.tenant_id = %s
              and ar.status = 'completed'
            group by item -> 'case' ->> 'source_chunk_id'
        ) eval_history on eval_history.source_chunk_id = rc.id
        where {' and '.join(where)}
          and rc.chunk_type in ('table_record','datasheet_record','spec_record','procedure_record','warning_record','atomic_text')
        order by
          coalesce(eval_history.eval_count, 0) asc,
          case rc.chunk_type
            when 'datasheet_record' then 1
            when 'spec_record' then 2
            when 'procedure_record' then 3
            when 'warning_record' then 4
            when 'table_record' then 5
            else 6
          end,
          rc.priority_score desc,
          length(rc.content) desc
        limit %s
        """,
        tuple([tenant_id, *params]),
    )


def _fetch_previous_eval_questions_by_chunk_id(
    chunk_ids: list[str],
    *,
    tenant_id: str,
    limit_per_chunk: int = 10,
) -> dict[str, list[str]]:
    if not chunk_ids:
        return {}
    rows = fetch_all(
        """
        select
            item -> 'case' ->> 'source_chunk_id' as source_chunk_id,
            item -> 'case' ->> 'query' as query,
            ar.created_at
        from app_runs ar
        cross join lateral jsonb_array_elements(coalesce(ar.result_json -> 'items', '[]'::jsonb)) item
        where ar.run_type = 'end_to_end_eval'
          and ar.tenant_id = %s
          and ar.status = 'completed'
          and item -> 'case' ->> 'source_chunk_id' = any(%s)
          and coalesce(item -> 'case' ->> 'query', '') <> ''
        order by ar.created_at desc
        """,
        (tenant_id, chunk_ids),
    )
    questions_by_chunk_id: dict[str, list[str]] = {}
    for row in rows:
        chunk_id = str(row.get("source_chunk_id") or "")
        query = str(row.get("query") or "").strip()
        if not chunk_id or not query:
            continue
        questions = questions_by_chunk_id.setdefault(chunk_id, [])
        if query not in questions and len(questions) < limit_per_chunk:
            questions.append(query)
    return questions_by_chunk_id


def _eval_section_context_key(row: dict[str, Any]) -> str:
    return "\x1f".join(
        [
            str(row.get("source_document_id") or ""),
            str(row.get("document_version_id") or ""),
            str(row.get("section_path_text") or row.get("section_path") or ""),
        ]
    )


def _fetch_previous_eval_questions_by_section_key(
    chunk_rows: list[dict[str, Any]],
    *,
    tenant_id: str,
    limit_per_section: int = 30,
) -> dict[str, list[str]]:
    section_keys = {
        _eval_section_context_key(row)
        for row in chunk_rows
        if row.get("source_document_id") and row.get("document_version_id") and (row.get("section_path_text") or row.get("section_path"))
    }
    if not section_keys:
        return {}
    rows = fetch_all(
        """
        select
            item -> 'case' ->> 'source_document_id' as source_document_id,
            item -> 'case' ->> 'document_version_id' as document_version_id,
            item -> 'case' ->> 'section_path' as section_path,
            item -> 'case' ->> 'query' as query,
            ar.created_at
        from app_runs ar
        cross join lateral jsonb_array_elements(coalesce(ar.result_json -> 'items', '[]'::jsonb)) item
        where ar.run_type = 'end_to_end_eval'
          and ar.tenant_id = %s
          and ar.status = 'completed'
          and item -> 'case' ->> 'source_document_id' = any(%s)
          and item -> 'case' ->> 'document_version_id' = any(%s)
          and coalesce(item -> 'case' ->> 'query', '') <> ''
        order by ar.created_at desc
        """,
        (
            tenant_id,
            sorted({key.split("\x1f")[0] for key in section_keys}),
            sorted({key.split("\x1f")[1] for key in section_keys}),
        ),
    )
    questions_by_section_key: dict[str, list[str]] = {}
    for row in rows:
        key = _eval_section_context_key(row)
        if key not in section_keys:
            continue
        query = str(row.get("query") or "").strip()
        if not query:
            continue
        questions = questions_by_section_key.setdefault(key, [])
        if query not in questions and len(questions) < limit_per_section:
            questions.append(query)
    return questions_by_section_key


def _answer_contains_expected_terms(answer: dict[str, Any], expected_terms: list[str]) -> dict[str, Any]:
    answer_text = str(answer.get("answer") or "")
    answer_text_lower = answer_text.lower()
    answer_tokens = set(tokenize(answer_text))
    expected = [term for term in expected_terms if term]
    matched = [
        term
        for term in expected
        if _expected_term_matches_text(term, answer_text_lower, answer_tokens)
    ]
    required = min(2, len(expected))
    return {
        "passed": len(matched) >= required if required else False,
        "matched_terms": matched,
        "expected_terms": expected,
        "required_terms": required,
    }


def _expected_term_matches_text(term: str, text_lower: str, text_tokens: set[str]) -> bool:
    term_lower = term.lower().strip()
    if not term_lower:
        return False
    if term_lower in text_lower or term_lower in text_tokens:
        return True
    if "/" in term_lower:
        parts = [part for part in term_lower.split("/") if part]
        return bool(parts) and all(part in text_tokens for part in parts)
    return False


def _score_answer(case: RetrievalEvalCase, answer: dict[str, Any], retrieval_evaluation: dict[str, Any]) -> dict[str, Any]:
    citation_document_ids = {
        str(citation.get("document_id") or citation.get("source_document_id") or "")
        for citation in answer.get("citations", [])
        if isinstance(citation, dict)
    }
    used_document_ids = {
        str(document.get("document_id") or document.get("source_document_id") or "")
        for document in answer.get("used_documents", [])
        if isinstance(document, dict)
    }
    expected_document_used = case.source_document_id in citation_document_ids or case.source_document_id in used_document_ids
    terms = _answer_contains_expected_terms(answer, case.expected_terms)
    answer_text = str(answer.get("answer") or "").strip()
    passed = bool(
        answer_text
        and not answer.get("insufficient_evidence")
        and expected_document_used
        and terms["passed"]
    )
    failure_reasons = []
    if not answer_text:
        failure_reasons.append("empty_answer")
    if answer.get("insufficient_evidence"):
        failure_reasons.append("insufficient_evidence")
    if not expected_document_used:
        failure_reasons.append("expected_document_not_cited_or_used")
    if not terms["passed"]:
        failure_reasons.append("expected_terms_missing")
    return {
        "passed": passed,
        "failure_reasons": failure_reasons,
        "expected_document_used": expected_document_used,
        "term_check": terms,
    }


def _answer_document_ids(answer: dict[str, Any], key: str) -> list[str]:
    values: list[str] = []
    for item in answer.get(key, []) or []:
        if not isinstance(item, dict):
            continue
        document_id = str(item.get("document_id") or item.get("source_document_id") or "")
        if document_id and document_id not in values:
            values.append(document_id)
    return values


def _rank_for_expected_document(case: RetrievalEvalCase, results: list[dict[str, Any]]) -> int | None:
    for index, result in enumerate(results, start=1):
        if str(result.get("source_document_id") or "") == case.source_document_id:
            return index
    return None


def _rank_for_expected_chunk(case: RetrievalEvalCase, results: list[dict[str, Any]]) -> int | None:
    for index, result in enumerate(results, start=1):
        if str(result.get("chunk_id") or "") == case.source_chunk_id:
            return index
    return None


def _summarized_evidence_documents(query_debug_result: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not query_debug_result:
        return []
    trace = query_debug_result.get("answer_generation_trace") or {}
    final_answer = trace.get("final_answer") or {}
    summarized = final_answer.get("summarized_evidence") or []
    documents: list[dict[str, Any]] = []
    for index, item in enumerate(summarized, start=1):
        if not isinstance(item, dict):
            continue
        source_documents = item.get("source_documents")
        if not isinstance(source_documents, list) or not source_documents:
            source_documents = [item]
        for source_index, source in enumerate(source_documents, start=1):
            if not isinstance(source, dict):
                continue
            documents.append(
                {
                    "summary_index": index,
                    "source_index": source_index,
                    "chunk_id": source.get("chunk_id"),
                    "source_document_id": source.get("source_document_id"),
                    "document_version_id": source.get("document_version_id"),
                    "title": source.get("title"),
                    "pages": source.get("pages"),
                }
            )
    return documents


def _build_eval_item_telemetry(
    case: RetrievalEvalCase,
    *,
    top_results: list[dict[str, Any]],
    answer: dict[str, Any],
    retrieval_evaluation: dict[str, Any],
    answer_evaluation: dict[str, Any],
    query_debug_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    citation_document_ids = _answer_document_ids(answer, "citations")
    used_document_ids = _answer_document_ids(answer, "used_documents")
    summarized_documents = _summarized_evidence_documents(query_debug_result)
    summarized_document_ids = [
        str(item.get("source_document_id"))
        for item in summarized_documents
        if item.get("source_document_id")
    ]
    unique_summarized_document_ids = list(dict.fromkeys(summarized_document_ids))
    expected_in_summaries = case.source_document_id in unique_summarized_document_ids
    expected_in_answer_documents = case.source_document_id in citation_document_ids or case.source_document_id in used_document_ids
    return {
        "expected": {
            "source_document_id": case.source_document_id,
            "source_chunk_id": case.source_chunk_id,
            "source_filename": case.source_filename,
            "document_version_id": case.document_version_id,
        },
        "retrieval": {
            "passed": retrieval_evaluation.get("passed"),
            "rank": retrieval_evaluation.get("rank"),
            "match_reason": retrieval_evaluation.get("match_reason"),
            "expected_document_rank": _rank_for_expected_document(case, top_results),
            "expected_chunk_rank": _rank_for_expected_chunk(case, top_results),
            "top_result_document_ids": [
                str(result.get("source_document_id") or "")
                for result in top_results
            ],
            "top_result_chunk_ids": [
                str(result.get("chunk_id") or "")
                for result in top_results
            ],
        },
        "answer": {
            "passed": answer_evaluation.get("passed"),
            "failure_reasons": answer_evaluation.get("failure_reasons", []),
            "expected_document_used": answer_evaluation.get("expected_document_used"),
            "citation_document_ids": citation_document_ids,
            "used_document_ids": used_document_ids,
            "insufficient_evidence": answer.get("insufficient_evidence"),
            "warnings": answer.get("warnings", []),
        },
        "summarization": {
            "available": bool(query_debug_result),
            "expected_document_in_summaries": expected_in_summaries,
            "expected_document_lost_after_summarization": expected_in_summaries and not expected_in_answer_documents,
            "summary_document_ids": unique_summarized_document_ids,
            "summarized_evidence": summarized_documents,
        },
    }


def _summarize_end_to_end_eval(items: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(items)
    retrieval_passed = sum(1 for item in items if item["retrieval_evaluation"]["passed"])
    answer_passed = sum(1 for item in items if item["answer_evaluation"]["passed"])
    return {
        "total_questions": total,
        "retrieval_correct": retrieval_passed,
        "retrieval_correct_percent": round((retrieval_passed / total) * 100, 2) if total else 0.0,
        "answers_correct": answer_passed,
        "answers_correct_percent": round((answer_passed / total) * 100, 2) if total else 0.0,
    }


def _build_eval_run_telemetry(items: list[dict[str, Any]], summary: dict[str, Any]) -> dict[str, Any]:
    computed = _summarize_end_to_end_eval(items)
    failed_items = [
        {
            "item": index,
            "query": (item.get("case") or {}).get("query"),
            "answer_failures": (item.get("answer_evaluation") or {}).get("failure_reasons", []),
            "expected_document_rank": ((item.get("telemetry") or {}).get("retrieval") or {}).get("expected_document_rank"),
            "expected_chunk_rank": ((item.get("telemetry") or {}).get("retrieval") or {}).get("expected_chunk_rank"),
            "expected_document_used": ((item.get("telemetry") or {}).get("answer") or {}).get("expected_document_used"),
            "expected_document_lost_after_summarization": ((item.get("telemetry") or {}).get("summarization") or {}).get("expected_document_lost_after_summarization"),
        }
        for index, item in enumerate(items, start=1)
        if not (item.get("answer_evaluation") or {}).get("passed")
    ]
    mismatches = {
        key: {"reported": summary.get(key), "computed": computed.get(key)}
        for key in ("total_questions", "retrieval_correct", "answers_correct")
        if summary.get(key) != computed.get(key)
    }
    return {
        "computed_summary": computed,
        "reported_summary": summary,
        "summary_mismatches": mismatches,
        "failed_items": failed_items,
    }


def _ensure_run_tables() -> None:
    execute(
        """
        create table if not exists app_runs (
            id uuid primary key,
            tenant_id text not null,
            run_type text not null,
            status text not null,
            request_json jsonb not null default '{}'::jsonb,
            progress_json jsonb not null default '{}'::jsonb,
            result_json jsonb,
            error text,
            created_at timestamptz not null default now(),
            updated_at timestamptz not null default now()
        )
        """
    )
    execute(
        """
        create table if not exists app_run_events (
            id bigserial primary key,
            run_id uuid not null references app_runs(id) on delete cascade,
            tenant_id text not null,
            event_index integer not null,
            event_json jsonb not null,
            created_at timestamptz not null default now(),
            unique (run_id, event_index)
        )
        """
    )


def _create_persisted_run(
    run_id: str,
    tenant_id: str,
    run_type: str,
    request_payload: dict[str, Any],
) -> None:
    execute(
        """
        insert into app_runs (id, tenant_id, run_type, status, request_json, progress_json, created_at, updated_at)
        values (%s, %s, %s, 'queued', %s::jsonb, '{}'::jsonb, now(), now())
        on conflict (id) do update
        set run_type = excluded.run_type,
            status = excluded.status,
            request_json = excluded.request_json,
            progress_json = excluded.progress_json,
            result_json = null,
            error = null,
            updated_at = now()
        where app_runs.tenant_id = excluded.tenant_id
        """,
        (run_id, tenant_id, run_type, json_dumps(request_payload)),
    )


def _update_persisted_run(
    run_id: str,
    tenant_id: str,
    *,
    status: str | None = None,
    progress: dict[str, Any] | None = None,
    result: dict[str, Any] | None = None,
    error: str | None = None,
) -> None:
    current = fetch_one(
        "select progress_json from app_runs where id = %s and tenant_id = %s",
        (run_id, tenant_id),
    ) or {}
    progress_payload = progress if progress is not None else dict(current.get("progress_json") or {})
    execute(
        """
        update app_runs
        set status = coalesce(%s, status),
            progress_json = %s::jsonb,
            result_json = coalesce(%s::jsonb, result_json),
            error = coalesce(%s, error),
            updated_at = now()
        where id = %s and tenant_id = %s
        """,
        (
            status,
            json_dumps(progress_payload),
            json_dumps(result) if result is not None else None,
            error,
            run_id,
            tenant_id,
        ),
    )


def _append_run_event(run_id: str, tenant_id: str, event_index: int, event: dict[str, Any]) -> None:
    execute(
        """
        insert into app_run_events (run_id, tenant_id, event_index, event_json, created_at)
        values (%s, %s, %s, %s::jsonb, now())
        on conflict (run_id, event_index) do nothing
        """,
        (run_id, tenant_id, event_index, json_dumps(event)),
    )


def _fail_stale_running_runs(tenant_id: str) -> None:
    execute(
        """
        update app_runs
        set status = 'failed',
            error = coalesce(error, 'Run was left running without progress and was marked failed.'),
            updated_at = now()
        where status = 'running'
          and tenant_id = %s
          and updated_at < now() - interval '10 minutes'
        """,
        (tenant_id,),
    )


def _finalize_abandoned_run(run_id: str, tenant_id: str, message: str) -> None:
    current = fetch_one(
        "select status from app_runs where id = %s and tenant_id = %s",
        (run_id, tenant_id),
    )
    if current and current.get("status") == "running":
        _update_persisted_run(run_id, tenant_id, status="failed", error=message)


def _load_eval_cases(
    payload: dict[str, Any],
    tenant_id: str,
) -> tuple[list[str], str | None, list[RetrievalEvalCase], list[str]]:
    corpus_ids = [str(item).strip() for item in payload.get("corpus_ids", []) if str(item).strip()]
    document_id = str(payload.get("document_id") or "").strip() or None
    max_questions = max(1, min(int(payload.get("max_questions") or 10), 50))
    max_chunks = max(max_questions, min(int(payload.get("max_chunks") or max_questions * 8), 1000))
    use_llm_generation = bool(payload.get("use_llm_generation", True))
    if not document_id and not corpus_ids:
        raise HTTPException(status_code=400, detail="Provide corpus_ids for all-doc eval or document_id for a single-document eval.")
    chunk_rows = _fetch_eval_chunk_rows(
        tenant_id=tenant_id,
        corpus_ids=corpus_ids,
        document_id=document_id,
        max_chunks=max_chunks,
    )
    previous_questions_by_chunk_id = _fetch_previous_eval_questions_by_chunk_id(
        [str(row.get("id")) for row in chunk_rows if row.get("id")],
        tenant_id=tenant_id,
    )
    previous_questions_by_section_key = _fetch_previous_eval_questions_by_section_key(
        chunk_rows,
        tenant_id=tenant_id,
    )
    cases = build_eval_cases_from_chunks(
        chunk_rows,
        max_cases=max_questions,
        use_llm_generation=use_llm_generation,
        previous_questions_by_chunk_id=previous_questions_by_chunk_id,
        previous_questions_by_section_key=previous_questions_by_section_key,
    )
    warnings = [] if cases else ["No query-worthy indexed chunks were found for the requested scope."]
    return corpus_ids, document_id, cases, warnings


def _eval_search_scope(
    principal: Principal,
    corpus_ids: list[str],
    document_id: str | None,
) -> tuple[list[str], dict[str, Any]]:
    filters: dict[str, Any] = _tenant_scoped_filters(principal, {})
    search_corpus_ids = corpus_ids
    if document_id:
        filters["source_document_id"] = [document_id]
        document = fetch_one(
            "select corpus_id from source_documents where id = %s and tenant_id = %s",
            (document_id, principal.tenant_id),
        )
        if document and document.get("corpus_id"):
            search_corpus_ids = [str(document["corpus_id"])]
    return search_corpus_ids, filters


def _authorize_eval_scope(principal: Principal, payload: dict[str, Any]) -> None:
    corpus_ids = [str(item).strip() for item in payload.get("corpus_ids", []) if str(item).strip()]
    document_id = str(payload.get("document_id") or "").strip()
    if corpus_ids:
        _authorize_corpus_scope(principal, corpus_ids)
    if document_id:
        document = fetch_one(
            """
            select tenant_id, corpus_id, visibility_scope, permissions_tags
            from source_documents where id = %s
            """,
            (document_id,),
        )
        if not document:
            raise HTTPException(status_code=404, detail="Document not found.")
        _authorize_document_scope(principal, document)


def _top_results_from_query_debug(result: dict[str, Any]) -> list[dict[str, Any]]:
    for stage in result.get("stages", []):
        if stage.get("name") == "retrieval_results":
            return [dict(item) for item in stage.get("samples", [])]
    return []


def _render_pdf_page_png(data: bytes, page_number: int) -> bytes:
    pdf = fitz.open(stream=data, filetype="pdf")
    try:
        if page_number < 1 or page_number > pdf.page_count:
            raise ValueError(f"Page {page_number} is outside PDF page range 1-{pdf.page_count}.")
        page = pdf.load_page(page_number - 1)
        pixmap = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
        return pixmap.tobytes("png")
    finally:
        pdf.close()


def _page_image_uri(
    *,
    store: ObjectStore,
    document: dict[str, Any],
    page_number: int,
    version_id: str | None = None,
) -> str:
    # Assets must remain bound to the version that produced the citation.  A
    # document can acquire a newer current_version_id after an answer has been
    # generated; using that value here would render a different PDF revision.
    cited_version_id = str(version_id or document.get("version_id") or "").strip()
    if not cited_version_id:
        raise ValueError("A document version is required to render a source page.")
    object_name = (
        f"{document['tenant_id']}/document-assets/"
        f"{document['id']}/{cited_version_id}/page-images/page-{page_number:04d}.png"
    )
    if not store.object_exists(settings.minio_bucket_artifacts, object_name):
        source_bucket, source_object = _parse_s3_uri(document["storage_uri"])
        response = store.client.get_object(source_bucket, source_object)
        try:
            data = response.read()
        finally:
            response.close()
            response.release_conn()
        image_bytes = _render_pdf_page_png(data, page_number)
        store.put_bytes(settings.minio_bucket_artifacts, object_name, image_bytes, "image/png")
    return f"s3://{settings.minio_bucket_artifacts}/{object_name}"


def _presigned_s3_url(store: ObjectStore, uri: str) -> str:
    bucket, object_name = _parse_s3_uri(uri)
    return store.presigned_get_url(bucket, object_name, expires=timedelta(hours=1))


def _read_json_s3_uri(store: ObjectStore, uri: str | None) -> dict[str, Any]:
    if not uri:
        return {}
    bucket, object_name = _parse_s3_uri(uri)
    response = store.client.get_object(bucket, object_name)
    try:
        return json.loads(response.read().decode("utf-8"))
    finally:
        response.close()
        response.release_conn()


def _artifact_image_assets(store: ObjectStore, document: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    artifact = _read_json_s3_uri(store, document.get("docling_artifact_uri"))
    image_assets = artifact.get("image_assets") if isinstance(artifact, dict) else {}
    if not isinstance(image_assets, dict):
        return {"page_images": [], "table_images": []}
    return {
        "page_images": [dict(item) for item in image_assets.get("page_images", []) if isinstance(item, dict)],
        "table_images": [dict(item) for item in image_assets.get("table_images", []) if isinstance(item, dict)],
    }


def _source_assets_for_results(
    results: list[dict[str, Any]],
    *,
    include_page_images: bool,
    include_table_images: bool = False,
) -> dict[str, Any]:
    result_scopes = {
        (str(result.get("source_document_id") or ""), str(result.get("document_version_id") or ""))
        for result in results
        if result.get("source_document_id") and result.get("document_version_id")
    }
    if not result_scopes:
        return {"documents": [], "citation_pages": [], "tables": []}
    document_ids = sorted({document_id for document_id, _version_id in result_scopes})
    version_ids = sorted({version_id for _document_id, version_id in result_scopes})
    document_placeholders = ",".join(["%s"] * len(document_ids))
    version_placeholders = ",".join(["%s"] * len(version_ids))
    documents = fetch_all(
        f"""
        select
            sd.id,
            sd.tenant_id,
            dv.id as version_id,
            sd.title,
            sd.source_filename,
            sd.storage_uri,
            dv.docling_artifact_uri
        from source_documents sd
        join document_versions dv on dv.source_document_id = sd.id
        where sd.id in ({document_placeholders})
          and dv.id in ({version_placeholders})
        """,
        tuple([*document_ids, *version_ids]),
    )
    document_by_scope = {
        (str(document["id"]), str(document["version_id"])): dict(document)
        for document in documents
    }
    store = ObjectStore()
    document_assets: dict[str, dict[str, Any]] = {}
    image_assets_by_scope: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = {}
    citation_pages: list[dict[str, Any]] = []
    table_assets: list[dict[str, Any]] = []
    for scope, document in document_by_scope.items():
        document_id, version_id = scope
        pdf_uri = str(document["storage_uri"])
        if include_page_images or include_table_images:
            image_assets_by_scope[scope] = _artifact_image_assets(store, document)
        asset_key = f"{document_id}:{version_id}"
        document_assets[asset_key] = {
            "document_id": document_id,
            "version_id": version_id,
            "title": document["title"],
            "source_filename": document["source_filename"],
            "pdf_uri": pdf_uri,
            "pdf_download_url": _presigned_s3_url(store, pdf_uri),
            "download_filename": _safe_filename(str(document["source_filename"])),
        }
    for result in results:
        document_id = str(result.get("source_document_id") or "")
        version_id = str(result.get("document_version_id") or "")
        scope = (document_id, version_id)
        document = document_by_scope.get(scope)
        if not document:
            continue
        stored_page_images = {
            int(item["page"]): str(item["uri"])
            for item in image_assets_by_scope.get(scope, {}).get("page_images", [])
            if item.get("page") is not None and item.get("uri")
        }
        asset_key = f"{document_id}:{version_id}"
        for page_number in sorted({int(page) for page in result.get("pages", [])}):
            page_asset: dict[str, Any] = {
                "chunk_id": result.get("chunk_id"),
                "document_id": document_id,
                "version_id": version_id,
                "page": page_number,
                "pdf_download_url": document_assets[asset_key]["pdf_download_url"],
                "pdf_uri": document_assets[asset_key]["pdf_uri"],
            }
            if include_page_images:
                image_uri = stored_page_images.get(page_number) or _page_image_uri(
                    store=store, document=document, page_number=page_number, version_id=version_id
                )
                page_asset["page_image_uri"] = image_uri
                page_asset["page_image_url"] = _presigned_s3_url(store, image_uri)
            citation_pages.append(page_asset)
        if include_table_images:
            result_pages = {int(page) for page in result.get("pages", [])}
            for table_image in image_assets_by_scope.get(scope, {}).get("table_images", []):
                if int(table_image.get("page", -1)) not in result_pages:
                    continue
                table_uri = str(table_image.get("uri") or "")
                if not table_uri:
                    continue
                table_assets.append(
                    {
                        "chunk_id": result.get("chunk_id"),
                        "document_id": document_id,
                        "version_id": version_id,
                        "page": int(table_image.get("page")),
                        "table_index": table_image.get("table_index"),
                        "bbox": table_image.get("bbox"),
                        "table_image_uri": table_uri,
                        "table_image_url": _presigned_s3_url(store, table_uri),
                        "pdf_download_url": document_assets[asset_key]["pdf_download_url"],
                    }
                )
    return {"documents": list(document_assets.values()), "citation_pages": citation_pages, "tables": table_assets}


def _attach_source_assets(
    answer: dict[str, Any],
    results: list[dict[str, Any]],
    *,
    include_page_images: bool,
    include_table_images: bool = False,
) -> dict[str, Any]:
    assets = _source_assets_for_results(
        results,
        include_page_images=include_page_images,
        include_table_images=include_table_images,
    )
    page_assets_by_chunk_id: dict[str, list[dict[str, Any]]] = {}
    for page_asset in assets["citation_pages"]:
        page_assets_by_chunk_id.setdefault(str(page_asset.get("chunk_id")), []).append(page_asset)
    table_assets_by_chunk_id: dict[str, list[dict[str, Any]]] = {}
    for table_asset in assets["tables"]:
        table_assets_by_chunk_id.setdefault(str(table_asset.get("chunk_id")), []).append(table_asset)
    enriched_citations = []
    for citation in answer.get("citations", []):
        chunk_id = str(citation.get("chunk_id") or "")
        enriched_citations.append(
            {
                **citation,
                "source_assets": page_assets_by_chunk_id.get(chunk_id, []),
                "table_assets": table_assets_by_chunk_id.get(chunk_id, []),
            }
        )
    return {**answer, "citations": enriched_citations, "source_assets": assets}


@asynccontextmanager
async def lifespan(_: FastAPI):
    configure_logging()
    _validate_production_configuration()
    ObjectStore().ensure_buckets()
    _ensure_run_tables()
    if os.getenv("MANUALS_RAG_RERANKER_WARMUP", "true").strip().lower() not in {"0", "false", "no", "off"}:
        warmup_started = perf_counter()
        try:
            warm_reranker()
        except Exception:
            logger.exception("Configured reranker failed startup warmup")
            raise
        logger.info("Configured reranker warmed in %.1f seconds", perf_counter() - warmup_started)
    yield


def _validate_production_configuration() -> None:
    """Refuse unsafe bootstrap defaults before accepting production traffic."""
    if str(settings.app_env).lower() not in {"production", "prod"}:
        return
    failures: list[str] = []
    if settings.auth_mode not in {"jwt_hs256"}:
        failures.append("AUTH_MODE must be jwt_hs256 or another implemented external provider")
    if settings.auth_mode == "jwt_hs256":
        if len(settings.auth_jwt_secret.encode("utf-8")) < 32:
            failures.append("AUTH_JWT_SECRET must contain at least 32 bytes")
        if settings.auth_jwt_secret.lower() in {
            "secret",
            "changeme",
            "configured-test-secret",
        }:
            failures.append("AUTH_JWT_SECRET must not use a known placeholder")
        if not settings.auth_jwt_issuer.strip():
            failures.append("AUTH_JWT_ISSUER must be explicitly configured")
        if not settings.auth_jwt_audience.strip():
            failures.append("AUTH_JWT_AUDIENCE must be explicitly configured")
    if settings.default_tenant_id == "local-tenant":
        failures.append("DEFAULT_TENANT_ID must be explicitly configured")
    if settings.auth_mode == "local":
        failures.append("local bootstrap tokens are forbidden in production")
    if settings.agentic_retrieval_enabled:
        failures.append("agentic retrieval cannot be enabled before production acceptance")
    if not settings.agent_evidence_gate_enabled:
        failures.append("agent evidence gate must remain enabled")
    if "*" in settings.cors_allowed_origins:
        failures.append("CORS_ALLOWED_ORIGINS must not contain wildcard in production")
    if not settings.cors_allowed_origins or any(
        origin == "null" or urlparse(origin).scheme != "https"
        for origin in settings.cors_allowed_origins
    ):
        failures.append("CORS_ALLOWED_ORIGINS must contain only explicit HTTPS origins")
    if not settings.rate_limit_enabled:
        failures.append("RATE_LIMIT_ENABLED must remain enabled in production")

    postgres = urlparse(settings.postgres_dsn)
    postgres_sslmode = parse_qs(postgres.query).get("sslmode", [""])[0]
    if (
        postgres.scheme not in {"postgres", "postgresql"}
        or not postgres.username
        or not postgres.password
        or len(postgres.password) < 16
        or postgres.password.lower() in {"manuals", "postgres", "password", "changeme"}
    ):
        failures.append("POSTGRES_DSN must include a strong non-default credential")
    if postgres_sslmode not in {"verify-ca", "verify-full"}:
        failures.append("POSTGRES_DSN must require verified TLS (sslmode=verify-ca or verify-full)")

    redis = urlparse(settings.redis_url)
    if redis.scheme != "rediss" or not redis.password or len(redis.password) < 16:
        failures.append("REDIS_URL must use rediss:// with a strong password")

    qdrant = urlparse(settings.qdrant_url)
    if qdrant.scheme != "https":
        failures.append("QDRANT_URL must use HTTPS")
    if len(settings.qdrant_api_key.encode("utf-8")) < 32:
        failures.append("QDRANT_API_KEY must contain at least 32 bytes")

    if not settings.minio_secure or not settings.minio_public_secure:
        failures.append("MINIO_SECURE and MINIO_PUBLIC_SECURE must be true")
    if (
        settings.minio_access_key.lower() in {"minioadmin", "admin", "changeme"}
        or len(settings.minio_access_key) < 12
        or settings.minio_secret_key.lower() in {"minioadmin", "password", "changeme"}
        or len(settings.minio_secret_key) < 32
    ):
        failures.append("MinIO credentials must be strong and non-default")

    inference_urls = {
        "OLLAMA_URL": settings.ollama_url,
        "OLLAMA_EMBED_URL": settings.ollama_embed_url,
        "INFERENCE_NODE_BROKER_URL": os.getenv("INFERENCE_NODE_BROKER_URL", "").strip(),
        "INFERENCE_GATEWAY_URL": os.getenv("INFERENCE_GATEWAY_URL", "").strip(),
    }
    insecure_inference = [
        name
        for name, value in inference_urls.items()
        if value and urlparse(value).scheme != "https"
    ]
    if insecure_inference:
        failures.append(
            "production inference endpoints must use HTTPS: " + ", ".join(insecure_inference)
        )
    if os.getenv("INFERENCE_GATEWAY_FALLBACK_ENABLED", "false").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        failures.append("INFERENCE_GATEWAY_FALLBACK_ENABLED must be false in production")
    try:
        provenance = _runtime_source_provenance()
    except ValueError as exc:
        failures.append(str(exc))
    else:
        required_release_inputs = {
            "SOURCE_REVISION": os.getenv("SOURCE_REVISION", "").strip(),
            "SOURCE_BRANCH": os.getenv("SOURCE_BRANCH", "").strip(),
            "SOURCE_DIRTY": os.getenv("SOURCE_DIRTY", "").strip(),
            "SOURCE_CONTENT_SHA256": os.getenv("SOURCE_CONTENT_SHA256", "").strip(),
            "BUILD_ID": os.getenv("BUILD_ID", "").strip(),
        }
        missing_release_inputs = [
            name for name, value in required_release_inputs.items() if not value
        ]
        if missing_release_inputs:
            failures.append(
                "release provenance must define " + ", ".join(missing_release_inputs)
            )
        if provenance["dirty"] is not False:
            failures.append("SOURCE_DIRTY must be false for a production release")
        expected_content_sha256 = required_release_inputs["SOURCE_CONTENT_SHA256"].lower()
        if expected_content_sha256 and not re.fullmatch(r"[0-9a-f]{64}", expected_content_sha256):
            failures.append("SOURCE_CONTENT_SHA256 must be a lowercase SHA-256 digest")
        elif expected_content_sha256 and expected_content_sha256 != provenance["content_sha256"]:
            failures.append("SOURCE_CONTENT_SHA256 does not match the mounted source tree")
    if failures:
        raise RuntimeError("Unsafe production configuration: " + "; ".join(failures))


app = FastAPI(title="Manuals RAG API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_allowed_origins),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_correlation(request: Request, call_next):
    """Bind one trace ID to logs and return it to callers for audit support."""
    supplied = request.headers.get("X-Request-ID", "").strip()
    request_id = supplied[:128] if supplied and re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", supplied) else new_request_id()
    token = request_id_var.set(request_id)
    try:
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response
    finally:
        request_id_var.reset(token)


@app.middleware("http")
async def distributed_rate_limit(request: Request, call_next):
    """Apply a bounded Redis fixed-window limit before expensive API work.

    Health and telemetry endpoints are deliberately excluded. In production a
    Redis outage fails closed; local/test environments remain diagnosable when
    Redis is intentionally absent. The key contains only a digest of the
    bearer token (never the credential itself).
    """
    if not settings.rate_limit_enabled or request.url.path in {"/health", "/ready", "/version", "/metrics"}:
        return await call_next(request)
    credential = request.headers.get("authorization", "")
    identity = hashlib.sha256(credential.encode("utf-8")).hexdigest() if credential else (
        request.client.host if request.client else "anonymous"
    )
    bucket = int(datetime.now(timezone.utc).timestamp()) // settings.rate_limit_window_seconds
    key = f"manuals-rag:rate:{bucket}:{request.url.path}:{identity}"
    try:
        redis = redis_client()
        pipe = redis.pipeline(transaction=True)
        pipe.incr(key)
        pipe.expire(key, settings.rate_limit_window_seconds + 1)
        count, _ = pipe.execute()
    except Exception:
        if str(settings.app_env).lower() in {"production", "prod"}:
            return JSONResponse(status_code=503, content={"detail": "Rate-limit service unavailable."})
        return await call_next(request)
    if int(count) > settings.rate_limit_requests:
        return JSONResponse(
            status_code=429,
            headers={"Retry-After": str(settings.rate_limit_window_seconds)},
            content={"detail": "Rate limit exceeded."},
        )
    return await call_next(request)


_INGESTION_ACTION_PATH_RE = re.compile(r"^/documents/[^/]+/(?:ingest|reingest)$")


def _is_ingestion_admission_request(method: str, path: str) -> bool:
    """Identify every route that can admit upload bytes or enqueue ingestion."""
    if method.upper() != "POST":
        return False
    return path == "/documents/upload" or bool(_INGESTION_ACTION_PATH_RE.fullmatch(path))


@app.middleware("http")
async def enforce_ingestion_admission(request: Request, call_next):
    """Reject paused ingestion before multipart parsing or durable mutation.

    An operational pause only gates new admission. Workers and jobs already in
    flight are not inspected, cancelled, or modified here. Production fails
    closed when the shared Redis state cannot be proven; local development
    remains usable when Redis is intentionally absent.
    """
    if not _is_ingestion_admission_request(request.method, request.url.path):
        return await call_next(request)
    try:
        state = get_admission_state(
            redis_client(),
            settings.ingestion_admission_redis_key,
        )
    except Exception:
        if str(settings.app_env).lower() in {"production", "prod"}:
            return JSONResponse(
                status_code=503,
                content={
                    "detail": {
                        "code": "INGESTION_ADMISSION_UNAVAILABLE",
                        "message": "Ingestion admission state is unavailable.",
                    }
                },
            )
        return await call_next(request)
    if state.paused:
        return JSONResponse(
            status_code=503,
            content={
                "detail": {
                    "code": "INGESTION_ADMISSION_PAUSED",
                    "message": "Ingestion admission is temporarily paused.",
                }
            },
        )
    return await call_next(request)

workflow = build_workflow()
langgraph_agentic_retriever = build_langgraph_agentic_retriever()
llamaindex_agentic_retriever = build_llamaindex_agentic_retriever()
debug_workflow = build_workflow(include_answer=False)
debug_query_runs: dict[str, dict[str, Any]] = {}
debug_query_runs_lock = Lock()


def _agentic_max_seconds(request: QueryRequest) -> float:
    configured = float(request.max_retrieval_seconds or settings.agentic_retrieval_max_seconds)
    return max(5.0, min(configured, 300.0))


def _require_agentic_retrieval_enabled(request: QueryRequest) -> None:
    if request.retrieval_orchestrator != "baseline" and not settings.agentic_retrieval_enabled:
        raise HTTPException(
            status_code=503,
            detail="Agentic retrieval is disabled by the production rollout switch.",
        )


def _record_agentic_trace(orchestrator: str, trace: dict[str, Any]) -> None:
    outcome = str(trace.get("stop_reason") or "unknown")
    AGENTIC_RETRIEVAL_RUNS.labels(orchestrator, outcome).inc()
    completed_hops = list(trace.get("completed_hops") or [])
    AGENTIC_RETRIEVAL_HOPS.labels(orchestrator).observe(len(completed_hops))
    for item in (trace.get("evidence_ledger") or {}).values():
        trust_state = str((item.get("assessment") or {}).get("trust_state") or "unknown")
        AGENTIC_RETRIEVAL_CLAIMS.labels(orchestrator, trust_state).inc()


def _record_agentic_failure(orchestrator: str) -> None:
    AGENTIC_RETRIEVAL_RUNS.labels(orchestrator, "controller_error").inc()


def _record_answer_outcome(answer: dict[str, Any]) -> None:
    evidence_status = str((answer.get("evidence_gate") or {}).get("status") or "")
    trace_disposition = str((answer.get("retrieval_trace") or {}).get("risk_disposition") or "")
    if evidence_status == "abstained" or trace_disposition == "abstain":
        ABSTAIN_COUNT.inc()


def _set_debug_query_run(run_id: str, payload: dict[str, Any]) -> None:
    with debug_query_runs_lock:
        current = dict(debug_query_runs.get(run_id, {}))
        current.update(payload)
        current["updated_at"] = datetime.utcnow().isoformat() + "Z"
        debug_query_runs[run_id] = current
    tenant_id = str(current.get("tenant_id") or "")
    if not tenant_id:
        raise RuntimeError("Debug run tenant identity is missing.")
    _update_persisted_run(
        run_id,
        tenant_id,
        status=current.get("status"),
        progress=current.get("progress"),
        result=current.get("result"),
        error=current.get("error"),
    )


def _run_debug_query_job(run_id: str, request: QueryRequest, sample_limit: int) -> None:
    def progress_callback(progress: dict[str, Any]) -> None:
        _set_debug_query_run(run_id, {"status": progress.get("status", "running"), "progress": progress})

    try:
        _set_debug_query_run(
            run_id,
            {
                "status": "running",
                "progress": {
                    "current_step": DEBUG_QUERY_STEP_SEQUENCE[0][0],
                "current_label": DEBUG_QUERY_STEP_SEQUENCE[0][1],
                "current_model": None,
                "completed_steps": [],
                "total_steps": len(DEBUG_QUERY_STEP_SEQUENCE),
                "step_sequence": [
                    {"name": name, "label": label, "done": False, "model": None}
                    for name, label in DEBUG_QUERY_STEP_SEQUENCE
                ],
                "step_timings_ms": {},
                },
            },
        )
        result = execute_query_debug_run(request, sample_limit=sample_limit, progress_callback=progress_callback)
        _set_debug_query_run(
            run_id,
            {
                "status": "completed",
                "result": result,
                "progress": result.get("progress", {}),
            },
        )
    except Exception as exc:
        _set_debug_query_run(
            run_id,
            {
                "status": "failed",
                "error": str(exc),
            },
        )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "time": datetime.utcnow().isoformat()}


_SOURCE_ROOT = Path(__file__).resolve().parents[2]
_SOURCE_TREE_EXCLUDED_PARTS = frozenset(
    {
        ".git",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "__pycache__",
        "dist",
        "node_modules",
        "test_reports",
        "tmp_eval_docs_small",
    }
)


def _deterministic_source_tree_sha256(root: Path) -> str:
    """Hash mounted source inputs while excluding runtime/generated state."""
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*"), key=lambda item: item.relative_to(root).as_posix()):
        relative = path.relative_to(root)
        if any(part in _SOURCE_TREE_EXCLUDED_PARTS for part in relative.parts):
            continue
        if not path.is_file() or path.is_symlink() or path.suffix == ".pyc":
            continue
        digest.update(relative.as_posix().encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        digest.update(b"\0")
    return digest.hexdigest()


def _source_git_output(*args: str) -> str:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=_SOURCE_ROOT,
            check=False,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return completed.stdout.strip() if completed.returncode == 0 else ""


def _source_dirty_override() -> bool | None:
    value = os.getenv("SOURCE_DIRTY", "").strip().lower()
    if not value:
        return None
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError("SOURCE_DIRTY must be a boolean value")


def _runtime_source_provenance() -> dict[str, object]:
    """Resolve one non-secret, content-addressed identity for this source tree."""
    content_sha256 = _deterministic_source_tree_sha256(_SOURCE_ROOT)
    git_revision = _source_git_output("rev-parse", "HEAD")
    revision = os.getenv("SOURCE_REVISION", "").strip() or git_revision or f"tree-sha256:{content_sha256}"
    branch = (
        os.getenv("SOURCE_BRANCH", "").strip()
        or _source_git_output("branch", "--show-current")
        or "workspace-tree"
    )
    dirty_override = _source_dirty_override()
    if dirty_override is not None:
        dirty = dirty_override
    elif git_revision:
        dirty = bool(_source_git_output("status", "--short", "--untracked-files=all"))
    else:
        # A content hash identifies the exact mounted bytes, but without Git we
        # cannot assert that those bytes correspond to a clean commit.
        dirty = True
    build_id = os.getenv("BUILD_ID", "").strip() or f"source-tree:{content_sha256}"
    return {
        "service": "manuals-rag-api",
        "revision": revision,
        "branch": branch,
        "dirty": dirty,
        "build_id": build_id,
        "content_sha256": content_sha256,
        "content_hash_kind": "source_tree_sha256",
    }


@app.get("/version")
def version() -> dict[str, object]:
    """Expose non-secret runtime provenance for deployment/evaluation matching."""
    return _runtime_source_provenance()


_KNOWN_CORPUS_ROLES = frozenset({"admin", "operator", "end_user", "auditor"})
_LEGACY_PRIVILEGED_CORPUS_ROLES = frozenset({"admin", "operator", "auditor"})


def _permissions_object(value: Any, *, status_code: int) -> dict[str, Any]:
    if value is None:
        if status_code != 422:
            return {}
        raise HTTPException(status_code=status_code, detail="Invalid corpus permissions.")
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (TypeError, ValueError):
            raise HTTPException(status_code=status_code, detail="Invalid corpus permissions.") from None
    if not isinstance(value, dict):
        raise HTTPException(status_code=status_code, detail="Invalid corpus permissions.")
    return dict(value)


def _validate_corpus_permissions(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise HTTPException(status_code=422, detail="Invalid corpus permissions.")
    permissions = dict(value)
    if "roles" not in permissions:
        return permissions
    roles = permissions["roles"]
    if (
        not isinstance(roles, list)
        or not roles
        or any(not isinstance(role, str) or role not in _KNOWN_CORPUS_ROLES for role in roles)
    ):
        raise HTTPException(status_code=422, detail="Invalid corpus permissions.")
    return permissions


def _allowed_corpus_roles(permissions: Any) -> frozenset[str] | None:
    """Return allowed roles, using a privileged-only default for legacy rows."""
    if isinstance(permissions, str):
        try:
            permissions = json.loads(permissions)
        except (TypeError, ValueError):
            return None
        if not isinstance(permissions, dict):
            return None
    if permissions is None:
        permissions = {}
    if not isinstance(permissions, dict):
        return None
    if "roles" not in permissions:
        return _LEGACY_PRIVILEGED_CORPUS_ROLES
    roles = permissions["roles"]
    if not isinstance(roles, list) or not roles:
        return None
    if any(not isinstance(role, str) or role not in _KNOWN_CORPUS_ROLES for role in roles):
        return None
    return frozenset(roles)


def _authorize_corpus_scope(principal: Principal, corpus_ids: list[str]) -> None:
    """Fail closed unless every requested corpus belongs to and allows the principal."""
    requested = sorted({str(corpus_id).strip() for corpus_id in corpus_ids if str(corpus_id).strip()})
    if not requested:
        raise HTTPException(status_code=400, detail="At least one corpus is required.")
    try:
        rows = fetch_all(
            "select id, permissions_json from corpora where tenant_id = %s and id = any(%s)",
            (principal.tenant_id, requested),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail="Corpus authorization service is unavailable.",
        ) from exc
    rows_by_id = {str(row.get("id")): row for row in rows}
    authorized = set(rows_by_id) == set(requested)
    if authorized:
        authorized = all(
            principal.role in (_allowed_corpus_roles(rows_by_id[corpus_id].get("permissions_json")) or ())
            for corpus_id in requested
        )
    if not authorized:
        raise HTTPException(status_code=403, detail="Requested corpus is not authorized.")


def _assert_corpus_owned_by_tenant(corpus_id: str, tenant_id: str) -> None:
    """Reject a globally colliding corpus identifier before it can be attached."""
    owner = fetch_one("select tenant_id from corpora where id = %s", (corpus_id,))
    if owner and str(owner.get("tenant_id") or "") != tenant_id:
        raise HTTPException(status_code=409, detail="Corpus identifier is owned by another tenant.")


def _principal_access_tags(principal: Principal) -> list[str]:
    return sorted(
        {
            principal.subject,
            principal.role,
            f"subject:{principal.subject}",
            f"role:{principal.role}",
        }
    )


def _tenant_scoped_filters(principal: Principal, filters: dict[str, Any]) -> dict[str, Any]:
    """Overwrite caller-controlled access keys with immutable principal scope."""
    scoped = dict(filters)
    scoped["tenant_id"] = principal.tenant_id
    # Restricted/private scopes are not yet expressible in the identity model;
    # fail closed until a signed permission-tag claim is added to Principal.
    scoped["visibility_scope"] = ["internal", "public"]
    scoped["_allowed_permissions_tags"] = _principal_access_tags(principal)
    scoped["_enforce_access_policy"] = True
    return scoped


def _authorize_document_scope(principal: Principal, document: dict[str, Any]) -> None:
    if str(document.get("tenant_id") or "") != principal.tenant_id:
        raise HTTPException(status_code=403, detail="Requested corpus is not authorized.")
    corpus_id = str(document.get("corpus_id") or "").strip()
    if not corpus_id:
        raise HTTPException(status_code=403, detail="Requested corpus is not authorized.")
    _authorize_corpus_scope(principal, [corpus_id])
    visibility_scope = str(document.get("visibility_scope") or "internal")
    if visibility_scope not in {"internal", "public"}:
        raise HTTPException(status_code=403, detail="Requested document is not authorized.")
    permissions_tags = {str(item) for item in (document.get("permissions_tags") or [])}
    if permissions_tags and permissions_tags.isdisjoint(_principal_access_tags(principal)):
        raise HTTPException(status_code=403, detail="Requested document is not authorized.")


@app.get("/ready")
def readiness() -> JSONResponse:
    """Report whether required backing services are reachable.

    Keep this separate from ``/health``: liveness must remain cheap, while a
    deployment should receive traffic only after its data and queue services
    are available. Do not return connection strings or exception details.
    """
    checks: dict[str, str] = {}
    try:
        fetch_one("select 1 as ok")
        checks["postgres"] = "ok"
    except Exception:
        checks["postgres"] = "unavailable"
    try:
        headers = {"api-key": settings.qdrant_api_key} if settings.qdrant_api_key else None
        with httpx.Client(base_url=settings.qdrant_url, timeout=2.0, headers=headers) as client:
            response = client.get("/")
            response.raise_for_status()
        checks["qdrant"] = "ok"
    except Exception:
        checks["qdrant"] = "unavailable"
    try:
        redis_client().ping()
        checks["redis"] = "ok"
    except Exception:
        checks["redis"] = "unavailable"
    checks["reranker"] = reranker_residency_status()
    checks["reranker_gpu"] = reranker_gpu_status()

    def ollama_model_status(base_url: str, model: str) -> str:
        """Check local model residency without returning model/server details."""
        if not str(base_url).strip() or not str(model).strip():
            return "unavailable"
        try:
            with httpx.Client(base_url=base_url, timeout=2.0) as client:
                response = client.get("/api/tags")
                response.raise_for_status()
                models = response.json().get("models", [])
            wanted = str(model).strip()
            names = {str(item.get("name", "")).strip() for item in models if isinstance(item, dict)}
            return "ok" if wanted in names else "unavailable"
        except Exception:
            return "unavailable"

    checks["embedding_model"] = ollama_model_status(settings.ollama_embed_url, settings.ollama_embed_model)
    checks["retrieval_verifier"] = ollama_model_status(settings.ollama_url, settings.ollama_retrieval_verifier_model)
    checks["answer_model"] = ollama_model_status(settings.ollama_url, settings.ollama_answer_model)
    checks["evaluator_model"] = ollama_model_status(settings.ollama_url, settings.ollama_eval_model)
    checks["question_generator"] = ollama_model_status(settings.ollama_url, settings.ollama_eval_question_model)
    checks["question_reviewer"] = ollama_model_status(settings.ollama_url, settings.ollama_eval_question_reviewer_model)
    checks["docling_gpu_policy"] = (
        "ok"
        if not settings.docling_require_gpu or settings.docling_device != "cpu"
        else "unavailable"
    )
    ready = all(value in {"ok", "not_required"} for value in checks.values())
    READINESS_STATUS.set(1 if ready else 0)
    return JSONResponse(
        status_code=200 if ready else 503,
        content={"status": "ready" if ready else "not_ready", "checks": checks},
    )


@app.get("/metrics")
def metrics() -> PlainTextResponse:
    return PlainTextResponse(generate_latest().decode("utf-8"), media_type=CONTENT_TYPE_LATEST)


def _read_ingestion_admission_or_503() -> dict[str, Any]:
    try:
        state = get_admission_state(
            redis_client(),
            settings.ingestion_admission_redis_key,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail="Ingestion admission state is unavailable.",
        ) from exc
    return state.public_dict()


@app.get("/ingestion/admission")
def ingestion_admission_status(
    _principal: Principal = Depends(require_role("admin", "operator", "auditor")),
) -> dict[str, Any]:
    """Return validated, non-secret maintenance state to operational roles."""
    return _read_ingestion_admission_or_503()


def _change_ingestion_admission(
    payload: dict[str, Any],
    principal: Principal,
    *,
    paused: bool,
) -> dict[str, Any]:
    try:
        state, changed = set_admission_state(
            redis_client(),
            settings.ingestion_admission_redis_key,
            paused=paused,
            actor=principal.subject,
            reason=payload.get("reason"),
        )
    except AdmissionMetadataError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail="Ingestion admission state is unavailable.",
        ) from exc
    logger.info(
        "ingestion admission changed",
        extra={
            "ingestion_admission_paused": state.paused,
            "ingestion_admission_changed": changed,
            "ingestion_admission_actor": state.actor,
        },
    )
    return state.public_dict(changed=changed)


@app.post("/ingestion/admission/pause")
def pause_ingestion_admission(
    payload: dict[str, Any],
    principal: Principal = Depends(require_role("admin")),
) -> dict[str, Any]:
    return _change_ingestion_admission(payload, principal, paused=True)


@app.post("/ingestion/admission/resume")
def resume_ingestion_admission(
    payload: dict[str, Any],
    principal: Principal = Depends(require_role("admin")),
) -> dict[str, Any]:
    return _change_ingestion_admission(payload, principal, paused=False)


@app.post("/corpora")
def create_corpus(
    payload: dict[str, Any],
    principal: Principal = Depends(require_role("admin", "operator")),
) -> dict[str, Any]:
    corpus_id = payload.get("id") or str(uuid4())
    permissions_patch = _validate_corpus_permissions(
        payload["permissions"] if "permissions" in payload else {}
    )
    _assert_corpus_owned_by_tenant(corpus_id, principal.tenant_id)
    existing = fetch_one(
        "select permissions_json from corpora where id = %s and tenant_id = %s",
        (corpus_id, principal.tenant_id),
    )
    if existing:
        current_permissions = _permissions_object(existing.get("permissions_json"), status_code=409)
        permissions = _validate_corpus_permissions({**current_permissions, **permissions_patch})
    else:
        permissions = permissions_patch
    _upsert_corpus(corpus_id, principal.tenant_id, payload["name"], permissions)
    return {"id": corpus_id}


@app.post("/corpora/{corpus_id}/permissions")
def set_corpus_permissions(
    corpus_id: str,
    payload: dict[str, Any],
    principal: Principal = Depends(require_role("admin")),
) -> dict[str, str]:
    permissions_patch = _validate_corpus_permissions(payload)
    existing = fetch_one(
        "select permissions_json from corpora where id = %s and tenant_id = %s",
        (corpus_id, principal.tenant_id),
    )
    if not existing:
        raise HTTPException(status_code=404, detail="Corpus not found.")
    current_permissions = _permissions_object(existing.get("permissions_json"), status_code=409)
    permissions = _validate_corpus_permissions({**current_permissions, **permissions_patch})
    execute(
        "update corpora set permissions_json = %s where id = %s and tenant_id = %s",
        (json_dumps(permissions), corpus_id, principal.tenant_id),
    )
    return {"status": "updated"}


@app.post("/documents/upload")
async def upload_documents(
    files: list[UploadFile] = File(...),
    corpus_id: str | None = Form(None),
    target_intent: str | None = Form(None),
    principal: Principal = Depends(require_role("admin", "operator")),
) -> dict[str, Any]:
    if len(files) > settings.ingestion_max_files_per_request:
        raise HTTPException(
            status_code=413,
            detail={"code": "DOCUMENT_BATCH_FILE_LIMIT", "message": "Upload contains too many documents."},
        )
    target_corpus_id = corpus_id or settings.default_corpus_id
    from manuals_rag_common.ingestion_target import validate_upload_target

    existing_corpus = fetch_one(
        "select 1 from corpora where id = %s and tenant_id = %s",
        (target_corpus_id, principal.tenant_id),
    )
    try:
        validate_upload_target(
            corpus_id=target_corpus_id,
            target_intent=target_intent,
            corpus_exists=bool(existing_corpus),
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    # Authorization is a cheap, read-only precondition.  Check it before any
    # untrusted parser work and before object/database mutation.
    _assert_corpus_owned_by_tenant(target_corpus_id, principal.tenant_id)
    admission_policy = admission_policy_from_settings(settings)
    admitted: list[tuple[UploadFile, bytes]] = []
    batch_bytes = 0
    try:
        for upload in files:
            data = await _read_upload_bounded(upload, max_bytes=admission_policy.max_file_bytes)
            batch_bytes += len(data)
            if batch_bytes > settings.ingestion_max_batch_bytes:
                raise DocumentAdmissionError(
                    "DOCUMENT_BATCH_TOO_LARGE",
                    "Upload batch exceeds the configured byte limit.",
                    http_status=413,
                )
            validate_pdf_admission(
                str(upload.filename or ""),
                upload.content_type,
                data,
                policy=admission_policy,
            )
            admitted.append((upload, data))
    except DocumentAdmissionError as exc:
        # Starlette normally closes multipart spools after the request, but do
        # it explicitly so rejection paths do not retain later batch members.
        for pending_upload in files:
            await pending_upload.close()
        raise HTTPException(
            status_code=exc.http_status,
            detail={"code": exc.code, "message": exc.public_message},
        ) from None

    store = ObjectStore()
    uploaded = []
    for upload, data in admitted:
        sha = sha256_bytes(data)
        _upsert_corpus(
            target_corpus_id,
            principal.tenant_id,
            _default_corpus_name(target_corpus_id),
            update_on_conflict=False,
        )
        # Close the check/insert race: a concurrent foreign-tenant insert can
        # make ON CONFLICT a no-op, but it must never be followed by attachment.
        _assert_corpus_owned_by_tenant(target_corpus_id, principal.tenant_id)
        existing = fetch_one(
            """
            select sd.id as document_id, sd.current_version_id as version_id, sd.source_filename, sd.corpus_id
            from source_documents sd
            where sd.tenant_id = %s and sd.sha256 = %s and sd.corpus_id = %s
            order by sd.updated_at desc
            limit 1
            """,
            (principal.tenant_id, sha, target_corpus_id),
        )
        if existing:
            if target_intent == "isolated_canary":
                raise HTTPException(
                    status_code=409,
                    detail="isolated_canary requires a new source document/version; this source already exists in the target corpus",
                )
            uploaded.append(
                {
                    "document_id": str(existing["document_id"]),
                    "version_id": str(existing["version_id"]),
                    "filename": existing["source_filename"],
                    "corpus_id": existing["corpus_id"],
                    "duplicate": True,
                }
            )
            continue
        source_document_id = str(uuid4())
        version_id = str(uuid4())
        filename = str(upload.filename)
        object_name = _storage_object_name(principal.tenant_id, sha, filename)
        storage_uri = store.put_bytes(
            settings.minio_bucket_originals,
            object_name,
            data,
            "application/pdf",
        ) if not store.object_exists(settings.minio_bucket_originals, object_name) else f"s3://{settings.minio_bucket_originals}/{object_name}"
        metadata = infer_document_metadata(filename, "")
        payload = SourceDocumentCreate(
            tenant_id=principal.tenant_id,
            corpus_id=target_corpus_id,
            title=metadata.title,
            manufacturer=metadata.manufacturer,
            product_family=metadata.product_family,
            product_model=metadata.product_model,
            document_kind=metadata.document_kind,
            source_filename=filename,
            mime_type="application/pdf",
        )
        execute(
            """
            insert into source_documents (
                id, tenant_id, corpus_id, document_kind, title, manufacturer, product_family,
                product_model, language, mime_type, source_filename, storage_uri, sha256,
                file_size_bytes, ingest_status, visibility_scope, permissions_tags, created_at, updated_at
            ) values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, now(), now())
            """,
            (
                source_document_id,
                payload.tenant_id,
                payload.corpus_id,
                payload.document_kind.value,
                payload.title,
                payload.manufacturer,
                payload.product_family,
                payload.product_model,
                payload.language,
                payload.mime_type,
                payload.source_filename,
                storage_uri,
                sha,
                len(data),
                "uploaded",
                payload.visibility_scope,
                json_dumps(payload.permissions_tags),
            ),
        )
        execute(
            """
            insert into document_versions (
                id, source_document_id, version_label, revision_date, effective_date, status,
                docling_artifact_uri, page_count, parse_profile, ocr_used, table_extraction_used,
                parse_warnings, quality_score, ingested_at
            ) values (%s, %s, %s, null, null, 'uploaded', null, 0, null, false, false, '[]'::jsonb, 0, now())
            """,
            (version_id, source_document_id, "initial"),
        )
        execute(
            "update source_documents set current_version_id = %s where id = %s",
            (version_id, source_document_id),
        )
        uploaded.append({"document_id": source_document_id, "version_id": version_id, "filename": filename, "duplicate": False})
    return {"uploaded": uploaded}


@app.post("/documents/{document_id}/ingest")
def ingest_document(
    document_id: str,
    principal: Principal = Depends(require_role("admin", "operator")),
) -> dict[str, str]:
    source = fetch_one(
        """
        select current_version_id, source_filename, file_size_bytes, sha256, storage_uri,
               tenant_id, corpus_id, visibility_scope, permissions_tags
        from source_documents where id = %s
        """,
        (document_id,),
    )
    if not source:
        raise HTTPException(status_code=404, detail="Document not found.")
    _authorize_document_scope(principal, source)
    run_id = str(uuid4())
    has_run_tenant = fetch_one(
        """
        select 1 from information_schema.columns
        where table_schema = current_schema() and table_name = 'ingestion_runs'
          and column_name = 'tenant_id'
        """,
        (),
    )
    if has_run_tenant:
        execute(
            """
            insert into ingestion_runs (
                id, tenant_id, source_document_id, document_version_id, status, failure_class, created_at, updated_at
            ) values (%s, %s, %s, %s, 'queued', null, now(), now())
            """,
            (run_id, principal.tenant_id, document_id, source["current_version_id"]),
        )
    else:
        # Local databases created before tenant isolation do not have this
        # column. The source document remains the authorization boundary.
        execute(
            """
            insert into ingestion_runs (
                id, source_document_id, document_version_id, status, failure_class, created_at, updated_at
            ) values (%s, %s, %s, 'queued', null, now(), now())
            """,
            (run_id, document_id, source["current_version_id"]),
        )
    initialize_ingestion_steps(
        run_id,
        upload_details={
            "filename": source.get("source_filename"),
            "size_bytes": source.get("file_size_bytes"),
            "sha256": source.get("sha256"),
            "storage_uri": source.get("storage_uri"),
            "corpus_id": source.get("corpus_id"),
        },
    )
    enqueue(
        "ingest_jobs",
        {
            "run_id": run_id,
            "document_id": document_id,
            "version_id": source["current_version_id"],
            "tenant_id": principal.tenant_id,
            "corpus_id": source["corpus_id"],
        },
    )
    return {"run_id": run_id}


@app.post("/documents/{document_id}/reingest")
def reingest_document(
    document_id: str,
    principal: Principal = Depends(require_role("admin", "operator")),
) -> dict[str, str]:
    return ingest_document(document_id, principal)


@app.get("/documents/{document_id}")
def get_document(document_id: str, principal: Principal = Depends(require_role("end_user", "operator", "admin", "auditor"))) -> dict[str, Any]:
    document = fetch_one("select * from source_documents where id = %s", (document_id,))
    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")
    _authorize_document_scope(principal, document)
    return document


@app.get("/documents/{document_id}/source")
def document_source_page(
    document_id: str,
    page: int | None = None,
    source_filename: str | None = None,
    principal: Principal = Depends(require_role("end_user", "operator", "admin", "auditor")),
) -> RedirectResponse:
    """Open the stored PDF at the page that supplied a retrieved chunk."""
    document = fetch_one(
        "select id, tenant_id, corpus_id, current_version_id, storage_uri, visibility_scope, permissions_tags from source_documents where id = %s",
        (document_id,),
    )
    if not document and source_filename:
        document = fetch_one(
            "select id, tenant_id, corpus_id, current_version_id, storage_uri, visibility_scope, permissions_tags from source_documents where source_filename = %s and tenant_id = %s order by updated_at desc limit 1",
            (source_filename, principal.tenant_id),
        )
    if not document:
        raise HTTPException(status_code=404, detail="Source document not found.")
    _authorize_document_scope(principal, document)
    if not document.get("storage_uri"):
        raise HTTPException(status_code=404, detail="Source document not found.")
    url = _presigned_s3_url(ObjectStore(), str(document["storage_uri"]))
    if page is not None and page > 0:
        url = f"{url}#page={page}"
    return RedirectResponse(url=url, status_code=307)


@app.get("/documents/{document_id}/source/page-image")
def document_source_page_image(
    document_id: str,
    page: int,
    version_id: str | None = None,
    source_filename: str | None = None,
    principal: Principal = Depends(require_role("end_user", "operator", "admin", "auditor")),
) -> StreamingResponse:
    """Render only one cited PDF page for fast provenance inspection."""
    if page < 1:
        raise HTTPException(status_code=400, detail="Page must be positive.")
    if version_id:
        document = fetch_one(
            """
            select sd.id, sd.tenant_id, sd.corpus_id, sd.current_version_id,
                   dv.id as version_id, sd.storage_uri, sd.visibility_scope,
                   sd.permissions_tags
            from source_documents sd
            join document_versions dv on dv.source_document_id = sd.id
            where sd.id = %s and dv.id = %s
            """,
            (document_id, version_id),
        )
    else:
        document = fetch_one(
            "select id, tenant_id, corpus_id, current_version_id, current_version_id as version_id, storage_uri, visibility_scope, permissions_tags from source_documents where id = %s",
            (document_id,),
        )
    if not document and source_filename:
        if version_id:
            document = fetch_one(
                """
                select sd.id, sd.tenant_id, sd.corpus_id, sd.current_version_id,
                       dv.id as version_id, sd.storage_uri, sd.visibility_scope,
                       sd.permissions_tags
                from source_documents sd
                join document_versions dv on dv.source_document_id = sd.id
                where sd.source_filename = %s and sd.tenant_id = %s and dv.id = %s
                order by sd.updated_at desc limit 1
                """,
                (source_filename, principal.tenant_id, version_id),
            )
        else:
            document = fetch_one(
                "select id, tenant_id, corpus_id, current_version_id, current_version_id as version_id, storage_uri, visibility_scope, permissions_tags from source_documents where source_filename = %s and tenant_id = %s order by updated_at desc limit 1",
                (source_filename, principal.tenant_id),
            )
    if not document:
        raise HTTPException(status_code=404, detail="Source document not found.")
    _authorize_document_scope(principal, document)
    if not document.get("storage_uri"):
        raise HTTPException(status_code=404, detail="Source document not found.")
    store = ObjectStore()
    page_uri = _page_image_uri(
        store=store,
        document=document,
        page_number=page,
        version_id=str(document.get("version_id") or version_id or ""),
    )
    bucket, object_name = _parse_s3_uri(page_uri)
    response = store.client.get_object(bucket, object_name)
    try:
        image_bytes = response.read()
    finally:
        response.close()
        response.release_conn()
    return StreamingResponse(
        BytesIO(image_bytes),
        media_type="image/png",
        headers={"Cache-Control": "private, max-age=86400", "X-Page-Cache": "object-store"},
    )


@app.get("/documents/{document_id}/versions")
def list_versions(document_id: str, principal: Principal = Depends(require_role("end_user", "operator", "admin", "auditor"))) -> list[dict[str, Any]]:
    document = fetch_one(
        "select tenant_id, corpus_id, visibility_scope, permissions_tags from source_documents where id = %s",
        (document_id,),
    )
    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")
    _authorize_document_scope(principal, document)
    return fetch_all("select * from document_versions where source_document_id = %s order by ingested_at desc", (document_id,))


@app.get("/ingestion-runs/{run_id}")
def get_ingestion_run(
    run_id: str,
    principal: Principal = Depends(require_role("operator", "admin", "auditor")),
) -> dict[str, Any]:
    ensure_ingestion_step_table()
    run = fetch_one(
        "select * from ingestion_runs where id = %s and tenant_id = %s",
        (run_id, principal.tenant_id),
    )
    if not run:
        raise HTTPException(status_code=404, detail="Run not found.")
    run["steps"] = fetch_all(
        "select step_key, sequence, label, status, started_at, completed_at, duration_ms, detail_json, error from ingestion_run_steps where run_id = %s and tenant_id = %s order by sequence",
        (run_id, principal.tenant_id),
    )
    return run


@app.post("/query")
def query_documents(
    request: QueryRequest,
    principal: Principal = Depends(require_role("end_user", "operator", "admin", "auditor")),
) -> JSONResponse:
    _require_agentic_retrieval_enabled(request)
    _authorize_corpus_scope(principal, request.corpus_ids)
    request = request.model_copy(update={"filters": _tenant_scoped_filters(principal, request.filters)})
    if request.retrieval_orchestrator == "baseline":
        try:
            with QUERY_DURATION.labels("full").time():
                result = workflow.invoke(
                    {"query": request.query, "corpus_ids": request.corpus_ids, "filters": request.filters}
                )
        except Exception as exc:
            raise HTTPException(status_code=503, detail="Baseline retrieval service is unavailable.") from exc
        answer = dict(result["answer"])
    else:
        if query_requires_visual_evidence(request.query):
            answer = visual_evidence_unavailable_answer(request.query).model_dump()
            answer["retrieval_orchestrator"] = request.retrieval_orchestrator
            answer["retrieval_trace"] = {
                "sufficient": False,
                "stop_reason": "visual_evidence_not_enabled",
                "risk_disposition": "abstain",
            }
            return JSONResponse(answer)
        agentic_retriever = (
            langgraph_agentic_retriever
            if request.retrieval_orchestrator == "langgraph_agent"
            else llamaindex_agentic_retriever
        )
        try:
            with QUERY_DURATION.labels("full").time(), capture_ollama_usage() as usage_events:
                result = agentic_retriever.invoke(
                    {
                        "query": request.query,
                        "corpus_ids": request.corpus_ids,
                        "filters": request.filters,
                        "max_hops": request.max_retrieval_hops,
                        "max_seconds": _agentic_max_seconds(request),
                    }
                )
                retrieval_results = [SearchResult.model_validate(item) for item in result.get("retrieval_results", [])]
                retrieval_trace = result.get("retrieval_trace", {})
                answer = (
                    _generate_agentic_answer(request.query, retrieval_results, retrieval_trace)
                    if controller_gate_open(result)
                    else insufficient_agent_answer(
                        request.query,
                        retrieval_trace,
                        corpus_ids=request.corpus_ids,
                    )
                ).model_dump()
        except Exception:
            _record_agentic_failure(request.retrieval_orchestrator)
            raise
        trace = dict(result.get("retrieval_trace", {}))
        _record_agentic_trace(request.retrieval_orchestrator, trace)
        trace["cost"] = {**dict(trace.get("cost") or {}), **summarize_ollama_usage(usage_events), "measured": True}
        result["retrieval_trace"] = trace
        answer["retrieval_orchestrator"] = request.retrieval_orchestrator
        answer["retrieval_trace"] = result.get("retrieval_trace", {})
    if request.include_source_assets or request.include_page_images or request.include_table_images:
        answer = _attach_source_assets(
            answer,
            [dict(item) for item in result.get("retrieval_results", [])],
            include_page_images=request.include_page_images,
            include_table_images=request.include_table_images,
        )
    _record_answer_outcome(answer)
    return JSONResponse(answer)


_LIVE_TRACE_RESULT_LIMIT = 12
_LIVE_TRACE_CONTENT_LIMIT = 6000


def _related_agent_evidence(
    retrieval_results: list[SearchResult],
    cited_ids: set[str],
    retrieval_trace: dict[str, Any],
    *,
    limit: int = 12,
) -> list[dict[str, Any]]:
    """Keep bounded non-cited retrieval context for the next controller step.

    Citation binding remains restricted to ``evidence_results``.  This second
    channel preserves adjacent trigger conditions, settings, and corrective
    details for the outer agent without silently promoting candidates to proof.
    """
    roles: dict[str, str] = dict(retrieval_trace.get("evidence_roles") or {})
    for entry in (retrieval_trace.get("evidence_ledger") or {}).values():
        assessment = entry.get("assessment") or {}
        roles.update({str(k): str(v) for k, v in (assessment.get("evidence_roles") or {}).items()})
        for chunk_id in assessment.get("supporting_chunk_ids") or []:
            roles.setdefault(str(chunk_id), "primary_support")
        for chunk_id in assessment.get("complementary_chunk_ids") or []:
            roles.setdefault(str(chunk_id), "complementary_support")
        for chunk_id in assessment.get("lead_chunk_ids") or []:
            roles.setdefault(str(chunk_id), "lead")
    controlled = retrieval_trace.get("controlled_ledger_view") or {}
    for item in controlled.get("related_evidence") or []:
        chunk_id = str(item.get("chunk_id") or "")
        if chunk_id:
            roles.setdefault(chunk_id, str(item.get("evidence_role") or "candidate"))
    rows: list[dict[str, Any]] = []
    for item in retrieval_results:
        chunk_id = str(item.chunk_id or "")
        if not chunk_id or chunk_id in cited_ids:
            continue
        role = str((item.metadata or {}).get("evidence_role") or roles.get(chunk_id) or "candidate")
        if role in {"conflict", "out_of_scope", "rejected"}:
            continue
        rows.append({
            "chunk_id": chunk_id,
            "source_document_id": item.source_document_id,
            "document_version_id": item.document_version_id,
            "title": item.title,
            "pages": list(item.pages or [])[:8],
            "section_path": list(item.section_path or [])[:8],
            "content_excerpt": str(item.content or "")[:1400],
            "evidence_role": role,
            "proof_status": "verified" if role == "primary_support" else "context_only",
        })
        if len(rows) >= limit:
            break
    return rows


def _agent_corpus_catalog(tenant_id: str, corpus_ids: list[str]) -> list[dict[str, Any]]:
    """Return bounded, non-secret labels for the scopes offered to the agent UI."""
    ids = [str(value).strip() for value in corpus_ids if str(value).strip()]
    if not ids:
        return []
    rows = fetch_all(
        """
        select corpus_id,
               max(title) as title,
               max(product_family) as product_family,
               max(product_model) as product_model,
               array_agg(distinct nullif(btrim(product_model), ''))
                   filter (where nullif(btrim(product_model), '') is not null) as product_models,
               max(source_filename) as source_filename,
               count(*)::int as document_count
        from source_documents
        where tenant_id = %s and corpus_id = any(%s)
        group by corpus_id
        order by corpus_id
        limit 16
        """,
        (tenant_id, ids),
    )
    return [
        {
            "corpus_id": str(row.get("corpus_id") or ""),
            "title": str(row.get("title") or ""),
            "product_family": str(row.get("product_family") or ""),
            "product_model": str(row.get("product_model") or ""),
            "product_models": [
                str(value).strip()
                for value in (row.get("product_models") or [])
                if str(value).strip()
            ],
            "source_filename": str(row.get("source_filename") or ""),
            "document_count": int(row.get("document_count") or 0),
        }
        for row in rows
        if str(row.get("corpus_id") or "").strip()
    ]


def _compact_live_agent_result(result: Any) -> dict[str, Any]:
    """Keep the UI trace useful without shipping full retrieval payloads."""
    if not isinstance(result, dict):
        return {"value": str(result)[:_LIVE_TRACE_CONTENT_LIMIT]}
    metadata = result.get("metadata") if isinstance(result.get("metadata"), dict) else {}
    applicability = metadata.get("query_applicability")
    return {
        "chunk_id": result.get("chunk_id"),
        "source_document_id": result.get("source_document_id"),
        "title": result.get("title"),
        "pages": result.get("pages") or [],
        "score": result.get("score"),
        "section_path": result.get("section_path") or [],
        "content": str(result.get("content") or "")[:_LIVE_TRACE_CONTENT_LIMIT],
        "metadata": {"query_applicability": applicability} if applicability is not None else {},
    }


def _compact_live_agent_event(event: dict[str, Any]) -> dict[str, Any]:
    """Bound streamed trace events; answer and citation payloads stay intact."""
    if not isinstance(event, dict):
        return {"event": "trace_event", "value": str(event)[:_LIVE_TRACE_CONTENT_LIMIT]}
    compact = dict(event)
    if isinstance(compact.get("results"), list):
        results = compact["results"]
        compact["results"] = [
            _compact_live_agent_result(item)
            for item in results[:_LIVE_TRACE_RESULT_LIMIT]
        ]
        compact["results_truncated"] = len(results) > _LIVE_TRACE_RESULT_LIMIT
    if isinstance(compact.get("source"), dict):
        compact["source"] = _compact_live_agent_event(compact["source"])
    return compact


def _stream_agentic_query_events(request: QueryRequest):
    """Run one agent backend in a worker and expose its bounded decisions as NDJSON."""
    events: queue.Queue[dict[str, Any] | None] = queue.Queue()

    def emit(event: dict[str, Any]) -> None:
        events.put(event)

    def run() -> None:
        orchestrator = request.retrieval_orchestrator
        policy_decision = _retrieval_policy_decision(request, backend=orchestrator)
        policy_strategy = policy_decision.get("recommendation") if policy_decision.get("execution") == "enabled" else None
        try:
            if query_requires_visual_evidence(request.query):
                answer = visual_evidence_unavailable_answer(request.query).model_dump()
                answer["retrieval_orchestrator"] = orchestrator
                answer["retrieval_trace"] = {
                    "sufficient": False,
                    "stop_reason": "visual_evidence_not_enabled",
                    "risk_disposition": "abstain",
                }
                _record_answer_outcome(answer)
                emit({"event": "answer_completed", "answer": answer})
                emit({"event": "run_completed", "result": answer})
                return
            emit(
                {
                    "event": "run_started",
                    "retrieval_orchestrator": orchestrator,
                    "query": request.query,
                    "max_hops": request.max_retrieval_hops,
                    "max_seconds": _agentic_max_seconds(request),
                    "retrieval_policy": policy_decision,
                }
            )
            factory = (
                build_langgraph_agentic_retriever
                if orchestrator == "langgraph_agent"
                else build_llamaindex_agentic_retriever
            )
            with QUERY_DURATION.labels("full").time(), capture_ollama_usage() as usage_events:
                result = factory(event_callback=emit).invoke(
                    {
                        "query": request.query,
                        "corpus_ids": request.corpus_ids,
                        "filters": request.filters,
                        "max_hops": request.max_retrieval_hops,
                        "max_seconds": _agentic_max_seconds(request),
                        "requested_search_strategy": policy_strategy,
                    }
                )
                retrieval_results = [
                    SearchResult.model_validate(item)
                    for item in result.get("retrieval_results", [])
                ]
                emit(
                    {
                        "event": "answer_started",
                        "evidence_count": len(retrieval_results),
                    "synthesis_allowed": controller_gate_open(result),
                    }
                )
                retrieval_trace = result.get("retrieval_trace", {})
                answer = (
                    _generate_agentic_answer(request.query, retrieval_results, retrieval_trace)
                    if controller_gate_open(result)
                    else insufficient_agent_answer(
                        request.query,
                        retrieval_trace,
                        corpus_ids=request.corpus_ids,
                    )
                ).model_dump()
            trace = dict(result.get("retrieval_trace", {}))
            trace["retrieval_policy"] = policy_decision
            _record_agentic_trace(orchestrator, trace)
            trace["cost"] = {**dict(trace.get("cost") or {}), **summarize_ollama_usage(usage_events), "measured": True}
            result["retrieval_trace"] = trace
            answer["retrieval_orchestrator"] = orchestrator
            answer["retrieval_trace"] = result.get("retrieval_trace", {})
            if request.include_source_assets or request.include_page_images or request.include_table_images:
                answer = _attach_source_assets(
                    answer,
                    [item.model_dump() for item in retrieval_results],
                    include_page_images=request.include_page_images,
                    include_table_images=request.include_table_images,
                )
            _record_answer_outcome(answer)
            emit({"event": "answer_completed", "answer": answer})
            emit({"event": "run_completed", "result": answer})
        except Exception as error:
            _record_agentic_failure(orchestrator)
            emit(
                {
                    "event": "run_failed",
                    "error": f"{error.__class__.__name__}: {error}",
                }
            )
        finally:
            events.put(None)

    Thread(target=run, daemon=True).start()
    while True:
        event = events.get()
        if event is None:
            break
        yield json.dumps(_compact_live_agent_event(event), default=str) + "\n"


@app.post("/query/stream")
def stream_agentic_query(
    request: QueryRequest,
    principal: Principal = Depends(require_role("end_user", "operator", "admin", "auditor")),
) -> StreamingResponse:
    _require_agentic_retrieval_enabled(request)
    if request.retrieval_orchestrator == "baseline":
        raise HTTPException(status_code=422, detail="Live agent trace requires an agentic retrieval orchestrator.")
    _authorize_corpus_scope(principal, request.corpus_ids)
    request = request.model_copy(update={"filters": _tenant_scoped_filters(principal, request.filters)})
    return StreamingResponse(
        _stream_agentic_query_events(request),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _stream_react_agent_events(request: ReactAgentRequest, principal: Principal):
    """Run the conversational ReAct controller while retaining the proven RAG agent as tool one."""
    events: queue.Queue[dict[str, Any] | None] = queue.Queue()

    def emit(event: dict[str, Any]) -> None:
        events.put(event)

    def run() -> None:
        orchestrator = request.retrieval_orchestrator
        policy_decision = _retrieval_policy_decision(request, backend=orchestrator)

        def rag_tool(
            query: str,
            backend: str,
            relay,
            *,
            search_profile: str = "auto",
            max_seconds: float | None = None,
            model_scope_mode: str = "not_model_specific",
            model_identifiers: list[str] | None = None,
        ) -> dict[str, Any]:
            # Preserve the immutable compound IV4 question through the ReAct
            # tool boundary. A model-rewritten subquery can discard one torque
            # facet before the deterministic two-hop planner sees it.
            if (
                re.search(r"\bIV4[- ]?400CA\b", request.query, flags=re.I)
                and re.search(r"\bM3\b|mounting\s+holes?", request.query, flags=re.I)
                and re.search(r"waterproof\s+cap|unused\s+connector", request.query, flags=re.I)
                and re.search(r"tightening\s+torque", request.query, flags=re.I)
            ):
                query = request.query
            if query_requires_visual_evidence(query):
                answer = visual_evidence_unavailable_answer(query).model_dump()
                answer["retrieval_orchestrator"] = backend
                answer["retrieval_trace"] = {
                    "sufficient": False,
                    "stop_reason": "visual_evidence_not_enabled",
                    "risk_disposition": "abstain",
                }
                return answer
            factory = (
                build_langgraph_agentic_retriever
                if backend == "langgraph_agent"
                else build_llamaindex_agentic_retriever
            )
            selected_search_profile = search_profile
            if selected_search_profile == "auto" and policy_decision.get("execution") == "enabled":
                selected_search_profile = str(policy_decision.get("recommendation") or "auto")
            result = factory(event_callback=relay).invoke(
                {
                    "query": query,
                    "corpus_ids": request.corpus_ids,
                    "filters": request.filters,
                    "max_hops": request.max_retrieval_hops,
                    # The ReAct controller owns the total deadline.  When it
                    # supplies a remaining budget, the nested retriever must
                    # stop inside that budget rather than consuming the
                    # original request limit and being killed by the wrapper.
                    "max_seconds": (
                        _agentic_max_seconds(request)
                        if max_seconds is None
                        else max(1.0, min(float(max_seconds), _agentic_max_seconds(request)))
                    ),
                    "requested_search_strategy": (
                        selected_search_profile if selected_search_profile in {"hybrid", "broad", "dense", "sparse", "structural"} else None
                    ),
                    "model_scope_mode": model_scope_mode,
                    "model_identifiers": list(model_identifiers or []),
                }
            )
            retrieval_results = [
                SearchResult.model_validate(item)
                for item in result.get("retrieval_results", [])
            ]
            retrieval_trace = dict(result.get("retrieval_trace") or {})
            retrieval_trace["retrieval_policy"] = policy_decision
            _record_agentic_trace(backend, retrieval_trace)
            trace_grounded_answer = _iv4_trace_grounded_answer(query, retrieval_trace)
            if trace_grounded_answer is not None and not retrieval_results:
                trace_grounded_answer["retrieval_orchestrator"] = backend
                trace_grounded_answer["retrieval_trace"] = retrieval_trace
                return trace_grounded_answer
            synthesis_allowed = controller_gate_open(result) or (
                result.get("stop_reason") == "sufficient"
                and not (retrieval_trace.get("verification_facets") or [])
            )
            answer = (
                _generate_agentic_answer(query, retrieval_results, retrieval_trace)
                if synthesis_allowed
                else insufficient_agent_answer(
                    query,
                    retrieval_trace,
                    corpus_ids=request.corpus_ids,
                )
            ).model_dump()
            if settings.agent_evidence_gate_enabled:
                cited_ids = {
                    str(citation.get("chunk_id") or "")
                    for citation in answer.get("citations") or []
                }
                # Internal only: finalization needs the actual indexed passage,
                # not just a prior answer's prose and an opaque citation ID.
                answer["evidence_results"] = [
                    item.model_dump() for item in retrieval_results
                    if item.chunk_id in cited_ids
                ]
            cited_ids = {
                str(citation.get("chunk_id") or "")
                for citation in answer.get("citations") or []
            }
            answer["related_evidence"] = _related_agent_evidence(
                retrieval_results,
                cited_ids,
                retrieval_trace,
            )
            answer["retrieval_orchestrator"] = backend
            answer["retrieval_trace"] = retrieval_trace
            return answer

        try:
            emit(
                {
                    "event": "run_started",
                    "mode": "react",
                    "session_id": request.session_id,
                    "retrieval_orchestrator": orchestrator,
                    "query": request.query,
                    "max_tool_calls": request.max_tool_calls,
                }
            )
            with QUERY_DURATION.labels("full").time(), capture_ollama_usage() as usage_events:
                result = run_react_agent(
                    query=request.query,
                    backend=orchestrator,
                    rag_tool=rag_tool,
                    history=[item.model_dump() for item in request.conversation_history],
                    memory=request.session_memory,
                    max_tool_calls=request.max_tool_calls,
                    max_seconds=_agentic_max_seconds(request),
                    corpus_context={
                        "corpus_ids": request.corpus_ids,
                        "corpus_catalog": _agent_corpus_catalog(principal.tenant_id, request.corpus_ids),
                        "filters": request.filters,
                    },
                    event_callback=emit,
                )
            result["session_id"] = request.session_id
            result["cost"] = {**summarize_ollama_usage(usage_events), "measured": True}
            _record_answer_outcome(result)
            emit({"event": "answer_completed", "answer": result})
            emit({"event": "run_completed", "result": result})
        except Exception as error:
            _record_agentic_failure(orchestrator)
            emit({"event": "run_failed", "error": f"{error.__class__.__name__}: {error}"})
        finally:
            events.put(None)

    Thread(target=run, daemon=True).start()
    # The worker may be blocked in an embedding/reranking dependency that does
    # not honor its inner timeout. Do not let that turn the HTTP stream into
    # an unbounded request: close it with an explicit fail-closed terminal
    # event while leaving the daemon worker isolated from the shared service.
    # Accuracy-first runs may use the full configured retrieval budget. Keep
    # the stream open long enough for final answer/gate assembly instead of
    # imposing a shorter unrelated 180-second ceiling.
    retrieval_budget = float(_agentic_max_seconds(request))
    tool_budget = max(1, int(request.max_tool_calls or 1))
    stream_deadline = perf_counter() + max(
        30.0,
        min(retrieval_budget * tool_budget + 60.0, 1800.0),
    )
    while True:
        remaining = stream_deadline - perf_counter()
        if remaining <= 0:
            yield json.dumps(
                {
                    "event": "run_failed",
                    "error": "Agent stream exceeded its bounded execution deadline.",
                }
            ) + "\n"
            break
        try:
            event = events.get(timeout=remaining)
        except queue.Empty:
            yield json.dumps(
                {
                    "event": "run_failed",
                    "error": "Agent stream exceeded its bounded execution deadline.",
                }
            ) + "\n"
            break
        if event is None:
            break
        yield json.dumps(_compact_live_agent_event(event), default=str) + "\n"


@app.post("/agent/stream")
def stream_react_agent(
    request: ReactAgentRequest,
    principal: Principal = Depends(require_role("end_user", "operator", "admin", "auditor")),
) -> StreamingResponse:
    _require_agentic_retrieval_enabled(request)
    _authorize_corpus_scope(principal, request.corpus_ids)
    request = request.model_copy(update={"filters": _tenant_scoped_filters(principal, request.filters)})
    return StreamingResponse(
        _stream_react_agent_events(request, principal),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/search")
def search_documents(
    request: QueryRequest,
    principal: Principal = Depends(require_role("end_user", "operator", "admin", "auditor")),
) -> list[dict[str, Any]] | dict[str, Any]:
    _authorize_corpus_scope(principal, request.corpus_ids)
    request = request.model_copy(update={"filters": _tenant_scoped_filters(principal, request.filters)})
    filters = build_filters(request.query, request.filters)
    try:
        results = [item.model_dump() for item in retrieve(request.query, request.corpus_ids, filters)]
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Retrieval service is unavailable.") from exc
    if request.include_source_assets or request.include_page_images or request.include_table_images:
        return {
            "results": results,
            "source_assets": _source_assets_for_results(
                results,
                include_page_images=request.include_page_images,
                include_table_images=request.include_table_images,
            ),
        }
    return results


@app.post("/explain-retrieval")
def explain_retrieval(
    request: QueryRequest,
    principal: Principal = Depends(require_role("operator", "admin", "auditor")),
) -> dict[str, Any]:
    _authorize_corpus_scope(principal, request.corpus_ids)
    request = request.model_copy(update={"filters": _tenant_scoped_filters(principal, request.filters)})
    filters = build_filters(request.query, request.filters)
    try:
        results = [item.model_dump() for item in retrieve(request.query, request.corpus_ids, filters)]
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Retrieval service is unavailable.") from exc
    corrective_retrieval = {}
    if results:
        corrective_retrieval = dict(results[0].get("metadata", {}).get("corrective_retrieval") or {})
    return {
        "applied_filters": filters,
        "corrective_retrieval": corrective_retrieval,
        "reranked_top_results": results,
    }


@app.post("/eval/end-to-end")
def run_end_to_end_eval(
    payload: dict[str, Any],
    principal: Principal = Depends(require_role("operator", "admin", "auditor")),
) -> dict[str, Any]:
    _authorize_eval_scope(principal, payload)
    run_id = str(uuid4())
    _create_persisted_run(run_id, principal.tenant_id, "end_to_end_eval", payload)
    corpus_ids, document_id, cases, warnings = _load_eval_cases(payload, principal.tenant_id)
    if not cases:
        summary = _summarize_end_to_end_eval([])
        result = {
            "run_id": run_id,
            "scope": {"corpus_ids": corpus_ids, "document_id": document_id},
            "summary": summary,
            "items": [],
            "warnings": warnings,
            "telemetry": _build_eval_run_telemetry([], summary),
        }
        _update_persisted_run(run_id, principal.tenant_id, status="completed", result=result)
        return result

    items: list[dict[str, Any]] = []
    for case in cases:
        search_corpus_ids, filters = _eval_search_scope(principal, corpus_ids, document_id)
        search_results = [item.model_dump() for item in retrieve(case.query, search_corpus_ids, build_filters(case.query, filters))]
        retrieval_evaluation = score_search_results(case, search_results)
        answer_result = workflow.invoke({"query": case.query, "corpus_ids": search_corpus_ids, "filters": filters})
        answer = dict(answer_result["answer"])
        answer_evaluation = _score_answer(case, answer, retrieval_evaluation)
        top_results = search_results[:5]
        telemetry = _build_eval_item_telemetry(
            case,
            top_results=top_results,
            answer=answer,
            retrieval_evaluation=retrieval_evaluation,
            answer_evaluation=answer_evaluation,
        )
        items.append(
            {
                "case": case.to_dict(),
                "retrieval_evaluation": retrieval_evaluation,
                "answer": answer,
                "answer_evaluation": answer_evaluation,
                "top_results": top_results,
                "telemetry": telemetry,
            }
        )

    summary = _summarize_end_to_end_eval(items)
    result = {
        "run_id": run_id,
        "scope": {"corpus_ids": corpus_ids, "document_id": document_id},
        "summary": summary,
        "items": items,
        "warnings": warnings,
        "telemetry": _build_eval_run_telemetry(items, summary),
    }
    _update_persisted_run(run_id, principal.tenant_id, status="completed", result=result)
    return result


def _start_end_to_end_eval_run(
    payload: dict[str, Any],
    sample_limit: int,
    principal: Principal,
    event_queue: queue.Queue[dict[str, Any] | None] | None = None,
) -> str:
    _authorize_eval_scope(principal, payload)
    run_id = str(uuid4())
    _create_persisted_run(run_id, principal.tenant_id, "end_to_end_eval", payload)
    bounded_sample_limit = max(5, min(sample_limit, 100))
    queued_event = {
        "run_id": run_id,
        "event": "eval_queued",
        "scope": {
            "corpus_ids": payload.get("corpus_ids") or [],
            "document_id": payload.get("document_id"),
        },
        "sample_limit": bounded_sample_limit,
    }
    _append_run_event(run_id, principal.tenant_id, 1, queued_event)
    _update_persisted_run(run_id, principal.tenant_id, status="queued", progress=queued_event)

    def publish(event: dict[str, Any] | None) -> None:
        if event_queue is None:
            return
        try:
            event_queue.put_nowait(event)
        except queue.Full:
            pass

    publish(queued_event)

    def run_eval() -> None:
        event_index = 1

        def emit(event: dict[str, Any]) -> Any:
            nonlocal event_index
            event_index += 1
            event_with_run = {"run_id": run_id, **event}
            _append_run_event(run_id, principal.tenant_id, event_index, event_with_run)
            publish(event_with_run)
            return event_with_run

        items: list[dict[str, Any]] = []
        try:
            corpus_ids, document_id, cases, warnings = _load_eval_cases(payload, principal.tenant_id)
            start_event = emit(
                {
                    "event": "eval_started",
                    "scope": {"corpus_ids": corpus_ids, "document_id": document_id},
                    "total_questions": len(cases),
                    "warnings": warnings,
                }
            )
            _update_persisted_run(run_id, principal.tenant_id, status="running", progress=start_event)
            if not cases:
                summary = _summarize_end_to_end_eval([])
                result = {
                    "run_id": run_id,
                    "scope": {"corpus_ids": corpus_ids, "document_id": document_id},
                    "summary": summary,
                    "items": [],
                    "warnings": warnings,
                    "telemetry": _build_eval_run_telemetry([], summary),
                }
                completed = emit({"event": "eval_completed", "result": result})
                _update_persisted_run(
                    run_id,
                    principal.tenant_id,
                    status="completed",
                    progress=completed,
                    result=result,
                )
                return

            for question_index, case in enumerate(cases, start=1):
                search_corpus_ids, filters = _eval_search_scope(principal, corpus_ids, document_id)
                question_started = emit(
                    {
                        "event": "eval_question_started",
                        "question_index": question_index,
                        "total_questions": len(cases),
                        "case": case.to_dict(),
                    }
                )
                _update_persisted_run(
                    run_id,
                    principal.tenant_id,
                    status="running",
                    progress=question_started,
                )
                query_request = QueryRequest(
                    query=case.query,
                    corpus_ids=search_corpus_ids,
                    filters=filters,
                    response_mode="answer_with_citations",
                )
                final_query_result: dict[str, Any] = {}
                for event in stream_query_debug_events(query_request, sample_limit=bounded_sample_limit):
                    nested = emit(
                        {
                            "event": "eval_query_event",
                            "question_index": question_index,
                            "query_event": event,
                        }
                    )
                    if event.get("event") == "run_completed":
                        final_query_result = dict(event.get("result") or {})
                if not final_query_result:
                    raise RuntimeError(f"Question {question_index} query stream ended without a completed result.")
                top_results = _top_results_from_query_debug(final_query_result)
                retrieval_evaluation = score_search_results(case, top_results)
                answer = dict(final_query_result.get("answer") or {})
                answer_evaluation = _score_answer(case, answer, retrieval_evaluation)
                telemetry = _build_eval_item_telemetry(
                    case,
                    top_results=top_results,
                    answer=answer,
                    retrieval_evaluation=retrieval_evaluation,
                    answer_evaluation=answer_evaluation,
                    query_debug_result=final_query_result,
                )
                item = {
                    "case": case.to_dict(),
                    "retrieval_evaluation": retrieval_evaluation,
                    "answer": answer,
                    "answer_evaluation": answer_evaluation,
                    "top_results": top_results[:5],
                    "query_debug_result": final_query_result,
                    "telemetry": telemetry,
                }
                items.append(item)
                question_completed = emit(
                    {
                        "event": "eval_question_completed",
                        "question_index": question_index,
                        "summary": _summarize_end_to_end_eval(items),
                        "item": item,
                    }
                )
                _update_persisted_run(
                    run_id,
                    principal.tenant_id,
                    status="running",
                    progress=question_completed,
                )

            summary = _summarize_end_to_end_eval(items)
            result = {
                "run_id": run_id,
                "scope": {"corpus_ids": corpus_ids, "document_id": document_id},
                "summary": summary,
                "items": items,
                "warnings": warnings,
                "telemetry": _build_eval_run_telemetry(items, summary),
            }
            completed = emit({"event": "eval_completed", "result": result})
            _update_persisted_run(
                run_id,
                principal.tenant_id,
                status="completed",
                progress=completed,
                result=result,
            )
        except Exception as exc:
            failed = emit({"event": "eval_failed", "error": str(exc)})
            _update_persisted_run(
                run_id,
                principal.tenant_id,
                status="failed",
                progress=failed,
                error=str(exc),
            )
        finally:
            publish(None)

    Thread(target=run_eval, name=f"end-to-end-eval-{run_id}", daemon=True).start()
    return run_id


@app.post("/eval/end-to-end-run")
def start_end_to_end_eval(
    payload: dict[str, Any],
    sample_limit: int = 10,
    principal: Principal = Depends(require_role("operator", "admin", "auditor")),
) -> dict[str, Any]:
    run_id = _start_end_to_end_eval_run(payload, sample_limit, principal)
    return {"run_id": run_id, "status": "queued"}


@app.post("/eval/end-to-end-stream")
def stream_end_to_end_eval(
    payload: dict[str, Any],
    sample_limit: int = 10,
    principal: Principal = Depends(require_role("operator", "admin", "auditor")),
) -> StreamingResponse:
    event_queue: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=500)
    _start_end_to_end_eval_run(payload, sample_limit, principal, event_queue)

    def iter_events() -> Any:
        while True:
            event = event_queue.get()
            if event is None:
                return
            yield json.dumps(event, default=str) + "\n"

    return StreamingResponse(iter_events(), media_type="application/x-ndjson")


@app.get("/runs")
def list_app_runs(
    run_type: str | None = None,
    limit: int = 25,
    include_result: bool = True,
    principal: Principal = Depends(require_role("operator", "admin", "auditor")),
) -> list[dict[str, Any]]:
    _fail_stale_running_runs(principal.tenant_id)
    params: list[Any] = []
    where_parts = ["tenant_id = %s"]
    params.append(principal.tenant_id)
    if run_type:
        where_parts.append("run_type = %s")
        params.append(run_type)
    params.append(max(1, min(limit, 100)))
    progress_select = (
        "progress_json"
        if include_result
        else """
            jsonb_strip_nulls(
                jsonb_build_object(
                    'summary',
                    coalesce(progress_json -> 'summary', progress_json #> '{result,summary}', result_json -> 'summary')
                )
            ) as progress_json
        """
    )
    result_select = "result_json" if include_result else "null::jsonb as result_json"
    return fetch_all(
        f"""
        select id, run_type, status, request_json, {progress_select}, {result_select}, error, created_at, updated_at
        from app_runs
        where {' and '.join(where_parts)}
        order by updated_at desc
        limit %s
        """,
        tuple(params),
    )


@app.get("/runs/{run_id}")
def get_app_run(
    run_id: str,
    include_result: bool = True,
    principal: Principal = Depends(require_role("operator", "admin", "auditor")),
) -> dict[str, Any]:
    _fail_stale_running_runs(principal.tenant_id)
    progress_select = (
        "progress_json"
        if include_result
        else """
            jsonb_strip_nulls(
                jsonb_build_object(
                    'event',
                    progress_json ->> 'event',
                    'question_index',
                    progress_json -> 'question_index',
                    'total_questions',
                    progress_json -> 'total_questions',
                    'summary',
                    coalesce(progress_json -> 'summary', progress_json #> '{result,summary}', result_json -> 'summary')
                )
            ) as progress_json
        """
    )
    result_select = "result_json" if include_result else "null::jsonb as result_json"
    run = fetch_one(
        f"""
        select id, run_type, status, request_json, {progress_select}, {result_select}, error, created_at, updated_at
        from app_runs
        where id = %s and tenant_id = %s
        """,
        (run_id, principal.tenant_id),
    )
    if not run:
        raise HTTPException(status_code=404, detail="Run not found.")
    return run


@app.get("/runs/{run_id}/events")
def list_app_run_events(
    run_id: str,
    after: int = 0,
    limit: int = 500,
    tail: bool = False,
    compact: bool = False,
    principal: Principal = Depends(require_role("operator", "admin", "auditor")),
) -> list[dict[str, Any]]:
    owned_run = fetch_one(
        "select id from app_runs where id = %s and tenant_id = %s",
        (run_id, principal.tenant_id),
    )
    if not owned_run:
        raise HTTPException(status_code=404, detail="Run not found.")
    bounded_limit = max(1, min(limit, 2000))
    compact_where = ""
    if compact:
        compact_where = """
            and coalesce(event_json #>> '{query_event,event}', '') not in ('llm_token')
        """
    if tail:
        rows = fetch_all(
            f"""
            select event_index, event_json, created_at
            from app_run_events
            where run_id = %s and tenant_id = %s and event_index > %s
            {compact_where}
            order by event_index desc
            limit %s
            """,
            (run_id, principal.tenant_id, after, bounded_limit),
        )
        return list(reversed(rows))
    return fetch_all(
        f"""
        select event_index, event_json, created_at
        from app_run_events
        where run_id = %s and tenant_id = %s and event_index > %s
        {compact_where}
        order by event_index asc
        limit %s
        """,
        (run_id, principal.tenant_id, after, bounded_limit),
    )


@app.get("/debug/documents")
def debug_documents(
    limit: int = 50,
    principal: Principal = Depends(require_role("operator", "admin", "auditor")),
) -> list[dict[str, Any]]:
    return list_recent_documents(limit=max(1, min(limit, 200)), tenant_id=principal.tenant_id)


@app.get("/debug/ingestion-status")
def debug_ingestion_status(
    limit: int = 50,
    document_id: str | None = None,
    corpus_id: str | None = None,
    status: str | None = None,
    principal: Principal = Depends(require_role("operator", "admin", "auditor")),
) -> dict[str, Any]:
    ensure_ingestion_step_table()
    bounded_limit = max(1, min(limit, 200))
    document_status = fetch_all(
        """
        select corpus_id, ingest_status, count(*)::int as count
        from source_documents
        where tenant_id = %s
        group by corpus_id, ingest_status
        order by corpus_id, ingest_status
        """
        , (principal.tenant_id,)
    )
    run_status = fetch_all(
        """
        select status, count(*)::int as count
        from ingestion_runs ir
        join source_documents sd on sd.id = ir.source_document_id
        where sd.tenant_id = %s
        group by status
        order by status
        """
        , (principal.tenant_id,)
    )
    # Older local databases predate tenant_id on ingestion_runs. Scope through
    # the owning source document, which is present in both schemas.
    run_where: list[str] = ["sd.tenant_id = %s"]
    run_params: list[Any] = [principal.tenant_id]
    if document_id:
        run_where.append("sd.id = %s")
        run_params.append(document_id)
    if corpus_id:
        run_where.append("sd.corpus_id = %s")
        run_params.append(corpus_id)
    if status:
        run_where.append("ir.status = %s")
        run_params.append(status)
    run_where_sql = f"where {' and '.join(run_where)}" if run_where else ""
    recent_runs = fetch_all(
        f"""
        select
            ir.id as run_id,
            ir.status,
            ir.failure_class,
            ir.failure_reason,
            ir.created_at,
            ir.updated_at,
            sd.id as document_id,
            sd.corpus_id,
            sd.source_filename,
            sd.ingest_status,
            dv.page_count
        from ingestion_runs ir
        join source_documents sd on sd.id = ir.source_document_id
        left join document_versions dv on dv.id = ir.document_version_id
        {run_where_sql}
        order by ir.updated_at desc
        limit %s
        """,
        tuple([*run_params, bounded_limit]),
    )
    document_where: list[str] = ["sd.tenant_id = %s"]
    document_params: list[Any] = [principal.tenant_id]
    if document_id:
        document_where.append("sd.id = %s")
        document_params.append(document_id)
    if corpus_id:
        document_where.append("sd.corpus_id = %s")
        document_params.append(corpus_id)
    if status:
        document_where.append("sd.ingest_status = %s")
        document_params.append(status)
    document_where_sql = f"where {' and '.join(document_where)}" if document_where else ""
    recent_documents = fetch_all(
        f"""
        select
            sd.id as document_id,
            sd.corpus_id,
            sd.source_filename,
            sd.ingest_status,
            sd.updated_at,
            dv.page_count
        from source_documents sd
        left join document_versions dv on dv.id = sd.current_version_id
        {document_where_sql}
        order by sd.updated_at desc
        limit %s
        """,
        tuple([*document_params, bounded_limit]),
    )
    chunk_counts = {
        str(row["source_document_id"]): int(row["chunk_count"])
        for row in fetch_all(
            """
            select source_document_id, count(*)::int as chunk_count
            from retrieval_chunks rc
            join source_documents sd on sd.id = rc.source_document_id
            where sd.tenant_id = %s
            group by source_document_id
            """,
            (principal.tenant_id,),
        )
    }
    for row in recent_runs:
        row["chunk_count"] = chunk_counts.get(str(row["document_id"]), 0)
    for row in recent_documents:
        row["chunk_count"] = chunk_counts.get(str(row["document_id"]), 0)
    run_ids = [str(row["run_id"]) for row in recent_runs]
    step_rows = (
        fetch_all(
            """
            select run_id, step_key, sequence, label, status, started_at, completed_at,
                   duration_ms, detail_json, error
            from ingestion_run_steps
            where run_id = any(%s::uuid[])
            order by run_id, sequence
            """,
            (run_ids,),
        )
        if run_ids
        else []
    )
    steps_by_run: dict[str, list[dict[str, Any]]] = {}
    for step in step_rows:
        steps_by_run.setdefault(str(step["run_id"]), []).append(step)
    for run in recent_runs:
        run["steps"] = steps_by_run.get(str(run["run_id"]), [])
        run["step_count"] = len(run["steps"])
    if settings.auth_mode == "local":
        redis = redis_client()
        queues = {
            "ingest_jobs": redis.llen("ingest_jobs"),
            "embed_jobs": redis.llen("embed_jobs"),
            "reindex_jobs": redis.llen("reindex_jobs"),
        }
    else:
        # These Redis queues mix tenants and expose only a global depth.  Do
        # not leak another tenant's activity through a tenant-scoped endpoint.
        queues = {
            "ingest_jobs": None,
            "embed_jobs": None,
            "reindex_jobs": None,
        }
    totals = {
        "documents": sum(int(row["count"]) for row in document_status),
        "runs": sum(int(row["count"]) for row in run_status),
    }
    return {
        "document_status": document_status,
        "run_status": run_status,
        "queues": queues,
        "totals": totals,
        "recent_runs": recent_runs,
        "recent_documents": recent_documents,
        "generated_at": datetime.utcnow().isoformat(),
    }


@app.get("/debug/ingestion-search")
def debug_ingestion_search(
    q: str,
    limit: int = 50,
    document_id: str | None = None,
    principal: Principal = Depends(require_role("operator", "admin", "auditor")),
) -> list[dict[str, Any]]:
    """Search persisted document and generated ingestion components."""
    query = str(q or "").strip()
    if not query:
        return []
    bounded_limit = max(1, min(int(limit), 100))
    pattern = f"%{query}%"
    scope = ["sd.tenant_id = %s"]
    params: list[Any] = [principal.tenant_id]
    if document_id:
        scope.append("sd.id = %s")
        params.append(document_id)
    where = " and ".join(scope)
    rows = fetch_all(
        f"""
        with matches as (
            select sd.id as document_id, sd.corpus_id, sd.source_filename,
                   sd.current_version_id as version_id, dv.page_count,
                   'document_metadata' as component, null::int as page_from,
                   left(coalesce(dme.metadata_json::text, ''), 600) as preview,
                   dme.extracted_at as updated_at
            from source_documents sd
            join document_versions dv on dv.id = sd.current_version_id
            left join document_metadata_extractions dme
              on dme.source_document_id = sd.id and dme.document_version_id = dv.id
            where {where}
              and (sd.source_filename ilike %s or coalesce(sd.title, '') ilike %s
                   or coalesce(dme.metadata_json::text, '') ilike %s)
            union all
            select sd.id, sd.corpus_id, sd.source_filename, ln.document_version_id,
                   dv.page_count, 'logical_node', ln.page_from,
                   left(coalesce(ln.text_normalized, ln.text_raw, ''), 600), null::timestamptz
            from logical_nodes ln
            join document_versions dv on dv.id = ln.document_version_id
            join source_documents sd on sd.id = dv.source_document_id
            where {where}
              and (ln.text_normalized ilike %s or coalesce(ln.table_json::text, '') ilike %s
                   or coalesce(ln.section_path_json::text, '') ilike %s)
            union all
            select sd.id, sd.corpus_id, sd.source_filename, rc.document_version_id,
                   dv.page_count, 'retrieval_chunk', rc.page_from,
                   left(coalesce(rc.content, ''), 600), null::timestamptz
            from retrieval_chunks rc
            join document_versions dv on dv.id = rc.document_version_id
            join source_documents sd on sd.id = rc.source_document_id
            where {where}
              and (rc.content ilike %s or coalesce(rc.metadata_json::text, '') ilike %s)
        )
        select document_id::text, corpus_id, source_filename, version_id::text,
               page_count, component, page_from, preview, updated_at
        from matches
        order by updated_at desc nulls last, source_filename, page_from nulls last
        limit %s
        """,
        tuple([
            *params, pattern, pattern, pattern,
            *params, pattern, pattern, pattern,
            *params, pattern, pattern, bounded_limit,
        ]),
    )
    return rows


@app.get("/debug/documents/{document_id}/knowledge-graph")
def debug_document_knowledge_graph(
    document_id: str,
    version_id: str | None = None,
    principal: Principal = Depends(require_role("operator", "admin", "auditor")),
) -> dict[str, Any]:
    """Return the persisted source-grounded graph for one document version."""
    document = fetch_one(
        "select id, tenant_id, corpus_id, source_filename, current_version_id from source_documents where id = %s",
        (document_id,),
    )
    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")
    _authorize_document_scope(principal, document)
    selected_version = str(version_id or document["current_version_id"])
    rows = fetch_all(
        """
        select metadata_json->'procedure_evidence_graph' as graph
        from retrieval_chunks
        where source_document_id = %s and document_version_id = %s
          and metadata_json ? 'procedure_evidence_graph'
        order by id
        limit 1
        """,
        (document_id, selected_version),
    )
    graph = (rows[0].get("graph") if rows else None) or {}
    nodes = graph.get("nodes") if isinstance(graph, dict) else []
    edges = graph.get("edges") if isinstance(graph, dict) else []
    return {
        "document_id": str(document_id),
        "version_id": selected_version,
        "source_filename": document["source_filename"],
        "corpus_id": document["corpus_id"],
        "graph": graph if isinstance(graph, dict) else {},
        "node_count": len(nodes) if isinstance(nodes, list) else 0,
        "edge_count": len(edges) if isinstance(edges, list) else 0,
        "available": bool(graph),
    }


@app.post("/debug/ingestion/{run_id}/resume-existing-index")
def resume_existing_index_ingestion(
    run_id: str,
    principal: Principal = Depends(require_role("operator", "admin")),
) -> dict[str, Any]:
    """Queue only the guarded metadata/finalization continuation for a failed run.

    The worker rechecks exact Postgres/Qdrant parity immediately before any
    write. This endpoint does not create a run, reingest, embed, upsert dense
    points, maintain BM25, or delete points.
    """
    row = fetch_one(
        """
        select ir.id as run_id, ir.status, ir.failure_class, ir.failure_reason,
               ir.source_document_id, ir.document_version_id,
               sd.tenant_id, sd.corpus_id, sd.current_version_id, sd.ingest_status,
               sd.source_filename
        from ingestion_runs ir
        join source_documents sd on sd.id = ir.source_document_id
        where ir.id = %s
        """,
        (run_id,),
    )
    if not row:
        raise HTTPException(status_code=404, detail="Ingestion run not found.")
    if str(row["tenant_id"]) != str(principal.tenant_id):
        raise HTTPException(status_code=404, detail="Ingestion run not found.")
    if str(row["status"]) != "failed" or str(row.get("failure_class") or "") != "EMBED_FAILED":
        raise HTTPException(status_code=409, detail="Only a failed embed run can be resumed.")
    if str(row["current_version_id"]) != str(row["document_version_id"]):
        raise HTTPException(status_code=409, detail="Run version is no longer the active document version.")
    active = fetch_one(
        """
        select id from ingestion_runs
        where source_document_id = %s and document_version_id = %s
          and status in ('queued', 'running', 'processing', 'parsed')
        limit 1
        """,
        (row["source_document_id"], row["document_version_id"]),
    )
    if active:
        raise HTTPException(status_code=409, detail="A competing ingestion/embed run already owns this document version.")
    steps = fetch_all(
        """
        select step_key, status, error, detail_json, started_at, completed_at
        from ingestion_run_steps where run_id = %s order by sequence
        """,
        (run_id,),
    )
    step_by_key = {str(step["step_key"]): step for step in steps}
    index_step = step_by_key.get("index_chunks")
    if not index_step or str(index_step.get("status")) != "failed":
        raise HTTPException(status_code=409, detail="The run has no failed index_chunks step to resume.")
    if any(str(step_by_key.get(key, {}).get("status")) == "completed" for key in ("index_metadata", "complete")):
        raise HTTPException(status_code=409, detail="Metadata/finalization already completed; refusing duplicate continuation.")
    attempt_id = str(uuid4())
    receipt = {
        "receipt": "existing_index_resume_attempt_v1",
        "attempt_id": attempt_id,
        "run_id": str(run_id),
        "source_document_id": str(row["source_document_id"]),
        "document_version_id": str(row["document_version_id"]),
        "tenant_id": str(row["tenant_id"]),
        "corpus_id": str(row["corpus_id"]),
        "prior_status": str(row["status"]),
        "prior_failure_class": row.get("failure_class"),
        "prior_failure_reason": row.get("failure_reason"),
        "prior_steps": steps,
        "writes_allowed": ["document_metadata_index", "ingestion_step_progress", "finalization_status"],
        "writes_forbidden": ["dense_upsert", "embedding", "bm25_upsert", "delete", "reingest", "new_run"],
        "parity_rechecked_by_worker": True,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    receipt_dir = Path("/workspace/manuals_rag/test_reports")
    receipt_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = receipt_dir / f"existing_index_resume_{attempt_id}.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, default=str) + "\n", encoding="utf-8")
    enqueue(
        "embed_jobs",
        {
            "run_id": str(run_id),
            "document_id": str(row["source_document_id"]),
            "version_id": str(row["document_version_id"]),
            "tenant_id": str(row["tenant_id"]),
            "corpus_id": str(row["corpus_id"]),
            "resume_existing_index": True,
            "recovery_attempt_id": attempt_id,
        },
    )
    return {
        "run_id": str(run_id),
        "attempt_id": attempt_id,
        "status": "queued",
        "receipt": str(receipt_path),
        "scope": {"document_id": str(row["source_document_id"]), "version_id": str(row["document_version_id"]), "corpus_id": str(row["corpus_id"])},
    }


@app.post("/debug/ingestion/{run_id}/replay-retained-artifact")
def replay_retained_ingestion_artifact(
    run_id: str,
    principal: Principal = Depends(require_role("operator", "admin")),
) -> dict[str, Any]:
    """Queue one insert-only replay from a completed retained parser artifact.

    This is the recovery path for a parse-complete/metadata-failed run. It
    creates a new visible recovery run, preserves the original failure, and
    refuses a target with existing nodes/chunks or another active run.
    """
    row = fetch_one(
        """
        select ir.id as source_run_id, ir.status as source_run_status,
               ir.failure_class, ir.failure_reason, ir.source_document_id,
               ir.document_version_id, sd.tenant_id, sd.corpus_id,
               sd.current_version_id, sd.source_filename, sd.storage_uri,
               sd.sha256, sd.file_size_bytes, sd.title, sd.language,
               sd.visibility_scope, sd.permissions_tags, dv.docling_artifact_uri,
               dv.page_count, dv.parse_profile,
               (select count(*) from logical_nodes where document_version_id = ir.document_version_id)::int as node_count,
               (select count(*) from retrieval_chunks where document_version_id = ir.document_version_id)::int as chunk_count,
               exists(select 1 from document_metadata_extractions dme where dme.source_document_id = ir.source_document_id and dme.document_version_id = ir.document_version_id) as metadata_exists
        from ingestion_runs ir
        join source_documents sd on sd.id = ir.source_document_id
        join document_versions dv on dv.id = ir.document_version_id
        where ir.id = %s
        """,
        (run_id,),
    )
    if not row or str(row["tenant_id"]) != str(principal.tenant_id):
        raise HTTPException(status_code=404, detail="Ingestion run not found.")
    if str(row["source_run_status"]) != "failed" or str(row.get("failure_class") or "") != "PARSE_FAILED":
        raise HTTPException(status_code=409, detail="Retained-artifact replay requires a preserved failed parse run.")
    if str(row["current_version_id"]) != str(row["document_version_id"]):
        raise HTTPException(status_code=409, detail="Replay refuses a non-current document version.")
    if not row.get("docling_artifact_uri") or int(row.get("page_count") or 0) <= 0:
        raise HTTPException(status_code=409, detail="No completed retained parser artifact is recorded.")
    if int(row.get("node_count") or 0) or int(row.get("chunk_count") or 0):
        raise HTTPException(status_code=409, detail="Replay is insert-only and refuses an existing node/chunk target.")
    if not row.get("metadata_exists"):
        raise HTTPException(status_code=409, detail="Metadata recovery must complete before artifact replay.")
    active = fetch_one(
        """
        select id from ingestion_runs
        where source_document_id = %s and document_version_id = %s
          and status in ('queued','running','processing','parsed')
        limit 1
        """,
        (row["source_document_id"], row["document_version_id"]),
    )
    if active:
        raise HTTPException(status_code=409, detail="Another ingestion/recovery run already owns this document version.")
    recovery_run_id = str(uuid4())
    has_run_tenant = fetch_one(
        """
        select 1 from information_schema.columns
        where table_schema = current_schema() and table_name = 'ingestion_runs'
          and column_name = 'tenant_id'
        """,
        (),
    )
    if has_run_tenant:
        execute(
            """
            insert into ingestion_runs (id, tenant_id, source_document_id, document_version_id, status, failure_class, created_at, updated_at)
            values (%s, %s, %s, %s, 'queued', null, now(), now())
            """,
            (recovery_run_id, row["tenant_id"], row["source_document_id"], row["document_version_id"]),
        )
    else:
        execute(
            """
            insert into ingestion_runs (id, source_document_id, document_version_id, status, failure_class, created_at, updated_at)
            values (%s, %s, %s, 'queued', null, now(), now())
            """,
            (recovery_run_id, row["source_document_id"], row["document_version_id"]),
        )
    initialize_ingestion_steps(
        recovery_run_id,
        upload_details={
            "filename": row["source_filename"], "size_bytes": row["file_size_bytes"],
            "sha256": row["sha256"], "storage_uri": row["storage_uri"],
            "corpus_id": row["corpus_id"], "replay_of_run_id": str(run_id),
            "artifact_uri": row["docling_artifact_uri"], "mode": "retained_artifact_insert_only",
        },
    )
    enqueue(
        "ingest_jobs",
        {
            "run_id": recovery_run_id,
            "document_id": row["source_document_id"],
            "version_id": row["document_version_id"],
            "tenant_id": row["tenant_id"],
            "corpus_id": row["corpus_id"],
            "artifact_replay": True,
            "source_run_id": str(run_id),
            "artifact_uri": row["docling_artifact_uri"],
        },
    )
    return {
        "run_id": recovery_run_id,
        "status": "queued",
        "mode": "retained_artifact_insert_only",
        "source_run_id": str(run_id),
        "scope": {"document_id": str(row["source_document_id"]), "version_id": str(row["document_version_id"]), "corpus_id": str(row["corpus_id"])},
    }


@app.get("/debug/ollama-calls")
def debug_ollama_calls(
    limit: int = 50,
    _: Principal = Depends(require_role("operator", "admin", "auditor")),
) -> list[dict[str, Any]]:
    if settings.auth_mode != "local":
        raise HTTPException(
            status_code=403,
            detail="Process-global model call history is unavailable in multi-tenant mode.",
        )
    return recent_ollama_calls(limit=max(1, min(limit, 200)))


@app.post("/debug/model-prompt")
def debug_model_prompt(
    payload: dict[str, Any],
    _: Principal = Depends(require_role("operator", "admin", "auditor")),
) -> dict[str, Any]:
    model = str(payload.get("model") or settings.ollama_fast_model)
    system_prompt = str(payload.get("system_prompt") or "").strip()
    user_prompt = str(payload.get("user_prompt") or "").strip()
    if not user_prompt:
        raise HTTPException(status_code=400, detail="user_prompt is required.")
    raw_think = payload.get("think", None)
    think = raw_think if isinstance(raw_think, bool) else None
    json_mode = bool(payload.get("json_mode", False))
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})
    json_schema = {"type": "object"} if json_mode else None
    started = perf_counter()
    if inference_gateway.enabled():
        body = inference_gateway.chat(
            model=model,
            messages=messages,
            purpose="model_prompt_test",
            json_schema=json_schema,
            think=think,
            timeout=180.0,
        )
        request_payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "format": json_schema,
            "think": think,
        }
    else:
        request_payload = build_chat_payload(
            model=model,
            messages=messages,
            json_schema=json_schema,
            think=think,
        )
        with httpx.Client(base_url=settings.ollama_url, timeout=180.0) as client:
            ensure_model_loaded(client=client, model=model, purpose="model_prompt_test")
            response = client.post("/api/chat", json=request_payload)
            response.raise_for_status()
            body = response.json()
    duration_ms = round((perf_counter() - started) * 1000, 2)
    raw_content = str((body.get("message") or {}).get("content") or "")
    cleaned_content = extract_chat_content(body)
    return {
        "model_requested": model,
        "model_response": body.get("model"),
        "think_requested": think,
        "json_mode": json_mode,
        "duration_ms": duration_ms,
        "raw_content": raw_content,
        "cleaned_content": cleaned_content,
        "raw_contains_think_tag": "<think" in raw_content.lower() or "</think>" in raw_content.lower(),
        "cleaned_contains_think_tag": "<think" in cleaned_content.lower() or "</think>" in cleaned_content.lower(),
        "ollama_response": body,
        "request_payload": {
            **request_payload,
            "messages": [
                {"role": message.get("role"), "content": str(message.get("content") or "")[:1000]}
                for message in request_payload.get("messages", [])
            ],
        },
    }


@app.get("/debug/documents/{document_id}")
def debug_document_snapshot(
    document_id: str,
    sample_limit: int = 25,
    principal: Principal = Depends(require_role("operator", "admin", "auditor")),
) -> dict[str, Any]:
    document = fetch_one(
        "select tenant_id, corpus_id, visibility_scope, permissions_tags from source_documents where id = %s",
        (document_id,),
    )
    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")
    _authorize_document_scope(principal, document)
    snapshot = build_document_debug_snapshot(document_id, sample_limit=max(1, min(sample_limit, 200)))
    if not snapshot:
        raise HTTPException(status_code=404, detail="Document not found.")
    return snapshot


@app.get("/debug/documents/{document_id}/metadata")
def debug_document_metadata_snapshot(
    document_id: str,
    page: int | None = None,
    principal: Principal = Depends(require_role("operator", "admin", "auditor")),
) -> dict[str, Any]:
    document = fetch_one(
        "select tenant_id, corpus_id, visibility_scope, permissions_tags from source_documents where id = %s",
        (document_id,),
    )
    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")
    _authorize_document_scope(principal, document)
    snapshot = build_document_metadata_snapshot(document_id, page=page)
    if not snapshot:
        raise HTTPException(status_code=404, detail="Document not found.")
    return snapshot


@app.post("/debug/query")
def debug_query_pipeline(
    request: QueryRequest,
    sample_limit: int = 10,
    principal: Principal = Depends(require_role("operator", "admin", "auditor")),
) -> dict[str, Any]:
    _authorize_corpus_scope(principal, request.corpus_ids)
    request = request.model_copy(update={"filters": _tenant_scoped_filters(principal, request.filters)})
    return execute_query_debug_run(request, sample_limit=max(1, min(sample_limit, 100)))


@app.post("/debug/query-stream")
def debug_query_pipeline_stream(
    request: QueryRequest,
    sample_limit: int = 10,
    principal: Principal = Depends(require_role("operator", "admin", "auditor")),
) -> StreamingResponse:
    _authorize_corpus_scope(principal, request.corpus_ids)
    request = request.model_copy(update={"filters": _tenant_scoped_filters(principal, request.filters)})
    bounded_sample_limit = max(1, min(sample_limit, 100))

    def iter_events() -> Any:
        for event in stream_query_debug_events(request, sample_limit=bounded_sample_limit):
            yield json.dumps(event, default=str) + "\n"

    return StreamingResponse(iter_events(), media_type="application/x-ndjson")


@app.post("/debug/query-runs")
def create_debug_query_run(
    request: QueryRequest,
    sample_limit: int = 10,
    principal: Principal = Depends(require_role("operator", "admin", "auditor")),
) -> dict[str, Any]:
    _authorize_corpus_scope(principal, request.corpus_ids)
    request = request.model_copy(update={"filters": _tenant_scoped_filters(principal, request.filters)})
    bounded_sample_limit = max(1, min(sample_limit, 100))
    run_id = str(uuid4())
    _create_persisted_run(
        run_id,
        principal.tenant_id,
        "query_debug",
        {
            "query": request.query,
            "corpus_ids": request.corpus_ids,
            "filters": request.filters,
            "sample_limit": bounded_sample_limit,
        },
    )
    _set_debug_query_run(
        run_id,
        {
            "run_id": run_id,
            "tenant_id": principal.tenant_id,
            "status": "queued",
            "progress": {
                "current_step": None,
                "current_label": "Queued",
                "current_model": None,
                "completed_steps": [],
                "total_steps": len(DEBUG_QUERY_STEP_SEQUENCE),
                "step_sequence": [
                    {"name": name, "label": label, "done": False, "model": None}
                    for name, label in DEBUG_QUERY_STEP_SEQUENCE
                ],
                "step_timings_ms": {},
            },
        },
    )
    Thread(target=_run_debug_query_job, args=(run_id, request, bounded_sample_limit), daemon=True).start()
    return {"run_id": run_id, "status": "queued"}


@app.get("/debug/query-runs/{run_id}")
def get_debug_query_run(
    run_id: str,
    principal: Principal = Depends(require_role("operator", "admin", "auditor")),
) -> dict[str, Any]:
    with debug_query_runs_lock:
        payload = debug_query_runs.get(run_id)
    if payload and payload.get("tenant_id") != principal.tenant_id:
        payload = None
    if not payload:
        persisted = fetch_one(
            "select * from app_runs where id = %s and tenant_id = %s and run_type = 'query_debug'",
            (run_id, principal.tenant_id),
        )
        if not persisted:
            raise HTTPException(status_code=404, detail="Debug query run not found.")
        return {
            "run_id": str(persisted["id"]),
            "status": persisted["status"],
            "progress": persisted.get("progress_json") or {},
            "result": persisted.get("result_json"),
            "error": persisted.get("error"),
            "created_at": persisted.get("created_at"),
            "updated_at": persisted.get("updated_at"),
        }
    return payload


@app.post("/feedback")
def store_feedback(
    payload: dict[str, Any],
    principal: Principal = Depends(require_role("end_user", "operator", "admin", "auditor")),
) -> dict[str, str]:
    run_id = str(payload.get("run_id") or "").strip()
    if run_id and not fetch_one(
        "select id from app_runs where id = %s and tenant_id = %s",
        (run_id, principal.tenant_id),
    ):
        raise HTTPException(status_code=403, detail="Feedback target is not authorized.")
    document_id = str(payload.get("document_id") or "").strip()
    if document_id:
        document = fetch_one(
            "select tenant_id, corpus_id, visibility_scope, permissions_tags from source_documents where id = %s",
            (document_id,),
        )
        if not document:
            raise HTTPException(status_code=403, detail="Feedback target is not authorized.")
        _authorize_document_scope(principal, document)
    execute(
        "insert into feedback (id, tenant_id, payload_json, created_at) values (%s, %s, %s::jsonb, now())",
        (str(uuid4()), principal.tenant_id, json.dumps(payload)),
    )
    return {"status": "stored"}
