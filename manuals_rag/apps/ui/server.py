from __future__ import annotations

import fcntl
import base64
import hashlib
import hmac
import os
import sqlite3
import json
import re
import secrets
import signal
import shutil
import select
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from json import dumps
from http.client import RemoteDisconnected
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from socket import timeout as SocketTimeout
from threading import BoundedSemaphore, Lock, Semaphore, Thread
from typing import Any
from urllib.error import HTTPError
from urllib.error import URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen
from urllib.parse import parse_qs, quote, urlparse

try:
    from .broker_config import apply_optional_broker_config
except ImportError:  # pragma: no cover - direct ``python apps/ui/server.py`` execution
    from broker_config import apply_optional_broker_config


_UI_BROKER_CONFIG = Path(__file__).resolve().parents[2] / "infra" / "compose" / "ui-broker.env"
apply_optional_broker_config(_UI_BROKER_CONFIG)

import psycopg
from psycopg.rows import dict_row

from manuals_rag_retrieval.bm25_reconciliation import (
    ARTIFACT_SCHEMA as BM25_RECONCILIATION_ARTIFACT_SCHEMA,
    apply_accepted_plan,
    write_dry_run_artifact,
)
from manuals_rag_retrieval.retrieval_learning import PersistentPolicyAgent, shadow_recommendation

try:
    from .repair_store import get_case as _db_get_agent_repair_case, save_case as _db_save_agent_repair_case, save_question_feedback as _db_save_question_feedback, enqueue_handoff as _db_enqueue_agent_repair_handoff
    from .durable_journal import ProgressJsonlBridge, SQLiteEventJournal
    from .run_registry import RunRegistry
    from .sse_replay import (
        ReplayRequestError,
        encode_heartbeat,
        encode_snapshot,
        encode_sse,
        envelope_from_persisted_row,
        parse_replay_cursor,
    )
except ImportError:  # pragma: no cover - direct ``python apps/ui/server.py`` execution
    from repair_store import get_case as _db_get_agent_repair_case, save_case as _db_save_agent_repair_case, save_question_feedback as _db_save_question_feedback, enqueue_handoff as _db_enqueue_agent_repair_handoff
    from durable_journal import ProgressJsonlBridge, SQLiteEventJournal
    from run_registry import RunRegistry
    from sse_replay import (
        ReplayRequestError,
        encode_heartbeat,
        encode_snapshot,
        encode_sse,
        envelope_from_persisted_row,
        parse_replay_cursor,
    )


API_BASE = os.getenv("MANUALS_RAG_API_BASE", "http://api:8600").rstrip("/")
POSTGRES_DSN = os.getenv("POSTGRES_DSN", "postgresql://manuals:manuals@postgres:5432/manuals_rag")
STATIC_DIR = Path(__file__).resolve().parent
MANUALS_ROOT = STATIC_DIR.parents[1]
TEST_REPORTS_DIR = MANUALS_ROOT / "test_reports"
HAYSTACK_PIPELINE_DIR = TEST_REPORTS_DIR / "haystack_pipelines"
HAYSTACK_PIPELINE_MAX_BYTES = 1024 * 1024
DEFAULT_CORPUS_ID = os.getenv("MANUALS_RAG_DEFAULT_CORPUS", "manuals_vendor_keyence")
MATRIX_JOB_TIMEOUT_SECONDS = int(os.getenv("MATRIX_JOB_TIMEOUT_SECONDS", "7200"))
DEFAULT_QUESTION_GENERATION_TIMEOUT_SECONDS = int(os.getenv("OLLAMA_EVAL_QUESTION_TIMEOUT_SECONDS", "180"))
# Ordinary UI proxy requests are short metadata/status calls. Leaving these
# at the stream timeout strands request threads after a browser reload when
# an upstream call stalls or the browser abandons its socket.
UI_PROXY_REQUEST_TIMEOUT_SECONDS = max(
    5.0,
    float(os.getenv("MANUALS_RAG_UI_PROXY_REQUEST_TIMEOUT_SECONDS", "30")),
)
UI_PROXY_STREAM_TIMEOUT_SECONDS = max(
    UI_PROXY_REQUEST_TIMEOUT_SECONDS,
    float(os.getenv("MANUALS_RAG_UI_PROXY_STREAM_TIMEOUT_SECONDS", "900")),
)
INFERENCE_ROUTING_EVENT_FILE = Path(
    os.getenv("INFERENCE_ROUTING_EVENT_FILE")
    or os.getenv("OLLAMA_EVENT_FILE")
    or str(TEST_REPORTS_DIR / "ollama_events.jsonl")
)


def _recent_inference_routing_events(*, limit: int = 50) -> list[dict[str, Any]]:
    """Read the newest bounded routing events shared by the model callers."""
    bounded = max(1, min(int(limit), 100))
    path = INFERENCE_ROUTING_EVENT_FILE
    if not path.exists():
        return []
    try:
        with path.open("rb") as stream:
            stream.seek(0, os.SEEK_END)
            stream.seek(max(0, stream.tell() - 512 * 1024))
            raw_lines = stream.read().splitlines()
    except OSError:
        return []
    events: list[dict[str, Any]] = []
    for raw_line in reversed(raw_lines):
        try:
            event = json.loads(raw_line.decode("utf-8", errors="replace"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(event, dict) or event.get("kind") != "inference_routing":
            continue
        events.append(event)
        if len(events) >= bounded:
            break
    return events


def _safe_haystack_pipeline_filename(filename: str) -> str:
    """Return a bounded YAML filename with no path traversal."""
    candidate = Path(str(filename or "")).name.strip()
    candidate = re.sub(r"[^A-Za-z0-9._-]+", "_", candidate)
    if not candidate.lower().endswith((".yaml", ".yml")):
        candidate += ".yaml"
    if candidate in {".yaml", ".yml"} or len(candidate) > 128:
        raise ValueError("Provide a YAML filename no longer than 128 characters.")
    return candidate


def _improvement_actions(summary: dict[str, Any]) -> list[dict[str, str]]:
    """Build the next-turn choices from the observed failure clusters."""
    clusters = summary.get("failure_classes") or {}
    actions = [{"id": "review_traces", "label": "Review failure traces", "description": "Inspect representative failed runs before changing the harness."}]
    if clusters.get("retrieval_recall"):
        actions.append({"id": "target_retrieval", "label": "Test retrieval recall", "description": "Create focused recall regressions and run the UI-visible retrieval test."})
    if clusters.get("grounded_answer"):
        actions.append({"id": "target_grounding", "label": "Test grounded answers", "description": "Review citations and answer-support failures with the evaluator."})
    if clusters.get("evidence_sufficiency"):
        actions.append({"id": "target_evidence", "label": "Test evidence sufficiency", "description": "Check ledger completeness and multi-hop evidence retention."})
    actions.append({"id": "generate_regressions", "label": "Generate regression cases", "description": "Turn approved failure patterns into durable tests."})
    return actions


def _improvement_next_action(action_id: str) -> str:
    """Render the selected action as a Codex-readable next-step handoff."""
    return {
        "review_traces": "Review representative failed traces and validate the failure classification before changing the harness.",
        "target_retrieval": "Create focused retrieval regressions for the approved recall failures, then run the targeted UI-visible retrieval evaluation.",
        "target_grounding": "Review citation and answer-support failures with the evaluator, then create focused grounded-answer regressions.",
        "target_evidence": "Check controller-ledger completeness and multi-hop evidence retention, then run focused evidence-sufficiency regressions.",
        "generate_regressions": "Turn the approved failure patterns into durable regression cases before changing the harness.",
    }.get(action_id, "Review the failure evidence before proceeding.")


def _codex_bridge_token() -> str:
    configured = os.getenv("CODEX_UI_BRIDGE_TOKEN", "").strip()
    if configured:
        return configured
    try:
        return CODEX_UI_BRIDGE_TOKEN_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _codex_bridge_request(method: str, path: str, body: dict | None = None) -> dict | None:
    """Call the local host bridge without ever logging its bearer token."""
    token = _codex_bridge_token()
    if not token:
        return None
    raw = None if body is None else json.dumps(body).encode("utf-8")
    request = Request(
        f"{CODEX_UI_BRIDGE_URL}{path}",
        data=raw,
        method=method,
        headers={"Accept": "application/json", "Content-Type": "application/json", "X-ProVis-Codex-Bridge-Token": token},
    )
    try:
        with urlopen(request, timeout=5) as response:
            payload = json.loads(response.read(65536).decode("utf-8"))
        return payload if isinstance(payload, dict) else None
    except (OSError, HTTPError, URLError, TimeoutError, json.JSONDecodeError):
        return None


def _codex_prompt_for_improvement(payload: dict, run_id: str, selected_action: str = "", selected_option: dict | None = None) -> str:
    summary = payload.get("summary") or {}
    handoff = payload.get("handoff") or {}
    record = f"manuals_rag/test_reports/improvement_loop/{run_id}.json"
    selection = json.dumps(selected_option or {}, sort_keys=True)[:1200]
    return (
        "You are the Codex reviewer for the Manuals RAG improvement loop. "
        "Work in the current workspace in read-only mode: inspect the referenced evidence and relevant code, "
        "but do not edit files, run evaluations, install dependencies, push commits, or change services. "
        "Return ONLY one valid JSON object, with no Markdown fences and no extra prose, using this schema: "
        "{\"message\":\"concise evidence-based response\",\"options\":[{\"id\":\"short_stable_id\",\"label\":\"button text\",\"description\":\"what this choice will do\"}],\"recommended_option_id\":\"id or null\"}. "
        "Generate 2 to 5 concrete next-action options from the evidence; do not use a fixed menu, invent unsupported facts, or offer destructive actions. "
        "Each option must be independently understandable and suitable for a UI button. "
        "The message must state what you verified, the actual failure mechanism, and why the options are appropriate. "
        "If a user selection is supplied, evaluate that selected option and return the next dynamically generated options.\n\n"
        f"Selected option id: {selected_action or 'none; generate the first action menu'}\n"
        f"Selected option object: {selection}\n"
        f"Run record: {record}\n"
        f"Failure summary: {json.dumps(summary, sort_keys=True)[:4000]}\n"
        f"Recorded next step: {str(handoff.get('next_action') or '')[:2000]}\n"
    )


def _persist_improvement_payload(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _queue_codex_improvement_turn(path: Path, payload: dict, *, selected_action: str = "", selected_option: dict | None = None) -> dict:
    run_id = str(payload.get("run_id") or path.stem)
    bridge = _codex_bridge_request(
        "POST",
        "/v1/turns",
        {"run_id": run_id, "action": selected_action or "generate_options", "prompt": _codex_prompt_for_improvement(payload, run_id, selected_action, selected_option)},
    )
    if bridge and bridge.get("request_id"):
        codex = {"status": bridge.get("status") or "queued", "request_id": bridge["request_id"], "action": selected_action or "generate_options", "delivery": "codex_app_server"}
    else:
        codex = {"status": "unavailable", "action": selected_action or "generate_options", "delivery": "handoff_file", "error": "Codex UI bridge is unavailable; durable handoff was saved."}
    payload["codex"] = codex
    _persist_improvement_payload(path, payload)
    return codex

MATRIX_JOBS: dict[str, dict] = {}
MATRIX_PROCESSES: dict[str, subprocess.Popen] = {}
MATRIX_THREADS: dict[str, Thread] = {}
MATRIX_JOBS_LOCK = Lock()
QUESTION_MATRIX_CACHE_LOCK = Lock()
QUESTION_MATRIX_CACHE: dict[tuple, tuple[float, dict]] = {}
QUESTION_MATRIX_CACHE_TTL_SECONDS = 10.0
MATRIX_JOBS_LOADED = False
PIPELINE_COMPONENT_SUITE_JOBS: dict[str, dict] = {}
PIPELINE_COMPONENT_SUITE_THREADS: dict[str, Thread] = {}
PIPELINE_COMPONENT_SUITE_JOBS_LOCK = Lock()
PIPELINE_COMPONENT_SUITE_JOBS_LOADED = False
MATRIX_JOB_EVENT_TAIL_LIMIT = 200
MATRIX_JOB_PERSISTED_EVENT_TAIL_LIMIT = 50
DEBUG_STREAM_MAX_ATTEMPTS = 2
PIPELINE_COMPONENT_CASE_CONCURRENCY = max(
    1,
    min(int(os.getenv("PIPELINE_COMPONENT_CASE_CONCURRENCY", "4")), 4),
)
DEBUG_STREAM_INCOMPLETE_ERRORS = {
    "debug query stream ended without run_completed",
    "ReAct controller stream ended without run_completed",
}
PROXY_RETRYABLE_METHODS = {"GET", "HEAD"}
PROXY_RETRYABLE_ERRORS = (ConnectionError, RemoteDisconnected, SocketTimeout, URLError, TimeoutError)
ANSWER_STAGE_KEYS = {"relevance", "summaries", "generation", "answer_docs", "citations", "terms", "answer"}
MATRIX_STAGE_KEYS = [
    "query_classify",
    "filters",
    "dense",
    "sparse",
    "special",
    "fuse",
    "rerank",
    "assemble",
    "metadata",
    "retrieval",
    "relevance",
    "summaries",
    "generation",
    "answer_docs",
    "citations",
    "terms",
    "answer",
]
PIPELINE_COMPONENT_DEFINITIONS = (
    {
        "id": "ingestion_admission",
        "label": "Ingestion & admission",
        "description": "Source readiness, corpus admission, and retrieval-safe materialization evidence.",
        "stage_keys": (),
        "run_mode": "full",
        "run_column": None,
        "evidence_ids": ("active-corpus-preflight", "current-content-audit"),
    },
    {
        "id": "metadata_scope",
        "label": "Metadata & scope",
        "description": "Metadata extraction, document metadata indexing, and corpus scope identity.",
        "stage_keys": ("metadata",),
        "run_mode": "column",
        "run_column": "metadata",
        "evidence_ids": ("live-metadata-index",),
    },
    {
        "id": "query_understanding",
        "label": "Query understanding",
        "description": "Question classification and filter construction before any search lane runs.",
        "stage_keys": ("query_classify", "filters"),
        "run_mode": "column",
        "run_column": "query_classify",
        "evidence_ids": (),
    },
    {
        "id": "candidate_retrieval",
        "label": "Candidate retrieval",
        "description": "Dense, sparse, special-lane, fusion, and overall retrieval recall.",
        "stage_keys": ("dense", "sparse", "special", "fuse", "retrieval"),
        "run_mode": "column",
        "run_column": "retrieval",
        "evidence_ids": (),
    },
    {
        "id": "rerank_evidence",
        "label": "Rerank & evidence",
        "description": "Reranking, context assembly, evidence sufficiency, and retention of expected evidence.",
        "stage_keys": ("rerank", "assemble", "relevance"),
        "run_mode": "column",
        "run_column": "rerank",
        "evidence_ids": (),
    },
    {
        "id": "answer_grounding",
        "label": "Answer grounding",
        "description": "Answer-document use, citation fidelity, required terms, and final grounded answer quality.",
        "stage_keys": ("summaries", "generation", "answer_docs", "citations", "terms", "answer"),
        "run_mode": "column",
        "run_column": "answer",
        "evidence_ids": (),
    },
)
DEBUG_STEP_TO_MATRIX_KEY = {
    "classify_query": "query_classify",
    "build_filters": "filters",
    "run_dense_search": "dense",
    "run_sparse_search": "sparse",
    "run_special_search": "special",
    "fuse_results": "fuse",
    "rerank_results": "rerank",
    "assemble_context": "assemble",
    "judge_answer_inputs": "relevance",
    "summarize_answer_inputs": "summaries",
    "generate_answer": "generation",
}
RESULT_STAGE_STEPS = {
    "run_dense_search",
    "run_sparse_search",
    "run_special_search",
    "fuse_results",
    "rerank_results",
    "assemble_context",
}
# Intermediate retrieval stages are returned with a bounded candidate pool in
# the current workflow.  Score the full manifest through this boundary while
# retaining a separate preview-window metric for diagnostics.
PIPELINE_RECALL_K = 40
AGENT_MATRIX_REPORT = TEST_REPORTS_DIR / "agent_evaluation_matrix_latest.json"
RESEARCH_AGENT_MATRIX_REPORT = TEST_REPORTS_DIR / "research_agent_matrix_latest.json"
RETRIEVAL_POLICY_LEARNING_REPORT = TEST_REPORTS_DIR / "retrieval_policy_learning_latest.json"
RETRIEVAL_POLICY_AGENT_STATE = TEST_REPORTS_DIR / "retrieval_policy_agent_state.json"
ONSITE_AGENT_EVAL_DATASET = MANUALS_ROOT / "tests" / "fixtures" / "keyence_onsite_agent_eval_v2.jsonl"
ONSITE_AGENT_EVAL_MANIFEST = MANUALS_ROOT / "tests" / "fixtures" / "keyence_onsite_agent_eval_v2.manifest.json"
ONSITE_AGENT_EVAL_JOBS: dict[str, dict] = {}
ONSITE_AGENT_EVAL_LOCK = Lock()
RESEARCH_AGENT_MATRIX_DATASET = MANUALS_ROOT / "tests" / "fixtures" / "research_agent_validation_matrix_v1.jsonl"
RESEARCH_AGENT_MATRIX_MANIFEST = MANUALS_ROOT / "tests" / "fixtures" / "research_agent_validation_matrix_v1.manifest.json"
AGENT_MATRIX_JOBS: dict[str, dict] = {}
AGENT_MATRIX_LOCK = Lock()
AGENT_MATRIX_JOBS_LOADED = False
RESEARCH_AGENT_MATRIX_JOBS: dict[str, dict] = {}
RESEARCH_AGENT_MATRIX_LOCK = Lock()
RESEARCH_AGENT_MATRIX_JOBS_LOADED = False
RETRIEVAL_POLICY_LEARNING_JOBS: dict[str, dict] = {}
RETRIEVAL_POLICY_LEARNING_LOCK = Lock()
RETRIEVAL_POLICY_LEARNING_JOBS_LOADED = False
AGENT_LIVE_JOBS: dict[str, dict] = {}
AGENT_LIVE_LOCK = Lock()
AGENT_LIVE_LATEST_ID: str | None = None
AGENT_LIVE_JOB_LIMIT = 10
AGENT_LIVE_EVENT_LIMIT = 160
AGENT_LIVE_STALE_QUEUE_SECONDS = max(
    30.0,
    float(os.getenv("MANUALS_RAG_AGENT_LIVE_STALE_QUEUE_SECONDS", "90")),
)
AGENT_CHAT_SESSIONS: dict[str, dict] = {}
AGENT_CHAT_SESSION_LOCK = Lock()
AGENT_CHAT_SESSION_LIMIT = 50


def _append_agent_live_event(run: dict, event: dict) -> None:
    """Retain a bounded live trace so large retrieval payloads cannot OOM the UI."""
    events = run.setdefault("events", [])
    events.append(event)
    run["last_event"] = str(event.get("event") or "agent_event")
    checkpoint = event.get("context_snapshot")
    if isinstance(checkpoint, dict):
        # The stream journal already persists this event. Keeping the latest
        # typed checkpoint on the run makes the UI resumable without replaying
        # the entire trace, while preserving the raw event history separately.
        run["checkpoint"] = deepcopy(checkpoint)
    if len(events) > AGENT_LIVE_EVENT_LIMIT:
        del events[:-AGENT_LIVE_EVENT_LIMIT]


def _reconcile_stale_agent_live_jobs_locked(now: float | None = None) -> list[str]:
    """Fail jobs whose worker never left the queue within the start window.

    A queued job is not evidence of active model work.  This bounded repair
    prevents a lost worker thread from blocking every later chat request while
    preserving the failed job and its original error for UI diagnostics.
    Caller must hold ``AGENT_LIVE_LOCK``.
    """
    current = float(now if now is not None else time.time())
    reconciled: list[str] = []
    for job in AGENT_LIVE_JOBS.values():
        if job.get("status") != "queued":
            continue
        started = float(job.get("started_at_epoch") or 0.0)
        if not started or current - started < AGENT_LIVE_STALE_QUEUE_SECONDS:
            continue
        failure = (
            "Agent worker did not start within "
            f"{int(AGENT_LIVE_STALE_QUEUE_SECONDS)} seconds; the queued run was recovered."
        )
        completed = current
        job["status"] = "failed"
        job["error"] = failure
        job["completed_at_epoch"] = completed
        job["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(completed))
        for run in (job.get("runs") or {}).values():
            if run.get("status") in {"queued", "running"}:
                run["status"] = "failed"
                run["error"] = failure
                _append_agent_live_event(run, {
                    "event": "run_failed",
                    "error": failure,
                    "received_at_epoch": current,
                })
        reconciled.append(str(job.get("id") or ""))
    return reconciled


BM25_RECONCILIATION_JOBS: dict[str, dict] = {}
BM25_RECONCILIATION_LOCK = Lock()
UI_BIND_HOST = os.getenv("MANUALS_RAG_UI_BIND_HOST", "0.0.0.0").strip()
UI_BIND_PORT = int(os.getenv("MANUALS_RAG_UI_BIND_PORT", "8601"))
UI_UNSAFE_LOCAL_MODE = os.getenv("MANUALS_RAG_UI_UNSAFE_LOCAL", "").strip().lower() in {"1", "true", "yes"}
UI_DEBUG_MODE = os.getenv("MANUALS_RAG_UI_DEBUG_MODE", "").strip().lower() in {"1", "true", "yes"}
UI_JWT_SECRET = os.getenv("MANUALS_RAG_UI_JWT_SECRET", os.getenv("AUTH_JWT_SECRET", "")).strip()
UI_JWT_ISSUER = os.getenv("MANUALS_RAG_UI_JWT_ISSUER", os.getenv("AUTH_JWT_ISSUER", "")).strip()
UI_JWT_AUDIENCE = os.getenv("MANUALS_RAG_UI_JWT_AUDIENCE", os.getenv("AUTH_JWT_AUDIENCE", "")).strip()
UI_JWT_CLOCK_SKEW_SECONDS = max(0, int(os.getenv("AUTH_JWT_CLOCK_SKEW_SECONDS", "30")))
UI_UPSTREAM_TOKEN = os.getenv("MANUALS_RAG_UI_API_TOKEN", "").strip()
UI_SESSION_TTL_SECONDS = max(60, min(int(os.getenv("MANUALS_RAG_UI_SESSION_TTL_SECONDS", "3600")), 86400))
UI_SESSION_COOKIE = "manuals_rag_ui_session"
CODEX_UI_BRIDGE_URL = os.getenv("CODEX_UI_BRIDGE_URL", "http://host.docker.internal:8768").rstrip("/")
CODEX_UI_BRIDGE_TOKEN_FILE = Path(os.getenv("CODEX_UI_BRIDGE_TOKEN_FILE", str(TEST_REPORTS_DIR / ".codex_ui_bridge_token")))
RUN_EVENT_REGISTRY = RunRegistry()
RUN_EVENT_POLL_SECONDS = max(0.05, float(os.getenv("MANUALS_RAG_EVENT_POLL_SECONDS", "0.2")))
RUN_EVENT_HEARTBEAT_SECONDS = max(1.0, float(os.getenv("MANUALS_RAG_EVENT_HEARTBEAT_SECONDS", "15")))
RUN_EVENT_STREAM_MAX_SECONDS = max(30.0, float(os.getenv("MANUALS_RAG_EVENT_STREAM_MAX_SECONDS", "120")))
RUN_EVENT_STREAM_MAX_SUBSCRIBERS = max(
    2,
    int(os.getenv("MANUALS_RAG_EVENT_STREAM_MAX_SUBSCRIBERS", "8")),
)
RUN_EVENT_STREAM_SLOTS = Semaphore(RUN_EVENT_STREAM_MAX_SUBSCRIBERS)
UI_MAX_REQUEST_THREADS = max(16, int(os.getenv("MANUALS_RAG_UI_MAX_REQUEST_THREADS", "64")))
UI_EVENT_JOURNAL_PATH = os.getenv("MANUALS_RAG_UI_EVENT_JOURNAL")
UI_EVENT_JOURNAL_FALLBACK_PATH = os.getenv("MANUALS_RAG_UI_EVENT_JOURNAL_FALLBACK")
UI_EVENT_JOURNAL_MAX_EVENTS = max(100, int(os.getenv("MANUALS_RAG_UI_EVENT_MAX_EVENTS", "4000")))
UI_EVENT_JOURNAL: SQLiteEventJournal | None = None
UI_EVENT_JOURNAL_ACTIVE_PATH: Path | None = None
UI_EVENT_JOURNAL_LOCK = Lock()
UI_SESSIONS: dict[str, dict[str, Any]] = {}
UI_SESSIONS_LOCK = Lock()
EXTERNAL_EVAL_RUN_PREFIX = "external-eval-"
# Legacy evaluators do not publish a durable lock that the UI can inspect.  A
# partial file is therefore only evidence of an active run while it has been
# updated recently.  Older partials are historical/incomplete artifacts and
# must not be presented as a live evaluation.
EXTERNAL_EVAL_ACTIVE_WINDOW_SECONDS = 15 * 60
LOCAL_EVENT_RUN_PREFIXES = (
    "matrix-",
    "pipeline-suite-",
    "agent-run-",
    "agent-matrix-",
    "bm25-reconcile-",
    EXTERNAL_EVAL_RUN_PREFIX,
)
EXTERNAL_EVAL_OBSERVATIONS: dict[str, tuple[int, str]] = {}
EXTERNAL_EVAL_FILE_COUNTS: dict[str, tuple[int, int, int]] = {}
EXTERNAL_EVAL_LOCK = Lock()
TERMINAL_RUN_STATUSES = {"completed", "succeeded", "failed", "cancelled", "canceled", "stopped"}
ACTIVE_RUN_STATUSES = {"queued", "running", "stopping"}
PRODUCTION_ACCEPTANCE_GLOB = "production_acceptance*.json"
METADATA_AUDIT_GLOB = "document_metadata_backfill_*literal.audit.json"
READINESS_REPORT_SPECS = (
    ("active-corpus-preflight", "Current corpus preflight", "corpus_preflight_*.json"),
    ("current-content-audit", "Current chunk content audit", "current_chunk_content_audit*.json"),
    ("facet-binding-audit", "Facet-to-chunk binding audit", "current_facet_binding_reconciliation*.json"),
)


class MatrixJobCancelled(RuntimeError):
    pass


class BoundedThreadingHTTPServer(ThreadingHTTPServer):
    """Keep refresh storms from exhausting the UI process thread table."""

    daemon_threads = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._request_slots = BoundedSemaphore(UI_MAX_REQUEST_THREADS)

    def process_request(self, request, client_address):
        if not self._request_slots.acquire(blocking=False):
            # Do not silently close an overloaded socket.  A silent close is
            # surfaced by browsers/reverse proxies as a generic connection
            # interruption or 502, which hides the actionable condition and
            # causes clients to amplify the refresh storm.  Return a small,
            # cache-free 503 so the UI can back off and retry visibly.
            try:
                body = b'{"detail":"UI request capacity is temporarily busy; retry shortly."}\n'
                request.sendall(
                    b"HTTP/1.0 503 Service Unavailable\r\n"
                    b"Content-Type: application/json\r\n"
                    b"Cache-Control: no-store\r\n"
                    b"Connection: close\r\n"
                    b"Retry-After: 2\r\n"
                    + f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
                    + body
                )
            except OSError:
                pass
            finally:
                self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self._request_slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._request_slots.release()


class MatrixAnswerFailure(RuntimeError):
    pass


def _read_agent_repair_request(job_id: str) -> dict | None:
    return _db_get_agent_repair_case(POSTGRES_DSN, job_id)


def _save_agent_repair_request(
    job_id: str,
    *,
    issue_codes: list[str] | None = None,
    other_feedback: str | None = None,
) -> dict:
    """Freeze the server-owned run in the app database for gateway repair."""
    existing = _read_agent_repair_request(job_id)
    if existing:
        if issue_codes or other_feedback:
            _db_save_question_feedback(
                POSTGRES_DSN,
                run_id=job_id,
                issue_codes=issue_codes,
                other_feedback=other_feedback,
            )
        _record_policy_feedback(job_id, issue_codes or [], other_feedback)
        return _db_enqueue_agent_repair_handoff(POSTGRES_DSN, job_id)
    with AGENT_LIVE_LOCK:
        job = deepcopy(AGENT_LIVE_JOBS.get(job_id))
    if not job or job.get("surface") != "chat":
        raise ValueError("Agent run not found. Only Agent page runs can be sent for repair.")
    result = _db_save_agent_repair_case(
        POSTGRES_DSN,
        job,
        issue_codes=issue_codes,
        other_feedback=other_feedback,
    )
    _record_policy_feedback(job_id, issue_codes or [], other_feedback)
    return result


def _record_policy_feedback(job_id: str, issue_codes: list[str], other_feedback: str | None) -> None:
    """Turn explicit operator repair feedback into a bounded negative reward."""
    if not issue_codes and not str(other_feedback or "").strip():
        return
    with AGENT_LIVE_LOCK:
        job = deepcopy(AGENT_LIVE_JOBS.get(job_id))
    if not job:
        return
    shadow = job.get("policy_shadow") or {}
    context = shadow.get("context") if isinstance(shadow.get("context"), dict) else {}
    action = str(shadow.get("recommendation") or "hybrid")
    for run in (job.get("runs") or {}).values():
        for event in reversed(run.get("events") or []):
            result = event.get("result") if isinstance(event, dict) else None
            trace = (
                result.get("retrieval_trace")
                or (result.get("answer") or {}).get("retrieval_trace")
            ) if isinstance(result, dict) else None
            hops = (trace or {}).get("plan", {}).get("hops", []) if isinstance(trace, dict) else []
            if hops and isinstance(hops[0], dict) and hops[0].get("strategy"):
                action = str(hops[0]["strategy"])
                break
        else:
            continue
        break
    try:
        PersistentPolicyAgent(RETRIEVAL_POLICY_AGENT_STATE).update(
            context,
            action,
            -1.0,
            record_id=f"human-feedback:{job_id}",
        )
    except (OSError, ValueError, TypeError):
        # Feedback persistence must never make the operator's repair request
        # fail; the repair record remains the source of truth.
        logger.exception("Could not persist retrieval policy feedback for %s", job_id)


def _agent_chat_session(session_id: str | None = None) -> dict:
    """Return a bounded server-owned chat session; callers receive a copy."""
    normalized = re.sub(r"[^a-zA-Z0-9_-]", "", str(session_id or ""))[:120]
    with AGENT_CHAT_SESSION_LOCK:
        if not normalized or normalized not in AGENT_CHAT_SESSIONS:
            normalized = normalized or f"agent-session-{uuid.uuid4().hex[:16]}"
            AGENT_CHAT_SESSIONS[normalized] = {
                "id": normalized,
                "history": [],
                "memory": [],
                "selected_corpus_id": None,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
        while len(AGENT_CHAT_SESSIONS) > AGENT_CHAT_SESSION_LIMIT:
            oldest = next(iter(AGENT_CHAT_SESSIONS))
            if oldest == normalized:
                break
            AGENT_CHAT_SESSIONS.pop(oldest, None)
        return deepcopy(AGENT_CHAT_SESSIONS[normalized])


def _update_agent_chat_session(session_id: str, query: str, result: dict, *, memory_enabled: bool) -> dict:
    with AGENT_CHAT_SESSION_LOCK:
        session = AGENT_CHAT_SESSIONS.setdefault(
            session_id,
            {"id": session_id, "history": [], "memory": [], "selected_corpus_id": None, "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
        )
        session["history"] = [
            *list(session.get("history") or []),
            {"role": "user", "content": query[:12000]},
            {"role": "assistant", "content": str(result.get("answer") or "")[:12000]},
        ][-12:]
        if memory_enabled:
            memory = list(session.get("memory") or [])
            for item in result.get("memory_updates", []) or []:
                value = str(item).strip()[:500]
                if value and value not in memory:
                    memory.append(value)
            session["memory"] = memory[-20:]
        session["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        return deepcopy(session)


def _remember_agent_chat_scope(session_id: str, corpus_ids: list[str]) -> None:
    """Persist an explicit singleton scope without treating multi-scope input as a selection."""
    if not session_id:
        return
    selected = corpus_ids[0] if len(corpus_ids) == 1 else None
    with AGENT_CHAT_SESSION_LOCK:
        session = AGENT_CHAT_SESSIONS.get(session_id)
        if not session:
            return
        session["selected_corpus_id"] = selected
        session["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _ui_event_journal() -> SQLiteEventJournal:
    """Open the private UI journal lazily; importing this module creates no files."""
    global UI_EVENT_JOURNAL, UI_EVENT_JOURNAL_ACTIVE_PATH
    with UI_EVENT_JOURNAL_LOCK:
        if UI_EVENT_JOURNAL is None:
            configured_path = Path(UI_EVENT_JOURNAL_PATH) if UI_EVENT_JOURNAL_PATH else TEST_REPORTS_DIR / ".ui_run_events.sqlite3"
            fallback_path = Path(UI_EVENT_JOURNAL_FALLBACK_PATH) if UI_EVENT_JOURNAL_FALLBACK_PATH else (
                Path("/tmp") / f"manuals-rag-ui-events-{os.getuid()}.sqlite3"
            )
            candidates = [configured_path]
            if fallback_path != configured_path:
                candidates.append(fallback_path)
            last_error: Exception | None = None
            for journal_path in candidates:
                # A journal may be readable but owned by another runtime (for
                # example a prior container). Do not chmod/chown or overwrite
                # it; use the explicit fallback for this UI process instead.
                if journal_path.exists() and not os.access(journal_path, os.W_OK):
                    last_error = PermissionError(f"UI event journal is not writable: {journal_path}")
                    continue
                if not journal_path.exists() and not os.access(journal_path.parent, os.W_OK):
                    last_error = PermissionError(f"UI event journal directory is not writable: {journal_path.parent}")
                    continue
                try:
                    UI_EVENT_JOURNAL = SQLiteEventJournal(
                        journal_path,
                        max_events_per_run=UI_EVENT_JOURNAL_MAX_EVENTS,
                    )
                    UI_EVENT_JOURNAL_ACTIVE_PATH = journal_path
                    if journal_path != configured_path:
                        print(
                            f"UI event journal fallback active: configured path is not writable; using {journal_path}",
                            file=sys.stderr,
                            flush=True,
                        )
                    break
                except (OSError, sqlite3.Error) as error:
                    last_error = error
            if UI_EVENT_JOURNAL is None:
                raise RuntimeError(f"Unable to open UI event journal: {last_error}") from last_error
        return UI_EVENT_JOURNAL


def _is_component_event_run(run_id: str) -> bool:
    return run_id.startswith(LOCAL_EVENT_RUN_PREFIXES)


def _recovered_agent_live_job(run_id: str) -> dict | None:
    """Reconstruct a terminal agent snapshot after the UI process restarts.

    Agent jobs are intentionally held in memory while they run, but their
    controller events are durable.  If the UI exits before publishing its
    final event, expose the run as a failed, non-active job rather than
    turning a valid evidence trail into a misleading 404.
    """
    try:
        page = _ui_event_journal().replay(run_id, after=0, limit=AGENT_LIVE_EVENT_LIMIT)
    except Exception:
        return None
    envelopes = list(page.events)
    if not envelopes or not all(event.workflow in {"agent_chat", "agent_lab"} for event in envelopes):
        return None

    first = envelopes[0]
    queued = first.payload if first.phase == "job_queued" else {}
    backends = [str(item) for item in (queued.get("backends") or []) if str(item)]
    runs: dict[str, dict] = {}
    for envelope in envelopes:
        payload = envelope.payload or {}
        backend = str(payload.get("backend") or envelope.entity_id or "")
        if envelope.entity_type != "agent_backend" or not backend or backend == run_id:
            continue
        run = runs.setdefault(
            backend,
            {
                "backend": backend,
                "status": "failed",
                "events": [],
                "checkpoint": None,
                "last_event": "run_failed",
                "error": None,
            },
        )
        source = payload.get("source")
        if isinstance(source, dict):
            event = deepcopy(source)
            run["events"].append(event)
            run["last_event"] = str(event.get("event") or run["last_event"])
            checkpoint = event.get("context_snapshot")
            if isinstance(checkpoint, dict):
                run["checkpoint"] = deepcopy(checkpoint)
            if event.get("event") == "run_completed":
                run["status"] = "completed"
            elif event.get("event") == "run_failed":
                run["status"] = "failed"
                run["error"] = event.get("error")

    for backend in backends:
        runs.setdefault(
            backend,
            {
                "backend": backend,
                "status": "failed",
                "events": [],
                "checkpoint": None,
                "last_event": "run_failed",
                "error": None,
            },
        )
    if not runs:
        return None

    terminal = next(
        (event for event in reversed(envelopes) if event.phase in {"job_completed", "job_failed"}),
        None,
    )
    if terminal is not None:
        status = "completed" if terminal.phase == "job_completed" else "failed"
        error = (terminal.payload or {}).get("error")
    else:
        status = "failed"
        error = "UI server restarted before the agent run published a terminal result."
    completed_at = terminal.timestamp if terminal is not None else time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    query = str(queued.get("query") or "")
    if query.startswith("{"):
        query = ""
    if not query:
        for envelope in envelopes:
            source = (envelope.payload or {}).get("source")
            checkpoint = source.get("context_snapshot") if isinstance(source, dict) else None
            request = checkpoint.get("request") if isinstance(checkpoint, dict) else None
            if isinstance(request, str) and request.strip():
                query = request.strip()
                break
    surface = "chat" if first.workflow == "agent_chat" else "lab"
    return {
        "id": run_id,
        "status": status,
        "surface": surface,
        "query": query,
        "corpus_ids": [],
        "backends": backends or list(runs),
        "max_retrieval_hops": None,
        "max_tool_calls": None,
        "max_retrieval_seconds": None,
        "session_id": None,
        "selected_corpus_id": None,
        "memory_enabled": False,
        "session_memory_count": 0,
        "started_at": first.timestamp,
        "started_at_epoch": None,
        "completed_at": completed_at,
        "completed_at_epoch": None,
        "runs": runs,
        "error": error,
        "recovered_from_event_journal": True,
    }


def _persisted_bm25_reconciliation_job(run_id: str) -> dict | None:
    if not re.fullmatch(r"bm25-reconcile-[0-9a-f]{12}", run_id):
        return None
    path = _bm25_reconciliation_artifact_path(run_id)
    if not path.is_file():
        return None
    try:
        artifact = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if artifact.get("schema") != BM25_RECONCILIATION_ARTIFACT_SCHEMA or artifact.get("run_id") != run_id:
        return None
    return {
        "id": run_id,
        "run_id": run_id,
        "mode": artifact.get("mode"),
        "status": artifact.get("status"),
        "corpus_id": str((artifact.get("plan") or {}).get("corpus_id") or ""),
        "plan_sha256": artifact.get("plan_sha256"),
        "error": artifact.get("error"),
        "artifact": str(path.relative_to(MANUALS_ROOT)),
        "status_url": f"/local/bm25-reconciliation/jobs/{run_id}",
        "event_url": f"/local/run-events/subscribe?run_id={run_id}",
        "workspace": "production-readiness/bm25-reconciliation",
        "completed_at": artifact.get("generated_at"),
    }


def _component_run_snapshot(run_id: str) -> dict | None:
    if run_id.startswith(EXTERNAL_EVAL_RUN_PREFIX):
        return _external_eval_run(run_id)
    if run_id.startswith("pipeline-suite-"):
        _load_pipeline_component_suite_jobs_if_needed()
        with PIPELINE_COMPONENT_SUITE_JOBS_LOCK:
            return deepcopy(PIPELINE_COMPONENT_SUITE_JOBS.get(run_id))
    if run_id.startswith("agent-matrix-"):
        _load_agent_matrix_jobs_if_needed()
        with AGENT_MATRIX_LOCK:
            job = deepcopy(AGENT_MATRIX_JOBS.get(run_id))
        return job
    if run_id.startswith("agent-run-"):
        with AGENT_LIVE_LOCK:
            job = deepcopy(AGENT_LIVE_JOBS.get(run_id))
        return job or _recovered_agent_live_job(run_id)
    if run_id.startswith("matrix-"):
        _load_question_matrix_jobs_if_needed()
        with MATRIX_JOBS_LOCK:
            job = deepcopy(MATRIX_JOBS.get(run_id))
        return job
    if run_id.startswith("bm25-reconcile-"):
        with BM25_RECONCILIATION_LOCK:
            job = deepcopy(BM25_RECONCILIATION_JOBS.get(run_id))
        return job or _persisted_bm25_reconciliation_job(run_id)
    return None


def _persist_job_state_locked(path: Path, jobs: dict[str, dict]) -> None:
    """Persist bounded UI job state without making artifacts authoritative."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # More than one UI worker can serve the same bind-mounted repository
        # (for example, the HTTPS-facing console and the evaluator console).
        # Merge the bounded records before replacing the file so one worker's
        # refresh cannot erase a live job owned by the other worker.
        persisted_jobs: dict[str, dict] = {}
        if path.exists():
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                existing = payload.get("jobs") if isinstance(payload, dict) else {}
                if isinstance(existing, dict):
                    persisted_jobs = {
                        str(key): dict(value)
                        for key, value in existing.items()
                        if isinstance(value, dict)
                    }
            except (OSError, json.JSONDecodeError, TypeError):
                persisted_jobs = {}
        merged_jobs = {**persisted_jobs, **jobs}
        temporary = path.with_name(f".{path.name}.tmp")
        temporary.write_text(json.dumps({"jobs": merged_jobs}, indent=2, default=str) + "\n", encoding="utf-8")
        temporary.replace(path)
    except OSError:
        pass


def _agent_matrix_jobs_state_path() -> Path:
    return TEST_REPORTS_DIR / ".agent_matrix_jobs.json"


def _research_agent_matrix_jobs_state_path() -> Path:
    return TEST_REPORTS_DIR / ".research_agent_matrix_jobs.json"


def _retrieval_policy_learning_jobs_state_path() -> Path:
    return TEST_REPORTS_DIR / ".retrieval_policy_learning_jobs.json"


def _persist_agent_matrix_jobs_locked() -> None:
    _persist_job_state_locked(_agent_matrix_jobs_state_path(), AGENT_MATRIX_JOBS)


def _persist_research_agent_matrix_jobs_locked() -> None:
    _persist_job_state_locked(_research_agent_matrix_jobs_state_path(), RESEARCH_AGENT_MATRIX_JOBS)


def _persist_retrieval_policy_learning_jobs_locked() -> None:
    _persist_job_state_locked(_retrieval_policy_learning_jobs_state_path(), RETRIEVAL_POLICY_LEARNING_JOBS)


def _load_agent_matrix_jobs_if_needed() -> None:
    global AGENT_MATRIX_JOBS_LOADED
    if AGENT_MATRIX_JOBS_LOADED:
        return
    with AGENT_MATRIX_LOCK:
        if AGENT_MATRIX_JOBS_LOADED:
            return
        path = _agent_matrix_jobs_state_path()
        try:
            payload = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            jobs = payload.get("jobs") if isinstance(payload, dict) else {}
            if isinstance(jobs, dict):
                AGENT_MATRIX_JOBS.update({str(key): dict(value) for key, value in jobs.items() if isinstance(value, dict)})
            _refresh_recovered_component_jobs_locked(AGENT_MATRIX_JOBS, _persist_agent_matrix_jobs_locked)
        except (OSError, json.JSONDecodeError, TypeError):
            pass
        AGENT_MATRIX_JOBS_LOADED = True


def _load_research_agent_matrix_jobs_if_needed() -> None:
    global RESEARCH_AGENT_MATRIX_JOBS_LOADED
    if RESEARCH_AGENT_MATRIX_JOBS_LOADED:
        return
    with RESEARCH_AGENT_MATRIX_LOCK:
        if RESEARCH_AGENT_MATRIX_JOBS_LOADED:
            return
        path = _research_agent_matrix_jobs_state_path()
        try:
            payload = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            jobs = payload.get("jobs") if isinstance(payload, dict) else {}
            if isinstance(jobs, dict):
                RESEARCH_AGENT_MATRIX_JOBS.update({str(key): dict(value) for key, value in jobs.items() if isinstance(value, dict)})
            _refresh_recovered_component_jobs_locked(RESEARCH_AGENT_MATRIX_JOBS, _persist_research_agent_matrix_jobs_locked)
        except (OSError, json.JSONDecodeError, TypeError):
            pass
        RESEARCH_AGENT_MATRIX_JOBS_LOADED = True


def _load_retrieval_policy_learning_jobs_if_needed() -> None:
    global RETRIEVAL_POLICY_LEARNING_JOBS_LOADED
    if RETRIEVAL_POLICY_LEARNING_JOBS_LOADED:
        return
    with RETRIEVAL_POLICY_LEARNING_LOCK:
        if RETRIEVAL_POLICY_LEARNING_JOBS_LOADED:
            return
        path = _retrieval_policy_learning_jobs_state_path()
        try:
            payload = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            jobs = payload.get("jobs") if isinstance(payload, dict) else {}
            if isinstance(jobs, dict):
                RETRIEVAL_POLICY_LEARNING_JOBS.update({str(key): dict(value) for key, value in jobs.items() if isinstance(value, dict)})
            _refresh_recovered_component_jobs_locked(RETRIEVAL_POLICY_LEARNING_JOBS, _persist_retrieval_policy_learning_jobs_locked)
        except (OSError, json.JSONDecodeError, TypeError):
            pass
        RETRIEVAL_POLICY_LEARNING_JOBS_LOADED = True


def _refresh_recovered_component_jobs_locked(jobs: dict[str, dict], persist) -> None:
    changed = False
    for job in jobs.values():
        if job.get("status") not in {"queued", "running", "stopping"}:
            continue
        pid = _job_pid(job)
        if pid and _pid_is_running(pid):
            job["recovered"] = True
        else:
            job["status"] = "failed"
            job["error"] = "UI server restarted before the worker could be recovered; no active worker process was found."
            job["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        job["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        changed = True
    if changed:
        persist()


def _reconcile_agent_matrix_liveness_locked(job_id: str | None = None) -> None:
    """Expose an exited matrix worker as a terminal UI failure."""
    changed = False
    for current_id, job in AGENT_MATRIX_JOBS.items():
        if job_id is not None and current_id != job_id:
            continue
        if job.get("status") not in {"queued", "running", "stopping"}:
            continue
        pid = _job_pid(job)
        if not pid or _pid_is_running(pid):
            continue
        job["status"] = "failed"
        job["error"] = "Agent matrix worker exited before publishing a terminal UI result."
        job["current_case_id"] = None
        job["current_stage"] = None
        job["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        job["updated_at"] = job["completed_at"]
        changed = True
    if changed:
        _persist_agent_matrix_jobs_locked()


def _component_workflow(run_id: str, snapshot: dict | None = None) -> str:
    if run_id.startswith(EXTERNAL_EVAL_RUN_PREFIX):
        return str((snapshot or {}).get("workflow") or "evaluation")
    if run_id.startswith("agent-matrix-"):
        return "agent_matrix"
    if run_id.startswith("pipeline-suite-"):
        return "pipeline_component_suite"
    if run_id.startswith("agent-run-"):
        return "agent_chat" if (snapshot or {}).get("surface") == "chat" else "agent_lab"
    if run_id.startswith("bm25-reconcile-"):
        return "bm25_reconciliation"
    return "question_matrix"


def _publish_component_event(
    run_id: str,
    *,
    workflow: str,
    phase: str,
    status: str,
    entity_type: str = "run",
    entity_id: str | None = None,
    provisional: bool = True,
    payload: dict | None = None,
    total: int | None = None,
    artifact_ref: str | None = None,
) -> None:
    completed = status.lower() in TERMINAL_RUN_STATUSES
    event = _ui_event_journal().publish(
        run_id=run_id,
        workflow=workflow,
        phase=phase,
        entity_type=entity_type,
        entity_id=entity_id or run_id,
        status=status,
        completed=completed,
        total=total,
        provisional=provisional and not completed,
        payload=payload or {},
        artifact_ref=artifact_ref,
    )
    RUN_EVENT_REGISTRY.observe(
        run_id,
        workflow=workflow,
        status=status,
        last_sequence=event.sequence,
        metadata=_component_run_snapshot(run_id) or {},
    )


def _try_publish_component_event(run_id: str, **kwargs: object) -> None:
    """Keep observability failures from changing evaluator outcomes."""
    try:
        _publish_component_event(run_id, **kwargs)
    except Exception as error:  # pragma: no cover - exercised through degraded-host behavior
        print(
            f"UI event journal publish failed for {run_id}: {error.__class__.__name__}: {error}",
            file=sys.stderr,
            flush=True,
        )


def _activity_log_projection(events: list[Any]) -> tuple[list[dict[str, Any]], list[str]]:
    """Reconcile historical event status with current run authority.

    Journal envelopes describe what was true when an event was recorded.  They
    are intentionally immutable and therefore cannot, by themselves, prove
    that a run is still active after a process exit or server restart.  The
    current controller/persisted-lock snapshot is authoritative for liveness;
    when it is absent or invalid we fail closed as inactive without rewriting
    the historical envelope.
    """
    snapshots: dict[str, dict | None] = {}
    projected: list[dict[str, Any]] = []
    active_run_ids: set[str] = set()
    for event in events:
        run_id = str(event.run_id)
        if run_id not in snapshots:
            try:
                snapshots[run_id] = (
                    _component_run_snapshot(run_id)
                    if _is_component_event_run(run_id)
                    else None
                )
            except Exception:
                # Activity-log rendering is diagnostic.  A broken authority
                # lookup must never convert historical progress into a live
                # claim or make the entire feed unavailable.
                snapshots[run_id] = None
        snapshot = snapshots[run_id]
        authoritative_status = str((snapshot or {}).get("status") or "").strip().casefold()
        active = authoritative_status in ACTIVE_RUN_STATUSES
        if active:
            active_run_ids.add(run_id)
        item = event.to_dict()
        item["active"] = active
        item["current_status"] = authoritative_status or "inactive"
        item["run_activity"] = {
            "active": active,
            "current_status": authoritative_status or "inactive",
            "recorded_status": event.status,
            "authority": "controller_or_lock" if snapshot is not None else "no_live_controller_or_lock",
            "reconciled": event.status.casefold() not in TERMINAL_RUN_STATUSES and not active,
        }
        projected.append(item)
    return projected, sorted(active_run_ids)


def _component_event_rows(run_id: str, *, after: int, limit: int) -> list[dict]:
    page = _ui_event_journal().replay(run_id, after=after, limit=limit)
    return [
        {
            "event_index": event.sequence,
            "event_json": {"event": event.phase, **deepcopy(event.payload)},
            "created_at": event.timestamp,
            "envelope": event.to_dict(),
        }
        for event in page.events
    ]


def _bm25_reconciliation_artifact_path(run_id: str) -> Path:
    return TEST_REPORTS_DIR / f"bm25_reconciliation_{run_id}.json"


def _start_bm25_reconciliation_job(payload: dict) -> dict:
    mode = str(payload.get("mode") or "dry_run").strip().lower()
    if mode not in {"dry_run", "apply"}:
        raise ValueError("mode must be dry_run or apply")
    requested_corpus_id = payload.get("corpus_id")
    corpus_id = str(requested_corpus_id or DEFAULT_CORPUS_ID).strip()
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,120}", corpus_id):
        raise ValueError("invalid corpus_id")
    request: dict[str, Any] = {"mode": mode, "corpus_id": corpus_id}
    if mode == "apply":
        plan_run_id = str(payload.get("plan_run_id") or "")
        accepted_sha = str(payload.get("accepted_plan_sha256") or "").lower()
        snapshot_ref = str(payload.get("snapshot_ref") or "").strip()
        if not re.fullmatch(r"bm25-reconcile-[0-9a-f]{12}", plan_run_id):
            raise ValueError("apply requires a valid dry-run plan_run_id")
        if not re.fullmatch(r"[0-9a-f]{64}", accepted_sha):
            raise ValueError("apply requires accepted_plan_sha256")
        if not snapshot_ref:
            raise ValueError("apply requires snapshot_ref")
        plan_path = _bm25_reconciliation_artifact_path(plan_run_id)
        if not plan_path.is_file():
            raise ValueError("accepted dry-run plan artifact was not found")
        accepted = json.loads(plan_path.read_text(encoding="utf-8"))
        if (
            accepted.get("schema") != BM25_RECONCILIATION_ARTIFACT_SCHEMA
            or accepted.get("mode") != "dry_run"
            or accepted.get("status") != "completed"
            or accepted.get("plan_sha256") != accepted_sha
            or str((accepted.get("plan") or {}).get("corpus_id") or "") != corpus_id
        ):
            raise ValueError("accepted dry-run plan does not match this apply request")
        request.update({
            "plan_run_id": plan_run_id,
            "accepted_plan_sha256": accepted_sha,
            "snapshot_ref": snapshot_ref,
            "plan_path": str(plan_path),
        })

    with BM25_RECONCILIATION_LOCK:
        if any(item.get("status") in {"queued", "running"} for item in BM25_RECONCILIATION_JOBS.values()):
            raise RuntimeError("a BM25 reconciliation job is already active")
        run_id = f"bm25-reconcile-{uuid.uuid4().hex[:12]}"
        job = {
            "id": run_id,
            "run_id": run_id,
            **request,
            "status": "queued",
            "current_stage": "queued",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "artifact": str(_bm25_reconciliation_artifact_path(run_id).relative_to(MANUALS_ROOT)),
            "status_url": f"/local/bm25-reconciliation/jobs/{run_id}",
            "event_url": f"/local/run-events/subscribe?run_id={run_id}",
            "workspace": "production-readiness/bm25-reconciliation",
        }
        BM25_RECONCILIATION_JOBS[run_id] = job
    _try_publish_component_event(
        run_id,
        workflow="bm25_reconciliation",
        phase="job_queued",
        status="queued",
        payload={"mode": mode, "corpus_id": corpus_id},
    )
    Thread(target=_run_bm25_reconciliation_job, args=(run_id,), daemon=True).start()
    return deepcopy(job)


def _run_bm25_reconciliation_job(run_id: str) -> None:
    with BM25_RECONCILIATION_LOCK:
        job = BM25_RECONCILIATION_JOBS[run_id]
        job["status"] = "running"
        job["current_stage"] = "starting"
        job["started_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        request = deepcopy(job)
    _try_publish_component_event(
        run_id,
        workflow="bm25_reconciliation",
        phase="job_started",
        status="running",
        payload={"mode": request["mode"], "corpus_id": request["corpus_id"]},
    )

    def progress(phase: str, detail: dict[str, Any]) -> None:
        with BM25_RECONCILIATION_LOCK:
            current = BM25_RECONCILIATION_JOBS[run_id]
            current["current_stage"] = phase
            current["progress"] = detail
            current["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _try_publish_component_event(
            run_id,
            workflow="bm25_reconciliation",
            phase=phase,
            status="running",
            payload=detail,
            total=int(detail.get("total") or 0) or None,
        )

    output = _bm25_reconciliation_artifact_path(run_id)
    try:
        if request["mode"] == "dry_run":
            artifact = write_dry_run_artifact(
                run_id=run_id,
                corpus_id=request["corpus_id"],
                output=output,
                progress=progress,
            )
        else:
            artifact = apply_accepted_plan(
                run_id=run_id,
                plan_artifact=Path(request["plan_path"]),
                accepted_plan_sha256=request["accepted_plan_sha256"],
                snapshot_ref=request["snapshot_ref"],
                output=output,
                progress=progress,
            )
        with BM25_RECONCILIATION_LOCK:
            job = BM25_RECONCILIATION_JOBS[run_id]
            job["status"] = "completed"
            job["current_stage"] = "reconciled"
            job["plan_sha256"] = artifact["plan_sha256"]
            job["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _try_publish_component_event(
            run_id,
            workflow="bm25_reconciliation",
            phase="job_completed",
            status="completed",
            provisional=False,
            payload={"mode": request["mode"], "plan_sha256": artifact["plan_sha256"]},
            artifact_ref=str(output.relative_to(MANUALS_ROOT)),
        )
    except Exception as error:
        failure = f"{error.__class__.__name__}: {error}"
        if not output.exists():
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("x", encoding="utf-8") as handle:
                json.dump({
                    "schema": BM25_RECONCILIATION_ARTIFACT_SCHEMA,
                    "run_id": run_id,
                    "mode": request["mode"],
                    "status": "failed",
                    "error": failure,
                    "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }, handle, indent=2, sort_keys=True)
                handle.write("\n")
        with BM25_RECONCILIATION_LOCK:
            job = BM25_RECONCILIATION_JOBS[run_id]
            job["status"] = "failed"
            job["current_stage"] = "failed"
            job["error"] = failure
            job["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _try_publish_component_event(
            run_id,
            workflow="bm25_reconciliation",
            phase="job_failed",
            status="failed",
            provisional=False,
            payload={"error": failure},
            artifact_ref=str(output.relative_to(MANUALS_ROOT)),
        )


@dataclass(frozen=True)
class UiPrincipal:
    subject: str
    role: str
    tenant_id: str
    expires_at: float


class UiAuthenticationError(ValueError):
    pass


def _b64url_decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def _validated_ui_principal(token: str) -> UiPrincipal:
    """Validate an inbound gateway HS256 identity; unsigned/local tokens are rejected."""
    parts = token.split(".")
    if len(parts) != 3 or not UI_JWT_SECRET:
        raise UiAuthenticationError("Invalid authentication credentials.")
    encoded_header, encoded_payload, encoded_signature = parts
    try:
        header = json.loads(_b64url_decode(encoded_header))
        claims = json.loads(_b64url_decode(encoded_payload))
        signature = _b64url_decode(encoded_signature)
    except (ValueError, TypeError, json.JSONDecodeError):
        raise UiAuthenticationError("Invalid authentication credentials.") from None
    if header.get("alg") != "HS256" or header.get("typ", "JWT") != "JWT":
        raise UiAuthenticationError("Invalid authentication credentials.")
    expected = hmac.new(
        UI_JWT_SECRET.encode("utf-8"),
        f"{encoded_header}.{encoded_payload}".encode("ascii"),
        hashlib.sha256,
    ).digest()
    if not hmac.compare_digest(signature, expected):
        raise UiAuthenticationError("Invalid authentication credentials.")
    now = time.time()
    exp = claims.get("exp")
    if not isinstance(exp, (int, float)) or now > float(exp) + UI_JWT_CLOCK_SKEW_SECONDS:
        raise UiAuthenticationError("Authentication credentials expired.")
    if isinstance(claims.get("nbf"), (int, float)) and now + UI_JWT_CLOCK_SKEW_SECONDS < float(claims["nbf"]):
        raise UiAuthenticationError("Authentication credentials are not active.")
    if UI_JWT_ISSUER and claims.get("iss") != UI_JWT_ISSUER:
        raise UiAuthenticationError("Invalid authentication credentials.")
    if UI_JWT_AUDIENCE:
        audiences = claims.get("aud")
        audiences = audiences if isinstance(audiences, list) else [audiences]
        if UI_JWT_AUDIENCE not in audiences:
            raise UiAuthenticationError("Invalid authentication credentials.")
    role_claim = claims.get("role") or claims.get("roles")
    role = role_claim[0] if isinstance(role_claim, list) and role_claim else role_claim
    subject = str(claims.get("sub") or "")
    tenant_id = str(claims.get("tenant_id") or claims.get("tid") or "")
    if not subject or not tenant_id or role not in {"admin", "operator", "end_user", "auditor"}:
        raise UiAuthenticationError("Invalid authentication credentials.")
    return UiPrincipal(subject=subject, role=str(role), tenant_id=tenant_id, expires_at=float(exp))


def _is_loopback_host(value: str) -> bool:
    return value.strip("[]").lower() in {"127.0.0.1", "::1", "localhost"}


def _upstream_authorization() -> str:
    if not UI_UPSTREAM_TOKEN:
        raise RuntimeError("The UI server-to-API credential is not configured.")
    return f"Bearer {UI_UPSTREAM_TOKEN}"


_UPSTREAM_INGESTION_ACTION_RE = re.compile(r"^/documents/[^/]+/(?:ingest|reingest)$")


def _is_upstream_ingestion_request(method: str, path: str) -> bool:
    if method.upper() != "POST":
        return False
    return path == "/documents/upload" or bool(_UPSTREAM_INGESTION_ACTION_RE.fullmatch(path))


def _upstream_ingestion_admission_is_open(authorization: str) -> bool:
    """Fail closed before the UI proxy consumes an ingestion request body."""
    request = Request(
        f"{API_BASE}/ingestion/admission",
        headers={"Authorization": authorization, "Accept": "application/json"},
        method="GET",
    )
    try:
        with urlopen(request, timeout=5) as response:
            raw = response.read(4097)
        if len(raw) > 4096:
            return False
        payload = json.loads(raw.decode("utf-8"))
    except (HTTPError, ConnectionError, SocketTimeout, URLError, TimeoutError, OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    return isinstance(payload, dict) and payload.get("paused") is False


def _validate_ui_startup() -> None:
    production = os.getenv("APP_ENV", "development").strip().lower() in {"production", "prod"}
    failures: list[str] = []
    if UI_UNSAFE_LOCAL_MODE and not _is_loopback_host(UI_BIND_HOST):
        failures.append("MANUALS_RAG_UI_UNSAFE_LOCAL requires a loopback MANUALS_RAG_UI_BIND_HOST")
    if production and UI_UNSAFE_LOCAL_MODE:
        failures.append("MANUALS_RAG_UI_UNSAFE_LOCAL is forbidden in production")
    if production and UI_DEBUG_MODE:
        failures.append("MANUALS_RAG_UI_DEBUG_MODE is forbidden in production")
    if production and not UI_JWT_SECRET:
        failures.append("MANUALS_RAG_UI_JWT_SECRET or AUTH_JWT_SECRET is required in production")
    if production and not UI_UPSTREAM_TOKEN:
        failures.append("MANUALS_RAG_UI_API_TOKEN is required in production")
    if failures:
        raise RuntimeError("Unsafe UI configuration: " + "; ".join(failures))


class ManualsRagUiHandler(SimpleHTTPRequestHandler):
    # The debug console issues many short polling requests.  Persistent
    # HTTP/1.1 sockets otherwise consume one ThreadingHTTPServer thread per
    # browser connection and can eventually starve the live job status path.
    # Event streams are independently bounded and explicitly close at their
    # terminal event or stream lifetime.
    protocol_version = "HTTP/1.0"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(STATIC_DIR), **kwargs)

    def parse_request(self) -> bool:
        """Close short polling sockets after each response.

        Browsers still send HTTP/1.1 keep-alive requests even though this
        handler deliberately serves HTTP/1.0 responses.  The base handler can
        therefore leave those sockets persistent, and a browser refresh or a
        reverse proxy disconnect moves them into CLOSE_WAIT while the
        ThreadingHTTPServer thread remains occupied.  The console has many
        short polling endpoints, so that leak eventually consumes the bounded
        request slots and surfaces remotely as an interrupted connection.

        Event-stream handlers stay alive inside their request method and are
        closed when the stream ends; forcing close here only prevents a
        completed handler from reusing the socket.
        """
        parsed = super().parse_request()
        if parsed:
            self.close_connection = True
        return parsed

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        self.send_header("Content-Security-Policy", "default-src 'self'; connect-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        super().end_headers()

    def _unsafe_local_principal(self) -> UiPrincipal | None:
        debug_mode = bool(getattr(self.server, "ui_debug_mode", UI_DEBUG_MODE))
        enabled = debug_mode or bool(getattr(self.server, "ui_unsafe_local_mode", UI_UNSAFE_LOCAL_MODE))
        bind_host = str(getattr(self.server, "ui_bind_host", self.server.server_address[0]))
        loopback_allowed = debug_mode or (_is_loopback_host(bind_host) and _is_loopback_host(str(self.client_address[0])))
        if enabled and loopback_allowed:
            return UiPrincipal(
                subject="unsafe-loopback-developer",
                role="admin",
                tenant_id="local-tenant",
                expires_at=time.time() + UI_SESSION_TTL_SECONDS,
            )
        return None

    def _request_session_id(self) -> str:
        cookies: dict[str, str] = {}
        for item in (self.headers.get("Cookie") or "").split(";"):
            key, separator, value = item.strip().partition("=")
            if separator:
                cookies[key] = value
        return cookies.get(UI_SESSION_COOKIE, "")

    def _session_principal(self) -> tuple[UiPrincipal | None, str]:
        session_id = self._request_session_id()
        if not session_id:
            return None, ""
        with UI_SESSIONS_LOCK:
            session = UI_SESSIONS.get(session_id)
            if session and float(session.get("expires_at") or 0) <= time.time():
                UI_SESSIONS.pop(session_id, None)
                session = None
        if not session:
            return None, ""
        principal = session.get("principal")
        return (principal if isinstance(principal, UiPrincipal) else None), str(session.get("csrf_token") or "")

    def _request_principal(self) -> tuple[UiPrincipal, str]:
        authorization = self.headers.get("Authorization") or ""
        if authorization:
            if not authorization.startswith("Bearer "):
                raise UiAuthenticationError("Invalid authentication credentials.")
            return _validated_ui_principal(authorization.removeprefix("Bearer ").strip()), "bearer"
        session_principal, csrf_token = self._session_principal()
        if session_principal:
            return session_principal, f"session:{csrf_token}"
        unsafe = self._unsafe_local_principal()
        if unsafe:
            return unsafe, "unsafe-local"
        raise UiAuthenticationError("Authentication required.")

    def _allowed_roles(self, path: str, *, mutation: bool) -> set[str]:
        if not mutation and (
            path == "/local/auth/session"
            or path == "/local/source-page"
            or path == "/local/agent-chat/current"
            or path == "/local/agent-runs/current"
            or path.startswith("/local/agent-runs/jobs/")
        ):
            return {"admin", "operator", "end_user", "auditor"}
        if mutation and path == "/local/auth/logout":
            return {"admin", "operator", "end_user", "auditor"}
        if mutation and path in {
            "/local/agent-chat/session",
            "/local/agent-chat/run",
            "/local/agent-runs/run",
        }:
            return {"admin", "operator", "end_user"}
        if mutation:
            return {"admin", "operator"}
        return {"admin", "operator", "auditor"}

    def _authorize_request(self, path: str, *, mutation: bool) -> UiPrincipal | None:
        try:
            principal, mechanism = self._request_principal()
        except UiAuthenticationError:
            self._send_json_error(401, "Authentication required.", extra_headers={"WWW-Authenticate": "Bearer"})
            return None
        if principal.role not in self._allowed_roles(path, mutation=mutation):
            self._send_json_error(403, "Insufficient role.")
            return None
        if mutation and mechanism.startswith("session:"):
            expected = mechanism.partition(":")[2]
            supplied = self.headers.get("X-CSRF-Token") or ""
            if not expected or not hmac.compare_digest(supplied, expected):
                self._send_json_error(403, "CSRF validation failed.")
                return None
        self.ui_principal = principal
        return principal

    def _create_authenticated_session(self) -> None:
        principal = self._authorize_request("/local/auth/session", mutation=False)
        if principal is None:
            return
        now = time.time()
        if principal.expires_at <= now:
            self._send_json_error(401, "Authentication credentials expired.", extra_headers={"WWW-Authenticate": "Bearer"})
            return
        session_id = secrets.token_urlsafe(32)
        csrf_token = secrets.token_urlsafe(32)
        expires_at = min(now + UI_SESSION_TTL_SECONDS, principal.expires_at)
        prior_session_id = self._request_session_id()
        with UI_SESSIONS_LOCK:
            for expired_id, session in list(UI_SESSIONS.items()):
                if float(session.get("expires_at") or 0) <= now:
                    UI_SESSIONS.pop(expired_id, None)
            if prior_session_id:
                UI_SESSIONS.pop(prior_session_id, None)
            UI_SESSIONS[session_id] = {"principal": principal, "csrf_token": csrf_token, "expires_at": expires_at}
        remaining_seconds = max(1, int(expires_at - time.time()))
        cookie = self._session_cookie(session_id, max_age=remaining_seconds)
        self._send_json_response(
            201,
            {
                "csrf_token": csrf_token,
                "expires_at": expires_at,
                "principal": {"subject": principal.subject, "role": principal.role, "tenant_id": principal.tenant_id},
            },
            extra_headers={"Set-Cookie": cookie},
        )

    def _session_cookie(self, value: str, *, max_age: int) -> str:
        secure = "; Secure" if os.getenv("APP_ENV", "development").lower() in {"production", "prod"} else ""
        return f"{UI_SESSION_COOKIE}={value}; Path=/; HttpOnly; SameSite=Strict; Max-Age={max_age}{secure}"

    def _logout_authenticated_session(self) -> None:
        session_id = self._request_session_id()
        if session_id:
            with UI_SESSIONS_LOCK:
                UI_SESSIONS.pop(session_id, None)
        self._send_json_response(
            200,
            {"signed_out": True},
            extra_headers={"Set-Cookie": self._session_cookie("", max_age=0)},
        )

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if (parsed.path.startswith("/local/") or parsed.path.startswith("/api/")) and self._authorize_request(parsed.path, mutation=False) is None:
            return
        if parsed.path.startswith("/local/agent-runs/repair-requests/"):
            self._local_agent_repair_request(parsed.path.rsplit("/", 1)[-1])
            return
        if parsed.path == "/local/production-readiness":
            self._local_production_readiness()
            return
        if parsed.path == "/local/haystack-pipeline":
            try:
                from manuals_rag_retrieval.haystack_pipeline import pipeline_graph_metadata, pipeline_metadata

                query = parse_qs(parsed.query)
                payload = pipeline_metadata() if query.get("serialize") == ["1"] else pipeline_graph_metadata()
                self._send_json_response(200, payload)
            except Exception as error:
                self._send_json_response(
                    503,
                    {
                        "id": "manuals-rag-haystack-retrieval-v1",
                        "haystack_available": False,
                        "detail": f"Haystack pipeline view unavailable: {error.__class__.__name__}",
                    },
                )
            return
        if parsed.path == "/local/haystack-pipelines":
            filename = str((parse_qs(parsed.query).get("name") or [""])[0]).strip()
            if filename:
                self._local_haystack_pipeline_file(filename)
            else:
                self._local_haystack_pipeline_files()
            return
        if parsed.path == "/local/agent-chat/current":
            self._local_current_agent_chat_job()
            return
        if parsed.path.startswith("/local/agent-runs/jobs/"):
            self._local_agent_live_job(parsed.path.rsplit("/", 1)[-1])
            return
        if parsed.path == "/local/agent-runs/current":
            self._local_current_agent_live_job()
            return
        if parsed.path == "/local/ingestion-runs":
            self._local_ingestion_runs()
            return
        if parsed.path == "/local/bm25-reconciliation":
            self._local_bm25_reconciliation_runs()
            return
        if parsed.path.startswith("/local/bm25-reconciliation/jobs/"):
            self._local_bm25_reconciliation_job(parsed.path.rsplit("/", 1)[-1])
            return
        if parsed.path.startswith("/local/agent-matrix/jobs/"):
            self._local_agent_matrix_job(parsed.path.rsplit("/", 1)[-1])
            return
        if parsed.path == "/local/agent-matrix":
            self._local_agent_matrix()
            return
        if parsed.path.startswith("/local/research-agent-matrix/jobs/"):
            self._local_research_agent_matrix_job(parsed.path.rsplit("/", 1)[-1])
            return
        if parsed.path == "/local/research-agent-matrix":
            self._local_research_agent_matrix()
            return
        if parsed.path.startswith("/local/retrieval-policy-learning/jobs/"):
            self._local_retrieval_policy_learning_job(parsed.path.rsplit("/", 1)[-1])
            return
        if parsed.path == "/local/retrieval-policy-learning":
            self._local_retrieval_policy_learning()
            return
        if parsed.path == "/local/onsite-agent-eval":
            self._send_json_response(200, _build_onsite_agent_eval())
            return
        if parsed.path.startswith("/local/question-matrix/jobs/"):
            self._local_question_matrix_job(parsed.path.rsplit("/", 1)[-1])
            return
        if parsed.path.startswith("/local/pipeline-component-suite/jobs/"):
            self._local_pipeline_component_suite_job(parsed.path.rsplit("/", 1)[-1])
            return
        if parsed.path.startswith("/local/ingestion-runs/") and parsed.path.endswith("/subscribe"):
            self._local_ingestion_run_stream(parsed.path.split("/")[-2])
            return
        if parsed.path == "/local/question-matrix":
            if parse_qs(parsed.query).get("summary") == ["1"]:
                self._local_question_matrix_summary()
            else:
                self._local_question_matrix()
            return
        if parsed.path == "/local/pipeline-component-suite":
            self._local_pipeline_component_suite()
            return
        if parsed.path.startswith("/local/run-events"):
            self._local_run_events()
            return
        if parsed.path == "/local/activity-log":
            events = _ui_event_journal().recent(limit=200)
            projected, active_run_ids = _activity_log_projection(events)
            self._send_json_response(200, {
                "events": projected,
                "active_run_ids": active_run_ids,
                "liveness_authority": "controller_or_lock",
            })
            return
        if parsed.path == "/local/model-output":
            path = TEST_REPORTS_DIR / "ollama_events.jsonl"
            events = []
            if path.exists():
                for line in path.read_text(encoding="utf-8", errors="replace").splitlines()[-100:]:
                    try: events.append(json.loads(line))
                    except json.JSONDecodeError: continue
            self._send_json_response(200, {"events": events})
            return
        if parsed.path == "/local/inference-routing":
            try:
                limit = int((parse_qs(parsed.query).get("limit") or ["50"])[0])
            except ValueError:
                limit = 50
            events = _recent_inference_routing_events(limit=limit)
            self._send_json_response(200, {
                "events": events,
                "source": str(INFERENCE_ROUTING_EVENT_FILE),
                "updated_at": events[0].get("ts") if events else None,
            })
            return
        if parsed.path == "/local/improvement-loop":
            directory = TEST_REPORTS_DIR / "improvement_loop"
            records = []
            if directory.exists():
                for path in sorted(directory.glob("*.json"), key=lambda item: item.stat().st_mtime, reverse=True)[:20]:
                    if path.name.endswith(".review.json") or path.name.endswith(".codex-next.json"):
                        continue
                    try:
                        payload = json.loads(path.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        continue
                    summary = payload.get("summary") or {}
                    handoff = payload.get("handoff") or {}
                    handoff.setdefault("available_actions", _improvement_actions(summary))
                    codex = payload.get("codex") or {}
                    request_id = str(codex.get("request_id") or "")
                    if request_id:
                        bridge_status = _codex_bridge_request("GET", f"/v1/turns/{quote(request_id, safe='')}")
                        if bridge_status:
                            codex = bridge_status
                            if payload.get("codex") != codex:
                                payload["codex"] = codex
                                _persist_improvement_payload(path, payload)
                    records.append({"run_id": payload.get("run_id"), "dataset": payload.get("dataset"), "created_at": payload.get("created_at"), "summary": summary, "review": payload.get("review") or {}, "handoff": handoff, "codex": codex, "path": path.name})
            self._send_json_response(200, {"records": records, "updated_at": time.time()})
            return
        if parsed.path == "/local/source-page":
            self._local_source_page(parsed)
            return
        if self.path.startswith("/api/"):
            self._proxy()
            return
        super().do_GET()

    def do_HEAD(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path.startswith("/local/") or parsed.path.startswith("/api/"):
            if self._authorize_request(urlparse(self.path).path, mutation=False) is None:
                return
            if parsed.path.startswith("/api/"):
                self._proxy()
                return
        super().do_HEAD()

    def _reject_unsupported_mutation(self) -> None:
        path = urlparse(self.path).path
        if (path.startswith("/local/") or path.startswith("/api/")) and self._authorize_request(path, mutation=True) is None:
            return
        self._send_json_error(405, "Method not allowed.", extra_headers={"Allow": "GET, HEAD, POST"})

    do_PUT = _reject_unsupported_mutation
    do_PATCH = _reject_unsupported_mutation
    do_DELETE = _reject_unsupported_mutation

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/local/auth/session":
            self._create_authenticated_session()
            return
        if parsed.path == "/local/auth/logout":
            if self._authorize_request(parsed.path, mutation=True) is not None:
                self._logout_authenticated_session()
            return
        if (parsed.path.startswith("/local/") or parsed.path.startswith("/api/")) and self._authorize_request(parsed.path, mutation=True) is None:
            return
        if parsed.path == "/local/agent-runs/repair-requests":
            self._create_agent_repair_request()
            return
        if parsed.path == "/local/haystack-pipelines/import":
            self._import_haystack_pipeline()
            return
        if parsed.path == "/local/improvement-loop/review":
            self._review_improvement_loop()
            return
        if parsed.path == "/local/improvement-loop/codex-options":
            self._generate_improvement_options()
            return
        if parsed.path == "/local/agent-chat/session":
            self._agent_chat_session_control()
            return
        if parsed.path == "/local/agent-chat/run":
            self._start_local_agent_chat_run()
            return
        if parsed.path == "/local/agent-runs/run":
            self._start_local_agent_live_run()
            return
        if parsed.path == "/local/ingestion-runs/run":
            self._start_local_ingestion_runs()
            return
        if parsed.path == "/local/bm25-reconciliation/run":
            self._start_local_bm25_reconciliation_run()
            return
        if parsed.path == "/local/agent-matrix/run":
            self._start_local_agent_matrix_run()
            return
        if parsed.path == "/local/research-agent-matrix/run":
            self._start_local_research_agent_matrix_run()
            return
        if parsed.path == "/local/retrieval-policy-learning/run":
            self._start_local_retrieval_policy_learning_run()
            return
        if parsed.path == "/local/onsite-agent-eval/run":
            try:
                content_length = int(self.headers.get("Content-Length") or "0")
                body = self.rfile.read(content_length) if content_length else b"{}"
                self._send_json_response(202, _start_onsite_agent_eval(json.loads(body.decode("utf-8") or "{}")))
            except ValueError as error:
                self._send_json_error(400, str(error))
            return
        if parsed.path == "/local/question-matrix/run":
            self._start_local_question_matrix_run()
            return
        if parsed.path == "/local/pipeline-component-suite/run":
            self._start_local_pipeline_component_suite_run()
            return
        if parsed.path == "/local/question-matrix/generate":
            self._start_local_question_generation()
            return
        if parsed.path == "/local/question-matrix/clear":
            self._clear_local_question_matrix_results()
            return
        if parsed.path == "/local/question-matrix/questions/clear":
            self._clear_local_question_matrix_questions()
            return
        if parsed.path == "/local/question-matrix/bank/reset":
            self._reset_local_question_matrix_bank()
            return
        if parsed.path.startswith("/local/question-matrix/jobs/") and parsed.path.endswith("/stop"):
            self._stop_local_question_matrix_job(parsed.path.split("/")[-2])
            return
        if parsed.path.startswith("/local/pipeline-component-suite/jobs/") and parsed.path.endswith("/stop"):
            self._stop_local_pipeline_component_suite_job(parsed.path.split("/")[-2])
            return
        if self.path.startswith("/api/"):
            self._proxy()
            return
        self.send_error(404, "Not found")

    def _start_local_ingestion_runs(self) -> None:
        """Queue selected documents through the UI-owned ingestion boundary."""
        try:
            length = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            document_ids = [str(value) for value in body.get("document_ids") or [] if str(value).strip()]
            if not document_ids or len(document_ids) > 50:
                raise ValueError("document_ids must contain between 1 and 50 documents")
            from manuals_rag_common.ingestion_target import validate_ui_ingestion_target

            validate_ui_ingestion_target(
                document_ids=document_ids,
                target_intent=body.get("target_intent"),
            )
            queued, failures = [], []
            for document_id in document_ids:
                try:
                    request = Request(
                        f"{API_BASE}/documents/{quote(document_id, safe='')}/ingest",
                        data=b"{}",
                        headers={
                            "Authorization": _upstream_authorization(),
                            "Content-Type": "application/json",
                        },
                        method="POST",
                    )
                    with urlopen(request, timeout=30) as response:
                        queued.append(json.loads(response.read().decode("utf-8")))
                except Exception as error:
                    failures.append({"document_id": document_id, "error": error.__class__.__name__})
            self._send_json_response(202, {"queued": queued, "failures": failures})
        except (ValueError, json.JSONDecodeError) as error:
            self._send_json_error(400, str(error))

    def _start_local_bm25_reconciliation_run(self) -> None:
        try:
            length = int(self.headers.get("Content-Length") or "0")
            if length > 16384:
                raise ValueError("BM25 reconciliation request is too large")
            body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            self._send_json_response(202, _start_bm25_reconciliation_job(body))
        except (ValueError, json.JSONDecodeError) as error:
            self._send_json_error(400, str(error))
        except RuntimeError as error:
            self._send_json_error(409, str(error))

    def _local_bm25_reconciliation_runs(self) -> None:
        with BM25_RECONCILIATION_LOCK:
            runs = [deepcopy(item) for item in reversed(list(BM25_RECONCILIATION_JOBS.values()))]
        known = {str(item.get("run_id") or "") for item in runs}
        for path in sorted(TEST_REPORTS_DIR.glob("bm25_reconciliation_bm25-reconcile-*.json"), reverse=True):
            run_id = path.stem.removeprefix("bm25_reconciliation_")
            if run_id in known:
                continue
            persisted = _persisted_bm25_reconciliation_job(run_id)
            if persisted:
                runs.append(persisted)
        active = next((item for item in runs if item.get("status") in {"queued", "running"}), None)
        self._send_json_response(200, {
            "active_run": active,
            "latest_run": runs[0] if runs else None,
            "runs": runs[:25],
        })

    def _local_bm25_reconciliation_job(self, job_id: str) -> None:
        with BM25_RECONCILIATION_LOCK:
            job = deepcopy(BM25_RECONCILIATION_JOBS.get(job_id))
        job = job or _persisted_bm25_reconciliation_job(job_id)
        if not job:
            self._send_json_error(404, "BM25 reconciliation job not found")
            return
        self._send_json_response(200, job)

    def _proxy(self) -> None:
        upstream_path = self.path.removeprefix("/api")
        target = f"{API_BASE}{upstream_path}"
        try:
            upstream_authorization = _upstream_authorization()
        except RuntimeError:
            self._send_json_error(503, "The upstream API credential is unavailable.")
            return
        if _is_upstream_ingestion_request(self.command, upstream_path) and not _upstream_ingestion_admission_is_open(upstream_authorization):
            self._send_json_error(503, "Ingestion admission is paused or unavailable.")
            return
        body = None
        if self.command in {"POST", "PUT", "PATCH"}:
            content_length = int(self.headers.get("Content-Length") or "0")
            body = self.rfile.read(content_length) if content_length else None

        headers = {
            key: value
            for key, value in self.headers.items()
            if key.lower() not in {
                "host", "content-length", "connection", "accept-encoding",
                "authorization", "cookie", "x-csrf-token", "x-forwarded-for",
            }
        }
        headers["Authorization"] = upstream_authorization
        request = Request(target, data=body, headers=headers, method=self.command)
        attempts = 2 if self.command in PROXY_RETRYABLE_METHODS else 1
        stream_request = (
            "application/x-ndjson" in str(self.headers.get("Accept") or "").lower()
            or upstream_path.startswith(("/agent/stream", "/query/stream", "/debug/query-stream"))
            or upstream_path.startswith("/eval/end-to-end-stream")
        )
        request_timeout = UI_PROXY_STREAM_TIMEOUT_SECONDS if stream_request else UI_PROXY_REQUEST_TIMEOUT_SECONDS
        try:
            for attempt in range(attempts):
                try:
                    response = urlopen(request, timeout=request_timeout)
                    break
                except PROXY_RETRYABLE_ERRORS:
                    if attempt + 1 >= attempts:
                        raise
                    time.sleep(0.25)
            with response:
                self.send_response(response.status)
                for key, value in response.headers.items():
                    if key.lower() not in {"transfer-encoding", "connection", "content-encoding"}:
                        self.send_header(key, value)
                self.end_headers()
                if self.command == "HEAD":
                    return
                if self._is_streaming_response(response):
                    for line in response:
                        if not self._write(line):
                            break
                    return
                while True:
                    chunk = response.read(64 * 1024)
                    if not chunk:
                        break
                    if not self._write(chunk):
                        break
        except HTTPError as error:
            if self.command == "HEAD":
                self.send_response(error.code)
                self.end_headers()
            else:
                self._send_json_error(error.code, "The upstream API rejected the request.")
        except (ConnectionError, SocketTimeout, URLError, TimeoutError, OSError):
            if self.command == "HEAD":
                self.send_response(502)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                return
            try:
                self._send_json_error(502, "The upstream API is unavailable.")
            except OSError:
                pass

    def _local_run_events(self) -> None:
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        run_id = (query.get("run_id") or [""])[0]
        if not run_id:
            self.send_error(400, "run_id is required")
            return
        try:
            after = parse_replay_cursor(
                self.headers.get("Last-Event-ID"),
                (query.get("after") or [None])[0],
            )
            limit = max(1, min(int((query.get("limit") or ["1000"])[0]), 2000))
        except (ReplayRequestError, ValueError) as error:
            self.send_error(400, str(error))
            return
        if parsed.path == "/local/run-events/subscribe":
            self._local_run_event_stream(run_id, after=after, limit=limit)
            return
        if parsed.path != "/local/run-events":
            self.send_error(404, "Not found")
            return
        try:
            if _is_component_event_run(run_id):
                if run_id.startswith(EXTERNAL_EVAL_RUN_PREFIX):
                    _sync_external_eval_event(run_id)
                snapshot = _component_run_snapshot(run_id)
                rows = _component_event_rows(run_id, after=after, limit=limit)
                workflow = _component_workflow(run_id, snapshot)
            else:
                rows = self._query_run_events(run_id, after=after, limit=limit)
                snapshot = self._query_run_snapshot(run_id)
                workflow = str((snapshot or {}).get("run_type") or "application")
                for row in rows:
                    row["envelope"] = envelope_from_persisted_row(run_id, row, workflow=workflow).to_dict()
            last_sequence = int(rows[-1]["event_index"]) if rows else after
            RUN_EVENT_REGISTRY.observe(
                run_id,
                workflow=workflow,
                status=str((snapshot or {}).get("status") or "unknown"),
                last_sequence=last_sequence,
                metadata=snapshot or {},
            )
            payload = json.dumps(rows, default=str).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("X-Event-Replay-After", str(after))
            self.send_header("X-Event-Replay-Cursor", str(last_sequence))
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)

        except Exception as error:
            payload = dumps({"detail": f"Local run event lookup failed: {error.__class__.__name__}: {error}"}).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)

    def _local_source_page(self, parsed) -> None:
        """Stream an authenticated PDF source page to browser navigation."""
        params = parse_qs(parsed.query)
        document_id = str((params.get("document_id") or [""])[0])
        page = str((params.get("page") or [""])[0])
        source_filename = str((params.get("source_filename") or [""])[0])
        if not document_id or not page:
            self.send_error(400, "document_id and page are required")
            return
        query = f"page={quote(page)}"
        if source_filename:
            query += f"&source_filename={quote(source_filename)}"
        request = Request(
            f"{API_BASE}/documents/{quote(document_id, safe='')}/source/page-image?{query}",
            headers={"Authorization": _upstream_authorization()},
        )
        try:
            with urlopen(request, timeout=120) as response:
                data = response.read()
                content_type = response.headers.get("Content-Type", "image/png")
        except HTTPError as error:
            self._send_json_error(error.code, "The upstream API rejected the source-page request.")
            return
        except (ConnectionError, SocketTimeout, URLError, TimeoutError, OSError):
            self._send_json_error(502, "The upstream source-page service is unavailable.")
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Content-Disposition", "inline")
        self.send_header("X-Page-Cache", "object-store")
        self.end_headers()
        self._write(data)

    def _query_run_events(self, run_id: str, *, after: int, limit: int) -> list[dict]:
        """Read the inspected application-owned event schema without mutating it."""
        with psycopg.connect(POSTGRES_DSN, row_factory=dict_row) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    select event_index, event_json, created_at
                    from app_run_events
                    where run_id = %s
                      and event_index > %s
                      and coalesce(event_json #>> '{query_event,event}', '') <> 'llm_token'
                    order by event_index asc
                    limit %s
                    """,
                    (run_id, after, limit),
                )
                return [dict(row) for row in cur.fetchall()]

    def _query_run_snapshot(self, run_id: str) -> dict | None:
        with psycopg.connect(POSTGRES_DSN, row_factory=dict_row) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    select id, run_type, status, progress_json, error, created_at, updated_at
                    from app_runs
                    where id = %s
                    """,
                    (run_id,),
                )
                row = cur.fetchone()
                return dict(row) if row else None

    def _query_ingestion_run_snapshot(self, run_id: str) -> dict | None:
        """Read the current ingestion run and its ordered steps without mutating application state."""
        with psycopg.connect(POSTGRES_DSN, row_factory=dict_row) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    select ir.id as run_id, ir.document_version_id,
                           ir.status, ir.failure_class, ir.failure_reason,
                           ir.created_at, ir.updated_at, sd.id as document_id,
                           sd.corpus_id, sd.source_filename, sd.ingest_status
                    from ingestion_runs ir
                    join source_documents sd on sd.id = ir.source_document_id
                    where ir.id = %s
                    """,
                    (run_id,),
                )
                row = cur.fetchone()
                if row is None:
                    return None
                snapshot = dict(row)
                cur.execute(
                    """
                    select step_key, sequence, label, status, started_at, completed_at,
                           duration_ms, detail_json, error
                    from ingestion_run_steps
                    where run_id = %s
                    order by sequence
                    """,
                    (run_id,),
                )
                snapshot["steps"] = [dict(step) for step in cur.fetchall()]
                return snapshot

    def _local_ingestion_runs(self) -> None:
        """Return recent ingestion runs for the unified activity overview."""
        try:
            query = parse_qs(urlparse(self.path).query)
            corpus_id = str((query.get("corpus_id") or [""])[0]).strip()
            with psycopg.connect(POSTGRES_DSN, row_factory=dict_row) as conn:
                with conn.cursor() as cur:
                    sql = """
                        select ir.id as run_id, ir.document_version_id,
                               ir.status, ir.failure_class,
                               ir.failure_reason, ir.created_at, ir.updated_at,
                               sd.id as document_id, sd.corpus_id,
                               sd.source_filename, sd.ingest_status
                        from ingestion_runs ir
                        left join source_documents sd on sd.id = ir.source_document_id
                    """
                    params: list[object] = []
                    if corpus_id:
                        sql += " where sd.corpus_id = %s"
                        params.append(corpus_id)
                    sql += " order by ir.updated_at desc nulls last, ir.created_at desc limit 25"
                    cur.execute(sql, params)
                    runs = [dict(row) for row in cur.fetchall()]
            latest = runs[0] if runs else None
            # An old queued row can remain after a worker or compose project
            # was replaced.  It must not mask a newer terminal result.
            active = (
                latest
                if latest and str(latest.get("status") or "").lower() in {"queued", "running"}
                else None
            )
            self._send_json_response(200, {"active_run": active, "latest_run": latest, "runs": runs})
        except Exception as error:
            self._send_json_response(503, {"active_run": None, "latest_run": None, "runs": [], "detail": f"ingestion status unavailable: {error.__class__.__name__}"})

    def _local_ingestion_run_stream(self, run_id: str) -> None:
        try:
            snapshot = self._query_ingestion_run_snapshot(run_id)
        except Exception as error:
            self.send_error(500, f"Ingestion run lookup failed: {error.__class__.__name__}: {error}")
            return
        if snapshot is None:
            self.send_error(404, "Ingestion run not found")
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        sequence = 1
        started = time.monotonic()
        last_write = started
        previous_payload = json.dumps(snapshot, default=str, sort_keys=True, separators=(",", ":"))

        def write_snapshot(event_name: str, payload: dict) -> bool:
            body = json.dumps(payload, default=str, separators=(",", ":"))
            return self._write(f"id: {sequence}\nevent: {event_name}\ndata: {body}\n\n".encode("utf-8"))

        try:
            if not write_snapshot("snapshot", snapshot):
                return
            if str(snapshot.get("status") or "").lower() in TERMINAL_RUN_STATUSES:
                return
            while time.monotonic() - started < RUN_EVENT_STREAM_MAX_SECONDS:
                time.sleep(RUN_EVENT_POLL_SECONDS)
                current = self._query_ingestion_run_snapshot(run_id)
                if current is None:
                    return
                current_payload = json.dumps(current, default=str, sort_keys=True, separators=(",", ":"))
                if current_payload != previous_payload:
                    sequence += 1
                    if not write_snapshot("ingestion-update", current):
                        return
                    previous_payload = current_payload
                    last_write = time.monotonic()
                    if str(current.get("status") or "").lower() in TERMINAL_RUN_STATUSES:
                        return
                elif time.monotonic() - last_write >= RUN_EVENT_HEARTBEAT_SECONDS:
                    if not self._write(encode_heartbeat()):
                        return
                    last_write = time.monotonic()
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as error:
            error_payload = json.dumps(
                {"detail": f"Ingestion event stream failed: {error.__class__.__name__}: {error}"},
                separators=(",", ":"),
            )
            self._write(f"event: error\ndata: {error_payload}\n\n".encode("utf-8"))
        finally:
            self.close_connection = True

    def _local_run_event_stream(self, run_id: str, *, after: int, limit: int) -> None:
        if not RUN_EVENT_STREAM_SLOTS.acquire(blocking=False):
            self._send_json_error(503, "Too many live event streams; retry shortly.")
            return
        try:
            self._local_run_event_stream_impl(run_id, after=after, limit=limit)
        finally:
            RUN_EVENT_STREAM_SLOTS.release()

    def _local_run_event_stream_impl(self, run_id: str, *, after: int, limit: int) -> None:
        try:
            if run_id.startswith(EXTERNAL_EVAL_RUN_PREFIX):
                _sync_external_eval_event(run_id)
            snapshot = (
                _component_run_snapshot(run_id)
                if _is_component_event_run(run_id)
                else self._query_run_snapshot(run_id)
            )
        except Exception as error:
            self.send_error(500, f"Run snapshot lookup failed: {error.__class__.__name__}: {error}")
            return
        if snapshot is None:
            self.send_error(404, "Run not found")
            return

        workflow = (
            _component_workflow(run_id, snapshot)
            if _is_component_event_run(run_id)
            else str(snapshot.get("run_type") or "application")
        )
        registry_snapshot = RUN_EVENT_REGISTRY.observe(
            run_id,
            workflow=workflow,
            status=str(snapshot.get("status") or "unknown"),
            last_sequence=after,
            metadata=snapshot,
        )
        RUN_EVENT_REGISTRY.subscriber_opened(run_id)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("X-Event-Replay-After", str(after))
        self.end_headers()

        cursor = after
        started = time.monotonic()
        last_write = started
        try:
            if not self._write(encode_snapshot(registry_snapshot.to_dict())):
                return
            while time.monotonic() - started < RUN_EVENT_STREAM_MAX_SECONDS:
                if run_id.startswith(EXTERNAL_EVAL_RUN_PREFIX):
                    _sync_external_eval_event(run_id)
                if _is_component_event_run(run_id):
                    envelopes = list(_ui_event_journal().replay(run_id, after=cursor, limit=limit).events)
                else:
                    rows = self._query_run_events(run_id, after=cursor, limit=limit)
                    envelopes = [envelope_from_persisted_row(run_id, row, workflow=workflow) for row in rows]
                for envelope in envelopes:
                    if not self._write(encode_sse(envelope)):
                        return
                    cursor = envelope.sequence
                    last_write = time.monotonic()
                snapshot = (
                    _component_run_snapshot(run_id)
                    if _is_component_event_run(run_id)
                    else self._query_run_snapshot(run_id)
                ) or snapshot
                observed = RUN_EVENT_REGISTRY.observe(
                    run_id,
                    workflow=workflow,
                    status=str(snapshot.get("status") or "unknown"),
                    last_sequence=cursor,
                    metadata=snapshot,
                )
                if observed.terminal and not envelopes:
                    return
                if time.monotonic() - last_write >= RUN_EVENT_HEARTBEAT_SECONDS:
                    if not self._write(encode_heartbeat()):
                        return
                    last_write = time.monotonic()
                time.sleep(RUN_EVENT_POLL_SECONDS)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as error:
            error_payload = json.dumps(
                {"detail": f"Run event stream failed: {error.__class__.__name__}: {error}"},
                separators=(",", ":"),
            )
            self._write(f"event: error\ndata: {error_payload}\n\n".encode("utf-8"))
        finally:
            RUN_EVENT_REGISTRY.subscriber_closed(run_id)
            self.close_connection = True

    def _local_question_matrix(self) -> None:
        try:
            query = parse_qs(urlparse(self.path).query)
            corpus_id = str((query.get("corpus_id") or [""])[0]).strip() or None
            # The pipeline evaluation page uses the question matrix for its
            # row list. Prefer the completed component-suite aggregate when
            # available so the list and the component summary cannot disagree
            # after a multi-dataset suite run.
            preferred_result_path = None
            if _active_question_matrix_job_id() is None:
                preferred_result_path = _pipeline_component_suite_result_path(corpus_id)
            payload = json.dumps(
                _build_question_matrix(corpus_id, preferred_result_path=preferred_result_path),
                default=str,
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)
        except Exception as error:
            payload = dumps({"detail": f"Question matrix lookup failed: {error.__class__.__name__}: {error}"}).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)

    def _local_pipeline_component_suite(self) -> None:
        try:
            query = parse_qs(urlparse(self.path).query)
            corpus_id = str((query.get("corpus_id") or [""])[0]).strip() or None
            question_selection = str((query.get("question_selection") or [""])[0]).strip()
            if question_selection and question_selection != "all":
                payload_value = _build_pipeline_component_suite(corpus_id, question_selection=question_selection)
            else:
                payload_value = _build_pipeline_component_suite(corpus_id)
            payload = json.dumps(payload_value, default=str).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)
        except Exception as error:
            payload = dumps({"detail": f"Pipeline component suite lookup failed: {error.__class__.__name__}: {error}"}).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)

    def _local_question_matrix_summary(self) -> None:
        try:
            active_job = _question_matrix_summary_active_job()
            query = parse_qs(urlparse(self.path).query)
            corpus_id = str((query.get("corpus_id") or [""])[0]).strip()
            if corpus_id and active_job and str(active_job.get("corpus_id") or "") != corpus_id:
                active_job = None
            latest_job = _latest_question_matrix_job(corpus_id or None)
            trace_job = _question_matrix_trace_job(active_job or latest_job)
            job = active_job or latest_job or {}
            self._send_json_response(200, {
                # Never return {} for no active job. JavaScript treats an
                # empty object as truthy and displayed a stale-looking
                # `running / unknown / —` card after worker exit.
                "active_job": active_job,
                "latest_job": _question_matrix_trace_job(latest_job),
                "trace_job": trace_job,
                "current_run": {"id": job.get("id"), "status": job.get("status"), "updated_at": job.get("updated_at")} if job else None,
                "loaded_questions": job.get("total_questions") or job.get("total") or None,
            })
        except Exception as error:
            self._send_json_error(500, f"Question matrix summary lookup failed: {error.__class__.__name__}")
    def _local_agent_matrix(self) -> None:
        try:
            query = parse_qs(urlparse(self.path).query)
            corpus_id = str((query.get("corpus_id") or [""])[0]).strip() or None
            payload = json.dumps(_build_agent_matrix(corpus_id), default=str).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)
        except Exception as error:
            payload = dumps({"detail": f"Agent matrix lookup failed: {error.__class__.__name__}: {error}"}).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)

    def _local_research_agent_matrix(self) -> None:
        try:
            payload = json.dumps(_build_research_agent_matrix(), default=str).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)
        except Exception as error:
            payload = dumps({"detail": f"Research-agent matrix lookup failed: {error.__class__.__name__}: {error}"}).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)

    def _local_retrieval_policy_learning(self) -> None:
        try:
            payload = json.dumps(_build_retrieval_policy_learning(), default=str).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)
        except Exception as error:
            payload = dumps({"detail": f"Retrieval policy learning lookup failed: {error.__class__.__name__}: {error}"}).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)

    def _local_production_readiness(self) -> None:
        try:
            query = parse_qs(urlparse(self.path).query)
            corpus_id = str((query.get("corpus_id") or [""])[0]).strip() or None
            payload = json.dumps(_build_production_readiness(corpus_id), default=str).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)
        except Exception as error:
            payload = dumps({"detail": f"Production readiness lookup failed: {error.__class__.__name__}: {error}"}).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)

    def _local_current_agent_live_job(self) -> None:
        query = parse_qs(urlparse(self.path).query)
        corpus_id = str((query.get("corpus_id") or [""])[0]).strip()
        with AGENT_LIVE_LOCK:
            _reconcile_stale_agent_live_jobs_locked()
            job = next(
                (
                    deepcopy(item)
                    for item in reversed(list(AGENT_LIVE_JOBS.values()))
                    if item.get("surface", "lab") == "lab"
                    and (not corpus_id or corpus_id in {str(value) for value in (item.get("corpus_ids") or [])})
                ),
                {},
            )
        payload = json.dumps({"job": job or None}, default=str).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self._write(payload)

    def _local_current_agent_chat_job(self) -> None:
        with AGENT_LIVE_LOCK:
            _reconcile_stale_agent_live_jobs_locked()
            job = next(
                (deepcopy(item) for item in reversed(list(AGENT_LIVE_JOBS.values())) if item.get("surface") == "chat"),
                {},
            )
        payload = json.dumps({"job": job or None}, default=str).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self._write(payload)

    def _local_agent_live_job(self, job_id: str) -> None:
        job = _component_run_snapshot(job_id) or {}
        if not job:
            self.send_error(404, "Agent run job not found")
            return
        payload = json.dumps(job, default=str).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self._write(payload)

    def _local_agent_repair_request(self, job_id: str) -> None:
        try:
            request = _read_agent_repair_request(job_id)
        except ValueError as error:
            self._send_json_error(400, str(error))
            return
        except psycopg.Error as error:
            self._send_json_error(503, f"Repair database unavailable: {error.__class__.__name__}")
            return
        if request is None:
            self._send_json_error(404, "No repair request is saved for this run.")
            return
        self._send_json_response(200, request)

    def _local_haystack_pipeline_files(self) -> None:
        HAYSTACK_PIPELINE_DIR.mkdir(parents=True, exist_ok=True)
        records = []
        from manuals_rag_retrieval.haystack_pipeline import imported_pipeline_metadata

        for path in sorted(HAYSTACK_PIPELINE_DIR.glob("*.y*ml"), key=lambda item: item.stat().st_mtime, reverse=True):
            try:
                text = path.read_text(encoding="utf-8")
                metadata = imported_pipeline_metadata(text, path.name)
                records.append(
                    {
                        "id": path.name,
                        "filename": path.name,
                        "title": metadata.get("title") or path.name,
                        "updated_at": path.stat().st_mtime,
                        "component_count": len(metadata.get("nodes") or []),
                        "connection_count": len(metadata.get("edges") or []),
                        "validation": metadata.get("validation") or {"status": "valid"},
                    }
                )
            except (OSError, ValueError, TypeError, json.JSONDecodeError) as error:
                records.append(
                    {
                        "id": path.name,
                        "filename": path.name,
                        "title": path.name,
                        "updated_at": path.stat().st_mtime,
                        "component_count": 0,
                        "connection_count": 0,
                        "validation": {"status": "invalid", "detail": error.__class__.__name__},
                    }
                )
        self._send_json_response(200, {"pipelines": records, "directory": "test_reports/haystack_pipelines"})

    def _local_haystack_pipeline_file(self, filename: str) -> None:
        try:
            safe_name = _safe_haystack_pipeline_filename(filename)
        except ValueError as error:
            self._send_json_error(400, str(error))
            return
        path = HAYSTACK_PIPELINE_DIR / safe_name
        if not path.is_file():
            self._send_json_error(404, "Studio YAML was not found.")
            return
        try:
            from manuals_rag_retrieval.haystack_pipeline import imported_pipeline_metadata

            metadata = imported_pipeline_metadata(path.read_text(encoding="utf-8"), path.name)
            metadata["updated_at"] = path.stat().st_mtime
            self._send_json_response(200, metadata)
        except Exception as error:
            self._send_json_error(422, f"Studio YAML could not be loaded: {error.__class__.__name__}")

    def _import_haystack_pipeline(self) -> None:
        try:
            content_length = int(self.headers.get("Content-Length") or "0")
            if content_length < 1 or content_length > HAYSTACK_PIPELINE_MAX_BYTES * 2:
                raise ValueError("Studio YAML upload is too large.")
            body = json.loads(self.rfile.read(content_length).decode("utf-8"))
            filename = _safe_haystack_pipeline_filename(str(body.get("filename") or "studio-pipeline.yaml"))
            yaml_text = str(body.get("yaml") or "")
            if not yaml_text.strip():
                raise ValueError("Studio YAML is empty.")
            if len(yaml_text.encode("utf-8")) > HAYSTACK_PIPELINE_MAX_BYTES:
                raise ValueError("Studio YAML must be 1 MB or smaller.")
            from manuals_rag_retrieval.haystack_pipeline import imported_pipeline_metadata

            metadata = imported_pipeline_metadata(yaml_text, filename)
            HAYSTACK_PIPELINE_DIR.mkdir(parents=True, exist_ok=True)
            path = HAYSTACK_PIPELINE_DIR / filename
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_text(yaml_text, encoding="utf-8")
            temporary.replace(path)
            metadata["updated_at"] = path.stat().st_mtime
            self._send_json_response(201, {"pipeline": metadata})
        except (ValueError, TypeError, json.JSONDecodeError) as error:
            self._send_json_error(400, str(error))
        except Exception as error:
            self._send_json_error(422, f"Studio YAML validation failed: {error.__class__.__name__}")

    def _create_agent_repair_request(self) -> None:
        try:
            content_length = int(self.headers.get("Content-Length") or "0")
            if content_length < 1 or content_length > 8192:
                raise ValueError("A small JSON request body is required.")
            body = json.loads(self.rfile.read(content_length).decode("utf-8"))
            issue_codes = body.get("issue_codes") or []
            if not isinstance(issue_codes, list):
                raise ValueError("issue_codes must be a list.")
            request = _save_agent_repair_request(
                str(body.get("run_id") or ""),
                issue_codes=issue_codes,
                other_feedback=body.get("other_feedback"),
            )
            self._send_json_response(201, request)
        except (ValueError, json.JSONDecodeError) as error:
            self._send_json_error(400, str(error))
        except psycopg.Error as error:
            self._send_json_error(503, f"Repair database unavailable: {error.__class__.__name__}")

    def _send_json_response(self, status: int, data: dict, *, extra_headers: dict[str, str] | None = None) -> None:
        # API/database responses may contain UUID and datetime values.  They
        # are safe display values for the UI and must not make status polling
        # fail with a serialization TypeError.
        payload = json.dumps(data, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self._write(payload)

    def _generate_improvement_options(self) -> None:
        try:
            content_length = int(self.headers.get("Content-Length") or "0")
            if content_length < 1 or content_length > 4096:
                raise ValueError("A bounded Codex options request is required.")
            body = json.loads(self.rfile.read(content_length).decode("utf-8"))
            run_id = str(body.get("run_id") or "")
            if not re.fullmatch(r"[A-Za-z0-9._:-]{1,160}", run_id):
                raise ValueError("Invalid improvement run_id")
            path = TEST_REPORTS_DIR / "improvement_loop" / f"{run_id}.json"
            if not path.exists():
                self._send_json_error(404, "Improvement record not found")
                return
            payload = json.loads(path.read_text(encoding="utf-8"))
            current = payload.get("codex") or {}
            if current.get("options"):
                self._send_json_response(200, {"status": "already_available", "codex": current})
                return
            if current.get("status") in {"queued", "running"} and current.get("request_id"):
                self._send_json_response(202, {"status": current["status"], "codex": current})
                return
            codex = _queue_codex_improvement_turn(path, payload)
            self._send_json_response(202, {"status": codex.get("status"), "codex": codex})
        except (ValueError, json.JSONDecodeError) as error:
            self._send_json_error(400, str(error))

    def _review_improvement_loop(self) -> None:
        try:
            content_length = int(self.headers.get("Content-Length") or "0")
            if content_length < 1 or content_length > 16384:
                raise ValueError("A bounded review JSON body is required.")
            body = json.loads(self.rfile.read(content_length).decode("utf-8"))
            run_id = str(body.get("run_id") or "")
            if not re.fullmatch(r"[A-Za-z0-9._:-]{1,160}", run_id):
                raise ValueError("Invalid improvement run_id")
            path = TEST_REPORTS_DIR / "improvement_loop" / f"{run_id}.json"
            if not path.exists():
                self._send_json_error(404, "Improvement record not found")
                return
            payload = json.loads(path.read_text(encoding="utf-8"))
            review = payload.setdefault("review", {})
            codex = payload.get("codex") or {}
            # The browser can retain a button while the bridge has already
            # completed the next turn and replaced the menu. Reconcile the
            # persisted record with the bridge before validating the click so
            # a stale button becomes a refreshable conflict, not a misleading
            # generic bad request.
            request_id = str(codex.get("request_id") or "")
            if request_id:
                bridge_status = _codex_bridge_request("GET", f"/v1/turns/{quote(request_id, safe='')}")
                if bridge_status:
                    codex = bridge_status
                    payload["codex"] = codex
                    _persist_improvement_payload(path, payload)
            available_actions = list(codex.get("options") or [])
            action_ids = {str(item.get("id") or "") for item in available_actions if isinstance(item, dict)}
            selected_action = str(body.get("selected_action") or "")
            if selected_action and selected_action not in action_ids:
                self._send_json_response(409, {
                    "detail": "This Codex action menu is stale; choose one of the current options.",
                    "code": "stale_codex_option",
                    "run_id": run_id,
                    "codex": codex,
                    "options": available_actions,
                })
                return
            selected_option = next((item for item in available_actions if item.get("id") == selected_action), None)
            # Only apply the review after the selected action has been
            # validated against the reconciled menu. A stale click must not
            # partially approve or otherwise mutate the review record.
            review["status"] = str(body.get("status") or "pending")
            review["approved_changes"] = [str(item)[:500] for item in (body.get("approved_changes") or [])][:20]
            review["approved_regressions"] = [str(item)[:160] for item in (body.get("approved_regressions") or [])][:50]
            review["reviewer_notes"] = [str(item)[:1000] for item in (body.get("reviewer_notes") or [])][:20]
            review["selected_action"] = selected_action or None
            review["updated_at"] = time.time()
            if review["status"] == "approved":
                payload.setdefault("handoff", {})["status"] = "approved_for_next_pass"
                payload["handoff"]["next_action"] = (selected_option or {}).get("description") or "Codex is evaluating the selected option and will return the next action menu."
                payload["handoff"]["available_actions"] = available_actions
            elif review["status"] == "rejected":
                payload.setdefault("handoff", {})["status"] = "rejected"
                payload["handoff"]["next_action"] = "No automated action; revise the review decision or add reviewer notes."
            temporary = path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            temporary.replace(path)
            handoff_path = path.with_name(f"{path.stem}.codex-next.json")
            handoff_path.write_text(json.dumps({"schema": "rag-codex-next-action.v1", "run_id": run_id, "selected_action": selected_action or None, "review_status": review["status"], "available_actions": available_actions, "next_action": (payload.get("handoff") or {}).get("next_action") or (payload.get("handoff") or {}).get("recommended_next_step"), "source_record": path.name, "source_session_id": (payload.get("provenance") or {}).get("codex_session_id"), "delivery": "codex_handoff_file", "created_at": time.time()}, indent=2) + "\n", encoding="utf-8")
            codex = {"status": "not_requested", "delivery": "handoff_file"}
            if review["status"] == "approved" and selected_action:
                codex = _queue_codex_improvement_turn(path, payload, selected_action=selected_action, selected_option=selected_option)
            payload["codex"] = codex
            temporary = path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            temporary.replace(path)
            self._send_json_response(200, {"status": "saved", "run_id": run_id, "review": review, "codex_received": codex.get("delivery") == "codex_app_server", "codex": codex, "codex_handoff": handoff_path.name})
        except (ValueError, json.JSONDecodeError) as error:
            self._send_json_error(400, str(error))

    def _send_json_error(self, status: int, detail: str, *, extra_headers: dict[str, str] | None = None) -> None:
        self._send_json_response(status, {"detail": detail}, extra_headers=extra_headers)

    def _start_local_agent_live_run(self) -> None:
        try:
            content_length = int(self.headers.get("Content-Length") or "0")
            body = self.rfile.read(content_length) if content_length else b"{}"
            job = _start_agent_live_job(json.loads(body.decode("utf-8") or "{}"))
            payload = json.dumps(job, default=str).encode("utf-8")
            self.send_response(202)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)
        except ValueError as error:
            payload = dumps({"detail": str(error)}).encode("utf-8")
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)
        except Exception as error:
            payload = dumps({"detail": f"Agent run failed to start: {error.__class__.__name__}: {error}"}).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)

    def _start_local_agent_chat_run(self) -> None:
        try:
            content_length = int(self.headers.get("Content-Length") or "0")
            body = self.rfile.read(content_length) if content_length else b"{}"
            job = _start_agent_live_job(json.loads(body.decode("utf-8") or "{}"), surface="chat")
            payload = json.dumps(job, default=str).encode("utf-8")
            self.send_response(202)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)
        except ValueError as error:
            payload = dumps({"detail": str(error)}).encode("utf-8")
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)
        except Exception as error:
            payload = dumps({"detail": f"Agent chat failed to start: {error.__class__.__name__}: {error}"}).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)

    def _agent_chat_session_control(self) -> None:
        try:
            content_length = int(self.headers.get("Content-Length") or "0")
            body = self.rfile.read(content_length) if content_length else b"{}"
            request = json.loads(body.decode("utf-8") or "{}")
            action = str(request.get("action") or "new")
            if action == "new":
                session = _agent_chat_session()
            elif action == "clear_memory":
                session = _agent_chat_session(str(request.get("session_id") or ""))
                with AGENT_CHAT_SESSION_LOCK:
                    AGENT_CHAT_SESSIONS[session["id"]]["memory"] = []
                    AGENT_CHAT_SESSIONS[session["id"]]["updated_at"] = time.strftime(
                        "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                    )
                    session = deepcopy(AGENT_CHAT_SESSIONS[session["id"]])
            else:
                raise ValueError("Agent session action must be new or clear_memory.")
            payload = json.dumps({"session": session}, default=str).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)
        except ValueError as error:
            payload = dumps({"detail": str(error)}).encode("utf-8")
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)

    def _local_agent_matrix_job(self, job_id: str) -> None:
        if job_id.startswith(EXTERNAL_EVAL_RUN_PREFIX):
            job = dict(_external_agent_matrix_run(job_id) or {})
        else:
            _load_agent_matrix_jobs_if_needed()
            with AGENT_MATRIX_LOCK:
                _reconcile_agent_matrix_liveness_locked(job_id)
                job = dict(AGENT_MATRIX_JOBS.get(job_id) or {})
        if not job:
            self.send_error(404, "Agent matrix job not found")
            return
        payload = json.dumps(job, default=str).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self._write(payload)

    def _local_research_agent_matrix_job(self, job_id: str) -> None:
        _load_research_agent_matrix_jobs_if_needed()
        with RESEARCH_AGENT_MATRIX_LOCK:
            job = dict(RESEARCH_AGENT_MATRIX_JOBS.get(job_id) or {})
        if not job:
            self.send_error(404, "Research-agent matrix job not found")
            return
        payload = json.dumps(job, default=str).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self._write(payload)

    def _local_retrieval_policy_learning_job(self, job_id: str) -> None:
        _load_retrieval_policy_learning_jobs_if_needed()
        with RETRIEVAL_POLICY_LEARNING_LOCK:
            job = dict(RETRIEVAL_POLICY_LEARNING_JOBS.get(job_id) or {})
        if not job:
            self.send_error(404, "Retrieval policy learning job not found")
            return
        payload = json.dumps(job, default=str).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self._write(payload)

    def _start_local_agent_matrix_run(self) -> None:
        try:
            content_length = int(self.headers.get("Content-Length") or "0")
            body = self.rfile.read(content_length) if content_length else b"{}"
            job = _start_agent_matrix_job(json.loads(body.decode("utf-8") or "{}"))
            payload = json.dumps(job, default=str).encode("utf-8")
            self.send_response(202)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)
        except ValueError as error:
            payload = dumps({"detail": str(error)}).encode("utf-8")
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)
        except Exception as error:
            payload = dumps({"detail": f"Agent matrix run failed to start: {error.__class__.__name__}: {error}"}).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)

    def _start_local_research_agent_matrix_run(self) -> None:
        try:
            content_length = int(self.headers.get("Content-Length") or "0")
            body = self.rfile.read(content_length) if content_length else b"{}"
            job = _start_research_agent_matrix_job(json.loads(body.decode("utf-8") or "{}"))
            payload = json.dumps(job, default=str).encode("utf-8")
            self.send_response(202)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)
        except ValueError as error:
            payload = dumps({"detail": str(error)}).encode("utf-8")
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)
        except Exception as error:
            payload = dumps({"detail": f"Research-agent matrix run failed to start: {error.__class__.__name__}: {error}"}).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)

    def _start_local_retrieval_policy_learning_run(self) -> None:
        try:
            content_length = int(self.headers.get("Content-Length") or "0")
            body = self.rfile.read(content_length) if content_length else b"{}"
            job = _start_retrieval_policy_learning_job(json.loads(body.decode("utf-8") or "{}"))
            payload = json.dumps(job, default=str).encode("utf-8")
            self.send_response(202)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)
        except ValueError as error:
            payload = dumps({"detail": str(error)}).encode("utf-8")
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)
        except Exception as error:
            payload = dumps({"detail": f"Retrieval policy learning run failed to start: {error.__class__.__name__}: {error}"}).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)

    def _local_question_matrix_job(self, job_id: str) -> None:
        try:
            job = _question_matrix_job_snapshot(job_id)
        except KeyError:
            job = {}
        if not job:
            self.send_error(404, "Job not found")
            return
        payload = json.dumps(job, default=str).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self._write(payload)

    def _local_pipeline_component_suite_job(self, job_id: str) -> None:
        try:
            job = _pipeline_component_suite_job_snapshot(job_id)
        except KeyError:
            job = {}
        if not job:
            self.send_error(404, "Pipeline component suite job not found")
            return
        payload = json.dumps(job, default=str).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self._write(payload)

    def _start_local_question_matrix_run(self) -> None:
        try:
            content_length = int(self.headers.get("Content-Length") or "0")
            body = self.rfile.read(content_length) if content_length else b"{}"
            request_payload = json.loads(body.decode("utf-8") or "{}")
            job = _start_question_matrix_job(request_payload)
            payload = json.dumps(job, default=str).encode("utf-8")
            self.send_response(202)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)
        except ValueError as error:
            payload = dumps({"detail": str(error)}).encode("utf-8")
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)
        except Exception as error:
            payload = dumps({"detail": f"Question matrix run failed to start: {error.__class__.__name__}: {error}"}).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)

    def _start_local_pipeline_component_suite_run(self) -> None:
        try:
            content_length = int(self.headers.get("Content-Length") or "0")
            body = self.rfile.read(content_length) if content_length else b"{}"
            request_payload = json.loads(body.decode("utf-8") or "{}")
            job = _start_pipeline_component_suite_job(request_payload)
            payload = json.dumps(job, default=str).encode("utf-8")
            self.send_response(202)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)
        except ValueError as error:
            self._send_json_error(400, str(error))
        except Exception as error:
            self._send_json_error(500, f"Pipeline component suite failed to start: {error.__class__.__name__}: {error}")

    def _start_local_question_generation(self) -> None:
        try:
            content_length = int(self.headers.get("Content-Length") or "0")
            body = self.rfile.read(content_length) if content_length else b"{}"
            request_payload = json.loads(body.decode("utf-8") or "{}")
            job = _start_question_generation_job(request_payload)
            payload = json.dumps(job, default=str).encode("utf-8")
            self.send_response(202)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)
        except ValueError as error:
            payload = dumps({"detail": str(error)}).encode("utf-8")
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)
        except Exception as error:
            payload = dumps({"detail": f"Question generation failed to start: {error.__class__.__name__}: {error}"}).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)

    def _stop_local_question_matrix_job(self, job_id: str) -> None:
        try:
            job = _stop_question_matrix_job(job_id)
            payload = json.dumps(job, default=str).encode("utf-8")
            self.send_response(202)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)
        except KeyError:
            self.send_error(404, "Job not found")
        except ValueError as error:
            payload = dumps({"detail": str(error)}).encode("utf-8")
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)

    def _stop_local_pipeline_component_suite_job(self, job_id: str) -> None:
        try:
            job = _stop_pipeline_component_suite_job(job_id)
            payload = json.dumps(job, default=str).encode("utf-8")
            self.send_response(202)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)
        except KeyError:
            self.send_error(404, "Pipeline component suite job not found")
        except ValueError as error:
            self._send_json_error(400, str(error))

    def _clear_local_question_matrix_results(self) -> None:
        try:
            result = _clear_question_matrix_results()
            payload = json.dumps(result, default=str).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)
        except ValueError as error:
            payload = dumps({"detail": str(error)}).encode("utf-8")
            self.send_response(409)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)

    def _clear_local_question_matrix_questions(self) -> None:
        try:
            result = _clear_question_matrix_generated_questions()
            payload = json.dumps(result, default=str).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)
        except ValueError as error:
            payload = dumps({"detail": str(error)}).encode("utf-8")
            self.send_response(409)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)

    def _reset_local_question_matrix_bank(self) -> None:
        try:
            result = _reset_question_matrix_bank()
            payload = json.dumps(result, default=str).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)
        except ValueError as error:
            payload = dumps({"detail": str(error)}).encode("utf-8")
            self.send_response(409)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._write(payload)

    def _write(self, data: bytes) -> bool:
        try:
            self.wfile.write(data)
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError):
            return False

    def _is_streaming_response(self, response) -> bool:
        content_type = (response.headers.get("Content-Type") or "").lower()
        return "application/x-ndjson" in content_type or self.path.startswith("/api/eval/end-to-end-stream")


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            rows.append(json.loads(text))
    return rows


def _ui_artifact_relative_path(path: Path) -> str:
    """Render an artifact path safely when tests use an isolated root."""
    try:
        return str(path.relative_to(MANUALS_ROOT))
    except ValueError:
        return str(path)


def _external_agent_matrix_report(snapshot: dict) -> dict:
    merged_items: dict[str, dict] = {}
    summary: dict = {}
    category_summary: dict = {}
    checkpoint_path = snapshot.get("checkpoint_report_path")
    if checkpoint_path:
        checkpoint = _agent_matrix_artifact_json(MANUALS_ROOT / str(checkpoint_path)) or {}
        checkpoint_limit = max(0, int(snapshot.get("segment_offset") or 0))
        checkpoint_revision = str(((checkpoint.get("provenance") or {}).get("source") or {}).get("revision") or "")
        for item in (checkpoint.get("items") or [])[:checkpoint_limit]:
            if not isinstance(item, dict) or not item.get("case_id"):
                continue
            projected = deepcopy(item)
            projected["_ui_artifact_state"] = "checkpoint"
            projected["_ui_artifact_run_id"] = str(checkpoint.get("run_id") or "")
            projected["_ui_source_revision"] = checkpoint_revision
            merged_items[str(item["case_id"])] = projected
    for relative_path in snapshot.get("report_paths") or []:
        path = MANUALS_ROOT / str(relative_path)
        report = _agent_matrix_artifact_json(path) or {}
        for item in report.get("items") or []:
            if isinstance(item, dict) and item.get("case_id"):
                projected = deepcopy(item)
                projected["_ui_artifact_state"] = (
                    "current" if str(relative_path) == str(snapshot.get("results_path") or "") else "completed_segment"
                )
                projected["_ui_artifact_run_id"] = str(report.get("run_id") or "")
                projected["_ui_source_revision"] = str(
                    (((report.get("provenance") or {}).get("source") or {}).get("revision") or "")
                )
                merged_items[str(item["case_id"])] = projected
        if report.get("complete"):
            summary = deepcopy(report.get("summary") or summary)
            category_summary = deepcopy(report.get("category_summary") or category_summary)
    provisional_ids = set(snapshot.get("provisional_case_ids") or [])
    if snapshot.get("status") == "running":
        for case_id in provisional_ids:
            item = merged_items.get(str(case_id)) or {}
            for backend in ("langgraph", "llamaindex"):
                cells = (((item.get(backend) or {}).get("agent_evaluation") or {}).get("cells") or {})
                for cell in cells.values():
                    if not isinstance(cell, dict) or cell.get("status") not in {"pass", "fail"}:
                        continue
                    cell["final_status"] = cell["status"]
                    cell["status"] = "provisional"
                    cell["label"] = f"{cell['final_status'].upper()}*"
                    cell["detail"] = f"{cell.get('detail') or cell['final_status']} · provisional until terminal reconciliation"
    category_counts: dict[str, int] = {}
    for item in merged_items.values():
        category = str(item.get("agent_case_category") or "unknown")
        category_counts[category] = category_counts.get(category, 0) + 1
    for backend in ("baseline", "langgraph", "llamaindex"):
        backend_items = [
            item.get(backend)
            for item in merged_items.values()
            if item.get("_ui_artifact_state") != "checkpoint" and isinstance(item.get(backend), dict)
        ]
        backend_summary = dict(summary.get(backend) or {})
        backend_summary["cases"] = len(backend_items)
        backend_summary["agent_matrix_passed"] = sum(
            1 for item in backend_items if (item.get("agent_evaluation") or {}).get("passed")
        )
        summary[backend] = backend_summary
    return {
        # Preserve the runner's structured dataset contract.  The matrix
        # renderer extracts its path without stringifying the whole contract.
        "dataset": deepcopy(snapshot.get("dataset_path")),
        "items": list(merged_items.values()),
        "summary": summary,
        "category_summary": category_summary,
        "category_counts": category_counts,
        "dataset_sha256": None,
    }


def _agent_matrix_ui_result(item: dict | None) -> dict | None:
    """Project a persisted matrix item down to fields rendered by the browser.

    Full evaluation artifacts include retrieval results and stage snapshots that can
    make the 200-row response exceed 100 MB.  The matrix only needs terminal cells,
    the generated answer, elapsed time, and the compact trace shown in row details.
    """
    if not isinstance(item, dict):
        return None
    projected = {
        key: deepcopy(item[key])
        for key in ("case_id", "query", "retrieval_task", "agent_case_category")
        if key in item
    }
    projected["artifact_state"] = str(item.get("_ui_artifact_state") or "current")
    projected["artifact_run_id"] = str(item.get("_ui_artifact_run_id") or "")
    projected["source_revision"] = str(item.get("_ui_source_revision") or "")
    for backend in ("langgraph", "llamaindex"):
        result = item.get(backend)
        if not isinstance(result, dict):
            continue
        projected[backend] = {
            key: deepcopy(result[key])
            for key in ("agent_evaluation", "answer", "elapsed_ms", "trace")
            if key in result
        }
    return projected


def _agent_matrix_dataset_path(dataset: object) -> str:
    """Return a dataset path from current contracts and legacy string values."""
    if isinstance(dataset, dict):
        dataset = dataset.get("path") or dataset.get("relative_path")
    if isinstance(dataset, os.PathLike):
        return os.fspath(dataset)
    return dataset if isinstance(dataset, str) else ""


def _build_agent_matrix(corpus_id: str | None = None) -> dict:
    _load_agent_matrix_jobs_if_needed()
    external_snapshot = _external_agent_matrix_run()
    if external_snapshot is not None:
        report = _external_agent_matrix_report(external_snapshot)
    else:
        report_candidates = [AGENT_MATRIX_REPORT, *TEST_REPORTS_DIR.glob("agent_evaluation_matrix_agent-matrix-*.json")]
        report_path, report = _latest_json(report_candidates)
        if not report:
            report = _read_json(AGENT_MATRIX_REPORT) if AGENT_MATRIX_REPORT.exists() else {}
    dataset_value = _agent_matrix_dataset_path(report.get("dataset"))
    if not dataset_value:
        dataset_value = "tests/fixtures/agentic_retrieval_eval_matrix_v1.jsonl"
    dataset_path = Path(dataset_value)
    if not dataset_path.is_absolute():
        dataset_path = MANUALS_ROOT / dataset_path
    cases = _read_jsonl(dataset_path) if dataset_path.exists() else []
    if corpus_id:
        cases = [case for case in cases if _case_corpus_id(case) == corpus_id]
    report_items = {str(item.get("case_id") or ""): item for item in report.get("items") or []}
    with AGENT_MATRIX_LOCK:
        active_job = next(
            (deepcopy(job) for job in AGENT_MATRIX_JOBS.values() if job.get("status") in {"queued", "running", "stopping"}),
            None,
        )
        local_jobs = [deepcopy(job) for job in AGENT_MATRIX_JOBS.values()]
    latest_local_job = max(
        local_jobs,
        key=lambda item: str(item.get("started_at") or item.get("completed_at") or ""),
        default=None,
    )
    if latest_local_job is None and report:
        persisted_run_id = str(report.get("run_id") or "persisted-agent-matrix")
        latest_local_job = {
            "id": persisted_run_id,
            "status": "completed",
            "completed_questions": len(report.get("items") or []),
            "limit": int(report.get("case_count") or len(report.get("items") or [])),
            "results_path": _ui_artifact_relative_path(AGENT_MATRIX_REPORT),
            "recovered_from_artifact": True,
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(AGENT_MATRIX_REPORT.stat().st_mtime)) if AGENT_MATRIX_REPORT.exists() else None,
        }
    if active_job is None and external_snapshot is not None and external_snapshot.get("status") == "running":
        active_job = deepcopy(external_snapshot)
    rows = []
    for number, record in enumerate(cases, start=1):
        case = record.get("case") if isinstance(record.get("case"), dict) else record
        case_id = str(case.get("case_id") or f"question-{number}")
        report_item = report_items.get(case_id)
        report_graph = (
            report_item.get("expected_evidence_graph")
            if isinstance(report_item, dict) and isinstance(report_item.get("expected_evidence_graph"), dict)
            else {}
        )
        rows.append(
            {
                "number": number,
                "case_id": case_id,
                "question": case.get("query") or "",
                "retrieval_task": case.get("retrieval_task") or "",
                "agent_case_category": (
                    (case.get("expected_evidence_graph") or {}).get("category")
                    or (case.get("source_metadata") or {}).get("agent_case_category")
                    or (report_item or {}).get("agent_case_category")
                    or report_graph.get("category")
                    or "unknown"
                ),
                "expected_graph_mode": (
                    (case.get("expected_evidence_graph") or {}).get("mode")
                    or report_graph.get("mode")
                    or ""
                ),
                "expected_evidence_count": len(case.get("expected_evidence") or []),
                "expected_document_count": len(
                    {
                        str(case.get("source_document_id") or ""),
                        *[
                            str(item.get("source_document_id") or "")
                            for item in case.get("expected_evidence") or []
                            if isinstance(item, dict)
                        ],
                    }
                    - {""}
                ),
                "result": _agent_matrix_ui_result(report_item),
            }
        )
    # Prefer the externally observed run, including terminal failures, over a
    # synthetic artifact-recovery row. Otherwise a failed external run can be
    # overwritten by an empty local fallback in the UI response.
    latest_job = deepcopy(external_snapshot or latest_local_job)
    return {
        "schema": "manuals-rag-agent-evaluation-matrix-v2",
        "dataset": str(dataset_path.relative_to(MANUALS_ROOT)) if dataset_path.is_relative_to(MANUALS_ROOT) else str(dataset_path),
        "corpus_id": corpus_id,
        "generated_at": (
            external_snapshot.get("updated_at")
            if external_snapshot is not None
            else (AGENT_MATRIX_REPORT.stat().st_mtime if AGENT_MATRIX_REPORT.exists() else None)
        ),
        "summary": report.get("summary") or {},
        "category_summary": report.get("category_summary") or {},
        "category_counts": report.get("category_counts") or {},
        "dataset_sha256": report.get("dataset_sha256"),
        "active_job": active_job,
        # Keep terminal local jobs visible even when they did not produce a
        # final artifact. Otherwise a failed UI-launched run disappears from
        # the overview and looks as though it never started.
        "job": deepcopy(active_job or latest_job),
        "latest_job": latest_job,
        "rows": rows,
        "layers": [
            "tool_selection",
            "candidate_recall",
            "document_retention",
            "hop_dependencies",
            "evidence_sufficiency",
            "grounded_answer",
            "latency_token_cost",
        ],
    }


def _latest_json(paths) -> tuple[Path | None, dict]:
    candidates = []
    for path in paths:
        try:
            candidates.append((path.stat().st_mtime, path))
        except OSError:
            continue
    for _, path in sorted(candidates, reverse=True):
        try:
            payload = _read_json(path)
        except (OSError, json.JSONDecodeError, TypeError):
            continue
        if isinstance(payload, dict):
            return path, payload
    return None, {}


def _readiness_report_status(report: dict) -> str:
    """Normalize saved evidence state without treating presence as success."""
    raw = str(report.get("status") or "").strip().casefold()
    if raw in {"running", "queued", "in_progress", "in-progress"}:
        return "running"
    if raw in {"completed", "complete", "succeeded", "success", "verified"}:
        return "completed"
    if raw in {"blocked", "failed", "error", "unverified", "unverified_blocked_before_query", "blocked_before_corpus_read"}:
        return "blocked"
    if report.get("complete") is True and report.get("verified") is True:
        return "completed"
    # An artifact with no terminal verification contract is not a success.
    return "blocked"


def _readiness_report_authority(report: dict) -> tuple[str, bool]:
    provenance = report.get("provenance") if isinstance(report.get("provenance"), dict) else {}
    explicit = report.get("authoritative")
    if explicit is None:
        explicit = provenance.get("authoritative")
    if explicit is True:
        return "authoritative", True
    return "provisional", False


def _readiness_report_detail(report: dict) -> str:
    """Return a concise human-readable reason without leaking Python reprs."""
    raw = report.get("reason") or report.get("failure") or report.get("message")
    if isinstance(raw, dict):
        message = raw.get("message") or raw.get("detail") or raw.get("reason")
        if message:
            return str(message)
        kind = raw.get("kind")
        return str(kind or "Saved report requires review.").replace("_", " ").capitalize()
    return str(raw or "Saved report requires review.")


def _readiness_report_corpus_ids(report: dict) -> set[str]:
    """Extract only explicit corpus identities from a saved readiness report."""
    corpus_ids: set[str] = set()

    def add(value: object) -> None:
        if isinstance(value, str):
            value = value.strip()
            if value:
                corpus_ids.add(value)
        elif isinstance(value, (list, tuple, set)):
            for item in value:
                add(item)
        elif isinstance(value, dict):
            for key in ("corpus_id", "id"):
                if key in value:
                    add(value[key])

    for key in ("corpus_id", "declared_corpus_id", "active_corpus_id", "target_corpus_id", "corpus_ids"):
        add(report.get(key))
    # A few report producers put identity under a provenance/configuration
    # envelope. Keep this allow-list narrow so arbitrary report text cannot
    # accidentally make an unscoped artifact look corpus-specific.
    for envelope_key in ("provenance", "dataset", "configuration", "scope", "identity"):
        envelope = report.get(envelope_key)
        if isinstance(envelope, dict):
            for key in ("corpus_id", "declared_corpus_id", "active_corpus_id", "target_corpus_id", "corpus_ids"):
                add(envelope.get(key))
    return corpus_ids


def _unavailable_readiness_report(report_id: str, label: str, *, corpus_id: str | None, detail: str) -> dict:
    return {
        "id": report_id,
        "label": label,
        "status": "unavailable",
        "authority": "provisional",
        "authoritative": False,
        "detail": detail,
        "evidence": None,
        "corpus_id": corpus_id,
    }


def _discover_readiness_reports(corpus_id: str | None = None) -> list[dict]:
    """Discover saved corpus-gate reports, strictly scoped when requested."""
    selected_corpus = str(corpus_id or "").strip() or None
    discovered = []
    for report_id, label, pattern in READINESS_REPORT_SPECS:
        # Launch/lock/exit sidecars describe an attempt, not a report. They
        # must never hide the latest persisted JSON evidence.
        report_paths = [
            path for path in TEST_REPORTS_DIR.glob(pattern)
            if not path.name.endswith((".launch.json", ".lock", ".exit"))
        ]
        path = None
        report = {}
        if selected_corpus:
            # Do not let a newer report for another corpus win. Reports with
            # no explicit identity are also excluded from a corpus-scoped
            # view; they are historical evidence, not evidence for this run.
            candidates = []
            for candidate in report_paths:
                try:
                    candidates.append((candidate.stat().st_mtime, candidate))
                except OSError:
                    continue
            for _, candidate in sorted(candidates, reverse=True):
                try:
                    candidate_report = _read_json(candidate)
                except (OSError, json.JSONDecodeError, TypeError):
                    continue
                if not isinstance(candidate_report, dict):
                    continue
                if selected_corpus in _readiness_report_corpus_ids(candidate_report):
                    path, report = candidate, candidate_report
                    break
        else:
            path, report = _latest_json(report_paths)
        if path is None:
            detail = (
                f"No corpus-scoped report was found for {selected_corpus}."
                if selected_corpus
                else "No saved report was found."
            )
            discovered.append(_unavailable_readiness_report(report_id, label, corpus_id=selected_corpus, detail=detail))
            continue
        status = _readiness_report_status(report)
        authority, authoritative = _readiness_report_authority(report)
        detail = _readiness_report_detail(report)
        if report_id == "current-content-audit":
            retrieved = int(report.get("retrieved_count") or 0)
            unique = int(report.get("unique_chunk_id_count") or 0)
            matches = int(report.get("binding_match_count") or 0)
            if status == "completed":
                detail = f"Collection complete: retrieved {retrieved}/{unique} chunks; {matches} identity bindings matched. Semantic acceptance remains separate."
            else:
                detail = f"{detail} Retrieved {retrieved}/{unique} chunks."
        elif report_id == "facet-binding-audit":
            detail = f"Accepted {int(report.get('accepted_count') or 0)}; rejected {int(report.get('rejected_count') or 0)}."
        elif report_id == "active-corpus-preflight":
            detail = f"{detail} Run {str(report.get('run_id') or '—')}."
        discovered.append({
            "id": report_id,
            "label": label,
            "status": status,
            "authority": authority,
            "authoritative": authoritative,
            "detail": detail,
            "evidence": str(path.relative_to(MANUALS_ROOT)) if path.is_relative_to(MANUALS_ROOT) else str(path),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(path.stat().st_mtime)),
            "corpus_id": selected_corpus or None,
        })
    return discovered


def _live_ingestion_evidence_from_status(payload: dict, corpus_id: str) -> list[dict]:
    """Turn the selected corpus's live ingestion state into scored checks."""
    selected = str(corpus_id or "").strip()
    documents = [
        row for row in (payload.get("recent_documents") or [])
        if str(row.get("corpus_id") or "").strip() == selected
    ]
    runs = [
        row for row in (payload.get("recent_runs") or [])
        if str(row.get("corpus_id") or "").strip() == selected
    ]
    indexed_documents = [
        row for row in documents
        if str(row.get("ingest_status") or "").lower() in {"indexed", "complete", "completed", "ready"}
    ]
    latest_run = runs[0] if runs else {}
    latest_run_status = str(latest_run.get("status") or "").lower()
    all_indexed = bool(documents) and len(indexed_documents) == len(documents)
    preflight_passed = all_indexed and latest_run_status in {"completed", "succeeded", "success"}
    preflight_detail = (
        f"{len(indexed_documents)}/{len(documents)} selected document(s) indexed; "
        f"latest ingestion run {latest_run_status or 'missing'}."
    )
    if not documents:
        preflight_detail = f"No indexed document is present for selected corpus {selected}."

    chunked_documents = [
        row for row in indexed_documents
        if int(row.get("chunk_count") or 0) > 0 and int(row.get("page_count") or 0) > 0
    ]
    content_passed = bool(documents) and len(chunked_documents) == len(documents)
    content_detail = (
        f"{len(chunked_documents)}/{len(documents)} indexed document(s) have page and retrieval-chunk materialization."
    )
    if not documents:
        content_detail = f"No live document materialization was found for selected corpus {selected}."

    metadata_steps = {
        str(step.get("step_key") or ""): str(step.get("status") or "").lower()
        for step in (latest_run.get("steps") or [])
    }
    metadata_passed = (
        latest_run_status in {"completed", "succeeded", "success"}
        and metadata_steps.get("metadata") in {"completed", "succeeded", "success"}
        and metadata_steps.get("index_metadata") in {"completed", "succeeded", "success"}
    )
    metadata_detail = (
        f"Metadata extraction and metadata-index steps completed for ingestion run {latest_run.get('run_id') or 'missing'}."
        if metadata_passed
        else "Metadata extraction or metadata-index evidence is incomplete for the latest selected-corpus ingestion run."
    )
    evidence = "live:/debug/ingestion-status?corpus_id=" + quote(selected, safe="")
    return [
        {
            "id": "active-corpus-preflight",
            "label": "Current corpus preflight",
            "status": "completed" if preflight_passed else "failed",
            "authority": "live",
            "authoritative": True,
            "detail": preflight_detail,
            "evidence": evidence,
            "updated_at": latest_run.get("updated_at") or None,
            "corpus_id": selected,
        },
        {
            "id": "current-content-audit",
            "label": "Current chunk content audit",
            "status": "completed" if content_passed else "failed",
            "authority": "live",
            "authoritative": True,
            "detail": content_detail,
            "evidence": evidence,
            "updated_at": latest_run.get("updated_at") or None,
            "corpus_id": selected,
        },
        {
            "id": "live-metadata-index",
            "label": "Live metadata index",
            "status": "completed" if metadata_passed else "failed",
            "authority": "live",
            "authoritative": True,
            "detail": metadata_detail,
            "evidence": evidence,
            "updated_at": latest_run.get("updated_at") or None,
            "corpus_id": selected,
        },
    ]


def _live_ingestion_evidence(corpus_id: str | None) -> list[dict]:
    """Read live selected-corpus ingestion state without mutating ingestion."""
    selected = str(corpus_id or "").strip()
    if not selected:
        return []
    try:
        request = Request(
            f"{API_BASE}/debug/ingestion-status?corpus_id={quote(selected, safe='')}&limit=50",
            headers={"Authorization": _upstream_authorization(), "Accept": "application/json"},
            method="GET",
        )
        with urlopen(request, timeout=20) as response:
            payload = json.loads(response.read().decode("utf-8"))
        if not isinstance(payload, dict):
            return []
        return _live_ingestion_evidence_from_status(payload, selected)
    except (HTTPError, ConnectionError, SocketTimeout, URLError, TimeoutError, OSError, RuntimeError, UnicodeDecodeError, json.JSONDecodeError):
        return []


def _corpus_readiness_reports(corpus_id: str | None = None) -> list[dict]:
    """Prefer current live corpus evidence, retaining saved audit evidence."""
    saved = _discover_readiness_reports(corpus_id) if corpus_id else _discover_readiness_reports()
    live = _live_ingestion_evidence(corpus_id)
    if not live:
        return saved
    live_by_id = {str(item.get("id")): item for item in live}
    merged = [live_by_id.pop(str(item.get("id")), item) for item in saved]
    merged.extend(live_by_id.values())
    return merged


def _build_production_readiness(corpus_id: str | None = None) -> dict:
    """Return one evidence-backed release path for the top-level UI timeline."""
    metadata_path, metadata_audit = _latest_json(TEST_REPORTS_DIR.glob(METADATA_AUDIT_GLOB))
    metadata_documents = metadata_audit.get("documents") or []
    metadata_passed = bool(metadata_audit.get("checks_passed")) and bool(metadata_documents)
    metadata_grounded = sum(int(item.get("audited_grounded_items") or 0) for item in metadata_documents if isinstance(item, dict))

    acceptance_dir = TEST_REPORTS_DIR / "retrieval_improvement"
    acceptance_path, acceptance = _latest_json(acceptance_dir.glob(PRODUCTION_ACCEPTANCE_GLOB))
    acceptance_dataset = acceptance.get("dataset") or {}
    acceptance_total = int(acceptance_dataset.get("case_count") or 0)
    acceptance_passed = bool(acceptance.get("accepted")) and acceptance_total >= 200
    acceptance_revision = str((acceptance.get("source") or {}).get("revision") or "")

    agent_snapshot = _external_agent_matrix_run()
    agent_status = "pending"
    agent_completed = 0
    agent_total = 200
    agent_detail = "Waiting for a clean full-matrix run on the current release revision."
    agent_run_id = None
    if agent_snapshot:
        agent_run_id = str(agent_snapshot.get("artifact_run_id") or "")
        agent_completed = int(agent_snapshot.get("completed") or agent_snapshot.get("completed_questions") or 0)
        agent_total = int(agent_snapshot.get("total") or agent_snapshot.get("limit") or 200)
        snapshot_status = str(agent_snapshot.get("status") or "pending").lower()
        if snapshot_status in {"queued", "running"}:
            agent_status = "running"
            agent_detail = f"{agent_completed}/{agent_total} cases complete; results remain provisional until reconciliation."
        elif snapshot_status == "completed":
            report = _external_agent_matrix_report(agent_snapshot)
            summary = report.get("summary") or {}
            langgraph_passed = int((summary.get("langgraph") or {}).get("agent_matrix_passed") or 0)
            llamaindex_passed = int((summary.get("llamaindex") or {}).get("agent_matrix_passed") or 0)
            fully_passed = agent_completed == agent_total and min(langgraph_passed, llamaindex_passed) == agent_total
            agent_status = "complete" if fully_passed else "blocked"
            agent_detail = (
                f"Reconciled {agent_completed}/{agent_total}; LangGraph {langgraph_passed}/{agent_total}, "
                f"LlamaIndex {llamaindex_passed}/{agent_total}."
            )
        else:
            agent_status = "blocked"
            agent_detail = f"Latest full-matrix run stopped with status {snapshot_status} at {agent_completed}/{agent_total}."

    agentic_enabled = str(os.getenv("AGENTIC_RETRIEVAL_ENABLED", "false")).strip().lower() in {"1", "true", "yes", "on"}
    release_gate_status = "pending" if agent_status != "complete" else "running"
    release_gate_detail = (
        "Complete and reconcile the full matrix before enabled canary, latency, and rollback checks."
        if agent_status != "complete"
        else "Full matrix passed; enabled canary, latency, and rollback-drill evidence is next."
    )
    evidence_reports = _corpus_readiness_reports(corpus_id)
    # The saved current-corpus gate is a distinct readiness gate. A source
    # artifact or offline receipt must not silently make it appear complete.
    corpus_report = next(item for item in evidence_reports if item["id"] == "active-corpus-preflight")
    corpus_report_complete = str(corpus_report.get("status") or "").lower() in {
        "complete", "completed", "pass", "passed", "success", "succeeded",
    }
    milestones = [
        {
            "id": "active-corpus-evidence",
            "label": "Active corpus evidence",
            "status": "complete" if corpus_report_complete else corpus_report["status"],
            "completed": 1 if corpus_report_complete else 0,
            "total": 1,
            "detail": corpus_report["detail"],
            "evidence": corpus_report["evidence"],
            "authority": corpus_report["authority"],
            "target": "ingestion",
        },
        {
            "id": "corpus-metadata",
            "label": "Corpus + metadata",
            "status": "complete" if metadata_passed else "blocked",
            "completed": len(metadata_documents) if metadata_passed else 0,
            "total": len(metadata_documents) or 8,
            "detail": (
                f"{len(metadata_documents)}/{len(metadata_documents)} rollout documents audited; "
                f"{metadata_grounded:,} grounded items."
                if metadata_passed
                else "No passing literal-evidence metadata audit is recorded."
            ),
            "evidence": str(metadata_path.relative_to(MANUALS_ROOT)) if metadata_path else None,
            "target": "ingestion",
        },
        {
            "id": "heldout-benchmark",
            "label": "Held-out benchmark",
            "status": "complete" if acceptance_passed else "blocked",
            "completed": acceptance_total if acceptance_passed else 0,
            "total": max(200, acceptance_total),
            "detail": (
                f"Accepted {acceptance_total}-case clean benchmark at {acceptance_revision[:7]}."
                if acceptance_passed
                else "No clean, independently reconciled 200-case acceptance artifact is recorded."
            ),
            "evidence": str(acceptance_path.relative_to(MANUALS_ROOT)) if acceptance_path else None,
            "target": "question-matrix-workspace",
        },
        {
            "id": "agent-validation",
            "label": "Current agent validation",
            "status": agent_status,
            "completed": agent_completed,
            "total": agent_total,
            "detail": agent_detail,
            "run_id": agent_run_id,
            "target": "agent-matrix-workspace",
        },
        {
            "id": "release-gates",
            "label": "Canary + rollback",
            "status": release_gate_status,
            "completed": 0,
            "total": 3,
            "detail": release_gate_detail,
            "target": "agent-matrix-workspace",
        },
        {
            "id": "production-enable",
            "label": "Production enablement",
            # A runtime switch being on is an operational fact, not proof that
            # the release is ready. Keep this gate blocked until the upstream
            # evidence and canary/rollback gates are complete.
            "status": "blocked" if agentic_enabled else "pending",
            "completed": 0,
            "total": 1,
            "detail": (
                "Agentic retrieval is enabled in the runtime, but production enablement is blocked until the preceding evidence and canary/rollback gates pass."
                if agentic_enabled
                else "Agentic retrieval remains intentionally disabled until every prior gate is verified."
            ),
            "target": "agent-chat",
        },
    ]
    complete_count = sum(1 for milestone in milestones if milestone["status"] == "complete")
    active = next((milestone for milestone in milestones if milestone["status"] != "complete"), milestones[-1])
    return {
        "schema": "manuals-rag-production-readiness-v1",
        "corpus_id": corpus_id,
        "observed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "complete_count": complete_count,
        "total_count": len(milestones),
        "active_milestone_id": active["id"],
        "evidence_reports": evidence_reports,
        "milestones": milestones,
    }


def _start_agent_matrix_job(payload: dict) -> dict:
    _load_agent_matrix_jobs_if_needed()
    dataset_value = str(payload.get("dataset") or "tests/fixtures/agentic_retrieval_eval_matrix_v1.jsonl")
    dataset_path = (MANUALS_ROOT / dataset_value).resolve()
    if not dataset_path.is_relative_to(MANUALS_ROOT) or not dataset_path.exists():
        raise ValueError("Agent matrix dataset must be an existing file inside the repository.")
    limit = _as_positive_int(payload.get("limit"), 10, maximum=1000)
    offset = max(0, int(payload.get("offset") or 0))
    max_hops = _as_positive_int(payload.get("max_hops"), 6, maximum=8)
    corpus_id = str(payload.get("corpus_id") or DEFAULT_CORPUS_ID)
    no_llm = bool(payload.get("no_llm"))
    focus_category = str(payload.get("focus_category") or "").strip()
    # Keep Qdrant pressure bounded from the UI workflow.  A serialized case
    # run is the diagnostic/reliability default; callers may opt into only the
    # explicitly bounded alternative when GPU/Qdrant capacity is known.
    case_concurrency = _as_positive_int(
        payload.get("case_concurrency"),
        int(os.getenv("AGENT_MATRIX_CASE_CONCURRENCY", "1")),
        maximum=2,
    )
    backend_concurrency = _as_positive_int(payload.get("backend_concurrency"), 1, maximum=1)
    with AGENT_MATRIX_LOCK:
        active = next((job for job in AGENT_MATRIX_JOBS.values() if job.get("status") in {"queued", "running"}), None)
        if active:
            raise ValueError(f"Agent matrix job {active['id']} is already running.")
        job_id = f"agent-matrix-{uuid.uuid4().hex[:12]}"
        job = {
            "id": job_id,
            "status": "queued",
            "dataset": str(dataset_path.relative_to(MANUALS_ROOT)),
            "limit": limit,
            "offset": offset,
            "max_hops": max_hops,
            "corpus_id": corpus_id,
            "no_llm": no_llm,
            "focus_category": focus_category or None,
            "case_concurrency": case_concurrency,
            "backend_concurrency": backend_concurrency,
            "completed_questions": 0,
            "current_case_id": None,
            "live_results": {},
            "error": None,
            "started_at": None,
            "completed_at": None,
        }
        AGENT_MATRIX_JOBS[job_id] = job
        _persist_agent_matrix_jobs_locked()
    _try_publish_component_event(
        job_id,
        workflow="agent_matrix",
        phase="job_queued",
        status="queued",
        payload={"dataset": job["dataset"], "limit": limit, "max_hops": max_hops},
        total=limit,
    )
    Thread(target=_run_agent_matrix_job, args=(job_id, dataset_path), daemon=True).start()
    return dict(job)


def _build_onsite_agent_eval() -> dict:
    manifest = _read_json(ONSITE_AGENT_EVAL_MANIFEST) if ONSITE_AGENT_EVAL_MANIFEST.exists() else {}
    cases = _read_jsonl(ONSITE_AGENT_EVAL_DATASET) if ONSITE_AGENT_EVAL_DATASET.exists() else []
    with ONSITE_AGENT_EVAL_LOCK:
        jobs = [deepcopy(job) for job in ONSITE_AGENT_EVAL_JOBS.values()]
    active = next((job for job in jobs if job["status"] in {"queued", "running"}), None)
    reports = sorted(
        (path for path in TEST_REPORTS_DIR.glob("keyence_onsite_agent_eval_*.json") if re.fullmatch(r"keyence_onsite_agent_eval_\d{8}T\d{6}Z_[0-9a-f]{8}\.json", path.name)),
        key=lambda path: path.stat().st_mtime, reverse=True,
    )
    latest = _read_json(reports[0]) if reports else None
    if active:
        partial_path = TEST_REPORTS_DIR / f"{active['id']}.partial.json"
        if partial_path.exists():
            latest = _read_json(partial_path)
    return {
        "schema": "manuals-rag-onsite-agent-eval-ui-v1",
        "manifest": manifest,
        "cases": cases,
        "active_job": active,
        "latest_report": latest,
    }


def _start_onsite_agent_eval(payload: dict) -> dict:
    if not ONSITE_AGENT_EVAL_DATASET.exists() or not ONSITE_AGENT_EVAL_MANIFEST.exists():
        raise ValueError("Onsite evaluation bank is unavailable")
    total = len(_read_jsonl(ONSITE_AGENT_EVAL_DATASET))
    limit = int(payload.get("limit") or total)
    if limit < 1 or limit > total:
        raise ValueError(f"Question limit must be between 1 and {total}")
    with ONSITE_AGENT_EVAL_LOCK:
        if any(job["status"] in {"queued", "running"} for job in ONSITE_AGENT_EVAL_JOBS.values()):
            raise ValueError("An onsite evaluation is already running")
        job_id = f"keyence_onsite_agent_eval_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{uuid.uuid4().hex[:8]}"
        job = {"id": job_id, "status": "queued", "completed_cells": 0, "total_cells": limit * 2, "limit": limit, "error": None}
        ONSITE_AGENT_EVAL_JOBS[job_id] = job
    Thread(target=_run_onsite_agent_eval, args=(job_id,), daemon=True).start()
    return deepcopy(job)


def _run_onsite_agent_eval(job_id: str) -> None:
    with ONSITE_AGENT_EVAL_LOCK:
        job = ONSITE_AGENT_EVAL_JOBS[job_id]
        job["status"] = "running"
        job["started_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        limit = job["limit"]
    output = TEST_REPORTS_DIR / f"{job_id}.json"
    command = [sys.executable, str(MANUALS_ROOT / "scripts/benchmark/run_onsite_agent_eval.py"),
               "--dataset", str(ONSITE_AGENT_EVAL_DATASET), "--manifest", str(ONSITE_AGENT_EVAL_MANIFEST),
               "--output", str(output), "--limit", str(limit)]
    try:
        process = subprocess.Popen(command, cwd=MANUALS_ROOT, env={**os.environ, "MANUALS_RAG_API_BASE": API_BASE},
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert process.stdout is not None
        for line in process.stdout:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("event") == "onsite_cell_completed":
                with ONSITE_AGENT_EVAL_LOCK:
                    job = ONSITE_AGENT_EVAL_JOBS[job_id]
                    job["completed_cells"] += 1
                    job["last_case_id"] = event.get("case_id")
                    job["last_backend"] = event.get("backend")
                    job["last_status"] = event.get("status")
            elif event.get("event") == "onsite_failed":
                with ONSITE_AGENT_EVAL_LOCK:
                    ONSITE_AGENT_EVAL_JOBS[job_id]["error"] = event.get("error")
        exit_code = process.wait(timeout=MATRIX_JOB_TIMEOUT_SECONDS)
        with ONSITE_AGENT_EVAL_LOCK:
            job = ONSITE_AGENT_EVAL_JOBS[job_id]
            job["exit_code"] = exit_code
            job["status"] = "completed" if output.exists() else "failed"
            job["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            if not output.exists() and not job["error"]:
                job["error"] = f"Evaluator exited {exit_code} without a final artifact"
    except Exception as error:
        with ONSITE_AGENT_EVAL_LOCK:
            job = ONSITE_AGENT_EVAL_JOBS[job_id]
            job["status"] = "failed"
            job["error"] = f"{type(error).__name__}: {error}"
            job["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _build_research_agent_matrix() -> dict:
    _load_research_agent_matrix_jobs_if_needed()
    report = _read_json(RESEARCH_AGENT_MATRIX_REPORT) if RESEARCH_AGENT_MATRIX_REPORT.exists() else None
    with RESEARCH_AGENT_MATRIX_LOCK:
        active = [deepcopy(job) for job in RESEARCH_AGENT_MATRIX_JOBS.values() if job.get("status") in {"queued", "running"}]
        latest = [deepcopy(job) for job in RESEARCH_AGENT_MATRIX_JOBS.values()]
    latest_job = max(latest, key=lambda item: str(item.get("started_at") or ""), default=None)
    if latest_job is None and report:
        report_status = str(report.get("status") or "completed").lower()
        latest_job = {
            "id": str(report.get("run_id") or "persisted-research-agent-matrix"),
            "status": "completed" if report_status in {"passed", "completed", "success"} else "failed",
            "report": str(RESEARCH_AGENT_MATRIX_REPORT.relative_to(MANUALS_ROOT)),
            "recovered_from_artifact": True,
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(RESEARCH_AGENT_MATRIX_REPORT.stat().st_mtime)),
        }
    return {
        "schema": "manuals-rag-research-agent-matrix-ui-v1",
        "dataset": str(RESEARCH_AGENT_MATRIX_DATASET.relative_to(MANUALS_ROOT)),
        "manifest": str(RESEARCH_AGENT_MATRIX_MANIFEST.relative_to(MANUALS_ROOT)),
        "contract": {
            "case_count": 21,
            "controller_contract_cases": 18,
            "live_corpus_cases": 3,
            "live_cases_require_real_corpus_runs": True,
        },
        "report": report,
        "active_job": active[0] if active else None,
        "latest_job": latest_job,
    }


def _build_retrieval_policy_learning() -> dict:
    _load_retrieval_policy_learning_jobs_if_needed()
    report = _read_json(RETRIEVAL_POLICY_LEARNING_REPORT) if RETRIEVAL_POLICY_LEARNING_REPORT.exists() else None
    with RETRIEVAL_POLICY_LEARNING_LOCK:
        active = [deepcopy(job) for job in RETRIEVAL_POLICY_LEARNING_JOBS.values() if job.get("status") in {"queued", "running"}]
        latest = [deepcopy(job) for job in RETRIEVAL_POLICY_LEARNING_JOBS.values()]
    latest_job = max(latest, key=lambda item: str(item.get("started_at") or ""), default=None)
    if latest_job is None and report:
        latest_job = {
            "id": str(report.get("run_id") or "persisted-retrieval-policy-learning"),
            "status": "completed",
            "report": str(RETRIEVAL_POLICY_LEARNING_REPORT.relative_to(MANUALS_ROOT)),
            "recovered_from_artifact": True,
            "completed_at": report.get("generated_at"),
        }
    return {
        "schema": "manuals-rag-retrieval-policy-learning-ui-v1",
        "report": report,
        "policy_state": _read_json(RETRIEVAL_POLICY_AGENT_STATE) if RETRIEVAL_POLICY_AGENT_STATE.exists() else None,
        "active_job": active[0] if active else None,
        "latest_job": latest_job,
        "production_policy": "unchanged",
    }


def _start_retrieval_policy_learning_job(payload: dict) -> dict:
    _load_retrieval_policy_learning_jobs_if_needed()
    report_limit = _as_positive_int(payload.get("report_limit"), 20, maximum=100)
    max_records = max(0, int(payload.get("max_records") or 0))
    with RETRIEVAL_POLICY_LEARNING_LOCK:
        active = next((job for job in RETRIEVAL_POLICY_LEARNING_JOBS.values() if job.get("status") in {"queued", "running"}), None)
        if active:
            raise ValueError(f"Retrieval policy learning job {active['id']} is already running.")
        job_id = f"retrieval-policy-learning-{uuid.uuid4().hex[:12]}"
        job = {
            "id": job_id,
            "status": "queued",
            "report_limit": report_limit,
            "max_records": max_records or None,
            "report": str(RETRIEVAL_POLICY_LEARNING_REPORT.relative_to(MANUALS_ROOT)),
            "error": None,
            "started_at": None,
            "completed_at": None,
        }
        RETRIEVAL_POLICY_LEARNING_JOBS[job_id] = job
        _persist_retrieval_policy_learning_jobs_locked()
    Thread(target=_run_retrieval_policy_learning_job, args=(job_id, report_limit, max_records), daemon=True).start()
    return dict(job)


def _run_retrieval_policy_learning_job(job_id: str, report_limit: int, max_records: int) -> None:
    with RETRIEVAL_POLICY_LEARNING_LOCK:
        job = RETRIEVAL_POLICY_LEARNING_JOBS[job_id]
        job["status"] = "running"
        job["started_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _persist_retrieval_policy_learning_jobs_locked()
    cmd = [
        sys.executable,
        str(MANUALS_ROOT / "scripts" / "benchmark" / "run_retrieval_policy_learning.py"),
        "--reports-dir", str(TEST_REPORTS_DIR),
        "--output", str(RETRIEVAL_POLICY_LEARNING_REPORT),
        "--report-limit", str(report_limit),
    ]
    if max_records:
        cmd.extend(["--max-records", str(max_records)])
    try:
        completed = subprocess.run(cmd, cwd=MANUALS_ROOT, capture_output=True, text=True, timeout=MATRIX_JOB_TIMEOUT_SECONDS)
        with RETRIEVAL_POLICY_LEARNING_LOCK:
            job = RETRIEVAL_POLICY_LEARNING_JOBS[job_id]
            job["status"] = "completed" if completed.returncode == 0 else "failed"
            job["exit_code"] = completed.returncode
            job["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            if completed.returncode != 0:
                job["error"] = (completed.stdout or completed.stderr or f"exit {completed.returncode}")[-4000:]
            _persist_retrieval_policy_learning_jobs_locked()
    except Exception as error:
        with RETRIEVAL_POLICY_LEARNING_LOCK:
            job = RETRIEVAL_POLICY_LEARNING_JOBS[job_id]
            job["status"] = "failed"
            job["error"] = f"{error.__class__.__name__}: {error}"
            job["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            _persist_retrieval_policy_learning_jobs_locked()


def _start_research_agent_matrix_job(payload: dict) -> dict:
    _load_research_agent_matrix_jobs_if_needed()
    layer = str(payload.get("layer") or "all")
    if layer not in {"all", "controller_contract", "live_corpus"}:
        raise ValueError("Research-agent matrix layer must be all, controller_contract, or live_corpus.")
    with RESEARCH_AGENT_MATRIX_LOCK:
        active = next((job for job in RESEARCH_AGENT_MATRIX_JOBS.values() if job.get("status") in {"queued", "running"}), None)
        if active:
            raise ValueError(f"Research-agent matrix job {active['id']} is already running.")
        job_id = f"research-agent-matrix-{uuid.uuid4().hex[:12]}"
        job = {
            "id": job_id,
            "status": "queued",
            "layer": layer,
            "dataset": str(RESEARCH_AGENT_MATRIX_DATASET.relative_to(MANUALS_ROOT)),
            "report": str(RESEARCH_AGENT_MATRIX_REPORT.relative_to(MANUALS_ROOT)),
            "error": None,
            "started_at": None,
            "completed_at": None,
        }
        RESEARCH_AGENT_MATRIX_JOBS[job_id] = job
        _persist_research_agent_matrix_jobs_locked()
    Thread(target=_run_research_agent_matrix_job, args=(job_id, layer), daemon=True).start()
    return dict(job)


def _run_research_agent_matrix_job(job_id: str, layer: str) -> None:
    with RESEARCH_AGENT_MATRIX_LOCK:
        job = RESEARCH_AGENT_MATRIX_JOBS[job_id]
        job["status"] = "running"
        job["started_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _persist_research_agent_matrix_jobs_locked()
    cmd = [
        sys.executable,
        str(MANUALS_ROOT / "scripts" / "benchmark" / "run_research_agent_matrix.py"),
        "--dataset", str(RESEARCH_AGENT_MATRIX_DATASET),
        "--manifest", str(RESEARCH_AGENT_MATRIX_MANIFEST),
        "--output", str(RESEARCH_AGENT_MATRIX_REPORT),
        "--layer", layer,
    ]
    try:
        completed = subprocess.run(cmd, cwd=MANUALS_ROOT, capture_output=True, text=True, timeout=MATRIX_JOB_TIMEOUT_SECONDS)
        if completed.returncode not in {0, 1}:
            raise RuntimeError((completed.stdout or completed.stderr or f"exit {completed.returncode}")[-4000:])
        with RESEARCH_AGENT_MATRIX_LOCK:
            job = RESEARCH_AGENT_MATRIX_JOBS[job_id]
            # Exit 1 means the matrix ran and found acceptance failures. Keep
            # that distinct from a clean completed run so the UI cannot imply
            # that a failed acceptance gate is merely informational.
            job["status"] = "completed" if completed.returncode == 0 else "failed"
            job["exit_code"] = completed.returncode
            job["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            job["report"] = str(RESEARCH_AGENT_MATRIX_REPORT.relative_to(MANUALS_ROOT))
            if completed.returncode != 0:
                report = _read_json(RESEARCH_AGENT_MATRIX_REPORT) if RESEARCH_AGENT_MATRIX_REPORT.exists() else {}
                job["error"] = str(report.get("status") or "matrix acceptance gate failed")
            _persist_research_agent_matrix_jobs_locked()
    except Exception as error:
        with RESEARCH_AGENT_MATRIX_LOCK:
            job = RESEARCH_AGENT_MATRIX_JOBS[job_id]
            job["status"] = "failed"
            job["error"] = f"{error.__class__.__name__}: {error}"
            job["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            _persist_research_agent_matrix_jobs_locked()


def _start_agent_live_job(payload: dict, *, surface: str = "lab") -> dict:
    global AGENT_LIVE_LATEST_ID
    query = str(payload.get("query") or "").strip()
    if not query:
        raise ValueError("Agent query is required.")
    requested_backends = payload.get("backends") or ["langgraph_agent", "llamaindex_agent"]
    if isinstance(requested_backends, str):
        requested_backends = [requested_backends]
    allowed_backends = {"langgraph_agent", "llamaindex_agent"}
    backends = [str(item) for item in requested_backends if str(item) in allowed_backends]
    if not backends or len(backends) != len(requested_backends):
        raise ValueError("Agent backends must be langgraph_agent and/or llamaindex_agent.")
    corpus_ids = payload.get("corpus_ids") or [DEFAULT_CORPUS_ID]
    if isinstance(corpus_ids, str):
        corpus_ids = [item.strip() for item in corpus_ids.split(",") if item.strip()]
    corpus_ids = [str(item).strip() for item in corpus_ids if str(item).strip()]
    if not corpus_ids:
        corpus_ids = [DEFAULT_CORPUS_ID]
    interactive_default = surface == "chat"
    max_hops = _as_positive_int(payload.get("max_retrieval_hops"), 3 if interactive_default else 6, maximum=8)
    max_tool_calls = _as_positive_int(payload.get("max_tool_calls"), 2 if interactive_default else 4, maximum=6)
    max_retrieval_seconds = max(
        5.0,
        min(float(payload.get("max_retrieval_seconds") or (60.0 if interactive_default else 180.0)), 300.0),
    )
    memory_enabled = bool(payload.get("memory_enabled", True))
    policy_mode = str(payload.get("retrieval_policy") or "shadow").strip().lower()
    if policy_mode not in {"shadow", "learned"}:
        policy_mode = "shadow"
    policy_shadow = shadow_recommendation(
        RETRIEVAL_POLICY_AGENT_STATE,
        query=query,
        category="live_chat" if surface == "chat" else "live_agent_lab",
        backend="parallel",
    )
    policy_shadow["mode"] = policy_mode
    policy_shadow["execution"] = "enabled" if policy_mode == "learned" and policy_shadow.get("eligibility", {}).get("eligible") and policy_shadow.get("recommendation") in {"hybrid", "broad", "dense", "sparse", "structural"} else "disabled"
    session = _agent_chat_session(str(payload.get("session_id") or "")) if surface == "chat" else None
    if surface == "chat" and session:
        _remember_agent_chat_scope(session["id"], corpus_ids)
    with AGENT_LIVE_LOCK:
        _reconcile_stale_agent_live_jobs_locked()
        active = next((job for job in AGENT_LIVE_JOBS.values() if job.get("status") in {"queued", "running"}), None)
        if active:
            active_surface = "Agent page" if active.get("surface") == "chat" else "Agent Lab"
            raise ValueError(f"Agent run {active['id']} is already active in {active_surface}.")
        job_id = f"agent-run-{uuid.uuid4().hex[:12]}"
        started_epoch = time.time()
        job = {
            "id": job_id,
            "status": "queued",
            "surface": surface,
            "query": query,
            "corpus_ids": corpus_ids,
            "backends": backends,
            "max_retrieval_hops": max_hops,
            "max_tool_calls": max_tool_calls,
            "max_retrieval_seconds": max_retrieval_seconds,
            "session_id": session["id"] if session else None,
            "selected_corpus_id": session.get("selected_corpus_id") if session else None,
            "memory_enabled": memory_enabled,
            "retrieval_policy": policy_mode,
            "policy_shadow": policy_shadow,
            "session_memory_count": len(session.get("memory") or []) if session else 0,
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started_epoch)),
            "started_at_epoch": started_epoch,
            "completed_at": None,
            "completed_at_epoch": None,
            "runs": {
                backend: {
                    "backend": backend,
                    "status": "queued",
                    "events": [],
                    "checkpoint": None,
                    "last_event": "queued",
                    "error": None,
                }
                for backend in backends
            },
            "error": None,
        }
        AGENT_LIVE_JOBS[job_id] = job
        AGENT_LIVE_LATEST_ID = job_id
        while len(AGENT_LIVE_JOBS) > AGENT_LIVE_JOB_LIMIT:
            oldest = next(iter(AGENT_LIVE_JOBS))
            if oldest == job_id:
                break
            AGENT_LIVE_JOBS.pop(oldest, None)
        snapshot = deepcopy(job)
    workflow = "agent_chat" if surface == "chat" else "agent_lab"
    _try_publish_component_event(
        job_id,
        workflow=workflow,
        phase="job_queued",
        status="queued",
        payload={"surface": surface, "backends": backends, "query": query},
        total=len(backends),
    )
    Thread(target=_run_agent_live_job, args=(job_id,), daemon=True).start()
    return snapshot


def _run_agent_live_backend(job_id: str, backend: str, request_payload: dict) -> None:
    with AGENT_LIVE_LOCK:
        run = AGENT_LIVE_JOBS[job_id]["runs"][backend]
        run["status"] = "running"
        surface = AGENT_LIVE_JOBS[job_id].get("surface", "lab")
    workflow = "agent_chat" if surface == "chat" else "agent_lab"
    _try_publish_component_event(
        job_id,
        workflow=workflow,
        phase="backend_started",
        status="running",
        entity_type="agent_backend",
        entity_id=backend,
        payload={"backend": backend},
    )
    body = json.dumps({**request_payload, "retrieval_orchestrator": backend}).encode("utf-8")
    endpoint = "/agent/stream" if surface == "chat" else "/query/stream"
    request = Request(
        f"{API_BASE}{endpoint}",
        data=body,
        headers={
            "Authorization": _upstream_authorization(),
            "Content-Type": "application/json",
            "Accept": "application/x-ndjson",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=900) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                event["received_at_epoch"] = time.time()
                with AGENT_LIVE_LOCK:
                    run = AGENT_LIVE_JOBS[job_id]["runs"][backend]
                    _append_agent_live_event(run, event)
                    if event.get("event") == "run_completed":
                        run["status"] = "completed"
                    elif event.get("event") == "run_failed":
                        run["status"] = "failed"
                        run["error"] = event.get("error")
                _try_publish_component_event(
                    job_id,
                    workflow=workflow,
                    phase=str(event.get("event") or "agent_event"),
                    status="running",
                    entity_type="agent_backend",
                    entity_id=backend,
                    provisional=True,
                    payload={"backend": backend, "source": deepcopy(event)},
                )
        failure_event = None
        with AGENT_LIVE_LOCK:
            run = AGENT_LIVE_JOBS[job_id]["runs"][backend]
            if run["status"] == "running":
                run["status"] = "failed"
                run["error"] = "Agent stream ended without a completion event."
                _append_agent_live_event(run, {
                    "event": "run_failed",
                    "error": run["error"],
                    "received_at_epoch": time.time(),
                })
                failure_event = deepcopy(run["events"][-1])
        if failure_event:
            _try_publish_component_event(
                job_id,
                workflow=workflow,
                phase="run_failed",
                status="running",
                entity_type="agent_backend",
                entity_id=backend,
                provisional=True,
                payload={"backend": backend, "source": failure_event},
            )
    except Exception as error:
        failure = f"{error.__class__.__name__}: {error}"
        with AGENT_LIVE_LOCK:
            run = AGENT_LIVE_JOBS[job_id]["runs"][backend]
            run["status"] = "failed"
            run["error"] = failure
            _append_agent_live_event(run, {"event": "run_failed", "error": failure, "received_at_epoch": time.time()})
            failure_event = deepcopy(run["events"][-1])
        _try_publish_component_event(
            job_id,
            workflow=workflow,
            phase="run_failed",
            status="running",
            entity_type="agent_backend",
            entity_id=backend,
            provisional=True,
            payload={"backend": backend, "source": failure_event},
        )


def _run_agent_live_backend_guarded(job_id: str, backend: str, request_payload: dict) -> None:
    """Make every backend worker exit through a terminal state.

    The stream handler has its own error boundary, but setup and event-journal
    publication happen before that boundary.  A failure there used to leave a
    backend permanently marked ``running`` while the parent job marked itself
    failed, which made the UI and watcher disagree.  Keep the worker boundary
    here so the parent can always reconcile a terminal child state.
    """
    try:
        _run_agent_live_backend(job_id, backend, request_payload)
    except Exception as error:
        failure = f"{error.__class__.__name__}: {error}"
        with AGENT_LIVE_LOCK:
            job = AGENT_LIVE_JOBS.get(job_id)
            if not job:
                return
            run = job["runs"][backend]
            if run.get("status") not in {"completed", "failed"}:
                run["status"] = "failed"
                run["error"] = failure
                _append_agent_live_event(run, {
                    "event": "run_failed",
                    "error": failure,
                    "received_at_epoch": time.time(),
                })


def _run_agent_live_job(job_id: str) -> None:
    with AGENT_LIVE_LOCK:
        job = AGENT_LIVE_JOBS[job_id]
        job["status"] = "running"
        request_payload = {
            "query": job["query"],
            "corpus_ids": job["corpus_ids"],
            "filters": {},
            "response_mode": "answer_with_citations",
            "retrieval_policy": job.get("retrieval_policy", "shadow"),
            "max_retrieval_hops": job["max_retrieval_hops"],
            "max_retrieval_seconds": job.get("max_retrieval_seconds", 60.0 if job.get("surface") == "chat" else 180.0),
        }
        if job.get("surface") == "chat":
            session = _agent_chat_session(job.get("session_id"))
            request_payload.update(
                {
                    "session_id": session["id"],
                    "conversation_history": session.get("history", []),
                    "session_memory": session.get("memory", []) if job.get("memory_enabled", True) else [],
                    "max_tool_calls": job.get("max_tool_calls", 4),
                }
            )
        backends = list(job["backends"])
        workflow = "agent_chat" if job.get("surface") == "chat" else "agent_lab"
    _try_publish_component_event(
        job_id,
        workflow=workflow,
        phase="job_started",
        status="running",
        payload={"backends": backends},
        total=len(backends),
    )
    workers = [
        Thread(target=_run_agent_live_backend_guarded, args=(job_id, backend, request_payload), daemon=True)
        for backend in backends
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    completed_epoch = time.time()
    with AGENT_LIVE_LOCK:
        job = AGENT_LIVE_JOBS[job_id]
        run_statuses = [str(run.get("status") or "") for run in job["runs"].values()]
        if all(status == "completed" for status in run_statuses):
            job["status"] = "completed"
        else:
            # A worker must never remain apparently live after its thread has
            # joined.  This also protects the UI from contradictory states if
            # a future worker path exits without using the guarded handler.
            for run in job["runs"].values():
                if run.get("status") in {"queued", "running"}:
                    run["status"] = "failed"
                    run["error"] = "Backend worker exited without a terminal result."
                    _append_agent_live_event(run, {
                        "event": "run_failed",
                        "error": run["error"],
                        "received_at_epoch": completed_epoch,
                    })
            job["status"] = "failed"
        job["completed_at_epoch"] = completed_epoch
        job["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(completed_epoch))
        failures = [run.get("error") for run in job["runs"].values() if run.get("error")]
        job["error"] = "; ".join(failures) if failures else None
        final_status = job["status"]
        chat_result = None
        if job.get("surface") == "chat" and final_status == "completed":
            for run in job["runs"].values():
                for event in reversed(run.get("events") or []):
                    if event.get("event") == "run_completed" and isinstance(event.get("result"), dict):
                        chat_result = deepcopy(event["result"])
                        break
                if chat_result:
                    break
        session_id = job.get("session_id")
        query = job.get("query")
        memory_enabled = bool(job.get("memory_enabled", True))
    if chat_result and session_id:
        session = _update_agent_chat_session(session_id, query, chat_result, memory_enabled=memory_enabled)
        with AGENT_LIVE_LOCK:
            AGENT_LIVE_JOBS[job_id]["session_memory_count"] = len(session.get("memory") or [])
    _try_publish_component_event(
        job_id,
        workflow=workflow,
        phase="job_completed" if final_status == "completed" else "job_failed",
        status=final_status,
        provisional=False,
        payload={"backends": backends},
        total=len(backends),
    )


def _agent_matrix_command(
    job_id: str,
    dataset_path: Path,
    run_report: Path,
    snapshot: dict,
    source_provenance: dict,
) -> list[str]:
    command = [
        sys.executable,
        str(MANUALS_ROOT / "scripts" / "benchmark" / "compare_agentic_retrieval.py"),
        "--dataset",
        str(dataset_path),
        "--corpus-id",
        str(snapshot["corpus_id"]),
        "--limit",
        str(snapshot["limit"]),
        "--offset",
        str(snapshot.get("offset") or 0),
        "--max-hops",
        str(snapshot["max_hops"]),
        "--output",
        str(run_report),
        "--progress-jsonl",
        "--quiet",
        "--case-concurrency",
        str(snapshot.get("case_concurrency") or 1),
        "--backend-concurrency",
        str(snapshot.get("backend_concurrency") or 1),
        "--run-id",
        job_id,
        "--source-revision",
        source_provenance["revision"],
        "--source-branch",
        source_provenance["branch"],
        "--source-tree-sha256",
        source_provenance["content_sha256"],
    ]
    command.append("--source-dirty" if source_provenance["dirty"] else "--no-source-dirty")
    if snapshot.get("no_llm"):
        command.append("--no-llm")
    return command


def _run_agent_matrix_job(job_id: str, dataset_path: Path) -> None:
    source_provenance = _agent_matrix_source_provenance()
    with AGENT_MATRIX_LOCK:
        job = AGENT_MATRIX_JOBS[job_id]
        job["status"] = "running"
        job["started_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        job["source_provenance"] = source_provenance
        _persist_agent_matrix_jobs_locked()
        snapshot = dict(job)
    _try_publish_component_event(
        job_id,
        workflow="agent_matrix",
        phase="job_started",
        status="running",
        payload={"dataset": snapshot["dataset"]},
        total=int(snapshot["limit"]),
    )
    try:
        progress_bridge = ProgressJsonlBridge(_ui_event_journal(), run_id=job_id, workflow="agent_matrix")
    except Exception as error:  # journal failure must not change benchmark behavior
        progress_bridge = None
        print(f"Agent matrix progress bridge unavailable: {error}", file=sys.stderr, flush=True)
    run_report = TEST_REPORTS_DIR / f"agent_evaluation_matrix_{job_id}.json"
    cmd = _agent_matrix_command(job_id, dataset_path, run_report, snapshot, source_provenance)
    package_paths = [
        MANUALS_ROOT,
        *(MANUALS_ROOT / "packages" / name / "src" for name in (
            "parsers", "schemas", "retrieval", "chunking", "common", "normalizers",
            "observability", "answering", "evals",
        )),
        MANUALS_ROOT / "apps",
    ]
    child_env = {
        **os.environ,
        "API_BASE": API_BASE,
        "PYTHONPATH": os.pathsep.join(str(path) for path in package_paths),
    }
    # Agent-matrix runs execute in this UI process rather than inside the API
    # container.  In the isolated Docker network, the API's
    # ``host.docker.internal`` mapping is not automatically present in the UI
    # container, so a child launched with the default Ollama URL fails DNS
    # resolution during verification/answer generation.  Preserve an explicit
    # deployment override, but provide the host-gateway address used by the
    # current isolated runtime when none is configured.
    child_env.setdefault("OLLAMA_URL", "http://172.17.0.1:11437")
    child_env.setdefault("OLLAMA_EMBED_URL", child_env["OLLAMA_URL"])
    try:
        process = subprocess.Popen(
            cmd,
            cwd=MANUALS_ROOT,
            env=child_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        with AGENT_MATRIX_LOCK:
            # Small test doubles and platform wrappers may not expose a PID;
            # lifecycle publication must not fail after the child starts.
            AGENT_MATRIX_JOBS[job_id]["pid"] = getattr(process, "pid", None)
            _persist_agent_matrix_jobs_locked()
        assert process.stdout is not None
        output_tail: list[str] = []
        while True:
            ready, _, _ = select.select([process.stdout], [], [], 1.0)
            if not ready:
                if process.poll() is not None:
                    break
                continue
            line = process.stdout.readline()
            if not line:
                if process.poll() is not None:
                    break
                continue
            output_tail.append(line.rstrip())
            del output_tail[:-40]
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if progress_bridge is not None:
                try:
                    bridged = progress_bridge.consume(line)
                    component_snapshot = _component_run_snapshot(job_id) or {}
                    RUN_EVENT_REGISTRY.observe(
                        job_id,
                        workflow="agent_matrix",
                        status=str(component_snapshot.get("status") or "running"),
                        last_sequence=bridged.sequence,
                        metadata=component_snapshot,
                    )
                except Exception as error:
                    print(f"Agent matrix progress bridge rejected a line: {error}", file=sys.stderr, flush=True)
            if event.get("event") != "agent_case_completed":
                continue
            with AGENT_MATRIX_LOCK:
                job = AGENT_MATRIX_JOBS[job_id]
                job["current_case_id"] = event.get("case_id")
                job["completed_questions"] = int(event.get("question_number") or 0)
                job["live_results"] = {
                    **job.get("live_results", {}),
                    str(event.get("case_id") or ""): {
                        "langgraph": {"agent_evaluation": event.get("langgraph") or {}},
                        "llamaindex": {"agent_evaluation": event.get("llamaindex") or {}},
                    },
                }
                _persist_agent_matrix_jobs_locked()
        returncode = process.wait(timeout=MATRIX_JOB_TIMEOUT_SECONDS)
        if returncode != 0:
            diagnostic = "\n".join(output_tail[-12:])
            raise RuntimeError(
                f"Agent evaluation exited with status {returncode}"
                + (f"; child output:\n{diagnostic}" if diagnostic else "")
            )
        with AGENT_MATRIX_LOCK:
            job = AGENT_MATRIX_JOBS[job_id]
            job["status"] = "completed"
            job["returncode"] = 0
            job["results_path"] = str(run_report.relative_to(MANUALS_ROOT))
            job["current_case_id"] = None
            job["current_stage"] = None
            job["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            _persist_agent_matrix_jobs_locked()
        _try_publish_component_event(
            job_id,
            workflow="agent_matrix",
            phase="job_completed",
            status="completed",
            provisional=False,
            payload={"completed_questions": int(job.get("completed_questions") or 0)},
            total=int(snapshot["limit"]),
            artifact_ref=str(run_report.relative_to(MANUALS_ROOT)),
        )
    except Exception as error:
        with AGENT_MATRIX_LOCK:
            job = AGENT_MATRIX_JOBS[job_id]
            job["status"] = "failed"
            job["returncode"] = process.returncode if "process" in locals() else None
            job["error"] = f"{error.__class__.__name__}: {error}"
            job["current_case_id"] = None
            job["current_stage"] = None
            job["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            failure = job["error"]
            _persist_agent_matrix_jobs_locked()
        _try_publish_component_event(
            job_id,
            workflow="agent_matrix",
            phase="job_failed",
            status="failed",
            provisional=False,
            payload={"error": failure},
            total=int(snapshot["limit"]),
        )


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
    """Hash immutable source inputs while excluding runtime/generated state."""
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


def _ui_git_output(*args: str) -> str:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=MANUALS_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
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


def _agent_matrix_source_provenance() -> dict[str, Any]:
    """Capture one content-addressed source identity for the UI-owned run."""
    tree_sha256 = _deterministic_source_tree_sha256(MANUALS_ROOT)
    git_revision = _ui_git_output("rev-parse", "HEAD")
    revision = os.getenv("SOURCE_REVISION", "").strip() or git_revision or f"tree-sha256:{tree_sha256}"
    branch = (
        os.getenv("SOURCE_BRANCH", "").strip()
        or _ui_git_output("branch", "--show-current")
        or "workspace-tree"
    )
    dirty_override = _source_dirty_override()
    if dirty_override is not None:
        dirty = dirty_override
    elif git_revision:
        dirty = bool(_ui_git_output("status", "--short", "--untracked-files=all"))
    else:
        # Without Git metadata the tree hash is the immutable revision. Mark
        # the workspace conservatively dirty relative to any unknown commit.
        dirty = True
    return {
        "revision": revision,
        "branch": branch,
        "dirty": dirty,
        "content_sha256": tree_sha256,
        "content_hash_kind": "source_tree_sha256",
    }


def _is_active_dataset(dataset: dict) -> bool:
    status = str(dataset.get("status") or "").lower()
    return "diagnostic" not in status and "superseded" not in status


def _active_question_datasets(question_bank: dict) -> list[dict]:
    datasets = [dict(dataset) for dataset in question_bank.get("datasets") or []]
    active_candidates = [dataset for dataset in datasets if _is_active_dataset(dataset)]
    superseded_paths = {
        str(dataset.get("supersedes"))
        for dataset in active_candidates
        if dataset.get("supersedes")
    }
    return [
        dataset
        for dataset in active_candidates
        if str(dataset.get("path")) not in superseded_paths
    ]


def _case_key(case: dict) -> str:
    return str(case.get("case_id") or case.get("id") or case.get("source_chunk_id") or case.get("query") or "")


def _case_corpus_id(case: dict) -> str:
    """Return the explicit corpus identity carried by a case or its evidence."""
    if not isinstance(case, dict):
        return ""
    nested = case.get("case") if isinstance(case.get("case"), dict) else None
    candidates = [case, nested] if nested is not None else [case]
    for item in candidates:
        metadata = item.get("source_metadata") or {}
        values = [item.get("corpus_id")]
        if isinstance(metadata, dict):
            values.append(metadata.get("corpus_id"))
        for value in values:
            value = str(value or "").strip()
            if value:
                return value
        for evidence in item.get("expected_evidence") or []:
            if not isinstance(evidence, dict):
                continue
            evidence_metadata = evidence.get("source_metadata") or {}
            value = evidence.get("corpus_id")
            if not value and isinstance(evidence_metadata, dict):
                value = evidence_metadata.get("corpus_id")
            value = str(value or "").strip()
            if value:
                return value
    return ""


def _dataset_matches_corpus(dataset: dict, corpus_id: str | None) -> bool:
    """Match only datasets with an explicit, inspectable corpus identity."""
    selected = str(corpus_id or "").strip()
    if not selected:
        return True
    explicit = str(dataset.get("corpus_id") or "").strip()
    if explicit:
        return explicit == selected
    path_value = dataset.get("path") or dataset.get("relative_path")
    if not path_value:
        return False
    path = Path(path_value)
    if not path.is_absolute():
        path = MANUALS_ROOT / path
    if not path.exists():
        return False
    try:
        return any(_case_corpus_id(case) == selected for case in _read_jsonl(path))
    except Exception:
        return False


def _case_number_map(cases: list[dict]) -> dict[str, int | list[int]]:
    """Map case IDs to source-row numbers without losing duplicate rows.

    Question banks can intentionally contain more than one question for the same
    source/case identifier.  A plain ``dict[key] = number`` silently overwrote
    those rows, which made the UI report a lower count and made progress appear to
    jump backwards.  Keep the scalar form for unique IDs for compatibility with
    existing callers/tests, and retain every occurrence for duplicates.
    """
    numbers: dict[str, int | list[int]] = {}
    for row_number, case in enumerate(cases, start=1):
        key = _case_key(case)
        previous = numbers.get(key)
        if previous is None:
            numbers[key] = row_number
        elif isinstance(previous, list):
            previous.append(row_number)
        else:
            numbers[key] = [previous, row_number]
    return numbers


def _case_number_for_occurrence(
    numbers: dict[str, int | list[int]],
    case_id: str,
    occurrence: int,
) -> int | None:
    value = numbers.get(case_id)
    if isinstance(value, list):
        return value[occurrence] if occurrence < len(value) else None
    return value if occurrence == 0 else None


def _matrix_row_key(dataset: str, case: dict | str, occurrence: int = 0) -> str:
    case_key = case if isinstance(case, str) else _case_key(case)
    suffix = "" if occurrence == 0 else f"::{occurrence + 1}"
    return f"{dataset}::{case_key}{suffix}"


def _result_run_id(path: Path) -> str:
    name = path.name
    return name.removeprefix("retrieval_eval_results_").removesuffix(".jsonl")


def _external_eval_suffix(path: Path) -> str:
    return path.name.removeprefix("retrieval_eval_dataset_").removesuffix(".jsonl")


def _external_eval_artifacts(suffix: str) -> dict[str, Path]:
    return {
        "dataset": TEST_REPORTS_DIR / f"retrieval_eval_dataset_{suffix}.jsonl",
        "partial": TEST_REPORTS_DIR / f"retrieval_eval_results_{suffix}.partial.jsonl",
        "results": TEST_REPORTS_DIR / f"retrieval_eval_results_{suffix}.jsonl",
        "summary": TEST_REPORTS_DIR / f"retrieval_eval_summary_{suffix}.json",
        "manifest": TEST_REPORTS_DIR / f"retrieval_eval_manifest_{suffix}.json",
    }


def _jsonl_record_count(path: Path) -> int:
    stat = path.stat()
    cache_key = str(path)
    cached = EXTERNAL_EVAL_FILE_COUNTS.get(cache_key)
    signature = (stat.st_mtime_ns, stat.st_size)
    if cached and cached[:2] == signature:
        return cached[2]
    with path.open("rb") as handle:
        count = sum(1 for line in handle if line.strip())
    EXTERNAL_EVAL_FILE_COUNTS[cache_key] = (*signature, count)
    return count


def _legacy_external_eval_run(run_id: str | None = None) -> dict | None:
    requested_suffix = (
        str(run_id).removeprefix(EXTERNAL_EVAL_RUN_PREFIX)
        if run_id and str(run_id).startswith(EXTERNAL_EVAL_RUN_PREFIX)
        else None
    )
    candidates = sorted(
        TEST_REPORTS_DIR.glob("retrieval_eval_dataset_*.jsonl"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    active_candidates: list[dict] = []
    completed_candidates: list[dict] = []
    for dataset_path in candidates:
        suffix = _external_eval_suffix(dataset_path)
        if requested_suffix is not None and suffix != requested_suffix:
            continue
        paths = _external_eval_artifacts(suffix)
        if not paths["partial"].exists() and not paths["results"].exists():
            continue
        # Question-generation jobs intentionally write an evaluation-skipped
        # summary and an empty partial file.  Those are generation artifacts,
        # not live external evaluations and must not mask the question matrix.
        if paths["summary"].exists():
            try:
                summary_payload = _read_json(paths["summary"])
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                summary_payload = None
            if isinstance(summary_payload, dict) and summary_payload.get("evaluation_skipped") is True:
                continue
        try:
            result_path = paths["results"] if paths["results"].exists() else paths["partial"]
            total = _jsonl_record_count(dataset_path)
            completed = _jsonl_record_count(result_path)
        except OSError:
            continue
        terminal = paths["results"].exists() and paths["summary"].exists() and completed >= total
        updated_at = max(dataset_path.stat().st_mtime, result_path.stat().st_mtime)
        snapshot = {
            "id": f"{EXTERNAL_EVAL_RUN_PREFIX}{suffix}",
            "artifact_run_id": suffix,
            "run_type": "external_retrieval_eval",
            "workflow": "evaluation",
            "status": "completed" if terminal else "running",
            "total": total,
            "completed": min(completed, total),
            "dataset_path": str(dataset_path.relative_to(MANUALS_ROOT)),
            "results_path": str(result_path.relative_to(MANUALS_ROOT)),
            "summary_path": str(paths["summary"].relative_to(MANUALS_ROOT)) if paths["summary"].exists() else None,
            "manifest_path": str(paths["manifest"].relative_to(MANUALS_ROOT)) if paths["manifest"].exists() else None,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(updated_at)),
        }
        if terminal:
            completed_candidates.append(snapshot)
        elif time.time() - updated_at <= EXTERNAL_EVAL_ACTIVE_WINDOW_SECONDS:
            snapshot["activity_state"] = "recent_partial"
            active_candidates.append(snapshot)

    # A genuinely active partial run takes precedence over completed history.
    # Stale partials are deliberately ignored so an abandoned run cannot make
    # the UI claim that evaluation is still running or replace good results.
    if active_candidates:
        return active_candidates[0]
    if completed_candidates:
        return completed_candidates[0]
    return None


AGENT_MATRIX_ARTIFACT_SCHEMA = "agentic-retrieval-matrix-v2"


def _agent_matrix_artifact_json(path: Path) -> dict | None:
    try:
        value = _read_json(path)
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _agent_matrix_lock_is_live(path: Path, run_id: str) -> bool:
    """A persisted lock is active while a writer owns its cross-namespace flock."""
    try:
        with path.open("r+", encoding="utf-8") as handle:
            lock = json.loads(handle.readline())
            pid = int(lock.get("pid") or 0)
            if lock.get("run_id") != run_id or pid <= 0:
                return False
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                return False
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False


def _agent_matrix_dataset_contract(launch: dict) -> dict | None:
    dataset = launch.get("dataset") if isinstance(launch.get("dataset"), dict) else {}
    run_id = str(launch.get("run_id") or "")
    try:
        dataset_path = Path(str(dataset["path"])).resolve()
        dataset_path.relative_to(MANUALS_ROOT.resolve())
        offset = int(dataset.get("offset") or 0)
        expected = int(dataset.get("limit") or 0)
        ordered_keys = [str(value) for value in dataset.get("ordered_case_keys") or []]
        cases = _read_jsonl(dataset_path)
        digest = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
        return None
    if (
        launch.get("artifact_schema_version") != AGENT_MATRIX_ARTIFACT_SCHEMA
        or launch.get("state") != "launched"
        or not run_id
        or offset < 0
        or expected <= 0
        or digest != dataset.get("sha256")
    ):
        return None
    full_keys = [f"{digest}:{_case_key(record.get('case') if isinstance(record.get('case'), dict) else record)}" for record in cases]
    sliced_keys = full_keys[offset : offset + expected]
    if not ordered_keys or ordered_keys != sliced_keys:
        return None
    return {
        "run_id": run_id,
        "path": dataset_path,
        "relative_path": str(dataset_path.relative_to(MANUALS_ROOT.resolve())),
        "sha256": digest,
        "cases": cases,
        "full_keys": full_keys,
        "offset": offset,
        "expected": len(ordered_keys),
        "ordered_keys": ordered_keys,
    }


def _validated_agent_matrix_report(path: Path, contract: dict, *, complete: bool) -> dict | None:
    report = _agent_matrix_artifact_json(path)
    if not report or report.get("artifact_schema_version") != AGENT_MATRIX_ARTIFACT_SCHEMA:
        return None
    provenance = report.get("provenance") if isinstance(report.get("provenance"), dict) else {}
    dataset = provenance.get("dataset") if isinstance(provenance.get("dataset"), dict) else {}
    keys = [str(value) for value in dataset.get("ordered_case_keys") or []]
    try:
        offset = int(dataset.get("offset") or 0)
    except (TypeError, ValueError):
        return None
    items = report.get("items") if isinstance(report.get("items"), list) else []
    expected_keys = contract["full_keys"][offset : offset + len(keys)]
    item_keys = [f"{contract['sha256']}:{str(item.get('case_id') or '')}" for item in items if isinstance(item, dict)]
    if (
        bool(report.get("complete")) is not complete
        or dataset.get("sha256") != contract["sha256"]
        or not keys
        or keys != expected_keys
        or item_keys != keys[: len(items)]
    ):
        return None
    if complete:
        try:
            if int(report.get("case_count")) != len(keys) or len(items) != len(keys):
                return None
        except (TypeError, ValueError):
            return None
    else:
        try:
            completed = int(report.get("completed_cases"))
            expected = int(report.get("expected_cases"))
        except (TypeError, ValueError):
            return None
        completed_keys = [str(value) for value in report.get("completed_case_keys") or []]
        if expected != len(keys) or completed != len(items) or completed_keys != keys[:completed]:
            return None
    return report


def _external_agent_matrix_candidate(launch_path: Path) -> dict | None:
    launch = _agent_matrix_artifact_json(launch_path)
    contract = _agent_matrix_dataset_contract(launch or {})
    if contract is None or launch_path.name != f"{contract['run_id']}.launch.json":
        return None
    base = launch_path.with_name(contract["run_id"])
    partial_path = base.with_suffix(".partial.json")
    final_path = base.with_suffix(".json")
    exit_path = base.with_suffix(".exit")
    lock_path = base.with_suffix(".lock")
    partial = _validated_agent_matrix_report(partial_path, contract, complete=False) if partial_path.exists() else None
    final = _validated_agent_matrix_report(final_path, contract, complete=True) if final_path.exists() else None
    if partial is not None and partial.get("run_id") != contract["run_id"]:
        return None
    if final is not None and final.get("run_id") != contract["run_id"]:
        return None
    live = _agent_matrix_lock_is_live(lock_path, contract["run_id"])
    exit_code: int | None = None
    if exit_path.exists():
        try:
            exit_code = int(exit_path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            return None
    if live:
        if partial_path.exists() and partial is None:
            return None
        status = "running"
        current = partial
    elif exit_code == 0 and final is not None:
        status = "completed"
        current = final
    elif exit_code is not None and exit_code != 0:
        status = "failed"
        current = partial
    elif final is not None and int(final.get("process_exit_status") or 0) == 0:
        status = "completed"
        current = final
    else:
        return None

    artifact_dir = launch_path.parent
    completed_items: dict[str, dict] = {}
    report_paths: list[Path] = []
    # Segmented matrix runs share a stable cohort prefix such as
    # ``agent_matrix_v58-``.  Restrict reconciliation to that cohort instead
    # of parsing every JSON artifact in the report directory; production
    # directories contain hundreds of unrelated historical reports.
    cohort_prefix = contract["run_id"].split("-", 1)[0]
    report_candidates = list(artifact_dir.glob(f"{cohort_prefix}-*.json")) if cohort_prefix else []
    checkpoint_path: Path | None = None
    checkpoint_keys: list[str] = []
    checkpoint_mtime = -1.0
    if contract["offset"] > 0 and cohort_prefix:
        try:
            current_launch_mtime = launch_path.stat().st_mtime
        except OSError:
            current_launch_mtime = float("inf")
        prior_partial_paths = list(artifact_dir.glob(f"{cohort_prefix}-*.partial.json"))
        exact_cohort_partial = artifact_dir / f"{cohort_prefix}.partial.json"
        if exact_cohort_partial.exists():
            prior_partial_paths.append(exact_cohort_partial)
        for prior_partial_path in prior_partial_paths:
            if prior_partial_path == partial_path:
                continue
            prior_run_id = prior_partial_path.name.removesuffix(".partial.json")
            prior_launch_path = prior_partial_path.with_name(f"{prior_run_id}.launch.json")
            prior_launch = _agent_matrix_artifact_json(prior_launch_path) if prior_launch_path.exists() else None
            prior_contract = _agent_matrix_dataset_contract(prior_launch or {})
            if prior_contract is None or prior_contract["sha256"] != contract["sha256"]:
                continue
            prior_partial = _validated_agent_matrix_report(prior_partial_path, prior_contract, complete=False)
            if prior_partial is None:
                continue
            prior_start = int(prior_contract["offset"])
            prior_end = prior_start + len(prior_partial.get("items") or [])
            try:
                candidate_mtime = prior_partial_path.stat().st_mtime
            except OSError:
                continue
            if (
                prior_start > 0
                or prior_end < contract["offset"]
                or prior_end > contract["offset"] + 1
                or candidate_mtime > current_launch_mtime
                or candidate_mtime <= checkpoint_mtime
            ):
                continue
            checkpoint_path = prior_partial_path
            checkpoint_keys = [
                str(value)
                for value in prior_partial["provenance"]["dataset"]["ordered_case_keys"]
            ][: len(prior_partial["items"])]
            checkpoint_mtime = candidate_mtime
    if final_path not in report_candidates:
        report_candidates.append(final_path)
    for report_path in report_candidates:
        if not report_path.exists():
            continue
        if report_path.name.endswith((".launch.json", ".partial.json")):
            continue
        report = _validated_agent_matrix_report(report_path, contract, complete=True)
        if report is None:
            continue
        provenance = report["provenance"]["dataset"]
        report_offset = int(provenance.get("offset") or 0)
        report_keys = [str(value) for value in provenance.get("ordered_case_keys") or []]
        if report_path != final_path and report_offset + len(report_keys) > contract["offset"]:
            continue
        report_paths.append(report_path)
        completed_items.update({key: item for key, item in zip(report_keys, report["items"])})
    current_keys: list[str] = []
    if current is not None:
        current_keys = [str(value) for value in current["provenance"]["dataset"]["ordered_case_keys"]][: len(current["items"])]
        completed_items.update({key: item for key, item in zip(current_keys, current["items"])})
        current_path = final_path if current is final else partial_path
        if current_path not in report_paths:
            report_paths.append(current_path)
    completed = len(set(contract["full_keys"]) & (set(completed_items) | set(checkpoint_keys)))
    result_path = final_path if final is not None and status == "completed" else partial_path
    updated_paths = [launch_path, *(path for path in (partial_path, final_path, exit_path, lock_path) if path.exists())]
    latest_item = current["items"][-1] if current and current.get("items") else None
    return {
        "id": f"{EXTERNAL_EVAL_RUN_PREFIX}{contract['run_id']}",
        "artifact_run_id": contract["run_id"],
        "run_type": "external_agent_matrix",
        "workflow": "agent_matrix",
        "status": status,
        "total": len(contract["cases"]),
        "completed": min(completed, len(contract["cases"])),
        "completed_questions": min(completed, len(contract["cases"])),
        "limit": len(contract["cases"]),
        "current_case_id": str((latest_item or {}).get("case_id") or "") or None,
        "live_results": {},
        "dataset_path": contract["relative_path"],
        "results_path": str(result_path.relative_to(MANUALS_ROOT)),
        "report_paths": [str(path.relative_to(MANUALS_ROOT)) for path in sorted(set(report_paths))],
        "checkpoint_report_path": (
            str(checkpoint_path.relative_to(MANUALS_ROOT)) if checkpoint_path is not None else None
        ),
        "provisional_case_ids": [str(item.get("case_id") or "") for item in (current or {}).get("items", [])] if status == "running" else [],
        "segment_offset": contract["offset"],
        "segment_completed": len((current or {}).get("items", [])),
        "segment_total": contract["expected"],
        "exit_code": exit_code,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(max(path.stat().st_mtime for path in updated_paths))),
    }


def _external_agent_matrix_run(run_id: str | None = None) -> dict | None:
    requested = str(run_id).removeprefix(EXTERNAL_EVAL_RUN_PREFIX) if run_id else None
    artifact_dir = TEST_REPORTS_DIR / "retrieval_improvement"
    if requested:
        launch_path = artifact_dir / f"{requested}.launch.json"
        if not launch_path.exists():
            return None
        candidate = _external_agent_matrix_candidate(launch_path)
        return candidate if candidate and candidate["artifact_run_id"] == requested else None
    try:
        launches = sorted(artifact_dir.glob("*.launch.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    except OSError:
        return None

    # A live writer wins even when a newer completed launch exists.  Checking
    # lock ownership is cheap and avoids fully parsing every historical run.
    for launch_path in launches:
        artifact_run_id = launch_path.name.removesuffix(".launch.json")
        lock_path = launch_path.with_name(f"{artifact_run_id}.lock")
        if not lock_path.exists() or not _agent_matrix_lock_is_live(lock_path, artifact_run_id):
            continue
        candidate = _external_agent_matrix_candidate(launch_path)
        if candidate is not None and candidate["status"] == "running":
            return candidate

    # Launches are newest-first, so the first validated terminal artifact is
    # the current reconciled result.  Do not parse the entire history.
    for launch_path in launches:
        candidate = _external_agent_matrix_candidate(launch_path)
        if candidate is not None:
            return candidate
    return None


def _external_eval_run(run_id: str | None = None) -> dict | None:
    legacy = _legacy_external_eval_run(run_id)
    if legacy is not None:
        return legacy
    return _external_agent_matrix_run(run_id)


def _sync_external_eval_event(run_id: str) -> dict | None:
    snapshot = _external_eval_run(run_id)
    if snapshot is None:
        return None
    observation = (int(snapshot["completed"]), str(snapshot["status"]))
    with EXTERNAL_EVAL_LOCK:
        if EXTERNAL_EVAL_OBSERVATIONS.get(run_id) == observation:
            return snapshot
        EXTERNAL_EVAL_OBSERVATIONS[run_id] = observation
    terminal = snapshot["status"] in TERMINAL_RUN_STATUSES
    workflow = str(snapshot.get("workflow") or "evaluation")
    if terminal:
        phase = "job_completed" if snapshot["status"] == "completed" else "job_failed"
    else:
        phase = "agent_matrix_progress" if workflow == "agent_matrix" else "evaluation_progress"
    event_name = (
        "external_agent_matrix_completed"
        if workflow == "agent_matrix" and snapshot["status"] == "completed"
        else "external_agent_matrix_failed"
        if workflow == "agent_matrix" and terminal
        else "external_agent_matrix_progress"
        if workflow == "agent_matrix" and not terminal
        else "external_evaluation_completed"
        if snapshot["status"] == "completed"
        else "external_evaluation_failed"
        if terminal
        else "external_evaluation_progress"
    )
    _try_publish_component_event(
        run_id,
        workflow=workflow,
        phase=phase,
        status=str(snapshot["status"]),
        provisional=not terminal,
        total=int(snapshot["total"]),
        artifact_ref=str(snapshot["results_path"]) if snapshot["status"] == "completed" else None,
        payload={
            "event": event_name,
            "completed_questions": int(snapshot["completed"]),
            "total_questions": int(snapshot["total"]),
            "dataset_path": snapshot["dataset_path"],
            "results_path": snapshot["results_path"],
            "current_case_id": snapshot.get("current_case_id"),
        },
    )
    return snapshot


def _completed_result_run_ids() -> set[str]:
    completed = {
        path.name.removeprefix("retrieval_eval_summary_").removesuffix(".json")
        for path in TEST_REPORTS_DIR.glob("retrieval_eval_summary_*.json")
    }
    for event_path in TEST_REPORTS_DIR.glob("question_matrix_job_*_events.jsonl"):
        try:
            events = _read_jsonl(event_path)
        except (OSError, json.JSONDecodeError):
            continue
        for event in events:
            if event.get("event") != "dataset_completed" or not event.get("results_path"):
                continue
            completed.add(_result_run_id(Path(str(event["results_path"]))))
    return completed


def _resolve_report_artifact_path(raw_path: object) -> Path | None:
    """Resolve container-written artifact paths against the current UI root."""
    raw = str(raw_path or "").strip()
    if not raw:
        return None
    path = Path(raw)
    if path.is_absolute() and path.exists():
        return path
    if path.is_absolute():
        container_root = Path("/workspace/manuals_rag")
        try:
            return MANUALS_ROOT / path.relative_to(container_root)
        except ValueError:
            return None
    return MANUALS_ROOT / path


def _pipeline_component_suite_output_paths(job: dict) -> list[Path]:
    """Extract every per-dataset result artifact emitted by a suite job."""
    paths: list[Path] = []
    for output in job.get("outputs") or []:
        if not isinstance(output, dict):
            continue
        stdout_tail = str(output.get("stdout_tail") or "")
        for line in reversed(stdout_tail.splitlines()):
            try:
                payload = json.loads(line)
            except (TypeError, json.JSONDecodeError):
                continue
            if not isinstance(payload, dict) or not payload.get("results_path"):
                continue
            path = _resolve_report_artifact_path(payload.get("results_path"))
            if path is not None and path.is_file() and path not in paths:
                paths.append(path)
            break
    return paths


def _pipeline_component_suite_aggregate_path(job: dict) -> Path | None:
    """Merge a multi-dataset suite into one matrix-readable artifact."""
    paths = _pipeline_component_suite_output_paths(job)
    if not paths:
        return None
    if len(paths) == 1:
        return paths[0]
    aggregate = TEST_REPORTS_DIR / f"retrieval_eval_results_component_suite_{job.get('id')}.jsonl"
    newest_source = max((path.stat().st_mtime_ns for path in paths), default=0)
    try:
        aggregate_mtime = aggregate.stat().st_mtime_ns
    except OSError:
        aggregate_mtime = 0
    if aggregate_mtime < newest_source:
        merged: list[dict] = []
        for path in paths:
            merged.extend(_read_jsonl(path))
        aggregate.write_text(
            "".join(json.dumps(record, default=str) + "\n" for record in merged),
            encoding="utf-8",
        )
    return aggregate


def _corpus_scoped_result_paths(corpus_id: str) -> list[Path]:
    """Return only the newest complete result artifact for one corpus."""
    candidates = []
    for manifest_path in TEST_REPORTS_DIR.glob("retrieval_eval_manifest_*.json"):
        try:
            manifest = _read_json(manifest_path)
        except (OSError, json.JSONDecodeError, TypeError):
            continue
        if str(manifest.get("corpus_id") or "").strip() != corpus_id:
            continue
        result_path = _resolve_report_artifact_path(manifest.get("results_path"))
        if result_path is None or not result_path.exists():
            continue
        try:
            processed = int(manifest.get("processed_questions") or 0)
            total = int(manifest.get("total_questions") or 0)
        except (TypeError, ValueError):
            processed, total = 0, 0
        complete = (
            str(manifest.get("status") or "").lower() in {"completed", "succeeded", "success"}
            and manifest.get("completed") is True
            and total > 0
            and processed >= total
        )
        try:
            mtime = result_path.stat().st_mtime
        except OSError:
            continue
        candidates.append((complete, mtime, result_path))
    complete = sorted((item for item in candidates if item[0]), key=lambda item: item[1], reverse=True)
    if complete:
        return [complete[0][2]]
    return [item[2] for item in sorted(candidates, key=lambda item: item[1], reverse=True)[:4]]


def _load_result_index(
    excluded_run_ids: set[str],
    corpus_id: str | None = None,
    preferred_result_path: Path | str | None = None,
) -> dict[str, dict]:
    indexed: dict[str, dict] = {}
    preferred_path = _resolve_report_artifact_path(preferred_result_path)
    if preferred_path is not None and preferred_path.is_file():
        result_paths = [preferred_path]
        completed_run_ids = {_result_run_id(preferred_path)}
    elif corpus_id:
        result_paths = _corpus_scoped_result_paths(corpus_id)
        completed_run_ids = {_result_run_id(path) for path in result_paths}
    else:
        completed_run_ids = _completed_result_run_ids()
        result_paths = sorted(TEST_REPORTS_DIR.glob("retrieval_eval_results_*.jsonl"), key=lambda path: path.stat().st_mtime)
    for path in result_paths:
        run_id = _result_run_id(path)
        if run_id in excluded_run_ids or run_id not in completed_run_ids:
            continue
        try:
            rows = _read_jsonl(path)
        except (OSError, json.JSONDecodeError):
            continue
        for row in rows:
            case = row.get("case") or {}
            dataset = str(row.get("dataset") or "")
            key = _matrix_row_key(dataset, case) if dataset else _case_key(case)
            if not key:
                continue
            query_debug_result = row.get("query_debug_result") or {}
            indexed[key] = {
                "run_id": run_id,
                "path": str(path.relative_to(MANUALS_ROOT)),
                "evaluation": row.get("retrieval_evaluation") or row.get("evaluation") or {},
                "answer": row.get("answer") or {},
                "answer_evaluation": row.get("answer_evaluation") or {},
                "query_debug_result": {
                    "completed_steps": query_debug_result.get("completed_steps") or [],
                    "step_timings_ms": query_debug_result.get("step_timings_ms") or {},
                    "answer": query_debug_result.get("answer") or row.get("answer") or {},
                    "stages": [
                        {
                            "name": stage.get("name"),
                            "label": stage.get("label"),
                            "sample_count": len(stage.get("preview_samples") or stage.get("samples") or []),
                            "preview_count": int(stage.get("preview_count") or len(stage.get("preview_samples") or stage.get("samples") or [])),
                            "preview_samples": [
                                _compact_stage_sample(sample)
                                for sample in (stage.get("preview_samples") or stage.get("samples") or [])[:100]
                                if isinstance(sample, dict)
                            ],
                            "samples": [
                                _compact_stage_sample(sample)
                                for sample in (stage.get("preview_samples") or stage.get("samples") or [])[:100]
                                if isinstance(sample, dict)
                            ],
                            "candidate_count": int(
                                stage.get("candidate_count")
                                or stage.get("count")
                                or len(stage.get("candidate_manifest") or stage.get("samples") or [])
                            ),
                            "candidate_manifest": [
                                _compact_candidate_identity(candidate, index)
                                for index, candidate in enumerate(stage.get("candidate_manifest") or [], start=1)
                            ],
                            "skipped": bool(stage.get("skipped")),
                            "skip_reason": str(stage.get("skip_reason") or ""),
                            "duration_ms": stage.get("duration_ms"),
                        }
                        for stage in query_debug_result.get("stages") or []
                    ],
                },
            }
    return indexed


def _matrix_cell(status: str, detail: str = "", label: str | None = None) -> dict[str, str]:
    cell = {"status": status, "detail": detail}
    if label is not None:
        cell["label"] = label
    return cell


def _compact_stage_sample(sample: dict) -> dict:
    metadata = sample.get("metadata") if isinstance(sample.get("metadata"), dict) else {}
    return {
        "chunk_id": sample.get("chunk_id") or sample.get("id"),
        "source_document_id": sample.get("source_document_id") or metadata.get("source_document_id"),
        "document_version_id": sample.get("document_version_id") or metadata.get("document_version_id"),
        "title": sample.get("title"),
        "pages": sample.get("pages") or metadata.get("pages") or [],
        "chunk_type": sample.get("chunk_type") or metadata.get("chunk_type"),
        "retrieval_stage": sample.get("retrieval_stage") or metadata.get("retrieval_stage"),
        "score": sample.get("score"),
    }


def _compact_candidate_identity(candidate: dict, rank: int) -> dict:
    """Keep persisted candidate telemetry bounded and content-free."""
    if not isinstance(candidate, dict):
        return {"rank": rank}
    return {
        "rank": candidate.get("rank") or rank,
        "chunk_id": candidate.get("chunk_id") or candidate.get("id"),
        "source_document_id": candidate.get("source_document_id"),
        "document_version_id": candidate.get("document_version_id"),
        "score": candidate.get("score"),
        "pages": candidate.get("pages") or [],
        "section_path": candidate.get("section_path") or [],
        "chunk_type": candidate.get("chunk_type"),
        "retrieval_stage": candidate.get("retrieval_stage"),
        "provenance": candidate.get("provenance") if isinstance(candidate.get("provenance"), dict) else {},
    }


def _expected_targets(case: dict) -> dict[str, set[str]]:
    expected_evidence = case.get("expected_evidence") if isinstance(case.get("expected_evidence"), list) else []
    document_ids = {str(case.get("source_document_id") or "")}
    chunk_ids = {str(case.get("source_chunk_id") or "")}
    page_numbers: set[int] = set()
    try:
        page_from = int(case.get("page_from") or 0)
        page_to = int(case.get("page_to") or 0)
    except (TypeError, ValueError):
        page_from = 0
        page_to = 0
    if page_from > 0:
        if page_to < page_from:
            page_to = page_from
        page_numbers.update(range(page_from, page_to + 1))
    for item in expected_evidence:
        if not isinstance(item, dict):
            continue
        document_ids.add(str(item.get("source_document_id") or case.get("source_document_id") or ""))
        chunk_ids.add(str(item.get("chunk_id") or ""))
        try:
            item_page_from = int(item.get("page_from") or item.get("page") or 0)
            item_page_to = int(item.get("page_to") or item_page_from or 0)
        except (TypeError, ValueError):
            item_page_from = 0
            item_page_to = 0
        if item_page_from > 0:
            if item_page_to < item_page_from:
                item_page_to = item_page_from
            page_numbers.update(range(item_page_from, item_page_to + 1))
    document_ids.discard("")
    chunk_ids.discard("")
    return {"document_ids": document_ids, "page_numbers": page_numbers, "chunk_ids": chunk_ids}


def _stage_samples_by_step(debug_result: dict) -> dict[str, list[dict]]:
    return {
        str(stage.get("name") or ""): list(stage.get("samples") or [])
        for stage in debug_result.get("stages") or []
        if isinstance(stage, dict)
    }


def _stage_candidate_payloads(debug_result: dict) -> dict[str, dict[str, Any]]:
    """Return full candidate identities and independent preview samples.

    New artifacts use ``candidate_manifest``.  Older artifacts only contain
    ``samples``; treating those samples as candidates preserves their original
    behavior while making the telemetry source explicit.
    """
    payloads: dict[str, dict[str, Any]] = {}
    for stage in debug_result.get("stages") or []:
        if not isinstance(stage, dict):
            continue
        name = str(stage.get("name") or "")
        manifest = stage.get("candidate_manifest")
        preview = stage.get("preview_samples")
        if not isinstance(preview, list):
            preview = stage.get("samples") or []
        # Some compatibility loaders materialize a missing manifest as an
        # empty list. A non-empty legacy preview must still be treated as the
        # old candidate set; an empty stage is equivalent either way.
        has_manifest = isinstance(manifest, list) and (bool(manifest) or not preview)
        candidates = manifest if has_manifest else stage.get("samples") or []
        payloads[name] = {
            "candidates": list(candidates),
            "preview": list(preview),
            "source": "candidate_manifest" if has_manifest else "legacy_samples",
            "recall_k": PIPELINE_RECALL_K,
            "skipped": bool(stage.get("skipped")),
            "skip_reason": str(stage.get("skip_reason") or ""),
        }
    return payloads


def _sample_pages(sample: dict, metadata: dict) -> set[int]:
    raw_pages = sample.get("pages") or metadata.get("pages") or []
    if not raw_pages:
        raw_page_from = sample.get("page_from") or metadata.get("page_from")
        raw_page_to = sample.get("page_to") or metadata.get("page_to") or raw_page_from
        if raw_page_from is not None:
            raw_pages = [raw_page_from, raw_page_to]
    pages: set[int] = set()
    for page in raw_pages:
        try:
            page_number = int(page)
        except (TypeError, ValueError):
            continue
        if page_number > 0:
            pages.add(page_number)
    return pages


def _stage_target_counts(samples: list[dict], targets: dict[str, set[str]]) -> tuple[int, int, int]:
    matched_docs: set[str] = set()
    matched_pages: set[int] = set()
    matched_chunks: set[str] = set()
    document_ids = targets["document_ids"]
    page_numbers = targets["page_numbers"]
    chunk_ids = targets["chunk_ids"]
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        metadata = sample.get("metadata") if isinstance(sample.get("metadata"), dict) else {}
        document_id = str(sample.get("source_document_id") or metadata.get("source_document_id") or "")
        chunk_id = str(sample.get("chunk_id") or sample.get("id") or "")
        if document_id in document_ids:
            matched_docs.add(document_id)
            matched_pages.update(_sample_pages(sample, metadata).intersection(page_numbers))
        if chunk_id in chunk_ids:
            matched_chunks.add(chunk_id)
    return len(matched_docs), len(matched_pages), len(matched_chunks)


def _result_stage_cell(
    key: str,
    candidates_by_step: dict[str, list[dict]],
    targets: dict[str, set[str]],
    *,
    previously_found: bool,
    source_by_step: dict[str, str] | None = None,
    skipped_by_step: dict[str, bool] | None = None,
    skip_reason_by_step: dict[str, str] | None = None,
) -> tuple[dict[str, str], bool]:
    step_name = next((step for step, mapped_key in DEBUG_STEP_TO_MATRIX_KEY.items() if mapped_key == key), "")
    if (skipped_by_step or {}).get(step_name):
        return _matrix_cell(
            "blank",
            (skip_reason_by_step or {}).get(step_name) or "not applicable for this query",
            "N/A",
        ), previously_found
    candidates = (candidates_by_step.get(step_name) or [])[:PIPELINE_RECALL_K]
    expected_doc_count = max(1, len(targets["document_ids"]))
    expected_page_count = len(targets["page_numbers"])
    expected_chunk_count = len(targets["chunk_ids"])
    matched_doc_count, matched_page_count, matched_chunk_count = _stage_target_counts(candidates, targets)
    source = (source_by_step or {}).get(step_name, "legacy_samples")
    window_label = "candidate pool recall@40" if source == "candidate_manifest" else "stage sample window"
    found = bool(matched_doc_count or matched_page_count or matched_chunk_count)
    detail = (
        f"{matched_doc_count}/{expected_doc_count} expected document(s), "
        f"{matched_page_count}/{expected_page_count or 1} expected page(s), "
        f"{matched_chunk_count}/{expected_chunk_count or 1} expected chunk(s) in {window_label}"
    )
    if expected_chunk_count and matched_chunk_count >= expected_chunk_count:
        return _matrix_cell("pass", detail, "YES"), True
    if expected_page_count and matched_page_count >= expected_page_count:
        return _matrix_cell("pass", f"Expected page evidence found; {detail}", "YES"), True
    if expected_page_count and matched_page_count:
        return _matrix_cell("fail", detail, "PARTIAL"), True
    if matched_doc_count:
        return _matrix_cell("fail", f"Expected document found, but expected chunk evidence is absent; {detail}", "DOC_ONLY"), True
    if expected_chunk_count and matched_chunk_count:
        return _matrix_cell("fail", detail, "PARTIAL"), True
    if found:
        return _matrix_cell("fail", detail, "PARTIAL"), True
    if previously_found:
        return _matrix_cell("fail", f"Expected target was present earlier, then absent here; {detail}", "DROPPED"), False
    return _matrix_cell("fail", detail, "NO"), False


def _retrieval_retention_cell(cells: dict[str, dict[str, str]], retrieval: dict) -> dict[str, str]:
    context_cell = cells.get("assemble") or {}
    context_label = context_cell.get("label") or ""
    context_detail = context_cell.get("detail") or "final context was not recorded"
    if retrieval.get("passed") and context_cell.get("status") == "pass":
        return _matrix_cell("pass", f"Expected evidence retained in final context; {context_detail}", "PASS")
    match_reason = str(retrieval.get("match_reason") or "")
    equivalent_match_reasons = {
        "same_section_term_overlap",
        "same_document_term_overlap",
        "same_document_answerable_evidence",
        "same_document_snippet_evidence",
        "applicable_equivalent_answer_evidence",
        "cross_document_semantic_evidence",
    }
    if retrieval.get("passed") and match_reason in equivalent_match_reasons:
        return _matrix_cell(
            "pass",
            f"Answer-bearing equivalent evidence retained in final context ({match_reason}); exact anchor retention: {context_detail}",
            "EQUIV",
        )
    if context_cell.get("status") == "pass":
        return _matrix_cell("pass", f"Expected evidence retained in final context; {context_detail}", "PASS")
    if context_label in {"DOC_ONLY"}:
        return _matrix_cell("fail", f"Expected document retained, but expected chunk evidence is missing; {context_detail}", "FAIL")
    if context_label in {"NO", "PARTIAL", "DROPPED"} or context_cell.get("status") == "fail":
        return _matrix_cell("fail", f"Expected evidence missing from final context; {context_detail}", "FAIL")
    if retrieval:
        if retrieval.get("passed") and "candidate_recall" not in retrieval:
            return _matrix_cell("pass", f"rank {retrieval.get('rank')}" if retrieval.get("rank") else "retrieval passed", "PASS")
        return _matrix_cell("fail", retrieval.get("failure_category") or "expected document missing from retrieval", "FAIL")
    return _matrix_cell("blank", "not scored yet")


def _matrix_retrieval_evaluation(evaluation: dict, retrieval_cell: dict[str, str]) -> dict:
    normalized = dict(evaluation)
    contract = dict(evaluation.get("evaluation_contract") or {})
    if contract:
        normalized["evaluation_contract"] = contract
        normalized["contract_passed"] = bool(contract.get("passed"))
        normalized["contract_failure_reasons"] = list(contract.get("failure_reasons") or [])
    evidence_passed = bool(evaluation.get("passed"))
    retention_passed = retrieval_cell.get("status") == "pass"
    normalized["evidence_passed"] = evidence_passed
    normalized["retention_passed"] = retention_passed
    normalized["retrieval_retention_label"] = retrieval_cell.get("label")
    normalized["retrieval_retention_detail"] = retrieval_cell.get("detail")
    if retention_passed and evidence_passed:
        normalized["passed"] = True
        normalized.pop("failure_category", None)
        normalized.pop("failure_reasons", None)
    elif retention_passed:
        if not evidence_passed and evaluation.get("failure_category"):
            normalized["evidence_failure_category"] = evaluation.get("failure_category")
        if not evidence_passed and evaluation.get("failure_reasons"):
            normalized["evidence_failure_reasons"] = evaluation.get("failure_reasons")
        normalized["passed"] = False
        normalized["failure_category"] = normalized.get("failure_category") or "expected_evidence_missing"
        if contract.get("enabled") and not contract.get("passed"):
            normalized["failure_category"] = "evaluation_contract_failed"
    else:
        normalized["passed"] = False
        normalized["failure_category"] = normalized.get("failure_category") or "retrieval_context_missing"
        normalized.setdefault("failure_reasons", [])
        if isinstance(normalized["failure_reasons"], list):
            normalized["failure_reasons"].append(retrieval_cell.get("detail") or "Expected document missing from final context.")
    return normalized


def _block_answer_cells(cells: dict[str, dict[str, str]], detail: str = "blocked by failed retrieval/context") -> dict[str, dict[str, str]]:
    for key in ANSWER_STAGE_KEYS:
        cells[key] = _matrix_cell("blank", detail)
    return cells


def _question_type(case: dict) -> dict[str, object]:
    expected_evidence = case.get("expected_evidence") if isinstance(case.get("expected_evidence"), list) else []
    expected_document_ids = {
        str(item.get("source_document_id") or case.get("source_document_id") or "")
        for item in expected_evidence
        if isinstance(item, dict)
    }
    expected_document_ids.discard("")
    multi_document = (
        len(expected_document_ids) > 1
        or str(case.get("generation_method") or "") == "cross_document_same_field_evidence"
    )
    multi_step = (
        str(case.get("retrieval_task") or "") == "multi_step_retrieval"
        or len(expected_evidence) > 1
        or multi_document
    )
    return {
        "label": "Multi-doc" if multi_document else ("Multi-step" if multi_step else "Single"),
        "multi_step": multi_step,
        "multi_document": multi_document,
        "retrieval_task": case.get("retrieval_task") or "single_step_retrieval",
        "generation_method": case.get("generation_method"),
        "expected_evidence_count": len(expected_evidence) or 1,
        "expected_document_count": len(expected_document_ids) or (1 if case.get("source_document_id") else 0),
    }


def _generation_review_cell(case: dict) -> dict[str, str]:
    generation_method = str(case.get("generation_method") or "")
    benchmark_quality = str(case.get("benchmark_quality") or "")
    if generation_method.startswith("reviewed_llm:") or benchmark_quality == "model_reviewed":
        return _matrix_cell("pass", "accepted by generation reviewer", "ACCEPT")
    if generation_method:
        return _matrix_cell("blank", "generated without model review", "")
    return _matrix_cell("blank", "not generated in the current live job", "")


def _build_row_cells(item: dict | None, case: dict | None = None) -> dict[str, dict[str, str]]:
    cells = {
        key: _matrix_cell("blank", "not scored yet")
        for key in MATRIX_STAGE_KEYS
    }
    if not item:
        return cells

    case = case or item.get("case") or {}
    debug_result = item.get("query_debug_result") or {}
    completed_steps = set(debug_result.get("completed_steps") or [])
    retrieval_step_to_key = {
        "classify_query": "query_classify",
        "build_filters": "filters",
        "run_dense_search": "dense",
        "run_sparse_search": "sparse",
        "run_special_search": "special",
        "fuse_results": "fuse",
        "rerank_results": "rerank",
        "assemble_context": "assemble",
    }
    answer_step_to_key = {
        "judge_answer_inputs": "relevance",
        "summarize_answer_inputs": "summaries",
        "generate_answer": "generation",
    }
    stage_payloads = _stage_candidate_payloads(debug_result)
    candidates_by_step = {
        step: payload["candidates"]
        for step, payload in stage_payloads.items()
    }
    source_by_step = {
        step: str(payload.get("source") or "legacy_samples")
        for step, payload in stage_payloads.items()
    }
    skipped_by_step = {
        step: bool(payload.get("skipped"))
        for step, payload in stage_payloads.items()
    }
    skip_reason_by_step = {
        step: str(payload.get("skip_reason") or "")
        for step, payload in stage_payloads.items()
    }
    targets = _expected_targets(case)
    previously_found = False
    for step, key in retrieval_step_to_key.items():
        if step in completed_steps:
            if step == "classify_query":
                cells[key] = _matrix_cell("pass", "Query classification completed; this stage does not return documents.", "DONE")
            elif step == "build_filters":
                cells[key] = _matrix_cell("pass", "Filters were built; document loss is measured by the following search stages.", "SET")
            elif step in RESULT_STAGE_STEPS:
                if step not in stage_payloads:
                    cells[key] = _matrix_cell("blank", "debug step completed, but stage samples were not recorded")
                else:
                    cells[key], found = _result_stage_cell(
                        key,
                        candidates_by_step,
                        targets,
                        previously_found=previously_found,
                        source_by_step=source_by_step,
                        skipped_by_step=skipped_by_step,
                        skip_reason_by_step=skip_reason_by_step,
                    )
                    previously_found = found or previously_found and cells[key].get("label") != "DROPPED"
            else:
                cells[key] = _matrix_cell("pass", "debug step completed", "DONE")

    retrieval = item.get("retrieval_evaluation") or item.get("evaluation") or {}
    metadata = retrieval.get("metadata_document_selection") or {}
    if metadata.get("attempted"):
        cells["metadata"] = _matrix_cell(
            "pass" if metadata.get("passed") else "fail",
            f"rank {metadata.get('rank')}" if metadata.get("passed") else metadata.get("failure_category") or "expected document not selected",
        )
    else:
        cells["metadata"] = _matrix_cell("blank", "not attempted")

    if retrieval and not completed_steps:
        contract = retrieval.get("evaluation_contract") or {}
        contract_detail = ", ".join(contract.get("failure_reasons") or [])
        cells["retrieval"] = _matrix_cell(
            "pass" if retrieval.get("passed") else "fail",
            (
                f"completed saved evaluation; rank {retrieval.get('rank')}"
                if retrieval.get("passed")
                else contract_detail or retrieval.get("failure_category") or "retrieval evaluation failed"
            ),
            "PASS" if retrieval.get("passed") else "FAIL",
        )
    else:
        cells["retrieval"] = _retrieval_retention_cell(cells, retrieval)
    if cells["retrieval"]["status"] != "pass":
        return _block_answer_cells(cells)

    for step, key in answer_step_to_key.items():
        if step in completed_steps:
            cells[key] = _matrix_cell("pass", "debug step completed")

    answer_eval = item.get("answer_evaluation") or {}
    if not answer_eval:
        return cells

    missing_docs = answer_eval.get("missing_document_ids") or []
    cells["answer_docs"] = _matrix_cell(
        "fail" if answer_eval.get("expected_document_used") is False or missing_docs else "pass",
        f"missing {len(missing_docs)} expected document(s)" if missing_docs else "expected document used",
    )

    citation = answer_eval.get("citation_fidelity") or {}
    if citation.get("checked"):
        cells["citations"] = _matrix_cell(
            "pass" if citation.get("passed") else "fail",
            f"{citation.get('checked_quote_count') or 0} quote(s) checked" if citation.get("passed") else "unsupported or missing citation evidence",
        )

    term_check = answer_eval.get("term_check") or {}
    if term_check:
        llm_info = term_check.get("llm_required_information") or answer_eval.get("llm_required_information") or {}
        term_detail = (
            f"model judge: {llm_info.get('reason') or 'required information judged'}"
            if term_check.get("llm_judged")
            else ("required terms present" if term_check.get("passed") else "expected terms/actions missing")
        )
        cells["terms"] = _matrix_cell(
            "pass" if term_check.get("passed") else "fail",
            term_detail,
        )

    cells["answer"] = _matrix_cell(
        "pass" if answer_eval.get("passed") else "fail",
        ", ".join(answer_eval.get("failure_reasons") or []) or "overall answer score",
    )
    return cells


def _mark_cells_provisional(cells: dict[str, dict[str, str]]) -> dict[str, dict[str, str]]:
    marked = deepcopy(cells)
    for cell in marked.values():
        final_status = str(cell.get("status") or "blank")
        if final_status not in {"pass", "fail"}:
            continue
        cell["final_status"] = final_status
        cell["status"] = "provisional"
        cell["label"] = f"{final_status.upper()}*"
        cell["detail"] = f"{cell.get('detail') or final_status} · provisional until terminal reconciliation"
    return marked


def _build_external_eval_matrix(current_run: dict) -> dict:
    dataset_path = MANUALS_ROOT / str(current_run["dataset_path"])
    results_path = MANUALS_ROOT / str(current_run["results_path"])
    cases = _read_jsonl(dataset_path)
    results = _read_jsonl(results_path) if results_path.exists() else []
    result_index = {
        _case_key(result.get("case") or {}): result
        for result in results
        if _case_key(result.get("case") or {})
    }
    provisional = current_run["status"] != "completed"
    dataset_rel = str(current_run["dataset_path"])
    rows: list[dict] = []
    for row_index, case in enumerate(cases, start=1):
        case_key = _case_key(case)
        result = result_index.get(case_key)
        item = None
        latest_result = None
        if result:
            item = {
                "evaluation": result.get("retrieval_evaluation") or result.get("evaluation") or {},
                "answer": result.get("answer") or {},
                "answer_evaluation": result.get("answer_evaluation") or {},
                "query_debug_result": result.get("query_debug_result") or {},
            }
            latest_result = {
                "run_id": current_run["artifact_run_id"],
                "path": current_run["results_path"],
                **item,
            }
        cells = _build_row_cells(item, case)
        if provisional and result:
            cells = _mark_cells_provisional(cells)
        elif provisional:
            for cell in cells.values():
                cell["detail"] = "waiting for the current evaluation run"
        rows.append(
            {
                "key": _matrix_row_key(dataset_rel, case_key),
                "dataset": dataset_rel,
                "dataset_status": "current_run" if provisional else "latest_completed_run",
                # Keep the external/current-run view aligned with the normal
                # question-bank view. A multi-dataset corpus must not restart
                # visible question numbers at 1 for each appended dataset.
                "question_number": len(rows) + 1,
                "case": case,
                "question_type": _question_type(case),
                "generation_review": _generation_review_cell(case),
                "latest_result": latest_result,
                "provisional": provisional,
                "cells": cells,
            }
        )
    single_step = sum(1 for case in cases if not _question_type(case)["multi_step"])
    return {
        "manifest_path": current_run.get("manifest_path") or dataset_rel,
        "official_total_questions": len(cases),
        "official_single_step_questions": single_step,
        "official_multi_step_questions": len(cases) - single_step,
        "loaded_questions": len(rows),
        "datasets": [
            {
                "path": dataset_rel,
                "status": "current_run" if provisional else "latest_completed_run",
                "total_questions": len(cases),
            }
        ],
        "question_view": {"hide_bank_questions": True, "generated_datasets": []},
        "active_job": None,
        "current_run": current_run,
        "rows": rows,
    }


def _build_question_matrix_uncached(
    corpus_id: str | None = None,
    preferred_result_path: Path | str | None = None,
) -> dict:
    question_view_override = _load_question_matrix_question_view()
    current_run = _external_eval_run()
    if (
        preferred_result_path is None
        and
        current_run is not None
        and current_run.get("run_type") == "external_retrieval_eval"
        and _active_question_matrix_job_id() is None
        and not question_view_override.get("generated_datasets")
        and (not corpus_id or str(current_run.get("corpus_id") or "") == corpus_id)
    ):
        return _build_external_eval_matrix(current_run)
    manifest_path = TEST_REPORTS_DIR / "retrieval_accuracy_question_bank_manifest.json"
    manifest = _read_json(manifest_path)
    question_bank = manifest.get("question_bank") or {}
    question_view, active_datasets = _visible_question_matrix_datasets(question_bank)
    active_datasets = [dataset for dataset in active_datasets if _dataset_matches_corpus(dataset, corpus_id)]
    excluded_run_ids = {
        str(exclusion.get("run_id"))
        for exclusion in (question_bank.get("run_exclusions") or manifest.get("run_exclusions") or [])
        if exclusion.get("run_id")
    }
    result_index = _load_result_index(excluded_run_ids, corpus_id, preferred_result_path)
    rows: list[dict] = []
    for dataset in active_datasets:
        dataset_path = MANUALS_ROOT / str(dataset.get("path") or "")
        if not dataset_path.exists():
            continue
        for row_index, case in enumerate(_read_jsonl(dataset_path), start=1):
            case_key = _case_key(case)
            key = _matrix_row_key(str(dataset_path.relative_to(MANUALS_ROOT)), case_key)
            result = result_index.get(key) or result_index.get(case_key)
            item = result if result else None
            # Keep numbering continuous across all datasets in the selected
            # corpus view. Per-dataset numbering made appended questions
            # restart at 1 in the Workbench list.
            global_question_number = len(rows) + 1
            rows.append(
                {
                    "key": key,
                    "dataset": str(dataset_path.relative_to(MANUALS_ROOT)),
                    "dataset_status": dataset.get("status"),
                    "question_number": global_question_number,
                    "case": case,
                    "question_type": _question_type(case),
                    "generation_review": _generation_review_cell(case),
                    "latest_result": {
                        "run_id": result.get("run_id"),
                        "path": result.get("path"),
                        "evaluation": result.get("evaluation"),
                        "answer": result.get("answer"),
                        "answer_evaluation": result.get("answer_evaluation"),
                        "query_debug_result": result.get("query_debug_result"),
                    } if result else None,
                    "cells": _build_row_cells(item, case),
                }
            )
    active_job = None
    active_job_id = _active_question_matrix_job_id()
    if active_job_id:
        try:
            active_job = _question_matrix_job_snapshot(active_job_id)
        except KeyError:
            active_job = None
    active_job = _scope_question_matrix_job(active_job, corpus_id)
    return {
        "manifest_path": str(manifest_path.relative_to(MANUALS_ROOT)),
        "official_total_questions": question_bank.get("total_questions"),
        "official_single_step_questions": question_bank.get("single_step_questions"),
        "official_multi_step_questions": question_bank.get("multi_step_questions"),
        "corpus_id": corpus_id,
        "loaded_questions": len(rows),
        "datasets": active_datasets,
        "question_view": question_view,
        "active_job": active_job,
        "rows": rows,
    }


def _question_matrix_cache_key(
    corpus_id: str | None,
    preferred_result_path: Path | str | None = None,
) -> tuple:
    """Describe the inputs that make a matrix snapshot stale."""
    manifest = TEST_REPORTS_DIR / "retrieval_accuracy_question_bank_manifest.json"
    view = _question_matrix_question_view_path()
    active_id = _active_question_matrix_job_id()
    active_results_path = ""
    if active_id:
        with MATRIX_JOBS_LOCK:
            active_results_path = str((MATRIX_JOBS.get(active_id) or {}).get("results_path") or "")
    artifact_signature = []
    for path in sorted(TEST_REPORTS_DIR.glob("retrieval_eval_results_*.jsonl"))[-24:]:
        if active_results_path and str(path.relative_to(MANUALS_ROOT)) == active_results_path:
            continue
        try:
            stat = path.stat()
            artifact_signature.append((path.name, stat.st_mtime_ns, stat.st_size))
        except OSError:
            continue
    def file_signature(path: Path) -> tuple:
        try:
            stat = path.stat()
            return stat.st_mtime_ns, stat.st_size
        except OSError:
            return None, None
    preferred_path = _resolve_report_artifact_path(preferred_result_path)
    return (
        str(MANUALS_ROOT),
        str(TEST_REPORTS_DIR),
        str(corpus_id or ""),
        file_signature(manifest),
        file_signature(view),
        tuple(artifact_signature),
        active_id,
        str(preferred_path or ""),
        file_signature(preferred_path) if preferred_path else (None, None),
    )


def _build_question_matrix(
    corpus_id: str | None = None,
    preferred_result_path: Path | str | None = None,
) -> dict:
    cache_key = _question_matrix_cache_key(corpus_id, preferred_result_path)
    now = time.monotonic()
    with QUESTION_MATRIX_CACHE_LOCK:
        cached = QUESTION_MATRIX_CACHE.get(cache_key)
        if cached and now - cached[0] < QUESTION_MATRIX_CACHE_TTL_SECONDS:
            payload = cached[1]
            active_id = _active_question_matrix_job_id()
            active_job = _question_matrix_job_snapshot(active_id) if active_id else None
            payload["active_job"] = _scope_question_matrix_job(active_job, corpus_id)
            return payload
    payload = _build_question_matrix_uncached(corpus_id, preferred_result_path)
    with QUESTION_MATRIX_CACHE_LOCK:
        QUESTION_MATRIX_CACHE[cache_key] = (time.monotonic(), payload)
        # Keep the cache bounded when a run changes the active-job signature.
        if len(QUESTION_MATRIX_CACHE) > 8:
            oldest_key = min(QUESTION_MATRIX_CACHE, key=lambda key: QUESTION_MATRIX_CACHE[key][0])
            QUESTION_MATRIX_CACHE.pop(oldest_key, None)
    return payload


def _pipeline_component_stage_stats(rows: list[dict], stage_keys: tuple[str, ...]) -> dict:
    stage_stats = []
    pass_count = 0
    fail_count = 0
    blank_count = 0
    preview_pass_count = 0
    preview_fail_count = 0
    preview_blank_count = 0
    durations: list[float] = []
    for stage_key in stage_keys:
        statuses: list[str] = []
        preview_statuses: list[str] = []
        details: list[str] = []
        stage_durations: list[float] = []
        step_name = next((step for step, mapped_key in DEBUG_STEP_TO_MATRIX_KEY.items() if mapped_key == stage_key), "")
        for row in rows:
            cell = (row.get("cells") or {}).get(stage_key) or {}
            status = str(cell.get("final_status") or cell.get("status") or "blank").lower()
            statuses.append(status)
            if status == "fail":
                details.append(str(cell.get("detail") or ""))
            result = row.get("latest_result") or {}
            timings = ((result.get("query_debug_result") or {}).get("step_timings_ms") or {})
            if step_name in RESULT_STAGE_STEPS:
                debug_result = result.get("query_debug_result") or {}
                stage_payload = (_stage_candidate_payloads(debug_result).get(step_name) or {})
                preview = stage_payload.get("preview")
                if isinstance(preview, list):
                    preview_cell, _ = _result_stage_cell(
                        stage_key,
                        {step_name: preview},
                        _expected_targets(row.get("case") or {}),
                        previously_found=False,
                        source_by_step={step_name: "legacy_samples"},
                        skipped_by_step={step_name: bool(stage_payload.get("skipped"))},
                        skip_reason_by_step={step_name: str(stage_payload.get("skip_reason") or "")},
                    )
                    preview_statuses.append(str(preview_cell.get("status") or "blank").lower())
                else:
                    preview_statuses.append("blank")
            elif stage_key == "retrieval":
                # Retrieval is the final-context compatibility cell rather
                # than a serialized search lane. Keep it in the legacy
                # preview aggregate so the old 5-stage preview denominator
                # remains comparable to prior UI runs.
                preview_statuses.append(status if status in {"pass", "fail"} else "blank")
            for step, matrix_key in DEBUG_STEP_TO_MATRIX_KEY.items():
                if matrix_key == stage_key and timings.get(step) is not None:
                    try:
                        duration = float(timings[step])
                        stage_durations.append(duration)
                        durations.append(duration)
                    except (TypeError, ValueError):
                        pass
        stage_pass = sum(status == "pass" for status in statuses)
        stage_fail = sum(status == "fail" for status in statuses)
        stage_blank = len(statuses) - stage_pass - stage_fail
        preview_pass = sum(status == "pass" for status in preview_statuses)
        preview_fail = sum(status == "fail" for status in preview_statuses)
        preview_blank = len(preview_statuses) - preview_pass - preview_fail
        pass_count += stage_pass
        fail_count += stage_fail
        blank_count += stage_blank
        preview_pass_count += preview_pass
        preview_fail_count += preview_fail
        preview_blank_count += preview_blank
        scored = stage_pass + stage_fail
        preview_scored = preview_pass + preview_fail
        stage_stats.append({
            "key": stage_key,
            "pass": stage_pass,
            "fail": stage_fail,
            "blank": stage_blank,
            "checks": len(statuses),
            "scored": scored,
            "score": round(stage_pass / scored, 4) if scored else None,
            "preview_pass": preview_pass,
            "preview_fail": preview_fail,
            "preview_blank": preview_blank,
            "preview_scored": preview_scored,
            "preview_score": round(preview_pass / preview_scored, 4) if preview_scored else None,
            "recall_k": PIPELINE_RECALL_K if step_name in RESULT_STAGE_STEPS else None,
            "score_basis": "candidate_manifest_recall_at_k" if step_name in RESULT_STAGE_STEPS else "matrix_cell",
            "mean_duration_ms": round(sum(stage_durations) / len(stage_durations), 2) if stage_durations else None,
            "failure_examples": [detail for detail in details if detail][:3],
        })
    scored = pass_count + fail_count
    preview_scored = preview_pass_count + preview_fail_count
    return {
        "stages": stage_stats,
        "pass": pass_count,
        "fail": fail_count,
        "blank": blank_count,
        "checks": pass_count + fail_count + blank_count,
        "scored": scored,
        "score": round(pass_count / scored, 4) if scored else None,
        "preview_pass": preview_pass_count,
        "preview_fail": preview_fail_count,
        "preview_blank": preview_blank_count,
        "preview_checks": preview_pass_count + preview_fail_count + preview_blank_count,
        "preview_scored": preview_scored,
        "preview_score": round(preview_pass_count / preview_scored, 4) if preview_scored else None,
        "recall_k": PIPELINE_RECALL_K,
        "score_basis": "candidate_manifest_recall_at_k",
        "mean_duration_ms": round(sum(durations) / len(durations), 2) if durations else None,
    }


def _pipeline_end_to_end_summary(rows: list[dict]) -> dict:
    """Summarize the persisted retrieval and answer gates separately from lane diagnostics.

    Intermediate lane checks intentionally remain visible on the component cards. They
    answer a different question from the end-to-end gate: a sparse or special lane may
    miss an exact chunk while fusion/final retrieval still retains answerable evidence.
    The UI needs both signals so a diagnostic lane failure is not mistaken for a failed
    pipeline run.
    """
    total = len(rows)
    retrieval_pass = retrieval_fail = retrieval_blank = 0
    answer_pass = answer_fail = answer_blank = 0
    for row in rows:
        result = row.get("latest_result") or {}
        retrieval = result.get("evaluation") or result.get("retrieval_evaluation") or {}
        answer = result.get("answer_evaluation") or {}
        if "passed" in retrieval:
            if retrieval.get("passed") is True:
                retrieval_pass += 1
            else:
                retrieval_fail += 1
        else:
            retrieval_blank += 1
        if "passed" in answer:
            if answer.get("passed") is True:
                answer_pass += 1
            else:
                answer_fail += 1
        else:
            answer_blank += 1

    def metric(passed: int, failed: int, blank: int) -> dict:
        scored = passed + failed
        return {
            "pass": passed,
            "fail": failed,
            "blank": blank,
            "checks": total,
            "scored": scored,
            "score": round(passed / scored, 4) if scored else None,
        }

    end_to_end_pass = end_to_end_fail = end_to_end_blank = 0
    for row in rows:
        result = row.get("latest_result") or {}
        retrieval = result.get("evaluation") or result.get("retrieval_evaluation") or {}
        answer = result.get("answer_evaluation") or {}
        if "passed" not in retrieval or "passed" not in answer:
            end_to_end_blank += 1
        elif retrieval.get("passed") is True and answer.get("passed") is True:
            end_to_end_pass += 1
        else:
            end_to_end_fail += 1

    return {
        "retrieval": metric(retrieval_pass, retrieval_fail, retrieval_blank),
        "answer": metric(answer_pass, answer_fail, answer_blank),
        "end_to_end": metric(end_to_end_pass, end_to_end_fail, end_to_end_blank),
        "score_basis": "persisted_final_evaluation",
    }


def _pipeline_component_evidence(evidence_ids: tuple[str, ...], reports: list[dict]) -> dict:
    selected = [item for item in reports if item.get("id") in evidence_ids]
    passed = sum(str(item.get("status") or "").lower() in {"pass", "passed", "complete", "completed"} for item in selected)
    failed = sum(str(item.get("status") or "").lower() in {"fail", "failed", "blocked", "error"} for item in selected)
    scored = passed + failed
    return {
        "checks": len(selected),
        "total": len(selected),
        "available": scored,
        "pass": passed,
        "fail": failed,
        "blank": max(0, len(selected) - passed - failed),
        "unscored": max(0, len(selected) - scored),
        "scored": scored,
        "score": round(passed / scored, 4) if scored else None,
        "score_basis": "readiness_reports",
        "reports": [
            {
                "id": item.get("id"),
                "label": item.get("label"),
                "status": item.get("status"),
                "detail": item.get("detail"),
                "evidence": item.get("evidence"),
                "updated_at": item.get("updated_at"),
                "authority": item.get("authority"),
                "authoritative": item.get("authoritative"),
            }
            for item in selected
        ],
    }


def _merge_component_metrics(metrics: dict, evidence: dict) -> dict:
    """Expose one truthful summary when matrix and readiness checks coexist."""
    merged = dict(metrics)
    for key in ("pass", "fail", "blank", "scored", "checks"):
        merged[key] = int(metrics.get(key) or 0) + int(evidence.get(key) or 0)
    merged["total"] = merged["checks"]
    merged["available"] = merged["scored"]
    merged["unscored"] = merged["blank"]
    merged["score"] = round(merged["pass"] / merged["scored"], 4) if merged["scored"] else None
    merged["score_basis"] = "matrix_and_readiness"
    return merged


def _pipeline_component_suite_result_path(corpus_id: str | None = None) -> Path | None:
    """Return the component suite's own artifact, never another run's artifact."""
    _load_pipeline_component_suite_jobs_if_needed()
    with PIPELINE_COMPONENT_SUITE_JOBS_LOCK:
        active_ids = [
            job_id
            for job_id, job in PIPELINE_COMPONENT_SUITE_JOBS.items()
            if job.get("status") in ACTIVE_RUN_STATUSES
            and (not corpus_id or str(job.get("corpus_id") or "") == corpus_id)
        ]
        latest_ids = sorted(
            (
                job_id
                for job_id, job in PIPELINE_COMPONENT_SUITE_JOBS.items()
                if job.get("status") == "completed"
                if not corpus_id or str(job.get("corpus_id") or "") == corpus_id
            ),
            key=lambda job_id: str((PIPELINE_COMPONENT_SUITE_JOBS[job_id] or {}).get("updated_at") or ""),
            reverse=True,
        )
        candidate_ids = list(dict.fromkeys([*active_ids, *latest_ids]))
        candidate_jobs = [dict(PIPELINE_COMPONENT_SUITE_JOBS[job_id]) for job_id in candidate_ids]
    for job in candidate_jobs:
        aggregate_path = _pipeline_component_suite_aggregate_path(job)
        if aggregate_path is not None and aggregate_path.is_file():
            return aggregate_path
        raw_path = job.get("results_path")
        path = _resolve_report_artifact_path(raw_path)
        if path is not None and path.is_file():
            return path
    return None


_LEXICAL_BENCHMARK_CACHE: dict[str, Any] = {}


def _lexical_only_benchmark_summary(corpus_id: str | None) -> dict[str, Any]:
    """Expose the newest completed lexical-only benchmark for this corpus.

    The benchmark artifacts are intentionally kept separate from the full
    agent matrix. This summary is read-only UI evidence: it never turns an
    intermediate lexical result into an end-to-end answer pass.
    """
    target_corpus = str(corpus_id or "").strip()
    candidates = sorted(
        TEST_REPORTS_DIR.glob("sparse_lexical_eval_*.jsonl"),
        key=lambda path: path.stat().st_mtime_ns if path.exists() else 0,
        reverse=True,
    )
    for path in candidates:
        try:
            stat = path.stat()
        except OSError:
            continue
        cache_key = str(path)
        cached = _LEXICAL_BENCHMARK_CACHE.get(cache_key)
        if cached and cached.get("mtime_ns") == stat.st_mtime_ns:
            summary = cached.get("summary")
            if summary and summary.get("corpus_id") == target_corpus:
                return dict(summary)
            continue
        total = 0
        passed = 0
        corpora: set[str] = set()
        try:
            with path.open("r", encoding="utf-8") as stream:
                for raw_line in stream:
                    if not raw_line.strip():
                        continue
                    record = json.loads(raw_line)
                    record_corpus = str(record.get("corpus_id") or "").strip()
                    if record_corpus:
                        corpora.add(record_corpus)
                    total += 1
                    if bool((record.get("stage_match") or {}).get("passed")):
                        passed += 1
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        report_corpus = next(iter(corpora), "") if len(corpora) == 1 else ""
        summary = {
            "status": "pass" if total and passed == total else "partial" if total else "unavailable",
            "corpus_id": report_corpus,
            "total": total,
            "passed": passed,
            "failed": max(0, total - passed),
            "score": round(passed / total, 4) if total else None,
            "mode": "lexical-only composite",
            "layers": ["BM25 sparse", "table/contextual lexical", "generic exact text"],
            "excluded": ["dense retrieval", "LLM calls", "reranking"],
            "report": str(path.relative_to(MANUALS_ROOT)) if path.is_relative_to(MANUALS_ROOT) else str(path),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(stat.st_mtime)),
        }
        _LEXICAL_BENCHMARK_CACHE[cache_key] = {"mtime_ns": stat.st_mtime_ns, "summary": summary}
        if report_corpus == target_corpus:
            return dict(summary)
    return {
        "status": "unavailable",
        "corpus_id": target_corpus,
        "total": 0,
        "passed": 0,
        "failed": 0,
        "score": None,
        "mode": "lexical-only composite",
        "layers": ["BM25 sparse", "table/contextual lexical", "generic exact text"],
        "excluded": ["dense retrieval", "LLM calls", "reranking"],
        "report": None,
        "updated_at": None,
    }


def _pipeline_matrix_row_has_failure(row: dict) -> bool:
    return any(
        str(cell.get("final_status") or cell.get("status") or "").lower() == "fail"
        for cell in (row.get("cells") or {}).values()
        if isinstance(cell, dict)
    )


def _pipeline_question_option(row: dict) -> dict:
    case = row.get("case") or {}
    question = str(case.get("question") or case.get("query") or case.get("prompt") or "").strip()
    return {
        "key": row.get("key"),
        "question_number": row.get("question_number"),
        "question": question,
        "dataset": row.get("dataset"),
        "has_failure": _pipeline_matrix_row_has_failure(row),
    }


def _build_pipeline_component_suite(
    corpus_id: str | None = None,
    *,
    question_selection: str | None = None,
) -> dict:
    """Return one organized, corpus-scoped view of component health.

    The suite is intentionally read-only. Matrix-backed components reuse the
    authoritative question-bank result cells; ingestion/admission uses the
    persisted readiness evidence so this view never silently turns an old
    source artifact into a passing live evaluation.
    """
    component_result_path = _pipeline_component_suite_result_path(corpus_id)
    matrix = _build_question_matrix(corpus_id, preferred_result_path=component_result_path)
    all_rows = matrix.get("rows") or []
    question_options = [_pipeline_question_option(row) for row in all_rows]
    failed_options = [option for option in question_options if option.get("has_failure")]
    requested_selection = str(question_selection or "all").strip() or "all"
    if requested_selection == "failed":
        rows = [row for row in all_rows if _pipeline_matrix_row_has_failure(row)]
        selected_selection = "failed"
    elif requested_selection == "all":
        rows = all_rows
        selected_selection = "all"
    else:
        selected_rows = [row for row in all_rows if str(row.get("key") or "") == requested_selection]
        rows = selected_rows if selected_rows else all_rows
        selected_selection = requested_selection if selected_rows else "all"
    selected_row = rows[0] if selected_selection not in {"all", "failed"} and len(rows) == 1 else None
    end_to_end = _pipeline_end_to_end_summary(rows)
    selection_label = (
        "All questions"
        if selected_selection == "all"
        else "Component-issue questions"
        if selected_selection == "failed"
        else f"Question {selected_row.get('question_number')}"
        if selected_row
        else "All questions"
    )
    readiness = _corpus_readiness_reports(corpus_id)
    latest_run_ids = sorted({
        str((row.get("latest_result") or {}).get("run_id") or "")
        for row in rows
        if str((row.get("latest_result") or {}).get("run_id") or "").strip()
    })
    components = []
    for definition in PIPELINE_COMPONENT_DEFINITIONS:
        evidence = _pipeline_component_evidence(definition["evidence_ids"], readiness)
        metrics = _pipeline_component_stage_stats(rows, definition["stage_keys"])
        if definition["stage_keys"]:
            summary = metrics
            source = "question_matrix"
        else:
            summary = evidence
            source = "readiness_evidence"
        if definition["stage_keys"] and definition["evidence_ids"]:
            summary = {
                **_merge_component_metrics(metrics, evidence),
                "stage_metrics": metrics,
                "readiness": evidence,
            }
            source = "question_matrix+readiness_evidence"
        issues = []
        for report in evidence.get("reports") or []:
            if str(report.get("status") or "").lower() not in {"pass", "passed", "complete", "completed"}:
                issues.append(str(report.get("detail") or report.get("label") or "check failed"))
        for stage in metrics.get("stages") or []:
            issues.extend(stage.get("failure_examples") or [])
        metric_failed = bool(metrics.get("fail"))
        evidence_failed = bool(evidence.get("fail"))
        metric_scored = int(metrics.get("scored") or 0)
        evidence_scored = int(evidence.get("scored") or 0)
        has_signal = bool(metric_scored or evidence_scored)
        component_status = (
            "fail"
            if metric_failed or evidence_failed
            else "pass"
            if has_signal
            else "idle"
        )
        components.append({
            **definition,
            "summary": summary,
            "source": source,
            "status": component_status,
            "issues": list(dict.fromkeys(issue for issue in issues if issue))[:5],
            "latest_run_ids": latest_run_ids,
        })
    active_component_job = None
    active_component_job_id = _active_pipeline_component_suite_job_id()
    if active_component_job_id:
        try:
            active_component_job = _pipeline_component_suite_job_snapshot(active_component_job_id)
        except KeyError:
            active_component_job = None
    latest_component_job = None
    _load_pipeline_component_suite_jobs_if_needed()
    with PIPELINE_COMPONENT_SUITE_JOBS_LOCK:
        latest_component_id = max(
            PIPELINE_COMPONENT_SUITE_JOBS,
            key=lambda job_id: str((PIPELINE_COMPONENT_SUITE_JOBS[job_id] or {}).get("updated_at") or ""),
            default=None,
        )
    if latest_component_id:
        try:
            latest_component_job = _pipeline_component_suite_job_snapshot(latest_component_id)
        except KeyError:
            latest_component_job = None
    if (
        latest_component_job
        and latest_component_job.get("status") == "completed"
        and (not corpus_id or str(latest_component_job.get("corpus_id") or "") == corpus_id)
    ):
        completed_total = sum(
            len(_read_jsonl(MANUALS_ROOT / str(dataset.get("path") or "")))
            for dataset in latest_component_job.get("datasets") or []
        )
        if completed_total and int(latest_component_job.get("completed_questions") or 0) != completed_total:
            _update_pipeline_component_suite_job(
                latest_component_id,
                completed_questions=completed_total,
                completed_datasets=len(latest_component_job.get("datasets") or []),
            )
            latest_component_job = _pipeline_component_suite_job_snapshot(latest_component_id)
    return {
        "schema": "manuals-rag-pipeline-component-suite-v1",
        "corpus_id": corpus_id,
        "lexical_only": _lexical_only_benchmark_summary(corpus_id),
        "question_count": len(rows),
        "total_question_count": len(all_rows),
        "failed_question_count": len(failed_options),
        "end_to_end": end_to_end,
        "question_selection": selected_selection,
        "question_selection_label": selection_label,
        "question_options": question_options,
        "selected_question": (
            {
                **_pipeline_question_option(selected_row),
                "cells": selected_row.get("cells") or {},
            }
            if selected_row
            else None
        ),
        "latest_run_ids": latest_run_ids,
        "component_result_path": (
            str(component_result_path.relative_to(MANUALS_ROOT))
            if component_result_path is not None and component_result_path.is_relative_to(MANUALS_ROOT)
            else str(component_result_path) if component_result_path is not None else None
        ),
        "active_component_job": _scope_question_matrix_job(active_component_job, corpus_id),
        "latest_component_job": _scope_question_matrix_job(latest_component_job, corpus_id),
        "matrix_active_job": matrix.get("active_job"),
        "current_run": matrix.get("current_run"),
        "components": components,
        "readiness_reports": readiness,
    }


def _visible_question_matrix_datasets(question_bank: dict) -> tuple[dict, list[dict]]:
    question_view = _load_question_matrix_question_view()
    active_datasets = [] if question_view.get("hide_bank_questions") else _active_question_datasets(question_bank)
    active_datasets.extend(question_view.get("generated_datasets") or [])
    return question_view, active_datasets


def _pipeline_component_suite_jobs_state_path() -> Path:
    return TEST_REPORTS_DIR / ".pipeline_component_suite_jobs.json"


def _persist_pipeline_component_suite_jobs_locked() -> None:
    # The complete per-question traces are written to the run artifact.  The
    # shared UI state file only needs a bounded live window; persisting every
    # candidate manifest and answer trace on every stage update made the
    # single-process UI spend most of its time JSON-serializing while the API
    # and inference GPUs were idle.
    bounded_jobs = {
        job_id: _compact_question_matrix_job(job)
        for job_id, job in PIPELINE_COMPONENT_SUITE_JOBS.items()
    }
    _persist_job_state_locked(_pipeline_component_suite_jobs_state_path(), bounded_jobs)


def _load_pipeline_component_suite_jobs_if_needed() -> None:
    global PIPELINE_COMPONENT_SUITE_JOBS_LOADED
    if PIPELINE_COMPONENT_SUITE_JOBS_LOADED:
        return
    with PIPELINE_COMPONENT_SUITE_JOBS_LOCK:
        if PIPELINE_COMPONENT_SUITE_JOBS_LOADED:
            return
        path = _pipeline_component_suite_jobs_state_path()
        try:
            payload = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            jobs = payload.get("jobs") if isinstance(payload, dict) else {}
            if isinstance(jobs, dict):
                PIPELINE_COMPONENT_SUITE_JOBS.update({str(key): dict(value) for key, value in jobs.items() if isinstance(value, dict)})
            _refresh_recovered_component_jobs_locked(
                PIPELINE_COMPONENT_SUITE_JOBS,
                _persist_pipeline_component_suite_jobs_locked,
            )
        except (OSError, json.JSONDecodeError, TypeError):
            pass
        PIPELINE_COMPONENT_SUITE_JOBS_LOADED = True


def _pipeline_component_suite_job_snapshot(job_id: str) -> dict:
    _load_pipeline_component_suite_jobs_if_needed()
    with PIPELINE_COMPONENT_SUITE_JOBS_LOCK:
        job = PIPELINE_COMPONENT_SUITE_JOBS.get(job_id)
        if job is None:
            raise KeyError(job_id)
        return _compact_question_matrix_job(job)


def _active_pipeline_component_suite_job_id() -> str | None:
    _load_pipeline_component_suite_jobs_if_needed()
    with PIPELINE_COMPONENT_SUITE_JOBS_LOCK:
        return next(
            (
                job_id
                for job_id, job in PIPELINE_COMPONENT_SUITE_JOBS.items()
                if job.get("status") in ACTIVE_RUN_STATUSES
            ),
            None,
        )


def _update_pipeline_component_suite_job(job_id: str, **updates: object) -> None:
    with PIPELINE_COMPONENT_SUITE_JOBS_LOCK:
        job = PIPELINE_COMPONENT_SUITE_JOBS[job_id]
        job.update(updates)
        job["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _persist_pipeline_component_suite_jobs_locked()


def _record_pipeline_component_suite_event(job_id: str, event_type: str, **fields: object) -> None:
    event = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "job_id": job_id,
        "event": event_type,
        **fields,
    }
    with PIPELINE_COMPONENT_SUITE_JOBS_LOCK:
        job = PIPELINE_COMPONENT_SUITE_JOBS.get(job_id)
        if not job:
            return
        events = list(job.get("events") or [])
        events.append(event)
        job["events"] = events[-MATRIX_JOB_EVENT_TAIL_LIMIT:]
        job["updated_at"] = event["timestamp"]
        _persist_pipeline_component_suite_jobs_locked()
        status = str(job.get("status") or "running")
    _try_publish_component_event(
        job_id,
        workflow="pipeline_component_suite",
        phase=event_type,
        status=status,
        entity_type="question" if fields.get("case_id") else "run",
        entity_id=str(fields.get("case_id") or job_id),
        provisional=status not in TERMINAL_RUN_STATUSES,
        payload=deepcopy(event),
        artifact_ref=str(fields.get("results_path")) if fields.get("results_path") else None,
    )


def _question_matrix_job_snapshot(job_id: str) -> dict:
    if job_id.startswith("pipeline-suite-"):
        return _pipeline_component_suite_job_snapshot(job_id)
    _load_question_matrix_jobs_if_needed()
    with MATRIX_JOBS_LOCK:
        job = dict(MATRIX_JOBS[job_id])
    return _compact_question_matrix_job(job)


_UI_JOB_EVENT_FIELDS = {
    "timestamp", "job_id", "event", "phase", "status", "dataset", "case_id",
    "question_number", "query", "question", "matrix_key", "stage", "step",
    "label", "detail", "error", "reason", "failure_reasons", "answer_preview",
    "retrieval_passed", "answer_passed", "controller_source", "tool", "source",
    "hop_id", "strategy", "sufficient", "result_count", "current_stage_key",
    "completed_questions", "total_questions", "done", "generated_count", "accepted_count",
    "snippet_chars", "parent_context_chars", "context_window_chars", "section_context_chars",
    "source_filename", "document_title", "product_model", "chunk_id", "generation_method",
}
_UI_JOB_HEAVY_FIELDS = {
    "context_snapshot", "controlled_ledger_view", "evidence_notebook", "temporary_evidence_graph",
    "trace", "raw_response", "retrieved", "candidates", "results", "rejected_candidates",
    "active_candidates", "related_evidence", "context", "observations", "candidate_leads",
}


def _compact_question_matrix_value(value: object, *, depth: int = 0) -> object:
    """Bound live job payloads before they cross the browser/proxy boundary."""
    if depth > 4:
        return "[details omitted]"
    if isinstance(value, dict):
        compact = {}
        for key, item in value.items():
            if str(key) in _UI_JOB_HEAVY_FIELDS:
                continue
            compact[str(key)] = _compact_question_matrix_value(item, depth=depth + 1)
        return compact
    if isinstance(value, list):
        values = [_compact_question_matrix_value(item, depth=depth + 1) for item in value[:40]]
        if len(value) > 40:
            values.append(f"[{len(value) - 40} more items omitted]")
        return values
    if isinstance(value, str) and len(value) > 2400:
        return value[:2400] + "… [truncated]"
    return value


def _compact_question_matrix_event(event: object) -> dict:
    if not isinstance(event, dict):
        return {"event": str(event)}
    compact = {
        str(key): _compact_question_matrix_value(value)
        for key, value in event.items()
        if str(key) in _UI_JOB_EVENT_FIELDS
    }
    source = event.get("source")
    if isinstance(source, dict):
        compact["source"] = _compact_question_matrix_event(source)
    return compact


def _compact_question_matrix_job(job: dict) -> dict:
    compact = {
        key: value
        for key, value in job.items()
        if key not in {"events", "live_results", "outputs"}
    }
    compact["events"] = [_compact_question_matrix_event(event) for event in (job.get("events") or [])[-50:]]
    compact["live_results"] = {
        str(case_id): _compact_question_matrix_value(result)
        for case_id, result in list((job.get("live_results") or {}).items())[-4:]
    }
    compact["outputs"] = _compact_question_matrix_value(job.get("outputs") or [])
    return compact


def _update_question_matrix_job(job_id: str, **updates: object) -> None:
    if job_id.startswith("pipeline-suite-"):
        _update_pipeline_component_suite_job(job_id, **updates)
        return
    with MATRIX_JOBS_LOCK:
        job = MATRIX_JOBS[job_id]
        job.update(updates)
        job["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _persist_question_matrix_jobs_locked()


def _update_question_matrix_live_cell(job_id: str, case_id: str, key: str, status: str, detail: str = "", label: str | None = None) -> None:
    if key not in MATRIX_STAGE_KEYS:
        return
    cell = _matrix_cell(status, detail, label)
    if job_id.startswith("pipeline-suite-"):
        with PIPELINE_COMPONENT_SUITE_JOBS_LOCK:
            job = PIPELINE_COMPONENT_SUITE_JOBS[job_id]
            live_cells = dict(job.get("live_cells") or {})
            row_cells = dict(live_cells.get(case_id) or {})
            row_cells[key] = cell
            live_cells[case_id] = row_cells
            job["live_cells"] = live_cells
            job["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            _persist_pipeline_component_suite_jobs_locked()
        _try_publish_component_event(
            job_id,
            workflow="pipeline_component_suite",
            phase="matrix_cell",
            status="running",
            entity_type="matrix_cell",
            entity_id=f"{case_id}:{key}",
            provisional=True,
            payload={"case_id": case_id, "matrix_key": key, "cell": cell},
        )
        return
    with MATRIX_JOBS_LOCK:
        job = MATRIX_JOBS[job_id]
        live_cells = dict(job.get("live_cells") or {})
        row_cells = dict(live_cells.get(case_id) or {})
        row_cells[key] = cell
        live_cells[case_id] = row_cells
        job["live_cells"] = live_cells
        job["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _persist_question_matrix_jobs_locked()
    _try_publish_component_event(
        job_id,
        workflow="question_matrix",
        phase="matrix_cell",
        status="running",
        entity_type="matrix_cell",
        entity_id=f"{case_id}:{key}",
        provisional=True,
        payload={"case_id": case_id, "matrix_key": key, "cell": cell},
    )


def _replace_question_matrix_live_cells(job_id: str, case_id: str, cells: dict[str, dict[str, str]]) -> None:
    if job_id.startswith("pipeline-suite-"):
        with PIPELINE_COMPONENT_SUITE_JOBS_LOCK:
            job = PIPELINE_COMPONENT_SUITE_JOBS[job_id]
            live_cells = dict(job.get("live_cells") or {})
            live_cells[case_id] = {key: dict(value) for key, value in cells.items()}
            job["live_cells"] = live_cells
            job["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            _persist_pipeline_component_suite_jobs_locked()
        for key, cell in cells.items():
            if key in MATRIX_STAGE_KEYS:
                _try_publish_component_event(
                    job_id,
                    workflow="pipeline_component_suite",
                    phase="matrix_cell",
                    status="running",
                    entity_type="matrix_cell",
                    entity_id=f"{case_id}:{key}",
                    provisional=True,
                    payload={"case_id": case_id, "matrix_key": key, "cell": dict(cell)},
                )
        return
    with MATRIX_JOBS_LOCK:
        job = MATRIX_JOBS[job_id]
        live_cells = dict(job.get("live_cells") or {})
        live_cells[case_id] = {key: dict(value) for key, value in cells.items()}
        job["live_cells"] = live_cells
        job["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _persist_question_matrix_jobs_locked()
    for key, cell in cells.items():
        if key in MATRIX_STAGE_KEYS:
            _try_publish_component_event(
                job_id,
                workflow="question_matrix",
                phase="matrix_cell",
                status="running",
                entity_type="matrix_cell",
                entity_id=f"{case_id}:{key}",
                provisional=True,
                payload={"case_id": case_id, "matrix_key": key, "cell": dict(cell)},
            )


def _update_question_matrix_live_result(job_id: str, case_id: str, record: dict) -> None:
    if job_id.startswith("pipeline-suite-"):
        with PIPELINE_COMPONENT_SUITE_JOBS_LOCK:
            job = PIPELINE_COMPONENT_SUITE_JOBS[job_id]
            live_results = dict(job.get("live_results") or {})
            live_results[case_id] = {
                "evaluation": record.get("evaluation") or {},
                "answer": record.get("answer") or {},
                "answer_evaluation": record.get("answer_evaluation") or {},
                "query_debug_result": record.get("query_debug_result") or {},
            }
            job["live_results"] = live_results
            job["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            _persist_pipeline_component_suite_jobs_locked()
        _try_publish_component_event(
            job_id,
            workflow="pipeline_component_suite",
            phase="metrics",
            status="running",
            entity_type="question",
            entity_id=case_id,
            provisional=True,
            payload={
                "case_id": case_id,
                "evaluation": deepcopy(record.get("evaluation") or {}),
                "answer_evaluation": deepcopy(record.get("answer_evaluation") or {}),
            },
        )
        return
    with MATRIX_JOBS_LOCK:
        job = MATRIX_JOBS[job_id]
        live_results = dict(job.get("live_results") or {})
        live_results[case_id] = {
            "evaluation": record.get("evaluation") or {},
            "answer": record.get("answer") or {},
            "answer_evaluation": record.get("answer_evaluation") or {},
            "query_debug_result": record.get("query_debug_result") or {},
        }
        job["live_results"] = live_results
        job["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _persist_question_matrix_jobs_locked()
    _try_publish_component_event(
        job_id,
        workflow="question_matrix",
        phase="metrics",
        status="running",
        entity_type="question",
        entity_id=case_id,
        provisional=True,
        payload={
            "case_id": case_id,
            "evaluation": deepcopy(record.get("evaluation") or {}),
            "answer_evaluation": deepcopy(record.get("answer_evaluation") or {}),
        },
    )


def _active_question_matrix_job_id() -> str | None:
    _load_question_matrix_jobs_if_needed()
    for job_id, job in MATRIX_JOBS.items():
        if job.get("status") in {"queued", "running", "stopping"}:
            return job_id
    return None


def _scope_question_matrix_job(job: dict | None, corpus_id: str | None) -> dict | None:
    """Hide live activity from matrix views for a different selected corpus."""
    if job is None:
        return None
    selected = str(corpus_id or "").strip()
    if selected and str(job.get("corpus_id") or "") != selected:
        return None
    return job


def _question_matrix_summary_active_job() -> dict | None:
    """Return a valid live job or None for the overview summary contract."""
    job_id = _active_question_matrix_job_id()
    if not job_id:
        return None
    try:
        job = _question_matrix_job_snapshot(job_id)
    except KeyError:
        return None
    return job if str(job.get("id") or "").strip() else None


_QUESTION_MATRIX_TRACE_EVENTS = {
    "job_queued",
    "job_started",
    "dataset_started",
    "case_started",
    "run_started",
    "react_started",
    "pre_search_scope_satisfied",
    "pre_search_decision",
    "tool_budget_assigned",
    "tool_call_started",
    "tool_call_completed",
    "rag_tool_event",
    "hop_started",
    "hop_completed",
    "claim_verified",
    "coverage_review",
    "coverage_followup_selected",
    "coverage_followup_skipped",
    "answerability_decision",
    "react_finish_selected",
    "answer_completed",
    "run_completed",
    "run_failed",
    "controller_case_scored",
    "answer_scored",
    "case_completed",
    "dataset_completed",
    "job_completed",
    "job_failed",
}


def _compact_question_matrix_trace_event(event: dict) -> dict:
    """Keep the overview trace useful without shipping full evidence payloads."""
    source = event.get("source") if isinstance(event.get("source"), dict) else None
    event_name = str(event.get("event") or (source or {}).get("event") or "event")
    if event_name == "rag_tool_event":
        source_event = str((source or {}).get("event") or "tool event")
        return {
            "timestamp": event.get("timestamp"),
            "event": source_event,
            "matrix_event": "rag_tool_event",
            "case_id": event.get("case_id"),
            "question_number": event.get("question_number"),
            "step": event.get("step"),
            "strategy": (source or {}).get("strategy"),
            "hop_id": (source or {}).get("hop_id"),
            "methods": (source or {}).get("methods") or [],
            "result_count": (source or {}).get("result_count"),
            "sufficient": (source or {}).get("sufficient"),
            "query": (source or {}).get("query") or event.get("query"),
        }
    allowed = {
        "timestamp", "event", "case_id", "question_number", "step", "tool",
        "query", "input", "status", "decision", "rationale", "reason",
        "missing_context", "missing_facets", "error", "failure_category",
        "failure_reasons", "evaluation_passed", "answer_passed", "evidence_count",
        "citation_count", "result_count", "sufficient", "max_tool_calls",
        "max_seconds", "backend", "controller_source", "dataset", "dataset_index",
        "question_count", "returncode", "mode", "response_mode", "evaluation_engine",
    }
    compact = {key: event.get(key) for key in allowed if key in event}
    compact["event"] = event_name
    if source and event_name not in compact:
        compact["source_event"] = source.get("event")
    return compact


def _question_matrix_trace_job(job: dict | None) -> dict | None:
    if not job or not str(job.get("id") or "").strip():
        return None
    fields = (
        "id", "status", "mode", "column", "corpus_id", "response_mode",
        "evaluation_engine", "use_model_judge", "question_offset", "started_at",
        "updated_at", "completed_at", "dataset_count", "current_dataset",
        "current_case_id", "current_question_number", "current_stage_key",
        "completed_datasets", "total_questions", "completed_questions", "error",
        "cancel_requested", "event_log_path",
    )
    payload = {key: job.get(key) for key in fields if key in job}
    payload["events"] = [
        _compact_question_matrix_trace_event(event)
        for event in (job.get("events") or [])
        if isinstance(event, dict)
        and str(event.get("event") or (event.get("source") or {}).get("event") or "") in _QUESTION_MATRIX_TRACE_EVENTS
    ][-160:]
    return payload


def _latest_question_matrix_job(corpus_id: str | None = None) -> dict | None:
    _load_question_matrix_jobs_if_needed()
    selected = str(corpus_id or "").strip()
    with MATRIX_JOBS_LOCK:
        jobs = [deepcopy(job) for job in MATRIX_JOBS.values() if isinstance(job, dict)]
    if selected:
        jobs = [job for job in jobs if str(job.get("corpus_id") or "") == selected]
    if not jobs:
        return None
    return max(jobs, key=lambda job: str(job.get("completed_at") or job.get("updated_at") or job.get("started_at") or ""))


def _question_matrix_jobs_state_path() -> Path:
    return TEST_REPORTS_DIR / ".question_matrix_jobs.json"


def _question_matrix_job_events_path(job_id: str) -> Path:
    safe_job_id = re.sub(r"[^a-zA-Z0-9_.-]+", "_", job_id)
    return TEST_REPORTS_DIR / f"question_matrix_job_{safe_job_id}_events.jsonl"


def _question_matrix_question_view_path() -> Path:
    configured = TEST_REPORTS_DIR / ".question_matrix_question_view.json"
    # Some shared/evidence-gate report trees contain root-owned state files.
    # The UI must not fail after a successful generation merely because it
    # cannot rewrite that administrative file; keep a per-user overlay instead.
    if configured.exists() and os.access(configured, os.W_OK):
        return configured
    if not configured.exists() and os.access(configured.parent, os.W_OK):
        return configured
    return Path("/tmp") / f"manuals-rag-ui-question-view-{os.getuid()}.json"


def _load_question_matrix_question_view() -> dict:
    path = _question_matrix_question_view_path()
    if not path.exists():
        return {"hide_bank_questions": False, "generated_datasets": []}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"hide_bank_questions": False, "generated_datasets": []}
    generated = payload.get("generated_datasets") if isinstance(payload, dict) else []
    return {
        "hide_bank_questions": bool(payload.get("hide_bank_questions")) if isinstance(payload, dict) else False,
        "generated_datasets": [dict(item) for item in generated if isinstance(item, dict)],
        "updated_at": payload.get("updated_at") if isinstance(payload, dict) else None,
    }


def _save_question_matrix_question_view(payload: dict) -> None:
    payload = {
        **payload,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _question_matrix_question_view_path().write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _add_generated_question_dataset_to_view(dataset_path: str, question_count: int | None = None) -> None:
    if not dataset_path:
        return
    rel = dataset_path
    try:
        rel = str(Path(dataset_path).resolve().relative_to(MANUALS_ROOT.resolve()))
    except (OSError, ValueError):
        rel = dataset_path
    view = _load_question_matrix_question_view()
    generated = [item for item in (view.get("generated_datasets") or []) if item.get("path") != rel]
    generated.append(
        {
            "path": rel,
            "status": "generated_candidate",
            "total_questions": question_count,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    )
    _save_question_matrix_question_view({"hide_bank_questions": bool(view.get("hide_bank_questions", True)), "generated_datasets": generated})


def _record_question_matrix_job_event(job_id: str, event_type: str, **fields: object) -> None:
    if job_id.startswith("pipeline-suite-"):
        _record_pipeline_component_suite_event(job_id, event_type, **fields)
        return
    event = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "job_id": job_id,
        "event": event_type,
        **fields,
    }
    try:
        path = _question_matrix_job_events_path(job_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, default=str) + "\n")
    except OSError:
        pass
    with MATRIX_JOBS_LOCK:
        job = MATRIX_JOBS.get(job_id)
        if not job:
            return
        events = list(job.get("events") or [])
        events.append(event)
        job["events"] = events[-MATRIX_JOB_EVENT_TAIL_LIMIT:]
        if "path" in locals():
            try:
                job["event_log_path"] = str(path.relative_to(MANUALS_ROOT))
            except ValueError:
                job["event_log_path"] = str(path)
        job["updated_at"] = event["timestamp"]
        _persist_question_matrix_jobs_locked()
        job_status = str(job.get("status") or "running")
    _try_publish_component_event(
        job_id,
        workflow="question_matrix",
        phase=event_type,
        status=job_status,
        entity_type="question" if fields.get("case_id") else "run",
        entity_id=str(fields.get("case_id") or job_id),
        provisional=job_status.lower() not in TERMINAL_RUN_STATUSES,
        payload=deepcopy(event),
        artifact_ref=str(fields.get("results_path")) if fields.get("results_path") else None,
    )


def _persist_question_matrix_jobs_locked() -> None:
    state_path = _question_matrix_jobs_state_path()
    try:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        persisted_jobs: dict[str, dict] = {}
        for job_id, job in MATRIX_JOBS.items():
            persisted = dict(job)
            current_row_key = str(job.get("current_row_key") or "")
            live_cells = job.get("live_cells") or {}
            live_results = job.get("live_results") or {}
            persisted["live_cells"] = (
                {current_row_key: live_cells[current_row_key]}
                if current_row_key and current_row_key in live_cells
                else {}
            )
            persisted["live_results"] = (
                {current_row_key: live_results[current_row_key]}
                if current_row_key and current_row_key in live_results
                else {}
            )
            persisted["events"] = list(job.get("events") or [])[-MATRIX_JOB_PERSISTED_EVENT_TAIL_LIMIT:]
            persisted_jobs[job_id] = persisted
        state_path.write_text(json.dumps({"jobs": persisted_jobs}, indent=2, default=str), encoding="utf-8")
    except OSError:
        pass


def _load_question_matrix_jobs_if_needed() -> None:
    global MATRIX_JOBS_LOADED
    if MATRIX_JOBS_LOADED:
        return
    recovered_thread_jobs: list[str] = []
    with MATRIX_JOBS_LOCK:
        if MATRIX_JOBS_LOADED:
            return
        state_path = _question_matrix_jobs_state_path()
        if state_path.exists():
            try:
                payload = json.loads(state_path.read_text(encoding="utf-8"))
                jobs = payload.get("jobs") if isinstance(payload, dict) else {}
                if isinstance(jobs, dict):
                    MATRIX_JOBS.update({str(job_id): dict(job) for job_id, job in jobs.items() if isinstance(job, dict)})
                    recovered_thread_jobs = _refresh_recovered_question_matrix_jobs_locked()
            except (OSError, json.JSONDecodeError, TypeError):
                pass
        MATRIX_JOBS_LOADED = True
    for job_id in recovered_thread_jobs:
        _restart_recovered_question_matrix_thread(job_id)


def _refresh_recovered_question_matrix_jobs_locked() -> list[str]:
    changed = False
    recovered_thread_jobs: list[str] = []
    for job in MATRIX_JOBS.values():
        if job.get("status") not in {"queued", "running", "stopping"}:
            continue
        pid = _job_pid(job)
        if pid and _pid_is_running(pid):
            job["recovered"] = True
            changed = True
            continue
        if str(job.get("response_mode") or "") == "answer_with_citations":
            # Answer-mode jobs publish live controller events from a daemon
            # thread, so there is no subprocess PID to recover. Re-queue the
            # job after a UI restart instead of misclassifying it as a failed
            # evaluation question.
            job["status"] = "queued"
            job["error"] = None
            job["completed_at"] = None
            job["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            job["recovered"] = True
            job["recovery_count"] = int(job.get("recovery_count") or 0) + 1
            # Keep the durable progress counters and artifact paths.  The
            # answer worker writes each completed case before publishing its
            # case_completed event, so a restart can resume at the next case
            # instead of repeatedly re-running question one.
            job["current_dataset"] = None
            job["current_case_id"] = None
            job["current_row_key"] = None
            job["current_question_number"] = None
            job["current_stage_key"] = "answer"
            job["returncode"] = None
            recovered_thread_jobs.append(str(job.get("id") or ""))
            changed = True
            continue
        job["status"] = "failed"
        job["error"] = "UI server restarted before this matrix job finished; no active worker process was found."
        job["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        job["updated_at"] = job["completed_at"]
        changed = True
    if changed:
        _persist_question_matrix_jobs_locked()
    return recovered_thread_jobs


def _restart_recovered_question_matrix_thread(job_id: str) -> None:
    job = _question_matrix_job_snapshot(job_id)
    if not job or job.get("status") != "queued":
        return
    manifest = _read_json(TEST_REPORTS_DIR / "retrieval_accuracy_question_bank_manifest.json")
    _, datasets = _visible_question_matrix_datasets(manifest.get("question_bank") or {})
    corpus_id = str(job.get("corpus_id") or DEFAULT_CORPUS_ID)
    datasets = [dataset for dataset in datasets if _dataset_matches_corpus(dataset, corpus_id)]
    if not datasets:
        _update_question_matrix_job(
            job_id,
            status="failed",
            error=f"Recovered matrix job has no visible dataset for corpus {corpus_id}.",
            completed_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        _record_question_matrix_job_event(job_id, "job_failed", error="recovered_dataset_not_found")
        return
    _record_question_matrix_job_event(
        job_id,
        "job_recovery_restart",
        response_mode=job.get("response_mode"),
        recovery_count=job.get("recovery_count"),
        question_offset=job.get("question_offset", 0),
    )
    thread = Thread(target=_run_question_matrix_job, args=(job_id, datasets), daemon=True)
    with MATRIX_JOBS_LOCK:
        MATRIX_THREADS[job_id] = thread
    thread.start()


def _job_pid(job: dict) -> int | None:
    try:
        pid = int(job.get("pid") or 0)
    except (TypeError, ValueError):
        return None
    return pid if pid > 0 else None


def _pid_is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _question_matrix_job_cancel_requested(job_id: str) -> bool:
    if job_id.startswith("pipeline-suite-"):
        _load_pipeline_component_suite_jobs_if_needed()
        with PIPELINE_COMPONENT_SUITE_JOBS_LOCK:
            return bool((PIPELINE_COMPONENT_SUITE_JOBS.get(job_id) or {}).get("cancel_requested"))
    _load_question_matrix_jobs_if_needed()
    with MATRIX_JOBS_LOCK:
        return bool((MATRIX_JOBS.get(job_id) or {}).get("cancel_requested"))


def _raise_if_question_matrix_job_cancelled(job_id: str) -> None:
    if _question_matrix_job_cancel_requested(job_id):
        raise MatrixJobCancelled("matrix job stopped")


def _stop_question_matrix_job(job_id: str) -> dict:
    _load_question_matrix_jobs_if_needed()
    with MATRIX_JOBS_LOCK:
        if job_id not in MATRIX_JOBS:
            raise KeyError(job_id)
        job = MATRIX_JOBS[job_id]
        if job.get("status") not in {"queued", "running", "stopping"}:
            raise ValueError(f"Job {job_id} is not running.")
        job["status"] = "stopping"
        job["cancel_requested"] = True
        job["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        process = MATRIX_PROCESSES.get(job_id)
        pid = _job_pid(job)
        _persist_question_matrix_jobs_locked()
    if process and process.poll() is None:
        process.terminate()
    elif pid and _pid_is_running(pid):
        os.kill(pid, signal.SIGTERM)
    _record_question_matrix_job_event(job_id, "stop_requested", pid=pid)
    return _question_matrix_job_snapshot(job_id)


def _clear_question_matrix_results() -> dict:
    _load_question_matrix_jobs_if_needed()
    active_job_id = _active_question_matrix_job_id()
    if active_job_id:
        raise ValueError(f"Stop matrix job {active_job_id} before clearing results.")

    patterns = {
        "results": "retrieval_eval_results_*.jsonl",
        "manifests": "retrieval_eval_manifest_*.json",
        "summaries": "retrieval_eval_summary_*.json",
        "job_events": "question_matrix_job_*_events.jsonl",
    }
    deleted: dict[str, int] = {key: 0 for key in patterns}
    for key, pattern in patterns.items():
        for path in TEST_REPORTS_DIR.glob(pattern):
            if not path.is_file():
                continue
            try:
                path.unlink()
            except FileNotFoundError:
                continue
            deleted[key] += 1

    state_path = _question_matrix_jobs_state_path()
    try:
        state_path.unlink()
    except FileNotFoundError:
        pass

    with MATRIX_JOBS_LOCK:
        MATRIX_JOBS.clear()
        MATRIX_PROCESSES.clear()
        _persist_question_matrix_jobs_locked()
    try:
        state_path.unlink()
    except FileNotFoundError:
        pass
    return {"deleted": deleted, "total_deleted": sum(deleted.values())}


def _clear_question_matrix_generated_questions() -> dict:
    _load_question_matrix_jobs_if_needed()
    active_job_id = _active_question_matrix_job_id()
    if active_job_id:
        raise ValueError(f"Stop matrix job {active_job_id} before clearing generated questions.")

    question_view = _load_question_matrix_question_view()
    manifest_dataset_paths = {
        (MANUALS_ROOT / str(dataset.get("path") or "")).resolve()
        for dataset in (_read_json(TEST_REPORTS_DIR / "retrieval_accuracy_question_bank_manifest.json").get("question_bank", {}).get("datasets") or [])
        if dataset.get("path")
    }
    candidate_paths = {
        path.resolve()
        for path in TEST_REPORTS_DIR.glob("retrieval_eval_dataset_*.jsonl")
        if path.is_file() and path.resolve() not in manifest_dataset_paths
    }
    for dataset in question_view.get("generated_datasets") or []:
        rel = str(dataset.get("path") or "")
        if not rel:
            continue
        path = (MANUALS_ROOT / rel).resolve()
        if path.is_file() and path not in manifest_dataset_paths:
            candidate_paths.add(path)

    deleted = 0
    for path in sorted(candidate_paths):
        try:
            path.unlink()
        except FileNotFoundError:
            continue
        deleted += 1
    _save_question_matrix_question_view({"hide_bank_questions": False, "generated_datasets": []})
    cleared_jobs = 0
    with MATRIX_JOBS_LOCK:
        for job in MATRIX_JOBS.values():
            if job.get("mode") != "generate_questions":
                continue
            if job.get("generated_questions") or job.get("generated_question_count"):
                cleared_jobs += 1
            job["generated_questions"] = []
            job["generated_question_count"] = 0
            job["current_dataset"] = None
            job["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        if cleared_jobs:
            _persist_question_matrix_jobs_locked()
    return {
        "deleted": {"generated_question_datasets": deleted, "generated_question_job_snapshots": cleared_jobs},
        "total_deleted": deleted,
        "hide_bank_questions": False,
    }


def _reset_question_matrix_bank() -> dict:
    _load_question_matrix_jobs_if_needed()
    active_job_id = _active_question_matrix_job_id()
    if active_job_id:
        raise ValueError(f"Stop matrix job {active_job_id} before resetting the question bank.")

    manifest_path = TEST_REPORTS_DIR / "retrieval_accuracy_question_bank_manifest.json"
    manifest = _read_json(manifest_path)
    question_bank = manifest.get("question_bank")
    if not isinstance(question_bank, dict):
        question_bank = {}
        manifest["question_bank"] = question_bank
    datasets = [dict(dataset) for dataset in question_bank.get("datasets") or [] if isinstance(dataset, dict)]
    timestamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    backup_dir = TEST_REPORTS_DIR / f"question_bank_reset_{timestamp}_{uuid.uuid4().hex[:8]}"
    backup_dir.mkdir(parents=True, exist_ok=False)
    manifest_backup = backup_dir / manifest_path.name
    shutil.copy2(manifest_path, manifest_backup)

    moved: list[dict[str, str]] = []
    skipped: list[dict[str, str]] = []
    seen_paths: set[Path] = set()
    root = MANUALS_ROOT.resolve()
    for dataset in datasets:
        rel = str(dataset.get("path") or "")
        if not rel:
            skipped.append({"path": rel, "reason": "missing path"})
            continue
        source_path = (MANUALS_ROOT / rel).resolve()
        if source_path in seen_paths:
            skipped.append({"path": rel, "reason": "duplicate manifest entry"})
            continue
        seen_paths.add(source_path)
        try:
            relative_source = source_path.relative_to(root)
        except ValueError:
            skipped.append({"path": rel, "reason": "outside manuals root"})
            continue
        if not source_path.is_file():
            skipped.append({"path": rel, "reason": "file not found"})
            continue
        target_path = backup_dir / relative_source
        target_path.parent.mkdir(parents=True, exist_ok=True)
        source_path.rename(target_path)
        moved.append({"from": str(relative_source), "to": str(target_path.relative_to(MANUALS_ROOT))})

    question_bank["datasets"] = []
    question_bank["total_questions"] = 0
    question_bank["single_step_questions"] = 0
    question_bank["multi_step_questions"] = 0
    question_bank["run_exclusions"] = []
    manifest["run_exclusions"] = []
    manifest["reset_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    manifest["reset_backup"] = str(backup_dir.relative_to(MANUALS_ROOT))
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")
    _save_question_matrix_question_view({"hide_bank_questions": False, "generated_datasets": []})
    return {
        "backup_dir": str(backup_dir.relative_to(MANUALS_ROOT)),
        "manifest_backup": str(manifest_backup.relative_to(MANUALS_ROOT)),
        "moved": moved,
        "skipped": skipped,
        "total_moved": len(moved),
    }


def _as_positive_int(value: object, default: int, *, minimum: int = 1, maximum: int = 100000) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    return max(minimum, min(parsed, maximum))


def _as_nonnegative_int(value: object, default: int, *, maximum: int = 1000000) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    return max(0, min(parsed, maximum))


def _previous_question_dataset_paths(include_generated: bool = True) -> list[Path]:
    paths: list[Path] = []
    try:
        manifest = _read_json(TEST_REPORTS_DIR / "retrieval_accuracy_question_bank_manifest.json")
        for dataset in manifest.get("question_bank", {}).get("datasets") or []:
            rel = str(dataset.get("path") or "")
            if rel:
                paths.append(MANUALS_ROOT / rel)
    except (OSError, json.JSONDecodeError):
        pass
    if include_generated:
        paths.extend(sorted(TEST_REPORTS_DIR.glob("retrieval_eval_dataset_*.jsonl"), key=lambda path: path.stat().st_mtime))
    seen: set[Path] = set()
    deduped: list[Path] = []
    for path in paths:
        if path in seen or not path.exists():
            continue
        seen.add(path)
        deduped.append(path)
    return deduped


def _start_question_generation_job(payload: dict) -> dict:
    _load_question_matrix_jobs_if_needed()
    with MATRIX_JOBS_LOCK:
        active_job_id = next(
            (existing_id for existing_id, existing_job in MATRIX_JOBS.items() if existing_job.get("status") in {"queued", "running", "stopping"}),
            None,
        )
        if active_job_id:
            raise ValueError(f"Matrix job {active_job_id} is already running.")

    retrieval_task = str(payload.get("retrieval_task") or "single_step_retrieval")
    if retrieval_task not in {"single_step_retrieval", "multi_step_retrieval"}:
        raise ValueError("retrieval_task must be single_step_retrieval or multi_step_retrieval")
    case_family = str(payload.get("multi_step_case_family") or "all")
    if case_family not in {"all", "sibling_table_rows", "contextual_section", "warning_step", "cross_document"}:
        raise ValueError("Unsupported multi-step case family.")

    # Generation is scoped to one existing corpus.  The old Workbench path
    # omitted this field and silently fell back to DEFAULT_CORPUS_ID, which
    # could generate questions from a different product corpus than the one
    # selected by the user.
    raw_corpus_id = payload.get("corpus_id")
    if raw_corpus_id is None:
        raw_corpus_id = payload.get("existing_corpus_id")
    if raw_corpus_id is None:
        raw_corpus_id = DEFAULT_CORPUS_ID
    corpus_id = str(raw_corpus_id).strip()
    if not corpus_id:
        raise ValueError("corpus_id is required for question generation.")
    if len(corpus_id) > 200 or any(char in corpus_id for char in ",\r\n"):
        raise ValueError("Question generation requires exactly one valid corpus_id.")

    max_questions = _as_positive_int(payload.get("max_questions"), 20, maximum=10000)
    chunk_offset = _as_nonnegative_int(payload.get("chunk_offset"), 0)
    chunk_window = _as_nonnegative_int(payload.get("chunk_window"), 0)
    questions_per_window = _as_positive_int(payload.get("questions_per_window"), 1, maximum=20)
    num_ctx = _as_nonnegative_int(payload.get("num_ctx"), 4096, maximum=262144)
    per_query_timeout = _as_positive_int(payload.get("per_query_timeout_seconds"), 60, maximum=3600)
    question_generation_timeout = _as_positive_int(
        payload.get("question_generation_timeout_seconds"),
        DEFAULT_QUESTION_GENERATION_TIMEOUT_SECONDS,
        maximum=3600,
    )
    warmup_queries = _as_nonnegative_int(payload.get("warmup_queries"), 0, maximum=20)
    prompt_guidance = str(payload.get("prompt_guidance") or "").strip()[:4000]
    # Single-step generation normally uses the reviewed local LLM path, but
    # expose the deterministic source-backed generator as an explicit option
    # for corpora where the reviewer model is unavailable or malformed.  Keep
    # multi-step generation deterministic because it is built from validated
    # source relationships rather than a rewrite model.
    use_llm_generation = bool(payload.get("use_llm_generation", retrieval_task == "single_step_retrieval"))
    if retrieval_task != "single_step_retrieval":
        use_llm_generation = False
    resume_previous_questions = bool(payload.get("resume_previous_questions", True))
    clear_existing_generated = bool(payload.get("clear_existing_generated", False))
    if retrieval_task != "single_step_retrieval":
        resume_previous_questions = False
        prompt_guidance = ""
        num_ctx = 0

    if clear_existing_generated:
        _clear_question_matrix_generated_questions()

    previous_paths = _previous_question_dataset_paths(include_generated=resume_previous_questions) if resume_previous_questions else []
    job_id = f"matrix-generate-{uuid.uuid4().hex[:12]}"
    cmd = [
        sys.executable,
        str(MANUALS_ROOT / "scripts" / "benchmark" / "run_large_retrieval_eval.py"),
        "--existing-corpus-id",
        corpus_id,
        "--max-queries",
        str(max_questions),
        "--retrieval-task",
        retrieval_task,
        "--search-mode",
        "direct",
        "--response-mode",
        "retrieval_only",
        "--per-query-timeout-seconds",
        str(per_query_timeout),
        "--question-generation-timeout-seconds",
        str(question_generation_timeout),
        "--warmup-queries",
        str(warmup_queries),
        "--generation-chunk-offset",
        str(chunk_offset),
        "--generation-chunk-window",
        str(chunk_window),
        "--questions-per-window",
        str(questions_per_window),
        "--skip-evaluation",
    ]
    if retrieval_task == "multi_step_retrieval":
        cmd.extend(["--multi-step-case-family", case_family])
    if num_ctx:
        cmd.extend(["--question-generation-num-ctx", str(num_ctx)])
    if prompt_guidance:
        cmd.extend(["--question-generation-guidance", prompt_guidance])
    if not use_llm_generation:
        cmd.append("--disable-llm-query-generation")
    for path in previous_paths:
        cmd.extend(["--previous-questions-dataset", str(path)])

    job = {
        "id": job_id,
        "status": "queued",
        "mode": "generate_questions",
        "column": "questions",
        "response_mode": "retrieval_only",
        "use_model_judge": False,
        "generation": {
            "corpus_id": corpus_id,
            "retrieval_task": retrieval_task,
            "multi_step_case_family": case_family,
            "max_questions": max_questions,
            "chunk_offset": chunk_offset,
            "chunk_window": chunk_window,
            "questions_per_window": questions_per_window,
            "num_ctx": num_ctx,
            "question_generation_timeout_seconds": question_generation_timeout,
            "prompt_guidance": prompt_guidance,
            "use_llm_generation": use_llm_generation,
            "resume_previous_questions": resume_previous_questions,
            "previous_question_dataset_count": len(previous_paths),
            "clear_existing_generated": clear_existing_generated,
            "method": "llm_source_backed_reviewed" if use_llm_generation else "deterministic_source_backed",
            "evaluation_method": "model_judged_question_matrix" if use_llm_generation else "contract_scored_question_matrix",
        },
        "corpus_id": corpus_id,
        "started_at": None,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "completed_at": None,
        "dataset_count": 1,
        "completed_datasets": 0,
        "current_dataset": None,
        "current_case_id": None,
        "current_row_key": None,
        "current_question_number": None,
        "current_stage_key": "questions",
        "generation_outcome": None,
        "generation_stop_reason": None,
        "generation_target_questions": int(max_questions),
        "generation_accepted_questions": 0,
        "generation_failure_count": 0,
        "generation_consecutive_failures": 0,
        "returncode": None,
        "error": None,
        "cancel_requested": False,
        "live_cells": {},
        "live_results": {},
        "events": [],
        "generated_questions": [],
        "generated_question_count": 0,
        "event_log_path": str(_question_matrix_job_events_path(job_id).relative_to(MANUALS_ROOT)),
        "commands": [{"dataset": "generated_questions", "command": cmd}],
        "outputs": [],
    }
    with MATRIX_JOBS_LOCK:
        MATRIX_JOBS[job_id] = job
        _persist_question_matrix_jobs_locked()
    _record_question_matrix_job_event(job_id, "job_queued", mode="generate_questions", generation=job["generation"])
    thread = Thread(target=_run_question_generation_job, args=(job_id, cmd), daemon=True)
    thread.start()
    return _question_matrix_job_snapshot(job_id)


def _run_question_generation_job(job_id: str, cmd: list[str]) -> None:
    _update_question_matrix_job(job_id, status="running", started_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    _record_question_matrix_job_event(job_id, "job_started", response_mode="retrieval_only")
    output_lines: list[str] = []
    generated_dataset_path = ""
    try:
        process = subprocess.Popen(
            cmd,
            cwd=MANUALS_ROOT,
            env={
                **os.environ,
                "API_BASE": API_BASE,
                "LOCAL_ADMIN_TOKEN": UI_UPSTREAM_TOKEN,
                "LOCAL_END_USER_TOKEN": UI_UPSTREAM_TOKEN,
                "MANUALS_RAG_EVAL_QUESTION_TRACE": "1",
            },
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        with MATRIX_JOBS_LOCK:
            MATRIX_PROCESSES[job_id] = process
            MATRIX_JOBS[job_id]["pid"] = getattr(process, "pid", None)
            MATRIX_JOBS[job_id]["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            _persist_question_matrix_jobs_locked()
        _record_question_matrix_job_event(job_id, "subprocess_started", pid=getattr(process, "pid", None), command=cmd)
        assert process.stdout is not None
        for line in process.stdout:
            _raise_if_question_matrix_job_cancelled(job_id)
            output_lines.append(line)
            if len(output_lines) > 400:
                output_lines = output_lines[-400:]
            try:
                event_payload = json.loads(line)
            except json.JSONDecodeError:
                event_payload = {}
            if isinstance(event_payload, dict) and str(event_payload.get("event") or "").startswith("question_"):
                _record_question_matrix_job_event(
                    job_id,
                    str(event_payload.get("event")),
                    chunk_id=event_payload.get("chunk_id"),
                    source_filename=event_payload.get("source_filename"),
                    document_title=event_payload.get("document_title"),
                    chunk_title=event_payload.get("chunk_title"),
                    section_path=event_payload.get("section_path"),
                    page_from=event_payload.get("page_from"),
                    page_to=event_payload.get("page_to"),
                    manufacturer=event_payload.get("manufacturer"),
                    product_family=event_payload.get("product_family"),
                    product_model=event_payload.get("product_model"),
                    document_kind=event_payload.get("document_kind"),
                    snippet_chars=event_payload.get("snippet_chars"),
                    parent_context_chars=event_payload.get("parent_context_chars"),
                    context_window_chars=event_payload.get("context_window_chars"),
                    section_context_chars=event_payload.get("section_context_chars"),
                    question=event_payload.get("question"),
                    intent=event_payload.get("intent"),
                    approved=event_payload.get("approved"),
                    category=event_payload.get("category"),
                    feedback=event_payload.get("feedback"),
                    reason=event_payload.get("reason"),
                    answer_in_snippet=event_payload.get("answer_in_snippet"),
                    false_rejection_check=event_payload.get("false_rejection_check"),
                    error=event_payload.get("error"),
                    generated_count=event_payload.get("generated_count"),
                    accepted_count=event_payload.get("accepted_count"),
                    preview=event_payload.get("preview"),
                    fragment=event_payload.get("fragment"),
                    done=event_payload.get("done"),
                    num_ctx=event_payload.get("num_ctx"),
                )
                if event_payload.get("event") == "question_generation_outcome":
                    _update_question_matrix_job(
                        job_id,
                        generation_outcome=event_payload.get("generation_outcome"),
                        generation_stop_reason=event_payload.get("generation_stop_reason"),
                        generation_target_questions=event_payload.get("generation_target_questions"),
                        generation_accepted_questions=event_payload.get("generation_accepted_questions"),
                        generation_failure_count=event_payload.get("generation_failure_count"),
                        generation_consecutive_failures=event_payload.get("generation_consecutive_failures"),
                    )
                if event_payload.get("event") == "question_generation_accepted" and event_payload.get("question"):
                    accepted_question = {
                        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "question": event_payload.get("question"),
                        "chunk_id": event_payload.get("chunk_id"),
                        "source_filename": event_payload.get("source_filename"),
                        "document_title": event_payload.get("document_title"),
                        "chunk_title": event_payload.get("chunk_title"),
                        "section_path": event_payload.get("section_path"),
                        "page_from": event_payload.get("page_from"),
                        "page_to": event_payload.get("page_to"),
                        "manufacturer": event_payload.get("manufacturer"),
                        "product_family": event_payload.get("product_family"),
                        "product_model": event_payload.get("product_model"),
                        "document_kind": event_payload.get("document_kind"),
                        "intent": event_payload.get("intent"),
                        "review_status": "accepted",
                        "review_label": "ACCEPT",
                        "review_detail": "accepted by generation reviewer",
                    }
                    with MATRIX_JOBS_LOCK:
                        if job_id in MATRIX_JOBS:
                            generated_questions = list(MATRIX_JOBS[job_id].get("generated_questions") or [])
                            generated_questions.append(accepted_question)
                            generated_questions = generated_questions[-500:]
                            MATRIX_JOBS[job_id]["generated_questions"] = generated_questions
                            MATRIX_JOBS[job_id]["generated_question_count"] = len(generated_questions)
                            MATRIX_JOBS[job_id]["updated_at"] = accepted_question["timestamp"]
                            _persist_question_matrix_jobs_locked()
            match = re.search(r'"case_id"\s*:\s*"([^"]+)"', line)
            if match:
                current_case_id = match.group(1)
                _update_question_matrix_job(job_id, current_case_id=current_case_id)
                _record_question_matrix_job_event(job_id, "generated_case_scored", case_id=current_case_id)
            dataset_match = re.search(r'"dataset_path"\s*:\s*"([^"]+)"', line)
            if dataset_match:
                generated_dataset_path = dataset_match.group(1)
                dataset_file = MANUALS_ROOT / generated_dataset_path
                question_count = None
                if dataset_file.exists():
                    try:
                        question_count = len(_read_jsonl(dataset_file))
                    except (OSError, json.JSONDecodeError):
                        question_count = None
                _add_generated_question_dataset_to_view(generated_dataset_path, question_count)
                _update_question_matrix_job(job_id, current_dataset=generated_dataset_path)
                _record_question_matrix_job_event(job_id, "dataset_written", dataset=generated_dataset_path)
        returncode = process.wait(timeout=MATRIX_JOB_TIMEOUT_SECONDS)
        with MATRIX_JOBS_LOCK:
            MATRIX_PROCESSES.pop(job_id, None)
            if job_id in MATRIX_JOBS:
                MATRIX_JOBS[job_id]["pid"] = None
                _persist_question_matrix_jobs_locked()
        _raise_if_question_matrix_job_cancelled(job_id)
        stdout_tail = "".join(output_lines)[-8000:]
        output = {
            "dataset": generated_dataset_path or "generated_questions",
            "returncode": returncode,
            "stdout_tail": stdout_tail,
            "stderr_tail": "",
        }
        if returncode != 0:
            raise RuntimeError(f"Question generation failed with exit code {returncode}")
        _update_question_matrix_job(
            job_id,
            status="completed",
            outputs=[output],
            completed_datasets=1,
            returncode=returncode,
            current_dataset=generated_dataset_path or None,
            completed_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        _record_question_matrix_job_event(job_id, "job_completed", dataset=generated_dataset_path)
    except MatrixJobCancelled as error:
        with MATRIX_JOBS_LOCK:
            MATRIX_PROCESSES.pop(job_id, None)
        _update_question_matrix_job(
            job_id,
            status="cancelled",
            error=str(error),
            completed_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        _record_question_matrix_job_event(job_id, "job_cancelled", error=str(error))
    except Exception as error:
        with MATRIX_JOBS_LOCK:
            MATRIX_PROCESSES.pop(job_id, None)
        _update_question_matrix_job(
            job_id,
            status="failed",
            outputs=[{"dataset": generated_dataset_path or "generated_questions", "returncode": 1, "stdout_tail": "".join(output_lines)[-8000:], "stderr_tail": ""}],
            error=f"{error.__class__.__name__}: {error}",
            completed_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        _record_question_matrix_job_event(job_id, "job_failed", error=f"{error.__class__.__name__}: {error}")


def _pipeline_component_suite_datasets(payload: dict) -> tuple[str, list[dict]]:
    requested_corpus_id = payload.get("corpus_id")
    corpus_id = str(requested_corpus_id or DEFAULT_CORPUS_ID).strip()
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,120}", corpus_id):
        raise ValueError("invalid corpus_id")
    requested_dataset_path = payload.get("dataset_path")
    if requested_dataset_path is not None:
        dataset_path = (MANUALS_ROOT / str(requested_dataset_path)).resolve()
        if not dataset_path.is_relative_to(MANUALS_ROOT) or not dataset_path.is_file():
            raise ValueError("dataset_path must be an existing file inside the repository.")
        try:
            dataset_count = len(_read_jsonl(dataset_path))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"dataset_path is not valid JSONL: {error}") from error
        datasets = [{
            "path": str(dataset_path.relative_to(MANUALS_ROOT)),
            "total_questions": dataset_count,
            "corpus_id": corpus_id,
        }]
    else:
        manifest = _read_json(TEST_REPORTS_DIR / "retrieval_accuracy_question_bank_manifest.json")
        _, datasets = _visible_question_matrix_datasets(manifest.get("question_bank") or {})
        if requested_corpus_id is not None:
            datasets = [dataset for dataset in datasets if _dataset_matches_corpus(dataset, corpus_id)]
    if not datasets:
        raise ValueError(f"No visible question-bank datasets were found for corpus {corpus_id}.")
    return corpus_id, datasets


def _start_pipeline_component_suite_job(payload: dict) -> dict:
    _load_pipeline_component_suite_jobs_if_needed()
    corpus_id, datasets = _pipeline_component_suite_datasets(payload)
    question_offset = payload.get("question_offset", 0)
    if isinstance(question_offset, bool) or not isinstance(question_offset, int) or question_offset < 0:
        raise ValueError("question_offset must be a non-negative integer")
    total_questions = sum(max(0, int(dataset.get("total_questions") or 0)) for dataset in datasets)
    job_id = f"pipeline-suite-{uuid.uuid4().hex[:12]}"
    job = {
        "id": job_id,
        "status": "queued",
        "workflow": "pipeline_component_suite",
        "mode": "component_suite",
        "corpus_id": corpus_id,
        "response_mode": "answer_with_citations",
        "evaluation_engine": "debug_pipeline",
        "agent_controller": False,
        "stop_on_answer_failure": False,
        "case_concurrency": PIPELINE_COMPONENT_CASE_CONCURRENCY,
        "question_offset": question_offset,
        "started_at": None,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "completed_at": None,
        "dataset_count": len(datasets),
        "current_dataset": None,
        "current_case_id": None,
        "current_row_key": None,
        "current_question_number": None,
        "current_stage_key": "query_classify",
        "completed_datasets": 0,
        "total_questions": total_questions,
        "completed_questions": 0,
        "returncode": None,
        "error": None,
        "cancel_requested": False,
        "live_cells": {},
        "live_results": {},
        "events": [],
        "commands": [],
        "outputs": [],
        "datasets": datasets,
    }
    with PIPELINE_COMPONENT_SUITE_JOBS_LOCK:
        active_job_id = next(
            (
                existing_id
                for existing_id, existing_job in PIPELINE_COMPONENT_SUITE_JOBS.items()
                if existing_job.get("status") in ACTIVE_RUN_STATUSES
            ),
            None,
        )
        if active_job_id:
            raise ValueError(f"Pipeline component suite job {active_job_id} is already running.")
        PIPELINE_COMPONENT_SUITE_JOBS[job_id] = job
        _persist_pipeline_component_suite_jobs_locked()
    _record_pipeline_component_suite_event(
        job_id,
        "job_queued",
        corpus_id=corpus_id,
        dataset_count=len(datasets),
        total_questions=total_questions,
        evaluation_engine="debug_pipeline",
        agent_controller=False,
    )
    thread = Thread(target=_run_pipeline_component_suite_job, args=(job_id, datasets), daemon=True)
    with PIPELINE_COMPONENT_SUITE_JOBS_LOCK:
        PIPELINE_COMPONENT_SUITE_THREADS[job_id] = thread
    thread.start()
    return _pipeline_component_suite_job_snapshot(job_id)


def _run_pipeline_component_suite_job(job_id: str, datasets: list[dict]) -> None:
    job = _pipeline_component_suite_job_snapshot(job_id)
    _update_pipeline_component_suite_job(
        job_id,
        status="running",
        started_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    _record_pipeline_component_suite_event(
        job_id,
        "job_started",
        evaluation_engine=job.get("evaluation_engine"),
        agent_controller=False,
    )
    try:
        for index, dataset in enumerate(datasets, start=1):
            _raise_if_question_matrix_job_cancelled(job_id)
            dataset_rel = str(dataset.get("path") or "")
            dataset_path = MANUALS_ROOT / dataset_rel
            if not dataset_path.exists():
                raise FileNotFoundError(f"Question-bank dataset not found: {dataset_rel}")
            dataset_cases = _read_jsonl(dataset_path)
            case_numbers = _case_number_map(dataset_cases)
            _record_pipeline_component_suite_event(
                job_id,
                "dataset_started",
                dataset=dataset_rel,
                dataset_index=index,
                question_count=len(dataset_cases),
            )
            _run_answer_matrix_dataset(job_id, dataset_rel, dataset_path, case_numbers, index)
            completed_questions = sum(
                len(_read_jsonl(MANUALS_ROOT / str(previous.get("path") or "")))
                for previous in datasets[:index]
            )
            _update_pipeline_component_suite_job(
                job_id,
                completed_questions=completed_questions,
                completed_datasets=index,
            )
        _update_pipeline_component_suite_job(
            job_id,
            status="completed",
            current_dataset=None,
            current_case_id=None,
            current_row_key=None,
            current_question_number=None,
            completed_questions=sum(
                len(_read_jsonl(MANUALS_ROOT / str(dataset.get("path") or "")))
                for dataset in datasets
            ),
            completed_datasets=len(datasets),
            completed_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            returncode=0,
        )
        _record_pipeline_component_suite_event(job_id, "job_completed")
    except MatrixJobCancelled as error:
        _update_pipeline_component_suite_job(
            job_id,
            status="cancelled",
            error=str(error),
            completed_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        _record_pipeline_component_suite_event(job_id, "job_cancelled", error=str(error))
    except Exception as error:
        _update_pipeline_component_suite_job(
            job_id,
            status="failed",
            error=f"{error.__class__.__name__}: {error}",
            current_row_key=None,
            completed_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            returncode=1,
        )
        _record_pipeline_component_suite_event(job_id, "job_failed", error=f"{error.__class__.__name__}: {error}")
    finally:
        with PIPELINE_COMPONENT_SUITE_JOBS_LOCK:
            PIPELINE_COMPONENT_SUITE_THREADS.pop(job_id, None)


def _stop_pipeline_component_suite_job(job_id: str) -> dict:
    _load_pipeline_component_suite_jobs_if_needed()
    with PIPELINE_COMPONENT_SUITE_JOBS_LOCK:
        if job_id not in PIPELINE_COMPONENT_SUITE_JOBS:
            raise KeyError(job_id)
        job = PIPELINE_COMPONENT_SUITE_JOBS[job_id]
        if job.get("status") not in ACTIVE_RUN_STATUSES:
            raise ValueError(f"Job {job_id} is not running.")
        job["status"] = "stopping"
        job["cancel_requested"] = True
        job["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _persist_pipeline_component_suite_jobs_locked()
    _record_pipeline_component_suite_event(job_id, "stop_requested")
    return _pipeline_component_suite_job_snapshot(job_id)


def _start_question_matrix_job(payload: dict) -> dict:
    _load_question_matrix_jobs_if_needed()
    mode = str(payload.get("mode") or "all_bank")
    column = str(payload.get("column") or "retrieval")
    requested_corpus_id = payload.get("corpus_id")
    requested_dataset_path = payload.get("dataset_path")
    corpus_id = str(payload.get("corpus_id") or DEFAULT_CORPUS_ID).strip()
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,120}", corpus_id):
        raise ValueError("invalid corpus_id")
    use_model_judge = bool(payload.get("use_model_judge"))
    stop_on_answer_failure = payload.get("stop_on_answer_failure", True)
    if not isinstance(stop_on_answer_failure, bool):
        raise ValueError("stop_on_answer_failure must be a boolean")
    question_offset = payload.get("question_offset", 0)
    if isinstance(question_offset, bool) or not isinstance(question_offset, int) or question_offset < 0:
        raise ValueError("question_offset must be a non-negative integer")
    if mode not in {"all_bank", "column"}:
        raise ValueError("mode must be all_bank or column")
    valid_columns = {
        "query_classify",
        "filters",
        "dense",
        "sparse",
        "special",
        "fuse",
        "rerank",
        "assemble",
        "metadata",
        "retrieval",
        "relevance",
        "summaries",
        "generation",
        "answer_docs",
        "citations",
        "terms",
        "answer",
    }
    if mode == "column" and column not in valid_columns:
        raise ValueError(f"Unsupported matrix column: {column}")

    if requested_dataset_path is not None:
        dataset_path = (MANUALS_ROOT / str(requested_dataset_path)).resolve()
        if not dataset_path.is_relative_to(MANUALS_ROOT) or not dataset_path.is_file():
            raise ValueError("dataset_path must be an existing file inside the repository.")
        try:
            dataset_count = len(_read_jsonl(dataset_path))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"dataset_path is not valid JSONL: {error}") from error
        datasets = [
            {
                "path": str(dataset_path.relative_to(MANUALS_ROOT)),
                "total_questions": dataset_count,
                "corpus_id": corpus_id,
            }
        ]
    else:
        manifest = _read_json(TEST_REPORTS_DIR / "retrieval_accuracy_question_bank_manifest.json")
        _, datasets = _visible_question_matrix_datasets(manifest.get("question_bank") or {})
        # Existing non-UI callers historically ran the complete visible bank. The
        # top-level UI selector always supplies corpus_id, so only scoped requests
        # apply the hard corpus filter; preserve the legacy API contract otherwise.
        if requested_corpus_id is not None:
            datasets = [dataset for dataset in datasets if _dataset_matches_corpus(dataset, corpus_id)]
    if not datasets:
        raise ValueError(f"No visible question-bank datasets were found for corpus {corpus_id}.")

    total_questions = 0
    for dataset in datasets:
        count = int(dataset.get("total_questions") or 0)
        if not count:
            dataset_path = MANUALS_ROOT / str(dataset.get("path") or "")
            if dataset_path.exists():
                try:
                    count = len(_read_jsonl(dataset_path))
                except (OSError, json.JSONDecodeError):
                    count = 0
        total_questions += max(0, count)

    job_id = f"matrix-{uuid.uuid4().hex[:12]}"
    response_mode = "answer_with_citations" if mode == "all_bank" or column in ANSWER_STAGE_KEYS else "retrieval_only"
    evaluation_engine = str(payload.get("evaluation_engine") or ("react_controller" if mode == "all_bank" and response_mode == "answer_with_citations" else "debug_pipeline"))
    if evaluation_engine not in {"react_controller", "debug_pipeline"}:
        raise ValueError("evaluation_engine must be react_controller or debug_pipeline")
    job = {
        "id": job_id,
        "status": "queued",
        "mode": mode,
        "column": column if mode == "column" else "all",
        "corpus_id": corpus_id,
        "response_mode": response_mode,
        "evaluation_engine": evaluation_engine,
        "use_model_judge": use_model_judge and response_mode == "answer_with_citations",
        "stop_on_answer_failure": stop_on_answer_failure and response_mode == "answer_with_citations",
        "question_offset": question_offset,
        "started_at": None,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "completed_at": None,
        "dataset_count": len(datasets),
        "current_dataset": None,
        "current_case_id": None,
        "current_row_key": None,
        "current_question_number": None,
        "current_stage_key": "answer" if response_mode == "answer_with_citations" else "retrieval",
        "completed_datasets": 0,
        "total_questions": total_questions,
        "completed_questions": 0,
        "returncode": None,
        "error": None,
        "cancel_requested": False,
        "live_cells": {},
        "live_results": {},
        "events": [],
        "event_log_path": str(_question_matrix_job_events_path(job_id).relative_to(MANUALS_ROOT)),
        "commands": [],
        "outputs": [],
    }
    with MATRIX_JOBS_LOCK:
        active_job_id = next(
            (existing_id for existing_id, existing_job in MATRIX_JOBS.items() if existing_job.get("status") in {"queued", "running", "stopping"}),
            None,
        )
        if active_job_id:
            raise ValueError(f"Matrix job {active_job_id} is already running.")
        MATRIX_JOBS[job_id] = job
        _persist_question_matrix_jobs_locked()
    _record_question_matrix_job_event(
        job_id,
        "job_queued",
        mode=mode,
        column=job["column"],
        response_mode=response_mode,
        corpus_id=corpus_id,
        dataset_count=len(datasets),
        stop_on_answer_failure=job["stop_on_answer_failure"],
        evaluation_engine=evaluation_engine,
    )
    thread = Thread(target=_run_question_matrix_job, args=(job_id, datasets), daemon=True)
    with MATRIX_JOBS_LOCK:
        MATRIX_THREADS[job_id] = thread
    thread.start()
    return _question_matrix_job_snapshot(job_id)


def _run_question_matrix_job(job_id: str, datasets: list[dict]) -> None:
    job = _question_matrix_job_snapshot(job_id)
    total_questions = int(job.get("total_questions") or 0)
    _update_question_matrix_job(job_id, status="running", started_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    _record_question_matrix_job_event(
        job_id,
        "job_started",
        response_mode=job.get("response_mode"),
        stop_on_answer_failure=job.get("stop_on_answer_failure"),
    )
    try:
        for index, dataset in enumerate(datasets, start=1):
            _raise_if_question_matrix_job_cancelled(job_id)
            prior_job = _question_matrix_job_snapshot(job_id)
            if index <= int(prior_job.get("completed_datasets") or 0):
                continue
            dataset_rel = str(dataset.get("path") or "")
            dataset_path = MANUALS_ROOT / dataset_rel
            if not dataset_path.exists():
                raise FileNotFoundError(f"Question-bank dataset not found: {dataset_rel}")
            dataset_cases = _read_jsonl(dataset_path)
            case_numbers = _case_number_map(dataset_cases)
            completed_before_dataset = sum(
                len(_read_jsonl(MANUALS_ROOT / str(previous.get("path") or "")))
                for previous in datasets[: index - 1]
            )
            _record_question_matrix_job_event(job_id, "dataset_started", dataset=dataset_rel, dataset_index=index, question_count=len(dataset_cases))
            if job["response_mode"] == "answer_with_citations":
                _run_answer_matrix_dataset(job_id, dataset_rel, dataset_path, case_numbers, index)
                continue
            cmd = [
                sys.executable,
                str(MANUALS_ROOT / "scripts" / "benchmark" / "run_large_retrieval_eval.py"),
                "--existing-corpus-id",
                str(job.get("corpus_id") or DEFAULT_CORPUS_ID),
                "--dataset-path",
                str(dataset_path),
                "--max-queries",
                str(max(1, int(dataset.get("total_questions") or 100000))),
                "--search-mode",
                "http",
                "--response-mode",
                str(job["response_mode"]),
                "--per-query-timeout-seconds",
                "180",
                "--warmup-queries",
                "0",
            ]
            if job.get("use_model_judge"):
                cmd.append("--use-llm-answer-judge")
            command_record = {"dataset": dataset_rel, "command": cmd}
            _update_question_matrix_job(
                job_id,
                current_dataset=dataset_rel,
                current_case_id=None,
                current_question_number=None,
                current_stage_key=str(job["column"]) if job["mode"] == "column" else str(job["current_stage_key"]),
                commands=[*(_question_matrix_job_snapshot(job_id).get("commands") or []), command_record],
            )
            process = subprocess.Popen(
                cmd,
                cwd=MANUALS_ROOT,
                env={
                    **os.environ,
                    "API_BASE": API_BASE,
                    "LOCAL_ADMIN_TOKEN": UI_UPSTREAM_TOKEN,
                    "LOCAL_END_USER_TOKEN": UI_UPSTREAM_TOKEN,
                },
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            with MATRIX_JOBS_LOCK:
                MATRIX_PROCESSES[job_id] = process
                MATRIX_JOBS[job_id]["pid"] = getattr(process, "pid", None)
                MATRIX_JOBS[job_id]["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                _persist_question_matrix_jobs_locked()
            _record_question_matrix_job_event(job_id, "subprocess_started", dataset=dataset_rel, pid=getattr(process, "pid", None), command=cmd)
            output_lines: list[str] = []
            observed_case_counts: dict[str, int] = {}
            assert process.stdout is not None
            for line in process.stdout:
                _raise_if_question_matrix_job_cancelled(job_id)
                output_lines.append(line)
                if len(output_lines) > 400:
                    output_lines = output_lines[-400:]
                match = re.search(r'"case_id"\s*:\s*"([^"]+)"', line)
                if match:
                    current_case_id = match.group(1)
                    occurrence = observed_case_counts.get(current_case_id, 0)
                    observed_case_counts[current_case_id] = occurrence + 1
                    question_number = _case_number_for_occurrence(case_numbers, current_case_id, occurrence)
                    progress_row_key = _matrix_row_key(dataset_rel, current_case_id, occurrence)
                    _update_question_matrix_job(
                        job_id,
                        current_case_id=current_case_id,
                        current_row_key=progress_row_key,
                        current_question_number=question_number,
                        completed_questions=min(
                            total_questions,
                            completed_before_dataset + sum(observed_case_counts.values()),
                        ),
                    )
                    _update_question_matrix_live_cell(
                        job_id,
                        progress_row_key,
                        "retrieval",
                        "running",
                        f"question {question_number or '?'} is being evaluated",
                        "RUNNING",
                    )
                    _record_question_matrix_job_event(job_id, "case_progress", dataset=dataset_rel, case_id=current_case_id, question_number=question_number)
            returncode = process.wait(timeout=MATRIX_JOB_TIMEOUT_SECONDS)
            with MATRIX_JOBS_LOCK:
                MATRIX_PROCESSES.pop(job_id, None)
                if job_id in MATRIX_JOBS:
                    MATRIX_JOBS[job_id]["pid"] = None
                    _persist_question_matrix_jobs_locked()
            _raise_if_question_matrix_job_cancelled(job_id)
            stdout_tail = "".join(output_lines)[-8000:]
            output = {
                "dataset": dataset_rel,
                "returncode": returncode,
                "stdout_tail": stdout_tail,
                "stderr_tail": "",
            }
            _update_question_matrix_job(
                job_id,
                outputs=[*(_question_matrix_job_snapshot(job_id).get("outputs") or []), output],
                completed_datasets=index,
                completed_questions=min(total_questions, completed_before_dataset + len(dataset_cases)),
                returncode=returncode,
            )
            _record_question_matrix_job_event(job_id, "dataset_completed", dataset=dataset_rel, dataset_index=index, returncode=returncode)
            if returncode != 0:
                raise RuntimeError(f"Benchmark failed for {dataset_rel} with exit code {returncode}")
        _update_question_matrix_job(
            job_id,
            status="completed",
            current_dataset=None,
            current_case_id=None,
            current_row_key=None,
            current_question_number=None,
            completed_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        _record_question_matrix_job_event(job_id, "job_completed")
    except MatrixJobCancelled as error:
        with MATRIX_JOBS_LOCK:
            MATRIX_PROCESSES.pop(job_id, None)
        _update_question_matrix_job(
            job_id,
            status="cancelled",
            error=str(error),
            current_dataset=None,
            current_case_id=None,
            current_row_key=None,
            current_question_number=None,
            completed_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        _record_question_matrix_job_event(job_id, "job_cancelled", error=str(error))
    except MatrixAnswerFailure as error:
        with MATRIX_JOBS_LOCK:
            MATRIX_PROCESSES.pop(job_id, None)
        _update_question_matrix_job(
            job_id,
            status="failed",
            error=str(error),
            completed_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        _record_question_matrix_job_event(job_id, "job_stopped_on_answer_failure", error=str(error))
    except Exception as error:
        with MATRIX_JOBS_LOCK:
            MATRIX_PROCESSES.pop(job_id, None)
        _update_question_matrix_job(
            job_id,
            status="failed",
            error=f"{error.__class__.__name__}: {error}",
            current_row_key=None,
            completed_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        _record_question_matrix_job_event(job_id, "job_failed", error=f"{error.__class__.__name__}: {error}")
    finally:
        with MATRIX_JOBS_LOCK:
            MATRIX_THREADS.pop(job_id, None)


def _validate_completed_question_matrix_artifact(
    results: list[dict],
    expected_cases: list[dict],
    dataset_rel: str,
) -> None:
    """Fail closed if a run would claim completion with an incomplete artifact."""
    if len(results) != len(expected_cases):
        raise RuntimeError(
            f"artifact completeness check failed for {dataset_rel}: "
            f"{len(results)} results for {len(expected_cases)} questions"
        )
    for index, (record, expected_case) in enumerate(zip(results, expected_cases), start=1):
        if not isinstance(record, dict) or not isinstance(record.get("case"), dict):
            raise RuntimeError(f"artifact completeness check failed for {dataset_rel}: question {index} has no case record")
        actual_case = record["case"]
        if _case_key(actual_case) != _case_key(expected_case) or actual_case.get("query") != expected_case.get("query"):
            raise RuntimeError(f"artifact completeness check failed for {dataset_rel}: question {index} is out of order or mismatched")


def _process_answer_matrix_case(
    job_id: str,
    dataset_rel: str,
    case: dict,
    *,
    full_index: int,
    occurrence: int,
    corpus_id: str,
    use_model_judge: bool,
) -> tuple[dict, dict | None]:
    """Evaluate one case without serializing independent cases behind it.

    Retrieval, relevance, evidence organization, and answer generation remain
    ordered within the case.  The caller may run separate cases concurrently;
    every live-state/event writer is already protected by its job lock.
    """
    from manuals_rag_evals.retrieval_eval import RetrievalEvalCase
    from manuals_rag_evals.retrieval_eval import score_answer_response
    from manuals_rag_evals.retrieval_eval import score_search_results

    case_id = _case_key(case)
    question_number = full_index + 1
    matrix_row_key = _matrix_row_key(dataset_rel, case_id, occurrence)
    eval_case = RetrievalEvalCase(**case)
    _record_question_matrix_job_event(
        job_id,
        "case_started",
        dataset=dataset_rel,
        case_id=case_id,
        question_number=question_number,
        query=case.get("query"),
    )
    _update_question_matrix_job(
        job_id,
        current_case_id=case_id,
        current_row_key=matrix_row_key,
        current_question_number=question_number,
        current_stage_key="query_classify",
    )
    debug_result, early_evaluation = _run_query_debug_stream(
        job_id,
        case_id,
        question_number,
        case["query"],
        eval_case=eval_case,
        matrix_row_key=matrix_row_key,
        corpus_id=corpus_id,
    )
    _raise_if_question_matrix_job_cancelled(job_id)
    top_results = _debug_top_results(debug_result)
    evaluation = early_evaluation or debug_result.get("matrix_retrieval_evaluation") or score_search_results(eval_case, top_results)
    answer: dict = {}
    answer_evaluation: dict = {}
    if evaluation.get("passed"):
        answer = dict(debug_result.get("answer") or {})
        for stage_key in ("answer_docs", "citations", "terms", "answer"):
            _update_question_matrix_job(job_id, current_stage_key=stage_key)
        answer_evaluation = score_answer_response(
            eval_case,
            answer,
            evaluation,
            _debug_answer_evidence_results(debug_result, top_results),
            use_llm_required_info_judge=use_model_judge,
        )
        _record_question_matrix_job_event(
            job_id,
            "answer_scored",
            dataset=dataset_rel,
            case_id=case_id,
            question_number=question_number,
            answer_passed=bool(answer_evaluation.get("passed")),
            failure_reasons=answer_evaluation.get("failure_reasons") or [],
            answer=answer,
            answer_evaluation=answer_evaluation,
        )
    else:
        _record_question_matrix_job_event(
            job_id,
            "answer_blocked",
            dataset=dataset_rel,
            case_id=case_id,
            question_number=question_number,
            failure_category=evaluation.get("failure_category"),
            failure_reasons=evaluation.get("failure_reasons") or [],
        )
    record = {
        "dataset": dataset_rel,
        "case": case,
        "evaluation": evaluation,
        "top_results": top_results[:5],
        "answer": answer,
        "answer_evaluation": answer_evaluation,
        "query_debug_result": debug_result,
    }
    _update_question_matrix_live_result(job_id, matrix_row_key, record)
    _replace_question_matrix_live_cells(job_id, matrix_row_key, _build_row_cells(record))
    _record_question_matrix_job_event(
        job_id,
        "case_completed",
        dataset=dataset_rel,
        case_id=case_id,
        question_number=question_number,
        retrieval_passed=bool(evaluation.get("passed")),
        answer_passed=bool(answer_evaluation.get("passed")) if answer_evaluation else None,
        query=case.get("query"),
        answer_preview=str(answer.get("answer") or "").strip()[:360] if answer else "",
        citation_count=len(answer.get("citations") or []) if isinstance(answer, dict) else 0,
        failure_reasons=(answer_evaluation or {}).get("failure_reasons") or evaluation.get("failure_reasons") or [],
    )
    retrieval_failed = not evaluation.get("passed")
    answer_failed = bool(answer_evaluation and not answer_evaluation.get("passed"))
    failure: dict | None = None
    if retrieval_failed or answer_failed:
        failure = {
            "case_id": case_id,
            "question_number": question_number,
            "query": case.get("query"),
            "failure_reasons": (
                (answer_evaluation or {}).get("failure_reasons")
                or evaluation.get("failure_reasons")
                or [evaluation.get("failure_category") or "retrieval_failed_before_answer"]
            ),
        }
    return record, failure


def _run_answer_matrix_dataset(
    job_id: str,
    dataset_rel: str,
    dataset_path: Path,
    case_numbers: dict[str, int | list[int]],
    dataset_index: int,
) -> None:
    job = _question_matrix_job_snapshot(job_id)
    all_cases = _read_jsonl(dataset_path)
    base_question_offset = min(int(job.get("question_offset") or 0), len(all_cases))
    resume_count = 0
    stored_results_path = str(job.get("results_path") or "").strip()
    stored_results_dataset = str(job.get("results_dataset") or "").strip()
    results_path: Path | None = None
    manifest_path: Path | None = None
    if stored_results_path and stored_results_dataset == dataset_rel:
        candidate_results_path = Path(stored_results_path)
        if not candidate_results_path.is_absolute():
            candidate_results_path = MANUALS_ROOT / candidate_results_path
        if candidate_results_path.is_file():
            results_path = candidate_results_path
            stored_manifest_path = str(job.get("manifest_path") or "").strip()
            if stored_manifest_path:
                candidate_manifest_path = Path(stored_manifest_path)
                if not candidate_manifest_path.is_absolute():
                    candidate_manifest_path = MANUALS_ROOT / candidate_manifest_path
                manifest_path = candidate_manifest_path
    if results_path is None:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        results_path = TEST_REPORTS_DIR / f"retrieval_eval_results_{timestamp}_{uuid.uuid4().hex[:6]}.jsonl"
        manifest_path = TEST_REPORTS_DIR / f"retrieval_eval_manifest_{timestamp}_{uuid.uuid4().hex[:6]}.json"
    assert manifest_path is not None
    results: list[dict] = []
    if results_path.exists():
        try:
            with results_path.open("r", encoding="utf-8") as existing_handle:
                for line in existing_handle:
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(record, dict):
                        results.append(record)
        except OSError:
            results = []
        resume_count = min(len(results), max(0, len(all_cases) - base_question_offset))
        results = results[:resume_count]
    else:
        resume_count = 0
    if results:
        _update_question_matrix_job(job_id, completed_questions=resume_count)
    resume_existing_results = bool(results)
    question_offset = min(base_question_offset + resume_count, len(all_cases))
    cases = all_cases[question_offset:]
    case_occurrences: list[int] = []
    occurrence_counts: dict[str, int] = {}
    for all_case in all_cases:
        all_case_id = _case_key(all_case)
        occurrence = occurrence_counts.get(all_case_id, 0)
        case_occurrences.append(occurrence)
        occurrence_counts[all_case_id] = occurrence + 1
    def write_manifest(*, status: str, completed: bool, failure: dict | None = None) -> None:
        manifest = {
            "corpus_id": str(job.get("corpus_id") or DEFAULT_CORPUS_ID),
            "input_dataset_path": str(dataset_path),
            "search_mode": "http_debug_stream",
            "response_mode": "answer_with_citations",
            "use_llm_answer_judge": bool(job.get("use_model_judge")),
            "stop_on_answer_failure": bool(job.get("stop_on_answer_failure")),
            "question_offset": base_question_offset,
            "status": status,
            "completed": completed,
            "processed_questions": base_question_offset + len(results),
            "total_questions": len(all_cases),
            "results_path": str(results_path),
        }
        if failure:
            manifest["failure"] = failure
        manifest_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")

    _update_question_matrix_job(
        job_id,
        current_dataset=dataset_rel,
        current_case_id=None,
        current_row_key=None,
        current_question_number=question_offset + 1 if cases else None,
        current_stage_key="query_classify",
        results_path=str(results_path.relative_to(MANUALS_ROOT)),
        manifest_path=str(manifest_path.relative_to(MANUALS_ROOT)),
        results_dataset=dataset_rel,
    )
    case_concurrency = max(1, min(int(job.get("case_concurrency") or 1), 4))
    corpus_id = str(job.get("corpus_id") or DEFAULT_CORPUS_ID)
    use_model_judge = bool(job.get("use_model_judge"))
    stop_on_answer_failure = bool(job.get("stop_on_answer_failure"))

    def persist_record(handle: Any, record: dict) -> None:
        results.append(record)
        handle.write(json.dumps(record, default=str) + "\n")
        handle.flush()
        _update_question_matrix_job(job_id, completed_questions=len(results))

    with results_path.open("a" if resume_existing_results else "w", encoding="utf-8") as handle:
        for batch_start in range(0, len(cases), case_concurrency):
            _raise_if_question_matrix_job_cancelled(job_id)
            batch = cases[batch_start:batch_start + case_concurrency]
            futures = []
            with ThreadPoolExecutor(max_workers=len(batch), thread_name_prefix="pipeline-case") as executor:
                for local_offset, case in enumerate(batch):
                    full_index = question_offset + batch_start + local_offset
                    futures.append(
                        executor.submit(
                            _process_answer_matrix_case,
                            job_id,
                            dataset_rel,
                            case,
                            full_index=full_index,
                            occurrence=case_occurrences[full_index],
                            corpus_id=corpus_id,
                            use_model_judge=use_model_judge,
                        )
                    )
                for future in futures:
                    _raise_if_question_matrix_job_cancelled(job_id)
                    record, failure = future.result()
                    persist_record(handle, record)
                    if stop_on_answer_failure and failure:
                        write_manifest(status="stopped_on_answer_failure", completed=False, failure=failure)
                        output = {
                            "dataset": dataset_rel,
                            "returncode": 1,
                            "stdout_tail": json.dumps(
                                {
                                    "results": len(results),
                                    "results_path": str(results_path),
                                    "manifest_path": str(manifest_path),
                                    "stopped_on_answer_failure": failure,
                                }
                            ),
                            "stderr_tail": "",
                            "partial": True,
                        }
                        _update_question_matrix_job(
                            job_id,
                            outputs=[*(_question_matrix_job_snapshot(job_id).get("outputs") or []), output],
                            returncode=1,
                        )
                        _record_question_matrix_job_event(
                            job_id,
                            "answer_failure_stop",
                            dataset=dataset_rel,
                            results_path=str(results_path),
                            manifest_path=str(manifest_path),
                            **failure,
                        )
                        reason_text = ", ".join(failure["failure_reasons"]) or "answer evaluation failed"
                        raise MatrixAnswerFailure(
                            f"Stopped on answer failure at question {failure['question_number']} "
                            f"({failure['case_id']}): {reason_text}"
                        )
    try:
        _validate_completed_question_matrix_artifact(results, all_cases, dataset_rel)
    except RuntimeError as error:
        failure = {
            "dataset": dataset_rel,
            "failure_reasons": ["artifact_incomplete"],
            "detail": str(error),
        }
        write_manifest(status="artifact_integrity_failed", completed=False, failure=failure)
        _record_question_matrix_job_event(
            job_id,
            "artifact_integrity_failed",
            dataset=dataset_rel,
            results_path=str(results_path),
            manifest_path=str(manifest_path),
            **failure,
        )
        raise
    write_manifest(status="completed", completed=True)
    _update_question_matrix_job(
        job_id,
        outputs=[
            *(_question_matrix_job_snapshot(job_id).get("outputs") or []),
            {"dataset": dataset_rel, "returncode": 0, "stdout_tail": json.dumps({"results": len(results), "results_path": str(results_path)}), "stderr_tail": ""},
        ],
        completed_datasets=dataset_index,
        returncode=0,
    )
    _record_question_matrix_job_event(job_id, "dataset_completed", dataset=dataset_rel, dataset_index=dataset_index, returncode=0, results_path=str(results_path))


class _NonRetryableDebugStreamError(RuntimeError):
    """A debug stream failure that came from the upstream run itself."""


def _run_query_debug_stream(
    job_id: str,
    case_id: str,
    question_number: int | None,
    query: str,
    *,
    eval_case: object,
    matrix_row_key: str | None = None,
    corpus_id: str | None = None,
) -> tuple[dict, dict | None]:
    """Run a debug query, replaying only transient stream failures once."""
    max_attempts = max(1, int(DEBUG_STREAM_MAX_ATTEMPTS))
    last_error: BaseException | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return _run_query_debug_stream_once(
                job_id,
                case_id,
                question_number,
                query,
                eval_case=eval_case,
                matrix_row_key=matrix_row_key,
                corpus_id=corpus_id,
                attempt=attempt,
            )
        except MatrixJobCancelled:
            raise
        except _NonRetryableDebugStreamError:
            raise
        except PROXY_RETRYABLE_ERRORS as error:
            last_error = error
        except RuntimeError as error:
            if str(error) not in DEBUG_STREAM_INCOMPLETE_ERRORS:
                raise
            last_error = error

        if attempt >= max_attempts:
            if last_error is not None:
                if str(last_error) not in DEBUG_STREAM_INCOMPLETE_ERRORS:
                    _record_question_matrix_job_event(
                        job_id,
                        "query_stream_incomplete",
                        case_id=case_id,
                        question_number=question_number,
                        attempt=attempt,
                        error=str(last_error)[:500],
                        completed_steps=[],
                    )
                raise last_error
            raise RuntimeError("debug query stream failed without a recorded error")

        next_attempt = attempt + 1
        _record_question_matrix_job_event(
            job_id,
            "query_stream_retry",
            case_id=case_id,
            question_number=question_number,
            attempt=next_attempt,
            previous_attempt=attempt,
            max_attempts=max_attempts,
            reason=str(last_error or "transient debug stream failure")[:500],
        )
        _update_question_matrix_job(
            job_id,
            current_case_id=case_id,
            current_question_number=question_number,
            current_stage_key="query_classify",
            current_stream_attempt=next_attempt,
        )

    raise RuntimeError("debug query stream retry loop ended unexpectedly")


def _run_query_debug_stream_once(
    job_id: str,
    case_id: str,
    question_number: int | None,
    query: str,
    *,
    eval_case: object,
    matrix_row_key: str | None = None,
    corpus_id: str | None = None,
    attempt: int = 1,
) -> tuple[dict, dict | None]:
    job = _question_matrix_job_snapshot(job_id)
    if str(job.get("evaluation_engine") or "") == "react_controller":
        return _run_react_controller_stream(
            job_id,
            case_id,
            question_number,
            query,
            eval_case=eval_case,
            matrix_row_key=matrix_row_key,
            corpus_id=corpus_id,
        )
    from manuals_rag_evals.retrieval_eval import score_search_results

    eval_case_dict = eval_case.to_dict() if hasattr(eval_case, "to_dict") else dict(getattr(eval_case, "__dict__", {}))
    scoped_corpus_id = str(corpus_id or DEFAULT_CORPUS_ID).strip() or DEFAULT_CORPUS_ID
    request_payload = {
        "query": query,
        "corpus_ids": [scoped_corpus_id],
        "filters": {},
        "response_mode": "answer_with_citations",
    }
    request = Request(
        f"{API_BASE}/debug/query-stream?sample_limit=100",
        data=json.dumps(request_payload).encode("utf-8"),
        headers={"Authorization": _upstream_authorization(), "Content-Type": "application/json"},
        method="POST",
    )
    completed_steps: list[str] = []
    step_timings_ms: dict = {}
    stages: list[dict] = []
    live_key = matrix_row_key or case_id
    live_targets = _expected_targets(eval_case_dict)
    live_previously_found = False
    with urlopen(request, timeout=900) as response:
        for raw_line in response:
            _raise_if_question_matrix_job_cancelled(job_id)
            if not raw_line.strip():
                continue
            event = json.loads(raw_line.decode("utf-8"))
            step = event.get("step")
            if event.get("event") == "step_started" and step in DEBUG_STEP_TO_MATRIX_KEY:
                _update_question_matrix_job(
                    job_id,
                    current_case_id=case_id,
                    current_question_number=question_number,
                    current_stage_key=DEBUG_STEP_TO_MATRIX_KEY[step],
                )
                _record_question_matrix_job_event(
                    job_id,
                    "step_started",
                    case_id=case_id,
                    question_number=question_number,
                    step=step,
                    matrix_key=DEBUG_STEP_TO_MATRIX_KEY[step],
                )
            if event.get("event") == "step_completed" and step in DEBUG_STEP_TO_MATRIX_KEY:
                completed_steps = list(event.get("completed_steps") or completed_steps)
                step_timings_ms = dict(event.get("step_timings_ms") or step_timings_ms)
                payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
                preview_samples = payload.get("preview_samples")
                if not isinstance(preview_samples, list):
                    preview_samples = payload.get("samples") or payload.get("summaries") or []
                candidate_manifest = payload.get("candidate_manifest")
                stage_record = {
                    "name": step,
                    "label": event.get("label"),
                    "duration_ms": event.get("duration_ms"),
                    "count": payload.get("count"),
                    "candidate_count": payload.get("candidate_count") or payload.get("count"),
                    "preview_count": payload.get("preview_count") or len(preview_samples),
                    "preview_samples": list(preview_samples),
                    # Compatibility alias. New scoring uses the manifest;
                    # old readers still see the familiar samples field.
                    "samples": list(preview_samples),
                }
                if payload.get("skipped"):
                    stage_record["skipped"] = True
                    stage_record["skip_reason"] = str(payload.get("skip_reason") or "not applicable for this query")
                # Do not add an empty field to a legacy event.  Presence of
                # this key is the backward-compatible schema discriminator.
                if isinstance(candidate_manifest, list):
                    stage_record["candidate_manifest"] = list(candidate_manifest)
                stages.append(stage_record)
                matrix_key = DEBUG_STEP_TO_MATRIX_KEY[step]
                if step == "classify_query":
                    live_cell = _matrix_cell(
                        "pass",
                        "Query classification completed; this stage does not return documents.",
                        "DONE",
                    )
                elif step == "build_filters":
                    live_cell = _matrix_cell(
                        "pass",
                        "Filters were built; document loss is measured by the following search stages.",
                        "SET",
                    )
                elif step in RESULT_STAGE_STEPS:
                    stage_payload = _stage_candidate_payloads({"stages": [stage_record]}).get(step) or {}
                    live_cell, found = _result_stage_cell(
                        matrix_key,
                        {step: list(stage_payload.get("candidates") or [])},
                        live_targets,
                        previously_found=live_previously_found,
                        source_by_step={step: str(stage_payload.get("source") or "legacy_samples")},
                        skipped_by_step={step: bool(stage_payload.get("skipped"))},
                        skip_reason_by_step={step: str(stage_payload.get("skip_reason") or "")},
                    )
                    live_previously_found = found or live_previously_found and live_cell.get("label") != "DROPPED"
                else:
                    # Answer-stage progress is intentionally lightweight. The
                    # complete answer/evidence contract is scored once after
                    # the stream closes and the final artifact is written.
                    live_cell = _matrix_cell("pass", "debug step completed", "DONE")
                _update_question_matrix_live_cell(
                    job_id,
                    live_key,
                    matrix_key,
                    live_cell.get("status", "pass"),
                    live_cell.get("detail", "debug step completed"),
                    live_cell.get("label"),
                )
                _record_question_matrix_job_event(
                    job_id,
                    "step_completed",
                    case_id=case_id,
                    question_number=question_number,
                    step=step,
                    matrix_key=DEBUG_STEP_TO_MATRIX_KEY[step],
                    status=live_cell.get("status", "pass"),
                    label=live_cell.get("label"),
                    detail=live_cell.get("detail"),
                        sample_count=len(preview_samples),
                        candidate_count=payload.get("candidate_count") or payload.get("count"),
                    duration_ms=event.get("duration_ms"),
                )
                if step == "assemble_context":
                    top_results = _top_results_from_assemble_payload(payload)
                    evaluation = score_search_results(eval_case, top_results)
                    _update_question_matrix_job(job_id, current_stage_key="retrieval")
                    partial_debug_result = {
                        "query": query,
                        "corpus_ids": [scoped_corpus_id],
                        "completed_steps": completed_steps,
                        "step_timings_ms": step_timings_ms,
                        "stages": stages,
                        "answer": {},
                    }
                    retrieval_cell = _build_row_cells(
                        {
                            "case": eval_case_dict,
                            "query_debug_result": partial_debug_result,
                            "evaluation": evaluation,
                        }
                    )["retrieval"]
                    _update_question_matrix_live_cell(
                        job_id,
                        live_key,
                        "retrieval",
                        retrieval_cell.get("status", "blank"),
                        retrieval_cell.get("detail", "retrieval scored"),
                        retrieval_cell.get("label"),
                    )
                    _record_question_matrix_job_event(
                        job_id,
                        "retrieval_scored",
                        case_id=case_id,
                        question_number=question_number,
                        status=retrieval_cell.get("status"),
                        label=retrieval_cell.get("label"),
                        detail=retrieval_cell.get("detail"),
                        evaluation_passed=bool(evaluation.get("passed")),
                        failure_category=evaluation.get("failure_category"),
                    )
                    matrix_evaluation = _matrix_retrieval_evaluation(evaluation, retrieval_cell)
                    retrieval_passed = bool(matrix_evaluation.get("passed"))
                    partial_debug_result["matrix_retrieval_evaluation"] = matrix_evaluation
                    partial_debug_result["early_stopped"] = not retrieval_passed
                    partial_debug_result["early_stop_reason"] = (
                        None
                        if retrieval_passed
                        else matrix_evaluation.get("failure_category") or retrieval_cell.get("detail") or "retrieval_failed"
                    )
                    if not retrieval_passed:
                        return partial_debug_result, matrix_evaluation
            if event.get("event") == "run_completed":
                result = dict(event.get("result") or {})
                if completed_steps:
                    result["completed_steps"] = completed_steps
                if step_timings_ms:
                    result["step_timings_ms"] = step_timings_ms
                if stages:
                    result["stages"] = stages
                if "matrix_retrieval_evaluation" not in result and "matrix_evaluation" in locals():
                    result["matrix_retrieval_evaluation"] = matrix_evaluation
                _record_question_matrix_job_event(
                    job_id,
                    "query_stream_completed",
                    case_id=case_id,
                    question_number=question_number,
                    completed_steps=completed_steps,
                    stage_count=len(stages),
                )
                return result, None
            if event.get("event") == "run_failed":
                _record_question_matrix_job_event(
                    job_id,
                    "query_stream_failed",
                    case_id=case_id,
                    question_number=question_number,
                    error=str(event.get("error") or "debug query run failed"),
                )
                raise _NonRetryableDebugStreamError(str(event.get("error") or "debug query run failed"))
    error = "debug query stream ended without run_completed"
    _record_question_matrix_job_event(
        job_id,
        "query_stream_incomplete",
        case_id=case_id,
        question_number=question_number,
        attempt=attempt,
        error=error,
        completed_steps=completed_steps,
    )
    raise RuntimeError(error)


_REACT_MATRIX_STAGE_BY_EVENT = {
    "react_started": "planning",
    "pre_search_scope_satisfied": "planning",
    "pre_search_decision": "planning",
    "planner_scope_clarification_suppressed": "planning",
    "tool_budget_assigned": "retrieval",
    "tool_call_started": "retrieval",
    "rag_tool_event": "retrieval",
    "tool_call_completed": "verification",
    "hop_started": "retrieval",
    "hop_completed": "verification",
    "claim_verified": "verification",
    "coverage_review": "verification",
    "coverage_followup_selected": "recovery",
    "coverage_followup_skipped": "recovery",
    "coverage_decision_overridden": "recovery",
    "rag_query_reformulated": "recovery",
    "answerability_decision": "verification",
    "answerability_terminal": "answer",
    "react_finish_selected": "answer",
    "react_completed": "answer",
    "answer_completed": "answer",
    "run_completed": "answer",
    "run_failed": "answer",
}


def _compact_matrix_controller_event(event: dict[str, object]) -> dict[str, object]:
    """Keep controller snapshots useful without persisting hidden reasoning."""
    allowed = {
        "event",
        "backend",
        "mode",
        "stage",
        "step",
        "hop_id",
        "active_hop_id",
        "pending_hop_ids",
        "completed_hop_ids",
        "tool",
        "status",
        "decision",
        "finish_reason",
        "missing_context",
        "question",
        "query",
        "input",
        "rationale",
        "reason",
        "strategy",
        "methods",
        "query_profile",
        "search_profile",
        "max_tool_calls",
        "max_seconds",
        "citation_count",
        "result_count",
        "sufficient",
        "verification_facets",
        "evidence_notebook",
        "controlled_ledger_view",
        "notebook_counts",
        "next_required_action",
        "context_snapshot",
        "trace",
        "answer",
        "result",
        "error",
        "source",
    }
    compact = {key: value for key, value in event.items() if key in allowed}
    # The source event is the useful part of rag_tool_event. It is already
    # compacted by the API, but keep only one level here for the matrix log.
    if isinstance(compact.get("source"), dict):
        compact["source"] = _compact_matrix_controller_event(compact["source"])
    return compact


def _react_controller_evidence(result: dict) -> list[dict]:
    """Return evaluator-ready evidence from a ReAct controller result.

    The controller's final answer keeps the authoritative evidence in the
    nested tool observation, while ``related_evidence`` is only a supporting
    view and may omit the primary cited chunk.  Normalize both shapes here so
    the matrix contract scores the same evidence that the answer/evidence gate
    accepted.
    """
    trace = result.get("retrieval_trace") or {}
    used_documents = {
        str(item.get("document_id")): item
        for item in (result.get("used_documents") or [])
        if isinstance(item, dict) and item.get("document_id")
    }

    def normalize(item: dict) -> dict:
        normalized = dict(item)
        document_id = str(
            normalized.get("source_document_id")
            or normalized.get("document_id")
            or ""
        )
        if document_id and not normalized.get("source_document_id"):
            normalized["source_document_id"] = document_id
        document = used_documents.get(document_id) or {}
        if not normalized.get("document_version_id"):
            normalized["document_version_id"] = str(
                normalized.get("version_id")
                or document.get("version")
                or ""
            )
        if not normalized.get("pages") and document.get("pages"):
            normalized["pages"] = list(document["pages"])
        if not normalized.get("content"):
            for key in (
                "evidence_text",
                "content_excerpt",
                "source_excerpt",
                "quote",
                "snippet",
            ):
                if normalized.get(key):
                    normalized["content"] = normalized[key]
                    break
        metadata = dict(normalized.get("metadata") or {})
        for key in ("source_document_id", "document_version_id", "pages"):
            if normalized.get(key) and not metadata.get(key):
                metadata[key] = normalized[key]
        if metadata:
            normalized["metadata"] = metadata
        return normalized

    primary: list[dict] = []
    supporting: list[dict] = []

    def extend(target: list[dict], value: object) -> None:
        if isinstance(value, list):
            target.extend(item for item in value if isinstance(item, dict))

    # Prefer the exact chunks returned by the manuals_rag tool.  In the live
    # controller response these are nested under the final decision context.
    extend(primary, result.get("evidence_results"))
    decision_context = result.get("debug_final_decision_context") or {}
    for observation in decision_context.get("tool_observations") or []:
        if not isinstance(observation, dict):
            continue
        observation_result = observation.get("result")
        if isinstance(observation_result, dict):
            extend(primary, observation_result.get("evidence_results"))
            extend(primary, observation_result.get("verified_evidence"))

    # Preserve verified facet quotes as a safe fallback when a tool result does
    # not include its expanded evidence payload.
    for facet in trace.get("verification_facets") or []:
        if isinstance(facet, dict):
            extend(primary, facet.get("evidence"))
    extend(primary, trace.get("evidence_notebook"))

    for value in (
        result.get("related_evidence"),
        trace.get("related_evidence"),
        (trace.get("controlled_ledger_view") or {}).get("related_evidence"),
        result.get("citations"),
    ):
        extend(supporting, value)

    candidates = [normalize(item) for item in [*primary, *supporting]]
    deduped: list[dict] = []
    index_by_chunk: dict[str, int] = {}
    for item in candidates:
        key = str(item.get("chunk_id") or item.get("id") or "")
        if not key:
            continue
        existing_index = index_by_chunk.get(key)
        if existing_index is None:
            index_by_chunk[key] = len(deduped)
            deduped.append(item)
            continue
        # A verified facet often contributes only a short quote while the
        # related-evidence record carries the document version and complete
        # source text.  Deduplicating by chunk ID alone discarded that
        # provenance and made valid evidence fail the UI matrix contract.
        existing = deduped[existing_index]
        for field, value in item.items():
            if field == "metadata" and isinstance(value, dict):
                metadata = dict(existing.get("metadata") or {})
                metadata.update({key: value for key, value in value.items() if value not in (None, "", [], {})})
                existing["metadata"] = metadata
            elif field == "content" and value and len(str(value)) > len(str(existing.get("content") or "")):
                existing[field] = value
            elif existing.get(field) in (None, "", [], {}):
                existing[field] = value
    return deduped[:100]


def _run_react_controller_stream(
    job_id: str,
    case_id: str,
    question_number: int | None,
    query: str,
    *,
    eval_case: object,
    matrix_row_key: str | None = None,
    corpus_id: str | None = None,
) -> tuple[dict, dict | None]:
    """Run a matrix case through the current ReAct controller and retain its events."""
    from manuals_rag_evals.retrieval_eval import score_search_results

    scoped_corpus_id = str(corpus_id or DEFAULT_CORPUS_ID).strip() or DEFAULT_CORPUS_ID
    request_payload = {
        "query": query,
        "corpus_ids": [scoped_corpus_id],
        "filters": {},
        "response_mode": "answer_with_citations",
        "max_retrieval_hops": 8,
        "max_retrieval_seconds": 300,
        "max_tool_calls": 6,
        "session_id": f"matrix-{job_id}-{case_id}",
        "conversation_history": [],
        "session_memory": [],
    }
    request = Request(
        f"{API_BASE}/agent/stream",
        data=json.dumps(request_payload).encode("utf-8"),
        headers={"Authorization": _upstream_authorization(), "Content-Type": "application/json", "Accept": "application/x-ndjson"},
        method="POST",
    )
    controller_events: list[dict] = []
    completed_steps: list[str] = []
    final_result: dict | None = None
    with urlopen(request, timeout=1800) as response:
        for raw_line in response:
            _raise_if_question_matrix_job_cancelled(job_id)
            if not raw_line.strip():
                continue
            event = json.loads(raw_line.decode("utf-8"))
            event_name = str(event.get("event") or "controller_event")
            compact = _compact_matrix_controller_event(event)
            compact.pop("event", None)
            compact.update({"case_id": case_id, "question_number": question_number, "controller_source": "react_agent"})
            controller_events.append({"event": event_name, **compact})
            source_event = event.get("source") if isinstance(event.get("source"), dict) else None
            if event_name == "controller_state" or (source_event and source_event.get("event") == "controller_state"):
                controller_state = dict(source_event or event)
                controller_state.pop("event", None)
                _update_question_matrix_job(job_id, current_controller_state=controller_state)
            stage = _REACT_MATRIX_STAGE_BY_EVENT.get(event_name)
            if stage:
                _update_question_matrix_job(
                    job_id,
                    current_case_id=case_id,
                    current_question_number=question_number,
                    current_stage_key=stage,
                    current_controller_event=event_name,
                )
            _record_question_matrix_job_event(job_id, event_name, **compact)
            if event_name == "run_completed":
                final_result = dict(event.get("result") or {})
            elif event_name == "answer_completed" and isinstance(event.get("answer"), dict):
                final_result = dict(event["answer"])
            if event_name == "run_failed":
                raise RuntimeError(str(event.get("error") or "ReAct controller stream failed"))

    if final_result is None:
        raise RuntimeError("ReAct controller stream ended without run_completed")
    evidence = _react_controller_evidence(final_result)
    trace = dict(final_result.get("retrieval_trace") or {})
    for event in controller_events:
        stage = _REACT_MATRIX_STAGE_BY_EVENT.get(str(event.get("event") or ""))
        if stage and stage not in completed_steps:
            completed_steps.append(stage)
    debug_result = {
        "query": query,
        "corpus_ids": [scoped_corpus_id],
        "completed_steps": completed_steps,
        "step_timings_ms": {},
        "stages": [{"name": "retrieval_results", "samples": evidence}],
        "answer_generation_inputs": {"samples": evidence},
        "answer": final_result,
        "retrieval_trace": trace,
        "controller_events": controller_events,
        "controller_state": {
            "verification_facets": trace.get("verification_facets") or [],
            "evidence_notebook": trace.get("evidence_notebook") or [],
            "controlled_ledger_view": trace.get("controlled_ledger_view") or {},
        },
    }
    evaluation = score_search_results(eval_case, evidence)
    debug_result["matrix_retrieval_evaluation"] = evaluation
    _update_question_matrix_live_cell(
        job_id,
        matrix_row_key or case_id,
        "retrieval",
        "pass" if evaluation.get("passed") else "fail",
        "ReAct controller evidence scored",
        "PASS" if evaluation.get("passed") else "NO",
    )
    _record_question_matrix_job_event(
        job_id,
        "controller_case_scored",
        case_id=case_id,
        question_number=question_number,
        controller_source="react_agent",
        evaluation_passed=bool(evaluation.get("passed")),
        evidence_count=len(evidence),
        failure_category=evaluation.get("failure_category"),
    )
    return debug_result, None


def _debug_top_results(debug_result: dict) -> list[dict]:
    for stage in debug_result.get("stages") or []:
        if stage.get("name") in {"retrieval_results", "assemble_context"}:
            # The debug stream carries a complete candidate manifest plus a
            # bounded preview. Reconstruct the evaluator input from both so a
            # retained answer-bearing chunk outside the preview is not lost
            # between API serialization and UI scoring.
            return _top_results_from_assemble_payload(stage)
    return []


def _debug_answer_evidence_results(debug_result: dict, top_results: list[dict]) -> list[dict]:
    """Return every concrete chunk the answer generator was allowed to cite.

    Matrix retrieval scoring intentionally uses the bounded final-context preview,
    but answer scoring must also resolve citations from the serialized answer-input
    set. The answer workflow can expand a table row after context assembly, so a
    valid citation may not be one of the few samples displayed for that stage.
    """
    merged: list[dict] = []
    seen: set[str] = set()
    answer_inputs = debug_result.get("answer_generation_inputs") or {}
    for item in [*top_results, *(answer_inputs.get("samples") or [])]:
        if not isinstance(item, dict):
            continue
        key = str(item.get("chunk_id") or item.get("id") or "")
        if not key or key in seen:
            continue
        seen.add(key)
        merged.append(item)
    return merged


def _top_results_from_assemble_payload(payload: dict) -> list[dict]:
    manifest = payload.get("candidate_manifest")
    samples = [item for item in (payload.get("samples") or payload.get("preview_samples") or []) if isinstance(item, dict)]
    if not isinstance(manifest, list) or not manifest:
        return samples
    sample_by_chunk = {
        str(item.get("chunk_id") or item.get("id")): item
        for item in samples
        if str(item.get("chunk_id") or item.get("id") or "")
    }
    results: list[dict] = []
    seen: set[str] = set()
    for candidate in manifest:
        if not isinstance(candidate, dict):
            continue
        chunk_id = str(candidate.get("chunk_id") or candidate.get("id") or "")
        enriched = dict(candidate)
        if chunk_id and chunk_id in sample_by_chunk:
            enriched = {**candidate, **sample_by_chunk[chunk_id]}
        if candidate.get("rank") is not None:
            enriched["rank"] = candidate.get("rank")
        results.append(enriched)
        if chunk_id:
            seen.add(chunk_id)
    # Preserve any legacy sample without an identity in the manifest.
    results.extend(item for item in samples if str(item.get("chunk_id") or item.get("id") or "") not in seen)
    return results


def main() -> None:
    _validate_ui_startup()
    server = BoundedThreadingHTTPServer((UI_BIND_HOST, UI_BIND_PORT), ManualsRagUiHandler)
    server.ui_unsafe_local_mode = UI_UNSAFE_LOCAL_MODE
    server.ui_debug_mode = UI_DEBUG_MODE
    server.ui_bind_host = UI_BIND_HOST
    auth_label = "debug-console" if UI_DEBUG_MODE else ("unsafe-loopback" if UI_UNSAFE_LOCAL_MODE else "jwt-hs256/session")
    print(f"Serving Manuals RAG UI on http://{UI_BIND_HOST}:{UI_BIND_PORT} with {auth_label} authentication", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
