#!/usr/bin/env python3
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import platform
import signal
import subprocess
import sys
import uuid
from collections import Counter, defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from threading import Lock
from time import perf_counter
from typing import Any

from manuals_rag_answering.agentic_retrieval import compare_agentic_backends, insufficient_agent_answer
from manuals_rag_answering.generator import generate_answer
from manuals_rag_common.ollama import capture_ollama_usage, summarize_ollama_usage
from manuals_rag_common.config import settings
from manuals_rag_evals.agent_eval_schema import build_expected_evidence_graph
from manuals_rag_evals.agent_eval import score_agent_run
from manuals_rag_evals.corpus_preflight import preflight_cases
from manuals_rag_evals.preflight_export import (
    build_preflight_export_report,
    preflight_exit_code,
    should_run_case_evaluation,
)
from manuals_rag_evals.retrieval_eval import RetrievalEvalCase, score_search_results
from manuals_rag_retrieval.qdrant_store import QdrantStore, collection_name
from manuals_rag_retrieval.retriever import (
    assess_evidence_sufficiency,
    build_filters,
    capture_retrieval_stages,
    retrieve,
)
from manuals_rag_schemas.documents import SearchResult
from qdrant_client.http.models import FieldCondition, Filter, MatchValue, Range


ARTIFACT_SCHEMA_VERSION = "agentic-retrieval-matrix-v2"
_PROGRESS_LOCK = Lock()


class CorpusPreflightBlocked(RuntimeError):
    """Raised when the selected benchmark is not grounded in the active corpus."""

    def __init__(self, report: dict[str, Any]) -> None:
        self.report = report
        summary = (
            f"corpus preflight blocked: {report.get('corpus_mismatch_cases', 0)} corpus mismatches, "
            f"{report.get('invalid_fixture_cases', 0)} invalid fixtures"
        )
        super().__init__(summary)


def _preflight_export_report(
    args: argparse.Namespace,
    preflight: dict[str, Any],
) -> dict[str, Any]:
    """Compatibility wrapper for the pure, dependency-light report builder."""
    return build_preflight_export_report(args, preflight, completed_at=_utc_now())


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _git_output(*args: str) -> str:
    try:
        completed = subprocess.run(
            ["git", *args],
            check=False,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        return ""
    return completed.stdout.strip() if completed.returncode == 0 else ""


def _build_provenance(args: argparse.Namespace, raw_cases: list[dict[str, Any]]) -> dict[str, Any]:
    dataset_bytes = args.dataset.read_bytes()
    dirty_status = _git_output("status", "--short", "--untracked-files=no")
    untracked_status = _git_output("status", "--short", "--untracked-files=all")
    untracked_paths = [line[3:] for line in untracked_status.splitlines() if line.startswith("?? ")]
    try:
        dirty_diff = subprocess.run(
            ["git", "diff", "--binary", "HEAD"],
            check=False,
            capture_output=True,
        ).stdout
    except FileNotFoundError:
        dirty_diff = b""
    dataset_sha256 = hashlib.sha256(dataset_bytes).hexdigest()
    git_revision = _git_output("rev-parse", "HEAD")
    source_revision = str(getattr(args, "source_revision", None) or os.getenv("SOURCE_REVISION") or git_revision)
    source_branch = str(getattr(args, "source_branch", None) or os.getenv("SOURCE_BRANCH") or _git_output("branch", "--show-current"))
    dirty_override = getattr(args, "source_dirty", None)
    dirty_state_known = bool(git_revision) or dirty_override is not None
    source_dirty = bool(dirty_status) if dirty_override is None else bool(dirty_override)
    dirty_diff_sha256 = str(
        getattr(args, "source_dirty_diff_sha256", None)
        or hashlib.sha256(dirty_diff).hexdigest()
    )
    source_tree_sha256 = str(getattr(args, "source_tree_sha256", None) or "")
    missing_provenance = [
        field
        for field, value in (
            ("source.revision", source_revision),
            ("source.branch", source_branch),
            ("source.dirty", dirty_state_known),
        )
        if not value
    ]
    return {
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "run_id": str(args.run_id),
        "started_at": str(args.started_at),
        "dataset": {
            "path": str(args.dataset.resolve()),
            "sha256": dataset_sha256,
            "offset": args.offset,
            "limit": args.limit,
            "ordered_case_keys": [
                f"{dataset_sha256}:{str(case.get('case_id') or '')}" for case in raw_cases
            ],
        },
        "source": {
            "revision": source_revision,
            "branch": source_branch,
            "dirty": source_dirty,
            "dirty_status": dirty_status.splitlines(),
            "dirty_diff_sha256": dirty_diff_sha256,
            "tree_sha256": source_tree_sha256,
            "untracked_paths": untracked_paths,
        },
        "provenance_complete": not missing_provenance,
        "missing_provenance": missing_provenance,
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "hostname": platform.node(),
            "pid": os.getpid(),
        },
        "configuration": {
            "corpus_ids": list(args.corpus_id),
            "backends": ["baseline", "langgraph", "llamaindex"],
            "max_hops": args.max_hops,
            "planner": "heuristic" if args.no_llm else "ollama",
            "ollama_url": settings.ollama_url,
            "ollama_embed_url": settings.ollama_embed_url,
            "ollama_embed_model": settings.ollama_embed_model,
            "ollama_fast_model": settings.ollama_fast_model,
            "ollama_retrieval_verifier_model": settings.ollama_retrieval_verifier_model,
            "ollama_answer_model": settings.ollama_answer_model,
            "qdrant_url": settings.qdrant_url,
            "rerank_model": settings.haystack_rerank_model,
            "rerank_device": settings.haystack_rerank_device,
            "result_limit": settings.agentic_retrieval_result_limit,
            "retrieval_branch_max_workers": settings.retrieval_branch_max_workers,
            "retrieval_qdrant_max_concurrency": settings.retrieval_qdrant_max_concurrency,
            "case_concurrency": int(getattr(args, "case_concurrency", 1)),
            "backend_concurrency": int(getattr(args, "backend_concurrency", 1)),
            "answer_concurrency": 2,
        },
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


@contextmanager
def _exclusive_output_lock(path: Path, run_id: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"matrix output is already owned by another writer: {path}") from exc
        handle.seek(0)
        handle.truncate()
        handle.write(json.dumps({"run_id": run_id, "pid": os.getpid(), "locked_at": _utc_now()}) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _read_cases(path: Path, *, limit: int, offset: int) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            case = record.get("case") if isinstance(record.get("case"), dict) else record
            if isinstance(case, dict):
                cases.append(case)
    return cases[max(0, offset) : max(0, offset) + max(1, limit)]


def _case_identity_values(raw_cases: list[dict[str, Any]]) -> tuple[set[str], set[str]]:
    document_ids: set[str] = set()
    chunk_ids: set[str] = set()
    for case in raw_cases:
        for key in ("source_document_id", "document_id"):
            if case.get(key):
                document_ids.add(str(case[key]))
        for key in ("source_chunk_id", "chunk_id"):
            if case.get(key):
                chunk_ids.add(str(case[key]))
        for item in case.get("expected_evidence") or case.get("expected_facets") or []:
            if not isinstance(item, dict):
                continue
            for key in ("source_document_id", "document_id"):
                if item.get(key):
                    document_ids.add(str(item[key]))
            for key in ("chunk_id", "source_chunk_id"):
                if item.get(key):
                    chunk_ids.add(str(item[key]))
            for key in ("expected_chunk_ids", "expected_source_chunk_ids"):
                chunk_ids.update(str(value) for value in item.get(key) or [] if str(value).strip())
    return document_ids, chunk_ids


def _case_document_page_scope(raw_cases: list[dict[str, Any]]) -> dict[str, set[int]]:
    """Collect the declared page scope used by the benchmark preflight.

    The previous audit sampled one chunk per document whenever any expected
    chunk IDs existed. That made missing-page and missing-term results depend
    on the sample rather than the active corpus. This scope is still bounded
    by the frozen cases, but asks Qdrant for every active chunk covering the
    declared document/page combinations.
    """
    scope: dict[str, set[int]] = defaultdict(set)
    for case in raw_cases:
        documents = {str(case.get("source_document_id") or "").strip()}
        pages: set[int] = set()
        for key in ("page", "page_from", "page_to"):
            value = case.get(key)
            if value not in (None, ""):
                try:
                    pages.add(int(value))
                except (TypeError, ValueError):
                    pass
        try:
            page_from = int(case.get("page_from"))
            page_to = int(case.get("page_to"))
            pages.update(range(page_from, page_to + 1))
        except (TypeError, ValueError):
            pass
        for item in (case.get("expected_evidence") or case.get("expected_facets") or []):
            if not isinstance(item, dict):
                continue
            documents.update(str(item.get(key) or "").strip() for key in ("source_document_id", "document_id") if str(item.get(key) or "").strip())
            try:
                item_from = int(item.get("page_from"))
                item_to = int(item.get("page_to"))
                pages.update(range(item_from, item_to + 1))
            except (TypeError, ValueError):
                pass
            for value in item.get("pages") or item.get("page_numbers") or []:
                try:
                    pages.add(int(value))
                except (TypeError, ValueError):
                    pass
        for document_id in documents - {""}:
            if pages:
                scope[document_id].update(page for page in pages if page > 0)
    return scope


def _active_corpus_records(raw_cases: list[dict[str, Any]], corpus_ids: list[str]) -> list[dict[str, Any]]:
    """Read only benchmark-relevant active Qdrant payloads for preflight."""
    store = QdrantStore()
    document_ids, chunk_ids = _case_identity_values(raw_cases)
    document_page_scope = _case_document_page_scope(raw_cases)
    records: list[dict[str, Any]] = []
    for corpus_id in corpus_ids:
        collection = collection_name(corpus_id)
        points = []
        if chunk_ids and store.client.collection_exists(collection):
            points = store.client.retrieve(
                collection_name=collection,
                ids=list(chunk_ids),
                with_payload=True,
                with_vectors=False,
            )
        for point in points:
            payload = dict(point.payload or {})
            payload.setdefault("chunk_id", str(point.id))
            if payload.get("is_active", True):
                records.append(payload)
        for document_id in sorted(document_ids):
            pages = sorted(document_page_scope.get(document_id, set()))
            if not pages:
                batch, _ = store.client.scroll(
                    collection_name=collection,
                    scroll_filter=store._build_filter({"source_document_id": document_id, "is_active": True}),
                    limit=1,
                    with_payload=True,
                    with_vectors=False,
                )
                for point in batch:
                    payload = dict(point.payload or {})
                    payload.setdefault("chunk_id", str(point.id))
                    records.append(payload)
                continue
            # Each page predicate is document/version-neutral and bounded to
            # the benchmark's declared scope. Qdrant's should clauses provide
            # OR across pages while each must clause requires the chunk to
            # cover that page. Paginate instead of treating the first page as
            # an exhaustive corpus read.
            page_should = []
            for page in pages:
                must = [
                    FieldCondition(key="source_document_id", match=MatchValue(value=document_id)),
                    FieldCondition(key="is_active", match=MatchValue(value=True)),
                ]
                if page is not None:
                    must.extend([
                        FieldCondition(key="page_from", range=Range(lte=page)),
                        FieldCondition(key="page_to", range=Range(gte=page)),
                    ])
                page_should.append(Filter(must=must))
            scroll_filter = Filter(should=page_should) if len(page_should) > 1 else page_should[0]
            offset = None
            fetched = 0
            while fetched < 20000:
                batch, offset = store.client.scroll(
                    collection_name=collection,
                    scroll_filter=scroll_filter,
                    limit=min(512, 20000 - fetched),
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                for point in batch:
                    payload = dict(point.payload or {})
                    payload.setdefault("chunk_id", str(point.id))
                    records.append(payload)
                fetched += len(batch)
                if not batch or offset is None:
                    break
    deduped: dict[str, dict[str, Any]] = {}
    for record in records:
        key = str(record.get("chunk_id") or record.get("id") or "")
        if key:
            deduped[key] = record
    return list(deduped.values())


def _run_corpus_preflight(raw_cases: list[dict[str, Any]], corpus_ids: list[str]) -> dict[str, Any]:
    records = _active_corpus_records(raw_cases, corpus_ids)
    active_ingestion_identities: set[str] = set()
    for record in records:
        containers = [record]
        containers.extend(
            value
            for key in ("metadata", "payload", "metadata_json")
            if isinstance((value := record.get(key)), dict)
        )
        for container in containers:
            for key in ("ingest_run_id", "ingestion_run_id", "ingestion_id", "corpus_revision"):
                value = str(container.get(key) or "").strip()
                if value:
                    active_ingestion_identities.add(value)
    return preflight_cases(
        raw_cases,
        records,
        corpus_identity=sorted(active_ingestion_identities),
    )


def _summary(items: list[dict[str, Any]], backend: str) -> dict[str, Any]:
    backend_items = [item[backend] for item in items]
    passed = sum(1 for item in backend_items if item["evaluation"]["passed"])
    sufficient = sum(1 for item in backend_items if item["sufficient"])
    layer_rates: dict[str, float] = {}
    if backend != "baseline" and backend_items:
        layer_names = list((backend_items[0].get("agent_evaluation") or {}).get("cells", {}))
        layer_rates = {
            layer: round(
                sum(
                    1
                    for item in backend_items
                    if ((item.get("agent_evaluation") or {}).get("cells", {}).get(layer) or {}).get("status") == "pass"
                )
                / len(backend_items),
                4,
            )
            for layer in layer_names
        }
    recovery_attempts = sum(
        1
        for item in backend_items
        for entry in (item.get("trace", {}).get("evidence_ledger") or {}).values()
        if entry.get("recovery_for")
    )
    successful_recoveries = sum(
        1
        for item in backend_items
        for entry in (item.get("trace", {}).get("evidence_ledger") or {}).values()
        if entry.get("recovery_for") and entry.get("sufficient")
    )
    return {
        "cases": len(backend_items),
        "retrieval_passed": passed,
        "retrieval_rate": round(passed / len(backend_items), 4) if backend_items else 0.0,
        "agent_sufficient": sufficient,
        "agent_sufficiency_rate": round(sufficient / len(backend_items), 4) if backend_items else 0.0,
        "mean_elapsed_ms": round(mean(item["elapsed_ms"] for item in backend_items), 2) if backend_items else 0.0,
        "mean_completed_hops": round(
            mean(len(item["trace"].get("completed_hops", [])) for item in backend_items), 2
        )
        if backend_items
        else 0.0,
        "agent_matrix_passed": sum(
            1 for item in backend_items if (item.get("agent_evaluation") or {}).get("passed")
        ),
        "layer_pass_rates": layer_rates,
        "recovery_attempts": recovery_attempts,
        "successful_recoveries": successful_recoveries,
        "recovery_success_rate": round(successful_recoveries / recovery_attempts, 4) if recovery_attempts else 0.0,
    }


def _category_summary(items: list[dict[str, Any]], backend: str) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        grouped[str(item.get("agent_case_category") or "unknown")].append(item)
    return {category: _summary(category_items, backend) for category, category_items in grouped.items()}


def _emit_progress(enabled: bool, payload: dict[str, Any]) -> None:
    if not enabled:
        return
    with _PROGRESS_LOCK:
        print(json.dumps(payload), flush=True)


def _evaluate_case(
    args: argparse.Namespace,
    raw_case: dict[str, Any],
    question_number: int,
) -> dict[str, Any]:
    case = RetrievalEvalCase(**raw_case)
    _emit_progress(
        getattr(args, "progress_jsonl", False),
        {"event": "agent_case_started", "case_id": case.case_id, "question_number": question_number},
    )
    evidence_graph = build_expected_evidence_graph(raw_case)
    filters = build_filters(case.query, {})
    baseline_started = perf_counter()
    with capture_retrieval_stages() as baseline_stage_snapshots:
        baseline_results = retrieve(case.query, args.corpus_id, filters)
    baseline_elapsed_ms = round((perf_counter() - baseline_started) * 1000, 2)
    baseline_evaluation = score_search_results(
        case,
        [result.model_dump() for result in baseline_results],
        top_k=10,
    )
    baseline_sufficiency = assess_evidence_sufficiency(case.query, baseline_results)
    def controller_progress(event: dict[str, Any]) -> None:
        safe = {
            key: event[key]
            for key in (
                "backend", "hop_id", "objective", "planned_query", "executed_query",
                "planned_strategy", "strategy", "depends_on", "dependency_anchors", "recovery_for",
                "attempt", "missing_facets", "sufficient", "stop_reason", "max_hops", "max_seconds",
                "methods", "query_profile", "search_profile",
            )
            if key in event
        }
        _emit_progress(
            getattr(args, "progress_jsonl", False),
            {"event": "controller_stage", "case_id": case.case_id, "stage": event.get("event"), **safe},
        )

    comparison = compare_agentic_backends(
        case.query,
        args.corpus_id,
        filters,
        max_hops=args.max_hops,
        use_llm=not args.no_llm,
        backend_concurrency=max(1, int(getattr(args, "backend_concurrency", 1))),
        event_callback=controller_progress,
    )
    item: dict[str, Any] = {
        "case_id": case.case_id,
        "query": case.query,
        "retrieval_task": case.retrieval_task,
        "agent_case_category": evidence_graph.category,
        "expected_evidence_graph": evidence_graph.model_dump(),
        "expected_document_ids": sorted(
            {
                case.source_document_id,
                *[
                    str(evidence.get("source_document_id") or "")
                    for evidence in case.expected_evidence or []
                    if evidence.get("source_document_id")
                ],
            }
        ),
        "equivalent_result_chunks": comparison["equivalent_result_chunks"],
        "baseline": {
            "elapsed_ms": baseline_elapsed_ms,
            "sufficient": baseline_sufficiency.sufficient,
            "stop_reason": "single_pass",
            "result_chunk_ids": [result.chunk_id for result in baseline_results],
            "result_document_ids": sorted({result.source_document_id for result in baseline_results}),
            "results": [result.model_dump() for result in baseline_results],
            "stage_snapshots": baseline_stage_snapshots,
            "trace": {"completed_hops": ["baseline"]},
            "evaluation": baseline_evaluation,
        },
    }
    backends = ("langgraph", "llamaindex")

    def generate_backend_answer(backend: str) -> tuple[dict[str, Any], dict[str, Any]]:
        output = comparison[backend]
        with capture_ollama_usage() as answer_usage_events:
            answer = (
                generate_answer(
                    case.query,
                    [SearchResult.model_validate(result) for result in output["results"]],
                )
                if output["sufficient"]
                else insufficient_agent_answer(case.query, output["trace"])
            ).model_dump()
        return answer, summarize_ollama_usage(answer_usage_events)

    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="agent-answer") as answer_executor:
        answer_futures = {}
        for backend in backends:
            _emit_progress(
                getattr(args, "progress_jsonl", False),
                {"event": "answer_started", "case_id": case.case_id, "backend": backend},
            )
            answer_futures[backend] = answer_executor.submit(generate_backend_answer, backend)

        for backend in backends:
            output = comparison[backend]
            evaluation = score_search_results(case, output["results"], top_k=10)
            answer, answer_usage = answer_futures[backend].result()
            retrieval_cost = dict(output["trace"].get("cost") or {})
            retrieval_by_purpose = dict(retrieval_cost.get("by_purpose") or {})
            answer_by_purpose = dict(answer_usage.get("by_purpose") or {})
            output["trace"]["cost"] = {
                **retrieval_cost,
                "retrieval_tokens": int(retrieval_cost.get("total_tokens") or 0),
                "answer_tokens": int(answer_usage.get("total_tokens") or 0),
                "answer_generation": answer_usage,
                "model_calls": int(retrieval_cost.get("model_calls") or 0)
                + int(answer_usage.get("model_calls") or 0),
                "prompt_tokens": int(retrieval_cost.get("prompt_tokens") or 0)
                + int(answer_usage.get("prompt_tokens") or 0),
                "completion_tokens": int(retrieval_cost.get("completion_tokens") or 0)
                + int(answer_usage.get("completion_tokens") or 0),
                "total_tokens": int(retrieval_cost.get("total_tokens") or 0)
                + int(answer_usage.get("total_tokens") or 0),
                "total_duration_ms": round(
                    float(retrieval_cost.get("total_duration_ms") or 0.0)
                    + float(answer_usage.get("total_duration_ms") or 0.0),
                    2,
                ),
                "by_purpose": {**retrieval_by_purpose, **answer_by_purpose},
            }
            agent_evaluation = score_agent_run(
                raw_case,
                trace=output["trace"],
                results=output["results"],
                answer=answer,
                elapsed_ms=output["elapsed_ms"],
            )
            item[backend] = dict(output) | {
                "evaluation": evaluation,
                "answer": answer,
                "agent_evaluation": agent_evaluation,
            }
    return item


def run(args: argparse.Namespace) -> dict[str, Any]:
    raw_cases = _read_cases(args.dataset, limit=args.limit, offset=args.offset)
    provenance = getattr(args, "provenance", None) or _build_provenance(args, raw_cases)
    preflight = _run_corpus_preflight(raw_cases, list(args.corpus_id))
    _emit_progress(
        getattr(args, "progress_jsonl", False),
        {
            "event": "corpus_preflight",
            "status": preflight["status"],
            "case_count": preflight["case_count"],
            "ready_cases": preflight["ready_cases"],
            "corpus_mismatch_cases": preflight["corpus_mismatch_cases"],
            "invalid_fixture_cases": preflight["invalid_fixture_cases"],
        },
    )
    if not should_run_case_evaluation(preflight_only=getattr(args, "preflight_only", False)):
        # This is intentionally before the blocked check and before any case
        # executor is created: ready and blocked exports are both model-free.
        return _preflight_export_report(args, preflight)
    if not preflight["passed"]:
        raise CorpusPreflightBlocked(preflight)
    items: list[dict[str, Any]] = []
    case_concurrency = max(1, int(getattr(args, "case_concurrency", 1)))
    max_workers = min(case_concurrency, len(raw_cases) or 1)
    executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="matrix-case")
    active: dict[int, Future[dict[str, Any]]] = {}
    next_to_submit = 0
    try:
        while next_to_submit < min(max_workers, len(raw_cases)):
            active[next_to_submit] = executor.submit(
                _evaluate_case,
                args,
                raw_cases[next_to_submit],
                next_to_submit + 1,
            )
            next_to_submit += 1
        for case_index, _raw_case in enumerate(raw_cases):
            future = active.pop(case_index)
            item = future.result()
            items.append(item)
            if getattr(args, "output", None):
                _atomic_write_json(
                    args.output.with_suffix(".partial.json"),
                    {
                        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
                        "run_id": provenance["run_id"],
                        "complete": False,
                        "completed_cases": len(items),
                        "expected_cases": len(raw_cases),
                        "completed_case_keys": provenance["dataset"]["ordered_case_keys"][: len(items)],
                        "provenance": provenance,
                        "items": items,
                    },
                )
            _emit_progress(
                getattr(args, "progress_jsonl", False),
                {
                    "event": "agent_case_completed",
                    "case_id": item["case_id"],
                    "question_number": case_index + 1,
                    "langgraph": item["langgraph"]["agent_evaluation"],
                    "llamaindex": item["llamaindex"]["agent_evaluation"],
                },
            )
            if next_to_submit < len(raw_cases):
                active[next_to_submit] = executor.submit(
                    _evaluate_case,
                    args,
                    raw_cases[next_to_submit],
                    next_to_submit + 1,
                )
                next_to_submit += 1
    except BaseException:
        for future in active.values():
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        executor.shutdown(wait=True)

    dataset_bytes = args.dataset.read_bytes()
    return {
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "run_id": provenance["run_id"],
        "complete": True,
        "provenance": provenance,
        "dataset": str(args.dataset),
        "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
        "case_count": len(raw_cases),
        "category_counts": dict(Counter(item["agent_case_category"] for item in items)),
        "offset": args.offset,
        "limit": args.limit,
        "max_hops": args.max_hops,
        "planner": "heuristic" if args.no_llm else "ollama",
        "corpus_preflight": preflight,
        "summary": {
            backend: _summary(items, backend) for backend in ("baseline", "langgraph", "llamaindex")
        },
        "category_summary": {
            backend: _category_summary(items, backend) for backend in ("baseline", "langgraph", "llamaindex")
        },
        "items": items,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare LangGraph and LlamaIndex bounded multi-hop retrieval.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--corpus-id", action="append", required=True)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--max-hops", type=int, default=4)
    parser.add_argument(
        "--case-concurrency",
        type=int,
        default=int(os.getenv("AGENT_MATRIX_CASE_CONCURRENCY", "2")),
        help="Maximum cases evaluated concurrently; artifacts are still written in dataset order.",
    )
    parser.add_argument(
        "--backend-concurrency",
        type=int,
        default=int(os.getenv("AGENT_MATRIX_BACKEND_CONCURRENCY", "1")),
        help="Maximum agent backends evaluated concurrently within a case.",
    )
    parser.add_argument("--no-llm", action="store_true", help="Use the deterministic fallback planner/refiner.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--progress-jsonl", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Persist corpus admission details and exit before any model/backend evaluation.",
    )
    parser.add_argument("--run-id", help="Immutable identifier shared by every artifact in this run.")
    parser.add_argument("--lock-file", type=Path, help="Exclusive writer lock path (defaults beside --output).")
    parser.add_argument("--source-revision", help="Source commit when Git metadata is unavailable at runtime.")
    parser.add_argument("--source-branch", help="Source branch when Git metadata is unavailable at runtime.")
    parser.add_argument("--source-dirty-diff-sha256", help="Hash of the launch-time dirty diff.")
    parser.add_argument("--source-tree-sha256", help="Deterministic hash of the launch-time source tree.")
    parser.add_argument("--source-dirty", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--exit-file", type=Path, help="Write process exit status, including graceful timeout termination.")
    args = parser.parse_args()
    if args.preflight_only and args.output is None:
        parser.error("--preflight-only requires --output so the admission report is persisted")
    if max(1, args.case_concurrency) > 1 and max(1, args.backend_concurrency) > 1:
        parser.error(
            "case and backend concurrency cannot both exceed 1; compare them as separate bounded modes"
        )
    args.run_id = args.run_id or uuid.uuid4().hex
    args.started_at = _utc_now()
    lock_path = args.lock_file or (args.output.with_suffix(".lock") if args.output else None)
    exit_code = 1
    def terminated(signum, frame):
        raise SystemExit(128 + signum)
    previous_handler = signal.signal(signal.SIGTERM, terminated)
    lock_context = _exclusive_output_lock(lock_path, args.run_id) if lock_path else nullcontext()
    with lock_context:
        artifact_set_reserved = False
        try:
            artifact_paths = (
                [
                    args.output,
                    args.output.with_suffix(".launch.json"),
                    args.output.with_suffix(".partial.json"),
                ]
                if args.output
                else []
            )
            artifact_paths.extend([args.exit_file] if args.exit_file else [])
            collisions = [path for path in artifact_paths if path.exists()]
            if collisions:
                raise FileExistsError(
                    "refusing to overwrite immutable matrix artifact set: "
                    + ", ".join(str(path) for path in collisions)
                )
            artifact_set_reserved = True
            raw_cases = _read_cases(args.dataset, limit=args.limit, offset=args.offset)
            args.provenance = _build_provenance(args, raw_cases)
            if args.output:
                _atomic_write_json(
                    args.output.with_suffix(".launch.json"),
                    {**args.provenance, "state": "launched"},
                )
            report = run(args)
            report["completed_at"] = _utc_now()
            exit_code = preflight_exit_code(
                passed=report.get("status") != "blocked",
                preflight_only=args.preflight_only,
            )
            report["process_exit_status"] = exit_code
            rendered = json.dumps(report, indent=2)
            if args.output:
                _atomic_write_json(args.output, report)
            if not args.quiet:
                print(rendered)
            if exit_code:
                raise SystemExit(exit_code)
        except SystemExit as exc:
            exit_code = exc.code if isinstance(exc.code, int) else 1
            raise
        except CorpusPreflightBlocked as exc:
            # Persist the complete admission decision before exiting. The UI
            # previously received only the aggregate progress event, which made
            # the 25 mismatches impossible to classify after the process ended.
            # The preflight payload contains IDs, pages, terms, and contract
            # diagnostics only; it does not include retrieved content, prompts,
            # credentials, or model responses.
            blocked_report = _preflight_export_report(args, exc.report)
            if args.output:
                _atomic_write_json(args.output, blocked_report)
            if not args.quiet:
                print(json.dumps(blocked_report, indent=2), file=sys.stderr)
            exit_code = 1
            raise
        finally:
            signal.signal(signal.SIGTERM, previous_handler)
            if args.exit_file and artifact_set_reserved:
                args.exit_file.parent.mkdir(parents=True, exist_ok=True)
                temporary_exit = args.exit_file.with_suffix(args.exit_file.suffix + ".tmp")
                temporary_exit.write_text(str(exit_code) + "\n", encoding="utf-8")
                temporary_exit.replace(args.exit_file)


if __name__ == "__main__":
    main()
