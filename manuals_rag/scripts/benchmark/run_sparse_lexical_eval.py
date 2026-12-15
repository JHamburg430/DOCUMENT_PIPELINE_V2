#!/usr/bin/env python3
"""Evaluate the sparse lexical lane without invoking any other RAG stage.

This benchmark intentionally calls only ``run_sparse_search``.  It is useful
when changing sparse query construction or variant fusion because a full debug
run can hide a sparse miss behind dense, special, or structural recovery.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number} is not valid JSON: {error}") from error
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} must contain a JSON object")
            rows.append(value)
    return rows


def _case_key(case: dict[str, Any]) -> str:
    return str(case.get("case_id") or case.get("id") or case.get("query") or "")


def _targets(case: dict[str, Any]) -> tuple[set[str], set[int], set[str]]:
    document_ids = {str(case.get("source_document_id") or "")}
    chunk_ids = {str(case.get("source_chunk_id") or "")}
    pages: set[int] = set()
    try:
        page_from = int(case.get("page_from") or 0)
        page_to = int(case.get("page_to") or page_from or 0)
    except (TypeError, ValueError):
        page_from = page_to = 0
    if page_from > 0:
        pages.update(range(page_from, max(page_from, page_to) + 1))
    for item in case.get("expected_evidence") or []:
        if not isinstance(item, dict):
            continue
        document_ids.add(str(item.get("source_document_id") or case.get("source_document_id") or ""))
        chunk_ids.add(str(item.get("chunk_id") or ""))
        try:
            item_from = int(item.get("page_from") or item.get("page") or 0)
            item_to = int(item.get("page_to") or item_from or 0)
        except (TypeError, ValueError):
            item_from = item_to = 0
        if item_from > 0:
            pages.update(range(item_from, max(item_from, item_to) + 1))
    for chunk_id in case.get("expected_source_chunk_ids") or []:
        chunk_ids.add(str(chunk_id))
    document_ids.discard("")
    chunk_ids.discard("")
    return document_ids, pages, chunk_ids


def _match(case: dict[str, Any], results: list[dict[str, Any]]) -> dict[str, Any]:
    expected_documents, expected_pages, expected_chunks = _targets(case)
    found_documents = {str(item.get("source_document_id") or "") for item in results}
    found_chunks = {str(item.get("chunk_id") or "") for item in results}
    found_pages = {
        int(page)
        for item in results
        for page in (item.get("pages") or [])
        if str(page).isdigit()
    }
    matched_documents = expected_documents & found_documents
    matched_chunks = expected_chunks & found_chunks
    matched_pages = expected_pages & found_pages
    # Match the UI’s stage contract: exact expected chunks are authoritative;
    # page evidence is accepted when a source chunk is not page-addressable.
    passed = bool(
        (expected_chunks and matched_chunks >= expected_chunks)
        or (expected_pages and matched_pages >= expected_pages)
    )
    return {
        "passed": passed,
        "expected_document_count": len(expected_documents),
        "matched_document_count": len(matched_documents),
        "expected_page_count": len(expected_pages),
        "matched_page_count": len(matched_pages),
        "expected_chunk_count": len(expected_chunks),
        "matched_chunk_count": len(matched_chunks),
        "matched_chunk_ids": sorted(matched_chunks),
        "first_expected_chunk_rank": next(
            (index for index, item in enumerate(results, start=1) if str(item.get("chunk_id") or "") in expected_chunks),
            None,
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--existing-corpus-id", required=True)
    parser.add_argument("--dataset-path", action="append", required=True)
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument(
        "--include-structured-lexical",
        action="store_true",
        help="also merge the PostgreSQL table and contextual lexical lanes; still no dense/LLM stages",
    )
    parser.add_argument("--output-path")
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error("--limit must be positive")

    # Imports stay below argument parsing so --help remains usable without the
    # application package path configured.
    from manuals_rag_evals.retrieval_eval import RetrievalEvalCase, score_search_results
    from manuals_rag_retrieval.qdrant_store import QdrantStore
    from manuals_rag_retrieval.query_analysis import analyze_query
    from manuals_rag_retrieval.retriever import (
        _exact_anchor_search,
        merge_retrieval_lanes,
        run_contextual_lexical_search,
        run_sparse_search,
        run_table_lexical_search,
    )

    root = Path.cwd()
    datasets = [(root / path).resolve() for path in args.dataset_path]
    for path in datasets:
        if not path.is_file():
            parser.error(f"dataset does not exist: {path}")
    output_path = Path(args.output_path) if args.output_path else root / "test_reports" / (
        f"sparse_lexical_eval_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.jsonl"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cases: list[tuple[str, dict[str, Any]]] = []
    for dataset in datasets:
        cases.extend((str(dataset.relative_to(root)), case) for case in _read_jsonl(dataset))

    store = QdrantStore()
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    with output_path.open("w", encoding="utf-8") as handle:
        for question_number, (dataset, raw_case) in enumerate(cases, start=1):
            case = RetrievalEvalCase(**raw_case)
            query_started = time.perf_counter()
            sparse_results = run_sparse_search(
                store,
                case.query,
                [args.existing_corpus_id],
                {"is_active": True},
                limit=args.limit,
            )
            results = sparse_results
            if args.include_structured_lexical:
                analysis = analyze_query(case.query)
                table_results = run_table_lexical_search(
                    case.query,
                    [args.existing_corpus_id],
                    {"is_active": True},
                    analysis,
                    limit=args.limit,
                )
                contextual_results = run_contextual_lexical_search(
                    case.query,
                    [args.existing_corpus_id],
                    {"is_active": True},
                    analysis,
                    limit=args.limit,
                )
                exact_lexical_results = _exact_anchor_search(
                    store,
                    case.query,
                    [args.existing_corpus_id],
                    {"is_active": True},
                )
                results = merge_retrieval_lanes(
                    [
                        ("bm25_sparse", case.query, sparse_results),
                        ("table_lexical", case.query, table_results),
                        ("contextual_lexical", case.query, contextual_results),
                        ("exact_lexical", case.query, exact_lexical_results),
                    ],
                    limit=args.limit,
                    rank_fusion=True,
                    lane_weights={
                        "bm25_sparse": 1.0,
                        "table_lexical": 1.2,
                        "contextual_lexical": 1.2,
                        "exact_lexical": 1.5,
                    },
                )
            result_dicts = [result.model_dump(mode="json") for result in results]
            stage_match = _match(raw_case, result_dicts)
            legacy_score = score_search_results(case, result_dicts, top_k=args.limit)
            row = {
                "dataset": dataset,
                "question_number": question_number,
                "case_id": _case_key(raw_case),
                "query": case.query,
                "corpus_id": args.existing_corpus_id,
                "stage_match": stage_match,
                "legacy_score": legacy_score,
                "duration_ms": round((time.perf_counter() - query_started) * 1000, 2),
                "results": result_dicts,
            }
            rows.append(row)
            handle.write(json.dumps(row, default=str) + "\n")
            handle.flush()
            print(
                json.dumps(
                    {
                        "question_number": question_number,
                        "total_questions": len(cases),
                        "case_id": row["case_id"],
                        "passed": stage_match["passed"],
                        "rank": stage_match["first_expected_chunk_rank"],
                        "duration_ms": row["duration_ms"],
                    }
                ),
                flush=True,
            )

    passed = sum(bool(row["stage_match"]["passed"]) for row in rows)
    print(
        json.dumps(
            {
                "event": "summary",
                "corpus_id": args.existing_corpus_id,
                "total_questions": len(rows),
                "passed": passed,
                "failed": len(rows) - passed,
                "score": round(passed / len(rows), 4) if rows else None,
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
                "results_path": str(output_path),
            }
        ),
        flush=True,
    )
    return 0 if passed == len(rows) else 2


if __name__ == "__main__":
    raise SystemExit(main())
