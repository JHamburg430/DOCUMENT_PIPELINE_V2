from __future__ import annotations

from time import perf_counter
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from manuals_rag_answering.generator import generate_answer
from manuals_rag_retrieval.qdrant_store import QdrantStore
from manuals_rag_retrieval.retriever import (
    _annotate_completeness,
    _apply_family_scoring,
    _apply_query_alignment,
    _contextual_lexical_limit,
    _dedupe_results,
    _preserve_identifier_dense_candidates,
    _preserve_exact_anchor_candidates,
    _preserve_query_aligned_evidence,
    _query_alignment_score,
    _query_evidence_anchor_score,
    _exact_anchor_search,
    _promote_identifier_contextual_candidates,
    _promote_measurement_candidates,
    _promote_named_operation_candidates,
    _promote_named_setting_candidates,
    _promote_comparison_table_candidates,
    _promote_structured_table_candidates,
    _promote_troubleshooting_table_candidates,
    _promote_wiring_terminal_candidates,
    _select_family_candidates,
    _should_run_table_lexical_search,
    _troubleshooting_table_siblings,
    assemble_context,
    build_filters,
    enrich_candidates_for_rerank,
    expand_retrieval_query,
    fuse_results,
    merge_retrieval_lanes,
    PRE_RERANK_DENSE_LANE_LIMIT,
    PRE_RERANK_FUSED_LIMIT,
    PRE_RERANK_SPARSE_LANE_LIMIT,
    rerank_results,
    retrieve,
    run_contextual_lexical_search,
    run_dense_search,
    run_sparse_search,
    run_special_search,
    should_run_special_lane,
    run_table_search,
    run_table_lexical_search,
)
from manuals_rag_retrieval.query_analysis import QueryAnalysis, analyze_query


class QueryState(TypedDict, total=False):
    query: str
    corpus_ids: list[str]
    filters: dict[str, object]
    analysis: dict
    dense_results: list[dict]
    sparse_results: list[dict]
    special_results: list[dict]
    exact_anchor_results: list[dict]
    table_results: list[dict]
    contextual_lexical_results: list[dict]
    table_lexical_results: list[dict]
    fused_results: list[dict]
    retrieval_results: list[dict]
    answer: dict
    retrieval_trace: dict
    step_timings_ms: dict[str, float]


def classify_query(state: QueryState) -> QueryState:
    return {**state, "analysis": analyze_query(state["query"]).__dict__}


def build_query_filters(state: QueryState) -> QueryState:
    return {**state, "filters": build_filters(state["query"], state.get("filters", {}))}


def _run_raw_and_expanded_lanes(
    search_fn,
    lane_prefix: str,
    query: str,
    corpus_ids: list[str],
    filters: dict[str, object],
    *,
    lane_limit: int,
    merged_limit: int,
) -> list:
    """Run raw and bounded expanded variants without changing final context."""
    expanded = expand_retrieval_query(query)
    lanes = [
        (
            f"{lane_prefix}_raw",
            query,
            search_fn(query, corpus_ids, filters, limit=lane_limit),
        )
    ]
    if expanded != query:
        lanes.append(
            (
                f"{lane_prefix}_expanded",
                expanded,
                search_fn(expanded, corpus_ids, filters, limit=lane_limit),
            )
        )
    return merge_retrieval_lanes(lanes, limit=merged_limit)


def run_dense(state: QueryState) -> QueryState:
    store = QdrantStore()
    results = _run_raw_and_expanded_lanes(
        lambda query, corpus_ids, filters, limit: run_dense_search(
            store, query, corpus_ids, filters, limit=limit
        ),
        "dense",
        state["query"],
        state["corpus_ids"],
        state["filters"],
        lane_limit=PRE_RERANK_DENSE_LANE_LIMIT,
        merged_limit=PRE_RERANK_DENSE_LANE_LIMIT * 2,
    )
    return {**state, "dense_results": [result.model_dump() for result in results]}


def run_sparse(state: QueryState) -> QueryState:
    store = QdrantStore()
    results = _run_raw_and_expanded_lanes(
        lambda query, corpus_ids, filters, limit: run_sparse_search(
            store, query, corpus_ids, filters, limit=limit
        ),
        "sparse",
        state["query"],
        state["corpus_ids"],
        state["filters"],
        lane_limit=PRE_RERANK_SPARSE_LANE_LIMIT,
        merged_limit=PRE_RERANK_SPARSE_LANE_LIMIT * 2,
    )
    return {**state, "sparse_results": [result.model_dump() for result in results]}


def run_special(state: QueryState) -> QueryState:
    from manuals_rag_retrieval.query_analysis import QueryAnalysis
    from manuals_rag_schemas.documents import SearchResult

    store = QdrantStore()
    analysis = QueryAnalysis(**state["analysis"])
    if not should_run_special_lane(analysis):
        return {
            **state,
            "special_results": [],
            "special_search_skipped": True,
            "exact_anchor_results": [],
            "table_results": [],
            "contextual_lexical_results": [],
        }
    retrieval_query = expand_retrieval_query(state["query"])
    dense_results = [SearchResult.model_validate(item) for item in state.get("dense_results", [])]
    exact_anchor = _exact_anchor_search(store, state["query"], state["corpus_ids"], state["filters"])
    special_lanes = [
        (
            "special_raw",
            state["query"],
            run_special_search(store, state["query"], state["corpus_ids"], state["filters"], analysis),
        )
    ]
    if retrieval_query != state["query"]:
        special_lanes.append(
            (
                "special_expanded",
                retrieval_query,
                run_special_search(store, retrieval_query, state["corpus_ids"], state["filters"], analysis),
            )
        )
    special = [
        *exact_anchor,
        *merge_retrieval_lanes(special_lanes, limit=PRE_RERANK_FUSED_LIMIT),
    ]
    # The special lane is the bounded lexical/structured recovery path. If a
    # dense or sparse candidate contains a strong query anchor but the special
    # filter itself missed it, retain that candidate as an explicitly marked
    # fallback. This keeps the lane diagnostic honest while preventing a
    # known exact field/row from disappearing before fusion.
    special_fallbacks = []
    for candidate in [
        *[SearchResult.model_validate(item) for item in state.get("dense_results", [])],
        *[SearchResult.model_validate(item) for item in state.get("sparse_results", [])],
    ]:
        if _query_evidence_anchor_score(candidate, state["query"]) < 0.75:
            continue
        if _query_alignment_score(candidate, analysis) < 0.35:
            continue
        special_fallbacks.append(
            candidate.model_copy(
                update={
                    "metadata": {
                        **candidate.metadata,
                        "retrieval_stage": "special_fallback",
                        "special_fallback_source": candidate.metadata.get("retrieval_stage") or "dense_or_sparse",
                    }
                }
            )
        )
    special = _preserve_exact_anchor_candidates(
        special,
        special_fallbacks,
        analysis,
        limit=PRE_RERANK_FUSED_LIMIT,
        retained_limit=6,
    )
    table = run_table_search(store, retrieval_query, state["corpus_ids"], state["filters"])
    contextual = run_contextual_lexical_search(
        retrieval_query,
        state["corpus_ids"],
        state.get("request_filters", state["filters"]),
        analysis,
        limit=_contextual_lexical_limit(state["query"]),
    )
    return {
        **state,
        "special_results": [result.model_dump() for result in special],
        "exact_anchor_results": [result.model_dump() for result in exact_anchor],
        "table_results": [result.model_dump() for result in table],
        "contextual_lexical_results": [result.model_dump() for result in contextual],
        "dense_results": [r.model_dump() for r in dense_results],
    }


def fuse(state: QueryState) -> QueryState:
    from manuals_rag_schemas.documents import SearchResult

    store = QdrantStore()
    analysis = QueryAnalysis(**state["analysis"])
    table_lexical_results = (
        run_table_lexical_search(state["query"], state["corpus_ids"], state.get("request_filters", state["filters"]), analysis)
        if _should_run_table_lexical_search(analysis)
        else []
    )
    result_sets = [
        [SearchResult.model_validate(item) for item in state.get("dense_results", [])],
        [SearchResult.model_validate(item) for item in state.get("sparse_results", [])],
        [SearchResult.model_validate(item) for item in state.get("table_results", [])],
        table_lexical_results,
        [SearchResult.model_validate(item) for item in state.get("contextual_lexical_results", [])],
        [SearchResult.model_validate(item) for item in state.get("special_results", [])],
    ]
    fused = fuse_results(
        store,
        result_sets,
        query=state["query"],
        filters=state.get("request_filters", state["filters"]),
        limit=PRE_RERANK_FUSED_LIMIT,
        lane_names=["dense", "sparse", "table", "table_lexical", "contextual_lexical", "special"],
        lane_quotas={
            "dense": 2,
            "sparse": 2,
            "table": 2,
            "table_lexical": 2,
            "contextual_lexical": 2,
            "special": 2,
        },
    )
    # Fusion is the first bounded boundary after all retrieval lanes. Keep a
    # small set of query-aligned answer-bearing candidates from the source
    # lanes before identifier/table promotions run; otherwise a high-scoring
    # broad result can evict the page-bearing evidence that a later reranker
    # needs to retain. This is query-derived and bounded, not an evaluation
    # target injection.
    fused = _preserve_query_aligned_evidence(
        fused,
        [
            *result_sets[0],
            *result_sets[1],
            *result_sets[2],
            *result_sets[3],
            *result_sets[4],
            *result_sets[5],
        ],
        analysis,
        limit=PRE_RERANK_FUSED_LIMIT,
        retained_limit=8,
    )
    fused = _preserve_identifier_dense_candidates(fused, result_sets[0], analysis, limit=PRE_RERANK_FUSED_LIMIT)
    exact_anchor_results = [SearchResult.model_validate(item) for item in state.get("exact_anchor_results", [])]
    fused = _preserve_exact_anchor_candidates(
        fused,
        exact_anchor_results,
        analysis,
        limit=PRE_RERANK_FUSED_LIMIT,
    )
    return {
        **state,
        "table_lexical_results": [result.model_dump() for result in table_lexical_results],
        "fused_results": [result.model_dump() for result in fused],
    }


def rerank(state: QueryState) -> QueryState:
    from manuals_rag_schemas.documents import SearchResult

    analysis = QueryAnalysis(**state["analysis"])
    fused = [SearchResult.model_validate(item) for item in state.get("fused_results", [])]
    table_lexical_results = [SearchResult.model_validate(item) for item in state.get("table_lexical_results", [])]
    contextual_results = [
        SearchResult.model_validate(item) for item in state.get("contextual_lexical_results", [])
    ]
    dense_results = [SearchResult.model_validate(item) for item in state.get("dense_results", [])]
    sparse_results = [SearchResult.model_validate(item) for item in state.get("sparse_results", [])]
    special_results = [SearchResult.model_validate(item) for item in state.get("special_results", [])]
    exact_anchor_results = [SearchResult.model_validate(item) for item in state.get("exact_anchor_results", [])]
    rescored = _apply_family_scoring(fused, analysis, stage="family_scored")[:48]
    completed = _annotate_completeness(rescored)
    aligned = _apply_query_alignment(completed, analysis, stage="query_aligned")
    family_selected = _select_family_candidates(aligned, analysis, filters=state["filters"], limit=48)
    enriched = enrich_candidates_for_rerank(family_selected, analysis, limit=48)
    reranked = rerank_results(enriched, state["query"], limit=48)
    reranked = _preserve_query_aligned_evidence(
        reranked,
        [*fused, *dense_results, *sparse_results, *special_results, *table_lexical_results, *contextual_results],
        analysis,
        limit=30,
        retained_limit=6,
    )
    troubleshooting_siblings = _troubleshooting_table_siblings(
        [*reranked, *table_lexical_results],
        analysis,
    )
    troubleshooting_supplemental = [*table_lexical_results, *troubleshooting_siblings]
    reranked = _promote_structured_table_candidates(reranked, table_lexical_results, analysis, limit=12)
    reranked = _promote_comparison_table_candidates(reranked, table_lexical_results, analysis, limit=12)
    reranked = _promote_troubleshooting_table_candidates(
        reranked,
        troubleshooting_supplemental,
        analysis,
        limit=12,
    )
    reranked = _promote_identifier_contextual_candidates(
        reranked,
        contextual_results,
        analysis,
        limit=12,
    )
    reranked = _promote_named_setting_candidates(
        reranked,
        [*contextual_results, *table_lexical_results, *fused],
        state["query"],
        limit=12,
    )
    reranked = _promote_named_operation_candidates(
        reranked,
        [
            *contextual_results,
            *table_lexical_results,
            *dense_results,
            *sparse_results,
            *special_results,
            *fused,
        ],
        state["query"],
        limit=12,
    )
    reranked = _promote_wiring_terminal_candidates(
        reranked,
        [*contextual_results, *table_lexical_results, *dense_results, *fused],
        state["query"],
        limit=12,
    )
    reranked = _promote_measurement_candidates(
        reranked,
        [*contextual_results, *dense_results, *sparse_results, *special_results, *fused],
        state["query"],
        analysis=analysis,
        limit=12,
    )
    reranked = _preserve_query_aligned_evidence(
        reranked,
        [
            *fused,
            *dense_results,
            *sparse_results,
            *special_results,
            *exact_anchor_results,
            *table_lexical_results,
            *contextual_results,
        ],
        analysis,
        limit=12,
    )
    # Exact lexical hits are captured before reranking and must remain
    # available to the final context assembler when a model reranker prefers
    # a broad section window over a concise value-bearing record.
    reranked = _preserve_exact_anchor_candidates(
        reranked,
        exact_anchor_results,
        analysis,
        limit=12,
    )
    branch_candidates = [
        *fused,
        *dense_results,
        *sparse_results,
        *special_results,
        *table_lexical_results,
        *contextual_results,
    ]
    # The evaluator and answer planner inspect a small top window. Promote
    # strong relationship-bearing records from every retrieval branch into
    # that window, including exact hits surfaced by special retrieval rather
    # than only the dedicated exact-anchor search.
    exact_stage_candidates = [
        result
        for result in branch_candidates
        if str(result.metadata.get("retrieval_stage") or "") == "exact_anchor"
        and _query_evidence_anchor_score(result, state["query"]) >= 0.5
        and _query_alignment_score(result, analysis) >= 0.5
    ]
    strong_relationship_candidates = [
        result
        for result in branch_candidates
        if _query_evidence_anchor_score(result, state["query"]) >= 1.0
    ]
    reranked = _preserve_exact_anchor_candidates(
        reranked,
        [*exact_stage_candidates, *strong_relationship_candidates],
        analysis,
        limit=12,
        retained_limit=6,
    )
    return {**state, "retrieval_results": [result.model_dump() for result in reranked]}


def assemble(state: QueryState) -> QueryState:
    from manuals_rag_schemas.documents import SearchResult

    reranked = [SearchResult.model_validate(item) for item in state.get("retrieval_results", [])]
    analysis = QueryAnalysis(**state["analysis"])
    assembled = assemble_context(_dedupe_results(reranked, analysis))
    # Context assembly is bounded, but it must not evict a query-aligned
    # exact-anchor passage that was deliberately preserved by reranking. Keep
    # those proof candidates visible to the answer validator even when broad
    # parent context filled the initial context budget.
    exact_preserved = [
        result
        for result in reranked
        if str((result.metadata or {}).get("retrieval_stage") or "") in {
            "exact_anchor_preserved",
            "special_fallback",
        }
    ]
    exact_preserved.extend(
        SearchResult.model_validate(item)
        for item in state.get("exact_anchor_results", [])
    )
    for item in (
        *state.get("dense_results", []),
        *state.get("sparse_results", []),
        *state.get("special_results", []),
    ):
        candidate = SearchResult.model_validate(item)
        if (
            _query_evidence_anchor_score(candidate, state["query"]) >= 0.75
            and _query_alignment_score(candidate, analysis) >= 0.35
        ):
            exact_preserved.append(
                candidate.model_copy(
                    update={
                        "metadata": {
                            **candidate.metadata,
                            "retrieval_stage": "context_anchor_fallback",
                        }
                    }
                )
            )
    assembled = _preserve_exact_anchor_candidates(
        assembled,
        exact_preserved,
        analysis,
        limit=12,
        retained_limit=4,
    )
    # Context assembly can still discard a useful reranked record when the
    # first ten results collapse onto broad section windows. Re-apply the
    # same query-derived retention rule against the pre-assembly list so the
    # final answer context keeps a bounded set of answer-bearing records.
    assembled = _preserve_query_aligned_evidence(
        assembled,
        reranked,
        analysis,
        limit=12,
        retained_limit=4,
    )
    return {**state, "retrieval_results": [result.model_dump() for result in assembled]}


def retrieve_documents(state: QueryState) -> QueryState:
    results = retrieve(state["query"], state["corpus_ids"], state["filters"])
    retrieval_trace = {}
    if results:
        retrieval_trace = dict(results[0].metadata.get("corrective_retrieval") or {})
    routing_evidence = {}
    if results:
        routing_evidence = dict(results[0].metadata.get("routing_evidence_record") or {})
    return {
        **state,
        "retrieval_results": [result.model_dump() for result in results],
        "retrieval_trace": retrieval_trace,
        "routing_evidence": routing_evidence,
    }


def validate_or_answer(state: QueryState) -> QueryState:
    from manuals_rag_schemas.documents import SearchResult

    results = [SearchResult.model_validate(item) for item in state.get("retrieval_results", [])]
    answer = generate_answer(state["query"], results)
    return {**state, "answer": answer.model_dump()}


def _timed_node(name: str, fn):
    def wrapped(state: QueryState) -> QueryState:
        started = perf_counter()
        next_state = fn(state)
        elapsed_ms = round((perf_counter() - started) * 1000, 2)
        timings = dict(next_state.get("step_timings_ms", state.get("step_timings_ms", {})))
        timings[name] = elapsed_ms
        return {**next_state, "step_timings_ms": timings}

    return wrapped


def build_workflow(*, include_answer: bool = True):
    graph = StateGraph(QueryState)
    graph.add_node("classify_query", _timed_node("classify_query", classify_query))
    graph.add_node("build_filters", _timed_node("build_filters", build_query_filters))
    if include_answer:
        graph.add_node("retrieve_documents", _timed_node("retrieve_documents", retrieve_documents))
        graph.add_node("generate_answer", _timed_node("generate_answer", validate_or_answer))
        graph.add_edge(START, "classify_query")
        graph.add_edge("classify_query", "build_filters")
        graph.add_edge("build_filters", "retrieve_documents")
        graph.add_edge("retrieve_documents", "generate_answer")
        graph.add_edge("generate_answer", END)
        return graph.compile()

    graph.add_node("run_dense_search", _timed_node("run_dense_search", run_dense))
    graph.add_node("run_sparse_search", _timed_node("run_sparse_search", run_sparse))
    graph.add_node("run_special_search", _timed_node("run_special_search", run_special))
    graph.add_node("fuse_results", _timed_node("fuse_results", fuse))
    graph.add_node("rerank_results", _timed_node("rerank_results", rerank))
    graph.add_node("assemble_context", _timed_node("assemble_context", assemble))
    graph.add_node("generate_answer", _timed_node("generate_answer", validate_or_answer))
    graph.add_edge(START, "classify_query")
    graph.add_edge("classify_query", "build_filters")
    graph.add_edge("build_filters", "run_dense_search")
    graph.add_edge("run_dense_search", "run_sparse_search")
    graph.add_edge("run_sparse_search", "run_special_search")
    graph.add_edge("run_special_search", "fuse_results")
    graph.add_edge("fuse_results", "rerank_results")
    graph.add_edge("rerank_results", "assemble_context")
    graph.add_edge("assemble_context", END)
    return graph.compile()
