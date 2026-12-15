from __future__ import annotations

from manuals_rag_evals import retrieval_eval


def _chunk(index: int) -> dict:
    return {
        "id": f"chunk-{index}",
        "content": "The motor setting controls the motor speed.",
        "source_document_id": "document-1",
        "document_version_id": "version-1",
        "source_filename": "manual.pdf",
        "title": "Manual",
        "chunk_type": "fact",
        "section_path_text": f"Section {index}",
        "page_from": index,
        "page_to": index,
    }


def test_failure_budget_has_exact_total_and_consecutive_boundaries() -> None:
    budget = retrieval_eval.QuestionGenerationFailureBudget(total_limit=3, consecutive_limit=2)
    budget.record_failure(ValueError("malformed"))
    assert (budget.total_failures, budget.consecutive_failures) == (1, 1)
    budget.record_success()
    assert budget.consecutive_failures == 0
    budget.record_failure(ValueError("transport"))
    assert not budget.exhausted
    budget.record_failure(ValueError("malformed"))
    assert budget.exhausted_reason == "consecutive_failure_budget_exhausted"
    try:
        budget.raise_if_exhausted()
    except retrieval_eval.QuestionGenerationFailureBudgetExceeded as exc:
        assert str(exc) == "consecutive_failure_budget_exhausted"
    else:  # pragma: no cover - assertion guard
        raise AssertionError("exhausted budget did not stop the next call")


def test_generation_stops_at_budget_after_preserving_accepted_cases(monkeypatch) -> None:
    calls = []

    def fake_request(*args, **kwargs):
        calls.append(kwargs.get("trace_event"))
        if len(calls) == 2:
            return ([{"query": "What controls motor speed?", "intent": "fact"}], False)
        raise ValueError("malformed generated response")

    monkeypatch.setattr(retrieval_eval, "_request_generated_queries", fake_request)
    monkeypatch.setattr(
        retrieval_eval,
        "generated_query_source_rejection_reason",
        lambda query, content: None,
    )
    monkeypatch.setattr(retrieval_eval, "chunk_is_queryworthy", lambda chunk, anchors: True)
    monkeypatch.setattr(
        retrieval_eval,
        "_review_generated_query",
        lambda *args, **kwargs: retrieval_eval.GeneratedQueryReview(
            approved=True,
            category="approved",
            feedback="",
        ),
    )
    budget = retrieval_eval.QuestionGenerationFailureBudget(total_limit=2, consecutive_limit=3)
    cases = retrieval_eval.build_eval_cases_from_chunks(
        [_chunk(1), _chunk(2), _chunk(3), _chunk(4)],
        max_cases=4,
        per_chunk_limit=1,
        failure_budget=budget,
    )

    assert len(cases) == 1
    assert cases[0].query == "What controls motor speed?"
    assert budget.total_failures == 2
    assert budget.exhausted_reason == "total_failure_budget_exhausted"
    assert len(calls) == 3  # failure, accepted response, boundary failure; no extra call


def test_zero_acceptance_returns_no_cases_when_budget_exhausts(monkeypatch) -> None:
    calls = 0

    def fake_request(*args, **kwargs):
        nonlocal calls
        calls += 1
        raise ValueError("transport failure")

    monkeypatch.setattr(retrieval_eval, "_request_generated_queries", fake_request)
    monkeypatch.setattr(retrieval_eval, "chunk_is_queryworthy", lambda chunk, anchors: True)
    budget = retrieval_eval.QuestionGenerationFailureBudget(total_limit=2, consecutive_limit=2)
    cases = retrieval_eval.build_eval_cases_from_chunks(
        [_chunk(1), _chunk(2), _chunk(3)],
        max_cases=2,
        per_chunk_limit=1,
        failure_budget=budget,
    )

    assert cases == []
    assert calls == 2
    assert budget.exhausted


def test_reviewer_gate_still_rejects_candidate_before_budget_accounting(monkeypatch) -> None:
    monkeypatch.setattr(
        retrieval_eval,
        "_request_generated_queries",
        lambda *args, **kwargs: ([{"query": "What controls motor speed?", "intent": "fact"}], False),
    )
    monkeypatch.setattr(
        retrieval_eval,
        "generated_query_source_rejection_reason",
        lambda query, content: None,
    )
    monkeypatch.setattr(retrieval_eval, "chunk_is_queryworthy", lambda chunk, anchors: True)
    monkeypatch.setattr(
        retrieval_eval,
        "_review_generated_query",
        lambda *args, **kwargs: retrieval_eval.GeneratedQueryReview(
            approved=False,
            category="reviewer_rejected",
            feedback="not supported",
        ),
    )
    cases = retrieval_eval.build_eval_cases_from_chunks(
        [_chunk(1)],
        max_cases=1,
        per_chunk_limit=1,
        failure_budget=retrieval_eval.QuestionGenerationFailureBudget(2, 2),
    )

    assert cases == []
