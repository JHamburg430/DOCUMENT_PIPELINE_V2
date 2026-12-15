import json

from manuals_rag_common.prompt_registry import build_prompt_record, prompt_catalog


def test_prompt_record_uses_template_without_populated_runtime_values():
    record = build_prompt_record(
        purpose="relevance_review",
        model="test-model",
        messages=[
            {"role": "system", "content": "Review evidence."},
            {"role": "user", "content": "Question: secret question\nEvidence: secret passage"},
        ],
        json_mode=True,
    )

    assert "secret" not in record["template"]
    assert "{{query}}" in record["template"]
    assert {item["name"] for item in record["variables"]} >= {"query", "evidence"}


def test_prompt_catalog_deduplicates_calls_and_keeps_unobserved_definitions():
    record = build_prompt_record(
        purpose="react_agent.plan_action",
        model="test-model",
        messages=[{"role": "user", "content": "runtime input"}],
    )
    catalog = prompt_catalog([
        {"kind": "chat_request", "ts": "2026-11-03T00:00:00Z", "model": "test-model", "prompt_record": record},
        {"kind": "chat_request", "ts": "2026-11-03T00:00:01Z", "model": "test-model", "prompt_record": record},
    ])

    observed = next(item for item in catalog if item["purpose"] == "react_agent.plan_action")
    assert observed["observed_count"] == 2
    assert any(item["purpose"] == "final_answer" and item["observed_count"] == 0 for item in catalog)


def test_latest_values_extract_structured_answer_and_question_inputs():
    record = build_prompt_record(
        purpose="react_agent.evidence_gate",
        model="test-model",
        request_id="run-123",
        messages=[
            {"role": "system", "content": "Verify the answer."},
            {
                "role": "user",
                "content": json.dumps({
                    "question": "Which release is ready?",
                    "answer": "Yes—ready for controlled Linux update and model-discovery testing.",
                    "passages": [{"chunk_id": "release", "content": "Linux 2026.11.3.2"}],
                }),
            },
        ],
    )

    catalog = prompt_catalog([
        {"kind": "chat_request", "ts": "2026-11-03T00:00:00Z", "prompt_record": record},
    ], include_values=True)
    observed = next(item for item in catalog if item["purpose"] == "react_agent.evidence_gate")
    assert observed["runtime_values"]["query"] == "Which release is ready?"
    assert observed["runtime_values"]["answer"].startswith("Yes—ready")
