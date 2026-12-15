from manuals_rag_retrieval.retrieval_learning import (
    EmpiricalContextualBandit,
    PersistentPolicyAgent,
    build_report,
    records_from_report,
    reward_from_evaluation,
    shadow_recommendation,
)


def _item(action="hybrid", *, passed=True):
    return {
        "case_id": f"case-{action}",
        "query": "Which model supports the pressure setting?",
        "agent_case_category": "single_hop",
        "retrieval_task": "fact_lookup",
        "langgraph": {
            "elapsed_ms": 120,
            "agent_evaluation": {
                "passed": passed,
                "cells": {key: {"status": "pass" if passed else "fail"} for key in ("candidate_recall", "document_retention", "evidence_sufficiency", "grounded_answer")},
                "tool_selection": {"metrics": {"selected": [action]}},
            },
        },
    }


def test_reward_is_bounded_and_inspectable():
    reward = reward_from_evaluation({"passed": True, "cells": {key: {"status": "pass"} for key in ("candidate_recall", "document_retention", "evidence_sufficiency", "grounded_answer")}}, elapsed_ms=100)
    assert -1 <= reward["value"] <= 1
    assert reward["statuses"]["grounded_answer"] == "pass"
    assert "latency" in reward["components"]


def test_policy_learns_observed_action_by_context():
    records = records_from_report({"items": [_item("dense"), _item("dense"), _item("hybrid", passed=False)]})
    policy = EmpiricalContextualBandit()
    policy.fit(records)
    action, scores = policy.recommend(records[0]["context"])
    assert action == "dense"
    assert scores["dense"]["global_observations"] == 2


def test_report_is_explicitly_observational_and_not_ready_for_single_action():
    report = build_report([("fixture.json", {"items": [_item("hybrid")]})])
    assert report["status"] == "not_ready"
    assert report["policy_activation"] == "disabled"
    assert report["counterfactual_supported"] is False
    assert report["comparison"]["evaluation_mode"] == "observational_offline_replay"
    assert any("counterfactual" in note.lower() for note in report["notes"])


def test_trace_strategies_become_hop_transitions():
    item = _item("hybrid")
    item["langgraph"]["trace"] = {
        "plan": {
            "mode": "multi",
            "hops": [
                {"hop_id": "first", "strategy": "sparse"},
                {"hop_id": "recovery", "strategy": "structural"},
            ],
        }
    }
    records = records_from_report({"items": [item]})
    assert [record["action"] for record in records] == ["sparse", "structural"]
    assert [record["context"]["hop_index"] for record in records] == ["0", "1"]
    assert all(record["reward"]["credit_assignment"] == "terminal_reward_per_hop" for record in records)


def test_persistent_policy_agent_updates_and_reloads(tmp_path):
    state_path = tmp_path / "policy.json"
    context = {"category": "single_hop", "query_shape": "short_question"}
    agent = PersistentPolicyAgent(state_path)
    agent.update(context, "dense", 0.8, record_id="case-1")
    agent.update(context, "sparse", -0.4, record_id="case-2")
    reloaded = PersistentPolicyAgent(state_path)
    recommendation, scores = reloaded.recommend(context)
    assert recommendation == "dense"
    assert scores["dense"]["global_observations"] == 1
    assert reloaded.state["version"] == 2


def test_online_training_deduplicates_replay_and_exposes_shadow_state(tmp_path):
    state_path = tmp_path / "policy.json"
    records = records_from_report({"items": [_item("dense"), _item("sparse")]})
    agent = PersistentPolicyAgent(state_path)
    first = agent.train(records)
    second = PersistentPolicyAgent(state_path).train(records)
    assert first["processed"] == 2
    assert second["processed"] == 0
    shadow = shadow_recommendation(state_path, query="Which model supports the pressure setting?")
    assert shadow["policy_version"] == 2
    assert shadow["execution"] == "disabled"
    assert shadow["eligibility"]["eligible"] is False
