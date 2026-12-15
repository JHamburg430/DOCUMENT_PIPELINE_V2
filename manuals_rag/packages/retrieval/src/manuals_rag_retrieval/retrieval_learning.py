"""Contextual-bandit learning for retrieval-policy comparison.

The default workflow is deliberately safe: it learns recommendations from
completed evaluation traces, but it never changes the production router and
never claims a causal uplift when the logged trace did not execute the
recommended action.  ``PersistentPolicyAgent`` adds the missing online loop:
transitions are applied one at a time and checkpointed, so a later run can
continue learning instead of rebuilding an ephemeral batch model.
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


ARTIFACT_SCHEMA = "manuals-rag-retrieval-policy-learning-v1"
POLICY_STATE_SCHEMA = "manuals-rag-retrieval-policy-agent-v1"
DEFAULT_ACTIONS = ("hybrid", "broad", "dense", "sparse", "structural", "lexical", "clarify", "abstain")
SCORED_CELLS = ("candidate_recall", "document_retention", "evidence_sufficiency", "grounded_answer")


def _as_bool(value: Any) -> bool:
    return value is True or str(value).strip().lower() in {"1", "true", "yes", "pass", "passed"}


def _cell_status(value: Any) -> str:
    if isinstance(value, dict):
        value = value.get("status") or value.get("final_status")
    return str(value or "").strip().lower()


def _observed_action(evaluation: dict[str, Any]) -> str | None:
    cells = evaluation.get("cells") if isinstance(evaluation.get("cells"), dict) else evaluation
    tool = cells.get("tool_selection") or evaluation.get("tool_selection") or {}
    metrics = tool.get("metrics") if isinstance(tool, dict) else {}
    selected = metrics.get("selected") if isinstance(metrics, dict) else None
    if isinstance(selected, str):
        selected = [selected]
    if not isinstance(selected, list) or not selected:
        selected = evaluation.get("selected_tools") or evaluation.get("actions")
    if isinstance(selected, str):
        selected = [selected]
    names = [str(item).strip().lower() for item in (selected or []) if str(item).strip()]
    if not names:
        return None
    if "hybrid" in names or len(names) > 1:
        return "hybrid"
    aliases = {"bm25": "sparse", "keyword": "sparse", "vector": "dense", "semantic": "dense"}
    return aliases.get(names[0], names[0])


def _normalize_action(value: Any) -> str | None:
    action = str(value or "").strip().lower()
    if not action:
        return None
    return {
        "bm25": "sparse",
        "keyword": "sparse",
        "vector": "dense",
        "semantic": "dense",
    }.get(action, action)


def _query_shape(query: str) -> str:
    text = str(query or "").strip()
    if not text:
        return "empty"
    if "?" in text and len(text.split()) <= 10:
        return "short_question"
    if len(text.split()) <= 18:
        return "standard_question"
    return "long_question"


def context_from_item(
    item: dict[str, Any],
    *,
    backend: str = "",
    hop_index: int | None = None,
    plan_mode: str = "",
) -> dict[str, str]:
    query = str(item.get("query") or item.get("question") or "")
    category = str(item.get("agent_case_category") or item.get("category") or "unknown").strip().lower()
    task = str(item.get("retrieval_task") or item.get("task") or "unknown").strip().lower()
    lowered = query.lower()
    context = {
        "category": category or "unknown",
        "retrieval_task": task or "unknown",
        "query_shape": _query_shape(query),
        "backend": str(backend or "unknown").strip().lower(),
        "multi_hop": "multi" if any(token in lowered for token in ("compare", "difference", "between", "and then", "both")) else "single",
        "has_model_anchor": "model_anchor" if re.search(r"\b[a-z]{1,8}\d{2,}[a-z0-9-]*\b", lowered) else "no_model_anchor",
    }
    if hop_index is not None:
        context["hop_index"] = str(max(0, int(hop_index)))
    if plan_mode:
        context["plan_mode"] = str(plan_mode).strip().lower()
    return context


def _trace_actions(result: dict[str, Any]) -> list[tuple[int, str, str]]:
    """Return the actually executed plan strategies in hop order.

    Evaluator ``tool_selection`` is a useful fallback, but the controller's
    trace is the authoritative action log.  Keeping hop index and mode lets
    the learner distinguish an initial action from a recovery action without
    pretending that a terminal score is a per-hop human label.
    """
    trace = result.get("trace") if isinstance(result, dict) else None
    plan = trace.get("plan") if isinstance(trace, dict) else None
    hops = plan.get("hops") if isinstance(plan, dict) else None
    if not isinstance(hops, list):
        return []
    actions: list[tuple[int, str, str]] = []
    for index, hop in enumerate(hops):
        if not isinstance(hop, dict):
            continue
        action = _normalize_action(hop.get("strategy"))
        if action:
            actions.append((index, action, str(plan.get("mode") or "single")))
    return actions


def reward_from_evaluation(evaluation: dict[str, Any], *, elapsed_ms: float = 0) -> dict[str, Any]:
    """Return a bounded reward with inspectable components.

    The reward is a release-oriented proxy, not a human preference reward.
    Correct evidence and groundedness dominate; latency only nudges the score.
    """
    cells = evaluation.get("cells") if isinstance(evaluation, dict) else {}
    cells = cells if isinstance(cells, dict) else evaluation
    components: dict[str, float] = {}
    statuses = {}
    for key in SCORED_CELLS:
        status = _cell_status(cells.get(key)) if isinstance(cells, dict) else ""
        statuses[key] = status or "missing"
        components[key] = 1.0 if status == "pass" else -1.0 if status in {"fail", "error"} else 0.0
    latency = max(0.0, float(elapsed_ms or 0))
    components["latency"] = -min(latency / 10000.0, 1.0)
    if _as_bool(evaluation.get("passed")):
        components["overall"] = 0.5
    else:
        components["overall"] = 0.0
    raw = sum(components.values()) / 5.5
    return {
        "value": round(max(-1.0, min(1.0, raw)), 6),
        "components": {key: round(value, 6) for key, value in components.items()},
        "statuses": statuses,
        "elapsed_ms": round(latency, 3),
    }


def records_from_report(report: dict[str, Any], *, source: str = "") -> list[dict[str, Any]]:
    items = report.get("items") or report.get("records") or report.get("rows") or []
    records: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        backend_items = [("", item)]
        if isinstance(item.get("baseline"), dict) or isinstance(item.get("langgraph"), dict) or isinstance(item.get("llamaindex"), dict):
            backend_items = [(name, item.get(name) or {}) for name in ("baseline", "langgraph", "llamaindex") if isinstance(item.get(name), dict)]
        for backend, result in backend_items:
            evaluation = result.get("agent_evaluation") if isinstance(result, dict) else None
            if not isinstance(evaluation, dict):
                evaluation = item.get("agent_evaluation") if isinstance(item.get("agent_evaluation"), dict) else {}
            trace_actions = _trace_actions(result)
            fallback_action = _normalize_action(_observed_action(evaluation))
            if not trace_actions and not fallback_action:
                continue
            reward = reward_from_evaluation(evaluation, elapsed_ms=result.get("elapsed_ms", item.get("elapsed_ms", 0)))
            actions = trace_actions or [(0, fallback_action, "single")]
            for hop_index, action, plan_mode in actions:
                records.append({
                    "record_id": f"{item.get('case_id') or item.get('id') or index}:{backend or 'single'}:hop-{hop_index}",
                    "source": source,
                    "case_id": str(item.get("case_id") or item.get("id") or index),
                    "query": str(item.get("query") or item.get("question") or ""),
                    "action": action,
                    "context": context_from_item(item, backend=backend, hop_index=hop_index, plan_mode=plan_mode),
                    "reward": {**reward, "credit_assignment": "terminal_reward_per_hop"},
                })
    return records


def _context_key(context: dict[str, str]) -> str:
    return "|".join(f"{key}={context.get(key, '')}" for key in sorted(context))


class EmpiricalContextualBandit:
    """Small, deterministic contextual policy suitable for offline shadowing."""

    def __init__(self, actions: Iterable[str] = DEFAULT_ACTIONS) -> None:
        self.actions = tuple(dict.fromkeys(str(action) for action in actions))
        self.global_stats: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
        self.context_stats: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0.0, 0.0])

    def fit(self, records: Iterable[dict[str, Any]]) -> None:
        for record in records:
            action = str(record.get("action") or "")
            if not action:
                continue
            reward = float((record.get("reward") or {}).get("value", 0.0))
            self.global_stats[action][0] += reward
            self.global_stats[action][1] += 1.0
            self.context_stats[(_context_key(record.get("context") or {}), action)][0] += reward
            self.context_stats[(_context_key(record.get("context") or {}), action)][1] += 1.0

    def score(self, context: dict[str, str], action: str) -> dict[str, float]:
        key = _context_key(context)
        context_sum, context_count = self.context_stats.get((key, action), [0.0, 0.0])
        global_sum, global_count = self.global_stats.get(action, [0.0, 0.0])
        # Shrink sparse context estimates toward the action's global estimate.
        total = context_count + 2.0
        mean = (context_sum + 2.0 * (global_sum / global_count if global_count else 0.0)) / total
        uncertainty = 1.0 / math.sqrt(total)
        return {"mean": round(mean, 6), "uncertainty": round(uncertainty, 6), "observations": int(context_count), "global_observations": int(global_count)}

    def recommend(self, context: dict[str, str]) -> tuple[str | None, dict[str, dict[str, float]]]:
        scores = {action: self.score(context, action) for action in self.actions}
        observed = [action for action, score in scores.items() if score["global_observations"] > 0]
        if not observed:
            return None, scores
        return max(observed, key=lambda action: (scores[action]["mean"], scores[action]["observations"], action)), scores


class PersistentPolicyAgent:
    """An online, checkpointed contextual bandit used as the RL shadow agent.

    This is intentionally a bounded policy learner rather than an LLM fine-tune:
    the action is a retrieval strategy, the terminal evaluation is the reward,
    and updates are incremental.  It is safe to run beside production because
    ``recommend`` is read-only and callers must explicitly opt into execution.
    """

    def __init__(self, state_path: Path, actions: Iterable[str] = DEFAULT_ACTIONS) -> None:
        self.state_path = Path(state_path)
        self.actions = tuple(dict.fromkeys(str(action) for action in actions))
        self.state = self._load()

    def _empty(self) -> dict[str, Any]:
        return {
            "schema": POLICY_STATE_SCHEMA,
            "version": 0,
            "updated_at": None,
            "updates": 0,
            "actions": list(self.actions),
            "global": {},
            "contexts": {},
            "seen_record_ids": [],
            "last_updates": [],
        }

    def _load(self) -> dict[str, Any]:
        try:
            payload = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return self._empty()
        if not isinstance(payload, dict) or payload.get("schema") != POLICY_STATE_SCHEMA:
            return self._empty()
        payload.setdefault("global", {})
        payload.setdefault("contexts", {})
        payload.setdefault("seen_record_ids", [])
        payload.setdefault("last_updates", [])
        return payload

    @staticmethod
    def _bucket() -> dict[str, float]:
        return {"sum": 0.0, "count": 0.0}

    def _persist(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=f".{self.state_path.name}.", suffix=".tmp", dir=str(self.state_path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(self.state, handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.state_path)
        finally:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass

    def update(self, context: dict[str, str], action: str, reward: float, *, record_id: str = "") -> dict[str, Any]:
        action = _normalize_action(action) or ""
        if action not in self.actions:
            raise ValueError(f"Unknown policy action: {action}")
        value = max(-1.0, min(1.0, float(reward)))
        key = _context_key(context)
        global_bucket = self.state["global"].setdefault(action, self._bucket())
        context_bucket = self.state["contexts"].setdefault(key, {}).setdefault(action, self._bucket())
        for bucket in (global_bucket, context_bucket):
            bucket["sum"] = round(float(bucket.get("sum", 0.0)) + value, 8)
            bucket["count"] = float(bucket.get("count", 0.0)) + 1.0
        self.state["updates"] = int(self.state.get("updates", 0)) + 1
        self.state["version"] = int(self.state.get("version", 0)) + 1
        self.state["updated_at"] = datetime.now(timezone.utc).isoformat()
        self.state["last_updates"] = [
            {"record_id": record_id, "action": action, "reward": round(value, 6), "context": context},
            *(self.state.get("last_updates") or [])[:49],
        ]
        self._persist()
        return {"version": self.state["version"], "updates": self.state["updates"], "action": action, "reward": round(value, 6)}

    def recommend(self, context: dict[str, str]) -> tuple[str | None, dict[str, dict[str, float]]]:
        key = _context_key(context)
        context_buckets = self.state.get("contexts", {}).get(key, {})
        scores: dict[str, dict[str, float]] = {}
        for action in self.actions:
            local = context_buckets.get(action) or self._bucket()
            global_bucket = self.state.get("global", {}).get(action) or self._bucket()
            local_count = float(local.get("count", 0.0))
            global_count = float(global_bucket.get("count", 0.0))
            global_mean = float(global_bucket.get("sum", 0.0)) / global_count if global_count else 0.0
            mean = (float(local.get("sum", 0.0)) + 2.0 * global_mean) / (local_count + 2.0)
            scores[action] = {
                "mean": round(mean, 6),
                "uncertainty": round(1.0 / math.sqrt(local_count + 2.0), 6),
                "observations": int(local_count),
                "global_observations": int(global_count),
            }
        observed = [action for action, score in scores.items() if score["global_observations"] > 0]
        if not observed:
            return None, scores
        return max(observed, key=lambda action: (scores[action]["mean"], scores[action]["observations"], action)), scores

    def train(self, records: Iterable[dict[str, Any]], *, checkpoint_every: int = 25) -> dict[str, Any]:
        processed = 0
        checkpoints = []
        for record in records:
            record_id = str(record.get("record_id") or "")
            if record_id and record_id in self.state.get("seen_record_ids", []):
                continue
            reward = float((record.get("reward") or {}).get("value", 0.0))
            self.update(record.get("context") or {}, str(record.get("action") or ""), reward, record_id=record_id)
            if record_id:
                self.state["seen_record_ids"] = [
                    *self.state.get("seen_record_ids", []),
                    record_id,
                ][-100000:]
                self._persist()
            processed += 1
            if checkpoint_every and processed % checkpoint_every == 0:
                checkpoints.append({"processed": processed, "version": self.state["version"]})
        if processed and (not checkpoints or checkpoints[-1]["processed"] != processed):
            checkpoints.append({"processed": processed, "version": self.state["version"]})
        return {"processed": processed, "version": self.state["version"], "updates": self.state["updates"], "checkpoints": checkpoints}


def load_policy_agent(state_path: Path) -> PersistentPolicyAgent:
    return PersistentPolicyAgent(state_path)


def shadow_recommendation(
    state_path: Path,
    *,
    query: str,
    category: str = "live_query",
    retrieval_task: str = "agentic_retrieval",
    backend: str = "",
) -> dict[str, Any]:
    context = context_from_item({"query": query, "agent_case_category": category, "retrieval_task": retrieval_task}, backend=backend, hop_index=0)
    agent = load_policy_agent(state_path)
    action, scores = agent.recommend(context)
    observed_actions = sum(1 for value in agent.state.get("global", {}).values() if float(value.get("count", 0.0)) > 0)
    updates = int(agent.state.get("updates", 0))
    return {
        "mode": "shadow",
        "recommendation": action,
        "context": context,
        "scores": scores,
        "policy_schema": POLICY_STATE_SCHEMA,
        "policy_version": int(agent.state.get("version", 0)),
        "updates": updates,
        "eligibility": {
            "eligible": updates >= 20 and observed_actions >= 2,
            "minimum_updates": 20,
            "minimum_observed_actions": 2,
            "observed_actions": observed_actions,
        },
        "execution": "disabled",
    }


def compare_records(records: list[dict[str, Any]], policy: EmpiricalContextualBandit) -> dict[str, Any]:
    agreement = 0
    agreement_rewards: list[float] = []
    other_rewards: list[float] = []
    recommendations: list[dict[str, Any]] = []
    for record in records:
        recommended, scores = policy.recommend(record.get("context") or {})
        observed = record.get("action")
        reward = float((record.get("reward") or {}).get("value", 0.0))
        same = recommended == observed
        agreement += int(same)
        (agreement_rewards if same else other_rewards).append(reward)
        recommendations.append({"record_id": record.get("record_id"), "observed_action": observed, "recommended_action": recommended, "agreement": same, "observed_reward": reward, "scores": scores})
    count = len(records)
    return {
        "evaluation_mode": "observational_offline_replay",
        "counterfactual_supported": False,
        "recommendation_coverage": round(agreement / count, 6) if count else 0.0,
        "comparable_records": agreement,
        "record_count": count,
        "observed_reward_when_agreeing": round(sum(agreement_rewards) / len(agreement_rewards), 6) if agreement_rewards else None,
        "observed_reward_when_disagreeing": round(sum(other_rewards) / len(other_rewards), 6) if other_rewards else None,
        "recommendations": recommendations,
    }


def build_report(
    reports: Iterable[tuple[str, dict[str, Any]]],
    *,
    max_records: int | None = None,
    state_path: Path | None = None,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    sources = []
    for source, report in reports:
        sources.append(source)
        records.extend(records_from_report(report, source=source))
    if max_records and len(records) > max_records:
        records = records[-max_records:]
    policy = EmpiricalContextualBandit()
    policy.fit(records)
    online_training = None
    if state_path is not None:
        online_training = PersistentPolicyAgent(state_path).train(records)
    comparison = compare_records(records, policy)
    action_summary = {}
    for action in policy.actions:
        stats = policy.global_stats.get(action, [0.0, 0.0])
        action_summary[action] = {"observations": int(stats[1]), "mean_reward": round(stats[0] / stats[1], 6) if stats[1] else None}
    observed_actions = [action for action, summary in action_summary.items() if summary["observations"]]
    ready = len(observed_actions) >= 2 and len(records) >= 20
    now = datetime.now(timezone.utc).isoformat()
    return {
        "artifact_schema": ARTIFACT_SCHEMA,
        "generated_at": now,
        "status": "ready_for_shadow_review" if ready else "not_ready",
        "policy_activation": "disabled",
        "evaluation_mode": "observational_offline_replay",
        "counterfactual_supported": False,
        "learning": {
            "algorithm": "persistent_contextual_bandit",
            "training_mode": "online_replay_with_terminal_reward_credit",
            "state_path": str(state_path) if state_path is not None else None,
            "online_training": online_training,
        },
        "source_reports": sources,
        "record_count": len(records),
        "observed_action_count": len(observed_actions),
        "action_summary": action_summary,
        "comparison": {key: value for key, value in comparison.items() if key != "recommendations"},
        "recommendations": comparison["recommendations"][-100:],
        "notes": [
            "This is a parallel shadow workflow; production routing was not changed.",
            "Observed rewards are proxies from evaluation cells, not human preference labels.",
            "No causal uplift is reported because counterfactual actions were not executed.",
            "Collect at least two observed actions and 20 scored records before shadow review.",
        ],
    }


def discover_reports(test_reports_dir: Path, *, limit: int = 20) -> list[tuple[str, dict[str, Any]]]:
    paths = sorted(test_reports_dir.glob("agent_evaluation_matrix_*.json"), key=lambda path: path.stat().st_mtime if path.exists() else 0, reverse=True)
    latest = test_reports_dir / "agent_evaluation_matrix_latest.json"
    if latest.exists():
        paths.insert(0, latest)
    seen: set[str] = set()
    discovered = []
    for path in paths:
        if path.name.endswith(".launch.json") or path.name.endswith(".partial.json"):
            continue
        key = str(path.resolve())
        if key in seen:
            continue
        seen.add(key)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict) and isinstance(payload.get("items") or payload.get("records") or payload.get("rows"), list):
            discovered.append((str(path), payload))
        if len(discovered) >= limit:
            break
    return discovered


def build_report_from_directory(
    test_reports_dir: Path,
    *,
    report_limit: int = 20,
    max_records: int | None = None,
    state_path: Path | None = None,
) -> dict[str, Any]:
    return build_report(
        discover_reports(test_reports_dir, limit=report_limit),
        max_records=max_records,
        state_path=state_path,
    )
