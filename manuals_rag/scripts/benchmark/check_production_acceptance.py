#!/usr/bin/env python3
"""Fail-closed production acceptance gate for a frozen Manuals RAG matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


BACKENDS = ("langgraph", "llamaindex")
ARTIFACT_SCHEMA_VERSION = "agentic-retrieval-matrix-v2"
COVERAGE_POLICY_SCHEMA_VERSION = "manuals-rag-production-coverage-policy-v1"
TUNING_MANIFEST_SCHEMA_VERSION = "manuals-rag-tuning-manifest-v1"
REQUIRED_CELLS = (
    "tool_selection",
    "candidate_recall",
    "document_retention",
    "hop_dependencies",
    "evidence_sufficiency",
    "grounded_answer",
    "latency_token_cost",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _valid_sha256(value: str) -> bool:
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict):
            raise ValueError(f"{path}: line {line_number} is not a JSON object")
        records.append(record)
    return records


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return ordered[index]


def _integer(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _adjudication_status(case: dict[str, Any]) -> str:
    value = case.get("adjudication")
    if isinstance(value, dict):
        return str(value.get("status") or "")
    return str(value or "")


def _expected_outcome(case: dict[str, Any]) -> str:
    graph = case.get("expected_evidence_graph")
    if not isinstance(graph, dict):
        return ""
    return str(graph.get("expected_outcome") or "").strip()


def _case_category(case: dict[str, Any]) -> str:
    graph = case.get("expected_evidence_graph")
    if not isinstance(graph, dict):
        return ""
    return str(graph.get("category") or "").strip()


def _manifest_hashes(manifest: dict[str, Any] | None) -> list[str]:
    if not isinstance(manifest, dict):
        return []
    datasets = manifest.get("datasets")
    if not isinstance(datasets, list):
        return []
    hashes: list[str] = []
    for entry in datasets:
        if isinstance(entry, dict):
            value = str(entry.get("sha256") or "").strip().lower()
            if value:
                hashes.append(value)
    return hashes


def _identity(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _reproducibility_report(
    first: dict[str, Any],
    second: dict[str, Any] | None,
    *,
    dataset_sha256: str,
    dataset_ids: list[str],
    dataset_categories: dict[str, str],
    policy: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    raw_policy = policy.get("reproducibility")
    repro_policy = raw_policy if isinstance(raw_policy, dict) else {}
    required = repro_policy.get("required") is True
    blockers: list[str] = []
    report: dict[str, Any] = {
        "required": required,
        "second_artifact_supplied": second is not None,
        "passed": False if required else None,
        "identity_mismatches": [],
        "cell_mismatches": [],
        "category_mismatches": [],
        "latency_violations": [],
    }
    if raw_policy is not None and not isinstance(raw_policy, dict):
        blockers.append("coverage policy reproducibility must be an object")
    elif isinstance(raw_policy, dict) and "required" in raw_policy and not isinstance(
        raw_policy.get("required"), bool
    ):
        blockers.append("coverage policy reproducibility.required must be boolean")
    if required and second is None:
        blockers.append("coverage policy requires a second artifact for reproducibility")
        return report, blockers
    if second is None:
        return report, blockers

    absolute_tolerance = repro_policy.get("max_latency_delta_ms")
    relative_tolerance = repro_policy.get("max_latency_relative_delta")
    if (
        not isinstance(absolute_tolerance, (int, float))
        or isinstance(absolute_tolerance, bool)
        or absolute_tolerance < 0
    ):
        blockers.append("reproducibility policy requires non-negative max_latency_delta_ms")
        absolute_tolerance = 0.0
    if (
        not isinstance(relative_tolerance, (int, float))
        or isinstance(relative_tolerance, bool)
        or relative_tolerance < 0
    ):
        blockers.append("reproducibility policy requires non-negative max_latency_relative_delta")
        relative_tolerance = 0.0
    report["max_latency_delta_ms"] = float(absolute_tolerance)
    report["max_latency_relative_delta"] = float(relative_tolerance)

    first_provenance = first.get("provenance") or {}
    second_provenance = second.get("provenance") or {}
    identity_checks = {
        "artifact_schema_version": (first.get("artifact_schema_version"), second.get("artifact_schema_version")),
        "dataset_sha256": (first.get("dataset_sha256"), second.get("dataset_sha256")),
        "provenance_dataset": (first_provenance.get("dataset"), second_provenance.get("dataset")),
        "corpus_ids": (
            (first_provenance.get("configuration") or {}).get("corpus_ids"),
            (second_provenance.get("configuration") or {}).get("corpus_ids"),
        ),
        "configuration": (first_provenance.get("configuration"), second_provenance.get("configuration")),
        "source": (first_provenance.get("source"), second_provenance.get("source")),
    }
    for name, (left, right) in identity_checks.items():
        if _identity(left) != _identity(right):
            report["identity_mismatches"].append(name)
    if report["identity_mismatches"]:
        blockers.append(
            "reproducibility identity mismatches: " + ", ".join(report["identity_mismatches"])
        )

    second_run_id = str(second.get("run_id") or "")
    if not second_run_id or second_run_id == str(first.get("run_id") or ""):
        blockers.append("reproducibility artifacts must have distinct non-empty run_id values")
    if str(second_provenance.get("run_id") or "") != second_run_id:
        blockers.append("reproducibility artifact run_id is missing or does not match provenance")
    if second.get("complete") is not True or _integer(second.get("process_exit_status")) != 0:
        blockers.append("reproducibility artifact is incomplete or has a nonzero exit status")
    if str(second.get("dataset_sha256") or "") != dataset_sha256:
        blockers.append("reproducibility artifact dataset hash does not match the supplied dataset bytes")

    first_items = first.get("items") if isinstance(first.get("items"), list) else []
    second_items = second.get("items") if isinstance(second.get("items"), list) else []
    if [str(item.get("case_id")) for item in second_items] != dataset_ids:
        blockers.append("reproducibility artifact cases do not exactly match the frozen dataset order")
    first_by_case = {str(item.get("case_id")): item for item in first_items if isinstance(item, dict)}
    second_by_case = {str(item.get("case_id")): item for item in second_items if isinstance(item, dict)}
    for case_id in dataset_ids:
        second_item = second_by_case.get(case_id) or {}
        if str(second_item.get("agent_case_category") or "").strip() != dataset_categories.get(case_id, ""):
            report["category_mismatches"].append(case_id)
        for backend in BACKENDS:
            first_record = (first_by_case.get(case_id) or {}).get(backend) or {}
            second_record = (second_by_case.get(case_id) or {}).get(backend) or {}
            for cell_name in REQUIRED_CELLS:
                first_status = _cell(first_record, cell_name).get("status")
                second_status = _cell(second_record, cell_name).get("status")
                if first_status != second_status:
                    report["cell_mismatches"].append(
                        {"case_id": case_id, "backend": backend, "cell": cell_name,
                         "first": first_status, "second": second_status}
                    )
            first_elapsed = first_record.get("elapsed_ms")
            second_elapsed = second_record.get("elapsed_ms")
            if not all(
                isinstance(value, (int, float)) and not isinstance(value, bool)
                for value in (first_elapsed, second_elapsed)
            ):
                report["latency_violations"].append(
                    {"case_id": case_id, "backend": backend, "reason": "missing_or_malformed"}
                )
                continue
            delta = abs(float(second_elapsed) - float(first_elapsed))
            bound = max(float(absolute_tolerance), abs(float(first_elapsed)) * float(relative_tolerance))
            if delta > bound:
                report["latency_violations"].append(
                    {"case_id": case_id, "backend": backend, "delta_ms": delta, "bound_ms": bound}
                )
    if report["cell_mismatches"]:
        blockers.append(
            f"reproducibility has {len(report['cell_mismatches'])} required-cell result mismatches"
        )
    if report["category_mismatches"]:
        blockers.append(
            f"reproducibility artifact has {len(report['category_mismatches'])} category mismatches"
        )
    if report["latency_violations"]:
        blockers.append(
            f"reproducibility has {len(report['latency_violations'])} latency tolerance violations"
        )
    report["passed"] = not blockers
    return report, blockers


def _referenced_document_ids(case: dict[str, Any]) -> set[str]:
    """Collect authoritative case/evidence references, excluding diagnostic metadata hits."""
    ids: set[str] = set()

    for key in ("source_document_id", "expected_source_document_id"):
        value = str(case.get(key) or "").strip()
        if value:
            ids.add(value)
    for key in ("source_document_ids", "expected_document_ids"):
        ids.update(str(value) for value in case.get(key) or [] if value)

    for item in case.get("expected_evidence") or []:
        if not isinstance(item, dict):
            continue
        for key in ("source_document_id", "expected_source_document_id"):
            value = str(item.get(key) or "").strip()
            if value:
                ids.add(value)
        for key in ("source_document_ids", "expected_document_ids"):
            ids.update(str(value) for value in item.get(key) or [] if value)

    graph = case.get("expected_evidence_graph") or {}
    for node in graph.get("nodes") or []:
        if not isinstance(node, dict):
            continue
        for key in ("source_document_id", "expected_source_document_id"):
            value = str(node.get(key) or "").strip()
            if value:
                ids.add(value)
        for key in ("source_document_ids", "expected_document_ids"):
            ids.update(str(value) for value in node.get(key) or [] if value)
    return ids


def _cell(record: dict[str, Any], name: str) -> dict[str, Any]:
    return dict((((record.get("agent_evaluation") or {}).get("cells") or {}).get(name) or {}))


def evaluate(
    artifact: dict[str, Any],
    dataset: list[dict[str, Any]],
    *,
    dataset_sha256: str,
    coverage_policy: dict[str, Any] | None = None,
    tuning_datasets: list[dict[str, Any]] | None = None,
    tuning_manifest: dict[str, Any] | None = None,
    max_p95_latency_ms: float,
    expected_source_revision: str | None = None,
    second_artifact: dict[str, Any] | None = None,
    dataset_manifest: dict[str, Any] | None = None,
    coverage_policy_sha256: str | None = None,
    tuning_manifest_sha256: str | None = None,
    # Compatibility-only helper input. The production CLI never uses this
    # because unhashed tuning identity cannot satisfy acceptance.
    tuning_document_ids: set[str] | None = None,
    min_cases: int | None = None,
) -> dict[str, Any]:
    blockers: list[str] = []
    provenance = artifact.get("provenance") or {}
    source = provenance.get("source") or {}
    items = artifact.get("items") or []
    by_case = {str(case.get("case_id")): case for case in dataset}
    item_ids = [str(item.get("case_id")) for item in items]
    dataset_ids = [str(case.get("case_id")) for case in dataset]

    policy = coverage_policy if isinstance(coverage_policy, dict) else {}
    if policy.get("schema_version") != COVERAGE_POLICY_SCHEMA_VERSION:
        blockers.append(f"coverage policy schema_version is not {COVERAGE_POLICY_SCHEMA_VERSION}")
    policy_min_cases = _integer(policy.get("minimum_case_count"))
    required_categories_raw = policy.get("required_categories")
    required_categories: dict[str, int] = {}
    required_graph_modes_raw = policy.get("required_graph_modes")
    required_graph_modes: dict[str, int] = {}
    required_outcomes_raw = policy.get("required_outcomes")
    required_outcomes: dict[str, int] = {}
    if policy_min_cases is None or policy_min_cases < 1:
        blockers.append("coverage policy requires a positive minimum_case_count")
        policy_min_cases = min_cases if isinstance(min_cases, int) and min_cases > 0 else 1
    if not isinstance(required_categories_raw, dict) or not required_categories_raw:
        blockers.append("coverage policy requires a non-empty required_categories mapping")
    else:
        for raw_category, raw_minimum in required_categories_raw.items():
            category = str(raw_category or "").strip()
            minimum = _integer(raw_minimum)
            if not category or minimum is None or minimum < 1:
                blockers.append("coverage policy category names must be non-empty with positive minimum counts")
                continue
            required_categories[category] = minimum
    for label, raw_mapping, destination, allowed in (
        ("required_graph_modes", required_graph_modes_raw, required_graph_modes,
         {"single", "parallel", "dependent", "abstain"}),
        ("required_outcomes", required_outcomes_raw, required_outcomes,
         {"answerable", "insufficient"}),
    ):
        if raw_mapping is None:
            continue
        if not isinstance(raw_mapping, dict) or not raw_mapping:
            blockers.append(f"coverage policy {label} must be a non-empty mapping")
            continue
        for raw_name, raw_minimum in raw_mapping.items():
            name = str(raw_name or "").strip()
            minimum = _integer(raw_minimum)
            if name not in allowed or minimum is None or minimum < 1:
                blockers.append(
                    f"coverage policy {label} names must be supported with positive minimum counts"
                )
                continue
            destination[name] = minimum

    if artifact.get("artifact_schema_version") != ARTIFACT_SCHEMA_VERSION:
        blockers.append(f"matrix artifact_schema_version is not {ARTIFACT_SCHEMA_VERSION}")
    run_id = str(artifact.get("run_id") or "")
    if not run_id or str(provenance.get("run_id") or "") != run_id:
        blockers.append("matrix run_id is missing or does not match provenance")

    if artifact.get("complete") is not True or _integer(artifact.get("process_exit_status")) != 0:
        blockers.append("matrix artifact is incomplete or has a nonzero exit status")
    if str(artifact.get("dataset_sha256") or "") != dataset_sha256:
        blockers.append("matrix dataset hash does not match the supplied dataset bytes")
    if item_ids != dataset_ids:
        blockers.append("matrix cases do not exactly match the frozen dataset order")
    if any(not case_id or case_id == "None" for case_id in dataset_ids):
        blockers.append("frozen dataset contains an empty case_id")
    if len(set(dataset_ids)) != len(dataset_ids):
        blockers.append("frozen dataset contains duplicate case_id values")
    expected_keys = [f"{dataset_sha256}:{case_id}" for case_id in dataset_ids]
    launch_dataset = provenance.get("dataset") or {}
    if launch_dataset.get("ordered_case_keys") != expected_keys:
        blockers.append("persisted ordered case keys do not match the frozen dataset")
    if str(launch_dataset.get("sha256") or "") != dataset_sha256:
        blockers.append("launch provenance dataset hash does not match the supplied dataset bytes")
    if _integer(artifact.get("case_count")) != len(dataset):
        blockers.append("matrix case_count does not match the frozen dataset")
    if provenance.get("provenance_complete") is not True or source.get("dirty") is not False:
        blockers.append("source provenance is incomplete or dirty")
    source_revision = str(source.get("revision") or "")
    if not source_revision:
        blockers.append("source revision is missing")
    if expected_source_revision and source_revision != expected_source_revision:
        blockers.append("source revision does not match the expected release revision")
    configuration = provenance.get("configuration")
    required_configuration = {
        "corpus_ids", "backends", "max_hops", "planner", "ollama_url",
        "ollama_embed_url", "ollama_embed_model", "ollama_fast_model",
        "ollama_retrieval_verifier_model", "ollama_answer_model", "qdrant_url",
        "rerank_model", "rerank_device", "result_limit",
        "retrieval_branch_max_workers", "retrieval_qdrant_max_concurrency",
        "case_concurrency",
    }
    if not isinstance(configuration, dict) or any(
        key not in configuration or configuration[key] in (None, "", [])
        for key in required_configuration
    ):
        blockers.append("launch provenance configuration is missing required runtime fields")
    if len(dataset) < policy_min_cases:
        blockers.append(
            f"held-out dataset has {len(dataset)} cases; policy requires at least {policy_min_cases}"
        )

    missing_graph_case_ids: list[str] = []
    missing_outcome_case_ids: list[str] = []
    missing_category_case_ids: list[str] = []
    category_mismatch_case_ids: list[str] = []
    dataset_category_counts: Counter[str] = Counter()
    dataset_graph_mode_counts: Counter[str] = Counter()
    dataset_outcome_counts: Counter[str] = Counter()
    for case in dataset:
        case_id = str(case.get("case_id"))
        graph = case.get("expected_evidence_graph")
        if not isinstance(graph, dict) or not graph:
            missing_graph_case_ids.append(case_id)
        outcome = _expected_outcome(case)
        if not outcome:
            missing_outcome_case_ids.append(case_id)
        else:
            dataset_outcome_counts[outcome] += 1
        if isinstance(graph, dict):
            mode = str(graph.get("mode") or "").strip()
            if mode:
                dataset_graph_mode_counts[mode] += 1
        category = _case_category(case)
        if not category:
            missing_category_case_ids.append(case_id)
        else:
            dataset_category_counts[category] += 1
        item = next((candidate for candidate in items if str(candidate.get("case_id")) == case_id), None)
        if item is not None and str(item.get("agent_case_category") or "").strip() != category:
            category_mismatch_case_ids.append(case_id)
    if missing_graph_case_ids:
        blockers.append(f"{len(missing_graph_case_ids)} cases lack explicit expected_evidence_graph")
    if missing_outcome_case_ids:
        blockers.append(f"{len(missing_outcome_case_ids)} cases lack explicit expected_outcome")
    if missing_category_case_ids:
        blockers.append(f"{len(missing_category_case_ids)} cases lack an explicit non-empty category")
    if category_mismatch_case_ids:
        blockers.append(
            f"{len(category_mismatch_case_ids)} artifact categories do not match the frozen dataset"
        )
    dataset_missing_categories = sorted(set(required_categories) - set(dataset_category_counts))
    underfilled_categories = {
        category: {"actual": dataset_category_counts.get(category, 0), "required": minimum}
        for category, minimum in sorted(required_categories.items())
        if dataset_category_counts.get(category, 0) < minimum
    }
    unexpected_categories = sorted(set(dataset_category_counts) - set(required_categories))
    if dataset_missing_categories:
        blockers.append(
            "coverage policy categories missing from dataset: " + ", ".join(dataset_missing_categories)
        )
    if underfilled_categories:
        blockers.append(
            "coverage policy categories underfilled: "
            + ", ".join(
                f"{category}={state['actual']}/{state['required']}"
                for category, state in underfilled_categories.items()
            )
        )
    if unexpected_categories:
        blockers.append(
            "dataset contains categories not declared by coverage policy: "
            + ", ".join(unexpected_categories)
        )
    underfilled_graph_modes = {
        mode: {"actual": dataset_graph_mode_counts.get(mode, 0), "required": minimum}
        for mode, minimum in sorted(required_graph_modes.items())
        if dataset_graph_mode_counts.get(mode, 0) < minimum
    }
    underfilled_outcomes = {
        outcome: {"actual": dataset_outcome_counts.get(outcome, 0), "required": minimum}
        for outcome, minimum in sorted(required_outcomes.items())
        if dataset_outcome_counts.get(outcome, 0) < minimum
    }
    if underfilled_graph_modes:
        blockers.append(
            "coverage policy graph modes underfilled: "
            + ", ".join(
                f"{mode}={state['actual']}/{state['required']}"
                for mode, state in underfilled_graph_modes.items()
            )
        )
    if underfilled_outcomes:
        blockers.append(
            "coverage policy outcomes underfilled: "
            + ", ".join(
                f"{outcome}={state['actual']}/{state['required']}"
                for outcome, state in underfilled_outcomes.items()
            )
        )

    non_held_out = [str(case.get("case_id")) for case in dataset if case.get("evaluation_split") != "held_out"]
    if non_held_out:
        blockers.append(f"{len(non_held_out)} cases lack evaluation_split=held_out")
    unadjudicated = [
        str(case.get("case_id"))
        for case in dataset
        if _adjudication_status(case) not in {"human_verified", "source_verified"}
    ]
    if unadjudicated:
        blockers.append(f"{len(unadjudicated)} cases lack source/human-verified adjudication")
    supplied_tuning = tuning_datasets if isinstance(tuning_datasets, list) else []
    supplied_hashes = [str(entry.get("sha256") or "").strip().lower() for entry in supplied_tuning]
    manifest_hashes = _manifest_hashes(tuning_manifest)
    if not isinstance(tuning_manifest, dict) or (
        tuning_manifest.get("schema_version") != TUNING_MANIFEST_SCHEMA_VERSION
    ):
        blockers.append(f"tuning manifest schema_version is not {TUNING_MANIFEST_SCHEMA_VERSION}")
    if (
        not manifest_hashes
        or len(manifest_hashes) != len(set(manifest_hashes))
        or any(not _valid_sha256(value) for value in manifest_hashes)
    ):
        blockers.append("tuning manifest requires unique valid sha256 entries")
    if not supplied_tuning:
        blockers.append("no hashed tuning dataset was supplied for document-disjointness verification")
    if any(not _valid_sha256(value) for value in supplied_hashes):
        blockers.append("a supplied tuning dataset has an invalid sha256 identity")
    if sorted(supplied_hashes) != sorted(manifest_hashes):
        blockers.append("supplied tuning dataset hashes do not exactly match the tuning manifest")
    tuning_ids: set[str] = set()
    for entry in supplied_tuning:
        ids = entry.get("document_ids")
        if not isinstance(ids, (set, list, tuple)):
            blockers.append("a supplied tuning dataset lacks extracted document_ids")
            continue
        tuning_ids.update(str(value) for value in ids if value)
    if tuning_document_ids is not None and not supplied_tuning:
        # Preserve diagnostic utility for direct callers, but never let the
        # unhashed compatibility path satisfy the production gate.
        tuning_ids.update(tuning_document_ids)
    held_out_documents = set().union(*(_referenced_document_ids(case) for case in dataset))
    overlap = sorted(held_out_documents & tuning_ids)
    if overlap:
        blockers.append(f"held-out/tuning document overlap contains {len(overlap)} documents")

    adjudication_counts = Counter(_adjudication_status(case) or "missing" for case in dataset)
    human_reviewed_case_count = sum(
        1
        for case in dataset
        if _adjudication_status(case) == "human_verified"
        or (isinstance(case.get("adjudication"), dict) and case["adjudication"].get("human_reviewed") is True)
    )
    reanchor_values = [
        case["adjudication"].get("source_snippet_reanchored")
        for case in dataset
        if isinstance(case.get("adjudication"), dict)
        and "source_snippet_reanchored" in case["adjudication"]
    ]
    manifest_reanchor = (
        dataset_manifest.get("source_snippets_reanchored")
        if isinstance(dataset_manifest, dict)
        else None
    )
    review_requirements_raw = policy.get("review_requirements")
    review_requirements = (
        review_requirements_raw if isinstance(review_requirements_raw, dict) else {}
    )
    if review_requirements_raw is not None and not isinstance(review_requirements_raw, dict):
        blockers.append("coverage policy review_requirements must be an object")
    require_human_reviewed = review_requirements.get("require_human_reviewed") is True
    require_source_reanchor = (
        review_requirements.get("require_source_snippet_reanchored") is True
    )
    if require_human_reviewed and human_reviewed_case_count != len(dataset):
        blockers.append(
            f"coverage policy requires human review for every case; "
            f"{len(dataset) - human_reviewed_case_count} remain"
        )
    fully_reanchored_case_count = sum(value is True for value in reanchor_values)
    if require_source_reanchor and (
        fully_reanchored_case_count != len(dataset) or manifest_reanchor is not True
    ):
        blockers.append(
            "coverage policy requires every source snippet to be reanchored and the "
            "dataset manifest to attest source_snippets_reanchored=true"
        )

    budget_requirements_raw = policy.get("case_budget_requirements")
    budget_requirements = (
        budget_requirements_raw if isinstance(budget_requirements_raw, dict) else {}
    )
    if budget_requirements_raw is not None and not isinstance(budget_requirements_raw, dict):
        blockers.append("coverage policy case_budget_requirements must be an object")
    require_explicit_budgets = budget_requirements.get("require_explicit") is True
    maximum_latency = budget_requirements.get("max_agent_latency_ms")
    maximum_tokens = budget_requirements.get("max_agent_total_tokens")
    invalid_budget_case_ids: list[str] = []
    if require_explicit_budgets:
        if not isinstance(maximum_latency, (int, float)) or isinstance(maximum_latency, bool) or maximum_latency <= 0:
            blockers.append("case budget policy requires a positive max_agent_latency_ms")
        if not isinstance(maximum_tokens, int) or isinstance(maximum_tokens, bool) or maximum_tokens <= 0:
            blockers.append("case budget policy requires a positive max_agent_total_tokens")
        if isinstance(maximum_latency, (int, float)) and not isinstance(maximum_latency, bool) and maximum_latency > 0 \
                and isinstance(maximum_tokens, int) and not isinstance(maximum_tokens, bool) and maximum_tokens > 0:
            for case in dataset:
                metadata = case.get("source_metadata") or {}
                case_latency = metadata.get("max_agent_latency_ms")
                case_tokens = metadata.get("max_agent_total_tokens")
                if (
                    not isinstance(case_latency, (int, float))
                    or isinstance(case_latency, bool)
                    or case_latency <= 0
                    or case_latency > maximum_latency
                    or not isinstance(case_tokens, int)
                    or isinstance(case_tokens, bool)
                    or case_tokens <= 0
                    or case_tokens > maximum_tokens
                ):
                    invalid_budget_case_ids.append(str(case.get("case_id")))
            if invalid_budget_case_ids:
                blockers.append(
                    f"{len(invalid_budget_case_ids)} cases lack explicit budgets within policy maxima"
                )
    if isinstance(dataset_manifest, dict):
        manifest_dataset_hash = str(dataset_manifest.get("output_sha256") or "")
        if manifest_dataset_hash and manifest_dataset_hash != dataset_sha256:
            blockers.append("dataset manifest output_sha256 does not match the supplied dataset bytes")
        manifest_ids = dataset_manifest.get("ordered_case_ids")
        if manifest_ids is not None and manifest_ids != dataset_ids:
            blockers.append("dataset manifest ordered_case_ids do not match the supplied dataset")

    reproducibility, reproducibility_blockers = _reproducibility_report(
        artifact,
        second_artifact,
        dataset_sha256=dataset_sha256,
        dataset_ids=dataset_ids,
        dataset_categories={str(case.get("case_id")): _case_category(case) for case in dataset},
        policy=policy,
    )
    blockers.extend(reproducibility_blockers)

    backend_reports: dict[str, Any] = {}
    for backend in BACKENDS:
        failed_cases: list[str] = []
        category_counts: Counter[str] = Counter()
        category_passes: Counter[str] = Counter()
        citation_failures: list[str] = []
        abstention_failures: list[str] = []
        latencies: list[float] = []
        for item in items:
            case_id = str(item.get("case_id"))
            case = by_case.get(case_id, item)
            category = _case_category(case) or "invalid_missing_category"
            category_counts[category] += 1
            record = item.get(backend) or {}
            cells = [_cell(record, name) for name in REQUIRED_CELLS]
            passed = bool(cells) and all(cell.get("status") == "pass" for cell in cells)
            if passed:
                category_passes[category] += 1
            else:
                failed_cases.append(case_id)

            grounded = _cell(record, "grounded_answer").get("metrics") or {}
            claim_grounding = grounded.get("claim_grounding") or {}
            citations_ok = (
                not grounded.get("invalid_citation_chunks")
                and all(
                    bool(state.get("terms")) and bool(state.get("citation"))
                    for state in claim_grounding.values()
                    if isinstance(state, dict)
                )
            )
            if _expected_outcome(case) == "answerable" and (not claim_grounding or not citations_ok):
                citation_failures.append(case_id)
            if _expected_outcome(case) != "answerable":
                if not bool(grounded.get("insufficient_evidence")):
                    abstention_failures.append(case_id)
            elapsed = record.get("elapsed_ms")
            if isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool):
                latencies.append(float(elapsed))
            else:
                blockers.append(f"{backend}: {case_id} has missing or malformed elapsed_ms")

        backend_missing_categories = sorted(set(required_categories) - set(category_counts))
        failed_categories = sorted(
            category for category, count in category_counts.items() if category_passes[category] != count
        )
        p95 = _percentile(latencies, 0.95)
        if failed_cases:
            blockers.append(f"{backend}: {len(failed_cases)} cases fail one or more required cells")
        if failed_categories:
            blockers.append(f"{backend}: category gates fail for {', '.join(failed_categories)}")
        if citation_failures:
            blockers.append(f"{backend}: {len(citation_failures)} answerable cases fail claim/citation correctness")
        if abstention_failures:
            blockers.append(f"{backend}: {len(abstention_failures)} unanswerable/conflicting cases fail abstention")
        if p95 is None or p95 > max_p95_latency_ms:
            blockers.append(f"{backend}: p95 latency {p95} exceeds {max_p95_latency_ms} ms")
        backend_reports[backend] = {
            "case_count": len(items),
            "passed_case_count": len(items) - len(failed_cases),
            "failed_case_ids": failed_cases,
            "category_counts": dict(category_counts),
            "category_passes": dict(category_passes),
            "failed_categories": failed_categories,
            "missing_categories": backend_missing_categories,
            "citation_failure_case_ids": citation_failures,
            "abstention_failure_case_ids": abstention_failures,
            "p95_latency_ms": p95,
            "max_p95_latency_ms": max_p95_latency_ms,
        }

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "gate": "manuals_rag_production_acceptance_v2",
        "accepted": not blockers,
        "blockers": blockers,
        "coverage_policy": {
            "schema_version": policy.get("schema_version"),
            "sha256": coverage_policy_sha256,
        },
        "dataset": {
            "sha256": dataset_sha256,
            "case_count": len(dataset),
            "minimum_case_count": policy_min_cases,
            "non_held_out_case_count": len(non_held_out),
            "unadjudicated_case_count": len(unadjudicated),
            "tuning_document_overlap": overlap,
            "tuning_dataset_sha256": supplied_hashes,
            "tuning_manifest_sha256": tuning_manifest_sha256,
            "category_counts": dict(dataset_category_counts),
            "required_categories": required_categories,
            "graph_mode_counts": dict(dataset_graph_mode_counts),
            "required_graph_modes": required_graph_modes,
            "underfilled_graph_modes": underfilled_graph_modes,
            "expected_outcome_counts": dict(dataset_outcome_counts),
            "required_outcomes": required_outcomes,
            "underfilled_outcomes": underfilled_outcomes,
            "missing_categories": dataset_missing_categories,
            "underfilled_categories": underfilled_categories,
            "unexpected_categories": unexpected_categories,
            "missing_expected_evidence_graph_case_ids": missing_graph_case_ids,
            "missing_expected_outcome_case_ids": missing_outcome_case_ids,
            "missing_category_case_ids": missing_category_case_ids,
            "category_mismatch_case_ids": category_mismatch_case_ids,
            "adjudication_status_counts": dict(adjudication_counts),
            "human_reviewed_case_count": human_reviewed_case_count,
            "review_requirements": {
                "require_human_reviewed": require_human_reviewed,
                "require_source_snippet_reanchored": require_source_reanchor,
            },
            "case_budget_requirements": {
                "require_explicit": require_explicit_budgets,
                "max_agent_latency_ms": maximum_latency,
                "max_agent_total_tokens": maximum_tokens,
                "invalid_case_ids": invalid_budget_case_ids,
            },
            "source_snippet_reanchor": {
                "manifest_status": manifest_reanchor,
                "case_true_count": sum(value is True for value in reanchor_values),
                "case_false_count": sum(value is False for value in reanchor_values),
                "case_reported_count": len(reanchor_values),
            },
        },
        "source": source,
        "backends": backend_reports,
        "reproducibility": reproducibility,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument(
        "--second-artifact",
        type=Path,
        help="required when the coverage policy requires reproducibility",
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--dataset-manifest", type=Path)
    parser.add_argument("--coverage-policy", type=Path, help="required for production acceptance")
    parser.add_argument(
        "--tuning-dataset", type=Path, action="append", default=[],
        help="repeat for every tuning dataset pinned by the manifest",
    )
    parser.add_argument("--tuning-manifest", type=Path, help="required for production acceptance")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-p95-latency-ms", type=float, default=120000)
    parser.add_argument("--expected-source-revision", required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"refusing to overwrite gate artifact: {args.output}")
    try:
        dataset = _load_jsonl(args.dataset)
        tuning_datasets = []
        for tuning_path in args.tuning_dataset:
            tuning_cases = _load_jsonl(tuning_path)
            tuning_datasets.append({
                "path": str(tuning_path),
                "sha256": _sha256(tuning_path),
                "document_ids": set().union(
                    *(_referenced_document_ids(case) for case in tuning_cases)
                ),
            })
        report = evaluate(
            json.loads(args.artifact.read_text(encoding="utf-8")),
            dataset,
            dataset_sha256=_sha256(args.dataset),
            coverage_policy=(
                json.loads(args.coverage_policy.read_text(encoding="utf-8"))
                if args.coverage_policy else None
            ),
            coverage_policy_sha256=_sha256(args.coverage_policy) if args.coverage_policy else None,
            tuning_datasets=tuning_datasets,
            tuning_manifest=(
                json.loads(args.tuning_manifest.read_text(encoding="utf-8"))
                if args.tuning_manifest else None
            ),
            tuning_manifest_sha256=_sha256(args.tuning_manifest) if args.tuning_manifest else None,
            max_p95_latency_ms=args.max_p95_latency_ms,
            expected_source_revision=args.expected_source_revision,
            second_artifact=(
                json.loads(args.second_artifact.read_text(encoding="utf-8"))
                if args.second_artifact else None
            ),
            dataset_manifest=(
                json.loads(args.dataset_manifest.read_text(encoding="utf-8"))
                if args.dataset_manifest else None
            ),
        )
    except (OSError, json.JSONDecodeError, TypeError, ValueError, AttributeError, KeyError) as exc:
        report = {
            "generated_at": datetime.now(UTC).isoformat(),
            "gate": "manuals_rag_production_acceptance_v2",
            "accepted": False,
            "blockers": [f"unverifiable input: {type(exc).__name__}: {exc}"],
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"accepted": report["accepted"], "blockers": report["blockers"]}, indent=2))
    return 0 if report["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
