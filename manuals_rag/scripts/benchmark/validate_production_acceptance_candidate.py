#!/usr/bin/env python3
"""Fail closed on structural or review-readiness defects in the v118 packet."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _documents(case: dict[str, Any]) -> set[str]:
    values = {str(case.get("source_document_id") or "")}
    for evidence in case.get("expected_evidence") or []:
        if isinstance(evidence, dict):
            values.add(str(evidence.get("source_document_id") or ""))
    for node in (case.get("expected_evidence_graph") or {}).get("nodes") or []:
        if isinstance(node, dict):
            values.update(str(value) for value in node.get("expected_document_ids") or [])
    return {value for value in values if value}


def validate(repo: Path, *, require_reviewed: bool = False) -> dict[str, Any]:
    manifest_path = repo / "tests/fixtures/heldout_retrieval_eval_production_v118_candidate_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    candidate_path = repo / manifest["candidate"]["path"]
    policy_path = repo / manifest["coverage_policy"]["path"]
    tuning_manifest_path = repo / manifest["tuning_manifest"]["path"]
    worksheet_path = repo / manifest["review_worksheet"]["path"]
    audit_path = repo / manifest["audit"]["path"]
    candidate = _jsonl(candidate_path)
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    tuning_manifest = json.loads(tuning_manifest_path.read_text(encoding="utf-8"))
    worksheet = _jsonl(worksheet_path)
    blockers: list[str] = []

    pinned = {
        "candidate": (candidate_path, manifest["candidate"]["sha256"]),
        "coverage_policy": (policy_path, manifest["coverage_policy"]["sha256"]),
        "tuning_manifest": (tuning_manifest_path, manifest["tuning_manifest"]["sha256"]),
        "review_worksheet": (worksheet_path, manifest["review_worksheet"]["sha256"]),
        "audit": (audit_path, manifest["audit"]["sha256"]),
    }
    for label, (path, expected) in pinned.items():
        actual = _sha256(path)
        if actual != expected:
            blockers.append(f"{label} hash mismatch: expected {expected}, got {actual}")

    case_ids = [str(case.get("case_id") or "") for case in candidate]
    if len(candidate) != manifest["candidate"]["case_count"]:
        blockers.append("candidate count differs from manifest")
    if case_ids != manifest.get("ordered_case_ids"):
        blockers.append("candidate order differs from manifest")
    if any(not case_id for case_id in case_ids) or len(case_ids) != len(set(case_ids)):
        blockers.append("candidate case IDs are empty or duplicated")
    if [str(row.get("case_id") or "") for row in worksheet] != case_ids:
        blockers.append("review worksheet does not exactly match candidate order")

    categories: Counter[str] = Counter()
    modes: Counter[str] = Counter()
    outcomes: Counter[str] = Counter()
    pending_review: list[str] = []
    missing_reanchor: list[str] = []
    invalid_budgets: list[str] = []
    invalid_evidence: list[str] = []
    dependency_review: list[str] = []
    negative_review: list[str] = []
    for case in candidate:
        case_id = str(case.get("case_id") or "")
        graph = case.get("expected_evidence_graph")
        if not isinstance(graph, dict):
            invalid_evidence.append(case_id)
            continue
        category = str(graph.get("category") or "")
        mode = str(graph.get("mode") or "")
        outcome = str(graph.get("expected_outcome") or "")
        categories[category] += 1
        modes[mode] += 1
        outcomes[outcome] += 1
        metadata = case.get("source_metadata") or {}
        if (
            metadata.get("max_agent_latency_ms") != policy["case_budget_requirements"]["max_agent_latency_ms"]
            or metadata.get("max_agent_total_tokens") != policy["case_budget_requirements"]["max_agent_total_tokens"]
        ):
            invalid_budgets.append(case_id)
        adjudication = case.get("adjudication") or {}
        if adjudication.get("human_reviewed") is not True:
            pending_review.append(case_id)
        if adjudication.get("source_snippet_reanchored") is not True:
            missing_reanchor.append(case_id)
        if mode == "dependent" and adjudication.get("human_reviewed") is not True:
            dependency_review.append(case_id)
        if outcome == "insufficient" and adjudication.get("human_reviewed") is not True:
            negative_review.append(case_id)
        if outcome == "answerable":
            evidence = case.get("expected_evidence") or []
            nodes = graph.get("nodes") or []
            if not evidence or not nodes or not graph.get("answer_requires"):
                invalid_evidence.append(case_id)
                continue
            for item in evidence:
                if not all(item.get(key) not in (None, "", []) for key in (
                    "chunk_id", "source_document_id", "document_version_id", "snippet",
                    "expected_terms", "source_content_sha256",
                )):
                    invalid_evidence.append(case_id)
                    break
        elif outcome == "insufficient":
            if mode != "abstain" or graph.get("answer_requires") or case.get("expected_source_chunk_ids"):
                invalid_evidence.append(case_id)
        else:
            invalid_evidence.append(case_id)

    for category, minimum in policy["required_categories"].items():
        if categories[category] < minimum:
            blockers.append(f"category {category} underfilled: {categories[category]}/{minimum}")
    for mode, minimum in policy["required_graph_modes"].items():
        if modes[mode] < minimum:
            blockers.append(f"graph mode {mode} underfilled: {modes[mode]}/{minimum}")
    for outcome, minimum in policy["required_outcomes"].items():
        if outcomes[outcome] < minimum:
            blockers.append(f"outcome {outcome} underfilled: {outcomes[outcome]}/{minimum}")
    if len(candidate) < policy["minimum_case_count"]:
        blockers.append("candidate is below minimum_case_count")
    if invalid_budgets:
        blockers.append(f"{len(invalid_budgets)} cases lack exact explicit token/latency budgets")
    if invalid_evidence:
        blockers.append(f"{len(set(invalid_evidence))} cases have malformed evidence contracts")

    tuning_docs: set[str] = set()
    tuning_hash_drift: list[str] = []
    for entry in tuning_manifest.get("datasets") or []:
        path = repo / entry["path"]
        if _sha256(path) != entry["sha256"]:
            tuning_hash_drift.append(entry["path"])
        rows = _jsonl(path)
        tuning_docs.update(set().union(*(_documents(row) for row in rows)) if rows else set())
    overlap = sorted(set().union(*(_documents(case) for case in candidate)) & tuning_docs)
    if tuning_hash_drift:
        blockers.append("tuning dataset hash drift: " + ", ".join(tuning_hash_drift))
    if overlap:
        blockers.append(f"held-out/tuning document overlap: {overlap}")

    worksheet_pending = [str(row.get("case_id")) for row in worksheet if row.get("review_status") != "approved"]
    review_blockers = {
        "human_review_pending_case_ids": pending_review,
        "source_reanchor_pending_case_ids": missing_reanchor,
        "dependency_relationship_review_case_ids": dependency_review,
        "negative_absence_review_case_ids": negative_review,
        "worksheet_pending_case_ids": worksheet_pending,
    }
    if require_reviewed:
        if pending_review:
            blockers.append(f"{len(pending_review)} cases are not human-reviewed")
        if missing_reanchor:
            blockers.append(f"{len(missing_reanchor)} cases lack source-snippet reanchor approval")
        if worksheet_pending:
            blockers.append(f"{len(worksheet_pending)} worksheet rows are not approved")

    return {
        "structurally_valid": not blockers if require_reviewed else not [
            blocker for blocker in blockers
            if not blocker.endswith("not human-reviewed")
        ],
        "production_review_ready": not blockers and not pending_review and not missing_reanchor and not worksheet_pending,
        "require_reviewed": require_reviewed,
        "blockers": blockers,
        "candidate_sha256": _sha256(candidate_path),
        "candidate_case_count": len(candidate),
        "category_counts": dict(sorted(categories.items())),
        "graph_mode_counts": dict(sorted(modes.items())),
        "expected_outcome_counts": dict(sorted(outcomes.items())),
        "heldout_tuning_document_overlap": overlap,
        "review": review_blockers,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--require-reviewed", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = validate(args.repo.resolve(), require_reviewed=args.require_reviewed)
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    success = report["production_review_ready"] if args.require_reviewed else report["structurally_valid"]
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
