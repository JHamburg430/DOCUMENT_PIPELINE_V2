#!/usr/bin/env python3
"""Build and validate the human-review candidate for the production held-out bank.

The source bank is frozen v117.  Existing source-verified single-hop cases are
enriched with explicit evidence contracts.  Multi-part, dependent,
cross-document, entity-resolution, conflict, and unanswerable cases are only
*candidates*: their adjudication remains pending until a human reviewer signs
the generated worksheet.  This script never promotes a case to human-reviewed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "manuals-rag-heldout-candidate-v1"
PACKET_VERSION = "v118-candidate-1"
GENERATED_AT = "2026-10-22T00:00:00Z"
MAX_AGENT_LATENCY_MS = 120_000
MAX_AGENT_TOTAL_TOKENS = 12_000

BASE_PATH = Path("tests/fixtures/heldout_retrieval_eval_production_v117.jsonl")
BASE_MANIFEST_PATH = Path("tests/fixtures/heldout_retrieval_eval_production_v117_manifest.json")
CANDIDATE_PATH = Path("tests/fixtures/heldout_retrieval_eval_production_v118_candidate.jsonl")
MANIFEST_PATH = Path("tests/fixtures/heldout_retrieval_eval_production_v118_candidate_manifest.json")
POLICY_PATH = Path("tests/fixtures/production_acceptance_coverage_policy_v1.json")
TUNING_MANIFEST_PATH = Path("tests/fixtures/production_tuning_manifest_v1.json")
WORKSHEET_PATH = Path("docs/benchmarks/production_acceptance_v118_human_review_worksheet.jsonl")
AUDIT_PATH = Path("test_reports/production_acceptance_v118_candidate_audit.json")

TUNING_PATHS = (
    Path("tests/fixtures/agentic_retrieval_eval_matrix_v1.jsonl"),
    Path("tests/fixtures/agentic_dependent_retrieval_eval.jsonl"),
    Path("tests/fixtures/lj_x8000_prod_smoke_agent_matrix_v1.jsonl"),
)

# Every composed case names its source rows.  These selections are stable and
# independently inspectable in the review worksheet; no relationship is marked
# human-approved by this builder.
COMPOSED_CASES: tuple[dict[str, Any], ...] = (
    {
        "case_id": "v118-parallel-iv4-mounting-torques",
        "category": "parallel_multi_part",
        "mode": "parallel",
        "source_ids": (
            "5aec7585-d771-5f54-ad06-2052a4fad89e::1",
            "8a18eb25-7d8d-5d16-ac41-db467881669a::1",
        ),
        "query": "For the IV4-400CA, report both the bracket-fixing bolt torque range and the back M2.5 mounting-hole torque range.",
    },
    {
        "case_id": "v118-parallel-vjh500cx-imaging-specs",
        "category": "parallel_multi_part",
        "mode": "parallel",
        "source_ids": (
            "09ad84e7-3d4b-589e-9654-15436f051545::1",
            "93d0fec9-ceb4-5931-9adb-81711e5007f3::1",
        ),
        "query": "For VJ-H500CX in 5-megapixel mode, report the pixel dimensions and the image-transfer time.",
    },
    {
        "case_id": "v118-parallel-caen100u-power-and-terminals",
        "category": "parallel_multi_part",
        "mode": "parallel",
        "source_ids": (
            "c03e90e2-6086-587f-a5a5-d0b9619c81aa::1",
            "fb643957-8ea2-5be8-a96b-5a02f4658bd0::1",
        ),
        "query": "For CA-EN100U power wiring, identify the terminal numbers and state the required supply voltage and the hazard of using another voltage.",
    },
    {
        "case_id": "v118-parallel-ivs-monitor-and-filter",
        "category": "parallel_multi_part",
        "mode": "parallel",
        "source_ids": (
            "3836e5ce-fd09-5394-8ba7-e940bcc53633::1",
            "427f9262-332e-5116-b02d-4480c25f9ee0::1",
        ),
        "query": "For the IV2-H1, give the infrared polarized-filter attachment part number and the minimum monitor resolution and color depth.",
    },
    {
        "case_id": "v118-dependent-safety-distance-recalculation",
        "category": "dependent_multi_hop",
        "mode": "dependent",
        "source_ids": (
            "60df02ab-4f31-5cc1-973b-689a967720cc::1",
            "d04ca130-b8b7-5175-9213-70f8c5faa04f::1",
        ),
        "query": "First retrieve the GL-R60H industrial stop-distance example using K=2000 mm/s. Then, if that result is at least 500 mm, state the K value required for the recalculation.",
    },
    {
        "case_id": "v118-dependent-lrw-error-remedy",
        "category": "dependent_multi_hop",
        "mode": "dependent",
        "source_ids": (
            "25b4bbcd-8ac0-503b-bdba-0abad3465c26::1",
            "59d1b08d-0849-57fd-b18d-9af321a7c85d::1",
        ),
        "query": "First identify what insufficient-light three-dot display says to check on LR-W70(C). Then use the LR-T sensor specification to state the detecting-distance range that must be considered for an LR-TB2000.",
    },
    {
        "case_id": "v118-dependent-iv500c-install-and-focus",
        "category": "dependent_multi_hop",
        "mode": "dependent",
        "source_ids": (
            "e30fc528-f5c5-5692-83dd-9c40552a6801::1",
            "0423cbab-f430-5687-9cc6-d301d51af5a2::1",
        ),
        "query": "First retrieve the IV-500C field of view at a 50 mm installed distance. Then state the manual-focus adjustment required after installation.",
    },
    {
        "case_id": "v118-dependent-ljs015-geometry",
        "category": "dependent_multi_hop",
        "mode": "dependent",
        "source_ids": (
            "01a442c5-56af-51dd-a2d1-785b4731fe12::x-axis",
            "162ac406-9a88-5a2f-8b9a-6f6285de687e::1",
        ),
        "query": "First identify the LJ-S015 X-axis reference distance, then report the Z-axis measurement range for that same sensor.",
    },
    {
        "case_id": "v118-crossdoc-area-camera-capacity",
        "category": "cross_document",
        "mode": "parallel",
        "source_ids": (
            "25b5429f-87f5-5f9c-8047-e19a9b66c2f5::1",
            "dd0e7370-9a36-5840-bd62-b74f146a4aa1::1",
        ),
        "query": "Compare the number of monochrome/color cameras supported per CA-E100 in the XG-X and CV-X482D manuals.",
    },
    {
        "case_id": "v118-crossdoc-lrt-connector-revision",
        "category": "cross_document",
        "mode": "parallel",
        "source_ids": (
            "7157f5db-4d8e-5e42-8859-3f7d0643375c::1",
            "6f3c34b1-63cc-591e-bd17-6108138d529f::1",
        ),
        "query": "Across the two LR-T source manuals, what connector type is specified for the sensor-to-controller cable, and do the sources agree?",
    },
    {
        "case_id": "v118-crossdoc-hazardous-location-controls",
        "category": "cross_document",
        "mode": "parallel",
        "source_ids": (
            "81cd07e0-f2d6-5f60-a0d7-623999c31c45::1",
            "f82461b0-054b-5a57-958b-63e989fd5850::1",
        ),
        "query": "Compare the hazardous-location or explosive-atmosphere prohibitions for the CA-EN100U and LJ-S8000 head.",
    },
    {
        "case_id": "v118-crossdoc-camera-shutter-ranges",
        "category": "cross_document",
        "mode": "parallel",
        "source_ids": (
            "05529dba-3a83-54d9-8561-a2ad7dbe74bb::1",
            "26751aad-9c76-5b89-892c-c556dbc1e631::1",
        ),
        "query": "Compare the electronic-shutter range listed for CA-H048CX/CA-H048MX with the range for VJ-H500CX.",
    },
    {
        "case_id": "v118-entity-xgx-controller-camera-support",
        "category": "entity_resolution",
        "mode": "dependent",
        "source_ids": (
            "2ada6471-d4f1-5618-9403-c30cbb7a53ba::1",
            "19b7c5b8-c42c-5567-b481-7f38b899d44d::1",
        ),
        "query": "Resolve which XG-X controllers are meant by the high-resolution CA-HFxM/C configuration, then confirm which of those controllers appear when connected to an XT controller.",
    },
    {
        "case_id": "v118-entity-lua-device-id",
        "category": "entity_resolution",
        "mode": "dependent",
        "source_ids": (
            "69da48f7-e656-5def-8db9-804c67230641::1",
            "388e253d-33a9-5daf-a0df-0838a67d346a::1",
        ),
        "query": "Resolve which XG controller families the Lua communication functions apply to, then give the devId for Ethernet communication on those controllers.",
    },
    {
        "case_id": "v118-negative-ambiguous-w500-calibration",
        "category": "conflicting_evidence",
        "mode": "abstain",
        "source_ids": (
            "03bff664-a829-535e-b99f-aa85ff61eadd::1",
            "1e6b5791-fba8-5dd5-9131-168d05a3b4ce::1",
        ),
        "query": "Which W500 calibration mode should I use?",
        "expected_outcome": "insufficient",
        "negative_reason": "The desired behavior (one-color detection versus two-color differentiation) is unspecified.",
    },
    {
        "case_id": "v118-negative-ambiguous-iv500c-status",
        "category": "conflicting_evidence",
        "mode": "abstain",
        "source_ids": (
            "01c11e08-3d1f-5c9d-9ee0-dba334bddc2b::1",
            "4d113b97-a36a-504e-8f1f-1b4982b60515::1",
        ),
        "query": "Is the IV-500C green status indication normal?",
        "expected_outcome": "insufficient",
        "negative_reason": "The question omits whether the green indicator is steady or blinking.",
    },
    {
        "case_id": "v118-negative-invented-caen9000",
        "category": "unanswerable",
        "mode": "abstain",
        "source_ids": (),
        "query": "Which terminals supply 48 VDC to the CA-EN9000 encoder unit?",
        "expected_outcome": "insufficient",
        "negative_reason": "The product/model and voltage are intentionally unsupported candidate claims requiring corpus-absence review.",
    },
    {
        "case_id": "v118-negative-invented-vjh900cx",
        "category": "unanswerable",
        "mode": "abstain",
        "source_ids": (),
        "query": "What is the 12-megapixel image-transfer time for the VJ-H900CX?",
        "expected_outcome": "insufficient",
        "negative_reason": "The product/model and mode are intentionally unsupported candidate claims requiring corpus-absence review.",
    },
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _evidence(case: dict[str, Any]) -> dict[str, Any]:
    adjudication = case.get("adjudication") or {}
    return {
        "chunk_id": case["source_chunk_id"],
        "source_document_id": case["source_document_id"],
        "document_version_id": case["document_version_id"],
        "page_from": case["page_from"],
        "page_to": case["page_to"],
        "chunk_type": case["chunk_type"],
        "field": case["chunk_type"],
        "snippet": case["expected_snippet"],
        "expected_terms": list(case.get("expected_terms") or []),
        "source_content_sha256": adjudication["source_chunk_sha256"],
    }


def _facet(node: dict[str, Any], evidence: dict[str, Any]) -> dict[str, Any]:
    return {
        "facet_id": node["node_id"],
        "label": node["answer_facet"],
        "required": node["required"],
        "expected_chunk_ids": node["expected_chunk_ids"],
        "expected_document_ids": node["expected_document_ids"],
        "expected_version_ids": [evidence["document_version_id"]],
        "expected_terms": node["expected_terms"],
        "expected_pages": [evidence["page_from"]],
    }


def _enrich_base(case: dict[str, Any]) -> dict[str, Any]:
    evidence = _evidence(case)
    category = "exact_structured_lookup" if case["chunk_type"] in {
        "table_record", "spec_record", "datasheet_record"
    } else "single_hop_control"
    node = {
        "node_id": "claim_1",
        "claim": f"Retrieve source-anchored evidence for {case['case_id']}",
        "answer_facet": case["chunk_type"],
        "evidence_role": "support",
        "required": True,
        "depends_on": [],
        "expected_chunk_ids": [case["source_chunk_id"]],
        "expected_document_ids": [case["source_document_id"]],
        "expected_terms": list(case.get("expected_terms") or []),
    }
    metadata = dict(case.get("source_metadata") or {})
    metadata.update({
        "agent_case_category": category,
        "acceptance_candidate_origin": "heldout_retrieval_eval_production_v117",
        "max_agent_latency_ms": MAX_AGENT_LATENCY_MS,
        "max_agent_total_tokens": MAX_AGENT_TOTAL_TOKENS,
    })
    adjudication = dict(case.get("adjudication") or {})
    adjudication.update({"human_reviewed": False, "source_snippet_reanchored": False})
    return {
        **case,
        "source_metadata": metadata,
        "adjudication": adjudication,
        "expected_evidence": [evidence],
        "expected_source_chunk_ids": [case["source_chunk_id"]],
        "expected_evidence_graph": {
            "mode": "single",
            "category": category,
            "expected_outcome": "answerable",
            "nodes": [node],
            "answer_requires": ["claim_1"],
        },
        "evaluation_contract_enabled": True,
        "require_provenance": True,
        "min_recall_at_k": 1.0,
        "expected_facets": [_facet(node, evidence)],
        "expected_pages": [case["page_from"]],
        "expected_version_ids": [case["document_version_id"]],
        "expected_claims": [case["chunk_type"]],
    }


def _compose(spec: dict[str, Any], by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    sources = [by_id[case_id] for case_id in spec["source_ids"]]
    evidence = [_evidence(case) for case in sources]
    outcome = spec.get("expected_outcome", "answerable")
    nodes: list[dict[str, Any]] = []
    if outcome == "answerable":
        for index, item in enumerate(evidence, start=1):
            nodes.append({
                "node_id": f"claim_{index}",
                "claim": f"Retrieve source facet {index} for {spec['case_id']}",
                "answer_facet": f"source_facet_{index}",
                "evidence_role": "support",
                "required": True,
                "depends_on": [f"claim_{index - 1}"] if spec["mode"] == "dependent" and index > 1 else [],
                "expected_chunk_ids": [item["chunk_id"]],
                "expected_document_ids": [item["source_document_id"]],
                "expected_terms": item["expected_terms"],
            })
    primary = sources[0] if sources else {}
    hashes = {item["chunk_id"]: item["source_content_sha256"] for item in evidence}
    terms = list(dict.fromkeys(term for item in evidence for term in item["expected_terms"]))
    metadata = {
        "agent_case_category": spec["category"],
        "acceptance_candidate_origin": "machine_composed_from_v117_source_verified_cases",
        "max_agent_latency_ms": MAX_AGENT_LATENCY_MS,
        "max_agent_total_tokens": MAX_AGENT_TOTAL_TOKENS,
        "human_review_required": True,
        "relationship_review_required": spec["category"] in {"dependent_multi_hop", "entity_resolution"},
        "negative_absence_review_required": outcome == "insufficient",
    }
    return {
        "case_id": spec["case_id"],
        "query": spec["query"],
        "source_document_id": primary.get("source_document_id", ""),
        "document_version_id": primary.get("document_version_id", ""),
        "source_chunk_id": primary.get("source_chunk_id", ""),
        "source_title": primary.get("source_title", "No supporting source expected"),
        "source_filename": primary.get("source_filename", ""),
        "chunk_type": "composed_candidate" if sources else "unknown",
        "section_path": primary.get("section_path", ""),
        "page_from": primary.get("page_from", 0),
        "page_to": primary.get("page_to", 0),
        "expected_terms": terms if outcome == "answerable" else [],
        "anchor_terms": terms if outcome == "answerable" else list(spec["query"].split())[:6],
        "expected_snippet": " || ".join(item["snippet"] for item in evidence),
        "generation_method": "machine_composed_candidate_requires_human_review_v1",
        "source_metadata": metadata,
        "benchmark_quality": "candidate_pending_human_review",
        "retrieval_task": (
            "unanswerable" if spec["category"] == "unanswerable"
            else "conflicting_evidence" if spec["category"] == "conflicting_evidence"
            else "multi_step_retrieval"
        ),
        "expected_source_chunk_ids": [item["chunk_id"] for item in evidence] if outcome == "answerable" else [],
        "expected_evidence": evidence,
        "expected_evidence_graph": {
            "mode": spec["mode"],
            "category": spec["category"],
            "expected_outcome": outcome,
            "nodes": nodes,
            "answer_requires": [node["node_id"] for node in nodes],
        },
        "evaluation_split": "held_out",
        "adjudication": {
            "status": "pending_human_review",
            "method": "machine_composed_candidate_requires_human_review_v1",
            "human_reviewed": False,
            "source_snippet_reanchored": False,
            "evidence_chunk_sha256": hashes,
        },
        "candidate_negative_reason": spec.get("negative_reason"),
        "evaluation_contract_enabled": True,
        "require_provenance": outcome == "answerable",
        "min_recall_at_k": 1.0,
        "expected_facets": (
            [_facet(node, item) for node, item in zip(nodes, evidence, strict=True)]
            if outcome == "answerable" else []
        ),
        "expected_pages": sorted({item["page_from"] for item in evidence}),
        "expected_version_ids": list(dict.fromkeys(item["document_version_id"] for item in evidence)),
        "expected_claims": [node["answer_facet"] for node in nodes],
    }


def _referenced_document_ids(case: dict[str, Any]) -> set[str]:
    result = {str(case.get("source_document_id") or "")}
    for item in case.get("expected_evidence") or []:
        if isinstance(item, dict):
            result.add(str(item.get("source_document_id") or ""))
    for node in (case.get("expected_evidence_graph") or {}).get("nodes") or []:
        if isinstance(node, dict):
            result.update(str(value) for value in node.get("expected_document_ids") or [])
    return {value for value in result if value}


def build(repo: Path) -> dict[str, Any]:
    base_path = repo / BASE_PATH
    base_manifest_path = repo / BASE_MANIFEST_PATH
    base = _load_jsonl(base_path)
    base_manifest = json.loads(base_manifest_path.read_text(encoding="utf-8"))
    if _sha256(base_path) != base_manifest["output_sha256"]:
        raise ValueError("v117 bytes no longer match its frozen manifest")
    if len(base) != 200:
        raise ValueError(f"v117 must contain exactly 200 cases, found {len(base)}")
    by_id = {str(case["case_id"]): case for case in base}
    missing = sorted({case_id for spec in COMPOSED_CASES for case_id in spec["source_ids"] if case_id not in by_id})
    if missing:
        raise ValueError(f"composed source case IDs missing from v117: {missing}")

    candidate = [_enrich_base(case) for case in base]
    candidate.extend(_compose(spec, by_id) for spec in COMPOSED_CASES)
    candidate_path = repo / CANDIDATE_PATH
    _write_jsonl(candidate_path, candidate)

    tuning_entries = []
    tuning_docs: set[str] = set()
    for relative in TUNING_PATHS:
        path = repo / relative
        rows = _load_jsonl(path)
        docs = set().union(*(_referenced_document_ids(row) for row in rows)) if rows else set()
        tuning_docs.update(docs)
        tuning_entries.append({
            "path": str(relative),
            "sha256": _sha256(path),
            "case_count": len(rows),
            "referenced_document_count": len(docs),
        })
    tuning_manifest = {
        "schema_version": "manuals-rag-tuning-manifest-v1",
        "generated_at": GENERATED_AT,
        "datasets": tuning_entries,
        "note": "Pins every local agent/retrieval fixture known to have informed implementation or targeted repair.",
    }
    _write_json(repo / TUNING_MANIFEST_PATH, tuning_manifest)

    required_categories = {
        "single_hop_control": 50,
        "exact_structured_lookup": 50,
        "parallel_multi_part": 4,
        "dependent_multi_hop": 4,
        "cross_document": 4,
        "entity_resolution": 2,
        "conflicting_evidence": 2,
        "unanswerable": 2,
    }
    policy = {
        "schema_version": "manuals-rag-production-coverage-policy-v1",
        "minimum_case_count": 218,
        "required_categories": required_categories,
        "required_graph_modes": {"single": 100, "parallel": 8, "dependent": 6, "abstain": 4},
        "required_outcomes": {"answerable": 214, "insufficient": 4},
        "case_budget_requirements": {
            "require_explicit": True,
            "max_agent_latency_ms": MAX_AGENT_LATENCY_MS,
            "max_agent_total_tokens": MAX_AGENT_TOTAL_TOKENS,
        },
        "review_requirements": {
            "require_human_reviewed": True,
            "require_source_snippet_reanchored": True,
            "require_negative_absence_review": True,
            "require_dependency_relationship_review": True,
        },
        "reproducibility": {
            "required": True,
            "max_latency_delta_ms": 30_000,
            "max_latency_relative_delta": 0.35,
        },
    }
    _write_json(repo / POLICY_PATH, policy)

    worksheet = []
    for case in candidate:
        graph = case["expected_evidence_graph"]
        worksheet.append({
            "case_id": case["case_id"],
            "category": graph["category"],
            "graph_mode": graph["mode"],
            "expected_outcome": graph["expected_outcome"],
            "origin": case["source_metadata"].get("acceptance_candidate_origin"),
            "review_status": "undecided",
            "reviewer": None,
            "reviewed_at": None,
            "approve_query": None,
            "approve_expected_outcome": None,
            "approve_evidence_graph": None,
            "source_snippets_reanchored": None,
            "dependency_relationship_verified": None if graph["mode"] == "dependent" else "not_applicable",
            "negative_corpus_absence_verified": None if graph["expected_outcome"] == "insufficient" else "not_applicable",
            "notes": "",
        })
    _write_jsonl(repo / WORKSHEET_PATH, worksheet)

    categories = Counter(case["expected_evidence_graph"]["category"] for case in candidate)
    modes = Counter(case["expected_evidence_graph"]["mode"] for case in candidate)
    outcomes = Counter(case["expected_evidence_graph"]["expected_outcome"] for case in candidate)
    heldout_docs = set().union(*(_referenced_document_ids(case) for case in candidate))
    overlap = sorted(heldout_docs & tuning_docs)
    legacy_tuning_hashes = [
        str(entry.get("sha256") or "")
        for entry in base_manifest.get("tuning_datasets") or []
        if isinstance(entry, dict)
    ]
    current_tuning_hashes = [entry["sha256"] for entry in tuning_entries]
    audit = {
        "schema_version": SCHEMA_VERSION,
        "packet_version": PACKET_VERSION,
        "generated_at": GENERATED_AT,
        "candidate_path": str(CANDIDATE_PATH),
        "candidate_sha256": _sha256(candidate_path),
        "candidate_case_count": len(candidate),
        "category_counts": dict(sorted(categories.items())),
        "graph_mode_counts": dict(sorted(modes.items())),
        "expected_outcome_counts": dict(sorted(outcomes.items())),
        "heldout_referenced_document_count": len(heldout_docs),
        "tuning_referenced_document_count": len(tuning_docs),
        "heldout_tuning_document_overlap": overlap,
        "legacy_v117_manifest_tuning_hashes": legacy_tuning_hashes,
        "current_pinned_tuning_hashes": current_tuning_hashes,
        "legacy_tuning_hash_drift": sorted(set(legacy_tuning_hashes) - set(current_tuning_hashes)),
        "base_source_verified_count": sum((case.get("adjudication") or {}).get("status") == "source_verified" for case in candidate),
        "pending_human_review_count": sum((case.get("adjudication") or {}).get("status") == "pending_human_review" for case in candidate),
        "human_reviewed_count": 0,
        "source_snippets_reanchored_count": 0,
        "production_acceptance_ready": False,
        "blocking_reasons": [
            "all 218 cases require human query/graph/outcome review",
            "all expected snippets require source re-anchoring sign-off",
            "18 machine-composed cases require explicit approval; 4 are true-negative/ambiguity controls",
            "6 dependent/entity cases require relationship validation",
            "two full UI-visible runs on a clean release revision are required after review",
        ],
    }
    _write_json(repo / AUDIT_PATH, audit)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "packet_version": PACKET_VERSION,
        "generated_at": GENERATED_AT,
        "base": {"path": str(BASE_PATH), "sha256": _sha256(base_path), "manifest_path": str(BASE_MANIFEST_PATH), "case_count": len(base)},
        "candidate": {"path": str(CANDIDATE_PATH), "sha256": _sha256(candidate_path), "case_count": len(candidate)},
        "coverage_policy": {"path": str(POLICY_PATH), "sha256": _sha256(repo / POLICY_PATH)},
        "tuning_manifest": {"path": str(TUNING_MANIFEST_PATH), "sha256": _sha256(repo / TUNING_MANIFEST_PATH)},
        "review_worksheet": {"path": str(WORKSHEET_PATH), "sha256": _sha256(repo / WORKSHEET_PATH), "row_count": len(worksheet)},
        "audit": {"path": str(AUDIT_PATH), "sha256": _sha256(repo / AUDIT_PATH)},
        "ordered_case_ids": [case["case_id"] for case in candidate],
        "human_reviewed": False,
        "source_snippets_reanchored": False,
        "document_disjoint_from_pinned_tuning": not overlap,
    }
    _write_json(repo / MANIFEST_PATH, manifest)
    return audit


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    audit = build(args.repo.resolve())
    print(json.dumps(audit, indent=2, sort_keys=True))
    return 0 if not audit["heldout_tuning_document_overlap"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
