"""Build a non-content evidence ledger for deterministic replay reconciliation.

This is intentionally offline: it reads frozen manifests and saved reports only,
never a database, object store, model, or active index.  It does not choose a
replacement chunk identity or turn a replay match into benchmark acceptance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture_sha(path: Path) -> str:
    return _sha256(path)


def _replay_docs(replay_dir: Path) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for path in sorted(replay_dir.glob("document_*.json")):
        doc = _read(path)
        result[str(doc["document_version_id"])] = doc
    return result


def build_ledger(
    *,
    fixture: Path,
    manifest: Path,
    comparison: Path,
    inventory: Path,
    provenance: Path,
    replay_dir: Path,
    page_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    manifest_data = _read(manifest)
    comparison_data = _read(comparison)
    inventory_data = _read(inventory)
    provenance_data = _read(provenance)
    replay = _replay_docs(replay_dir)

    occurrence_by_id = {
        str(row["chunk_id"]): row for row in comparison_data.get("occurrences", [])
    }
    historical = inventory_data.get("chunks", {})
    versions = {
        str(row["id"]): row
        for row in provenance_data.get("document_versions", [])
    }
    runs = {
        str(row["id"]): row
        for row in provenance_data.get("ingestion_runs", [])
    }

    cases: list[dict[str, Any]] = []
    for doc in manifest_data.get("documents", []):
        version_id = str(doc["document_version_id"])
        replay_doc = replay.get(version_id, {})
        expected_ids = [str(x) for x in doc.get("expected_chunk_ids", [])]
        historical_ids = {
            str(x): historical.get(str(x), []) for x in expected_ids
        }
        statuses = {
            v.get("status")
            for chunk_id in expected_ids
            for v in occurrence_by_id.get(chunk_id, {}).get("variants", [])
        }
        matched = [
            {
                "historical_chunk_id": chunk_id,
                "matches": [
                    {
                        "historical_pages": v.get("historical_pages", []),
                        "replay_chunk_id": v.get("replay_chunk_id"),
                        "replay_pages": v.get("replay_pages", []),
                        "page_match": v.get("page_match"),
                    }
                    for v in occurrence_by_id.get(chunk_id, {}).get("variants", [])
                    if v.get("status") == "content_hash_match"
                ],
            }
            for chunk_id in expected_ids
            if any(
                v.get("status") == "content_hash_match"
                for v in occurrence_by_id.get(chunk_id, {}).get("variants", [])
            )
        ]
        content_ids = [
            chunk_id
            for chunk_id in expected_ids
            if any(
                item.get("content_present") is True
                for item in historical_ids[chunk_id]
            )
        ]
        if matched:
            classification = (
                "content_reproduced_with_page_match"
                if all(
                    match.get("page_match") is True
                    for item in matched
                    for match in item["matches"]
                )
                else "content_reproduced_page_coordinate_unresolved"
            )
        elif content_ids:
            classification = "historical_content_not_reproduced_by_replay"
        else:
            classification = "historical_contract_only_no_content"

        run_ids = sorted(
            {
                str(item.get("ingest_run_id"))
                for chunk_id in expected_ids
                for item in historical_ids[chunk_id]
                if item.get("ingest_run_id")
            }
        )
        cases.append(
            {
                "case_ids": sorted(
                    str(item.get("case_id"))
                    for item in doc.get("cases", [])
                    if item.get("case_id")
                ),
                "source_document_id": doc.get("source_document_id"),
                "document_version_id": version_id,
                "source_filename": doc.get("source_filename"),
                "source_sha256": doc.get("source_sha256"),
                "expected_pages": doc.get("expected_pages", []),
                "expected_terms": doc.get("expected_terms", []),
                "section_path": doc.get("section_path"),
                "expected_chunk_ids": expected_ids,
                "expected_ids_found_in_replay": replay_doc.get("expected_ids_found", []),
                "expected_ids_missing_in_replay": replay_doc.get("expected_ids_missing", []),
                "historical_content_chunk_ids": content_ids,
                "historical_contract_only_chunk_ids": [
                    chunk_id for chunk_id in expected_ids if chunk_id not in content_ids
                ],
                "historical_ingest_run_ids": run_ids,
                "historical_run_statuses": {
                    run_id: runs.get(run_id, {}).get("status") for run_id in run_ids
                },
                "version_status": versions.get(version_id, {}).get("status"),
                "replay": {
                    "status": replay_doc.get("status"),
                    "page_count": replay_doc.get("page_count"),
                    "produced_chunk_count": replay_doc.get("produced_chunk_count"),
                    "parser_profile": replay_doc.get("parser_profile"),
                },
                "content_hash_matches": matched,
                "facet_scope": "unverified",
                "classification": classification,
                "acceptance": "unverified; frozen benchmark remains unchanged",
                "status_evidence": sorted(x for x in statuses if x),
            }
        )

    # Expand the document-level replay facts into the immutable benchmark's
    # document-scoped cases. A document may carry several independent contracts;
    # keeping these rows separate prevents a document-level match from masking a
    # case-level missing facet.
    document_rows = cases
    cases = []
    manifest_by_version = {
        str(doc["document_version_id"]): doc
        for doc in manifest_data.get("documents", [])
    }
    for row in document_rows:
        doc = manifest_by_version[row["document_version_id"]]
        replay_doc = replay.get(row["document_version_id"], {})
        for contract in doc.get("cases", []):
            expected_ids = [str(x) for x in contract.get("expected_chunk_ids", [])]
            content_ids = [
                chunk_id
                for chunk_id in expected_ids
                if any(
                    item.get("content_present") is True
                    for item in historical.get(chunk_id, [])
                )
            ]
            matched = [
                {
                    "historical_chunk_id": chunk_id,
                    "matches": [
                        {
                            "historical_pages": v.get("historical_pages", []),
                            "replay_chunk_id": v.get("replay_chunk_id"),
                            "replay_pages": v.get("replay_pages", []),
                            "page_match": v.get("page_match"),
                        }
                        for v in occurrence_by_id.get(chunk_id, {}).get("variants", [])
                        if v.get("status") == "content_hash_match"
                    ],
                }
                for chunk_id in expected_ids
                if any(
                    v.get("status") == "content_hash_match"
                    for v in occurrence_by_id.get(chunk_id, {}).get("variants", [])
                )
            ]
            if matched:
                classification = (
                    "content_reproduced_with_page_match"
                    if all(
                        match.get("page_match") is True
                        for item in matched
                        for match in item["matches"]
                    )
                    else "content_reproduced_page_coordinate_unresolved"
                )
            elif content_ids:
                classification = "historical_content_not_reproduced_by_replay"
            else:
                classification = "historical_contract_only_no_content"
            cases.append(
                {
                    "case_id": contract.get("case_id"),
                    "source_document_id": row["source_document_id"],
                    "document_version_id": row["document_version_id"],
                    "source_filename": row["source_filename"],
                    "source_sha256": row["source_sha256"],
                    "expected_pages": contract.get("expected_pages", []),
                    "expected_terms": contract.get("expected_terms", []),
                    "section_path": contract.get("section_path"),
                    "expected_outcome": contract.get("expected_outcome"),
                    "expected_graph_mode": contract.get("expected_graph_mode"),
                    "expected_chunk_ids": expected_ids,
                    "expected_ids_found_in_replay": [
                        x for x in replay_doc.get("expected_ids_found", []) if x in expected_ids
                    ],
                    "expected_ids_missing_in_replay": [
                        x for x in expected_ids if x not in replay_doc.get("expected_ids_found", [])
                    ],
                    "historical_content_chunk_ids": content_ids,
                    "historical_contract_only_chunk_ids": [
                        x for x in expected_ids if x not in content_ids
                    ],
                    "replay": {
                        "status": replay_doc.get("status"),
                        "page_count": replay_doc.get("page_count"),
                        "produced_chunk_count": replay_doc.get("produced_chunk_count"),
                        "parser_profile": replay_doc.get("parser_profile"),
                    },
                    "content_hash_matches": matched,
                    "facet_scope": "unverified",
                    "classification": classification,
                    "acceptance": "unverified; frozen benchmark remains unchanged",
                }
            )

    return {
        "schema": "deterministic-replay-evidence-ledger-v1",
        "source_text_emitted": False,
        "fixture_immutable": manifest_data.get("fixture_immutable") is True,
        "thresholds_immutable": manifest_data.get("thresholds_immutable") is True,
        "offline_only": True,
        "fixture": str(fixture),
        "fixture_sha256": _fixture_sha(fixture),
        "manifest": str(manifest),
        "manifest_sha256": _sha256(manifest),
        "comparison": str(comparison),
        "comparison_sha256": _sha256(comparison),
        "inventory": str(inventory),
        "inventory_sha256": _sha256(inventory),
        "provenance": str(provenance),
        "provenance_sha256": _sha256(provenance),
        "replay_summary": str(replay_dir / "summary.json"),
        "replay_summary_sha256": _sha256(replay_dir / "summary.json"),
        "page_coordinate_audit": page_audit or {"status": "not_recorded"},
        "document_count": len(document_rows),
        "case_count": len(cases),
        "document_rows": document_rows,
        "classification_counts": {
            key: sum(row["classification"] == key for row in cases)
            for key in sorted({row["classification"] for row in cases})
        },
        "acceptance_blockers": [
            "historical chunk IDs are not stable across replay",
            "facet scope is not verified by deterministic replay",
            "frozen 48-case acceptance has not run against this candidate",
        ],
        "cases": cases,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--replay-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite immutable ledger: {args.output}")
    payload = build_ledger(
        fixture=args.fixture,
        manifest=args.manifest,
        comparison=args.comparison,
        inventory=args.inventory,
        provenance=args.provenance,
        replay_dir=args.replay_dir,
        page_audit={
            "status": "bounded_physical_page_inspection",
            "document_version_id": "8504a047-4f74-4eaa-b00a-4784588750d7",
            "physical_pages_inspected": [168, 169, 170, 171, 172, 173, 174],
            "pdf_page_labels": [],
            "printed_label_observed": "5-81 on physical page 168",
            "numeric_170_172_labels_observed": False,
            "recorded_parsed_artifact": {
                "document_version_id": "8504a047-4f74-4eaa-b00a-4784588750d7",
                "sha256": "e13bc660bea0dc83af387246f330b508a0a0f57acaac39f5d4e1c3c4a83bc352",
                "size_bytes": 88491,
                "page_count": 500,
                "logical_node_count": 3568,
                "retrieval_chunk_count": 13421,
                "database_parse_profile": "standard_manual",
                "artifact_parser_metadata": "pymupdf_fallback",
                "replay_parser_profile": "ParseProfile.standard_manual",
                "artifact_content_emitted": False,
            },
            "conclusion": "170_to_172_remains_historical_coordinate_unresolved",
        },
    )
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "case_count": payload["case_count"], "classification_counts": payload["classification_counts"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
