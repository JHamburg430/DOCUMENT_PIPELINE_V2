#!/usr/bin/env python3
"""Reconcile frozen case contracts against a completed source-artifact audit.

This is offline and does not contact Postgres, Qdrant, MinIO, Ollama, or the
evaluation runner. It emits only case IDs, filenames, page numbers, and term
presence/page-number evidence; no document text is copied.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping


def reconcile(candidate: Mapping[str, Any], artifact_audit: Mapping[str, Any]) -> dict[str, Any]:
    if candidate.get("fixture_immutable") is not True or artifact_audit.get("schema") != "bounded-preflight-source-artifact-audit-v1":
        raise ValueError("immutable candidate and completed source-artifact audit are required")
    by_document = {str(row["document_id"]): row for row in artifact_audit.get("documents", [])}
    rows: list[dict[str, Any]] = []
    for case in candidate.get("cases", []):
        contract = case.get("original_contract") or {}
        document_ids = [str(value) for value in contract.get("document_ids", [])]
        pages = sorted({int(value) for value in contract.get("expected_pages", [])})
        terms = [str(value) for value in contract.get("expected_terms", []) if str(value).strip()]
        row: dict[str, Any] = {
            "case_id": case.get("case_id"),
            "source_filename": case.get("source_filename"),
            "document_ids": document_ids,
            "expected_pages": pages,
            "expected_terms": terms,
            "source_object_verified": False,
            "page_contract": "unresolved",
            "term_contract": "unresolved",
            "facet_scope": "unverified_not_declared_in_candidate",
            "classification": "requires_contract_review",
        }
        if not document_ids or any(document_id not in by_document for document_id in document_ids):
            row["classification"] = "missing_or_ambiguous_source_document_mapping"
            rows.append(row)
            continue
        source_rows = [by_document[document_id] for document_id in document_ids]
        verified_sources = [
            source for source in source_rows
            if (source.get("source_object") or {}).get("found")
            and (source.get("source_object") or {}).get("recorded_sha256_matches")
            and (source.get("source_object") or {}).get("recorded_size_matches")
            and (source.get("source_object") or {}).get("stat_size_matches_download")
        ]
        row["source_object_verified"] = len(verified_sources) == len(source_rows)
        row["actual_page_counts"] = {str(source["document_id"]): (source.get("source_object") or {}).get("actual_page_count") for source in source_rows}
        # Page-range validity is derived from the verified artifact page count,
        # not from the audit's original expected-page sample. This allows a
        # corrected candidate to add a fixture page without another download.
        page_evidence = {
            str(source["document_id"]): int((source.get("source_object") or {}).get("actual_page_count") or 0)
            for source in source_rows
        }
        valid_pages = {
            page
            for page in pages
            if any(1 <= page <= page_count for page_count in page_evidence.values())
        }
        missing_pages = sorted(set(pages) - valid_pages)
        row["missing_expected_pages_from_source"] = missing_pages
        row["page_contract"] = "pass" if not missing_pages else "fail"
        term_evidence = {
            str(source["document_id"]): (source.get("source_object") or {}).get("term_page_matches") or {}
            for source in source_rows
        }
        term_modes = {
            str(source["document_id"]): (source.get("source_object") or {}).get("term_match_modes") or {}
            for source in source_rows
        }
        row["term_page_matches"] = {
            term: {
                document_id: list(term_pages.get(term, []))
                for document_id, term_pages in term_evidence.items()
                if term_pages.get(term)
            }
            for term in terms
        }
        row["term_match_modes"] = {
            term: {
                document_id: modes.get(term)
                for document_id, modes in term_modes.items()
                if modes.get(term)
            }
            for term in terms
        }
        missing_terms = [term for term in terms if not any(term_pages.get(term) for term_pages in term_evidence.values())]
        row["missing_expected_terms_from_source"] = missing_terms
        row["term_contract"] = "pass" if not missing_terms else "fail"
        cooccurrence_candidates: list[dict[str, Any]] = []
        for source in source_rows:
            document_id = str(source["document_id"])
            source_object = source.get("source_object") or {}
            source_terms = source_object.get("term_page_matches") or {}
            source_modes = source_object.get("term_match_modes") or {}
            for page in pages:
                if terms and all(page in (source_terms.get(term) or []) for term in terms):
                    cooccurrence_candidates.append({
                        "document_id": document_id,
                        "page": page,
                        "term_match_modes": {term: source_modes.get(term, "unknown") for term in terms},
                    })
        row["same_document_page_term_cooccurrence"] = cooccurrence_candidates
        if not row["source_object_verified"]:
            row["classification"] = "source_object_identity_mismatch"
        elif not pages and not terms:
            row["classification"] = "source_artifact_supports_identity_only_contract"
        elif missing_pages:
            row["classification"] = "expected_page_out_of_source_range"
        elif not cooccurrence_candidates:
            row["classification"] = "expected_terms_do_not_cooccur_on_expected_page"
        else:
            row["classification"] = "source_page_term_cooccurrence_supported_facet_unverified"
        rows.append(row)
    return {
        "schema": "bounded-preflight-source-artifact-case-reconciliation-v1",
        "corpus_id": candidate.get("corpus_id"),
        "candidate_source_report_run_id": candidate.get("source_report_run_id"),
        "fixture_immutable": True,
        "thresholds_immutable": True,
        "source_text_emitted": False,
        "case_count": len(rows),
        "classification_counts": {
            classification: sum(1 for row in rows if row["classification"] == classification)
            for classification in sorted({row["classification"] for row in rows})
        },
        "cases": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--artifact-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"refusing to overwrite immutable reconciliation: {args.output}")
    result = reconcile(json.loads(args.candidate.read_text()), json.loads(args.artifact_audit.read_text()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"schema": result["schema"], "case_count": result["case_count"], "classification_counts": result["classification_counts"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
