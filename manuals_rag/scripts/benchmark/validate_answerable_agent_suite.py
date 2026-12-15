#!/usr/bin/env python3
"""Validate that an agent-evaluation bank contains only source-answerable cases.

This is an offline contract check. It does not call a model or a datastore. A
case is admitted only when its expected evidence is explicitly bound to one
document/version/page, the required terms occur in the reviewed source
snippet, and the question is not merely a pasted answer fragment.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from manuals_rag_evals.agent_eval_schema import build_expected_evidence_graph
from manuals_rag_evals.retrieval_eval import RetrievalEvalCase


def _norm(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "").casefold()).strip()


def validate_suite(manifest_path: Path, cases_path: Path) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = [json.loads(line) for line in cases_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    failures: list[dict[str, Any]] = []
    expected_doc = str(manifest.get("document_id") or "")
    expected_version = str(manifest.get("document_version_id") or "")
    expected_corpus = str(manifest.get("corpus_id") or "")
    for case in cases:
        case_id = str(case.get("case_id") or "")
        problems: list[str] = []
        try:
            schema_case = dict(case)
            evidence_for_schema = [item for item in case.get("expected_evidence") or [] if isinstance(item, dict)]
            schema_case.setdefault("source_chunk_id", (evidence_for_schema[0] or {}).get("chunk_id", ""))
            schema_case.setdefault("benchmark_quality", "source_verified")
            RetrievalEvalCase(**schema_case)
            graph = build_expected_evidence_graph(case)
            if graph.expected_outcome != "answerable" or not graph.answer_requires:
                problems.append("case_is_not_answerable")
        except Exception as exc:  # pragma: no cover - rendered in report
            problems.append(f"schema_error:{type(exc).__name__}:{exc}")
        if str(case.get("source_document_id") or "") != expected_doc:
            problems.append("case_document_scope_mismatch")
        if str(case.get("document_version_id") or "") != expected_version:
            problems.append("case_version_scope_mismatch")
        if not str(case.get("source_filename") or ""):
            problems.append("missing_source_filename")
        query = _norm(case.get("query"))
        if len(query.split()) < 7 or query.endswith(":"):
            problems.append("question_not_realistic")
        evidence = case.get("expected_evidence") or []
        if not evidence:
            problems.append("missing_source_evidence")
        for index, item in enumerate(evidence):
            prefix = f"evidence[{index}]"
            if str(item.get("source_document_id") or "") != expected_doc:
                problems.append(f"{prefix}:document_scope_mismatch")
            if str(item.get("document_version_id") or "") != expected_version:
                problems.append(f"{prefix}:version_scope_mismatch")
            page_from = item.get("page_from")
            page_to = item.get("page_to")
            if not isinstance(page_from, int) or not isinstance(page_to, int) or page_from < 1 or page_to < page_from:
                problems.append(f"{prefix}:invalid_page_scope")
            snippet = _norm(item.get("snippet"))
            if not snippet:
                problems.append(f"{prefix}:missing_reviewed_snippet")
            for term in item.get("expected_terms") or []:
                if _norm(term) not in snippet:
                    problems.append(f"{prefix}:term_not_in_source_snippet:{term}")
        metadata = case.get("source_metadata") or {}
        if metadata.get("answerability_review") != "source_verified":
            problems.append("missing_source_verified_review")
        if metadata.get("source_sha256") != manifest.get("source_sha256"):
            problems.append("source_hash_mismatch")
        if problems:
            failures.append({"case_id": case_id, "failures": problems})
    expected_count = int(manifest.get("answerable_case_count") or 0)
    if expected_count != len(cases):
        failures.append({"case_id": "<suite>", "failures": ["manifest_case_count_mismatch"]})
    return {
        "schema": "manuals-rag-answerable-agent-suite-report-v1",
        "suite_id": manifest.get("suite_id"),
        "corpus_id": expected_corpus,
        "document_id": expected_doc,
        "document_version_id": expected_version,
        "case_count": len(cases),
        "answerable_cases": len(cases) - len([item for item in failures if item["case_id"] != "<suite>"]),
        "failures": failures,
        "valid": not failures,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("cases", type=Path)
    args = parser.parse_args()
    report = validate_suite(args.manifest, args.cases)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["valid"] else 1)


if __name__ == "__main__":
    main()
