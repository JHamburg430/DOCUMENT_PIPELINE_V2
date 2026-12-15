import json
from pathlib import Path

from manuals_rag_evals.identity_audit_scope import build_identity_audit_scope


def test_scope_is_limited_to_flagged_cases_and_noncontent_ids():
    report = {
        "run_id": "preflight-1",
        "corpus_preflight": {
            "cases": [
                {
                    "case_id": "bad",
                    "status": "corpus_mismatch",
                    "required_ingestion_identity": ["ingest-old"],
                },
                {"case_id": "ready", "status": "ready", "required_ingestion_identity": ["ingest-new"]},
            ]
        },
    }
    cases = [
        {
            "case_id": "bad",
            "source_document_id": "doc-1",
            "document_version_id": "version-1",
            "source_chunk_id": "chunk-1",
            "query": "must not be copied into scope",
        },
        {"case_id": "ready", "source_document_id": "doc-2"},
    ]

    scope = build_identity_audit_scope(report, cases, corpus_id="manuals_vendor_keyence")

    assert scope["case_ids"] == ["bad"]
    assert scope["document_ids"] == ["doc-1"]
    assert scope["document_version_ids"] == ["version-1"]
    assert scope["chunk_ids"] == ["chunk-1"]
    assert scope["required_ingestion_ids"] == ["ingest-old"]
    assert "query" not in json.dumps(scope)
    assert "content" in scope["read_scope"]["excluded"]


def test_scope_handles_nested_expected_evidence_and_immutable_output(tmp_path: Path):
    report = {
        "run_id": "preflight-2",
        "corpus_preflight": {
            "cases": [
                {
                    "case_id": "bad",
                    "status": "corpus_mismatch",
                    "required_ingestion_identity": ["ingest-2"],
                }
            ]
        },
    }
    cases = [
        {
            "case_id": "bad",
            "expected_evidence": [
                {
                    "document_id": "doc-2",
                    "expected_version_ids": ["version-2"],
                    "expected_chunk_ids": ["chunk-2"],
                }
            ],
        }
    ]
    scope = build_identity_audit_scope(report, cases, corpus_id="manuals_vendor_keyence")
    output = tmp_path / "scope.json"
    output.write_text(json.dumps(scope))
    assert json.loads(output.read_text())["case_count"] == 1


def test_scope_includes_expected_evidence_graph_nodes():
    report = {
        "run_id": "preflight-graph",
        "corpus_preflight": {
            "cases": [{"case_id": "bad", "status": "corpus_mismatch", "required_ingestion_identity": ["i"]}]
        },
    }
    cases = [
        {
            "case_id": "bad",
            "expected_evidence_graph": {
                "nodes": [
                    {
                        "expected_document_ids": ["doc-graph"],
                        "expected_version_ids": ["version-graph"],
                        "expected_chunk_ids": ["chunk-graph"],
                    }
                ]
            },
        }
    ]
    scope = build_identity_audit_scope(report, cases, corpus_id="manuals_vendor_keyence")
    assert scope["document_ids"] == ["doc-graph"]
    assert scope["document_version_ids"] == ["version-graph"]
    assert scope["chunk_ids"] == ["chunk-graph"]
