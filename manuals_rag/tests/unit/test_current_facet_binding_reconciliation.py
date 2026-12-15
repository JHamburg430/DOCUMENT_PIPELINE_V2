import hashlib
import json

from scripts.benchmark.reconcile_current_facet_bindings import reconcile
from scripts.benchmark.audit_current_case_candidates import _facet_scopes


def test_candidate_scopes_keep_cross_document_facets_separate():
    case = {
        "case_id": "cross",
        "source_document_id": "doc-top",
        "document_version_id": "ver-top",
        "page_from": 462,
        "page_to": 462,
        "expected_terms": ["integer"],
        "expected_evidence_graph": {"mode": "parallel", "nodes": [
            {"node_id": "claim_1", "expected_document_ids": ["doc-s"],
             "expected_version_ids": ["ver-s"], "expected_chunk_ids": ["chunk-s"],
             "expected_terms": ["integer", "digits"]},
            {"node_id": "claim_2", "expected_document_ids": ["doc-x"],
             "expected_chunk_ids": ["chunk-x"],
             "expected_terms": ["decimal"]},
        ]},
    }
    scopes = _facet_scopes(case)
    assert [(s["node_id"], s["documents"], s["versions"], s["expected_chunk_ids"])
            for s in scopes] == [
        ("claim_1", ["doc-s"], ["ver-s"], ["chunk-s"]),
        ("claim_2", ["doc-x"], [], ["chunk-x"]),
    ]
    assert scopes[1]["version_scope_inferred"] is False


def test_abstention_scope_is_bounded_but_not_citable():
    scopes = _facet_scopes({
        "case_id": "abstain", "source_document_id": "doc", "document_version_id": "ver",
        "page_from": 168, "page_to": 168,
        "expected_evidence_graph": {"mode": "abstain", "expected_outcome": "insufficient", "nodes": []},
    })
    assert scopes[0]["negative_or_conflict_scope"] is True
    assert scopes[0]["documents"] == ["doc"]


def test_active_identity_without_chunk_content_proof_stays_rejected(tmp_path):
    pdf = tmp_path / ("a" * 64 + ".pdf")
    pdf.write_bytes(b"%PDF-1.4\n")
    # The fixture-level test does not need a real PDF because the source file
    # is intentionally treated as absent; the identity gate must still fail.
    audit = {
        "schema": "bounded-preflight-identity-audit-result-v1",
        "scope_counts": {"cases": 1, "documents": 1, "versions": 1, "chunks": 1},
        "postgres": {"chunks": [{
            "id": "chunk-1", "source_document_id": "doc-1",
            "document_version_id": "ver-1", "page_from": 4, "page_to": 4,
            "is_active": True,
        }]},
    }
    result = reconcile(audit, [{
        "case_id": "case-1", "node_id": "claim-1", "chunk_id": "chunk-1",
        "source_document_id": "doc-1", "document_version_id": "ver-1",
        "source_pdf_sha256": hashlib.sha256(b"different").hexdigest(), "page": 4,
        "review_source": "review.md",
        "semantic_assertion": "The saved reviewer identified the requested facet.",
    }], tmp_path)
    assert result["accepted_count"] == 0
    assert result["rejected_count"] == 1
    assert result["full_corpus_acceptance"] is False


def test_exact_active_identity_is_reported_even_when_semantics_are_unproven(tmp_path):
    audit = {
        "schema": "bounded-preflight-identity-audit-result-v1",
        "scope_counts": {"cases": 1, "documents": 1, "versions": 1, "chunks": 1},
        "postgres": {"chunks": [{
            "id": "chunk-1", "source_document_id": "doc-1",
            "document_version_id": "ver-1", "page_from": 4, "page_to": 4,
            "is_active": True,
        }]},
    }
    result = reconcile(audit, [{
        "case_id": "case-1", "node_id": "claim-1", "chunk_id": "chunk-1",
        "source_document_id": "doc-1", "document_version_id": "ver-1",
        "source_pdf_sha256": "missing", "page": 4,
        "review_source": "review.md",
        "semantic_assertion": "The saved reviewer identified the requested facet.",
    }], tmp_path)
    row = result["rows"][0]
    assert row["active_audit_chunk"] is True
    assert row["active_chunk_document_version_match"] is True
    assert row["semantic_binding_status"] == "rejected_unproven_chunk_semantics"


def test_current_content_receipt_requires_source_page_and_accepts_verified_binding(tmp_path):
    pdf_hash = hashlib.sha256(b"source").hexdigest()
    pdf = tmp_path / f"{pdf_hash}.pdf"
    pdf.write_bytes(b"source")
    # Patch the page digest helper: this test exercises the contract, not PDF parsing.
    from scripts.benchmark import reconcile_current_facet_bindings as module
    module._page_sha = lambda _pdf, _page: "page-digest"
    target = {
        "case_id": "case-1", "node_id": "claim-1", "chunk_id": "chunk-1",
        "source_document_id": "doc-1", "document_version_id": "ver-1",
        "source_pdf_sha256": pdf_hash, "page": 4,
        "review_source": "review.md",
        "semantic_assertion": "The reviewer confirmed the requested facet on this page.",
    }
    result = reconcile(
        {"postgres": {"chunks": [{"id": "chunk-1", "source_document_id": "doc-1", "document_version_id": "ver-1", "page_from": 4, "page_to": 4, "is_active": True}]}},
        [target], tmp_path,
        current_content_audit={"rows": [{"chunk_id": "chunk-1", "binding_matches": True, "content_sha256": "c" * 64}]},
        source_scan={"rows": [{"case_id": "case-1", "node_id": "claim-1", "candidate_pages": [{"page": 4, "page_text_sha256": "page-digest"}]}]},
    )
    assert result["accepted_count"] == 1
    assert result["rows"][0]["current_content_audit_match"] is True
    assert result["rows"][0]["source_page_scan_match"] is True


def test_current_content_hash_without_source_page_stays_rejected(tmp_path):
    target = {
        "case_id": "case-1", "node_id": "claim-1", "chunk_id": "chunk-1",
        "source_document_id": "doc-1", "document_version_id": "ver-1",
        "source_pdf_sha256": "missing", "page": 4,
        "review_source": "review.md",
        "semantic_assertion": "The reviewer confirmed the requested facet on this page.",
    }
    result = reconcile(
        {"postgres": {"chunks": [{"id": "chunk-1", "source_document_id": "doc-1", "document_version_id": "ver-1", "page_from": 4, "page_to": 4, "is_active": True}]}},
        [target], tmp_path,
        current_content_audit={"rows": [{"chunk_id": "chunk-1", "binding_matches": True, "content_sha256": "c" * 64}]},
        source_scan={"rows": [{"case_id": "case-1", "node_id": "claim-1", "candidate_pages": [{"page": 4, "page_text_sha256": "page-digest"}]}]},
    )
    assert result["accepted_count"] == 0
