import json

from scripts.benchmark.materialize_facet_review_receipts import build
from scripts.benchmark.validate_facet_review_receipts import (
    _conflict_proof_valid,
    _negative_proof_valid,
    classify_page_reconciliation,
    validate,
)
from scripts.benchmark.promote_verified_conflict_receipt import promote
from scripts.benchmark.validate_facet_bindings import validate as validate_bindings


def test_receipts_require_facet_pages_and_preserve_contract(tmp_path):
    worksheet = tmp_path / "worksheet.jsonl"
    worksheet.write_text(json.dumps({
        "case_id": "case-1", "original_case_sha256": "c" * 64,
        "source_pdf_sha256": "a" * 64, "original_contract_preserved": True,
        "facet_contracts": [{"node_id": "claim_1", "expected_pages": [30], "expected_terms": ["x"]}],
    }) + "\n")
    output = tmp_path / "receipts.json"
    result = build(worksheet, ["case-1"], "reviewer-a", output)
    assert result["receipt_count"] == 1
    assert result["full_corpus_acceptance"] is False
    assert result["receipts"][0]["review_status"] == "contract_supported"


def test_receipts_reject_flattened_or_missing_facet_scope(tmp_path):
    worksheet = tmp_path / "worksheet.jsonl"
    worksheet.write_text(json.dumps({
        "case_id": "case-1", "original_case_sha256": "c" * 64,
        "source_pdf_sha256": "a" * 64, "original_contract_preserved": True,
        "facet_contracts": [{"node_id": "claim_1", "expected_pages": []}],
    }) + "\n")
    try:
        build(worksheet, ["case-1"], "reviewer-a", tmp_path / "receipts.json")
    except ValueError as exc:
        assert "facet page scope" in str(exc)
    else:
        raise AssertionError("missing facet pages must remain unresolved")


def _fixture_case(**graph):
    return {
        "case_id": "case-1", "query": "What is the value?", "expected_outcome": "answerable",
        "expected_evidence": [{"chunk_id": "c1", "source_document_id": "doc", "page_from": 30, "page_to": 30}],
        "expected_evidence_graph": {"mode": "dependent", "nodes": [
            {"node_id": "claim_1", "expected_chunk_ids": ["c1"], "expected_terms": ["value"],
             "expected_document_ids": ["doc"]}
        ], **graph},
    }


def test_receipt_validator_preserves_facet_pages_and_rejects_top_level_only(tmp_path):
    from scripts.benchmark.validate_semantic_review_worksheet import _case_digest
    fixture = tmp_path / "fixture.jsonl"
    case = _fixture_case()
    fixture.write_text(json.dumps(case) + "\n")
    receipts = tmp_path / "receipts.json"
    receipts.write_text(json.dumps({
        "schema": "facet-review-receipts-v1", "full_corpus_acceptance": False,
        "receipts": [{"case_id": "case-1", "original_case_sha256": _case_digest(case),
            "reviewer": "reviewer", "evidence_basis": "source page", "review_status": "contract_supported",
            "source_pdf_sha256": "a" * 64, "source_text_emitted": False, "auto_approved": False,
            "facets": [{"node_id": "claim_1", "expected_chunk_ids": ["c1"], "expected_terms": ["value"],
                        "expected_pages": [30], "expected_document_ids": ["doc"]}]}]
    }))
    result = validate(fixture, receipts)
    assert result["passed"] is True

    bad = json.loads(receipts.read_text())
    bad["receipts"][0]["facets"][0]["expected_pages"] = []
    receipts.write_text(json.dumps(bad))
    assert validate(fixture, receipts)["passed"] is False


def test_abstention_proofs_require_bounded_negative_or_same_scope_conflict():
    assert not _negative_proof_valid({"negative_scope": {"scope_id": "x", "bounded_queries": ["q"]}})
    base = {"document_id": "d", "version_id": "v", "page": 168, "facet": "field-a"}
    assert _conflict_proof_valid({"conflicting_evidence": [
        {**base, "chunk_id": "a", "evidence_hash": "1", "relation": "conflict_a"},
        {**base, "facet": "field-b", "chunk_id": "b", "evidence_hash": "2", "relation": "conflict_b"},
    ]})
    assert _conflict_proof_valid({"conflicting_evidence": [
        {**base, "chunk_id": "a", "evidence_hash": "1", "relation": "conflict_a"},
        {**base, "page": 169, "facet": "field-b", "chunk_id": "b", "evidence_hash": "2", "relation": "conflict_b"},
    ]})
    assert not _conflict_proof_valid({"conflicting_evidence": [
        {**base, "chunk_id": "a", "evidence_hash": "1", "relation": "conflict_a"},
        {**base, "document_id": "other", "facet": "field-b", "chunk_id": "b", "evidence_hash": "2", "relation": "conflict_b"},
    ]})
    assert not _conflict_proof_valid({"conflicting_evidence": [
        {**base, "chunk_id": "a", "evidence_hash": "1", "relation": "conflict_a"},
        {**base, "facet": "field-a", "chunk_id": "b", "evidence_hash": "2", "relation": "conflict_b"},
    ]})


def test_page_coordinate_mismatch_remains_unresolved():
    result = classify_page_reconciliation({"occurrences": [{"variants": [
        {"status": "content_hash_match", "page_match": False},
    ]}, {"variants": [{"status": "content_hash_match", "page_match": True}]},
        {"variants": [{"status": "content_hash_not_found_in_replay"}]},
        {"variants": [{"status": "contract_only_no_content_hash"}]}]})
    assert result == {"same_page": 1, "coordinate_unresolved": 1, "content_unmatched": 1, "contract_only": 1}


def test_conflict_revision_promotes_only_named_valid_cross_page_receipt(tmp_path):
    source = tmp_path / "source.json"
    output = tmp_path / "revision.json"
    source.write_text(json.dumps({"receipts": [{
        "case_id": "cv-x", "review_status": "unresolved",
        "conflicting_evidence": [
            {"chunk_id": "a", "document_id": "d", "version_id": "v", "page": 104,
             "facet": "presence", "evidence_hash": "1", "relation": "conflict_a"},
            {"chunk_id": "b", "document_id": "d", "version_id": "v", "page": 146,
             "facet": "flaw", "evidence_hash": "2", "relation": "conflict_b"},
        ], "evidence_basis": "saved review"
    }, {"case_id": "other", "review_status": "unresolved",
        "conflicting_evidence": []}]}), encoding="utf-8")
    result = promote(source, output, "cv-x")
    assert result["receipts"][0]["review_status"] == "contract_supported"
    assert result["receipts"][1]["review_status"] == "unresolved"


def test_facet_binding_rejects_term_only_or_missing_replay_provenance(tmp_path):
    fixture = tmp_path / "fixture.jsonl"
    fixture.write_text(json.dumps({
        "case_id": "case-1", "expected_evidence_graph": {"mode": "single", "nodes": [{
            "node_id": "claim", "expected_chunk_ids": ["chunk-1"], "expected_terms": ["alpha"],
            "expected_document_ids": ["doc-1"], "expected_pages": [4]
        }]}, "expected_evidence": [{"chunk_id": "chunk-1", "source_document_id": "doc-1", "page_from": 4, "page_to": 4}]
    }) + "\n")
    scan = tmp_path / "scan.json"
    scan.write_text(json.dumps({"rows": [{
        "case_id": "case-1", "node_id": "claim", "source_pdf_sha256": "a" * 64,
        "candidate_pages": [{"page": 4, "page_text_sha256": "b" * 64}]
    }]}))
    replay = tmp_path / "replay"
    replay.mkdir()
    (replay / "document_1.json").write_text(json.dumps({"produced_chunks": [{
        "chunk_id": "chunk-1", "document_version_id": "ver-1", "source_document_id": "doc-1",
        "content_sha256": "c" * 64, "page_from": 4, "page_to": 4
    }]}))
    bindings = tmp_path / "bindings.json"
    bindings.write_text(json.dumps([{
        "case_id": "case-1", "node_id": "claim", "source_pdf_sha256": "a" * 64,
        "source_document_id": "doc-1", "document_version_id": "ver-1", "page": 4,
        "page_text_sha256": "b" * 64, "chunk_id": "chunk-1", "chunk_content_sha256": "c" * 64,
        "semantic_assertion": "alpha is the requested value in the cited table row",
        "review_source": "test reviewer receipt",
        "source_text_emitted": False
    }]))
    result = validate_bindings(fixture, scan, replay, bindings)
    assert result["passed"] is True
    assert result["accepted_count"] == 1
    bad = json.loads(bindings.read_text())
    bad[0].pop("semantic_assertion")
    bindings.write_text(json.dumps(bad))
    assert validate_bindings(fixture, scan, replay, bindings)["passed"] is False
