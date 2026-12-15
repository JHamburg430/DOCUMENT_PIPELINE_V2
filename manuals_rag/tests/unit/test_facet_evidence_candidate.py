import json

from scripts.benchmark.prepare_facet_evidence_candidate import prepare


def test_candidate_preserves_all_cases_and_keeps_unresolved(tmp_path):
    fixture = tmp_path / "fixture.jsonl"
    fixture.write_text("\n".join(json.dumps({"case_id": value}) for value in ("one", "two")) + "\n")
    receipts = tmp_path / "receipts.json"
    receipts.write_text(json.dumps({"receipts": [{"case_id": "one", "review_status": "contract_supported"}]}) + "\n")
    output = tmp_path / "candidate.json"
    result = prepare(fixture, [receipts], output)
    assert result["case_count"] == 2
    assert result["binding_status_counts"] == {"contract_supported": 1, "unresolved": 1}
    assert result["full_corpus_acceptance"] is False
