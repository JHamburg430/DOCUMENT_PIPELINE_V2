import json

from scripts.benchmark.reconcile_source_support_claim import reconcile


def test_source_support_count_is_separate_from_current_binding_acceptance(tmp_path):
    first = tmp_path / "first.md"
    first.write_text("| # | `case-a...` | hash | Page 4 contains all contracted table terms | unresolved |\n")
    second = tmp_path / "second.json"
    second.write_text(json.dumps({"cases": [{
        "case_id": "case-b",
        "source_support": [{"pdf_sha256": "bad", "pages": [8], "finding": "reviewed"}],
    }]}))
    worksheet = tmp_path / "worksheet.jsonl"
    worksheet.write_text(json.dumps({"case_id": "case-a", "source_pdf_sha256": "a" * 64}) + "\n"
                          + json.dumps({"case_id": "case-b", "source_pdf_sha256": "b" * 64}) + "\n")
    result = reconcile(first, second, worksheet)
    assert result["unique_source_supported_case_count"] == 2
    assert result["accepted_case_count"] == 0
    assert result["current_chunk_binding_count"] == 0
    assert result["receipts"][1]["source_hash_reconciled_from_worksheet"] is True
