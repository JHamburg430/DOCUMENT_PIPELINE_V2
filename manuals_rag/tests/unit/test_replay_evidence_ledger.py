import json
from pathlib import Path

from scripts.benchmark.build_replay_evidence_ledger import build_ledger


ROOT = Path(__file__).parents[2]
REPORTS = ROOT / "test_reports"


def test_replay_evidence_ledger_keeps_case_scope_and_unresolved_page_mapping():
    payload = build_ledger(
        fixture=ROOT / "tests/fixtures/agentic_retrieval_eval_matrix_v1.jsonl",
        manifest=REPORTS / "deterministic_replay_manifest_20261022_host_bound_v1.json",
        comparison=REPORTS / "deterministic_replay_comparison_20261022_v3.json",
        inventory=REPORTS / "historical_chunk_artifact_inventory_20261022_v5.json",
        provenance=REPORTS / "historical_provenance_audit_20261022_host_v1.json",
        replay_dir=REPORTS / "deterministic_replay_20261022_staged_v1/replay",
    )
    assert payload["fixture_sha256"] == "1445a60a0245fe28327b465d86e880be76c1f22b73e241240369eda56a418f0b"
    assert payload["case_count"] == 25
    assert payload["document_count"] == 9
    assert payload["source_text_emitted"] is False
    assert payload["classification_counts"]["historical_contract_only_no_content"] == 8
    unresolved = [
        row for row in payload["cases"]
        if row["classification"] == "content_reproduced_page_coordinate_unresolved"
    ]
    assert len(unresolved) == 1
    assert unresolved[0]["content_hash_matches"][0]["matches"][0]["historical_pages"] == [170]
    assert unresolved[0]["content_hash_matches"][0]["matches"][0]["replay_pages"] == [172]
    assert all(row["acceptance"].startswith("unverified") for row in payload["cases"])
