import hashlib
import importlib.util
import json
from pathlib import Path
import sys


_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _ROOT / "scripts" / "benchmark" / "validate_production_acceptance_candidate.py"
_SPEC = importlib.util.spec_from_file_location("validate_production_acceptance_candidate", _SCRIPT)
assert _SPEC and _SPEC.loader
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_v118_candidate_packet_is_structurally_valid_but_not_human_approved():
    report = _MODULE.validate(_ROOT)

    assert report["structurally_valid"] is True
    assert report["production_review_ready"] is False
    assert report["candidate_case_count"] == 218
    assert report["heldout_tuning_document_overlap"] == []
    assert report["category_counts"] == {
        "conflicting_evidence": 2,
        "cross_document": 4,
        "dependent_multi_hop": 4,
        "entity_resolution": 2,
        "exact_structured_lookup": 135,
        "parallel_multi_part": 4,
        "single_hop_control": 65,
        "unanswerable": 2,
    }
    assert len(report["review"]["human_review_pending_case_ids"]) == 218
    assert len(report["review"]["source_reanchor_pending_case_ids"]) == 218
    assert len(report["review"]["dependency_relationship_review_case_ids"]) == 6
    assert len(report["review"]["negative_absence_review_case_ids"]) == 4


def test_v118_strict_validation_fails_closed_until_review_is_complete():
    report = _MODULE.validate(_ROOT, require_reviewed=True)

    assert report["production_review_ready"] is False
    assert any("218 cases are not human-reviewed" in blocker for blocker in report["blockers"])
    assert any("218 cases lack source-snippet" in blocker for blocker in report["blockers"])
    assert any("218 worksheet rows" in blocker for blocker in report["blockers"])


def test_v118_manifest_pins_current_tuning_bytes_and_records_legacy_drift():
    manifest = json.loads((
        _ROOT / "tests/fixtures/heldout_retrieval_eval_production_v118_candidate_manifest.json"
    ).read_text(encoding="utf-8"))
    tuning = json.loads((_ROOT / manifest["tuning_manifest"]["path"]).read_text(encoding="utf-8"))
    audit = json.loads((_ROOT / manifest["audit"]["path"]).read_text(encoding="utf-8"))

    for entry in tuning["datasets"]:
        assert _sha256(_ROOT / entry["path"]) == entry["sha256"]
    current_agent_bank_hash = _sha256(_ROOT / "tests/fixtures/agentic_retrieval_eval_matrix_v1.jsonl")
    assert current_agent_bank_hash == "1445a60a0245fe28327b465d86e880be76c1f22b73e241240369eda56a418f0b"
    assert "fbff861ca1394d281cba9ce63dff090e4024568f72fca1cf0fd46e7fac04d124" in audit[
        "legacy_tuning_hash_drift"
    ]
