from __future__ import annotations

import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, relative: str):
    path = ROOT / relative
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


manifest_tool = _load("replay_manifest", "scripts/benchmark/prepare_deterministic_replay_manifest.py")
replay_tool = _load("chunk_replay", "scripts/benchmark/run_deterministic_chunk_replay.py")


def test_manifest_preserves_fixture_and_all_historical_variants() -> None:
    candidate = ROOT / "test_reports/preflight_reconciliation_candidate_20261022_scope_corrected.json"
    inventory = ROOT / "test_reports/historical_chunk_artifact_inventory_20261022_v5.json"
    result = manifest_tool.prepare(candidate, inventory, ROOT / "tmp_eval_docs_small")

    assert result["offline_only"] is True
    assert result["source_fetch"] is False
    assert result["model_calls"] is False
    assert result["store_writes"] is False
    assert result["fixture_immutable"] is True
    assert result["document_count"] == 9
    # There are 24 unique historical IDs, but one ID is referenced under two
    # source-document scopes; the manifest intentionally preserves both.
    assert result["historical_expected_chunk_count"] == 25
    assert sum(len(row["replay_target_chunk_ids"]) for row in result["documents"]) == 25
    assert sum(len(row["historical_variants"]) for row in result["documents"]) == 38


def test_missing_source_is_blocked_without_fetch_or_parser(tmp_path: Path) -> None:
    document = {
        "source_document_id": "doc",
        "document_version_id": "version",
        "source_filename": "missing.pdf",
        "source_path": str(tmp_path / "missing.pdf"),
        "expected_chunk_ids": ["expected"],
        "replay_target_chunk_ids": ["expected"],
        "historical_variants": {"expected": [{"content_present": True}]},
    }
    result = replay_tool.replay_document(document, tmp_path, timeout_seconds=1)
    assert result["status"] == "blocked"
    assert result["reason"] == "LOCAL_SOURCE_PDF_UNAVAILABLE_NO_FETCH_PERMITTED"
    saved = json.loads(next(tmp_path.glob("document_*.json")).read_text())
    assert saved["status"] == "blocked"
    assert "content" not in saved


def test_replay_writes_durable_terminal_progress_for_all_missing_documents(tmp_path: Path) -> None:
    manifest = {
        "offline_only": True,
        "source_fetch": False,
        "store_writes": False,
        "documents": [
            {
                "source_document_id": "doc-1",
                "document_version_id": "ver-1",
                "source_filename": "one.pdf",
                "source_path": str(tmp_path / "one.pdf"),
                "expected_chunk_ids": [],
                "replay_target_chunk_ids": [],
                "historical_variants": {},
            },
            {
                "source_document_id": "doc-2",
                "document_version_id": "ver-2",
                "source_filename": "two.pdf",
                "source_path": str(tmp_path / "two.pdf"),
                "expected_chunk_ids": [],
                "replay_target_chunk_ids": [],
                "historical_variants": {},
            },
        ],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    summary = replay_tool.run(manifest_path, tmp_path / "out", timeout_seconds=1)
    assert summary["documents"] == 2
    assert summary["blocked"] == 2
    progress = json.loads((tmp_path / "out/progress.json").read_text())
    assert progress["status"] == "completed"
    assert sorted(progress["blocked"]) == ["one.pdf", "two.pdf"]
    assert (tmp_path / "out/summary.json").is_file()


def test_replay_persists_actionable_parser_failure_details(monkeypatch, tmp_path: Path) -> None:
    manifest = {
        "offline_only": True,
        "source_fetch": False,
        "store_writes": False,
        "documents": [{
            "source_document_id": "doc-1",
            "document_version_id": "ver-1",
            "source_filename": "one.pdf",
            "source_path": str(tmp_path / "one.pdf"),
            "expected_chunk_ids": [],
            "replay_target_chunk_ids": [],
            "historical_variants": {},
        }],
    }
    source = tmp_path / "one.pdf"
    source.write_bytes(b"not-a-real-pdf")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))

    def fail_parser(*_args, **_kwargs):
        raise RuntimeError("parser worker exited with code 17")

    monkeypatch.setattr(replay_tool, "parse_document_isolated", fail_parser)
    summary = replay_tool.run(manifest_path, tmp_path / "out", timeout_seconds=1)

    assert summary["failed"] == 1
    result = json.loads(next((tmp_path / "out").glob("document_*.json")).read_text())
    assert result["reason"] == "RuntimeError"
    assert result["error"] == "parser worker exited with code 17"
