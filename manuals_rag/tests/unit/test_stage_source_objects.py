from __future__ import annotations

import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/benchmark/stage_source_objects.py"
spec = importlib.util.spec_from_file_location("stage_source_objects", SCRIPT)
assert spec and spec.loader
stage_tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage_tool)


def test_source_uri_scope_rejects_non_originals() -> None:
    try:
        stage_tool._safe_object_name("https://example.invalid/file.pdf")
    except ValueError as exc:
        assert "outside" in str(exc)
    else:
        raise AssertionError("unsafe URI was accepted")


def test_manifest_loader_rejects_non_replay_manifest(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"offline_only": False, "documents": []}))
    try:
        stage_tool._load_manifest(path)
    except ValueError as exc:
        assert "frozen replay" in str(exc)
    else:
        raise AssertionError("mutable manifest was accepted")
