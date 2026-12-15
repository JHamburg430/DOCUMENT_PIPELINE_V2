from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "watch_ui_run.py"
SPEC = importlib.util.spec_from_file_location("watch_ui_run", SCRIPT)
assert SPEC and SPEC.loader
watcher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(watcher)


class _Response:
    def __init__(self, payload: object):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")


def _run(monkeypatch, tmp_path, responses, *, run_id="run-1"):
    state_file = tmp_path / "watch.json"
    remaining = iter(responses)

    def open_next(*_args, **_kwargs):
        item = next(remaining)
        if isinstance(item, Exception):
            raise item
        return _Response(item)

    monkeypatch.setattr(watcher, "urlopen", open_next)
    monkeypatch.setattr(watcher.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT),
            "--status-url",
            "http://ui/status",
            "--run-id",
            run_id,
            "--state-file",
            str(state_file),
            "--interval",
            "0",
        ],
    )
    code = watcher.main()
    return code, json.loads(state_file.read_text(encoding="utf-8"))


def test_watcher_accepts_direct_completed_snapshot(monkeypatch, tmp_path):
    code, state = _run(
        monkeypatch,
        tmp_path,
        [{"run_id": "run-1", "status": "COMPLETED", "progress": {"completed": 11}}],
    )

    assert code == 0
    assert state["run"]["status"] == "COMPLETED"
    assert state["watch_error_count"] == 0


def test_watcher_unwraps_nested_job_snapshot(monkeypatch, tmp_path):
    code, state = _run(
        monkeypatch,
        tmp_path,
        [{"active_job": {"id": "run-1", "status": "completed", "completed_questions": 4}}],
    )

    assert code == 0
    assert state["run"]["id"] == "run-1"
    assert state["run"]["completed_questions"] == 4


def test_watcher_persists_failure_and_returns_nonzero(monkeypatch, tmp_path):
    code, state = _run(
        monkeypatch,
        tmp_path,
        [{"runs": [{"id": "run-1", "status": "failed", "error": "parse failed"}]}],
    )

    assert code == 1
    assert state["run"]["error"] == "parse failed"


def test_watcher_survives_transient_status_outage(monkeypatch, tmp_path):
    code, state = _run(
        monkeypatch,
        tmp_path,
        [OSError("connection reset"), {"runs": [{"run_id": "run-1", "status": "completed"}]}],
    )

    assert code == 0
    assert state["run"]["status"] == "completed"
    assert state["watch_error"] is None
    assert state["watch_error_count"] == 1


def test_watcher_expands_run_id_placeholder(monkeypatch, tmp_path):
    requested = []

    def open_next(url, *_args, **_kwargs):
        requested.append(url)
        return _Response({"run_id": "run/with space", "status": "completed"})

    monkeypatch.setattr(watcher, "urlopen", open_next)
    monkeypatch.setattr(watcher.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT),
            "--status-url",
            "https://ui/jobs/{id}",
            "--run-id",
            "run/with space",
            "--state-file",
            str(tmp_path / "watch.json"),
        ],
    )

    assert watcher.main() == 0
    assert requested == ["https://ui/jobs/run%2Fwith%20space"]
