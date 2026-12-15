"""Restart/recovery and terminal-state contracts for ingestion UI reconciliation.

These tests intentionally exercise the real UI HTTP handler and the shipped
browser source.  They do not enqueue work, start a worker, touch Postgres
data, or require a running API.  The HTTP tests replace only the handler's
read-only snapshot function with a deterministic source of persisted states.
"""

from __future__ import annotations

from http.server import ThreadingHTTPServer
from json import loads
from pathlib import Path
from threading import Thread
from urllib.request import urlopen

import pytest

from apps.ui import server as ui_server


UI_DIR = Path(__file__).resolve().parents[2] / "apps" / "ui"


class UiHandler(ui_server.ManualsRagUiHandler):
    pass


def _serve():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), UiHandler)
    # These loopback-only handler tests exercise restart reconciliation, not
    # the JWT/session boundary. Keep the opt-in scoped to this server instance.
    httpd.ui_unsafe_local_mode = True
    Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def _step(status: str, *, error: str | None = None, key: str = "parse") -> dict:
    value = {
        "step_key": key,
        "sequence": 1,
        "label": "Parse",
        "status": status,
        "started_at": "2026-10-21T12:00:00Z",
        "completed_at": None,
        "duration_ms": None,
        "detail_json": {"pages": 3} if status == "completed" else {},
        "error": error,
    }
    return value


def _snapshot(status: str, *, failure: bool = False) -> dict:
    return {
        "run_id": "restart-recovery-ingest-1",
        "status": status,
        "failure_class": "WORKER_EXIT" if failure else None,
        "failure_reason": "worker exited before terminal persistence" if failure else None,
        "document_id": "doc-real-manual-1",
        "source_filename": "real-manual.pdf",
        "corpus_id": "manuals_vendor_keyence",
        "ingest_status": "failed" if failure else status,
        "steps": [_step("failed", error="worker exited") if failure else _step(status)],
        "updated_at": "2026-10-21T12:00:01Z",
    }


@pytest.mark.parametrize("status", ["queued", "running", "completed", "succeeded", "failed", "cancelled", "canceled", "stopped"])
def test_sse_reconciles_every_persisted_ingestion_lifecycle_state(monkeypatch, status):
    """A restarted browser must see the persisted state, including all terminals."""

    snapshots = iter([_snapshot("running"), _snapshot(status, failure=status in {"failed", "stopped"})])

    def query(_handler, _run_id):
        try:
            return next(snapshots)
        except StopIteration:
            return _snapshot(status, failure=status in {"failed", "stopped"})

    monkeypatch.setattr(UiHandler, "_query_ingestion_run_snapshot", query)
    monkeypatch.setattr(ui_server, "RUN_EVENT_POLL_SECONDS", 0.001)
    monkeypatch.setattr(ui_server, "RUN_EVENT_STREAM_MAX_SECONDS", 1)
    httpd = _serve()
    try:
        with urlopen(
            f"http://127.0.0.1:{httpd.server_port}/local/ingestion-runs/restart-recovery-ingest-1/subscribe",
            timeout=5,
        ) as response:
            body = response.read().decode("utf-8")
        assert '"status":"running"' in body
        assert f'"status":"{status}"' in body
        expected_updates = 0 if status == "running" else 1
        assert body.count("event: ingestion-update") == expected_updates
        if status in {"failed", "stopped"}:
            assert '"failure_class":"WORKER_EXIT"' in body
            assert '"failure_reason":"worker exited before terminal persistence"' in body
    finally:
        httpd.shutdown()


def test_worker_exit_is_reconciled_as_failure_without_synthetic_completion(monkeypatch):
    """A snapshot read failure must not turn an abandoned run into success."""

    calls = {"count": 0}

    def query(_handler, _run_id):
        calls["count"] += 1
        if calls["count"] == 1:
            return _snapshot("running")
        raise RuntimeError("worker exited")

    monkeypatch.setattr(UiHandler, "_query_ingestion_run_snapshot", query)
    monkeypatch.setattr(ui_server, "RUN_EVENT_POLL_SECONDS", 0.001)
    httpd = _serve()
    try:
        with urlopen(
            f"http://127.0.0.1:{httpd.server_port}/local/ingestion-runs/restart-recovery-ingest-1/subscribe",
            timeout=5,
        ) as response:
            body = response.read().decode("utf-8")
        assert '"status":"running"' in body
        assert '"status":"completed"' not in body
        assert "event: error" in body
        assert "Ingestion event stream failed" in body
    finally:
        httpd.shutdown()


def test_restart_discovery_returns_latest_terminal_run_not_older_running_run(monkeypatch):
    """The overview cannot resurrect an older run after a worker restart."""

    class Cursor:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def execute(self, *_args):
            return None

        def fetchall(self):
            return [
                {"run_id": "terminal-new", "status": "completed", "updated_at": "2026-10-21T12:02:00Z"},
                {"run_id": "worker-old", "status": "running", "updated_at": "2026-10-21T11:00:00Z"},
            ]

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def cursor(self, **_kwargs):
            return Cursor()

    monkeypatch.setattr(ui_server.psycopg, "connect", lambda *_args, **_kwargs: Connection())
    httpd = _serve()
    try:
        with urlopen(f"http://127.0.0.1:{httpd.server_port}/local/ingestion-runs", timeout=5) as response:
            payload = loads(response.read())
        assert payload["latest_run"]["run_id"] == "terminal-new"
        assert payload["active_run"] is None
    finally:
        httpd.shutdown()


def test_ui_reconnects_to_active_run_after_page_restart():
    """The shipped UI must discover active persisted runs, then attach SSE."""

    app_js = (UI_DIR / "app.js").read_text(encoding="utf-8")
    assert "loadIngestionStatus" in app_js
    assert '.filter((run) => ["queued", "running"].includes(String(run.status).toLowerCase()))' in app_js
    assert 'watchIngestionRun(String(run.run_id))' in app_js
    assert 'new EventSource(`/local/ingestion-runs/${encodeURIComponent(runId)}/subscribe`)' in app_js


def test_ui_sse_error_uses_poll_fallback_and_poll_reconciles_terminal_state():
    """SSE outage must fall back to polling instead of leaving a stale spinner."""

    app_js = (UI_DIR / "app.js").read_text(encoding="utf-8")
    assert "source.onerror" in app_js
    assert "INGESTION_FALLBACK_POLL_MS" in app_js
    assert "scheduleIngestionPoll(INGESTION_FALLBACK_POLL_MS)" in app_js
    assert "await loadIngestionStatus()" in app_js
    assert "state.ingestion.followProgress = false" in app_js


def test_terminal_state_contract_is_consistent_between_server_and_ui():
    """Every server terminal status must cause browser stream cleanup."""

    app_js = (UI_DIR / "app.js").read_text(encoding="utf-8")
    for status in sorted(ui_server.TERMINAL_RUN_STATUSES):
        assert status in ui_server.TERMINAL_RUN_STATUSES
        assert f'"{status}"' in app_js, f"UI does not name terminal status {status!r}"
    # This is the actual cleanup guard used by watchIngestionRun, not merely
    # an unrelated status label elsewhere in the application.
    assert 'if (["completed", "succeeded", "failed", "cancelled", "canceled", "stopped"].includes(String(snapshot.status).toLowerCase()))' in app_js


def test_terminal_snapshot_keeps_step_failure_details_for_recovery_diagnostics(monkeypatch):
    """Terminal failure remains inspectable after restart, including step data."""

    terminal = _snapshot("failed", failure=True)
    terminal["steps"].append({**_step("blocked", key="blocked"), "error": "index was not reached"})
    monkeypatch.setattr(UiHandler, "_query_ingestion_run_snapshot", lambda *_args: terminal)
    httpd = _serve()
    try:
        with urlopen(
            f"http://127.0.0.1:{httpd.server_port}/local/ingestion-runs/restart-recovery-ingest-1/subscribe",
            timeout=5,
        ) as response:
            body = response.read().decode("utf-8")
        assert '"failure_class":"WORKER_EXIT"' in body
        assert '"step_key":"parse"' in body
        assert '"step_key":"blocked"' in body
        assert '"error":"index was not reached"' in body
    finally:
        httpd.shutdown()
