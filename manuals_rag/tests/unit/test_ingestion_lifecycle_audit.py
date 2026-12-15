"""Read-only ingestion lifecycle audit tests.

These tests use mocked database snapshots and an in-process HTTP server.  They
do not upload documents, start workers, connect to a live API, or mutate the
ingestion database.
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


class _Handler(ui_server.ManualsRagUiHandler):
    pass


def _serve():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    # These loopback-only handler tests exercise lifecycle behavior, not the
    # JWT/session boundary. Opt in on this server instance without changing
    # the production default or module-level authentication state.
    httpd.ui_unsafe_local_mode = True
    Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def _snapshot(status: str, *, steps=None, **extra):
    return {
        "run_id": "ingest-audit-1",
        "status": status,
        "failure_class": None,
        "failure_reason": None,
        "steps": steps or [],
        **extra,
    }


def _step(key: str, sequence: int, status: str, **extra):
    return {
        "step_key": key,
        "sequence": sequence,
        "label": key.replace("_", " ").title(),
        "status": status,
        **extra,
    }


def _event_payloads(body: str):
    return [
        loads(line.removeprefix("data: "))
        for line in body.splitlines()
        if line.startswith("data: ")
    ]


@pytest.mark.parametrize("terminal", ["completed", "failed", "cancelled", "stopped"])
def test_ingestion_sse_replays_queued_running_and_each_terminal_state(monkeypatch, terminal):
    snapshots = iter(
        [
            _snapshot("queued", steps=[_step("parse", 1, "queued")]),
            _snapshot("running", steps=[_step("parse", 1, "running")]),
            _snapshot(
                terminal,
                steps=[_step("parse", 1, "completed" if terminal == "completed" else "failed")],
                failure_class=None if terminal == "completed" else "worker_exit",
                failure_reason=None if terminal == "completed" else f"terminal {terminal}",
            ),
        ]
    )

    def next_snapshot(_handler, _run_id):
        try:
            return next(snapshots)
        except StopIteration:
            return None

    monkeypatch.setattr(_Handler, "_query_ingestion_run_snapshot", next_snapshot)
    monkeypatch.setattr(ui_server, "RUN_EVENT_POLL_SECONDS", 0.001)
    monkeypatch.setattr(ui_server, "RUN_EVENT_STREAM_MAX_SECONDS", 1)
    httpd = _serve()
    try:
        with urlopen(
            f"http://127.0.0.1:{httpd.server_port}/local/ingestion-runs/ingest-audit-1/subscribe",
            timeout=5,
        ) as response:
            body = response.read().decode("utf-8")
        assert '"status":"queued"' in body
        assert '"status":"running"' in body
        payloads = _event_payloads(body)
        assert any(payload.get("status") == terminal for payload in payloads)
        assert body.count("event: ingestion-update") == 2
        # The stream must stop at the first terminal snapshot; it must not
        # synthesize completion after a failure, cancellation, or worker exit.
        assert sum(payload.get("status") == terminal for payload in payloads) == 1
    finally:
        httpd.shutdown()


def test_ingestion_sse_preserves_every_step_and_failure_details(monkeypatch):
    terminal = _snapshot(
        "failed",
        failure_class="parse_failed",
        failure_reason="missing grounded firmware evidence",
        steps=[
            _step("upload", 1, "completed", detail_json={"bytes": 10}),
            _step("parse", 2, "completed", detail_json={"pages": 4}),
            _step("metadata", 3, "failed", error="firmware evidence missing"),
            _step("index", 4, "blocked"),
        ],
    )
    monkeypatch.setattr(_Handler, "_query_ingestion_run_snapshot", lambda *_args: terminal)
    httpd = _serve()
    try:
        with urlopen(
            f"http://127.0.0.1:{httpd.server_port}/local/ingestion-runs/ingest-audit-1/subscribe",
            timeout=5,
        ) as response:
            body = response.read().decode("utf-8")
        assert '"failure_class":"parse_failed"' in body
        assert '"failure_reason":"missing grounded firmware evidence"' in body
        for key in ("upload", "parse", "metadata", "index"):
            assert f'"step_key":"{key}"' in body
        assert '"error":"firmware evidence missing"' in body
        assert '"detail_json":{"bytes":10}' in body
    finally:
        httpd.shutdown()


def test_ingestion_sse_does_not_claim_completion_when_snapshot_lookup_exits(monkeypatch):
    calls = {"count": 0}

    def exiting_snapshot(_handler, _run_id):
        calls["count"] += 1
        if calls["count"] == 1:
            return _snapshot("running", steps=[_step("parse", 1, "running")])
        raise RuntimeError("worker snapshot unavailable")

    monkeypatch.setattr(_Handler, "_query_ingestion_run_snapshot", exiting_snapshot)
    monkeypatch.setattr(ui_server, "RUN_EVENT_POLL_SECONDS", 0.001)
    httpd = _serve()
    try:
        with urlopen(
            f"http://127.0.0.1:{httpd.server_port}/local/ingestion-runs/ingest-audit-1/subscribe",
            timeout=5,
        ) as response:
            body = response.read().decode("utf-8")
        assert '"status":"running"' in body
        assert '"status":"completed"' not in body
        assert "event: error" in body
        assert "Ingestion event stream failed" in body
    finally:
        httpd.shutdown()


def test_ingestion_listing_does_not_promote_older_running_row_over_newer_terminal(monkeypatch):
    class Cursor:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def execute(self, *_args):
            return None

        def fetchall(self):
            return [
                {"run_id": "new", "status": "failed", "updated_at": "2026-10-21T12:01:00Z"},
                {"run_id": "old", "status": "running", "updated_at": "2026-10-21T11:00:00Z"},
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
        assert payload["latest_run"]["run_id"] == "new"
        assert payload["active_run"] is None
    finally:
        httpd.shutdown()


def test_ingestion_ui_declares_sse_first_poll_fallback_and_terminal_reconciliation():
    app_js = (UI_DIR / "app.js").read_text(encoding="utf-8")

    assert "function watchIngestionRun(runId)" in app_js
    assert "new EventSource(`/local/ingestion-runs/" in app_js
    assert 'source.addEventListener("ingestion-update", applySnapshot)' in app_js
    assert "scheduleIngestionPoll(INGESTION_FALLBACK_POLL_MS)" in app_js
    assert "applyIngestionSnapshot(snapshot)" in app_js
    assert 'state.ingestion.followProgress = false' in app_js
    assert 'status))' in app_js or 'String(snapshot.status).toLowerCase()' in app_js
