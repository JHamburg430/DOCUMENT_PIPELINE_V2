from __future__ import annotations

from datetime import datetime, timezone
from http.server import ThreadingHTTPServer
import json
from threading import Thread
from time import monotonic
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

import pytest

from apps.ui.durable_journal import JournalConflictError, ProgressJsonlBridge, SQLiteEventJournal
from apps.ui.event_envelope import EventEnvelope, EventValidationError, make_event
from apps.ui.run_registry import RunRegistry
from apps.ui import server as ui_server
from apps.ui.sse_replay import (
    ReplayRequestError,
    encode_sse,
    envelope_from_persisted_row,
    parse_replay_cursor,
)


def _event(sequence: int, *, run_id: str = "run-1", event_id: str | None = None) -> EventEnvelope:
    return make_event(
        event_id=event_id,
        sequence=sequence,
        timestamp="2026-09-24T12:00:00.000Z",
        run_id=run_id,
        workflow="evaluation",
        phase="case_completed",
        entity_type="question",
        entity_id=f"question-{sequence}",
        status="running",
        payload={"value": sequence},
    )


def test_event_envelope_round_trip_is_complete_and_defensive():
    event = _event(1)
    data = event.to_dict()
    assert set(data) == {
        "event_id", "sequence", "timestamp", "run_id", "parent_run_id", "workflow",
        "phase", "entity_type", "entity_id", "status", "completed", "total",
        "provisional", "payload", "artifact_ref",
    }
    data["payload"]["value"] = 99
    assert event.payload == {"value": 1}
    assert EventEnvelope.from_mapping(event.to_dict()) == event


@pytest.mark.parametrize(
    "mutation, message",
    [
        ({"event_id": "not-a-uuid"}, "event_id"),
        ({"sequence": 0}, "sequence"),
        ({"timestamp": "2026-09-24T12:00:00"}, "timezone"),
        ({"payload": []}, "payload"),
        ({"completed": "false"}, "completed"),
    ],
)
def test_event_envelope_fails_closed(mutation, message):
    data = _event(1).to_dict()
    data.update(mutation)
    with pytest.raises(EventValidationError, match=message):
        EventEnvelope.from_mapping(data)


def test_event_envelope_rejects_missing_and_unknown_fields():
    data = _event(1).to_dict()
    data.pop("artifact_ref")
    with pytest.raises(EventValidationError, match="missing required"):
        EventEnvelope.from_mapping(data)
    data = _event(1).to_dict()
    data["surprise"] = True
    with pytest.raises(EventValidationError, match="unknown fields"):
        EventEnvelope.from_mapping(data)


def test_sqlite_journal_is_ordered_idempotent_and_bounded(tmp_path):
    journal = SQLiteEventJournal(tmp_path / "events.sqlite3", max_events_per_run=2)
    first = _event(1)
    assert journal.append(first) == first
    assert journal.append(first) == first
    journal.append(_event(2))
    journal.append(_event(3))
    page = journal.replay("run-1", after=0, limit=20)
    assert [event.sequence for event in page.events] == [2, 3]
    assert page.oldest_sequence == 2
    assert page.newest_sequence == 3
    assert page.truncated is True
    journal.close()


def test_sqlite_journal_rejects_event_id_and_sequence_conflicts(tmp_path):
    journal = SQLiteEventJournal(tmp_path / "events.sqlite3")
    first = _event(1)
    journal.append(first)
    with pytest.raises(JournalConflictError, match="event_id"):
        journal.append(_event(2, event_id=first.event_id))
    with pytest.raises(JournalConflictError, match="sequence"):
        journal.append(_event(1))


def test_sqlite_journal_redacts_content_and_prunes_by_tenant_and_run(tmp_path):
    journal = SQLiteEventJournal(tmp_path / "events.sqlite3")
    old = "2026-01-01T00:00:00.000Z"
    first = journal.publish(
        run_id="run-a",
        workflow="evaluation",
        phase="model_completed",
        entity_type="question",
        entity_id="q1",
        status="completed",
        payload={"tenant_id": "tenant-a", "raw_response": "private model output"},
        artifact_ref="https://objects.invalid/result?token=private-token",
        timestamp=old,
    )
    journal.publish(
        run_id="run-b",
        workflow="evaluation",
        phase="model_completed",
        entity_type="question",
        entity_id="q2",
        status="completed",
        payload={"tenant_id": "tenant-a", "raw_response": "other private output"},
        timestamp=old,
    )
    saved = journal.replay("run-a").events[0]
    assert "private model output" not in json.dumps(saved.to_dict())
    assert "private-token" not in saved.artifact_ref
    assert saved.artifact_ref == first.artifact_ref
    assert saved.payload["raw_response"]["telemetry_content"] == "redacted"

    cutoff = datetime(2026, 2, 1, tzinfo=timezone.utc)
    assert journal.prune(
        created_before=cutoff, run_id="run-a", tenant_id="tenant-a"
    ) == 1
    assert journal.replay("run-a").events
    assert journal.prune(
        created_before=cutoff,
        run_id="run-a",
        tenant_id="tenant-a",
        dry_run=False,
    ) == 1
    assert journal.replay("run-a").events == ()
    assert journal.replay("run-b").events
    journal.close()


def test_progress_jsonl_bridge_is_deterministic_and_fail_closed(tmp_path):
    journal = SQLiteEventJournal(tmp_path / "events.sqlite3")
    bridge = ProgressJsonlBridge(journal, run_id="cli-run", workflow="evaluation")
    line = '{"event":"case_completed","entity_id":"case-1","total":3}'
    first = bridge.consume(line)
    replayed = bridge.consume(line)
    assert replayed == first
    assert journal.replay("cli-run").events == (first,)
    with pytest.raises(EventValidationError, match="valid JSON"):
        bridge.consume("not-json")
    with pytest.raises(EventValidationError, match="non-empty event"):
        bridge.consume("{}")


def test_registry_tracks_subscribers_without_claiming_artifact_authority():
    registry = RunRegistry()
    registry.observe("run-1", workflow="evaluation", status="running", last_sequence=4)
    assert registry.subscriber_opened("run-1").subscribers == 1
    completed = registry.observe("run-1", status="completed", last_sequence=5)
    assert completed.terminal is True
    assert completed.metadata == {}
    assert registry.subscriber_closed("run-1").subscribers == 0


def test_activity_log_reconciles_stale_nonterminal_events_without_rewriting_journal(
    monkeypatch, tmp_path
):
    journal = SQLiteEventJournal(tmp_path / "events.sqlite3")
    stale = _event(1, run_id="agent-run-stale")
    journal.append(stale)
    monkeypatch.setattr(ui_server, "_component_run_snapshot", lambda _run_id: None)

    projected, active_run_ids = ui_server._activity_log_projection(journal.recent())

    assert active_run_ids == []
    assert projected[0]["status"] == "running"
    assert projected[0]["active"] is False
    assert projected[0]["current_status"] == "inactive"
    assert projected[0]["run_activity"] == {
        "active": False,
        "current_status": "inactive",
        "recorded_status": "running",
        "authority": "no_live_controller_or_lock",
        "reconciled": True,
    }
    assert journal.replay(stale.run_id).events == (stale,)
    journal.close()


def test_activity_log_only_reports_controller_authorized_nonterminal_run_active(monkeypatch):
    events = [
        _event(1, run_id="agent-run-live"),
        _event(1, run_id="agent-run-finished"),
    ]
    snapshots = {
        "agent-run-live": {"id": "agent-run-live", "status": "running"},
        "agent-run-finished": {"id": "agent-run-finished", "status": "completed"},
    }
    monkeypatch.setattr(ui_server, "_component_run_snapshot", snapshots.get)

    projected, active_run_ids = ui_server._activity_log_projection(events)

    by_run = {item["run_id"]: item for item in projected}
    assert active_run_ids == ["agent-run-live"]
    assert by_run["agent-run-live"]["active"] is True
    assert by_run["agent-run-live"]["run_activity"]["authority"] == "controller_or_lock"
    assert by_run["agent-run-finished"]["active"] is False
    assert by_run["agent-run-finished"]["current_status"] == "completed"
    assert by_run["agent-run-finished"]["run_activity"]["reconciled"] is True


def test_activity_log_authority_failure_fails_closed(monkeypatch):
    event = _event(1, run_id="agent-run-lookup-error")
    monkeypatch.setattr(
        ui_server,
        "_component_run_snapshot",
        lambda _run_id: (_ for _ in ()).throw(RuntimeError("authority unavailable")),
    )

    projected, active_run_ids = ui_server._activity_log_projection([event])

    assert active_run_ids == []
    assert projected[0]["active"] is False
    assert projected[0]["run_activity"]["authority"] == "no_live_controller_or_lock"


def test_replay_cursor_prefers_last_event_id_and_fails_closed():
    assert parse_replay_cursor("7", "3") == 7
    assert parse_replay_cursor(None, "3") == 3
    assert parse_replay_cursor(None, None) == 0
    with pytest.raises(ReplayRequestError):
        parse_replay_cursor("bad", None)
    with pytest.raises(ReplayRequestError):
        parse_replay_cursor("-1", None)


def test_persisted_row_adapter_and_sse_encoding_preserve_payload():
    row = {
        "event_index": 9,
        "event_json": {"event": "case_completed", "case_id": "case-9", "status": "completed"},
        "created_at": datetime(2026, 9, 24, 12, 0, tzinfo=timezone.utc),
    }
    event = envelope_from_persisted_row("run-9", row, workflow="evaluation")
    encoded = encode_sse(event).decode()
    assert event.sequence == 9
    assert event.payload == row["event_json"]
    assert encoded.startswith("id: 9\nevent: run-event\ndata: ")


class EventHandler(ui_server.ManualsRagUiHandler):
    event_rows = [
        {
            "event_index": 1,
            "event_json": {"event": "eval_started", "status": "running"},
            "created_at": "2026-09-24T12:00:00Z",
        },
        {
            "event_index": 2,
            "event_json": {"event": "eval_completed", "status": "completed", "completed": True},
            "created_at": "2026-09-24T12:00:00.050Z",
        },
    ]

    def _query_run_events(self, run_id, *, after, limit):
        assert run_id == "run-http"
        return [dict(row) for row in self.event_rows if row["event_index"] > after][:limit]

    def _query_run_snapshot(self, run_id):
        return {"id": run_id, "run_type": "evaluation", "status": "completed"}

    def log_message(self, *_args):
        return


def _serve():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), EventHandler)
    # These tests exercise replay/SSE semantics rather than authentication.
    # Opt into the production code's explicit loopback-only development mode
    # instead of relying on the pre-hardening anonymous route behavior.
    httpd.ui_unsafe_local_mode = True
    httpd.ui_bind_host = "127.0.0.1"
    thread = Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd


def test_snapshot_endpoint_preserves_poll_shape_and_adds_envelope():
    httpd = _serve()
    try:
        request = Request(
            f"http://127.0.0.1:{httpd.server_port}/local/run-events?run_id=run-http&after=1"
        )
        with urlopen(request, timeout=5) as response:
            rows = json.load(response)
            assert response.headers["X-Event-Replay-After"] == "1"
        assert [row["event_index"] for row in rows] == [2]
        assert rows[0]["event_json"]["event"] == "eval_completed"
        assert rows[0]["envelope"]["sequence"] == 2
    finally:
        httpd.shutdown()


def test_sse_endpoint_replays_from_last_event_id_with_subsecond_transport():
    httpd = _serve()
    started = monotonic()
    try:
        request = Request(
            f"http://127.0.0.1:{httpd.server_port}/local/run-events/subscribe?run_id=run-http",
            headers={"Last-Event-ID": "1", "Accept": "text/event-stream"},
        )
        with urlopen(request, timeout=5) as response:
            body = response.read().decode()
            assert response.headers["Content-Type"].startswith("text/event-stream")
            assert response.headers["X-Event-Replay-After"] == "1"
        elapsed = monotonic() - started
        assert "event: snapshot" in body
        assert "id: 2\nevent: run-event" in body
        assert "id: 1\n" not in body
        assert elapsed < 1.0
    finally:
        httpd.shutdown()


def test_http_endpoint_rejects_malformed_last_event_id():
    httpd = _serve()
    try:
        request = Request(
            f"http://127.0.0.1:{httpd.server_port}/local/run-events/subscribe?run_id=run-http",
            headers={"Last-Event-ID": "nope"},
        )
        with pytest.raises(HTTPError) as error:
            urlopen(request, timeout=5)
        assert error.value.code == 400
    finally:
        httpd.shutdown()


def test_component_sse_drives_provisional_cell_to_terminal_reconciliation_and_poll_fallback(monkeypatch, tmp_path):
    run_id = f"agent-matrix-{uuid4().hex[:12]}"
    journal = SQLiteEventJournal(tmp_path / "ui-events.sqlite3")
    monkeypatch.setattr(ui_server, "UI_EVENT_JOURNAL", journal)
    ui_server.AGENT_MATRIX_JOBS[run_id] = {
        "id": run_id,
        "status": "running",
        "limit": 1,
        "completed_questions": 0,
    }
    ui_server._publish_component_event(
        run_id,
        workflow="agent_matrix",
        phase="job_started",
        status="running",
        payload={"limit": 1},
        total=1,
    )
    ui_server._publish_component_event(
        run_id,
        workflow="agent_matrix",
        phase="matrix_cell",
        status="running",
        entity_type="matrix_cell",
        entity_id="case-1:retrieval",
        provisional=True,
        payload={
            "case_id": "case-1",
            "matrix_key": "retrieval",
            "cell": {"status": "pass", "label": "PASS", "detail": "source evidence retained"},
        },
        total=1,
    )
    ui_server.AGENT_MATRIX_JOBS[run_id].update(status="completed", completed_questions=1)
    ui_server._publish_component_event(
        run_id,
        workflow="agent_matrix",
        phase="job_completed",
        status="completed",
        provisional=False,
        payload={"completed_questions": 1},
        total=1,
    )

    httpd = _serve()
    started = monotonic()
    try:
        with urlopen(
            Request(
                f"http://127.0.0.1:{httpd.server_port}/local/run-events/subscribe?run_id={run_id}",
                headers={"Accept": "text/event-stream"},
            ),
            timeout=5,
        ) as response:
            body = response.read().decode()
        elapsed = monotonic() - started
        print(f"loopback_component_sse_latency_ms={elapsed * 1000:.2f}")
        assert "event: snapshot" in body
        assert '"phase":"matrix_cell"' in body
        assert '"provisional":true' in body
        assert body.index('"phase":"matrix_cell"') < body.index('"phase":"job_completed"')
        assert '"provisional":false' in body
        assert elapsed < 1.0

        reconnect = Request(
            f"http://127.0.0.1:{httpd.server_port}/local/run-events/subscribe?run_id={run_id}&after=0",
            headers={"Last-Event-ID": "2", "Accept": "text/event-stream"},
        )
        with urlopen(reconnect, timeout=5) as response:
            replay = response.read().decode()
            assert response.headers["X-Event-Replay-After"] == "2"
        assert "id: 3\nevent: run-event" in replay
        assert "id: 1\n" not in replay
        assert "id: 2\n" not in replay

        with urlopen(
            f"http://127.0.0.1:{httpd.server_port}/local/run-events?run_id={run_id}&after=1",
            timeout=5,
        ) as response:
            rows = json.load(response)
            assert response.headers["X-Event-Replay-Cursor"] == "3"
        assert [row["event_index"] for row in rows] == [2, 3]
        assert rows[0]["envelope"]["phase"] == "matrix_cell"
        assert rows[1]["envelope"]["phase"] == "job_completed"
    finally:
        httpd.shutdown()
        ui_server.AGENT_MATRIX_JOBS.pop(run_id, None)
        journal.close()
        ui_server.UI_EVENT_JOURNAL = None
