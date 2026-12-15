from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from apps.api import main as api_main
from manuals_rag_common.ingestion_admission import (
    AdmissionMetadataError,
    AdmissionState,
    AdmissionStateError,
    STATE_SCHEMA,
    get_admission_state,
    set_admission_state,
)


class FakeRedis:
    def __init__(self, raw: str | None = None, *, fail: bool = False) -> None:
        self.raw = raw
        self.fail = fail
        self.eval_calls = 0

    def get(self, _key: str):
        if self.fail:
            raise ConnectionError("unavailable")
        return self.raw

    def eval(self, _script: str, _number_of_keys: int, _key: str, desired: str, encoded: str):
        if self.fail:
            raise ConnectionError("unavailable")
        self.eval_calls += 1
        if self.raw is not None:
            current = json.loads(self.raw)
            if current["paused"] is (desired == "1"):
                return [0, self.raw]
        self.raw = encoded
        return [1, encoded]


def _state(*, paused: bool = True) -> AdmissionState:
    return AdmissionState(
        schema=STATE_SCHEMA,
        paused=paused,
        changed_at="2026-10-22T12:00:00Z",
        actor="backup-admin",
        reason="canary backup capture",
    )


def _settings(monkeypatch, *, app_env: str = "local") -> None:
    monkeypatch.setattr(
        api_main,
        "settings",
        replace(api_main.settings, app_env=app_env, rate_limit_enabled=False),
    )


def test_shared_state_absence_means_open_and_malformed_state_fails_closed() -> None:
    assert get_admission_state(FakeRedis(), "gate").paused is False
    with pytest.raises(AdmissionStateError, match="malformed"):
        get_admission_state(FakeRedis("not-json"), "gate")


def test_pause_and_resume_are_atomic_and_idempotent() -> None:
    redis = FakeRedis()
    now = datetime(2026, 10, 22, 12, 30, tzinfo=timezone.utc)

    paused, first_changed = set_admission_state(
        redis,
        "gate",
        paused=True,
        actor="alice",
        reason="backup capture",
        now=now,
    )
    repeated, second_changed = set_admission_state(
        redis,
        "gate",
        paused=True,
        actor="bob",
        reason="different retry reason",
        now=now,
    )
    resumed, resume_changed = set_admission_state(
        redis,
        "gate",
        paused=False,
        actor="alice",
        reason="backup verified",
        now=now,
    )

    assert (first_changed, second_changed, resume_changed) == (True, False, True)
    assert repeated == paused
    assert repeated.actor == "alice"
    assert resumed.paused is False
    assert resumed.reason == "backup verified"


def test_audit_reason_is_bounded_and_rejects_control_characters() -> None:
    with pytest.raises(AdmissionMetadataError):
        set_admission_state(FakeRedis(), "gate", paused=True, actor="alice", reason="x" * 257)
    with pytest.raises(AdmissionMetadataError):
        set_admission_state(FakeRedis(), "gate", paused=True, actor="alice", reason="backup; cat /secret")


@pytest.mark.parametrize(
    "path",
    [
        "/documents/upload",
        "/documents/doc-1/ingest",
        "/documents/doc-1/reingest",
    ],
)
def test_pause_rejects_every_ingestion_route_before_route_mutation(monkeypatch, path: str) -> None:
    _settings(monkeypatch)
    monkeypatch.setattr(api_main, "get_admission_state", lambda *_args: _state())
    monkeypatch.setattr(api_main, "execute", lambda *_args, **_kwargs: pytest.fail("database mutation"))
    monkeypatch.setattr(api_main, "enqueue", lambda *_args, **_kwargs: pytest.fail("queue mutation"))

    class ForbiddenStore:
        def __init__(self, *_args, **_kwargs):
            pytest.fail("object storage access")

    monkeypatch.setattr(api_main, "ObjectStore", ForbiddenStore)
    client = TestClient(api_main.app)
    if path.endswith("/upload"):
        response = client.post(
            path,
            headers={"Authorization": "Bearer admin-token"},
            files={"files": ("manual.pdf", b"bytes-must-not-be-consumed", "application/pdf")},
        )
    else:
        response = client.post(path, headers={"Authorization": "Bearer admin-token"})

    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "INGESTION_ADMISSION_PAUSED"


def test_production_state_failure_rejects_before_ingestion_mutation(monkeypatch) -> None:
    _settings(monkeypatch, app_env="production")
    monkeypatch.setattr(
        api_main,
        "redis_client",
        lambda: (_ for _ in ()).throw(ConnectionError("redis unavailable")),
    )
    monkeypatch.setattr(api_main, "fetch_one", lambda *_args: pytest.fail("database read"))
    monkeypatch.setattr(api_main, "execute", lambda *_args: pytest.fail("database mutation"))
    monkeypatch.setattr(api_main, "enqueue", lambda *_args: pytest.fail("queue mutation"))

    # Do not enter TestClient's lifespan: this test isolates the middleware
    # from the separate production deployment validation.
    client = TestClient(api_main.app, raise_server_exceptions=False)
    response = client.post(
        "/documents/doc-1/ingest",
        headers={"Authorization": "Bearer admin-token"},
    )

    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "INGESTION_ADMISSION_UNAVAILABLE"


def test_paused_upload_is_rejected_without_consuming_asgi_body(monkeypatch) -> None:
    _settings(monkeypatch)
    monkeypatch.setattr(api_main, "get_admission_state", lambda *_args: _state())
    sent: list[dict] = []

    async def receive():
        pytest.fail("paused admission must not consume request-body bytes")

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/documents/upload",
        "raw_path": b"/documents/upload",
        "query_string": b"",
        "root_path": "",
        "headers": [(b"content-type", b"multipart/form-data; boundary=unused")],
        "client": ("127.0.0.1", 1234),
        "server": ("testserver", 80),
    }

    asyncio.run(api_main.app(scope, receive, send))

    start = next(message for message in sent if message["type"] == "http.response.start")
    assert start["status"] == 503


def test_status_is_authenticated_read_only_and_controls_are_admin_only(monkeypatch) -> None:
    _settings(monkeypatch)
    redis = FakeRedis()
    monkeypatch.setattr(api_main, "redis_client", lambda: redis)

    client = TestClient(api_main.app)
    assert client.get("/ingestion/admission").status_code == 401
    assert client.get(
        "/ingestion/admission",
        headers={"Authorization": "Bearer user-token"},
    ).status_code == 403
    operator_status = client.get(
        "/ingestion/admission",
        headers={"Authorization": "Bearer operator-token"},
    )
    forbidden_control = client.post(
        "/ingestion/admission/pause",
        headers={"Authorization": "Bearer operator-token"},
        json={"reason": "backup capture"},
    )

    assert operator_status.status_code == 200
    assert operator_status.json()["paused"] is False
    assert forbidden_control.status_code == 403
    assert redis.eval_calls == 0


def test_admin_controls_persist_bounded_audit_state_and_are_idempotent(monkeypatch) -> None:
    _settings(monkeypatch)
    redis = FakeRedis()
    monkeypatch.setattr(api_main, "redis_client", lambda: redis)
    headers = {"Authorization": "Bearer admin-token"}

    client = TestClient(api_main.app)
    first = client.post(
        "/ingestion/admission/pause",
        headers=headers,
        json={"reason": "canary backup capture"},
    )
    repeated = client.post(
        "/ingestion/admission/pause",
        headers=headers,
        json={"reason": "retry"},
    )
    status = client.get("/ingestion/admission", headers=headers)
    resumed = client.post(
        "/ingestion/admission/resume",
        headers=headers,
        json={"reason": "backup manifest verified"},
    )

    assert first.status_code == repeated.status_code == status.status_code == resumed.status_code == 200
    assert first.json()["changed"] is True
    assert repeated.json()["changed"] is False
    assert repeated.json()["reason"] == "canary backup capture"
    assert status.json()["paused"] is True
    assert resumed.json()["paused"] is False
    assert resumed.json()["changed"] is True
    assert "admin-token" not in redis.raw


def test_control_state_failure_returns_service_unavailable(monkeypatch) -> None:
    _settings(monkeypatch)
    monkeypatch.setattr(api_main, "redis_client", lambda: FakeRedis(fail=True))

    client = TestClient(api_main.app)
    status = client.get(
        "/ingestion/admission",
        headers={"Authorization": "Bearer auditor-token"},
    )
    pause = client.post(
        "/ingestion/admission/pause",
        headers={"Authorization": "Bearer admin-token"},
        json={"reason": "backup capture"},
    )

    assert status.status_code == pause.status_code == 503
    assert status.json() == {"detail": "Ingestion admission state is unavailable."}
