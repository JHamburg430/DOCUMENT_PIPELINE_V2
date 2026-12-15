from __future__ import annotations

from datetime import UTC, datetime, timedelta
import json
import logging
from pathlib import Path
import subprocess
import sys

import pytest

from manuals_rag_common.logging import RequestIdFilter
from manuals_rag_common.telemetry_privacy import (
    TelemetryPrivacyPolicy,
    prune_jsonl_telemetry,
    redact_headers,
    redact_text,
    sanitize_telemetry,
)


def test_content_is_metadata_only_by_default() -> None:
    raw = "manual excerpt with serial 123 and internal instructions"
    normalized = sanitize_telemetry(
        {"output_preview": raw, "prompt_eval_count": 12, "total_duration": 44},
        policy=TelemetryPrivacyPolicy(),
    )

    assert raw not in json.dumps(normalized)
    assert normalized["output_preview"] == {
        "telemetry_content": "redacted",
        "sha256": __import__("hashlib").sha256(json.dumps(raw).encode()).hexdigest(),
        "bytes": len(json.dumps(raw).encode()),
    }
    assert normalized["prompt_eval_count"] == 12
    assert normalized["total_duration"] == 44


def test_redacted_sample_requires_opt_in_and_removes_secrets() -> None:
    with pytest.raises(ValueError, match="DEBUG_CONTENT_ENABLED"):
        TelemetryPrivacyPolicy(mode="redacted")

    policy = TelemetryPrivacyPolicy(
        mode="redacted", debug_content_enabled=True, sample_chars=80
    )
    normalized = sanitize_telemetry(
        {"response": "Authorization: Bearer secret-value answer text"},
        policy=policy,
    )
    serialized = json.dumps(normalized)
    assert "secret-value" not in serialized
    assert "answer text" in serialized
    assert len(normalized["response"]["sample"]) <= 110  # bounded plus truncation marker


@pytest.mark.parametrize(
    "value, forbidden",
    [
        ("Bearer abc.def.ghi", "abc.def.ghi"),
        ("token=top-secret", "top-secret"),
        ("password: hunter2", "hunter2"),
        ("api_key=key-123", "key-123"),
        ("X-Forwarded-For: 203.0.113.5", "203.0.113.5"),
    ],
)
def test_secret_patterns_are_removed_from_diagnostics(value: str, forbidden: str) -> None:
    assert forbidden not in redact_text(value)


def test_header_redaction_covers_credentials_and_pii_like_values() -> None:
    headers = redact_headers(
        {
            "Authorization": "Bearer private",
            "Cookie": "session=private",
            "X-Forwarded-For": "203.0.113.5",
            "User-Agent": "identifying client",
            "Content-Type": "application/json",
        }
    )
    assert headers == {
        "Authorization": "[REDACTED]",
        "Cookie": "[REDACTED]",
        "X-Forwarded-For": "[REDACTED]",
        "User-Agent": "[REDACTED]",
        "Content-Type": "application/json",
    }


def test_general_strings_are_bounded_and_logging_filter_redacts_args() -> None:
    bounded = sanitize_telemetry(
        {"error": "x" * 1000},
        policy=TelemetryPrivacyPolicy(max_string_chars=64),
    )
    assert bounded["error"].endswith("...[truncated 936 chars]")

    record = logging.LogRecord(
        "proxy", logging.WARNING, __file__, 1, "headers=%s", ({"token": "secret"},), None
    )
    assert RequestIdFilter().filter(record) is True
    assert "secret" not in record.getMessage()
    assert "[REDACTED]" in record.getMessage()


def test_production_rejects_raw_content_mode() -> None:
    with pytest.raises(ValueError, match="forbidden in production"):
        TelemetryPrivacyPolicy(
            mode="raw", debug_content_enabled=True, app_env="production"
        )

    environment = {
        **__import__("os").environ,
        "APP_ENV": "production",
        "TELEMETRY_CONTENT_MODE": "raw",
        "TELEMETRY_DEBUG_CONTENT_ENABLED": "true",
    }
    result = subprocess.run(
        [sys.executable, "-c", "from manuals_rag_common.config import Settings; Settings()"],
        capture_output=True,
        text=True,
        env=environment,
    )
    assert result.returncode != 0
    assert "raw-content telemetry is forbidden in production" in result.stderr


def test_jsonl_retention_is_dry_run_by_default_and_scoped(tmp_path: Path) -> None:
    now = datetime.now(UTC)
    path = tmp_path / "ollama.jsonl"
    rows = [
        {"ts": (now - timedelta(hours=48)).isoformat(), "run_id": "run-a", "tenant_id": "t1"},
        {"ts": (now - timedelta(hours=48)).isoformat(), "run_id": "run-b", "tenant_id": "t1"},
        {"ts": now.isoformat(), "run_id": "run-a", "tenant_id": "t1"},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    cutoff = now - timedelta(hours=24)
    assert prune_jsonl_telemetry(path, created_before=cutoff, run_id="run-a") == 1
    assert len(path.read_text(encoding="utf-8").splitlines()) == 3
    assert prune_jsonl_telemetry(
        path, created_before=cutoff, run_id="run-a", dry_run=False
    ) == 1
    remaining = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert {(row["run_id"], row["ts"]) for row in remaining} == {
        ("run-b", rows[1]["ts"]),
        ("run-a", rows[2]["ts"]),
    }


def test_ollama_event_file_never_persists_default_output_preview(monkeypatch, tmp_path: Path) -> None:
    import manuals_rag_common.ollama as ollama

    path = tmp_path / "ollama-events.jsonl"
    monkeypatch.setenv("OLLAMA_EVENT_FILE", str(path))
    monkeypatch.setenv("TELEMETRY_CONTENT_MODE", "metadata")
    monkeypatch.delenv("TELEMETRY_DEBUG_CONTENT_ENABLED", raising=False)
    ollama._record_call(
        {
            "kind": "chat_response",
            "model": "test-model",
            "output_preview": "private source-derived model answer",
            "prompt_eval_count": 21,
            "eval_count": 5,
            "total_duration": 99,
        }
    )

    persisted = json.loads(path.read_text(encoding="utf-8"))
    assert "private source-derived model answer" not in json.dumps(persisted)
    assert persisted["output_preview"]["telemetry_content"] == "redacted"
    assert persisted["prompt_eval_count"] == 21
    assert persisted["eval_count"] == 5
    assert persisted["total_duration"] == 99
