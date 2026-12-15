"""Privacy-safe telemetry normalization shared by persistence and logging.

Telemetry is metadata-only by default.  Operators may explicitly enable a
bounded, redacted sample in non-production debugging, but secrets are never
retained in samples.  A raw-content mode exists only for isolated local
diagnostics and is rejected when ``APP_ENV`` is production.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Mapping


_CONTENT_KEYS = frozenset(
    {
        "content",
        "document_text",
        "excerpt",
        "input",
        "messages",
        "model_output",
        "output",
        "output_preview",
        "prompt",
        "query",
        "raw",
        "raw_response",
        "response",
        "response_text",
        "source_excerpt",
        "text",
    }
)
_CREDENTIAL_KEYS = frozenset(
    {
        "api-key",
        "api_key",
        "authorization",
        "cookie",
        "password",
        "proxy-authorization",
        "secret",
        "set-cookie",
        "token",
        "x-api-key",
        "x-csrf-token",
        "x-gateway-token",
        "x-inference-application-token",
    }
)
_PII_HEADER_KEYS = frozenset(
    {
        "forwarded",
        "referer",
        "user-agent",
        "x-forwarded-for",
        "x-real-ip",
    }
)
_BEARER_RE = re.compile(r"(?i)\b(bearer|basic)\s+[a-z0-9._~+/=-]+")
_ASSIGNMENT_RE = re.compile(
    r"(?i)\b(api[_-]?key|authorization|cookie|password|secret|token)\b\s*[:=]\s*([^\s,;]+)"
)
_QUOTED_ASSIGNMENT_RE = re.compile(
    r"(?i)(['\"]?(?:api[_-]?key|authorization|cookie|password|secret|token)['\"]?\s*[:=]\s*)"
    r"(['\"])[^'\"]*\2"
)
_PII_HEADER_RE = re.compile(
    r"(?im)\b(forwarded|referer|user-agent|x-forwarded-for|x-real-ip)\b\s*:\s*[^\r\n,;]+"
)
_JWT_RE = re.compile(r"\beyJ[a-zA-Z0-9_-]{8,}\.[a-zA-Z0-9_-]{8,}\.[a-zA-Z0-9_-]{8,}\b")
_PEM_RE = re.compile(r"-----BEGIN [A-Z0-9 ]*(?:PRIVATE KEY|CERTIFICATE)-----.*?-----END [A-Z0-9 ]+-----", re.DOTALL)


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True, slots=True)
class TelemetryPrivacyPolicy:
    mode: str = "metadata"
    debug_content_enabled: bool = False
    sample_chars: int = 160
    max_string_chars: int = 512
    app_env: str = "local"

    def __post_init__(self) -> None:
        mode = self.mode.strip().lower()
        object.__setattr__(self, "mode", mode)
        if mode not in {"metadata", "redacted", "raw"}:
            raise ValueError("TELEMETRY_CONTENT_MODE must be metadata, redacted, or raw")
        if mode != "metadata" and not self.debug_content_enabled:
            raise ValueError(
                "TELEMETRY_DEBUG_CONTENT_ENABLED=true is required for content telemetry"
            )
        if self.app_env.strip().lower() in {"prod", "production"} and mode == "raw":
            raise ValueError("raw-content telemetry is forbidden in production")
        if not 0 <= self.sample_chars <= 512:
            raise ValueError("TELEMETRY_SAMPLE_CHARS must be between 0 and 512")
        if not 64 <= self.max_string_chars <= 4096:
            raise ValueError("TELEMETRY_MAX_STRING_CHARS must be between 64 and 4096")

    @classmethod
    def from_environment(cls) -> "TelemetryPrivacyPolicy":
        return cls(
            mode=os.getenv("TELEMETRY_CONTENT_MODE", "metadata"),
            debug_content_enabled=_as_bool(
                os.getenv("TELEMETRY_DEBUG_CONTENT_ENABLED"), False
            ),
            sample_chars=int(os.getenv("TELEMETRY_SAMPLE_CHARS", "160")),
            max_string_chars=int(os.getenv("TELEMETRY_MAX_STRING_CHARS", "512")),
            app_env=os.getenv("APP_ENV", "local"),
        )


def redact_text(value: str, *, max_chars: int = 512) -> str:
    """Remove common credential forms and bound text used in diagnostics."""
    text = _PEM_RE.sub("[REDACTED_PEM]", str(value))
    text = _JWT_RE.sub("[REDACTED_JWT]", text)
    text = _BEARER_RE.sub(lambda match: f"{match.group(1)} [REDACTED]", text)
    text = _QUOTED_ASSIGNMENT_RE.sub(lambda match: f"{match.group(1)}'[REDACTED]'", text)
    text = _ASSIGNMENT_RE.sub(lambda match: f"{match.group(1)}=[REDACTED]", text)
    text = _PII_HEADER_RE.sub(lambda match: f"{match.group(1)}: [REDACTED]", text)
    if len(text) > max_chars:
        return f"{text[:max_chars]}...[truncated {len(text) - max_chars} chars]"
    return text


def redact_headers(headers: Mapping[str, Any]) -> dict[str, str]:
    """Return diagnostics-safe headers without credentials or PII-like values."""
    result: dict[str, str] = {}
    for name, value in headers.items():
        normalized = str(name).strip().lower()
        if normalized in _CREDENTIAL_KEYS or normalized in _PII_HEADER_KEYS:
            result[str(name)] = "[REDACTED]"
        else:
            result[str(name)] = redact_text(str(value), max_chars=256)
    return result


def _canonical_bytes(value: Any) -> bytes:
    try:
        encoded = json.dumps(
            value, sort_keys=True, separators=(",", ":"), default=str
        )
    except (TypeError, ValueError):
        encoded = str(value)
    return encoded.encode("utf-8", errors="replace")


def _content_metadata(value: Any, policy: TelemetryPrivacyPolicy) -> dict[str, Any]:
    encoded = _canonical_bytes(value)
    metadata: dict[str, Any] = {
        "telemetry_content": "redacted",
        "sha256": hashlib.sha256(encoded).hexdigest(),
        "bytes": len(encoded),
    }
    if policy.mode == "redacted" and policy.sample_chars:
        metadata["sample"] = redact_text(
            encoded.decode("utf-8", errors="replace"),
            max_chars=policy.sample_chars,
        )
    return metadata


def sanitize_telemetry(
    value: Any,
    *,
    policy: TelemetryPrivacyPolicy | None = None,
    key: str | None = None,
) -> Any:
    """Recursively normalize telemetry without retaining raw content by default."""
    active = policy or TelemetryPrivacyPolicy.from_environment()
    normalized_key = (key or "").strip().lower().replace("-", "_")
    credential_key = normalized_key in {item.replace("-", "_") for item in _CREDENTIAL_KEYS}
    content_key = normalized_key in _CONTENT_KEYS or normalized_key.endswith(
        ("_content", "_excerpt", "_prompt", "_response")
    )
    if credential_key:
        return "[REDACTED]"
    if content_key and active.mode != "raw":
        return _content_metadata(value, active)
    if isinstance(value, Mapping):
        return {
            str(child_key): sanitize_telemetry(
                child_value, policy=active, key=str(child_key)
            )
            for child_key, child_value in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [sanitize_telemetry(item, policy=active, key=key) for item in value]
    if isinstance(value, str):
        # Even local raw mode never emits recognizable credentials.
        return redact_text(value, max_chars=active.max_string_chars)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return redact_text(str(value), max_chars=active.max_string_chars)


def sanitized_telemetry_event(
    event: Mapping[str, Any], *, policy: TelemetryPrivacyPolicy | None = None
) -> dict[str, Any]:
    normalized = sanitize_telemetry(dict(event), policy=policy)
    if not isinstance(normalized, dict):  # defensive; mappings always normalize to dicts
        raise TypeError("telemetry event must normalize to an object")
    return normalized


def _event_is_expired(
    event: Mapping[str, Any],
    *,
    created_before: datetime,
    run_id: str | None,
    tenant_id: str | None,
) -> bool:
    timestamp = event.get("ts") or event.get("timestamp") or event.get("created_at")
    if not isinstance(timestamp, str):
        return False
    try:
        created_at = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError:
        return False
    if created_at.tzinfo is None:
        return False
    if created_at.astimezone(timezone.utc) >= created_before.astimezone(timezone.utc):
        return False
    if run_id is not None and str(event.get("run_id") or "") != run_id:
        return False
    if tenant_id is not None and str(event.get("tenant_id") or "") != tenant_id:
        return False
    return True


def prune_jsonl_telemetry(
    path: str | Path,
    *,
    created_before: datetime,
    run_id: str | None = None,
    tenant_id: str | None = None,
    dry_run: bool = True,
) -> int:
    """Count or atomically prune expired JSONL telemetry.

    Malformed or timestamp-free rows are retained rather than guessed about.
    Callers must pass ``dry_run=False`` explicitly to mutate the file.
    """
    if created_before.tzinfo is None:
        raise ValueError("created_before must include a timezone")
    target = Path(path)
    if not target.exists():
        return 0
    retained: list[str] = []
    removed = 0
    with target.open("r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                retained.append(line)
                continue
            if isinstance(event, Mapping) and _event_is_expired(
                event,
                created_before=created_before,
                run_id=run_id,
                tenant_id=tenant_id,
            ):
                removed += 1
            else:
                retained.append(line)
    if removed and not dry_run:
        mode = target.stat().st_mode
        temporary_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary:
                temporary.writelines(retained)
                temporary.flush()
                os.fsync(temporary.fileno())
                temporary_name = temporary.name
            os.chmod(temporary_name, mode)
            os.replace(temporary_name, target)
        finally:
            if temporary_name and os.path.exists(temporary_name):
                os.unlink(temporary_name)
    return removed
