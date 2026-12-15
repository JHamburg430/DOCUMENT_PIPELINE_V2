"""Durable, shared ingestion-admission maintenance state.

The state lives in Redis because every API replica must make the same
admission decision before it consumes an upload body or mutates durable
stores.  It deliberately does not affect jobs that have already been
admitted.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any


STATE_SCHEMA = "manuals_rag_ingestion_admission_v1"
MAX_ACTOR_CHARS = 128
MAX_REASON_CHARS = 256
MAX_STATE_BYTES = 2048
_REASON_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._:/()\-]{0,255}")


class AdmissionStateError(RuntimeError):
    """Raised when shared admission state is unavailable or malformed."""


class AdmissionMetadataError(ValueError):
    """Raised when an operator supplies unsafe or unbounded audit metadata."""


@dataclass(frozen=True)
class AdmissionState:
    schema: str
    paused: bool
    changed_at: str | None
    actor: str | None
    reason: str | None

    def public_dict(self, *, changed: bool | None = None) -> dict[str, Any]:
        result = asdict(self)
        if changed is not None:
            result["changed"] = changed
        return result


OPEN_STATE = AdmissionState(
    schema=STATE_SCHEMA,
    paused=False,
    changed_at=None,
    actor=None,
    reason=None,
)


def _decode(value: Any) -> str:
    if isinstance(value, bytes):
        if len(value) > MAX_STATE_BYTES:
            raise AdmissionStateError("ingestion admission state is oversized")
        return value.decode("utf-8")
    if isinstance(value, str):
        if len(value.encode("utf-8")) > MAX_STATE_BYTES:
            raise AdmissionStateError("ingestion admission state is oversized")
        return value
    raise AdmissionStateError("ingestion admission state is not text")


def _parse_state(raw: Any) -> AdmissionState:
    if raw is None:
        return OPEN_STATE
    try:
        value = json.loads(_decode(raw))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AdmissionStateError("ingestion admission state is malformed") from exc
    if not isinstance(value, dict) or value.get("schema") != STATE_SCHEMA:
        raise AdmissionStateError("ingestion admission state has an unsupported schema")
    if not isinstance(value.get("paused"), bool):
        raise AdmissionStateError("ingestion admission state has no boolean paused flag")
    changed_at = value.get("changed_at")
    actor = value.get("actor")
    reason = value.get("reason")
    if not all(isinstance(item, str) and item for item in (changed_at, actor, reason)):
        raise AdmissionStateError("ingestion admission state lacks audit metadata")
    if len(actor) > MAX_ACTOR_CHARS or len(reason) > MAX_REASON_CHARS:
        raise AdmissionStateError("ingestion admission state audit metadata is oversized")
    if actor != " ".join(actor.split()) or any(ord(char) < 32 for char in actor):
        raise AdmissionStateError("ingestion admission actor metadata is malformed")
    if not _REASON_RE.fullmatch(reason):
        raise AdmissionStateError("ingestion admission reason metadata is malformed")
    try:
        parsed_time = datetime.fromisoformat(changed_at.replace("Z", "+00:00"))
    except ValueError as exc:
        raise AdmissionStateError("ingestion admission timestamp is malformed") from exc
    if parsed_time.tzinfo is None:
        raise AdmissionStateError("ingestion admission timestamp has no timezone")
    return AdmissionState(
        schema=STATE_SCHEMA,
        paused=value["paused"],
        changed_at=changed_at,
        actor=actor,
        reason=reason,
    )


def get_admission_state(redis: Any, key: str) -> AdmissionState:
    """Read and validate the current shared state; absence means open."""
    try:
        return _parse_state(redis.get(key))
    except AdmissionStateError:
        raise
    except Exception as exc:
        raise AdmissionStateError("ingestion admission state is unavailable") from exc


def _bounded_actor(actor: str) -> str:
    normalized = " ".join(str(actor).split())
    if not normalized:
        raise AdmissionMetadataError("authenticated actor is missing")
    if len(normalized) <= MAX_ACTOR_CHARS:
        return normalized
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]
    return f"{normalized[: MAX_ACTOR_CHARS - 18]}~{digest}"


def validate_reason(reason: Any) -> str:
    normalized = " ".join(str(reason or "").split())
    if not normalized or len(normalized) > MAX_REASON_CHARS or not _REASON_RE.fullmatch(normalized):
        raise AdmissionMetadataError(
            "reason must be 1-256 characters using letters, numbers, spaces, and ._:/()-"
        )
    return normalized


_ATOMIC_UPDATE_LUA = f"""
local current = redis.call('GET', KEYS[1])
if current then
  local ok, parsed = pcall(cjson.decode, current)
  if not ok or parsed['schema'] ~= '{STATE_SCHEMA}' or type(parsed['paused']) ~= 'boolean' then
    return redis.error_reply('invalid ingestion admission state')
  end
  local desired = ARGV[1] == '1'
  if parsed['paused'] == desired then
    return {{0, current}}
  end
end
redis.call('SET', KEYS[1], ARGV[2])
return {{1, ARGV[2]}}
"""


def set_admission_state(
    redis: Any,
    key: str,
    *,
    paused: bool,
    actor: str,
    reason: Any,
    now: datetime | None = None,
) -> tuple[AdmissionState, bool]:
    """Atomically pause/resume admission, preserving idempotent audit state."""
    timestamp = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    desired = AdmissionState(
        schema=STATE_SCHEMA,
        paused=paused,
        changed_at=timestamp.isoformat(timespec="seconds").replace("+00:00", "Z"),
        actor=_bounded_actor(actor),
        reason=validate_reason(reason),
    )
    encoded = json.dumps(asdict(desired), sort_keys=True, separators=(",", ":"))
    try:
        result = redis.eval(_ATOMIC_UPDATE_LUA, 1, key, "1" if paused else "0", encoded)
        if not isinstance(result, (list, tuple)) or len(result) != 2:
            raise AdmissionStateError("ingestion admission update returned an invalid result")
        changed = bool(int(result[0]))
        state = _parse_state(result[1])
    except AdmissionStateError:
        raise
    except Exception as exc:
        raise AdmissionStateError("ingestion admission state update failed") from exc
    if state.paused is not paused:
        raise AdmissionStateError("ingestion admission update did not reach the requested state")
    return state, changed
