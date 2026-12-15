"""Shared types and policy helpers for Ollama thinking controls."""

from __future__ import annotations

import os
from typing import Literal, TypeAlias

ThinkLevel: TypeAlias = Literal["low", "medium", "high", "max"]
ThinkSetting: TypeAlias = bool | ThinkLevel
THINK_LEVELS: frozenset[str] = frozenset({"low", "medium", "high", "max"})


def configured_thinking(purpose: str | None, explicit: ThinkSetting | None) -> ThinkSetting | None:
    """Return an explicit setting or the optional purpose-based deployment policy.

    An explicit boolean remains authoritative for existing structured-output callers.
    The policy is opt-in through environment variables, so enabling named levels does
    not silently change current evaluation behavior.
    """
    if explicit is not None:
        return explicit
    purpose_key = (purpose or "default").strip().lower()
    if any(token in purpose_key for token in ("plan", "route", "retrieval", "query_transform")):
        setting = os.getenv("OLLAMA_THINKING_ROUTING", "")
    elif any(token in purpose_key for token in ("verify", "evidence", "relevance", "claim")):
        setting = os.getenv("OLLAMA_THINKING_VERIFICATION", "")
    elif any(token in purpose_key for token in ("answer", "summary", "finalize")):
        setting = os.getenv("OLLAMA_THINKING_ANSWER", "")
    else:
        setting = os.getenv("OLLAMA_THINKING_DEFAULT", "")
    normalized = setting.strip().lower()
    if not normalized:
        return None
    if normalized in {"true", "on", "1", "yes"}:
        return True
    if normalized in {"false", "off", "0", "no"}:
        return False
    if normalized not in THINK_LEVELS:
        raise ValueError(f"Unsupported OLLAMA thinking setting: {setting!r}")
    return normalized  # type: ignore[return-value]
