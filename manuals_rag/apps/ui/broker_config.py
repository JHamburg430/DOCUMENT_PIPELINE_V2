"""Optional broker configuration for the original UI deployment.

This loader is intentionally UI-local.  It reads one deployment-owned env file
and permits only the three broker settings required by the original isolated UI.
Explicit process environment values always take precedence.
"""

from __future__ import annotations

import os
from pathlib import Path


ALLOWED_KEYS = frozenset(
    {
        "INFERENCE_NODE_BROKER_URL",
        "INFERENCE_NODE_BROKER_PROTOCOL",
        "INFERENCE_GATEWAY_FALLBACK_ENABLED",
    }
)


def load_optional_broker_config(path: Path) -> dict[str, str]:
    """Load permitted values and merge them without overriding the process env.

    Missing files are a normal no-op.  Malformed lines, invalid values, and
    unexpected keys fail closed so this cannot silently alter unrelated UI
    configuration.
    """
    if not path.exists():
        return {}
    values: dict[str, str] = {}
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError(f"invalid broker config line {line_number}")
        key, value = (part.strip() for part in line.split("=", 1))
        if key not in ALLOWED_KEYS:
            raise ValueError(f"unexpected broker config key: {key}")
        if not value:
            raise ValueError(f"empty broker config value: {key}")
        if key == "INFERENCE_NODE_BROKER_URL" and value != "http://172.28.0.1:8767":
            raise ValueError("unsupported broker URL")
        if key == "INFERENCE_NODE_BROKER_PROTOCOL" and value not in {"openai", "legacy"}:
            raise ValueError("unsupported broker protocol")
        if key == "INFERENCE_GATEWAY_FALLBACK_ENABLED" and value.lower() not in {"true", "false"}:
            raise ValueError("fallback must be true or false")
        values[key] = value
    return values


def apply_optional_broker_config(path: Path) -> None:
    """Apply file values only when the corresponding process env is absent."""
    for key, value in load_optional_broker_config(path).items():
        os.environ.setdefault(key, value)
