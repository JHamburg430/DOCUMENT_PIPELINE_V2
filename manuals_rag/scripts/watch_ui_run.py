#!/usr/bin/env python3
"""Monitor a UI-backed RAG run and persist terminal state for Codex follow-through."""
from __future__ import annotations

import argparse
import json
import ssl
import time
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen


TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled", "canceled", "stopped"})


def _select_run(payload: object, run_id: str) -> dict | None:
    if not isinstance(payload, dict):
        return None
    if str(payload.get("id") or payload.get("run_id")) == run_id:
        return payload
    for key in ("job", "run", "active_job", "latest_job"):
        nested = payload.get(key)
        if isinstance(nested, dict) and str(nested.get("id") or nested.get("run_id")) == run_id:
            return nested
    runs = payload.get("runs") or payload.get("recent_runs") or []
    if not isinstance(runs, list):
        return None
    return next(
        (
            item
            for item in runs
            if isinstance(item, dict)
            and str(item.get("run_id") or item.get("id")) == run_id
        ),
        None,
    )


def _write_state(path: Path, snapshot: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(snapshot, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--status-url", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--state-file", required=True)
    parser.add_argument("--interval", type=float, default=5.0)
    parser.add_argument(
        "--insecure-tls",
        action="store_true",
        help="Allow an internal HTTPS console with a locally managed certificate; never use for public endpoints.",
    )
    args = parser.parse_args()
    state_path = Path(args.state_file)
    status_url = args.status_url.replace("{id}", quote(args.run_id, safe=""))
    watch_error_count = 0
    while True:
        try:
            context = ssl._create_unverified_context() if args.insecure_tls else None
            with urlopen(status_url, timeout=15, context=context) as response:
                payload = json.loads(response.read().decode("utf-8"))
            run = _select_run(payload, args.run_id)
            snapshot = {
                "run_id": args.run_id,
                "observed_at": time.time(),
                "run": run,
                "payload": payload,
                "watch_error": None,
                "watch_error_count": watch_error_count,
            }
            _write_state(state_path, snapshot)
            status = str((run or {}).get("status") or "").lower()
            if status in TERMINAL_STATUSES:
                return 0 if status == "completed" else 1
        except (OSError, ValueError, json.JSONDecodeError) as error:
            watch_error_count += 1
            _write_state(
                state_path,
                {
                    "run_id": args.run_id,
                    "observed_at": time.time(),
                    "run": None,
                    "payload": None,
                    "watch_error": f"{error.__class__.__name__}: {error}",
                    "watch_error_count": watch_error_count,
                },
            )
        time.sleep(max(1.0, args.interval))


if __name__ == "__main__":
    raise SystemExit(main())
