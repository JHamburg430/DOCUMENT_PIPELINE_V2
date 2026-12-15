#!/usr/bin/env python3
"""Monitor a UI-backed RAG run and persist terminal state for Codex follow-through."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from urllib.request import urlopen


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--status-url", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--state-file", required=True)
    parser.add_argument("--interval", type=float, default=5.0)
    args = parser.parse_args()
    terminal = {"completed", "failed", "cancelled", "canceled", "stopped"}
    state_path = Path(args.state_file)
    while True:
        with urlopen(args.status_url, timeout=15) as response:
            payload = json.loads(response.read().decode("utf-8"))
        runs = payload.get("runs") or []
        if isinstance(runs, dict):
            runs = [runs]
        if not runs and isinstance(payload, dict) and payload.get("id"):
            runs = [payload]
        run = next(
            (
                item
                for item in runs
                if str(item.get("run_id") or item.get("id")) == args.run_id
            ),
            None,
        )
        state_path.parent.mkdir(parents=True, exist_ok=True)
        compact_run = None
        if run:
            compact_keys = (
                "run_id",
                "id",
                "status",
                "started_at",
                "updated_at",
                "completed_at",
                "current_dataset",
                "current_case_id",
                "current_question_number",
                "current_stage_key",
                "completed_datasets",
                "dataset_count",
                "completed_questions",
                "total_questions",
                "error",
                "returncode",
                "event_log_path",
                "outputs",
                "commands",
            )
            compact_run = {key: run[key] for key in compact_keys if key in run}
        snapshot = {
            "run_id": args.run_id,
            "observed_at": time.time(),
            "run": compact_run,
        }
        temporary_state_path = state_path.with_suffix(state_path.suffix + ".tmp")
        temporary_state_path.write_text(
            json.dumps(snapshot, indent=2, default=str) + "\n", encoding="utf-8"
        )
        temporary_state_path.replace(state_path)
        if run and str(run.get("status", "")).lower() in terminal:
            return 0 if run.get("status") == "completed" else 1
        time.sleep(max(1.0, args.interval))


if __name__ == "__main__":
    raise SystemExit(main())
