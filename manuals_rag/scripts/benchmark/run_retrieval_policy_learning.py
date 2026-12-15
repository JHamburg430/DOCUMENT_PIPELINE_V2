#!/usr/bin/env python3
"""Build the offline retrieval-policy learning comparison artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "packages" / "retrieval" / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "packages" / "retrieval" / "src"))

from manuals_rag_retrieval.retrieval_learning import build_report_from_directory  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "test_reports")
    parser.add_argument("--output", type=Path, default=ROOT / "test_reports" / "retrieval_policy_learning_latest.json")
    parser.add_argument("--state", type=Path, default=ROOT / "test_reports" / "retrieval_policy_agent_state.json")
    parser.add_argument("--report-limit", type=int, default=20)
    parser.add_argument("--max-records", type=int, default=0)
    args = parser.parse_args()
    report = build_report_from_directory(
        args.reports_dir,
        report_limit=max(1, args.report_limit),
        max_records=args.max_records or None,
        state_path=args.state,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "record_count": report["record_count"],
        "observed_action_count": report["observed_action_count"],
        "output": str(args.output),
        "state": str(args.state),
        "online_updates": (report.get("learning") or {}).get("online_training", {}).get("processed", 0),
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
