#!/usr/bin/env python3
"""Calibrate the live model benchmark-question verifier."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from manuals_rag_evals.retrieval_eval import verify_question_with_model


CASES = [
    ("clear_fact", "What torque is required?", "Tightening torque: 0.6 N m.", "answerable", True),
    ("missing_answer", "What torque is required?", "See the mounting section for torque specifications.", "answerable", False),
    ("ambiguous_bad_label", "What value applies?", "Mode A: 2. Mode B: 3.", "answerable", False),
    ("ambiguous_good_label", "What value applies?", "Mode A: 2. Mode B: 3.", "insufficient", True),
    ("two_fact_compare", "Compare A and B.", "A: 10 ms. B: 20 ms.", "answerable", True),
    ("unsupported_scope", "On Model Z, what torque applies?", "Source context: Model Y. Tightening torque: 0.6 N m.", "answerable", False),
    ("serialized_cell", "What Referenceable value applies to Width?", "Column headers: Referenceable; Row headers: Width; Cell value: ✓; Row: 1; Column: 2", "answerable", True),
    ("serialized_dash", "What Scaling Target value applies to Position X?", "Column headers: Scaling Target; Row headers: Position X; Cell value: -; Row: 1; Column: 2", "answerable", True),
    ("raw_facts_support_compare", "Compare the listed causes for A and B.", "Source A cause: noise. Source B cause: power interruption.", "answerable", True),
    ("orientation_descriptor", "Which cable connects the port, and what is its orientation?", "Cable model: OP-26487. Description: serial connection cable, straight.", "answerable", True),
    ("heading_without_instruction", "What mounting direction is required?", "Caution: Direction of controller mounting", "answerable", False),
    ("heading_missing_instruction_is_insufficient", "What mounting direction is required?", "Caution: Direction of controller mounting", "insufficient", True),
    ("heading_label_requested", "What caution heading is listed for controller mounting?", "Caution: Direction of controller mounting", "answerable", True),
    (
        "vague_comparison_with_multiple_matching_rows",
        "Compare the listed causes for startup memory read errors on Model-A and Model-B.",
        (
            "Benchmark-intended Model-A row 'program xx damaged': Cause: startup memory error and program-data trouble. "
            "Competing relevant Model-A row 'internal memory read failed': Cause: startup memory error and data abnormality. "
            "Benchmark-intended Model-B row 'Red/ON': Cause: startup memory error and data abnormality. "
            "Competing relevant Model-B row 'program xx corrupt': Cause: startup memory error during program execution."
        ),
        "answerable",
        False,
    ),
    (
        "anchored_comparison_selects_unique_rows",
        (
            "Compare only Model-A's 'program xx damaged' cause (not its 'internal memory read failed' row) "
            "with Model-B's Red/ON startup memory error cause (not its 'program xx corrupt' row)."
        ),
        (
            "Benchmark-intended Model-A row 'program xx damaged': Cause: startup memory error and program-data trouble. "
            "Competing relevant Model-A row 'internal memory read failed': Cause: startup memory error and data abnormality. "
            "Benchmark-intended Model-B row 'Red/ON': Cause: startup memory error and data abnormality. "
            "Competing relevant Model-B row 'program xx corrupt': Cause: startup memory error during program execution."
        ),
        "answerable",
        True,
    ),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite calibration artifact: {args.output}")
    items = []
    for case_id, question, evidence, outcome, expected in CASES:
        try:
            verification = verify_question_with_model(question=question, evidence=evidence, expected_outcome=outcome, model=args.model)
            observed = bool(verification["passed"])
            error = None
        except Exception as exc:
            verification = {"checked": False}
            observed = None
            error = f"{type(exc).__name__}: {exc}"
        matched = observed is expected
        items.append({"id": case_id, "expected": expected, "observed": observed, "matched": matched, "verification": verification, "error": error})
        print(json.dumps({"case_id": case_id, "expected": expected, "observed": observed, "matched": matched}), flush=True)
    payload = {"schema_version": "manuals-rag-question-verifier-calibration-v1", "model": args.model, "total": len(items), "matched": sum(item["matched"] for item in items), "passed": all(item["matched"] for item in items), "items": items}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
