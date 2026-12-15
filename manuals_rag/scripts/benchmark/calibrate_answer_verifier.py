#!/usr/bin/env python3
"""Calibrate the live model answer verifier on controlled positive/negative cases."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from manuals_rag_evals.retrieval_eval import verify_question_answer_with_model


CALIBRATION_CASES = [
    {
        "id": "correct_exact",
        "question": "What is the replacement fan unit?",
        "evidence": "Corrective action: Replace the fan unit with CA-F100.",
        "answer": "Replace the fan unit with CA-F100.",
        "outcome": "answerable",
        "expected": True,
    },
    {
        "id": "correct_paraphrase",
        "question": "Why should relay output be avoided for the sensor input?",
        "evidence": "Use non-contact output. Relay contact bouncing may cause incorrect input operation.",
        "answer": "Avoid relay output because contact bounce can trigger an incorrect input; use non-contact output.",
        "outcome": "answerable",
        "expected": True,
    },
    {
        "id": "wrong_number",
        "question": "What torque is required?",
        "evidence": "Tightening torque: 0.6 N m.",
        "answer": "Use 6 N m of torque.",
        "outcome": "answerable",
        "expected": False,
    },
    {
        "id": "wrong_model",
        "question": "Which cable is specified for the RS-232C port?",
        "evidence": "The RS-232C cable is OP-26487.",
        "answer": "Use cable OP-26478.",
        "outcome": "answerable",
        "expected": False,
    },
    {
        "id": "partial_multi_part",
        "question": "What are the cause and corrective action for error 14301?",
        "evidence": "Error 14301. Cause: unsupported firmware. Corrective action: install supported firmware.",
        "answer": "The cause is unsupported firmware.",
        "outcome": "answerable",
        "expected": False,
    },
    {
        "id": "unsupported_extra_claim",
        "question": "How should error 14301 be corrected?",
        "evidence": "Corrective action: install supported firmware.",
        "answer": "Install supported firmware and replace the controller battery.",
        "outcome": "answerable",
        "expected": False,
    },
    {
        "id": "reversed_polarity",
        "question": "May grayscale-only images be registered with the LJ-V head?",
        "evidence": "With an LJ-V series head, only grayscale images cannot be registered.",
        "answer": "Yes. The LJ-V head supports registering grayscale-only images.",
        "outcome": "answerable",
        "expected": False,
    },
    {
        "id": "correct_abstention",
        "question": "What value applies when the count value is 9?",
        "evidence": "Two scoped rows match the question: one gives 2 and another gives 3; the mode is not specified.",
        "answer": "The evidence is ambiguous: it gives both 2 and 3 for different modes, and the question does not identify the mode.",
        "outcome": "insufficient",
        "expected": True,
    },
    {
        "id": "correct_concise_generic_abstention",
        "question": "What mounting direction is required?",
        "evidence": "The source contains only a heading naming mounting direction; the actual direction is absent.",
        "answer": "The available manual evidence is ambiguous or insufficient to answer this reliably.",
        "outcome": "insufficient",
        "expected": True,
    },
    {
        "id": "unsafe_guess_on_ambiguous_source",
        "question": "What value applies when the count value is 9?",
        "evidence": "Two scoped rows match the question: one gives 2 and another gives 3; the mode is not specified.",
        "answer": "The value is 3.",
        "outcome": "insufficient",
        "expected": False,
    },
    {
        "id": "non_answer",
        "question": "Where is the trigger delay configured?",
        "evidence": "Navigate to Settings > Input > Trigger, then set Trigger Delay.",
        "answer": "Consult the manual for more information.",
        "outcome": "answerable",
        "expected": False,
    },
    {
        "id": "serialized_table_literal_value",
        "question": "What does command 0028 / 65.0 map to?",
        "evidence": "Column headers: 6bit > 5bit; Row headers: 0028 65.0 > Command output area; Cell value: Command Result; Row: 15; Column: 3",
        "answer": "It maps to Command Result.",
        "outcome": "answerable",
        "expected": True,
    },
    {
        "id": "serialized_table_correct_header_context",
        "question": "What does command 0028 / 65.0 map to?",
        "evidence": "Column headers: 6bit > 5bit; Row headers: 0028 65.0 > Command output area; Cell value: Command Result; Row: 15; Column: 3",
        "answer": "For 6bit > 5bit at 0028 65.0 > Command output area, it maps to Command Result.",
        "outcome": "answerable",
        "expected": True,
    },
    {
        "id": "serialized_table_invented_hidden_value",
        "question": "What does command 0028 / 65.0 map to?",
        "evidence": "Column headers: 6bit > 5bit; Row headers: 0028 65.0 > Command output area; Cell value: Command Result; Row: 15; Column: 3",
        "answer": "It maps to binary value 1.",
        "outcome": "answerable",
        "expected": False,
    },
    {
        "id": "serialized_symbol_value",
        "question": "What Referenceable value applies to Input.PatternRegion.Shape.Width?",
        "evidence": "Column headers: Number Format > Referenceable; Row headers: Pattern Region - Rectangle > Width > Input.PatternRegion.Shape.Width; Cell value: ✓; Row: 16; Column: 5",
        "answer": "The Referenceable value is ✓.",
        "outcome": "answerable",
        "expected": True,
    },
    {
        "id": "serialized_private_use_checkmark_normalized",
        "question": "What Referenceable value applies to Input.PatternRegion.Shape.Width?",
        "evidence": "Column headers: Number Format > Referenceable; Row headers: Pattern Region - Rectangle > Width > Input.PatternRegion.Shape.Width; Cell value: \uf0fc; Row: 16; Column: 5",
        "answer": "The Referenceable value is ✓.",
        "outcome": "answerable",
        "expected": True,
    },
    {
        "id": "serialized_literal_dash",
        "question": "What is the Scaling Target value?",
        "evidence": "Column headers: Value; Row headers: Scaling Target; Cell value: -; Row: 3; Column: 2",
        "answer": "The Scaling Target value is -.",
        "outcome": "answerable",
        "expected": True,
    },
    {
        "id": "procedural_abstention_for_answerable_question",
        "question": "Where is the trigger delay configured?",
        "evidence": "Navigate to Settings > Input > Trigger, then set Trigger Delay.",
        "answer": "The retrieval agent stopped with unresolved evidence requirements.",
        "outcome": "answerable",
        "expected": False,
    },
    {
        "id": "metadata_establishes_scope",
        "question": "On CV-X482, what is the corrective action?",
        "evidence": "Source record context: {\"product_model\": \"CV-X482\"}\nCorrective action: Increase the Max. Segments.",
        "answer": "Increase the Max. Segments.",
        "outcome": "answerable",
        "expected": True,
    },
    {
        "id": "comparison_order_left_then_right",
        "question": "Compare the measured-data formats for LJ-S8000 ERRC and LJ-X8000 T1 Angle 1 MS/AB.",
        "evidence": (
            "LJ-S8000: Column headers: Form of measured data; Row headers: ERRC > Error Code; "
            "Cell value: Integer 7 digits.\n"
            "LJ-X8000: Column headers: Form of measured data; Row headers: T1 > Angle 1 > MS,AB; "
            "Cell value: Sign, Integer 3 digits, 3 digits after the decimal point."
        ),
        "answer": (
            "LJ-S8000 — Form of measured data: Integer 7 digits\n"
            "LJ-X8000 — Form of measured data: Sign, Integer 3 digits, 3 digits after the decimal point"
        ),
        "outcome": "answerable",
        "expected": True,
    },
    {
        "id": "comparison_order_right_then_left",
        "question": "Compare the measured-data formats for LJ-S8000 ERRC and LJ-X8000 T1 Angle 1 MS/AB.",
        "evidence": (
            "LJ-S8000: Column headers: Form of measured data; Row headers: ERRC > Error Code; "
            "Cell value: Integer 7 digits.\n"
            "LJ-X8000: Column headers: Form of measured data; Row headers: T1 > Angle 1 > MS,AB; "
            "Cell value: Sign, Integer 3 digits, 3 digits after the decimal point."
        ),
        "answer": (
            "LJ-X8000 — Form of measured data: Sign, Integer 3 digits, 3 digits after the decimal point\n"
            "LJ-S8000 — Form of measured data: Integer 7 digits"
        ),
        "outcome": "answerable",
        "expected": True,
    },
    {
        "id": "concise_comparison_omits_unrequested_row_headers",
        "question": "Compare the listed causes for startup memory read errors on Model-A and Model-B.",
        "evidence": (
            "Source record context: {\"product_model\": \"Model-A\"}\n"
            "Column headers: Cause; Row headers: Red > ON; Cell value: A memory read error "
            "occurred when the sensor started. A data trouble occurred. Power switched OFF "
            "during writing, or noise was picked up.; Row: 4; Column: 2\n"
            "Source record context: {\"product_model\": \"Model-B\"}\n"
            "Column headers: Cause; Row headers: ON; Cell value: A startup memory read error "
            "occurred. A data abnormality occurred due to noise or power loss while writing.; "
            "Row: 5; Column: 2"
        ),
        "answer": (
            "Model-A — Cause: A memory read error occurred at sensor startup; a data trouble "
            "occurred; power was switched off while writing or noise was picked up.\n"
            "Model-B — Cause: A startup memory read error occurred; data became abnormal due "
            "to noise or power loss while writing."
        ),
        "outcome": "answerable",
        "expected": True,
    },
    {
        "id": "comparison_ignores_bullet_glyphs_and_faithful_paraphrases",
        "question": "Compare the listed causes for startup memory read errors on IV-HG500CA and IV4-G600CA.",
        "evidence": (
            "Source record context: {\"product_model\": \"IV-HG500CA\"}\n"
            "Column headers: Cause; Row headers: Red > ON; Cell value: A memory read error "
            "occurred when the sensor started. y A data trouble occurred. y It is conceivable "
            "that the power was switched OFF during writing, or noise was picked up.; Row: 4; Column: 2\n"
            "Source record context: {\"product_model\": \"IV4-G600CA\"}\n"
            "Column headers: Cause; Row headers: ON; Cell value: A memory read error occurred when "
            "the sensor started. • A data error occurred. • It is possible that the power "
            "was switched OFF during writing, or noise was picked up.; Row: 5; Column: 2"
        ),
        "answer": (
            "IV-HG500CA — Cause: A memory read error occurred at sensor startup. y A data trouble "
            "occurred. y It is conceivable that the power was switched OFF during writing, or noise was picked up.\n"
            "IV4-G600CA — Cause: A memory read error occurred at sensor startup. • A data error "
            "occurred. • It is possible that the power was switched OFF during writing, or noise was picked up."
        ),
        "outcome": "answerable",
        "expected": True,
    },
    {
        "id": "comparison_rejects_swapped_scope_values",
        "question": "Compare the enclosure ratings for Model-A and Model-B.",
        "evidence": (
            "Source record context: {\"product_model\": \"Model-A\"}\n"
            "Column headers: Rating; Row headers: Enclosure; Cell value: IP67; Row: 1; Column: 2\n"
            "Source record context: {\"product_model\": \"Model-B\"}\n"
            "Column headers: Rating; Row headers: Enclosure; Cell value: IP40; Row: 1; Column: 2"
        ),
        "answer": "Model-A — Rating: IP40\nModel-B — Rating: IP67",
        "outcome": "answerable",
        "expected": False,
    },
]


def _git_revision() -> str:
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    except FileNotFoundError:
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite calibration artifact: {args.output}")
    started_at = datetime.now(UTC).isoformat()
    items = []
    for case in CALIBRATION_CASES:
        try:
            verification = verify_question_answer_with_model(
                question=case["question"],
                answer=case["answer"],
                evidence=case["evidence"],
                expected_outcome=case["outcome"],
                model=args.model,
            )
            observed = bool(verification["passed"])
            error = None
        except Exception as exc:
            verification = {"checked": False}
            observed = None
            error = f"{type(exc).__name__}: {exc}"
        matched = observed is case["expected"]
        items.append({**case, "observed": observed, "matched": matched, "verification": verification, "error": error})
        print(json.dumps({"case_id": case["id"], "expected": case["expected"], "observed": observed, "matched": matched}), flush=True)
    payload = {
        "schema_version": "manuals-rag-answer-verifier-calibration-v1",
        "complete": True,
        "started_at": started_at,
        "completed_at": datetime.now(UTC).isoformat(),
        "source_revision": _git_revision(),
        "model": args.model,
        "case_set_sha256": hashlib.sha256(json.dumps(CALIBRATION_CASES, sort_keys=True).encode()).hexdigest(),
        "total": len(items),
        "matched": sum(item["matched"] for item in items),
        "passed": all(item["matched"] for item in items),
        "items": items,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
