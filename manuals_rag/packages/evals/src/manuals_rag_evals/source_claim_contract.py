"""Small, deterministic contracts for source-backed question claims.

The question reviewer may paraphrase a source, but it must not change the
subject, relation, value, polarity, or scope.  This module intentionally does
not attempt to infer arbitrary semantics.  It validates a structured claim
when one is supplied by the reviewer and leaves unsupported claims rejected
for human/model adjudication rather than guessing.
"""

from __future__ import annotations

import re
from typing import Any


CLAIM_FIELDS = ("subject", "predicate", "object", "value", "unit", "scope", "polarity")
POLARITIES = {"positive", "negative", "conditional", "unknown"}


def normalize_claim_value(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").casefold()).strip(" .,:;()[]")


def normalize_claim(claim: Any) -> dict[str, str]:
    if not isinstance(claim, dict):
        return {}
    return {
        field: normalize_claim_value(claim.get(field))
        for field in CLAIM_FIELDS
        if normalize_claim_value(claim.get(field))
    }


def _contains(needle: str, haystack: str) -> bool:
    if not needle:
        return True
    if needle in haystack:
        return True
    words = set(re.findall(r"[a-z0-9][a-z0-9_./-]+", needle))
    return bool(words) and words.issubset(set(re.findall(r"[a-z0-9][a-z0-9_./-]+", haystack)))


def validate_source_claim(claim: Any, source_text: str) -> dict[str, Any]:
    """Validate a reviewer claim against the exact supplied source text.

    This is an evidence gate, not an answer generator.  It reports each
    failed field so a larger evaluator can explain the failure without being
    allowed to override the deterministic result.
    """
    normalized = normalize_claim(claim)
    text = normalize_claim_value(source_text)
    missing = [field for field in ("subject", "predicate", "object", "value", "unit", "scope")
               if normalized.get(field) and not _contains(normalized[field], text)]
    polarity = normalized.get("polarity", "")
    polarity_valid = not polarity or polarity in POLARITIES
    if polarity and polarity not in POLARITIES:
        missing.append("polarity_invalid")
    return {
        "schema": "source_claim_contract_v1",
        "claim": normalized,
        "supported": not missing and polarity_valid and bool(normalized),
        "missing_fields": missing,
        "polarity": polarity or "unknown",
    }


def compare_claims(expected: Any, observed: Any) -> dict[str, Any]:
    """Compare two structured claims without treating absent fields as equal."""
    left = normalize_claim(expected)
    right = normalize_claim(observed)
    mismatches = {
        field: {"expected": left.get(field, ""), "observed": right.get(field, "")}
        for field in CLAIM_FIELDS
        if left.get(field) and left.get(field) != right.get(field)
    }
    return {"matched": bool(left) and not mismatches, "mismatches": mismatches}
