"""Source-faithful answer context construction.

The answer model needs concise context, but lossy summaries are unsafe for
technical manuals.  This module keeps two complementary representations:

* an atomic fact ledger, with provenance on every fact; and
* bounded raw evidence excerpts, retained for exact values, qualifiers, and
  citation verification.

The ledger is intentionally a transport format rather than a second source of
truth.  The evidence gate still validates the generated answer against the
original retrieved passages.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any


DEFAULT_CONTEXT_TOKEN_BUDGET = 9000
DEFAULT_FACT_CHAR_LIMIT = 420
DEFAULT_RAW_EXCERPT_CHAR_LIMIT = 2400


def approximate_token_count(value: Any) -> int:
    """Estimate tokens conservatively without adding a tokenizer dependency."""

    text = str(value or "")
    return max(0, (len(text) + 3) // 4)


def _source_fields(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "chunk_id": item.get("chunk_id"),
        "title": item.get("title"),
        "pages": item.get("pages") or [],
        "section_path": item.get("section_path") or [],
        "source_document_id": item.get("source_document_id"),
        "document_version_id": item.get("document_version_id"),
    }


def _value(item: Any, key: str, default: Any = None) -> Any:
    """Read a field from either a serialized passage or a SearchResult."""
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)


def build_fact_ledger(
    evidence_items: Iterable[dict[str, Any]],
    *,
    max_facts: int = 64,
    max_fact_chars: int = DEFAULT_FACT_CHAR_LIMIT,
) -> list[dict[str, Any]]:
    """Flatten per-passage facts while retaining their exact source identity."""

    ledger: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for item in evidence_items:
        source = _source_fields(item)
        chunk_id = str(source.get("chunk_id") or "")
        facts = item.get("facts")
        if not isinstance(facts, list) or not facts:
            summary = str(item.get("summary") or "").strip()
            facts = [summary] if summary else []
        for fact in facts:
            fact_quote = None
            if isinstance(fact, dict):
                text = str(fact.get("fact") or fact.get("text") or "").strip()
                fact_quote = str(fact.get("quote_span") or "").strip() or None
            else:
                text = str(fact or "").strip()
            if not text:
                continue
            text = " ".join(text.split())[:max_fact_chars].strip()
            key = (chunk_id, text.casefold())
            if key in seen:
                continue
            seen.add(key)
            record = {"fact": text, **source}
            if fact_quote:
                record["quote_span"] = fact_quote[:1200]
            ledger.append(record)
            if len(ledger) >= max_facts:
                return ledger
    return ledger


def build_raw_evidence_excerpts(
    results: Iterable[Any],
    *,
    max_items: int = 8,
    max_chars: int = DEFAULT_RAW_EXCERPT_CHAR_LIMIT,
) -> list[dict[str, Any]]:
    """Retain bounded raw source text for exact-value and citation checks."""

    excerpts: list[dict[str, Any]] = []
    for result in results:
        metadata = _value(result, "metadata", {}) or {}
        content = str(_value(result, "content", "") or "").strip()
        context = str(metadata.get("context_window") or "").strip()
        row_context = str(metadata.get("table_row_group_context") or "").strip()
        source_text = content
        for extra in (row_context, context):
            if extra and extra not in source_text:
                source_text = f"{source_text}\nContext: {extra}".strip()
        if not source_text:
            continue
        excerpts.append(
            {
                "chunk_id": _value(result, "chunk_id"),
                "title": _value(result, "title"),
                "pages": _value(result, "pages", []) or [],
                "section_path": _value(result, "section_path", []) or [],
                "source_document_id": _value(result, "source_document_id"),
                "document_version_id": _value(result, "document_version_id"),
                "content": source_text[:max_chars],
            }
        )
        if len(excerpts) >= max_items:
            break
    return excerpts


def pack_answer_context(
    *,
    facts: list[dict[str, Any]],
    raw_evidence: list[dict[str, Any]],
    token_budget: int = DEFAULT_CONTEXT_TOKEN_BUDGET,
    raw_token_budget: int | None = None,
) -> dict[str, Any]:
    """Pack facts first, then raw evidence, under a deterministic token budget.

    Facts are the compact representation used for broad coverage.  Raw
    excerpts are retained after them for exact wording and disambiguation.  A
    fact or excerpt is never split; the evidence gate remains responsible for
    deciding whether the final answer is actually supported.
    """

    budget = max(1, int(token_budget))
    # Reserve space for source text before packing facts. Without this
    # reservation a large fact ledger can consume the entire budget and leave
    # the answer model with no exact passage wording for disambiguation.
    raw_budget = min(max(0, budget // 2), int(raw_token_budget or budget // 2))
    fact_budget = max(0, budget - raw_budget)
    packed_facts: list[dict[str, Any]] = []
    fact_tokens = 0
    for fact in facts:
        cost = approximate_token_count(fact)
        if fact_tokens + cost > fact_budget:
            continue
        packed_facts.append(fact)
        fact_tokens += cost

    remaining = max(0, budget - fact_tokens)
    raw_limit = min(raw_budget, remaining)
    packed_raw: list[dict[str, Any]] = []
    raw_tokens = 0
    for excerpt in raw_evidence:
        cost = approximate_token_count(excerpt)
        if raw_tokens + cost > raw_limit:
            continue
        packed_raw.append(excerpt)
        raw_tokens += cost

    return {
        "facts": packed_facts,
        "raw_evidence": packed_raw,
        "token_budget": budget,
        "estimated_tokens": fact_tokens + raw_tokens,
        "facts_dropped": max(0, len(facts) - len(packed_facts)),
        "raw_evidence_dropped": max(0, len(raw_evidence) - len(packed_raw)),
        "dropped_fact_sources": [
            {
                "chunk_id": fact.get("chunk_id"),
                "source_document_id": fact.get("source_document_id"),
                "document_version_id": fact.get("document_version_id"),
            }
            for fact in facts
            if fact not in packed_facts
        ],
        "dropped_raw_sources": [
            {
                "chunk_id": excerpt.get("chunk_id"),
                "source_document_id": excerpt.get("source_document_id"),
                "document_version_id": excerpt.get("document_version_id"),
            }
            for excerpt in raw_evidence
            if excerpt not in packed_raw
        ],
    }


def build_result_evidence_items(results: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Project multi-hop RAG results into source-bound fact-bearing passages.

    ReAct results already carry the authoritative evidence ledger. This helper
    turns confirmed values and verbatim support quotes from that ledger into
    compact facts while retaining the original passage as raw evidence. It
    deliberately does not invent facts from an answer string.
    """
    items: list[dict[str, Any]] = []
    for result in results:
        if not isinstance(result, dict):
            continue
        trace = result.get("retrieval_trace") or {}
        ledger = trace.get("evidence_ledger") if isinstance(trace, dict) else {}
        facts_by_chunk: dict[str, list[dict[str, Any]]] = {}
        if isinstance(ledger, dict):
            for entry in ledger.values():
                if not isinstance(entry, dict):
                    continue
                assessment = entry.get("assessment") or {}
                verification = assessment.get("verification") or {}
                support_ids = [
                    str(chunk_id)
                    for chunk_id in (
                        verification.get("supporting_chunk_ids")
                        or assessment.get("supporting_chunk_ids")
                        or []
                    )
                    if str(chunk_id).strip()
                ]
                quotes = verification.get("verbatim_support_quotes") or {}
                confirmed = str(verification.get("confirmed_value") or "").strip()
                for chunk_id in support_ids:
                    quote = str(quotes.get(chunk_id) or "").strip() if isinstance(quotes, dict) else ""
                    text = quote or confirmed
                    if text:
                        facts_by_chunk.setdefault(chunk_id, []).append({
                            "fact": " ".join(text.split())[:DEFAULT_FACT_CHAR_LIMIT],
                            "quote_span": quote[:1200] if quote else None,
                        })
        for passage in result.get("evidence_results") or []:
            if not isinstance(passage, dict):
                continue
            chunk_id = str(passage.get("chunk_id") or "")
            item = dict(passage)
            item["facts"] = facts_by_chunk.get(chunk_id) or passage.get("facts") or []
            items.append(item)
    return items
