"""Generic, offline candidate-selection helpers for layered retrieval.

These helpers do not know about a particular manual or question.  They operate
only on the provenance already attached to a ``SearchResult``.  Page/document
caps are deliberately opt-in: a required answer may legitimately have several
facets on one page or across several pages.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable

from manuals_rag_schemas.documents import SearchResult


def provenance_key(result: SearchResult) -> tuple[str, str, tuple[int, ...]]:
    """Return a stable page identity without flattening facet provenance."""

    return (
        str(result.source_document_id or ""),
        str(result.document_version_id or ""),
        tuple(sorted({int(page) for page in result.pages})),
    )


def select_page_aware_candidates(
    results: Iterable[SearchResult],
    *,
    limit: int,
    max_per_page: int | None = None,
    max_per_document: int | None = None,
) -> list[SearchResult]:
    """Select a bounded result set while optionally limiting provenance groups.

    Candidates are consumed in their existing fused order.  A candidate is
    skipped only when its configured page or document cap is already reached;
    this keeps ranking authority with the upstream layered fusion while making
    page-aware selection explicit and testable.  No cap means a stable prefix.
    """

    if limit <= 0:
        return []
    page_cap = None if max_per_page is None else max(1, int(max_per_page))
    document_cap = None if max_per_document is None else max(1, int(max_per_document))
    selected: list[SearchResult] = []
    page_counts: Counter[tuple[str, str, tuple[int, ...]]] = Counter()
    document_counts: Counter[tuple[str, str]] = Counter()
    seen_chunk_ids: set[str] = set()

    for result in results:
        chunk_id = str(result.chunk_id)
        if chunk_id in seen_chunk_ids:
            continue
        source_id, version_id, pages = provenance_key(result)
        page_key = (source_id, version_id, pages)
        document_key = (source_id, version_id)
        if page_cap is not None and page_counts[page_key] >= page_cap:
            continue
        if document_cap is not None and document_counts[document_key] >= document_cap:
            continue
        selected.append(result)
        seen_chunk_ids.add(chunk_id)
        page_counts[page_key] += 1
        document_counts[document_key] += 1
        if len(selected) >= limit:
            break
    return selected
