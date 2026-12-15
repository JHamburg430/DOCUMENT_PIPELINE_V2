"""Qwen Code MCP bridge for the existing Manuals RAG API.

This process is deliberately a transport adapter, not a second RAG controller.
All retrieval, evidence gating, citations, abstention, and local-model policy
remain in the Manuals RAG API.
"""

from __future__ import annotations

import os
from typing import Any

import httpx
from mcp.server.fastmcp import FastMCP


API_BASE = os.getenv("MANUALS_RAG_API_URL", "http://127.0.0.1:8600").rstrip("/")
AUTH_TOKEN = os.getenv("MANUALS_RAG_AUTH_TOKEN", "admin-token")
DEFAULT_TIMEOUT = float(os.getenv("MANUALS_RAG_MCP_TIMEOUT_SECONDS", "120"))
ALLOWED_ORCHESTRATORS = {"baseline", "langgraph_agent", "llamaindex_agent"}

mcp = FastMCP("manuals-rag")


def _headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {AUTH_TOKEN}"}


def _payload(
    query: str,
    corpus_ids: list[str],
    filters: dict[str, Any] | None,
    retrieval_orchestrator: str,
    max_retrieval_hops: int,
    max_retrieval_seconds: float | None,
) -> dict[str, Any]:
    if not query.strip():
        raise ValueError("query must not be empty")
    if not corpus_ids:
        raise ValueError("corpus_ids must contain at least one corpus")
    if retrieval_orchestrator not in ALLOWED_ORCHESTRATORS:
        raise ValueError(f"unsupported retrieval_orchestrator: {retrieval_orchestrator}")
    if not 1 <= max_retrieval_hops <= 8:
        raise ValueError("max_retrieval_hops must be between 1 and 8")
    return {
        "query": query,
        "corpus_ids": corpus_ids,
        "filters": filters or {},
        "response_mode": "answer_with_citations",
        "retrieval_orchestrator": retrieval_orchestrator,
        "max_retrieval_hops": max_retrieval_hops,
        "max_retrieval_seconds": max_retrieval_seconds,
    }


def _post(path: str, payload: dict[str, Any], timeout: float | None = None) -> Any:
    try:
        response = httpx.post(
            f"{API_BASE}{path}",
            json=payload,
            headers=_headers(),
            timeout=timeout or DEFAULT_TIMEOUT,
        )
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        detail = exc.response.text[:1000]
        raise RuntimeError(f"Manuals RAG API returned HTTP {exc.response.status_code}: {detail}") from exc
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Manuals RAG API is unavailable at {API_BASE}: {exc}") from exc


@mcp.tool()
def manuals_rag_search(
    query: str,
    corpus_ids: list[str],
    filters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Retrieve cited source chunks from Manuals RAG without generating an answer."""
    payload = _payload(query, corpus_ids, filters, "baseline", 1, None)
    results = _post("/search", payload)
    return {"query": query, "corpus_ids": corpus_ids, "results": results}


@mcp.tool()
def manuals_rag_query(
    query: str,
    corpus_ids: list[str],
    retrieval_orchestrator: str = "langgraph_agent",
    filters: dict[str, Any] | None = None,
    max_retrieval_hops: int = 4,
    max_retrieval_seconds: float | None = None,
) -> dict[str, Any]:
    """Answer a field-service question using an existing bounded RAG orchestrator."""
    payload = _payload(
        query,
        corpus_ids,
        filters,
        retrieval_orchestrator,
        max_retrieval_hops,
        max_retrieval_seconds,
    )
    return _post("/query", payload, timeout=max(DEFAULT_TIMEOUT, max_retrieval_seconds or 0) + 15)


@mcp.tool()
def manuals_rag_explain_retrieval(
    query: str,
    corpus_ids: list[str],
    filters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Inspect applied filters and reranked evidence for a retrieval decision."""
    payload = _payload(query, corpus_ids, filters, "baseline", 1, None)
    return _post("/explain-retrieval", payload)


if __name__ == "__main__":
    mcp.run(transport="stdio")
