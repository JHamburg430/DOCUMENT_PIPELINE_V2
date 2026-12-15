#!/usr/bin/env python3
"""Build a privacy-preserving current-chunk candidate map for frozen cases.

This is a read-only reconciliation artifact. It never emits chunk text or
vectors and never rewrites the frozen benchmark. Candidate rows still require
semantic/page review before they can be used by a versioned evaluation bank.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http.models import FieldCondition, Filter, MatchValue, Range

from manuals_rag_common.config import settings
from manuals_rag_retrieval.qdrant_store import collection_name


def _pages(case: dict[str, Any]) -> set[int]:
    pages: set[int] = set()
    for key in ("page",):
        if case.get(key) not in (None, ""):
            try: pages.add(int(case[key]))
            except (TypeError, ValueError): pass
    try:
        pages.update(range(int(case["page_from"]), int(case["page_to"]) + 1))
    except (KeyError, TypeError, ValueError): pass
    for item in (case.get("expected_evidence") or case.get("expected_facets") or []):
        if not isinstance(item, dict): continue
        try:
            pages.update(range(int(item["page_from"]), int(item["page_to"]) + 1))
        except (KeyError, TypeError, ValueError): pass
        for value in item.get("pages") or item.get("page_numbers") or []:
            try: pages.add(int(value))
            except (TypeError, ValueError): pass
    return {page for page in pages if page > 0}


def _documents(case: dict[str, Any]) -> set[str]:
    docs = {str(case.get("source_document_id") or "").strip()}
    for item in (case.get("expected_evidence") or case.get("expected_facets") or []):
        if isinstance(item, dict):
            docs.update(str(item.get(key) or "").strip() for key in ("source_document_id", "document_id") if str(item.get(key) or "").strip())
    return docs - {""}


def _versions(case: dict[str, Any]) -> set[str]:
    versions = {str(case.get("document_version_id") or "").strip()}
    for item in (case.get("expected_evidence") or case.get("expected_facets") or []):
        if isinstance(item, dict):
            versions.update(str(item.get(key) or "").strip() for key in ("document_version_id", "version_id") if str(item.get(key) or "").strip())
    return versions - {""}


def _node_pages(case: dict[str, Any], node: dict[str, Any]) -> set[int]:
    """Resolve page scope for one facet, falling back to the case scope."""
    pages: set[int] = set()
    for key in ("page",):
        if node.get(key) not in (None, ""):
            try:
                pages.add(int(node[key]))
            except (TypeError, ValueError):
                pass
    for key in ("pages", "page_numbers"):
        for value in node.get(key) or []:
            try:
                pages.add(int(value))
            except (TypeError, ValueError):
                pass
    try:
        pages.update(range(int(node["page_from"]), int(node["page_to"]) + 1))
    except (KeyError, TypeError, ValueError):
        pass
    return {page for page in pages if page > 0} or _pages(case)


def _facet_scopes(case: dict[str, Any]) -> list[dict[str, Any]]:
    """Return independently searchable evidence-graph facet scopes.

    Cross-document cases deliberately remain split by node.  Empty-node
    abstention cases retain a bounded case scope for conflict/negative audit,
    but are marked non-citable so a candidate map cannot turn them into an
    answerable binding.
    """
    graph = case.get("expected_evidence_graph") or {}
    nodes = [node for node in graph.get("nodes") or [] if isinstance(node, dict)]
    if not nodes:
        return [{
            "node_id": "__case_scope__",
            "answer_facet": None,
            "documents": sorted(_documents(case)),
            "versions": sorted(_versions(case)),
            "version_scope_inferred": False,
            "pages": sorted(_pages(case)),
            "terms": list(case.get("expected_terms") or []),
            "expected_chunk_ids": [str(case.get("source_chunk_id"))] if case.get("source_chunk_id") else [],
            "negative_or_conflict_scope": graph.get("expected_outcome") in {"insufficient", "unanswerable"}
            or graph.get("mode") == "abstain",
        }]
    expected_evidence = {
        str(item.get("chunk_id")): item
        for item in (case.get("expected_evidence") or [])
        if isinstance(item, dict) and item.get("chunk_id")
    }
    scopes: list[dict[str, Any]] = []
    for node in nodes:
        documents = {
            str(value).strip()
            for value in node.get("expected_document_ids") or []
            if str(value).strip()
        } or _documents(case)
        explicit_versions = {
            str(value).strip()
            for value in (node.get("expected_version_ids") or node.get("version_ids") or [])
            if str(value).strip()
        }
        case_documents = _documents(case)
        # Never borrow a case-level version for a different cross-document
        # facet. An unknown facet version is safer than a false identity.
        versions = explicit_versions or (
            _versions(case) if len(documents) == 1 and documents == case_documents else set()
        )
        expected_ids = [str(value) for value in node.get("expected_chunk_ids") or []]
        terms = list(node.get("expected_terms") or [])
        for chunk_id in expected_ids:
            item = expected_evidence.get(chunk_id)
            if item:
                terms = list(dict.fromkeys(terms + list(item.get("expected_terms") or [])))
        scopes.append({
            "node_id": str(node.get("node_id") or f"facet_{len(scopes) + 1}"),
            "answer_facet": node.get("answer_facet"),
            "documents": sorted(documents),
            "versions": sorted(versions),
            "version_scope_inferred": not bool(explicit_versions) and bool(versions),
            "pages": sorted(_node_pages(case, node)),
            "terms": terms,
            "expected_chunk_ids": expected_ids,
            "negative_or_conflict_scope": False,
        })
    return scopes


def _tokens(text: str) -> set[str]:
    return {token for token in str(text).lower().replace("/", " ").split() if len(token) > 1}


def _atomic(path: Path, payload: dict[str, Any]) -> None:
    if path.exists(): raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True); handle.write("\n"); handle.flush(); os.fsync(handle.fileno())
        os.link(tmp, path); os.chmod(path, 0o644)
    finally:
        Path(tmp).unlink(missing_ok=True)


def build(dataset: Path, corpus_id: str) -> dict[str, Any]:
    cases = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    client = QdrantClient(url=settings.qdrant_url, timeout=120)
    collection = collection_name(corpus_id)
    rows: list[dict[str, Any]] = []
    for case in cases:
        for scope in _facet_scopes(case):
            pages, docs, versions = set(scope["pages"]), set(scope["documents"]), set(scope["versions"])
            if not pages or not docs:
                continue
            should = []
            for doc in sorted(docs):
                for page in sorted(pages):
                    should.append(Filter(must=[
                        FieldCondition(key="source_document_id", match=MatchValue(value=doc)),
                        FieldCondition(key="is_active", match=MatchValue(value=True)),
                        FieldCondition(key="page_from", range=Range(lte=page)),
                        FieldCondition(key="page_to", range=Range(gte=page)),
                    ]))
            found: dict[str, dict[str, Any]] = {}
            offset = None
            while True:
                batch, offset = client.scroll(collection_name=collection, scroll_filter=Filter(should=should), limit=512, offset=offset, with_payload=True, with_vectors=False)
                for point in batch:
                    payload = dict(point.payload or {}); chunk_id = str(point.id)
                    content = str(payload.get("content") or "")
                    expected_terms = [str(value).lower() for value in scope["terms"]]
                    found[chunk_id] = {
                        "chunk_id": chunk_id,
                        "source_document_id": payload.get("source_document_id"),
                        "document_version_id": payload.get("document_version_id"),
                        "page_from": payload.get("page_from"), "page_to": payload.get("page_to"),
                        "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest() if content else None,
                        "content_bytes": len(content.encode("utf-8")),
                        "term_hits": [term for term in expected_terms if term in content.lower()],
                        "version_matches": not versions or str(payload.get("document_version_id")) in versions,
                    }
                if not batch or offset is None: break
            rows.append({
                "case_id": case.get("case_id"), "node_id": scope["node_id"],
                "answer_facet": scope["answer_facet"],
                "negative_or_conflict_scope": scope["negative_or_conflict_scope"],
                "query": case.get("query"),
                "expected_documents": sorted(docs), "expected_versions": sorted(versions),
                "version_scope_inferred": scope["version_scope_inferred"],
                "expected_pages": sorted(pages), "expected_terms": scope["terms"],
                "expected_chunk_ids": scope["expected_chunk_ids"],
                "candidate_count": len(found), "candidates": sorted(found.values(), key=lambda row: row["chunk_id"]),
            })
    return {"schema": "current-case-candidate-map-v2", "status": "completed", "authoritative": False, "source_text_emitted": False, "case_count": len({row["case_id"] for row in rows}), "facet_scope_count": len(rows), "rows": rows}


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--dataset", type=Path, required=True); parser.add_argument("--corpus-id", required=True); parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(); _atomic(args.output, build(args.dataset, args.corpus_id)); print(json.dumps({"status": "completed", "case_count": len(json.loads(args.output.read_text())["rows"])})); return 0


if __name__ == "__main__": raise SystemExit(main())
