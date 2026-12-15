"""Offline quality contracts for retrieval chunks and evidence graphs.

The contracts deliberately validate structure and provenance, not answer
correctness.  They accept the pydantic chunk objects emitted by the chunker as
well as JSON-like records, so they can be used before persistence and in saved
artifact audits without contacting a service or a model.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import re
from typing import Any, Iterable


@dataclass(frozen=True)
class QualityIssue:
    code: str
    path: str
    message: str


def _get(value: Any, key: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(key, default)
    return getattr(value, key, default)


def _text(value: Any) -> str:
    return str(value or "").strip()


def _pages(value: Any) -> tuple[int, int] | None:
    try:
        start = int(_get(value, "page_from"))
        end = int(_get(value, "page_to"))
    except (TypeError, ValueError):
        return None
    return start, end


def _canonical(value: Any) -> str:
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def chunk_content_hash(chunk: Any) -> str:
    """Return the stable hash of the answer-bearing chunk content."""
    return hashlib.sha256(_text(_get(chunk, "content")).encode("utf-8")).hexdigest()


def chunk_identity(chunk: Any) -> tuple[str, str, str, str, str, tuple[int, int] | None]:
    """Return identity fields that must remain stable across a repeat run."""
    node_ids = _get(chunk, "logical_node_ids_json", []) or []
    return (
        _text(_get(chunk, "id")),
        _text(_get(chunk, "source_document_id")),
        _text(_get(chunk, "document_version_id")),
        _text(_get(chunk, "chunk_type")),
        ",".join(map(str, node_ids)),
        _pages(chunk),
    )


def validate_chunk_boundaries(
    chunks: Iterable[Any],
    *,
    nodes: Iterable[Any] | None = None,
    source_document_id: str | None = None,
    document_version_id: str | None = None,
    page_count: int | None = None,
) -> list[QualityIssue]:
    """Validate answer-bearing boundaries, identity and scope isolation."""
    issues: list[QualityIssue] = []
    chunks = list(chunks)
    node_by_id = {_text(_get(node, "id")): node for node in (nodes or []) if _text(_get(node, "id"))}
    seen_ids: set[str] = set()
    seen_identity: set[tuple[Any, ...]] = set()

    def add(code: str, path: str, message: str) -> None:
        issues.append(QualityIssue(code, path, message))

    for index, chunk in enumerate(chunks):
        path = f"chunks[{index}]"
        chunk_id = _text(_get(chunk, "id"))
        document_id = _text(_get(chunk, "source_document_id"))
        version_id = _text(_get(chunk, "document_version_id"))
        content = _text(_get(chunk, "content"))
        if not chunk_id:
            add("chunk_id_missing", f"{path}.id", "chunk requires a stable identity")
        elif chunk_id in seen_ids:
            add("chunk_id_duplicate", f"{path}.id", "chunk ID is duplicated")
        seen_ids.add(chunk_id)
        if not document_id or not version_id:
            add("chunk_scope_missing", path, "chunk requires source document and version scope")
        if source_document_id and document_id != str(source_document_id):
            add("chunk_document_scope_mismatch", f"{path}.source_document_id", "chunk crosses the declared document scope")
        if document_version_id and version_id != str(document_version_id):
            add("chunk_version_scope_mismatch", f"{path}.document_version_id", "chunk crosses the declared version scope")
        pages = _pages(chunk)
        if pages is None or pages[0] < 1 or pages[1] < pages[0]:
            add("chunk_page_range_invalid", f"{path}.page_from", "chunk page range must be physical, one-based and ordered")
        elif page_count is not None and pages[1] > page_count:
            add("chunk_page_out_of_bounds", f"{path}.page_to", "chunk page range exceeds the source page count")
        if not content:
            add("chunk_content_empty", f"{path}.content", "answer-bearing chunks cannot be empty")
        metadata = _get(chunk, "metadata_json", {}) or {}
        if not isinstance(metadata, dict):
            add("chunk_metadata_shape", f"{path}.metadata_json", "chunk metadata must be an object")
            metadata = {}
        if metadata.get("answer_bearing") and metadata.get("boundary_complete") is False:
            add("answer_boundary_incomplete", path, "answer-bearing chunk is explicitly marked incomplete")
        if metadata.get("source_node_span_complete") is False:
            add("source_node_span_incomplete", path, "chunk does not contain a complete source-node span")
        if _get(chunk, "chunk_type") in {"procedure_record", "warning_record", "spec_record", "datasheet_record"} and not _get(chunk, "logical_node_ids_json"):
            add("answer_boundary_source_missing", path, "structured answer-bearing chunk has no source node")
        node_ids = list(_get(chunk, "logical_node_ids_json", []) or [])
        if not node_ids:
            add("chunk_source_nodes_missing", f"{path}.logical_node_ids_json", "chunk must retain its source node identity")
        for node_index, node_id in enumerate(node_ids):
            if node_by_id and str(node_id) not in node_by_id:
                add("chunk_source_node_unknown", f"{path}.logical_node_ids_json[{node_index}]", "chunk references an unknown logical node")
            node = node_by_id.get(str(node_id))
            if node is not None:
                node_version = _text(_get(node, "document_version_id"))
                node_pages = _pages(node)
                if node_version and node_version != version_id:
                    add("chunk_node_version_mismatch", path, "chunk combines nodes from incompatible versions")
                if node_pages and pages and not (pages[0] <= node_pages[1] and node_pages[0] <= pages[1]):
                    add("chunk_node_page_mismatch", path, "chunk page range does not contain its source node")
        identity = chunk_identity(chunk)
        if identity in seen_identity:
            add("chunk_identity_duplicate", path, "chunk has duplicate identity/provenance fields")
        seen_identity.add(identity)
    return issues


def compare_chunk_runs(first: Iterable[Any], second: Iterable[Any]) -> list[QualityIssue]:
    """Compare two offline chunk runs for deterministic identity and content."""
    left = {_text(_get(item, "id")): item for item in first}
    right = {_text(_get(item, "id")): item for item in second}
    issues: list[QualityIssue] = []
    for chunk_id in sorted(set(left) | set(right)):
        if chunk_id not in left:
            issues.append(QualityIssue("chunk_added", chunk_id, "repeat run added a chunk"))
            continue
        if chunk_id not in right:
            issues.append(QualityIssue("chunk_removed", chunk_id, "repeat run removed a chunk"))
            continue
        if chunk_identity(left[chunk_id]) != chunk_identity(right[chunk_id]):
            issues.append(QualityIssue("chunk_identity_changed", chunk_id, "repeat run changed chunk identity or provenance"))
        if chunk_content_hash(left[chunk_id]) != chunk_content_hash(right[chunk_id]):
            issues.append(QualityIssue("chunk_content_changed", chunk_id, "repeat run changed answer-bearing content"))
    return issues


def validate_evidence_graph(
    graph: dict[str, Any],
    *,
    chunks: Iterable[Any] = (),
    source_document_id: str | None = None,
    document_version_id: str | None = None,
    page_count: int | None = None,
) -> list[QualityIssue]:
    """Validate graph closure, evidence provenance, and semantic conflicts."""
    issues: list[QualityIssue] = []
    nodes = graph.get("nodes") if isinstance(graph, dict) else None
    edges = graph.get("edges") if isinstance(graph, dict) else None
    if not isinstance(nodes, list) or not isinstance(edges, list):
        return [QualityIssue("graph_shape", "graph", "graph requires nodes and edges lists")]
    chunks_by_id = {_text(_get(chunk, "id")): chunk for chunk in chunks}
    node_by_id: dict[str, dict[str, Any]] = {}
    entity_keys: dict[tuple[str, str], str] = {}
    evidence_ids: set[str] = set()

    def add(code: str, path: str, message: str) -> None:
        issues.append(QualityIssue(code, path, message))

    for index, node in enumerate(nodes):
        path = f"nodes[{index}]"
        if not isinstance(node, dict) or not _text(node.get("id")):
            add("graph_node_id_missing", path, "graph node requires an ID")
            continue
        node_id = _text(node["id"])
        if node_id in node_by_id:
            add("graph_node_duplicate", path, "graph node ID is duplicated")
        node_by_id[node_id] = node
        node_type = _text(node.get("type"))
        if node_type in {"entity", "product_model", "product_family", "firmware_version", "software_version", "applicability"}:
            key = (node_type.casefold(), _text(node.get("value") or node.get("name")).casefold())
            if key in entity_keys and entity_keys[key] != node_id:
                add("graph_duplicate_entity", path, "equivalent entity nodes have different IDs")
            entity_keys[key] = node_id
        if node_type == "evidence":
            evidence_ids.add(node_id)
            chunk_id = _text(node.get("chunk_id"))
            pages = node.get("pages")
            if not chunk_id or chunk_id not in chunks_by_id:
                add("graph_evidence_chunk_missing", path, "evidence node must reference a known chunk")
            if not _text(node.get("source_document_id")) or not _text(node.get("document_version_id")):
                add("graph_evidence_scope_missing", path, "evidence node requires document and version provenance")
            if source_document_id and _text(node.get("source_document_id")) != str(source_document_id):
                add("graph_evidence_document_mismatch", path, "evidence is outside the declared document scope")
            if document_version_id and _text(node.get("document_version_id")) != str(document_version_id):
                add("graph_evidence_version_mismatch", path, "evidence is outside the declared version scope")
            if not isinstance(pages, list) or len(pages) != 2 or any(not isinstance(page, int) or page < 1 for page in pages) or pages[1] < pages[0]:
                add("graph_evidence_pages_invalid", path, "evidence node requires an ordered physical page range")
            elif page_count is not None and pages[1] > page_count:
                add("graph_evidence_page_out_of_bounds", path, "evidence page range exceeds source page count")
            if node.get("evidence_digest") in (None, "") and node.get("quote") in (None, ""):
                add("graph_evidence_receipt_missing", path, "evidence node requires a digest or source quote receipt")

    adjacency: dict[str, set[str]] = defaultdict(set)
    semantic_edges: list[tuple[str, str, str]] = []
    for index, edge in enumerate(edges):
        path = f"edges[{index}]"
        if not isinstance(edge, dict):
            add("graph_edge_shape", path, "graph edge must be an object")
            continue
        left, right = _text(edge.get("from")), _text(edge.get("to"))
        relation = _text(edge.get("relation"))
        if left not in node_by_id or right not in node_by_id:
            add("graph_edge_dangling", path, "graph edge endpoint is not a graph node")
        if not relation:
            add("graph_edge_relation_missing", path, "graph edge requires a relation")
        evidence_ref = _text(edge.get("evidence_id"))
        if evidence_ref and evidence_ref not in evidence_ids:
            add("graph_edge_evidence_unknown", path, "edge evidence_id does not reference an evidence node")
        if relation not in {"contains", "contains_evidence", "from_document", "identifies"} and not evidence_ref:
            add("graph_edge_evidence_missing", path, "semantic graph edge requires explicit evidence provenance")
        adjacency[left].add(right)
        if relation not in {"contains", "contains_evidence", "from_document", "identifies"}:
            semantic_edges.append((left, right, relation))

    # Cycles in containment/provenance are normal; semantic relationship cycles
    # are not, because they make an inferred dependency graph ambiguous.
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(node_id: str) -> None:
        if node_id in visiting:
            add("graph_semantic_cycle", node_id, "semantic relationships contain a cycle")
            return
        if node_id in visited:
            return
        visiting.add(node_id)
        for left, right, _relation in semantic_edges:
            if left == node_id:
                visit(right)
        visiting.remove(node_id)
        visited.add(node_id)

    for left, _right, _relation in semantic_edges:
        visit(left)

    applicability: dict[tuple[str, str], set[str]] = defaultdict(set)
    for left, right, relation in semantic_edges:
        if relation in {"applies_to", "compatible_with", "incompatible_with"}:
            applicability[(left, right)].add(relation)
    for pair, relations in applicability.items():
        if "incompatible_with" in relations and relations & {"applies_to", "compatible_with"}:
            add("graph_applicability_conflict", f"edges[{pair[0]}->{pair[1]}]", "graph contains contradictory applicability relations")
    return issues


__all__ = [
    "QualityIssue",
    "chunk_content_hash",
    "chunk_identity",
    "compare_chunk_runs",
    "validate_chunk_boundaries",
    "validate_evidence_graph",
]
