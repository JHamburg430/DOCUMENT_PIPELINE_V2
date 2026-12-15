"""Opt-in Haystack view of the current Manuals RAG retrieval lanes.

The production Workbench remains the source of truth for agent execution.  This
module gives the UI a real Haystack ``Pipeline`` graph describing the bounded
retrieval stages without changing the default controller or retrieval policy.
The components are executable for local experiments, but are deliberately not
installed into the live agent path until an explicit migration chooses to do so.
"""

from __future__ import annotations

from dataclasses import asdict
from functools import lru_cache
from typing import Any


PIPELINE_ID = "manuals-rag-haystack-retrieval-v1"

PIPELINE_NODES: tuple[dict[str, str], ...] = (
    {
        "id": "request",
        "label": "Request",
        "kind": "input",
        "description": "Query, corpus scope, and immutable request filters.",
        "source": "retrieval input contract",
    },
    {
        "id": "query_analysis",
        "label": "Query analysis",
        "kind": "analysis",
        "description": "Classifies intent, identifiers, facets, and routing hints.",
        "source": "manuals_rag_retrieval.query_analysis.analyze_query",
    },
    {
        "id": "metadata_route",
        "label": "Metadata routing",
        "kind": "routing",
        "description": "Carries the caller scope into every retrieval lane.",
        "source": "manuals_rag_retrieval.retriever.build_filters",
    },
    {
        "id": "dense",
        "label": "Dense lane",
        "kind": "retrieval",
        "description": "Semantic vector search through the shared Qdrant store.",
        "source": "manuals_rag_retrieval.retriever.run_dense_search",
    },
    {
        "id": "sparse",
        "label": "Sparse lane",
        "kind": "retrieval",
        "description": "Sparse/BM25-style retrieval through the shared Qdrant store.",
        "source": "manuals_rag_retrieval.retriever.run_sparse_search",
    },
    {
        "id": "lexical",
        "label": "Lexical + structural lane",
        "kind": "retrieval",
        "description": "Exact, table, and contextual lexical evidence for product terms.",
        "source": "manuals_rag_retrieval.retriever.run_contextual_lexical_search",
    },
    {
        "id": "fusion",
        "label": "Fusion",
        "kind": "ranking",
        "description": "Combines independent lanes into one bounded candidate pool.",
        "source": "manuals_rag_retrieval.retriever.fuse_results",
    },
    {
        "id": "rerank",
        "label": "Rerank",
        "kind": "ranking",
        "description": "Applies the configured Haystack sentence-transformer reranker and policy scoring.",
        "source": "manuals_rag_retrieval.retriever.rerank_results",
    },
    {
        "id": "context",
        "label": "Evidence context",
        "kind": "evidence",
        "description": "Assembles bounded answer context while preserving source metadata.",
        "source": "manuals_rag_retrieval.retriever.assemble_context",
    },
)

PIPELINE_EDGES: tuple[dict[str, str], ...] = (
    {"from": "request", "to": "query_analysis", "label": "query"},
    {"from": "request", "to": "metadata_route", "label": "query + scope"},
    {"from": "metadata_route", "to": "dense", "label": "scoped request"},
    {"from": "metadata_route", "to": "sparse", "label": "scoped request"},
    {"from": "metadata_route", "to": "lexical", "label": "scoped request"},
    {"from": "dense", "to": "fusion", "label": "candidates"},
    {"from": "sparse", "to": "fusion", "label": "candidates"},
    {"from": "lexical", "to": "fusion", "label": "candidates"},
    {"from": "fusion", "to": "rerank", "label": "candidate pool"},
    {"from": "rerank", "to": "context", "label": "ranked evidence"},
)


def _serialize_results(results: list[Any]) -> list[dict[str, Any]]:
    return [item.model_dump(mode="json") if hasattr(item, "model_dump") else dict(item) for item in results]


def _deserialize_results(results: list[dict[str, Any]]) -> list[Any]:
    from manuals_rag_schemas.documents import SearchResult

    return [SearchResult.model_validate(item) for item in results]


def _component_classes() -> dict[str, type]:
    """Create Haystack components lazily so importing retrieval stays optional."""
    from haystack import component

    from manuals_rag_retrieval.query_analysis import analyze_query
    from manuals_rag_retrieval.retriever import (
        assemble_context,
        build_filters,
        fuse_results,
        run_contextual_lexical_search,
        run_dense_search,
        run_sparse_search,
        rerank_results,
    )
    from manuals_rag_retrieval.qdrant_store import QdrantStore

    @component
    class Request:
        @component.output_types(query=str, corpus_ids=list, filters=dict)
        def run(self, query: str, corpus_ids: list, filters: dict | None = None):
            return {"query": query, "corpus_ids": corpus_ids, "filters": filters or {}}

    @component
    class QueryAnalysis:
        @component.output_types(query=str, analysis=dict)
        def run(self, query: str):
            return {"query": query, "analysis": asdict(analyze_query(query))}

    @component
    class MetadataRoute:
        @component.output_types(query=str, corpus_ids=list, filters=dict)
        def run(self, query: str, corpus_ids: list, filters: dict):
            return {
                "query": query,
                "corpus_ids": corpus_ids,
                "filters": build_filters(query, filters),
            }

    @component
    class Dense:
        @component.output_types(results=list)
        def run(self, query: str, corpus_ids: list, filters: dict):
            return {"results": _serialize_results(run_dense_search(QdrantStore(), query, corpus_ids, filters, limit=50))}

    @component
    class Sparse:
        @component.output_types(results=list)
        def run(self, query: str, corpus_ids: list, filters: dict):
            return {"results": _serialize_results(run_sparse_search(QdrantStore(), query, corpus_ids, filters, limit=50))}

    @component
    class Lexical:
        @component.output_types(results=list)
        def run(self, query: str, corpus_ids: list, filters: dict):
            analysis = analyze_query(query)
            results = run_contextual_lexical_search(query, corpus_ids, filters, analysis, limit=24)
            return {"results": _serialize_results(results)}

    @component
    class Fusion:
        @component.output_types(results=list)
        def run(self, query: str, dense_results: list, sparse_results: list, lexical_results: list):
            candidates = fuse_results(
                QdrantStore(),
                [_deserialize_results(items) for items in (dense_results, sparse_results, lexical_results)],
                limit=50,
            )
            return {"results": _serialize_results(candidates)}

    @component
    class Rerank:
        @component.output_types(results=list)
        def run(self, query: str, results: list):
            return {"results": _serialize_results(rerank_results(_deserialize_results(results), query, limit=30))}

    @component
    class Context:
        @component.output_types(documents=list)
        def run(self, results: list):
            return {"documents": _serialize_results(assemble_context(_deserialize_results(results), limit=10))}

    return {
        "request": Request,
        "query_analysis": QueryAnalysis,
        "metadata_route": MetadataRoute,
        "dense": Dense,
        "sparse": Sparse,
        "lexical": Lexical,
        "fusion": Fusion,
        "rerank": Rerank,
        "context": Context,
    }


def build_pipeline():
    """Build the opt-in Haystack representation of the current retrieval graph."""
    from haystack import Pipeline

    classes = _component_classes()
    pipeline = Pipeline(metadata={"id": PIPELINE_ID, "mode": "inspection_and_opt_in_execution"})
    for node in PIPELINE_NODES:
        pipeline.add_component(node["id"], classes[node["id"]]())

    pipeline.connect("request.query", "query_analysis.query")
    pipeline.connect("request.query", "metadata_route.query")
    pipeline.connect("request.corpus_ids", "metadata_route.corpus_ids")
    pipeline.connect("request.filters", "metadata_route.filters")
    for lane in ("dense", "sparse", "lexical"):
        pipeline.connect("metadata_route.query", f"{lane}.query")
        pipeline.connect("metadata_route.corpus_ids", f"{lane}.corpus_ids")
        pipeline.connect("metadata_route.filters", f"{lane}.filters")
    for lane in ("dense", "sparse", "lexical"):
        pipeline.connect(f"{lane}.results", f"fusion.{lane}_results")
    pipeline.connect("request.query", "fusion.query")
    pipeline.connect("fusion.results", "rerank.results")
    pipeline.connect("request.query", "rerank.query")
    pipeline.connect("rerank.results", "context.results")
    return pipeline


def _mermaid() -> str:
    lines = ["flowchart LR"]
    for node in PIPELINE_NODES:
        lines.append(f'    {node["id"]}["{node["label"]}"]')
    for edge in PIPELINE_EDGES:
        lines.append(f'    {edge["from"]} -->|{edge["label"]}| {edge["to"]}')
    return "\n".join(lines)


def _studio_mermaid(component_names: list[str], connections: list[dict[str, Any]]) -> str:
    """Build a local Mermaid graph for a pipeline imported from Studio."""
    node_ids = {
        name: f"studio_{index}"
        for index, name in enumerate(component_names)
    }
    lines = ["flowchart LR"]
    for name in component_names:
        label = str(name).replace('"', "'")
        lines.append(f'    {node_ids[name]}["{label}"]')
    for connection in connections:
        sender = str(connection.get("sender") or "").split(".", 1)[0]
        receiver = str(connection.get("receiver") or "").split(".", 1)[0]
        if sender in node_ids and receiver in node_ids:
            lines.append(f"    {node_ids[sender]} --> {node_ids[receiver]}")
    return "\n".join(lines)


def pipeline_graph_metadata() -> dict[str, Any]:
    """Return the read-only graph without importing or serializing Haystack.

    The UI requests this during every page load.  Full component construction
    is intentionally deferred to an explicit YAML export so a slow optional
    dependency cannot strand a browser reload or consume a UI request slot.
    """
    try:
        from importlib.metadata import PackageNotFoundError, version

        try:
            haystack_version = version("haystack-ai")
            haystack_available = True
        except PackageNotFoundError:
            haystack_version = None
            haystack_available = False
    except Exception:
        haystack_version = None
        haystack_available = False
    return {
        "id": PIPELINE_ID,
        "title": "Haystack retrieval graph",
        "mode": "inspection_and_opt_in_execution",
        "default_runtime": "current_agent_workbench",
        "haystack_available": haystack_available,
        "haystack_version": haystack_version,
        "nodes": list(PIPELINE_NODES),
        "edges": list(PIPELINE_EDGES),
        "mermaid": _mermaid(),
        "serialization": {"status": "deferred", "yaml": None},
        "note": "Graph loaded without running retrieval. YAML serialization is prepared only when requested by Download YAML or Open in Studio.",
    }


def imported_pipeline_metadata(yaml_text: str, filename: str = "studio-pipeline.yml") -> dict[str, Any]:
    """Validate a Studio YAML and return safe graph metadata for the UI.

    Imported pipelines are inspected only.  This function does not execute any
    component or connect the imported pipeline to the production Workbench.
    Haystack's loader performs its normal component validation and trusted
    deserialization checks before the YAML is accepted by the UI.
    """
    from haystack import Pipeline

    pipeline = Pipeline.loads(yaml_text)
    data = pipeline.to_dict()
    components = data.get("components") or {}
    connections = data.get("connections") or []
    component_names = list(components)
    nodes = []
    for name, component_data in components.items():
        component_type = str(component_data.get("type") or "Haystack component")
        nodes.append(
            {
                "id": str(name),
                "label": str(name),
                "kind": "studio",
                "description": component_type.rsplit(".", 1)[-1],
                "source": component_type,
            }
        )
    metadata = data.get("metadata") or {}
    pipeline_id = str(metadata.get("id") or filename.rsplit(".", 1)[0])
    inputs = {}
    try:
        inputs = {
            str(component): {
                str(socket): {
                    key: str(value) if key == "type" else value
                    for key, value in details.items()
                }
                for socket, details in sockets.items()
            }
            for component, sockets in pipeline.inputs().items()
        }
    except Exception:
        inputs = {}
    return {
        "id": pipeline_id,
        "title": f"Studio pipeline: {filename}",
        "mode": "studio_import",
        "source": "deepset_studio",
        "filename": filename,
        "haystack_available": True,
        "haystack_version": getattr(__import__("haystack"), "__version__", "unknown"),
        "nodes": nodes,
        "edges": connections,
        "mermaid": _studio_mermaid(component_names, connections),
        "inputs": inputs,
        "serialization": {"status": "available", "yaml": yaml_text},
        "validation": {
            "status": "valid",
            "component_count": len(component_names),
            "connection_count": len(connections),
        },
        "note": "Imported from Studio for inspection. It is not executed or activated in the production Workbench.",
    }


@lru_cache(maxsize=1)
def pipeline_metadata() -> dict[str, Any]:
    """Return safe graph metadata for the UI without opening Qdrant or running retrieval."""
    payload: dict[str, Any] = pipeline_graph_metadata()
    payload["serialization"] = {"status": "not_checked", "yaml": None}
    payload["note"] = "This graph documents the current retrieval lanes. The live Workbench remains unchanged until an explicit runtime migration enables this pipeline."
    try:
        import haystack

        payload["haystack_available"] = True
        payload["haystack_version"] = getattr(haystack, "__version__", "unknown")
        pipeline = build_pipeline()
        try:
            payload["serialization"] = {"status": "available", "yaml": pipeline.dumps()}
        except Exception as exc:  # serialization is optional for local component closures
            payload["serialization"] = {"status": "graph_only", "yaml": None, "detail": exc.__class__.__name__}
    except Exception as exc:
        payload["serialization"] = {"status": "unavailable", "yaml": None, "detail": exc.__class__.__name__}
    return payload
