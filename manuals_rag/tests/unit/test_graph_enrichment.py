from types import SimpleNamespace

from manuals_rag_retrieval.graph_enrichment import enrich_graph_with_model


def test_graph_enrichment_accepts_only_exact_source_quoted_edges():
    chunk = SimpleNamespace(
        id="c1",
        content="Before starting, position a workpiece on the stage.",
        source_document_id="document-1",
        document_version_id="version-1",
    )
    graph = {"nodes": [{"id": "document", "type": "document"}, {"id": "evidence:c1", "type": "evidence", "chunk_id": "c1", "pages": [2, 2]}], "edges": []}

    def call(**_kwargs):
        return {"edges": [
            {"from": "document", "to": "evidence:c1", "relation": "requires", "evidence_id": "evidence:c1", "quote": "Before starting, position a workpiece on the stage."},
            {"from": "document", "to": "missing", "relation": "requires", "evidence_id": "evidence:c1", "quote": "Before starting, position a workpiece on the stage."},
            {"from": "document", "to": "evidence:c1", "relation": "invented", "evidence_id": "evidence:c1", "quote": "The manual supports wireless operation."},
        ]}, "{}"

    result = enrich_graph_with_model(graph=graph, chunks=[chunk], model="qwen3.5:9b", call=call)
    assert result["model_enrichment"] == {"status": "completed", "accepted": 1, "rejected": 2, "model": "qwen3.5:9b"}
    assert result["edges"][-1]["source"] == "model_verified_quote"


def test_graph_enrichment_does_not_call_model_without_grounded_graph():
    called = []
    result = enrich_graph_with_model(graph={"nodes": [], "edges": []}, chunks=[], model="qwen3.5:9b", call=lambda **_: called.append(True))
    assert result["model_enrichment"]["status"] == "skipped"
    assert not called


def test_graph_enrichment_preserves_evidence_pages_on_accepted_edges():
    chunk = SimpleNamespace(
        id="c1",
        content="The controller requires a shielded cable.",
        source_document_id="document-1",
        document_version_id="version-1",
    )
    graph = {
        "nodes": [
            {"id": "document", "type": "document"},
            {"id": "evidence:c1", "type": "evidence", "chunk_id": "c1", "pages": [7, 8]},
        ],
        "edges": [],
    }

    def call(**_kwargs):
        return {"edges": [{
            "from": "document", "to": "evidence:c1", "relation": "requires",
            "evidence_id": "evidence:c1", "quote": "The controller requires a shielded cable.",
        }]}, "{}"

    result = enrich_graph_with_model(graph=graph, chunks=[chunk], model="qwen3.5:9b", call=call)
    assert result["edges"][-1]["pages"] == [7, 8]
    assert result["edges"][-1]["source_document_id"] == "document-1"
    assert result["edges"][-1]["document_version_id"] == "version-1"
    assert len(result["edges"][-1]["evidence_digest"]) == 64


def test_graph_enrichment_rejects_edge_without_evidence_node():
    chunk = SimpleNamespace(id="c1", content="The controller requires a shielded cable.")
    graph = {"nodes": [{"id": "document", "type": "document"}], "edges": []}

    result = enrich_graph_with_model(
        graph=graph,
        chunks=[chunk],
        model="qwen3.5:9b",
        call=lambda **_kwargs: ({"edges": [{
            "from": "document", "to": "document", "relation": "requires",
            "evidence_id": "evidence:c1", "quote": "The controller requires a shielded cable.",
        }]}, "{}"),
    )
    assert result["model_enrichment"]["accepted"] == 0
    assert result["model_enrichment"]["rejected"] == 1


def test_graph_enrichment_rejects_edges_without_complete_identity_provenance():
    chunk = SimpleNamespace(id="c1", content="The controller requires a shielded cable.")
    graph = {
        "nodes": [
            {"id": "document", "type": "document"},
            {"id": "evidence:c1", "type": "evidence", "chunk_id": "c1", "pages": [7]},
        ],
        "edges": [],
    }
    result = enrich_graph_with_model(
        graph=graph,
        chunks=[chunk],
        model="qwen3.5:9b",
        call=lambda **_kwargs: ({"edges": [{
            "from": "document", "to": "evidence:c1", "relation": "requires",
            "evidence_id": "evidence:c1", "quote": "The controller requires a shielded cable.",
        }]}, "{}"),
    )
    assert result["model_enrichment"]["accepted"] == 0
    assert result["model_enrichment"]["rejected"] == 1
