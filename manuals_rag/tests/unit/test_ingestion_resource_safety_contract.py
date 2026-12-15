"""Safety contracts for ingestion failures and resource boundaries.

These tests intentionally use mocks at external boundaries.  They do not
restart services, install dependencies, write to Postgres/Qdrant, or invoke a
live model.  The fixture-backed checks still exercise the real parser and
metadata/graph materialization code where practical.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import apps.worker_embed.main as embed_worker
from apps.worker_ingest.main import _build_procedure_evidence_graph, _validate_chunk_materialization
from manuals_rag_evals.pipeline_health import check_materialization_stage
from manuals_rag_retrieval import graph_enrichment
from manuals_rag_retrieval import retriever
from manuals_rag_parsers.docling_parser import parse_document
from manuals_rag_parsers import docling_parser


FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "CA-EN100U_Datasheet.pdf"


def _chunk(chunk_id: str = "chunk-1") -> SimpleNamespace:
    return SimpleNamespace(
        id=chunk_id,
        content="A real answer-bearing chunk from the source manual.",
        page_from=1,
        page_to=1,
        logical_node_ids_json=["node-1"],
        section_path_text="Overview",
    )


def _patch_embed_boundary(monkeypatch, *, store_factory=None, fetch=None):
    events: list[tuple] = []
    monkeypatch.setattr(embed_worker, "start_ingestion_step", lambda *a, **k: events.append(("start", a, k)))
    monkeypatch.setattr(embed_worker, "complete_ingestion_step", lambda *a, **k: events.append(("complete", a, k)))
    monkeypatch.setattr(embed_worker, "fail_ingestion_step", lambda *a, **k: events.append(("fail", a, k)))
    monkeypatch.setattr(embed_worker, "execute", lambda *a, **k: events.append(("execute", a, k)))
    monkeypatch.setattr(embed_worker, "settings", SimpleNamespace(indexed_bm25_enabled=False))
    monkeypatch.setattr(
        embed_worker,
        "fetch_one",
        lambda _query, _params: {
            "source_document_id": "doc-1",
            "document_version_id": "ver-1",
            "current_version_id": "ver-1",
            "corpus_id": "manuals",
            "tenant_id": "tenant-1",
            "run_tenant_id": "tenant-1",
        },
    )
    monkeypatch.setattr(
        embed_worker,
        "fetch_all",
        fetch or (lambda query, params: [{"count": 1}] if "count(*)" in query else [{"corpus_id": "manuals"}] if "corpus_id" in query else [{"id": "c1"}]),
    )
    if store_factory is not None:
        monkeypatch.setattr(embed_worker, "QdrantStore", store_factory)
    monkeypatch.setattr(
        embed_worker,
        "_fetch_document_metadata_record",
        lambda _document_id, _version_id: {
            "metadata_json": {},
            "source_document_id": "doc-1",
            "document_version_id": "ver-1",
        },
    )
    monkeypatch.setattr(
        embed_worker,
        "RetrievalChunk",
        SimpleNamespace(model_validate=lambda value: SimpleNamespace(id=value["id"])),
    )
    return events


def test_cpu_fallback_is_rejected_when_gpu_is_required(monkeypatch):
    monkeypatch.setattr(retriever, "settings", SimpleNamespace(haystack_rerank_device="auto", haystack_rerank_require_gpu=True))
    monkeypatch.setattr(retriever, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))

    with pytest.raises(retriever.RerankerGpuRequiredError, match="stopping retrieval"):
        retriever._resolve_rerank_device()


def test_docling_rejects_explicit_cpu_in_gpu_required_mode(monkeypatch):
    monkeypatch.setattr(docling_parser, "DOCLING_REQUIRE_GPU", True)
    monkeypatch.setattr(docling_parser, "DOCLING_DEVICE", "cpu")

    with pytest.raises(docling_parser.DoclingGpuRequiredError, match="CPU parser configuration"):
        docling_parser.parse_document("version-1", "fixture.pdf", b"not-used")


def test_docling_does_not_continue_on_cpu_after_gpu_oom_in_gpu_required_mode(monkeypatch):
    monkeypatch.setattr(docling_parser, "DOCLING_REQUIRE_GPU", True)
    monkeypatch.setattr(docling_parser, "DOCLING_DEVICE", "cuda")
    # This regression targets the post-preflight OOM guard.  Bypass the
    # managed-bundle preflight so the test remains independent of whichever
    # container-mounted model bundle is available to the test runner.
    monkeypatch.setattr(docling_parser, "validate_docling_runtime", lambda **_kwargs: None)

    class OomConverter:
        def __init__(self, **_kwargs):
            raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(docling_parser, "DocumentConverter", OomConverter)
    with pytest.raises(docling_parser.DoclingGpuRequiredError, match="CPU fallback"):
        docling_parser.parse_document("version-1", "fixture.pdf", FIXTURE.read_bytes())


def test_explicit_cpu_is_rejected_when_gpu_is_required(monkeypatch):
    monkeypatch.setattr(retriever, "settings", SimpleNamespace(haystack_rerank_device="cpu", haystack_rerank_require_gpu=True))
    with pytest.raises(retriever.RerankerGpuRequiredError, match="HAYSTACK_RERANK_DEVICE=cpu"):
        retriever._resolve_rerank_device()


def test_gpu_runtime_status_reports_missing_or_invalid_cuda(monkeypatch):
    monkeypatch.setattr(
        retriever,
        "settings",
        SimpleNamespace(haystack_rerank_device="cuda:1", haystack_rerank_require_gpu=True),
    )
    monkeypatch.setattr(
        retriever,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 1)),
    )
    assert retriever.reranker_gpu_status() == "unavailable"

    monkeypatch.setattr(
        retriever,
        "settings",
        SimpleNamespace(haystack_rerank_device="cuda:0", haystack_rerank_require_gpu=True),
    )
    assert retriever.reranker_gpu_status() == "ok"


def test_rerank_boundary_does_not_swallow_required_gpu_failure(monkeypatch):
    result = SimpleNamespace(chunk_id="chunk-1")
    monkeypatch.setattr(
        retriever,
        "settings",
        SimpleNamespace(haystack_rerank_top_k=12, haystack_rerank_require_gpu=True),
    )
    monkeypatch.setattr(retriever, "_RERANK_UNAVAILABLE_REASON", None)
    monkeypatch.setattr(retriever, "_to_rerank_documents", lambda _results: [object()])

    def gpu_required():
        raise retriever.RerankerGpuRequiredError("CUDA unavailable; stopping retrieval")

    monkeypatch.setattr(retriever, "_get_reranker", gpu_required)

    with pytest.raises(retriever.RerankerGpuRequiredError, match="stopping retrieval"):
        retriever.rerank_results([result], "test query")


def test_model_timeout_is_not_converted_into_successful_graph_enrichment():
    graph = {"nodes": [{"id": "document", "type": "document"}, {"id": "evidence:c1", "type": "evidence", "chunk_id": "c1", "pages": [1, 1]}], "edges": []}

    def timed_out(**kwargs):
        assert kwargs["timeout"] == 3.5
        raise TimeoutError("model deadline exceeded")

    with pytest.raises(TimeoutError, match="deadline"):
        graph_enrichment.enrich_graph_with_model(graph=graph, chunks=[_chunk()], model="qwen3.5:9b", call=timed_out, timeout=3.5)


def test_postgres_outage_fails_embed_job_before_indexing(monkeypatch):
    def postgres_down(_query, _params):
        raise ConnectionError("postgres unavailable")

    events = _patch_embed_boundary(monkeypatch, fetch=postgres_down)
    with pytest.raises(ConnectionError, match="postgres"):
        embed_worker.process_job(
            {
                "run_id": "run-pg",
                "document_id": "doc-1",
                "version_id": "ver-1",
                "tenant_id": "tenant-1",
                "corpus_id": "manuals",
            }
        )
    assert any(event[0] == "fail" for event in events)
    assert not any(event[0] == "complete" for event in events)


def test_qdrant_outage_fails_embed_job_without_marking_complete(monkeypatch):
    class QdrantDown:
        def __init__(self, **_kwargs):
            raise ConnectionError("qdrant unavailable")

    events = _patch_embed_boundary(monkeypatch, store_factory=QdrantDown)
    with pytest.raises(ConnectionError, match="qdrant"):
        embed_worker.process_job(
            {
                "run_id": "run-qdrant",
                "document_id": "doc-1",
                "version_id": "ver-1",
                "tenant_id": "tenant-1",
                "corpus_id": "manuals",
            }
        )
    assert any(event[0] == "fail" for event in events)
    assert not any(event[0] == "complete" for event in events)


def test_real_encrypted_low_information_fixture_is_not_admitted_to_retrieval():
    parsed = parse_document("ca-version", FIXTURE.name, FIXTURE.read_bytes())
    result = check_materialization_stage(FIXTURE, parsed, [], [])
    assert result.status == "fail"
    assert result.error and "INGESTION_NO_RETRIEVAL_CHUNKS" in result.error
    assert result.details["admitted_to_retrieval"] is False


def test_chunk_materialization_rejects_invalid_resource_provenance():
    with pytest.raises(ValueError, match="INGESTION_INVALID_RETRIEVAL_CHUNKS"):
        _validate_chunk_materialization(chunks=[SimpleNamespace(id="bad", content="x", page_from=0, page_to=1, logical_node_ids_json=["node-1"], section_path_text="")], normalized_nodes=[SimpleNamespace(id="node-1")], page_count=1)


def test_graph_edges_are_source_grounded_and_closed_over_real_chunk_ids():
    graph = _build_procedure_evidence_graph(
        chunks=[SimpleNamespace(id="c1", content="Press the setup button before starting.", content_for_rerank="", chunk_type=SimpleNamespace(value="procedure_record"), page_from=2, page_to=2, section_path_text="Setup")],
        metadata={"title": "CA-EN100U", "source_filename": FIXTURE.name, "product_model": "CA-EN100U", "product_models": ["CA-EN100U"], "product_families": [], "part_numbers": [], "protocol_terms": [], "settings": []},
    )
    ids = {str(node["id"]) for node in graph["nodes"]}
    assert graph["source_grounded"] is True
    assert graph["model_edges_allowed"] is False
    assert all(edge["from"] in ids and edge["to"] in ids for edge in graph["edges"])
    assert all(
        node.get("id") == "document"
        or node.get("source") in {"document_metadata", "indexed_section_path", "indexed_chunk", "source_text_pattern"}
        for node in graph["nodes"]
    )


def test_stage_artifact_rejects_downloader_timeout_and_leaves_no_version(tmp_path):
    provisioning = pytest.importorskip("manuals_rag_inference.provisioning")
    ProvisioningManifest, stage_artifact = provisioning.ProvisioningManifest, provisioning.stage_artifact
    manifest = ProvisioningManifest(version="1.0.0", platform="linux-x86_64", artifact_url="https://ollama.com/artifact.tar.gz", sha256="a" * 64)

    def downloader(*_args, **_kwargs):
        raise TimeoutError("download timeout")

    with pytest.raises(TimeoutError):
        stage_artifact(manifest, install_root=tmp_path / "ollama", downloader=downloader)
    assert not list((tmp_path / "ollama" / "versions").glob("*"))


def test_stage_artifact_rejects_oversized_download_without_artifact(tmp_path):
    provisioning = pytest.importorskip("manuals_rag_inference.provisioning")
    ProvisioningManifest, stage_artifact = provisioning.ProvisioningManifest, provisioning.stage_artifact
    manifest = ProvisioningManifest(version="1.0.1", platform="linux-x86_64", artifact_url="https://ollama.com/artifact.tar.gz", sha256="a" * 64)

    def downloader(_url, destination, **_kwargs):
        Path(destination).write_bytes(b"too-large")
        raise ValueError("artifact exceeds configured size limit")

    with pytest.raises(ValueError, match="exceeds"):
        stage_artifact(manifest, install_root=tmp_path / "ollama", downloader=downloader, max_artifact_bytes=1)
    assert not list((tmp_path / "ollama" / "versions").glob("*"))
