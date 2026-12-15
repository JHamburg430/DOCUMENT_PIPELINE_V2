from manuals_rag_retrieval.retrieval_policy import (
    cache_signature,
    normalize_filter_contract,
    relaxed_filter_contract,
)


def test_filter_policy_unwraps_values_and_keeps_confirmed_scope_hard():
    values, contract = normalize_filter_contract(
        {
            "source_document_id": "doc-1",
            "product_model": {"value": "CV-X", "origin": "inferred", "confirmed": False},
        }
    )

    assert values == {"source_document_id": "doc-1", "product_model": "CV-X"}
    assert contract["hard_filter_keys"] == ["source_document_id"]
    assert contract["soft_filter_keys"] == ["product_model"]
    assert relaxed_filter_contract(values, contract) == {"source_document_id": "doc-1"}


def test_plain_filters_are_not_relaxed_by_default():
    values, contract = normalize_filter_contract({"product_model": "CV-X"})

    assert contract["soft_filter_keys"] == []
    assert relaxed_filter_contract(values, contract) == values


def test_cache_signature_contains_all_retrieval_artifact_versions(monkeypatch):
    monkeypatch.setenv("MANUALS_RAG_CORPUS_VERSION", "corpus-7")
    monkeypatch.setenv("MANUALS_RAG_METADATA_VERSION", "metadata-3")
    monkeypatch.setenv("MANUALS_RAG_GRAPH_VERSION", "graph-2")
    monkeypatch.setenv("MANUALS_RAG_EMBEDDING_VERSION", "embed-4")
    monkeypatch.setenv("MANUALS_RAG_RERANKER_VERSION", "rerank-5")

    signature = cache_signature()

    assert signature[1:] == ("corpus-7", "metadata-3", "graph-2", "embed-4", "rerank-5")
