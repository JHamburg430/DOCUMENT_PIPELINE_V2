from manuals_rag_retrieval.layered_selection import (
    provenance_key,
    select_page_aware_candidates,
)
from manuals_rag_retrieval.qdrant_store import QdrantStore
from manuals_rag_schemas.documents import SearchResult


def result(chunk_id, *, document="doc-1", version="v1", pages=(1,), score=1.0, stage="dense"):
    return SearchResult(
        chunk_id=chunk_id,
        score=score,
        title="Manual",
        document_version_id=version,
        source_document_id=document,
        pages=list(pages),
        section_path=["Section"],
        content=chunk_id,
        metadata={"retrieval_stage": stage},
    )


def test_rrf_preserves_all_layer_provenance_for_shared_candidate():
    fused = QdrantStore.fuse_rrf(
        [[result("shared", stage="dense"), result("dense-only", stage="dense")],
         [result("shared", stage="bm25"), result("sparse-only", stage="bm25")]],
        limit=4,
    )

    shared = next(item for item in fused if item.chunk_id == "shared")
    assert shared.metadata["retrieval_fusion"] == "rrf"
    assert shared.metadata["retrieval_lanes"] == ["bm25", "dense"]
    assert shared.metadata["retrieval_lane_ranks"] == {"bm25": 1, "dense": 1}
    assert shared.metadata["retrieval_fusion_score"] == round(shared.score, 12)


def test_provenance_key_keeps_document_version_and_page_span_separate():
    assert provenance_key(result("a", document="d", version="v", pages=(30, 31))) == ("d", "v", (30, 31))
    assert provenance_key(result("b", document="d", version="v", pages=(664,))) != provenance_key(
        result("a", document="d", version="v", pages=(30, 31))
    )


def test_page_aware_selection_applies_caps_without_document_specific_rules():
    candidates = [
        result("a", pages=(30,), score=1.0),
        result("b", pages=(30,), score=0.9),
        result("c", pages=(664,), score=0.8),
        result("d", document="doc-2", pages=(30,), score=0.7),
    ]

    selected = select_page_aware_candidates(candidates, limit=4, max_per_page=1, max_per_document=2)

    assert [item.chunk_id for item in selected] == ["a", "c", "d"]


def test_page_aware_selection_preserves_multi_facet_pages_when_caps_are_disabled():
    candidates = [result("a", pages=(30,)), result("b", pages=(30,)), result("c", pages=(664,))]

    selected = select_page_aware_candidates(candidates, limit=3)

    assert [item.chunk_id for item in selected] == ["a", "b", "c"]
