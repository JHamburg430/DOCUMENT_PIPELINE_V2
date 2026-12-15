from manuals_rag_common.index_quality_contract import compare_index_snapshots, validate_index_parity


def row(chunk_id, *, doc="doc-1", version="version-1", content_hash="content-1", **extra):
    return {
        "chunk_id": chunk_id,
        "source_document_id": doc,
        "document_version_id": version,
        "content_hash": content_hash,
        "page_from": 2,
        "page_to": 2,
        "is_active": True,
        **extra,
    }


def stores(*, qdrant=None, bm25=None, metadata=None, graph=None):
    canonical = [row("chunk-1"), row("chunk-2", content_hash="content-2")]
    return canonical, qdrant or list(canonical), bm25 or list(canonical), metadata, graph


def test_all_index_snapshots_have_identity_and_payload_parity():
    canonical, qdrant, bm25, metadata, graph = stores(
        metadata=[row("chunk-1"), row("chunk-2")],
        graph=[row("chunk-1"), row("chunk-2")],
    )
    assert not validate_index_parity(canonical, qdrant, bm25, metadata=metadata, graph=graph)


def test_parity_reports_missing_orphan_scope_and_payload_drift():
    canonical = [row("chunk-1"), row("chunk-2", content_hash="content-2")]
    bm25 = [row("chunk-1", content_hash="changed")]
    qdrant_issues = validate_index_parity(canonical, [row("chunk-1", version="old-version"), row("orphan")], bm25)
    codes = {(issue.store, issue.code) for issue in qdrant_issues}
    assert {("qdrant", "scope_mismatch"), ("qdrant", "identity_orphaned"), ("qdrant", "identity_missing"), ("qdrant", "payload_mismatch")} <= codes
    assert ("bm25", "identity_missing") in codes
    assert ("bm25", "payload_mismatch") in codes


def test_duplicate_inactive_and_missing_bm25_are_failures():
    canonical = [row("chunk-1"), row("chunk-2")]
    issues = validate_index_parity(canonical, [row("chunk-1"), row("chunk-2")], None)
    assert any(issue.code == "store_missing" and issue.store == "bm25" for issue in issues)
    issues = validate_index_parity(canonical, [row("chunk-1"), row("chunk-1"), row("chunk-2", is_active=False)], [row("chunk-1"), row("chunk-2")])
    assert {issue.code for issue in issues} >= {"identity_duplicate", "inactive_record"}


def test_idempotent_repeat_has_no_changes():
    first = {"postgres": [row("chunk-1")], "qdrant": [row("chunk-1")], "bm25": [row("chunk-1")]}
    assert not compare_index_snapshots(first, {key: list(value) for key, value in first.items()})


def test_repeat_detects_add_remove_and_metadata_drift():
    first = {"qdrant": [row("chunk-1")], "bm25": [row("chunk-1")]}
    second = {"qdrant": [row("chunk-1", content_hash="changed"), row("chunk-2")], "bm25": []}
    codes = {(issue.store, issue.code) for issue in compare_index_snapshots(first, second)}
    assert {("qdrant", "payload_changed"), ("qdrant", "identity_added"), ("bm25", "identity_removed")} <= codes


def test_metadata_and_graph_cannot_introduce_unknown_chunk_ids():
    canonical = [row("chunk-1")]
    issues = validate_index_parity(canonical, canonical, canonical, metadata=[row("unknown")], graph=[row("unknown")])
    assert {issue.store for issue in issues if issue.code == "identity_orphaned"} >= {"metadata", "graph"}
