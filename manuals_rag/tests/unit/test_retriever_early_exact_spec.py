from manuals_rag_retrieval import retriever
from manuals_rag_schemas.documents import SearchResult


def _result(content: str, *, product_model: str = "CA-U5", title: str | None = None) -> SearchResult:
    return SearchResult(
        chunk_id="chunk-1",
        score=1.0,
        title=title or "CA-U5 DataSheet",
        document_version_id="version-1",
        source_document_id="document-1",
        pages=[1],
        section_path=["Document"],
        content=content,
        metadata={"product_model": product_model, "source_filename": "CA-U5_Datasheet.pdf"},
    )


def test_early_exact_spec_lookup_uses_product_scoped_lexical_evidence(monkeypatch):
    class FakeStore:
        def __init__(self):
            self.calls = []

        def search_text(self, corpus_id, text, filters, *, limit=20):
            self.calls.append((corpus_id, text, filters, limit))
            return [_result("Input conditions | Rated input voltage | 85 to 264 VAC 47 to 63 Hz, 110 to 370 VDC")]

    store = FakeStore()
    monkeypatch.setattr(retriever, "QdrantStore", lambda: store)
    results = retriever._early_exact_spec_results(
        "What input voltage range does the CA-U5 power supply accept?",
        ["manuals_vendor_keyence"],
        {},
        limit=10,
    )
    assert results
    assert results[0].metadata["retrieval_stage"] == "early_exact_specification"
    assert {call[1] for call in store.calls} == {"input voltage", "rated input voltage", "input conditions"}


def test_early_exact_spec_lookup_rejects_wrong_product_scope(monkeypatch):
    class FakeStore:
        def search_text(self, corpus_id, text, filters, *, limit=20):
            return [_result(
                "Input conditions | Rated input voltage | 85 to 264 VAC",
                product_model="CA-EN100U",
                title="CA-EN100U DataSheet",
            )]

    monkeypatch.setattr(retriever, "QdrantStore", FakeStore)
    assert retriever._early_exact_spec_results(
        "What input voltage range does the CA-U5 power supply accept?",
        ["manuals_vendor_keyence"],
        {},
        limit=10,
    ) == []


def test_retrieve_legacy_short_circuits_only_when_exact_contract_is_sufficient(monkeypatch):
    expected = _result("Input conditions | Rated input voltage | 85 to 264 VAC, 110 to 370 VDC")
    monkeypatch.setattr(retriever, "_early_exact_spec_results", lambda *args, **kwargs: [expected])
    monkeypatch.setattr(retriever, "_retrieve_once", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("slow lane should not run")))
    result = retriever._retrieve_legacy(
        "What input voltage range does the CA-U5 power supply accept?",
        ["manuals_vendor_keyence"],
        {},
        limit=10,
    )
    assert result
    assert result[0].chunk_id == "chunk-1"


def test_early_exact_troubleshooting_lookup_requires_actionable_grounded_evidence(monkeypatch):
    class FakeStore:
        def search_text(self, corpus_id, text, filters, *, limit=20):
            assert text in {"trigger signal", "signal error"}
            return [_result(
                "Trigger signal error occurs when the assigned signal cannot be used. "
                "Check the error number and change to a trigger signal that can be used.",
                title="XG-X Troubleshooting",
                product_model="XG-X",
            )]

    monkeypatch.setattr(retriever, "QdrantStore", FakeStore)
    results = retriever._early_exact_troubleshooting_results(
        "What should I check when a trigger signal error occurs?",
        ["manuals_vendor_keyence"],
        {},
        limit=10,
    )
    assert results
    assert results[0].metadata["retrieval_stage"] == "early_exact_troubleshooting"


def test_early_exact_troubleshooting_lookup_rejects_non_actionable_excerpt(monkeypatch):
    class FakeStore:
        def search_text(self, corpus_id, text, filters, *, limit=20):
            return [_result("Trigger signal error.", title="XG-X Troubleshooting", product_model="XG-X")]

    monkeypatch.setattr(retriever, "QdrantStore", FakeStore)
    assert retriever._early_exact_troubleshooting_results(
        "What should I check when a trigger signal error occurs?",
        ["manuals_vendor_keyence"],
        {},
        limit=10,
    ) == []

