from __future__ import annotations

from uuid import UUID

import pytest

import scripts.maintenance.rebuild_document_metadata_index as rebuild


def _document(**overrides: object) -> dict[str, object]:
    document: dict[str, object] = {
        "source_document_id": UUID("11111111-1111-1111-1111-111111111111"),
        "document_version_id": UUID("22222222-2222-2222-2222-222222222222"),
        "tenant_id": "tenant-a",
        "corpus_id": "manuals-a",
        "visibility_scope": "internal",
        "permissions_tags": ["role:maintainer", "group:plant-a"],
        "title": "Manual A",
        "source_filename": "manual-a.pdf",
        "manufacturer": "Vendor",
        "product_family": "Family",
        "product_model": "Model",
        "document_kind": "manual",
        "metadata_json": {
            "tenant_id": "tenant-a",
            "corpus_id": "manuals-a",
            "visibility_scope": "internal",
            "permissions_tags": ["role:maintainer", "group:plant-a"],
        },
        "is_active": True,
    }
    document.update(overrides)
    return document


def test_metadata_query_reads_and_preserves_authoritative_access_fields(monkeypatch) -> None:
    queries: list[tuple[str, tuple[object, ...]]] = []

    def fake_fetch_all(query: str, params: tuple[object, ...]) -> list[dict[str, object]]:
        queries.append((query, params))
        if "from source_documents" in query:
            return [_document()]
        if "from corpora" in query:
            return [{"corpus_id": "manuals-a", "tenant_id": "tenant-a"}]
        return []

    monkeypatch.setattr(rebuild, "fetch_all", fake_fetch_all)

    documents = rebuild._metadata_documents("manuals-a", "tenant-a")

    assert len(documents) == 1
    assert documents[0]["source_document_id"] == "11111111-1111-1111-1111-111111111111"
    assert documents[0]["document_version_id"] == "22222222-2222-2222-2222-222222222222"
    assert documents[0]["tenant_id"] == "tenant-a"
    assert documents[0]["corpus_id"] == "manuals-a"
    assert documents[0]["visibility_scope"] == "internal"
    assert documents[0]["permissions_tags"] == ["role:maintainer", "group:plant-a"]
    source_query, source_params = queries[0]
    assert "sd.tenant_id" in source_query
    assert "sd.visibility_scope" in source_query
    assert "sd.permissions_tags" in source_query
    assert "and sd.corpus_id = %s" in source_query
    assert "and sd.tenant_id = %s" in source_query
    assert source_params == ("manuals-a", "tenant-a")


@pytest.mark.parametrize(
    ("field_name", "invalid_value", "message"),
    [
        ("tenant_id", "", "tenant_id"),
        ("corpus_id", None, "corpus_id"),
        ("visibility_scope", "secret", "unsupported visibility_scope"),
        ("permissions_tags", "role:maintainer", "non-array permissions_tags"),
        ("permissions_tags", [""], "invalid permissions_tags entry"),
    ],
)
def test_authoritative_access_fields_fail_closed(
    field_name: str,
    invalid_value: object,
    message: str,
) -> None:
    with pytest.raises(rebuild.MetadataAccessContractError, match=message):
        rebuild._validate_authoritative_document(_document(**{field_name: invalid_value}))


def test_conflicting_embedded_access_metadata_is_rejected() -> None:
    document = _document(
        metadata_json={
            "tenant_id": "tenant-b",
            "corpus_id": "manuals-a",
            "visibility_scope": "internal",
            "permissions_tags": ["role:maintainer", "group:plant-a"],
        }
    )

    with pytest.raises(rebuild.MetadataAccessContractError, match="conflicts with authoritative tenant_id"):
        rebuild._validate_authoritative_document(document)


def test_same_collection_cannot_resolve_to_multiple_tenants() -> None:
    first = rebuild._validate_authoritative_document(_document())
    second = rebuild._validate_authoritative_document(
        _document(
            source_document_id=UUID("33333333-3333-3333-3333-333333333333"),
            tenant_id="tenant-b",
            metadata_json={
                "tenant_id": "tenant-b",
                "corpus_id": "manuals-a",
                "visibility_scope": "internal",
                "permissions_tags": ["role:maintainer", "group:plant-a"],
            },
        )
    )

    with pytest.raises(rebuild.MetadataAccessContractError, match="multiple tenants"):
        rebuild._validate_cross_tenant_ambiguity([first, second])


def test_authoritative_corpus_inventory_rejects_cross_tenant_name_ambiguity(monkeypatch) -> None:
    monkeypatch.setattr(
        rebuild,
        "fetch_all",
        lambda _query, _params: [
            {"corpus_id": "manuals-a", "tenant_id": "tenant-a"},
            {"corpus_id": "manuals-a", "tenant_id": "tenant-b"},
        ],
    )

    with pytest.raises(rebuild.MetadataAccessContractError, match="multiple tenants"):
        rebuild._corpus_owners("manuals-a")


def test_document_tenant_must_match_authoritative_corpus_owner() -> None:
    document = rebuild._validate_authoritative_document(_document())

    with pytest.raises(rebuild.MetadataAccessContractError, match="authoritative corpus owner"):
        rebuild._validate_cross_tenant_ambiguity(
            [document],
            {"manuals-a": "tenant-b"},
        )


def test_permissions_tags_are_trimmed_and_deduplicated_before_upsert() -> None:
    document = _document(
        permissions_tags=[" role:maintainer ", "role:maintainer", "group:plant-a"],
        metadata_json={},
    )

    validated = rebuild._validate_authoritative_document(document)

    assert validated["permissions_tags"] == ["role:maintainer", "group:plant-a"]
