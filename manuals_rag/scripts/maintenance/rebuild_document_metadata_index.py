from __future__ import annotations

import argparse
from collections import defaultdict
from typing import Any

from manuals_rag_common.db import fetch_all
from manuals_rag_retrieval.document_metadata import enrich_document_metadata_with_chunk_signals
from manuals_rag_retrieval.qdrant_store import QdrantStore


ALLOWED_VISIBILITY_SCOPES = frozenset({"internal", "public"})
AUTHORITATIVE_ACCESS_FIELDS = (
    "tenant_id",
    "corpus_id",
    "visibility_scope",
    "permissions_tags",
)


class MetadataAccessContractError(ValueError):
    """PostgreSQL document ownership/access data is unsafe to publish."""


def _required_text(document: dict[str, Any], field_name: str) -> str:
    value = document.get(field_name)
    if not isinstance(value, str) or not value.strip():
        raise MetadataAccessContractError(
            f"source_document_id={document.get('source_document_id')!s} has missing/invalid {field_name}"
        )
    return value.strip()


def _required_identifier(document: dict[str, Any], field_name: str) -> str:
    value = document.get(field_name)
    normalized = "" if value is None else str(value).strip()
    if not normalized:
        raise MetadataAccessContractError(
            f"source_document_id={document.get('source_document_id')!s} has missing/invalid {field_name}"
        )
    return normalized


def _permissions_tags(document: dict[str, Any]) -> list[str]:
    raw = document.get("permissions_tags")
    if not isinstance(raw, list):
        raise MetadataAccessContractError(
            f"source_document_id={document.get('source_document_id')!s} has non-array permissions_tags"
        )
    tags: list[str] = []
    seen: set[str] = set()
    for value in raw:
        if not isinstance(value, str) or not value.strip():
            raise MetadataAccessContractError(
                f"source_document_id={document.get('source_document_id')!s} has invalid permissions_tags entry"
            )
        tag = value.strip()
        if tag not in seen:
            tags.append(tag)
            seen.add(tag)
    return tags


def _validate_authoritative_document(document: dict[str, Any]) -> dict[str, Any]:
    source_document_id = _required_identifier(document, "source_document_id")
    document_version_id = _required_identifier(document, "document_version_id")
    tenant_id = _required_text(document, "tenant_id")
    corpus_id = _required_text(document, "corpus_id")
    visibility_scope = _required_text(document, "visibility_scope").casefold()
    if visibility_scope not in ALLOWED_VISIBILITY_SCOPES:
        raise MetadataAccessContractError(
            f"source_document_id={source_document_id} has unsupported visibility_scope={visibility_scope!r}"
        )
    permissions_tags = _permissions_tags(document)
    metadata_json = document.get("metadata_json")
    if not isinstance(metadata_json, dict):
        raise MetadataAccessContractError(
            f"source_document_id={source_document_id} has non-object metadata_json"
        )
    authoritative = {
        "tenant_id": tenant_id,
        "corpus_id": corpus_id,
        "visibility_scope": visibility_scope,
        "permissions_tags": permissions_tags,
    }
    for field_name in AUTHORITATIVE_ACCESS_FIELDS:
        embedded = metadata_json.get(field_name)
        if embedded is None:
            continue
        expected = authoritative[field_name]
        if field_name == "permissions_tags":
            if not isinstance(embedded, list) or embedded != expected:
                raise MetadataAccessContractError(
                    f"source_document_id={source_document_id} metadata_json conflicts with authoritative permissions_tags"
                )
        elif not isinstance(embedded, str) or embedded.strip() != expected:
            raise MetadataAccessContractError(
                f"source_document_id={source_document_id} metadata_json conflicts with authoritative {field_name}"
            )
    return {
        **document,
        "source_document_id": source_document_id,
        "document_version_id": document_version_id,
        **authoritative,
        "metadata_json": metadata_json,
    }


def _corpus_owners(corpus_id: str | None = None) -> dict[str, str]:
    query = "select id as corpus_id, tenant_id from corpora"
    params: tuple[Any, ...] = ()
    if corpus_id:
        query += " where id = %s"
        params = (corpus_id,)
    query += " order by id, tenant_id"
    owners: dict[str, str] = {}
    for row in fetch_all(query, params):
        normalized = dict(row)
        owner_corpus_id = _required_text(normalized, "corpus_id")
        owner_tenant_id = _required_text(normalized, "tenant_id")
        prior_tenant = owners.setdefault(owner_corpus_id, owner_tenant_id)
        if prior_tenant != owner_tenant_id:
            raise MetadataAccessContractError(
                f"corpus_id={owner_corpus_id} resolves to multiple tenants; Qdrant collection ownership is ambiguous"
            )
    return owners


def _validate_cross_tenant_ambiguity(
    documents: list[dict[str, Any]],
    corpus_owners: dict[str, str] | None = None,
) -> None:
    document_owners: dict[str, tuple[str, str]] = {}
    observed_corpus_owners: dict[str, str] = {}
    for document in documents:
        document_id = str(document["source_document_id"])
        tenant_id = str(document["tenant_id"])
        corpus_id = str(document["corpus_id"])
        owner = (tenant_id, corpus_id)
        prior_owner = document_owners.setdefault(document_id, owner)
        if prior_owner != owner:
            raise MetadataAccessContractError(
                f"source_document_id={document_id} resolves to multiple tenant/corpus owners"
            )
        prior_tenant = observed_corpus_owners.setdefault(corpus_id, tenant_id)
        if prior_tenant != tenant_id:
            raise MetadataAccessContractError(
                f"corpus_id={corpus_id} resolves to multiple tenants; Qdrant collection ownership is ambiguous"
            )
        if corpus_owners is not None and corpus_owners.get(corpus_id) != tenant_id:
            raise MetadataAccessContractError(
                f"corpus_id={corpus_id} document tenant does not match authoritative corpus owner"
            )


def _metadata_documents(
    corpus_id: str | None = None,
    tenant_id: str | None = None,
) -> list[dict[str, Any]]:
    query = """
        select
            sd.id as source_document_id,
            sd.current_version_id as document_version_id,
            sd.tenant_id,
            sd.corpus_id,
            sd.visibility_scope,
            sd.permissions_tags,
            sd.title,
            sd.source_filename,
            sd.manufacturer,
            sd.product_family,
            sd.product_model,
            sd.document_kind,
            coalesce(dme.metadata_json, '{}'::jsonb) as metadata_json,
            true as is_active
        from source_documents sd
        left join document_metadata_extractions dme on dme.source_document_id = sd.id
        where sd.current_version_id is not null
    """
    params: tuple[Any, ...] = ()
    if corpus_id:
        query += " and sd.corpus_id = %s"
        params += (corpus_id,)
    if tenant_id:
        query += " and sd.tenant_id = %s"
        params += (tenant_id,)
    query += " order by sd.corpus_id, sd.updated_at desc, sd.id"
    documents = fetch_all(query, params)
    corpus_owners = _corpus_owners(corpus_id)
    validated_documents = [_validate_authoritative_document(document) for document in documents]
    _validate_cross_tenant_ambiguity(validated_documents, corpus_owners)
    chunk_rows_by_document: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if validated_documents:
        document_ids = [str(document["source_document_id"]) for document in validated_documents]
        placeholders = ",".join(["%s"] * len(document_ids))
        chunk_rows = fetch_all(
            f"""
            select source_document_id, metadata_json
            from retrieval_chunks
            where source_document_id in ({placeholders})
            """,
            tuple(document_ids),
        )
        for row in chunk_rows:
            chunk_rows_by_document[str(row["source_document_id"])].append(row)
    enriched = [
        enrich_document_metadata_with_chunk_signals(
            document,
            chunk_rows_by_document.get(str(document["source_document_id"]), []),
        )
        for document in validated_documents
    ]
    return enriched


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild Qdrant document metadata embeddings from Postgres metadata.")
    parser.add_argument("--corpus-id", help="Optional corpus id to rebuild.")
    parser.add_argument("--tenant-id", help="Optional tenant id to rebuild.")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    documents_by_corpus: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for document in _metadata_documents(args.corpus_id, args.tenant_id):
        documents_by_corpus[str(document["corpus_id"])].append(document)

    store = QdrantStore()
    total = 0
    for corpus_id, documents in documents_by_corpus.items():
        for index in range(0, len(documents), args.batch_size):
            batch = documents[index : index + args.batch_size]
            store.upsert_document_metadata(corpus_id, batch)
            total += len(batch)
        print(f"indexed {len(documents)} document metadata records for corpus {corpus_id}")
    print(f"indexed {total} document metadata records")


if __name__ == "__main__":
    main()
