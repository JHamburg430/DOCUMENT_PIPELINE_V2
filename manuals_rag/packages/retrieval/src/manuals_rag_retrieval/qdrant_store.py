from __future__ import annotations

import logging
import hashlib
import re
import time
from threading import Lock
from typing import Any

import httpx
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from qdrant_client.http.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    HasIdCondition,
    MatchAny,
    MatchText,
    MatchValue,
    Modifier,
    NamedSparseVector,
    NamedVector,
    PointStruct,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

try:
    from rank_bm25 import BM25Okapi
except ImportError:  # pragma: no cover - dependency fallback for existing worker images
    class BM25Okapi:  # type: ignore[no-redef]
        def __init__(self, corpus: list[list[str]], *, k1: float = 1.5, b: float = 0.75) -> None:
            import math

            self.corpus = corpus
            self.k1 = k1
            self.b = b
            self.avgdl = sum(len(document) for document in corpus) / max(len(corpus), 1)
            self.doc_freqs: list[dict[str, int]] = []
            document_counts: dict[str, int] = {}
            for document in corpus:
                frequencies: dict[str, int] = {}
                for token in document:
                    frequencies[token] = frequencies.get(token, 0) + 1
                self.doc_freqs.append(frequencies)
                for token in frequencies:
                    document_counts[token] = document_counts.get(token, 0) + 1
            corpus_size = len(corpus)
            self.idf = {
                token: math.log(1 + (corpus_size - count + 0.5) / (count + 0.5))
                for token, count in document_counts.items()
            }

        def get_scores(self, query_tokens: list[str]) -> list[float]:
            scores: list[float] = []
            for document, frequencies in zip(self.corpus, self.doc_freqs, strict=True):
                doc_len = len(document) or 1
                score = 0.0
                for token in query_tokens:
                    frequency = frequencies.get(token, 0)
                    if not frequency:
                        continue
                    denominator = frequency + self.k1 * (1 - self.b + self.b * doc_len / max(self.avgdl, 1e-9))
                    score += self.idf.get(token, 0.0) * frequency * (self.k1 + 1) / denominator
                scores.append(score)
            return scores

from manuals_rag_common.config import settings
from manuals_rag_schemas.documents import RetrievalChunk, SearchResult
from manuals_rag_retrieval.embeddings import build_sparse_vector, embed_dense, embed_query_dense, tokenize


COLLECTION_PREFIX = "manuals_"
logger = logging.getLogger(__name__)


def _bm25_query_enabled() -> bool:
    return bool(
        getattr(settings, "indexed_bm25_query_enabled", getattr(settings, "indexed_bm25_enabled", False))
    )


def _bm25_maintenance_enabled() -> bool:
    return bool(
        getattr(settings, "indexed_bm25_maintenance_enabled", getattr(settings, "indexed_bm25_enabled", False))
    )


def collection_name(corpus_id: str) -> str:
    return f"{COLLECTION_PREFIX}{corpus_id}"


def document_metadata_collection_name(corpus_id: str) -> str:
    return f"{COLLECTION_PREFIX}{corpus_id}_document_metadata"


def bm25_collection_name(corpus_id: str) -> str:
    return f"{COLLECTION_PREFIX}{corpus_id}_bm25"


class QdrantStore:
    def __init__(self, *, timeout: float | None = None) -> None:
        options = {"timeout": timeout if timeout is not None else settings.qdrant_query_timeout_seconds}
        if settings.qdrant_api_key:
            options["api_key"] = settings.qdrant_api_key
        try:
            self.client = QdrantClient(url=settings.qdrant_url, **options)
        except TypeError as exc:
            # Keep lightweight test doubles and older compatible clients usable
            # while retaining the timeout on supported Qdrant clients.
            if "timeout" not in str(exc):
                raise
            self.client = QdrantClient(url=settings.qdrant_url)
        self._dense_query_cache: dict[tuple[str, str], tuple[float, ...]] = {}
        self._dense_query_lock = Lock()
        # Dense retrieval is optional when sparse/lexical lanes are available.
        # Remember a request-local embedding outage so one failed endpoint does
        # not multiply latency across metadata, table, and chunk searches.
        self._dense_query_error: Exception | None = None

    def _dense_query_vector(self, query: str, *, instruction: str | None = None) -> list[float]:
        """Embed each query/instruction pair once per retrieval request.

        A retrieval pass reuses one store across metadata routing, broad search,
        table search, and document-balanced fallback lanes. Re-embedding the
        same query in every lane adds latency and can overload a local embedding
        server without changing the vector.
        """
        key = (query, instruction or "")
        if self._dense_query_error is not None:
            raise RuntimeError("dense query unavailable for this retrieval request") from self._dense_query_error
        cached = self._dense_query_cache.get(key)
        if cached is None:
            with self._dense_query_lock:
                if self._dense_query_error is not None:
                    raise RuntimeError("dense query unavailable for this retrieval request") from self._dense_query_error
                cached = self._dense_query_cache.get(key)
                if cached is None:
                    try:
                        vector = (
                            embed_query_dense(query, instruction=instruction)
                            if instruction
                            else embed_dense([query])[0]
                        )
                    except Exception as exc:
                        self._dense_query_error = exc
                        raise
                    cached = tuple(float(value) for value in vector)
                    self._dense_query_cache[key] = cached
        return list(cached)

    def ensure_collection(self, corpus_id: str, vector_size: int) -> bool:
        name = collection_name(corpus_id)
        if self.client.collection_exists(name):
            return False
        self.client.create_collection(
            collection_name=name,
            vectors_config={"dense": VectorParams(size=vector_size, distance=Distance.COSINE)},
            sparse_vectors_config={"sparse": SparseVectorParams()},
        )
        return True

    def ensure_document_metadata_collection(self, corpus_id: str, vector_size: int) -> None:
        name = document_metadata_collection_name(corpus_id)
        if self.client.collection_exists(name):
            return
        self.client.create_collection(
            collection_name=name,
            vectors_config={"dense": VectorParams(size=vector_size, distance=Distance.COSINE)},
            sparse_vectors_config={"sparse": SparseVectorParams()},
        )

    def ensure_bm25_collection(self, corpus_id: str) -> bool:
        name = bm25_collection_name(corpus_id)
        if self.client.collection_exists(name):
            return False
        self.client.create_collection(
            collection_name=name,
            vectors_config={},
            sparse_vectors_config={
                "bm25": SparseVectorParams(modifier=Modifier.IDF),
            },
        )
        return True

    @staticmethod
    def _chunk_payload(chunk: RetrievalChunk) -> dict[str, Any]:
        return {
            **chunk.metadata_json,
            "chunk_id": chunk.id,
            "logical_node_ids_json": chunk.logical_node_ids_json,
            "document_version_id": chunk.document_version_id,
            "source_document_id": chunk.source_document_id,
            "chunk_type": chunk.chunk_type.value,
            "chunk_level": chunk.chunk_level,
            "title": chunk.title,
            "page_from": chunk.page_from,
            "page_to": chunk.page_to,
            "section_path": chunk.metadata_json.get("section_path", []),
            "content": chunk.content,
            "content_for_rerank": chunk.content_for_rerank,
            "priority_score": chunk.priority_score,
            "is_active": chunk.is_active,
        }

    def upsert_chunks(self, corpus_id: str, chunks: list[RetrievalChunk]) -> bool:
        if not chunks:
            return False
        dense_vectors = embed_dense([chunk.content_for_dense for chunk in chunks])
        collection_created = self.ensure_collection(corpus_id, len(dense_vectors[0]))
        points: list[PointStruct] = []
        for chunk, dense in zip(chunks, dense_vectors, strict=True):
            indices, values = build_sparse_vector(chunk.content_for_sparse)
            points.append(
                PointStruct(
                    id=chunk.id,
                    vector={"dense": dense, "sparse": SparseVector(indices=indices, values=values)},
                    payload=self._chunk_payload(chunk),
                )
            )
        for index in range(0, len(points), 64):
            self.client.upsert(collection_name(corpus_id), points[index : index + 64])
        return collection_created

    def audit_document_chunks(
        self,
        corpus_id: str,
        chunks: list[RetrievalChunk],
        *,
        tenant_id: str,
        source_document_id: str,
        document_version_id: str,
        page_size: int = 512,
    ) -> dict[str, Any]:
        """Read-only exact parity check for an already-indexed document.

        This is deliberately a closed-world audit: every point in the
        collection is paged, and an existing-index continuation is allowed
        only when IDs and evidence-bearing payload fields match exactly.  It
        does not embed, upsert, delete, or emit chunk content.
        """
        if not 1 <= page_size <= 1000:
            raise ValueError("page_size must be between 1 and 1000")
        expected = {
            str(chunk.id): {
                "content_sha256": hashlib.sha256(chunk.content.encode("utf-8")).hexdigest(),
                "document_version_id": str(chunk.document_version_id),
                "source_document_id": str(chunk.source_document_id),
                "page_from": chunk.page_from,
                "page_to": chunk.page_to,
                "is_active": bool(chunk.is_active),
                "tenant_id": str(chunk.metadata_json.get("tenant_id") or ""),
                "corpus_id": str(chunk.metadata_json.get("corpus_id") or corpus_id),
            }
            for chunk in chunks
        }
        actual: dict[str, dict[str, Any]] = {}
        name = collection_name(corpus_id)
        if not self.client.collection_exists(name):
            return {
                "exact_match": False,
                "collection_exists": False,
                "missing_ids": sorted(expected),
                "extra_ids": [],
                "payload_mismatches": {},
                "total_points": 0,
            }
        offset: Any = None
        while True:
            points, offset = self.client.scroll(
                collection_name=name,
                limit=page_size,
                offset=offset,
                with_payload=[
                    "chunk_id", "document_version_id", "source_document_id", "page_from",
                    "page_to", "is_active", "tenant_id", "corpus_id", "content",
                ],
                with_vectors=False,
            )
            for point in points:
                payload = dict(point.payload or {})
                point_id = str(payload.get("chunk_id") or point.id)
                actual[point_id] = {
                    "content_sha256": hashlib.sha256(str(payload.get("content") or "").encode("utf-8")).hexdigest(),
                    "document_version_id": str(payload.get("document_version_id") or ""),
                    "source_document_id": str(payload.get("source_document_id") or ""),
                    "page_from": payload.get("page_from"),
                    "page_to": payload.get("page_to"),
                    "is_active": bool(payload.get("is_active")),
                    "tenant_id": str(payload.get("tenant_id") or ""),
                    "corpus_id": str(payload.get("corpus_id") or ""),
                }
            if offset is None:
                break
        missing_ids = sorted(set(expected) - set(actual))
        extra_ids = sorted(set(actual) - set(expected))
        payload_mismatches = {
            chunk_id: [field for field in expected[chunk_id] if expected[chunk_id][field] != actual[chunk_id][field]]
            for chunk_id in sorted(set(expected) & set(actual))
            if expected[chunk_id] != actual[chunk_id]
        }
        in_scope = sum(
            1 for row in actual.values()
            if row["tenant_id"] == tenant_id
            and row["source_document_id"] == source_document_id
            and row["document_version_id"] == document_version_id
            and row["corpus_id"] == corpus_id
        )
        return {
            "exact_match": not missing_ids and not extra_ids and not payload_mismatches,
            "collection_exists": True,
            "missing_ids": missing_ids,
            "extra_ids": extra_ids,
            "payload_mismatches": payload_mismatches,
            "total_points": len(actual),
            "in_scope_points": in_scope,
        }

    def refresh_document_chunk_payload(
        self,
        corpus_id: str,
        *,
        tenant_id: str | None = None,
        source_document_id: str,
        payload: dict[str, Any],
    ) -> None:
        """Update document-level payload fields without recomputing unchanged vectors."""
        must = [
                FieldCondition(
                    key="source_document_id",
                    match=MatchValue(value=source_document_id),
                )
            ]
        if tenant_id:
            must.append(FieldCondition(key="tenant_id", match=MatchValue(value=tenant_id)))
        selector = Filter(must=must)
        names = [collection_name(corpus_id)]
        if _bm25_maintenance_enabled():
            names.append(bm25_collection_name(corpus_id))
        for name in names:
            if not self.client.collection_exists(name):
                continue
            attempts = max(0, int(getattr(settings, "qdrant_payload_refresh_retries", 3)))
            backoff = max(0.0, float(getattr(settings, "qdrant_payload_refresh_backoff_seconds", 2.0)))
            for attempt in range(attempts + 1):
                try:
                    self.client.set_payload(
                        collection_name=name,
                        payload=payload,
                        points=selector,
                        wait=True,
                    )
                    break
                except (httpx.ReadTimeout, httpx.ConnectError, ResponseHandlingException) as error:
                    cause = (
                        error.__cause__ or (error.args[0] if error.args else None)
                        if isinstance(error, ResponseHandlingException)
                        else error
                    )
                    if not isinstance(cause, (httpx.ReadTimeout, httpx.ConnectError)):
                        raise
                    if attempt >= attempts:
                        logger.error(
                            "Qdrant payload refresh exhausted retries collection=%s attempts=%s",
                            name,
                            attempt + 1,
                        )
                        raise
                    delay = backoff * (2**attempt)
                    logger.warning(
                        "Qdrant payload refresh transient failure collection=%s attempt=%s/%s retry_in=%.1fs error=%s",
                        name,
                        attempt + 1,
                        attempts + 1,
                        delay,
                        error.__class__.__name__,
                    )
                    if delay:
                        time.sleep(delay)

    def upsert_bm25_chunks(self, corpus_id: str, chunks: list[RetrievalChunk]) -> bool:
        """Index true BM25 vectors in an isolated collection using Qdrant server inference."""
        if not chunks:
            return False
        collection_created = self.ensure_bm25_collection(corpus_id)
        name = bm25_collection_name(corpus_id)
        headers = {"api-key": settings.qdrant_api_key} if settings.qdrant_api_key else None
        with httpx.Client(base_url=settings.qdrant_url, timeout=120, headers=headers) as client:
            for index in range(0, len(chunks), 64):
                batch = chunks[index : index + 64]
                response = client.put(
                    f"/collections/{name}/points",
                    params={"wait": "true"},
                    json={
                        "points": [
                            {
                                "id": chunk.id,
                                "vector": {
                                    "bm25": {
                                        "text": chunk.content_for_sparse,
                                        "model": "qdrant/bm25",
                                    }
                                },
                                "payload": self._chunk_payload(chunk),
                            }
                            for chunk in batch
                        ]
                    },
                )
                response.raise_for_status()
        return collection_created

    def upsert_document_metadata(self, corpus_id: str, documents: list[dict[str, Any]]) -> None:
        if not documents:
            return
        texts = [self._document_metadata_text(document) for document in documents]
        dense_vectors = embed_dense(texts)
        self.ensure_document_metadata_collection(corpus_id, len(dense_vectors[0]))
        points: list[PointStruct] = []
        for document, text, dense in zip(documents, texts, dense_vectors, strict=True):
            source_document_id = str(document["source_document_id"])
            metadata_json = dict(document.get("metadata_json") or {})
            indices, values = build_sparse_vector(text)
            points.append(
                PointStruct(
                    id=source_document_id,
                    vector={"dense": dense, "sparse": SparseVector(indices=indices, values=values)},
                    payload={
                        **metadata_json,
                        "source_document_id": source_document_id,
                        "document_version_id": str(document.get("document_version_id") or ""),
                        "tenant_id": str(document.get("tenant_id") or ""),
                        "corpus_id": corpus_id,
                        "visibility_scope": str(document.get("visibility_scope") or "internal"),
                        "permissions_tags": list(document.get("permissions_tags") or []),
                        "title": str(document.get("title") or ""),
                        "source_filename": str(document.get("source_filename") or ""),
                        "manufacturer": str(document.get("manufacturer") or ""),
                        "product_family": str(document.get("product_family") or ""),
                        "product_model": str(document.get("product_model") or ""),
                        "document_kind": str(document.get("document_kind") or ""),
                        "metadata_text": text,
                        "is_active": bool(document.get("is_active", True)),
                    },
                )
            )
        for index in range(0, len(points), 64):
            self.client.upsert(document_metadata_collection_name(corpus_id), points[index : index + 64])

    def delete_document_metadata(
        self,
        corpus_id: str,
        *,
        source_document_id: str | None = None,
        document_version_id: str | None = None,
    ) -> None:
        name = document_metadata_collection_name(corpus_id)
        if not self.client.collection_exists(name):
            return
        must: list[Any] = []
        if source_document_id:
            must.append(FieldCondition(key="source_document_id", match=MatchValue(value=str(source_document_id))))
        if document_version_id:
            must.append(FieldCondition(key="document_version_id", match=MatchValue(value=str(document_version_id))))
        if not must:
            return
        self.client.delete(
            collection_name=name,
            points_selector=FilterSelector(filter=Filter(must=must)),
            wait=True,
        )

    def delete_document_chunks(
        self,
        corpus_id: str,
        *,
        tenant_id: str | None = None,
        source_document_id: str | None = None,
        document_version_id: str | None = None,
        chunk_ids: list[str] | None = None,
        exclude_chunk_ids: list[str] | None = None,
    ) -> None:
        if not self.client.collection_exists(collection_name(corpus_id)):
            return
        must: list[Any] = []
        if tenant_id:
            must.append(FieldCondition(key="tenant_id", match=MatchValue(value=tenant_id)))
        if chunk_ids:
            must.append(FieldCondition(key="chunk_id", match=MatchAny(any=chunk_ids)))
        if source_document_id:
            must.append(FieldCondition(key="source_document_id", match=MatchValue(value=str(source_document_id))))
        if document_version_id:
            must.append(FieldCondition(key="document_version_id", match=MatchValue(value=str(document_version_id))))
        if not must:
            return
        self.client.delete(
            collection_name=collection_name(corpus_id),
            points_selector=FilterSelector(filter=Filter(
                must=must,
                must_not=[HasIdCondition(has_id=exclude_chunk_ids)] if exclude_chunk_ids else None,
            )),
            wait=True,
        )

    def delete_bm25_document_chunks(
        self,
        corpus_id: str,
        *,
        tenant_id: str | None = None,
        source_document_id: str | None = None,
        document_version_id: str | None = None,
        exclude_chunk_ids: list[str] | None = None,
    ) -> None:
        name = bm25_collection_name(corpus_id)
        if not self.client.collection_exists(name):
            return
        must: list[Any] = []
        if tenant_id:
            must.append(FieldCondition(key="tenant_id", match=MatchValue(value=tenant_id)))
        if source_document_id:
            must.append(FieldCondition(key="source_document_id", match=MatchValue(value=str(source_document_id))))
        if document_version_id:
            must.append(FieldCondition(key="document_version_id", match=MatchValue(value=str(document_version_id))))
        if not must:
            return
        self.client.delete(
            collection_name=name,
            points_selector=FilterSelector(filter=Filter(
                must=must,
                must_not=[HasIdCondition(has_id=exclude_chunk_ids)] if exclude_chunk_ids else None,
            )),
            wait=True,
        )

    def _build_filter(self, filters: dict[str, Any]) -> dict[str, Any] | None:
        must = []
        for key, value in filters.items():
            if value in (None, "", [], {}):
                continue
            if key.startswith("_"):
                continue
            if isinstance(value, list):
                must.append({"key": key, "match": {"any": value}})
            else:
                must.append({"key": key, "match": {"value": value}})
        query_filter: dict[str, Any] = {"must": must} if must else {}
        if filters.get("_enforce_access_policy"):
            allowed_tags = [
                str(item) for item in filters.get("_allowed_permissions_tags", [])
                if str(item).strip()
            ]
            # Empty permissions_tags means tenant-internal access. Tagged
            # records require at least one principal-derived subject/role tag.
            access_should: list[dict[str, Any]] = [{"is_empty": {"key": "permissions_tags"}}]
            if allowed_tags:
                access_should.append({"key": "permissions_tags", "match": {"any": allowed_tags}})
            query_filter["should"] = access_should
        return query_filter or None

    def _query_vector(
        self,
        *,
        collection_name: str,
        vector_name: str,
        vector: list[float] | SparseVector,
        query_filter: dict[str, Any] | None,
        limit: int,
    ) -> list[Any]:
        """Query a named vector across supported qdrant-client versions."""
        attempts = 1 + max(0, int(getattr(settings, "qdrant_query_retries", 1)))
        for attempt in range(attempts):
            try:
                if hasattr(self.client, "query_points"):
                    response = self.client.query_points(
                        collection_name=collection_name,
                        query=vector,
                        using=vector_name,
                        query_filter=query_filter,
                        limit=limit,
                        with_payload=True,
                    )
                    return list(response.points)

                named_vector: NamedVector | NamedSparseVector
                if isinstance(vector, SparseVector):
                    named_vector = NamedSparseVector(name=vector_name, vector=vector)
                else:
                    named_vector = NamedVector(name=vector_name, vector=vector)
                return list(self.client.search(
                    collection_name=collection_name,
                    query_vector=named_vector,
                    query_filter=query_filter,
                    limit=limit,
                    with_payload=True,
                ))
            except ResponseHandlingException as exc:
                detail = str(exc).lower()
                if "timed out" not in detail and "timeout" not in detail:
                    raise
                if attempt + 1 >= attempts:
                    raise
                delay = float(getattr(settings, "qdrant_query_retry_backoff_seconds", 1.0))
                logger.warning(
                    "Transient Qdrant vector timeout collection=%s vector=%s attempt=%s/%s retry_in=%.1fs",
                    collection_name,
                    vector_name,
                    attempt + 1,
                    attempts,
                    delay,
                )
                if delay:
                    time.sleep(delay)
        raise RuntimeError("Qdrant vector query exhausted its retry budget")

    def search_dense(
        self,
        corpus_id: str,
        query: str,
        filters: dict[str, Any],
        limit: int = 40,
        *,
        query_instruction: str | None = None,
    ) -> list[SearchResult]:
        dense = self._dense_query_vector(query, instruction=query_instruction)
        name = collection_name(corpus_id)
        if hasattr(self.client, "collection_exists") and not self.client.collection_exists(name):
            return []
        query_filter = self._build_filter(filters)
        try:
            dense_hits = self._query_vector(
                collection_name=name,
                vector_name="dense",
                vector=dense,
                query_filter=query_filter,
                limit=limit,
            )
        except UnexpectedResponse as exc:
            if "Vector dimension error" in str(exc):
                try:
                    collection = self.client.get_collection(name)
                    configured = collection.config.params.vectors
                    expected_dim = configured.get("dense").size if isinstance(configured, dict) and configured.get("dense") else None
                except Exception:
                    expected_dim = None
                logger.warning(
                    "Dense search disabled for corpus_id=%s due to embedding dimension mismatch: query_dim=%s expected_dim=%s error=%s",
                    corpus_id,
                    len(dense),
                    expected_dim,
                    exc,
                )
                return []
            raise
        return self._hits_to_results(dense_hits)

    def search_document_metadata(self, corpus_id: str, query: str, filters: dict[str, Any], limit: int = 5) -> list[dict[str, Any]]:
        name = document_metadata_collection_name(corpus_id)
        if not self.client.collection_exists(name):
            return []
        dense = self._dense_query_vector(query)
        query_filter = self._build_filter(filters)
        try:
            dense_hits = self._query_vector(
                collection_name=name,
                vector_name="dense",
                vector=dense,
                query_filter=query_filter,
                limit=max(limit * 4, 20),
            )
        except UnexpectedResponse as exc:
            if "Vector dimension error" in str(exc):
                logger.warning("Document metadata dense search disabled for corpus_id=%s: %s", corpus_id, exc)
                dense_hits = []
            else:
                raise
        dense_results = [
            {
                "source_document_id": str((hit.payload or {}).get("source_document_id") or hit.id),
                "score": float(hit.score),
                "retrieval_stage": "metadata_dense",
                "payload": hit.payload or {},
            }
            for hit in dense_hits
        ]
        sparse_results = self._search_document_metadata_sparse(corpus_id, query, filters, limit=max(limit * 4, 20))
        return self._fuse_document_metadata_hits([dense_results, sparse_results], limit=limit)

    def search_document_metadata_exact_references(
        self,
        corpus_id: str,
        references: list[str],
        filters: dict[str, Any],
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Resolve explicit manual/document codes against title metadata.

        Vector metadata routing can omit a short, exact document code when a
        large family manual dominates the candidate pool.  This bounded scan
        only accepts references that occur contiguously in the title or source
        filename after punctuation normalization.
        """
        normalized_references = {
            re.sub(r"[^a-z0-9]+", "", str(reference).lower())
            for reference in references
            if str(reference).strip()
        }
        normalized_references.discard("")
        if not normalized_references:
            return []
        name = document_metadata_collection_name(corpus_id)
        if not self.client.collection_exists(name):
            return []
        query_filter = self._build_filter(filters)
        matches: list[dict[str, Any]] = []
        offset = None
        while True:
            batch, offset = self.client.scroll(
                collection_name=name,
                scroll_filter=query_filter,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in batch:
                payload = point.payload or {}
                candidate_references = {
                    re.sub(r"[^a-z0-9]+", "", match.group(0).lower())
                    for match in re.finditer(
                        r"\b[A-Z]{2,8}[_-]\d{4,10}(?!\d)",
                        f"{payload.get('title') or ''} {payload.get('source_filename') or ''}",
                        flags=re.IGNORECASE,
                    )
                }
                if normalized_references.isdisjoint(candidate_references):
                    continue
                matches.append(
                    {
                        "source_document_id": str(payload.get("source_document_id") or point.id),
                        "score": 2.0,
                        "retrieval_stage": "metadata_exact_reference",
                        "payload": payload,
                    }
                )
                if len(matches) >= limit:
                    return matches
            if offset is None or not batch:
                break
        return matches

    def search_sparse(self, corpus_id: str, query: str, filters: dict[str, Any], limit: int = 40) -> list[SearchResult]:
        if _bm25_query_enabled():
            bm25_results = self.search_bm25(corpus_id=corpus_id, query=query, filters=filters, limit=limit)
            if bm25_results:
                return bm25_results
        name = collection_name(corpus_id)
        if hasattr(self.client, "collection_exists") and not self.client.collection_exists(name):
            return []
        indices, values = build_sparse_vector(query)
        if not indices:
            return []
        query_filter = self._build_filter(filters)
        try:
            sparse_hits = self._query_vector(
                collection_name=name,
                vector_name="sparse",
                vector=SparseVector(indices=indices, values=values),
                query_filter=query_filter,
                limit=limit,
            )
        except Exception as exc:
            if "Search exceeded per-query timeout" in str(exc):
                raise
            logger.warning("Native sparse search failed for corpus_id=%s; falling back to local BM25 scroll: %s", corpus_id, exc)
            return self._search_sparse_bm25(corpus_id=corpus_id, query=query, filters=filters, limit=limit)
        return self._hits_to_results(sparse_hits)

    def search_bm25(self, corpus_id: str, query: str, filters: dict[str, Any], limit: int = 40) -> list[SearchResult]:
        """Query the isolated, genuine BM25 index; return empty when it is not built."""
        name = bm25_collection_name(corpus_id)
        # Test doubles and older Qdrant-compatible clients may not expose the
        # collection introspection method. In that case BM25 is unavailable,
        # so let the caller continue through the native sparse path.
        if not hasattr(self.client, "collection_exists") or not self.client.collection_exists(name):
            return []
        payload: dict[str, Any] = {
            "query": {"text": query, "model": "qdrant/bm25"},
            "using": "bm25",
            "limit": limit,
            "with_payload": True,
        }
        query_filter = self._build_filter(filters)
        if query_filter:
            payload["filter"] = query_filter
        headers = {"api-key": settings.qdrant_api_key} if settings.qdrant_api_key else None
        with httpx.Client(base_url=settings.qdrant_url, timeout=60, headers=headers) as client:
            response = client.post(f"/collections/{name}/points/query", json=payload)
            response.raise_for_status()
            points = response.json().get("result", {}).get("points", [])
        return [
            self._payload_to_result(
                chunk_id=str(point["id"]),
                payload=point.get("payload") or {},
                score=float(point.get("score") or 0.0),
            )
            for point in points
        ]

    def _search_sparse_bm25(self, corpus_id: str, query: str, filters: dict[str, Any], limit: int = 40) -> list[SearchResult]:
        points = self._scroll_points(corpus_id=corpus_id, filters=filters)
        if not points:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        corpus_tokens: list[list[str]] = []
        point_payloads: list[tuple[str, dict[str, Any]]] = []
        for point in points:
            payload = point.payload or {}
            text = self._bm25_document_text(payload)
            tokens = tokenize(text)
            if not tokens:
                continue
            point_payloads.append((str(point.id), payload))
            corpus_tokens.append(tokens)
        if not corpus_tokens:
            return []
        bm25 = BM25Okapi(corpus_tokens)
        scores = bm25.get_scores(query_tokens)
        ranked: list[tuple[str, dict[str, Any], float]] = []
        for (chunk_id, payload), score in zip(point_payloads, scores, strict=True):
            lexical_bonus = self._lexical_bonus(payload, set(query_tokens))
            combined_score = float(score) + lexical_bonus
            if combined_score <= 0:
                continue
            ranked.append((chunk_id, payload, combined_score))
        ranked.sort(key=lambda item: item[2], reverse=True)
        return [
            self._payload_to_result(chunk_id=chunk_id, payload=payload, score=score)
            for chunk_id, payload, score in ranked[:limit]
        ]

    def search(self, corpus_id: str, query: str, filters: dict[str, Any], limit: int = 12) -> list[SearchResult]:
        dense_results = self.search_dense(corpus_id=corpus_id, query=query, filters=filters, limit=limit * 4)
        sparse_results = self.search_sparse(corpus_id=corpus_id, query=query, filters=filters, limit=limit * 4)
        fused = self.fuse_rrf([dense_results, sparse_results], limit=limit)
        if not fused:
            points, _ = self.client.scroll(
                collection_name=collection_name(corpus_id),
                limit=256,
                with_payload=True,
            )
            query_terms = set(tokenize(query))
            records: dict[str, Any] = {}
            fallback_ranked: list[tuple[str, float]] = []
            for point in points:
                payload = point.payload or {}
                if not self._payload_matches(payload, filters):
                    continue
                lexical_score = self._lexical_bonus(payload, query_terms)
                if lexical_score <= 0:
                    continue
                fallback_ranked.append((str(point.id), lexical_score))
                records[str(point.id)] = payload
            return [
                SearchResult(
                    chunk_id=chunk_id,
                    score=score + float(records[chunk_id].get("priority_score", 0.0)) / 100.0,
                    title=records[chunk_id]["title"],
                    document_version_id=records[chunk_id]["document_version_id"],
                    source_document_id=records[chunk_id]["source_document_id"],
                    pages=list(range(records[chunk_id]["page_from"], records[chunk_id]["page_to"] + 1)),
                    section_path=records[chunk_id].get("section_path", []),
                    content=records[chunk_id]["content"],
                    metadata=records[chunk_id],
                )
                for chunk_id, score in sorted(fallback_ranked, key=lambda item: item[1], reverse=True)[:limit]
            ]
        return fused

    def _scroll_points(self, corpus_id: str, filters: dict[str, Any], batch_size: int = 256) -> list[Any]:
        name = collection_name(corpus_id)
        if hasattr(self.client, "collection_exists") and not self.client.collection_exists(name):
            return []
        query_filter = self._build_filter(filters)
        offset = None
        points: list[Any] = []
        while True:
            batch, offset = self.client.scroll(
                collection_name=name,
                scroll_filter=query_filter,
                limit=batch_size,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            points.extend(batch)
            if offset is None or not batch:
                break
        return points

    def _hits_to_results(self, hits: list[Any]) -> list[SearchResult]:
        results: list[SearchResult] = []
        for hit in hits:
            payload = hit.payload or {}
            results.append(self._payload_to_result(chunk_id=str(hit.id), payload=payload, score=float(hit.score)))
        return results

    def search_text(self, corpus_id: str, text: str, filters: dict[str, Any], *, limit: int = 20) -> list[SearchResult]:
        """Read-only exact text-match lookup used by bounded corrective retrieval."""
        name = collection_name(corpus_id)
        if not self.client.collection_exists(name):
            return []
        points, _ = self.client.scroll(
            collection_name=name,
            scroll_filter=Filter(must=[FieldCondition(key="content", match=MatchText(text=text))]),
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
        return [
            self._payload_to_result(chunk_id=str(point.id), payload=point.payload or {}, score=1.0)
            for point in points
            if self._payload_matches(point.payload or {}, filters)
        ]

    def _payload_to_result(self, *, chunk_id: str, payload: dict[str, Any], score: float) -> SearchResult:
        return SearchResult(
            chunk_id=chunk_id,
            score=score + float(payload.get("priority_score", 0.0)) / 100.0,
            title=payload["title"],
            document_version_id=payload["document_version_id"],
            source_document_id=payload["source_document_id"],
            pages=list(range(payload["page_from"], payload["page_to"] + 1)),
            section_path=payload.get("section_path", []),
            content=payload["content"],
            metadata=payload,
        )

    @staticmethod
    def fuse_rrf(result_sets: list[list[SearchResult]], *, limit: int, k: int = 60) -> list[SearchResult]:
        fused_scores: dict[str, float] = {}
        best_result: dict[str, SearchResult] = {}
        lane_ranks: dict[str, dict[str, int]] = {}
        for result_set in result_sets:
            for rank, result in enumerate(result_set, start=1):
                fused_scores[result.chunk_id] = fused_scores.get(result.chunk_id, 0.0) + 1.0 / (k + rank)
                lane = str(result.metadata.get("retrieval_stage") or f"lane_{len(lane_ranks)}")
                lane_ranks.setdefault(result.chunk_id, {}).setdefault(lane, rank)
                if result.chunk_id not in best_result or result.score > best_result[result.chunk_id].score:
                    best_result[result.chunk_id] = result
        ranked_ids = sorted(fused_scores, key=lambda chunk_id: fused_scores[chunk_id], reverse=True)[:limit]
        fused: list[SearchResult] = []
        for chunk_id in ranked_ids:
            result = best_result[chunk_id]
            metadata = dict(result.metadata)
            metadata["retrieval_lanes"] = sorted(lane_ranks.get(chunk_id, {}))
            metadata["retrieval_lane_ranks"] = dict(sorted(lane_ranks.get(chunk_id, {}).items()))
            metadata["retrieval_fusion"] = "rrf"
            metadata["retrieval_fusion_score"] = round(fused_scores[chunk_id], 12)
            fused.append(result.model_copy(update={"score": fused_scores[chunk_id], "metadata": metadata}))
        return fused

    def _search_document_metadata_sparse(self, corpus_id: str, query: str, filters: dict[str, Any], limit: int) -> list[dict[str, Any]]:
        name = document_metadata_collection_name(corpus_id)
        query_filter = self._build_filter(filters)
        points: list[Any] = []
        offset = None
        while True:
            batch, offset = self.client.scroll(
                collection_name=name,
                scroll_filter=query_filter,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            points.extend(batch)
            if offset is None or not batch:
                break
        query_tokens = tokenize(query)
        if not points or not query_tokens:
            return []
        corpus_tokens: list[list[str]] = []
        payloads: list[dict[str, Any]] = []
        for point in points:
            payload = point.payload or {}
            tokens = tokenize(str(payload.get("metadata_text") or ""))
            if not tokens:
                continue
            payloads.append(payload)
            corpus_tokens.append(tokens)
        if not corpus_tokens:
            return []
        bm25 = BM25Okapi(corpus_tokens)
        scores = bm25.get_scores(query_tokens)
        ranked = [
            {
                "source_document_id": str(payload.get("source_document_id") or ""),
                "score": float(score),
                "retrieval_stage": "metadata_sparse",
                "payload": payload,
            }
            for payload, score in zip(payloads, scores, strict=True)
            if float(score) > 0 and payload.get("source_document_id")
        ]
        return sorted(ranked, key=lambda item: item["score"], reverse=True)[:limit]

    @staticmethod
    def _fuse_document_metadata_hits(result_sets: list[list[dict[str, Any]]], *, limit: int, k: int = 60) -> list[dict[str, Any]]:
        fused_scores: dict[str, float] = {}
        best_result: dict[str, dict[str, Any]] = {}
        stages: dict[str, list[str]] = {}
        for result_set in result_sets:
            for rank, result in enumerate(result_set, start=1):
                document_id = str(result.get("source_document_id") or "")
                if not document_id:
                    continue
                fused_scores[document_id] = fused_scores.get(document_id, 0.0) + 1.0 / (k + rank)
                stages.setdefault(document_id, []).append(str(result.get("retrieval_stage") or "metadata"))
                if document_id not in best_result or float(result.get("score", 0.0)) > float(best_result[document_id].get("score", 0.0)):
                    best_result[document_id] = result
        ranked_ids = sorted(fused_scores, key=lambda document_id: fused_scores[document_id], reverse=True)[:limit]
        return [
            {
                **best_result[document_id],
                "score": fused_scores[document_id],
                "retrieval_stage": "+".join(dict.fromkeys(stages.get(document_id, []))),
            }
            for document_id in ranked_ids
        ]

    def _lexical_bonus(self, payload: dict[str, Any], query_terms: set[str]) -> float:
        if not query_terms:
            return 0.0
        content_terms = set(tokenize(str(payload.get("content", ""))))
        title_terms = set(tokenize(str(payload.get("title", ""))))
        section_terms = set(tokenize(" ".join(payload.get("section_path", []))))
        metadata_terms = set(
            tokenize(
                " ".join(
                    self._metadata_value_text(payload.get(key, ""))
                    for key in (
                        "product_model",
                        "product_models",
                        "manufacturer",
                        "document_kind",
                        "product_family",
                        "product_families",
                        "devices",
                        "part_numbers",
                        "normalized_identifier_aliases",
                        "routing_product_models",
                        "routing_part_numbers",
                        "routing_protocol_terms",
                        "firmware_applicability",
                        "software_applicability",
                        "settings",
                        "parameters",
                        "document_topics",
                        "chunk_type",
                    )
                )
            )
        )
        content_overlap = len(query_terms.intersection(content_terms))
        title_overlap = len(query_terms.intersection(title_terms))
        section_overlap = len(query_terms.intersection(section_terms))
        metadata_overlap = len(query_terms.intersection(metadata_terms))
        chunk_type = str(payload.get("chunk_type", ""))
        structured_bonus = 0.03 if chunk_type in {"warning_record", "procedure_record", "spec_record", "datasheet_record", "table_record"} else 0.0
        return (
            content_overlap * 0.035
            + title_overlap * 0.03
            + section_overlap * 0.025
            + metadata_overlap * 0.04
            + structured_bonus
        )

    def _bm25_document_text(self, payload: dict[str, Any]) -> str:
        title = str(payload.get("title", "")).strip()
        section_path = " ".join(str(part) for part in payload.get("section_path", []))
        content = str(payload.get("content", "")).strip()
        metadata_bits = [
            self._metadata_value_text(payload.get("product_model", "")).strip(),
            self._metadata_value_text(payload.get("product_models", "")).strip(),
            self._metadata_value_text(payload.get("product_family", "")).strip(),
            self._metadata_value_text(payload.get("product_families", "")).strip(),
            self._metadata_value_text(payload.get("devices", "")).strip(),
            self._metadata_value_text(payload.get("part_numbers", "")).strip(),
            self._metadata_value_text(payload.get("normalized_identifier_aliases", "")).strip(),
            self._metadata_value_text(payload.get("routing_product_models", "")).strip(),
            self._metadata_value_text(payload.get("routing_part_numbers", "")).strip(),
            self._metadata_value_text(payload.get("routing_protocol_terms", "")).strip(),
            self._metadata_value_text(payload.get("firmware_applicability", "")).strip(),
            self._metadata_value_text(payload.get("software_applicability", "")).strip(),
            self._metadata_value_text(payload.get("settings", "")).strip(),
            self._metadata_value_text(payload.get("parameters", "")).strip(),
            str(payload.get("manufacturer", "")).strip(),
            str(payload.get("document_kind", "")).strip(),
            self._metadata_value_text(payload.get("document_topics", "")).strip(),
            self._metadata_value_text(payload.get("document_protocol_terms", "")).strip(),
            str(payload.get("chunk_type", "")).strip(),
            " ".join(str(item) for item in payload.get("identifier_tokens", [])),
            " ".join(str(item) for item in payload.get("menu_labels", [])),
            " ".join(str(item) for item in payload.get("protocol_terms", [])),
        ]
        weighted_parts = [
            title,
            title,
            section_path,
            content,
            content,
            " ".join(bit for bit in metadata_bits if bit),
        ]
        return "\n".join(part for part in weighted_parts if part)

    def _document_metadata_text(self, document: dict[str, Any]) -> str:
        metadata_json = dict(document.get("metadata_json") or {})
        if int(metadata_json.get("metadata_schema_version") or 1) >= 2:
            metadata_json = {
                key: metadata_json.get(key)
                for key in (
                    "routing_product_models",
                    "routing_part_numbers",
                    "routing_protocol_terms",
                    "normalized_identifier_aliases",
                    "product_family",
                    "product_families",
                    "settings",
                    "parameters",
                    "menu_labels",
                    "document_topics",
                    "firmware_applicability",
                    "software_applicability",
                )
                if metadata_json.get(key) not in (None, "", [], {})
            }
        parts = [
            str(document.get("title") or ""),
            str(document.get("title") or ""),
            str(document.get("source_filename") or ""),
            str(document.get("manufacturer") or ""),
            str(document.get("product_family") or ""),
            str(document.get("product_model") or ""),
            str(document.get("document_kind") or ""),
            self._metadata_value_text(metadata_json),
        ]
        return "\n".join(part.strip() for part in parts if part and part.strip())

    def _payload_matches(self, payload: dict[str, Any], filters: dict[str, Any]) -> bool:
        if filters.get("_enforce_access_policy"):
            allowed_tags = {
                str(item) for item in filters.get("_allowed_permissions_tags", [])
                if str(item).strip()
            }
            payload_tags = {str(item) for item in (payload.get("permissions_tags") or [])}
            if payload_tags and payload_tags.isdisjoint(allowed_tags):
                return False
        for key, value in filters.items():
            if value in (None, "", [], {}):
                continue
            if key.startswith("_"):
                continue
            current = payload.get(key)
            if key == "product_model" and value in (payload.get("product_models") or []):
                continue
            if key == "product_family" and value in (payload.get("product_families") or []):
                continue
            if isinstance(value, list):
                if isinstance(current, list):
                    if not any(item in value for item in current):
                        return False
                elif current not in value:
                    return False
            elif isinstance(current, list):
                if value not in current:
                    return False
            elif current != value:
                return False
        return True

    @staticmethod
    def _metadata_value_text(value: Any) -> str:
        if isinstance(value, dict):
            return " ".join(
                f"{key} {QdrantStore._metadata_value_text(item)}"
                for key, item in value.items()
                if item not in (None, "", [], {})
            )
        if isinstance(value, list):
            return " ".join(QdrantStore._metadata_value_text(item) for item in value)
        return str(value)
