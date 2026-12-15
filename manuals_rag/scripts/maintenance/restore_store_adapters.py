#!/usr/bin/env python3
"""Authenticated data-plane adapters for an isolated restore rehearsal.

These adapters are intentionally one-shot and fail closed.  They never infer
credentials, never accept credentials embedded in an endpoint, and refuse to
restore into a pre-existing MinIO bucket.  Qdrant snapshots are uploaded over
its authenticated snapshot API, so a host path never has to be made visible
inside the Qdrant container.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import urllib.error
import urllib.request
import uuid
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Protocol
from urllib.parse import urlsplit
from urllib.parse import quote


class RestoreAdapterError(RuntimeError):
    """A target-store adapter could not prove or complete a safe restore."""


class QdrantClientProtocol(Protocol):
    def upload_snapshot(
        self,
        collection_name: str,
        snapshot_path: str,
        *,
        wait: bool,
        priority: Any,
    ) -> Any: ...

    def get_collection(self, collection_name: str) -> Any: ...


class MinioObjectResponse(Protocol):
    def read(self, amount: int = -1) -> bytes: ...
    def close(self) -> None: ...
    def release_conn(self) -> None: ...


class MinioClientProtocol(Protocol):
    def list_buckets(self) -> Any: ...
    def bucket_exists(self, bucket_name: str) -> bool: ...
    def make_bucket(self, bucket_name: str) -> None: ...
    def fput_object(self, bucket_name: str, object_name: str, file_path: str) -> Any: ...
    def list_objects(self, bucket_name: str, *, recursive: bool) -> Any: ...
    def get_object(self, bucket_name: str, object_name: str) -> MinioObjectResponse: ...


AuthProbe = Callable[[str, str | None], int]
QdrantClientFactory = Callable[[str, str], QdrantClientProtocol]
MinioClientFactory = Callable[[str, str, str, bool], MinioClientProtocol]


def _require_secret(value: str | None, label: str) -> str:
    secret = str(value or "")
    if not secret or secret != secret.strip() or "\n" in secret or "\r" in secret:
        raise RestoreAdapterError(f"{label} is required and must not contain whitespace controls")
    return secret


def _validated_http_endpoint(endpoint: str, label: str) -> tuple[str, bool]:
    parsed = urlsplit(endpoint)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.port is None:
        raise RestoreAdapterError(f"{label} must be an explicit http(s) endpoint with a port")
    if parsed.username is not None or parsed.password is not None:
        raise RestoreAdapterError(f"{label} must not embed credentials")
    if parsed.query or parsed.fragment or parsed.path not in {"", "/"}:
        raise RestoreAdapterError(f"{label} must not contain a path, query, or fragment")
    hostname = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
    return f"{hostname}:{parsed.port}", parsed.scheme == "https"


def _default_auth_probe(endpoint: str, api_key: str | None) -> int:
    url = endpoint.rstrip("/") + "/collections"
    headers = {"api-key": api_key} if api_key is not None else {}
    request = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=10) as response:  # noqa: S310 - target is prevalidated.
            return int(response.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)
    except OSError as exc:
        raise RestoreAdapterError(f"Qdrant authentication probe failed: {exc}") from exc


def _default_qdrant_client_factory(endpoint: str, api_key: str) -> QdrantClientProtocol:
    try:
        from qdrant_client import QdrantClient
    except ImportError as exc:  # pragma: no cover - exercised in the deployed environment.
        raise RestoreAdapterError("qdrant-client is required for snapshot upload") from exc
    return QdrantClient(url=endpoint, api_key=api_key, timeout=600)


def _snapshot_priority() -> Any:
    try:
        from qdrant_client.http import models
    except ImportError:  # Tests use injected clients and do not require the dependency.
        return "snapshot"
    return models.SnapshotPriority.SNAPSHOT


class AuthenticatedQdrantSnapshotAdapter:
    """Upload and recover a local snapshot through Qdrant's snapshot API."""

    def __init__(
        self,
        *,
        endpoint: str,
        api_key: str,
        client_factory: QdrantClientFactory = _default_qdrant_client_factory,
        auth_probe: AuthProbe = _default_auth_probe,
    ) -> None:
        _validated_http_endpoint(endpoint, "Qdrant endpoint")
        self.endpoint = endpoint.rstrip("/")
        self.api_key = _require_secret(api_key, "Qdrant API key")
        self.client_factory = client_factory
        self.auth_probe = auth_probe

    def preflight(self) -> None:
        unauthenticated_status = self.auth_probe(self.endpoint, None)
        if unauthenticated_status not in {401, 403}:
            raise RestoreAdapterError(
                "Qdrant target did not reject an unauthenticated collections probe; "
                "authentication enforcement is required"
            )
        authenticated_status = self.auth_probe(self.endpoint, self.api_key)
        if not 200 <= authenticated_status < 300:
            raise RestoreAdapterError(
                f"Qdrant target rejected the configured API key (HTTP {authenticated_status})"
            )

    def restore(self, operation: dict[str, Any], snapshot_path: Path) -> dict[str, Any]:
        collection = str(operation.get("collection") or "")
        if not collection or "/" in collection or collection in {".", ".."}:
            raise RestoreAdapterError("Qdrant restore operation has an invalid collection name")
        if not snapshot_path.is_file():
            raise RestoreAdapterError(f"Qdrant snapshot is not a file: {snapshot_path}")
        self.preflight()

        client = self.client_factory(self.endpoint, self.api_key)
        try:
            upload_snapshot = getattr(client, "upload_snapshot", None)
            if callable(upload_snapshot):
                result = upload_snapshot(
                    collection,
                    str(snapshot_path),
                    wait=True,
                    priority=_snapshot_priority(),
                )
                if result is False or result is None:
                    raise RestoreAdapterError("Qdrant did not confirm snapshot recovery")
            else:
                self._restore_snapshot_http(collection, snapshot_path)
            client.get_collection(collection)
        except Exception as exc:
            raise RestoreAdapterError(f"Qdrant snapshot upload/recovery failed for {collection}: {exc}") from exc
        return {
            "adapter": "authenticated-qdrant-snapshot-upload" if callable(upload_snapshot) else "authenticated-qdrant-snapshot-recover-http",
            "collection": collection,
            "authentication_enforced": True,
        }

    def _restore_snapshot_http(self, collection: str, snapshot_path: Path) -> None:
        """Recover a local snapshot without relying on removed client helpers."""
        parsed = urlsplit(self.endpoint)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.port is None:
            raise RestoreAdapterError("Qdrant endpoint must be an explicit HTTP endpoint")
        connection_type = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
        connection = connection_type(parsed.hostname, parsed.port, timeout=600)
        boundary = f"----manuals-rag-{uuid.uuid4().hex}"
        prefix = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="snapshot"; filename="snapshot.bin"\r\n'
            "Content-Type: application/octet-stream\r\n\r\n"
        ).encode("ascii")
        suffix = f"\r\n--{boundary}--\r\n".encode("ascii")
        length = prefix.__len__() + snapshot_path.stat().st_size + suffix.__len__()
        path = f"/collections/{quote(collection, safe='')}/snapshots/recover?wait=true"
        try:
            connection.putrequest("PUT", path)
            connection.putheader("api-key", self.api_key)
            connection.putheader("Content-Type", f"multipart/form-data; boundary={boundary}")
            connection.putheader("Content-Length", str(length))
            connection.endheaders()
            connection.send(prefix)
            with snapshot_path.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    connection.send(block)
            connection.send(suffix)
            response = connection.getresponse()
            body = response.read(4096)
            if not 200 <= response.status < 300:
                try:
                    detail = json.loads(body.decode("utf-8", errors="replace"))
                except json.JSONDecodeError:
                    detail = response.reason
                raise RestoreAdapterError(f"Qdrant snapshot recovery returned HTTP {response.status}: {detail}")
        finally:
            connection.close()


def _default_minio_client_factory(
    endpoint: str,
    access_key: str,
    secret_key: str,
    secure: bool,
) -> MinioClientProtocol:
    try:
        from minio import Minio
    except ImportError as exc:  # pragma: no cover - exercised in the deployed environment.
        raise RestoreAdapterError("minio is required for object restore") from exc
    return Minio(endpoint, access_key=access_key, secret_key=secret_key, secure=secure)


def _file_sha256(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            size += len(block)
            digest.update(block)
    return size, digest.hexdigest()


class AuthenticatedMinioRestoreAdapter:
    """Restore a manifest-bound bucket and verify exact remote bytes."""

    def __init__(
        self,
        *,
        endpoint: str,
        access_key: str,
        secret_key: str,
        client_factory: MinioClientFactory = _default_minio_client_factory,
    ) -> None:
        sdk_endpoint, secure = _validated_http_endpoint(endpoint, "MinIO endpoint")
        self.endpoint = endpoint.rstrip("/")
        self.access_key = _require_secret(access_key, "MinIO access key")
        self.secret_key = _require_secret(secret_key, "MinIO secret key")
        self.client = client_factory(sdk_endpoint, self.access_key, self.secret_key, secure)

    def preflight(self) -> None:
        try:
            buckets = list(self.client.list_buckets())
        except Exception as exc:
            raise RestoreAdapterError(f"MinIO target rejected the configured credentials: {exc}") from exc
        if buckets:
            names = sorted(str(getattr(item, "name", "<unknown>")) for item in buckets)
            raise RestoreAdapterError(f"MinIO target is not empty before restore: {names}")

    @staticmethod
    def _source_path(source_root: Path, key: str) -> Path:
        pure = PurePosixPath(key)
        if pure.is_absolute() or not pure.parts or any(part in {"", ".", ".."} for part in pure.parts):
            raise RestoreAdapterError(f"unsafe MinIO object key: {key!r}")
        root = source_root.resolve()
        path = (root / pure).resolve()
        if root not in path.parents:
            raise RestoreAdapterError(f"MinIO object escapes its backup directory: {key!r}")
        return path

    @staticmethod
    def _remote_sha256(client: MinioClientProtocol, bucket: str, key: str) -> tuple[int, str]:
        response = client.get_object(bucket, key)
        digest = hashlib.sha256()
        size = 0
        try:
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                size += len(block)
                digest.update(block)
        finally:
            response.close()
            response.release_conn()
        return size, digest.hexdigest()

    def restore(self, operation: dict[str, Any], source_root: Path) -> dict[str, Any]:
        bucket = str(operation.get("bucket") or "")
        objects = operation.get("objects")
        if not bucket or "/" in bucket or not isinstance(objects, list) or not objects:
            raise RestoreAdapterError("MinIO restore operation has an invalid bucket inventory")
        if self.client.bucket_exists(bucket):
            raise RestoreAdapterError(f"refusing to restore into pre-existing MinIO bucket: {bucket}")

        expected: dict[str, tuple[int, str, Path]] = {}
        for item in objects:
            if not isinstance(item, dict):
                raise RestoreAdapterError("MinIO restore inventory entry is invalid")
            key = str(item.get("key") or "")
            if key in expected:
                raise RestoreAdapterError(f"duplicate MinIO restore object: {key}")
            path = self._source_path(source_root, key)
            if not path.is_file():
                raise RestoreAdapterError(f"MinIO backup object is not a file: {key}")
            observed_size, observed_sha = _file_sha256(path)
            expected_size = item.get("size_bytes")
            expected_sha = str(item.get("sha256") or "").lower()
            if observed_size != expected_size or observed_sha != expected_sha:
                raise RestoreAdapterError(f"MinIO backup object checksum mismatch: {key}")
            expected[key] = (observed_size, observed_sha, path)

        self.client.make_bucket(bucket)
        try:
            for key, (_size, _sha, path) in sorted(expected.items()):
                self.client.fput_object(bucket, key, str(path))
            actual_keys = {str(item.object_name) for item in self.client.list_objects(bucket, recursive=True)}
            if actual_keys != set(expected):
                raise RestoreAdapterError(
                    f"MinIO restored key inventory mismatch for {bucket}: "
                    f"expected {sorted(expected)}, got {sorted(actual_keys)}"
                )
            for key, (expected_size, expected_sha, _path) in sorted(expected.items()):
                observed_size, observed_sha = self._remote_sha256(self.client, bucket, key)
                if observed_size != expected_size or observed_sha != expected_sha:
                    raise RestoreAdapterError(f"MinIO remote read-back mismatch: {bucket}/{key}")
        except RestoreAdapterError:
            raise
        except Exception as exc:
            raise RestoreAdapterError(f"MinIO authenticated restore failed for {bucket}: {exc}") from exc
        return {
            "adapter": "authenticated-minio-sdk",
            "bucket": bucket,
            "objects_verified": len(expected),
        }
