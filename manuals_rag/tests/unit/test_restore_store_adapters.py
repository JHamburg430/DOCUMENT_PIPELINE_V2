from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.maintenance import restore_store_adapters as adapters


class _Qdrant:
    def __init__(self, result: object = True) -> None:
        self.result = result
        self.uploads: list[tuple[str, str, bool, object]] = []
        self.inspected: list[str] = []

    def upload_snapshot(
        self,
        collection_name: str,
        snapshot_path: str,
        *,
        wait: bool,
        priority: object,
    ) -> object:
        self.uploads.append((collection_name, snapshot_path, wait, priority))
        return self.result

    def get_collection(self, collection_name: str) -> object:
        self.inspected.append(collection_name)
        return {"status": "green"}


def test_qdrant_adapter_requires_enforced_auth_and_uploads_local_snapshot(tmp_path: Path) -> None:
    snapshot = tmp_path / "dense.snapshot"
    snapshot.write_bytes(b"qdrant-snapshot")
    client = _Qdrant()
    factory_calls: list[tuple[str, str]] = []
    probes: list[tuple[str, str | None]] = []

    adapter = adapters.AuthenticatedQdrantSnapshotAdapter(
        endpoint="http://127.0.0.1:26333",
        api_key="isolated-qdrant-key",
        client_factory=lambda endpoint, key: factory_calls.append((endpoint, key)) or client,
        auth_probe=lambda endpoint, key: probes.append((endpoint, key)) or (401 if key is None else 200),
    )
    result = adapter.restore({"collection": "manuals_restore"}, snapshot)

    assert result["authentication_enforced"] is True
    assert probes == [
        ("http://127.0.0.1:26333", None),
        ("http://127.0.0.1:26333", "isolated-qdrant-key"),
    ]
    assert factory_calls == [("http://127.0.0.1:26333", "isolated-qdrant-key")]
    assert client.uploads[0][:3] == ("manuals_restore", str(snapshot), True)
    assert client.inspected == ["manuals_restore"]


def test_qdrant_adapter_refuses_target_that_allows_unauthenticated_reads(tmp_path: Path) -> None:
    snapshot = tmp_path / "dense.snapshot"
    snapshot.write_bytes(b"qdrant-snapshot")
    factory_called = False

    def factory(endpoint: str, key: str) -> _Qdrant:
        nonlocal factory_called
        factory_called = True
        return _Qdrant()

    adapter = adapters.AuthenticatedQdrantSnapshotAdapter(
        endpoint="http://127.0.0.1:26333",
        api_key="isolated-qdrant-key",
        client_factory=factory,
        auth_probe=lambda endpoint, key: 200,
    )
    with pytest.raises(adapters.RestoreAdapterError, match="did not reject an unauthenticated"):
        adapter.restore({"collection": "manuals_restore"}, snapshot)
    assert factory_called is False


def test_qdrant_adapter_uses_http_recovery_when_client_helper_is_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    snapshot = tmp_path / "dense.snapshot"
    snapshot.write_bytes(b"qdrant-snapshot")

    class ClientWithoutUpload:
        def get_collection(self, collection_name: str) -> object:
            return {"status": "green"}

    called: list[tuple[str, Path]] = []
    adapter = adapters.AuthenticatedQdrantSnapshotAdapter(
        endpoint="http://127.0.0.1:26333",
        api_key="isolated-qdrant-key",
        client_factory=lambda endpoint, key: ClientWithoutUpload(),
        auth_probe=lambda endpoint, key: 401 if key is None else 200,
    )
    monkeypatch.setattr(adapter, "_restore_snapshot_http", lambda collection, path: called.append((collection, path)))

    result = adapter.restore({"collection": "manuals_restore"}, snapshot)

    assert result["adapter"] == "authenticated-qdrant-snapshot-recover-http"
    assert called == [("manuals_restore", snapshot)]


class _Response:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.offset = 0
        self.closed = False
        self.released = False

    def read(self, amount: int = -1) -> bytes:
        if amount < 0:
            amount = len(self.payload) - self.offset
        block = self.payload[self.offset : self.offset + amount]
        self.offset += len(block)
        return block

    def close(self) -> None:
        self.closed = True

    def release_conn(self) -> None:
        self.released = True


class _Minio:
    def __init__(self, *, existing: bool = False, corrupt_readback: bool = False) -> None:
        self.existing = existing
        self.corrupt_readback = corrupt_readback
        self.buckets: set[str] = set()
        self.objects: dict[tuple[str, str], bytes] = {}

    def list_buckets(self):
        if self.existing:
            return [SimpleNamespace(name="existing-bucket")]
        return [SimpleNamespace(name=name) for name in sorted(self.buckets)]

    def bucket_exists(self, bucket_name: str) -> bool:
        return self.existing or bucket_name in self.buckets

    def make_bucket(self, bucket_name: str) -> None:
        self.buckets.add(bucket_name)

    def fput_object(self, bucket_name: str, object_name: str, file_path: str) -> object:
        self.objects[(bucket_name, object_name)] = Path(file_path).read_bytes()
        return object()

    def list_objects(self, bucket_name: str, *, recursive: bool):
        assert recursive is True
        return [
            SimpleNamespace(object_name=key)
            for stored_bucket, key in self.objects
            if stored_bucket == bucket_name
        ]

    def get_object(self, bucket_name: str, object_name: str) -> _Response:
        payload = self.objects[(bucket_name, object_name)]
        if self.corrupt_readback:
            payload += b"corrupt"
        return _Response(payload)


def _minio_operation(key: str, content: bytes) -> dict[str, object]:
    return {
        "bucket": "manuals-originals",
        "objects": [
            {
                "key": key,
                "size_bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
            }
        ],
    }


def test_minio_adapter_uses_authenticated_sdk_and_verifies_remote_bytes(tmp_path: Path) -> None:
    key = "sha256/source.pdf"
    content = b"source-pdf"
    source = tmp_path / "source"
    path = source / key
    path.parent.mkdir(parents=True)
    path.write_bytes(content)
    client = _Minio()
    factory_calls: list[tuple[str, str, str, bool]] = []

    adapter = adapters.AuthenticatedMinioRestoreAdapter(
        endpoint="http://127.0.0.1:29000",
        access_key="restoreadmin",
        secret_key="isolated-secret",
        client_factory=lambda endpoint, access, secret, secure: (
            factory_calls.append((endpoint, access, secret, secure)) or client
        ),
    )
    adapter.preflight()
    result = adapter.restore(_minio_operation(key, content), source)

    assert factory_calls == [("127.0.0.1:29000", "restoreadmin", "isolated-secret", False)]
    assert result == {
        "adapter": "authenticated-minio-sdk",
        "bucket": "manuals-originals",
        "objects_verified": 1,
    }
    assert client.objects[("manuals-originals", key)] == content


def test_minio_adapter_refuses_existing_bucket_and_remote_corruption(tmp_path: Path) -> None:
    key = "sha256/source.pdf"
    content = b"source-pdf"
    source = tmp_path / "source"
    path = source / key
    path.parent.mkdir(parents=True)
    path.write_bytes(content)

    existing = adapters.AuthenticatedMinioRestoreAdapter(
        endpoint="http://127.0.0.1:29000",
        access_key="restoreadmin",
        secret_key="isolated-secret",
        client_factory=lambda endpoint, access, secret, secure: _Minio(existing=True),
    )
    with pytest.raises(adapters.RestoreAdapterError, match="pre-existing MinIO bucket"):
        existing.restore(_minio_operation(key, content), source)

    with pytest.raises(adapters.RestoreAdapterError, match="not empty before restore"):
        existing.preflight()

    corrupt = adapters.AuthenticatedMinioRestoreAdapter(
        endpoint="http://127.0.0.1:29000",
        access_key="restoreadmin",
        secret_key="isolated-secret",
        client_factory=lambda endpoint, access, secret, secure: _Minio(corrupt_readback=True),
    )
    with pytest.raises(adapters.RestoreAdapterError, match="remote read-back mismatch"):
        corrupt.restore(_minio_operation(key, content), source)


@pytest.mark.parametrize(
    ("constructor", "match"),
    [
        (
            lambda: adapters.AuthenticatedQdrantSnapshotAdapter(
                endpoint="http://127.0.0.1:26333", api_key=""
            ),
            "Qdrant API key is required",
        ),
        (
            lambda: adapters.AuthenticatedMinioRestoreAdapter(
                endpoint="http://restoreadmin:secret@127.0.0.1:29000",
                access_key="restoreadmin",
                secret_key="secret",
            ),
            "must not embed credentials",
        ),
    ],
)
def test_adapters_reject_missing_or_endpoint_embedded_credentials(constructor, match: str) -> None:
    with pytest.raises(adapters.RestoreAdapterError, match=match):
        constructor()
