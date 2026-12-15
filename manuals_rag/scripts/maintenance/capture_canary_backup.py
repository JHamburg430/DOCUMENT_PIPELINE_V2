#!/usr/bin/env python3
"""Capture one completed canary into a new, checksummed backup root.

The coordinator is deliberately fail closed.  It creates the destination with
``mkdir(exist_ok=False)``, requires workers and queues to be quiescent before
and after capture, holds an exported PostgreSQL snapshot while ``pg_dump`` and
the scoped inventory are produced, and writes ``backup-manifest.json`` only
after every store and provenance artifact validates.

Production adapters use argv-based subprocesses (never a shell) and injectable
clients.  Tests can replace every external adapter without Docker or network
access.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable, Protocol
from urllib.parse import quote, unquote, urlsplit, urlunsplit

try:
    from .canary_backup_manifest import (
        REQUIRED_POSTGRES_TABLES,
        ManifestValidationError,
        _safe_relative_path,
        _write_new_json,
        build_backup_manifest,
        canonical_json_bytes,
        validate_backup_manifest,
        validate_scope,
    )
except ImportError:  # Direct execution from scripts/maintenance.
    from canary_backup_manifest import (  # type: ignore[no-redef]
        REQUIRED_POSTGRES_TABLES,
        ManifestValidationError,
        _safe_relative_path,
        _write_new_json,
        build_backup_manifest,
        canonical_json_bytes,
        validate_backup_manifest,
        validate_scope,
    )


FAILURE_SCHEMA = "manuals_rag_canary_backup_capture_failure_v1"
COMPLETION_SCHEMA = "manuals_rag_canary_backup_capture_complete_v1"
ACTIVE_WORKER_SERVICES = ("worker-ingest", "worker-embed", "worker-reindex")
DATA_STORE_SERVICES = ("postgres", "redis", "minio", "qdrant")
APP_SERVICES = ("api", "ui")
RUNTIME_PROVENANCE_SERVICES = (*APP_SERVICES, *ACTIVE_WORKER_SERVICES, *DATA_STORE_SERVICES)
QUEUE_NAMES = ("ingest_jobs", "embed_jobs", "reindex_jobs")
SOURCE_TREE_EXCLUDED_PARTS = frozenset(
    {
        ".git",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "__pycache__",
        "dist",
        "node_modules",
        "test_reports",
        "tmp_eval_docs_small",
    }
)


class CaptureError(RuntimeError):
    """Capture cannot safely produce a complete backup manifest."""


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str = ""
    stderr: str = ""


class CommandRunner(Protocol):
    def __call__(self, argv: list[str], *, env: dict[str, str] | None = None) -> CommandResult: ...


class DatabaseSnapshot(Protocol):
    def begin(self) -> str: ...
    def scope_inventory(self, scope: dict[str, str]) -> dict[str, Any]: ...
    def active_counts(self) -> dict[str, int]: ...
    def finish(self, *, success: bool) -> None: ...


class QueueClient(Protocol):
    def depth(self, queue_name: str) -> int: ...


class WorkerClient(Protocol):
    def running_workers(self) -> list[str]: ...


class QdrantClient(Protocol):
    def capture_collection(
        self,
        *,
        name: str,
        scope: dict[str, str],
        snapshot_path: Path,
    ) -> dict[str, Any]: ...


class ObjectClient(Protocol):
    def download(self, bucket: str, key: str, destination: Path) -> dict[str, Any]: ...


class RuntimeClient(Protocol):
    def capture(self, *, destination: Path, source_root: Path) -> dict[str, Any]: ...


@dataclass(frozen=True)
class CaptureAdapters:
    database: DatabaseSnapshot
    queues: QueueClient
    workers: WorkerClient
    qdrant: QdrantClient
    objects: ObjectClient
    runtime: RuntimeClient
    dump_runner: CommandRunner


def subprocess_runner(argv: list[str], *, env: dict[str, str] | None = None) -> CommandResult:
    completed = subprocess.run(
        argv,
        check=False,
        capture_output=True,
        text=True,
        shell=False,
        env=env,
    )
    return CommandResult(completed.returncode, completed.stdout, completed.stderr)


def _pg_dump_connection(dsn: str) -> tuple[str, dict[str, str] | None]:
    """Keep PostgreSQL credentials out of process argv when a URL DSN is used."""
    parsed = urlsplit(dsn)
    if parsed.scheme not in {"postgres", "postgresql"} or not parsed.hostname:
        return dsn, None
    hostname = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
    netloc = f"{hostname}:{parsed.port}" if parsed.port is not None else hostname
    safe_dsn = urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, ""))
    env = os.environ.copy()
    if parsed.username is not None:
        env["PGUSER"] = unquote(parsed.username)
    if parsed.password is not None:
        env["PGPASSWORD"] = unquote(parsed.password)
    return safe_dsn, env


def _utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _artifact(root: Path, path: Path) -> dict[str, Any]:
    resolved_root = root.resolve()
    resolved = path.resolve()
    if resolved_root not in resolved.parents:
        raise CaptureError(f"artifact escapes backup root: {path}")
    if not path.is_file():
        raise CaptureError(f"capture artifact was not created: {path}")
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            size += len(block)
            digest.update(block)
    if size == 0:
        raise CaptureError(f"capture artifact is empty: {path}")
    return {
        "path": path.relative_to(root).as_posix(),
        "size_bytes": size,
        "sha256": digest.hexdigest(),
    }


def _write_new_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(content)


def _write_new_json_artifact(root: Path, relative: str, payload: Any) -> dict[str, Any]:
    path = root / _safe_relative_path(relative, "artifact path")
    _write_new_bytes(path, json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False).encode() + b"\n")
    return _artifact(root, path)


def deterministic_source_tree_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*"), key=lambda item: item.relative_to(root).as_posix()):
        relative = path.relative_to(root)
        if any(part in SOURCE_TREE_EXCLUDED_PARTS for part in relative.parts):
            continue
        if not path.is_file() or path.is_symlink() or path.suffix == ".pyc":
            continue
        digest.update(relative.as_posix().encode())
        digest.update(b"\0")
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        digest.update(b"\0")
    return digest.hexdigest()


def _validate_identity(inventory: dict[str, Any], scope: dict[str, str]) -> None:
    identity = inventory.get("identity")
    if not isinstance(identity, dict):
        raise CaptureError("PostgreSQL inventory is missing identity")
    observed = {key: str(identity.get(key) or "") for key in scope}
    if observed != scope:
        raise CaptureError(f"PostgreSQL canary identity mismatch: expected {scope}, got {observed}")
    if identity.get("run_status") != "completed":
        raise CaptureError("canary ingestion run is not completed")
    if str(identity.get("current_version_id") or "") != scope["version_id"]:
        raise CaptureError("canary version is not the document's current version")
    source_sha256 = str(identity.get("source_sha256") or "").lower()
    source_size = identity.get("source_size_bytes")
    if len(source_sha256) != 64 or any(char not in "0123456789abcdef" for char in source_sha256):
        raise CaptureError("PostgreSQL canary identity is missing the source SHA-256")
    if isinstance(source_size, bool) or not isinstance(source_size, int) or source_size <= 0:
        raise CaptureError("PostgreSQL canary identity is missing the source byte size")
    tables = inventory.get("tables")
    if not isinstance(tables, dict):
        raise CaptureError("PostgreSQL inventory is missing table inventories")
    missing = sorted(set(REQUIRED_POSTGRES_TABLES) - set(tables))
    if missing:
        raise CaptureError(f"PostgreSQL inventory is missing tables: {', '.join(missing)}")
    for table in REQUIRED_POSTGRES_TABLES:
        rows = tables[table]
        if not isinstance(rows, list):
            raise CaptureError(f"PostgreSQL inventory table {table} is not an array")
    for required_singleton in ("source_documents", "document_versions", "ingestion_runs"):
        if len(tables[required_singleton]) != 1:
            raise CaptureError(f"PostgreSQL inventory requires exactly one {required_singleton} row")
    if len(tables["document_metadata_extractions"]) != 1:
        raise CaptureError("PostgreSQL inventory requires exactly one document metadata extraction")
    for required_nonempty in ("ingestion_run_steps", "logical_nodes", "retrieval_chunks"):
        if not tables[required_nonempty]:
            raise CaptureError(f"PostgreSQL inventory requires non-empty {required_nonempty}")


def _quiescence(adapters: CaptureAdapters) -> dict[str, Any]:
    running = sorted(set(adapters.workers.running_workers()))
    unexpected = sorted(set(running) & set(ACTIVE_WORKER_SERVICES))
    if unexpected:
        raise CaptureError(f"workers are not quiesced: {', '.join(unexpected)}")
    counts = adapters.database.active_counts()
    expected_counts = ("active_ingest_jobs", "active_embed_jobs", "active_reindex_jobs")
    normalized_counts: dict[str, int] = {}
    for key in expected_counts:
        value = counts.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise CaptureError(f"invalid active-job count for {key}")
        if value:
            raise CaptureError(f"{key} must be zero, got {value}")
        normalized_counts[key] = value
    depths: dict[str, int] = {}
    for name in QUEUE_NAMES:
        value = adapters.queues.depth(name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise CaptureError(f"invalid queue depth for {name}")
        if value:
            raise CaptureError(f"{name} queue depth must be zero, got {value}")
        depths[name] = value
    return {
        **normalized_counts,
        "ingest_queue_depth": depths["ingest_jobs"],
        "embed_queue_depth": depths["embed_jobs"],
        "reindex_queue_depth": depths["reindex_jobs"],
        "workers_quiesced": True,
    }


def _iter_s3_uris(value: Any) -> Iterable[str]:
    if isinstance(value, str) and value.startswith("s3://"):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _iter_s3_uris(item)
    elif isinstance(value, list):
        for item in value:
            yield from _iter_s3_uris(item)


def _parse_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlsplit(uri)
    key = parsed.path.lstrip("/")
    if parsed.scheme != "s3" or not parsed.netloc or not key:
        raise CaptureError(f"invalid referenced object URI: {uri!r}")
    return parsed.netloc, _safe_relative_path(key, "MinIO object key")


def _capture_minio(
    *,
    root: Path,
    inventory: dict[str, Any],
    client: ObjectClient,
    source_bucket: str,
    artifact_bucket: str,
) -> dict[str, Any]:
    roles = {source_bucket: "source", artifact_bucket: "artifact"}
    pending = list(dict.fromkeys(_iter_s3_uris(inventory)))
    captured: dict[tuple[str, str], dict[str, Any]] = {}
    while pending:
        uri = pending.pop(0)
        bucket, key = _parse_s3_uri(uri)
        role = roles.get(bucket)
        if role is None:
            raise CaptureError(f"referenced object uses an unapproved bucket: {bucket}")
        identity = (role, key)
        if identity in captured:
            continue
        destination = root / "minio" / role / PurePosixPath(key)
        result = client.download(bucket, key, destination)
        artifact = _artifact(root, destination)
        reported_size = result.get("size_bytes")
        reported_sha = str(result.get("sha256") or "").lower()
        if reported_size != artifact["size_bytes"] or reported_sha != artifact["sha256"]:
            raise CaptureError(f"MinIO download verification failed for {bucket}/{key}")
        captured[identity] = {"key": key, "size_bytes": artifact["size_bytes"], "sha256": artifact["sha256"]}
        if role == "artifact" and destination.suffix.lower() == ".json":
            try:
                nested = json.loads(destination.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise CaptureError(f"referenced JSON artifact is invalid: {bucket}/{key}") from exc
            pending.extend(item for item in _iter_s3_uris(nested) if item not in pending)
    by_role = {role: [] for role in ("source", "artifact")}
    references: list[dict[str, Any]] = []
    for (role, key), item in sorted(captured.items()):
        by_role[role].append(item)
        references.append({"role": role, "key": key, "sha256": item["sha256"]})
    if not by_role["source"] or not by_role["artifact"]:
        raise CaptureError("canary must reference at least one source and one artifact object")
    source_uri = str((inventory.get("identity") or {}).get("storage_uri") or "")
    source_identity = _parse_s3_uri(source_uri)
    source_object = captured.get(("source", source_identity[1]))
    expected_source_sha = str((inventory.get("identity") or {}).get("source_sha256") or "").lower()
    expected_source_size = (inventory.get("identity") or {}).get("source_size_bytes")
    if (
        source_identity[0] != source_bucket
        or source_object is None
        or source_object["sha256"] != expected_source_sha
        or source_object["size_bytes"] != expected_source_size
    ):
        raise CaptureError("captured source object does not match its PostgreSQL size/SHA-256 identity")
    return {
        "buckets": [
            {"role": "source", "name": source_bucket, "objects": by_role["source"]},
            {"role": "artifact", "name": artifact_bucket, "objects": by_role["artifact"]},
        ],
        "references": references,
    }


def capture_backup(
    *,
    scope: dict[str, str],
    backup_root: Path,
    source_root: Path,
    postgres_dsn: str,
    adapters: CaptureAdapters,
    source_bucket: str = "manuals-originals",
    artifact_bucket: str = "manuals-artifacts",
    bm25_enabled: bool,
    now: Callable[[], str] = _utc_now,
) -> dict[str, Any]:
    scope = validate_scope(scope)
    root = backup_root.resolve()
    source = source_root.resolve()
    if root == source or source in root.parents:
        raise CaptureError("backup root must be outside the source tree")
    root.mkdir(parents=True, exist_ok=False, mode=0o700)
    captured_at = now()
    snapshot_open = False
    try:
        initial_gate = _quiescence(adapters)
        snapshot_id = adapters.database.begin()
        snapshot_open = True
        if not snapshot_id or any(char.isspace() for char in snapshot_id):
            raise CaptureError("database returned an invalid exported snapshot identity")
        inventory = adapters.database.scope_inventory(scope)
        _validate_identity(inventory, scope)
        postgres_inventory = _write_new_json_artifact(root, "postgres/inventory.json", inventory)
        dump_path = root / "postgres/postgres.dump"
        dump_path.parent.mkdir(parents=True, exist_ok=True)
        dump_dsn, dump_env = _pg_dump_connection(postgres_dsn)
        dump_result = adapters.dump_runner(
            [
                "pg_dump",
                "--format=custom",
                "--snapshot",
                snapshot_id,
                "--file",
                str(dump_path),
                "--dbname",
                dump_dsn,
            ],
            env=dump_env,
        )
        if dump_result.returncode != 0:
            raise CaptureError(f"pg_dump failed with exit {dump_result.returncode}: {dump_result.stderr.strip()}")
        postgres_dump = _artifact(root, dump_path)
        restore_check = adapters.dump_runner(["pg_restore", "--list", str(dump_path)])
        if restore_check.returncode != 0:
            raise CaptureError(
                f"pg_restore could not read the custom dump (exit {restore_check.returncode}): "
                f"{restore_check.stderr.strip()}"
            )

        corpus = scope["corpus_id"]
        qdrant_specs = [
            ("dense", f"manuals_{corpus}"),
            ("document_metadata", f"manuals_{corpus}_document_metadata"),
        ]
        if bm25_enabled:
            qdrant_specs.append(("bm25", f"manuals_{corpus}_bm25"))
        qdrant_entries: list[dict[str, Any]] = []
        for role, name in qdrant_specs:
            snapshot_path = root / "qdrant" / f"{role}.snapshot"
            qdrant_inventory = adapters.qdrant.capture_collection(
                name=name,
                scope=scope,
                snapshot_path=snapshot_path,
            )
            if qdrant_inventory.get("name") != name:
                raise CaptureError(f"Qdrant inventory identity mismatch for {role}")
            vectors = qdrant_inventory.get("vector_configuration")
            if not isinstance(vectors, dict):
                raise CaptureError(f"Qdrant {role} inventory is missing vector configuration")
            dense_names = vectors.get("dense")
            sparse_names = vectors.get("sparse")
            if role in {"dense", "document_metadata"} and (
                not isinstance(dense_names, list)
                or "dense" not in dense_names
                or not isinstance(sparse_names, list)
                or "sparse" not in sparse_names
            ):
                raise CaptureError(f"Qdrant {role} does not expose the required native dense/sparse vectors")
            if role == "bm25" and (not isinstance(sparse_names, list) or "bm25" not in sparse_names):
                raise CaptureError("Qdrant BM25 collection does not expose the required bm25 sparse vector")
            scoped = qdrant_inventory.get("scoped_points")
            if not isinstance(scoped, list) or not scoped:
                raise CaptureError(f"Qdrant {role} has no points for the canary identity")
            point_ids = [str(point.get("id") or "") for point in scoped if isinstance(point, dict)]
            if (
                len(point_ids) != len(scoped)
                or any(not item for item in point_ids)
                or len(set(point_ids)) != len(point_ids)
            ):
                raise CaptureError(f"Qdrant {role} scoped inventory has missing or duplicate point IDs")
            required_point_vectors = {"bm25"} if role == "bm25" else {"dense", "sparse"}
            for point in scoped:
                point_vectors = point.get("vector_names")
                if not isinstance(point_vectors, list) or not required_point_vectors.issubset(point_vectors):
                    raise CaptureError(f"Qdrant {role} point {point.get('id')} is missing required vectors")
            point_count = qdrant_inventory.get("point_count")
            if isinstance(point_count, bool) or not isinstance(point_count, int) or point_count < len(scoped):
                raise CaptureError(f"Qdrant {role} returned an invalid collection point count")
            inventory_artifact = _write_new_json_artifact(
                root, f"qdrant/{role}-inventory.json", qdrant_inventory
            )
            qdrant_entries.append(
                {
                    "role": role,
                    "name": name,
                    "exists": True,
                    "point_count": point_count,
                    "snapshot": _artifact(root, snapshot_path),
                    "inventory": inventory_artifact,
                }
            )

        postgres_chunk_count = len(inventory["tables"]["retrieval_chunks"])
        for entry in qdrant_entries:
            inventory_path = root / entry["inventory"]["path"]
            collection_inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
            expected_scoped = 1 if entry["role"] == "document_metadata" else postgres_chunk_count
            if len(collection_inventory["scoped_points"]) != expected_scoped:
                raise CaptureError(
                    f"Qdrant {entry['role']} scoped point count does not match PostgreSQL "
                    f"(expected {expected_scoped})"
                )

        minio = _capture_minio(
            root=root,
            inventory=inventory,
            client=adapters.objects,
            source_bucket=source_bucket,
            artifact_bucket=artifact_bucket,
        )
        runtime = adapters.runtime.capture(destination=root / "runtime/compose-config.yaml", source_root=source)
        runtime["compose_config"] = _artifact(root, root / "runtime/compose-config.yaml")

        adapters.database.finish(success=True)
        snapshot_open = False
        final_gate = _quiescence(adapters)
        live_inventory = adapters.database.scope_inventory(scope)
        _validate_identity(live_inventory, scope)
        if hashlib.sha256(canonical_json_bytes(live_inventory)).hexdigest() != hashlib.sha256(
            canonical_json_bytes(inventory)
        ).hexdigest():
            raise CaptureError("canary PostgreSQL inventory changed during cross-store capture")
        if initial_gate != final_gate:
            raise CaptureError("quiescence evidence changed during capture")

        row_counts = {table: len(inventory["tables"][table]) for table in REQUIRED_POSTGRES_TABLES}
        spec = {
            "scope": scope,
            "gates": {
                "canary_status": "completed",
                "run_document_version_verified": True,
                **final_gate,
                "captured_at": captured_at,
            },
            "stores": {
                "postgres": {
                    "database": str(inventory.get("database") or ""),
                    "dump_format": "custom",
                    "dump": postgres_dump,
                    "inventory": postgres_inventory,
                    "row_counts": row_counts,
                },
                "qdrant": {"bm25_enabled": bm25_enabled, "collections": qdrant_entries},
                "minio": minio,
                "redis": {"included": False, "restore": False},
            },
            "runtime": runtime,
        }
        manifest = build_backup_manifest(spec)
        validate_backup_manifest(manifest)
        _write_new_json(root / "backup-manifest.json", manifest)
        manifest_artifact = _artifact(root, root / "backup-manifest.json")
        completion = {
            "schema": COMPLETION_SCHEMA,
            "completed_at": now(),
            "manifest_sha256": manifest["manifest_sha256"],
            "manifest_file_sha256": manifest_artifact["sha256"],
            "status": "complete",
        }
        _write_new_json(root / "capture-complete.json", completion)
        return manifest
    except BaseException as exc:
        if snapshot_open:
            try:
                adapters.database.finish(success=False)
            except Exception:
                pass
        failure = {
            "schema": FAILURE_SCHEMA,
            "failed_at": now(),
            "status": "incomplete",
            "manifest_written": (root / "backup-manifest.json").is_file(),
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        try:
            _write_new_json(root / "capture-failure.json", failure)
        except Exception:
            pass
        raise


class PsycopgSnapshot:
    """Repeatable-read inventory session whose exported snapshot feeds pg_dump."""

    def __init__(self, dsn: str) -> None:
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError as exc:  # pragma: no cover - environment integration
            raise CaptureError("psycopg is required for production capture") from exc
        self._psycopg = psycopg
        self._dict_row = dict_row
        self._dsn = dsn
        self._connection: Any | None = None

    def _connect(self) -> Any:
        return self._psycopg.connect(self._dsn, row_factory=self._dict_row)

    def begin(self) -> str:
        if self._connection is not None:
            raise CaptureError("PostgreSQL snapshot session is already open")
        self._connection = self._connect()
        self._connection.execute("begin isolation level repeatable read read only")
        row = self._connection.execute("select pg_export_snapshot() as snapshot_id").fetchone()
        return str(row["snapshot_id"])

    @staticmethod
    def _table_query(table: str, predicate: str, order_by: str) -> str:
        if table not in REQUIRED_POSTGRES_TABLES:
            raise CaptureError(f"unsupported inventory table: {table}")
        return (
            f"select {order_by} as row_identity, "
            f"encode(digest(to_jsonb(t)::text, 'sha256'), 'hex') as row_sha256 "
            f"from {table} t where {predicate} order by {order_by}"
        )

    def scope_inventory(self, scope: dict[str, str]) -> dict[str, Any]:
        connection = self._connection or self._connect()
        close_after = self._connection is None
        try:
            identity = connection.execute(
                """
                select ir.id::text as run_id, sd.id::text as document_id,
                       dv.id::text as version_id, sd.corpus_id, ir.status as run_status,
                       sd.current_version_id::text as current_version_id,
                       sd.storage_uri, sd.sha256 as source_sha256,
                       sd.file_size_bytes::bigint as source_size_bytes,
                       dv.docling_artifact_uri
                from ingestion_runs ir
                join source_documents sd on sd.id = ir.source_document_id
                join document_versions dv on dv.id = ir.document_version_id
                 and dv.source_document_id = sd.id
                where ir.id = %s and sd.id = %s and dv.id = %s and sd.corpus_id = %s
                """,
                (scope["run_id"], scope["document_id"], scope["version_id"], scope["corpus_id"]),
            ).fetchone()
            if not identity:
                return {"database": "", "identity": {}, "tables": {}}
            params = {
                "run": ("id = %s", "id::text", (scope["run_id"],)),
                "document": ("id = %s", "id::text", (scope["document_id"],)),
                "version": ("id = %s", "id::text", (scope["version_id"],)),
                "steps": ("run_id = %s", "run_id::text || ':' || step_key", (scope["run_id"],)),
                "version_rows": ("document_version_id = %s", "id::text", (scope["version_id"],)),
                "metadata": (
                    "source_document_id = %s and document_version_id = %s",
                    "source_document_id::text",
                    (scope["document_id"], scope["version_id"]),
                ),
            }
            table_specs = {
                "source_documents": params["document"],
                "document_versions": params["version"],
                "ingestion_runs": params["run"],
                "ingestion_run_steps": params["steps"],
                "logical_nodes": params["version_rows"],
                "retrieval_chunks": params["version_rows"],
                "document_metadata_extractions": params["metadata"],
            }
            tables: dict[str, Any] = {}
            for table, (predicate, order, values) in table_specs.items():
                tables[table] = list(connection.execute(self._table_query(table, predicate, order), values).fetchall())
            database = connection.execute("select current_database() as name").fetchone()["name"]
            return {"database": database, "identity": dict(identity), "tables": tables}
        finally:
            if close_after:
                connection.close()

    def active_counts(self) -> dict[str, int]:
        with self._connect() as connection:
            row = connection.execute(
                """
                select
                  count(*) filter (where status in ('queued','running'))::int as active_ingest_jobs,
                  count(*) filter (where status = 'parsed')::int as active_embed_jobs,
                  0::int as active_reindex_jobs
                from ingestion_runs
                """
            ).fetchone()
            return {key: int(row[key]) for key in row}

    def finish(self, *, success: bool) -> None:
        if self._connection is None:
            return
        try:
            self._connection.commit() if success else self._connection.rollback()
        finally:
            self._connection.close()
            self._connection = None


class RedisQueueClient:
    def __init__(self, redis_url: str) -> None:
        try:
            from redis import Redis
        except ImportError as exc:  # pragma: no cover - environment integration
            raise CaptureError("redis package is required for production capture") from exc
        self._client = Redis.from_url(redis_url, decode_responses=True)

    def depth(self, queue_name: str) -> int:
        if queue_name not in QUEUE_NAMES:
            raise CaptureError(f"unsupported Redis queue: {queue_name}")
        try:
            return int(self._client.llen(queue_name))
        except Exception as exc:
            raise CaptureError("Redis queue probe returned a non-integer") from exc


class ComposeWorkerClient:
    def __init__(self, compose_file: Path, project: str, runner: CommandRunner = subprocess_runner) -> None:
        self._prefix = ["docker", "compose", "--file", str(compose_file), "--project-name", project]
        self._runner = runner

    def running_workers(self) -> list[str]:
        result = self._runner(
            [*self._prefix, "ps", "--status", "running", "--services", *ACTIVE_WORKER_SERVICES]
        )
        if result.returncode != 0:
            raise CaptureError(f"worker quiescence probe failed: {result.stderr.strip()}")
        return [line.strip() for line in result.stdout.splitlines() if line.strip()]


class ComposePostgresToolRunner:
    """Stream PostgreSQL client tools through the canonical Compose container.

    The operator image deliberately does not need PostgreSQL client packages.
    ``pg_dump`` writes its custom-format stream to stdout and this adapter writes
    that stream directly to the requested backup artifact. ``pg_restore`` reads
    the artifact from stdin. Credentials are forwarded to ``docker exec`` by
    environment *name* only; values never enter argv or captured command output.
    """

    _FORWARDED_ENV = ("PGUSER", "PGPASSWORD", "PGSSLMODE", "PGSSLROOTCERT")

    def __init__(
        self,
        compose_file: Path,
        project: str,
        *,
        runner: CommandRunner = subprocess_runner,
        process_runner: Callable[..., Any] = subprocess.run,
    ) -> None:
        self._compose_file = compose_file.resolve()
        self._project = project
        self._prefix = ["docker", "compose", "--file", str(self._compose_file), "--project-name", project]
        self._runner = runner
        self._process_runner = process_runner
        self._resolved_container_id: str | None = None

    def _canonical_container(self) -> str:
        result = self._runner([*self._prefix, "ps", "--all", "--quiet", "postgres"])
        if result.returncode != 0:
            raise CaptureError(f"PostgreSQL container lookup failed: {result.stderr.strip()}")
        identifiers = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        if len(identifiers) != 1:
            raise CaptureError(
                f"expected exactly one canonical PostgreSQL container, found {len(identifiers)}"
            )
        container_id = identifiers[0]
        if self._resolved_container_id is not None and container_id != self._resolved_container_id:
            raise CaptureError("canonical PostgreSQL container changed during backup capture")
        inspected = self._runner(["docker", "container", "inspect", container_id])
        if inspected.returncode != 0:
            raise CaptureError(f"PostgreSQL container inspection failed: {inspected.stderr.strip()}")
        try:
            rows = json.loads(inspected.stdout)
        except json.JSONDecodeError as exc:
            raise CaptureError("PostgreSQL container inspection returned invalid JSON") from exc
        if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
            raise CaptureError("PostgreSQL container inspection did not return exactly one object")
        row = rows[0]
        labels = (row.get("Config") or {}).get("Labels") or {}
        state = row.get("State") or {}
        labelled_files = {
            Path(item.strip()).resolve()
            for item in str(labels.get("com.docker.compose.project.config_files") or "").split(",")
            if item.strip()
        }
        if (
            str(labels.get("com.docker.compose.project") or "") != self._project
            or str(labels.get("com.docker.compose.service") or "") != "postgres"
            or str(labels.get("com.docker.compose.container-number") or "") != "1"
            or str(labels.get("com.docker.compose.oneoff") or "").lower() == "true"
            or self._compose_file not in labelled_files
        ):
            raise CaptureError("PostgreSQL container does not match the canonical Compose identity")
        if state.get("Running") is not True or str(state.get("Status") or "") != "running":
            raise CaptureError("canonical PostgreSQL container is not running")
        self._resolved_container_id = container_id
        return container_id

    @staticmethod
    def _argument(argv: list[str], name: str) -> str:
        if argv.count(name) != 1:
            raise CaptureError(f"PostgreSQL tool request requires exactly one {name}")
        index = argv.index(name)
        if index + 1 >= len(argv) or not argv[index + 1]:
            raise CaptureError(f"PostgreSQL tool request is missing the value for {name}")
        return argv[index + 1]

    @staticmethod
    def _validate_safe_dsn(dsn: str) -> None:
        parsed = urlsplit(dsn)
        if parsed.scheme not in {"postgres", "postgresql"} or not parsed.hostname:
            raise CaptureError("compose-exec pg_dump requires a credential-free PostgreSQL URL DSN")
        if parsed.username is not None or parsed.password is not None or "password=" in dsn.casefold():
            raise CaptureError("PostgreSQL credentials must not appear in pg_dump argv")

    @staticmethod
    def _stderr(value: bytes | str | None) -> str:
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        return str(value or "")

    def _docker_exec_prefix(self, container_id: str, env: dict[str, str] | None, *, stdin: bool) -> list[str]:
        command = ["docker", "exec"]
        if stdin:
            command.append("--interactive")
        for name in self._FORWARDED_ENV:
            if env and name in env:
                command.extend(["--env", name])
        command.append(container_id)
        return command

    def __call__(self, argv: list[str], *, env: dict[str, str] | None = None) -> CommandResult:
        if not argv:
            raise CaptureError("empty PostgreSQL tool request")
        container_id = self._canonical_container()
        if argv[0] == "pg_dump":
            if argv[:2] != ["pg_dump", "--format=custom"] or len(argv) != 8:
                raise CaptureError("unsupported pg_dump request shape")
            snapshot_id = self._argument(argv, "--snapshot")
            destination = Path(self._argument(argv, "--file"))
            dsn = self._argument(argv, "--dbname")
            self._validate_safe_dsn(dsn)
            if any(char.isspace() for char in snapshot_id):
                raise CaptureError("invalid PostgreSQL exported snapshot identity")
            destination.parent.mkdir(parents=True, exist_ok=True)
            command = [
                *self._docker_exec_prefix(container_id, env, stdin=False),
                "pg_dump",
                "--format=custom",
                "--snapshot",
                snapshot_id,
                "--dbname",
                dsn,
            ]
            try:
                with destination.open("xb") as output:
                    completed = self._process_runner(
                        command,
                        check=False,
                        stdout=output,
                        stderr=subprocess.PIPE,
                        shell=False,
                        env=env,
                    )
            except OSError as exc:
                raise CaptureError("failed to execute canonical PostgreSQL pg_dump") from exc
            return CommandResult(int(completed.returncode), stderr=self._stderr(completed.stderr))
        if argv[0] == "pg_restore":
            if len(argv) != 3 or argv[1] != "--list":
                raise CaptureError("unsupported pg_restore request shape")
            source = Path(argv[2])
            if not source.is_file():
                raise CaptureError("pg_restore input artifact does not exist")
            command = [
                *self._docker_exec_prefix(container_id, env, stdin=True),
                "pg_restore",
                "--list",
            ]
            try:
                with source.open("rb") as input_handle:
                    completed = self._process_runner(
                        command,
                        check=False,
                        stdin=input_handle,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        shell=False,
                        env=env,
                    )
            except OSError as exc:
                raise CaptureError("failed to execute canonical PostgreSQL pg_restore") from exc
            stdout = (
                completed.stdout.decode("utf-8", errors="replace")
                if isinstance(completed.stdout, bytes)
                else str(completed.stdout or "")
            )
            return CommandResult(int(completed.returncode), stdout=stdout, stderr=self._stderr(completed.stderr))
        raise CaptureError(f"unsupported PostgreSQL tool: {argv[0]}")


class HTTPQdrantClient:
    def __init__(self, base_url: str, *, api_key: str = "", timeout: int = 120) -> None:
        self._base = base_url.rstrip("/")
        self._headers = {"api-key": api_key} if api_key else {}
        self._timeout = timeout

    def _json(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = canonical_json_bytes(payload) if payload is not None else None
        headers = {**self._headers, **({"content-type": "application/json"} if body else {})}
        request = urllib.request.Request(f"{self._base}{path}", data=body, method=method, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:
                return json.loads(response.read().decode())
        except (OSError, urllib.error.HTTPError, json.JSONDecodeError) as exc:
            raise CaptureError(f"Qdrant {method} {path} failed") from exc

    def _download(self, path: str, destination: Path) -> None:
        request = urllib.request.Request(f"{self._base}{path}", headers=self._headers)
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response, destination.open("xb") as handle:
                while block := response.read(1024 * 1024):
                    handle.write(block)
        except (OSError, urllib.error.HTTPError) as exc:
            raise CaptureError(f"Qdrant snapshot download failed: {path}") from exc

    def capture_collection(
        self, *, name: str, scope: dict[str, str], snapshot_path: Path
    ) -> dict[str, Any]:
        encoded = quote(name, safe="")
        info = self._json("GET", f"/collections/{encoded}").get("result")
        if not isinstance(info, dict):
            raise CaptureError(f"Qdrant collection does not exist: {name}")
        points: list[dict[str, Any]] = []
        offset: Any = None
        while True:
            payload: dict[str, Any] = {
                "limit": 256,
                "with_payload": True,
                "with_vector": True,
                "filter": {
                    "must": [
                        {"key": "source_document_id", "match": {"value": scope["document_id"]}},
                        {"key": "document_version_id", "match": {"value": scope["version_id"]}},
                    ]
                },
            }
            if offset is not None:
                payload["offset"] = offset
            page = self._json("POST", f"/collections/{encoded}/points/scroll", payload).get("result")
            if not isinstance(page, dict) or not isinstance(page.get("points"), list):
                raise CaptureError(f"Qdrant scroll returned invalid data for {name}")
            for point in page["points"]:
                vectors = point.get("vector") or {}
                vector_names = sorted(str(key) for key in vectors) if isinstance(vectors, dict) else []
                points.append(
                    {
                        "id": str(point.get("id")),
                        "payload_sha256": hashlib.sha256(
                            canonical_json_bytes(point.get("payload") or {})
                        ).hexdigest(),
                        "vector_names": vector_names,
                        "vector_sha256": hashlib.sha256(canonical_json_bytes(vectors)).hexdigest(),
                    }
                )
            offset = page.get("next_page_offset")
            if offset is None:
                break
        snapshot = self._json("POST", f"/collections/{encoded}/snapshots?wait=true").get("result")
        snapshot_name = snapshot.get("name") if isinstance(snapshot, dict) else None
        if not snapshot_name:
            raise CaptureError(f"Qdrant did not return a snapshot name for {name}")
        self._download(f"/collections/{encoded}/snapshots/{quote(str(snapshot_name), safe='')}", snapshot_path)
        return {
            "name": name,
            "point_count": int(info.get("points_count") or 0),
            "collection_config_sha256": hashlib.sha256(canonical_json_bytes(info.get("config") or {})).hexdigest(),
            "vector_configuration": {
                "dense": sorted(
                    str(key)
                    for key in (((info.get("config") or {}).get("params") or {}).get("vectors") or {})
                ),
                "sparse": sorted(
                    str(key)
                    for key in (
                        ((info.get("config") or {}).get("params") or {}).get("sparse_vectors") or {}
                    )
                ),
            },
            "scoped_points": sorted(points, key=lambda item: item["id"]),
            "snapshot_name": str(snapshot_name),
        }


class MinioObjectClient:
    def __init__(self, endpoint: str, access_key: str, secret_key: str, *, secure: bool) -> None:
        try:
            from minio import Minio
        except ImportError as exc:  # pragma: no cover - environment integration
            raise CaptureError("minio package is required for production capture") from exc
        self._client = Minio(endpoint, access_key=access_key, secret_key=secret_key, secure=secure)

    def download(self, bucket: str, key: str, destination: Path) -> dict[str, Any]:
        destination.parent.mkdir(parents=True, exist_ok=True)
        response = self._client.get_object(bucket, key)
        digest = hashlib.sha256()
        size = 0
        try:
            with destination.open("xb") as handle:
                for block in response.stream(1024 * 1024):
                    handle.write(block)
                    size += len(block)
                    digest.update(block)
        finally:
            response.close()
            response.release_conn()
        return {"size_bytes": size, "sha256": digest.hexdigest()}


class ComposeRuntimeClient:
    def __init__(
        self,
        compose_file: Path,
        project: str,
        models: list[dict[str, str]],
        runner: CommandRunner = subprocess_runner,
        required_services: Iterable[str] = RUNTIME_PROVENANCE_SERVICES,
        source_revision: str = "",
    ) -> None:
        self._prefix = ["docker", "compose", "--file", str(compose_file), "--project-name", project]
        self._compose_file = compose_file.resolve()
        self._project = project
        self._models = models
        self._runner = runner
        self._required = frozenset(required_services)
        self._source_revision = source_revision.strip().lower()
        if not self._required:
            raise CaptureError("runtime provenance service contract cannot be empty")
        if self._source_revision and (
            len(self._source_revision) not in {40, 64}
            or any(char not in "0123456789abcdef" for char in self._source_revision)
        ):
            raise CaptureError("source revision override must be a 40- or 64-character hexadecimal commit")

    def _run(self, argv: list[str]) -> str:
        result = self._runner(argv)
        if result.returncode != 0:
            raise CaptureError(f"runtime provenance command failed: {result.stderr.strip()}")
        return result.stdout

    @staticmethod
    def _json_rows(raw: str, label: str) -> list[dict[str, Any]]:
        try:
            value = json.loads(raw or "[]")
        except json.JSONDecodeError as exc:
            raise CaptureError(f"{label} returned invalid JSON") from exc
        if isinstance(value, dict):
            value = [value]
        if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
            raise CaptureError(f"{label} must return a JSON object array")
        return value

    @staticmethod
    def _repository(reference: str) -> str:
        repository = reference.split("@", 1)[0]
        final = repository.rsplit("/", 1)[-1]
        if ":" in final:
            repository = repository.rsplit(":", 1)[0]
        return repository

    def _service_contract(self) -> tuple[set[str], set[str]]:
        declared = {
            line.strip()
            for line in self._run([*self._prefix, "config", "--services"]).splitlines()
            if line.strip()
        }
        if not declared:
            raise CaptureError("compose config declares no services")
        missing = sorted(self._required - declared)
        if missing:
            raise CaptureError(f"compose config is missing required services: {', '.join(missing)}")
        return set(self._required), declared

    def _service_containers(
        self, required: set[str], declared: set[str]
    ) -> dict[str, dict[str, Any]]:
        container_ids = [
            line.strip()
            for line in self._run(
                [
                    "docker",
                    "ps",
                    "--all",
                    "--filter",
                    f"label=com.docker.compose.project={self._project}",
                    "--format",
                    "{{.ID}}",
                ]
            ).splitlines()
            if line.strip()
        ]
        if not container_ids:
            raise CaptureError("compose runtime has no current containers")
        if len(container_ids) != len(set(container_ids)):
            raise CaptureError("compose runtime container inventory contains duplicate IDs")
        rows = self._json_rows(
            self._run(["docker", "container", "inspect", *container_ids]),
            "docker container inspect",
        )
        if len(rows) != len(container_ids):
            raise CaptureError("docker container inspect did not return every current container")

        by_service: dict[str, dict[str, Any]] = {}
        for row in rows:
            labels = (row.get("Config") or {}).get("Labels") or {}
            if not isinstance(labels, dict):
                raise CaptureError("current compose container is missing labels")
            if str(labels.get("com.docker.compose.oneoff") or "").lower() == "true":
                continue
            project = str(labels.get("com.docker.compose.project") or "")
            service = str(labels.get("com.docker.compose.service") or "")
            number = str(labels.get("com.docker.compose.container-number") or "")
            config_hash = str(labels.get("com.docker.compose.config-hash") or "")
            config_files = str(labels.get("com.docker.compose.project.config_files") or "")
            state = row.get("State") or {}
            if project != self._project:
                raise CaptureError("current container compose project identity mismatch")
            if number != "1":
                continue
            if not service:
                raise CaptureError("compose container is missing its service label")
            if service not in required:
                # Monitoring and other optional services are outside the
                # recovery contract. They must still be declared by the exact
                # Compose config, but do not enter the backup image manifest.
                if service not in declared:
                    raise CaptureError(f"compose container has an undeclared service: {service}")
                continue
            if not config_hash:
                raise CaptureError(f"compose service {service} is missing its config-hash label")
            labelled_files = {
                Path(item.strip()).resolve()
                for item in config_files.split(",")
                if item.strip()
            }
            if self._compose_file not in labelled_files:
                raise CaptureError(f"compose service {service} config-files identity mismatch")
            running = state.get("Running") is True and str(state.get("Status") or "") == "running"
            if service in DATA_STORE_SERVICES and not running:
                raise CaptureError(f"required data service {service} is not running")
            if service in ACTIVE_WORKER_SERVICES and running:
                raise CaptureError(f"worker service {service} must be stopped during capture")
            if service in by_service:
                raise CaptureError(f"compose service {service} has multiple canonical containers")
            by_service[service] = row

        missing = sorted(required - set(by_service))
        if missing:
            raise CaptureError(f"compose runtime is missing required current services: {', '.join(missing)}")
        return by_service

    def _images(self, containers: dict[str, dict[str, Any]]) -> list[dict[str, str]]:
        image_ids = sorted({str(row.get("Image") or "") for row in containers.values()})
        if any(not image_id for image_id in image_ids):
            raise CaptureError("current compose container is missing its immutable image ID")
        inspected = self._json_rows(
            self._run(["docker", "image", "inspect", *image_ids]),
            "docker image inspect",
        )
        images_by_id = {str(row.get("Id") or ""): row for row in inspected}
        if len(images_by_id) != len(inspected) or set(images_by_id) != set(image_ids):
            raise CaptureError("docker image inspect identity does not match running containers")

        images: list[dict[str, str]] = []
        for service, container in sorted(containers.items()):
            reference = str((container.get("Config") or {}).get("Image") or "")
            image_id = str(container.get("Image") or "")
            image = images_by_id[image_id]
            repo_digests = image.get("RepoDigests") or []
            if not isinstance(repo_digests, list) or any(not isinstance(value, str) for value in repo_digests):
                raise CaptureError(f"docker image inspect returned invalid RepoDigests for {service}")
            repository = self._repository(reference)
            configured_digest = reference.split("@", 1)[1] if "@" in reference else ""
            matching = next(
                (value for value in repo_digests if value.split("@", 1)[0] == repository and "@" in value),
                "",
            )
            repo_digest = matching.split("@", 1)[1] if matching else ""
            digest = configured_digest or repo_digest or image_id
            if not reference or not image_id.startswith("sha256:") or not digest.startswith("sha256:"):
                raise CaptureError(f"compose image inventory is incomplete for {service}")
            images.append({"service": service, "reference": reference, "digest": digest})
        return images

    def capture(self, *, destination: Path, source_root: Path) -> dict[str, Any]:
        compose = self._run([*self._prefix, "config", "--no-interpolate"])
        _write_new_bytes(destination, compose.encode())
        required, declared = self._service_contract()
        images = self._images(self._service_containers(required, declared))
        revision = self._source_revision or self._run(
            ["git", "-C", str(source_root), "rev-parse", "HEAD"]
        ).strip()
        volumes = [
            line.strip()
            for line in self._run(
                [
                    "docker",
                    "volume",
                    "ls",
                    "--filter",
                    f"label=com.docker.compose.project={self._project}",
                    "--format",
                    "{{.Name}}",
                ]
            ).splitlines()
            if line.strip()
        ]
        return {
            "source_revision": revision,
            "source_tree_sha256": deterministic_source_tree_sha256(source_root),
            "source_environment": {
                "compose_project": self._project,
                "endpoints": {
                    "postgres": "postgresql://postgres:5432/manuals_rag",
                    "qdrant": "http://qdrant:6333",
                    "minio": "http://minio:9000",
                },
                "volumes": volumes,
            },
            "images": images,
            "models": self._models,
        }


def _read_models(path: Path) -> list[dict[str, str]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list) or not value:
        raise CaptureError("model provenance must be a non-empty JSON array")
    models: list[dict[str, str]] = []
    for item in value:
        if not isinstance(item, dict) or not str(item.get("name") or "") or not str(item.get("digest") or ""):
            raise CaptureError("every model provenance entry requires name and digest")
        models.append({"name": str(item["name"]), "digest": str(item["digest"])})
    return models


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--document-id", required=True)
    parser.add_argument("--version-id", required=True)
    parser.add_argument("--corpus-id", required=True)
    parser.add_argument("--backup-root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--compose-file", type=Path, required=True)
    parser.add_argument("--compose-project", required=True)
    parser.add_argument("--model-provenance", type=Path, required=True)
    parser.add_argument(
        "--source-revision",
        default=os.getenv("BACKUP_SOURCE_REVISION", ""),
        help="Optional immutable Git commit supplied by a host-side operator when git is absent in the runtime image.",
    )
    parser.add_argument("--postgres-dsn", default=os.getenv("BACKUP_POSTGRES_DSN", ""))
    parser.add_argument("--redis-url", default=os.getenv("BACKUP_REDIS_URL", ""))
    parser.add_argument("--qdrant-url", default=os.getenv("BACKUP_QDRANT_URL", ""))
    parser.add_argument("--qdrant-api-key", default=os.getenv("BACKUP_QDRANT_API_KEY", ""))
    parser.add_argument("--minio-endpoint", default=os.getenv("BACKUP_MINIO_ENDPOINT", ""))
    parser.add_argument("--minio-access-key", default=os.getenv("BACKUP_MINIO_ACCESS_KEY", ""))
    parser.add_argument("--minio-secret-key", default=os.getenv("BACKUP_MINIO_SECRET_KEY", ""))
    parser.add_argument("--minio-secure", action="store_true")
    parser.add_argument("--source-bucket", default="manuals-originals")
    parser.add_argument("--artifact-bucket", default="manuals-artifacts")
    parser.add_argument("--bm25-enabled", action="store_true")
    parser.add_argument(
        "--postgres-tools-mode",
        choices=("local", "compose-exec"),
        default="local",
        help=(
            "Run pg_dump/pg_restore locally or stream them through the canonical Compose PostgreSQL "
            "container. compose-exec keeps credentials in environment variables and requires Docker access."
        ),
    )
    args = parser.parse_args(argv)
    required = {
        "--postgres-dsn/BACKUP_POSTGRES_DSN": args.postgres_dsn,
        "--redis-url/BACKUP_REDIS_URL": args.redis_url,
        "--qdrant-url/BACKUP_QDRANT_URL": args.qdrant_url,
        "--minio-endpoint/BACKUP_MINIO_ENDPOINT": args.minio_endpoint,
        "--minio-access-key/BACKUP_MINIO_ACCESS_KEY": args.minio_access_key,
        "--minio-secret-key/BACKUP_MINIO_SECRET_KEY": args.minio_secret_key,
    }
    missing = [label for label, value in required.items() if not value]
    if missing:
        parser.error(f"missing required connection values: {', '.join(missing)}")
    scope = {
        "run_id": args.run_id,
        "document_id": args.document_id,
        "version_id": args.version_id,
        "corpus_id": args.corpus_id,
    }
    try:
        database = PsycopgSnapshot(args.postgres_dsn)
        dump_runner: CommandRunner = (
            ComposePostgresToolRunner(args.compose_file, args.compose_project)
            if args.postgres_tools_mode == "compose-exec"
            else subprocess_runner
        )
        adapters = CaptureAdapters(
            database=database,
            queues=RedisQueueClient(args.redis_url),
            workers=ComposeWorkerClient(args.compose_file, args.compose_project),
            qdrant=HTTPQdrantClient(args.qdrant_url, api_key=args.qdrant_api_key),
            objects=MinioObjectClient(
                args.minio_endpoint,
                args.minio_access_key,
                args.minio_secret_key,
                secure=args.minio_secure,
            ),
            runtime=ComposeRuntimeClient(
                args.compose_file,
                args.compose_project,
                _read_models(args.model_provenance),
                source_revision=args.source_revision,
            ),
            dump_runner=dump_runner,
        )
        manifest = capture_backup(
            scope=scope,
            backup_root=args.backup_root,
            source_root=args.source_root,
            postgres_dsn=args.postgres_dsn,
            adapters=adapters,
            source_bucket=args.source_bucket,
            artifact_bucket=args.artifact_bucket,
            bm25_enabled=args.bm25_enabled,
        )
    except (OSError, ValueError, json.JSONDecodeError, ManifestValidationError, CaptureError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {
                "backup_root": str(args.backup_root),
                "manifest_sha256": manifest["manifest_sha256"],
                "status": "complete",
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
