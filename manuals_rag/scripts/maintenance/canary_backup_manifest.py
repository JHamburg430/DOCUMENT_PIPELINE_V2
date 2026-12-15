#!/usr/bin/env python3
"""Build and validate an offline, checksummed canary backup manifest.

This tool never connects to PostgreSQL, Qdrant, MinIO, Redis, or Docker.  It
turns already-collected inventories into a fail-closed command plan and an
immutable manifest suitable for a later isolated restore rehearsal.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlsplit
from uuid import UUID


SCHEMA = "manuals_rag_canary_backup_manifest_v1"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
CORPUS_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
REQUIRED_POSTGRES_TABLES = (
    "document_metadata_extractions",
    "document_versions",
    "ingestion_run_steps",
    "ingestion_runs",
    "logical_nodes",
    "retrieval_chunks",
    "source_documents",
)
QDRANT_ROLES = ("dense", "document_metadata", "bm25")
MINIO_ROLES = ("source", "artifact")


class ManifestValidationError(ValueError):
    """The backup evidence is incomplete, inconsistent, or unsafe."""


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def payload_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def _require_mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ManifestValidationError(f"{label} must be an object")
    return value


def _require_list(value: Any, label: str) -> list[Any]:
    if not isinstance(value, list):
        raise ManifestValidationError(f"{label} must be an array")
    return value


def _require_sha256(value: Any, label: str) -> str:
    normalized = str(value or "").lower()
    if not SHA256_RE.fullmatch(normalized):
        raise ManifestValidationError(f"{label} must be a lowercase SHA-256 digest")
    return normalized


def _require_nonnegative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ManifestValidationError(f"{label} must be a non-negative integer")
    return value


def _safe_relative_path(value: Any, label: str) -> str:
    raw = str(value or "")
    path = PurePosixPath(raw)
    if not raw or str(path) == "." or path.is_absolute() or ".." in path.parts:
        raise ManifestValidationError(f"{label} must be a safe relative path")
    return str(path)


def validate_scope(scope: Any) -> dict[str, str]:
    scope = _require_mapping(scope, "scope")
    normalized: dict[str, str] = {}
    for key in ("run_id", "document_id", "version_id"):
        raw = str(scope.get(key) or "")
        try:
            parsed = UUID(raw)
        except ValueError as exc:
            raise ManifestValidationError(f"scope.{key} must be a UUID") from exc
        if parsed.int == 0:
            raise ManifestValidationError(f"scope.{key} cannot be the nil UUID")
        normalized[key] = str(parsed)
    if len(set(normalized.values())) != 3:
        raise ManifestValidationError("run, document, and version UUIDs must be distinct")
    corpus_id = str(scope.get("corpus_id") or "")
    if not CORPUS_RE.fullmatch(corpus_id):
        raise ManifestValidationError("scope.corpus_id contains unsafe characters")
    normalized["corpus_id"] = corpus_id
    return normalized


def validate_quiescence(gates: Any) -> dict[str, Any]:
    gates = copy.deepcopy(_require_mapping(gates, "gates"))
    if gates.get("canary_status") != "completed":
        raise ManifestValidationError("canary must be terminal with status 'completed'")
    if gates.get("run_document_version_verified") is not True:
        raise ManifestValidationError("run/document/version identity was not verified")
    if gates.get("workers_quiesced") is not True:
        raise ManifestValidationError("workers must be quiesced before cross-store capture")
    for key in (
        "active_ingest_jobs",
        "active_embed_jobs",
        "active_reindex_jobs",
        "ingest_queue_depth",
        "embed_queue_depth",
        "reindex_queue_depth",
    ):
        count = _require_nonnegative_int(gates.get(key), f"gates.{key}")
        if count != 0:
            raise ManifestValidationError(f"gates.{key} must be zero")
    captured_at = str(gates.get("captured_at") or "")
    if not captured_at or not captured_at.endswith("Z"):
        raise ManifestValidationError("gates.captured_at must be an explicit UTC timestamp ending in Z")
    gates["captured_at"] = captured_at
    return gates


def _validate_artifact(value: Any, label: str) -> dict[str, Any]:
    artifact = copy.deepcopy(_require_mapping(value, label))
    return {
        "path": _safe_relative_path(artifact.get("path"), f"{label}.path"),
        "size_bytes": _require_nonnegative_int(artifact.get("size_bytes"), f"{label}.size_bytes"),
        "sha256": _require_sha256(artifact.get("sha256"), f"{label}.sha256"),
    }


def validate_postgres_inventory(value: Any) -> dict[str, Any]:
    postgres = copy.deepcopy(_require_mapping(value, "stores.postgres"))
    if postgres.get("dump_format") != "custom":
        raise ManifestValidationError("PostgreSQL backup must use custom dump format")
    database = str(postgres.get("database") or "")
    if not database or any(char.isspace() for char in database):
        raise ManifestValidationError("stores.postgres.database is invalid")
    row_counts = _require_mapping(postgres.get("row_counts"), "stores.postgres.row_counts")
    missing = sorted(set(REQUIRED_POSTGRES_TABLES) - set(row_counts))
    if missing:
        raise ManifestValidationError(f"PostgreSQL inventory is missing table counts: {', '.join(missing)}")
    normalized_counts = {
        table: _require_nonnegative_int(row_counts[table], f"stores.postgres.row_counts.{table}")
        for table in sorted(row_counts)
    }
    return {
        "database": database,
        "dump_format": "custom",
        "dump": _validate_artifact(postgres.get("dump"), "stores.postgres.dump"),
        "inventory": _validate_artifact(postgres.get("inventory"), "stores.postgres.inventory"),
        "row_counts": normalized_counts,
    }


def _expected_qdrant_names(corpus_id: str) -> dict[str, str]:
    base = f"manuals_{corpus_id}"
    return {
        "dense": base,
        "document_metadata": f"{base}_document_metadata",
        "bm25": f"{base}_bm25",
    }


def validate_qdrant_inventory(value: Any, *, corpus_id: str) -> dict[str, Any]:
    qdrant = copy.deepcopy(_require_mapping(value, "stores.qdrant"))
    bm25_enabled = qdrant.get("bm25_enabled")
    if not isinstance(bm25_enabled, bool):
        raise ManifestValidationError("stores.qdrant.bm25_enabled must be boolean")
    entries = _require_list(qdrant.get("collections"), "stores.qdrant.collections")
    by_role: dict[str, dict[str, Any]] = {}
    expected_names = _expected_qdrant_names(corpus_id)
    for index, raw in enumerate(entries):
        entry = _require_mapping(raw, f"stores.qdrant.collections[{index}]")
        role = str(entry.get("role") or "")
        if role not in QDRANT_ROLES:
            raise ManifestValidationError(f"unsupported Qdrant role: {role or '<empty>'}")
        if role in by_role:
            raise ManifestValidationError(f"duplicate Qdrant role: {role}")
        name = str(entry.get("name") or "")
        if name != expected_names[role]:
            raise ManifestValidationError(
                f"Qdrant {role} collection must be {expected_names[role]!r}, got {name!r}"
            )
        if entry.get("exists") is not True:
            raise ManifestValidationError(f"Qdrant {role} collection was not present during capture")
        by_role[role] = {
            "role": role,
            "name": name,
            "exists": True,
            "point_count": _require_nonnegative_int(entry.get("point_count"), f"Qdrant {role} point_count"),
            "snapshot": _validate_artifact(entry.get("snapshot"), f"Qdrant {role} snapshot"),
            "inventory": _validate_artifact(entry.get("inventory"), f"Qdrant {role} inventory"),
        }
    required = {"dense", "document_metadata"} | ({"bm25"} if bm25_enabled else set())
    missing = sorted(required - set(by_role))
    if missing:
        raise ManifestValidationError(f"required Qdrant collection inventory missing: {', '.join(missing)}")
    if not bm25_enabled and "bm25" in by_role:
        raise ManifestValidationError("BM25 inventory is present but bm25_enabled is false")
    return {
        "bm25_enabled": bm25_enabled,
        "collections": [by_role[role] for role in QDRANT_ROLES if role in by_role],
    }


def validate_minio_inventory(value: Any) -> dict[str, Any]:
    minio = copy.deepcopy(_require_mapping(value, "stores.minio"))
    buckets = _require_list(minio.get("buckets"), "stores.minio.buckets")
    by_role: dict[str, dict[str, Any]] = {}
    object_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for bucket_index, raw_bucket in enumerate(buckets):
        bucket = _require_mapping(raw_bucket, f"stores.minio.buckets[{bucket_index}]")
        role = str(bucket.get("role") or "")
        if role not in MINIO_ROLES:
            raise ManifestValidationError(f"unsupported MinIO bucket role: {role or '<empty>'}")
        if role in by_role:
            raise ManifestValidationError(f"duplicate MinIO bucket role: {role}")
        name = str(bucket.get("name") or "")
        if not name or "/" in name or any(char.isspace() for char in name):
            raise ManifestValidationError(f"invalid MinIO bucket name for role {role}")
        normalized_objects: list[dict[str, Any]] = []
        for object_index, raw_object in enumerate(_require_list(bucket.get("objects"), f"MinIO {role} objects")):
            obj = _require_mapping(raw_object, f"MinIO {role} objects[{object_index}]")
            key = _safe_relative_path(obj.get("key"), f"MinIO {role} object key")
            lookup_key = (role, key)
            if lookup_key in object_lookup:
                raise ManifestValidationError(f"duplicate MinIO object: {role}/{key}")
            normalized = {
                "key": key,
                "size_bytes": _require_nonnegative_int(obj.get("size_bytes"), f"MinIO {role}/{key} size"),
                "sha256": _require_sha256(obj.get("sha256"), f"MinIO {role}/{key} sha256"),
            }
            object_lookup[lookup_key] = normalized
            normalized_objects.append(normalized)
        by_role[role] = {"role": role, "name": name, "objects": sorted(normalized_objects, key=lambda item: item["key"])}
    missing_roles = sorted(set(MINIO_ROLES) - set(by_role))
    if missing_roles:
        raise ManifestValidationError(f"required MinIO bucket inventory missing: {', '.join(missing_roles)}")

    references: list[dict[str, str]] = []
    referenced_roles: set[str] = set()
    for index, raw_reference in enumerate(_require_list(minio.get("references"), "stores.minio.references")):
        reference = _require_mapping(raw_reference, f"stores.minio.references[{index}]")
        role = str(reference.get("role") or "")
        key = _safe_relative_path(reference.get("key"), f"MinIO reference {index} key")
        sha256 = _require_sha256(reference.get("sha256"), f"MinIO reference {role}/{key} sha256")
        obj = object_lookup.get((role, key))
        if obj is None:
            raise ManifestValidationError(f"referenced MinIO object is missing from inventory: {role}/{key}")
        if obj["sha256"] != sha256:
            raise ManifestValidationError(f"referenced MinIO object checksum mismatch: {role}/{key}")
        references.append({"role": role, "key": key, "sha256": sha256})
        referenced_roles.add(role)
    missing_reference_roles = sorted(set(MINIO_ROLES) - referenced_roles)
    if missing_reference_roles:
        raise ManifestValidationError(
            f"canary references are missing for MinIO roles: {', '.join(missing_reference_roles)}"
        )
    return {
        "buckets": [by_role[role] for role in MINIO_ROLES],
        "references": sorted(references, key=lambda item: (item["role"], item["key"])),
    }


def validate_redis_policy(value: Any) -> dict[str, Any]:
    redis = copy.deepcopy(_require_mapping(value, "stores.redis"))
    if redis.get("included") is not False:
        raise ManifestValidationError("Redis data must not be included in backup or restore")
    if redis.get("restore") not in (None, False):
        raise ManifestValidationError("Redis restore is forbidden; the isolated queue must start empty")
    forbidden = {"snapshot", "snapshot_path", "dump", "artifact"} & set(redis)
    if forbidden:
        raise ManifestValidationError("Redis backup artifacts are forbidden")
    return {
        "included": False,
        "restore": False,
        "initial_state": "empty",
        "reason": "queues are transient and stale jobs must never be replayed",
    }


def _sanitized_endpoint(value: Any, label: str) -> str:
    endpoint = str(value or "")
    parsed = urlsplit(endpoint if "://" in endpoint else f"http://{endpoint}")
    if not parsed.hostname or parsed.username or parsed.password:
        raise ManifestValidationError(f"{label} must be a credential-free endpoint")
    return endpoint.rstrip("/")


def validate_runtime_provenance(value: Any) -> dict[str, Any]:
    runtime = copy.deepcopy(_require_mapping(value, "runtime"))
    source_revision = str(runtime.get("source_revision") or "")
    if not source_revision:
        raise ManifestValidationError("runtime.source_revision is required")
    source = _require_mapping(runtime.get("source_environment"), "runtime.source_environment")
    compose_project = str(source.get("compose_project") or "")
    if not compose_project:
        raise ManifestValidationError("runtime.source_environment.compose_project is required")
    endpoints = _require_mapping(source.get("endpoints"), "runtime.source_environment.endpoints")
    normalized_endpoints = {
        role: _sanitized_endpoint(endpoints.get(role), f"runtime source {role} endpoint")
        for role in ("postgres", "qdrant", "minio")
    }
    volumes = sorted(str(item) for item in _require_list(source.get("volumes"), "runtime source volumes"))
    if len(volumes) < 3 or any(not item for item in volumes):
        raise ManifestValidationError("runtime source volumes must identify PostgreSQL, Qdrant, and MinIO volumes")

    images: list[dict[str, str]] = []
    for index, raw in enumerate(_require_list(runtime.get("images"), "runtime.images")):
        image = _require_mapping(raw, f"runtime.images[{index}]")
        digest = str(image.get("digest") or "")
        if not digest.startswith("sha256:") or not SHA256_RE.fullmatch(digest.removeprefix("sha256:")):
            raise ManifestValidationError(f"runtime.images[{index}].digest must be an immutable SHA-256 digest")
        service = str(image.get("service") or "")
        reference = str(image.get("reference") or "")
        if not service or not reference:
            raise ManifestValidationError(f"runtime.images[{index}] requires service and reference")
        images.append({"service": service, "reference": reference, "digest": digest})
    if not images:
        raise ManifestValidationError("runtime.images cannot be empty")

    models: list[dict[str, str]] = []
    for index, raw in enumerate(_require_list(runtime.get("models"), "runtime.models")):
        model = _require_mapping(raw, f"runtime.models[{index}]")
        name = str(model.get("name") or "")
        digest = str(model.get("digest") or "")
        if not name or not digest:
            raise ManifestValidationError(f"runtime.models[{index}] requires name and digest")
        models.append({"name": name, "digest": digest})
    if not models:
        raise ManifestValidationError("runtime.models cannot be empty")

    return {
        "source_revision": source_revision,
        "source_tree_sha256": _require_sha256(runtime.get("source_tree_sha256"), "runtime.source_tree_sha256"),
        "compose_config": _validate_artifact(runtime.get("compose_config"), "runtime.compose_config"),
        "source_environment": {
            "compose_project": compose_project,
            "endpoints": normalized_endpoints,
            "volumes": volumes,
        },
        "images": sorted(images, key=lambda item: item["service"]),
        "models": sorted(models, key=lambda item: item["name"]),
    }


def build_backup_command_plan(
    *,
    scope: dict[str, str],
    postgres: dict[str, Any],
    qdrant: dict[str, Any],
    minio: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return inert, credential-free operations for review or later automation."""
    operations: list[dict[str, Any]] = [
        {
            "id": "verify-quiescence",
            "kind": "gate",
            "requires": [
                "completed canary identity",
                "quiesced ingest, embed, and reindex workers",
                "zero active ingest/embed/reindex jobs",
                "zero ingest/embed/reindex queue depth",
            ],
        },
        {
            "id": "postgres-custom-dump",
            "kind": "command",
            "argv": [
                "pg_dump",
                "--format=custom",
                "--file",
                postgres["dump"]["path"],
                "--dbname",
                "${BACKUP_POSTGRES_DSN}",
            ],
            "required_env": ["BACKUP_POSTGRES_DSN"],
            "scope": "full database for referential consistency",
        },
        {
            "id": "postgres-canary-inventory",
            "kind": "query-plan",
            "output": postgres["inventory"]["path"],
            "parameters": scope,
            "tables": list(REQUIRED_POSTGRES_TABLES),
        },
    ]
    for collection in qdrant["collections"]:
        operations.append(
            {
                "id": f"qdrant-{collection['role']}-snapshot",
                "kind": "http-plan",
                "method": "POST",
                "endpoint_env": "BACKUP_QDRANT_URL",
                "path": f"/collections/{collection['name']}/snapshots?wait=true",
                "download_to": collection["snapshot"]["path"],
                "inventory_to": collection["inventory"]["path"],
            }
        )
    for bucket in minio["buckets"]:
        operations.append(
            {
                "id": f"minio-{bucket['role']}-mirror",
                "kind": "command-plan",
                "argv": [
                    "mc",
                    "mirror",
                    "--preserve",
                    f"backup/{bucket['name']}",
                    f"minio/{bucket['role']}",
                ],
                "required_env": ["BACKUP_MINIO_ENDPOINT", "BACKUP_MINIO_ACCESS_KEY", "BACKUP_MINIO_SECRET_KEY"],
                "postcondition": "inventory every object by key, size, and SHA-256; do not use ETag as checksum",
            }
        )
    return operations


def _normalize_spec(spec: Any) -> dict[str, Any]:
    spec = _require_mapping(spec, "backup specification")
    scope = validate_scope(spec.get("scope"))
    gates = validate_quiescence(spec.get("gates"))
    stores = _require_mapping(spec.get("stores"), "stores")
    postgres = validate_postgres_inventory(stores.get("postgres"))
    qdrant = validate_qdrant_inventory(stores.get("qdrant"), corpus_id=scope["corpus_id"])
    minio = validate_minio_inventory(stores.get("minio"))
    redis = validate_redis_policy(stores.get("redis"))
    runtime = validate_runtime_provenance(spec.get("runtime"))
    return {
        "scope": scope,
        "gates": gates,
        "stores": {"postgres": postgres, "qdrant": qdrant, "minio": minio, "redis": redis},
        "runtime": runtime,
    }


def build_backup_manifest(spec: Any) -> dict[str, Any]:
    normalized = _normalize_spec(spec)
    manifest: dict[str, Any] = {
        "schema": SCHEMA,
        "created_at": normalized["gates"]["captured_at"],
        **normalized,
        "command_plan": build_backup_command_plan(
            scope=normalized["scope"],
            postgres=normalized["stores"]["postgres"],
            qdrant=normalized["stores"]["qdrant"],
            minio=normalized["stores"]["minio"],
        ),
    }
    manifest["manifest_sha256"] = payload_sha256(manifest)
    return manifest


def validate_backup_manifest(manifest: Any) -> dict[str, Any]:
    manifest = copy.deepcopy(_require_mapping(manifest, "manifest"))
    if manifest.get("schema") != SCHEMA:
        raise ManifestValidationError(f"unsupported manifest schema: {manifest.get('schema')!r}")
    recorded = _require_sha256(manifest.pop("manifest_sha256", None), "manifest.manifest_sha256")
    actual = payload_sha256(manifest)
    if actual != recorded:
        raise ManifestValidationError("backup manifest checksum mismatch")
    normalized = _normalize_spec(manifest)
    if manifest.get("created_at") != normalized["gates"]["captured_at"]:
        raise ManifestValidationError("manifest created_at must equal the quiesced capture timestamp")
    expected_plan = build_backup_command_plan(
        scope=normalized["scope"],
        postgres=normalized["stores"]["postgres"],
        qdrant=normalized["stores"]["qdrant"],
        minio=normalized["stores"]["minio"],
    )
    if manifest.get("command_plan") != expected_plan:
        raise ManifestValidationError("backup command plan does not match the inventories")
    manifest["manifest_sha256"] = recorded
    return manifest


def _write_new_json(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise ManifestValidationError(f"refusing to overwrite existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True, help="offline JSON inventories and provenance")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        spec = json.loads(args.spec.read_text(encoding="utf-8"))
        manifest = build_backup_manifest(spec)
        _write_new_json(args.output, manifest)
    except (OSError, json.JSONDecodeError, ManifestValidationError) as exc:
        parser.error(str(exc))
    print(json.dumps({"output": str(args.output), "manifest_sha256": manifest["manifest_sha256"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
