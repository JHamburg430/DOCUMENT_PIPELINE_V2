#!/usr/bin/env python3
"""Read-only, fail-closed gate before production maintenance.

The command accepts a checksumable expected-state contract, performs only
read-only host/container/database/queue/UI probes, and writes one exclusive
JSON report. Secret values are used only for authenticated probes and are
never copied into the report, command arguments, or error messages.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


CONTRACT_SCHEMA = "manuals_rag_production_maintenance_preflight_contract_v1"
REPORT_SCHEMA = "manuals_rag_production_maintenance_preflight_report_v1"
TERMINAL_UI_STATUSES = frozenset(
    {"completed", "succeeded", "failed", "cancelled", "canceled", "stopped"}
)
DEFAULT_UI_ENDPOINTS = (
    ("question_matrix", "/local/question-matrix?summary=1", "active_job"),
    ("agent_matrix", "/local/agent-matrix", "active_job"),
    ("research_agent_matrix", "/local/research-agent-matrix", "active_job"),
    ("onsite_agent_eval", "/local/onsite-agent-eval", "active_job"),
    ("bm25_reconciliation", "/local/bm25-reconciliation", "active_run"),
    ("agent_lab", "/local/agent-runs/current", "job"),
    ("agent_chat", "/local/agent-chat/current", "job"),
)
SAFE_ID = re.compile(r"^[A-Za-z0-9_.:@+-]+$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")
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


class PreflightError(RuntimeError):
    """A required read-only observation could not be proven."""


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise PreflightError(f"{label} must be an object")
    return value


def _list(value: Any, label: str) -> list[Any]:
    if not isinstance(value, list):
        raise PreflightError(f"{label} must be an array")
    return value


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PreflightError(f"{label} must be non-empty text")
    return value.strip()


def _safe_id(value: Any, label: str) -> str:
    normalized = _text(value, label)
    if not SAFE_ID.fullmatch(normalized):
        raise PreflightError(f"{label} contains unsupported characters")
    return normalized


def _integer(value: Any, label: str, *, positive: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise PreflightError(f"{label} must be an integer")
    if value < (1 if positive else 0):
        raise PreflightError(f"{label} must be {'positive' if positive else 'non-negative'}")
    return value


def load_contract(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise PreflightError("contract must be a regular, non-symlink JSON file")
    try:
        contract = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PreflightError(f"cannot read contract JSON: {exc}") from exc
    contract = _mapping(contract, "contract")
    if contract.get("schema") != CONTRACT_SCHEMA:
        raise PreflightError(f"contract schema must be {CONTRACT_SCHEMA}")
    return contract


def validate_contract(contract: Mapping[str, Any]) -> None:
    compose = _mapping(contract.get("compose"), "compose")
    _safe_id(compose.get("project"), "compose.project")
    compose_file = Path(_text(compose.get("file"), "compose.file"))
    if not compose_file.is_absolute():
        raise PreflightError("compose.file must be absolute")
    expected_compose_sha = _text(compose.get("file_sha256"), "compose.file_sha256").lower()
    if not SHA256.fullmatch(expected_compose_sha):
        raise PreflightError("compose.file_sha256 must be a lowercase SHA-256")
    services = [_safe_id(item, "compose.required_services item") for item in _list(
        compose.get("required_services"), "compose.required_services"
    )]
    if not services or len(services) != len(set(services)):
        raise PreflightError("compose.required_services must be non-empty and unique")
    volumes = _mapping(compose.get("volumes"), "compose.volumes")
    for service, expected in volumes.items():
        if service not in services:
            raise PreflightError(f"compose.volumes contains undeclared service {service}")
        expected = _mapping(expected, f"compose.volumes.{service}")
        _safe_id(expected.get("name"), f"compose.volumes.{service}.name")
        target = _text(expected.get("target"), f"compose.volumes.{service}.target")
        if not target.startswith("/"):
            raise PreflightError(f"compose.volumes.{service}.target must be absolute")
    source_mounts = _mapping(compose.get("source_mounts"), "compose.source_mounts")
    for service, target_value in source_mounts.items():
        if service not in services:
            raise PreflightError(f"compose.source_mounts contains undeclared service {service}")
        target = _text(target_value, f"compose.source_mounts.{service}")
        if not target.startswith("/"):
            raise PreflightError(f"compose.source_mounts.{service} must be absolute")
    source = _mapping(contract.get("source"), "source")
    if not Path(_text(source.get("root"), "source.root")).is_absolute():
        raise PreflightError("source.root must be absolute")
    _text(source.get("revision"), "source.revision")
    _text(source.get("branch"), "source.branch")
    if not SHA256.fullmatch(_text(source.get("tree_sha256"), "source.tree_sha256").lower()):
        raise PreflightError("source.tree_sha256 must be a lowercase SHA-256")
    if source.get("require_clean") is not True:
        raise PreflightError("source.require_clean must be true")
    database = _mapping(contract.get("database"), "database")
    _safe_id(database.get("name"), "database.name")
    _integer(database.get("expected_bytes"), "database.expected_bytes", positive=True)
    _integer(database.get("app_run_events"), "database.app_run_events")
    _integer(database.get("minimum_free_bytes"), "database.minimum_free_bytes", positive=True)
    storage_path = _text(database.get("storage_path"), "database.storage_path")
    if not storage_path.startswith("/"):
        raise PreflightError("database.storage_path must be absolute")
    backup = _mapping(contract.get("backup"), "backup")
    if not Path(_text(backup.get("path"), "backup.path")).is_absolute():
        raise PreflightError("backup.path must be absolute")
    _integer(backup.get("minimum_free_bytes"), "backup.minimum_free_bytes", positive=True)
    queues = [_safe_id(item, "queues item") for item in _list(contract.get("queues"), "queues")]
    if not queues or len(queues) != len(set(queues)):
        raise PreflightError("queues must be non-empty and unique")
    canary = _mapping(contract.get("canary"), "canary")
    for field in ("tenant_id", "corpus_id", "run_id", "document_id", "version_id"):
        _safe_id(canary.get(field), f"canary.{field}")
    _integer(canary.get("logical_nodes"), "canary.logical_nodes", positive=True)
    _integer(canary.get("retrieval_chunks"), "canary.retrieval_chunks", positive=True)
    provenance = _mapping(contract.get("model_provenance"), "model_provenance")
    if not Path(_text(provenance.get("path"), "model_provenance.path")).is_absolute():
        raise PreflightError("model_provenance.path must be absolute")
    if not SHA256.fullmatch(_text(provenance.get("sha256"), "model_provenance.sha256").lower()):
        raise PreflightError("model_provenance.sha256 must be a lowercase SHA-256")
    required_models = [_text(item, "required_models item") for item in _list(
        provenance.get("required_models"), "model_provenance.required_models"
    )]
    if not required_models or len(required_models) != len(set(required_models)):
        raise PreflightError("model_provenance.required_models must be non-empty and unique")
    secrets = _mapping(contract.get("secrets"), "secrets")
    env_names = [_safe_id(item, "required_environment item") for item in _list(
        secrets.get("required_environment"), "secrets.required_environment"
    )]
    if len(env_names) != len(set(env_names)):
        raise PreflightError("secrets.required_environment must be unique")
    for item in _list(secrets.get("required_files"), "secrets.required_files"):
        file_spec = _mapping(item, "required_files item")
        _safe_id(file_spec.get("name"), "required_files name")
        if not Path(_text(file_spec.get("path"), "required_files path")).is_absolute():
            raise PreflightError("required secret file paths must be absolute")
    ui = _mapping(contract.get("ui"), "ui")
    base_url = _text(ui.get("base_url"), "ui.base_url")
    if not base_url.startswith(("http://127.0.0.1:", "http://localhost:", "http://[::1]:")):
        raise PreflightError("ui.base_url must be an explicit loopback HTTP URL")
    _safe_id(ui.get("jwt_environment"), "ui.jwt_environment")


def _run(argv: Sequence[str]) -> str:
    completed = subprocess.run(
        list(argv), check=False, capture_output=True, text=True, shell=False
    )
    if completed.returncode != 0:
        command = " ".join(argv[:3])
        raise PreflightError(f"read-only command failed ({command}), exit={completed.returncode}")
    return completed.stdout


def _docker_rows(argv: Sequence[str]) -> list[dict[str, Any]]:
    try:
        value = json.loads(_run(argv) or "[]")
    except json.JSONDecodeError as exc:
        raise PreflightError("Docker inspection returned invalid JSON") from exc
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise PreflightError("Docker inspection did not return an object array")
    return value


def gather_compose(contract: Mapping[str, Any]) -> dict[str, Any]:
    compose = _mapping(contract["compose"], "compose")
    project = str(compose["project"])
    expected_file = Path(str(compose["file"])).resolve()
    required_services = set(str(item) for item in compose["required_services"])
    ids = [
        line.strip()
        for line in _run(
            [
                "docker",
                "ps",
                "--all",
                "--filter",
                f"label=com.docker.compose.project={project}",
                "--format",
                "{{.ID}}",
            ]
        ).splitlines()
        if line.strip()
    ]
    rows = _docker_rows(["docker", "container", "inspect", *ids]) if ids else []
    by_service: dict[str, dict[str, Any]] = {}
    inventory_failures: list[str] = []
    for row in rows:
        config = _mapping(row.get("Config") or {}, "container Config")
        labels = _mapping(config.get("Labels") or {}, "container labels")
        if str(labels.get("com.docker.compose.oneoff") or "").casefold() == "true":
            continue
        if str(labels.get("com.docker.compose.project") or "") != project:
            inventory_failures.append("container project label mismatch")
            continue
        service = str(labels.get("com.docker.compose.service") or "")
        number = str(labels.get("com.docker.compose.container-number") or "")
        if service not in required_services or number != "1" or service in by_service:
            inventory_failures.append(
                "Compose service inventory is not exactly one canonical container per service"
            )
            continue
        labelled_files = {
            Path(item.strip()).resolve()
            for item in str(labels.get("com.docker.compose.project.config_files") or "").split(",")
            if item.strip()
        }
        if expected_file not in labelled_files:
            inventory_failures.append(f"Compose config-file identity mismatch for service {service}")
        config_hash = str(labels.get("com.docker.compose.config-hash") or "")
        state = _mapping(row.get("State") or {}, f"{service} state")
        if not config_hash or state.get("Running") is not True or str(state.get("Status")) != "running":
            inventory_failures.append(f"Compose service {service} is not current and running")
        mounts = []
        for mount in row.get("Mounts") or []:
            if not isinstance(mount, dict):
                raise PreflightError(f"Compose service {service} has malformed mount data")
            mounts.append(
                {
                    "type": str(mount.get("Type") or ""),
                    "name": str(mount.get("Name") or ""),
                    "source": str(mount.get("Source") or ""),
                    "target": str(mount.get("Destination") or ""),
                    "rw": bool(mount.get("RW")),
                }
            )
        by_service[service] = {
            "container_id": str(row.get("Id") or ""),
            "container_name": str(row.get("Name") or "").lstrip("/"),
            "config_hash": config_hash,
            "image_id": str(row.get("Image") or ""),
            "image_reference": str(config.get("Image") or ""),
            "mounts": mounts,
        }
    missing = sorted(required_services - set(by_service))
    if missing:
        inventory_failures.append(f"Compose runtime is missing required services: {', '.join(missing)}")
    return {
        "project": project,
        "compose_file": str(expected_file),
        "compose_file_sha256": sha256_file(expected_file),
        "services": by_service,
        "inventory_failures": inventory_failures,
    }


def gather_source(contract: Mapping[str, Any]) -> dict[str, Any]:
    root = Path(str(_mapping(contract["source"], "source")["root"])).resolve()
    return {
        "root": str(root),
        "revision": _run(["git", "-C", str(root), "rev-parse", "HEAD"]).strip(),
        "branch": _run(["git", "-C", str(root), "rev-parse", "--abbrev-ref", "HEAD"]).strip(),
        "clean": not bool(_run(["git", "-C", str(root), "status", "--porcelain"]).strip()),
        "tree_sha256": deterministic_source_tree_sha256(root),
    }


def _postgres_container(compose_evidence: Mapping[str, Any]) -> str:
    services = _mapping(compose_evidence.get("services"), "compose services")
    postgres = _mapping(services.get("postgres"), "postgres service")
    return _text(postgres.get("container_id"), "postgres container id")


def gather_database(contract: Mapping[str, Any], compose_evidence: Mapping[str, Any]) -> dict[str, Any]:
    canary = _mapping(contract["canary"], "canary")
    container = _postgres_container(compose_evidence)
    canary_values = {
        field: _safe_id(canary[field], f"canary.{field}")
        for field in ("run_id", "document_id", "version_id", "corpus_id", "tenant_id")
    }
    sql = """
set transaction read only;
select json_build_object(
  'database', current_database(),
  'database_bytes', pg_database_size(current_database()),
  'app_run_events', (select count(*) from public.app_run_events),
  'active_ingest_jobs', (select count(*) from public.ingestion_runs where status in ('queued','running')),
  'active_embed_jobs', (select count(*) from public.ingestion_runs where status = 'parsed'),
  'active_app_runs', (select count(*) from public.app_runs where lower(status::text) not in ('completed','succeeded','failed','cancelled','canceled','stopped')),
  'canary', (
    select json_build_object(
      'run_id', ir.id::text,
      'tenant_id', sd.tenant_id,
      'corpus_id', sd.corpus_id,
      'document_id', sd.id::text,
      'version_id', dv.id::text,
      'current_version_id', sd.current_version_id::text,
      'run_status', ir.status,
      'source_sha256', sd.sha256,
      'logical_nodes', (select count(*) from public.logical_nodes ln where ln.document_version_id = dv.id),
      'retrieval_chunks', (select count(*) from public.retrieval_chunks rc where rc.document_version_id = dv.id and rc.is_active = true)
    )
    from public.ingestion_runs ir
    join public.source_documents sd on sd.id = ir.source_document_id
    join public.document_versions dv on dv.id = ir.document_version_id and dv.source_document_id = sd.id
    where ir.id::text = '{run_id}'
      and sd.id::text = '{document_id}'
      and dv.id::text = '{version_id}'
      and sd.corpus_id = '{corpus_id}'
      and sd.tenant_id = '{tenant_id}'
  )
)::text;
""".format(**canary_values).strip()
    argv = [
        "docker",
        "exec",
        container,
        "sh",
        "-lc",
        'exec psql -X --no-password -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Atq --single-transaction -v ON_ERROR_STOP=1 "$@"',
        "sh",
    ]
    argv.extend(["--command", sql])
    raw = _run(argv).strip()
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise PreflightError("PostgreSQL maintenance probe returned invalid JSON") from exc
    return _mapping(value, "PostgreSQL maintenance evidence")


def gather_queues(contract: Mapping[str, Any], compose_evidence: Mapping[str, Any]) -> dict[str, int]:
    services = _mapping(compose_evidence.get("services"), "compose services")
    redis_service = _mapping(services.get("redis"), "redis service")
    container = _text(redis_service.get("container_id"), "redis container id")
    result: dict[str, int] = {}
    for queue in contract["queues"]:
        queue_name = _safe_id(queue, "queue name")
        raw = _run(
            [
                "docker",
                "exec",
                container,
                "sh",
                "-lc",
                'if [ -n "${REDIS_PASSWORD:-}" ]; then export REDISCLI_AUTH="$REDIS_PASSWORD"; fi; exec redis-cli --raw LLEN "$1"',
                "sh",
                queue_name,
            ]
        ).strip()
        try:
            depth = int(raw)
        except ValueError as exc:
            raise PreflightError(f"Redis returned a non-integer depth for {queue_name}") from exc
        if depth < 0:
            raise PreflightError(f"Redis returned a negative depth for {queue_name}")
        result[queue_name] = depth
    return result


def gather_capacity(contract: Mapping[str, Any], compose_evidence: Mapping[str, Any]) -> dict[str, Any]:
    database = _mapping(contract["database"], "database")
    backup = _mapping(contract["backup"], "backup")
    result: dict[str, Any] = {
        "database_path": str(database["storage_path"]),
        "database_free_bytes": -1,
        "backup_path": str(Path(str(backup["path"])).resolve()),
        "backup_free_bytes": -1,
        "errors": [],
    }
    storage_path = str(database["storage_path"])
    try:
        container = _postgres_container(compose_evidence)
        lines = [
            line.split()
            for line in _run(["docker", "exec", container, "df", "-Pk", storage_path]).splitlines()
            if line.strip()
        ]
        if len(lines) < 2 or len(lines[-1]) < 4:
            raise PreflightError("database filesystem probe returned an invalid result")
        result["database_free_bytes"] = int(lines[-1][3]) * 1024
    except (PreflightError, ValueError) as exc:
        result["errors"].append(f"database capacity probe failed: {exc}")
    backup_path = Path(str(backup["path"])).resolve()
    try:
        if not backup_path.is_dir() or backup_path.is_symlink():
            raise PreflightError("backup path must be an existing real directory")
        result["backup_free_bytes"] = shutil.disk_usage(backup_path).free
    except (OSError, PreflightError) as exc:
        result["errors"].append(f"backup capacity probe failed: {exc}")
    return result


def gather_ui(contract: Mapping[str, Any], environ: Mapping[str, str]) -> dict[str, Any]:
    ui = _mapping(contract["ui"], "ui")
    token_name = str(ui["jwt_environment"])
    token = environ.get(token_name, "").strip()
    if not token:
        raise PreflightError(f"UI status credential environment {token_name} is absent")
    base_url = str(ui["base_url"]).rstrip("/")
    observations: list[dict[str, Any]] = []
    for name, path, active_key in DEFAULT_UI_ENDPOINTS:
        request = urllib.request.Request(
            base_url + path,
            headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                raw = response.read(1024 * 1024 + 1)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise PreflightError(f"UI status probe failed for {name}: {exc.__class__.__name__}") from exc
        if len(raw) > 1024 * 1024:
            raise PreflightError(f"UI status response is too large for {name}")
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise PreflightError(f"UI status response is invalid for {name}") from exc
        payload = _mapping(payload, f"UI status {name}")
        active = payload.get(active_key)
        if active is not None and not isinstance(active, dict):
            raise PreflightError(f"UI active job field is malformed for {name}")
        status = str((active or {}).get("status") or "").casefold()
        is_active = bool(active) and status not in TERMINAL_UI_STATUSES
        observations.append(
            {
                "surface": name,
                "active": is_active,
                "run_id": str((active or {}).get("id") or (active or {}).get("run_id") or ""),
                "status": status or None,
            }
        )
    return {"surfaces": observations}


def gather_model_provenance(contract: Mapping[str, Any]) -> dict[str, Any]:
    expected = _mapping(contract["model_provenance"], "model_provenance")
    path = Path(str(expected["path"]))
    if path.is_symlink() or not path.is_file():
        raise PreflightError("model provenance must be a regular, non-symlink file")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PreflightError("model provenance is not valid JSON") from exc
    models = _list(value, "model provenance")
    normalized: list[dict[str, str]] = []
    for item in models:
        item = _mapping(item, "model provenance item")
        normalized.append(
            {"name": _text(item.get("name"), "model name"), "digest": _text(item.get("digest"), "model digest")}
        )
    return {"sha256": sha256_file(path), "models": normalized}


def gather_secret_presence(contract: Mapping[str, Any], environ: Mapping[str, str]) -> dict[str, Any]:
    secrets = _mapping(contract["secrets"], "secrets")
    environment = [
        {"name": str(name), "present": bool(environ.get(str(name), "").strip())}
        for name in secrets["required_environment"]
    ]
    files = []
    for item in secrets["required_files"]:
        item = _mapping(item, "required secret file")
        path = Path(str(item["path"]))
        present = path.is_file() and not path.is_symlink() and path.stat().st_size > 0
        files.append({"name": str(item["name"]), "present": present})
    return {"environment": environment, "files": files}


def _check(name: str, passed: bool, evidence: Any, failures: list[str]) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "evidence": evidence, "failures": failures}


def evaluate(contract: Mapping[str, Any], evidence: Mapping[str, Any]) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    compose_expected = _mapping(contract["compose"], "compose")
    compose = _mapping(evidence.get("compose"), "compose evidence")
    compose_failures = [str(item) for item in compose.get("inventory_failures") or []]
    if compose.get("project") != compose_expected["project"]:
        compose_failures.append("compose project mismatch")
    if compose.get("compose_file") != str(Path(str(compose_expected["file"])).resolve()):
        compose_failures.append("compose file path mismatch")
    if compose.get("compose_file_sha256") != compose_expected["file_sha256"]:
        compose_failures.append("compose file checksum mismatch")
    services = _mapping(compose.get("services"), "compose service evidence")
    expected_services = set(str(item) for item in compose_expected["required_services"])
    if set(services) != expected_services:
        compose_failures.append("compose service set mismatch")
    for service, item in services.items():
        item = _mapping(item, f"service evidence {service}")
        if not str(item.get("container_id") or "") or not str(item.get("config_hash") or ""):
            compose_failures.append(f"{service} lacks immutable container/config identity")
        if not str(item.get("image_id") or "").startswith("sha256:"):
            compose_failures.append(f"{service} lacks immutable image ID")
    compose_failures = list(dict.fromkeys(compose_failures))
    checks.append(_check("compose_identity", not compose_failures, {
        "project": compose.get("project"),
        "compose_file": compose.get("compose_file"),
        "compose_file_sha256": compose.get("compose_file_sha256"),
        "services": {
            name: {
                "container_id": item.get("container_id"),
                "container_name": item.get("container_name"),
                "config_hash": item.get("config_hash"),
                "image_id": item.get("image_id"),
                "image_reference": item.get("image_reference"),
            }
            for name, item in services.items()
        },
    }, compose_failures))

    volume_failures: list[str] = []
    volume_evidence: dict[str, Any] = {}
    for service, expected in _mapping(compose_expected["volumes"], "volume contract").items():
        raw_item = services.get(service)
        if not isinstance(raw_item, dict):
            volume_failures.append(f"{service} service evidence is unavailable")
            continue
        item = raw_item
        matches = [
            mount for mount in item.get("mounts") or []
            if isinstance(mount, dict) and mount.get("target") == expected["target"]
        ]
        if len(matches) != 1:
            volume_failures.append(f"{service} does not have exactly one expected persistent mount")
            continue
        mount = matches[0]
        volume_evidence[service] = mount
        if mount.get("type") != "volume" or mount.get("name") != expected["name"] or mount.get("rw") is not True:
            volume_failures.append(f"{service} persistent volume mapping mismatch")
    source_root = Path(str(_mapping(contract["source"], "source")["root"])).resolve()
    source_mount_evidence: dict[str, Any] = {}
    for service, expected_target in _mapping(
        compose_expected["source_mounts"], "source mount contract"
    ).items():
        raw_item = services.get(service)
        if not isinstance(raw_item, dict):
            volume_failures.append(f"{service} service evidence is unavailable for source mount")
            continue
        matches = [
            mount for mount in raw_item.get("mounts") or []
            if isinstance(mount, dict) and mount.get("target") == expected_target
        ]
        if len(matches) != 1:
            volume_failures.append(f"{service} does not have exactly one expected source bind mount")
            continue
        mount = matches[0]
        source_mount_evidence[service] = mount
        try:
            source_matches = Path(str(mount.get("source") or "")).resolve() == source_root
        except OSError:
            source_matches = False
        if mount.get("type") != "bind" or not source_matches or mount.get("rw") is not True:
            volume_failures.append(f"{service} source checkout bind mapping mismatch")
    checks.append(_check("persistent_volumes", not volume_failures, {
        "persistent": volume_evidence,
        "source_binds": source_mount_evidence,
    }, volume_failures))

    source_expected = _mapping(contract["source"], "source")
    source = _mapping(evidence.get("source"), "source evidence")
    source_failures = []
    if source.get("root") != str(Path(str(source_expected["root"])).resolve()):
        source_failures.append("source root mismatch")
    for key in ("revision", "branch", "tree_sha256"):
        if source.get(key) != source_expected[key]:
            source_failures.append(f"source {key} mismatch")
    if source.get("clean") is not True:
        source_failures.append("source checkout is dirty")
    checks.append(_check("source_identity", not source_failures, source, source_failures))

    capacity_expected_database = _mapping(contract["database"], "database")
    capacity_expected_backup = _mapping(contract["backup"], "backup")
    capacity = _mapping(evidence.get("capacity"), "capacity evidence")
    capacity_failures = [str(item) for item in capacity.get("errors") or []]
    if int(capacity.get("database_free_bytes") or -1) < int(capacity_expected_database["minimum_free_bytes"]):
        capacity_failures.append("database/WAL path free space is below threshold")
    if int(capacity.get("backup_free_bytes") or -1) < int(capacity_expected_backup["minimum_free_bytes"]):
        capacity_failures.append("backup path free space is below threshold")
    checks.append(_check("storage_capacity", not capacity_failures, capacity, capacity_failures))

    database_expected = _mapping(contract["database"], "database")
    database = _mapping(evidence.get("database"), "database evidence")
    database_failures = []
    database_unavailable = bool(database.get("error"))
    if database_unavailable:
        database_failures.append("database evidence unavailable because its read-only probe failed")
    else:
        if database.get("database") != database_expected["name"]:
            database_failures.append("database identity mismatch")
        if int(database.get("database_bytes") or -1) != int(database_expected["expected_bytes"]):
            database_failures.append("database exact byte size mismatch")
        if int(database.get("app_run_events") or -1) != int(database_expected["app_run_events"]):
            database_failures.append("app_run_events exact count mismatch")
    checks.append(_check("database_identity", not database_failures, {
        key: database.get(key) for key in ("database", "database_bytes", "app_run_events")
    }, database_failures))

    quiescence_failures = []
    active_counts = {
        key: int(database.get(key) or 0)
        for key in ("active_ingest_jobs", "active_embed_jobs", "active_app_runs")
    }
    queues = _mapping(evidence.get("queues"), "queue evidence")
    if database_unavailable:
        quiescence_failures.append("database evidence unavailable because its read-only probe failed")
    elif any(active_counts.values()):
        quiescence_failures.append("PostgreSQL contains active jobs")
    if set(queues) != set(contract["queues"]) or any(int(value) != 0 for value in queues.values()):
        quiescence_failures.append("Redis queues are not exactly present and empty")
    checks.append(_check("job_and_queue_quiescence", not quiescence_failures, {
        "postgres": active_counts, "redis": queues
    }, quiescence_failures))

    ui = _mapping(evidence.get("ui"), "UI evidence")
    surfaces = _list(ui.get("surfaces"), "UI surfaces")
    ui_failures = []
    if ui.get("error"):
        ui_failures.append("UI quiescence evidence unavailable because its read-only probe failed")
    else:
        if {str(item.get("surface")) for item in surfaces if isinstance(item, dict)} != {
            item[0] for item in DEFAULT_UI_ENDPOINTS
        }:
            ui_failures.append("UI status surface set is incomplete")
        active_ui = [item for item in surfaces if isinstance(item, dict) and item.get("active") is True]
        if active_ui:
            ui_failures.append("UI has active jobs or evaluations")
    checks.append(_check("ui_quiescence", not ui_failures, {"surfaces": surfaces}, ui_failures))

    canary_expected = _mapping(contract["canary"], "canary")
    canary = database.get("canary")
    canary_failures = []
    if database_unavailable:
        canary_failures.append("database evidence unavailable because its read-only probe failed")
        canary = {}
    elif not isinstance(canary, dict):
        canary_failures.append("required canary identity was not found")
        canary = {}
    if not database_unavailable:
        for key in ("tenant_id", "corpus_id", "run_id", "document_id", "version_id"):
            if canary.get(key) != canary_expected[key]:
                canary_failures.append(f"canary {key} mismatch")
        if canary.get("current_version_id") != canary_expected["version_id"]:
            canary_failures.append("canary is not the current document version")
        if canary.get("run_status") != "completed":
            canary_failures.append("canary ingestion run is not completed")
        for key in ("logical_nodes", "retrieval_chunks"):
            if int(canary.get(key) or -1) != int(canary_expected[key]):
                canary_failures.append(f"canary {key} exact count mismatch")
        if not SHA256.fullmatch(str(canary.get("source_sha256") or "").lower()):
            canary_failures.append("canary source SHA-256 is absent")
    checks.append(_check("canary_identity", not canary_failures, canary, canary_failures))

    provenance_expected = _mapping(contract["model_provenance"], "model provenance")
    provenance = _mapping(evidence.get("model_provenance"), "model provenance evidence")
    provenance_failures = []
    if provenance.get("sha256") != provenance_expected["sha256"]:
        provenance_failures.append("model provenance checksum mismatch")
    models = _list(provenance.get("models"), "model evidence")
    names = {str(item.get("name")) for item in models if isinstance(item, dict) and item.get("digest")}
    missing_models = sorted(set(provenance_expected["required_models"]) - names)
    if missing_models:
        provenance_failures.append("required model provenance entries are missing")
    checks.append(_check("image_and_model_provenance", not provenance_failures, {
        "container_images_present": bool(services) and all(
            str(item.get("image_id") or "").startswith("sha256:") for item in services.values()
        ),
        "model_provenance_sha256": provenance.get("sha256"),
        "models": models,
    }, provenance_failures))

    secrets = _mapping(evidence.get("secrets"), "secret presence evidence")
    secret_items = [*secrets.get("environment", []), *secrets.get("files", [])]
    secret_failures = [
        f"required external secret input is absent: {item.get('name')}"
        for item in secret_items
        if isinstance(item, dict) and item.get("present") is not True
    ]
    checks.append(_check("external_secret_presence", not secret_failures, secrets, secret_failures))
    return checks


def _error_evidence(name: str, message: str, contract: Mapping[str, Any]) -> dict[str, Any]:
    if name == "compose":
        return {
            "error": message,
            "project": None,
            "compose_file": None,
            "compose_file_sha256": None,
            "services": {},
            "inventory_failures": [message],
        }
    if name == "source":
        return {
            "error": message,
            "root": None,
            "revision": None,
            "branch": None,
            "clean": False,
            "tree_sha256": None,
        }
    if name == "database":
        return {
            "error": message,
            "database": None,
            "database_bytes": -1,
            "app_run_events": -1,
            "active_ingest_jobs": -1,
            "active_embed_jobs": -1,
            "active_app_runs": -1,
            "canary": None,
        }
    if name == "queues":
        return {"error": message}
    if name == "capacity":
        return {"error": message, "database_free_bytes": -1, "backup_free_bytes": -1}
    if name == "ui":
        return {"error": message, "surfaces": []}
    if name == "model_provenance":
        return {"error": message, "sha256": None, "models": []}
    if name == "secrets":
        secrets = _mapping(contract["secrets"], "secrets")
        return {
            "error": message,
            "environment": [
                {"name": str(item), "present": False}
                for item in secrets["required_environment"]
            ],
            "files": [
                {"name": str(item.get("name") or "unknown"), "present": False}
                for item in secrets["required_files"]
                if isinstance(item, dict)
            ],
        }
    return {"error": message}


def collect_evidence(
    contract: Mapping[str, Any],
    *,
    environ: Mapping[str, str] = os.environ,
) -> tuple[dict[str, Any], list[str]]:
    evidence: dict[str, Any] = {}
    collection_failures: list[str] = []

    def collect(name: str, callback: Callable[[], Any]) -> None:
        try:
            evidence[name] = callback()
        except Exception as exc:  # Each failed probe becomes an explicit NO-GO gate.
            message = f"{name} probe failed: {exc.__class__.__name__}: {exc}"
            evidence[name] = _error_evidence(name, message, contract)
            collection_failures.append(message)

    collect("compose", lambda: gather_compose(contract))
    collect("source", lambda: gather_source(contract))
    compose_evidence = evidence.get("compose") or {}
    collect("database", lambda: gather_database(contract, compose_evidence))
    collect("queues", lambda: gather_queues(contract, compose_evidence))
    collect("capacity", lambda: gather_capacity(contract, compose_evidence))
    collect("ui", lambda: gather_ui(contract, environ))
    collect("model_provenance", lambda: gather_model_provenance(contract))
    collect("secrets", lambda: gather_secret_presence(contract, environ))
    return evidence, collection_failures


def build_report(
    contract: Mapping[str, Any],
    evidence: Mapping[str, Any],
    *,
    contract_sha256: str,
    collection_failures: Sequence[str] = (),
    generated_at: str | None = None,
) -> dict[str, Any]:
    try:
        checks = evaluate(contract, evidence)
    except Exception as exc:
        checks = [
            _check(
                "evidence_contract",
                False,
                {},
                [f"evidence evaluation failed: {exc.__class__.__name__}: {exc}"],
            )
        ]
    blockers = [failure for check in checks for failure in check["failures"]]
    blockers.extend(str(item) for item in collection_failures)
    report = {
        "schema": REPORT_SCHEMA,
        "generated_at": generated_at or datetime.now(UTC).isoformat(),
        "mode": "read-only",
        "decision": "GO" if not blockers and all(check["passed"] for check in checks) else "NO-GO",
        "contract_sha256": contract_sha256,
        "checks": checks,
        "blockers": list(dict.fromkeys(blockers)),
        "prohibited_actions_performed": [],
    }
    report["report_sha256"] = hashlib.sha256(canonical_json_bytes(report)).hexdigest()
    return report


def verify_report_checksum(report: Mapping[str, Any]) -> bool:
    copy = dict(report)
    expected = str(copy.pop("report_sha256", ""))
    return bool(SHA256.fullmatch(expected)) and hashlib.sha256(canonical_json_bytes(copy)).hexdigest() == expected


def write_new_report(path: Path, report: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    path.chmod(0o444)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        contract = load_contract(args.contract)
        validate_contract(contract)
        contract_sha256 = sha256_file(args.contract)
        evidence, collection_failures = collect_evidence(contract)
        report = build_report(
            contract,
            evidence,
            contract_sha256=contract_sha256,
            collection_failures=collection_failures,
        )
        if not verify_report_checksum(report):
            raise PreflightError("internal report checksum verification failed")
        write_new_report(args.output, report)
    except (OSError, PreflightError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {
                "decision": report["decision"],
                "report": str(args.output),
                "report_sha256": report["report_sha256"],
            }
        )
    )
    return 0 if report["decision"] == "GO" else 2


if __name__ == "__main__":
    raise SystemExit(main())
