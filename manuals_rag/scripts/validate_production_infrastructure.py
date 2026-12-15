#!/usr/bin/env python3
"""Fail-closed, read-only preflight for production Compose release inputs."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import stat
from urllib.parse import urlsplit


IMAGE_VARIABLES = (
    "MANUALS_RAG_IMAGE",
    "PYTHON_BASE_IMAGE",
    "POSTGRES_IMAGE",
    "REDIS_IMAGE",
    "MINIO_IMAGE",
    "QDRANT_IMAGE",
    "PROMETHEUS_IMAGE",
    "ALERTMANAGER_IMAGE",
    "GRAFANA_IMAGE",
)
SECRET_FILES = (
    "postgres_password",
    "postgres_dsn",
    "redis_password",
    "redis_url",
    "qdrant_api_key",
    "minio_access_key",
    "minio_secret_key",
    "auth_jwt_secret",
    "ui_api_token",
    "grafana_admin_password",
    "alertmanager_critical_webhook_url",
    "alertmanager_warning_webhook_url",
)
TLS_FILES = (
    "ca.crt",
    "postgres.crt",
    "postgres.key",
    "redis.crt",
    "redis.key",
    "minio.crt",
    "minio.key",
    "qdrant.crt",
    "qdrant.key",
)
WEBHOOK_URL_FILES = (
    "alertmanager_critical_webhook_url",
    "alertmanager_warning_webhook_url",
)
_DIGEST_REFERENCE = re.compile(r"^[^\s@]+@sha256:[0-9a-f]{64}$")
_VOLUME_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
VOLUME_VARIABLES = (
    "MANUALS_REDIS_VOLUME_NAME",
    "MANUALS_PROMETHEUS_VOLUME_NAME",
    "MANUALS_GRAFANA_VOLUME_NAME",
)


def validate_images(environment: dict[str, str]) -> list[str]:
    failures: list[str] = []
    for name in IMAGE_VARIABLES:
        value = environment.get(name, "").strip()
        if not _DIGEST_REFERENCE.fullmatch(value):
            failures.append(f"{name} must be an immutable name@sha256:<64-hex> reference")
    return failures


def validate_volume_inputs(environment: dict[str, str]) -> list[str]:
    failures: list[str] = []
    values: list[str] = []
    for name in VOLUME_VARIABLES:
        value = environment.get(name, "").strip()
        if not _VOLUME_NAME.fullmatch(value):
            failures.append(f"{name} must contain one exact Docker volume name")
        values.append(value)
    if len({value for value in values if value}) != len(values):
        failures.append("runtime persistence volume names must be non-empty and distinct")
    return failures


def _validate_private_directory(path: Path, *, label: str) -> list[str]:
    if not path.is_dir() or path.is_symlink():
        return [f"{label} must be a real directory"]
    mode = stat.S_IMODE(path.stat().st_mode)
    return [] if mode & 0o077 == 0 else [f"{label} must not be group/world accessible"]


def _validate_material(path: Path, *, private: bool) -> list[str]:
    if not path.is_file() or path.is_symlink():
        return [f"required material is missing or symlinked: {path.name}"]
    if path.stat().st_size <= 0:
        return [f"required material is empty: {path.name}"]
    if private and stat.S_IMODE(path.stat().st_mode) & 0o077:
        return [f"private material must use mode 0600 or stricter: {path.name}"]
    return []


def _validate_webhook_url(path: Path) -> list[str]:
    try:
        value = path.read_text(encoding="utf-8").strip()
    except OSError:
        return []  # The material validator reports missing or unreadable files.
    parsed = urlsplit(value)
    if parsed.scheme != "https" or not parsed.hostname:
        return [f"{path.name} must contain one absolute HTTPS URL"]
    if parsed.username or parsed.password or parsed.fragment:
        return [f"{path.name} must not contain URL userinfo or a fragment"]
    if parsed.hostname in {"localhost", "127.0.0.1", "::1"}:
        return [f"{path.name} must not target loopback in production"]
    return []


def validate_material(environment: dict[str, str]) -> list[str]:
    failures: list[str] = []
    secret_root = environment.get("SECRETS_DIR", "").strip()
    tls_root = environment.get("TLS_DIR", "").strip()
    if not secret_root:
        failures.append("SECRETS_DIR is required")
    if not tls_root:
        failures.append("TLS_DIR is required")
    if failures:
        return failures
    secret_dir = Path(secret_root)
    tls_dir = Path(tls_root)
    failures.extend(_validate_private_directory(secret_dir, label="SECRETS_DIR"))
    failures.extend(_validate_private_directory(tls_dir, label="TLS_DIR"))
    if not failures:
        for name in SECRET_FILES:
            failures.extend(_validate_material(secret_dir / name, private=True))
        for name in WEBHOOK_URL_FILES:
            failures.extend(_validate_webhook_url(secret_dir / name))
        for name in TLS_FILES:
            failures.extend(_validate_material(tls_dir / name, private=name.endswith(".key")))
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--images-only",
        action="store_true",
        help="validate immutable image references without reading deployment material",
    )
    args = parser.parse_args()
    environment = dict(os.environ)
    failures = validate_images(environment)
    if not args.images_only:
        failures.extend(validate_volume_inputs(environment))
        failures.extend(validate_material(environment))
    if failures:
        for failure in failures:
            print(f"ERROR: {failure}")
        return 2
    print("Production infrastructure preflight passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
