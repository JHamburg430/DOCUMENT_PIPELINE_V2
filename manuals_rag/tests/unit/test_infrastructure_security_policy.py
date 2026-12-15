from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import yaml


ROOT = Path(__file__).resolve().parents[2]
LOCAL_COMPOSE = ROOT / "infra" / "compose" / "docker-compose.yml"
PRODUCTION_COMPOSE = ROOT / "infra" / "compose" / "docker-compose.production.yml"
PRODUCTION_PREFLIGHT = ROOT / "scripts" / "validate_production_infrastructure.py"
preflight_spec = importlib.util.spec_from_file_location(
    "validate_production_infrastructure", PRODUCTION_PREFLIGHT
)
assert preflight_spec and preflight_spec.loader
preflight = importlib.util.module_from_spec(preflight_spec)
preflight_spec.loader.exec_module(preflight)


def _compose(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_local_development_ports_are_loopback_only() -> None:
    compose = _compose(LOCAL_COMPOSE)
    published = [
        str(port)
        for service in compose["services"].values()
        for port in service.get("ports", [])
    ]

    assert published
    assert all(port.startswith("127.0.0.1:") for port in published)


def test_local_ui_uses_server_side_api_credential_and_jwt_sessions() -> None:
    environment = _compose(LOCAL_COMPOSE)["services"]["ui"]["environment"]

    assert "MANUALS_RAG_AUTH_TOKEN" not in environment
    assert environment["MANUALS_RAG_UI_API_TOKEN"]
    assert environment["MANUALS_RAG_UI_JWT_SECRET"]
    assert environment["MANUALS_RAG_UI_UNSAFE_LOCAL"] == "false"


def test_production_publishes_only_intended_loopback_ingress() -> None:
    compose = _compose(PRODUCTION_COMPOSE)
    services = compose["services"]
    published = {name for name, service in services.items() if service.get("ports")}

    assert published == {"api", "ui", "grafana"}
    for name in published:
        assert all(
            str(port).startswith("${INGRESS_BIND_ADDRESS:-127.0.0.1}:")
            for port in services[name]["ports"]
        )
    for name in {"postgres", "redis", "minio", "qdrant", "prometheus", "alertmanager"}:
        assert "ports" not in services[name]


def test_production_isolates_data_and_metrics_networks() -> None:
    compose = _compose(PRODUCTION_COMPOSE)

    assert compose["networks"]["data"]["internal"] is True
    assert compose["networks"]["metrics"]["internal"] is True
    for name in ("postgres", "redis", "minio", "qdrant"):
        assert compose["services"][name]["networks"] == ["data"]
    assert compose["services"]["prometheus"]["networks"] == ["metrics"]
    assert compose["services"]["alertmanager"]["networks"] == ["metrics"]


def test_production_images_are_required_and_have_no_mutable_defaults() -> None:
    compose = _compose(PRODUCTION_COMPOSE)
    for service in compose["services"].values():
        image = str(service["image"])
        assert image.startswith("${") and ":?" in image
        assert ":latest" not in image


def test_production_preflight_enforces_immutable_image_digests() -> None:
    environment = dict(os.environ)
    digest = "a" * 64
    for name in (
        "MANUALS_RAG_IMAGE",
        "PYTHON_BASE_IMAGE",
        "POSTGRES_IMAGE",
        "REDIS_IMAGE",
        "MINIO_IMAGE",
        "QDRANT_IMAGE",
        "PROMETHEUS_IMAGE",
        "ALERTMANAGER_IMAGE",
        "GRAFANA_IMAGE",
    ):
        environment[name] = f"registry.example/{name.lower()}@sha256:{digest}"
    accepted = subprocess.run(
        [sys.executable, str(PRODUCTION_PREFLIGHT), "--images-only"],
        capture_output=True,
        text=True,
        env=environment,
    )
    assert accepted.returncode == 0, accepted.stdout + accepted.stderr

    environment["REDIS_IMAGE"] = "redis:7-alpine"
    rejected = subprocess.run(
        [sys.executable, str(PRODUCTION_PREFLIGHT), "--images-only"],
        capture_output=True,
        text=True,
        env=environment,
    )
    assert rejected.returncode == 2
    assert "REDIS_IMAGE must be an immutable" in rejected.stdout


def test_production_preflight_requires_external_https_webhook_urls(tmp_path) -> None:
    webhook = tmp_path / "alertmanager_critical_webhook_url"
    webhook.write_text("http://127.0.0.1:8080/alerts\n", encoding="utf-8")

    assert preflight._validate_webhook_url(webhook) == [
        "alertmanager_critical_webhook_url must contain one absolute HTTPS URL"
    ]

    webhook.write_text("https://alerts.example.net/manuals-rag\n", encoding="utf-8")
    assert preflight._validate_webhook_url(webhook) == []


def test_production_preflight_requires_exact_distinct_runtime_volume_names() -> None:
    environment = {
        "MANUALS_REDIS_VOLUME_NAME": "manuals-live-redis",
        "MANUALS_PROMETHEUS_VOLUME_NAME": "manuals-live-prometheus",
        "MANUALS_GRAFANA_VOLUME_NAME": "manuals-live-grafana",
    }
    assert preflight.validate_volume_inputs(environment) == []

    environment["MANUALS_GRAFANA_VOLUME_NAME"] = "manuals-live-redis"
    assert "distinct" in " ".join(preflight.validate_volume_inputs(environment))

    environment["MANUALS_GRAFANA_VOLUME_NAME"] = ""
    assert "MANUALS_GRAFANA_VOLUME_NAME" in " ".join(
        preflight.validate_volume_inputs(environment)
    )


def test_production_application_containers_are_non_root_and_restricted() -> None:
    compose = _compose(PRODUCTION_COMPOSE)
    for name in ("api", "ui", "worker-ingest", "worker-embed", "worker-reindex"):
        service = compose["services"][name]
        assert service["user"] == "10001:10001"
        assert service["read_only"] is True
        assert service["cap_drop"] == ["ALL"]
        assert "no-new-privileges:true" in service["security_opt"]
        assert service["tmpfs"]
        assert service["deploy"]["resources"]["limits"]["memory"]


def test_production_compose_requires_tls_and_secret_files() -> None:
    compose = _compose(PRODUCTION_COMPOSE)
    api_environment = compose["services"]["api"]["environment"]

    assert api_environment["POSTGRES_DSN_FILE"] == "/run/secrets/postgres_dsn"
    assert api_environment["REDIS_URL_FILE"] == "/run/secrets/redis_url"
    assert api_environment["QDRANT_URL"].startswith("https://")
    assert api_environment["QDRANT_API_KEY_FILE"] == "/run/secrets/qdrant_api_key"
    assert api_environment["MINIO_SECURE"] == "true"
    assert api_environment["MINIO_PUBLIC_SECURE"] == "true"
    assert api_environment["INFERENCE_GATEWAY_FALLBACK_ENABLED"] == "false"
    assert set(compose["secrets"]) >= {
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
    }


def test_production_alertmanager_is_internal_hardened_and_secret_backed() -> None:
    compose = _compose(PRODUCTION_COMPOSE)
    service = compose["services"]["alertmanager"]

    assert service["user"] == "65534:65534"
    assert service["read_only"] is True
    assert service["cap_drop"] == ["ALL"]
    assert "no-new-privileges:true" in service["security_opt"]
    assert service["networks"] == ["metrics"]
    assert "ports" not in service
    assert set(service["secrets"]) == {
        "alertmanager_critical_webhook_url",
        "alertmanager_warning_webhook_url",
    }
    assert all(str(volume).endswith(":ro") for volume in service["volumes"] if "yml" in str(volume))

    prometheus = compose["services"]["prometheus"]
    assert "alertmanager" in prometheus["depends_on"]


def test_production_dockerfile_drops_root_and_requires_pinned_base_input() -> None:
    dockerfile = (
        ROOT / "infra" / "docker" / "python-service.production.Dockerfile"
    ).read_text(encoding="utf-8")

    assert "ARG PYTHON_BASE_IMAGE" in dockerfile
    assert "FROM ${PYTHON_BASE_IMAGE}" in dockerfile
    assert "USER 10001:10001" in dockerfile
    assert "COPY --chown=10001:10001" in dockerfile


def test_secret_file_settings_are_supported_without_exporting_secret_values(tmp_path) -> None:
    secret = tmp_path / "jwt"
    secret.write_text("s" * 48 + "\n", encoding="utf-8")
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(ROOT / "packages" / "common" / "src")
    environment.pop("AUTH_JWT_SECRET", None)
    environment["AUTH_JWT_SECRET_FILE"] = str(secret)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from manuals_rag_common.config import Settings; print(len(Settings().auth_jwt_secret))",
        ],
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )

    assert result.stdout.strip() == "48"


def test_secret_setting_rejects_ambiguous_direct_and_file_forms(tmp_path) -> None:
    secret = tmp_path / "jwt"
    secret.write_text("s" * 48, encoding="utf-8")
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(ROOT / "packages" / "common" / "src")
    environment["AUTH_JWT_SECRET"] = "direct-value"
    environment["AUTH_JWT_SECRET_FILE"] = str(secret)
    result = subprocess.run(
        [sys.executable, "-c", "import manuals_rag_common.config"],
        capture_output=True,
        text=True,
        env=environment,
    )

    assert result.returncode != 0
    assert "configure only one of AUTH_JWT_SECRET or AUTH_JWT_SECRET_FILE" in result.stderr
