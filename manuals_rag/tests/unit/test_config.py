from pathlib import Path
import os
import subprocess
import sys

import pytest

from manuals_rag_common.config import Settings, _as_bool


REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_PATHS = tuple(
    str(path)
    for path in sorted((REPO_ROOT / "packages").glob("*/src"))
)


def _isolated_settings_environment(**overrides: str) -> dict[str, str]:
    """Import Settings without inheriting deployment feature flags or secrets."""
    environment = {
        key: value
        for key in ("PATH", "LANG", "LC_ALL", "PYTHONHOME")
        if (value := os.environ.get(key)) is not None
    }
    environment["PYTHONPATH"] = os.pathsep.join(PACKAGE_PATHS)
    environment.update(overrides)
    return environment


def _settings_values(expression: str, **environment: str) -> str:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            f"from manuals_rag_common.config import Settings; s=Settings(); print({expression})",
        ],
        check=True,
        capture_output=True,
        text=True,
        env=_isolated_settings_environment(**environment),
    )
    return result.stdout.strip()


def test_ingestion_admission_key_is_explicit_and_bounded() -> None:
    field = Settings.__dataclass_fields__["ingestion_admission_redis_key"]
    assert field.default == "manuals-rag:ingestion-admission:v1"
    with pytest.raises(ValueError, match="INGESTION_ADMISSION_REDIS_KEY"):
        Settings(ingestion_admission_redis_key="contains whitespace")


def test_agentic_retrieval_is_disabled_by_default() -> None:
    assert _settings_values("s.agentic_retrieval_enabled") == "False"


def test_agentic_retrieval_can_be_explicitly_enabled() -> None:
    assert _as_bool("true", False) is True


def test_relevance_model_has_a_four_billion_parameter_floor() -> None:
    assert _settings_values(
        "s.ollama_fast_model",
        INFERENCE_NODE_BROKER_URL="http://node:8767",
        OLLAMA_FAST_MODEL="qwen3.5:0.8b",
    ) == "qwen3.5:9b"
    assert _settings_values(
        "s.ollama_fast_model",
        OLLAMA_FAST_MODEL="qwen3.5:0.8b",
    ) == "qwen3.5:4b"


def test_evidence_call_concurrency_is_bounded() -> None:
    assert _settings_values(
        "s.answer_evidence_max_concurrency",
        ANSWER_EVIDENCE_MAX_CONCURRENCY="8",
    ) == "4"
    assert _settings_values(
        "s.answer_evidence_max_concurrency",
        ANSWER_EVIDENCE_MAX_CONCURRENCY="0",
    ) == "1"
    assert _settings_values(
        "s.ollama_fast_model",
        OLLAMA_FAST_MODEL="qwen3.5:4b",
    ) == "qwen3.5:4b"


def test_production_rejects_small_or_unverifiable_evaluator_models() -> None:
    with pytest.raises(subprocess.CalledProcessError):
        _settings_values(
            "s.ollama_eval_model",
            APP_ENV="production",
            DOCLING_DEVICE="cuda",
            DOCLING_REQUIRE_GPU="true",
            OLLAMA_EVAL_MODEL="qwen3.5:4b",
            OLLAMA_ANSWER_MODEL="qwen3.5:9b",
            OLLAMA_EVAL_QUESTION_MODEL="qwen3.5:27b",
            OLLAMA_EVAL_QUESTION_REVIEWER_MODEL="qwen3.5:9b",
        )
    with pytest.raises(subprocess.CalledProcessError):
        _settings_values(
            "s.ollama_eval_model",
            APP_ENV="production",
            DOCLING_DEVICE="cuda",
            DOCLING_REQUIRE_GPU="true",
            OLLAMA_EVAL_MODEL="local-evaluator",
            OLLAMA_ANSWER_MODEL="qwen3.5:9b",
            OLLAMA_EVAL_QUESTION_MODEL="qwen3.5:27b",
            OLLAMA_EVAL_QUESTION_REVIEWER_MODEL="qwen3.5:9b",
        )


def test_production_requires_independent_evaluator_roles() -> None:
    with pytest.raises(subprocess.CalledProcessError):
        _settings_values(
            "s.ollama_eval_model",
            APP_ENV="production",
            DOCLING_DEVICE="cuda",
            DOCLING_REQUIRE_GPU="true",
            OLLAMA_EVAL_MODEL="qwen3.5:9b",
            OLLAMA_ANSWER_MODEL="qwen3.5:9b",
            OLLAMA_EVAL_QUESTION_MODEL="qwen3.5:27b",
            OLLAMA_EVAL_QUESTION_REVIEWER_MODEL="qwen3.5:9b",
        )
    assert _settings_values(
        "s.ollama_eval_model",
        APP_ENV="production",
        DOCLING_DEVICE="cuda",
        DOCLING_REQUIRE_GPU="true",
        OLLAMA_EVAL_MODEL="qwen3.5:27b",
        OLLAMA_ANSWER_MODEL="qwen3.5:9b",
        OLLAMA_EVAL_QUESTION_MODEL="qwen3.5:27b",
        OLLAMA_EVAL_QUESTION_REVIEWER_MODEL="qwen3.5:9b",
    ) == "qwen3.5:27b"


def test_development_keeps_cpu_docling_and_shared_models_permitted() -> None:
    assert _settings_values(
        "(s.docling_require_gpu, s.docling_device, s.ollama_eval_model)",
        APP_ENV="local",
        DOCLING_DEVICE="cpu",
        DOCLING_REQUIRE_GPU="false",
        OLLAMA_EVAL_MODEL="qwen3.5:4b",
        OLLAMA_ANSWER_MODEL="qwen3.5:4b",
    ) == "(False, 'cpu', 'qwen3.5:4b')"


def test_production_compose_pins_gpu_required_docling_policy() -> None:
    compose = (REPO_ROOT / "infra" / "compose" / "docker-compose.production.yml").read_text(encoding="utf-8")
    assert 'DOCLING_REQUIRE_GPU: "true"' in compose
    assert "DOCLING_DEVICE: cuda" in compose


def test_indexed_bm25_is_opt_in_and_reaches_query_and_index_services() -> None:
    legacy = Settings.__dataclass_fields__["indexed_bm25_enabled"]
    query = Settings.__dataclass_fields__["indexed_bm25_query_enabled"]
    maintenance = Settings.__dataclass_fields__["indexed_bm25_maintenance_enabled"]
    example_environment = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    compose = (REPO_ROOT / "infra" / "compose" / "docker-compose.yml").read_text(encoding="utf-8")

    assert legacy.default is False
    assert query.default is False
    assert maintenance.default is False
    assert "INDEXED_BM25_ENABLED=false" in example_environment
    assert "INDEXED_BM25_QUERY_ENABLED=false" in example_environment
    assert "INDEXED_BM25_MAINTENANCE_ENABLED=false" in example_environment
    # API, shared workers, and the UI-owned maintenance workflow each receive
    # the split controls.
    assert compose.count("INDEXED_BM25_ENABLED: ${INDEXED_BM25_ENABLED:-false}") == 3
    compose_lines = [line.strip() for line in compose.splitlines()]
    assert len([line for line in compose_lines if line.startswith("INDEXED_BM25_QUERY_ENABLED:")]) == 3
    assert len([line for line in compose_lines if line.startswith("INDEXED_BM25_MAINTENANCE_ENABLED:")]) == 3


def test_legacy_bm25_flag_remains_an_umbrella_when_split_flags_are_omitted() -> None:
    assert _settings_values(
        "s.indexed_bm25_query_enabled, s.indexed_bm25_maintenance_enabled",
        INDEXED_BM25_ENABLED="true",
    ) == "True True"


def test_bm25_maintenance_can_be_enabled_without_query_adoption() -> None:
    assert _settings_values(
        "s.indexed_bm25_query_enabled, s.indexed_bm25_maintenance_enabled",
        INDEXED_BM25_ENABLED="false",
        INDEXED_BM25_QUERY_ENABLED="false",
        INDEXED_BM25_MAINTENANCE_ENABLED="true",
    ) == "False True"


def test_example_environment_uses_the_production_embedding_model() -> None:
    configured_default = Settings.__dataclass_fields__["ollama_embed_model"].default
    example_environment = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")

    assert f"OLLAMA_EMBED_MODEL={configured_default}" in example_environment
    assert "nomic-embed-text" not in example_environment


def test_compose_wires_non_secret_release_identity_to_api_and_ui() -> None:
    example_environment = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    compose = (REPO_ROOT / "infra" / "compose" / "docker-compose.yml").read_text(encoding="utf-8")

    for name in (
        "SOURCE_REVISION",
        "SOURCE_BRANCH",
        "SOURCE_DIRTY",
        "SOURCE_CONTENT_SHA256",
        "BUILD_ID",
    ):
        assert f"{name}=\n" in example_environment
        assert compose.count(f"{name}: ${{{name}:-}}") == 2
    assert "APP_ENV: ${APP_ENV:-local}" in compose
