from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


def _positive_int_env(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        value = default
    return max(1, value)


def _env_or_file(name: str, default: str = "") -> str:
    """Read a setting directly or from ``<NAME>_FILE`` (Docker secret style).

    Production compose mounts credentials as files so they are not embedded in
    image layers or exposed in the compose model. Supplying both forms is
    ambiguous and therefore rejected instead of silently choosing one.
    """
    direct = os.getenv(name)
    file_name = os.getenv(f"{name}_FILE")
    if direct is not None and file_name:
        raise ValueError(f"configure only one of {name} or {name}_FILE")
    if file_name:
        try:
            return Path(file_name).read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise ValueError(f"unable to read {name}_FILE") from exc
    return direct if direct is not None else default


def _model_size_billions(model: str) -> float | None:
    """Extract an Ollama-style ``:9b`` size when the tag makes it provable."""
    match = re.search(r"(?:^|:)(\d+(?:\.\d+)?)b(?:$|[-@])", model.strip().lower())
    return float(match.group(1)) if match else None


def _relevance_model_default() -> str:
    """Select a relevance model that meets the minimum quality floor.

    Relevance judgments and evidence ordering are quality-sensitive. Keep the
    gateway deployment on its 9B model, and never allow a known sub-4B model to
    be selected through a stale environment override.
    """
    gateway_enabled = bool(os.getenv("INFERENCE_NODE_BROKER_URL", "").strip())
    fallback = "qwen3.5:9b" if gateway_enabled else "qwen3.5:4b"
    configured = os.getenv("OLLAMA_FAST_MODEL", "").strip()
    if not configured:
        return fallback
    size = _model_size_billions(configured)
    return fallback if size is not None and size < 4 else configured


@dataclass(frozen=True)
class Settings:
    app_env: str = os.getenv("APP_ENV", "local")
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    telemetry_content_mode: str = os.getenv("TELEMETRY_CONTENT_MODE", "metadata").strip().lower()
    telemetry_debug_content_enabled: bool = _as_bool(
        os.getenv("TELEMETRY_DEBUG_CONTENT_ENABLED"), False
    )
    telemetry_retention_hours: int = max(
        1, int(os.getenv("TELEMETRY_RETENTION_HOURS", "24"))
    )
    telemetry_sample_chars: int = int(os.getenv("TELEMETRY_SAMPLE_CHARS", "160"))
    telemetry_max_string_chars: int = int(os.getenv("TELEMETRY_MAX_STRING_CHARS", "512"))
    api_host: str = os.getenv("API_HOST", "0.0.0.0")
    api_port: int = int(os.getenv("API_PORT", "8600"))
    postgres_dsn: str = _env_or_file(
        "POSTGRES_DSN",
        "postgresql://manuals:manuals@postgres:5432/manuals_rag",
    )
    redis_url: str = _env_or_file("REDIS_URL", "redis://redis:6379/0")
    ingestion_admission_redis_key: str = os.getenv(
        "INGESTION_ADMISSION_REDIS_KEY",
        "manuals-rag:ingestion-admission:v1",
    ).strip()
    qdrant_url: str = os.getenv("QDRANT_URL", "http://qdrant:6333")
    qdrant_api_key: str = _env_or_file("QDRANT_API_KEY")
    qdrant_payload_refresh_retries: int = max(
        0, int(os.getenv("QDRANT_PAYLOAD_REFRESH_RETRIES", "3"))
    )
    qdrant_payload_refresh_backoff_seconds: float = max(
        0.0, float(os.getenv("QDRANT_PAYLOAD_REFRESH_BACKOFF_SECONDS", "2"))
    )
    qdrant_query_timeout_seconds: float = max(
        1.0, float(os.getenv("QDRANT_QUERY_TIMEOUT_SECONDS", "60"))
    )
    qdrant_query_retries: int = max(0, int(os.getenv("QDRANT_QUERY_RETRIES", "1")))
    qdrant_query_retry_backoff_seconds: float = max(
        0.0, float(os.getenv("QDRANT_QUERY_RETRY_BACKOFF_SECONDS", "1"))
    )
    # ``INDEXED_BM25_ENABLED`` remains the backwards-compatible umbrella. New
    # deployments should separate maintenance writes from query adoption so a
    # shadow index can stay reconciled without silently changing retrieval.
    indexed_bm25_enabled: bool = _as_bool(os.getenv("INDEXED_BM25_ENABLED"), False)
    indexed_bm25_query_enabled: bool = _as_bool(
        os.getenv("INDEXED_BM25_QUERY_ENABLED"),
        _as_bool(os.getenv("INDEXED_BM25_ENABLED"), False),
    )
    indexed_bm25_maintenance_enabled: bool = _as_bool(
        os.getenv("INDEXED_BM25_MAINTENANCE_ENABLED"),
        _as_bool(os.getenv("INDEXED_BM25_ENABLED"), False),
    )
    retrieval_branch_max_workers: int = max(
        1,
        int(os.getenv("RETRIEVAL_BRANCH_MAX_WORKERS", "4")),
    )
    retrieval_qdrant_max_concurrency: int = max(
        1,
        int(os.getenv("RETRIEVAL_QDRANT_MAX_CONCURRENCY", "2")),
    )
    visual_retrieval_enabled: bool = _as_bool(os.getenv("VISUAL_RETRIEVAL_ENABLED"), False)
    visual_retrieval_model: str = os.getenv("VISUAL_RETRIEVAL_MODEL", "vidore/colSmol-256M")
    visual_retrieval_prefetch_limit: int = int(os.getenv("VISUAL_RETRIEVAL_PREFETCH_LIMIT", "40"))
    visual_retrieval_result_limit: int = int(os.getenv("VISUAL_RETRIEVAL_RESULT_LIMIT", "5"))
    minio_endpoint: str = os.getenv("MINIO_ENDPOINT", "minio:9000")
    minio_public_endpoint: str = os.getenv("MINIO_PUBLIC_ENDPOINT", os.getenv("MINIO_ENDPOINT", "minio:9000"))
    minio_access_key: str = _env_or_file("MINIO_ACCESS_KEY", "minioadmin")
    minio_secret_key: str = _env_or_file("MINIO_SECRET_KEY", "minioadmin")
    minio_region: str = os.getenv("MINIO_REGION", "us-east-1")
    minio_secure: bool = _as_bool(os.getenv("MINIO_SECURE"), False)
    minio_public_secure: bool = _as_bool(os.getenv("MINIO_PUBLIC_SECURE"), minio_secure)
    minio_bucket_originals: str = os.getenv("MINIO_BUCKET_ORIGINALS", "manuals-originals")
    minio_bucket_artifacts: str = os.getenv("MINIO_BUCKET_ARTIFACTS", "manuals-artifacts")
    ingestion_max_file_bytes: int = max(1, int(os.getenv("INGESTION_MAX_FILE_BYTES", str(100 * 1024 * 1024))))
    ingestion_max_batch_bytes: int = max(1, int(os.getenv("INGESTION_MAX_BATCH_BYTES", str(250 * 1024 * 1024))))
    ingestion_max_files_per_request: int = max(1, int(os.getenv("INGESTION_MAX_FILES_PER_REQUEST", "10")))
    ingestion_max_pages: int = max(1, int(os.getenv("INGESTION_MAX_PAGES", "2000")))
    ingestion_max_pdf_objects: int = max(1, int(os.getenv("INGESTION_MAX_PDF_OBJECTS", "250000")))
    ingestion_max_page_dimension_points: float = max(
        1.0, float(os.getenv("INGESTION_MAX_PAGE_DIMENSION_POINTS", "20000"))
    )
    ingestion_max_page_area_points: float = max(
        1.0, float(os.getenv("INGESTION_MAX_PAGE_AREA_POINTS", "100000000"))
    )
    ingestion_max_images_per_page: int = max(
        1, int(os.getenv("INGESTION_MAX_IMAGES_PER_PAGE", "1000"))
    )
    ingestion_max_total_images: int = max(
        1, int(os.getenv("INGESTION_MAX_TOTAL_IMAGES", "25000"))
    )
    parser_timeout_seconds: float = max(1.0, float(os.getenv("PARSER_TIMEOUT_SECONDS", "900")))
    parser_cpu_seconds: int = max(1, int(os.getenv("PARSER_CPU_SECONDS", "840")))
    parser_memory_bytes: int = max(1, int(os.getenv("PARSER_MEMORY_BYTES", str(64 * 1024 * 1024 * 1024))))
    parser_max_open_files: int = max(16, int(os.getenv("PARSER_MAX_OPEN_FILES", "256")))
    parser_max_output_bytes: int = max(1, int(os.getenv("PARSER_MAX_OUTPUT_BYTES", str(512 * 1024 * 1024))))
    parser_max_processes: int = max(1, int(os.getenv("PARSER_MAX_PROCESSES", "64")))
    parser_temp_root: str = os.getenv("PARSER_TEMP_ROOT", "")
    parser_deny_network: bool = _as_bool(os.getenv("PARSER_DENY_NETWORK"), True)
    docling_device: str = os.getenv("DOCLING_DEVICE", "cuda").strip().lower()
    docling_require_gpu: bool = _as_bool(
        os.getenv("DOCLING_REQUIRE_GPU"),
        os.getenv("APP_ENV", "local").strip().lower() in {"prod", "production"},
    )
    parser_require_kernel_network_isolation: bool = _as_bool(
        os.getenv("PARSER_REQUIRE_KERNEL_NETWORK_ISOLATION"), False
    )
    ollama_url: str = os.getenv("OLLAMA_URL", "http://host.docker.internal:11434")
    ollama_embed_url: str = os.getenv(
        "OLLAMA_EMBED_URL",
        os.getenv("OLLAMA_URL", "http://host.docker.internal:11434"),
    )
    ollama_embed_model: str = os.getenv("OLLAMA_EMBED_MODEL", "qwen3-embedding:0.6b")
    ollama_metadata_model: str = os.getenv("OLLAMA_METADATA_MODEL", "qwen3.5:9b")
    ollama_metadata_timeout_seconds: float = float(
        os.getenv("OLLAMA_METADATA_TIMEOUT_SECONDS", "300")
    )
    ollama_metadata_num_batch: int = int(os.getenv("OLLAMA_METADATA_NUM_BATCH", "64"))
    metadata_map_max_concurrency: int = max(
        1, min(int(os.getenv("METADATA_MAP_MAX_CONCURRENCY", "1")), 2)
    )
    metadata_segment_chars: int = max(
        500,
        int(os.getenv("METADATA_SEGMENT_CHARS", "12000")),
    )
    metadata_graph_enrichment_enabled: bool = _as_bool(os.getenv("METADATA_GRAPH_ENRICHMENT_ENABLED"), True)
    metadata_graph_enrichment_timeout_seconds: float = float(os.getenv("METADATA_GRAPH_ENRICHMENT_TIMEOUT_SECONDS", "180"))
    ollama_fast_model: str = _relevance_model_default()
    ollama_retrieval_verifier_model: str = os.getenv(
        "OLLAMA_RETRIEVAL_VERIFIER_MODEL",
        "qwen3.5:9b",
    )
    ollama_retrieval_verifier_num_batch: int = int(
        os.getenv("OLLAMA_RETRIEVAL_VERIFIER_NUM_BATCH", "64")
    )
    ollama_answer_model: str = os.getenv("OLLAMA_ANSWER_MODEL", "qwen3.5:9b")
    ollama_answer_num_predict: int = int(os.getenv("OLLAMA_ANSWER_NUM_PREDICT", "1024"))
    answer_evidence_max_concurrency: int = max(
        1,
        min(int(os.getenv("ANSWER_EVIDENCE_MAX_CONCURRENCY", "3")), 4),
    )
    answer_relevance_candidate_limit: int = max(
        4,
        min(int(os.getenv("ANSWER_RELEVANCE_CANDIDATE_LIMIT", "8")), 12),
    )
    agentic_retrieval_enabled: bool = _as_bool(os.getenv("AGENTIC_RETRIEVAL_ENABLED"), False)
    # Evidence enforcement is fail-closed by default; deployments may only
    # disable it explicitly for local diagnostics.
    agent_evidence_gate_enabled: bool = _as_bool(os.getenv("AGENT_EVIDENCE_GATE_ENABLED"), True)
    agentic_hop_max_concurrency: int = max(
        1,
        int(os.getenv("AGENTIC_HOP_MAX_CONCURRENCY", "2")),
    )
    agentic_verifier_max_concurrency: int = max(
        1,
        int(os.getenv("AGENTIC_VERIFIER_MAX_CONCURRENCY", "2")),
    )
    # Accuracy-first agent runs may need several serialized verification hops.
    # Keep this bounded, but do not let the prior 180-second ceiling terminate
    # a healthy retrieval workflow before it can finish its evidence gate.
    agentic_retrieval_max_seconds: float = float(os.getenv("AGENTIC_RETRIEVAL_MAX_SECONDS", "600"))
    agentic_retrieval_planner_timeout_seconds: float = float(
        os.getenv("AGENTIC_RETRIEVAL_PLANNER_TIMEOUT_SECONDS", "45")
    )
    agentic_retrieval_verifier_timeout_seconds: float = float(
        os.getenv("AGENTIC_RETRIEVAL_VERIFIER_TIMEOUT_SECONDS", "90")
    )
    agentic_retrieval_result_limit: int = int(os.getenv("AGENTIC_RETRIEVAL_RESULT_LIMIT", "10"))
    ollama_eval_model: str = os.getenv("OLLAMA_EVAL_MODEL", os.getenv("OLLAMA_ANSWER_MODEL", "qwen3.5:9b"))
    ollama_eval_question_model: str = os.getenv("OLLAMA_EVAL_QUESTION_MODEL", "qwen3.5:27b")
    ollama_eval_question_reviewer_model: str = os.getenv(
        "OLLAMA_EVAL_QUESTION_REVIEWER_MODEL",
        "qwen3.5:9b",
    )
    ollama_eval_question_review_attempts: int = max(
        1,
        int(os.getenv("OLLAMA_EVAL_QUESTION_REVIEW_ATTEMPTS", "3")),
    )
    ollama_eval_question_generation_failure_budget: int = max(
        1,
        _positive_int_env("OLLAMA_EVAL_QUESTION_GENERATION_FAILURE_BUDGET", 32),
    )
    ollama_eval_question_generation_consecutive_failure_budget: int = max(
        1,
        _positive_int_env("OLLAMA_EVAL_QUESTION_GENERATION_CONSECUTIVE_FAILURE_BUDGET", 8),
    )
    ollama_eval_question_num_ctx: int = int(os.getenv("OLLAMA_EVAL_QUESTION_NUM_CTX", "32768"))
    ollama_eval_question_timeout_seconds: float = float(os.getenv("OLLAMA_EVAL_QUESTION_TIMEOUT_SECONDS", "180"))
    auth_mode: str = os.getenv("AUTH_MODE", "local")
    auth_jwt_secret: str = _env_or_file("AUTH_JWT_SECRET")
    auth_jwt_issuer: str = os.getenv("AUTH_JWT_ISSUER", "")
    auth_jwt_audience: str = os.getenv("AUTH_JWT_AUDIENCE", "")
    auth_jwt_clock_skew_seconds: int = max(0, int(os.getenv("AUTH_JWT_CLOCK_SKEW_SECONDS", "30")))
    cors_allowed_origins: tuple[str, ...] = tuple(
        origin.strip()
        for origin in os.getenv("CORS_ALLOWED_ORIGINS", "*").split(",")
        if origin.strip()
    )
    rate_limit_enabled: bool = _as_bool(os.getenv("RATE_LIMIT_ENABLED"), True)
    rate_limit_requests: int = max(1, int(os.getenv("RATE_LIMIT_REQUESTS", "120")))
    rate_limit_window_seconds: int = max(1, int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60")))
    local_admin_token: str = os.getenv("LOCAL_ADMIN_TOKEN", "admin-token")
    local_operator_token: str = os.getenv("LOCAL_OPERATOR_TOKEN", "operator-token")
    local_end_user_token: str = os.getenv("LOCAL_END_USER_TOKEN", "user-token")
    local_auditor_token: str = os.getenv("LOCAL_AUDITOR_TOKEN", "auditor-token")
    default_tenant_id: str = os.getenv("DEFAULT_TENANT_ID", "local-tenant")
    default_corpus_id: str = os.getenv("DEFAULT_CORPUS_ID", "manuals_vendor_keyence")
    haystack_rerank_model: str = os.getenv(
        "HAYSTACK_RERANK_MODEL",
        "cross-encoder/ms-marco-MiniLM-L-12-v2",
    )
    haystack_rerank_device: str = os.getenv("HAYSTACK_RERANK_DEVICE", "auto")
    # Accuracy and operational safety: never silently run the reranker on CPU.
    # A missing GPU must fail the retrieval/evaluation job so the deployment
    # can be repaired instead of producing degraded or indefinitely slow runs.
    haystack_rerank_require_gpu: bool = _as_bool(os.getenv("HAYSTACK_RERANK_REQUIRE_GPU"), True)
    haystack_rerank_top_k: int = int(os.getenv("HAYSTACK_RERANK_TOP_K", "12"))
    # Qwen3 reranking pads each batch to its longest passage. Keep batches
    # small enough for the GPU while still allowing the reranker to remain
    # fully GPU-backed; the reranker can reduce this further on OOM.
    haystack_rerank_batch_size: int = max(1, int(os.getenv("HAYSTACK_RERANK_BATCH_SIZE", "4")))

    def __post_init__(self) -> None:
        if (
            not self.ingestion_admission_redis_key
            or len(self.ingestion_admission_redis_key) > 200
            or any(char.isspace() for char in self.ingestion_admission_redis_key)
        ):
            raise ValueError("INGESTION_ADMISSION_REDIS_KEY must be 1-200 non-whitespace characters")
        if self.telemetry_content_mode not in {"metadata", "redacted", "raw"}:
            raise ValueError("TELEMETRY_CONTENT_MODE must be metadata, redacted, or raw")
        if self.telemetry_content_mode != "metadata" and not self.telemetry_debug_content_enabled:
            raise ValueError(
                "TELEMETRY_DEBUG_CONTENT_ENABLED=true is required for content telemetry"
            )
        if self.app_env.strip().lower() in {"prod", "production"} and self.telemetry_content_mode == "raw":
            raise ValueError("raw-content telemetry is forbidden in production")
        if self.app_env.strip().lower() in {"prod", "production"}:
            if not self.docling_require_gpu or self.docling_device == "cpu":
                raise ValueError(
                    "production requires DOCLING_REQUIRE_GPU=true and a non-CPU DOCLING_DEVICE"
                )
            evaluator_size = _model_size_billions(self.ollama_eval_model)
            reviewer_size = _model_size_billions(self.ollama_eval_question_reviewer_model)
            if evaluator_size is None or evaluator_size < 9:
                raise ValueError(
                    "production evaluator model must expose an Ollama size tag of at least 9b"
                )
            if reviewer_size is None or reviewer_size < 9:
                raise ValueError(
                    "production question-reviewer model must expose an Ollama size tag of at least 9b"
                )
            if self.ollama_eval_model.strip() == self.ollama_answer_model.strip():
                raise ValueError(
                    "production evaluator model must be independent of the answer model"
                )
            if self.ollama_eval_question_reviewer_model.strip() == self.ollama_eval_question_model.strip():
                raise ValueError(
                    "production question-reviewer model must be independent of the question generator"
                )
        if not 0 <= self.telemetry_sample_chars <= 512:
            raise ValueError("TELEMETRY_SAMPLE_CHARS must be between 0 and 512")
        if not 64 <= self.telemetry_max_string_chars <= 4096:
            raise ValueError("TELEMETRY_MAX_STRING_CHARS must be between 64 and 4096")


settings = Settings()
