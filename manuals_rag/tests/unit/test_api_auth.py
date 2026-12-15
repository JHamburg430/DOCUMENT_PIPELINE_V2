import base64
import hashlib
import hmac
import json
import time
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from apps.api import main as api_main
from apps.api.main import app
from manuals_rag_permissions import auth as auth_module


client = TestClient(app)


def test_search_requires_authentication():
    response = client.post("/search", json={"query": "test", "corpus_ids": ["manuals_vendor_keyence"]})
    assert response.status_code == 401


def test_version_exposes_runtime_provenance_without_credentials(monkeypatch):
    monkeypatch.setenv("SOURCE_REVISION", "revision-under-test")
    monkeypatch.setenv("SOURCE_BRANCH", "branch-under-test")
    monkeypatch.setenv("SOURCE_DIRTY", "false")
    monkeypatch.setenv("BUILD_ID", "build-under-test")
    monkeypatch.setattr(api_main, "_deterministic_source_tree_sha256", lambda _root: "a" * 64)
    monkeypatch.setattr(api_main, "_source_git_output", lambda *_args: "")

    response = client.get("/version")

    assert response.status_code == 200
    assert response.json()["service"] == "manuals-rag-api"
    assert response.json()["revision"] == "revision-under-test"
    assert response.json()["branch"] == "branch-under-test"
    assert response.json()["dirty"] is False
    assert response.json()["build_id"] == "build-under-test"
    assert response.json()["content_sha256"] == "a" * 64
    assert response.json()["content_hash_kind"] == "source_tree_sha256"
    assert response.headers["x-request-id"]


def test_version_uses_non_null_content_identity_without_git_or_release_env(monkeypatch):
    for name in ("SOURCE_REVISION", "SOURCE_BRANCH", "SOURCE_DIRTY", "BUILD_ID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(api_main, "_deterministic_source_tree_sha256", lambda _root: "b" * 64)
    monkeypatch.setattr(api_main, "_source_git_output", lambda *_args: "")

    response = client.get("/version")

    assert response.status_code == 200
    assert response.json() == {
        "service": "manuals-rag-api",
        "revision": f"tree-sha256:{'b' * 64}",
        "branch": "workspace-tree",
        "dirty": True,
        "build_id": f"source-tree:{'b' * 64}",
        "content_sha256": "b" * 64,
        "content_hash_kind": "source_tree_sha256",
    }


def test_source_tree_hash_is_deterministic_and_excludes_runtime_state(tmp_path: Path) -> None:
    (tmp_path / "packages").mkdir()
    source = tmp_path / "packages" / "module.py"
    source.write_text("value = 1\n", encoding="utf-8")
    (tmp_path / "test_reports").mkdir()
    report = tmp_path / "test_reports" / "live.json"
    report.write_text('{"status":"running"}\n', encoding="utf-8")

    first = api_main._deterministic_source_tree_sha256(tmp_path)
    report.write_text('{"status":"completed"}\n', encoding="utf-8")
    second = api_main._deterministic_source_tree_sha256(tmp_path)
    source.write_text("value = 2\n", encoding="utf-8")
    third = api_main._deterministic_source_tree_sha256(tmp_path)

    assert first == second
    assert third != second


def test_request_id_is_preserved_for_auditable_calls():
    response = client.get("/version", headers={"X-Request-ID": "trace-test-42"})

    assert response.status_code == 200
    assert response.headers["x-request-id"] == "trace-test-42"


def test_rate_limiter_fails_closed_in_production_when_redis_is_unavailable(monkeypatch):
    monkeypatch.setattr(
        api_main,
        "settings",
        replace(api_main.settings, app_env="production", rate_limit_enabled=True),
    )
    monkeypatch.setattr(api_main, "redis_client", lambda: (_ for _ in ()).throw(RuntimeError("redis")))

    response = client.post(
        "/search",
        headers={"Authorization": "Bearer user-token"},
        json={"query": "test", "corpus_ids": ["manuals_vendor_keyence"]},
    )

    assert response.status_code == 503
    assert response.json() == {"detail": "Rate-limit service unavailable."}


def test_rate_limiter_rejects_requests_over_the_fixed_window(monkeypatch):
    class Pipeline:
        def incr(self, _key):
            return self

        def expire(self, _key, _seconds):
            return self

        def execute(self):
            return [121, True]

    class FakeRedis:
        def pipeline(self, transaction=True):
            assert transaction is True
            return Pipeline()

    monkeypatch.setattr(api_main, "redis_client", lambda: FakeRedis())
    response = client.post(
        "/search",
        headers={"Authorization": "Bearer user-token"},
        json={"query": "test", "corpus_ids": ["manuals_vendor_keyence"]},
    )

    assert response.status_code == 429
    assert response.headers["retry-after"] == "60"


def test_production_startup_rejects_local_bootstrap_defaults(monkeypatch):
    monkeypatch.setattr(
        api_main,
        "settings",
        replace(api_main.settings, app_env="production"),
    )

    with pytest.raises(RuntimeError, match="Unsafe production configuration"):
        api_main._validate_production_configuration()


def test_production_startup_rejects_missing_release_provenance(monkeypatch):
    safe_settings = replace(
        api_main.settings,
        app_env="production",
        auth_mode="jwt_hs256",
        auth_jwt_secret="x" * 48,
        auth_jwt_issuer="https://identity.example",
        auth_jwt_audience="manuals-rag",
        postgres_dsn=(
            "postgresql://manuals:correct-horse-battery-staple@postgres:5432/manuals_rag"
            "?sslmode=verify-full"
        ),
        redis_url="rediss://:correct-horse-battery-staple@redis:6379/0",
        qdrant_url="https://qdrant:6333",
        qdrant_api_key="q" * 48,
        minio_access_key="production-access-key",
        minio_secret_key="m" * 48,
        minio_secure=True,
        minio_public_secure=True,
        ollama_url="https://inference.example",
        ollama_embed_url="https://inference.example",
        default_tenant_id="tenant-1",
        local_admin_token="not-default-admin",
        local_operator_token="not-default-operator",
        local_end_user_token="not-default-user",
        local_auditor_token="not-default-auditor",
        agentic_retrieval_enabled=False,
        agent_evidence_gate_enabled=True,
        cors_allowed_origins=("https://manuals.example",),
    )
    monkeypatch.setattr(api_main, "settings", safe_settings)
    for name in (
        "SOURCE_REVISION",
        "SOURCE_BRANCH",
        "SOURCE_DIRTY",
        "SOURCE_CONTENT_SHA256",
        "BUILD_ID",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(api_main, "_deterministic_source_tree_sha256", lambda _root: "c" * 64)
    monkeypatch.setattr(api_main, "_source_git_output", lambda *_args: "")

    with pytest.raises(RuntimeError, match="release provenance must define"):
        api_main._validate_production_configuration()


def test_production_startup_accepts_clean_release_bound_to_mounted_tree(monkeypatch):
    safe_settings = replace(
        api_main.settings,
        app_env="production",
        auth_mode="jwt_hs256",
        auth_jwt_secret="x" * 48,
        auth_jwt_issuer="https://identity.example",
        auth_jwt_audience="manuals-rag",
        postgres_dsn=(
            "postgresql://manuals:correct-horse-battery-staple@postgres:5432/manuals_rag"
            "?sslmode=verify-full"
        ),
        redis_url="rediss://:correct-horse-battery-staple@redis:6379/0",
        qdrant_url="https://qdrant:6333",
        qdrant_api_key="q" * 48,
        minio_access_key="production-access-key",
        minio_secret_key="m" * 48,
        minio_secure=True,
        minio_public_secure=True,
        ollama_url="https://inference.example",
        ollama_embed_url="https://inference.example",
        default_tenant_id="tenant-1",
        local_admin_token="not-default-admin",
        local_operator_token="not-default-operator",
        local_end_user_token="not-default-user",
        local_auditor_token="not-default-auditor",
        agentic_retrieval_enabled=False,
        agent_evidence_gate_enabled=True,
        cors_allowed_origins=("https://manuals.example",),
    )
    monkeypatch.setattr(api_main, "settings", safe_settings)
    monkeypatch.setenv("SOURCE_REVISION", "0123456789abcdef")
    monkeypatch.setenv("SOURCE_BRANCH", "release/2026-10-21")
    monkeypatch.setenv("SOURCE_DIRTY", "false")
    monkeypatch.setenv("SOURCE_CONTENT_SHA256", "d" * 64)
    monkeypatch.setenv("BUILD_ID", "deploy-20261021-1")
    monkeypatch.setenv("INFERENCE_NODE_BROKER_URL", "https://node-broker.example")
    monkeypatch.setenv("INFERENCE_GATEWAY_FALLBACK_ENABLED", "false")
    monkeypatch.setattr(api_main, "_deterministic_source_tree_sha256", lambda _root: "d" * 64)
    monkeypatch.setattr(api_main, "_source_git_output", lambda *_args: "")

    api_main._validate_production_configuration()


def test_production_startup_rejects_source_tree_hash_mismatch(monkeypatch):
    safe_settings = replace(
        api_main.settings,
        app_env="production",
        auth_mode="jwt_hs256",
        auth_jwt_secret="x" * 48,
        auth_jwt_issuer="https://identity.example",
        auth_jwt_audience="manuals-rag",
        postgres_dsn=(
            "postgresql://manuals:correct-horse-battery-staple@postgres:5432/manuals_rag"
            "?sslmode=verify-full"
        ),
        redis_url="rediss://:correct-horse-battery-staple@redis:6379/0",
        qdrant_url="https://qdrant:6333",
        qdrant_api_key="q" * 48,
        minio_access_key="production-access-key",
        minio_secret_key="m" * 48,
        minio_secure=True,
        minio_public_secure=True,
        ollama_url="https://inference.example",
        ollama_embed_url="https://inference.example",
        default_tenant_id="tenant-1",
        local_admin_token="not-default-admin",
        local_operator_token="not-default-operator",
        local_end_user_token="not-default-user",
        local_auditor_token="not-default-auditor",
        agentic_retrieval_enabled=False,
        agent_evidence_gate_enabled=True,
        cors_allowed_origins=("https://manuals.example",),
    )
    monkeypatch.setattr(api_main, "settings", safe_settings)
    monkeypatch.setenv("SOURCE_REVISION", "0123456789abcdef")
    monkeypatch.setenv("SOURCE_BRANCH", "release/2026-10-21")
    monkeypatch.setenv("SOURCE_DIRTY", "false")
    monkeypatch.setenv("SOURCE_CONTENT_SHA256", "e" * 64)
    monkeypatch.setenv("BUILD_ID", "deploy-20261021-1")
    monkeypatch.setattr(api_main, "_deterministic_source_tree_sha256", lambda _root: "f" * 64)
    monkeypatch.setattr(api_main, "_source_git_output", lambda *_args: "")

    with pytest.raises(RuntimeError, match="does not match the mounted source tree"):
        api_main._validate_production_configuration()


def test_hs256_jwt_auth_maps_subject_role_and_tenant(monkeypatch):
    secret = "test-secret"
    monkeypatch.setattr(
        auth_module,
        "settings",
        replace(
            auth_module.settings,
            auth_mode="jwt_hs256",
            auth_jwt_secret=secret,
            auth_jwt_issuer="issuer",
            auth_jwt_audience="manuals-rag",
        ),
    )
    encode = lambda value: base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")
    header = encode(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
    payload = encode(json.dumps({
        "sub": "employee-42",
        "role": "end_user",
        "tenant_id": "tenant-42",
        "iss": "issuer",
        "aud": "manuals-rag",
        "exp": time.time() + 60,
    }).encode())
    signing_input = f"{header}.{payload}".encode("ascii")
    signature = encode(hmac.new(secret.encode(), signing_input, hashlib.sha256).digest())
    principal = auth_module._jwt_hs256_principal(f"{header}.{payload}.{signature}")

    assert principal.subject == "employee-42"
    assert principal.role == "end_user"
    assert principal.tenant_id == "tenant-42"


def test_readiness_fails_closed_without_backing_services(monkeypatch):
    monkeypatch.setattr(api_main, "fetch_one", lambda _query: (_ for _ in ()).throw(RuntimeError("db")))
    monkeypatch.setattr(api_main.httpx, "Client", lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("qdrant")))
    monkeypatch.setattr(api_main, "redis_client", lambda: type("RedisProbe", (), {"ping": lambda self: (_ for _ in ()).throw(RuntimeError("redis"))})())
    monkeypatch.setattr(api_main, "reranker_residency_status", lambda: "unavailable")
    monkeypatch.setattr(api_main, "reranker_gpu_status", lambda: "unavailable")

    response = client.get("/ready")

    assert response.status_code == 503
    assert response.json() == {
        "status": "not_ready",
        "checks": {
            "postgres": "unavailable", "qdrant": "unavailable", "redis": "unavailable",
            "reranker": "unavailable", "reranker_gpu": "unavailable", "embedding_model": "unavailable",
            "retrieval_verifier": "unavailable", "answer_model": "unavailable",
            "evaluator_model": "unavailable", "question_generator": "unavailable",
            "question_reviewer": "unavailable", "docling_gpu_policy": "ok",
        },
    }


def test_ingestion_run_requires_privileged_role():
    response = client.get("/ingestion-runs/not-a-real-run", headers={"Authorization": "Bearer user-token"})
    assert response.status_code == 403


def test_search_rejects_corpus_outside_principal_tenant(monkeypatch):
    monkeypatch.setattr(api_main, "fetch_all", lambda _query, _params: [])

    response = client.post(
        "/search",
        headers={"Authorization": "Bearer user-token"},
        json={"query": "test", "corpus_ids": ["other-tenant-corpus"]},
    )

    assert response.status_code == 403
    assert response.json() == {"detail": "Requested corpus is not authorized."}


@pytest.mark.parametrize("role", ["admin", "operator", "auditor"])
@pytest.mark.parametrize("permissions", [{}, None, "{}"])
def test_legacy_corpus_without_roles_is_privileged_only(monkeypatch, role, permissions):
    monkeypatch.setattr(
        api_main,
        "fetch_all",
        lambda *_args: [{"id": "legacy", "permissions_json": permissions}],
    )

    api_main._authorize_corpus_scope(
        api_main.Principal(subject=role, role=role, tenant_id="tenant-1"),
        ["legacy"],
    )


def test_legacy_corpus_without_roles_rejects_end_user(monkeypatch):
    monkeypatch.setattr(api_main, "fetch_all", lambda *_args: [{"id": "legacy", "permissions_json": {}}])

    with pytest.raises(api_main.HTTPException) as error:
        api_main._authorize_corpus_scope(
            api_main.Principal(subject="user", role="end_user", tenant_id="tenant-1"),
            ["legacy"],
        )

    assert error.value.status_code == 403
    assert error.value.detail == "Requested corpus is not authorized."


def test_explicit_corpus_roles_are_authoritative(monkeypatch):
    monkeypatch.setattr(
        api_main,
        "fetch_all",
        lambda *_args: [{"id": "public", "permissions_json": {"roles": ["end_user"]}}],
    )

    api_main._authorize_corpus_scope(
        api_main.Principal(subject="user", role="end_user", tenant_id="tenant-1"),
        ["public"],
    )
    with pytest.raises(api_main.HTTPException) as error:
        api_main._authorize_corpus_scope(
            api_main.Principal(subject="admin", role="admin", tenant_id="tenant-1"),
            ["public"],
        )
    assert error.value.status_code == 403


@pytest.mark.parametrize(
    "permissions",
    [
        {"roles": []},
        {"roles": "end_user"},
        {"roles": ["unknown"]},
        "{malformed",
        "null",
        [],
    ],
)
def test_invalid_corpus_role_policy_fails_closed(monkeypatch, permissions):
    monkeypatch.setattr(
        api_main,
        "fetch_all",
        lambda *_args: [{"id": "broken", "permissions_json": permissions}],
    )

    with pytest.raises(api_main.HTTPException) as error:
        api_main._authorize_corpus_scope(
            api_main.Principal(subject="admin", role="admin", tenant_id="tenant-1"),
            ["broken"],
        )

    assert error.value.status_code == 403
    assert error.value.detail == "Requested corpus is not authorized."


def test_multi_corpus_authorization_is_all_or_nothing(monkeypatch):
    monkeypatch.setattr(
        api_main,
        "fetch_all",
        lambda *_args: [
            {"id": "public", "permissions_json": {"roles": ["end_user"]}},
            {"id": "internal", "permissions_json": {"roles": ["operator"]}},
        ],
    )

    with pytest.raises(api_main.HTTPException) as error:
        api_main._authorize_corpus_scope(
            api_main.Principal(subject="user", role="end_user", tenant_id="tenant-1"),
            ["public", "internal"],
        )

    assert error.value.status_code == 403
    assert error.value.detail == "Requested corpus is not authorized."


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        ("/query", {"query": "test", "corpus_ids": ["legacy"]}),
        ("/query/stream", {"query": "test", "corpus_ids": ["legacy"], "retrieval_orchestrator": "langgraph_agent"}),
        ("/agent/stream", {"query": "test", "corpus_ids": ["legacy"]}),
        ("/search", {"query": "test", "corpus_ids": ["legacy"]}),
    ],
)
def test_retrieval_routes_enforce_corpus_roles_before_execution(monkeypatch, path, payload):
    monkeypatch.setattr(api_main, "settings", replace(api_main.settings, agentic_retrieval_enabled=True))
    monkeypatch.setattr(api_main, "fetch_all", lambda *_args: [{"id": "legacy", "permissions_json": {}}])

    response = client.post(path, headers={"Authorization": "Bearer user-token"}, json=payload)

    assert response.status_code == 403
    assert response.json() == {"detail": "Requested corpus is not authorized."}


@pytest.mark.parametrize("path", ["/explain-retrieval", "/debug/query", "/debug/query-stream", "/debug/query-runs"])
def test_privileged_query_routes_enforce_explicit_corpus_roles(monkeypatch, path):
    monkeypatch.setattr(
        api_main,
        "fetch_all",
        lambda *_args: [{"id": "admin-only", "permissions_json": {"roles": ["admin"]}}],
    )

    response = client.post(
        path,
        headers={"Authorization": "Bearer operator-token"},
        json={"query": "test", "corpus_ids": ["admin-only"]},
    )

    assert response.status_code == 403
    assert response.json() == {"detail": "Requested corpus is not authorized."}


@pytest.mark.parametrize(
    "path",
    [
        "/documents/doc-1",
        "/documents/doc-1/source",
        "/documents/doc-1/source/page-image?page=1",
        "/documents/doc-1/versions",
    ],
)
def test_direct_document_routes_enforce_document_corpus_roles(monkeypatch, path):
    monkeypatch.setattr(
        api_main,
        "fetch_one",
        lambda *_args: {
            "id": "doc-1",
            "corpus_id": "legacy",
            "tenant_id": "tenant-1",
            "storage_uri": "s3://documents/doc-1.pdf",
        },
    )
    monkeypatch.setattr(api_main, "fetch_all", lambda *_args: [{"id": "legacy", "permissions_json": {}}])

    response = client.get(path, headers={"Authorization": "Bearer user-token"})

    assert response.status_code == 403
    assert response.json() == {"detail": "Requested corpus is not authorized."}


@pytest.mark.parametrize(
    "path",
    ["/debug/documents/doc-1", "/debug/documents/doc-1/metadata"],
)
def test_direct_debug_document_routes_enforce_document_corpus_roles(monkeypatch, path):
    monkeypatch.setattr(api_main, "fetch_one", lambda *_args: {"corpus_id": "admin-only"})
    monkeypatch.setattr(
        api_main,
        "fetch_all",
        lambda *_args: [
            {"id": "admin-only", "permissions_json": {"roles": ["admin"]}}
        ],
    )

    response = client.get(path, headers={"Authorization": "Bearer operator-token"})

    assert response.status_code == 403
    assert response.json() == {"detail": "Requested corpus is not authorized."}


def test_search_returns_redacted_503_when_authorization_store_is_unavailable(monkeypatch):
    monkeypatch.setattr(api_main, "fetch_all", lambda *_args: (_ for _ in ()).throw(RuntimeError("db secret")))

    response = client.post(
        "/search",
        headers={"Authorization": "Bearer user-token", "X-Request-ID": "auth-failure-1"},
        json={"query": "test", "corpus_ids": ["manuals_vendor_keyence"]},
    )

    assert response.status_code == 503
    assert response.json() == {"detail": "Corpus authorization service is unavailable."}
    assert response.headers["x-request-id"] == "auth-failure-1"
    assert "db secret" not in response.text


def test_search_returns_redacted_503_when_retrieval_is_unavailable(monkeypatch):
    monkeypatch.setattr(
        api_main,
        "fetch_all",
        lambda *_args: [
            {
                "id": "manuals_vendor_keyence",
                "permissions_json": {"roles": ["admin", "operator", "end_user", "auditor"]},
            }
        ],
    )
    monkeypatch.setattr(api_main, "retrieve", lambda *_args: (_ for _ in ()).throw(RuntimeError("qdrant secret")))

    response = client.post(
        "/search",
        headers={"Authorization": "Bearer user-token"},
        json={"query": "test", "corpus_ids": ["manuals_vendor_keyence"]},
    )

    assert response.status_code == 503
    assert response.json() == {"detail": "Retrieval service is unavailable."}
    assert "qdrant secret" not in response.text


def test_search_rejects_oversized_query_before_execution():
    response = client.post(
        "/search",
        headers={"Authorization": "Bearer user-token"},
        json={"query": "x" * 12001, "corpus_ids": ["manuals_vendor_keyence"]},
    )

    assert response.status_code == 422


def test_upload_corpus_upsert_uses_general_corpus_name_and_permissions(monkeypatch):
    calls = []

    monkeypatch.setattr(api_main, "execute", lambda query, params=(): calls.append((query, params)))

    api_main._upsert_corpus(
        "manuals_vendor_keyence",
        "tenant-1",
        api_main._default_corpus_name("manuals_vendor_keyence"),
        update_on_conflict=False,
    )

    assert calls
    assert "do nothing" in calls[0][0]
    assert calls[0][1][0] == "manuals_vendor_keyence"
    assert calls[0][1][1] == "tenant-1"
    assert calls[0][1][2] == "Manuals Vendor Keyence"
    assert "Keyence" not in api_main._upsert_corpus.__code__.co_consts


@pytest.mark.parametrize(
    "permissions",
    [
        None,
        [],
        '{"roles": ["admin"]}',
        {"roles": []},
        {"roles": "admin"},
        {"roles": ["owner"]},
        {"roles": ["admin", 1]},
    ],
)
def test_create_corpus_rejects_invalid_permission_schema(monkeypatch, permissions):
    monkeypatch.setattr(
        api_main,
        "fetch_one",
        lambda *_args: pytest.fail("invalid permissions must be rejected before lookup"),
    )
    monkeypatch.setattr(
        api_main,
        "execute",
        lambda *_args: pytest.fail("invalid permissions must not be persisted"),
    )

    response = client.post(
        "/corpora",
        headers={"Authorization": "Bearer admin-token"},
        json={"id": "restricted", "name": "Restricted", "permissions": permissions},
    )

    assert response.status_code == 422
    assert response.json() == {"detail": "Invalid corpus permissions."}


def test_create_corpus_merges_role_patch_with_existing_permission_metadata(monkeypatch):
    calls = []
    existing_permissions = {
        "roles": ["admin"],
        "metadata_defaults": {"manufacturer": "Acme"},
        "visibility_scope": "internal",
    }
    monkeypatch.setattr(
        api_main,
        "fetch_one",
        lambda query, _params: (
            {"tenant_id": api_main.settings.default_tenant_id}
            if "select tenant_id from corpora" in query.lower()
            else {"permissions_json": existing_permissions}
        ),
    )
    monkeypatch.setattr(api_main, "execute", lambda query, params=(): calls.append((query, params)))

    response = client.post(
        "/corpora",
        headers={"Authorization": "Bearer admin-token"},
        json={
            "id": "restricted",
            "name": "Restricted",
            "permissions": {"roles": ["admin", "auditor"]},
        },
    )

    assert response.status_code == 200
    saved = json.loads(calls[0][1][3])
    assert saved == {
        "roles": ["admin", "auditor"],
        "metadata_defaults": {"manufacturer": "Acme"},
        "visibility_scope": "internal",
    }
    assert "where corpora.tenant_id = excluded.tenant_id" in calls[0][0]


def test_update_corpus_permissions_merges_patch_and_scopes_target_to_tenant(monkeypatch):
    calls = []
    monkeypatch.setattr(
        api_main,
        "fetch_one",
        lambda query, params: {
            "permissions_json": {
                "roles": ["admin"],
                "metadata_defaults": {"manufacturer": "Acme"},
                "visibility_scope": "internal",
            }
        },
    )
    monkeypatch.setattr(api_main, "execute", lambda query, params=(): calls.append((query, params)))

    response = client.post(
        "/corpora/restricted/permissions",
        headers={"Authorization": "Bearer admin-token"},
        json={"roles": ["admin", "auditor"]},
    )

    assert response.status_code == 200
    query, params = calls[0]
    assert "where id = %s and tenant_id = %s" in query.lower()
    assert params[1:] == ("restricted", api_main.settings.default_tenant_id)
    assert json.loads(params[0]) == {
        "roles": ["admin", "auditor"],
        "metadata_defaults": {"manufacturer": "Acme"},
        "visibility_scope": "internal",
    }


def test_update_corpus_permissions_cannot_target_another_tenant(monkeypatch):
    monkeypatch.setattr(api_main, "fetch_one", lambda *_args: None)
    monkeypatch.setattr(
        api_main,
        "execute",
        lambda *_args: pytest.fail("out-of-tenant corpus must not be updated"),
    )

    response = client.post(
        "/corpora/other-tenant/permissions",
        headers={"Authorization": "Bearer admin-token"},
        json={"roles": ["admin"]},
    )

    assert response.status_code == 404
    assert response.json() == {"detail": "Corpus not found."}


def test_update_corpus_permissions_rejects_invalid_roles_before_lookup(monkeypatch):
    monkeypatch.setattr(
        api_main,
        "fetch_one",
        lambda *_args: pytest.fail("invalid permissions must be rejected before lookup"),
    )

    response = client.post(
        "/corpora/restricted/permissions",
        headers={"Authorization": "Bearer admin-token"},
        json={"roles": ["owner"]},
    )

    assert response.status_code == 422
    assert response.json() == {"detail": "Invalid corpus permissions."}


def test_upload_document_path_does_not_contain_vendor_manufacturer_fallback():
    constants = " ".join(str(value) for value in api_main.upload_documents.__code__.co_consts)
    assert "manufacturer" in constants
    assert "Keyence" not in constants


def test_ingest_document_initializes_all_step_records_before_queueing(monkeypatch):
    calls = []
    monkeypatch.setattr(
        api_main,
        "fetch_one",
        lambda _query, _params: {
            "current_version_id": "version-1",
            "source_filename": "manual.pdf",
            "file_size_bytes": 123,
            "sha256": "abc",
            "storage_uri": "s3://manuals/manual.pdf",
            "tenant_id": api_main.settings.default_tenant_id,
            "corpus_id": "manuals",
            "visibility_scope": "internal",
            "permissions_tags": [],
        },
    )
    monkeypatch.setattr(
        api_main,
        "fetch_all",
        lambda *_args: [{"id": "manuals", "permissions_json": {"roles": ["admin"]}}],
    )
    monkeypatch.setattr(api_main, "execute", lambda query, params=(): calls.append(("execute", query, params)))
    monkeypatch.setattr(api_main, "initialize_ingestion_steps", lambda run_id, upload_details=None: calls.append(("steps", run_id, upload_details)))
    monkeypatch.setattr(api_main, "enqueue", lambda queue, payload: calls.append(("enqueue", queue, payload)))

    response = client.post("/documents/doc-1/ingest", headers={"Authorization": "Bearer admin-token"})

    assert response.status_code == 200
    run_id = response.json()["run_id"]
    step_index = next(index for index, call in enumerate(calls) if call[0] == "steps")
    queue_index = next(index for index, call in enumerate(calls) if call[0] == "enqueue")
    assert step_index < queue_index
    assert calls[step_index][1] == run_id
    assert calls[step_index][2]["filename"] == "manual.pdf"
    assert calls[queue_index][1] == "ingest_jobs"
    assert calls[queue_index][2]["tenant_id"] == api_main.settings.default_tenant_id
    assert calls[queue_index][2]["corpus_id"] == "manuals"


def test_upload_rejects_corpus_identifier_owned_by_another_tenant(monkeypatch):
    monkeypatch.setattr(api_main, "fetch_one", lambda *_args: {"tenant_id": "other-tenant"})
    monkeypatch.setattr(api_main, "execute", lambda *_args: pytest.fail("foreign corpus must not be attached"))

    response = client.post(
        "/corpora",
        headers={"Authorization": "Bearer admin-token"},
        json={"id": "shared-id", "name": "Shared", "permissions": {"roles": ["admin"]}},
    )

    assert response.status_code == 409


def test_document_upload_rejects_foreign_corpus_before_storage_or_attachment(monkeypatch):
    class Store:
        def put_bytes(self, *_args, **_kwargs):
            pytest.fail("foreign corpus upload must not write object storage")

        def object_exists(self, *_args, **_kwargs):
            pytest.fail("foreign corpus upload must not inspect object storage")

    monkeypatch.setattr(api_main, "ObjectStore", Store)
    monkeypatch.setattr(api_main, "fetch_one", lambda *_args: {"tenant_id": "other-tenant"})
    monkeypatch.setattr(api_main, "execute", lambda *_args: pytest.fail("foreign corpus must not be attached"))

    response = client.post(
        "/documents/upload",
        headers={"Authorization": "Bearer admin-token"},
        data={"corpus_id": "foreign-corpus"},
        files={"files": ("manual.pdf", b"%PDF-1.4\n", "application/pdf")},
    )

    assert response.status_code == 409


def test_tenant_scoped_filters_override_caller_controlled_access_scope():
    principal = api_main.Principal(subject="alice", role="operator", tenant_id="tenant-a")

    scoped = api_main._tenant_scoped_filters(
        principal,
        {
            "tenant_id": "tenant-b",
            "visibility_scope": ["private"],
            "_allowed_permissions_tags": ["subject:mallory"],
        },
    )

    assert scoped["tenant_id"] == "tenant-a"
    assert scoped["visibility_scope"] == ["internal", "public"]
    assert "subject:alice" in scoped["_allowed_permissions_tags"]
    assert "subject:mallory" not in scoped["_allowed_permissions_tags"]
    assert scoped["_enforce_access_policy"] is True


def test_ingest_rejects_cross_tenant_document_before_run_or_queue(monkeypatch):
    monkeypatch.setattr(
        api_main,
        "fetch_one",
        lambda *_args: {
            "current_version_id": "version-1",
            "tenant_id": "other-tenant",
            "corpus_id": "manuals",
            "visibility_scope": "internal",
            "permissions_tags": [],
        },
    )
    monkeypatch.setattr(api_main, "execute", lambda *_args: pytest.fail("foreign run must not be created"))
    monkeypatch.setattr(api_main, "enqueue", lambda *_args: pytest.fail("foreign job must not be queued"))

    response = client.post("/documents/doc-foreign/ingest", headers={"Authorization": "Bearer admin-token"})

    assert response.status_code == 403
