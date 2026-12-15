# Local Runbook

1. Install dependencies into the shared bootstrap environment:
   `python -m pip install -r manuals_rag/requirements.txt`
2. Start Ollama if it is not already running.
3. Start the explicitly local-development stack (its ports are bound to
   `127.0.0.1` and its bootstrap credentials are not production credentials):
   `docker compose -f manuals_rag/infra/compose/docker-compose.yml up -d --build`
4. Keep `MANUALS_RAG_UI_UNSAFE_LOCAL=false`. Set
   `MANUALS_RAG_UI_BIND_HOST=127.0.0.1`, a strong
   `MANUALS_RAG_UI_JWT_SECRET`, and `MANUALS_RAG_UI_API_TOKEN` to a dedicated
   local API credential before opening `http://127.0.0.1:8601`.
5. Obtain a short-lived HS256 JWT from the approved local identity issuer. It
   must contain `sub`, `tenant_id` (or `tid`), `role`, and `exp` claims and be
   signed with the configured UI secret. Paste it into the sign-in panel. The
   browser exchanges it once, immediately clears the field, and uses only the
   resulting HttpOnly session and CSRF token. Do not put the JWT in a URL,
   bookmark, shell history, or browser storage.
6. Use **Sign out** before leaving the workstation. This revokes the server-side
   session and clears its cookie. Expired sessions return to the sign-in panel;
   repeat the exchange with a newly issued JWT.
7. Do not expose unsafe-local mode on a LAN address. The UI rejects that
   configuration, and unsafe-local mode is forbidden when `APP_ENV=production`.

Production uses the separate, fail-closed
`infra/compose/docker-compose.production.yml`; see
`docs/runbooks/production_infrastructure_security.md`. Never layer the
production file over this local stack.

## UI deployment identity

Production UI traffic must arrive through an identity-aware gateway that supplies
an HS256 bearer JWT on the initial session request. Configure
`MANUALS_RAG_UI_JWT_SECRET` (or `AUTH_JWT_SECRET`), and optionally the matching
`MANUALS_RAG_UI_JWT_ISSUER` and `MANUALS_RAG_UI_JWT_AUDIENCE`. Tokens require
`sub`, `tenant_id` (or `tid`), `role`, and `exp` claims. Supported roles are
`admin`, `operator`, `end_user`, and `auditor`.

The browser never receives the API service credential. Configure
`MANUALS_RAG_UI_API_TOKEN` with a dedicated, narrowly scoped server-to-API
credential. The UI strips inbound `Authorization`, cookie, CSRF, and forwarding
headers before proxying and inserts this server credential. A bearer-authenticated
browser establishes an HttpOnly, SameSite=Strict UI session at
`POST /local/auth/session`; cookie-authenticated mutations also require the
returned `X-CSRF-Token`. A session never outlives the identity token used to
create it. `POST /local/auth/logout` revokes the server-side session. All
`/local/*` routes and `/api/*` proxy requests are role checked. Production
startup fails if JWT or upstream credential inputs are missing.

The browser sign-in panel is a bounded local/operator fallback, not an identity
provider. Production release still requires an organization-managed issuer or
identity-aware gateway that authenticates people, issues and rotates short-lived
credentials, and maps approved tenant and role claims.

## Metadata Extraction

The local metadata extractor expects Ollama to have `qwen3.5:9b` available. The
stack sets `OLLAMA_METADATA_MODEL=qwen3.5:9b` and a conservative
`OLLAMA_METADATA_NUM_BATCH=64` for the API and workers. Increase the batch only
after a measured load probe confirms sufficient GPU headroom.

To backfill extracted metadata for existing parsed documents and refresh retrieval payloads:

```bash
PYTHONPATH=manuals_rag/packages/parsers/src:manuals_rag/packages/schemas/src:manuals_rag/packages/retrieval/src:manuals_rag/packages/chunking/src:manuals_rag/packages/common/src:manuals_rag/packages/normalizers/src:manuals_rag/packages/observability/src:manuals_rag/packages/answering/src:manuals_rag/packages/evals/src:manuals_rag:manuals_rag/apps \
POSTGRES_DSN=postgresql://manuals:manuals@127.0.0.1:5433/manuals_rag \
REDIS_URL=redis://127.0.0.1:6379/0 \
OLLAMA_URL=http://127.0.0.1:11434 \
OLLAMA_METADATA_MODEL=qwen3.5:9b \
OLLAMA_METADATA_NUM_BATCH=64 \
python \
manuals_rag/scripts/maintenance/backfill_document_metadata.py --apply --all
```

The backfill writes `document_metadata_extractions`, merges metadata into `retrieval_chunks.metadata_json`, and queues embed jobs unless `--no-enqueue-embed` is passed.

Inspect document and page metadata in Streamlit at `http://127.0.0.1:8601/Document_Metadata`.

## Tests And Evals

Default pytest excludes live Docker-stack tests:

```bash
cd manuals_rag
python -m pytest
```

Run live integration tests explicitly:

```bash
cd manuals_rag
python -m pytest -o addopts='' -m live tests/integration
```

The legacy smoke eval in `scripts/benchmark/run_smoke_eval.py` only checks whether a generated answer contains an expected string. Prefer `run_large_retrieval_eval.py`, `run_tmp_eval_suite.py`, and `run_retrieval_debug_report.py` for current retrieval quality work.
