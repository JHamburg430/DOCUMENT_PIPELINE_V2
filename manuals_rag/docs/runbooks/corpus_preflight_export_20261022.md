# Read-only corpus preflight export

Use this only from the already-authorized Manuals RAG execution environment
that can reach the existing Postgres/Qdrant services. Do not use Docker from a
Codex session that lacks Docker socket permission, and do not use sudo or an
alternate socket. This command is deliberately `--preflight-only`: it always
writes the detailed admission report and exits before any backend, model, or
answer-evaluation call, whether the corpus is ready or blocked.

Run this from the already-authorized Manuals RAG application container, where
the Compose network aliases `postgres` and `qdrant` are available. A direct
command from a Codex/host shell is not equivalent and will fail before corpus
access if those aliases are not resolvable. The supported host-side entrypoint
is:

```bash
docker compose --file manuals_rag/infra/compose/docker-compose.yml \
  --project-name compose exec --no-TTY api \
    sh -lc 'cd /workspace/manuals_rag && PYTHONPATH=/workspace/manuals_rag/packages/common/src:/workspace/manuals_rag/packages/schemas/src:/workspace/manuals_rag/packages/parsers/src:/workspace/manuals_rag/packages/normalizers/src:/workspace/manuals_rag/packages/chunking/src:/workspace/manuals_rag/packages/retrieval/src:/workspace/manuals_rag/packages/answering/src:/workspace/manuals_rag/packages/permissions/src:/workspace/manuals_rag/packages/observability/src:/workspace/manuals_rag/packages/evals/src:/workspace/manuals_rag/apps python scripts/benchmark/compare_agentic_retrieval.py \
    --dataset tests/fixtures/agentic_retrieval_eval_matrix_v1.jsonl \
    --corpus-id manuals_vendor_keyence \
    --limit 48 \
    --offset 0 \
    --max-hops 6 \
    --case-concurrency 1 \
    --backend-concurrency 1 \
    --progress-jsonl \
    --quiet \
    --preflight-only \
    --run-id corpus-preflight-20261022-readonly \
    --output test_reports/corpus_preflight_20261022.json \
    --lock-file test_reports/corpus_preflight_20261022.lock \
    --exit-file test_reports/corpus_preflight_20261022.exit'
```

Once inside `/workspace/manuals_rag`, the command itself is:

```bash
PYTHONPATH=/workspace/manuals_rag/packages/common/src:/workspace/manuals_rag/packages/schemas/src:/workspace/manuals_rag/packages/parsers/src:/workspace/manuals_rag/packages/normalizers/src:/workspace/manuals_rag/packages/chunking/src:/workspace/manuals_rag/packages/retrieval/src:/workspace/manuals_rag/packages/answering/src:/workspace/manuals_rag/packages/permissions/src:/workspace/manuals_rag/packages/observability/src:/workspace/manuals_rag/packages/evals/src:/workspace/manuals_rag/apps python scripts/benchmark/compare_agentic_retrieval.py \
  --dataset tests/fixtures/agentic_retrieval_eval_matrix_v1.jsonl \
  --corpus-id manuals_vendor_keyence \
  --limit 48 \
  --offset 0 \
  --max-hops 6 \
  --case-concurrency 1 \
  --backend-concurrency 1 \
  --progress-jsonl \
  --quiet \
  --preflight-only \
  --run-id corpus-preflight-20261022-readonly \
  --output test_reports/corpus_preflight_20261022.json \
  --lock-file test_reports/corpus_preflight_20261022.lock \
  --exit-file test_reports/corpus_preflight_20261022.exit
```

The command exits `0` when admission is ready and `1` when admission is
blocked, but both outcomes write the complete JSON report at
`test_reports/corpus_preflight_20261022.json`. Neither outcome enters the
backend/model evaluation path. Inspect
the `corpus_preflight.cases` array, especially:

- `missing_documents`
- `missing_chunks`
- `missing_pages`
- `missing_terms`
- `chunk_contract_failures`
- `required_ingestion_identity` and `active_ingestion_identity`

The report contains case/document/chunk/page/term identifiers and provenance
diagnostics only. Do not paste credentials, environment variables, prompts,
retrieved document text, or model responses into the report or handoff.

If the report is `blocked`, do not run the full matrix. Reconcile the exact
document/version/chunk scope through the supported non-destructive ingestion or
metadata recovery path, preserve a rollback receipt, and rerun this same
preflight export before evaluation. If it is `ready`, preserve the report and
run the unchanged 48-case matrix as a separate UI-visible job.
