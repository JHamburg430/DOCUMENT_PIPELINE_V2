# Local Runbook

1. Install dependencies into the shared bootstrap environment:
   `python -m pip install -r manuals_rag/requirements.txt`
2. Start the local Ollama service if it is not already running. Until the
   DigitalOcean inference gateway is healthy, use the maintained local endpoint
   on port `11437`.
3. Start the stack:
   `docker compose -f manuals_rag/infra/compose/docker-compose.yml up -d --build`
4. Open the UI at `http://127.0.0.1:8601`.
5. Use `Authorization: Bearer admin-token` for admin operations and `Bearer user-token` for end-user queries.

## Metadata Extraction

The local metadata extractor expects Ollama to have `qwen3.5:9b` available. The
stack sets `OLLAMA_METADATA_MODEL=qwen3.5:9b` and a conservative
`OLLAMA_METADATA_NUM_BATCH=64` for the API and workers. Increase the batch only
after a measured load probe confirms sufficient GPU headroom.

The local role split is intentional: `qwen3.5:9b` handles metadata, retrieval
verification, and answer generation; `qwen3.5:27b` is the separate evaluator
and question-review model. The local profile uses `http://host.docker.internal:11437`
for Docker services. Do not silently switch to the DigitalOcean gateway while
it is unavailable; record the endpoint, models, concurrency, and GPU allocation
in the evaluation artifact.

To backfill extracted metadata for existing parsed documents and refresh retrieval payloads:

```bash
PYTHONPATH=manuals_rag/packages/parsers/src:manuals_rag/packages/schemas/src:manuals_rag/packages/retrieval/src:manuals_rag/packages/chunking/src:manuals_rag/packages/common/src:manuals_rag/packages/normalizers/src:manuals_rag/packages/observability/src:manuals_rag/packages/answering/src:manuals_rag/packages/evals/src:manuals_rag:manuals_rag/apps \
POSTGRES_DSN=postgresql://manuals:manuals@127.0.0.1:5433/manuals_rag \
REDIS_URL=redis://127.0.0.1:6379/0 \
OLLAMA_URL=http://127.0.0.1:11437 \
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

Use the workflow routing in `scripts/benchmark/README.md`. New acceptance
evidence must use the UI-connected `run_large_retrieval_eval.py` path plus
`scripts/watch_ui_run.py`. `run_tmp_eval_suite.py` and
`run_retrieval_debug_report.py` are diagnostic. The legacy
`run_smoke_eval.py` only checks whether a generated answer contains an expected
string and remains available solely for historical reproduction.
