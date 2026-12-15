# Telemetry privacy and retention

## Production policy

Telemetry is metadata-only by default. Ollama call records retain model,
purpose, routing, status, token counts, and duration fields, but model output,
prompts, source excerpts, messages, and raw responses are replaced before
persistence with SHA-256, byte length, and a redaction marker. The SQLite UI
activity journal applies the same policy to event payloads before serialization.
Logging removes bearer/basic credentials, JWT-shaped values, credential
assignments, private-key blocks, and credential/PII-like diagnostic headers.

Use these production settings:

```dotenv
APP_ENV=production
TELEMETRY_CONTENT_MODE=metadata
TELEMETRY_DEBUG_CONTENT_ENABLED=false
TELEMETRY_RETENTION_HOURS=24
```

`TELEMETRY_CONTENT_MODE=redacted` adds a bounded, secret-scrubbed sample only
when `TELEMETRY_DEBUG_CONTENT_ENABLED=true`. `raw` additionally requires that
opt-in and is rejected when `APP_ENV` is `production` or `prod`. Raw mode still
scrubs recognized credentials and bounds strings; do not use it with real
tenant data.

## Retention command

The maintenance command is dry-run by default and can target the Ollama JSONL
file or the private SQLite activity journal. It accepts optional tenant and run
scopes. The default age comes from `TELEMETRY_RETENTION_HOURS` (24 hours).

```bash
cd manuals_rag
python scripts/maintenance/prune_telemetry.py \
  --jsonl test_reports/ollama_events.jsonl --retention-hours 24

python scripts/maintenance/prune_telemetry.py \
  --sqlite test_reports/.ui_run_events.sqlite3 \
  --retention-hours 24 --tenant-id local-tenant --run-id RUN_ID
```

Review the reported `matched` count, then repeat with `--execute`. Schedule one
invocation per persistence file at least hourly. Missing, malformed, or
timestamp-free JSONL rows are retained for manual review rather than deleted.

## Existing-data cleanup

Changing the mode affects new writes only. Before a production promotion:

1. Stop telemetry writers or place the UI/API behind a maintenance boundary.
2. Back up the JSONL and SQLite files under the deployment retention policy.
3. Run both commands without `--execute`, review scope/counts, then execute.
4. Treat pre-hardening rows that may contain output previews as sensitive and
   delete them by choosing a cutoff after the last pre-hardening deployment.
5. Restart with metadata-only settings and verify new JSONL rows contain
   `telemetry_content`, `sha256`, and `bytes`, not source/model text.
6. Remove the temporary backup according to the same approved retention policy.

The pruning command never touches PostgreSQL evaluation artifacts, Qdrant,
MinIO, or live model services. No schema migration is required: the SQLite
journal stores sanitized payloads in the existing `event_json` column.
