# Isolated canary restore rehearsal

This runbook provisions the disposable data services needed by the canary
restore executor. It does not authorize a restore by itself. The target is a
unique Compose project with three newly created, labelled volumes and one
non-persistent Redis. Every published port is an explicit non-default port on
`127.0.0.1`; all four services share one internal network that is not attached
to the source project.

The provisioner fails rather than reusing a project, network, state directory,
or volume. It does not automatically remove resources after either success or
failure. This preserves evidence and prevents an error path from deleting a
possibly misidentified target.

## Restore preconditions

- Use an immutable, validated canary backup manifest and its complete backup
  directory.
- Preload the exact PostgreSQL, Qdrant, and MinIO image digests recorded by the
  manifest. Supply a digest-pinned Redis image. Provisioning uses `--pull never`.
- Select four free, distinct, non-default loopback ports.
- Generate a new high-entropy isolation ID, and create the state directory in
  a protected local location that does not already exist.
- Do not run this procedure while a backup is still being captured.

No command below targets the source Compose project or its volumes.

## Capture the canary backup

`capture_canary_backup.py` is the production capture path. It creates a new
backup root and refuses an existing path. It never pauses admission or stops
or starts services. Use the durable API gate and this exact order:

1. Keep the API and all three workers running. Using a gateway-issued admin
   bearer token, pause admission. The reason is bounded audit metadata; never
   put a credential, document content, filename, or customer data in it.

   ```bash
   export MANUALS_RAG_API_URL='https://manuals.example'
   export MANUALS_RAG_ADMIN_TOKEN='REPLACE-FROM-SECRET-MANAGER'

   curl --fail-with-body \
     -H "Authorization: Bearer ${MANUALS_RAG_ADMIN_TOKEN}" \
     -H 'Content-Type: application/json' \
     --data '{"reason":"canary backup capture"}' \
     "${MANUALS_RAG_API_URL}/ingestion/admission/pause"

   curl --fail-with-body \
     -H "Authorization: Bearer ${MANUALS_RAG_ADMIN_TOKEN}" \
     "${MANUALS_RAG_API_URL}/ingestion/admission"
   ```

   Require `paused=true`. Repeating the pause is safe and returns
   `changed=false` without replacing the original actor, timestamp, or reason.
   A `503` state-unavailable response is a hard stop: production admission also
   fails closed until Redis state can be proven.

2. Leave workers running until already-admitted work drains. The gate does not
   cancel or modify in-flight jobs. Require `LLEN == 0` for `ingest_jobs`,
   `embed_jobs`, and `reindex_jobs`; also require PostgreSQL to report zero
   ingestion rows in `queued`, `running`, or `parsed` state. Check twice across
   at least one worker polling interval. Do not continue merely because the
   HTTP pause succeeded.
3. Stop `worker-ingest`, `worker-embed`, and `worker-reindex`. Recheck the same
   queues and PostgreSQL states. Then stop the API and UI so no unrelated API
   mutation overlaps the capture. Do not delete Redis state: the pause record
   must survive API restarts and remain shared by every replica.
4. Run the capture command below. Its independent preflight and final checks
   must again prove stopped workers, empty queues, and no active jobs.
5. Classify and retain the capture result. Restart the API while workers remain
   stopped and verify `/ingestion/admission` still reports `paused=true`. Start
   workers, verify no unexpected queued work appears, and only then resume:

   ```bash
   curl --fail-with-body \
     -H "Authorization: Bearer ${MANUALS_RAG_ADMIN_TOKEN}" \
     -H 'Content-Type: application/json' \
     --data '{"reason":"backup result classified"}' \
     "${MANUALS_RAG_API_URL}/ingestion/admission/resume"
   ```

   Require `paused=false`. Repeating resume is idempotent. Do not automate
   resume in a shell `trap`: failed or incomplete captures require an explicit
   operator decision.

The pause middleware runs before multipart parsing and before object storage,
database, or queue mutation for upload, ingest, and reingest. Read-only status
is available only to authenticated admin/operator/auditor identities; pause
and resume require `admin`. The capture verifies all three Redis queues and all
active PostgreSQL job classes twice: once before capture and once after. Redis
data is never copied.

Prepare a reviewed JSON array containing every model used by the release. Each
entry must use the runtime model name and an immutable digest, for example:

```json
[
  {"name": "embedding:qwen3-embedding:0.6b", "digest": "sha256:REPLACE"},
  {"name": "metadata:qwen3.5:9b", "digest": "sha256:REPLACE"},
  {"name": "answer:qwen3.5:9b", "digest": "sha256:REPLACE"},
  {"name": "reranker:Qwen3-Reranker-0.6B", "digest": "sha256:REPLACE"}
]
```

Export connection values into the invoking process. Keep the backup root
outside the source tree and on protected storage. MinIO's endpoint is the
SDK-style `host:port` value, not an HTTP URL. On the current Compose host, use
the dedicated operator wrapper below. The host does not need Python database,
Redis, or MinIO packages, and does not need `pg_dump` or `pg_restore`.

The wrapper starts a disposable process from the immutable image ID of the
canonical API container. It mounts the Docker CLI, Compose plugin, and Docker
socket; mounts the source read-only; supplies the host-verified Git commit as
non-secret provenance; and mounts only the backup destination writable. Secret values are inherited by environment name,
so neither `docker run` nor `docker exec` argv contains a credential. The
operator is attached to the labelled Compose default network and validates the
canonical API and PostgreSQL container identities before use. It prints SHA-256
digests for itself and the Python capture runner before launching.

```bash
export BACKUP_POSTGRES_DSN='postgresql://REPLACE@postgres:5432/manuals_rag'
export BACKUP_REDIS_URL='redis://REPLACE@redis:6379/0'
export BACKUP_QDRANT_URL='http://qdrant:6333'
export BACKUP_QDRANT_API_KEY='REPLACE-IF-USED'
export BACKUP_MINIO_ENDPOINT='minio:9000'
export BACKUP_MINIO_ACCESS_KEY='REPLACE'
export BACKUP_MINIO_SECRET_KEY='REPLACE'
# Load the exact reconciled deployment values; these are required by Compose
# configuration validation in both the host wrapper and disposable operator.
export MANUALS_REDIS_VOLUME_NAME='REPLACE-EXISTING-VOLUME'
export MANUALS_PROMETHEUS_VOLUME_NAME='REPLACE-EXISTING-VOLUME'
export MANUALS_GRAFANA_VOLUME_NAME='REPLACE-EXISTING-VOLUME'

scripts/maintenance/run_canary_backup_capture_compose.sh \
  --run-id REPLACE-COMPLETED-RUN-UUID \
  --document-id REPLACE-DOCUMENT-UUID \
  --version-id REPLACE-VERSION-UUID \
  --corpus-id REPLACE-CORPUS-ID \
  --backup-root /absolute/protected/path/canary-backup-REPLACE-UUID \
  --model-provenance /absolute/protected/path/model-provenance.json \
  --bm25-enabled
```

`BACKUP_COMPOSE_FILE` and `BACKUP_COMPOSE_PROJECT` may override the wrapper's
source-relative Compose file and default `compose` project. Their values are
not secrets. The backup parent and model-provenance parent must already exist;
the backup root itself must not exist. The wrapper never installs packages,
changes an image, or writes into a running container.

The underlying Python command supports
`--postgres-tools-mode compose-exec`. In that mode its psycopg session holds the
exported repeatable-read snapshot while `pg_dump` runs in the canonical
PostgreSQL container. The custom dump is streamed directly into the new backup
root, and `pg_restore --list` validates the same bytes through stdin. Only the
names `PGUSER`, `PGPASSWORD`, `PGSSLMODE`, and `PGSSLROOTCERT` may be forwarded
to `docker exec`; their values remain in the subprocess environment.

Omit `--bm25-enabled` only when indexed BM25 is disabled for that corpus. The
capture holds an exported repeatable-read PostgreSQL snapshot while producing
the custom-format dump and row-hash inventory. It captures Qdrant collection
snapshots plus scoped point/config inventories for native dense/sparse and,
when enabled, BM25. It downloads the source, Docling artifact, and every nested
`s3://` object referenced by that artifact, recording exact key, byte size,
and SHA-256. It also records the non-secret Compose config, actual Compose
volume names, container image IDs, model digests, Git revision, and
deterministic source-tree digest.

Runtime image provenance is taken from the canonical Compose container
(`container-number=1`) for the API, UI, three workers, and four data services.
The API, UI, and workers can be stopped, but PostgreSQL, Redis, MinIO, and
Qdrant must be running. The capture excludes one-off containers regardless of
state, rejects missing or duplicate canonical containers and Compose
label/config mismatches, and inspects each selected container's actual
configured image reference. It records a matching repository digest when one
exists, otherwise the immutable local image ID. Optional monitoring services
are not part of this recovery image contract.

A usable backup has all of the following:

- `backup-manifest.json` passes `canary_backup_manifest.py` validation;
- `capture-complete.json` says `status=complete` and names the same manifest
  digest; and
- no `capture-failure.json` exists.

Any failure leaves the root permanently non-reusable, writes
`capture-failure.json` with `status=incomplete`, and does not claim completion.
Do not delete or resume that directory; retain it as failure evidence and run
a fresh capture with a new root. Move a successful root to WORM or otherwise
write-protected storage before rehearsal. `plan_canary_restore.py` consumes the
successful manifest directly and validates its checksum and contract before
creating a restore plan. Resume worker services only after the backup result
has been classified and ingestion admission can safely reopen.

## Provision and attest

The following is intentionally an explicit mutating command. Replace every
placeholder. Do not reuse an isolation ID or state directory.

```bash
python3 scripts/maintenance/provision_isolated_restore_target.py provision \
  --manifest /absolute/path/backup-manifest.json \
  --isolation-id isolation-REPLACE-WITH-NEW-UUID \
  --postgres-port 25433 \
  --qdrant-port 26333 \
  --minio-port 29000 \
  --redis-port 26379 \
  --redis-image redis:7.4-alpine@sha256:REPLACE_WITH_64_HEX_DIGEST \
  --state-dir /absolute/path/isolated-restore-state
```

The command generates a new high-entropy Qdrant API key and MinIO password for
this target only. It writes them to the mode-`0600` `target.env`; neither
secret is accepted on the provisioner command line or written to the target,
attestation, restore plan, executable plan, or operation ledger. The command
also writes `target.json`, `compose.yaml`, and—only after all live checks
pass—`attestation.json`. The live checks require:

- exactly four healthy containers with the exact project and isolation labels;
- exactly one isolation-labelled internal network per container;
- one expected labelled volume for PostgreSQL, Qdrant, and MinIO, with no
  source volume mounted;
- no persistent Redis volume, persistence-disabled Redis arguments, and
  `DBSIZE == 0`;
- exact, exclusive `127.0.0.1` port bindings; and
- live PostgreSQL and MinIO readiness;
- an authenticated Qdrant readiness response and authenticated empty
  collection inventory; and
- rejection of an unauthenticated Qdrant collection request, plus proof that
  the running container has the exact protected rehearsal key and does not
  carry that key in its command arguments.

Generate the inert restore plan from the emitted target:

```bash
python3 scripts/maintenance/plan_canary_restore.py \
  --manifest /absolute/path/backup-manifest.json \
  --target /absolute/path/isolated-restore-state/target.json \
  --output /absolute/path/restore-plan.json
```

Then bind that plan to the live attestation:

```bash
python3 scripts/maintenance/execute_canary_restore_rehearsal.py \
  --manifest /absolute/path/backup-manifest.json \
  --restore-plan /absolute/path/restore-plan.json \
  --target-attestation /absolute/path/isolated-restore-state/attestation.json \
  --output-executable-plan /absolute/path/executable-restore-plan.json
```

## Probe contract

Before a restore, and before every executor operation, use the live probe. It
rechecks bindings, containers, network, volumes, service readiness, and empty
Redis. It emits the original attestation only if the live container/network
identity still exactly matches the checksummed reference.

```bash
python3 scripts/maintenance/provision_isolated_restore_target.py probe \
  --manifest /absolute/path/backup-manifest.json \
  --state-dir /absolute/path/isolated-restore-state
```

Pass that argv as the executor's `--target-probe-command`. Execution also
requires the exact executable-plan SHA, a new ledger path, and the explicit
`--apply` flag. Dry-run remains the default.

## Authenticated store restore

The executable plan uses two credential-required adapters. Qdrant snapshots
are uploaded through the snapshot API and recovered directly; the host backup
path is never emitted as a `file://` location that the container cannot see.
Before the first mutation, the adapter proves that an unauthenticated Qdrant
collections request is rejected and that the configured API key is accepted.
The MinIO adapter uses the signed SDK, refuses a pre-existing destination
bucket, uploads only the manifest-bound objects, and reads every object back to
verify exact key, size, and SHA-256 equality.

Credentials are read from named environment variables, not command-line
values or the executable plan. Load the generated protected environment into
the operator shell without echoing it (do not enable shell tracing):

```bash
set -a
. /absolute/path/isolated-restore-state/target.env
set +a
export RESTORE_MINIO_ACCESS_KEY="$RESTORE_MINIO_ROOT_USER"
export RESTORE_MINIO_SECRET_KEY="$RESTORE_MINIO_ROOT_PASSWORD"
```

The Compose target configures Qdrant to enforce the generated
`RESTORE_QDRANT_API_KEY`; the provisioner and executor both refuse a target
that answers the unauthenticated collections probe. The MinIO adapter values
must match `RESTORE_MINIO_ROOT_USER` and `RESTORE_MINIO_ROOT_PASSWORD` in the
same protected file. Alternate environment variable names can be selected with
`--qdrant-api-key-env`, `--minio-access-key-env`, and
`--minio-secret-key-env`.

After reviewing the executable plan and its SHA, execute once with the live
probe argv last (all arguments following it belong to that probe):

```bash
python3 scripts/maintenance/execute_canary_restore_rehearsal.py \
  --manifest /absolute/path/backup-manifest.json \
  --executable-plan /absolute/path/executable-restore-plan.json \
  --backup-root /absolute/protected/path/canary-backup-REPLACE-UUID \
  --ledger /absolute/protected/path/restore-operation-ledger.jsonl \
  --apply \
  --accepted-plan-sha256 REPLACE_WITH_EXACT_EXECUTABLE_PLAN_SHA \
  --target-probe-command \
    python3 scripts/maintenance/provision_isolated_restore_target.py probe \
    --manifest /absolute/path/backup-manifest.json \
    --state-dir /absolute/path/isolated-restore-state
```

The executor checks both authenticated connections and target emptiness before
opening the operation ledger or running `pg_restore`. It then re-runs the live
target probe and backup checksum verification before every operation. Any
adapter failure stops the sequence and is recorded in the chained ledger once
execution has begun.

## Explicit cleanup

Cleanup is destructive only to the attested disposable project and volumes.
It first runs the live probe and refuses to proceed unless both accepted values
exactly match the checksummed attestation. Expired attestations are accepted
for cleanup, but their live identities must still match.

```bash
python3 scripts/maintenance/provision_isolated_restore_target.py cleanup \
  --manifest /absolute/path/backup-manifest.json \
  --state-dir /absolute/path/isolated-restore-state \
  --accepted-isolation-id isolation-REPLACE-WITH-NEW-UUID \
  --accepted-attestation-sha256 REPLACE_WITH_EXACT_ATTESTATION_SHA
```

The state directory and ledger are retained as evidence. The executor binds
the canonical reconciliation payload SHA-256 into both the
`reconcile-restored-canary` success event and the terminal
`rehearsal_succeeded` ledger event. Archive the ledger with the backup
manifest, `capture-complete.json`, restore plan, target attestation, executable
plan, and final reconciliation; this is the artifact set consumed by the
tenant-migration recovery-evidence builder.

## Work still required before production acceptance

The Qdrant and MinIO restore adapters are implemented and contract-tested, but
that is not evidence of a successful rehearsal. Before production acceptance:

1. capture a complete real backup, provision a fresh isolated target, and
   execute with the exact accepted executable-plan SHA and a new ledger;
2. retain the final reconciliation report and require
   `overall_status=pass` and `checks_passed=true`; and
3. capture the target evidence, then run explicit cleanup with the exact
   isolation ID and attestation SHA.

Until those credentialed, external-state steps complete in a real isolated
run, the rollback-rehearsal production gate remains blocked.
