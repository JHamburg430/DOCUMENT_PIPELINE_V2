# Tenant-isolation migration runbook

This runbook controls `20261022_tenant_isolation.sql`. The current production
shape is approximately 5.1 GB with approximately 838,000 `app_run_events` rows.
The event table index build, `tenant_id` backfill, `SET NOT NULL`, and foreign-key
validation are therefore maintenance operations, not an online application
startup task.

## Hard gates

Do not apply the migration unless all of the following are true:

1. API, UI, ingest, embed, and reindex writers are stopped; all three job queues
   are empty; and no ad-hoc session is writing the seven touched tables.
2. A new full PostgreSQL physical snapshot or full logical backup was captured
   after quiescence. Its manifest is immutable and checksum-pinned.
3. The snapshot's restore procedure has been rehearsed on an isolated target.
4. PostgreSQL has at least 10.2 GB free (twice the observed 5.1 GB database size)
   on both the data/WAL capacity path and the backup destination. Increase this
   if `pg_total_relation_size('public.app_run_events')` has grown materially.
5. The operator has a 60-minute maintenance window. The runner waits no more
   than 5 seconds for a conflicting table lock, permits 45 minutes for the full
   transaction, and aborts an idle transaction after 60 seconds.
6. A database owner or migration role that can alter these tables runs the
   command. Application roles must not receive that privilege.

The migration runner never places the DSN in process arguments. It checksum
binds the migration, requires recovery evidence, asserts the database identity
and exact preflight `app_run_events` count, takes a transaction-scoped advisory
lock, snapshots all touched row counts, runs the migration twice as an
idempotency proof, verifies exact columns/indexes/foreign keys/data ownership,
and commits only if every assertion passes.

## Read-only preflight

From the `manuals_rag` directory, with the production DSN provided only through
the environment, run:

```bash
export POSTGRES_DSN='postgresql://REDACTED'
python scripts/maintenance/run_tenant_isolation_migration.py preflight \
  --expected-database manuals_rag \
  --minimum-database-bytes 5000000000 \
  --report test_reports/tenant_migration_preflight.json
```

The JSON object printed by PostgreSQL records exact `database_bytes` and
`app_run_events`. Treat orphan rows, blank tenant IDs, cross-tenant parentage,
wrong column types, or index-name collisions as data incidents. Do not edit the
migration to skip them.

Record the exact `app_run_events` value from this report. If the value is not
stable after writers stop, the maintenance window is not quiescent.

## Recovery evidence

Do not hand-write the recovery-evidence JSON. The old v1 document, which only
named a backup manifest, is rejected. After a successful isolated restore
rehearsal, build v2 evidence from the immutable artifacts:

```bash
python scripts/maintenance/build_tenant_migration_recovery_evidence.py \
  --backup-manifest /absolute/protected/backup-root/backup-manifest.json \
  --capture-complete /absolute/protected/backup-root/capture-complete.json \
  --restore-plan /absolute/protected/rehearsal/restore-plan.json \
  --target-attestation /absolute/protected/rehearsal/attestation.json \
  --executable-plan /absolute/protected/rehearsal/executable-restore-plan.json \
  --operation-ledger /absolute/protected/rehearsal/restore-operation-ledger.jsonl \
  --reconciliation /absolute/protected/rehearsal/isolated-restore-reconciliation.json \
  --output /absolute/protected/rehearsal/tenant-migration-recovery.json
```

The builder validates before writing the output. The v2 evidence checksum-binds
all seven artifacts. The apply runner independently revalidates:

- the backup manifest's internal checksum and canonical sibling
  `capture-complete.json`, including its manifest content/file digests and the
  absence of `capture-failure.json`;
- the inert restore plan, disposable-target attestation, and executable plan,
  including common manifest, plan, target, attestation, and isolation IDs;
- every checksum-chained ledger record, exact operation order, absence of
  failed/skipped operations, and terminal rehearsal success; and
- the exact manifest canary run/document/version in the final reconciliation,
  its complete authoritative check set, no failures, and its payload digest in
  both the reconcile-success and terminal ledger records.

The builder derives `database`, `captured_at`, and `restore_tested_at` from the
validated artifacts and fixes `post_commit_decision` to
`restore_snapshot_not_down_migration`. It neither performs a restore nor reads
live services. A ledger produced before reconciliation hashes were added to
both success records cannot qualify; run a fresh isolated rehearsal instead of
editing or upgrading an old ledger. Then calculate the emitted evidence file
checksum (do not copy by eye):

```bash
sha256sum /absolute/path/to/tenant-migration-recovery.json
```

## Exact apply command

Replace `838123` with the exact count attested by the just-completed preflight;
do not round it to 838k. The 5,000,000,000-byte floor intentionally catches a
wrong or unexpectedly empty database and may be raised to the preflight value.

```bash
python scripts/maintenance/run_tenant_isolation_migration.py apply \
  --expected-database manuals_rag \
  --expected-app-run-events 838123 \
  --minimum-database-bytes 5000000000 \
  --recovery-evidence /absolute/path/to/tenant-migration-recovery.json \
  --recovery-evidence-sha256 REPLACE_WITH_EVIDENCE_SHA256 \
  --acknowledge 'APPLY TENANT ISOLATION WITH RESTORE SNAPSHOT' \
  --report test_reports/tenant_migration_apply.json
```

The report path must not already exist. Keep the complete report with release
evidence. A successful report must contain `status: passed`, psql return code 0,
the expected migration SHA-256, both preflight and postflight `status: passed`,
and `idempotency_passes: 2`.

Before restarting any writer, run the read-only preflight again with the exact
event count and inspect the apply report. Then deploy the tenant-aware API and
workers as one release; old code must not run against the migrated schema.

## Rollback and restore decision

- If psql, a timeout, preflight, the first or second migration pass, row-count
  validation, or postflight fails, `--single-transaction` rolls back all DDL and
  data changes. Preserve the failed report, diagnose, and leave writers stopped.
  Do not restore merely because an atomic transaction failed.
- After a successful commit but before writers restart, any unexplained schema,
  count, or application validation failure selects **restore the pinned
  pre-migration snapshot**. Do not run an improvised down migration.
- After writers restart, stop them immediately if a fault appears. Do not restore
  over new writes and do not drop tenant columns. Escalate as a data incident and
  choose between a forward repair and snapshot restore only after explicitly
  accounting for post-migration writes.

Removing `tenant_id` columns is not an approved rollback: it can discard tenant
ownership written by the new release. The only pre-authorized destructive
recovery is restoration of the exact checksum-bound snapshot while writers
remain quiescent.
