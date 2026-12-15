# Runtime volume persistence and reconciliation

Redis, Prometheus, and Grafana state is mounted at `/data`, `/prometheus`, and
`/var/lib/grafana`, respectively. Both Compose definitions require an explicit
deployment-owned volume name. Production declares these three volumes
`external: true`, so a typo cannot silently create an empty replacement.

Do not run `docker compose up`, `down`, `rm`, or any command which recreates a
service until all three variables resolve to reviewed volumes:

```text
MANUALS_REDIS_VOLUME_NAME
MANUALS_PROMETHEUS_VOLUME_NAME
MANUALS_GRAFANA_VOLUME_NAME
```

The local `.env.example` names are only fresh-install examples. They are not
migration defaults.

## Read-only live audit recorded 2026-10-22

The independently audited local deployment had these identities:

| Service | Container | Source state | Safe reconciliation input |
| --- | --- | --- | --- |
| Redis | `compose-redis-1` | `/data` is volume `5247374c4acfa1cfadffc852dd9016de2fce42e860b33c60c75d283d3187e2b0` | `MANUALS_REDIS_VOLUME_NAME=5247374c4acfa1cfadffc852dd9016de2fce42e860b33c60c75d283d3187e2b0` after the stopped-state/save/queue gates pass |
| Prometheus | `compose-prometheus-1` | `/prometheus` is volume `17e20bb7c266ddbdae3cca3484bf57a24cf57fde97549e062debc20c4f1827a2` | `MANUALS_PROMETHEUS_VOLUME_NAME=17e20bb7c266ddbdae3cca3484bf57a24cf57fde97549e062debc20c4f1827a2` after a TSDB snapshot and the stopped-state gate pass |
| Grafana | `compose-grafana-1` | no volume is mounted at `/var/lib/grafana`; its database is in the container writable layer | no safe environment value exists yet |

The Grafana gap is a hard blocker. Recreating `compose-grafana-1` before a
verified database backup is captured and a reviewed destination volume exists
will lose dashboards, users, preferences, and other non-provisioned state.
The planner models this source as `source_kind: "container-layer"` and requires
a verified backup artifact. It does not create the destination or perform the
restore.

PostgreSQL (`compose_manuals_pgdata`), Qdrant
(`compose_manuals_qdrant`), and MinIO (`compose_manuals_minio`) already use
Compose-managed volumes and are outside this change.

Recheck the recorded identities immediately before a maintenance window:

```bash
docker container inspect compose-redis-1 compose-prometheus-1 compose-grafana-1
docker volume inspect \
  5247374c4acfa1cfadffc852dd9016de2fce42e860b33c60c75d283d3187e2b0 \
  17e20bb7c266ddbdae3cca3484bf57a24cf57fde97549e062debc20c4f1827a2
```

These commands are read-only. A mismatch invalidates the recorded mappings.

## Evidence required before planning

Capture evidence into a deployment-owned directory with restrictive
permissions. Do not place backup artifacts, credentials, or a completed
request in source control.

1. Pause new ingestion admission and wait for `worker-ingest`, `worker-embed`,
   and `worker-reindex` to become quiescent.
2. Record zero `LLEN` results for the actual Redis queues `ingest_jobs`,
   `embed_jobs`, and `reindex_jobs`. Reconcile their outstanding job IDs with
   PostgreSQL and record the SHA-256 of both sorted JSON ID arrays. The planner
   requires identical hashes and zero outstanding IDs.
3. With separately approved Redis credentials, record `INFO persistence` only
   after an authorized save has completed. Required fields are a successful
   last RDB save and zero changes since that save. Record whether AOF is
   enabled; if it is, its last write must be successful. If it is not,
   `aof_last_write_status` is `not-applicable`. The reconciled Compose service
   keeps the current RDB mode and makes its snapshot policy explicit; do not
   enable AOF merely by changing startup arguments.
4. Stop only the three exact source containers in the approved maintenance
   window. Disable or otherwise control their restart policy. The planner
   rejects running or restarting containers. Inventory the stopped Redis
   `/data` volume.
5. Capture Prometheus either through its administrative TSDB snapshot API or,
   when that API is deliberately disabled, as an archive of the stopped TSDB
   volume. Record the archive SHA-256 plus the source inventory SHA-256.
6. Use Grafana's supported database-backup procedure. For SQLite, either use
   SQLite's backup operation while the service is running or copy the database
   only after Grafana is stopped; a raw copy of a live SQLite file is not
   sufficient. Record the artifact size/SHA-256 and source inventory.
7. If copying/restoring, provision exact empty destination volumes through the
   deployment change process. The planner rejects missing or attached
   destinations. It never creates them.

The evidence `captured_at` timestamp expires after 15 minutes by default.

## Apply-gated evidence capture helper

`scripts/maintenance/capture_runtime_volume_evidence.py` produces the exact
evidence consumed by the reconciliation planner. It is dry-run by default and
never stops, starts, restarts, or recreates a source service. It requires Redis
to be running so an authenticated `SAVE` can complete, and requires Prometheus
and Grafana to already be stopped and not restarting. Those state changes are
separate maintenance-window actions.

The capture spec uses schema
`manuals_rag_runtime_volume_evidence_capture_spec_v1`. Use the audited source
identities shown above. Set Grafana's destination only after a separately
approved, empty volume has been provisioned:

```json
{
  "schema": "manuals_rag_runtime_volume_evidence_capture_spec_v1",
  "operation_id": "runtime-volume-capture-20261022",
  "compose_project": "compose",
  "capture_image": "registry.example/approved-capture@sha256:<64-hex-digest>",
  "copy_image": "registry.example/approved-copier@sha256:<64-hex-digest>",
  "redis_tls": false,
  "services": {
    "redis": {
      "container": "compose-redis-1",
      "source_kind": "volume",
      "source_volume": "5247374c4acfa1cfadffc852dd9016de2fce42e860b33c60c75d283d3187e2b0",
      "destination_volume": "5247374c4acfa1cfadffc852dd9016de2fce42e860b33c60c75d283d3187e2b0",
      "mount_target": "/data"
    },
    "prometheus": {
      "container": "compose-prometheus-1",
      "source_kind": "volume",
      "source_volume": "17e20bb7c266ddbdae3cca3484bf57a24cf57fde97549e062debc20c4f1827a2",
      "destination_volume": "17e20bb7c266ddbdae3cca3484bf57a24cf57fde97549e062debc20c4f1827a2",
      "mount_target": "/prometheus"
    },
    "grafana": {
      "container": "compose-grafana-1",
      "source_kind": "container-layer",
      "source_volume": null,
      "destination_volume": "replace-with-reviewed-empty-grafana-volume",
      "mount_target": "/var/lib/grafana"
    }
  }
}
```

Render the read-only plan first:

```bash
export MANUALS_REDIS_VOLUME_NAME=5247374c4acfa1cfadffc852dd9016de2fce42e860b33c60c75d283d3187e2b0
export MANUALS_PROMETHEUS_VOLUME_NAME=17e20bb7c266ddbdae3cca3484bf57a24cf57fde97549e062debc20c4f1827a2
export MANUALS_GRAFANA_VOLUME_NAME=<reviewed-empty-grafana-volume>
manuals_rag/scripts/maintenance/run_runtime_volume_evidence_capture_compose.sh \
  --spec /secure/manuals-rag/runtime-volume-capture-spec.json
```

Record its `capture_plan_sha256`. The checksum excludes only the informational
generation timestamp, so the apply invocation can reproduce it; every
container ID, state, mount, source/destination volume identity, and image
digest remains bound. Apply rebuilds and rechecks those identities before any
write. It also mounts every distinct destination read-only in the pinned
capture helper and refuses to continue unless the destination is empty.

Place the Redis password and PostgreSQL DSN in separate, non-symlinked mode
`0600` files. Pass only their paths through the environment; secret contents
never enter process arguments or captured command output:

```bash
export MANUALS_RAG_REDIS_PASSWORD_FILE=/secure/manuals-rag/redis_password
export MANUALS_RAG_POSTGRES_DSN_FILE=/secure/manuals-rag/postgres_dsn
manuals_rag/scripts/maintenance/run_runtime_volume_evidence_capture_compose.sh \
  --spec /secure/manuals-rag/runtime-volume-capture-spec.json \
  --output-dir /secure/manuals-rag/runtime-volume-evidence-20261022 \
  --apply \
  --accept-plan-sha256 <reviewed-capture-plan-sha256>
```

The wrapper resolves the canonical Compose API container and runs the capture
in that exact local image, so the host does not need `psycopg` or other Python
packages. It mounts the source workspace and credential files read-only, the
Docker CLI/plugin/socket for exact runtime inspection, and only the evidence
parent writable. It rejects a mutable/noncanonical API image or container.

Apply mode performs only these scoped operations:

- authenticated Redis `SAVE`, read-only persistence/queue probes, and a copy
  of the resulting `dump.rdb` into the evidence directory;
- a read-only emptiness check of every distinct precreated destination volume;
- a read-only mount of the exact stopped Prometheus source volume in a
  digest-pinned, network-disabled helper container, producing a TSDB archive;
- `docker cp` from the exact stopped Grafana container, SQLite
  `PRAGMA integrity_check` in immutable read-only mode, rejection of nonempty
  rollback-journal/WAL sidecars, and a local archive.

It queries PostgreSQL in a read-only transaction for active job IDs/counts,
checks Redis/PostgreSQL accounting equality, rejects nonzero work, rejects
unsafe archive entries, and re-inspects runtime state after capture. The new
evidence root and files are mode `0500`/`0400`; every artifact, inventory,
request, and manifest is SHA-256 bound. A failed capture leaves a mode `0700`
partial directory for forensic inspection instead of deleting possible backup
evidence.

## Apply-gated Grafana restore executor

`scripts/maintenance/restore_grafana_runtime_volume.py` converts the inert
Grafana step into a separately reviewed operation. It consumes both the
checksummed capture manifest and the checksum-bound reconciliation plan. It
rejects any mismatch among the source container ID, archive path/size/hash,
content inventory, destination-volume identity, operation ID, and copier image
digest. The exact copier image must already exist locally; neither dry-run nor
apply may pull an unreviewed image.

Live preconditions:

- the exact captured Grafana source container remains stopped and not
  restarting, with no `/var/lib/grafana` mount;
- the exact destination volume already exists, is unattached, and is empty;
- the capture manifest, request, archive, and reconciliation plan retain their
  recorded SHA-256 values;
- the digest-pinned helper image provides `sh`, `find`, `tar`, `chown`, and
  `chmod` and has been separately audited;
- the restore-evidence parent exists outside the source workspace and the new
  output directory does not exist.

Render and retain the dry-run restore plan:

```bash
python3 manuals_rag/scripts/maintenance/restore_grafana_runtime_volume.py \
  --manifest /secure/manuals-rag/runtime-volume-evidence-20261022/manifest.json \
  --reconciliation-plan /secure/manuals-rag/runtime-volume-plan.json \
  > /secure/manuals-rag/grafana-restore-plan.json
```

After reviewing its `restore_plan_sha256`, apply exactly that plan:

```bash
python3 manuals_rag/scripts/maintenance/restore_grafana_runtime_volume.py \
  --manifest /secure/manuals-rag/runtime-volume-evidence-20261022/manifest.json \
  --reconciliation-plan /secure/manuals-rag/runtime-volume-plan.json \
  --output-dir /secure/manuals-rag/grafana-restore-evidence-20261022 \
  --apply \
  --accept-plan-sha256 <reviewed-restore-plan-sha256>
```

Apply rechecks emptiness using a read-only mount, pre-validates every archive
entry, stages and revalidates an exact checksum-bound archive copy, and
restores from that copy with networking disabled, a read-only root filesystem,
`no-new-privileges`, all capabilities dropped, then only `CHOWN`,
`DAC_OVERRIDE`, and `FOWNER` added. It rejects links, devices, traversal,
absolute paths, and unsupported archive types; strips group/world access and
sets the data tree to numeric owner `472:472`.

After restore, it remounts the destination read-only, creates a verification
archive, proves exact content-inventory equality, verifies every entry's
ownership and safe mode, and runs SQLite `PRAGMA integrity_check` with
`mode=ro&immutable=1`. The mode `0500` evidence directory contains the accepted
plan, read-only verification archive, extracted verification database, and a
checksummed restore-evidence manifest. If apply fails after writing begins, it
does not clean or retry the partial volume; provision and review a new empty
destination instead.

The executor never stops, starts, or recreates a service and never creates,
deletes, prunes, or auto-cleans a volume.

## Dry-run planner contract

Create a request with schema
`manuals_rag_runtime_volume_reconciliation_request_v1`. Each service contains
`container`, `source_kind`, `source_volume`, `destination_volume`, and the exact
`mount_target`. Use `source_kind: "volume"` for Redis and Prometheus. For the
currently audited Grafana container, use `source_kind: "container-layer"` and
`source_volume: null`. A copy/restore request also requires an audited copier
image in immutable `name@sha256:<digest>` form.

The `redis_evidence` object contains:

- `save`: `rdb_last_bgsave_status`, `rdb_changes_since_last_save`,
  `rdb_last_save_time`, `aof_enabled`, and `aof_last_write_status` (`ok` when
  enabled, otherwise `not-applicable`);
- `data_inventory`: positive `file_count`, positive `total_bytes`, and SHA-256;
- `queues`: normalized `ingest`, `embed`, and `reindex` depths, all zero;
- `active_jobs`: the three PostgreSQL active-job counts, all zero;
- `accounting`: `matched: true`, zero `outstanding_count`, and identical Redis
  and PostgreSQL outstanding-ID SHA-256 values.

The `preservation_evidence` object contains `prometheus` and `grafana`. Each
entry includes its approved method, a regular non-symlink backup artifact with
absolute path/size/SHA-256, a source inventory, and
`restore_verification_required: true`.

Run the planner without granting it write authority:

```bash
python3 manuals_rag/scripts/maintenance/plan_runtime_volume_reconciliation.py \
  --request /secure/manuals-rag/runtime-volume-request.json \
  --output /secure/manuals-rag/runtime-volume-plan.json
```

It performs only `docker volume inspect`, `docker container inspect`, and
`docker container ls`. The output is checksum-bound, has `dry_run: true` and
`execution_supported: false`, and lists container start/stop, Compose down,
volume create/remove/prune, recreation, and data copy as prohibited automatic
actions. Any generated copier `argv` is review material, not an executable
authorization.

After review, rerun the preflight immediately before a separately authorized
migration. Then verify exact source/destination inventories, Grafana database
integrity and login/dashboard state, Prometheus query continuity/retention,
Redis AOF/RDB load status, empty queues, and PostgreSQL queue accounting before
allowing dependent services to resume.

## Redis RDB-to-AOF policy

The audited anonymous Redis volume is RDB-only. It is safe to rebind to the
new `/data` mount with the explicit RDB configuration after all planner gates
pass. It is **not** safe to add `appendonly yes` only at restart: Redis warns
that changing startup configuration instead of converting the live database
can lose data. A future AOF adoption requires its own authorized procedure:
back up `dump.rdb`, enable AOF on the live server, wait until no rewrite is in
progress or scheduled and the last rewrite status is `ok`, verify key/job
accounting, persist the configuration, and only then restart. That conversion
is intentionally outside this volume-reconciliation plan.
