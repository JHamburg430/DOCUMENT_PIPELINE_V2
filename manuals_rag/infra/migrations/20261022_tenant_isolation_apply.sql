-- Controlled application wrapper. Do not invoke this file directly: use
-- scripts/maintenance/run_tenant_isolation_migration.py, which verifies the
-- migration checksum and recovery evidence before psql starts this transaction.

\set ON_ERROR_STOP on
set local search_path = pg_catalog, public;
set local lock_timeout = :'lock_timeout';
set local statement_timeout = :'statement_timeout';
set local idle_in_transaction_session_timeout = :'idle_timeout';

select 1 / case when current_database() = :'expected_database' then 1 else 0 end
    as expected_database_identity_check;
select 1 / case
    when pg_database_size(current_database()) >= :'minimum_database_bytes'::bigint then 1 else 0 end
    as minimum_database_size_check;
select 1 / case
    when (select count(*) from public.app_run_events) = :'expected_app_run_events'::bigint then 1 else 0 end
    as app_run_events_shape_check;

do $lock$
begin
    if not pg_try_advisory_xact_lock(764332, 20261022) then
        raise exception 'TENANT_MIGRATION_LOCKED: another tenant migration owns the advisory lock';
    end if;
end
$lock$;

\ir 20261022_tenant_isolation_preflight.sql

create temporary table tenant_migration_row_counts (
    table_name text primary key,
    row_count bigint not null
) on commit drop;

insert into tenant_migration_row_counts (table_name, row_count)
values
    ('corpora', (select count(*) from public.corpora)),
    ('source_documents', (select count(*) from public.source_documents)),
    ('ingestion_runs', (select count(*) from public.ingestion_runs)),
    ('ingestion_run_steps', (select count(*) from public.ingestion_run_steps)),
    ('app_runs', (select count(*) from public.app_runs)),
    ('app_run_events', (select count(*) from public.app_run_events)),
    ('feedback', (select count(*) from public.feedback));

-- Execute twice in the same transaction. This is both an application and a
-- database-specific idempotency proof. Either pass aborts atomically on error.
\ir 20261022_tenant_isolation.sql
\ir 20261022_tenant_isolation.sql

do $row_invariants$
declare
    changed_tables text;
begin
    select string_agg(before.table_name, ', ' order by before.table_name)
    into changed_tables
    from tenant_migration_row_counts before
    join (
        select 'corpora'::text as table_name, count(*)::bigint as row_count from public.corpora
        union all select 'source_documents', count(*) from public.source_documents
        union all select 'ingestion_runs', count(*) from public.ingestion_runs
        union all select 'ingestion_run_steps', count(*) from public.ingestion_run_steps
        union all select 'app_runs', count(*) from public.app_runs
        union all select 'app_run_events', count(*) from public.app_run_events
        union all select 'feedback', count(*) from public.feedback
    ) after using (table_name)
    where before.row_count <> after.row_count;

    if changed_tables is not null then
        raise exception 'TENANT_MIGRATION_ROW_COUNT_CHANGED: %', changed_tables;
    end if;
end
$row_invariants$;

\ir 20261022_tenant_isolation_postflight.sql

select json_build_object(
    'schema', 'manuals_rag_tenant_migration_apply_v1',
    'database', current_database(),
    'migration', '20261022_tenant_isolation.sql',
    'idempotency_passes', 2,
    'row_counts', (select json_object_agg(table_name, row_count) from tenant_migration_row_counts),
    'status', 'passed'
)::text as tenant_migration_apply;
