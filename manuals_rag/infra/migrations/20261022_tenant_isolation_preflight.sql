-- Read-only, fail-closed preflight for 20261022_tenant_isolation.sql.
-- This file is included by the controlled migration runner. It assumes the
-- caller has started a transaction and fixed search_path to pg_catalog,public.

do $preflight$
declare
    candidate_table text;
    candidate_column text;
    failures bigint;
begin
    if pg_is_in_recovery() then
        raise exception 'TENANT_MIGRATION_PREFLIGHT: database is a read-only replica';
    end if;

    foreach candidate_table in array array[
        'corpora',
        'source_documents',
        'ingestion_runs',
        'ingestion_run_steps',
        'app_runs',
        'app_run_events',
        'feedback'
    ] loop
        if to_regclass('public.' || candidate_table) is null then
            raise exception 'TENANT_MIGRATION_PREFLIGHT: missing public.%', candidate_table;
        end if;
    end loop;

    -- These columns drive the backfill joins and must match the expected
    -- schema before any AccessExclusiveLock is requested by ALTER TABLE.
    for candidate_table, candidate_column in
        select * from (values
            ('corpora', 'id'),
            ('corpora', 'tenant_id'),
            ('source_documents', 'id'),
            ('source_documents', 'tenant_id'),
            ('source_documents', 'corpus_id'),
            ('ingestion_runs', 'id'),
            ('ingestion_runs', 'source_document_id'),
            ('ingestion_runs', 'updated_at'),
            ('ingestion_run_steps', 'run_id'),
            ('ingestion_run_steps', 'sequence'),
            ('app_runs', 'id'),
            ('app_runs', 'updated_at'),
            ('app_run_events', 'run_id'),
            ('app_run_events', 'event_index'),
            ('feedback', 'created_at')
        ) required(table_name, column_name)
    loop
        if not exists (
            select 1
            from pg_attribute attribute
            where attribute.attrelid = ('public.' || candidate_table)::regclass
              and attribute.attname = candidate_column
              and attribute.attnum > 0
              and not attribute.attisdropped
        ) then
            raise exception 'TENANT_MIGRATION_PREFLIGHT: missing public.%.%',
                candidate_table, candidate_column;
        end if;
    end loop;

    -- A pre-existing tenant_id column must be text. ADD COLUMN IF NOT EXISTS
    -- must never silently accept a conflicting schema left by a partial or
    -- unrelated rollout.
    foreach candidate_table in array array[
        'ingestion_runs',
        'ingestion_run_steps',
        'app_runs',
        'app_run_events',
        'feedback'
    ] loop
        if exists (
            select 1
            from pg_attribute attribute
            where attribute.attrelid = ('public.' || candidate_table)::regclass
              and attribute.attname = 'tenant_id'
              and attribute.attnum > 0
              and not attribute.attisdropped
              and attribute.atttypid <> 'pg_catalog.text'::regtype
        ) then
            raise exception 'TENANT_MIGRATION_PREFLIGHT: public.%.tenant_id is not text',
                candidate_table;
        end if;
        if exists (
            select 1
            from pg_attribute attribute
            where attribute.attrelid = ('public.' || candidate_table)::regclass
              and attribute.attname = 'tenant_id'
              and attribute.attnum > 0
              and not attribute.attisdropped
        ) then
            execute format(
                'select count(*) from public.%I where tenant_id is not null and btrim(tenant_id) = ''''',
                candidate_table
            ) into failures;
            if failures <> 0 then
                raise exception 'TENANT_MIGRATION_PREFLIGHT: public.% has % blank tenant_id values',
                    candidate_table, failures;
            end if;
        end if;
    end loop;

    select count(*) into failures
    from public.corpora
    where tenant_id is null or btrim(tenant_id) = '';
    if failures <> 0 then
        raise exception 'TENANT_MIGRATION_PREFLIGHT: corpora has % null/blank tenant owners', failures;
    end if;

    select count(*) into failures
    from public.source_documents
    where tenant_id is null or btrim(tenant_id) = '';
    if failures <> 0 then
        raise exception 'TENANT_MIGRATION_PREFLIGHT: source_documents has % null/blank tenant owners', failures;
    end if;

    select count(*) into failures
    from public.source_documents document
    left join public.corpora corpus
      on corpus.id = document.corpus_id
     and corpus.tenant_id = document.tenant_id
    where corpus.id is null;
    if failures <> 0 then
        raise exception 'TENANT_MIGRATION_PREFLIGHT: % source_documents have no same-tenant corpus', failures;
    end if;

    select count(*) into failures
    from public.ingestion_runs run
    left join public.source_documents document on document.id = run.source_document_id
    where document.id is null;
    if failures <> 0 then
        raise exception 'TENANT_MIGRATION_PREFLIGHT: % ingestion_runs are orphaned', failures;
    end if;

    if exists (
        select 1 from pg_attribute
        where attrelid = 'public.ingestion_runs'::regclass
          and attname = 'tenant_id' and attnum > 0 and not attisdropped
    ) then
        execute $query$
            select count(*)
            from public.ingestion_runs run
            join public.source_documents document on document.id = run.source_document_id
            where run.tenant_id is not null and run.tenant_id <> document.tenant_id
        $query$ into failures;
        if failures <> 0 then
            raise exception 'TENANT_MIGRATION_PREFLIGHT: % ingestion_runs conflict with document tenant', failures;
        end if;
    end if;

    select count(*) into failures
    from public.ingestion_run_steps step
    left join public.ingestion_runs run on run.id = step.run_id
    where run.id is null;
    if failures <> 0 then
        raise exception 'TENANT_MIGRATION_PREFLIGHT: % ingestion_run_steps are orphaned', failures;
    end if;

    if exists (
        select 1 from pg_attribute
        where attrelid = 'public.ingestion_run_steps'::regclass
          and attname = 'tenant_id' and attnum > 0 and not attisdropped
    ) and exists (
        select 1 from pg_attribute
        where attrelid = 'public.ingestion_runs'::regclass
          and attname = 'tenant_id' and attnum > 0 and not attisdropped
    ) then
        execute $query$
            select count(*)
            from public.ingestion_run_steps step
            join public.ingestion_runs run on run.id = step.run_id
            where step.tenant_id is not null
              and run.tenant_id is not null
              and step.tenant_id <> run.tenant_id
        $query$ into failures;
        if failures <> 0 then
            raise exception 'TENANT_MIGRATION_PREFLIGHT: % ingestion_run_steps conflict with run tenant', failures;
        end if;
    end if;

    select count(*) into failures
    from public.app_run_events event
    left join public.app_runs run on run.id = event.run_id
    where run.id is null;
    if failures <> 0 then
        raise exception 'TENANT_MIGRATION_PREFLIGHT: % app_run_events are orphaned', failures;
    end if;

    if exists (
        select 1 from pg_attribute
        where attrelid = 'public.app_run_events'::regclass
          and attname = 'tenant_id' and attnum > 0 and not attisdropped
    ) and exists (
        select 1 from pg_attribute
        where attrelid = 'public.app_runs'::regclass
          and attname = 'tenant_id' and attnum > 0 and not attisdropped
    ) then
        execute $query$
            select count(*)
            from public.app_run_events event
            join public.app_runs run on run.id = event.run_id
            where event.tenant_id is not null
              and run.tenant_id is not null
              and event.tenant_id <> run.tenant_id
        $query$ into failures;
        if failures <> 0 then
            raise exception 'TENANT_MIGRATION_PREFLIGHT: % app_run_events conflict with run tenant', failures;
        end if;
    end if;

    -- Explicit collision checks for every new unique tenant/id index. Existing
    -- primary keys make these zero in the intended schema; retaining the checks
    -- protects installations whose constraints drifted.
    select count(*) into failures from (
        select tenant_id, id from public.corpora group by tenant_id, id having count(*) > 1
    ) collisions;
    if failures <> 0 then
        raise exception 'TENANT_MIGRATION_PREFLIGHT: corpora tenant/id collisions=%', failures;
    end if;
    select count(*) into failures from (
        select tenant_id, id from public.source_documents group by tenant_id, id having count(*) > 1
    ) collisions;
    if failures <> 0 then
        raise exception 'TENANT_MIGRATION_PREFLIGHT: source_documents tenant/id collisions=%', failures;
    end if;

    -- A conflicting object with an expected index name must be diagnosed before
    -- CREATE INDEX IF NOT EXISTS can silently skip it.
    for candidate_table, candidate_column in
        select * from (values
            ('corpora_tenant_id_id_uidx', 'corpora'),
            ('source_documents_tenant_id_id_uidx', 'source_documents'),
            ('ingestion_runs_tenant_updated_idx', 'ingestion_runs'),
            ('ingestion_runs_tenant_id_id_uidx', 'ingestion_runs'),
            ('ingestion_run_steps_tenant_run_idx', 'ingestion_run_steps'),
            ('app_runs_tenant_id_id_uidx', 'app_runs'),
            ('app_runs_tenant_updated_idx', 'app_runs'),
            ('app_run_events_tenant_run_event_idx', 'app_run_events'),
            ('feedback_tenant_created_idx', 'feedback')
        ) expected(index_name, table_name)
    loop
        if to_regclass('public.' || candidate_table) is not null and not exists (
            select 1
            from pg_index index_catalog
            join pg_class index_relation on index_relation.oid = index_catalog.indexrelid
            where index_relation.relnamespace = 'public'::regnamespace
              and index_relation.relname = candidate_table
              and index_catalog.indrelid = ('public.' || candidate_column)::regclass
        ) then
            raise exception 'TENANT_MIGRATION_PREFLIGHT: public.% exists but is not an index on public.%',
                candidate_table, candidate_column;
        end if;
    end loop;
end
$preflight$;

select json_build_object(
    'schema', 'manuals_rag_tenant_migration_preflight_v1',
    'database', current_database(),
    'database_bytes', pg_database_size(current_database()),
    'app_run_events', (select count(*) from public.app_run_events),
    'status', 'passed'
)::text as tenant_migration_preflight;
