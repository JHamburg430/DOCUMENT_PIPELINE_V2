-- Structural and data verification for 20261022_tenant_isolation.sql.
-- Any exception aborts the caller's transaction, including all migration DDL.

do $postflight$
declare
    expected record;
    observed record;
    failures bigint;
begin
    for expected in
        select * from (values
            ('ingestion_runs'),
            ('ingestion_run_steps'),
            ('app_runs'),
            ('app_run_events'),
            ('feedback')
        ) columns(table_name)
    loop
        if not exists (
            select 1
            from pg_attribute attribute
            where attribute.attrelid = ('public.' || expected.table_name)::regclass
              and attribute.attname = 'tenant_id'
              and attribute.atttypid = 'pg_catalog.text'::regtype
              and attribute.attnotnull
              and attribute.attnum > 0
              and not attribute.attisdropped
        ) then
            raise exception 'TENANT_MIGRATION_POSTFLIGHT: public.%.tenant_id is not text NOT NULL',
                expected.table_name;
        end if;
        execute format(
            'select count(*) from public.%I where tenant_id is null or btrim(tenant_id) = ''''',
            expected.table_name
        ) into failures;
        if failures <> 0 then
            raise exception 'TENANT_MIGRATION_POSTFLIGHT: public.% has % null/blank tenant IDs',
                expected.table_name, failures;
        end if;
    end loop;

    for expected in
        select * from (values
            ('corpora_tenant_id_id_uidx', 'corpora', array['tenant_id','id']::text[], array[false,false]::boolean[], true),
            ('source_documents_tenant_id_id_uidx', 'source_documents', array['tenant_id','id']::text[], array[false,false]::boolean[], true),
            ('ingestion_runs_tenant_updated_idx', 'ingestion_runs', array['tenant_id','updated_at']::text[], array[false,true]::boolean[], false),
            ('ingestion_runs_tenant_id_id_uidx', 'ingestion_runs', array['tenant_id','id']::text[], array[false,false]::boolean[], true),
            ('ingestion_run_steps_tenant_run_idx', 'ingestion_run_steps', array['tenant_id','run_id','sequence']::text[], array[false,false,false]::boolean[], false),
            ('app_runs_tenant_id_id_uidx', 'app_runs', array['tenant_id','id']::text[], array[false,false]::boolean[], true),
            ('app_runs_tenant_updated_idx', 'app_runs', array['tenant_id','updated_at']::text[], array[false,true]::boolean[], false),
            ('app_run_events_tenant_run_event_idx', 'app_run_events', array['tenant_id','run_id','event_index']::text[], array[false,false,false]::boolean[], false),
            ('feedback_tenant_created_idx', 'feedback', array['tenant_id','created_at']::text[], array[false,true]::boolean[], false)
        ) indexes(index_name, table_name, key_columns, descending_keys, is_unique)
    loop
        observed := null;
        select
            index_catalog.indisunique as is_unique,
            index_catalog.indisvalid as is_valid,
            index_catalog.indisready as is_ready,
            index_catalog.indpred is null as is_unconditional,
            index_catalog.indexprs is null as has_no_expressions,
            index_catalog.indnkeyatts as key_count,
            index_catalog.indnatts as total_attribute_count,
            array(
                select attribute.attname
                from unnest(index_catalog.indkey) with ordinality key(attnum, ordinality)
                join pg_attribute attribute
                  on attribute.attrelid = index_catalog.indrelid
                 and attribute.attnum = key.attnum
                where key.ordinality <= index_catalog.indnkeyatts
                order by key.ordinality
            ) as key_columns,
            array(
                select (option_value & 1) = 1
                from unnest(index_catalog.indoption) with ordinality option(option_value, ordinality)
                where option.ordinality <= index_catalog.indnkeyatts
                order by option.ordinality
            ) as descending_keys
        into observed
        from pg_index index_catalog
        join pg_class index_relation on index_relation.oid = index_catalog.indexrelid
        where index_relation.relnamespace = 'public'::regnamespace
          and index_relation.relname = expected.index_name
          and index_catalog.indrelid = ('public.' || expected.table_name)::regclass;

        if observed is null
           or observed.is_unique is distinct from expected.is_unique
           or observed.is_valid is distinct from true
           or observed.is_ready is distinct from true
           or observed.is_unconditional is distinct from true
           or observed.has_no_expressions is distinct from true
           or observed.key_count is distinct from cardinality(expected.key_columns)
           or observed.total_attribute_count is distinct from cardinality(expected.key_columns)
           or observed.key_columns is distinct from expected.key_columns
           or observed.descending_keys is distinct from expected.descending_keys then
            raise exception 'TENANT_MIGRATION_POSTFLIGHT: invalid index public.% on public.% (expected columns %, descending %, unique %; observed %)',
                expected.index_name, expected.table_name, expected.key_columns,
                expected.descending_keys, expected.is_unique, row_to_json(observed);
        end if;
    end loop;

    for expected in
        select * from (values
            ('source_documents_tenant_corpus_fk', 'source_documents', 'corpora',
             array['tenant_id','corpus_id']::text[], array['tenant_id','id']::text[], 'a'::char),
            ('ingestion_runs_tenant_document_fk', 'ingestion_runs', 'source_documents',
             array['tenant_id','source_document_id']::text[], array['tenant_id','id']::text[], 'a'::char),
            ('ingestion_run_steps_tenant_run_fk', 'ingestion_run_steps', 'ingestion_runs',
             array['tenant_id','run_id']::text[], array['tenant_id','id']::text[], 'c'::char),
            ('app_run_events_tenant_run_fk', 'app_run_events', 'app_runs',
             array['tenant_id','run_id']::text[], array['tenant_id','id']::text[], 'c'::char)
        ) constraints(constraint_name, child_table, parent_table, child_columns, parent_columns, delete_action)
    loop
        observed := null;
        select
            constraint_catalog.contype as constraint_type,
            constraint_catalog.convalidated as is_validated,
            constraint_catalog.confdeltype as delete_action,
            constraint_catalog.confrelid as parent_oid,
            array(
                select attribute.attname
                from unnest(constraint_catalog.conkey) with ordinality key(attnum, ordinality)
                join pg_attribute attribute
                  on attribute.attrelid = constraint_catalog.conrelid
                 and attribute.attnum = key.attnum
                order by key.ordinality
            ) as child_columns,
            array(
                select attribute.attname
                from unnest(constraint_catalog.confkey) with ordinality key(attnum, ordinality)
                join pg_attribute attribute
                  on attribute.attrelid = constraint_catalog.confrelid
                 and attribute.attnum = key.attnum
                order by key.ordinality
            ) as parent_columns
        into observed
        from pg_constraint constraint_catalog
        where constraint_catalog.conrelid = ('public.' || expected.child_table)::regclass
          and constraint_catalog.conname = expected.constraint_name;

        if observed is null
           or observed.constraint_type is distinct from 'f'::char
           or observed.is_validated is distinct from true
           or observed.delete_action is distinct from expected.delete_action
           or observed.parent_oid is distinct from ('public.' || expected.parent_table)::regclass
           or observed.child_columns is distinct from expected.child_columns
           or observed.parent_columns is distinct from expected.parent_columns then
            raise exception 'TENANT_MIGRATION_POSTFLIGHT: invalid constraint public.%.% (observed %)',
                expected.child_table, expected.constraint_name, row_to_json(observed);
        end if;
    end loop;

    select count(*) into failures
    from public.source_documents document
    left join public.corpora corpus
      on corpus.id = document.corpus_id and corpus.tenant_id = document.tenant_id
    where corpus.id is null;
    if failures <> 0 then
        raise exception 'TENANT_MIGRATION_POSTFLIGHT: source document/corpus tenant mismatches=%', failures;
    end if;

    select count(*) into failures
    from public.ingestion_runs run
    left join public.source_documents document
      on document.id = run.source_document_id and document.tenant_id = run.tenant_id
    where document.id is null;
    if failures <> 0 then
        raise exception 'TENANT_MIGRATION_POSTFLIGHT: ingestion run/document tenant mismatches=%', failures;
    end if;

    select count(*) into failures
    from public.ingestion_run_steps step
    left join public.ingestion_runs run
      on run.id = step.run_id and run.tenant_id = step.tenant_id
    where run.id is null;
    if failures <> 0 then
        raise exception 'TENANT_MIGRATION_POSTFLIGHT: ingestion step/run tenant mismatches=%', failures;
    end if;

    select count(*) into failures
    from public.app_run_events event
    left join public.app_runs run
      on run.id = event.run_id and run.tenant_id = event.tenant_id
    where run.id is null;
    if failures <> 0 then
        raise exception 'TENANT_MIGRATION_POSTFLIGHT: app event/run tenant mismatches=%', failures;
    end if;
end
$postflight$;

select json_build_object(
    'schema', 'manuals_rag_tenant_migration_postflight_v1',
    'database', current_database(),
    'database_bytes', pg_database_size(current_database()),
    'app_run_events', (select count(*) from public.app_run_events),
    'status', 'passed'
)::text as tenant_migration_postflight;
