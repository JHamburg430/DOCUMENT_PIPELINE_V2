\set ON_ERROR_STOP on
set transaction read only;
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
    when :'expected_app_run_events'::bigint < 0
      or (select count(*) from public.app_run_events) = :'expected_app_run_events'::bigint
    then 1 else 0 end as app_run_events_shape_check;
\ir 20261022_tenant_isolation_preflight.sql
