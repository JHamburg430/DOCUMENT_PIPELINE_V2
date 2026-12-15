-- P0 tenant-isolation hardening.
--
-- Existing installations predate tenant columns on operational records.  The
-- explicit local-tenant backfill preserves those records without guessing an
-- owner from caller-controlled JSON.  Deploy this migration before deploying
-- API/workers that write the new NOT NULL columns.

create unique index if not exists corpora_tenant_id_id_uidx
    on corpora (tenant_id, id);

create unique index if not exists source_documents_tenant_id_id_uidx
    on source_documents (tenant_id, id);

do $$
begin
    if not exists (
        select 1
        from pg_constraint
        where conrelid = 'public.source_documents'::regclass
          and conname = 'source_documents_tenant_corpus_fk'
    ) then
        alter table source_documents
            add constraint source_documents_tenant_corpus_fk
            foreign key (tenant_id, corpus_id)
            references corpora (tenant_id, id)
            not valid;
    end if;
end $$;
alter table source_documents validate constraint source_documents_tenant_corpus_fk;

alter table ingestion_runs add column if not exists tenant_id text;
update ingestion_runs ir
set tenant_id = sd.tenant_id
from source_documents sd
where ir.source_document_id = sd.id and ir.tenant_id is null;
alter table ingestion_runs alter column tenant_id set not null;
create index if not exists ingestion_runs_tenant_updated_idx
    on ingestion_runs (tenant_id, updated_at desc);
create unique index if not exists ingestion_runs_tenant_id_id_uidx
    on ingestion_runs (tenant_id, id);
do $$
begin
    if not exists (
        select 1
        from pg_constraint
        where conrelid = 'public.ingestion_runs'::regclass
          and conname = 'ingestion_runs_tenant_document_fk'
    ) then
        alter table ingestion_runs
            add constraint ingestion_runs_tenant_document_fk
            foreign key (tenant_id, source_document_id)
            references source_documents (tenant_id, id)
            not valid;
    end if;
end $$;
alter table ingestion_runs validate constraint ingestion_runs_tenant_document_fk;

alter table ingestion_run_steps add column if not exists tenant_id text;
update ingestion_run_steps steps
set tenant_id = runs.tenant_id
from ingestion_runs runs
where steps.run_id = runs.id and steps.tenant_id is null;
alter table ingestion_run_steps alter column tenant_id set not null;
create index if not exists ingestion_run_steps_tenant_run_idx
    on ingestion_run_steps (tenant_id, run_id, sequence);
do $$
begin
    if not exists (
        select 1
        from pg_constraint
        where conrelid = 'public.ingestion_run_steps'::regclass
          and conname = 'ingestion_run_steps_tenant_run_fk'
    ) then
        alter table ingestion_run_steps
            add constraint ingestion_run_steps_tenant_run_fk
            foreign key (tenant_id, run_id)
            references ingestion_runs (tenant_id, id)
            on delete cascade
            not valid;
    end if;
end $$;
alter table ingestion_run_steps validate constraint ingestion_run_steps_tenant_run_fk;

alter table app_runs add column if not exists tenant_id text;
update app_runs set tenant_id = 'local-tenant' where tenant_id is null;
alter table app_runs alter column tenant_id set not null;
create unique index if not exists app_runs_tenant_id_id_uidx
    on app_runs (tenant_id, id);
create index if not exists app_runs_tenant_updated_idx
    on app_runs (tenant_id, updated_at desc);

alter table app_run_events add column if not exists tenant_id text;
update app_run_events events
set tenant_id = runs.tenant_id
from app_runs runs
where events.run_id = runs.id and events.tenant_id is null;
alter table app_run_events alter column tenant_id set not null;
create index if not exists app_run_events_tenant_run_event_idx
    on app_run_events (tenant_id, run_id, event_index);
do $$
begin
    if not exists (
        select 1
        from pg_constraint
        where conrelid = 'public.app_run_events'::regclass
          and conname = 'app_run_events_tenant_run_fk'
    ) then
        alter table app_run_events
            add constraint app_run_events_tenant_run_fk
            foreign key (tenant_id, run_id)
            references app_runs (tenant_id, id)
            on delete cascade
            not valid;
    end if;
end $$;
alter table app_run_events validate constraint app_run_events_tenant_run_fk;

alter table feedback add column if not exists tenant_id text;
update feedback set tenant_id = 'local-tenant' where tenant_id is null;
alter table feedback alter column tenant_id set not null;
create index if not exists feedback_tenant_created_idx
    on feedback (tenant_id, created_at desc);
