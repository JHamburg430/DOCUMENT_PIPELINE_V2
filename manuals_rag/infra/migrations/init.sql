create extension if not exists pgcrypto;

create table if not exists corpora (
    id text primary key,
    tenant_id text not null,
    name text not null,
    permissions_json jsonb not null default '{}'::jsonb,
    unique (tenant_id, id)
);

create table if not exists source_documents (
    id uuid primary key,
    tenant_id text not null,
    corpus_id text not null,
    document_kind text not null,
    title text not null,
    manufacturer text,
    product_family text,
    product_model text,
    language text not null default 'en',
    mime_type text not null,
    source_filename text not null,
    storage_uri text not null,
    sha256 text not null,
    file_size_bytes bigint not null,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now(),
    ingest_status text not null default 'uploaded',
    current_version_id uuid,
    visibility_scope text not null default 'internal',
    permissions_tags jsonb not null default '[]'::jsonb,
    retention_policy text,
    foreign key (tenant_id, corpus_id) references corpora (tenant_id, id)
);

create unique index if not exists source_documents_tenant_id_id_uidx
    on source_documents (tenant_id, id);

create unique index if not exists source_documents_tenant_sha256_uidx
    on source_documents (tenant_id, corpus_id, sha256);

create table if not exists document_versions (
    id uuid primary key,
    source_document_id uuid not null references source_documents(id) on delete cascade,
    version_label text not null,
    revision_date date,
    effective_date date,
    supersedes_version_id uuid,
    docling_artifact_uri text,
    page_count integer not null default 0,
    parse_profile text,
    ocr_used boolean not null default false,
    table_extraction_used boolean not null default false,
    status text not null,
    ingested_at timestamptz,
    parse_warnings jsonb not null default '[]'::jsonb,
    quality_score double precision not null default 0
);

create table if not exists logical_nodes (
    id text primary key,
    document_version_id uuid not null references document_versions(id) on delete cascade,
    node_type text not null,
    ordinal integer not null,
    depth integer not null,
    heading_text text,
    section_path_json jsonb not null default '[]'::jsonb,
    page_from integer not null,
    page_to integer not null,
    text_raw text not null default '',
    text_normalized text not null default '',
    table_json jsonb,
    caption_text text,
    warning_level text,
    procedure_step_number integer,
    spec_name text,
    spec_value text,
    spec_unit text,
    keywords_json jsonb not null default '[]'::jsonb,
    citability_score double precision not null default 0,
    token_count integer not null default 0
);

create extension if not exists pg_trgm;

create table if not exists retrieval_chunks (
    id text primary key,
    document_version_id uuid not null references document_versions(id) on delete cascade,
    source_document_id uuid not null references source_documents(id) on delete cascade,
    logical_node_ids_json jsonb not null default '[]'::jsonb,
    chunk_type text not null,
    chunk_level integer not null,
    title text not null,
    section_path_text text not null,
    page_from integer not null,
    page_to integer not null,
    content text not null,
    content_for_sparse text not null,
    content_for_dense text not null,
    content_for_rerank text not null,
    metadata_json jsonb not null default '{}'::jsonb,
    content_search_compact text generated always as (
        regexp_replace(lower(coalesce(content, '')), '[^a-z0-9]+', '', 'g')
    ) stored,
    local_context_search_compact text generated always as (
        regexp_replace(
            lower(coalesce(metadata_json->>'local_rerank_context', '')),
            '[^a-z0-9]+',
            '',
            'g'
        )
    ) stored,
    metadata_search_compact text generated always as (
        regexp_replace(lower(metadata_json::text), '[^a-z0-9]+', '', 'g')
    ) stored,
    is_active boolean not null default true,
    priority_score double precision not null default 0
);

create index if not exists retrieval_chunks_active_table_content_trgm_idx
    on retrieval_chunks using gin ((regexp_replace(lower(content), '[^a-z0-9]+', '', 'g')) gin_trgm_ops)
    where is_active = true and chunk_type = 'table_record';

create index if not exists retrieval_chunks_active_content_search_trgm_idx
    on retrieval_chunks using gin (content_search_compact gin_trgm_ops)
    where is_active = true;

create index if not exists retrieval_chunks_active_local_context_search_trgm_idx
    on retrieval_chunks using gin (local_context_search_compact gin_trgm_ops)
    where is_active = true;

create index if not exists retrieval_chunks_active_metadata_search_trgm_idx
    on retrieval_chunks using gin (metadata_search_compact gin_trgm_ops)
    where is_active = true;

create index if not exists retrieval_chunks_active_corpus_type_idx
    on retrieval_chunks ((metadata_json->>'corpus_id'), chunk_type)
    where is_active = true;

create index if not exists retrieval_chunks_active_source_document_idx
    on retrieval_chunks (source_document_id)
    where is_active = true;

create index if not exists retrieval_chunks_active_document_version_idx
    on retrieval_chunks (document_version_id)
    where is_active = true;

create table if not exists document_metadata_extractions (
    source_document_id uuid primary key references source_documents(id) on delete cascade,
    document_version_id uuid not null references document_versions(id) on delete cascade,
    model text not null,
    metadata_json jsonb not null default '{}'::jsonb,
    extracted_at timestamptz not null default now()
);

create table if not exists ingestion_runs (
    id uuid primary key,
    tenant_id text not null,
    source_document_id uuid not null references source_documents(id) on delete cascade,
    document_version_id uuid not null references document_versions(id) on delete cascade,
    status text not null,
    failure_class text,
    failure_reason text,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now(),
    foreign key (tenant_id, source_document_id) references source_documents (tenant_id, id),
    unique (tenant_id, id)
);

create table if not exists ingestion_run_steps (
    run_id uuid not null references ingestion_runs(id) on delete cascade,
    tenant_id text not null,
    step_key text not null,
    sequence integer not null,
    label text not null,
    status text not null default 'queued',
    started_at timestamptz,
    completed_at timestamptz,
    duration_ms double precision,
    detail_json jsonb not null default '{}'::jsonb,
    error text,
    primary key (run_id, step_key),
    foreign key (tenant_id, run_id) references ingestion_runs (tenant_id, id) on delete cascade
);

create table if not exists feedback (
    id uuid primary key,
    tenant_id text not null,
    payload_json jsonb not null,
    created_at timestamptz not null default now()
);

create table if not exists app_runs (
    id uuid primary key,
    tenant_id text not null,
    run_type text not null,
    status text not null,
    request_json jsonb not null default '{}'::jsonb,
    progress_json jsonb not null default '{}'::jsonb,
    result_json jsonb,
    error text,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now(),
    unique (tenant_id, id)
);

create table if not exists app_run_events (
    id bigserial primary key,
    run_id uuid not null references app_runs(id) on delete cascade,
    tenant_id text not null,
    event_index integer not null,
    event_json jsonb not null,
    created_at timestamptz not null default now(),
    unique (run_id, event_index),
    foreign key (tenant_id, run_id) references app_runs (tenant_id, id) on delete cascade
);

create table if not exists agent_repair_cases (
    request_id text primary key,
    source_run_id text not null unique,
    status text not null default 'saved_for_gateway_diagnosis'
        check (status in ('saved_for_gateway_diagnosis', 'diagnosing', 'fixed', 'verified', 'closed')),
    run_snapshot jsonb not null,
    gateway_session_key text,
    gateway_handoff_status text check (gateway_handoff_status in ('pending', 'sent', 'failed')),
    gateway_handoff_error text,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

create table if not exists agent_question_feedback (
    id uuid primary key default gen_random_uuid(),
    request_id text not null references agent_repair_cases(request_id) on delete cascade,
    source_run_id text not null unique,
    question text not null,
    issue_codes jsonb not null default '[]'::jsonb check (jsonb_typeof(issue_codes) = 'array'),
    other_feedback text,
    run_snapshot jsonb not null check (jsonb_typeof(run_snapshot) = 'object'),
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);
create index if not exists agent_question_feedback_created_idx
    on agent_question_feedback (created_at desc);

create table if not exists agent_repair_fixes (
    id uuid primary key default gen_random_uuid(),
    request_id text not null references agent_repair_cases(request_id),
    root_cause text not null,
    fix_summary text not null,
    commit_sha text not null,
    regression_spec jsonb not null check (jsonb_typeof(regression_spec) = 'object'),
    verification_json jsonb not null default '{}'::jsonb,
    created_at timestamptz not null default now()
);
create index if not exists agent_repair_fixes_case_created_idx
    on agent_repair_fixes (request_id, created_at desc);

create table if not exists agent_repair_regression_runs (
    id uuid primary key default gen_random_uuid(),
    fix_id uuid not null references agent_repair_fixes(id),
    source_revision text not null,
    status text not null check (status in ('passed', 'failed', 'blocked')),
    result_json jsonb not null default '{}'::jsonb,
    error text,
    created_at timestamptz not null default now()
);
create index if not exists agent_repair_regression_runs_fix_created_idx
    on agent_repair_regression_runs (fix_id, created_at desc);

insert into corpora (id, tenant_id, name, permissions_json)
values ('manuals_vendor_keyence', 'local-tenant', 'Keyence Manuals', '{"roles":["admin","operator","end_user","auditor"]}'::jsonb)
on conflict (id) do nothing;
