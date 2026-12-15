-- Durable user feedback for Agent questions.  Each row keeps the complete
-- server-owned run snapshot so feedback can become a reproducible regression
-- case without relying on volatile UI memory.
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
