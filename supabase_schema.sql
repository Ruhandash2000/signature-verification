-- Run this once in your Supabase project's SQL Editor to store verification history.

create table if not exists public.verifications (
  id uuid primary key default gen_random_uuid(),
  created_at timestamptz not null default now(),
  reference_filename text,
  query_filename text,
  verdict text not null check (verdict in ('MATCHED', 'MANUAL REVIEW', 'MISMATCHED')),
  similarity_percent numeric(5, 2) not null,
  euclidean_distance numeric(8, 4) not null,
  threshold_used numeric(8, 4),
  verifier_mode text not null,
  detector_mode text not null,
  processing_time_ms numeric(10, 2)
);

-- Enable Row Level Security (backend uses SUPABASE_SERVICE_ROLE_KEY to insert)
alter table public.verifications enable row level security;

create index if not exists idx_verifications_created_at
  on public.verifications (created_at desc);
