-- VisionGuard Supabase PostgreSQL Schema & Storage Setup
-- Run this SQL in the Supabase SQL Editor (Dashboard -> SQL Editor -> New Query)

create extension if not exists "pgcrypto";

-- 1. Traffic Violations Table
create table if not exists public.violations (
    id uuid primary key default gen_random_uuid(),
    violation_id text unique not null,
    vehicle_id integer not null,
    vehicle_type text not null,
    violation_type text not null check (
        violation_type in ('wrong_way_driving', 'solid_line_crossing', 'emergency_lane_misuse')
    ),
    plate_number text default 'UNKNOWN',
    plate_confidence double precision default 0.0,
    lane_id text,
    source_name text default 'default_camera',
    source_type text default 'video',
    confidence double precision default 0.0,
    speed_px_per_sec double precision default 0.0,
    detected_at timestamptz not null default now(),
    video_timestamp_sec double precision default 0.0,
    image_path text,
    clip_path text,
    plate_image_path text,
    image_url text,
    clip_url text,
    plate_image_url text,
    bbox jsonb default '[]'::jsonb,
    metadata jsonb default '{}'::jsonb,
    review_status text default 'unverified' check (
        review_status in ('unverified', 'confirmed', 'false_positive')
    ),
    created_at timestamptz not null default now()
);

create index if not exists idx_violations_detected_at on public.violations (detected_at desc);
create index if not exists idx_violations_type on public.violations (violation_type);
create index if not exists idx_violations_plate on public.violations (plate_number);
create index if not exists idx_violations_source on public.violations (source_name);

-- 2. Traffic Analytics / Monitoring Sessions Table
create table if not exists public.traffic_sessions (
    id uuid primary key default gen_random_uuid(),
    session_id text unique not null,
    source_name text not null,
    source_type text not null,
    started_at timestamptz not null default now(),
    ended_at timestamptz,
    frames_processed integer default 0,
    total_vehicles integer default 0,
    total_violations integer default 0,
    vehicle_counts jsonb default '{}'::jsonb,
    violation_counts jsonb default '{}'::jsonb,
    lane_counts jsonb default '{}'::jsonb,
    avg_fps double precision default 0.0,
    metadata jsonb default '{}'::jsonb,
    created_at timestamptz not null default now()
);

create index if not exists idx_traffic_sessions_started_at on public.traffic_sessions (started_at desc);

-- 3. Storage Bucket for Evidence Images & Video Clips
insert into storage.buckets (id, name, public)
values ('violation-evidence', 'violation-evidence', true)
on conflict (id) do nothing;

-- 4. Row Level Security (RLS) Policies
-- Adjust these policies according to your production authentication requirements.
alter table public.violations enable row level security;
alter table public.traffic_sessions enable row level security;

drop policy if exists "Allow anon read violations" on public.violations;
create policy "Allow anon read violations"
    on public.violations for select
    using (true);

drop policy if exists "Allow anon insert violations" on public.violations;
create policy "Allow anon insert violations"
    on public.violations for insert
    with check (true);

drop policy if exists "Allow anon update violations" on public.violations;
create policy "Allow anon update violations"
    on public.violations for update
    using (true);

drop policy if exists "Allow anon delete violations" on public.violations;
create policy "Allow anon delete violations"
    on public.violations for delete
    using (true);

drop policy if exists "Allow anon read traffic_sessions" on public.traffic_sessions;
create policy "Allow anon read traffic_sessions"
    on public.traffic_sessions for select
    using (true);

drop policy if exists "Allow anon insert traffic_sessions" on public.traffic_sessions;
create policy "Allow anon insert traffic_sessions"
    on public.traffic_sessions for insert
    with check (true);

drop policy if exists "Allow anon update traffic_sessions" on public.traffic_sessions;
create policy "Allow anon update traffic_sessions"
    on public.traffic_sessions for update
    using (true);

-- Storage bucket policies for 'violation-evidence'
drop policy if exists "Public read violation evidence" on storage.objects;
create policy "Public read violation evidence"
    on storage.objects for select
    using (bucket_id = 'violation-evidence');

drop policy if exists "Allow upload violation evidence" on storage.objects;
create policy "Allow upload violation evidence"
    on storage.objects for insert
    with check (bucket_id = 'violation-evidence');

drop policy if exists "Allow update violation evidence" on storage.objects;
create policy "Allow update violation evidence"
    on storage.objects for update
    using (bucket_id = 'violation-evidence');
