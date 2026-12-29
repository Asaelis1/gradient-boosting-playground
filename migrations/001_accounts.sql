create table if not exists students (
  id text primary key,
  name text not null,
  email text not null unique,
  password_hash text not null,
  created_at timestamptz not null default now()
);

create table if not exists sessions (
  token_hash text primary key,
  student_id text not null references students(id),
  created_at timestamptz not null default now(),
  expires_at timestamptz not null
);

create table if not exists student_progress (
  student_id text primary key references students(id),
  payload jsonb not null,
  updated_at timestamptz not null default now()
);

create index if not exists sessions_student_id_idx on sessions (student_id);
