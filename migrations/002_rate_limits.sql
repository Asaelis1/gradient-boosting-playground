create table if not exists rate_limits (
  bucket text primary key,
  window_start timestamptz not null,
  hits integer not null
);
