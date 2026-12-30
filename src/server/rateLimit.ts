import { createHash } from "node:crypto";
import { sql } from "./db";

export function clientAddress(request: Request): string {
  const real = request.headers.get("x-real-ip")?.trim();
  if (real) return real;
  const forwarded = request.headers.get("x-forwarded-for");
  if (forwarded) {
    const parts = forwarded.split(",").map((part) => part.trim()).filter(Boolean);
    if (parts.length) return parts[parts.length - 1];
  }
  return "local";
}

export function bucketKey(kind: string, value: string): string {
  return `${kind}:${createHash("sha256").update(value).digest("hex").slice(0, 32)}`;
}

export async function takeLimit(bucket: string, limit: number, windowMs: number): Promise<boolean> {
  await sql("delete from rate_limits where window_start < now() - interval '2 hours'");
  const rows = await sql<{ hits: number }>(
    `insert into rate_limits (bucket, window_start, hits)
     values ($1, now(), 1)
     on conflict (bucket) do update set
       hits = case
         when rate_limits.window_start < now() - ($2::int * interval '1 millisecond') then 1
         else rate_limits.hits + 1
       end,
       window_start = case
         when rate_limits.window_start < now() - ($2::int * interval '1 millisecond') then now()
         else rate_limits.window_start
       end
     returning hits`,
    [bucket, windowMs],
  );
  return (rows[0]?.hits ?? limit + 1) <= limit;
}

export const PRESET_CAP = 40;
export const PROGRESS_MAX_BYTES = 32_768;
