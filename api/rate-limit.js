import { createHash } from "node:crypto";

export function clientAddress(request) {
  const real = request.headers.get("x-real-ip")?.trim();
  if (real) return real;
  const forwarded = request.headers.get("x-forwarded-for");
  if (forwarded) {
    const parts = forwarded.split(",").map((part) => part.trim()).filter(Boolean);
    // The nearest proxy appends the address it saw. A caller can prepend values.
    if (parts.length) return parts[parts.length - 1];
  }
  return "local";
}

export function bucketKey(kind, value) {
  return `${kind}:${createHash("sha256").update(value).digest("hex").slice(0, 32)}`;
}

export async function takeLimit(pool, bucket, limit, windowMs) {
  await pool.query("delete from rate_limits where window_start < now() - interval '2 hours'");
  const result = await pool.query(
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
  return (result.rows[0]?.hits ?? limit + 1) <= limit;
}

export function tooMany() {
  return new Response(JSON.stringify({ error: "Too many requests. Wait a minute and try again." }), {
    status: 429,
    headers: { "content-type": "application/json", "cache-control": "private, no-store", "retry-after": "60" },
  });
}

export const PRESET_CAP = 40;
export const PROGRESS_MAX_BYTES = 32_768;

export function capProgress(progress) {
  const value = progress && typeof progress === "object" ? progress : {};
  return {
    chapters: value.chapters && typeof value.chapters === "object" ? value.chapters : {},
    exercises: value.exercises && typeof value.exercises === "object" ? value.exercises : {},
    presets: Array.isArray(value.presets) ? value.presets.slice(0, PRESET_CAP) : [],
  };
}
