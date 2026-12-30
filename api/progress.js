import { createHash } from "node:crypto";
import pg from "pg";
import { PROGRESS_MAX_BYTES, bucketKey, capProgress, clientAddress, takeLimit, tooMany } from "./rate-limit.js";

function json(data, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "content-type": "application/json", "cache-control": "private, no-store" },
  });
}

function sameOrigin(request) {
  const site = request.headers.get("sec-fetch-site");
  if (site) return site === "same-origin" || site === "none";
  const origin = request.headers.get("origin");
  if (!origin) return false;
  try {
    return new URL(origin).host === new URL(request.url).host;
  } catch {
    return false;
  }
}

function cookieValue(request, name) {
  const raw = request.headers.get("cookie") ?? "";
  for (const part of raw.split(";")) {
    const [key, ...rest] = part.trim().split("=");
    if (key === name) return decodeURIComponent(rest.join("="));
  }
  return null;
}

async function studentId(pool, request) {
  const token = cookieValue(request, "gbp_session");
  if (!token) return null;
  const found = await pool.query(
    `select student_id from sessions where token_hash = $1 and expires_at > now()`,
    [createHash("sha256").update(token).digest("hex")],
  );
  return found.rows[0]?.student_id ?? null;
}

export async function GET(request) {
  try {
    const url = process.env.DATABASE_URL?.trim() ?? "";
    if (!url) return json({ error: "DATABASE_URL is not set" }, 500);
    const pool = new pg.Pool({ connectionString: url, max: 1 });
    try {
      const id = await studentId(pool, request);
      if (!id) return json({ error: "Sign in required" }, 401);
      const stored = await pool.query("select payload from student_progress where student_id = $1", [id]);
      return json({ progress: stored.rows[0]?.payload ?? { chapters: {}, exercises: {}, presets: [] } });
    } finally {
      await pool.end();
    }
  } catch (error) {
    return json({ error: error instanceof Error ? error.message : "Progress read failed" }, 500);
  }
}

export async function PUT(request) {
  try {
    if (!sameOrigin(request)) return json({ error: "Forbidden" }, 403);
    const url = process.env.DATABASE_URL?.trim() ?? "";
    if (!url) return json({ error: "DATABASE_URL is not set" }, 500);
    const raw = await request.text();
    if (raw.length > PROGRESS_MAX_BYTES) return json({ error: "Progress save is too large." }, 413);
    let body = {};
    try {
      body = JSON.parse(raw || "{}");
    } catch {
      return json({ error: "Progress save must be JSON." }, 400);
    }
    const progress = capProgress(body.progress);
    const pool = new pg.Pool({ connectionString: url, max: 1 });
    try {
      const id = await studentId(pool, request);
      if (!id) return json({ error: "Sign in required" }, 401);
      const ipOk = await takeLimit(pool, bucketKey("progress-ip", clientAddress(request)), 80, 60 * 1000);
      const accountOk = await takeLimit(pool, bucketKey("progress-account", id), 40, 60 * 1000);
      if (!ipOk || !accountOk) return tooMany();
      await pool.query(
        `insert into student_progress (student_id, payload, updated_at) values ($1, $2::jsonb, now())
         on conflict (student_id) do update set payload = excluded.payload, updated_at = now()`,
        [id, JSON.stringify(progress)],
      );
      return json({ progress });
    } finally {
      await pool.end();
    }
  } catch (error) {
    return json({ error: error instanceof Error ? error.message : "Progress save failed" }, 500);
  }
}
