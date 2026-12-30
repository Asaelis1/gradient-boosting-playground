import { createHash } from "node:crypto";
import pg from "pg";

function json(data, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "content-type": "application/json", "cache-control": "private, no-store" },
  });
}

function cookieValue(request, name) {
  const raw = request.headers.get("cookie") ?? "";
  for (const part of raw.split(";")) {
    const [key, ...rest] = part.trim().split("=");
    if (key === name) return decodeURIComponent(rest.join("="));
  }
  return null;
}

export async function GET(request) {
  try {
    const url = process.env.DATABASE_URL?.trim() ?? "";
    if (!url) return json({ error: "DATABASE_URL is not set" }, 500);
    const pool = new pg.Pool({ connectionString: url, max: 1 });
    try {
      const token = cookieValue(request, "gbp_session");
      if (!token) return json({ account: null, progress: null });
      const tokenHash = createHash("sha256").update(token).digest("hex");
      const found = await pool.query(
        `select s.id, s.name, s.email
         from sessions x join students s on s.id = x.student_id
         where x.token_hash = $1 and x.expires_at > now()`,
        [tokenHash],
      );
      const account = found.rows[0];
      if (!account) return json({ account: null, progress: null });
      const progress = await pool.query("select payload from student_progress where student_id = $1", [account.id]);
      return json({ account, progress: progress.rows[0]?.payload ?? { chapters: {}, exercises: {}, presets: [] } });
    } finally {
      await pool.end();
    }
  } catch (error) {
    return json({ error: error instanceof Error ? error.message : "Session check failed" }, 500);
  }
}
