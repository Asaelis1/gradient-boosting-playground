import { createHash } from "node:crypto";
import pg from "pg";

function json(data, status = 200, headers = {}) {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "content-type": "application/json", "cache-control": "private, no-store", ...headers },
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

export async function POST(request) {
  try {
    if (!sameOrigin(request)) return json({ error: "Forbidden" }, 403);
    const url = process.env.DATABASE_URL?.trim() ?? "";
    const token = cookieValue(request, "gbp_session");
    if (url && token) {
      const pool = new pg.Pool({ connectionString: url, max: 1 });
      try {
        await pool.query("delete from sessions where token_hash = $1", [createHash("sha256").update(token).digest("hex")]);
      } finally {
        await pool.end();
      }
    }
    const secure = process.env.CURSOR_APP_ID ? "; Secure" : "";
    return json({ ok: true }, 200, {
      "set-cookie": `gbp_session=; HttpOnly; SameSite=Lax; Path=/; Max-Age=0${secure}`,
    });
  } catch (error) {
    return json({ error: error instanceof Error ? error.message : "Sign-out failed" }, 500);
  }
}
