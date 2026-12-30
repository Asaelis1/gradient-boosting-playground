import { createHash, randomBytes, scrypt as scryptCb } from "node:crypto";
import { promisify } from "node:util";
import pg from "pg";
import { bucketKey, capProgress, clientAddress, takeLimit, tooMany } from "../rate-limit.js";

const scrypt = promisify(scryptCb);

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

function sessionCookie(token) {
  const secure = process.env.CURSOR_APP_ID ? "; Secure" : "";
  return `gbp_session=${encodeURIComponent(token)}; HttpOnly; SameSite=Lax; Path=/; Max-Age=${30 * 86400}${secure}`;
}

async function hashPassword(password) {
  const salt = randomBytes(16).toString("hex");
  const bits = await scrypt(password, salt, 32);
  return `scrypt$${salt}$${Buffer.from(bits).toString("hex")}`;
}

function mergeProgress(incoming) {
  const value = incoming && typeof incoming === "object" ? incoming : {};
  return {
    chapters: value.chapters && typeof value.chapters === "object" ? value.chapters : {},
    exercises: value.exercises && typeof value.exercises === "object" ? value.exercises : {},
    presets: Array.isArray(value.presets) ? value.presets.slice(0, 40) : [],
  };
}


export async function POST(request) {
  try {
    if (!sameOrigin(request)) return json({ error: "Forbidden" }, 403);
    const url = process.env.DATABASE_URL?.trim() ?? "";
    if (!url) return json({ error: "DATABASE_URL is not set" }, 500);
    const pool = new pg.Pool({ connectionString: url, max: 1 });
    try {
      const allowed = await takeLimit(pool, bucketKey("signup-ip", clientAddress(request)), 5, 60 * 60 * 1000);
      if (!allowed) return tooMany();
      const body = await request.json().catch(() => ({}));
      const name = String(body.name ?? "").trim();
      const email = String(body.email ?? "").trim().toLowerCase();
      const password = String(body.password ?? "");
      if (!name || !email || password.length < 8) {
        return json({ error: "Enter a name, an email, and a password of at least 8 characters." }, 400);
      }
      const existing = await pool.query("select id from students where email = $1", [email]);
      if (existing.rows.length) return json({ error: "An account with that email already exists. Sign in instead." }, 409);
      const id = randomBytes(16).toString("hex");
      await pool.query("insert into students (id, name, email, password_hash) values ($1, $2, $3, $4)", [
        id,
        name,
        email,
        await hashPassword(password),
      ]);
      const progress = capProgress(body.progress);
      await pool.query(
        `insert into student_progress (student_id, payload, updated_at) values ($1, $2::jsonb, now())`,
        [id, JSON.stringify(progress)],
      );
      const token = randomBytes(32).toString("hex");
      const tokenHash = createHash("sha256").update(token).digest("hex");
      await pool.query("insert into sessions (token_hash, student_id, expires_at) values ($1, $2, now() + interval '30 days')", [
        tokenHash,
        id,
      ]);
      return json({ account: { id, name, email }, progress }, 200, { "set-cookie": sessionCookie(token) });
    } finally {
      await pool.end();
    }
  } catch (error) {
    return json({ error: error instanceof Error ? error.message : "Sign-up failed" }, 500);
  }
}
