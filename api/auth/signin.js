import { createHash, randomBytes, scrypt as scryptCb, timingSafeEqual } from "node:crypto";
import { promisify } from "node:util";
import pg from "pg";
import { bucketKey, clientAddress, takeLimit, tooMany } from "../rate-limit.js";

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

async function verifyPassword(password, stored) {
  const [scheme, salt, hash] = String(stored).split("$");
  if (scheme !== "scrypt" || !salt || !hash) return false;
  const bits = Buffer.from(await scrypt(password, salt, 32));
  const expected = Buffer.from(hash, "hex");
  return expected.length === bits.length && timingSafeEqual(expected, bits);
}

function normalize(input) {
  const value = input && typeof input === "object" ? input : {};
  return {
    chapters: value.chapters && typeof value.chapters === "object" ? value.chapters : {},
    exercises: value.exercises && typeof value.exercises === "object" ? value.exercises : {},
    presets: Array.isArray(value.presets) ? value.presets.slice(0, 40) : [],
  };
}

function mergeProgress(base, incoming) {
  const chapters = { ...base.chapters };
  for (const [id, value] of Object.entries(incoming.chapters)) {
    const prev = chapters[id];
    chapters[id] = { done: Boolean(prev?.done || value.done), checkpoint: prev?.checkpoint ?? value.checkpoint };
  }
  const seen = new Set(base.presets.map((preset) => preset.id));
  return {
    chapters,
    exercises: { ...incoming.exercises, ...base.exercises },
    presets: [...base.presets, ...incoming.presets.filter((preset) => !seen.has(preset.id))].slice(0, 40),
  };
}

export async function POST(request) {
  try {
    if (!sameOrigin(request)) return json({ error: "Forbidden" }, 403);
    const url = process.env.DATABASE_URL?.trim() ?? "";
    if (!url) return json({ error: "DATABASE_URL is not set" }, 500);
    const body = await request.json().catch(() => ({}));
    const email = String(body.email ?? "").trim().toLowerCase();
    const password = String(body.password ?? "");
    const pool = new pg.Pool({ connectionString: url, max: 1 });
    try {
      const ipOk = await takeLimit(pool, bucketKey("signin-ip", clientAddress(request)), 10, 15 * 60 * 1000);
      const emailOk = await takeLimit(pool, bucketKey("signin-email", email || "missing"), 8, 15 * 60 * 1000);
      if (!ipOk || !emailOk) return tooMany();
      const found = await pool.query("select id, name, email, password_hash from students where email = $1", [email]);
      const student = found.rows[0];
      if (!student || !(await verifyPassword(password, student.password_hash))) {
        return json({ error: "Email or password does not match." }, 401);
      }
      const stored = await pool.query("select payload from student_progress where student_id = $1", [student.id]);
      const progress = mergeProgress(normalize(stored.rows[0]?.payload), normalize(body.progress));
      await pool.query(
        `insert into student_progress (student_id, payload, updated_at) values ($1, $2::jsonb, now())
         on conflict (student_id) do update set payload = excluded.payload, updated_at = now()`,
        [student.id, JSON.stringify(progress)],
      );
      const token = randomBytes(32).toString("hex");
      await pool.query("insert into sessions (token_hash, student_id, expires_at) values ($1, $2, now() + interval '30 days')", [
        createHash("sha256").update(token).digest("hex"),
        student.id,
      ]);
      return json({ account: { id: student.id, name: student.name, email: student.email }, progress }, 200, {
        "set-cookie": sessionCookie(token),
      });
    } finally {
      await pool.end();
    }
  } catch (error) {
    return json({ error: error instanceof Error ? error.message : "Sign-in failed" }, 500);
  }
}
