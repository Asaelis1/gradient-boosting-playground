import { createHash, randomBytes, scrypt as scryptCb, timingSafeEqual } from "node:crypto";
import { promisify } from "node:util";
import { sql } from "./db";
import { PRESET_CAP, PROGRESS_MAX_BYTES, bucketKey, clientAddress, takeLimit } from "./rateLimit";

const scrypt = promisify(scryptCb);
const SESSION_COOKIE = "gbp_session";
const SESSION_DAYS = 30;

export interface PublicAccount {
  id: string;
  name: string;
  email: string;
}

export interface ProgressState {
  chapters: Record<string, { done: boolean; checkpoint?: { choice: string; revealed: boolean } }>;
  exercises: Record<string, { choice: string; revealed: boolean }>;
  presets: { id: string; name: string; query: string; savedAt: string }[];
}

export const EMPTY_PROGRESS: ProgressState = { chapters: {}, exercises: {}, presets: [] };

function json(data: unknown, status = 200, headers?: HeadersInit): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "content-type": "application/json", "cache-control": "private, no-store", ...headers },
  });
}

function sameOrigin(request: Request): boolean {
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

function cookieValue(request: Request, name: string): string | null {
  const raw = request.headers.get("cookie") ?? "";
  for (const part of raw.split(";")) {
    const [k, ...rest] = part.trim().split("=");
    if (k === name) return decodeURIComponent(rest.join("="));
  }
  return null;
}

function sessionCookie(token: string, maxAge: number): string {
  const secure = process.env.CURSOR_APP_ID ? "; Secure" : "";
  return `${SESSION_COOKIE}=${encodeURIComponent(token)}; HttpOnly; SameSite=Lax; Path=/; Max-Age=${maxAge}${secure}`;
}

async function hashPassword(password: string, salt = randomBytes(16).toString("hex")): Promise<string> {
  const bits = (await scrypt(password, salt, 32)) as Buffer;
  return `scrypt$${salt}$${bits.toString("hex")}`;
}

async function verifyPassword(password: string, stored: string): Promise<boolean> {
  const [scheme, salt, hash] = stored.split("$");
  if (scheme !== "scrypt" || !salt || !hash) return false;
  const bits = (await scrypt(password, salt, 32)) as Buffer;
  const expected = Buffer.from(hash, "hex");
  return expected.length === bits.length && timingSafeEqual(expected, bits);
}

function hashToken(token: string): string {
  return createHash("sha256").update(token).digest("hex");
}

function normalizeProgress(input: unknown): ProgressState {
  const value = input && typeof input === "object" ? (input as ProgressState) : EMPTY_PROGRESS;
  return {
    chapters: value.chapters && typeof value.chapters === "object" ? value.chapters : {},
    exercises: value.exercises && typeof value.exercises === "object" ? value.exercises : {},
    presets: Array.isArray(value.presets) ? value.presets.slice(0, PRESET_CAP) : [],
  };
}

export function mergeProgress(base: ProgressState, incoming: ProgressState): ProgressState {
  const chapters = { ...base.chapters };
  for (const [id, value] of Object.entries(incoming.chapters)) {
    const prev = chapters[id];
    chapters[id] = {
      done: Boolean(prev?.done || value.done),
      checkpoint: prev?.checkpoint ?? value.checkpoint,
    };
  }
  const exercises = { ...incoming.exercises, ...base.exercises };
  const seen = new Set(base.presets.map((p) => p.id));
  return {
    chapters,
    exercises,
    presets: [...base.presets, ...incoming.presets.filter((p) => !seen.has(p.id))].slice(0, PRESET_CAP),
  };
}

async function readProgress(studentId: string): Promise<ProgressState> {
  const rows = await sql<{ payload: ProgressState }>("select payload from student_progress where student_id = $1", [studentId]);
  return normalizeProgress(rows[0]?.payload);
}

async function writeProgress(studentId: string, payload: ProgressState): Promise<void> {
  await sql(
    `insert into student_progress (student_id, payload, updated_at)
     values ($1, $2::jsonb, now())
     on conflict (student_id) do update set payload = excluded.payload, updated_at = now()`,
    [studentId, JSON.stringify(payload)],
  );
}

async function createSession(studentId: string): Promise<string> {
  const token = randomBytes(32).toString("hex");
  await sql("insert into sessions (token_hash, student_id, expires_at) values ($1, $2, now() + ($3 || ' days')::interval)", [
    hashToken(token),
    studentId,
    String(SESSION_DAYS),
  ]);
  return token;
}

export async function accountFromRequest(request: Request): Promise<PublicAccount | null> {
  const token = cookieValue(request, SESSION_COOKIE);
  if (!token) return null;
  const rows = await sql<PublicAccount>(
    `select s.id, s.name, s.email
     from sessions x join students s on s.id = x.student_id
     where x.token_hash = $1 and x.expires_at > now()`,
    [hashToken(token)],
  );
  return rows[0] ?? null;
}

async function readBody(request: Request): Promise<Record<string, unknown>> {
  try {
    const body = await request.json();
    return body && typeof body === "object" ? (body as Record<string, unknown>) : {};
  } catch {
    return {};
  }
}

export async function handleSignup(request: Request): Promise<Response> {
  try {
    return await signup(request);
  } catch (error) {
    return json({ error: error instanceof Error ? error.message : "Sign-up failed" }, 500);
  }
}

async function signup(request: Request): Promise<Response> {
  if (!sameOrigin(request)) return json({ error: "Forbidden" }, 403);
  if (!(await takeLimit(bucketKey("signup-ip", clientAddress(request)), 5, 60 * 60 * 1000))) {
    return json({ error: "Too many requests. Wait a minute and try again." }, 429);
  }
  const body = await readBody(request);
  const name = String(body.name ?? "").trim();
  const email = String(body.email ?? "").trim().toLowerCase();
  const password = String(body.password ?? "");
  if (!name || !email || password.length < 8) return json({ error: "Enter a name, an email, and a password of at least 8 characters." }, 400);
  const existing = await sql("select id from students where email = $1", [email]);
  if (existing.length) return json({ error: "An account with that email already exists. Sign in instead." }, 409);
  const id = randomBytes(16).toString("hex");
  await sql("insert into students (id, name, email, password_hash) values ($1, $2, $3, $4)", [
    id,
    name,
    email,
    await hashPassword(password),
  ]);
  const merged = mergeProgress(EMPTY_PROGRESS, normalizeProgress(body.progress));
  await writeProgress(id, merged);
  const token = await createSession(id);
  return json({ account: { id, name, email }, progress: merged }, 200, { "set-cookie": sessionCookie(token, SESSION_DAYS * 86400) });
}

export async function handleSignin(request: Request): Promise<Response> {
  try {
    return await signin(request);
  } catch (error) {
    return json({ error: error instanceof Error ? error.message : "Sign-in failed" }, 500);
  }
}

async function signin(request: Request): Promise<Response> {
  if (!sameOrigin(request)) return json({ error: "Forbidden" }, 403);
  const body = await readBody(request);
  const email = String(body.email ?? "").trim().toLowerCase();
  const ipOk = await takeLimit(bucketKey("signin-ip", clientAddress(request)), 10, 15 * 60 * 1000);
  const emailOk = await takeLimit(bucketKey("signin-email", email || "missing"), 8, 15 * 60 * 1000);
  if (!ipOk || !emailOk) return json({ error: "Too many requests. Wait a minute and try again." }, 429);
  const password = String(body.password ?? "");
  const rows = await sql<{ id: string; name: string; email: string; password_hash: string }>(
    "select id, name, email, password_hash from students where email = $1",
    [email],
  );
  const student = rows[0];
  if (!student || !(await verifyPassword(password, student.password_hash))) {
    return json({ error: "Email or password does not match." }, 401);
  }
  const merged = mergeProgress(await readProgress(student.id), normalizeProgress(body.progress));
  await writeProgress(student.id, merged);
  const token = await createSession(student.id);
  return json(
    { account: { id: student.id, name: student.name, email: student.email }, progress: merged },
    200,
    { "set-cookie": sessionCookie(token, SESSION_DAYS * 86400) },
  );
}

export async function handleSignout(request: Request): Promise<Response> {
  if (!sameOrigin(request)) return json({ error: "Forbidden" }, 403);
  const token = cookieValue(request, SESSION_COOKIE);
  if (token) await sql("delete from sessions where token_hash = $1", [hashToken(token)]);
  return json({ ok: true }, 200, { "set-cookie": sessionCookie("", 0) });
}

export async function handleSession(request: Request): Promise<Response> {
  try {
    const account = await accountFromRequest(request);
    if (!account) return json({ account: null, progress: null });
    return json({ account, progress: await readProgress(account.id) });
  } catch (error) {
    return json({ error: error instanceof Error ? error.message : "Session check failed" }, 500);
  }
}

export async function handleProgressGet(request: Request): Promise<Response> {
  const account = await accountFromRequest(request);
  if (!account) return json({ error: "Sign in required" }, 401);
  return json({ progress: await readProgress(account.id) });
}

export async function handleProgressPut(request: Request): Promise<Response> {
  if (!sameOrigin(request)) return json({ error: "Forbidden" }, 403);
  const account = await accountFromRequest(request);
  if (!account) return json({ error: "Sign in required" }, 401);
  const raw = await request.clone().text();
  if (raw.length > PROGRESS_MAX_BYTES) return json({ error: "Progress save is too large." }, 413);
  const ipOk = await takeLimit(bucketKey("progress-ip", clientAddress(request)), 80, 60 * 1000);
  const accountOk = await takeLimit(bucketKey("progress-account", account.id), 40, 60 * 1000);
  if (!ipOk || !accountOk) return json({ error: "Too many requests. Wait a minute and try again." }, 429);
  const body = await readBody(request);
  const progress = normalizeProgress(body.progress);
  await writeProgress(account.id, progress);
  return json({ progress });
}
