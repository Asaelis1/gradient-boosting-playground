export interface Account {
  id: string;
  name: string;
  email: string;
  salt: string;
  hash: string;
}

export interface CheckpointAnswer {
  choice: string;
  revealed: boolean;
}

export interface SavedPreset {
  id: string;
  name: string;
  query: string;
  savedAt: string;
}

export interface ProgressState {
  chapters: Record<string, { done: boolean; checkpoint?: CheckpointAnswer }>;
  exercises: Record<string, CheckpointAnswer>;
  presets: SavedPreset[];
}

const USERS_KEY = "gbp.accounts.v1";
const SESSION_KEY = "gbp.session.v1";
const progressKey = (owner: string) => `gbp.progress.v1.${owner}`;

export const EMPTY_PROGRESS: ProgressState = { chapters: {}, exercises: {}, presets: [] };

function readJson<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key);
    return raw ? (JSON.parse(raw) as T) : fallback;
  } catch {
    return fallback;
  }
}

function writeJson(key: string, value: unknown): void {
  localStorage.setItem(key, JSON.stringify(value));
}

function bytesToHex(bytes: ArrayBuffer | Uint8Array): string {
  const arr = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  return Array.from(arr, (b) => b.toString(16).padStart(2, "0")).join("");
}

async function hashPassword(password: string, saltHex: string): Promise<string> {
  const enc = new TextEncoder();
  const salt = Uint8Array.from(saltHex.match(/.{2}/g) ?? [], (h) => parseInt(h, 16));
  const key = await crypto.subtle.importKey("raw", enc.encode(password), "PBKDF2", false, ["deriveBits"]);
  const bits = await crypto.subtle.deriveBits(
    { name: "PBKDF2", salt, iterations: 120_000, hash: "SHA-256" },
    key,
    256,
  );
  return bytesToHex(bits);
}

function randomSalt(): string {
  const bytes = new Uint8Array(16);
  crypto.getRandomValues(bytes);
  return bytesToHex(bytes);
}

export function listAccounts(): Account[] {
  return readJson<Account[]>(USERS_KEY, []);
}

export function currentAccount(): Account | null {
  const id = localStorage.getItem(SESSION_KEY);
  if (!id) return null;
  return listAccounts().find((a) => a.id === id) ?? null;
}

export function loadProgress(owner: string): ProgressState {
  const stored = readJson<ProgressState>(progressKey(owner), EMPTY_PROGRESS);
  return {
    chapters: stored.chapters ?? {},
    exercises: stored.exercises ?? {},
    presets: stored.presets ?? [],
  };
}

export function saveProgress(owner: string, progress: ProgressState): void {
  writeJson(progressKey(owner), progress);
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
  const presets = [...base.presets, ...incoming.presets.filter((p) => !seen.has(p.id))];
  return { chapters, exercises, presets };
}

export async function signUp(name: string, email: string, password: string): Promise<Account> {
  const cleanName = name.trim();
  const cleanEmail = email.trim().toLowerCase();
  if (!cleanName || !cleanEmail || password.length < 8) {
    throw new Error("Enter a name, an email, and a password of at least 8 characters.");
  }
  const accounts = listAccounts();
  if (accounts.some((a) => a.email === cleanEmail)) {
    throw new Error("An account with that email already exists. Sign in instead.");
  }
  const salt = randomSalt();
  const account: Account = {
    id: crypto.randomUUID(),
    name: cleanName,
    email: cleanEmail,
    salt,
    hash: await hashPassword(password, salt),
  };
  writeJson(USERS_KEY, [...accounts, account]);
  localStorage.setItem(SESSION_KEY, account.id);
  const merged = mergeProgress(loadProgress(account.id), loadProgress("anon"));
  saveProgress(account.id, merged);
  return account;
}

export async function signIn(email: string, password: string): Promise<Account> {
  const cleanEmail = email.trim().toLowerCase();
  const account = listAccounts().find((a) => a.email === cleanEmail);
  if (!account) throw new Error("No account matches that email.");
  const hash = await hashPassword(password, account.salt);
  if (hash !== account.hash) throw new Error("That password does not match.");
  localStorage.setItem(SESSION_KEY, account.id);
  const merged = mergeProgress(loadProgress(account.id), loadProgress("anon"));
  saveProgress(account.id, merged);
  return account;
}

export function signOut(): void {
  localStorage.removeItem(SESSION_KEY);
}

export function progressOwner(account: Account | null): string {
  return account?.id ?? "anon";
}
