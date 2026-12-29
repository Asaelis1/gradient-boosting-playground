export interface Account {
  id: string;
  name: string;
  email: string;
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

const ANON_KEY = "gbp.progress.v1.anon";
export const EMPTY_PROGRESS: ProgressState = { chapters: {}, exercises: {}, presets: [] };

function readJson<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key);
    return raw ? (JSON.parse(raw) as T) : fallback;
  } catch {
    return fallback;
  }
}

export function loadLocalProgress(): ProgressState {
  const stored = readJson<ProgressState>(ANON_KEY, EMPTY_PROGRESS);
  return {
    chapters: stored.chapters ?? {},
    exercises: stored.exercises ?? {},
    presets: stored.presets ?? [],
  };
}

export function saveLocalProgress(progress: ProgressState): void {
  localStorage.setItem(ANON_KEY, JSON.stringify(progress));
}

async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    credentials: "same-origin",
    ...init,
    headers: { "content-type": "application/json", ...(init?.headers ?? {}) },
  });
  const body = (await response.json().catch(() => ({}))) as T & { error?: string };
  if (!response.ok) throw new Error(body.error || `Request failed (${response.status})`);
  return body;
}

export async function fetchSession(): Promise<{ account: Account | null; progress: ProgressState | null }> {
  return api("/api/auth/session");
}

export async function signUp(name: string, email: string, password: string, progress: ProgressState) {
  return api<{ account: Account; progress: ProgressState }>("/api/auth/signup", {
    method: "POST",
    body: JSON.stringify({ name, email, password, progress }),
  });
}

export async function signIn(email: string, password: string, progress: ProgressState) {
  return api<{ account: Account; progress: ProgressState }>("/api/auth/signin", {
    method: "POST",
    body: JSON.stringify({ email, password, progress }),
  });
}

export async function signOut(): Promise<void> {
  await api("/api/auth/signout", { method: "POST", body: "{}" });
}

export async function saveRemoteProgress(progress: ProgressState): Promise<void> {
  await api("/api/progress", { method: "PUT", body: JSON.stringify({ progress }) });
}
