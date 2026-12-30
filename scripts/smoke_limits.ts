/**
 * Checks the scripted agent and the auth rate limits against a running local server.
 * Usage: npx tsx scripts/smoke_limits.ts http://127.0.0.1:4174
 */
import { readFileSync } from "node:fs";

const base = process.argv[2] ?? "http://127.0.0.1:4174";

function assert(cond: boolean, msg: string): void {
  if (!cond) throw new Error(`ASSERTION FAILED: ${msg}`);
}

const assess = readFileSync(new URL("../api/agent/assess.js", import.meta.url), "utf8");
assert(!assess.includes("api.openai.com"), "agent route must not call a paid model");
assert(!assess.includes("OPENAI_API_KEY"), "agent route must not read a paid-model key");
assert(assess.includes("LIVE_MODEL = false"), "live model flag stays off");

const agent = await fetch(`${base}/api/agent/assess`, {
  method: "POST",
  headers: { "content-type": "application/json" },
  body: JSON.stringify({ live: true, sentence: "She has paid on time." }),
});
const agentBody = await agent.json() as { mode?: string; liveModel?: boolean; result?: { probability_of_default?: number } };
assert(agent.status === 200, `scripted agent status ${agent.status}`);
assert(agentBody.mode === "scripted", "agent response is scripted");
assert(agentBody.liveModel === false, "live model flag is false");
assert(agentBody.result?.probability_of_default === 0.087, "scripted demo still scores the notebook example");

const stamp = Date.now();
const accountEmail = `progress-${stamp}@example.com`;
const signup = await fetch(`${base}/api/auth/signup`, {
  method: "POST",
  headers: { "content-type": "application/json", origin: base },
  body: JSON.stringify({ name: "Progress Check", email: accountEmail, password: "password12", progress: { chapters: {}, exercises: {}, presets: [] } }),
});
assert(signup.status === 200, `progress account signup ${signup.status}`);
const cookie = signup.headers.get("set-cookie")?.split(";")[0] ?? "";
let sawProgressLimit = false;
for (let i = 0; i < 45; i++) {
  const response = await fetch(`${base}/api/progress`, {
    method: "PUT",
    headers: { "content-type": "application/json", origin: base, cookie },
    body: JSON.stringify({ progress: { chapters: { "baselines-and-costs": { done: true } }, exercises: {}, presets: [] } }),
  });
  if (response.status === 429) {
    sawProgressLimit = true;
    break;
  }
  assert(response.status === 200, `progress save ${i} status ${response.status}`);
}
assert(sawProgressLimit, "progress save returns 429 after the limit");

const huge = await fetch(`${base}/api/progress`, {
  method: "PUT",
  headers: { "content-type": "application/json", origin: base, cookie },
  body: JSON.stringify({ progress: { chapters: {}, exercises: {}, presets: [], pad: "x".repeat(40_000) } }),
});
assert(huge.status === 413 || huge.status === 429, `oversized progress status ${huge.status}`);
let sawSignupLimit = false;
for (let i = 0; i < 8; i++) {
  const response = await fetch(`${base}/api/auth/signup`, {
    method: "POST",
    headers: { "content-type": "application/json", origin: base },
    body: JSON.stringify({
      name: "Limit Check",
      email: `limit-${stamp}-${i}@example.com`,
      password: "password12",
      progress: { chapters: {}, exercises: {}, presets: [] },
    }),
  });
  if (response.status === 429) {
    const body = await response.json() as { error?: string };
    assert(Boolean(body.error), "429 signup returns a clear error");
    sawSignupLimit = true;
    break;
  }
  assert(response.status === 200, `signup ${i} status ${response.status}`);
}
assert(sawSignupLimit, "sign-up returns 429 after the limit");

let sawSigninLimit = false;
for (let i = 0; i < 12; i++) {
  const response = await fetch(`${base}/api/auth/signin`, {
    method: "POST",
    headers: { "content-type": "application/json", origin: base },
    body: JSON.stringify({ email: `missing-${stamp}@example.com`, password: "wrong-password", progress: {} }),
  });
  if (response.status === 429) {
    sawSigninLimit = true;
    break;
  }
  assert(response.status === 401, `signin ${i} status ${response.status}`);
}
assert(sawSigninLimit, "sign-in returns 429 after the limit");

console.log("smoke_limits: ok");
