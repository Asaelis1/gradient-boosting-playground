import { execSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const SHA_FILE = resolve(process.cwd(), "build-sha.txt");

function normalizeSha(value: string | undefined | null): string | null {
  const sha = value?.trim();
  if (!sha) return null;
  if (!/^[0-9a-f]{7,40}$/i.test(sha)) return null;
  return sha.slice(0, 7).toLowerCase();
}

function readEnvSha(): string | null {
  return normalizeSha(process.env.VITE_BUILD_SHA) ?? normalizeSha(process.env.BUILD_SHA);
}

function readGitSha(): string | null {
  try {
    return normalizeSha(execSync("git rev-parse --short HEAD", { encoding: "utf8" }));
  } catch {
    return null;
  }
}

function readFileSha(): string | null {
  try {
    return normalizeSha(readFileSync(SHA_FILE, "utf8"));
  } catch {
    return null;
  }
}

function getBuildSha(): string {
  // Prefer a publish-time stamp of the commit being deployed. A committed file
  // cannot contain its own commit SHA, so the publish step writes this file
  // after the last commit and the host build reads it.
  return readEnvSha() ?? readFileSha() ?? readGitSha() ?? "dev";
}

export default defineConfig({
  plugins: [react()],
  define: {
    __BUILD_SHA__: JSON.stringify(getBuildSha()),
  },
  worker: {
    format: "es",
  },
  server: {
    host: "127.0.0.1",
    port: 4173,
  },
  preview: {
    host: "127.0.0.1",
    port: 4173,
  },
});
