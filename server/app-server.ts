import { createReadStream, existsSync, statSync } from "node:fs";
import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import { extname, join, normalize } from "node:path";
import {
  handleProgressGet,
  handleProgressPut,
  handleSession,
  handleSignin,
  handleSignout,
  handleSignup,
} from "../src/server/auth";
import { GET as assessGet, POST as assessPost } from "../api/agent/assess.js";

const root = join(process.cwd(), "dist");
const port = Number(process.env.PORT ?? 4173);

const types: Record<string, string> = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json",
  ".gz": "application/gzip",
  ".svg": "image/svg+xml",
  ".jpg": "image/jpeg",
  ".woff": "font/woff",
  ".woff2": "font/woff2",
  ".ttf": "font/ttf",
};

async function readRequest(req: IncomingMessage): Promise<Request> {
  const host = req.headers.host ?? "127.0.0.1";
  const url = `http://${host}${req.url ?? "/"}`;
  const chunks: Buffer[] = [];
  for await (const chunk of req) chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
  const body = chunks.length ? Buffer.concat(chunks) : undefined;
  const headers = new Headers();
  for (const [key, value] of Object.entries(req.headers)) {
    if (typeof value === "string") headers.set(key, value);
    else if (Array.isArray(value)) headers.set(key, value.join(", "));
  }
  return new Request(url, { method: req.method, headers, body: req.method === "GET" || req.method === "HEAD" ? undefined : body });
}

async function writeResponse(res: ServerResponse, response: Response): Promise<void> {
  res.statusCode = response.status;
  response.headers.forEach((value, key) => res.setHeader(key, value));
  res.end(Buffer.from(await response.arrayBuffer()));
}

async function routeApi(req: IncomingMessage, res: ServerResponse): Promise<boolean> {
  const path = (req.url ?? "/").split("?")[0];
  const request = await readRequest(req);
  let response: Response | null = null;
  if (path === "/api/auth/signup" && req.method === "POST") response = await handleSignup(request);
  else if (path === "/api/auth/signin" && req.method === "POST") response = await handleSignin(request);
  else if (path === "/api/auth/signout" && req.method === "POST") response = await handleSignout(request);
  else if (path === "/api/auth/session" && req.method === "GET") response = await handleSession(request);
  else if (path === "/api/progress" && req.method === "GET") response = await handleProgressGet(request);
  else if (path === "/api/progress" && req.method === "PUT") response = await handleProgressPut(request);
  else if (path === "/api/agent/assess" && req.method === "POST") response = await assessPost(request);
  else if (path === "/api/agent/assess" && req.method === "GET") response = await assessGet();
  if (!response) return false;
  await writeResponse(res, response);
  return true;
}

function sendFile(res: ServerResponse, file: string): void {
  res.statusCode = 200;
  res.setHeader("content-type", types[extname(file)] ?? "application/octet-stream");
  createReadStream(file).pipe(res);
}

createServer(async (req, res) => {
  try {
    if (await routeApi(req, res)) return;
    const urlPath = decodeURIComponent((req.url ?? "/").split("?")[0]);
    const safe = normalize(urlPath).replace(/^(\.\.[/\\])+/, "");
    const candidate = join(root, safe === "/" ? "index.html" : safe);
    if (existsSync(candidate) && statSync(candidate).isFile()) {
      sendFile(res, candidate);
      return;
    }
    sendFile(res, join(root, "index.html"));
  } catch (error) {
    res.statusCode = 500;
    res.setHeader("content-type", "application/json");
    res.end(JSON.stringify({ error: error instanceof Error ? error.message : "Server error" }));
  }
}).listen(port, "127.0.0.1", () => {
  console.log(`app server http://127.0.0.1:${port}`);
});
