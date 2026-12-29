import { handleSession } from "../../src/server/auth";

export async function GET(request: Request): Promise<Response> {
  return handleSession(request);
}
