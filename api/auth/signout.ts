import { handleSignout } from "../../src/server/auth";

export async function POST(request: Request): Promise<Response> {
  return handleSignout(request);
}
