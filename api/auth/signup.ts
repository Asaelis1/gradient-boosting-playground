import { handleSignup } from "../../src/server/auth";

export async function POST(request: Request): Promise<Response> {
  return handleSignup(request);
}
