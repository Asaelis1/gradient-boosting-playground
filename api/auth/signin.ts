import { handleSignin } from "../../src/server/auth";

export async function POST(request: Request): Promise<Response> {
  return handleSignin(request);
}
