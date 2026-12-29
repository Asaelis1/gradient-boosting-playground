import { handleProgressGet, handleProgressPut } from "../src/server/auth";

export async function GET(request: Request): Promise<Response> {
  return handleProgressGet(request);
}

export async function PUT(request: Request): Promise<Response> {
  return handleProgressPut(request);
}
