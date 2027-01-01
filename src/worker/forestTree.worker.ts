import { runDistillation, type DistillRequest } from "../ml/unit2/forestTree";

self.onmessage = (event: MessageEvent<{ id: number; request: DistillRequest }>) => {
  const { id, request } = event.data;
  try {
    const result = runDistillation(request);
    self.postMessage({ id, result });
  } catch (error) {
    self.postMessage({ id, error: error instanceof Error ? error.message : "Distillation failed" });
  }
};
