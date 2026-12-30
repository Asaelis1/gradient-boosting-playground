export const EXPERIMENT_CONTRACT_VERSION = "unit2-experiment-v1";

export interface ExperimentSpec {
  version: typeof EXPERIMENT_CONTRACT_VERSION;
  dataset: "bank" | "credit" | "digits";
  datasetVersion: string;
  rowIds: number[];
  task: "binary" | "multiclass";
  positiveClass: string;
  preprocessing: { impute: "train-median"; scale: "none" | "standard-train" };
  model: string;
  backend: string;
  requested: Record<string, number | string | boolean>;
  effective: Record<string, number | string | boolean>;
  seed: number;
  folds: number;
  scoring: "auc" | "accuracy";
  policy: string;
}

export interface SavedRun {
  id: string;
  spec: ExperimentSpec;
  algorithm: string;
  backend: string;
  trainScore: number | null;
  testScore: number | null;
  metric: "auc" | "accuracy";
  fitMs: number;
  predictMs: number;
  note: string;
  savedAt: string;
}

const KEY = "unit2-saved-runs-v1";

export function loadSavedRuns(): SavedRun[] {
  try {
    const raw = localStorage.getItem(KEY);
    return raw ? (JSON.parse(raw) as SavedRun[]) : [];
  } catch {
    return [];
  }
}

export function saveRun(run: SavedRun): SavedRun[] {
  const next = [run, ...loadSavedRuns().filter((item) => item.id !== run.id)].slice(0, 20);
  localStorage.setItem(KEY, JSON.stringify(next));
  return next;
}

export function clearSavedRuns(): void {
  localStorage.removeItem(KEY);
}
