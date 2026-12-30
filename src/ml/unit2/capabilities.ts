export type DatasetId = "bank" | "credit" | "digits";
export type ModelId = "reference" | "bagging" | "rf" | "adaboost" | "xgboost" | "catboost" | "stacking" | "knn" | "gbdt" | "dummy";
export type TaskId = "binary" | "multiclass";
export type ExecutionMode = "live-typescript" | "live-library" | "notebook-reference" | "precomputed" | "unavailable";

export interface ModelCapability {
  id: ModelId;
  algorithm: string;
  backend: string;
  tasks: TaskId[];
  datasets: DatasetId[];
  missing: "impute-median" | "native-or-impute";
  probability: "binary-score" | "class-label" | "none";
  live: boolean;
  mode: ExecutionMode;
  unavailableReason?: string;
}

const ALL: DatasetId[] = ["bank", "credit", "digits"];

export const MODEL_CAPABILITIES: Record<ModelId, ModelCapability> = {
  dummy: {
    id: "dummy",
    algorithm: "majority baseline",
    backend: "TypeScript",
    tasks: ["binary", "multiclass"],
    datasets: ALL,
    missing: "impute-median",
    probability: "class-label",
    live: true,
    mode: "live-typescript",
  },
  reference: {
    id: "reference",
    algorithm: "logistic regression",
    backend: "TypeScript",
    tasks: ["binary"],
    datasets: ["bank", "credit"],
    missing: "impute-median",
    probability: "binary-score",
    live: true,
    mode: "live-typescript",
    unavailableReason: "The live logistic model is binary. Digits need a multiclass classifier.",
  },
  bagging: {
    id: "bagging",
    algorithm: "bagged trees",
    backend: "TypeScript",
    tasks: ["binary", "multiclass"],
    datasets: ALL,
    missing: "native-or-impute",
    probability: "binary-score",
    live: true,
    mode: "live-typescript",
  },
  rf: {
    id: "rf",
    algorithm: "random forest",
    backend: "TypeScript",
    tasks: ["binary", "multiclass"],
    datasets: ALL,
    missing: "native-or-impute",
    probability: "binary-score",
    live: true,
    mode: "live-typescript",
  },
  adaboost: {
    id: "adaboost",
    algorithm: "AdaBoost SAMME",
    backend: "TypeScript",
    tasks: ["binary"],
    datasets: ["bank", "credit"],
    missing: "impute-median",
    probability: "binary-score",
    live: true,
    mode: "live-typescript",
    unavailableReason: "Live AdaBoost is binary SAMME. Digits stay on KNN and the multiclass forest.",
  },
  xgboost: {
    id: "xgboost",
    algorithm: "XGBoost",
    backend: "Pyodide / notebook reference",
    tasks: ["binary"],
    datasets: ["credit"],
    missing: "native-or-impute",
    probability: "binary-score",
    live: true,
    mode: "live-library",
    unavailableReason: "A live depth-3 tree is not XGBoost. Use the Pyodide XGBoost action, or the notebook reference.",
  },
  catboost: {
    id: "catboost",
    algorithm: "CatBoost",
    backend: "offline precompute",
    tasks: ["binary"],
    datasets: ["bank", "credit"],
    missing: "native-or-impute",
    probability: "none",
    live: false,
    mode: "precomputed",
    unavailableReason: "CatBoost is not fitted live. Credit uses the notebook reference. Bank Marketing uses the site CatBoost precompute.",
  },
  stacking: {
    id: "stacking",
    algorithm: "OOF stacking: forest + depth-3 tree + logistic + KNN",
    backend: "TypeScript",
    tasks: ["binary"],
    datasets: ["credit", "bank"],
    missing: "impute-median",
    probability: "binary-score",
    live: true,
    mode: "live-typescript",
    unavailableReason: "Live stacking is binary. Digits stacking is not implemented; use KNN or the multiclass forest.",
  },
  knn: {
    id: "knn",
    algorithm: "KNN",
    backend: "TypeScript",
    tasks: ["binary", "multiclass"],
    datasets: ALL,
    missing: "impute-median",
    probability: "binary-score",
    live: true,
    mode: "live-typescript",
  },
  gbdt: {
    id: "gbdt",
    algorithm: "Unit 1 histogram GBDT",
    backend: "Unit 1 lab",
    tasks: ["binary"],
    datasets: ["bank"],
    missing: "native-or-impute",
    probability: "binary-score",
    live: false,
    mode: "unavailable",
    unavailableReason: "Unit 1 GBDT runs in the bank lab. This Unit 2 lab does not substitute a depth-3 tree.",
  },
};

export function capabilityFor(model: string): ModelCapability {
  return MODEL_CAPABILITIES[(model as ModelId)] ?? MODEL_CAPABILITIES.dummy;
}

export function canFitLive(model: string, dataset: DatasetId, task: TaskId): { ok: boolean; reason: string; capability: ModelCapability } {
  const capability = capabilityFor(model);
  if (!capability.datasets.includes(dataset) || !capability.tasks.includes(task)) {
    return { ok: false, reason: capability.unavailableReason ?? `${capability.algorithm} is not available for ${dataset}.`, capability };
  }
  if (!capability.live || capability.mode === "unavailable" || capability.mode === "precomputed") {
    return { ok: false, reason: capability.unavailableReason ?? `${capability.algorithm} is not fitted live.`, capability };
  }
  if (model === "xgboost") {
    return { ok: false, reason: capability.unavailableReason ?? "Use the Pyodide XGBoost action.", capability };
  }
  return { ok: true, reason: "", capability };
}
