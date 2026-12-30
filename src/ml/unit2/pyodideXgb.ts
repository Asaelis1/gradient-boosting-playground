const PYODIDE_VERSION = "0.27.5";
const INDEX = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;

interface PyodideInstance {
  loadPackage(pkg: string | string[]): Promise<void>;
  runPythonAsync(code: string): Promise<unknown>;
  globals: { set(name: string, value: unknown): void };
}

let loading: Promise<PyodideInstance> | null = null;

async function runtime(): Promise<PyodideInstance> {
  if (!loading) {
    loading = (async () => {
      const module = await import(/* @vite-ignore */ `${INDEX}pyodide.mjs`);
      const pyodide = (await module.loadPyodide({ indexURL: INDEX })) as PyodideInstance;
      await pyodide.loadPackage(["numpy", "scikit-learn", "xgboost"]);
      return pyodide;
    })();
  }
  return loading;
}

export async function fitPyodideXgb(x: number[][], y: number[]): Promise<{ testAuc: number; bestRound: number; loadMs: number; fitMs: number; yTest: number[]; prob: number[] }> {
  const started = performance.now();
  const pyodide = await runtime();
  const loadMs = performance.now() - started;
  pyodide.globals.set("payload", JSON.stringify({ x, y }));
  const fitStarted = performance.now();
  const raw = await pyodide.runPythonAsync(`
import json
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import xgboost as xgb
payload = json.loads(payload)
X = np.asarray(payload["x"], dtype=float)
y = np.asarray(payload["y"], dtype=int)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=1, stratify=y)
model = xgb.XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8, colsample_bytree=0.8, eval_metric="auc", early_stopping_rounds=50, tree_method="hist", random_state=1, n_jobs=1)
Xfit, Xval, yfit, yval = train_test_split(Xtr, ytr, test_size=0.2, random_state=1, stratify=ytr)
model.fit(Xfit, yfit, eval_set=[(Xval, yval)], verbose=False)
prob = model.predict_proba(Xte)[:, 1]
json.dumps({"testAuc": float(roc_auc_score(yte, prob)), "bestRound": int(model.best_iteration) + 1, "yTest": yte.astype(int).tolist(), "prob": [float(v) for v in prob]})
`);
  const parsed = JSON.parse(String(raw)) as { testAuc: number; bestRound: number; yTest: number[]; prob: number[] };
  return { ...parsed, loadMs, fitMs: performance.now() - fitStarted };
}
