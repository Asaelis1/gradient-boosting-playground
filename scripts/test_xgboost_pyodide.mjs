/**
 * Live check: can Pyodide 0.27.5 load XGBoost 2.1.2 and approach the notebook?
 * Notebook reference, saved outputs: early-stopped refit test AUC 0.781.
 * Tolerance used here: absolute test-AUC gap of 0.015, because the notebook
 * does not record library versions and says a version change can move the third decimal.
 */
import { readFileSync, writeFileSync } from "node:fs";
import { loadPyodide } from "pyodide";

const NOTEBOOK_TEST_AUC = 0.781;
const TOLERANCE = 0.015;

const started = Date.now();
const pyodide = await loadPyodide({ indexURL: new URL("../node_modules/pyodide/", import.meta.url).pathname });
const pyodideMs = Date.now() - started;

const pkgStart = Date.now();
await pyodide.loadPackage(["numpy", "scikit-learn", "xgboost"]);
const packageMs = Date.now() - pkgStart;

const credit = JSON.parse(readFileSync(new URL("../public/data/credit-default.json", import.meta.url), "utf8"));
pyodide.globals.set("credit_json", JSON.stringify({ features: credit.features, cols: credit.cols, y: credit.y }));

const fitStart = Date.now();
const raw = await pyodide.runPythonAsync(`
import json, time
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import xgboost as xgb

payload = json.loads(credit_json)
X = np.column_stack([payload["cols"][name] for name in payload["features"]]).astype(float)
y = np.asarray(payload["y"], dtype=int)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=1, stratify=y)
Xfit, Xval, yfit, yval = train_test_split(Xtr, ytr, test_size=0.2, random_state=1, stratify=ytr)
model = xgb.XGBClassifier(
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=3,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="auc",
    early_stopping_rounds=50,
    tree_method="hist",
    random_state=1,
    n_jobs=1,
)
t0 = time.time()
model.fit(Xfit, yfit, eval_set=[(Xfit, yfit), (Xval, yval)], verbose=False)
fit_seconds = time.time() - t0
best = int(model.best_iteration) + 1
stopped = int(model.best_iteration) + 1 + 50
refit = xgb.XGBClassifier(
    n_estimators=best,
    learning_rate=0.05,
    max_depth=3,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="auc",
    tree_method="hist",
    random_state=1,
    n_jobs=1,
)
refit.fit(Xtr, ytr)
test_auc = float(roc_auc_score(yte, refit.predict_proba(Xte)[:, 1]))
val_auc = float(roc_auc_score(yval, model.predict_proba(Xval)[:, 1]))
json.dumps({
    "xgboost": xgb.__version__,
    "bestRound": best,
    "stoppedAfter": min(stopped, 1000),
    "validationAuc": val_auc,
    "testAuc": test_auc,
    "fitSeconds": fit_seconds,
})
`);
const fitMs = Date.now() - fitStart;
const result = JSON.parse(raw);
const gap = Math.abs(result.testAuc - NOTEBOOK_TEST_AUC);
const report = {
  label: "Pyodide 0.27.5 XGBoost check against the notebook refit test AUC",
  pyodideLoadMs: pyodideMs,
  packageLoadMs: packageMs,
  fitAndScoreMs: fitMs,
  notebookTestAuc: NOTEBOOK_TEST_AUC,
  tolerance: TOLERANCE,
  gap,
  agrees: gap <= TOLERANCE,
  ...result,
};
writeFileSync(new URL("../public/data/xgboost-pyodide.json", import.meta.url), JSON.stringify(report, null, 2));
console.log(JSON.stringify(report, null, 2));
if (!report.agrees) process.exitCode = 2;
