/**
 * Lazy browser bridge to real scikit-learn IterativeImputer (BayesianRidge) via Pyodide.
 * Pinned versions: Pyodide 0.27.5 (bundles scikit-learn 1.6.1).
 * Never loaded unless the user selects Learned Multivariate Imputation or runs the Masking Demo.
 */

export const PYODIDE_VERSION = "0.27.5";
export const PYODIDE_INDEX_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;

export interface SklearnFitOptions {
  maxIter: number;
  tol: number;
  seed: number;
  initialStrategy: "mean" | "median";
  minValues?: number[];
  maxValues?: number[];
}

export interface SklearnFitResult {
  handleId: string;
  transformedTrain: number[][];
  iterations: number;
  warnings: string[];
  sklearnVersion: string;
  pyodideVersion: string;
  runtimeMs: number;
}

export interface SklearnTransformResult {
  transformed: number[][];
  warnings: string[];
}

export interface SklearnImputerBackend {
  fitTransform(matrix: number[][], colNames: string[], opts: SklearnFitOptions): Promise<SklearnFitResult>;
  transform(handleId: string, matrix: number[][]): Promise<SklearnTransformResult>;
  dispose(handleId: string): void;
}

interface PyodideInstance {
  loadPackage(pkg: string | string[]): Promise<void>;
  runPythonAsync(code: string): Promise<unknown>;
  globals: {
    set(name: string, value: unknown): void;
    delete(name: string): void;
  };
}

const PYTHON_BOOTSTRAP = `
import json, time, warnings
import numpy as np
import sklearn
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge

_IMPUTERS = {}
_SEQ = 0

def _fit_transform_imputer(matrix_json, col_names_json, opts_json):
    global _SEQ
    t0 = time.perf_counter()
    X = np.array(json.loads(matrix_json), dtype=np.float64)
    col_names = json.loads(col_names_json)
    opts = json.loads(opts_json)
    n_rows, n_cols = X.shape
    warn_list = []

    all_missing_mask = np.all(np.isnan(X), axis=0)
    valid_cols = [j for j in range(n_cols) if not all_missing_mask[j]]
    for j in range(n_cols):
        if all_missing_mask[j]:
            warn_list.append(f"Column '{col_names[j]}' is all-missing in training fold; using 0.0 fallback.")

    col_medians = np.zeros(n_cols, dtype=np.float64)
    for j in valid_cols:
        col_medians[j] = float(np.nanmedian(X[:, j]))

    _SEQ += 1
    handle_id = f"sk_imp_{_SEQ}"

    if len(valid_cols) == 0:
        out = np.zeros_like(X, dtype=np.float64)
        _IMPUTERS[handle_id] = {
            "imp": None,
            "valid_cols": valid_cols,
            "col_names": col_names,
            "col_medians": col_medians,
            "n_cols": n_cols,
        }
        return json.dumps({
            "handleId": handle_id,
            "transformedTrain": out.tolist(),
            "iterations": 0,
            "warnings": warn_list,
            "sklearnVersion": sklearn.__version__,
            "runtimeMs": (time.perf_counter() - t0) * 1000.0,
        })

    X_valid = X[:, valid_cols]
    min_vals = opts.get("minValues")
    max_vals = opts.get("maxValues")
    min_v = [min_vals[j] for j in valid_cols] if min_vals is not None else -np.inf
    max_v = [max_vals[j] for j in valid_cols] if max_vals is not None else np.inf

    imp = IterativeImputer(
        estimator=BayesianRidge(),
        max_iter=int(opts.get("maxIter", 10)),
        tol=float(opts.get("tol", 1e-3)),
        initial_strategy=str(opts.get("initialStrategy", "median")),
        random_state=int(opts.get("seed", 42)),
        min_value=min_v,
        max_value=max_v,
        keep_empty_features=False,
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        X_imp = imp.fit_transform(X_valid)
        for w in caught:
            warn_list.append(str(w.message))

    out = np.zeros_like(X, dtype=np.float64)
    for idx_pos, j in enumerate(valid_cols):
        col_out = X_imp[:, idx_pos]
        bad = ~np.isfinite(col_out)
        if np.any(bad):
            col_out = np.where(bad, col_medians[j], col_out)
            warn_list.append(f"Non-finite imputed values in '{col_names[j]}' replaced with training median.")
        out[:, j] = col_out

    n_iter = int(getattr(imp, "n_iter_", 0))
    _IMPUTERS[handle_id] = {
        "imp": imp,
        "valid_cols": valid_cols,
        "col_names": col_names,
        "col_medians": col_medians,
        "n_cols": n_cols,
    }

    return json.dumps({
        "handleId": handle_id,
        "transformedTrain": out.tolist(),
        "iterations": n_iter,
        "warnings": warn_list,
        "sklearnVersion": sklearn.__version__,
        "runtimeMs": (time.perf_counter() - t0) * 1000.0,
    })

def _transform_imputer(handle_id, matrix_json):
    state = _IMPUTERS.get(handle_id)
    if state is None:
        raise KeyError(f"Unknown imputer handle: {handle_id}")
    X = np.array(json.loads(matrix_json), dtype=np.float64)
    if X.shape[0] == 0:
        return json.dumps({"transformed": [], "warnings": []})
    valid_cols = state["valid_cols"]
    col_names = state["col_names"]
    col_medians = state["col_medians"]
    imp = state["imp"]
    warn_list = []

    out = np.zeros_like(X, dtype=np.float64)
    if imp is None or len(valid_cols) == 0:
        return json.dumps({"transformed": out.tolist(), "warnings": warn_list})

    X_valid = X[:, valid_cols]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        X_imp = imp.transform(X_valid)
        for w in caught:
            warn_list.append(str(w.message))

    for idx_pos, j in enumerate(valid_cols):
        col_out = X_imp[:, idx_pos]
        bad = ~np.isfinite(col_out)
        if np.any(bad):
            col_out = np.where(bad, col_medians[j], col_out)
            warn_list.append(f"Non-finite prediction-time values in '{col_names[j]}' replaced with training median.")
        out[:, j] = col_out

    return json.dumps({"transformed": out.tolist(), "warnings": warn_list})

def _dispose_imputer(handle_id):
    _IMPUTERS.pop(handle_id, None)
`;

let pyodidePromise: Promise<PyodideInstance> | null = null;
let loadedSklearnVersion = "";

export function getLoadedSklearnVersion(): string {
  return loadedSklearnVersion;
}

export class PyodideSklearnBackend implements SklearnImputerBackend {
  private onStatus?: (msg: string) => void;

  constructor(onStatus?: (msg: string) => void) {
    this.onStatus = onStatus;
  }

  private async ensurePyodide(): Promise<PyodideInstance> {
    if (pyodidePromise) return pyodidePromise;
    pyodidePromise = (async () => {
      this.onStatus?.(`Loading Pyodide ${PYODIDE_VERSION} runtime…`);
      const mod = (await import(/* @vite-ignore */ `${PYODIDE_INDEX_URL}pyodide.mjs`)) as {
        loadPyodide: (opts: { indexURL: string }) => Promise<PyodideInstance>;
      };
      const py = await mod.loadPyodide({ indexURL: PYODIDE_INDEX_URL });
      this.onStatus?.(`Loading scikit-learn in Pyodide ${PYODIDE_VERSION}…`);
      await py.loadPackage(["numpy", "scipy", "scikit-learn"]);
      await py.runPythonAsync(PYTHON_BOOTSTRAP);
      const ver = String(await py.runPythonAsync("sklearn.__version__"));
      loadedSklearnVersion = ver;
      this.onStatus?.(`scikit-learn ${ver} IterativeImputer (BayesianRidge) ready`);
      return py;
    })().catch((err) => {
      pyodidePromise = null;
      throw err;
    });
    return pyodidePromise;
  }

  async fitTransform(matrix: number[][], colNames: string[], opts: SklearnFitOptions): Promise<SklearnFitResult> {
    const py = await this.ensurePyodide();
    // JSON.stringify turns NaN into null, which np.array(..., dtype=np.float64) converts cleanly back to np.nan!
    py.globals.set("_gb_mat_json", JSON.stringify(matrix));
    py.globals.set("_gb_cols_json", JSON.stringify(colNames));
    py.globals.set("_gb_opts_json", JSON.stringify(opts));
    try {
      const raw = String(await py.runPythonAsync("_fit_transform_imputer(_gb_mat_json, _gb_cols_json, _gb_opts_json)"));
      const parsed = JSON.parse(raw) as Omit<SklearnFitResult, "pyodideVersion">;
      return { ...parsed, pyodideVersion: PYODIDE_VERSION };
    } finally {
      py.globals.delete("_gb_mat_json");
      py.globals.delete("_gb_cols_json");
      py.globals.delete("_gb_opts_json");
    }
  }

  async transform(handleId: string, matrix: number[][]): Promise<SklearnTransformResult> {
    const py = await this.ensurePyodide();
    py.globals.set("_gb_hid", handleId);
    py.globals.set("_gb_mat_json", JSON.stringify(matrix));
    try {
      const raw = String(await py.runPythonAsync("_transform_imputer(_gb_hid, _gb_mat_json)"));
      return JSON.parse(raw) as SklearnTransformResult;
    } finally {
      py.globals.delete("_gb_hid");
      py.globals.delete("_gb_mat_json");
    }
  }

  dispose(handleId: string): void {
    if (!pyodidePromise) return;
    void pyodidePromise.then((py) => {
      py.globals.set("_gb_hid_del", handleId);
      return py.runPythonAsync("_dispose_imputer(_gb_hid_del)").finally(() => {
        py.globals.delete("_gb_hid_del");
      });
    });
  }
}
