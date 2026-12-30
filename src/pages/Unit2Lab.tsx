import { useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { LineChart } from "../components/LineChart";
import { LAB_HYPER } from "../content/labHyper";
import { BAGGING_CURVE, DEPTH_SWEEP, KNN_CURVE, MONEY_ROWS, NOTEBOOK_BOARD } from "../content/unit2";
import { unpackCompactDataset } from "../ml/dataset";
import { encodeTable } from "../ml/features";
import { loadCredit, sampleIndices } from "../ml/unit2/credit";
import { loadMnist } from "../ml/unit2/digits";
import { stratifiedSplit } from "../ml/unit2/live";
import { canFitLive, capabilityFor } from "../ml/unit2/capabilities";
import { EXPERIMENT_CONTRACT_VERSION, loadSavedRuns, saveRun, type SavedRun } from "../ml/unit2/experiment";
import { applyMedianImputer, fitMedianImputer, hasNonFinite } from "../ml/unit2/impute";
import { fitStandardScaler, transformStandard } from "../ml/unit2/scaler";
import { bankProfit, chooseKByCv, fitAdaBoost, fitDummy, fitForest, fitKnn, fitLogistic, fitStacking, type FitResult } from "../ml/unit2/models";
import { fitPyodideXgb } from "../ml/unit2/pyodideXgb";
import { cheapestThreshold, creditCost, nt } from "../ml/unit2/money";
import { DEFAULT_TOGGLES, type CompactDatasetFile } from "../types";

const FAMILIES = [
  ["reference", "Reference"],
  ["bagging", "Bagging"],
  ["rf", "Random forest"],
  ["adaboost", "AdaBoost"],
  ["xgboost", "XGBoost"],
  ["catboost", "CatBoost"],
  ["stacking", "Stacking"],
  ["knn", "KNN"],
  ["gbdt", "Unit 1 GBDT"],
] as const;

type DatasetId = "bank" | "credit" | "digits";

interface Table {
  x: number[][];
  y: number[];
  features: string[];
  multiclass: boolean;
}

function rowsOf(columns: Record<string, number[]>, features: string[], idx: number[]): number[][] {
  return idx.map((i) => features.map((name) => columns[name][i]));
}

function CvKChoice() {
  const [text, setText] = useState("Loading the development choice of k…");
  useEffect(() => {
    void fetch("/data/unit2-cv-k.json").then((r) => r.json()).then((data) => {
      setText(`Notebook k=${data.notebookTestK}, chosen on test, test AUC ${data.notebookTestAuc}. Development choice: 5-fold CV on ${data.trainRows} training rows chose k=${data.cvK}, mean CV AUC ${Number(data.cvAuc).toFixed(3)}. Test AUC scored once after that choice: ${Number(data.testAucOnce).toFixed(3)}.`);
    }).catch(() => setText("The CV choice of k is not available."));
  }, []);
  return <p>{text}</p>;
}

function DevThresholds() {
  const [rows, setRows] = useState<string[][]>([]);
  useEffect(() => {
    void fetch("/data/unit2-curves.json").then((r) => r.json()).then((data) => {
      setRows(Object.entries(data.honest as Record<string, { devThreshold: number; testCostAtDevThreshold: number }>).map(([name, row]) => [
        name,
        row.devThreshold.toFixed(3),
        Math.round(row.testCostAtDevThreshold).toLocaleString("en-US"),
      ]));
    }).catch(() => undefined);
  }, []);
  if (!rows.length) return null;
  return (
    <table className="data-table">
      <thead><tr><th>Model</th><th>Development threshold, not chosen on test</th><th>Site rerun test cost NT$</th></tr></thead>
      <tbody>{rows.map((row) => <tr key={row[0]}>{row.map((cell) => <td key={cell}>{cell}</td>)}</tr>)}</tbody>
    </table>
  );
}

function BankCatboost() {
  const [text, setText] = useState("Loading the bank CatBoost precompute…");
  useEffect(() => {
    void fetch("/data/bank-catboost.json").then((r) => r.json()).then((data) => {
      setText(`${data.label} Best iteration ${data.bestIteration}. Train AUC ${Number(data.trainAuc).toFixed(3)}, test AUC ${Number(data.testAuc).toFixed(3)}.`);
    }).catch(() => setText("Bank CatBoost precompute is not available."));
  }, []);
  return <p>{text}</p>;
}

export function Unit2Lab() {
  const [params, setParams] = useSearchParams();
  const dataset = (params.get("dataset") as DatasetId) || "credit";
  const model = params.get("model") || (dataset === "digits" ? "knn" : "rf");
  const tab = params.get("tab") || "train";
  const [trees, setTrees] = useState(20);
  const [depth, setDepth] = useState(8);
  const [k, setK] = useState(dataset === "digits" ? 5 : 15);
  const [scaled, setScaled] = useState(true);
  const [rounds, setRounds] = useState(20);
  const [status, setStatus] = useState("Loading…");
  const [fit, setFit] = useState<FitResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [honest, setHonest] = useState("");
  const [pyodide, setPyodide] = useState("XGBoost stays precomputed until the Pyodide check is recorded.");
  const [liveXgb, setLiveXgb] = useState("");
  const [runs, setRuns] = useState<SavedRun[]>([]);
  const [neighbors, setNeighbors] = useState("");
  const hyper = LAB_HYPER[model] ?? LAB_HYPER.rf;
  const capability = capabilityFor(model);
  const task = dataset === "digits" ? "multiclass" : "binary";
  const liveGate = canFitLive(model, dataset, task);

  useEffect(() => { setRuns(loadSavedRuns()); }, []);

  const set = (key: string, value: string) => {
    const next = new URLSearchParams(params);
    next.set(key, value);
    setParams(next);
    setFit(null);
    setHonest("");
    setLiveXgb("");
    setStatus("Settings changed. Fit a live sample to score this dataset and model.");
  };

  useEffect(() => {
    void fetch("/data/xgboost-pyodide.json").then((r) => (r.ok ? r.json() : null)).then((data) => {
      if (!data) return;
      setPyodide(
        data.agrees
          ? `Pyodide XGBoost ${data.xgboost}: package load ${data.packageLoadMs} ms, test AUC ${Number(data.testAuc).toFixed(3)}, notebook 0.781, gap ${Number(data.gap).toFixed(3)} within ${data.tolerance}. Live Pyodide runs are allowed; the notebook curve stays the reference.`
          : `Pyodide XGBoost check did not agree within ${data.tolerance}. Test AUC ${Number(data.testAuc).toFixed(3)} vs notebook 0.781. XGBoost stays precomputed.`,
      );
    }).catch(() => undefined);
  }, []);

  useEffect(() => {
    if (tab !== "decide" || dataset !== "credit") return;
    void fetch("/data/unit2-curves.json").then((r) => r.json()).then((data) => {
      const y = data.yTest as number[];
      const prob = data.prob.stacking as number[];
      const dev = Number(data.honest.stacking.devThreshold);
      const atDev = creditCost(y, prob, dev, 15000, 1500);
      setHonest(`Notebook stacking threshold 0.10, chosen on test, cost NT$ 9,369,000. Development threshold ${dev.toFixed(3)}, chosen without the test rows; site rerun cost at that threshold ${nt(atDev.cost)}.`);
    }).catch(() => setHonest("Curve file is not available."));
  }, [tab, dataset]);

  const loadTable = async (): Promise<Table> => {
    if (dataset === "credit") {
      const credit = await loadCredit();
      const idx = sampleIndices(credit.rows, 1800, 1);
      return { x: rowsOf(credit.cols, credit.features, idx), y: idx.map((i) => credit.y[i]), features: credit.features, multiclass: false };
    }
    if (dataset === "bank") {
      const compact = (await (await fetch("/data/bank-full.json")).json()) as CompactDatasetFile;
      const data = unpackCompactDataset(compact);
      const encoded = encodeTable(data.rows.slice(0, 2500), DEFAULT_TOGGLES);
      const x = Array.from({ length: encoded.n }, (_, i) => encoded.columns.map((col) => col[i]));
      return { x, y: Array.from(encoded.y), features: encoded.features.map((feature) => feature.name), multiclass: false };
    }
    const mnist = await loadMnist();
    const take = 800;
    const x: number[][] = [];
    for (let i = 0; i < take; i++) {
      const row: number[] = [];
      const start = i * mnist.meta.pixels;
      for (let p = 0; p < mnist.meta.pixels; p++) row.push(mnist.train[start + p] / 255);
      x.push(row);
    }
    return { x, y: mnist.meta.trainLabels.slice(0, take), features: ["pixels"], multiclass: true };
  };

  const run = () => {
    if (!liveGate.ok) {
      setFit(null);
      setStatus(liveGate.reason);
      return;
    }
    setBusy(true);
    setStatus(`Fitting ${capability.algorithm} · ${capability.backend}…`);
    void loadTable().then((table) => {
      const split = stratifiedSplit(table.y, 0.3, 1);
      let xTrain = split.train.map((i) => table.x[i]);
      const yTrain = split.train.map((i) => table.y[i]);
      let xTest = split.test.map((i) => table.x[i]);
      const yTest = split.test.map((i) => table.y[i]);
      let imputeNote = "";
      if (hasNonFinite(xTrain) || hasNonFinite(xTest)) {
        const medians = fitMedianImputer(xTrain);
        xTrain = applyMedianImputer(medians, xTrain);
        xTest = applyMedianImputer(medians, xTest);
        imputeNote = " Missing values were filled with training-column medians.";
      }
      const sqrt = Math.max(1, Math.round(Math.sqrt(table.x[0]?.length ?? 1)));
      const started = performance.now();
      let result: FitResult;
      if (model === "reference") result = fitLogistic(xTrain, yTrain, xTest, yTest);
      else if (model === "bagging") result = fitForest(xTrain, yTrain, xTest, yTest, trees, 12, table.x[0].length, 1, true, table.multiclass);
      else if (model === "rf") result = fitForest(xTrain, yTrain, xTest, yTest, trees, depth, sqrt, 1, false, table.multiclass);
      else if (model === "adaboost") result = fitAdaBoost(xTrain, yTrain, xTest, yTest, rounds);
      else if (model === "knn") result = fitKnn(xTrain, yTrain, xTest, yTest, k, scaled, table.multiclass);
      else if (model === "stacking") result = fitStacking(xTrain, yTrain, xTest, yTest, 5);
      else result = fitDummy(yTrain, yTest, table.multiclass);
      const fitMs = performance.now() - started;
      const predictStarted = performance.now();
      const testPred = result.predict(xTest);
      const predictMs = performance.now() - predictStarted;
      result.note = `${result.note}${imputeNote}`;
      setFit(result);
      const metric = result.metric === "accuracy" ? "accuracy" : "AUC";
      setStatus(`Live sample · ${result.algorithm} · ${result.backend} · ${dataset} · ${xTrain.length}/${xTest.length} rows · train ${result.trainScore?.toFixed(3) ?? "n/a"} ${metric} · test ${result.testScore?.toFixed(3) ?? "n/a"} ${metric}. Fit ${fitMs.toFixed(0)} ms, predict ${predictMs.toFixed(0)} ms. Notebook rows stay separate.`);
      if (dataset === "credit" && model === "knn") {
        const cv = chooseKByCv(xTrain, yTrain, [1, 3, 5, 11, 21, 51, 101], 5, scaled);
        setHonest(`Requested k=${k}, scaling ${scaled ? "on" : "off"}. Notebook k=201, chosen on test, test AUC 0.754. Live 5-fold CV on this sample's training rows, with the same scaling, chose k=${cv.k}, mean CV AUC ${cv.cvAuc.toFixed(3)}.`);
        const query = xTest[0];
        if (query) {
          const scaler = scaled ? fitStandardScaler(xTrain) : null;
          const prep = (row: number[]) => (scaler ? transformStandard(scaler, [row])[0] : row);
          const q = prep(query);
          const scored = xTrain.map((row, i) => {
            const stored = prep(row);
            let dist = 0;
            for (let j = 0; j < stored.length; j++) dist += (stored[j] - q[j]) ** 2;
            return { i, dist, y: yTrain[i] };
          }).sort((a, b) => a.dist - b.dist || a.i - b.i).slice(0, Math.min(k, 8));
          setNeighbors(`First test row neighbours, requested k=${k}, scaling ${scaled ? "training StandardScaler" : "raw"}, first ${scored.length} shown: ${scored.map((item) => `#${item.i} y=${item.y} d=${Math.sqrt(item.dist).toFixed(3)}`).join("; ")}`);
        }
      } else setNeighbors("");
      if (dataset === "bank" && !table.multiclass) {
        const profit = bankProfit(yTest, testPred, 8 / 60);
        setHonest(`Bank decision uses €8 call cost and €60 deposit. Live sample profit at the break-even threshold: €${profit.toFixed(0)}.`);
      }
      if (dataset === "digits") setHonest("Digits use accuracy and class labels. Binary AUC is not reported.");
      if (dataset === "credit" && result.metric === "auc") {
        const policy = cheapestThreshold(yTest, testPred, 15000, 1500);
        setHonest((prev) => `${prev ? `${prev} ` : ""}Exact live policy on this sample's test rows: ${policy.policy} at ${Number.isFinite(policy.threshold) ? policy.threshold.toFixed(4) : policy.threshold}, cost ${nt(policy.cost)}.`);
      }
      setRuns(saveRun({
        id: `${Date.now()}`,
        spec: {
          version: EXPERIMENT_CONTRACT_VERSION,
          dataset,
          datasetVersion: dataset === "credit" ? "credit-default-seeded-1800" : dataset === "digits" ? "mnist-first-800" : "bank-first-2500",
          rowIds: [...split.train, ...split.test],
          task: table.multiclass ? "multiclass" : "binary",
          positiveClass: table.multiclass ? "digit" : "1",
          preprocessing: { impute: "train-median", scale: model === "knn" && scaled ? "standard-train" : "none" },
          model,
          backend: result.backend,
          requested: { k, scaled, trees, depth, rounds },
          effective: { k: model === "knn" ? Math.min(k, xTrain.length) : k, scaled, trees, depth, rounds },
          seed: 1,
          folds: 5,
          scoring: result.metric,
          policy: "exact-score-search",
        },
        algorithm: result.algorithm,
        backend: result.backend,
        trainScore: result.trainScore,
        testScore: result.testScore,
        metric: result.metric,
        fitMs,
        predictMs,
        note: result.note,
        savedAt: new Date().toISOString(),
      }));
    }).catch((err: Error) => setStatus(err.message)).finally(() => setBusy(false));
  };

  const metricLabel = dataset === "digits" ? "accuracy" : dataset === "bank" ? "AUC, decision in €" : "AUC, decision in NT$";

  const curve = useMemo(() => {
    if (dataset !== "credit") return null;
    if (model === "bagging") return { xs: BAGGING_CURVE.map((r) => r[0]), ys: BAGGING_CURVE.map((r) => r[2]), label: "notebook bagging test AUC" };
    if (model === "rf") return { xs: DEPTH_SWEEP.map((r) => r[0]), ys: DEPTH_SWEEP.map((r) => r[4]), label: "notebook forest test AUC" };
    if (model === "knn") return { xs: KNN_CURVE.map((r) => r[0]), ys: KNN_CURVE.map((r) => r[2]), label: "notebook KNN test AUC" };
    return null;
  }, [dataset, model]);

  return (
    <div className="lab-shell">
      <div className="lab-status">
        <label className="stack">Dataset
          <select value={dataset} onChange={(e) => {
            const value = e.target.value;
            if (value === "bank" && model === "gbdt") setParams(new URLSearchParams({ tab: "train" }));
            else set("dataset", value);
          }}>
            <option value="bank">Bank Marketing · €</option>
            <option value="credit">Credit default · NT$</option>
            <option value="digits">Digits · accuracy</option>
          </select>
        </label>
        <span>{status}</span>
        <span className="fine">{metricLabel}</span>
        <Link to="/ensembles/credits">Data & credits</Link>
      </div>
      <div className="lab-body">
        <aside className="lab-panel">
          <h2>Model family</h2>
          {FAMILIES.map(([id, label]) => (
            <button key={id} className={model === id ? "chip on" : "chip"} onClick={() => set("model", id)}>{label}</button>
          ))}
          <h2>Settings · notebook value and range</h2>
          <table className="data-table">
            <thead><tr><th>Setting</th><th>Notebook</th><th>Range</th></tr></thead>
            <tbody>{hyper.map((row) => <tr key={row.name}><td>{row.name}</td><td>{row.notebook}</td><td>{row.range}</td></tr>)}</tbody>
          </table>
          {(model === "bagging" || model === "rf") && (
            <label className="stack">Live trees <input type="number" min={1} max={40} value={trees} onChange={(e) => setTrees(Number(e.target.value))} /></label>
          )}
          {model === "rf" && (
            <label className="stack">Live depth <input type="number" min={2} max={40} value={depth} onChange={(e) => setDepth(Number(e.target.value))} /></label>
          )}
          {model === "adaboost" && (
            <label className="stack">Live rounds <input type="number" min={1} max={40} value={rounds} onChange={(e) => setRounds(Number(e.target.value))} /></label>
          )}
          {model === "knn" && (
            <>
              <label className="stack">k <input type="number" min={1} max={201} value={k} onChange={(e) => setK(Number(e.target.value))} /></label>
              <label className="stack">Scaling
                <select value={scaled ? "on" : "off"} onChange={(e) => setScaled(e.target.value === "on")}>
                  <option value="on">standardised</option>
                  <option value="off">raw</option>
                </select>
              </label>
            </>
          )}
          {model === "gbdt" && dataset === "bank" && <p><Link to="/lab?tab=train">Open the Unit 1 bank lab</Link></p>}
          {model === "catboost" && dataset === "bank" && <BankCatboost />}
          {model === "catboost" && dataset === "digits" && <p>CatBoost is not precomputed for digits. Digits stay on KNN and the forest.</p>}
          {model === "knn" && dataset === "credit" && <CvKChoice />}
          <p className="fine">Before fitting: {capability.algorithm} · {capability.backend} · {liveGate.ok ? "live TypeScript fit" : liveGate.reason}</p>
          <p className="fine">Requested k={k}, scaling {scaled ? "on" : "off"}, trees {trees}, depth {depth}, rounds {rounds}. Contract {EXPERIMENT_CONTRACT_VERSION}.</p>
          <button className="btn play" onClick={run} disabled={busy || !liveGate.ok}>{busy ? "Fitting…" : liveGate.ok ? "Fit live sample" : "Live fit unavailable"}</button>
        </aside>
        <div className="lab-main">
          <div className="lab-tabs">
            {(dataset === "digits" ? ["train", "evaluate", "explain"] : ["train", "evaluate", "decide", "explain"]).map((id) => (
              <button key={id} className={tab === id ? "chip on" : "chip"} onClick={() => set("tab", id)}>{id}</button>
            ))}
          </div>
          <p className="fine">{dataset === "credit" ? "Notebook credit results use 21,000 training rows." : dataset === "digits" ? "Notebook digit results use 10,000 training images." : "Bank Marketing keeps the Unit 1 euro decision."} Live fits use a smaller sample and never replace the notebook scoreboard.</p>
          {tab === "train" && curve && (
            <LineChart series={[{ label: curve.label, color: "#0877bd", values: curve.ys }]} xValues={curve.xs} xLabel="complexity" yLabel="test AUC" yMin={0.55} yMax={0.85} />
          )}
          {tab === "train" && model === "xgboost" && (
            <>
              <p>{pyodide}</p>
              <button className="btn" onClick={() => {
                setLiveXgb("Loading Pyodide XGBoost…");
                void loadTable().then((table) => fitPyodideXgb(table.x, table.y)).then((result) => {
                  const fitted: FitResult = {
                    name: "XGBoost, Pyodide",
                    trainScore: null,
                    testScore: result.testAuc,
                    predict: () => result.prob,
                    note: `Actual XGBoost in Pyodide. Best round ${result.bestRound}. This sklearn split is not the TypeScript split; row IDs are not shared.`,
                    algorithm: "XGBoost",
                    backend: "Pyodide",
                    metric: "auc",
                  };
                  setFit(fitted);
                  setLiveXgb(`Live Pyodide XGBoost: test AUC ${result.testAuc.toFixed(3)}, best round ${result.bestRound}, load ${Math.round(result.loadMs)} ms, fit ${Math.round(result.fitMs)} ms. Algorithm XGBoost, backend Pyodide. This sample is not the notebook scoreboard.`);
                }).catch((err: Error) => setLiveXgb(err.message));
              }}>Run live Pyodide XGBoost on this sample</button>
              {liveXgb && <p>{liveXgb}</p>}
            </>
          )}
          {tab === "evaluate" && fit && (
            <table className="data-table">
              <thead><tr><th>Live algorithm</th><th>Backend</th><th>Train</th><th>Test</th><th>Metric</th></tr></thead>
              <tbody><tr><td>{fit.algorithm}</td><td>{fit.backend}</td><td>{fit.trainScore?.toFixed(3) ?? "n/a"}</td><td>{fit.testScore?.toFixed(3) ?? "n/a"}</td><td>{fit.metric}</td></tr></tbody>
            </table>
          )}
          {tab === "evaluate" && dataset === "credit" && (
            <>
              <p className="fine">Notebook scoreboard, separate from the live run.</p>
              <table className="data-table">
                <thead><tr><th>Model</th><th>Train AUC</th><th>Test AUC</th><th>F1</th></tr></thead>
                <tbody>{NOTEBOOK_BOARD.map((row) => <tr key={row[0]}>{row.map((cell) => <td key={cell}>{cell}</td>)}</tr>)}</tbody>
              </table>
            </>
          )}
          {tab === "evaluate" && dataset === "digits" && <p>Notebook accuracy: KNN k=5 · 0.952, forest 200 · 0.955, commonest digit · 0.113.</p>}
          {tab === "evaluate" && dataset === "bank" && <p>Bank Marketing keeps its own euro decision. Live sample AUC is shown in the status line after a fit. The Unit 1 lab remains the full bank booster.</p>}
          {tab === "decide" && dataset === "credit" && (
            <>
              <p>{honest || "Loading honest thresholds…"}</p>
              <table className="data-table">
                <thead><tr><th>Model</th><th>Notebook threshold, chosen on test</th><th>Cost</th><th>Cost at 0.5</th></tr></thead>
                <tbody>{MONEY_ROWS.map((row) => <tr key={row[0]}>{row.map((cell) => <td key={cell}>{cell}</td>)}</tr>)}</tbody>
              </table>
              <DevThresholds />
            </>
          )}
          {tab === "decide" && dataset === "bank" && <p>{honest || "Fit a live sample to score euro profit at the break-even threshold."}</p>}
          {tab === "explain" && <p>{fit ? `${fit.algorithm} · ${fit.backend}. ${fit.note}` : "Fit a live sample, or open the matching Unit 2 chapter widget."}</p>}
          {neighbors && <p>{neighbors}</p>}
          {runs.some((run) => run.spec.dataset === dataset) && (
            <table className="data-table">
              <thead><tr><th>Saved run</th><th>Algorithm</th><th>Backend</th><th>Dataset</th><th>Test</th><th>Metric</th><th>Fit ms</th></tr></thead>
              <tbody>{runs.filter((run) => run.spec.dataset === dataset).slice(0, 8).map((run) => <tr key={run.id}><td>{run.id}</td><td>{run.algorithm}</td><td>{run.backend}</td><td>{run.spec.dataset}</td><td>{run.testScore?.toFixed(3) ?? "n/a"}</td><td>{run.metric}</td><td>{run.fitMs.toFixed(0)}</td></tr>)}</tbody>
            </table>
          )}
          {model === "knn" && dataset === "credit" && <p>Notebook prediction cost for 9,000 credit customers: KNN k=201 took 0.516 s. Small k is the complex end.</p>}
          {model === "knn" && dataset === "digits" && <p>Notebook KNN k=5 accuracy is 0.952 on the 2,000-image test split. The live sample is smaller.</p>}
          {honest && tab !== "decide" && <p>{honest}</p>}
        </div>
      </div>
    </div>
  );
}
