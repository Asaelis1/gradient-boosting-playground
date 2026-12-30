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
import { bankProfit, chooseKByCv, fitAdaBoost, fitDummy, fitForest, fitKnn, fitLogistic, fitStacking, fitTree, type FitResult } from "../ml/unit2/models";
import { fitPyodideXgb } from "../ml/unit2/pyodideXgb";
import { creditCost, nt } from "../ml/unit2/money";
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
  const hyper = LAB_HYPER[model] ?? LAB_HYPER.rf;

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
    setBusy(true);
    setStatus("Fitting a live sample…");
    void loadTable().then((table) => {
      const split = stratifiedSplit(table.y, 0.3, 1);
      const xTrain = split.train.map((i) => table.x[i]);
      const yTrain = split.train.map((i) => table.y[i]);
      const xTest = split.test.map((i) => table.x[i]);
      const yTest = split.test.map((i) => table.y[i]);
      const sqrt = Math.max(1, Math.round(Math.sqrt(table.x[0]?.length ?? 1)));
      let result: FitResult;
      if (model === "reference") result = fitLogistic(xTrain, yTrain, xTest, yTest);
      else if (model === "bagging") result = fitForest(xTrain, yTrain, xTest, yTest, trees, 12, table.x[0].length, 1, true);
      else if (model === "rf") result = fitForest(xTrain, yTrain, xTest, yTest, trees, depth, sqrt, 1, false);
      else if (model === "adaboost") result = fitAdaBoost(xTrain, yTrain, xTest, yTest, rounds);
      else if (model === "knn") result = fitKnn(xTrain, yTrain, xTest, yTest, k, scaled, table.multiclass);
      else if (model === "stacking") {
        result = table.multiclass
          ? fitForest(xTrain, yTrain, xTest, yTest, 15, 8, sqrt, 1, false)
          : fitStacking(xTrain, yTrain, xTest, yTest, 5);
        if (table.multiclass) result.note = "Digits stacking is not the notebook method. This live forest is labelled as a sample fit.";
      } else if (model === "xgboost" || model === "catboost" || model === "gbdt") {
        result = fitTree(xTrain, yTrain, xTest, yTest, 3);
        result.note = model === "catboost"
          ? "CatBoost cannot run live. Credit uses the notebook precompute. Bank Marketing uses the site CatBoost precompute."
          : model === "xgboost"
            ? "Notebook XGBoost curves are precomputed. This live depth-3 tree is not XGBoost."
            : "Unit 1 GBDT runs in the bank lab. This live tree is only a sample stand-in.";
      } else result = fitDummy(yTrain, yTest, table.multiclass);
      if (model === "reference") {
        const dummy = fitDummy(yTrain, yTest, table.multiclass);
        const tree = fitTree(xTrain, yTrain, xTest, yTest, 40);
        result.note = `${dummy.name}: test ${dummy.testScore?.toFixed(3)}. Logistic test ${result.testScore?.toFixed(3)}. Deep tree test ${tree.testScore?.toFixed(3)}. ${result.note}`;
      }
      setFit(result);
      const metric = table.multiclass ? "accuracy" : "AUC";
      setStatus(`Live sample · ${dataset} · train ${result.trainScore?.toFixed(3) ?? "n/a"} ${metric} · test ${result.testScore?.toFixed(3) ?? "n/a"} ${metric}. Notebook rows stay separate.`);
      if (dataset === "credit" && model === "knn") {
        const cv = chooseKByCv(xTrain, yTrain, [1, 3, 5, 11, 21, 51, 101], 5);
        setHonest(`Notebook k=201, chosen on test, test AUC 0.754. Live 5-fold CV on this sample's training rows chose k=${cv.k}, mean CV AUC ${cv.cvAuc.toFixed(3)}. The precomputed training-half CV choice is shown beside the notebook value.`);
      }
      if (dataset === "bank" && !table.multiclass) {
        const profit = bankProfit(yTest, result.predict(xTest), 8 / 60);
        setHonest(`Bank decision uses €8 call cost and €60 deposit. Live sample profit at the break-even threshold: €${profit.toFixed(0)}.`);
      }
      if (dataset === "digits") setHonest("Digits use accuracy. There is no euro or NT$ decision.");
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
          <button className="btn play" onClick={run} disabled={busy}>{busy ? "Fitting…" : "Fit live sample"}</button>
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
                  setLiveXgb(`Live Pyodide sample: test AUC ${result.testAuc.toFixed(3)}, best round ${result.bestRound}, load ${Math.round(result.loadMs)} ms, fit ${Math.round(result.fitMs)} ms. This sample is not the notebook scoreboard.`);
                }).catch((err: Error) => setLiveXgb(err.message));
              }}>Run live Pyodide XGBoost on this sample</button>
              {liveXgb && <p>{liveXgb}</p>}
            </>
          )}
          {tab === "evaluate" && dataset === "credit" && (
            <table className="data-table">
              <thead><tr><th>Model</th><th>Train AUC</th><th>Test AUC</th><th>F1</th></tr></thead>
              <tbody>{NOTEBOOK_BOARD.map((row) => <tr key={row[0]}>{row.map((cell) => <td key={cell}>{cell}</td>)}</tr>)}</tbody>
            </table>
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
          {tab === "explain" && <p>{fit?.note ?? "Fit a live sample, or open the matching Unit 2 chapter widget."}</p>}
          {model === "knn" && dataset === "credit" && <p>Notebook prediction cost for 9,000 credit customers: KNN k=201 took 0.516 s. Small k is the complex end.</p>}
          {model === "knn" && dataset === "digits" && <p>Notebook KNN k=5 accuracy is 0.952 on the 2,000-image test split. The live sample is smaller.</p>}
          {honest && tab !== "decide" && <p>{honest}</p>}
        </div>
      </div>
    </div>
  );
}
