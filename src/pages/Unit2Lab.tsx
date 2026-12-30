import { useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { LineChart } from "../components/LineChart";
import { BAGGING_CURVE, DEPTH_SWEEP, HYPERPARAMETERS, KNN_CURVE, NOTEBOOK_BOARD } from "../content/unit2";
import { loadCredit, sampleIndices } from "../ml/unit2/credit";
import { liveKnnAuc } from "../ml/unit2/live";
import { cheapestThreshold, creditCost, nt } from "../ml/unit2/money";

const FAMILIES = [
  ["reference", "Reference: dummy, logistic, tree"],
  ["bagging", "Bagging"],
  ["rf", "Random forest"],
  ["adaboost", "AdaBoost"],
  ["xgboost", "XGBoost"],
  ["catboost", "CatBoost, precomputed"],
  ["stacking", "Stacking"],
  ["knn", "KNN"],
  ["gbdt", "Unit 1 gradient boosting"],
] as const;

export function Unit2Lab() {
  const [params, setParams] = useSearchParams();
  const dataset = params.get("dataset") === "digits" ? "digits" : "credit";
  const model = params.get("model") || (dataset === "digits" ? "knn" : "rf");
  const tab = params.get("tab") || "train";
  const [status, setStatus] = useState("Loading…");
  const [liveAuc, setLiveAuc] = useState<string>("");
  const [costText, setCostText] = useState("");
  const family = FAMILIES.find((item) => item[0] === model) ?? FAMILIES[2];

  const set = (key: string, value: string) => {
    const next = new URLSearchParams(params);
    next.set(key, value);
    if (key === "dataset" && value === "digits") next.set("model", "knn");
    if (key === "dataset" && value === "credit" && !next.get("model")) next.set("model", "rf");
    setParams(next);
  };

  useEffect(() => {
    if (dataset === "digits") {
      setStatus("Digits · MNIST subset · 10,000 train / 2,000 test · accuracy, no NT$ decision");
      return;
    }
    void loadCredit().then((table) => {
      setStatus(`Credit default · ${table.rows.toLocaleString()} clients · default rate ${(table.defaultRate * 100).toFixed(1)}% · NT$ costs`);
    }).catch((err: Error) => setStatus(err.message));
  }, [dataset]);

  const hyper = useMemo(() => HYPERPARAMETERS.filter((row) => {
    const name = row[0].toLowerCase();
    if (model === "rf") return name.includes("random forest") || name.includes("permutation") || name === "all";
    if (model === "bagging") return name.includes("bagging") || name.includes("bootstrap") || name === "all";
    if (model === "adaboost") return name.includes("adaboost") || name === "all";
    if (model === "xgboost") return name.includes("xgboost") || name === "all";
    if (model === "catboost") return name.includes("catboost") || name === "all";
    if (model === "stacking") return name.includes("stacking") || name === "all";
    if (model === "knn") return name.includes("knn") || name.includes("nearest") || name === "all";
    if (model === "reference") return name.includes("dummy") || name.includes("logistic") || name.includes("decision tree") || name === "all";
    return name === "all" || name.includes("money");
  }), [model]);

  const runLive = () => {
    setLiveAuc("Fitting a live sample…");
    void loadCredit().then((table) => {
      const idx = sampleIndices(table.rows, 1500, 1);
      const slice = {
        features: table.features,
        cols: Object.fromEntries(table.features.map((name) => [name, idx.map((i) => table.cols[name][i])])),
        y: idx.map((i) => table.y[i]),
        rows: idx.length,
      };
      const result = liveKnnAuc(slice, slice.rows, model === "knn" ? 15 : 15, true);
      setLiveAuc(`Live sample KNN k=15 on ${result.nTrain} train / ${result.nTest} test rows: train AUC ${result.trainAuc?.toFixed(3)}, test AUC ${result.testAuc?.toFixed(3)}. Notebook rows stay on the scoreboard.`);
    }).catch((err: Error) => setLiveAuc(err.message));
  };

  useEffect(() => {
    if (tab !== "decide" || dataset !== "credit") return;
    void fetch("/data/unit2-curves.json").then((r) => r.json()).then((data) => {
      const y = data.yTest as number[];
      const prob = (data.prob.stacking ?? data.prob.rf) as number[];
      const cheap = cheapestThreshold(y, prob, 15000, 1500);
      const at = creditCost(y, prob, 0.1, 15000, 1500);
      setCostText(`${data.label} Site stacking at 0.10 costs ${nt(at.cost)}. Cheapest on these rerun test rows: ${cheap.threshold.toFixed(3)}. Notebook stacking cheapest threshold is 0.10, chosen on test, cost NT$ 9,369,000. Development threshold ${Number(data.honest.stacking.devThreshold).toFixed(3)}.`);
    }).catch(() => setCostText("Curve file is not available."));
  }, [tab, dataset]);

  return (
    <div className="lab-shell">
      <div className="lab-status">
        <label className="stack">Dataset
          <select value={dataset} onChange={(e) => {
            if (e.target.value === "bank") setParams(new URLSearchParams({ tab: "train" }));
            else set("dataset", e.target.value);
          }}>
            <option value="bank">Bank Marketing</option>
            <option value="credit">Credit default</option>
            <option value="digits">Digits</option>
          </select>
        </label>
        <span>{status}</span>
        <Link to={dataset === "digits" ? "/ensembles/learn/digits" : "/ensembles/learn/baselines-and-costs"}>Explained in Unit 2</Link>
      </div>
      <div className="lab-body">
        <aside className="lab-panel">
          <h2>Model family</h2>
          {dataset === "credit" ? FAMILIES.map(([id, label]) => (
            <button key={id} className={model === id ? "chip on" : "chip"} onClick={() => set("model", id)}>{label}</button>
          )) : (
            <>
              <button className={model === "knn" ? "chip on" : "chip"} onClick={() => set("model", "knn")}>KNN k=5</button>
              <button className={model === "rf" ? "chip on" : "chip"} onClick={() => set("model", "rf")}>Forest, 200 trees</button>
            </>
          )}
          <h2>{family[1]} settings</h2>
          <ul className="fine">
            {hyper.map((row) => <li key={row.join()}>{row[1]}: {row[2]}</li>)}
          </ul>
          {model === "gbdt" && <p><Link to="/lab?tab=train">Open the Unit 1 bank lab</Link></p>}
          {dataset === "credit" && <button className="btn" onClick={runLive}>Fit live sample</button>}
        </aside>
        <div className="lab-main">
          <div className="lab-tabs">
            {(dataset === "digits" ? ["train", "evaluate", "explain"] : ["train", "evaluate", "decide", "explain"]).map((id) => (
              <button key={id} className={tab === id ? "chip on" : "chip"} onClick={() => set("tab", id)}>{id}</button>
            ))}
          </div>
          <p className="fine">Source labels: notebook results use 21,000 training rows. Live runs use a smaller sample and never replace the notebook scoreboard.</p>
          {tab === "train" && dataset === "credit" && model === "bagging" && (
            <LineChart series={[{ label: "test", color: "#d55e00", values: BAGGING_CURVE.map((r) => r[2]) }]} xValues={BAGGING_CURVE.map((r) => r[0])} xLabel="trees" yLabel="test AUC" yMin={0.55} yMax={0.8} />
          )}
          {tab === "train" && dataset === "credit" && model === "rf" && (
            <LineChart series={[{ label: "forest test", color: "#0877bd", values: DEPTH_SWEEP.map((r) => r[4]) }]} xValues={DEPTH_SWEEP.map((r) => r[0])} xLabel="max_depth" yLabel="test AUC" yMin={0.7} yMax={0.8} />
          )}
          {tab === "train" && dataset === "credit" && model === "knn" && (
            <LineChart series={[{ label: "test", color: "#d55e00", values: KNN_CURVE.map((r) => r[2]) }]} xValues={KNN_CURVE.map((r) => r[0])} xLabel="k" yLabel="test AUC" yMin={0.55} yMax={0.8} />
          )}
          {tab === "evaluate" && (
            <table className="data-table">
              <thead><tr><th>Model</th><th>Train AUC</th><th>Test AUC</th><th>F1</th></tr></thead>
              <tbody>{NOTEBOOK_BOARD.map((row) => <tr key={row[0]}>{row.map((cell) => <td key={cell}>{cell}</td>)}</tr>)}</tbody>
            </table>
          )}
          {tab === "decide" && dataset === "credit" && <p>{costText || "Loading the NT$ decision…"}</p>}
          {tab === "explain" && <p>Open the matching Unit 2 chapter for the widget: votes, importance, distances, stacking coefficients, or digit neighbours.</p>}
          {dataset === "digits" && <p>Notebook accuracy: KNN k=5 · 0.952, forest 200 · 0.955, commonest digit · 0.113. The digits chapter runs live neighbour search.</p>}
          {liveAuc && <p>{liveAuc}</p>}
        </div>
      </div>
    </div>
  );
}
