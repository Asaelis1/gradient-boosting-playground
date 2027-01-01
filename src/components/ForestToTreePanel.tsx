import { useEffect, useRef, useState } from "react";
import { Formula } from "./Formula";
import { LineChart } from "./LineChart";
import { canFitLive } from "../ml/unit2/capabilities";
import { loadCredit, sampleIndices } from "../ml/unit2/credit";
import { loadMnist } from "../ml/unit2/digits";
import { EXPERIMENT_CONTRACT_VERSION } from "../ml/unit2/experiment";
import { renderTree, type DistillResult } from "../ml/unit2/forestTree";
import { unpackCompactDataset } from "../ml/dataset";
import { encodeTable } from "../ml/features";
import { DEFAULT_TOGGLES, type CompactDatasetFile } from "../types";

type DatasetId = "credit" | "bank" | "digits";

async function loadDataset(dataset: DatasetId): Promise<{ x: number[][]; y: number[]; features: string[]; multiclass: boolean }> {
  if (dataset === "credit") {
    const credit = await loadCredit();
    const idx = sampleIndices(credit.rows, 1600, 1);
    return {
      x: idx.map((i) => credit.features.map((name) => credit.cols[name][i])),
      y: idx.map((i) => credit.y[i]),
      features: credit.features,
      multiclass: false,
    };
  }
  if (dataset === "bank") {
    const compact = (await (await fetch("/data/bank-full.json")).json()) as CompactDatasetFile;
    const data = unpackCompactDataset(compact);
    const encoded = encodeTable(data.rows.slice(0, 1800), DEFAULT_TOGGLES);
    return {
      x: Array.from({ length: encoded.n }, (_, i) => encoded.columns.map((col) => col[i])),
      y: Array.from(encoded.y),
      features: encoded.features.map((feature) => feature.name),
      multiclass: false,
    };
  }
  const mnist = await loadMnist();
  const take = 600;
  const x: number[][] = [];
  for (let i = 0; i < take; i++) {
    const row: number[] = [];
    const start = i * mnist.meta.pixels;
    for (let p = 0; p < mnist.meta.pixels; p++) row.push(mnist.train[start + p] / 255);
    x.push(row);
  }
  return { x, y: mnist.meta.trainLabels.slice(0, take), features: Array.from({ length: mnist.meta.pixels }, (_, i) => `pixel ${i}`), multiclass: true };
}

export function ForestToTreePanel() {
  const gate = canFitLive("rf", "credit", "binary");
  const [dataset, setDataset] = useState<DatasetId>("credit");
  const [depth, setDepth] = useState(4);
  const [syntheticCount, setSyntheticCount] = useState(400);
  const [spread, setSpread] = useState(0.15);
  const [seed, setSeed] = useState(1);
  const [boostRounds, setBoostRounds] = useState(12);
  const [residualTarget, setResidualTarget] = useState<"true" | "forest">("true");
  const [calibration, setCalibration] = useState<"none" | "platt" | "isotonic">("platt");
  const [status, setStatus] = useState("Fit the forest, then distil one tree.");
  const [result, setResult] = useState<DistillResult | null>(null);
  const [features, setFeatures] = useState<string[]>([]);
  const workerRef = useRef<Worker | null>(null);
  const runId = useRef(0);

  useEffect(() => () => workerRef.current?.terminate(), []);

  const run = () => {
    const task = dataset === "digits" ? "multiclass" : "binary";
    const allowed = canFitLive("rf", dataset, task);
    if (!allowed.ok) {
      setStatus(allowed.reason);
      return;
    }
    setStatus("Loading rows and fitting in a worker…");
    setResult(null);
    void loadDataset(dataset).then((table) => {
      setFeatures(table.features);
      workerRef.current?.terminate();
      const worker = new Worker(new URL("../worker/forestTree.worker.ts", import.meta.url), { type: "module" });
      workerRef.current = worker;
      const id = ++runId.current;
      worker.onmessage = (event: MessageEvent<{ id: number; result?: DistillResult; error?: string }>) => {
        if (event.data.id !== id) return;
        if (event.data.error || !event.data.result) {
          setStatus(event.data.error ?? "Distillation failed");
          return;
        }
        setResult(event.data.result);
        setStatus(`Random forest · TypeScript · ${dataset} · fit ${event.data.result.nFit} / validation ${event.data.result.nVal} / test ${event.data.result.nTest}. ${event.data.result.fitMs} ms. Contract ${EXPERIMENT_CONTRACT_VERSION}.`);
      };
      worker.postMessage({
        id,
        request: {
          x: table.x,
          y: table.y,
          features: table.features,
          dataset,
          multiclass: table.multiclass,
          seed,
          studentDepth: depth,
          syntheticCount,
          spread,
          forestTrees: 24,
          forestDepth: 8,
          boostRounds,
          learningRate: 0.1,
          boostDepth: 2,
          residualTarget,
          calibration,
        },
      });
    }).catch((error: Error) => setStatus(error.message));
  };

  const metric = result?.metric === "accuracy" ? "accuracy" : "AUC";

  return (
    <div className="card">
      <h3>Forest to one tree</h3>
      <p>A forest is an average of trees. Each tree is constant on the boxes cut by its splits. Overlaying every split produces cells on which the forest average does not change, so one tree can reproduce the forest exactly. That exact tree can be exponentially large. Vidal and Schiffer, Born-Again Tree Ensembles (2020), study that rewrite as theory; this panel does not build the exact dynamic program.</p>
      <p>The practical route is distillation. Label the fit rows, and extra synthetic points near those rows, with the forest probability. Fit one regression tree of the chosen depth to those labels. Fidelity is agreement with the forest on held-out rows. The probability gap is the mean absolute difference between the student and the forest.</p>
      <Formula tex={"\\hat h=\\arg\\min_{h\\in\\mathcal T_d}\\frac1n\\sum_i\\bigl(h(x_i)-p_F(x_i)\\bigr)^2"} />
      <Formula tex={"\\text{fidelity}=\\frac1m\\sum_{i=1}^m \\mathbf 1\\bigl[\\mathbf 1\\{h(x_i)\\ge 1/2\\}=\\mathbf 1\\{p_F(x_i)\\ge 1/2\\}\\bigr],\\qquad \\text{gap}=\\frac1m\\sum_i |h(x_i)-p_F(x_i)|"} />
      <Formula tex={"F_m=F_{m-1}+\\nu h_m"} />
      <p>After distillation, the student leaves can be refit on the true fit-split labels without changing the splits. Residual trees then follow the update above. Residuals against the forest can at best recover the forest: the teacher is the ceiling. Residuals against the true labels can beat the forest and can also overfit. A booster trained from scratch, with the same shallow depth, learning rate, and number of trees, is the reference for whether starting from the student converges faster or ends higher.</p>
      <table className="data-table">
        <thead><tr><th>Setting</th><th>Value</th><th>Role</th></tr></thead>
        <tbody>
          <tr><td>Forest</td><td>24 trees, depth 8, max_features sqrt</td><td>Teacher, fitted on the fit split only</td></tr>
          <tr><td>Student depth</td><td>{depth}</td><td>One tree, depths 2–8</td></tr>
          <tr><td>Synthetic points</td><td>{syntheticCount}, spread {spread}</td><td>Jittered fit rows, labelled by the forest</td></tr>
          <tr><td>Boosting</td><td>{boostRounds} trees, depth 2, learning rate 0.1</td><td>Student residuals and the from-scratch reference</td></tr>
          <tr><td>Seed</td><td>{seed}</td><td>Sample, split, forest, synthetic points</td></tr>
          <tr><td>Evaluation</td><td>validation for the depth chart; test for the comparison table</td><td>Held out from the fit split</td></tr>
        </tbody>
      </table>
      <div className="money-row">
        <label className="stack">Dataset
          <select value={dataset} onChange={(e) => setDataset(e.target.value as DatasetId)}>
            <option value="credit">Credit default</option>
            <option value="bank">Bank Marketing</option>
            <option value="digits">Digits</option>
          </select>
        </label>
        <label className="stack">Student depth <input type="number" min={2} max={8} value={depth} onChange={(e) => setDepth(Number(e.target.value))} /></label>
        <label className="stack">Synthetic points <input type="number" min={0} max={1200} value={syntheticCount} onChange={(e) => setSyntheticCount(Number(e.target.value))} /></label>
        <label className="stack">Spread <input type="number" min={0} max={1} step={0.05} value={spread} onChange={(e) => setSpread(Number(e.target.value))} /></label>
        <label className="stack">Seed <input type="number" min={1} max={99} value={seed} onChange={(e) => setSeed(Number(e.target.value))} /></label>
        <label className="stack">Boost rounds <input type="number" min={1} max={30} value={boostRounds} onChange={(e) => setBoostRounds(Number(e.target.value))} /></label>
        <label className="stack">Residuals
          <select value={residualTarget} onChange={(e) => setResidualTarget(e.target.value as typeof residualTarget)}>
            <option value="true">true labels</option>
            <option value="forest">forest probabilities</option>
          </select>
        </label>
        <label className="stack">Calibration
          <select value={calibration} onChange={(e) => setCalibration(e.target.value as typeof calibration)}>
            <option value="none">none</option>
            <option value="platt">Platt</option>
            <option value="isotonic">isotonic</option>
          </select>
        </label>
      </div>
      <p className="fine">Before fitting: random forest · TypeScript · {gate.capability.algorithm}. {dataset === "digits" ? "Digits report accuracy. Boosting rows stay on the binary datasets." : "Binary AUC on held-out rows."}</p>
      <button className="btn play" onClick={run}>Fit forest and distil</button>
      <p>{status}</p>
      {result && (
        <>
          <p>Forest held-out test {metric} {result.forestAuc?.toFixed(3) ?? "n/a"}. Depth chart scores the validation split. Student leaves: {result.studentLeaves}. Leaf refit kept the same splits: {result.structureBefore === result.structureAfter ? "yes" : "no"}.</p>
          <p className="fine"><span style={{ color: "#009e73" }}>Green: student fidelity.</span> <span style={{ color: "#d55e00" }}>Orange: student validation {metric}.</span> <span style={{ color: "#0877bd" }}>Blue: forest validation {metric}.</span></p>
          <LineChart
            series={[
              { label: "student fidelity", color: "#009e73", values: result.depths.map((row) => row.fidelity) },
              { label: `student ${metric}`, color: "#d55e00", values: result.depths.map((row) => row.auc) },
              { label: `forest ${metric}`, color: "#0877bd", values: result.depths.map(() => result.forestValAuc) },
            ]}
            xValues={result.depths.map((row) => row.depth)}
            xLabel="student depth"
            yLabel={`validation fidelity and ${metric}`}
            yMin={0.4}
            yMax={1}
            height={200}
          />
          <p className="fine">Blue: validation mean absolute probability gap between the student and the forest.</p>
          <LineChart
            series={[{ label: "probability gap", color: "#0072b2", values: result.depths.map((row) => row.gap) }]}
            xValues={result.depths.map((row) => row.depth)}
            xLabel="student depth"
            yLabel="gap"
            yMin={0}
            yMax={0.3}
            height={140}
          />
          <table className="data-table">
            <thead><tr><th>Depth</th><th>Fidelity</th><th>Gap</th><th>Validation {metric}</th><th>Leaves</th></tr></thead>
            <tbody>{result.depths.map((row) => <tr key={row.depth}><td>{row.depth}</td><td>{row.fidelity.toFixed(3)}</td><td>{row.gap.toFixed(3)}</td><td>{row.auc?.toFixed(3) ?? "n/a"}</td><td>{row.leaves}</td></tr>)}</tbody>
          </table>
          <h3>Student tree, depth {depth}</h3>
          <pre className="pre-examples">{renderTree(result.student, features)}</pre>
          <h3>Bias reduction on the held-out test split</h3>
          <table className="data-table">
            <thead><tr><th>Model</th><th>Test {metric}</th><th>Fidelity</th><th>Gap</th><th>Note</th></tr></thead>
            <tbody>{result.rows.map((row) => <tr key={row.name}><td>{row.name}</td><td>{row.auc?.toFixed(3) ?? "n/a"}</td><td>{row.fidelity?.toFixed(3) ?? "n/a"}</td><td>{row.gap?.toFixed(3) ?? "n/a"}</td><td>{row.note}</td></tr>)}</tbody>
          </table>
          {result.rounds.length > 0 && (
            <>
              <p className="fine"><span style={{ color: "#d55e00" }}>Orange: boosting from the student.</span> <span style={{ color: "#0877bd" }}>Blue: boosting from scratch.</span> <span style={{ color: "#009e73" }}>Green: forest reference.</span></p>
              <LineChart
                series={[
                  { label: "boosting from the student", color: "#d55e00", values: result.rounds.map((row) => row.studentAuc) },
                  { label: "boosting from scratch", color: "#0877bd", values: result.rounds.map((row) => row.scratchAuc) },
                  { label: "forest", color: "#009e73", values: result.rounds.map(() => result.forestAuc) },
                ]}
                xValues={result.rounds.map((row) => row.round)}
                xLabel="boosting rounds"
                yLabel={`held-out test ${metric}`}
                yMin={0.45}
                yMax={0.9}
                height={200}
              />
              <p>From-scratch early stopping chose {result.earlyStopRound} trees on validation log-loss. Test {metric} at that count: {result.earlyStopAuc?.toFixed(3) ?? "n/a"}.</p>
            </>
          )}
        </>
      )}
    </div>
  );
}
