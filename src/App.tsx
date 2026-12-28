import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ClassSeparation } from "./components/ClassSeparation";
import { ConfusionMatrix } from "./components/ConfusionMatrix";
import { CvChart } from "./components/CvChart";
import { Heatmap } from "./components/Heatmap";
import { ImportanceChart } from "./components/ImportanceChart";
import { LineChart } from "./components/LineChart";
import { MathPanel } from "./components/MathPanel";
import { RocChart } from "./components/RocChart";
import { TreeDiagram } from "./components/TreeDiagram";
import { Waterfall } from "./components/Waterfall";
import { operatingPoint, profitCurve, rocCurve, thresholdMetrics } from "./ml/metrics";
import { makeSplit } from "./ml/split";
import {
  AXIS_FEATURES,
  DEFAULT_HYPER,
  DEFAULT_TOGGLES,
  MAX_TREES,
  type AxisFeature,
  type CustomerMath,
  type CvMode,
  type CvReport,
  type DatasetFile,
  type FeatureToggles,
  type Hyperparams,
  type ImportanceItem,
  type RegStats,
  type RoundMetrics,
  type StepMath,
  type SurrogateReport,
  type TreeNodeJSON,
} from "./types";
import type { TestCustomer, WorkerIn, WorkerOut } from "./worker/protocol";

const HEATMAP_SIZE = 72;

type MathTab = "summary" | "step" | "customer";
type ScoreTab = "roc" | "curves";
type ScatterView = "probability" | "residual";

function fmt(n: number | null, d = 3): string {
  if (n === null) return "N/A (1 class)";
  return Number.isFinite(n) ? n.toFixed(d) : "—";
}

const EMPTY_REG_STATS: RegStats = {
  l1ZeroedLeaves: 0,
  gammaBlockedSplits: 0,
  totalSplits: 0,
  naturallyZeroLeaves: 0,
  totalLeaves: 0,
  l2EligibleLeaves: 0,
  l2ShrinkageMedian: null,
  l2ShrinkageMean: null,
  l2ShrinkageMin: null,
  l2ShrinkageMax: null,
  l2LostSplits: 0,
  eligibleTerminalNodes: 0,
  rootOnlyTrees: 0,
  zeroUpdateRounds: 0,
  stoppedByDepth: 0,
  stoppedByLeafBudget: 0,
  stoppedByMinSamples: 0,
  stoppedByGain: 0,
};

/** Exact numeric input that keeps a draft while typing and clamps on blur / Enter. */
function NumKnob({
  value,
  min,
  max,
  step,
  integer,
  onCommit,
  ariaLabel,
}: {
  value: number;
  min: number;
  max: number;
  step: number | "any";
  integer?: boolean;
  onCommit: (v: number) => void;
  ariaLabel: string;
}) {
  const [draft, setDraft] = useState<string>(String(value));
  useEffect(() => {
    setDraft(String(value));
  }, [value]);
  const commit = () => {
    const parsed = Number(draft);
    if (draft.trim() === "" || !Number.isFinite(parsed)) {
      setDraft(String(value));
      return;
    }
    let v = Math.min(max, Math.max(min, parsed));
    if (integer) v = Math.round(v);
    v = Number(v.toFixed(6));
    setDraft(String(v));
    if (v !== value) onCommit(v);
  };
  return (
    <input
      type="number"
      aria-label={ariaLabel}
      min={min}
      max={max}
      step={step}
      value={draft}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => {
        if (e.key === "Enter") (e.target as HTMLInputElement).blur();
      }}
    />
  );
}

function euro(n: number): string {
  const sign = n < 0 ? "−" : "";
  return `${sign}€${Math.abs(n).toLocaleString(undefined, { maximumFractionDigits: 0 })}`;
}

function countZeroed(node: TreeNodeJSON | null): number {
  if (!node) return 0;
  if (node.leaf || !node.left || !node.right) return node.zeroed ? 1 : 0;
  return countZeroed(node.left) + countZeroed(node.right);
}

export default function App() {
  const [data, setData] = useState<DatasetFile | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [toggles, setToggles] = useState<FeatureToggles>(DEFAULT_TOGGLES);
  const [hyper, setHyper] = useState<Hyperparams>(DEFAULT_HYPER);
  const [playing, setPlaying] = useState(false);
  const [busy, setBusy] = useState(false);
  const [ready, setReady] = useState(false);
  const [nTrain, setNTrain] = useState(0);
  const [nTest, setNTest] = useState(0);
  const [nFeatures, setNFeatures] = useState(0);
  const [history, setHistory] = useState<RoundMetrics[]>([]);
  const [treesJSON, setTreesJSON] = useState<TreeNodeJSON[]>([]);
  const [importance, setImportance] = useState<ImportanceItem[]>([]);
  const [regStats, setRegStats] = useState<RegStats>(EMPTY_REG_STATS);
  const [testProb, setTestProb] = useState<number[]>([]);
  const [trainProb, setTrainProb] = useState<number[]>([]);
  const [yTest, setYTest] = useState<number[]>([]);
  const [yTrain, setYTrain] = useState<number[]>([]);
  const [residuals, setResiduals] = useState<number[]>([]);
  const [surrogate, setSurrogate] = useState<SurrogateReport | null>(null);
  const [testCustomers, setTestCustomers] = useState<TestCustomer[]>([]);
  const [customerIndex, setCustomerIndex] = useState<number | null>(null);
  const [customerMath, setCustomerMath] = useState<CustomerMath | null>(null);
  const [xAxis, setXAxis] = useState<AxisFeature>("age");
  const [yAxis, setYAxis] = useState<AxisFeature>("balance");
  const [heat, setHeat] = useState<{
    values: number[];
    size: number;
    xMin: number;
    xMax: number;
    yMin: number;
    yMax: number;
  } | null>(null);
  const [callCost, setCallCost] = useState(8);
  const [depositValue, setDepositValue] = useState(60);
  const [threshold, setThreshold] = useState(0.5);
  const [workerError, setWorkerError] = useState<string | null>(null);
  const [mathTab, setMathTab] = useState<MathTab>("summary");
  const [scoreTab, setScoreTab] = useState<ScoreTab>("roc");
  const [scatterView, setScatterView] = useState<ScatterView>("probability");
  const [selectedRound, setSelectedRound] = useState(0);
  const [cvMode, setCvMode] = useState<CvMode>("holdout");
  const [cvFolds, setCvFolds] = useState(5);
  const [cvBusy, setCvBusy] = useState(false);
  const [cvProgress, setCvProgress] = useState({ done: 0, total: 0 });
  const [cvReport, setCvReport] = useState<CvReport | null>(null);
  const [stepMath, setStepMath] = useState<StepMath | null>(null);

  const workerRef = useRef<Worker | null>(null);
  const cvWorkerRef = useRef<Worker | null>(null);
  const playingRef = useRef(false);
  const treesRef = useRef(0);
  const heatReq = useRef({ xAxis, yAxis });
  const inspectReq = useRef({ round: 0, customerIndex: null as number | null, threshold: 0.5 });
  const inspectSeq = useRef(0);
  const [inspectResiduals, setInspectResiduals] = useState<number[] | null>(null);
  const [inspectRound, setInspectRound] = useState<number | null>(null);
  const [runId, setRunId] = useState(0);
  heatReq.current = { xAxis, yAxis };
  inspectReq.current = { round: selectedRound, customerIndex, threshold };
  playingRef.current = playing;

  useEffect(() => {
    fetch("/data/bank-sample.json")
      .then((r) => {
        if (!r.ok) throw new Error(`Could not load dataset (${r.status})`);
        return r.json();
      })
      .then((json: DatasetFile) => setData(json))
      .catch((err: unknown) => setLoadError(err instanceof Error ? err.message : String(err)));
  }, []);

  const split = useMemo(() => {
    if (!data) return { trainIdx: new Int32Array(), testIdx: new Int32Array() };
    const y = Uint8Array.from(data.rows.map((r) => r.y));
    return makeSplit(y, hyper.trainRatio, hyper.splitMode, 1);
  }, [data, hyper.trainRatio, hyper.splitMode]);

  const requestHeatmap = useCallback(() => {
    const worker = workerRef.current;
    if (!worker) return;
    const { xAxis: x, yAxis: y } = heatReq.current;
    const msg: WorkerIn = { type: "heatmap", xAxis: x, yAxis: y, size: HEATMAP_SIZE };
    worker.postMessage(msg);
  }, []);

  const requestInspect = useCallback(() => {
    const worker = workerRef.current;
    if (!worker) return;
    const { round, customerIndex: idx, threshold: t } = inspectReq.current;
    const requestId = ++inspectSeq.current;
    worker.postMessage({ type: "inspect", round, customerIndex: idx, threshold: t, requestId } satisfies WorkerIn);
  }, []);

  const stepOnce = useCallback(() => {
    const worker = workerRef.current;
    if (!worker || treesRef.current >= MAX_TREES) return;
    setBusy(true);
    worker.postMessage({ type: "step" } satisfies WorkerIn);
  }, []);

  useEffect(() => {
    if (!data) return;
    const worker = new Worker(new URL("./worker/boost.worker.ts", import.meta.url), { type: "module" });
    workerRef.current = worker;
    setReady(false);
    setPlaying(false);
    setBusy(true);
    setTreesJSON([]);
    setSelectedRound(0);
    setImportance([]);
    setRegStats(EMPTY_REG_STATS);
    setTestProb([]);
    setTrainProb([]);
    setYTest([]);
    setYTrain([]);
    setResiduals([]);
    setSurrogate(null);
    setCustomerMath(null);
    setHistory([]);
    setHeat(null);
    setCvReport(null);
    setStepMath(null);
    treesRef.current = 0;
    setWorkerError(null);

    worker.onmessage = (ev: MessageEvent<WorkerOut>) => {
      const msg = ev.data;
      if (msg.type === "error") {
        setWorkerError(msg.message);
        setBusy(false);
        setPlaying(false);
        setCvBusy(false);
        return;
      }
      if (msg.type === "ready") {
        setNTrain(msg.nTrain);
        setNTest(msg.nTest);
        setNFeatures(msg.nFeatures);
        setHistory(msg.history);
        setTrainProb(msg.trainProb);
        setTestProb(msg.testProb);
        setYTrain(msg.yTrain);
        setYTest(msg.yTest);
        setResiduals(msg.residuals);
        setTestCustomers(msg.testCustomers);
        setSurrogate(msg.surrogate);
        setCustomerIndex((prev) => prev ?? msg.testCustomers[0]?.rowIndex ?? null);
        setReady(true);
        setBusy(false);
        requestHeatmap();
        requestInspect();
        return;
      }
      if (msg.type === "heatmap") {
        setHeat({
          values: msg.values,
          size: msg.size,
          xMin: msg.xMin,
          xMax: msg.xMax,
          yMin: msg.yMin,
          yMax: msg.yMax,
        });
        return;
      }
      if (msg.type === "inspect") {
        if (msg.requestId !== inspectSeq.current) return; // stale response from rapid scrubbing
        setInspectResiduals(msg.residuals);
        setInspectRound(msg.round);
        setStepMath(msg.stepMath);
        if (msg.customer) setCustomerMath(msg.customer);
        return;
      }
      if (msg.type === "stepped") {
        treesRef.current = msg.trees;
        setHistory(msg.history);
        setTreesJSON(msg.treesJSON);
        setSelectedRound(msg.trees);
        inspectReq.current = { ...inspectReq.current, round: msg.trees };
        setImportance(msg.importance);
        setRegStats(msg.regStats);
        setTestProb(msg.testProb);
        setTrainProb(msg.trainProb);
        setYTest(msg.yTest);
        setYTrain(msg.yTrain);
        setResiduals(msg.residuals);
        setSurrogate(msg.surrogate);
        requestHeatmap();
        requestInspect();
        if (playingRef.current && msg.trees < MAX_TREES) {
          window.setTimeout(() => {
            if (playingRef.current) worker.postMessage({ type: "step" } satisfies WorkerIn);
            else setBusy(false);
          }, 40);
        } else {
          setBusy(false);
          if (msg.trees >= MAX_TREES) setPlaying(false);
        }
      }
    };

    worker.postMessage({ type: "init", rows: data.rows, toggles, hyper } satisfies WorkerIn);
    return () => {
      worker.terminate();
      workerRef.current = null;
    };
  }, [data, toggles, hyper, runId, requestHeatmap, requestInspect]);

  useEffect(() => {
    if (ready) requestHeatmap();
  }, [ready, requestHeatmap, xAxis, yAxis]);

  useEffect(() => {
    if (ready) requestInspect();
  }, [ready, requestInspect, selectedRound, customerIndex, threshold, treesJSON.length]);

  const metrics = history[history.length - 1] ?? {
    trees: 0,
    trainAuc: null,
    testAuc: null,
    trainLoss: 0,
    testLoss: 0,
  };

  const profit = useMemo(() => {
    if (yTest.length === 0) {
      return {
        curve: profitCurve([], [], callCost, depositValue),
        live: thresholdMetrics([], [], threshold, callCost, depositValue),
      };
    }
    return {
      curve: profitCurve(yTest, testProb, callCost, depositValue),
      live: thresholdMetrics(yTest, testProb, threshold, callCost, depositValue),
    };
  }, [yTest, testProb, threshold, callCost, depositValue]);

  const roc = useMemo(() => {
    const train = rocCurve(yTrain, trainProb);
    const test = rocCurve(yTest, testProb);
    const operating = yTest.length === 0 ? null : operatingPoint(yTest, testProb, threshold);
    return { train, test, operating };
  }, [yTrain, trainProb, yTest, testProb, threshold]);

  const liveCustomer = useMemo(() => {
    if (!customerMath) return null;
    return { ...customerMath, threshold, call: customerMath.probability >= threshold };
  }, [customerMath, threshold]);

  const surrogateMatch = useMemo(() => {
    if (!surrogate || surrogate.testPred.length === 0 || testProb.length === 0) return surrogate?.decisionMatch ?? 0;
    let match = 0;
    const n = Math.min(surrogate.testPred.length, testProb.length);
    for (let i = 0; i < n; i++) {
      if ((surrogate.testPred[i] >= threshold) === (testProb[i] >= threshold)) match++;
    }
    return n === 0 ? 0 : match / n;
  }, [surrogate, testProb, threshold]);

  const breakEven = depositValue > 0 ? callCost / depositValue : 0.5;
  const testPos = useMemo(() => yTest.reduce((a, b) => a + (b === 1 ? 1 : 0), 0), [yTest]);
  const trainPos = useMemo(() => yTrain.reduce((a, b) => a + (b === 1 ? 1 : 0), 0), [yTrain]);
  const stepTree = selectedRound >= 1 ? treesJSON[selectedRound - 1] ?? null : null;
  const zeroedLeaves = countZeroed(stepTree);
  const viewingHistory = mathTab === "step" && selectedRound < metrics.trees;
  const historyReady = viewingHistory && inspectRound === selectedRound && inspectResiduals !== null;
  const heatResiduals = historyReady && inspectResiduals ? inspectResiduals : residuals;

  const pickRandom = (wantYes: boolean) => {
    const pool = testCustomers.filter((c) => (wantYes ? c.y === 1 : c.y === 0));
    if (pool.length === 0) return;
    const pick = pool[Math.floor(Math.random() * pool.length)];
    setCustomerIndex(pick.rowIndex);
    setMathTab("customer");
  };

  useEffect(() => {
    if (!data || cvMode !== "kfold") {
      cvWorkerRef.current?.terminate();
      cvWorkerRef.current = null;
      setCvBusy(false);
      if (cvMode === "holdout") setCvReport(null);
      return;
    }
    const timer = window.setTimeout(() => {
      cvWorkerRef.current?.postMessage({ type: "cvCancel" } satisfies WorkerIn);
      cvWorkerRef.current?.terminate();
      const worker = new Worker(new URL("./worker/boost.worker.ts", import.meta.url), { type: "module" });
      cvWorkerRef.current = worker;
      setCvBusy(true);
      setCvReport(null);
      setCvProgress({ done: 0, total: cvFolds * MAX_TREES });
      worker.onmessage = (ev: MessageEvent<WorkerOut>) => {
        const msg = ev.data;
        if (msg.type === "ready") {
          worker.postMessage({ type: "cv", folds: cvFolds } satisfies WorkerIn);
          return;
        }
        if (msg.type === "cvProgress") {
          setCvProgress({ done: msg.done, total: msg.total });
          return;
        }
        if (msg.type === "cvDone") {
          setCvReport(msg.report);
          setCvBusy(false);
          return;
        }
        if (msg.type === "cvCancelled") {
          setCvBusy(false);
          return;
        }
        if (msg.type === "error") {
          setWorkerError(msg.message);
          setCvBusy(false);
        }
      };
      worker.postMessage({ type: "init", rows: data.rows, toggles, hyper } satisfies WorkerIn);
    }, 250);
    return () => {
      window.clearTimeout(timer);
      cvWorkerRef.current?.postMessage({ type: "cvCancel" } satisfies WorkerIn);
      cvWorkerRef.current?.terminate();
      cvWorkerRef.current = null;
    };
  }, [data, toggles, hyper, cvMode, cvFolds, runId]);

  if (loadError) {
    return <div className="boot-error">Could not load the Bank Marketing sample: {loadError}</div>;
  }
  if (!data) {
    return <div className="boot">Loading the Bank Marketing sample…</div>;
  }

  const yearBits = Object.entries(data.fullYearCounts)
    .map(([year, n]) => `${year}: ${n.toLocaleString()} calls, ${(data.fullYearRates[year] * 100).toFixed(1)}% yes`)
    .join(" · ");

  return (
    <div className="page">
      <header className="topbar">
        <div className="brand">
          <div className="brand-kicker">UCI Bank Marketing · histogram gradient boosting</div>
          <h1>Gradient Boosting Playground</h1>
        </div>
        <div className="transport">
          <button
            className="btn play"
            disabled={!ready || metrics.trees >= MAX_TREES}
            onClick={() => {
              if (playing) {
                setPlaying(false);
              } else {
                setPlaying(true);
                if (!busy) stepOnce();
              }
            }}
          >
            {playing ? "Pause" : "Play"}
          </button>
          <button className="btn" disabled={!ready || busy || playing || metrics.trees >= MAX_TREES} onClick={stepOnce}>
            Step +1 tree
          </button>
          <button
            className="btn"
            disabled={!ready}
            onClick={() => {
              setPlaying(false);
              setRunId((n) => n + 1);
            }}
          >
            Reset
          </button>
          <div className="tree-counter" title="Trees grown">
            {String(metrics.trees).padStart(3, "0")} / {MAX_TREES}
          </div>
        </div>
        <div className="knobs">
          <label className="knob-eta">
            Learning rate (η)
            <NumKnob ariaLabel="Learning rate" value={hyper.learningRate} min={0.001} max={1} step="any" onCommit={(v) => setHyper({ ...hyper, learningRate: v })} />
          </label>
          <label>
            Max leaves
            <NumKnob ariaLabel="Max leaves" value={hyper.maxLeafNodes} min={2} max={255} step={1} integer onCommit={(v) => setHyper({ ...hyper, maxLeafNodes: v })} />
          </label>
          <label title="Maximum depth of each tree (root = 0). 1 = stumps, 2 = shallow interactions, 4 = default, 6–8 = deep trees.">
            Max depth
            <NumKnob ariaLabel="Max depth" value={hyper.maxDepth} min={1} max={12} step={1} integer onCommit={(v) => setHyper({ ...hyper, maxDepth: v })} />
          </label>
          <label>
            Min leaf
            <NumKnob ariaLabel="Min samples per leaf" value={hyper.minSamplesLeaf} min={1} max={200} step={1} integer onCommit={(v) => setHyper({ ...hyper, minSamplesLeaf: v })} />
          </label>
          <label className="knob-alpha">
            L1 (α)
            <NumKnob ariaLabel="L1 alpha" value={hyper.l1} min={0} max={100} step="any" onCommit={(v) => setHyper({ ...hyper, l1: v })} />
          </label>
          <label className="knob-lambda">
            L2 (λ)
            <NumKnob ariaLabel="L2 lambda" value={hyper.l2} min={0} max={100} step="any" onCommit={(v) => setHyper({ ...hyper, l2: v })} />
          </label>
          <label className="knob-gamma">
            Min split gain (γ)
            <NumKnob ariaLabel="Min split gain gamma" value={hyper.minSplitGain} min={0} max={10} step="any" onCommit={(v) => setHyper({ ...hyper, minSplitGain: v })} />
          </label>
          <label>
            Subsample
            <NumKnob ariaLabel="Subsample fraction" value={hyper.subsample} min={0.1} max={1} step="any" onCommit={(v) => setHyper({ ...hyper, subsample: v })} />
          </label>
          <label>
            Train share
            <select
              value={hyper.trainRatio}
              onChange={(e) => setHyper({ ...hyper, trainRatio: Number(e.target.value) })}
            >
              {[0.5, 0.6, 0.7, 0.8].map((v) => (
                <option key={v} value={v}>
                  {Math.round(v * 100)}%
                </option>
              ))}
            </select>
          </label>
          <button
            className="btn knob-reset"
            title="Restore the default hyperparameters"
            onClick={() => setHyper({ ...DEFAULT_HYPER, trainRatio: hyper.trainRatio, splitMode: hyper.splitMode })}
          >
            Reset defaults
          </button>
          <div className="split-toggle">
            <button
              className={hyper.splitMode === "stratified" ? "chip on" : "chip"}
              onClick={() => setHyper({ ...hyper, splitMode: "stratified" })}
            >
              Random (stratified)
            </button>
            <button
              className={hyper.splitMode === "chronological" ? "chip on" : "chip"}
              onClick={() => setHyper({ ...hyper, splitMode: "chronological" })}
            >
              Chronological
            </button>
          </div>
        </div>
      </header>

      {workerError && <div className="banner-error">{workerError}</div>}
      {toggles.durationLeak && (
        <div className="banner-leak">
          Leakage is on: <code>duration</code> is the length of the call, unknown before the phone rings. Watch test AUC
          climb toward ~0.94 — a score the bank cannot use when deciding whom to call.
        </div>
      )}

      <main className="layout">
        <aside className="col left">
          <section className="card">
            <h2>Who should we call?</h2>
            <p className="story">
              A Portuguese bank sold term deposits by phone, May 2008 – November 2010. Each call costs money; about one
              customer in nine says yes. This playground grows one Newton tree at a time on a stratified sample of that
              campaign.
            </p>
            <dl className="stats">
              <div>
                <dt>Full file</dt>
                <dd>{data.fullRows.toLocaleString()} rows</dd>
              </div>
              <div>
                <dt>Playground sample</dt>
                <dd>{data.sampleRows.toLocaleString()} rows</dd>
              </div>
              <div>
                <dt>Subscribed</dt>
                <dd>{(data.sampleSubscribeRate * 100).toFixed(1)}%</dd>
              </div>
              <div>
                <dt>Split</dt>
                <dd>
                  {nTrain.toLocaleString()} train / {nTest.toLocaleString()} test
                </dd>
              </div>
              <div>
                <dt>Model inputs</dt>
                <dd>{nFeatures}</dd>
              </div>
            </dl>
            <p className="fine">{yearBits}</p>
            <p className="fine">{data.note}</p>
          </section>

          <section className="card">
            <h2>Features</h2>
            <Toggle
              label="Numeric features"
              hint="age, balance, day, campaign, pdays, previous"
              checked={toggles.numeric}
              onChange={(numeric) => setToggles({ ...toggles, numeric })}
            />
            <Toggle
              label="Categorical features"
              hint="job, marital, education, contact, month, poutcome, housing, loan, default"
              checked={toggles.categorical}
              onChange={(categorical) => setToggles({ ...toggles, categorical })}
            />
            <Toggle
              label="Missing-value cleanup"
              hint='unknown → missing; pdays = −1 → never_contacted'
              checked={toggles.missingCleanup}
              onChange={(missingCleanup) => setToggles({ ...toggles, missingCleanup })}
            />
            <Toggle
              label="Reconstructed year"
              hint="2008 recession vs 2009–2010, from row order"
              checked={toggles.year}
              onChange={(year) => setToggles({ ...toggles, year })}
            />
            <Toggle
              label="+ duration (LEAK)"
              hint="Call length is known only after the call"
              checked={toggles.durationLeak}
              leak
              onChange={(durationLeak) => {
                setToggles({ ...toggles, durationLeak });
                if (durationLeak) {
                  setXAxis("duration");
                  setYAxis("age");
                } else if (xAxis === "duration" || yAxis === "duration") {
                  setXAxis("age");
                  setYAxis("balance");
                }
              }}
            />
            <Toggle
              label="+ random_noise (demo)"
              hint="Pure random noise, unrelated to y. Unregularized trees still split on it; raising α or γ cuts its splits, and weak real features drop to unused (0 splits)."
              checked={toggles.randomNoise}
              onChange={(randomNoise) => setToggles({ ...toggles, randomNoise })}
            />
          </section>

          <section className="card legend">
            <h2>Colors</h2>
            <p>
              <span className="dot no" /> No / 0 &nbsp; <span className="dot yes" /> Yes / 1
            </p>
            <p className="fine">
              Filled points are training rows; white-rimmed points are test rows. The surface is the average P(subscribe)
              after setting the two axis features on a sample of customers. Once the surface varies, orange marks the
              lower probabilities on that plane and blue marks the higher ones. Heavy-tailed axes such as balance are
              clipped to the 1st–99th percentile. On the Boosting Step tab, larger points mark customers with bigger
              residuals |y − p|.
            </p>
          </section>
        </aside>

        <section className="col center">
          <div className="card">
            <div className="card-head">
              <h2>Decision surface</h2>
              <div className="axis-picks">
                <label>
                  X
                  <select value={xAxis} onChange={(e) => setXAxis(e.target.value as AxisFeature)}>
                    {AXIS_FEATURES.map((f) => (
                      <option key={f} value={f}>
                        {f}
                      </option>
                    ))}
                  </select>
                </label>
                <label>
                  Y
                  <select value={yAxis} onChange={(e) => setYAxis(e.target.value as AxisFeature)}>
                    {AXIS_FEATURES.map((f) => (
                      <option key={f} value={f}>
                        {f}
                      </option>
                    ))}
                  </select>
                </label>
              </div>
            </div>
            <div className="tab-row compact">
              <button
                className={scatterView === "probability" ? "tab on" : "tab"}
                onClick={() => setScatterView("probability")}
              >
                Probability Heatmap
              </button>
              <button
                className={scatterView === "residual" ? "tab on" : "tab"}
                onClick={() => setScatterView("residual")}
              >
                Residual / Error View
              </button>
            </div>
            <Heatmap
              rows={data.rows}
              trainIdx={split.trainIdx}
              testIdx={split.testIdx}
              xAxis={xAxis}
              yAxis={yAxis}
              values={heat?.values ?? null}
              size={heat?.size ?? HEATMAP_SIZE}
              xMin={heat?.xMin ?? 0}
              xMax={heat?.xMax ?? 1}
              yMin={heat?.yMin ?? 0}
              yMax={heat?.yMax ?? 1}
              residuals={heatResiduals}
              view={scatterView}
              threshold={threshold}
            />
            {scatterView === "residual" &&
              (historyReady ? (
                <div className="scatter-badge historical">
                  Residuals before tree #{selectedRound} (ensemble after tree #{Math.max(0, selectedRound - 1)})
                </div>
              ) : (
                <div className="scatter-badge">Current ensemble (after tree #{metrics.trees})</div>
              ))}
            <h3 className="subhead">Choosing the right threshold: class separation on the test set</h3>
            <ClassSeparation
              yTest={yTest}
              testProb={testProb}
              threshold={threshold}
              trees={metrics.trees}
              onChangeThreshold={setThreshold}
            />
            <h3 className="subhead">Confusion matrix at threshold p = {threshold.toFixed(3)}</h3>
            <ConfusionMatrix
              yTest={yTest}
              testProb={testProb}
              threshold={threshold}
              callCost={callCost}
              depositValue={depositValue}
              trees={metrics.trees}
              onSelectThreshold={setThreshold}
            />
            <div className="formula">
              F<sub>m</sub>(x) = F<sub>m−1</sub>(x) + η · h<sub>m</sub>(x)
              <span> · log-loss Newton trees, histogram splits, {hyper.learningRate} shrinkage</span>
            </div>
          </div>

          <div className="card">
            <div className="tab-row">
              <button className={mathTab === "summary" ? "tab on" : "tab"} onClick={() => setMathTab("summary")}>
                Summary Tree (Whole Ensemble)
              </button>
              <button className={mathTab === "step" ? "tab on" : "tab"} onClick={() => setMathTab("step")}>
                Boosting Step Math (1 Tree + Residuals)
              </button>
              <button className={mathTab === "customer" ? "tab on" : "tab"} onClick={() => setMathTab("customer")}>
                One Customer’s Math
              </button>
            </div>

            {mathTab === "summary" && (
              <div>
                <div className="fidelity">
                  Matches ensemble decisions on {(surrogateMatch * 100).toFixed(1)}% of test customers at threshold{" "}
                  {threshold.toFixed(3)}, R² = {fmt(surrogate?.r2 ?? 0)}
                </div>
                <p className="fine">
                  An additive ensemble of {metrics.trees} trees cannot be collapsed into one small tree without
                  approximation. This depth-{surrogate?.depth ?? 4} surrogate is fit to the ensemble’s current predicted
                  probabilities so the whole model stays readable.
                </p>
                <TreeDiagram
                  tree={surrogate?.tree ?? null}
                  mode="surrogate"
                  empty="The surrogate tree appears once the sample is loaded."
                />
              </div>
            )}

            {mathTab === "step" && (
              <div>
                <label className="slider-label">
                  Round {selectedRound} / {metrics.trees}
                  <input
                    type="range"
                    min={0}
                    max={Math.max(0, metrics.trees)}
                    step={1}
                    value={selectedRound}
                    onChange={(e) => setSelectedRound(Number(e.target.value))}
                  />
                </label>
                <MathPanel math={stepMath} hyper={hyper} />
                <p className="fine">
                  This round zeroed {zeroedLeaves} {zeroedLeaves === 1 ? "leaf" : "leaves"} with L1. Residual view sizes
                  points by |gᵢ| = |pᵢ − yᵢ| from F<sub>m−1</sub>, so the next tree’s hard customers stand out.
                </p>
                <TreeDiagram
                  tree={stepTree}
                  empty="Grow at least one tree, then scrub Round m to inspect hₘ and the residuals it was fit to."
                />
              </div>
            )}

            {mathTab === "customer" && (
              <div>
                <div className="customer-picks">
                  <label>
                    Test customer
                    <select
                      value={customerIndex ?? ""}
                      onChange={(e) => setCustomerIndex(Number(e.target.value))}
                    >
                      {testCustomers.map((c) => (
                        <option key={c.rowIndex} value={c.rowIndex}>
                          #{c.rowIndex} · {c.age}y · {c.job} · {c.y === 1 ? "yes" : "no"}
                        </option>
                      ))}
                    </select>
                  </label>
                  <button className="chip" onClick={() => pickRandom(true)}>
                    Random subscriber
                  </button>
                  <button className="chip" onClick={() => pickRandom(false)}>
                    Random non-subscriber
                  </button>
                </div>
                <Waterfall math={liveCustomer} />
              </div>
            )}
          </div>

          <div className="card">
            <h2>Feature importance (gain)</h2>
            <ImportanceChart items={importance} regStats={regStats} trees={metrics.trees} />
            <p className="fine">
              Gain is summed over every split on a feature group. A group with <strong>0 splits</strong> was never chosen
              by any tree, so regularization (or the competition from stronger features) left it unused. Turn on{" "}
              <strong>+ random_noise (demo)</strong> with α = λ = γ = 0 and 31 leaves to watch noise earn many splits,
              then raise α or γ and watch its split count fall while weak real features drop to <em>unused (0 splits)</em>.
            </p>
          </div>
        </section>

        <aside className="col right">
          <section className="card">
            <div className="card-head">
              <h2>Train vs test</h2>
              <div className="tab-row compact">
                <button className={scoreTab === "roc" ? "tab on" : "tab"} onClick={() => setScoreTab("roc")}>
                  ROC
                </button>
                <button className={scoreTab === "curves" ? "tab on" : "tab"} onClick={() => setScoreTab("curves")}>
                  AUC / loss
                </button>
              </div>
            </div>
            <div className="metric-pair">
              <div>
                <span>Test ROC-AUC</span>
                <strong>{fmt(metrics.testAuc)}</strong>
                <small className="auc-classes">
                  ({testPos}+ / {Math.max(0, yTest.length - testPos)}−)
                </small>
              </div>
              <div>
                <span>Train ROC-AUC</span>
                <strong>{fmt(metrics.trainAuc)}</strong>
                <small className="auc-classes">
                  ({trainPos}+ / {Math.max(0, yTrain.length - trainPos)}−)
                </small>
              </div>
            </div>
            {scoreTab === "roc" ? (
              <RocChart
                train={roc.train.points}
                test={roc.test.points}
                trainAuc={roc.train.auc}
                testAuc={roc.test.auc}
                operating={roc.operating}
                threshold={threshold}
              />
            ) : (
              <>
                <LineChart
                  series={[
                    { label: "train AUC", color: "#0877bd", values: history.map((h) => h.trainAuc) },
                    { label: "test AUC", color: "#f47521", values: history.map((h) => h.testAuc) },
                  ]}
                  yMin={0.45}
                  yMax={1}
                  xLabel="trees"
                  yLabel="ROC-AUC"
                />
                <div className="legend-inline">
                  <span className="swatch blue" /> train AUC <span className="swatch orange" /> test AUC
                </div>
                <LineChart
                  series={[
                    { label: "train loss", color: "#0877bd", values: history.map((h) => h.trainLoss) },
                    { label: "test loss", color: "#f47521", values: history.map((h) => h.testLoss) },
                  ]}
                  xLabel="trees"
                  yLabel="log-loss"
                />
                <div className="legend-inline">
                  <span className="swatch blue" /> train log-loss <span className="swatch orange" /> test log-loss
                </div>
              </>
            )}
          </section>

          <section className="card">
            <h2>Cross-validation</h2>
            <p className="fine">
              Holdout uses the current split. K-fold respects the split mode: stratified folds for Random, expanding-window
              folds for Chronological. CV runs on the development split only ({nTrain.toLocaleString()} rows), leaving the{" "}
              {nTest.toLocaleString()}-row holdout test set untouched.
            </p>
            <div className="tab-row compact">
              <button
                className={cvMode === "holdout" ? "tab on" : "tab"}
                onClick={() => setCvMode("holdout")}
              >
                Holdout
              </button>
              <button
                className={cvMode === "kfold" ? "tab on" : "tab"}
                onClick={() => setCvMode("kfold")}
              >
                K-Fold CV
              </button>
              {cvMode === "kfold" && (
                <label className="k-control">
                  K
                  <NumKnob ariaLabel="Number of CV folds" value={cvFolds} min={2} max={10} step={1} integer onCommit={setCvFolds} />
                </label>
              )}
            </div>
            {cvMode === "kfold" && (
              <p className="fine cv-progress">
                {cvBusy
                  ? `Computing ${cvFolds}-fold CV… ${cvProgress.done}/${cvProgress.total || cvFolds * MAX_TREES}`
                  : cvReport
                    ? `${cvReport.folds}-fold CV finished.`
                    : "K-fold CV starts automatically after the knobs settle."}
              </p>
            )}
            {cvReport && (
              <>
                <CvChart rounds={cvReport.rounds} metric="auc" />
                <div className="legend-inline">
                  <span className="swatch blue" /> mean train AUC <span className="swatch orange" /> mean val AUC ± 1 std
                </div>
                <CvChart rounds={cvReport.rounds} metric="loss" />
                <div className="legend-inline">
                  <span className="swatch orange" /> mean val log-loss ± 1 std
                </div>
                <table className="cv-table">
                  <thead>
                    <tr>
                      <th>Fold</th>
                      <th>Train</th>
                      <th>Val</th>
                      <th>Val AUC</th>
                      <th>Val loss</th>
                    </tr>
                  </thead>
                  <tbody>
                    {cvReport.foldResults.map((fold) => (
                      <tr key={fold.fold}>
                        <td>{fold.fold}</td>
                        <td>{fold.nTrain}</td>
                        <td>{fold.nVal}</td>
                        <td>{fmt(fold.valAuc)}</td>
                        <td>{fold.valLoss.toFixed(3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </>
            )}
          </section>

          <section className="card">
            <h2>Business profit</h2>
            <p className="fine">
              Call if p × deposit &gt; cost. Break-even is cost / value = {breakEven.toFixed(3)}. The 0.50 default is the
              wrong business rule. Dragging this threshold slides the operating point on the test ROC curve.
            </p>
            <div className="money-row">
              <label>
                Call cost (€)
                <input
                  type="number"
                  min={0}
                  step={1}
                  value={callCost}
                  onChange={(e) => setCallCost(Number(e.target.value) || 0)}
                />
              </label>
              <label>
                Deposit value (€)
                <input
                  type="number"
                  min={1}
                  step={1}
                  value={depositValue}
                  onChange={(e) => setDepositValue(Number(e.target.value) || 1)}
                />
              </label>
            </div>
            <label className="slider-label">
              Threshold {threshold.toFixed(3)}
              <input
                type="range"
                min={0.02}
                max={0.85}
                step={0.005}
                value={threshold}
                onChange={(e) => setThreshold(Number(e.target.value))}
              />
            </label>
            <div className="quick-thresh">
              <button className="chip" onClick={() => setThreshold(0.5)}>
                Default 0.50
              </button>
              <button className="chip" onClick={() => setThreshold(Number(breakEven.toFixed(3)))}>
                Break-even
              </button>
              <button
                className="chip"
                disabled={yTest.length === 0}
                title="Chosen with the test labels, so it is optimistic hindsight on this sample, not an out-of-sample estimate. Break-even (cost / value) is the theory-based policy."
                onClick={() =>
                  setThreshold(
                    profit.curve.bestPolicyLabel === "call-none"
                      ? 0.85
                      : profit.curve.bestPolicyLabel === "call-all"
                        ? 0.02
                        : Math.min(0.85, Math.max(0.02, Number(profit.curve.bestThreshold.toFixed(3)))),
                  )
                }
              >
                Hindsight best (test)
              </button>
            </div>
            <LineChart
              series={[{ label: "profit", color: "#2f7d4a", values: profit.curve.profitPerCustomer }]}
              xValues={profit.curve.thresholds}
              xLabel="threshold"
              yLabel="€ / customer"
              vLines={[
                { x: threshold, color: "#222" },
                { x: 0.5, color: "#f47521" },
                { x: breakEven, color: "#0877bd" },
              ]}
            />
            <div className="kpis">
              <Kpi label="Precision" value={fmt(profit.live.precision)} />
              <Kpi label="Recall" value={fmt(profit.live.recall)} />
              <Kpi label="F1" value={fmt(profit.live.f1)} />
              <Kpi label="Calls made" value={profit.live.calls.toLocaleString()} />
              <Kpi label="Subscriptions won" value={profit.live.wins.toLocaleString()} />
              <Kpi label="Total profit" value={euro(profit.live.profit)} />
              <Kpi label="€ per customer" value={`€${profit.live.profitPerCustomer.toFixed(2)}`} />
              <Kpi label="Test ROC-AUC" value={fmt(metrics.testAuc)} />
            </div>
          </section>
        </aside>
      </main>

      <footer className="foot">
        Data: S. Moro, P. Cortez & P. Rita, UCI Bank Marketing, CC BY 4.0. Sample preserves the reconstructed 2008 / 2009 /
        2010 year structure. Engine: in-browser histogram GBDT with L1/L2-regularized Newton leaves, matching the
        notebook’s HistGradientBoostingClassifier story.
      </footer>
    </div>
  );
}

function Toggle({
  label,
  hint,
  checked,
  onChange,
  leak,
}: {
  label: string;
  hint: string;
  checked: boolean;
  onChange: (v: boolean) => void;
  leak?: boolean;
}) {
  return (
    <label className={`toggle ${leak ? "leak" : ""}`}>
      <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      <span className="toggle-ui" />
      <span>
        <strong>
          {label} {leak && <em className="badge">LEAK</em>}
        </strong>
        <small>{hint}</small>
      </span>
    </label>
  );
}

function Kpi({ label, value }: { label: string; value: string }) {
  return (
    <div className="kpi">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}
