import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { BaselinesPanel } from "./components/BaselinesPanel";
import { ClassSeparation } from "./components/ClassSeparation";
import { ConfusionMatrix } from "./components/ConfusionMatrix";
import { CvChart } from "./components/CvChart";
import { Heatmap } from "./components/Heatmap";
import { ImportanceChart } from "./components/ImportanceChart";
import { LineChart } from "./components/LineChart";
import { MathPanel } from "./components/MathPanel";
import { PreprocessPanel } from "./components/PreprocessPanel";
import { RocChart } from "./components/RocChart";
import { Surface3D } from "./components/Surface3D";
import { TreeDiagram } from "./components/TreeDiagram";
import { Waterfall } from "./components/Waterfall";
import { stratifiedSample, unpackCompactDataset } from "./ml/dataset";
import {
  evaluatePolicy,
  operatingPointForPolicy,
  policyCalls,
  policyLabel,
  profitCurve,
  rocCurve,
} from "./ml/metrics";
import { makeSplit } from "./ml/split";
import {
  AXIS_FEATURES,
  DEFAULT_HYPER,
  DEFAULT_PREPROCESS,
  DEFAULT_TOGGLES,
  MAX_TREES,
  type AxisFeature,
  type BaselineResult,
  type CompactDatasetFile,
  type CustomerMath,
  type CvMode,
  type CvReport,
  type DatasetFile,
  type DecisionPolicy,
  type FeatureToggles,
  type Hyperparams,
  type ImportanceItem,
  type MaskDemoReport,
  type PolicySource,
  type PreprocessConfig,
  type PreprocessReport,
  type RegStats,
  type RoundMetrics,
  type StepMath,
  type SurfaceGrid,
  type SurrogateReport,
  type TreeNodeJSON,
} from "./types";
import type { TestCustomer, WorkerIn, WorkerOut } from "./worker/protocol";

type MathTab = "summary" | "step" | "customer";
type ScoreTab = "roc" | "curves";
type ScatterView = "probability" | "residual";
type SurfaceDim = "2d" | "3d";
type ResidualTiming = "before" | "after";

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
  const [fullData, setFullData] = useState<DatasetFile | null>(null);
  const [sampleSize, setSampleSize] = useState<number>(5200);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [toggles, setToggles] = useState<FeatureToggles>(DEFAULT_TOGGLES);
  const [hyper, setHyper] = useState<Hyperparams>(DEFAULT_HYPER);
  const [preprocess, setPreprocess] = useState<PreprocessConfig>(DEFAULT_PREPROCESS);

  const [xAxis, setXAxis] = useState<AxisFeature>("age");
  const [yAxis, setYAxis] = useState<AxisFeature>("balance");
  const [surfaceDim, setSurfaceDim] = useState<SurfaceDim>("2d");
  const [surfaceSize, setSurfaceSize] = useState<number>(36);
  const [showThresholdPlane, setShowThresholdPlane] = useState<boolean>(true);
  const [scatterView, setScatterView] = useState<ScatterView>("probability");
  const [residualTiming, setResidualTiming] = useState<ResidualTiming>("before");

  const [callCost, setCallCost] = useState(8);
  const [depositValue, setDepositValue] = useState(60);
  const [policy, setPolicy] = useState<DecisionPolicy>({ kind: "threshold", value: 8 / 60 });
  const [policySource, setPolicySource] = useState<PolicySource>("break-even");
  const [devOofPolicy, setDevOofPolicy] = useState<DecisionPolicy | null>(null);
  const [devOofInfo, setDevOofInfo] = useState<{ profit: number; rows: number; folds: number; trees: number } | null>(null);
  const [devPolicyBusy, setDevPolicyBusy] = useState(false);

  const [mathTab, setMathTab] = useState<MathTab>("summary");
  const [scoreTab, setScoreTab] = useState<ScoreTab>("roc");
  const [cvMode, setCvMode] = useState<CvMode>("holdout");
  const [cvFolds, setCvFolds] = useState(5);
  const [cvBusy, setCvBusy] = useState(false);
  const [cvProgress, setCvProgress] = useState<{ done: number; total: number } | null>(null);
  const [cvReport, setCvReport] = useState<CvReport | null>(null);

  const [ready, setReady] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [busy, setBusy] = useState(false);
  const [workerError, setWorkerError] = useState<string | null>(null);
  const [pyodideStatus, setPyodideStatus] = useState<string | null>(null);

  const [preprocessReport, setPreprocessReport] = useState<PreprocessReport | null>(null);
  const [baselines, setBaselines] = useState<BaselineResult[]>([]);
  const [maskDemoReport, setMaskDemoReport] = useState<MaskDemoReport | null>(null);
  const [maskDemoRunning, setMaskDemoRunning] = useState(false);

  const [nTrain, setNTrain] = useState(0);
  const [nTest, setNTest] = useState(0);
  const [nFeatures, setNFeatures] = useState(0);
  const [treesJSON, setTreesJSON] = useState<TreeNodeJSON[]>([]);
  const [selectedRound, setSelectedRound] = useState(0);
  const [importance, setImportance] = useState<ImportanceItem[]>([]);
  const [regStats, setRegStats] = useState<RegStats>(EMPTY_REG_STATS);
  const [trainProb, setTrainProb] = useState<number[]>([]);
  const [testProb, setTestProb] = useState<number[]>([]);
  const [yTrain, setYTrain] = useState<number[]>([]);
  const [yTest, setYTest] = useState<number[]>([]);
  const [history, setHistory] = useState<RoundMetrics[]>([]);
  const [surfaceGrid, setSurfaceGrid] = useState<SurfaceGrid | null>(null);
  const [stepMath, setStepMath] = useState<StepMath | null>(null);
  const [customerMath, setCustomerMath] = useState<CustomerMath | null>(null);
  const [surrogate, setSurrogate] = useState<SurrogateReport | null>(null);
  const [testCustomers, setTestCustomers] = useState<TestCustomer[]>([]);
  const [customerIndex, setCustomerIndex] = useState<number | null>(null);

  // Residuals before & after selected tree with strict runId + requestId stale guards
  const [inspectRound, setInspectRound] = useState<number | null>(null);
  const [inspectResidualsBefore, setInspectResidualsBefore] = useState<number[] | null>(null);
  const [inspectResidualsAfter, setInspectResidualsAfter] = useState<number[] | null>(null);

  const workerRef = useRef<Worker | null>(null);
  const playingRef = useRef(false);
  const treesRef = useRef(0);
  const runIdRef = useRef(0);
  const inspectSeq = useRef(0);
  const surfaceSeq = useRef(0);
  const devPolicySeq = useRef(0);
  const maskDemoSeq = useRef(0);
  const [resetTick, setResetTick] = useState(0);

  const surfaceReqRef = useRef({ xAxis, yAxis, size: surfaceSize, round: selectedRound });
  const inspectReqRef = useRef({ round: selectedRound, customerIndex, policy });
  surfaceReqRef.current = { xAxis, yAxis, size: surfaceSize, round: selectedRound };
  inspectReqRef.current = { round: selectedRound, customerIndex, policy };
  playingRef.current = playing;

  // Load full 45,211-row dataset once
  useEffect(() => {
    fetch("/data/bank-full.json")
      .then((r) => {
        if (!r.ok) throw new Error(`Could not load full dataset (${r.status})`);
        return r.json();
      })
      .then((json: CompactDatasetFile) => {
        setFullData(unpackCompactDataset(json));
      })
      .catch((err: unknown) => setLoadError(err instanceof Error ? err.message : String(err)));
  }, []);

  // Stratified sample preserving 11.7% subscribe rate & chronological order
  const activeRows = useMemo(() => {
    if (!fullData) return [];
    return stratifiedSample(fullData.rows, sampleSize, 1);
  }, [fullData, sampleSize]);

  const activeSubscribeRate = useMemo(() => {
    if (activeRows.length === 0) return 0;
    let pos = 0;
    for (const r of activeRows) if (r.y === 1) pos++;
    return pos / activeRows.length;
  }, [activeRows]);

  const split = useMemo(() => {
    if (activeRows.length === 0) return { trainIdx: new Int32Array(), testIdx: new Int32Array() };
    const y = new Uint8Array(activeRows.length);
    for (let i = 0; i < activeRows.length; i++) y[i] = activeRows[i].y;
    return makeSplit(y, hyper.trainRatio, hyper.splitMode, 1);
  }, [activeRows, hyper.trainRatio, hyper.splitMode]);

  const requestSurface = useCallback((roundOverride?: number) => {
    const worker = workerRef.current;
    if (!worker) return;
    const { xAxis: x, yAxis: y, size, round } = surfaceReqRef.current;
    const requestId = ++surfaceSeq.current;
    worker.postMessage({
      type: "surface",
      runId: runIdRef.current,
      xAxis: x,
      yAxis: y,
      size,
      round: roundOverride ?? round,
      requestId,
    } satisfies WorkerIn);
  }, []);

  const requestInspect = useCallback((roundOverride?: number, policyOverride?: DecisionPolicy) => {
    const worker = workerRef.current;
    if (!worker) return;
    const { round, customerIndex: idx, policy: pol } = inspectReqRef.current;
    const requestId = ++inspectSeq.current;
    worker.postMessage({
      type: "inspect",
      runId: runIdRef.current,
      round: roundOverride ?? round,
      customerIndex: idx,
      policy: policyOverride ?? pol,
      requestId,
    } satisfies WorkerIn);
  }, []);

  const stepOnce = useCallback(() => {
    const worker = workerRef.current;
    if (!worker || treesRef.current >= MAX_TREES) return;
    setBusy(true);
    worker.postMessage({ type: "step", runId: runIdRef.current } satisfies WorkerIn);
  }, []);

  // Create worker once and re-init whenever data/toggles/hyper/preprocess/reset changes
  useEffect(() => {
    const worker = new Worker(new URL("./worker/boost.worker.ts", import.meta.url), { type: "module" });
    workerRef.current = worker;

    worker.onmessage = (ev: MessageEvent<WorkerOut>) => {
      const msg = ev.data;
      if (msg.type === "pyodideStatus") {
        setPyodideStatus(msg.status);
        return;
      }
      if (msg.type === "error") {
        setWorkerError(msg.message);
        setBusy(false);
        setPlaying(false);
        setCvBusy(false);
        setDevPolicyBusy(false);
        setMaskDemoRunning(false);
        return;
      }
      if (msg.type === "cvCancelled") {
        setCvBusy(false);
        setCvProgress(null);
        return;
      }
      if (msg.type === "surface") {
        if (msg.requestId !== surfaceSeq.current || msg.grid.runId !== runIdRef.current) return;
        setSurfaceGrid(msg.grid);
        return;
      }
      if (msg.type === "inspect") {
        if (msg.requestId !== inspectSeq.current || msg.runId !== runIdRef.current) return;
        setStepMath(msg.stepMath);
        setCustomerMath(msg.customerMath);
        setSurrogate(msg.surrogate);
        setInspectRound(msg.round);
        setInspectResidualsBefore(msg.residualsBefore);
        setInspectResidualsAfter(msg.residualsAfter);
        return;
      }
      if (msg.type === "cvProgress") {
        if (msg.runId !== runIdRef.current) return;
        setCvProgress({ done: msg.done, total: msg.total });
        return;
      }
      if (msg.type === "cvDone") {
        if (msg.runId !== runIdRef.current) return;
        setCvReport(msg.report);
        setCvBusy(false);
        setCvProgress(null);
        return;
      }
      if (msg.type === "devPolicyDone") {
        if (msg.requestId !== devPolicySeq.current || msg.runId !== runIdRef.current) return;
        setDevOofPolicy(msg.policy);
        setDevOofInfo({ profit: msg.oofProfit, rows: msg.oofRows, folds: msg.folds, trees: msg.targetTrees });
        setPolicy(msg.policy);
        setPolicySource("dev-oof");
        setDevPolicyBusy(false);
        return;
      }
      if (msg.type === "maskDemoDone") {
        if (msg.requestId !== maskDemoSeq.current || msg.runId !== runIdRef.current) return;
        setMaskDemoReport(msg.report);
        setMaskDemoRunning(false);
        return;
      }
      if (msg.type === "ready") {
        if (msg.runId !== runIdRef.current) return;
        setPreprocessReport(msg.preprocessReport);
        setBaselines(msg.baselines);
        setNTrain(msg.nTrain);
        setNTest(msg.nTest);
        setNFeatures(msg.nFeatures);
        setHistory([msg.metrics]);
        setTrainProb(Array.from(msg.trainProb));
        setTestProb(Array.from(msg.testProb));
        setYTrain(Array.from(msg.trainY));
        setYTest(Array.from(msg.testY));
        setTestCustomers(msg.customers);
        const firstCust = msg.customers[0]?.rowIndex ?? null;
        setCustomerIndex(firstCust);
        inspectReqRef.current = { ...inspectReqRef.current, round: 0, customerIndex: firstCust };
        setReady(true);
        setBusy(false);
        requestSurface(0);
        requestInspect(0);
        return;
      }
      if (msg.type === "round") {
        if (msg.runId !== runIdRef.current) return;
        treesRef.current = msg.trees;
        setTreesJSON((prev) => [...prev, msg.tree]);
        setSelectedRound(msg.trees);
        setImportance(msg.importance);
        setRegStats(msg.regStats);
        setTrainProb(Array.from(msg.trainProb));
        setTestProb(Array.from(msg.testProb));
        setHistory((prev) => [...prev, msg.metrics]);
        setBusy(false);
        inspectReqRef.current = { ...inspectReqRef.current, round: msg.trees };
        surfaceReqRef.current = { ...surfaceReqRef.current, round: msg.trees };
        requestInspect(msg.trees);
        if (!playingRef.current || msg.trees === 1 || msg.trees % 4 === 0 || msg.trees === MAX_TREES) {
          requestSurface(msg.trees);
        }
        if (msg.trees >= MAX_TREES) {
          setPlaying(false);
        } else if (playingRef.current) {
          window.setTimeout(() => {
            if (playingRef.current && treesRef.current < MAX_TREES) {
              worker.postMessage({ type: "step", runId: runIdRef.current } satisfies WorkerIn);
            }
          }, 55);
        }
      }
    };

    return () => {
      worker.terminate();
      workerRef.current = null;
    };
  }, [requestInspect, requestSurface]);

  // Trigger fresh worker init whenever dataset, sample size, toggles, hyper, preprocess, or reset changes
  useEffect(() => {
    const worker = workerRef.current;
    if (!worker || activeRows.length === 0) return;
    const nextRun = ++runIdRef.current;
    treesRef.current = 0;
    inspectSeq.current++;
    surfaceSeq.current++;
    setReady(false);
    setPlaying(false);
    setBusy(true);
    setWorkerError(null);
    setTreesJSON([]);
    setSelectedRound(0);
    setImportance([]);
    setRegStats(EMPTY_REG_STATS);
    setTrainProb([]);
    setTestProb([]);
    setYTrain([]);
    setYTest([]);
    setHistory([]);
    setSurfaceGrid(null);
    setStepMath(null);
    setCustomerMath(null);
    setSurrogate(null);
    setInspectRound(null);
    setInspectResidualsBefore(null);
    setInspectResidualsAfter(null);
    setCvReport(null);
    setCvBusy(false);
    setDevOofPolicy(null);
    setDevOofInfo(null);
    setDevPolicyBusy(false);
    setMaskDemoReport(null);

    worker.postMessage({
      type: "init",
      runId: nextRun,
      rows: activeRows,
      toggles,
      hyper,
      preprocess,
    } satisfies WorkerIn);
  }, [activeRows, toggles, hyper, preprocess, resetTick]);

  // Re-fetch surface when axes, resolution, or scrubbed round changes
  useEffect(() => {
    if (!ready) return;
    requestSurface(selectedRound);
  }, [xAxis, yAxis, surfaceSize, selectedRound, ready, requestSurface]);

  // Re-fetch inspect (including newest-tree pre-tree residuals!) whenever selectedRound, customer, or policy changes
  useEffect(() => {
    if (!ready) return;
    requestInspect(selectedRound, policy);
  }, [selectedRound, customerIndex, policy, ready, requestInspect]);

  const runCv = useCallback(() => {
    const worker = workerRef.current;
    if (!worker || !ready) return;
    setCvBusy(true);
    setCvProgress({ done: 0, total: cvFolds * MAX_TREES });
    worker.postMessage({
      type: "cv",
      runId: runIdRef.current,
      folds: cvFolds,
      targetTrees: selectedRound > 0 ? selectedRound : undefined,
    } satisfies WorkerIn);
  }, [cvFolds, ready, selectedRound]);

  const cancelCv = useCallback(() => {
    workerRef.current?.postMessage({ type: "cvCancel" } satisfies WorkerIn);
  }, []);

  const selectDevOofPolicy = useCallback(() => {
    const worker = workerRef.current;
    if (!worker || !ready) return;
    const targetTrees = Math.max(1, treesRef.current || 15);
    setDevPolicyBusy(true);
    const requestId = ++devPolicySeq.current;
    worker.postMessage({
      type: "selectDevPolicy",
      runId: runIdRef.current,
      folds: cvFolds,
      cost: callCost,
      value: depositValue,
      targetTrees,
      requestId,
    } satisfies WorkerIn);
  }, [cvFolds, callCost, depositValue, ready]);

  const runMaskDemo = useCallback(() => {
    const worker = workerRef.current;
    if (!worker || !ready) return;
    setMaskDemoRunning(true);
    const requestId = ++maskDemoSeq.current;
    worker.postMessage({
      type: "maskDemo",
      runId: runIdRef.current,
      maskRate: 0.1,
      seed: preprocess.iterSeed,
      requestId,
    } satisfies WorkerIn);
  }, [preprocess.iterSeed, ready]);

  const togglePlay = () => {
    if (!ready) return;
    if (playing) {
      setPlaying(false);
    } else if (treesRef.current < MAX_TREES) {
      setPlaying(true);
      stepOnce();
    }
  };

  const resetDefaults = () => {
    setHyper(DEFAULT_HYPER);
    setPreprocess(DEFAULT_PREPROCESS);
    setCvFolds(5);
    setSampleSize(5200);
  };

  const metrics: RoundMetrics = history[history.length - 1] ?? {
    trees: 0,
    trainAuc: null,
    testAuc: null,
    trainLoss: 0,
    testLoss: 0,
  };

  const trainPos = useMemo(() => yTrain.reduce((a, b) => a + b, 0), [yTrain]);
  const testPos = useMemo(() => yTest.reduce((a, b) => a + b, 0), [yTest]);
  const devPosRate = yTrain.length > 0 ? trainPos / yTrain.length : 0;
  const testPosRate = yTest.length > 0 ? testPos / yTest.length : 0;

  const roc = useMemo(
    () => ({
      train: rocCurve(yTrain, trainProb),
      test: rocCurve(yTest, testProb),
      operating: operatingPointForPolicy(yTest, testProb, policy),
    }),
    [yTrain, trainProb, yTest, testProb, policy],
  );

  const profit = useMemo(() => {
    const curve = profitCurve(yTest, testProb, callCost, depositValue);
    const live = evaluatePolicy(yTest, testProb, policy, callCost, depositValue);
    const f1 = live.precision + live.recall > 0 ? (2 * live.precision * live.recall) / (live.precision + live.recall) : 0;
    return {
      curve,
      live: {
        ...live,
        f1,
        profitPerCustomer: live.total > 0 ? live.profit / live.total : 0,
      },
    };
  }, [yTest, testProb, callCost, depositValue, policy]);

  const breakEvenPolicy: DecisionPolicy = useMemo(() => {
    const raw = depositValue > 0 ? callCost / depositValue : 1;
    if (raw > 1) return { kind: "call-none" };
    if (raw <= 0) return { kind: "call-all" };
    return { kind: "threshold", value: raw };
  }, [callCost, depositValue]);

  const surrogateMatch = useMemo(() => {
    if (!surrogate || surrogate.testPred.length !== testProb.length || testProb.length === 0) return 0;
    let same = 0;
    for (let i = 0; i < testProb.length; i++) {
      if (policyCalls(policy, surrogate.testPred[i]) === policyCalls(policy, testProb[i])) same++;
    }
    return same / testProb.length;
  }, [surrogate, testProb, policy]);

  // Residuals for the selected tree — works for 1 tree, newest tree, and older scrubbed trees!
  const needsStepResiduals = scatterView === "residual" && selectedRound >= 1;
  const inspectMatchesRound = inspectRound === selectedRound;
  const residualPending =
    needsStepResiduals &&
    (!inspectMatchesRound ||
      (residualTiming === "before" ? inspectResidualsBefore === null : inspectResidualsAfter === null));

  const activeTestResiduals = useMemo(() => {
    if (scatterView !== "residual") return null;
    if (selectedRound === 0) {
      return yTest.map((y, i) => Math.abs(y - (testProb[i] ?? 0)));
    }
    if (!inspectMatchesRound) return null;
    return residualTiming === "before" ? inspectResidualsBefore : inspectResidualsAfter;
  }, [scatterView, selectedRound, inspectMatchesRound, residualTiming, inspectResidualsBefore, inspectResidualsAfter, yTest, testProb]);

  const residualBadge = useMemo(() => {
    if (scatterView !== "residual") return null;
    if (selectedRound === 0) return "Base model (0 trees) — initial residuals |y − p₀|";
    if (residualPending) return `Loading residuals ${residualTiming} tree #${selectedRound}…`;
    return residualTiming === "before"
      ? `Residuals BEFORE tree #${selectedRound} (ensemble after tree #${selectedRound - 1})`
      : `Residuals AFTER tree #${selectedRound} (ensemble after tree #${selectedRound})`;
  }, [scatterView, selectedRound, residualPending, residualTiming]);

  const stepTree = selectedRound >= 1 ? treesJSON[selectedRound - 1] ?? null : null;
  const zeroedLeaves = countZeroed(stepTree);

  const gbdtCvAtCurrent = useMemo(() => {
    if (!cvReport || cvReport.rounds.length === 0) return null;
    const idx = Math.max(0, Math.min(cvReport.rounds.length - 1, (metrics.trees || cvReport.bestTrees) - 1));
    const r = cvReport.rounds[idx];
    return { mean: r.valAucMean, std: r.valAucStd };
  }, [cvReport, metrics.trees]);

  const pickRandom = (wantSub: boolean) => {
    const pool = testCustomers.filter((c) => (c.y === 1) === wantSub);
    if (pool.length === 0) return;
    setCustomerIndex(pool[Math.floor(Math.random() * pool.length)].rowIndex);
  };

  if (loadError) {
    return <div className="loading error">Failed to load dataset: {loadError}</div>;
  }
  if (!fullData) {
    return <div className="loading">Loading full 45,211-row UCI Bank Marketing dataset…</div>;
  }

  const sliderVal = policy.kind === "threshold" ? policy.value : policy.kind === "call-all" ? 0 : 1;

  return (
    <div className="app">
      <header className="top">
        <div className="brand">
          <div className="title">
            <strong>Gradient Boosting Playground</strong>
            <span>UCI Bank Marketing · Full {fullData.fullRows.toLocaleString()} rows · Pre-call prediction (duration excluded)</span>
          </div>
          <div className="play-bar">
            <button className="primary" onClick={togglePlay} disabled={!ready || metrics.trees >= MAX_TREES}>
              {playing ? "Pause" : metrics.trees === 0 ? "Play" : "Resume"}
            </button>
            <button onClick={stepOnce} disabled={!ready || playing || busy || metrics.trees >= MAX_TREES}>
              +1 Tree
            </button>
            <button onClick={() => setResetTick((t) => t + 1)} disabled={!ready}>
              Reset trees
            </button>
            <button onClick={resetDefaults} title="Reset all hyperparameters, preprocessing, and sample size">
              Reset defaults
            </button>
            <span className="round-pill">
              Trees: <strong>{metrics.trees}</strong> / {MAX_TREES}
            </span>
          </div>
        </div>

        <div className="knobs">
          <div className="knob">
            <label>η (learning rate)</label>
            <NumKnob
              ariaLabel="Learning rate"
              value={hyper.learningRate}
              min={0.01}
              max={0.5}
              step={0.01}
              onCommit={(learningRate) => setHyper({ ...hyper, learningRate })}
            />
          </div>
          <div className="knob">
            <label>Max leaves</label>
            <NumKnob
              ariaLabel="Max leaves"
              value={hyper.maxLeafNodes}
              min={2}
              max={63}
              step={1}
              integer
              onCommit={(maxLeafNodes) => setHyper({ ...hyper, maxLeafNodes })}
            />
          </div>
          <div className="knob">
            <label>Max depth</label>
            <NumKnob
              ariaLabel="Max depth"
              value={hyper.maxDepth}
              min={1}
              max={12}
              step={1}
              integer
              onCommit={(maxDepth) => setHyper({ ...hyper, maxDepth })}
            />
          </div>
          <div className="knob">
            <label>Min leaf</label>
            <NumKnob
              ariaLabel="Min samples leaf"
              value={hyper.minSamplesLeaf}
              min={1}
              max={200}
              step={1}
              integer
              onCommit={(minSamplesLeaf) => setHyper({ ...hyper, minSamplesLeaf })}
            />
          </div>
          <div className="knob">
            <label>L1 (α)</label>
            <NumKnob
              ariaLabel="L1 alpha"
              value={hyper.l1}
              min={0}
              max={50}
              step={0.1}
              onCommit={(l1) => setHyper({ ...hyper, l1 })}
            />
          </div>
          <div className="knob">
            <label>L2 (λ)</label>
            <NumKnob
              ariaLabel="L2 lambda"
              value={hyper.l2}
              min={0}
              max={100}
              step={0.5}
              onCommit={(l2) => setHyper({ ...hyper, l2 })}
            />
          </div>
          <div className="knob">
            <label>Min gain (γ)</label>
            <NumKnob
              ariaLabel="Min split gain gamma"
              value={hyper.minSplitGain}
              min={0}
              max={20}
              step={0.05}
              onCommit={(minSplitGain) => setHyper({ ...hyper, minSplitGain })}
            />
          </div>
          <div className="knob">
            <label>Subsample</label>
            <NumKnob
              ariaLabel="Subsample"
              value={hyper.subsample}
              min={0.2}
              max={1}
              step={0.05}
              onCommit={(subsample) => setHyper({ ...hyper, subsample })}
            />
          </div>
        </div>
      </header>

      {workerError && <div className="banner-err">Worker error: {workerError}</div>}

      <main className="grid">
        {/* LEFT COLUMN: Data, Sample Size, Split, Features */}
        <aside className="col left">
          <section className="card">
            <h2>Dataset &amp; Sample Size</h2>
            <div className="sample-controls">
              <div className="seg small">
                {[2000, 5200, 15000, fullData.fullRows].map((n) => (
                  <button
                    key={n}
                    type="button"
                    className={sampleSize === n ? "active" : ""}
                    onClick={() => setSampleSize(n)}
                  >
                    {n === fullData.fullRows ? "45,211 (Full)" : n.toLocaleString()}
                  </button>
                ))}
              </div>
              <div className="sample-exact">
                <label>Exact sample N:</label>
                <NumKnob
                  ariaLabel="Exact sample size"
                  value={sampleSize}
                  min={500}
                  max={fullData.fullRows}
                  step={100}
                  integer
                  onCommit={setSampleSize}
                />
              </div>
            </div>

            <dl className="facts">
              <div>
                <dt>Active rows</dt>
                <dd>{activeRows.length.toLocaleString()} / {fullData.fullRows.toLocaleString()}</dd>
              </div>
              <div>
                <dt>Positive rate</dt>
                <dd>{(activeSubscribeRate * 100).toFixed(2)}% (full: {(fullData.fullSubscribeRate * 100).toFixed(2)}%)</dd>
              </div>
              <div>
                <dt>Dev / Test</dt>
                <dd>{nTrain.toLocaleString()} dev / {nTest.toLocaleString()} test</dd>
              </div>
              <div>
                <dt>Model inputs</dt>
                <dd>{nFeatures}</dd>
              </div>
            </dl>

            <div className="split-box">
              <label className="split-label">Evaluation split</label>
              <div className="seg small">
                <button
                  type="button"
                  className={hyper.splitMode === "chronological" ? "active" : ""}
                  onClick={() => setHyper({ ...hyper, splitMode: "chronological" })}
                >
                  Chronological (default)
                </button>
                <button
                  type="button"
                  className={hyper.splitMode === "stratified" ? "active" : ""}
                  onClick={() => setHyper({ ...hyper, splitMode: "stratified" })}
                >
                  Stratified random
                </button>
              </div>
              <div className={`shift-banner ${Math.abs(testPosRate - devPosRate) > 0.05 ? "warn" : ""}`}>
                <strong>Dev pos rate:</strong> {(devPosRate * 100).toFixed(1)}% ({trainPos}+/{yTrain.length - trainPos}−) ·{" "}
                <strong>Test pos rate:</strong> {(testPosRate * 100).toFixed(1)}% ({testPos}+/{yTest.length - testPos}−)
                {hyper.splitMode === "chronological" && (
                  <small> — Temporal shift (2008 recession dev vs 2009–2010 test)</small>
                )}
              </div>
            </div>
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
              hint='unknown → missing; pdays = −1 → never_contacted sentinel'
              checked={toggles.missingCleanup}
              onChange={(missingCleanup) => setToggles({ ...toggles, missingCleanup })}
            />
            <Toggle
              label="Reconstructed year"
              hint="2008 recession vs 2009–2010, from chronological row order"
              checked={toggles.year}
              onChange={(year) => setToggles({ ...toggles, year })}
            />
            <Toggle
              label="+ duration (LEAK)"
              hint="Call length is known only after the call — excluded by default"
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
              hint="Pure deterministic noise, independent of y"
              checked={toggles.randomNoise}
              onChange={(randomNoise) => setToggles({ ...toggles, randomNoise })}
            />
          </section>
        </aside>

        {/* CENTER COLUMN: 2D/3D Surface, Preprocessing, Class Separation, Confusion Matrix, Math & Importance */}
        <section className="col center">
          <div className="card">
            <div className="card-head">
              <h2>Probability surface ({surfaceDim.toUpperCase()})</h2>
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
                <label>
                  Grid
                  <select value={surfaceSize} onChange={(e) => setSurfaceSize(Number(e.target.value))}>
                    <option value={24}>24×24</option>
                    <option value={36}>36×36</option>
                    <option value={56}>56×56</option>
                  </select>
                </label>
              </div>
            </div>

            <div className="surface-mode-bar">
              <div className="tab-row compact">
                <button
                  className={surfaceDim === "2d" && scatterView === "probability" ? "tab on" : "tab"}
                  onClick={() => {
                    setSurfaceDim("2d");
                    setScatterView("probability");
                  }}
                >
                  2D Probability
                </button>
                <button
                  className={surfaceDim === "3d" ? "tab on" : "tab"}
                  onClick={() => {
                    setSurfaceDim("3d");
                    setScatterView("probability");
                  }}
                >
                  3D Surface
                </button>
                <button
                  className={surfaceDim === "2d" && scatterView === "residual" ? "tab on" : "tab"}
                  onClick={() => {
                    setSurfaceDim("2d");
                    setScatterView("residual");
                  }}
                >
                  Residual View
                </button>
              </div>

              {surfaceDim === "2d" && scatterView === "residual" && selectedRound >= 1 && (
                <div className="seg small">
                  <button
                    type="button"
                    className={residualTiming === "before" ? "active" : ""}
                    onClick={() => setResidualTiming("before")}
                  >
                    Before tree #{selectedRound}
                  </button>
                  <button
                    type="button"
                    className={residualTiming === "after" ? "active" : ""}
                    onClick={() => setResidualTiming("after")}
                  >
                    After tree #{selectedRound}
                  </button>
                </div>
              )}
            </div>

            {surfaceDim === "3d" ? (
              <Surface3D
                grid={surfaceGrid}
                policy={policy}
                showThresholdPlane={showThresholdPlane}
                onToggleThresholdPlane={setShowThresholdPlane}
                onSwitchTo2D={() => setSurfaceDim("2d")}
              />
            ) : (
              <Heatmap
                rows={activeRows}
                trainIdx={split.trainIdx}
                testIdx={split.testIdx}
                xAxis={xAxis}
                yAxis={yAxis}
                grid={surfaceGrid}
                testResiduals={activeTestResiduals}
                residualPending={residualPending}
                residualBadge={residualBadge}
                view={scatterView}
                policy={policy}
              />
            )}

            <h3 className="subhead">Choosing the right policy: class separation on the test set</h3>
            <ClassSeparation
              yTest={yTest}
              testProb={testProb}
              policy={policy}
              trees={metrics.trees}
              onChangePolicy={(p) => {
                setPolicy(p);
                setPolicySource("manual");
              }}
            />

            <h3 className="subhead">Confusion matrix · Active policy: {policyLabel(policy)} ({policySource})</h3>
            <ConfusionMatrix
              yTest={yTest}
              testProb={testProb}
              policy={policy}
              policySource={policySource}
              devOofPolicy={devOofPolicy}
              hindsightPolicy={profit.curve.bestPolicy}
              callCost={callCost}
              depositValue={depositValue}
              trees={metrics.trees}
              onSelectPolicy={(p, src) => {
                setPolicy(p);
                setPolicySource(src);
              }}
            />
          </div>

          <div className="card">
            <PreprocessPanel
              config={preprocess}
              report={preprocessReport}
              pyodideStatus={pyodideStatus}
              maskDemoReport={maskDemoReport}
              maskDemoRunning={maskDemoRunning}
              onChange={setPreprocess}
              onRunMaskDemo={runMaskDemo}
            />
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
                  Matches ensemble decisions on {(surrogateMatch * 100).toFixed(1)}% of test customers under{" "}
                  <strong>{policyLabel(policy)}</strong>, R² = {fmt(surrogate?.r2 ?? 0)}
                </div>
                <TreeDiagram
                  tree={surrogate?.tree ?? null}
                  mode="surrogate"
                  empty="Grow at least one tree to fit the depth-3 surrogate."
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
                  This round zeroed {zeroedLeaves} {zeroedLeaves === 1 ? "leaf" : "leaves"} with L1. Switch the surface above to{" "}
                  <strong>Residual View</strong> to see pre-tree residuals (including for the newest tree #{metrics.trees}).
                </p>
                <TreeDiagram
                  tree={stepTree}
                  empty="Grow at least one tree, then scrub Round m to inspect hₘ and its pre-tree residuals."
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
                          {c.label}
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
                <Waterfall math={customerMath} />
              </div>
            )}
          </div>

          <div className="card">
            <h2>Feature importance (gain) &amp; Regularization</h2>
            <ImportanceChart items={importance} regStats={regStats} trees={metrics.trees} />
          </div>
        </section>

        {/* RIGHT COLUMN: Metrics, Baselines, CV, Business Profit & Exact Policy Controls */}
        <aside className="col right">
          <section className="card">
            <div className="card-head">
              <h2>Train vs test</h2>
              <div className="tab-row compact">
                <button className={scoreTab === "roc" ? "tab on" : "tab"} onClick={() => setScoreTab("roc")}>
                  ROC
                </button>
                <button className={scoreTab === "curves" ? "tab on" : "tab"} onClick={() => setScoreTab("curves")}>
                  Curves
                </button>
              </div>
            </div>

            {scoreTab === "roc" ? (
              <RocChart
                train={roc.train}
                test={roc.test}
                trainAuc={metrics.trainAuc}
                testAuc={metrics.testAuc}
                operating={roc.operating}
                policy={policy}
              />
            ) : (
              <LineChart
                series={[
                  {
                    label: "Dev AUC",
                    color: "#0877bd",
                    values: history.map((h) => h.trainAuc),
                  },
                  {
                    label: "Test AUC",
                    color: "#d9480f",
                    values: history.map((h) => h.testAuc),
                  },
                ]}
                xValues={history.map((h) => h.trees)}
                xLabel="Trees"
                yLabel="ROC-AUC"
                yMin={0.5}
                yMax={1}
              />
            )}

            <div className="kpis">
              <Kpi label={`Dev AUC (${trainPos}+/${yTrain.length - trainPos}−)`} value={fmt(metrics.trainAuc)} />
              <Kpi label={`Test AUC (${testPos}+/${yTest.length - testPos}−)`} value={fmt(metrics.testAuc)} />
              <Kpi label="Dev Log-Loss" value={fmt(metrics.trainLoss)} />
              <Kpi label="Test Log-Loss" value={fmt(metrics.testLoss)} />
            </div>
          </section>

          <section className="card">
            <BaselinesPanel
              gbdtMetrics={metrics}
              gbdtTestProb={testProb}
              gbdtCvAuc={gbdtCvAtCurrent}
              baselines={baselines}
              baselineCv={cvReport?.baselines}
              yTest={yTest}
              policy={policy}
              callCost={callCost}
              depositValue={depositValue}
            />
          </section>

          <section className="card">
            <div className="card-head">
              <h2>Cross-validation (dev only)</h2>
              <div className="seg small">
                <button type="button" className={cvMode === "holdout" ? "active" : ""} onClick={() => setCvMode("holdout")}>
                  Holdout
                </button>
                <button type="button" className={cvMode === "kfold" ? "active" : ""} onClick={() => setCvMode("kfold")}>
                  K-fold CV
                </button>
              </div>
            </div>
            {cvMode === "kfold" && (
              <div>
                <div className="cv-bar">
                  <label>
                    K folds
                    <NumKnob ariaLabel="K folds" value={cvFolds} min={2} max={10} step={1} integer onCommit={setCvFolds} />
                  </label>
                  {!cvBusy ? (
                    <button className="primary" onClick={runCv} disabled={!ready}>
                      Run {cvFolds}-fold CV (fold-local)
                    </button>
                  ) : (
                    <button onClick={cancelCv}>
                      Cancel ({cvProgress ? `${cvProgress.done}/${cvProgress.total}` : "…"})
                    </button>
                  )}
                </div>
                <p className="fine">
                  Folds are built strictly from the {nTrain.toLocaleString()} development rows; caps, transforms, and imputers are refit inside every fold.
                </p>
                {cvReport && <CvChart rounds={cvReport.rounds} metric="auc" />}
              </div>
            )}
          </section>

          <section className="card">
            <h2>Decision Policy &amp; Business Profit</h2>
            <div className="cost-row">
              <label>
                Call cost (€)
                <NumKnob ariaLabel="Call cost" value={callCost} min={0} max={200} step={1} onCommit={setCallCost} />
              </label>
              <label>
                Subscription value (€)
                <NumKnob ariaLabel="Subscription value" value={depositValue} min={1} max={1000} step={5} onCommit={setDepositValue} />
              </label>
            </div>

            <div className="policy-controls">
              <label className="slider-label">
                Threshold ({policyLabel(policy, 4)})
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.001}
                  value={sliderVal}
                  onChange={(e) => {
                    setPolicy({ kind: "threshold", value: Number(e.target.value) });
                    setPolicySource("manual");
                  }}
                />
              </label>
              <div className="policy-exact">
                <span>Exact threshold:</span>
                <NumKnob
                  ariaLabel="Exact threshold"
                  value={Number(sliderVal.toFixed(6))}
                  min={0}
                  max={1}
                  step="any"
                  onCommit={(v) => {
                    setPolicy({ kind: "threshold", value: v });
                    setPolicySource("manual");
                  }}
                />
              </div>

              <div className="policy-btns">
                <button
                  type="button"
                  className={policySource === "break-even" ? "chip on" : "chip"}
                  onClick={() => {
                    setPolicy(breakEvenPolicy);
                    setPolicySource("break-even");
                  }}
                >
                  Break-even ({policyLabel(breakEvenPolicy)})
                </button>
                <button
                  type="button"
                  className={policySource === "dev-oof" ? "chip on" : "chip"}
                  onClick={selectDevOofPolicy}
                  disabled={!ready || devPolicyBusy}
                  title="Optimizes exact decision policy on development out-of-fold predictions, then freezes it before test evaluation"
                >
                  {devPolicyBusy ? "Computing dev OOF…" : "Select policy (dev OOF)"}
                </button>
                <button
                  type="button"
                  className={policy.kind === "call-all" ? "chip on" : "chip"}
                  onClick={() => {
                    setPolicy({ kind: "call-all" });
                    setPolicySource("manual");
                  }}
                >
                  Call all
                </button>
                <button
                  type="button"
                  className={policy.kind === "call-none" ? "chip on" : "chip"}
                  onClick={() => {
                    setPolicy({ kind: "call-none" });
                    setPolicySource("manual");
                  }}
                >
                  Call none
                </button>
              </div>

              {devOofInfo && devOofPolicy && (
                <div className="oof-note">
                  <strong>Frozen dev OOF policy:</strong> {policyLabel(devOofPolicy, 4)} (OOF profit {euro(devOofInfo.profit)} on{" "}
                  {devOofInfo.rows.toLocaleString()} dev rows, {devOofInfo.folds} folds, {devOofInfo.trees} trees). Evaluated on untouched holdout test below.
                </div>
              )}

              <div className="hindsight-box">
                <button
                  type="button"
                  className={policySource === "hindsight-test" ? "chip warn on" : "chip warn"}
                  onClick={() => {
                    setPolicy(profit.curve.bestPolicy);
                    setPolicySource("hindsight-test");
                  }}
                >
                  Hindsight best (test): {policyLabel(profit.curve.bestPolicy, 4)}
                </button>
                <small>Optimistic hindsight — uses holdout test labels; keep separate from tuning.</small>
              </div>
            </div>

            <LineChart
              series={[
                {
                  label: "Test profit (€)",
                  color: "#16803c",
                  values: profit.curve.points.map((pt) => pt.profit),
                },
              ]}
              xValues={profit.curve.points.map((pt) => pt.threshold)}
              xLabel="Threshold"
              yLabel="Profit (€)"
              vLines={[
                ...(policy.kind === "threshold" ? [{ x: policy.value, color: "#1c1b19", label: "Active" }] : []),
                ...(breakEvenPolicy.kind === "threshold" ? [{ x: breakEvenPolicy.value, color: "#0877bd", label: "C/V" }] : []),
              ]}
            />

            <div className="kpis">
              <Kpi label="Precision" value={fmt(profit.live.precision)} />
              <Kpi label="Recall" value={fmt(profit.live.recall)} />
              <Kpi label="F1" value={fmt(profit.live.f1)} />
              <Kpi label="Calls made" value={profit.live.called.toLocaleString()} />
              <Kpi label="Subscriptions won" value={profit.live.tp.toLocaleString()} />
              <Kpi label="Total profit" value={euro(profit.live.profit)} />
              <Kpi label="€ per customer" value={`€${profit.live.profitPerCustomer.toFixed(2)}`} />
              <Kpi label="Test ROC-AUC" value={fmt(metrics.testAuc)} />
            </div>
          </section>
        </aside>
      </main>

      <footer className="foot">
        <span>
          Data: S. Moro, P. Cortez &amp; P. Rita, UCI Bank Marketing (45,211 rows, CC BY 4.0). Chronological year reconstructed (2008–2010); <code>duration</code> excluded by default.
        </span>
        <span className="build-sha" data-testid="build-sha">
          Build: <code>{__BUILD_SHA__}</code>
        </span>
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
