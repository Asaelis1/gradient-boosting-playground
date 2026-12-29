import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { stratifiedSample, unpackCompactDataset } from "../ml/dataset";
import {
  evaluatePolicy,
  operatingPointForPolicy,
  policyCalls,
  profitCurve,
  rocCurve,
} from "../ml/metrics";
import { makeSplit } from "../ml/split";
import {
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
} from "../types";
import type { TestCustomer, WorkerIn, WorkerOut } from "../worker/protocol";

type MathTab = "summary" | "step" | "customer";
type ScoreTab = "roc" | "curves";
type ScatterView = "probability" | "residual";
type SurfaceDim = "2d" | "3d";
type ResidualTiming = "before" | "after";

export function fmt(n: number | null, d = 3): string {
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

export function NumKnob({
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

export function euro(n: number): string {
  const sign = n < 0 ? "−" : "";
  return `${sign}€${Math.abs(n).toLocaleString(undefined, { maximumFractionDigits: 0 })}`;
}

function countZeroed(node: TreeNodeJSON | null): number {
  if (!node) return 0;
  if (node.leaf || !node.left || !node.right) return node.zeroed ? 1 : 0;
  return countZeroed(node.left) + countZeroed(node.right);
}

export type LabTab = "train" | "evaluate" | "decide" | "explain";

type LabContextValue = Record<string, unknown>;
const LabContext = createContext<LabContextValue | null>(null);

export function useLab<T = any>(): T {
  const ctx = useContext(LabContext);
  if (!ctx) throw new Error("useLab must be used inside LabProvider");
  return ctx as T;
}

export function LabProvider({ children }: { children: ReactNode }) {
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
    const worker = new Worker(new URL("../worker/boost.worker.ts", import.meta.url), { type: "module" });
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

  const sliderVal = policy.kind === "threshold" ? policy.value : policy.kind === "call-all" ? 0 : 1;

  const value = {
    fullData, sampleSize, setSampleSize, loadError, toggles, setToggles, hyper, setHyper,
    preprocess, setPreprocess, xAxis, setXAxis, yAxis, setYAxis, surfaceDim, setSurfaceDim,
    surfaceSize, setSurfaceSize, showThresholdPlane, setShowThresholdPlane, scatterView, setScatterView,
    residualTiming, setResidualTiming, callCost, setCallCost, depositValue, setDepositValue,
    policy, setPolicy, policySource, setPolicySource, devOofPolicy, devOofInfo, devPolicyBusy,
    mathTab, setMathTab, scoreTab, setScoreTab, cvMode, setCvMode, cvFolds, setCvFolds, cvBusy,
    cvProgress, cvReport, ready, playing, busy, workerError, pyodideStatus, preprocessReport,
    baselines, maskDemoReport, maskDemoRunning, nTrain, nTest, nFeatures, treesJSON, selectedRound,
    setSelectedRound, importance, regStats, trainProb, testProb, yTrain, yTest, history, surfaceGrid,
    stepMath, customerMath, surrogate, testCustomers, customerIndex, setCustomerIndex,
    activeRows, activeSubscribeRate, split, metrics, trainPos, testPos, devPosRate, testPosRate,
    roc, profit, breakEvenPolicy, surrogateMatch, residualPending, activeTestResiduals, residualBadge,
    stepTree, zeroedLeaves, gbdtCvAtCurrent, sliderVal, stepOnce, togglePlay, resetDefaults,
    runCv, cancelCv, selectDevOofPolicy, runMaskDemo, pickRandom,
    setResetTick,
  };

  return <LabContext.Provider value={value}>{children}</LabContext.Provider>;
}

export function Toggle({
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

export function Kpi({ label, value }: { label: string; value: string }) {
  return (
    <div className="kpi">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}
