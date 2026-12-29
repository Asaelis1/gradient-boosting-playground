import { fitLogisticRegression, fitSingleDecisionTree } from "../ml/baselines";
import { runCrossValidation } from "../ml/cv";
import { axisExtent, setAxisValue } from "../ml/features";
import { GradientBooster } from "../ml/gbdt";
import { policyCalls, profitCurve, sigmoid } from "../ml/metrics";
import {
  FittedPreprocessor,
  fitPreprocessor,
  runArtificialMaskDemo,
} from "../ml/preprocess";
import { PyodideSklearnBackend } from "../ml/pyodideImputer";
import { makeSplit } from "../ml/split";
import { fitSurrogate } from "../ml/surrogate";
import {
  MAX_TREES,
  type AxisFeature,
  type BankRow,
  type CustomerMath,
  type DecisionPolicy,
  type FeatureToggles,
  type Hyperparams,
  type PreprocessConfig,
  type StepMath,
  type SurfaceGrid,
} from "../types";
import type { TestCustomer, WorkerIn, WorkerOut } from "./protocol";

let activeRunId = 0;
let preprocessorSeq = 0;
let rawRows: BankRow[] = [];
let toggles: FeatureToggles | null = null;
let hyper: Hyperparams | null = null;
let preprocessConfig: PreprocessConfig | null = null;
let preprocessor: FittedPreprocessor | null = null;
let booster: GradientBooster | null = null;
let backgroundRows: BankRow[] = [];
let cvToken = 0;

// LRU cache for 2D/3D shared surface grids
const surfaceCache = new Map<string, SurfaceGrid>();
const MAX_SURFACE_CACHE = 24;

// Cached OOF predictions for the current runId + targetTrees
let cachedOof: { runId: number; folds: number; targetTrees: number; oofY: number[]; oofProb: number[] } | null = null;

function post(msg: WorkerOut): void {
  self.postMessage(msg);
}

const sklearnBackend = new PyodideSklearnBackend((status) => {
  post({ type: "pyodideStatus", status });
});

function pickBackgroundRows(rows: BankRow[], trainIdx: Int32Array, count = 40): BankRow[] {
  const pos: BankRow[] = [];
  const neg: BankRow[] = [];
  for (let k = 0; k < trainIdx.length; k++) {
    const r = rows[trainIdx[k]];
    if (r.y === 1) pos.push(r);
    else neg.push(r);
  }
  const picked: BankRow[] = [];
  const targetPos = Math.min(pos.length, Math.max(4, Math.round((count * pos.length) / Math.max(1, trainIdx.length))));
  const targetNeg = Math.min(neg.length, count - targetPos);
  for (let i = 0; i < targetPos; i++) picked.push(pos[Math.floor((i * pos.length) / targetPos)]);
  for (let i = 0; i < targetNeg; i++) picked.push(neg[Math.floor((i * neg.length) / targetNeg)]);
  return picked;
}

function pickCustomers(rows: BankRow[], testIdx: Int32Array): TestCustomer[] {
  const pos: number[] = [];
  const neg: number[] = [];
  for (let k = 0; k < testIdx.length; k++) {
    const idx = testIdx[k];
    if (rows[idx].y === 1) pos.push(idx);
    else neg.push(idx);
  }
  const out: TestCustomer[] = [];
  const add = (idx: number) => {
    const r = rows[idx];
    const tag = r.y === 1 ? "subscribed" : "no";
    out.push({
      rowIndex: idx,
      y: r.y,
      label: `#${r.i} · ${r.age}y ${r.job} · €${r.balance} · ${r.poutcome} (${tag})`,
    });
  };
  for (let k = 0; k < Math.min(12, pos.length); k++) add(pos[Math.floor((k * pos.length) / Math.min(12, pos.length))]);
  for (let k = 0; k < Math.min(12, neg.length); k++) add(neg[Math.floor((k * neg.length) / Math.min(12, neg.length))]);
  return out;
}

function buildStepMath(round: number, customerIndex: number | null): StepMath | null {
  if (!booster || !hyper || round < 1 || round > booster.trees.length) return null;
  const idx = round - 1;
  const lr = hyper.learningRate;

  // Prefer the selected customer so the math panel aligns with their exact path through tree #round
  const targetRowIdx =
    customerIndex !== null && customerIndex >= 0 && customerIndex < booster.table.n
      ? customerIndex
      : booster.trainIdx[0];
  const alignedWithCustomer = customerIndex !== null && customerIndex === targetRowIdx;
  const rawRow = rawRows[targetRowIdx];
  const customerLabel = alignedWithCustomer
    ? `Selected customer #${rawRow ? rawRow.i : targetRowIdx} (actual path in tree #${round})`
    : `Example dev customer #${rawRow ? rawRow.i : targetRowIdx}`;

  const contrib = booster.rowContributions(targetRowIdx);
  let fPrev = contrib.baseScore;
  for (let t = 0; t < idx; t++) fPrev += contrib.updates[t];
  const fNow = fPrev + contrib.updates[idx];
  const pPrev = sigmoid(fPrev);
  const pNow = sigmoid(fNow);
  const y = booster.table.y[targetRowIdx] as 0 | 1;

  const trace = booster.traceRowInTree(targetRowIdx, round);
  const splitNode = trace.firstSplit;
  const leafNode = trace.leaf;

  const split =
    splitNode && splitNode.feature
      ? {
          feature: splitNode.feature,
          parentG: splitNode.sumG ?? 0,
          parentH: splitNode.sumH ?? 0,
          leftG: splitNode.leftG ?? 0,
          leftH: splitNode.leftH ?? 0,
          rightG: splitNode.rightG ?? 0,
          rightH: splitNode.rightH ?? 0,
          rawGain: (splitNode.gain ?? 0) + hyper.minSplitGain,
          gainAfterGamma: splitNode.gain ?? 0,
        }
      : null;

  const leaf = leafNode
    ? {
        g: leafNode.sumG ?? 0,
        h: leafNode.sumH ?? 0,
        weight: leafNode.weight ?? leafNode.value,
        shrunk: lr * (leafNode.weight ?? leafNode.value),
      }
    : null;

  return {
    round,
    eta: lr,
    alpha: hyper.l1,
    lambda: hyper.l2,
    gamma: hyper.minSplitGain,
    alignedWithCustomer,
    customerLabel,
    example: {
      rowIndex: rawRow ? rawRow.i : targetRowIdx,
      y,
      fPrev,
      fNow,
      pPrev,
      pNow,
      g: pPrev - y,
      h: pPrev * (1 - pPrev),
    },
    split,
    leaf,
  };
}

function buildCustomerMath(rowIndex: number, policy: DecisionPolicy): CustomerMath | null {
  if (!booster || rowIndex < 0 || rowIndex >= rawRows.length) return null;
  const r = rawRows[rowIndex];
  const c = booster.rowContributions(rowIndex);
  const contributions = c.updates.map((update, i) => ({ round: i + 1, update }));
  return {
    rowIndex: r.i,
    y: r.y,
    baseScore: c.baseScore,
    contributions,
    rawScore: c.rawScore,
    probability: c.probability,
    call: policyCalls(policy, c.probability),
    policy,
    summary: `${r.age}y ${r.job}, ${r.marital}, ${r.education}, balance €${r.balance}, ${r.month} ${r.year}, ${r.campaign} call(s), prev: ${r.poutcome}`,
  };
}

async function init(
  runId: number,
  rows: BankRow[],
  t: FeatureToggles,
  h: Hyperparams,
  p: PreprocessConfig,
): Promise<void> {
  cvToken++;
  activeRunId = runId;
  surfaceCache.clear();
  cachedOof = null;

  if (preprocessor) {
    preprocessor.dispose();
    preprocessor = null;
  }

  rawRows = rows;
  toggles = t;
  hyper = h;
  preprocessConfig = p;

  const yAll = new Uint8Array(rows.length);
  for (let i = 0; i < rows.length; i++) yAll[i] = rows[i].y;
  const { trainIdx, testIdx } = makeSplit(yAll, h.trainRatio, h.splitMode, 1);

  const version = ++preprocessorSeq;
  const fitted = await fitPreprocessor({
    rawRows: rows,
    trainIdx,
    testIdx,
    toggles: t,
    config: p,
    version,
    sklearnBackend: p.imputeMode === "iterative_sklearn" ? sklearnBackend : undefined,
  });

  if (runId !== activeRunId) {
    fitted.dispose();
    return;
  }

  const table = await fitted.transformRows(rows);
  if (runId !== activeRunId) {
    fitted.dispose();
    return;
  }

  preprocessor = fitted;
  booster = new GradientBooster(table, trainIdx, testIdx, h);
  backgroundRows = pickBackgroundRows(rows, trainIdx, 40);

  // Fit Logistic Regression & Single Decision Tree baselines on the exact same preprocessed split
  const lrBaseline = fitLogisticRegression(table, trainIdx, testIdx);
  const treeBaseline = fitSingleDecisionTree(table, trainIdx, testIdx, h);

  const m = booster.metrics();
  const groups = Array.from(new Set(table.features.map((f) => f.group)));
  const testMeta = {
    age: Array.from(testIdx, (idx) => rows[idx].age),
    balance: Array.from(testIdx, (idx) => rows[idx].balance),
    campaign: Array.from(testIdx, (idx) => rows[idx].campaign),
    pdays: Array.from(testIdx, (idx) => rows[idx].pdays),
    previous: Array.from(testIdx, (idx) => rows[idx].previous),
    year: Array.from(testIdx, (idx) => rows[idx].year),
    duration: Array.from(testIdx, (idx) => rows[idx].duration),
    day: Array.from(testIdx, (idx) => rows[idx].day),
  };

  post({
    type: "ready",
    runId,
    preprocessorVersion: fitted.version,
    preprocessReport: fitted.report,
    baselines: [lrBaseline, treeBaseline],
    nTrain: trainIdx.length,
    nTest: testIdx.length,
    nFeatures: table.features.length,
    featureGroups: groups,
    baseScore: booster.baseScore,
    trainY: m.yTrain,
    testY: m.yTest,
    trainProb: m.trainProb,
    testProb: m.testProb,
    metrics: {
      trees: 0,
      trainAuc: m.trainAuc,
      testAuc: m.testAuc,
      trainLoss: m.trainLoss,
      testLoss: m.testLoss,
    },
    customers: pickCustomers(rows, testIdx),
    testMeta,
  });
}

function step(runId: number): void {
  if (!booster || runId !== activeRunId) return;
  const tree = booster.step();
  const m = booster.metrics();
  post({
    type: "round",
    runId,
    trees: m.trees,
    tree: tree.json,
    metrics: {
      trees: m.trees,
      trainAuc: m.trainAuc,
      testAuc: m.testAuc,
      trainLoss: m.trainLoss,
      testLoss: m.testLoss,
    },
    importance: booster.importanceItems(),
    regStats: booster.regStats(),
    trainProb: m.trainProb,
    testProb: m.testProb,
  });
}

function inspect(
  runId: number,
  round: number,
  customerIndex: number | null,
  policy: DecisionPolicy,
  requestId: number,
): void {
  if (!booster || runId !== activeRunId) return;
  const clampedRound = Math.max(0, Math.min(round, booster.trees.length));
  const stepMath = clampedRound >= 1 ? buildStepMath(clampedRound, customerIndex) : null;
  const customerMath = customerIndex !== null ? buildCustomerMath(customerIndex, policy) : null;
  let surrogate: import("../types").SurrogateReport | null = null;
  if (booster.trees.length > 0) {
    const ensProb = new Float64Array(booster.table.n);
    for (let i = 0; i < booster.table.n; i++) ensProb[i] = sigmoid(booster.rawAll[i]);
    const s = fitSurrogate(booster.table, booster.trainIdx, booster.testIdx, ensProb, 3, 40);
    surrogate = {
      tree: s.tree,
      depth: 3,
      decisionMatch: s.decisionMatch,
      r2: s.r2,
      nTest: booster.testIdx.length,
      testPred: Array.from(s.testPred),
    };
  }

  let residualsBefore: number[] | null = null;
  let residualsAfter: number[] | null = null;
  if (clampedRound >= 1) {
    const pBefore = booster.probabilitiesUpTo(booster.testIdx, clampedRound - 1);
    const pAfter = booster.probabilitiesUpTo(booster.testIdx, clampedRound);
    residualsBefore = new Array(booster.testIdx.length);
    residualsAfter = new Array(booster.testIdx.length);
    for (let k = 0; k < booster.testIdx.length; k++) {
      const y = booster.table.y[booster.testIdx[k]];
      residualsBefore[k] = Math.abs(y - pBefore[k]);
      residualsAfter[k] = Math.abs(y - pAfter[k]);
    }
  }

  post({
    type: "inspect",
    runId,
    requestId,
    round: clampedRound,
    stepMath,
    customerMath,
    surrogate,
    residualsBefore,
    residualsAfter,
  });
}

function surface(
  runId: number,
  xAxis: AxisFeature,
  yAxis: AxisFeature,
  size: number,
  round: number,
  requestId: number,
): void {
  if (!booster || !preprocessor || runId !== activeRunId) return;
  const clampedRound = Math.max(0, Math.min(round, booster.trees.length));
  const cacheKey = `${runId}:${preprocessor.version}:${clampedRound}:${xAxis}:${yAxis}:${size}`;
  const cached = surfaceCache.get(cacheKey);
  if (cached) {
    post({ type: "surface", requestId, grid: cached });
    return;
  }

  const xExt = axisExtent(rawRows, xAxis);
  const yExt = axisExtent(rawRows, yAxis);
  const values = new Float32Array(size * size);
  const scratch = new Float64Array(preprocessor.features.length);

  for (let iy = 0; iy < size; iy++) {
    const yv = yExt.max - ((yExt.max - yExt.min) * iy) / (size - 1);
    for (let ix = 0; ix < size; ix++) {
      const xv = xExt.min + ((xExt.max - xExt.min) * ix) / (size - 1);
      let sum = 0;
      for (const base of backgroundRows) {
        const row = setAxisValue(setAxisValue(base, xAxis, xv), yAxis, yv);
        preprocessor.transformRowSync(row, scratch);
        sum += sigmoid(booster.predictRawEncoded(scratch, clampedRound));
      }
      values[iy * size + ix] = sum / Math.max(1, backgroundRows.length);
    }
  }

  const grid: SurfaceGrid = {
    runId,
    preprocessorVersion: preprocessor.version,
    round: clampedRound,
    xAxis,
    yAxis,
    size,
    backgroundSize: backgroundRows.length,
    xMin: xExt.min,
    xMax: xExt.max,
    yMin: yExt.min,
    yMax: yExt.max,
    values,
  };

  if (surfaceCache.size >= MAX_SURFACE_CACHE) {
    const oldest = surfaceCache.keys().next().value;
    if (oldest) surfaceCache.delete(oldest);
  }
  surfaceCache.set(cacheKey, grid);
  post({ type: "surface", requestId, grid });
}

async function cv(runId: number, folds: number, targetTrees?: number): Promise<void> {
  if (!booster || !hyper || !toggles || !preprocessConfig || runId !== activeRunId) return;
  const token = ++cvToken;
  const report = await runCrossValidation({
    rawRows,
    devIdx: booster.trainIdx,
    toggles,
    preprocessConfig,
    hyper,
    folds,
    mode: hyper.splitMode,
    maxTrees: MAX_TREES,
    targetTreesForOof: targetTrees,
    sklearnBackend: preprocessConfig.imputeMode === "iterative_sklearn" ? sklearnBackend : undefined,
    onProgress: (done, total) => {
      if (token !== cvToken || runId !== activeRunId) return;
      if (done === total || done % Math.max(1, Math.floor(total / 20)) === 0) {
        post({ type: "cvProgress", runId, done, total });
      }
    },
    shouldCancel: () => token !== cvToken || runId !== activeRunId,
  });

  if (token !== cvToken || runId !== activeRunId || report === null) {
    post({ type: "cvCancelled" });
    return;
  }

  cachedOof = {
    runId,
    folds: report.folds,
    targetTrees: report.bestTrees,
    oofY: report.oofY,
    oofProb: report.oofProb,
  };
  post({ type: "cvDone", runId, report });
}

async function selectDevPolicy(
  runId: number,
  folds: number,
  cost: number,
  value: number,
  targetTrees: number,
  requestId: number,
): Promise<void> {
  if (!booster || !hyper || !toggles || !preprocessConfig || runId !== activeRunId) return;
  const trees = Math.max(1, targetTrees);
  let oofY: number[];
  let oofProb: number[];
  let usedFolds = folds;

  if (cachedOof && cachedOof.runId === runId && cachedOof.folds === folds && cachedOof.targetTrees === trees) {
    oofY = cachedOof.oofY;
    oofProb = cachedOof.oofProb;
  } else {
    const token = ++cvToken;
    const report = await runCrossValidation({
      rawRows,
      devIdx: booster.trainIdx,
      toggles,
      preprocessConfig,
      hyper,
      folds,
      mode: hyper.splitMode,
      maxTrees: trees,
      targetTreesForOof: trees,
      sklearnBackend: preprocessConfig.imputeMode === "iterative_sklearn" ? sklearnBackend : undefined,
      shouldCancel: () => token !== cvToken || runId !== activeRunId,
    });
    if (token !== cvToken || runId !== activeRunId || !report) return;
    oofY = report.oofY;
    oofProb = report.oofProb;
    usedFolds = report.folds;
    cachedOof = { runId, folds: usedFolds, targetTrees: trees, oofY, oofProb };
  }

  const curve = profitCurve(oofY, oofProb, cost, value);
  post({
    type: "devPolicyDone",
    runId,
    requestId,
    policy: curve.bestPolicy,
    oofProfit: curve.bestProfit,
    oofRows: oofY.length,
    folds: usedFolds,
    targetTrees: trees,
  });
}

async function maskDemo(runId: number, maskRate: number, seed: number, requestId: number): Promise<void> {
  if (!booster || !preprocessConfig || runId !== activeRunId) return;
  const report = await runArtificialMaskDemo({
    rawRows,
    trainIdx: booster.trainIdx,
    maskRate,
    seed,
    config: preprocessConfig,
    sklearnBackend,
  });
  if (runId !== activeRunId) return;
  post({ type: "maskDemoDone", runId, requestId, report });
}

self.onmessage = (ev: MessageEvent<WorkerIn>) => {
  const msg = ev.data;
  if (msg.type === "cvCancel") {
    cvToken++;
    return;
  }
  void (async () => {
    try {
      if (msg.type === "init") await init(msg.runId, msg.rows, msg.toggles, msg.hyper, msg.preprocess);
      else if (msg.type === "step") step(msg.runId);
      else if (msg.type === "surface") surface(msg.runId, msg.xAxis, msg.yAxis, msg.size, msg.round, msg.requestId);
      else if (msg.type === "inspect") inspect(msg.runId, msg.round, msg.customerIndex, msg.policy, msg.requestId);
      else if (msg.type === "cv") await cv(msg.runId, msg.folds, msg.targetTrees);
      else if (msg.type === "selectDevPolicy")
        await selectDevPolicy(msg.runId, msg.folds, msg.cost, msg.value, msg.targetTrees, msg.requestId);
      else if (msg.type === "maskDemo") await maskDemo(msg.runId, msg.maskRate, msg.seed, msg.requestId);
    } catch (err) {
      post({ type: "error", message: err instanceof Error ? err.message : String(err) });
    }
  })();
};
