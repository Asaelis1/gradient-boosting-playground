/// <reference lib="webworker" />

import { encodeTable, makeRowEncoder, setAxisValue, axisExtent } from "../ml/features";
import { GradientBooster } from "../ml/gbdt";
import { makeSplit } from "../ml/split";
import { sigmoid } from "../ml/metrics";
import { fitSurrogate } from "../ml/surrogate";
import { runCrossValidation } from "../ml/cv";
import { MAX_TREES } from "../types";
import type {
  AxisFeature,
  BankRow,
  CustomerMath,
  FeatureToggles,
  Hyperparams,
  RoundMetrics,
  StepMath,
  SurrogateReport,
  TreeNodeJSON,
} from "../types";
import type { TestCustomer, WorkerIn, WorkerOut } from "./protocol";

let rows: BankRow[] = [];
let toggles: FeatureToggles | null = null;
let hyper: Hyperparams | null = null;
let booster: GradientBooster | null = null;
let history: RoundMetrics[] = [];
let iceRows: BankRow[] = [];
let trainIdx: Int32Array = new Int32Array();
let testIdx: Int32Array = new Int32Array();
let cvToken = 0;

function post(msg: WorkerOut): void {
  (self as DedicatedWorkerGlobalScope).postMessage(msg);
}

function currentMetrics(): RoundMetrics {
  if (!booster) {
    return { trees: 0, trainAuc: 0.5, testAuc: 0.5, trainLoss: 0, testLoss: 0 };
  }
  const m = booster.metrics();
  return {
    trees: m.trees,
    trainAuc: m.trainAuc,
    testAuc: m.testAuc,
    trainLoss: m.trainLoss,
    testLoss: m.testLoss,
  };
}

function importanceList() {
  if (!booster) return [];
  return booster.importanceItems();
}

function ensembleProbAll(): Float64Array {
  if (!booster) return new Float64Array();
  const out = new Float64Array(booster.table.n);
  for (let i = 0; i < booster.table.n; i++) out[i] = sigmoid(booster.rawAll[i]);
  return out;
}

function surrogateReport(): SurrogateReport {
  if (!booster) {
    return { tree: { leaf: true, value: 0.5, n: 0 }, depth: 4, decisionMatch: 0, r2: 0, nTest: 0, testPred: [] };
  }
  const fitted = fitSurrogate(booster.table, trainIdx, testIdx, ensembleProbAll(), 4, 40);
  return {
    tree: fitted.tree,
    depth: 4,
    decisionMatch: fitted.decisionMatch,
    r2: fitted.r2,
    nTest: testIdx.length,
    testPred: Array.from(fitted.testPred),
  };
}

function testCustomers(): TestCustomer[] {
  const out: TestCustomer[] = [];
  for (let k = 0; k < testIdx.length; k++) {
    const i = testIdx[k];
    const row = rows[i];
    out.push({
      rowIndex: i,
      y: row.y,
      age: row.age,
      job: row.job,
      month: row.month,
      balance: row.balance,
    });
  }
  return out;
}

function countZeroed(node: TreeNodeJSON): number {
  if (node.leaf || !node.left || !node.right) return node.zeroed ? 1 : 0;
  return countZeroed(node.left) + countZeroed(node.right);
}

function customerMath(rowIndex: number, threshold: number): CustomerMath | null {
  if (!booster || rowIndex < 0 || rowIndex >= rows.length) return null;
  const row = rows[rowIndex];
  const contrib = booster.rowContributions(rowIndex);
  return {
    rowIndex,
    y: row.y,
    baseScore: contrib.baseScore,
    contributions: contrib.updates.map((update, i) => ({ round: i + 1, update })),
    rawScore: contrib.rawScore,
    probability: contrib.probability,
    call: contrib.probability >= threshold,
    threshold,
    summary: `${row.age}y · ${row.job} · ${row.month} · balance ${row.balance} · actual ${row.y === 1 ? "yes" : "no"}`,
  };
}

function init(nextRows: BankRow[], nextToggles: FeatureToggles, nextHyper: Hyperparams): void {
  rows = nextRows;
  toggles = nextToggles;
  hyper = nextHyper;
  const table = encodeTable(rows, nextToggles);
  const split = makeSplit(table.y, nextHyper.trainRatio, nextHyper.splitMode, 1);
  trainIdx = split.trainIdx;
  testIdx = split.testIdx;
  booster = new GradientBooster(table, trainIdx, testIdx, nextHyper);
  const step = Math.max(1, Math.floor(rows.length / 20));
  iceRows = [];
  for (let i = 0; i < rows.length; i += step) iceRows.push(rows[i]);
  const metrics = currentMetrics();
  history = [metrics];
  const m = booster.metrics();
  let sub = 0;
  for (let i = 0; i < table.n; i++) sub += table.y[i];
  post({
    type: "ready",
    nTrain: trainIdx.length,
    nTest: testIdx.length,
    nFeatures: table.features.length,
    featureNames: table.features.map((f) => f.name),
    subscribeRate: sub / table.n,
    metrics,
    history,
    trainProb: Array.from(m.trainProb),
    testProb: Array.from(m.testProb),
    yTrain: Array.from(m.yTrain),
    yTest: Array.from(m.yTest),
    residuals: Array.from(booster.residuals()),
    testCustomers: testCustomers(),
    surrogate: surrogateReport(),
  });
}

function step(): void {
  if (!booster) throw new Error("Booster is not initialized");
  const tree = booster.step();
  const m = booster.metrics();
  const metrics: RoundMetrics = {
    trees: m.trees,
    trainAuc: m.trainAuc,
    testAuc: m.testAuc,
    trainLoss: m.trainLoss,
    testLoss: m.testLoss,
  };
  history = [...history, metrics];
  post({
    type: "stepped",
    trees: m.trees,
    tree: tree.json,
    treesJSON: booster.trees.map((t) => t.json),
    metrics,
    history,
    importance: importanceList(),
    regStats: booster.regStats(),
    testProb: Array.from(m.testProb),
    trainProb: Array.from(m.trainProb),
    yTest: Array.from(m.yTest),
    yTrain: Array.from(m.yTrain),
    residuals: Array.from(booster.residuals()),
    surrogate: surrogateReport(),
    zeroedLeaves: countZeroed(tree.json),
  });
}

function firstSplit(node: TreeNodeJSON | null): TreeNodeJSON | null {
  if (!node) return null;
  if (!node.leaf && node.left && node.right) return node;
  return null;
}

function firstLeaf(node: TreeNodeJSON | null): TreeNodeJSON | null {
  if (!node) return null;
  if (node.leaf || !node.left || !node.right) return node;
  return firstLeaf(node.left);
}

function stepMath(round: number, customerIndex: number | null): StepMath {
  const eta = hyper?.learningRate ?? 0;
  const alpha = hyper?.l1 ?? 0;
  const lambda = hyper?.l2 ?? 0;
  const gamma = hyper?.minSplitGain ?? 0;
  const empty: StepMath = {
    round,
    eta,
    alpha,
    lambda,
    gamma,
    example: null,
    split: null,
    leaf: null,
  };
  if (!booster || round < 1) return empty;
  const tree = booster.trees[round - 1]?.json ?? null;
  const splitNode = firstSplit(tree);
  const leafNode = firstLeaf(tree);
  let example: StepMath["example"] = null;
  if (customerIndex !== null && customerIndex >= 0 && customerIndex < rows.length) {
    const row = new Uint8Array(booster.table.features.length);
    for (let f = 0; f < row.length; f++) row[f] = booster.binning.binned[f][customerIndex];
    let fPrev = booster.baseScore;
    for (let t = 0; t < round - 1; t++) {
      fPrev += eta * predictTreeRawSafe(t, row);
    }
    const update = eta * predictTreeRawSafe(round - 1, row);
    const fNow = fPrev + update;
    const pPrev = sigmoid(fPrev);
    const y = rows[customerIndex].y;
    example = {
      rowIndex: customerIndex,
      y,
      fPrev,
      fNow,
      pPrev,
      pNow: sigmoid(fNow),
      g: pPrev - y,
      h: Math.max(pPrev * (1 - pPrev), 1e-16),
    };
  }
  return {
    round,
    eta,
    alpha,
    lambda,
    gamma,
    example,
    split:
      splitNode && splitNode.leftG !== undefined
        ? {
            feature: splitNode.feature ?? "feature",
            parentG: splitNode.sumG ?? 0,
            parentH: splitNode.sumH ?? 0,
            leftG: splitNode.leftG ?? 0,
            leftH: splitNode.leftH ?? 0,
            rightG: splitNode.rightG ?? 0,
            rightH: splitNode.rightH ?? 0,
            rawGain: splitNode.gain ?? 0,
            gainAfterGamma: (splitNode.gain ?? 0) - gamma,
          }
        : null,
    leaf: leafNode
      ? {
          g: leafNode.sumG ?? 0,
          h: leafNode.sumH ?? 0,
          weight: leafNode.weight ?? 0,
          shrunk: leafNode.value,
        }
      : null,
  };
}

function predictTreeRawSafe(treeIndex: number, row: Uint8Array): number {
  if (!booster) return 0;
  const tree = booster.trees[treeIndex];
  if (!tree) return 0;
  let cur = tree.root;
  while (cur.split && cur.left && cur.right) {
    const f = cur.split.feature;
    const bin = row[f];
    const isMissing = bin === booster.binning.missingBin[f];
    const goLeft = cur.split.missingOnly
      ? isMissing === cur.split.missingLeft
      : isMissing
        ? cur.split.missingLeft
        : bin <= cur.split.bin;
    cur = goLeft ? cur.left : cur.right;
  }
  return cur.value;
}

function inspect(round: number, customerIndex: number | null, threshold: number, requestId: number): void {
  if (!booster) throw new Error("Booster is not initialized");
  const m = Math.max(0, Math.min(round, booster.trees.length));
  const tree = m >= 1 ? booster.trees[m - 1].json : null;
  const residualUpTo = m >= 1 ? m - 1 : 0;
  post({
    type: "inspect",
    requestId,
    round: m,
    tree,
    residuals: Array.from(booster.residuals(residualUpTo)),
    customer: customerIndex === null ? null : customerMath(customerIndex, threshold),
    stepMath: stepMath(m, customerIndex),
  });
}

function heatmap(xAxis: AxisFeature, yAxis: AxisFeature, size: number): void {
  if (!booster || !toggles || iceRows.length === 0) throw new Error("Booster is not initialized");
  const encode = makeRowEncoder(toggles);
  const scratch = new Float64Array(booster.table.features.length);
  const xExt = axisExtent(rows, xAxis);
  const yExt = axisExtent(rows, yAxis);
  const values = new Array<number>(size * size);
  for (let iy = 0; iy < size; iy++) {
    const yv = yExt.max - ((yExt.max - yExt.min) * iy) / (size - 1);
    for (let ix = 0; ix < size; ix++) {
      const xv = xExt.min + ((xExt.max - xExt.min) * ix) / (size - 1);
      let sum = 0;
      for (const base of iceRows) {
        const row = setAxisValue(setAxisValue(base, xAxis, xv), yAxis, yv);
        encode(row, scratch);
        sum += sigmoid(booster.predictRawEncoded(scratch));
      }
      values[iy * size + ix] = sum / iceRows.length;
    }
  }
  post({
    type: "heatmap",
    size,
    values,
    xMin: xExt.min,
    xMax: xExt.max,
    yMin: yExt.min,
    yMax: yExt.max,
  });
}

async function cv(folds: number): Promise<void> {
  if (!booster || !hyper) throw new Error("Booster is not initialized");
  const token = ++cvToken;
  const report = await runCrossValidation(
    booster.table,
    hyper,
    folds,
    hyper.splitMode,
    MAX_TREES,
    (done, total) => {
      if (token !== cvToken) return;
      if (done === total || done % Math.max(1, Math.floor(total / 20)) === 0) {
        post({ type: "cvProgress", done, total });
      }
    },
    () => token !== cvToken,
    booster.trainIdx,
  );
  if (token !== cvToken || report === null) {
    post({ type: "cvCancelled" });
    return;
  }
  post({ type: "cvDone", report });
}

self.onmessage = (ev: MessageEvent<WorkerIn>) => {
  const msg = ev.data;
  if (msg.type === "cvCancel") {
    cvToken++;
    return;
  }
  void (async () => {
    try {
      if (msg.type === "init") init(msg.rows, msg.toggles, msg.hyper);
      else if (msg.type === "step") step();
      else if (msg.type === "heatmap") heatmap(msg.xAxis, msg.yAxis, msg.size);
      else if (msg.type === "inspect") inspect(msg.round, msg.customerIndex, msg.threshold, msg.requestId);
      else if (msg.type === "cv") await cv(msg.folds);
    } catch (err) {
      post({ type: "error", message: err instanceof Error ? err.message : String(err) });
    }
  })();
};
