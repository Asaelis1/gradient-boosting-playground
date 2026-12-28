import { readFileSync } from "node:fs";
import { encodeTable } from "../src/ml/features.ts";
import { GradientBooster } from "../src/ml/gbdt.ts";
import { makeCvFolds, makeSplit } from "../src/ml/split.ts";
import { fitSurrogate } from "../src/ml/surrogate.ts";
import { runCrossValidation } from "../src/ml/cv.ts";
import { rocCurve, operatingPoint, rocAuc, profitCurve } from "../src/ml/metrics.ts";
import type { EncodedTable } from "../src/types.ts";
import type { DatasetFile, FeatureToggles, Hyperparams, TreeNodeJSON } from "../src/types.ts";

const data = JSON.parse(readFileSync(new URL("../public/data/bank-sample.json", import.meta.url), "utf8")) as DatasetFile;

const hyper: Hyperparams = {
  learningRate: 0.1,
  maxLeafNodes: 31,
  maxDepth: 64,
  minSamplesLeaf: 20,
  l1: 0,
  l2: 0,
  minSplitGain: 0,
  subsample: 1,
  trainRatio: 0.7,
  splitMode: "stratified",
};

function fmtAuc(v: number | null): string {
  return v === null ? "N/A" : v.toFixed(3);
}

function countZeroed(node: TreeNodeJSON): number {
  if (node.leaf || !node.left || !node.right) return node.zeroed ? 1 : 0;
  return countZeroed(node.left) + countZeroed(node.right);
}

function run(label: string, toggles: FeatureToggles, trees: number) {
  const table = encodeTable(data.rows, toggles);
  const { trainIdx, testIdx } = makeSplit(table.y, hyper.trainRatio, hyper.splitMode, 1);
  const booster = new GradientBooster(table, trainIdx, testIdx, hyper);
  const t0 = Date.now();
  for (let i = 0; i < trees; i++) booster.step();
  const m = booster.metrics();
  console.log(
    `${label.padEnd(28)} feats=${String(table.features.length).padStart(3)}  trainAUC=${fmtAuc(m.trainAuc)}  testAUC=${fmtAuc(m.testAuc)}  testLoss=${m.testLoss.toFixed(3)}  ${Date.now() - t0}ms`,
  );
  return m.testAuc;
}

const base: FeatureToggles = {
  numeric: true,
  categorical: false,
  missingCleanup: false,
  year: false,
  durationLeak: false, randomNoise: false,
};

const honest = run("numbers only", base, 40);
const full = run("A7-like", { numeric: true, categorical: true, missingCleanup: true, year: true, durationLeak: false, randomNoise: false }, 60);
const leak = run("A7 + duration LEAK", { numeric: true, categorical: true, missingCleanup: true, year: true, durationLeak: true, randomNoise: false }, 60);

if (!(honest !== null && honest > 0.6)) throw new Error(`numbers-only AUC too low: ${honest}`);
if (!(full !== null && honest !== null && full > honest + 0.03)) throw new Error(`full model did not beat numbers-only: ${full} vs ${honest}`);
if (!(leak !== null && leak > 0.88)) throw new Error(`leak AUC should jump toward ~0.94, got ${leak}`);

const table = encodeTable(data.rows, { numeric: true, categorical: true, missingCleanup: true, year: true, durationLeak: false, randomNoise: false });
const { trainIdx, testIdx } = makeSplit(table.y, 0.7, "stratified", 1);
const plain = new GradientBooster(table, trainIdx, testIdx, hyper);
const l1Hyper = { ...hyper, l1: 10 };
const sparse = new GradientBooster(table, trainIdx, testIdx, l1Hyper);
for (let i = 0; i < 20; i++) {
  plain.step();
  sparse.step();
}
const plainZero = plain.trees.reduce((s, t) => s + countZeroed(t.json), 0);
const l1Zero = sparse.trees.reduce((s, t) => s + countZeroed(t.json), 0);
const plainAuc = plain.metrics().testAuc;
const l1Auc = sparse.metrics().testAuc;
console.log(`L1 check  zeroed plain=${plainZero} l1=${l1Zero}  testAUC plain=${fmtAuc(plainAuc)} l1=${fmtAuc(l1Auc)}`);
if (!(l1Zero > plainZero)) throw new Error(`L1 should zero more leaves: ${l1Zero} vs ${plainZero}`);
if (l1Auc === null || plainAuc === null || Math.abs(l1Auc - plainAuc) < 1e-4) throw new Error("L1 did not change test AUC");

const allIdx = Int32Array.from({ length: table.n }, (_, i) => i);
const ensemble = plain.probabilities(allIdx);
const surrogate = fitSurrogate(table, trainIdx, testIdx, ensemble, 4, 40);
console.log(`surrogate match=${(surrogate.decisionMatch * 100).toFixed(1)}% r2=${surrogate.r2.toFixed(3)}`);
if (!(surrogate.r2 > 0.2)) throw new Error(`surrogate R² too low: ${surrogate.r2}`);

const m = plain.metrics();
const roc = rocCurve(m.yTest, m.testProb);
const op = operatingPoint(m.yTest, m.testProb, 0.13);
console.log(`ROC points=${roc.points.length} auc=${fmtAuc(roc.auc)} op=(${op.fpr.toFixed(3)}, ${op.tpr.toFixed(3)})`);
if (roc.points.length < 5) throw new Error("ROC curve too short");

const cv = await runCrossValidation(table, hyper, 3, "stratified", 8);
if (!cv) throw new Error("CV cancelled unexpectedly");
const last = cv.rounds[cv.rounds.length - 1];
console.log(`3-fold CV valAUC=${fmtAuc(last.valAucMean)} ± ${fmtAuc(last.valAucStd)} folds=${cv.foldResults.length}`);
if (cv.foldResults.length !== 3) throw new Error("expected 3 CV folds");
if (!(last.valAucMean !== null && last.valAucMean > 0.6)) throw new Error(`CV AUC too low: ${last.valAucMean}`);

const gammaHyper = { ...hyper, minSplitGain: 2 };
const gammaModel = new GradientBooster(table, trainIdx, testIdx, gammaHyper);
const openModel = new GradientBooster(table, trainIdx, testIdx, hyper);
for (let i = 0; i < 8; i++) {
  gammaModel.step();
  openModel.step();
}
const gammaLeaves = gammaModel.trees[0]?.json;
const openLeaves = openModel.trees[0]?.json;
function leafCount(node: TreeNodeJSON | undefined): number {
  if (!node) return 0;
  if (node.leaf || !node.left || !node.right) return 1;
  return leafCount(node.left) + leafCount(node.right);
}
console.log(`gamma check leaves open=${leafCount(openLeaves)} gamma2=${leafCount(gammaLeaves)} testAUC open=${fmtAuc(openModel.metrics().testAuc)} gamma=${fmtAuc(gammaModel.metrics().testAuc)}`);
if (!(leafCount(gammaLeaves) < leafCount(openLeaves))) throw new Error("minSplitGain=2 should grow a smaller first tree");

const defaults = {
  learningRate: 0.05,
  maxLeafNodes: 15,
  maxDepth: 64,
  minSamplesLeaf: 25,
  l1: 0.5,
  l2: 5,
  minSplitGain: 0.05,
  subsample: 0.8,
  trainRatio: 0.7,
  splitMode: "stratified" as const,
};
const regularized = new GradientBooster(table, trainIdx, testIdx, defaults);
for (let i = 0; i < 40; i++) regularized.step();
const dm = regularized.metrics();
console.log(`default hyper 40 trees trainAUC=${fmtAuc(m.trainAuc)} testAUC=${fmtAuc(m.testAuc)} gap=${(dm.trainAuc - dm.testAuc).toFixed(3)}`);
if (!(dm.trainAuc !== null && dm.trainAuc < 0.95)) throw new Error(`default train AUC still looks overfit: ${dm.trainAuc}`);
if (!(dm.testAuc !== null && dm.testAuc > 0.7)) throw new Error(`default test AUC too low: ${dm.testAuc}`);

const cv10 = await runCrossValidation(table, defaults, 10, "stratified", 4);
if (!cv10 || cv10.foldResults.length !== 10) throw new Error("expected 10 CV folds");
console.log(`10-fold CV folds=${cv10.foldResults.length} valAUC=${fmtAuc(cv10.rounds[cv10.rounds.length - 1].valAucMean)}`);


// ---------------- P1 review checks (R1–R8) ----------------
// R1: CV folds only use development rows, never the holdout test rows.
{
  let overlaps = 0;
  let foldsChecked = 0;
  for (const mode of ["stratified", "chronological"] as const) {
    const split = makeSplit(table.y, 0.7, mode, 1);
    const testSet = new Set(Array.from(split.testIdx));
    const devSet = new Set(Array.from(split.trainIdx));
    for (const k of [2, 5, 10]) {
      const folds = makeCvFolds(table.y, k, mode, 1, split.trainIdx);
      if (folds.length !== k) throw new Error("R1: expected " + k + " folds, got " + folds.length);
      for (const f of folds) {
        foldsChecked++;
        for (const i of f.trainIdx) if (testSet.has(i) || !devSet.has(i)) overlaps++;
        for (const i of f.valIdx) if (testSet.has(i) || !devSet.has(i)) overlaps++;
      }
    }
  }
  const cvDev = await runCrossValidation(table, { ...defaults, splitMode: "stratified" }, 5, "stratified", 3, undefined, undefined, trainIdx);
  if (!cvDev) throw new Error("R1: CV cancelled");
  const devRows = cvDev.foldResults.reduce((a, f) => a + f.nVal, 0);
  console.log("R1 CV overlap with testIdx=" + overlaps + " (folds checked=" + foldsChecked + "); 5-fold val rows sum=" + devRows + ", development rows=" + trainIdx.length + ", test rows=" + testIdx.length);
  if (overlaps !== 0) throw new Error("R1: CV folds touch non-development rows (" + overlaps + ")");
  if (devRows !== trainIdx.length) throw new Error("R1: stratified validation folds should partition the development rows");
}

// R4: L2 same-leaf shrinkage stats.
{
  const withL2 = new GradientBooster(table, trainIdx, testIdx, { ...defaults, l2: 5 });
  const noL2 = new GradientBooster(table, trainIdx, testIdx, { ...defaults, l2: 0 });
  for (let i = 0; i < 20; i++) {
    withL2.step();
    noL2.step();
  }
  const a = withL2.regStats();
  const b = noL2.regStats();
  console.log("R4 l2=5 mean shrinkage=" + a.l2ShrinkageMean?.toFixed(4) + " median=" + a.l2ShrinkageMedian?.toFixed(4) + " range=[" + a.l2ShrinkageMin?.toFixed(4) + ", " + a.l2ShrinkageMax?.toFixed(4) + "] eligible=" + a.l2EligibleLeaves + "/" + a.totalLeaves + " lostSplits=" + a.l2LostSplits + "/" + a.eligibleTerminalNodes + " stops depth=" + a.stoppedByDepth + " budget=" + a.stoppedByLeafBudget + " minSamples=" + a.stoppedByMinSamples + " gain=" + a.stoppedByGain + " rootOnly=" + a.rootOnlyTrees + " zeroUpdate=" + a.zeroUpdateRounds);
  console.log("R4 l2=0 mean shrinkage=" + b.l2ShrinkageMean + " lostSplits=" + b.l2LostSplits);
  if (!(a.l2ShrinkageMean !== null && a.l2ShrinkageMean > 0)) throw new Error("R4: expected L2 shrinkage > 0 when l2 = 5");
  if (b.l2ShrinkageMean !== 0) throw new Error("R4: expected L2 shrinkage 0 when l2 = 0, got " + b.l2ShrinkageMean);
}

// R5: balanced constant-feature data with l1 = 0 has naturally zero leaves, not L1-zeroed leaves.
{
  const n = 200;
  const constTable: EncodedTable = {
    features: [{ name: "c", group: "c", kind: "numeric" }],
    columns: [new Float64Array(n).fill(1)],
    y: Uint8Array.from({ length: n }, (_, i) => (i % 2) as 0 | 1),
    n,
  };
  const idx = Int32Array.from({ length: n }, (_, i) => i);
  const model = new GradientBooster(constTable, idx, idx, { ...hyper, l1: 0, subsample: 1 });
  for (let i = 0; i < 5; i++) model.step();
  const rs = model.regStats();
  console.log("R5 constant balanced data l1=0: l1ZeroedLeaves=" + rs.l1ZeroedLeaves + " naturallyZeroLeaves=" + rs.naturallyZeroLeaves + " totalLeaves=" + rs.totalLeaves);
  if (rs.l1ZeroedLeaves !== 0) throw new Error("R5: l1 = 0 must not count L1-zeroed leaves");
  if (!(rs.naturallyZeroLeaves > 0)) throw new Error("R5: expected naturally zero leaves");
}

// R6: exact profit search includes call-none.
{
  const pc = profitCurve([0], [0.99], 8, 60);
  console.log("R6 single negative prob=0.99: bestProfit=" + pc.bestProfit + " policy=" + pc.bestPolicyLabel + " threshold=" + pc.bestThreshold);
  if (pc.bestProfit !== 0 || pc.bestPolicyLabel !== "call-none") throw new Error("R6: expected call-none with profit 0");
  const real = profitCurve(m.yTest, m.testProb, 8, 60);
  console.log("R6 test sample: bestProfit=" + real.bestProfit.toFixed(0) + " policy=" + real.bestPolicyLabel + " threshold=" + real.bestThreshold.toFixed(3) + " evaluated=" + real.evaluated + " plotPoints=" + real.thresholds.length);
}

// R7: single-class AUC is undefined.
{
  const auc1 = rocAuc([0, 0, 0], [0.1, 0.5, 0.9]);
  console.log("R7 rocAuc single class = " + auc1);
  if (auc1 !== null) throw new Error("R7: single-class AUC should be null");
}

// R8: missing-vs-observed split.
{
  const missTable: EncodedTable = {
    features: [{ name: "pdays", group: "pdays", kind: "numeric" }],
    columns: [Float64Array.from([Number.NaN, Number.NaN, 1, 1])],
    y: Uint8Array.from([0, 0, 1, 1]),
    n: 4,
  };
  const idx = Int32Array.from([0, 1, 2, 3]);
  const model = new GradientBooster(missTable, idx, idx, {
    ...hyper,
    learningRate: 0.3,
    maxLeafNodes: 2,
    maxDepth: 1,
    minSamplesLeaf: 1,
    l1: 0,
    l2: 0,
    minSplitGain: 0,
  });
  model.step();
  const root = model.trees[0].json;
  const mm = model.metrics();
  const auc = rocAuc(mm.yTrain, mm.trainProb);
  console.log("R8 missing-vs-observed: root split=" + !root.leaf + " missingOnly=" + (root.missingOnly ?? false) + " leaves=" + leafCount(root) + " auc=" + fmtAuc(auc));
  if (root.leaf) throw new Error("R8: expected a split on missing vs observed");
  if (auc !== 1) throw new Error("R8: expected AUC 1, got " + auc);
}

console.log("smoke ok");
