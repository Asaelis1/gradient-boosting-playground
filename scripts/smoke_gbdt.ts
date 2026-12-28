import { readFileSync } from "node:fs";
import { encodeTable } from "../src/ml/features.ts";
import { GradientBooster } from "../src/ml/gbdt.ts";
import { makeSplit } from "../src/ml/split.ts";
import { fitSurrogate } from "../src/ml/surrogate.ts";
import { runCrossValidation } from "../src/ml/cv.ts";
import { rocCurve, operatingPoint } from "../src/ml/metrics.ts";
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
    `${label.padEnd(28)} feats=${String(table.features.length).padStart(3)}  trainAUC=${m.trainAuc.toFixed(3)}  testAUC=${m.testAuc.toFixed(3)}  testLoss=${m.testLoss.toFixed(3)}  ${Date.now() - t0}ms`,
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

if (!(honest > 0.6)) throw new Error(`numbers-only AUC too low: ${honest}`);
if (!(full > honest + 0.03)) throw new Error(`full model did not beat numbers-only: ${full} vs ${honest}`);
if (!(leak > 0.88)) throw new Error(`leak AUC should jump toward ~0.94, got ${leak}`);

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
console.log(`L1 check  zeroed plain=${plainZero} l1=${l1Zero}  testAUC plain=${plainAuc.toFixed(3)} l1=${l1Auc.toFixed(3)}`);
if (!(l1Zero > plainZero)) throw new Error(`L1 should zero more leaves: ${l1Zero} vs ${plainZero}`);
if (Math.abs(l1Auc - plainAuc) < 1e-4) throw new Error("L1 did not change test AUC");

const allIdx = Int32Array.from({ length: table.n }, (_, i) => i);
const ensemble = plain.probabilities(allIdx);
const surrogate = fitSurrogate(table, trainIdx, testIdx, ensemble, 4, 40);
console.log(`surrogate match=${(surrogate.decisionMatch * 100).toFixed(1)}% r2=${surrogate.r2.toFixed(3)}`);
if (!(surrogate.r2 > 0.2)) throw new Error(`surrogate R² too low: ${surrogate.r2}`);

const m = plain.metrics();
const roc = rocCurve(m.yTest, m.testProb);
const op = operatingPoint(m.yTest, m.testProb, 0.13);
console.log(`ROC points=${roc.points.length} auc=${roc.auc.toFixed(3)} op=(${op.fpr.toFixed(3)}, ${op.tpr.toFixed(3)})`);
if (roc.points.length < 5) throw new Error("ROC curve too short");

const cv = await runCrossValidation(table, hyper, 3, "stratified", 8);
if (!cv) throw new Error("CV cancelled unexpectedly");
const last = cv.rounds[cv.rounds.length - 1];
console.log(`3-fold CV valAUC=${last.valAucMean.toFixed(3)} ± ${last.valAucStd.toFixed(3)} folds=${cv.foldResults.length}`);
if (cv.foldResults.length !== 3) throw new Error("expected 3 CV folds");
if (!(last.valAucMean > 0.6)) throw new Error(`CV AUC too low: ${last.valAucMean}`);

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
console.log(`gamma check leaves open=${leafCount(openLeaves)} gamma2=${leafCount(gammaLeaves)} testAUC open=${openModel.metrics().testAuc.toFixed(3)} gamma=${gammaModel.metrics().testAuc.toFixed(3)}`);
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
console.log(`default hyper 40 trees trainAUC=${dm.trainAuc.toFixed(3)} testAUC=${dm.testAuc.toFixed(3)} gap=${(dm.trainAuc - dm.testAuc).toFixed(3)}`);
if (!(dm.trainAuc < 0.95)) throw new Error(`default train AUC still looks overfit: ${dm.trainAuc}`);
if (!(dm.testAuc > 0.7)) throw new Error(`default test AUC too low: ${dm.testAuc}`);

const cv10 = await runCrossValidation(table, defaults, 10, "stratified", 4);
if (!cv10 || cv10.foldResults.length !== 10) throw new Error("expected 10 CV folds");
console.log(`10-fold CV folds=${cv10.foldResults.length} valAUC=${cv10.rounds[cv10.rounds.length - 1].valAucMean.toFixed(3)}`);

console.log("smoke ok");
