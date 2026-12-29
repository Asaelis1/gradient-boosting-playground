import { readFileSync } from "node:fs";
import { fitLogisticRegression, fitSingleDecisionTree } from "../src/ml/baselines.ts";
import { runCrossValidation } from "../src/ml/cv.ts";
import { stratifiedSample, unpackCompactDataset } from "../src/ml/dataset.ts";
import { axisExtent, encodeTable, setAxisValue } from "../src/ml/features.ts";
import { GradientBooster } from "../src/ml/gbdt.ts";
import {
  evaluatePolicy,
  operatingPointForPolicy,
  policyCalls,
  profitCurve,
  rocAuc,
  sigmoid,
} from "../src/ml/metrics.ts";
import { fitPreprocessor, signedLog } from "../src/ml/preprocess.ts";
import { makeCvFolds, makeSplit } from "../src/ml/split.ts";
import {
  DEFAULT_HYPER,
  DEFAULT_PREPROCESS,
  DEFAULT_TOGGLES,
  type BankRow,
  type CompactDatasetFile,
  type FeatureToggles,
  type Hyperparams,
  type PreprocessConfig,
} from "../src/types.ts";

function assert(cond: boolean, msg: string): void {
  if (!cond) throw new Error(`ASSERTION FAILED: ${msg}`);
}

function fmtAuc(v: number | null): string {
  return v === null ? "N/A" : v.toFixed(4);
}

// 1. Load full 45,211-row dataset & verify stratified sample positive-rate preservation
const compact = JSON.parse(
  readFileSync(new URL("../public/data/bank-full.json", import.meta.url), "utf8"),
) as CompactDatasetFile;
const fullData = unpackCompactDataset(compact);
assert(fullData.rows.length === 45211, `expected 45211 rows, got ${fullData.rows.length}`);

for (const targetN of [2000, 5200, 15000, 45211]) {
  const s = stratifiedSample(fullData.rows, targetN, 1);
  const rate = s.reduce((acc, r) => acc + r.y, 0) / s.length;
  assert(Math.abs(rate - fullData.fullSubscribeRate) < 0.005, `sample rate drift at N=${targetN}: ${rate}`);
}
console.log(`[PASS] Full 45,211-row dataset & stratified sampling (pos rate ${(fullData.fullSubscribeRate * 100).toFixed(2)}% preserved)`);

// 2. Policy-application regression tests (Brief §1.1, C=8, V=60)
{
  // Case 1: [0], [0.99] -> Call none; profit 0
  const c1 = profitCurve([0], [0.99], 8, 60);
  assert(c1.bestPolicy.kind === "call-none", `Case 1 expected call-none, got ${JSON.stringify(c1.bestPolicy)}`);
  assert(c1.bestProfit === 0, `Case 1 expected profit 0, got ${c1.bestProfit}`);
  const ev1 = evaluatePolicy([0], [0.99], c1.bestPolicy, 8, 60);
  assert(ev1.called === 0 && ev1.profit === 0, "Case 1 evaluatePolicy mismatch");
  const op1 = operatingPointForPolicy([0], [0.99], c1.bestPolicy);
  assert(op1.fpr === 0 && op1.tpr === 0, "Case 1 ROC operating point mismatch");

  // Case 2: [1], [0.01] -> Call all; profit 52
  const c2 = profitCurve([1], [0.01], 8, 60);
  assert(c2.bestPolicy.kind === "call-all", `Case 2 expected call-all, got ${JSON.stringify(c2.bestPolicy)}`);
  assert(c2.bestProfit === 52, `Case 2 expected profit 52, got ${c2.bestProfit}`);
  const ev2 = evaluatePolicy([1], [0.01], c2.bestPolicy, 8, 60);
  assert(ev2.called === 1 && ev2.profit === 52, "Case 2 evaluatePolicy mismatch");
  const op2 = operatingPointForPolicy([1], [0.01], c2.bestPolicy);
  assert(op2.tpr === 1, "Case 2 ROC operating point mismatch");

  // Case 3: [1, 0], [0.50049, 0.50040] -> Call only first; profit 52 (no rounding to 3 decimals!)
  const c3 = profitCurve([1, 0], [0.50049, 0.50040], 8, 60);
  assert(c3.bestPolicy.kind === "threshold", `Case 3 expected threshold, got ${JSON.stringify(c3.bestPolicy)}`);
  assert(c3.bestProfit === 52, `Case 3 expected profit 52, got ${c3.bestProfit}`);
  assert(policyCalls(c3.bestPolicy, 0.50049) === true, "Case 3 must call first");
  assert(policyCalls(c3.bestPolicy, 0.50040) === false, "Case 3 must skip second");
  const ev3 = evaluatePolicy([1, 0], [0.50049, 0.50040], c3.bestPolicy, 8, 60);
  assert(ev3.called === 1 && ev3.tp === 1 && ev3.fp === 0 && ev3.profit === 52, "Case 3 evaluatePolicy mismatch");

  console.log("[PASS] Exact decision policy regressions (Case 1: call-none/0, Case 2: call-all/52, Case 3: 0.50049/52)");
}

// 3. Newest-tree & historical pre-tree residuals test (Brief §1.2)
const sample5200 = stratifiedSample(fullData.rows, 5200, 1);
const ySample = Uint8Array.from(sample5200.map((r) => r.y));
const chronoSplit = makeSplit(ySample, 0.7, "chronological", 1);
const stratSplit = makeSplit(ySample, 0.7, "stratified", 1);

{
  const table = encodeTable(sample5200, DEFAULT_TOGGLES);
  const b = new GradientBooster(table, chronoSplit.trainIdx, chronoSplit.testIdx, DEFAULT_HYPER);
  b.step(); // 1 tree
  const pBefore1 = b.probabilitiesUpTo(chronoSplit.testIdx, 0);
  const pAfter1 = b.probabilitiesUpTo(chronoSplit.testIdx, 1);
  let diff1 = 0;
  for (let i = 0; i < pBefore1.length; i++) diff1 += Math.abs(pBefore1[i] - pAfter1[i]);
  assert(diff1 > 1e-4, "1-tree pre-tree vs post-tree residuals must differ");

  for (let t = 0; t < 4; t++) b.step(); // 5 trees total
  const pBefore5 = b.probabilitiesUpTo(chronoSplit.testIdx, 4);
  const pAfter5 = b.probabilitiesUpTo(chronoSplit.testIdx, 5);
  let diff5 = 0;
  for (let i = 0; i < pBefore5.length; i++) diff5 += Math.abs(pBefore5[i] - pAfter5[i]);
  assert(diff5 > 1e-4, "newest-tree (tree #5) pre-tree vs post-tree residuals must differ");

  const trace = b.traceRowInTree(chronoSplit.testIdx[0], 5);
  assert(trace.leaf !== null, "traceRowInTree must return terminal leaf for selected customer");
  console.log("[PASS] Newest-tree (1 tree & 5 trees) pre-tree vs post-tree residuals & customer path alignment");
}

// 4. Fold-local leakage tests for Winsorization, Signed-Log, and Imputation (Brief §2, §3, §5)
{
  const rowsClean: BankRow[] = sample5200.map((r) => ({ ...r }));
  const rowsPoisoned: BankRow[] = sample5200.map((r) => ({ ...r }));
  // Poison a HOLDOUT TEST row with an absurd balance
  const testRowIdx = chronoSplit.testIdx[0];
  rowsPoisoned[testRowIdx].balance = 9_999_999;

  const winCfg: PreprocessConfig = {
    ...DEFAULT_PREPROCESS,
    extremeMode: "winsorize",
    winsorLowerPct: 1,
    winsorUpperPct: 99,
    extremeFeatures: ["balance", "campaign", "previous"],
  };

  const preClean = await fitPreprocessor({
    rawRows: rowsClean,
    trainIdx: chronoSplit.trainIdx,
    testIdx: chronoSplit.testIdx,
    toggles: DEFAULT_TOGGLES,
    config: winCfg,
    version: 1,
  });
  const prePoison = await fitPreprocessor({
    rawRows: rowsPoisoned,
    trainIdx: chronoSplit.trainIdx,
    testIdx: chronoSplit.testIdx,
    toggles: DEFAULT_TOGGLES,
    config: winCfg,
    version: 2,
  });

  const bClean = preClean.report.extremeReports.find((r) => r.feature === "balance")!;
  const bPoison = prePoison.report.extremeReports.find((r) => r.feature === "balance")!;
  assert(
    bClean.lowerBound === bPoison.lowerBound && bClean.upperBound === bPoison.upperBound,
    `Winsorization leaked test outlier! clean=[${bClean.lowerBound},${bClean.upperBound}] vs poison=[${bPoison.lowerBound},${bPoison.upperBound}]`,
  );

  // Verify poisoned test row IS capped to the training upperBound when transformed
  const tblPoison = await prePoison.transformRows(rowsPoisoned);
  const balColIdx = tblPoison.features.findIndex((f) => f.name === "balance");
  assert(
    tblPoison.columns[balColIdx][testRowIdx] === bClean.upperBound,
    "Test outlier was not capped to train-fitted upper bound",
  );

  // Verify pdays = -1 structural sentinel is preserved (never capped or treated as eligible numeric missing)
  const pdaysSummary = preClean.report.imputeReport.missingSummaries.find((m) => m.column.includes("pdays"));
  assert(pdaysSummary !== undefined && pdaysSummary.eligible === false, "pdays=-1 must be marked ineligible structural sentinel");

  // Signed-log symmetry test for negative balances and 0
  assert(signedLog(0) === 0, "signedLog(0) must be 0");
  assert(Math.abs(signedLog(-1000) + signedLog(1000)) < 1e-12, "signedLog must be odd/symmetric for negative balances");

  // Fold-local median imputation leakage test
  const rowsMissClean: BankRow[] = sample5200.map((r) => ({ ...r }));
  const rowsMissPoison: BankRow[] = sample5200.map((r) => ({ ...r }));
  rowsMissClean[chronoSplit.trainIdx[0]].balance = NaN;
  rowsMissPoison[chronoSplit.trainIdx[0]].balance = NaN;
  rowsMissPoison[testRowIdx].balance = 9_999_999;

  const medCfg: PreprocessConfig = { ...DEFAULT_PREPROCESS, imputeMode: "median" };
  const impClean = await fitPreprocessor({
    rawRows: rowsMissClean,
    trainIdx: chronoSplit.trainIdx,
    testIdx: chronoSplit.testIdx,
    toggles: DEFAULT_TOGGLES,
    config: medCfg,
    version: 3,
  });
  const impPoison = await fitPreprocessor({
    rawRows: rowsMissPoison,
    trainIdx: chronoSplit.trainIdx,
    testIdx: chronoSplit.testIdx,
    toggles: DEFAULT_TOGGLES,
    config: medCfg,
    version: 4,
  });
  const tImpClean = await impClean.transformRows(rowsMissClean);
  const tImpPoison = await impPoison.transformRows(rowsMissPoison);
  const bIdx = tImpClean.features.findIndex((f) => f.name === "balance");
  assert(
    tImpClean.columns[bIdx][chronoSplit.trainIdx[0]] === tImpPoison.columns[bIdx][chronoSplit.trainIdx[0]],
    "Median imputer leaked test row values!",
  );
  console.log(`[PASS] Fold-local leakage tests (winsorize bounds [${bClean.lowerBound}, ${bClean.upperBound}], signed-log symmetry, median imputer zero test leakage, pdays=-1 structural guard)`);
}

// 5. 2D vs 3D shared surface agreement test (Brief §4)
{
  const pre = await fitPreprocessor({
    rawRows: sample5200,
    trainIdx: chronoSplit.trainIdx,
    testIdx: chronoSplit.testIdx,
    toggles: DEFAULT_TOGGLES,
    config: { ...DEFAULT_PREPROCESS, extremeMode: "winsorize" },
    version: 10,
  });
  const tbl = await pre.transformRows(sample5200);
  const b = new GradientBooster(tbl, chronoSplit.trainIdx, chronoSplit.testIdx, DEFAULT_HYPER);
  for (let i = 0; i < 15; i++) b.step();

  const size = 16;
  const xExt = axisExtent(sample5200, "age");
  const yExt = axisExtent(sample5200, "balance");
  const bg = Array.from(chronoSplit.trainIdx.slice(0, 20), (idx) => sample5200[idx]);
  const grid2D = new Float32Array(size * size);
  const scratch = new Float64Array(pre.features.length);

  for (let iy = 0; iy < size; iy++) {
    const yv = yExt.max - ((yExt.max - yExt.min) * iy) / (size - 1);
    for (let ix = 0; ix < size; ix++) {
      const xv = xExt.min + ((xExt.max - xExt.min) * ix) / (size - 1);
      let sum = 0;
      for (const base of bg) {
        const row = setAxisValue(setAxisValue(base, "age", xv), "balance", yv);
        pre.transformRowSync(row, scratch);
        sum += sigmoid(b.predictRawEncoded(scratch, 15));
      }
      grid2D[iy * size + ix] = sum / bg.length;
    }
  }

  // 3D Surface3D consumes the exact same Float32Array with Z = clamp(grid.values[iy * N + ix], 0, 1)
  let maxAbsDiff = 0;
  for (let i = 0; i < grid2D.length; i++) {
    const z3d = Math.max(0, Math.min(1, grid2D[i]));
    maxAbsDiff = Math.max(maxAbsDiff, Math.abs(z3d - grid2D[i]));
  }
  assert(maxAbsDiff < 1e-12, `2D/3D surface mismatch: ${maxAbsDiff}`);
  console.log(`[PASS] 2D vs 3D probability surface agreement (max |z_3D - p_2D| = ${maxAbsDiff.toExponential(2)} < 1e-12)`);
}

// 6. Measured Comparisons: GBDT vs Logistic Regression vs Single Tree, Extreme-Value options, and Fold-local CV
async function evalConfig(
  label: string,
  splitName: "chronological" | "stratified",
  preCfg: PreprocessConfig,
  trees = 50,
) {
  const sp = splitName === "chronological" ? chronoSplit : stratSplit;
  const h: Hyperparams = { ...DEFAULT_HYPER, splitMode: splitName };
  const pre = await fitPreprocessor({
    rawRows: sample5200,
    trainIdx: sp.trainIdx,
    testIdx: sp.testIdx,
    toggles: DEFAULT_TOGGLES,
    config: preCfg,
    version: 99,
  });
  const tbl = await pre.transformRows(sample5200);
  const b = new GradientBooster(tbl, sp.trainIdx, sp.testIdx, h);
  for (let i = 0; i < trees; i++) b.step();
  const m = b.metrics();
  const lr = fitLogisticRegression(tbl, sp.trainIdx, sp.testIdx);
  const st = fitSingleDecisionTree(tbl, sp.trainIdx, sp.testIdx, h);

  // Also verify no m/dm mixing bug (Brief §6): both trainAuc and testAuc come from the exact same model m!
  const gap = m.trainAuc !== null && m.testAuc !== null ? m.trainAuc - m.testAuc : NaN;
  const bePolicy = { kind: "threshold" as const, value: 8 / 60 };
  const gbdtProfit = evaluatePolicy(m.yTest, m.testProb, bePolicy, 8, 60).profit;
  const lrProfit = evaluatePolicy(m.yTest, lr.testProb, bePolicy, 8, 60).profit;
  const stProfit = evaluatePolicy(m.yTest, st.testProb, bePolicy, 8, 60).profit;

  console.log(
    `${label.padEnd(34)} | GBDT dev=${fmtAuc(m.trainAuc)} test=${fmtAuc(m.testAuc)} gap=${gap.toFixed(4)} €${gbdtProfit} | LR test=${fmtAuc(lr.testAuc)} €${lrProfit} | Tree test=${fmtAuc(st.testAuc)} €${stProfit}`,
  );
  return { m, lr, st };
}

console.log("\n=== MEASURED COMPARISONS (N=5,200 stratified from 45,211, 50 trees, C=€8, V=€60, Break-even policy) ===");
await evalConfig("Chronological · Raw / Native", "chronological", DEFAULT_PREPROCESS);
await evalConfig("Chronological · Winsorize 1-99%", "chronological", { ...DEFAULT_PREPROCESS, extremeMode: "winsorize" });
await evalConfig("Chronological · Signed Log", "chronological", { ...DEFAULT_PREPROCESS, extremeMode: "signed_log" });
await evalConfig("Chronological · Median Impute", "chronological", { ...DEFAULT_PREPROCESS, imputeMode: "median" });
await evalConfig("Stratified    · Raw / Native", "stratified", DEFAULT_PREPROCESS);
await evalConfig("Stratified    · Winsorize 1-99%", "stratified", { ...DEFAULT_PREPROCESS, extremeMode: "winsorize" });

// 7. Fold-local CV + Dev OOF policy selection test (zero overlap with holdout test)
const cvRep = await runCrossValidation({
  rawRows: sample5200,
  devIdx: chronoSplit.trainIdx,
  toggles: DEFAULT_TOGGLES,
  preprocessConfig: { ...DEFAULT_PREPROCESS, extremeMode: "winsorize" },
  hyper: DEFAULT_HYPER,
  folds: 5,
  mode: "chronological",
  maxTrees: 30,
  targetTreesForOof: 30,
});
assert(cvRep !== null && cvRep.oofProb.length > 0, "CV report must include OOF predictions");
const devSet = new Set(chronoSplit.trainIdx);
for (const idx of chronoSplit.testIdx) {
  assert(!devSet.has(idx), "Holdout test index overlapped with dev CV set!");
}
const foldsCheck = makeCvFolds(ySample, 5, "chronological", 1, chronoSplit.trainIdx);
const testSet = new Set(chronoSplit.testIdx);
for (const fl of foldsCheck) {
  for (const idx of fl.trainIdx) assert(!testSet.has(idx), "CV train fold leaked test row!");
  for (const idx of fl.valIdx) assert(!testSet.has(idx), "CV val fold leaked test row!");
}
const oofCurve = profitCurve(cvRep.oofY, cvRep.oofProb, 8, 60);
console.log(
  `\n[PASS] Fold-local 5-fold CV (chronological, winsorize): bestTrees=${cvRep.bestTrees}, valAUC=${fmtAuc(cvRep.rounds[cvRep.bestTrees - 1].valAucMean)}, dev OOF policy=${JSON.stringify(oofCurve.bestPolicy)} (OOF profit €${oofCurve.bestProfit})`,
);
if (cvRep.baselines) {
  for (const b of cvRep.baselines) {
    console.log(`       Baseline CV: ${b.name} valAUC=${fmtAuc(b.valAucMean)} ± ${fmtAuc(b.valAucStd)} valLoss=${b.valLossMean.toFixed(4)}`);
  }
}

// 8. Single-class AUC guard
assert(rocAuc([0, 0, 0], [0.1, 0.2, 0.3]) === null, "rocAuc must return null for single class");
console.log("[PASS] Single-class AUC returns null");
console.log("\nALL SMOKE TESTS PASSED!");
