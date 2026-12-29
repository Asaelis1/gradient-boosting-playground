import type {
  BankRow,
  BaselineCvSummary,
  CvFoldResult,
  CvReport,
  CvRound,
  FeatureToggles,
  Hyperparams,
  PreprocessConfig,
  SplitMode,
} from "../types";
import { fitLogisticRegression, fitSingleDecisionTree } from "./baselines";
import { GradientBooster } from "./gbdt";
import { logLoss, rocAuc } from "./metrics";
import { fitPreprocessor } from "./preprocess";
import type { SklearnImputerBackend } from "./pyodideImputer";
import { makeCvFolds } from "./split";

function meanStd(values: number[]): { mean: number; std: number } {
  const n = values.length;
  if (n === 0) return { mean: 0, std: 0 };
  let sum = 0;
  for (const v of values) sum += v;
  const mean = sum / n;
  let sq = 0;
  for (const v of values) {
    const d = v - mean;
    sq += d * d;
  }
  return { mean, std: Math.sqrt(sq / n) };
}

function meanStdNullable(values: (number | null)[]): { mean: number | null; std: number | null } {
  const defined = values.filter((v): v is number => v !== null && Number.isFinite(v));
  if (defined.length === 0) return { mean: null, std: null };
  return meanStd(defined);
}

/**
 * Run K-fold cross-validation strictly on the development split (devIdx),
 * fitting the ENTIRE preprocessing pipeline (caps, transforms, imputer) independently
 * inside each training fold and transforming validation rows without refitting.
 * Also collects out-of-fold (OOF) development predictions and baseline CV scores.
 */
export async function runCrossValidation(params: {
  rawRows: BankRow[];
  devIdx: Int32Array;
  toggles: FeatureToggles;
  preprocessConfig: PreprocessConfig;
  hyper: Hyperparams;
  folds: number;
  mode: SplitMode;
  maxTrees: number;
  targetTreesForOof?: number;
  sklearnBackend?: SklearnImputerBackend;
  onProgress?: (done: number, total: number) => void;
  shouldCancel?: () => boolean;
}): Promise<CvReport | null> {
  const {
    rawRows,
    devIdx,
    toggles,
    preprocessConfig,
    hyper,
    folds,
    mode,
    maxTrees,
    targetTreesForOof,
    sklearnBackend,
    onProgress,
    shouldCancel,
  } = params;

  const yAll = new Uint8Array(rawRows.length);
  for (let i = 0; i < rawRows.length; i++) yAll[i] = rawRows[i].y;

  const splitFolds = makeCvFolds(yAll, folds, mode, 1, devIdx);
  const kCount = splitFolds.length;
  const totalSteps = kCount * maxTrees;
  let doneSteps = 0;

  const trainAucs: (number | null)[][] = Array.from({ length: maxTrees }, () => []);
  const valAucs: (number | null)[][] = Array.from({ length: maxTrees }, () => []);
  const valLosses: number[][] = Array.from({ length: maxTrees }, () => []);
  const foldResults: CvFoldResult[] = [];

  // Store per-fold validation probabilities at each round (or target round) for exact OOF predictions
  const foldValProbsByRound: Float64Array[][] = [];
  const foldValTargets: Uint8Array[] = [];

  // Baselines evaluated on the exact same fold-local preprocessed tables
  const lrValAucs: (number | null)[] = [];
  const lrValLosses: number[] = [];
  const treeValAucs: (number | null)[] = [];
  const treeValLosses: number[] = [];

  for (let f = 0; f < kCount; f++) {
    if (shouldCancel?.()) return null;
    const { trainIdx, valIdx } = splitFolds[f];

    // Fold-local preprocessing fit on trainIdx ONLY!
    const pre = await fitPreprocessor({
      rawRows,
      trainIdx,
      testIdx: valIdx,
      toggles,
      config: preprocessConfig,
      version: f + 1,
      sklearnBackend,
    });
    const table = await pre.transformRows(rawRows);
    pre.dispose();

    if (shouldCancel?.()) return null;

    // Fit baselines on this fold
    const lr = fitLogisticRegression(table, trainIdx, valIdx);
    lrValAucs.push(lr.testAuc);
    lrValLosses.push(lr.testLoss);

    const st = fitSingleDecisionTree(table, trainIdx, valIdx, hyper);
    treeValAucs.push(st.testAuc);
    treeValLosses.push(st.testLoss);

    // Fit GBDT on this fold
    const booster = new GradientBooster(table, trainIdx, valIdx, hyper);
    const yTrain = new Uint8Array(trainIdx.length);
    const yVal = new Uint8Array(valIdx.length);
    for (let i = 0; i < trainIdx.length; i++) yTrain[i] = table.y[trainIdx[i]];
    for (let i = 0; i < valIdx.length; i++) yVal[i] = table.y[valIdx[i]];
    foldValTargets.push(yVal);

    const probsForFold: Float64Array[] = new Array(maxTrees);
    let lastTrainAuc: number | null = null;
    let lastValAuc: number | null = null;
    let lastValLoss = 0;

    for (let r = 0; r < maxTrees; r++) {
      if (shouldCancel?.()) return null;
      booster.step();
      const pTrain = booster.probabilities(trainIdx);
      const pVal = booster.probabilities(valIdx);
      probsForFold[r] = pVal;

      const tAuc = rocAuc(yTrain, pTrain);
      const vAuc = rocAuc(yVal, pVal);
      const vLoss = logLoss(yVal, pVal);
      trainAucs[r].push(tAuc);
      valAucs[r].push(vAuc);
      valLosses[r].push(vLoss);
      lastTrainAuc = tAuc;
      lastValAuc = vAuc;
      lastValLoss = vLoss;
      doneSteps++;
      onProgress?.(doneSteps, totalSteps);
      if (r % 5 === 4) {
        await new Promise((res) => setTimeout(res, 0));
      }
    }

    foldValProbsByRound.push(probsForFold);
    foldResults.push({
      fold: f + 1,
      nTrain: trainIdx.length,
      nVal: valIdx.length,
      valAuc: lastValAuc,
      valLoss: lastValLoss,
      trainAuc: lastTrainAuc,
    });
  }

  const rounds: CvRound[] = [];
  let bestTrees = 1;
  let bestValAuc = -Infinity;

  for (let r = 0; r < maxTrees; r++) {
    const tA = meanStdNullable(trainAucs[r]);
    const vA = meanStdNullable(valAucs[r]);
    const vL = meanStd(valLosses[r]);
    rounds.push({
      trees: r + 1,
      trainAucMean: tA.mean,
      valAucMean: vA.mean,
      valAucStd: vA.std,
      valLossMean: vL.mean,
      valLossStd: vL.std,
    });
    if (vA.mean !== null && vA.mean > bestValAuc) {
      bestValAuc = vA.mean;
      bestTrees = r + 1;
    }
  }

  const oofRound = Math.max(1, Math.min(maxTrees, targetTreesForOof ?? bestTrees));
  const oofY: number[] = [];
  const oofProb: number[] = [];
  for (let f = 0; f < kCount; f++) {
    const yv = foldValTargets[f];
    const pv = foldValProbsByRound[f][oofRound - 1];
    for (let i = 0; i < yv.length; i++) {
      oofY.push(yv[i]);
      oofProb.push(pv[i]);
    }
  }

  const lrAuc = meanStdNullable(lrValAucs);
  const lrLoss = meanStd(lrValLosses);
  const stAuc = meanStdNullable(treeValAucs);
  const stLoss = meanStd(treeValLosses);

  const baselines: BaselineCvSummary[] = [
    { name: "Logistic Regression (L2)", valAucMean: lrAuc.mean, valAucStd: lrAuc.std, valLossMean: lrLoss.mean },
    {
      name: `Single Decision Tree (depth ${hyper.maxDepth})`,
      valAucMean: stAuc.mean,
      valAucStd: stAuc.std,
      valLossMean: stLoss.mean,
    },
  ];

  return {
    folds: kCount,
    mode,
    rounds,
    foldResults,
    bestTrees: oofRound,
    oofY,
    oofProb,
    baselines,
  };
}
