import type { CvReport, EncodedTable, Hyperparams, SplitMode } from "../types";
import { GradientBooster } from "./gbdt";
import { makeCvFolds } from "./split";

export async function runCrossValidation(
  table: EncodedTable,
  hyper: Hyperparams,
  folds: number,
  mode: SplitMode,
  maxTrees: number,
  onProgress?: (done: number, total: number) => void,
  shouldCancel?: () => boolean,
): Promise<CvReport | null> {
  const splits = makeCvFolds(table.y, folds, mode, 1);
  const foldCurves: { trainAuc: number[]; valAuc: number[]; valLoss: number[] }[] = [];
  const foldResults = [];

  for (let f = 0; f < splits.length; f++) {
    if (shouldCancel?.()) return null;
    const { trainIdx, valIdx } = splits[f];
    const booster = new GradientBooster(table, trainIdx, valIdx, hyper);
    const trainAuc = [booster.metrics().trainAuc];
    const valAuc = [booster.metrics().testAuc];
    const valLoss = [booster.metrics().testLoss];
    for (let t = 0; t < maxTrees; t++) {
      if (shouldCancel?.()) return null;
      booster.step();
      const m = booster.metrics();
      trainAuc.push(m.trainAuc);
      valAuc.push(m.testAuc);
      valLoss.push(m.testLoss);
      onProgress?.(f * maxTrees + t + 1, splits.length * maxTrees);
      if (t % 4 === 3) await new Promise((resolve) => setTimeout(resolve, 0));
    }
    const last = booster.metrics();
    foldCurves.push({ trainAuc, valAuc, valLoss });
    foldResults.push({
      fold: f + 1,
      nTrain: trainIdx.length,
      nVal: valIdx.length,
      valAuc: last.testAuc,
      valLoss: last.testLoss,
      trainAuc: last.trainAuc,
    });
  }

  const rounds = [];
  for (let t = 0; t <= maxTrees; t++) {
    const train = foldCurves.map((c) => c.trainAuc[t]);
    const val = foldCurves.map((c) => c.valAuc[t]);
    const loss = foldCurves.map((c) => c.valLoss[t]);
    rounds.push({
      trees: t,
      trainAucMean: mean(train),
      valAucMean: mean(val),
      valAucStd: std(val),
      valLossMean: mean(loss),
      valLossStd: std(loss),
    });
  }

  return { folds, mode, rounds, foldResults };
}

function mean(xs: number[]): number {
  if (xs.length === 0) return 0;
  return xs.reduce((a, b) => a + b, 0) / xs.length;
}

function std(xs: number[]): number {
  if (xs.length < 2) return 0;
  const m = mean(xs);
  let s = 0;
  for (const x of xs) s += (x - m) * (x - m);
  return Math.sqrt(s / (xs.length - 1));
}
